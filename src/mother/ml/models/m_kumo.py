"""
Mother wrappers for NVIDIA Kumo Tabular (``structured-data-models`` / ``sdm``).

Kumo Tabular is a pretrained in-context-learning foundation model: ``fit`` caches
labeled context rows and ``predict`` scores query rows in one forward pass
(no gradient training). See https://docs.nvidia.com/sdgm/structured-data-models/.

Install with ``uv sync --extra kumo`` or ``pip install 'mother-ml[kumo]'``.
Weights download from Hugging Face on first use (``nvidia/Kumo-Tabular``).

Hyperparameters Tuned by Optuna
-------------------------------
- ``size``: categorical in ``{"small", "medium", "large"}`` — backbone capacity

``num_estimators`` is intentionally not tuned: more estimators improve quality
(a compute budget choice), so Optuna should not pretend to search it.
"""

from __future__ import annotations

import logging
from typing import Any, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
from optuna.trial import FixedTrial, Trial
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from mother.errors import ExtrasDependencyImportError
from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils
from mother.ml.models._epicl import (
    make_kumo_epi,
    row_index,
    select_batch,
    uncertainty_frame,
    validate_epicl_size,
    validate_rff,
)

try:
    import sdm
    import torch
    from sdm.models import KumoTabular
except ImportError as import_error:
    raise ExtrasDependencyImportError("kumo", import_error) from import_error

module_logger = logging.getLogger(__name__)

DEFAULT_QUANTILES: list[float] = [0.25, 0.5, 0.75]
_TARGET_COLUMN = "__mother_kumo_target__"
KumoSize = Literal["small", "medium", "large"]


def _quantile_column_name(q: float) -> str:
    """Map a probability in (0, 1] to Kumo's ``q001``…``q999`` column name."""
    if not 0.0 < float(q) <= 1.0:
        raise ValueError(f"quantile must be in (0, 1], got {q!r}")
    idx = int(round(float(q) * 1000))
    idx = min(max(idx, 1), 999)
    return f"q{idx:03d}"


def _as_dataframe(
    X: Union[np.ndarray, pd.DataFrame, list], feature_names: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    array = np.asarray(X)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
        module_logger.warning("X is 1-d; reshaped to %s.", array.shape)
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(array.shape[1])]
    if len(feature_names) != array.shape[1]:
        raise ValueError(f"feature_names length ({len(feature_names)}) does not match n_features ({array.shape[1]}).")
    return pd.DataFrame(array, columns=list(feature_names))


def _as_series(y: Union[np.ndarray, pd.Series, list], index: Optional[pd.Index] = None) -> pd.Series:
    if isinstance(y, pd.Series):
        series = y.copy()
        if index is not None:
            series.index = index
        return series
    array = np.asarray(y)
    if array.ndim != 1:
        array = np.ravel(array)
    return pd.Series(array, index=index, name=_TARGET_COLUMN)


class _KumoHyperParams(AbstractMotherPipeline):
    """Shared Mother parameter / Optuna helpers for Kumo estimators."""

    def __init__(self) -> None:
        self._init_params: dict = {}
        self._is_fitted: bool = False

    def _store_initial_params(self) -> None:
        non_optimised = {
            "_init_params",
            "_is_fitted",
            "model_",
            "feature_names_in_",
            "n_features_in_",
            "classes_",
            "stypes_",
            "device_",
        }
        self._init_params = {key: value for key, value in self.__dict__.items() if key not in non_optimised}

    def get_hyperparameter_space(self, X, y, trial: Union[Trial, FixedTrial], prefix: str = "") -> dict:
        # EpICL has small and large checkpoints only. medium stays available when the
        # estimator is plain Kumo.
        sizes = ["small", "large"] if getattr(self, "epistemic", False) else ["small", "medium", "large"]
        suggested_params: dict[str, object] = {
            "size": trial.suggest_categorical(prefix + "size", sizes),
        }
        if isinstance(trial, Trial):
            module_logger.info(
                "Suggested Kumo parameters in trial %s: %s",
                trial.number,
                suggested_params,
            )
        else:
            module_logger.info("Fixed Trial Kumo parameters: %s", suggested_params)
        return utils.add_prefix_to_dict_keys(suggested_params, prefix=prefix)

    def get_params(self, deep: bool = True) -> dict:
        return dict(self._init_params)

    def set_params(self, **params):
        if self._is_fitted:
            module_logger.error("The model is already fitted. You cannot change the parameters in the fitted model.")
            return self
        for key, value in params.items():
            if key not in self._init_params:
                raise ValueError(f"Unknown parameter '{key}'")
            self._init_params[key] = value
            setattr(self, key, value)
        return self

    @staticmethod
    def _check_input_type(X, y: Optional[Union[np.ndarray, pd.Series]]) -> None:
        if not hasattr(X, "shape") or X.shape is None:
            raise TypeError(f"X must be array-like, not {type(X)}.")
        if y is None or (not hasattr(y, "shape")) or y.shape is None:
            raise TypeError(f"y must be array-like, not {type(y)}.")
        if X.shape[0] == 0 or y.shape[0] == 0:
            raise ValueError("X and y must not be empty.")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y length mismatch: {X.shape[0]} vs {y.shape[0]}.")

    def _resolve_device(self) -> str:
        if self.device is not None:
            return str(self.device)
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _make_generator(self, device: str) -> torch.Generator:
        generator = torch.Generator(device=device)
        if self.random_state is not None:
            generator.manual_seed(int(self.random_state))
        return generator

    def _build_feature_table(self, X_df: pd.DataFrame, stypes: dict) -> "sdm.TableTensor":
        feature_stypes = {name: stypes[name] for name in X_df.columns}
        return sdm.TableTensor.from_pandas(X_df, stypes=feature_stypes, device=self.device_)

    def _fit_kumo(self, X: Union[np.ndarray, pd.DataFrame, list], y, *, task: str) -> None:
        if isinstance(X, list):
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            module_logger.warning("X is given as list type. Converted to array with shape %s.", X.shape)
        if isinstance(y, list):
            y = np.asarray(y)
            module_logger.warning("y is given as list type. Converted to array with shape %s.", y.shape)

        self._check_input_type(X, y)
        X_df = _as_dataframe(X, feature_names=getattr(self, "feature_names_in_", None))
        y_series = _as_series(y, index=X_df.index)

        self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)
        self.n_features_in_ = int(X_df.shape[1])
        self.device_ = self._resolve_device()

        frame = X_df.copy()
        frame[_TARGET_COLUMN] = y_series.to_numpy()
        overrides = {_TARGET_COLUMN: "categorical"} if task == "classification" else None
        self.stypes_ = sdm.infer_stypes(frame, overrides=overrides)

        x_context = self._build_feature_table(X_df, self.stypes_)
        y_context = sdm.TableTensor.from_pandas(
            frame[[_TARGET_COLUMN]],
            stypes={_TARGET_COLUMN: self.stypes_[_TARGET_COLUMN]},
            device=self.device_,
        )

        model = KumoTabular(
            task=task,
            size=self.size,
            pretrained=bool(self.pretrained),
            device=self.device_,
        )
        model.eval()
        model.fit(
            x_context,
            y_context,
            num_estimators=int(self.num_estimators),
            generator=self._make_generator(self.device_),
        )
        self.model_ = model
        self._is_fitted = True

    def _predict_table(self, X: Union[np.ndarray, pd.DataFrame, list]) -> "sdm.TableTensor":
        check_is_fitted(self, attributes=["model_", "feature_names_in_", "stypes_", "device_"])
        X_df = _as_dataframe(X, feature_names=list(self.feature_names_in_))
        if list(X_df.columns) != list(self.feature_names_in_):
            # Align by position when callers pass nameless arrays after DataFrame fit.
            X_df = X_df.copy()
            X_df.columns = list(self.feature_names_in_)
        if X_df.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_df.shape[1]} features, but {self.__class__.__name__} "
                f"is expecting {self.n_features_in_} features as input."
            )
        x_query = self._build_feature_table(X_df, self.stypes_)
        return self.model_.predict(x_query)


class KumoClassifierMother(ClassifierMixin, _KumoHyperParams, BaseEstimator):
    """Sklearn / Mother wrapper around :class:`sdm.models.KumoTabular` for classification.

    Parameters
    ----------
    size : {"small", "medium", "large"}, default "small"
        Kumo Tabular backbone size. NVIDIA's library default is ``"large"``;
        Mother defaults to ``"small"`` for lighter CPU downloads and runtime.
    num_estimators : int, default 8
        Number of randomized table views averaged at inference.
    device : str or None, default None
        Torch device string. ``None`` selects CUDA when available, else CPU.
    pretrained : bool, default True
        Load public Hugging Face weights.
    random_state : int or None, default None
        Seed for the Torch generator used during fit-time preprocessing.
    """

    def __init__(
        self,
        size: KumoSize = "small",
        num_estimators: int = 8,
        device: Optional[str] = None,
        pretrained: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        _KumoHyperParams.__init__(self)
        self.size = size
        self.num_estimators = num_estimators
        self.device = device
        self.pretrained = pretrained
        self.random_state = random_state
        self._store_initial_params()

    def get_params(self, deep: bool = True) -> dict:
        return _KumoHyperParams.get_params(self, deep=deep)

    def set_params(self, **params) -> "KumoClassifierMother":
        return _KumoHyperParams.set_params(self, **params)

    def default_parameters(self, prefix: str = "") -> dict:
        return utils.add_prefix_to_dict_keys(
            {
                "size": "small",
                "device": None,
                "pretrained": True,
                "random_state": None,
            },
            prefix=prefix,
        )

    def fit(self, X, y) -> "KumoClassifierMother":
        y_series = _as_series(y)
        # Preserve first-seen order like many sklearn estimators.
        self.classes_ = np.asarray(pd.unique(y_series))
        self._fit_kumo(X, y_series, task="classification")
        return self

    def predict_proba(self, X) -> np.ndarray:
        out = self._predict_table(X).to_pandas()
        columns = {str(c): c for c in out.columns}
        proba = np.empty((len(out), len(self.classes_)), dtype=np.float64)
        for i, cls in enumerate(self.classes_):
            key = str(cls)
            if key not in columns and cls not in out.columns:
                raise KeyError(f"Kumo prediction is missing class column for {cls!r}; got columns {list(out.columns)}.")
            col = columns.get(key, cls)
            proba[:, i] = out[col].to_numpy(dtype=np.float64)
        return proba

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class KumoRegressorMother(RegressorMixin, _KumoHyperParams, BaseEstimator):
    """Sklearn / Mother wrapper around :class:`sdm.models.KumoTabular` for regression.

    Predictions use the median quantile (``q500``). Uncertainty has the same
    two choices as CatBoost. The default is the quantile path: the
    interquartile range, and ``return_quantiles=True`` still returns the
    quantile matrix. ``epistemic=True`` is the other choice, the way
    ``data_uncertainty=True`` selects ``RMSEWithUncertainty``. It keeps the
    median and the quantile matrix, and fills the knowledge / data split
    from EpICL's copula on the same trunk (``KumoEpiRegressor``,
    ``shared_trunk=True``). That needs the ``epicl`` extra.

    ``size="medium"`` is a Kumo checkpoint only. EpICL rejects it.
    """

    def __init__(
        self,
        size: KumoSize = "small",
        num_estimators: int = 8,
        device: Optional[str] = None,
        pretrained: bool = True,
        random_state: Optional[int] = None,
        epistemic: bool = False,
        latent: bool = False,
        n_draws: int = 32,
        rff: Optional[int] = None,
        shared_trunk: bool = True,
        kv_cache: bool = False,
    ) -> None:
        _KumoHyperParams.__init__(self)
        self.size = size
        self.num_estimators = num_estimators
        self.device = device
        self.pretrained = pretrained
        self.random_state = random_state
        self.epistemic = epistemic
        self.latent = latent
        self.n_draws = n_draws
        self.rff = rff
        self.shared_trunk = shared_trunk
        self.kv_cache = kv_cache
        self._store_initial_params()

    def get_params(self, deep: bool = True) -> dict:
        return _KumoHyperParams.get_params(self, deep=deep)

    def set_params(self, **params) -> "KumoRegressorMother":
        return _KumoHyperParams.set_params(self, **params)

    def default_parameters(self, prefix: str = "") -> dict:
        return utils.add_prefix_to_dict_keys(
            {
                "size": "small",
                "device": None,
                "pretrained": True,
                "random_state": None,
            },
            prefix=prefix,
        )

    def _check_epistemic_settings(self) -> None:
        if not self.pretrained:
            raise ValueError("epistemic=True uses the released EpICL weights, so pretrained must stay True.")
        validate_epicl_size(self.size)
        validate_rff(self.rff)

    def _prepare_xy(self, X, y):
        if isinstance(X, list):
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
        if isinstance(y, list):
            y = np.asarray(y)
        self._check_input_type(X, y)
        return X, y

    def fit(self, X, y) -> "KumoRegressorMother":
        if not self.epistemic:
            self._fit_kumo(X, y, task="regression")
            return self
        self._check_epistemic_settings()
        X, y = self._prepare_xy(X, y)
        model = make_kumo_epi(
            {
                "size": self.size,
                "latent": bool(self.latent),
                "n_estimators": int(self.num_estimators),
                "n_draws": int(self.n_draws),
                "rff": None if self.rff is None else int(self.rff),
                "kv_cache": bool(self.kv_cache),
                "device": self.device,
                "random_state": 0 if self.random_state is None else int(self.random_state),
                "shared_trunk": bool(self.shared_trunk),
            }
        )
        model.fit(X, y)
        self.model_ = model
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object) if isinstance(X, pd.DataFrame) else None
        self.n_features_in_ = int(np.asarray(X).shape[1]) if not isinstance(X, pd.DataFrame) else int(X.shape[1])
        self._is_fitted = True
        return self

    def _quantile_matrix(self, X, quantiles: Sequence[float]) -> np.ndarray:
        out = self._predict_table(X).to_pandas()
        cols = [_quantile_column_name(q) for q in quantiles]
        missing = [c for c in cols if c not in out.columns]
        if missing:
            raise KeyError(f"Kumo regression output missing quantile columns {missing}.")
        return out[cols].to_numpy(dtype=np.float64)

    def predict(self, X) -> np.ndarray:
        if getattr(self, "epistemic", False) and getattr(self, "_is_fitted", False):
            check_is_fitted(self, attributes=["model_"])
            return np.asarray(self.model_.predict_quantiles(X, alphas=[0.5]), dtype=float).reshape(-1)
        return self._quantile_matrix(X, [0.5]).ravel()

    def predict_mean_quantiles(self, X, alphas: Optional[List[float]] = None) -> np.ndarray:
        """Quantiles of the posterior of E[y | x]. Requires ``epistemic=True``."""
        if not self.epistemic:
            raise ValueError("predict_mean_quantiles requires epistemic=True.")
        check_is_fitted(self, attributes=["model_"])
        levels = alphas if alphas is not None else [0.05, 0.5, 0.95]
        return np.asarray(self.model_.predict_mean_quantiles(X, alphas=levels), dtype=float)

    def acquisition_batch(self, X_pool, batch_size: int, X_score=None) -> np.ndarray:
        """Positions into ``X_pool`` chosen by integrated variance reduction.

        Requires ``epistemic=True``. ``X_score`` is where the variance should
        fall. When it is omitted, the pool is scored against itself.
        """
        if not self.epistemic:
            raise ValueError("acquisition_batch requires epistemic=True.")
        check_is_fitted(self, attributes=["model_"])
        return select_batch(
            self.model_,
            X_pool,
            batch_size,
            X_score,
            size=self.size,
            n_estimators=int(self.num_estimators),
            latent=bool(self.latent),
            n_draws=int(self.n_draws),
        )

    def _predict_uncertainty_epistemic(
        self,
        X,
        return_quantiles: bool,
        quantiles: Optional[List[float]],
        uncertainty_for_opt: bool,
    ) -> Union[pd.DataFrame, pd.Series, tuple]:
        quantiles_list: list[float] = list(quantiles) if quantiles is not None else []
        for level in DEFAULT_QUANTILES:
            if level not in quantiles_list:
                quantiles_list.append(level)
        quantiles_list = sorted(quantiles_list)
        median_at = quantiles_list.index(0.5)
        matrix = np.asarray(self.model_.predict_quantiles(X, alphas=quantiles_list), dtype=float)
        knowledge = np.asarray(self.model_.predict_epistemic(X), dtype=float).reshape(-1)
        data = np.asarray(self.model_.predict_aleatoric(X), dtype=float).reshape(-1)
        total = np.asarray(self.model_.predict_std(X), dtype=float).reshape(-1)
        output = uncertainty_frame(matrix[:, median_at], knowledge, data, total, index=row_index(X))
        if uncertainty_for_opt:
            return output["knowledge_uncertainty"]
        if return_quantiles:
            return output, matrix
        return output

    def predict_uncertainty(
        self,
        X,
        return_quantiles: bool = False,
        quantiles: Optional[List[float]] = None,
        uncertainty_for_opt: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, pd.Series, tuple]:
        """Return the median plus uncertainty.

        Two choices, as on CatBoost (quantile regression or ``RMSEWithUncertainty``):

        - ``epistemic=False`` (the default): ``total_uncertainty`` is the
          interquartile range. The split columns stay empty.
        - ``epistemic=True``: the median stays, and EpICL fills
          ``knowledge_uncertainty`` (sigma_e), ``data_uncertainty`` (sigma_a)
          and ``total_uncertainty`` (sigma_t).

        ``return_quantiles=True`` returns ``(frame, quantile_matrix)`` in
        either mode. ``uncertainty_for_opt=True`` returns one column and does
        not also return that matrix: the interquartile range by default,
        sigma_e when ``epistemic=True``.
        """
        check_is_fitted(self)
        if self.epistemic:
            return self._predict_uncertainty_epistemic(
                X,
                return_quantiles=return_quantiles,
                quantiles=quantiles,
                uncertainty_for_opt=uncertainty_for_opt,
            )

        quantiles_list: list[float] = list(quantiles) if quantiles is not None else []
        for q in DEFAULT_QUANTILES:
            if q not in quantiles_list:
                quantiles_list.append(q)
        quantiles_list = sorted(quantiles_list)

        q25_idx = quantiles_list.index(0.25)
        q50_idx = quantiles_list.index(0.5)
        q75_idx = quantiles_list.index(0.75)

        pred_res = self._quantile_matrix(X, quantiles_list)
        index = X.index if isinstance(X, pd.DataFrame) else None
        output = pd.DataFrame(
            {
                "pred": pred_res[:, q50_idx],
                "mean_predictions": None,
                "knowledge_uncertainty": None,
                "data_uncertainty": None,
                "total_uncertainty": pred_res[:, q75_idx] - pred_res[:, q25_idx],
            },
            index=index,
        )

        if uncertainty_for_opt:
            return output["total_uncertainty"]
        if return_quantiles:
            return output, pred_res
        return output
