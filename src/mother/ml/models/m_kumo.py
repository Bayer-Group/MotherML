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
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Self,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from optuna.trial import FixedTrial, Trial
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    TransformerMixin,
)
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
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
    """Map a probability in (0, 1] to Kumo's ``q001``…``q999`` column name.

    The level is rounded to the nearest thousandth and clipped to ``1`` to ``999``,
    so ``0.25`` gives ``"q250"`` and ``1.0`` gives ``"q999"``.

    Args:
        q: Probability level in ``(0, 1]``.

    Returns:
        The name of the quantile column.

    Raises:
        ValueError: If ``q`` is not in ``(0, 1]``.
    """
    if not 0.0 < float(q) <= 1.0:
        raise ValueError(f"quantile must be in (0, 1], got {q!r}")
    idx = int(round(float(q) * 1000))
    idx = min(max(idx, 1), 999)
    return f"q{idx:03d}"


_ALL_QUANTILE_COLUMNS = tuple(f"q{i:03d}" for i in range(1, 1000))


def _mean_of_quantile_table(out: pd.DataFrame) -> np.ndarray:
    """Mean of Kumo's predicted distribution, from its 999 quantile columns.

    Kumo Tabular returns a regression distribution as the quantiles ``q001``
    to ``q999``, which are equally spaced levels. The mean of a distribution is
    the integral of its quantile function over (0, 1), so the average of
    these 999 values approximates it. The two tails beyond the outer
    quantiles are left out. Against EpICL's mean, which adds exponential
    tails, the difference was 0.0002 to 0.006 on average on a few synthetic
    targets (Gaussian, skewed, heavy-tailed).

    Args:
        out: Kumo regression output with the columns ``q001`` to ``q999``.

    Returns:
        A ``float64`` array of shape ``(n_rows,)`` with the mean of each row.

    Raises:
        KeyError: If any of the 999 quantile columns is missing from ``out``.
    """
    missing = [c for c in _ALL_QUANTILE_COLUMNS if c not in out.columns]
    if missing:
        raise KeyError(f"Kumo regression output missing {len(missing)} quantile columns, e.g. {missing[:3]}.")
    return out[list(_ALL_QUANTILE_COLUMNS)].to_numpy(dtype=np.float64).mean(axis=1)


def _as_dataframe(
    X: Union[np.ndarray, pd.DataFrame, list], feature_names: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    """Convert feature input to a new ``DataFrame``.

    A ``DataFrame`` is copied and keeps its own column names. Any other input is
    converted with ``np.asarray``. A 1-d input becomes a single column and a warning
    is logged.

    Args:
        X: Feature matrix of shape ``(n_samples, n_features)``.
        feature_names: Column names for input that is not a ``DataFrame``. Ignored for a
            ``DataFrame``. ``None`` names the columns ``f0``, ``f1``, ...

    Returns:
        A new ``DataFrame`` with one column per feature.

    Raises:
        ValueError: If ``feature_names`` does not have one name per column of ``X``.
    """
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
    """Convert target input to a new 1-d ``Series``.

    A ``Series`` is copied and keeps its name. Any other input is converted with
    ``np.asarray``, flattened to 1-d if needed, and named after the internal target column.

    Args:
        y: Target values.
        index: Index for the result. For a ``Series`` it replaces the existing index by
            position, so its length must match. ``None`` keeps the index of a ``Series`` and
            gives other input a ``RangeIndex``.

    Returns:
        A new ``Series`` with the target values.
    """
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
    """Shared Mother parameter, Optuna and fitting helpers for the Kumo estimators.

    Subclasses must set the attributes ``size``, ``num_estimators``, ``device``,
    ``pretrained`` and ``random_state`` and call :meth:`_store_initial_params` at the
    end of ``__init__``. This class then provides the parameter store behind
    ``get_params`` and ``set_params``, the Optuna search space, input validation and
    the fit and predict path of plain (non-EpICL) Kumo Tabular.

    Attributes:
        model_: The fitted :class:`sdm.models.KumoTabular`. Set by ``_fit_kumo``.
        feature_names_in_: Column names seen during ``fit``, as an object array.
        n_features_in_: Number of features seen during ``fit``.
        stypes_: Mapping from column name to the semantic type inferred by ``sdm``,
            including the internal target column.
        device_: The resolved Torch device string used for the fitted model.
    """

    def __init__(self) -> None:
        """Create an empty parameter store and mark the estimator as not fitted."""
        self._init_params: dict = {}
        self._is_fitted: bool = False

    def _store_initial_params(self) -> None:
        """Copy the current hyperparameters into the parameter store.

        Every instance attribute is stored except the bookkeeping attributes
        (``_init_params``, ``_is_fitted``) and the attributes set by fitting (``model_``,
        ``feature_names_in_``, ``n_features_in_``, ``classes_``, ``stypes_``, ``device_``).
        ``get_params`` and ``set_params`` read and write this store. Call it at the end of
        ``__init__``, after all hyperparameters have been assigned.
        """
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

    def get_hyperparameter_space(self, X: Any, y: Any, trial: Union[Trial, FixedTrial], prefix: str = "") -> dict:
        """Suggest the Kumo hyperparameters for an Optuna trial.

        Only ``size`` is tuned. ``num_estimators`` is a compute budget, not a quality
        trade-off to search. EpICL has no ``medium`` checkpoint, so with
        ``epicl_uncertainty=True`` the choices are ``"small"`` and ``"large"``. Otherwise
        they are ``"small"``, ``"medium"`` and ``"large"``.

        Args:
            X: Training features. Not used.
            y: Training targets. Not used.
            trial: The Optuna trial (or fixed trial) that suggests the values.
            prefix: Prefix for the Optuna parameter names and for the keys of the result.

        Returns:
            A dictionary with the single key ``prefix + "size"``.
        """
        # EpICL has small and large checkpoints only. medium stays available when the
        # estimator is plain Kumo.
        sizes = ["small", "large"] if getattr(self, "epicl_uncertainty", False) else ["small", "medium", "large"]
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
        """Return a copy of the hyperparameters from the parameter store.

        The hyperparameters are kept in a parameter store filled by
        :meth:`_store_initial_params`, and ``get_params`` and ``set_params`` are defined
        explicitly on the class so that scikit-learn tools such as ``clone`` can read them.

        Args:
            deep: Ignored. Present for scikit-learn compatibility.

        Returns:
            A dictionary that maps each hyperparameter name to its current value.
        """
        return dict(self._init_params)

    def set_params(self, **params: Any) -> Self:
        """Set hyperparameters on an unfitted estimator.

        The values are written to the parameter store and to the attributes of the same
        name. Once the estimator is fitted, an error is logged and nothing is changed, so
        clone the estimator to change parameters.

        Args:
            **params: Hyperparameter names and their new values. Each name must be a
                constructor parameter.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a hyperparameter of this estimator.
        """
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
    def _check_input_type(X: Any, y: Optional[Union[np.ndarray, pd.Series]]) -> None:
        """Check that features and targets are non-empty array-likes of the same length.

        Args:
            X: Features. Needs a ``shape`` attribute, for example a ``DataFrame`` or ``ndarray``.
            y: Targets. Needs a ``shape`` attribute and must not be ``None``.

        Raises:
            TypeError: If ``X`` or ``y`` has no ``shape``, or ``y`` is ``None``.
            ValueError: If ``X`` or ``y`` has no rows, or if their numbers of rows differ.
        """
        if not hasattr(X, "shape") or X.shape is None:
            raise TypeError(f"X must be array-like, not {type(X)}.")
        if y is None or (not hasattr(y, "shape")) or y.shape is None:
            raise TypeError(f"y must be array-like, not {type(y)}.")
        if X.shape[0] == 0 or y.shape[0] == 0:
            raise ValueError("X and y must not be empty.")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X and y length mismatch: {X.shape[0]} vs {y.shape[0]}.")

    def _resolve_device(self) -> str:
        """Return the Torch device string to use.

        Returns:
            ``str(self.device)`` if ``device`` is set. Otherwise ``"cuda"`` if CUDA is
            available and ``"cpu"`` if not.
        """
        if self.device is not None:
            return str(self.device)
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _make_generator(self, device: str) -> torch.Generator:
        """Create the Torch random generator that Kumo uses for its randomized table views.

        Args:
            device: Torch device of the generator.

        Returns:
            A ``torch.Generator`` on ``device``. It is seeded with ``random_state`` if that
            is not ``None``. Otherwise no seed is set.
        """
        generator = torch.Generator(device=device)
        if self.random_state is not None:
            generator.manual_seed(int(self.random_state))
        return generator

    def _build_feature_table(self, X_df: pd.DataFrame, stypes: dict) -> "sdm.TableTensor":
        """Convert a feature ``DataFrame`` to an ``sdm`` table tensor on the fitted device.

        Args:
            X_df: Features. Every column must have an entry in ``stypes``.
            stypes: Mapping from column name to semantic type, as returned by
                ``sdm.infer_stypes``. It may hold more columns than ``X_df``.

        Returns:
            The features as an ``sdm.TableTensor`` on ``device_``.

        Raises:
            KeyError: If a column of ``X_df`` has no entry in ``stypes``.
        """
        feature_stypes = {name: stypes[name] for name in X_df.columns}
        return sdm.TableTensor.from_pandas(X_df, stypes=feature_stypes, device=self.device_)

    def _fit_kumo(self, X: Union[np.ndarray, pd.DataFrame, list], y: Any, *, task: str) -> None:
        """Fit plain Kumo Tabular by caching the labelled rows as in-context examples.

        No weights are trained. The method converts the input, infers the semantic types
        of the columns and the target with ``sdm.infer_stypes`` (the target is forced to
        ``"categorical"`` for classification), builds the Kumo network and hands the
        context rows to it with ``num_estimators`` randomized table views. Lists are
        converted to arrays, a 1-d ``X`` becomes one column, and a ``y`` that is not
        1-d is flattened. If ``X`` is not a ``DataFrame``, the column names of an earlier
        fit are reused, and ``f0``, ``f1``, ... are used otherwise. Sets ``model_``,
        ``feature_names_in_``, ``n_features_in_``, ``stypes_`` and ``device_``.

        Args:
            X: Training features of shape ``(n_samples, n_features)``.
            y: Training targets of shape ``(n_samples,)``.
            task: Kumo task, ``"classification"`` or ``"regression"``.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like.
            ValueError: If ``X`` or ``y`` is empty, if their lengths differ, or if the
                column names of an earlier fit do not match the number of columns of ``X``.
        """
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
        """Run the fitted Kumo model on query rows and return its raw output table.

        Query columns are matched to the training columns by position, not by name. If a
        ``DataFrame`` has other column names than the training data, it is relabelled
        with the training names.

        Args:
            X: Query features of shape ``(n_samples, n_features)``.

        Returns:
            The prediction as an ``sdm.TableTensor``. Convert it with ``to_pandas()``. It holds
            one column per class for classification, and the quantile columns ``q001`` to
            ``q999`` for regression.

        Raises:
            NotFittedError: If the model was not fitted with plain Kumo Tabular.
            ValueError: If ``X`` does not have the number of features seen during ``fit``.
        """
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

    Kumo Tabular is a pretrained in-context-learning model. ``fit`` does not train
    weights. It stores the labelled rows as context, and ``predict_proba`` scores
    query rows in one forward pass over that context. The columns of ``predict_proba``
    follow the order of ``classes_``.

    Args:
        size: Kumo Tabular backbone size: ``"small"``, ``"medium"`` or ``"large"``. It
            is passed to ``KumoTabular`` and is the hyperparameter that Optuna tunes.
            NVIDIA's library default is ``"large"``. Mother defaults to ``"small"``
            for lighter CPU downloads and runtime.
        num_estimators: Number of randomized table views (estimators) that Kumo
            averages at inference. More views improve quality at a higher compute cost.
            Optuna does not tune it.
        device: Torch device string, for example ``"cpu"`` or ``"cuda"``. ``None``
            selects CUDA when available and the CPU otherwise.
        pretrained: Load the public pretrained weights from Hugging Face
            (``nvidia/Kumo-Tabular``).
        random_state: Seed for the Torch generator that is passed to Kumo during
            ``fit``. ``None`` sets no seed.

    Attributes:
        classes_: Class labels in the order in which they first appear in ``y`` (not
            sorted). Set by ``fit``. The columns of ``predict_proba`` follow this order.
        model_: The fitted :class:`sdm.models.KumoTabular`. Set by ``fit``.
        feature_names_in_: Column names seen during ``fit``. Set by ``fit``.
        n_features_in_: Number of features seen during ``fit``. Set by ``fit``.
        stypes_: Mapping from column name to the semantic type inferred by ``sdm``.
            Set by ``fit``.
        device_: Torch device string that the model uses. Set by ``fit``.

    Example:
        >>> import numpy as np
        >>> from mother.ml.models.m_kumo import KumoClassifierMother
        >>> X = np.random.rand(100, 4)
        >>> y = (X[:, 0] > 0.5).astype(int)
        >>> model = KumoClassifierMother(size="small", random_state=0)  # doctest: +SKIP
        >>> proba = model.fit(X, y).predict_proba(X[:5])  # doctest: +SKIP
        >>> proba.shape  # doctest: +SKIP
        (5, 2)
    """

    def __init__(
        self,
        size: KumoSize = "small",
        num_estimators: int = 8,
        device: Optional[str] = None,
        pretrained: bool = True,
        random_state: Optional[int] = None,
    ) -> None:
        """Store the hyperparameters. No model is created or downloaded until ``fit``.

        See the class docstring for the meaning of each parameter.
        """
        _KumoHyperParams.__init__(self)
        self.size = size
        self.num_estimators = num_estimators
        self.device = device
        self.pretrained = pretrained
        self.random_state = random_state
        self._store_initial_params()

    def get_params(self, deep: bool = True) -> dict:
        """Return the hyperparameters from the parameter store.

        Mother keeps the hyperparameters in a parameter store and defines ``get_params``
        and ``set_params`` explicitly, so that scikit-learn tools such as ``clone`` can
        read them.

        Args:
            deep: Ignored. Present for scikit-learn compatibility.

        Returns:
            A dictionary with ``size``, ``num_estimators``, ``device``, ``pretrained`` and
            ``random_state``.
        """
        return _KumoHyperParams.get_params(self, deep=deep)

    def set_params(self, **params: Any) -> Self:
        """Set hyperparameters on an unfitted classifier.

        The values are written to the parameter store and to the attributes of the same
        name. If the estimator is already fitted, an error is logged and nothing is
        changed.

        Args:
            **params: Hyperparameter names and their new values.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a constructor parameter.
        """
        return _KumoHyperParams.set_params(self, **params)

    def default_parameters(self, prefix: str = "") -> dict:
        """Return the default hyperparameter values for a hyperparameter search.

        Only the parameters that Mother searches or fixes by default are listed.
        ``num_estimators`` is not part of the result.

        Args:
            prefix: Prefix for the keys of the result.

        Returns:
            A dictionary with ``size="small"``, ``device=None``, ``pretrained=True`` and
            ``random_state=None``, with ``prefix`` in front of each key.
        """
        return utils.add_prefix_to_dict_keys(
            {
                "size": "small",
                "device": None,
                "pretrained": True,
                "random_state": None,
            },
            prefix=prefix,
        )

    def fit(self, X: Any, y: Any) -> "KumoClassifierMother":
        """Cache the labelled rows as the in-context examples of Kumo Tabular.

        Args:
            X: Training features of shape ``(n_samples, n_features)``: a ``DataFrame``,
                an array or a list. Column names are kept for a ``DataFrame``. Otherwise
                they are ``f0``, ``f1``, ...
            y: Class labels of shape ``(n_samples,)``. A ``y`` that is not 1-d is flattened.

        Returns:
            The fitted classifier.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like.
            ValueError: If ``X`` or ``y`` is empty or their lengths differ.
        """
        y_series = _as_series(y)
        # Preserve first-seen order like many sklearn estimators.
        self.classes_ = np.asarray(pd.unique(y_series))
        self._fit_kumo(X, y_series, task="classification")
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return the class probabilities that Kumo predicts for the query rows.

        Args:
            X: Query features of shape ``(n_samples, n_features)``. Columns are matched to
                the training columns by position.

        Returns:
            A ``float64`` array of shape ``(n_samples, n_classes)``. The columns follow the
            order of ``classes_``.

        Raises:
            NotFittedError: If the classifier is not fitted.
            ValueError: If ``X`` does not have the number of features seen during ``fit``.
            KeyError: If Kumo's output has no column for one of the classes.
        """
        out = self._predict_table(X).to_pandas()
        columns = {str(c): c for c in out.columns}
        proba: np.ndarray = np.empty((len(out), len(self.classes_)), dtype=np.float64)
        for i, cls in enumerate(self.classes_):
            key = str(cls)
            if key not in columns and cls not in out.columns:
                raise KeyError(f"Kumo prediction is missing class column for {cls!r}; got columns {list(out.columns)}.")
            col = columns.get(key, cls)
            proba[:, i] = out[col].to_numpy(dtype=np.float64)
        return proba

    def predict(self, X: Any) -> np.ndarray:
        """Predict the class with the highest probability for each query row.

        Ties go to the class that comes first in ``classes_``.

        Args:
            X: Query features of shape ``(n_samples, n_features)``.

        Returns:
            An array of shape ``(n_samples,)`` with the predicted class labels.

        Raises:
            NotFittedError: If the classifier is not fitted.
            ValueError: If ``X`` does not have the number of features seen during ``fit``.
            KeyError: If Kumo's output has no column for one of the classes.
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class KumoRegressorMother(RegressorMixin, _KumoHyperParams, BaseEstimator):
    """Sklearn / Mother wrapper around :class:`sdm.models.KumoTabular` for regression.

    ``predict`` and ``pred`` are the mean of Kumo's predicted distribution,
    the standard point prediction of Kumo Tabular (as for TabPFN and TabICL).
    It is the best point estimate for squared error. For an absolute-error
    target or a heavy-tailed one, take the median from the quantile matrix
    that ``predict_uncertainty(X, return_quantiles=True)`` returns.

    Uncertainty has two choices, in the way CatBoost's ``data_uncertainty``
    switches the loss to ``RMSEWithUncertainty``:

    - ``epicl_uncertainty=False`` (the default) is plain Kumo Tabular.
      ``total_uncertainty`` is the interquartile range of the predicted
      distribution, the quantile matrix is available with
      ``return_quantiles=True``, and the knowledge / data split is empty,
      because Kumo's quantiles alone do not separate the two.
    - ``epicl_uncertainty=True`` uses EpICL (arXiv:2612.04473). Kumo's
      marginal quantiles are kept, and EpICL adds a copula, the dependence
      between the predictions at different rows, on the same trunk
      (``KumoEpiRegressor``, ``shared_trunk=True``). That gives the
      predictive mean and splits the total uncertainty into
      ``knowledge_uncertainty`` (the model does not know, shrinks with more
      training data) and ``data_uncertainty`` (noise in the target, stays).
      It also enables ``predict_mean_quantiles`` and ``acquisition_batch``
      (batch active learning). It costs more: the copula head adds work, and
      ``shared_trunk=False`` runs Kumo a second time (about 1.5x slower).

    The EpICL option is not only the epistemic part. It is the whole EpICL
    output: the mean, both uncertainty parts and the joint law. ``epicl`` is
    part of the ``kumo`` extra.

    ``size="medium"`` is a Kumo checkpoint only. EpICL rejects it.

    Args:
        size: Kumo Tabular backbone size: ``"small"``, ``"medium"`` or ``"large"``. It
            is the hyperparameter that Optuna tunes. NVIDIA's library default is
            ``"large"``. Mother defaults to ``"small"``. With
            ``epicl_uncertainty=True`` only ``"small"`` and ``"large"`` are allowed.
        num_estimators: Number of randomized table views (estimators) that Kumo
            averages at inference. More views improve quality at a higher compute cost.
            Optuna does not tune it. With ``epicl_uncertainty=True`` it sets both Kumo's
            ensemble and the number of EpICL views.
        device: Torch device string, for example ``"cpu"`` or ``"cuda"``. ``None``
            selects CUDA when available and the CPU otherwise.
        pretrained: Load the public pretrained weights from Hugging Face
            (``nvidia/Kumo-Tabular``). Must stay ``True`` with ``epicl_uncertainty=True``.
        random_state: Seed for the Torch generator that is passed to Kumo during
            ``fit``. ``None`` sets no seed. With ``epicl_uncertainty=True``, ``None``
            becomes the seed ``0``, so EpICL is always seeded.
        epicl_uncertainty: Use EpICL (``KumoEpiRegressor``) to also report knowledge
            and data uncertainty and to enable ``predict_mean_quantiles`` and
            ``acquisition_batch``. Needs the ``epicl`` package, which the ``kumo``
            extra installs.
        latent: EpICL only. Use the latent model (EpICL-Lat), a mixture over a latent
            variable that suits multimodal or table-level uncertainty. Ignored when
            ``epicl_uncertainty=False``.
        n_draws: EpICL only, and only used when ``latent=True``. Number of draws of the
            latent variable. The cost grows linearly with it. Ignored when
            ``epicl_uncertainty=False``.
        rff: EpICL only. Number of random Fourier features for the kernel, for training
            sets of more than about 10,000 rows (for example ``4096``). ``None`` uses the
            exact kernel. A value below ``1`` is rejected. Ignored when
            ``epicl_uncertainty=False``.
        shared_trunk: EpICL only. If ``True``, Kumo's marginal quantiles are read off the
            same pass of the trunk as EpICL's output. If ``False``, Kumo runs a second,
            complete time (about 1.5 times slower). Ignored when
            ``epicl_uncertainty=False``.
        kv_cache: EpICL only. If ``True``, the training rows pass through the network
            once at ``fit`` and the result is cached, so every prediction only runs the
            query rows. The cache uses device memory. Ignored when
            ``epicl_uncertainty=False``.

    Attributes:
        model_: The fitted model. A :class:`sdm.models.KumoTabular` with
            ``epicl_uncertainty=False`` and an ``epicl.KumoEpiRegressor`` otherwise. Set
            by ``fit``.
        feature_names_in_: Column names seen during ``fit``. With
            ``epicl_uncertainty=True`` it is ``None`` unless ``X`` was a ``DataFrame``.
            Set by ``fit``.
        n_features_in_: Number of features seen during ``fit``. Set by ``fit``.
        stypes_: Mapping from column name to the semantic type inferred by ``sdm``.
            Set by ``fit`` with ``epicl_uncertainty=False`` only.
        device_: Torch device string that the model uses. Set by ``fit`` with
            ``epicl_uncertainty=False`` only.

    Example:
        >>> import numpy as np
        >>> from mother.ml.models.m_kumo import KumoRegressorMother
        >>> X = np.random.rand(100, 4)
        >>> y = X[:, 0] + 0.1 * np.random.randn(100)
        >>> model = KumoRegressorMother(size="small", random_state=0)  # doctest: +SKIP
        >>> pred = model.fit(X, y).predict(X[:5])  # doctest: +SKIP
        >>> frame = model.predict_uncertainty(X[:5])  # doctest: +SKIP
    """

    def __init__(
        self,
        size: KumoSize = "small",
        num_estimators: int = 8,
        device: Optional[str] = None,
        pretrained: bool = True,
        random_state: Optional[int] = None,
        epicl_uncertainty: bool = False,
        latent: bool = False,
        n_draws: int = 32,
        rff: Optional[int] = None,
        shared_trunk: bool = True,
        kv_cache: bool = False,
    ) -> None:
        """Store the hyperparameters. No model is created or downloaded until ``fit``.

        See the class docstring for the meaning of each parameter.
        """
        _KumoHyperParams.__init__(self)
        self.size = size
        self.num_estimators = num_estimators
        self.device = device
        self.pretrained = pretrained
        self.random_state = random_state
        self.epicl_uncertainty = epicl_uncertainty
        self.latent = latent
        self.n_draws = n_draws
        self.rff = rff
        self.shared_trunk = shared_trunk
        self.kv_cache = kv_cache
        self._store_initial_params()

    def get_params(self, deep: bool = True) -> dict:
        """Return the hyperparameters from the parameter store.

        Mother keeps the hyperparameters in a parameter store and defines ``get_params``
        and ``set_params`` explicitly, so that scikit-learn tools such as ``clone`` can
        read them.

        Args:
            deep: Ignored. Present for scikit-learn compatibility.

        Returns:
            A dictionary with all constructor parameters, from ``size`` to ``kv_cache``.
        """
        return _KumoHyperParams.get_params(self, deep=deep)

    def set_params(self, **params: Any) -> Self:
        """Set hyperparameters on an unfitted regressor.

        The values are written to the parameter store and to the attributes of the same
        name. If the estimator is already fitted, an error is logged and nothing is
        changed.

        Args:
            **params: Hyperparameter names and their new values.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a constructor parameter.
        """
        return _KumoHyperParams.set_params(self, **params)

    def default_parameters(self, prefix: str = "") -> dict:
        """Return the default hyperparameter values for a hyperparameter search.

        Only the parameters that Mother searches or fixes by default are listed. The
        ``num_estimators`` and EpICL parameters are not part of the result.

        Args:
            prefix: Prefix for the keys of the result.

        Returns:
            A dictionary with ``size="small"``, ``device=None``, ``pretrained=True`` and
            ``random_state=None``, with ``prefix`` in front of each key.
        """
        return utils.add_prefix_to_dict_keys(
            {
                "size": "small",
                "device": None,
                "pretrained": True,
                "random_state": None,
            },
            prefix=prefix,
        )

    def _check_epicl_settings(self) -> None:
        """Check that the hyperparameters can be used with EpICL.

        Raises:
            ValueError: If ``pretrained`` is ``False``, if ``size`` is not ``"small"`` or
                ``"large"``, or if ``rff`` is not ``None`` and below ``1``.
        """
        if not self.pretrained:
            raise ValueError("epicl_uncertainty=True uses the released EpICL weights, so pretrained must stay True.")
        validate_epicl_size(self.size)
        validate_rff(self.rff)

    def _prepare_xy(self, X: Any, y: Any) -> tuple[Any, Any]:
        """Validate the training data for the EpICL path.

        Lists are converted to arrays and a 1-d list ``X`` becomes one column. A
        ``DataFrame`` or array is passed on as it is.

        Args:
            X: Training features of shape ``(n_samples, n_features)``.
            y: Training targets of shape ``(n_samples,)``.

        Returns:
            The features and targets, ready for ``KumoEpiRegressor.fit``.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like.
            ValueError: If ``X`` or ``y`` is empty or their lengths differ.
        """
        if isinstance(X, list):
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
        if isinstance(y, list):
            y = np.asarray(y)
        self._check_input_type(X, y)
        return X, y

    def fit(self, X: Any, y: Any) -> "KumoRegressorMother":
        """Cache the labelled rows as the in-context examples of Kumo Tabular.

        With ``epicl_uncertainty=False`` this fits plain Kumo Tabular. With
        ``epicl_uncertainty=True`` it fits an EpICL ``KumoEpiRegressor`` instead, which
        needs ``pretrained=True``, ``size`` of ``"small"`` or ``"large"``, and ``rff`` of
        ``None`` or at least ``1``. No weights are trained in either case.

        Args:
            X: Training features of shape ``(n_samples, n_features)``: a ``DataFrame``,
                an array or a list. Column names are kept for a ``DataFrame``.
            y: Numeric targets of shape ``(n_samples,)``.

        Returns:
            The fitted regressor.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like.
            ValueError: If ``X`` or ``y`` is empty, if their lengths differ, or if the EpICL
                settings are invalid.
            ExtrasDependencyImportError: If ``epicl_uncertainty=True`` and the ``epicl``
                package is not installed.
        """
        if not self.epicl_uncertainty:
            self._fit_kumo(X, y, task="regression")
            return self
        self._check_epicl_settings()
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

    @staticmethod
    def _select_quantiles(out: pd.DataFrame, quantiles: Sequence[float]) -> np.ndarray:
        """Pick the columns of Kumo's quantile table that match the requested levels.

        Args:
            out: Kumo regression output with quantile columns such as ``q250``.
            quantiles: Probability levels in ``(0, 1]``. They are rounded to the nearest
                thousandth.

        Returns:
            A ``float64`` array of shape ``(n_rows, len(quantiles))`` in the order of
            ``quantiles``.

        Raises:
            ValueError: If a level is not in ``(0, 1]``.
            KeyError: If a quantile column is missing from ``out``.
        """
        cols = [_quantile_column_name(q) for q in quantiles]
        missing = [c for c in cols if c not in out.columns]
        if missing:
            raise KeyError(f"Kumo regression output missing quantile columns {missing}.")
        return out[cols].to_numpy(dtype=np.float64)

    def _quantile_matrix(self, X: Any, quantiles: Sequence[float]) -> np.ndarray:
        """Predict the requested quantiles of the distribution with plain Kumo Tabular.

        Args:
            X: Query features of shape ``(n_samples, n_features)``.
            quantiles: Probability levels in ``(0, 1]``.

        Returns:
            A ``float64`` array of shape ``(n_samples, len(quantiles))``.

        Raises:
            NotFittedError: If the model was not fitted with plain Kumo Tabular. This
                includes models fitted with ``epicl_uncertainty=True``.
            ValueError: If a level is not in ``(0, 1]`` or ``X`` has the wrong number of
                features.
            KeyError: If a quantile column is missing from Kumo's output.
        """
        return self._select_quantiles(self._predict_table(X).to_pandas(), quantiles)

    def predict(self, X: Any) -> np.ndarray:
        """Mean of Kumo's predicted distribution, which is Kumo Tabular's standard point prediction.

        With ``epicl_uncertainty=False`` it is the average of the 999 quantiles
        Kumo returns. With ``epicl_uncertainty=True`` it is EpICL's mean of
        the same distribution (``KumoEpiRegressor.predict``).

        Args:
            X: Query features of shape ``(n_samples, n_features)``.

        Returns:
            A ``float64`` array of shape ``(n_samples,)`` with the predicted means.

        Raises:
            NotFittedError: If the regressor is not fitted.
            ValueError: If ``X`` does not have the number of features seen during ``fit``.
            KeyError: If Kumo's output lacks one of the 999 quantile columns.
        """
        if getattr(self, "epicl_uncertainty", False) and getattr(self, "_is_fitted", False):
            check_is_fitted(self, attributes=["model_"])
            return np.asarray(self.model_.predict(X), dtype=float).reshape(-1)
        return _mean_of_quantile_table(self._predict_table(X).to_pandas())

    def predict_mean_quantiles(self, X: Any, alphas: Optional[List[float]] = None) -> np.ndarray:
        """Quantiles of the posterior of E[y | x]. Requires ``epicl_uncertainty=True``.

        These describe what the model believes about the mean function, without the
        noise of a single label. Their spread is the knowledge uncertainty.

        Args:
            X: Query features of shape ``(n_samples, n_features)``.
            alphas: Probability levels. ``None`` uses ``[0.05, 0.5, 0.95]``.

        Returns:
            A ``float`` array of shape ``(n_samples, len(alphas))``.

        Raises:
            ValueError: If ``epicl_uncertainty=False``.
            NotFittedError: If the regressor is not fitted.
        """
        if not self.epicl_uncertainty:
            raise ValueError("predict_mean_quantiles requires epicl_uncertainty=True.")
        check_is_fitted(self, attributes=["model_"])
        levels = alphas if alphas is not None else [0.05, 0.5, 0.95]
        return np.asarray(self.model_.predict_mean_quantiles(X, alphas=levels), dtype=float)

    def acquisition_batch(self, X_pool: Any, batch_size: int, X_score: Any = None) -> np.ndarray:
        """Positions into ``X_pool`` chosen by integrated variance reduction.

        Requires ``epicl_uncertainty=True``. ``X_score`` is where the variance should
        fall. When it is omitted, the pool is scored against itself.

        The rows are chosen one by one, so that each new row reduces the variance at the
        scoring rows the most, given the rows that were already chosen.

        Args:
            X_pool: Candidate rows of shape ``(n_pool, n_features)``.
            batch_size: Number of rows to choose.
            X_score: Rows at which the variance should be reduced, of shape
                ``(n_score, n_features)``. ``None`` uses ``X_pool``.

        Returns:
            An integer array of shape ``(batch_size,)`` with positions into ``X_pool``
            (not index labels), in the order in which the rows were chosen.

        Raises:
            ValueError: If ``epicl_uncertainty=False``, if ``batch_size`` is below ``1``
                or above the number of pool rows, or if the joint covariance over the pool
                and scoring rows would need more than about 2 GB.
            NotFittedError: If the regressor is not fitted.
        """
        if not self.epicl_uncertainty:
            raise ValueError("acquisition_batch requires epicl_uncertainty=True.")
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

    def _predict_uncertainty_epicl(
        self,
        X: Any,
        return_quantiles: bool,
        quantiles: Optional[List[float]],
        uncertainty_for_opt: bool,
    ) -> Union[pd.DataFrame, np.ndarray, tuple]:
        """Predict the mean and the uncertainty with the fitted EpICL model.

        Args:
            X: Query features of shape ``(n_samples, n_features)``.
            return_quantiles: Also return the quantile matrix.
            quantiles: Extra probability levels. ``0.25``, ``0.5`` and ``0.75`` are always
                included, and the levels are sorted.
            uncertainty_for_opt: Return only the knowledge uncertainty. This takes
                precedence over ``return_quantiles``.

        Returns:
            A ``DataFrame`` with the columns ``pred``, ``mean_predictions``,
            ``knowledge_uncertainty``, ``data_uncertainty`` and ``total_uncertainty``. Here
            ``pred`` and ``mean_predictions`` are both the mean. The index is the index of
            ``X`` for a ``DataFrame``. With ``return_quantiles=True`` it is a tuple of the
            frame and the quantile matrix of shape ``(n_samples, n_levels)``. With
            ``uncertainty_for_opt=True`` it is a 1-d ``float`` array of the knowledge
            uncertainty.
        """
        quantiles_list: list[float] = list(quantiles) if quantiles is not None else []
        for level in DEFAULT_QUANTILES:
            if level not in quantiles_list:
                quantiles_list.append(level)
        quantiles_list = sorted(quantiles_list)
        matrix = np.asarray(self.model_.predict_quantiles(X, alphas=quantiles_list), dtype=float)
        knowledge = np.asarray(self.model_.predict_epistemic(X), dtype=float).reshape(-1)
        data = np.asarray(self.model_.predict_aleatoric(X), dtype=float).reshape(-1)
        total = np.asarray(self.model_.predict_std(X), dtype=float).reshape(-1)
        mean = np.asarray(self.model_.predict(X), dtype=float).reshape(-1)
        output = uncertainty_frame(mean, knowledge, data, total, index=row_index(X), mean=mean)
        if uncertainty_for_opt:
            return np.asarray(output["knowledge_uncertainty"], dtype=float)
        if return_quantiles:
            return output, matrix
        return output

    def predict_uncertainty(
        self,
        X: Any,
        return_quantiles: bool = False,
        quantiles: Optional[List[float]] = None,
        uncertainty_for_opt: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, np.ndarray, tuple]:
        """Return the mean prediction plus uncertainty.

        ``pred`` is always the mean of Kumo's predicted distribution. The
        other columns depend on ``epicl_uncertainty``, as on CatBoost
        (quantile regression or ``RMSEWithUncertainty`` via ``data_uncertainty``):

        - ``epicl_uncertainty=False`` (the default): ``total_uncertainty`` is
          the interquartile range. ``mean_predictions`` and the knowledge /
          data columns stay empty.
        - ``epicl_uncertainty=True``: EpICL fills ``mean_predictions`` (the
          same mean as ``pred``), ``knowledge_uncertainty`` (sigma_e),
          ``data_uncertainty`` (sigma_a) and ``total_uncertainty`` (sigma_t),
          with sigma_e^2 + sigma_a^2 = sigma_t^2.

        ``return_quantiles=True`` returns ``(frame, quantile_matrix)`` in
        either mode. ``uncertainty_for_opt=True`` returns one column and does
        not also return that matrix: the interquartile range by default,
        sigma_e when ``epicl_uncertainty=True``.

        Args:
            X: Query features of shape ``(n_samples, n_features)``.
            return_quantiles: Also return the quantile matrix.
            quantiles: Extra probability levels in ``(0, 1]``, rounded to the nearest
                thousandth. ``0.25``, ``0.5`` and ``0.75`` are always included, and the
                levels are sorted.
            uncertainty_for_opt: Return one uncertainty value per row as a 1-d array
                instead of the frame. This takes precedence over ``return_quantiles``.
            **kwargs: Accepted for compatibility with other Mother models. Ignored.

        Returns:
            A ``DataFrame`` with the columns ``pred``, ``mean_predictions``,
            ``knowledge_uncertainty``, ``data_uncertainty`` and ``total_uncertainty``. Its
            index is the index of ``X`` if ``X`` is a ``DataFrame``. Columns that are
            not available hold ``None``. With ``return_quantiles=True`` the result is a
            tuple of the frame and the quantile matrix of shape
            ``(n_samples, n_levels)``, with one column per requested level in ascending
            order. With ``uncertainty_for_opt=True`` it is a 1-d ``float`` array.

        Raises:
            NotFittedError: If the regressor is not fitted.
            ValueError: If a quantile level is not in ``(0, 1]`` or ``X`` has the wrong
                number of features.
            KeyError: If Kumo's output lacks a requested quantile column.
        """
        check_is_fitted(self)
        if self.epicl_uncertainty:
            return self._predict_uncertainty_epicl(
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
        q75_idx = quantiles_list.index(0.75)

        table = self._predict_table(X).to_pandas()
        pred_res = self._select_quantiles(table, quantiles_list)
        index = X.index if isinstance(X, pd.DataFrame) else None
        output = pd.DataFrame(
            {
                "pred": _mean_of_quantile_table(table),
                "mean_predictions": None,
                "knowledge_uncertainty": None,
                "data_uncertainty": None,
                "total_uncertainty": pred_res[:, q75_idx] - pred_res[:, q25_idx],
            },
            index=index,
        )

        if uncertainty_for_opt:
            return np.asarray(output["total_uncertainty"], dtype=float)
        if return_quantiles:
            return output, pred_res
        return output


class KumoEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Transformer that extracts Kumo Tabular row embeddings.

    Hooks the ``row_embedding`` module of the underlying Kumo network and
    returns its per-row output. This is the row representation that Kumo
    feeds into its in-context predictor, so it encodes the row's cells and
    the table context the model was fitted on. With the default ``small``
    checkpoint it has 512 dimensions.

    ``predict`` replays the cached context, so the hook only sees the query
    rows. The tensors captured for the randomized table views
    (``num_estimators``) and the ECOC members of a multiclass problem are
    averaged into one vector per row.

    EpICL is supported too. With ``epicl_uncertainty=True`` the regressor runs
    Kumo's own network as its trunk, with the same ``row_embedding`` weights,
    so the transformer reads the embedding from that pass instead. It needs
    ``shared_trunk=True`` (the default) and works with or without
    ``kv_cache``.

    For training data, k-fold cross-validation generates out-of-fold
    embeddings, because a row's embedding depends on the context it was
    fitted with. For new data, a single model fitted on all training samples
    generates the embeddings.

    If fewer training samples than ``n_folds`` are given, ``fit`` logs a warning
    and falls back to a single model without k-fold.

    Args:
        model_type: Whether to use a :class:`KumoClassifierMother` (``"classification"``)
            or a :class:`KumoRegressorMother` (``"regression"``) as the underlying
            model. When a fitted ``model`` is provided, this is replaced by the type of
            that model.
        n_folds: Number of folds for generating the training embeddings.
        use_kfold: Whether to use k-fold cross-validation for the training embeddings.
            If ``False``, one model is fitted on all data and its embeddings for
            the training rows are stored. Those rows are part of the model's own
            context, so this leaks the target into the training embeddings.
        random_state: Seed for the k-fold split and for the Kumo estimators. It is used
            as ``random_state`` of the estimators unless ``random_state`` is also in
            ``kwargs``.
        embedding_column_name: Name or prefix of the output columns.
        return_separate_columns: If ``True``, each dimension is its own column
            (``kumoembedding_0``, ``kumoembedding_1``, ... for the default name). If
            ``False``, each row's vector is stored as one object in a single column.
        model: A fitted Kumo estimator. It is used as-is and k-fold fitting is
            skipped. Cannot be combined with ``use_kfold=True``, so pass
            ``use_kfold=False`` with it. A regressor with ``epicl_uncertainty=True`` is
            accepted (see the note on EpICL above).
        **kwargs: Keyword arguments forwarded to :class:`KumoClassifierMother` or
            :class:`KumoRegressorMother` when new estimators are created, for
            example ``size`` or ``num_estimators``.

    Attributes:
        model: The fitted estimator used to embed new data. ``None`` before ``fit``
            unless a fitted model was passed in.
        train_embeddings_: Array of shape ``(n_samples, embedding_dim)`` with the
            out-of-fold embeddings of the training samples (or, with
            ``use_kfold=False``, the embeddings from the model fitted on all data).
            Set by ``fit``.
        input_features_: Column names seen during ``fit``. ``None`` for NumPy input.
            Set by ``fit``.
        train_index_: Row index of the training ``DataFrame``. ``None`` for NumPy
            input. Set by ``fit``.

    Example:
        >>> import pandas as pd
        >>> from mother.ml.models.m_kumo import KumoEmbeddingTransformer
        >>> X = pd.DataFrame({"f1": [0.1, 0.2, 0.9, 1.0], "f2": [1.0, 0.9, 0.2, 0.1]})
        >>> y = pd.Series([0, 0, 1, 1])
        >>> emb = KumoEmbeddingTransformer(model_type="classification", n_folds=2)  # doctest: +SKIP
        >>> X_emb_train = emb.fit_transform(X, y)  # doctest: +SKIP
        >>> X_emb_test = emb.transform(X.iloc[:2])  # doctest: +SKIP
    """

    _EXPLICIT_PARAMS = (
        "model_type",
        "n_folds",
        "use_kfold",
        "random_state",
        "embedding_column_name",
        "return_separate_columns",
        "model",
    )

    def __init__(
        self,
        model_type: Literal["classification", "regression"] = "classification",
        n_folds: int = 5,
        use_kfold: bool = True,
        random_state: Optional[int] = None,
        embedding_column_name: str = "kumoembedding",
        return_separate_columns: bool = True,
        model: Optional[Union[KumoClassifierMother, KumoRegressorMother]] = None,
        **kwargs: Any,
    ) -> None:
        """Store the parameters and check that they are consistent.

        See the class docstring for the meaning of each parameter. No model is created
        until ``fit``.

        Raises:
            TypeError: If ``model`` is not a ``KumoClassifierMother`` or a
                ``KumoRegressorMother``.
            ValueError: If a ``model`` is given together with ``use_kfold=True``, or if
                ``epicl_uncertainty=True`` is passed for classification.
        """
        self.model_type = model_type
        self.n_folds = n_folds
        self.use_kfold = use_kfold
        self.random_state = random_state
        self.embedding_column_name = embedding_column_name
        self.return_separate_columns = return_separate_columns
        self.kwargs: Dict[str, Any] = kwargs
        self.model = model
        self.pre_fitted: bool = model is not None

        # Populated during fit
        self.input_features_: Optional[List[str]] = None
        self.train_embeddings_: Optional[np.ndarray] = None
        self.train_index_: Optional[pd.Index] = None
        self._embedding_dim: Optional[int] = None

        self._validate_settings()

    def _validate_settings(self) -> None:
        """Check the invariants shared by ``__init__`` and ``set_params``."""
        self.pre_fitted = self.model is not None
        if self.pre_fitted:
            if isinstance(self.model, KumoClassifierMother):
                self.model_type = "classification"
            elif isinstance(self.model, KumoRegressorMother):
                self.model_type = "regression"
            else:
                raise TypeError(
                    f"Unsupported model type: {type(self.model)}. Expected KumoClassifierMother or KumoRegressorMother."
                )
            if self.use_kfold:
                raise ValueError(
                    "Cannot use k-fold fitting when a pre-fitted model is already given. "
                    "Set either use_kfold=False or model=None."
                )
        if self.kwargs.get("epicl_uncertainty") and self.model_type == "classification":
            raise ValueError("epicl_uncertainty=True is only available for regression.")

    def get_params(self, deep: bool = True) -> dict:  # noqa: ARG002
        """Return the constructor parameters, including the forwarded ``**kwargs``.

        The method is explicit because the keyword arguments in ``**kwargs`` cannot be
        found from the ``__init__`` signature. Returning them lets scikit-learn tools such
        as ``clone`` rebuild the transformer with the same Kumo settings.

        Args:
            deep: Ignored. Present for scikit-learn compatibility.

        Returns:
            A dictionary with the explicit parameters (``model_type`` to ``model``) and
            every forwarded keyword argument.
        """
        params = {name: getattr(self, name) for name in self._EXPLICIT_PARAMS}
        params.update(self.kwargs)
        return params

    def set_params(self, **params: Any) -> Self:
        """Set parameters and check that the new settings are consistent.

        Names of explicit constructor parameters are set as attributes. Any other name
        is stored in the keyword arguments that are forwarded to the Kumo estimators, and
        is not checked until an estimator is created.

        Args:
            **params: Parameter names and their new values.

        Returns:
            The transformer itself.

        Raises:
            TypeError: If ``model`` is not a ``KumoClassifierMother`` or a
                ``KumoRegressorMother``.
            ValueError: If the settings are inconsistent, for example a ``model`` together
                with ``use_kfold=True``.
        """
        for key, value in params.items():
            if key in self._EXPLICIT_PARAMS:
                setattr(self, key, value)
            else:
                self.kwargs[key] = value
        self._validate_settings()
        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _make_estimator(self) -> Union[KumoClassifierMother, KumoRegressorMother]:
        """Instantiate a new Kumo estimator with the configured parameters."""
        kwargs = dict(self.kwargs)
        if self.random_state is not None:
            kwargs.setdefault("random_state", self.random_state)

        if self.model_type == "classification":
            return KumoClassifierMother(**kwargs)
        if self.model_type == "regression":
            return KumoRegressorMother(**kwargs)
        raise ValueError(f"Invalid model_type '{self.model_type}'. Use 'classification' or 'regression'.")

    def _extract_representations(
        self,
        fitted_estimator: Union[KumoClassifierMother, KumoRegressorMother],
        X_test: Union[np.ndarray, pd.DataFrame],
    ) -> np.ndarray:
        """Extract per-row embeddings with a forward hook on ``row_embedding``.

        Kumo has no public API for its row representation, so a PyTorch forward
        hook captures the output of ``row_embedding`` during one ``predict`` /
        ``predict_proba`` call and is removed right after.

        Args:
            fitted_estimator: A fitted Kumo estimator. An EpICL regressor
                (``epicl_uncertainty=True``) is handed to
                :meth:`_extract_epicl_representations`.
            X_test: Samples to embed, of shape ``(n_test_samples, n_features)``.

        Returns:
            Array of shape ``(n_test_samples, embedding_dim)`` with row embeddings averaged
            over the estimators and ECOC members.

        Raises:
            NotFittedError: If ``fitted_estimator`` is not fitted.
            TypeError: If the estimator type does not match ``model_type``.
            RuntimeError: If ``row_embedding`` was not called, or its output has an
                unexpected shape.
        """
        check_is_fitted(fitted_estimator, attributes=["model_"])

        is_classifier = isinstance(fitted_estimator, KumoClassifierMother)
        if is_classifier != (self.model_type == "classification"):
            raise TypeError(f"model_type='{self.model_type}' does not match {type(fitted_estimator).__name__}.")
        if getattr(fitted_estimator, "epicl_uncertainty", False):
            return self._extract_epicl_representations(fitted_estimator, X_test)

        # ``KumoTabular.models`` is a ModuleDict keyed by the ``Task`` string values.
        task = "classification" if is_classifier else "regression"
        row_embedding = fitted_estimator.model_.models[task].row_embedding

        captured: List[np.ndarray] = []

        def _hook(module: Any, input: Any, output: Any) -> None:
            """Store the output of one ``row_embedding`` forward call.

            Args:
                module: The hooked ``row_embedding`` module. Not used.
                input: Positional inputs of the forward call. Not used.
                output: The row embeddings of this call. They are detached, cast to
                    ``float32``, moved to the CPU and appended to ``captured`` as a NumPy array.
            """
            captured.append(output.detach().float().cpu().numpy())

        hook = row_embedding.register_forward_hook(_hook)
        try:
            if isinstance(fitted_estimator, KumoClassifierMother):
                fitted_estimator.predict_proba(X_test)
            else:
                fitted_estimator.predict(X_test)
        finally:
            hook.remove()

        n_test = int(np.shape(X_test)[0])
        if not captured:
            raise RuntimeError("Kumo did not call row_embedding during prediction, so no embeddings were captured.")

        # Each tensor is [..., R, D] with R the query rows. The leading dimensions are the
        # estimators / ECOC members batched together, or nothing when they run one by one.
        blocks: List[np.ndarray] = []
        for tensor in captured:
            if tensor.ndim < 2 or tensor.shape[-2] != n_test:
                raise RuntimeError(
                    f"Expected row_embedding output with {n_test} query rows, got shape {tensor.shape}. "
                    "The installed structured-data-models version may have changed its prediction path."
                )
            blocks.append(tensor.reshape(-1, n_test, tensor.shape[-1]))
        return np.concatenate(blocks, axis=0).mean(axis=0)

    @staticmethod
    def _extract_epicl_representations(fitted_estimator: KumoRegressorMother, X_test: Any) -> np.ndarray:
        """Row embeddings of a fitted ``epicl_uncertainty=True`` regressor.

        EpICL runs Kumo's own network as its frozen trunk. Its ``row_embedding``
        has the same weights as plain Kumo's, and the views come from Kumo's own
        recipe, so the hook reads the same representation. The pass differs in
        layout, so it is sliced here:

        - Without ``kv_cache`` each estimator embeds the context rows, the
          query rows and a copy of the context rows (``n + T + n`` rows). The
          query rows are the middle block.
        - With ``kv_cache`` the context is cached at ``fit`` and the pass only
          embeds the query rows.
        - Queries run in blocks of ``query_batch_size``, and the blocks loop
          outside the estimators.

        On a small regression table, the query embeddings agreed with plain
        Kumo's (cosine 0.96 to 0.998), as much as two plain Kumo fits with
        different seeds agree with each other. With ``kv_cache`` they were
        identical. It reads private attributes of ``epicl`` (``_net``, ``views_``,
        ``_cache``), so it checks the layout and raises ``RuntimeError`` rather
        than return vectors it cannot place. ``shared_trunk=False`` is
        refused: Kumo then also runs a second, whole pass, and its hook calls
        would be mixed in.

        Args:
            fitted_estimator: A fitted regressor with ``epicl_uncertainty=True``.
            X_test: Samples to embed, of shape ``(n_test_samples, n_features)``.

        Returns:
            Array of shape ``(n_test_samples, embedding_dim)`` with the query-row embeddings
            averaged over the estimators.

        Raises:
            RuntimeError: If the installed ``epicl`` does not expose the attributes
                that are needed, or if the captured embeddings do not have the expected
                layout.
            ValueError: If the model was fitted with ``shared_trunk=False``.
        """
        model = fitted_estimator.model_
        try:
            row_embedding = model._net().net.row_embedding
            view_rows = [int(xc.shape[0]) for xc in model.views_.xc]
            block_size = int(model.query_batch_size)
            shared = bool(model.fit_["shared"])
        except AttributeError as exc:
            raise RuntimeError(
                "The installed epicl version does not expose what the Kumo embedding hook needs. "
                "Use epicl_uncertainty=False for embeddings."
            ) from exc
        if not shared:
            raise ValueError("Kumo row embeddings from an EpICL model need shared_trunk=True.")

        captured: List[np.ndarray] = []

        def _hook(module: Any, input: Any, output: Any) -> None:
            """Store the output of one ``row_embedding`` forward call.

            Args:
                module: The hooked ``row_embedding`` module. Not used.
                input: Positional inputs of the forward call. Not used.
                output: The row embeddings of this call. They are detached, cast to
                    ``float32``, moved to the CPU and appended to ``captured`` as a NumPy array.
            """
            captured.append(output.detach().float().cpu().numpy())

        hook = row_embedding.register_forward_hook(_hook)
        try:
            # EpICL keeps its last prediction. Drop it, or a repeated call would not run the network.
            model._cache = None
            model.predict(X_test)
        finally:
            hook.remove()

        n_test = int(np.shape(X_test)[0])
        sizes = [min(block_size, n_test - start) for start in range(0, n_test, block_size)]
        if len(captured) != len(sizes) * len(view_rows):
            raise RuntimeError(
                f"Expected {len(sizes) * len(view_rows)} row_embedding calls ({len(sizes)} query blocks x "
                f"{len(view_rows)} estimators), got {len(captured)}."
            )

        per_view: List[List[np.ndarray]] = [[] for _ in view_rows]
        tensors = iter(captured)
        for size in sizes:
            for view, n_context in enumerate(view_rows):
                tensor = next(tensors)
                rows, dim = tensor.shape[-2], tensor.shape[-1]
                tensor = tensor.reshape(-1, rows, dim)
                if rows == size:
                    queries = tensor
                elif rows == n_context + size + n_context:
                    queries = tensor[:, n_context : n_context + size]
                else:
                    raise RuntimeError(
                        f"Unexpected row_embedding output with {rows} rows for {size} query rows and "
                        f"{n_context} context rows."
                    )
                per_view[view].append(queries.mean(axis=0))
        return np.mean([np.concatenate(chunks, axis=0) for chunks in per_view], axis=0)

    @staticmethod
    def _to_array(X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Convert features to a NumPy array.

        Args:
            X: Features as a ``DataFrame`` or array-like.

        Returns:
            The values of ``X`` as an ``ndarray``.
        """
        return X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)

    @staticmethod
    def _to_array_y(y: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """Convert targets to a NumPy array.

        Args:
            y: Targets as a ``Series`` or array-like.

        Returns:
            The values of ``y`` as an ``ndarray``.
        """
        return y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)

    # ------------------------------------------------------------------
    # sklearn API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> "KumoEmbeddingTransformer":
        """Fit the transformer and compute the training embeddings.

        With ``use_kfold=True``, the embeddings of each fold come from a model fitted on
        the other folds, and a final model on all data is stored for ``transform``. With
        a fitted ``model``, it is used as it is and not refitted.

        Args:
            X: Training data of shape ``(n_samples, n_features)``. For a ``DataFrame``
                the column names are remembered and ``transform`` selects them again.
            y: Target values of shape ``(n_samples,)``. Kumo needs them as in-context
                examples. ``None`` raises an error, even though the signature has a
                default, and it is also required when a fitted ``model`` is given.
            groups: Group labels of shape ``(n_samples,)`` for group-aware k-fold
                splitting, or ``None``. Classification uses
                :class:`~sklearn.model_selection.StratifiedGroupKFold`, regression
                :class:`~sklearn.model_selection.GroupKFold`. The number of folds is
                reduced to the number of groups if that is smaller.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If ``y`` is ``None``, or if k-fold is used and ``groups`` has fewer
                than 2 unique groups.
            RuntimeError: If the Kumo embeddings could not be captured.
        """
        if y is None:
            raise ValueError("Kumo requires target values (y) for fitting.")

        X_df = X if isinstance(X, pd.DataFrame) else None
        self.train_index_ = X_df.index if X_df is not None else None
        self.input_features_ = X_df.columns.tolist() if X_df is not None else None

        X_arr = self._to_array(X)
        y_arr = self._to_array_y(y)
        groups_arr: Optional[np.ndarray] = np.asarray(groups) if groups is not None else None

        if self.pre_fitted:
            if self.model is None:
                raise RuntimeError("Internal error: pre_fitted=True but model is None.")
            module_logger.info("A pre-fitted model was provided. Extracting training embeddings without refitting.")
            self.train_embeddings_ = self._extract_representations(self.model, X)

        elif self.use_kfold and X_arr.shape[0] >= self.n_folds:
            module_logger.info("Fitting Kumo with %d-fold cross-validation.", self.n_folds)
            embedding_chunks: List[Tuple[int, np.ndarray]] = []
            for train_idx, val_idx in self._build_fold_iterator(X_arr, y_arr, groups_arr):
                fold_est = self._make_estimator()
                X_train_fold = X_df.iloc[train_idx] if X_df is not None else X_arr[train_idx]
                X_val_fold = X_df.iloc[val_idx] if X_df is not None else X_arr[val_idx]
                fold_est.fit(X_train_fold, y_arr[train_idx])

                # Embed the validation split with the model that never saw it.
                val_repr = self._extract_representations(fold_est, X_val_fold)
                for orig_idx, emb in zip(val_idx, val_repr):
                    embedding_chunks.append((int(orig_idx), emb))

            embedding_chunks.sort(key=lambda chunk: chunk[0])
            self.train_embeddings_ = np.stack([emb for _, emb in embedding_chunks], axis=0)

            module_logger.info("Fitting main Kumo model on full training data.")
            self.model = self._make_estimator()
            self.model.fit(X, y_arr)

        else:
            if self.use_kfold:
                module_logger.warning(
                    "Number of samples (%d) is less than n_folds (%d). Falling back to a single model without k-fold.",
                    X_arr.shape[0],
                    self.n_folds,
                )
            self.model = self._make_estimator()
            self.model.fit(X, y_arr)
            # No out-of-fold split: the rows are part of the model's own context (target leakage).
            self.train_embeddings_ = self._extract_representations(self.model, X)

        self._embedding_dim = self.train_embeddings_.shape[1]
        return self

    def _build_fold_iterator(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray],
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Return a k-fold iterator for the task and group settings."""
        if groups is None:
            if self.model_type == "classification":
                return StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state).split(X, y)
            return KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state).split(X)

        n_groups = len(np.unique(groups))
        n_splits = min(self.n_folds, n_groups)
        if n_splits < 2:
            raise ValueError(
                f"At least 2 groups are required for group-aware k-fold splitting. Found {n_groups} unique group(s)."
            )
        if self.model_type == "classification":
            return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state).split(
                X, y, groups=groups
            )
        return GroupKFold(n_splits=n_splits).split(X, y, groups=groups)

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> pd.DataFrame:
        """Embed samples with the fitted Kumo model.

        Args:
            X: Samples to embed, of shape ``(n_samples, n_features)``. If ``fit`` saw a
                ``DataFrame`` and ``X`` is one too, its columns are selected and ordered
                like the training columns, and other columns are dropped.

        Returns:
            A ``DataFrame`` that keeps the index of ``X`` if ``X`` is a ``DataFrame``.

            * ``return_separate_columns=True``: shape ``(n_samples, embedding_dim)``
              with columns ``{embedding_column_name}_0`` ...
              ``{embedding_column_name}_{d-1}``, for example ``kumoembedding_0``.
            * ``return_separate_columns=False``: shape ``(n_samples, 1)`` with one
              column ``embedding_column_name`` holding 1-D arrays.

        Raises:
            NotFittedError: If the transformer is not fitted.
            ValueError: If ``X`` is a ``DataFrame`` that lacks a column seen during
                ``fit``.
            RuntimeError: If the Kumo embeddings could not be captured.
        """
        if self.model is None:
            raise NotFittedError("The model must be fitted before calling transform. Call fit() first.")
        check_is_fitted(self, "model")

        index = X.index if isinstance(X, pd.DataFrame) else None
        if self.input_features_ is not None and isinstance(X, pd.DataFrame):
            missing = set(self.input_features_) - set(X.columns)
            if missing:
                raise ValueError(f"Features {missing} seen during training are missing from X.")
            X = X[self.input_features_]

        return self._to_dataframe(self._extract_representations(self.model, X), index)

    def fit_transform(  # type: ignore[override]
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> pd.DataFrame:
        """Fit and return the training embeddings (out-of-fold when ``use_kfold=True``).

        Args:
            X: Training data of shape ``(n_samples, n_features)``.
            y: Target values of shape ``(n_samples,)``.
            groups: Group labels of shape ``(n_samples,)`` for group-aware k-fold
                splitting, or ``None``. See :meth:`fit`.

        Returns:
            A ``DataFrame`` of shape ``(n_samples, embedding_dim)``, or ``(n_samples, 1)``
            if ``return_separate_columns=False``, with the index of ``X`` if it was a
            ``DataFrame``. The column layout is the same as in :meth:`transform`.

        Raises:
            ValueError: If ``y`` is ``None``, or if k-fold is used and ``groups`` has fewer
                than 2 unique groups.
            RuntimeError: If the Kumo embeddings could not be captured.
        """
        self.fit(X, y, groups)
        if self.train_embeddings_ is None:
            raise RuntimeError("train_embeddings_ was not computed during fit.")
        return self._to_dataframe(self.train_embeddings_, self.train_index_)

    def get_feature_names_out(self) -> np.ndarray:
        """Return the output column names matching :meth:`transform`.

        Returns:
            An array of ``embedding_dim`` names ``{embedding_column_name}_{i}`` if
            ``return_separate_columns=True``. Otherwise an array with the single name
            ``embedding_column_name``.

        Raises:
            NotFittedError: If the transformer is not fitted.
        """
        if self._embedding_dim is None:
            raise NotFittedError("Transformer has not been fitted yet.")
        check_is_fitted(self, "model")
        if self.return_separate_columns:
            return np.array([f"{self.embedding_column_name}_{i}" for i in range(self._embedding_dim)])
        return np.array([self.embedding_column_name])

    def _to_dataframe(self, embeddings: np.ndarray, index: Optional[pd.Index]) -> pd.DataFrame:
        """Format an embedding matrix as the output ``DataFrame``.

        Args:
            embeddings: Embeddings of shape ``(n_samples, embedding_dim)``.
            index: Row index of the result, or ``None`` for a default index.

        Returns:
            With ``return_separate_columns=True``, one column per dimension named
            ``{embedding_column_name}_{i}``. Otherwise a single column
            ``embedding_column_name`` with one 1-D array per row.
        """
        if self.return_separate_columns:
            cols = [f"{self.embedding_column_name}_{i}" for i in range(embeddings.shape[1])]
            return pd.DataFrame(embeddings, columns=cols, index=index)
        return pd.DataFrame({self.embedding_column_name: list(embeddings)}, index=index)
