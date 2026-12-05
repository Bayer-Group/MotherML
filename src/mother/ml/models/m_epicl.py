"""Mother wrapper for EpICL's own regressor.

``EpICLRegressorMother`` is the model to use when the joint law itself is the
point. For Kumo's or TabICL's marginals plus EpICL's split, use
``KumoRegressorMother(epistemic=True)`` or
``TabICLRegressorMother(epistemic=True)`` instead.

Install with ``uv sync --extra epicl`` or ``pip install 'mother-ml[epicl]'``.
The first ``fit`` downloads weights from ``PotoSacho/epicl`` (about 0.13 GB
for ``size="small"``, about 1 GB for ``"large"``). The code is BSD-3-Clause.
The weights contain NVIDIA Kumo-Tabular weights and are under the OpenMDW-1.1
licence. Mother does not redistribute them.

Nothing on the user's table is tuned. ``size``, ``n_estimators`` and ``rff``
are runtime choices.
"""

from __future__ import annotations

from typing import Any, List, Literal, Optional, Union

import numpy as np
import pandas as pd
from optuna.trial import FixedTrial, Trial
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils
from mother.ml.models._epicl import (
    make_epicl,
    row_index,
    select_batch,
    uncertainty_frame,
    validate_epicl_size,
    validate_rff,
)

EpICLSize = Literal["small", "large"]


class EpICLRegressorMother(RegressorMixin, AbstractMotherPipeline, BaseEstimator):
    """EpICL's own marginals, joint law and epistemic / aleatoric split.

    ``predict`` is the predictive mean. ``predict_uncertainty`` fills
    ``knowledge_uncertainty`` with sigma_e, ``data_uncertainty`` with sigma_a
    and ``total_uncertainty`` with sigma_t. ``uncertainty_for_opt=True``
    returns sigma_e. ``acquisition_batch`` picks a batch by integrated
    variance reduction.

    Parameters
    ----------
    size : {"small", "large"}, default "small"
        Trunk size. The package default is ``"large"``. Mother defaults to
        ``"small"`` until the runtime on our tables is known.
    n_estimators : int or None, default None
        Ensemble size. ``None`` uses 8 for a small model and 16 for a large one.
    latent : bool, default False
        Mix several processes, one per latent draw.
    n_draws : int, default 32
        Latent draws. Ignored by the plain model except for the memory check
        on a joint covariance, which counts one draw when ``latent`` is False.
    rff : int or None, default None
        Random Fourier features. ``None`` keeps the exact kernel.
    kv_cache : bool, default False
        Cache the training rows at ``fit`` so later predictions run the query
        rows only.
    device : str or None, default None
        Torch device. ``None`` selects CUDA when it is available, else CPU.
    weights : str or None, default None
        Local weight folder or Hugging Face repository. ``None`` downloads
        the release.
    random_state : int, default 0
        Seed of the ensemble views, the latent draws and joint samples.
        ``0`` matches the paper.
    """

    def __init__(
        self,
        size: EpICLSize = "small",
        n_estimators: Optional[int] = None,
        latent: bool = False,
        n_draws: int = 32,
        rff: Optional[int] = None,
        kv_cache: bool = False,
        device: Optional[str] = None,
        weights: Optional[str] = None,
        random_state: int = 0,
    ) -> None:
        self.size = size
        self.n_estimators = n_estimators
        self.latent = latent
        self.n_draws = n_draws
        self.rff = rff
        self.kv_cache = kv_cache
        self.device = device
        self.weights = weights
        self.random_state = random_state
        self._is_fitted = False

    def get_params(self, deep: bool = True) -> dict:
        return {
            "size": self.size,
            "n_estimators": self.n_estimators,
            "latent": self.latent,
            "n_draws": self.n_draws,
            "rff": self.rff,
            "kv_cache": self.kv_cache,
            "device": self.device,
            "weights": self.weights,
            "random_state": self.random_state,
        }

    def set_params(self, **params) -> "EpICLRegressorMother":
        if self._is_fitted:
            return self
        known = self.get_params()
        for key, value in params.items():
            if key not in known:
                raise ValueError(f"Unknown parameter '{key}'")
            setattr(self, key, value)
        return self

    def get_hyperparameter_space(self, X, y, trial: Union[Trial, FixedTrial], prefix: str = "") -> dict:
        return {}

    def default_parameters(self, prefix: str = "") -> dict:
        return utils.add_prefix_to_dict_keys(
            {
                "size": "small",
                "n_estimators": None,
                "latent": False,
                "n_draws": 32,
                "rff": None,
                "kv_cache": False,
                "device": None,
                "weights": None,
                "random_state": 0,
            },
            prefix=prefix,
        )

    def fit(self, X, y) -> "EpICLRegressorMother":
        validate_epicl_size(self.size)
        validate_rff(self.rff)
        model = make_epicl(
            {
                "size": self.size,
                "latent": bool(self.latent),
                "n_estimators": self.n_estimators,
                "n_draws": int(self.n_draws),
                "rff": None if self.rff is None else int(self.rff),
                "kv_cache": bool(self.kv_cache),
                "device": self.device,
                "weights": self.weights,
                "random_state": int(self.random_state),
            }
        )
        model.fit(X, y)
        self.model_ = model
        self._is_fitted = True
        return self

    def predict(self, X) -> np.ndarray:
        check_is_fitted(self, attributes=["model_"])
        return np.asarray(self.model_.predict(X), dtype=float).reshape(-1)

    def predict_mean_quantiles(self, X, alphas: Optional[List[float]] = None) -> np.ndarray:
        """Quantiles of the posterior of E[y | x], not of a new label."""
        check_is_fitted(self, attributes=["model_"])
        levels = alphas if alphas is not None else [0.05, 0.5, 0.95]
        return np.asarray(self.model_.predict_mean_quantiles(X, alphas=levels), dtype=float)

    def predict_uncertainty(
        self,
        X,
        return_quantiles: bool = False,
        quantiles: Optional[List[float]] = None,
        uncertainty_for_opt: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, pd.Series, tuple]:
        """Predictive mean, the sigma_e / sigma_a split, and optional quantiles.

        This estimator always has the split (there is no quantile-only mode).
        ``return_quantiles=True`` still returns ``(frame, quantile_matrix)``,
        the quantiles of a new label. ``predict_mean_quantiles`` is the
        posterior of the mean and is not substituted for ``total_uncertainty``.
        ``uncertainty_for_opt=True`` returns sigma_e and does not also return
        the quantile matrix.
        """
        check_is_fitted(self, attributes=["model_"])
        del kwargs
        knowledge = np.asarray(self.model_.predict_epistemic(X), dtype=float).reshape(-1)
        data = np.asarray(self.model_.predict_aleatoric(X), dtype=float).reshape(-1)
        total = np.asarray(self.model_.predict_std(X), dtype=float).reshape(-1)
        output = uncertainty_frame(self.predict(X), knowledge, data, total, index=row_index(X))
        if uncertainty_for_opt:
            return output["knowledge_uncertainty"]
        if return_quantiles:
            levels = list(quantiles) if quantiles is not None else [0.25, 0.5, 0.75]
            matrix = np.asarray(self.model_.predict_quantiles(X, alphas=levels), dtype=float)
            return output, matrix
        return output

    def acquisition_batch(self, X_pool, batch_size: int, X_score=None) -> np.ndarray:
        """Positions into ``X_pool`` that most reduce variance at ``X_score``.

        ``X_score`` defaults to the pool. The result is positions, not scores.
        """
        check_is_fitted(self, attributes=["model_"])
        return select_batch(
            self.model_,
            X_pool,
            batch_size,
            X_score,
            size=self.size,
            n_estimators=self.n_estimators,
            latent=bool(self.latent),
            n_draws=int(self.n_draws),
        )
