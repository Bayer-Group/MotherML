"""Shared helpers for the EpICL extra.

The ``epicl`` package is imported only when a model with `epicl_uncertainty=True` is fitted.
Code is BSD-3-Clause. The weights include NVIDIA Kumo-Tabular weights under
the OpenMDW-1.1 licence and are downloaded from Hugging Face, not shipped
inside Mother.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from mother.errors import ExtrasDependencyImportError

# A joint covariance costs n_estimators * n_draws * rows^2 * 8 bytes.
# Two gigabytes covers a few thousand query rows for a plain small model.
_MAX_JOINT_COV_BYTES = 2 * 1024**3
_MIN_DENOM = 1e-18


def require_epicl(extra: str) -> Any:
    """Import ``epicl`` or raise an error that names the Mother extra of the model that needs it.

    EpICL is not an extra of its own. ``epicl_uncertainty=True`` only exists on the Kumo, TabICL and TabPFN
    regressors, and the ``kumo``, ``tabicl`` and ``tabpfn`` extras each install it.
    """
    try:
        import epicl
    except ImportError as exc:
        raise ExtrasDependencyImportError(extra, exc) from exc
    return epicl


def validate_epicl_size(size: str) -> None:
    """EpICL trunks are ``small`` and ``large``. Kumo's ``medium`` is not one of them."""
    if size not in ("small", "large"):
        raise ValueError(
            f"EpICL has no {size!r} trunk. Use size 'small' or 'large' (Kumo's 'medium' is not an EpICL checkpoint)."
        )


def validate_rff(rff: Optional[int]) -> None:
    if rff is not None and int(rff) < 1:
        raise ValueError(f"rff must be None or a positive number of features, got {rff!r}.")


def ensemble_width(size: str, n_estimators: Optional[int], latent: bool, n_draws: int) -> tuple[int, int]:
    """Estimators and latent draws that enter the joint-covariance byte count."""
    if n_estimators is None:
        estimators = 8 if size == "small" else 16
    else:
        estimators = int(n_estimators)
    draws = int(n_draws) if latent else 1
    return estimators, max(draws, 1)


def joint_covariance_nbytes(n_rows: int, n_estimators: int, n_draws: int) -> int:
    return int(n_estimators) * int(n_draws) * int(n_rows) * int(n_rows) * 8


def require_joint_fits(n_rows: int, n_estimators: int, n_draws: int) -> None:
    """Refuse a query block whose joint covariance would not fit in memory."""
    nbytes = joint_covariance_nbytes(n_rows, n_estimators, n_draws)
    if nbytes > _MAX_JOINT_COV_BYTES:
        gib = nbytes / 1024**3
        raise ValueError(
            f"Joint covariance over {n_rows} rows would be about {gib:.1f} GB "
            f"({n_estimators} estimators x {n_draws} draws). "
            "Pass a smaller pool, or use fewer estimators and latent=False."
        )


def uncertainty_frame(
    pred: np.ndarray,
    knowledge: np.ndarray,
    data: np.ndarray,
    total: np.ndarray,
    index: Optional[pd.Index] = None,
    mean: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Mother uncertainty table. ``pred`` stays the marginal point prediction.

    ``mean`` is the mean of the predictive distribution, which EpICL provides.
    It fills ``mean_predictions``, the way ``RMSEWithUncertainty`` reports the
    predicted mean. Without it the column stays empty.
    """
    return pd.DataFrame(
        {
            "pred": np.asarray(pred, dtype=float).reshape(-1),
            "mean_predictions": None if mean is None else np.asarray(mean, dtype=float).reshape(-1),
            "knowledge_uncertainty": np.asarray(knowledge, dtype=float).reshape(-1),
            "data_uncertainty": np.asarray(data, dtype=float).reshape(-1),
            "total_uncertainty": np.asarray(total, dtype=float).reshape(-1),
        },
        index=index,
    )


def row_index(X: Any) -> Optional[pd.Index]:
    if isinstance(X, pd.DataFrame):
        return X.index
    return None


def n_rows(X: Any) -> int:
    if hasattr(X, "shape"):
        return int(X.shape[0])
    return len(X)


def stack_queries(pool: Any, score: Any) -> tuple[Any, int, int]:
    """Concatenate pool and score rows. Returns stacked X, n_pool, n_score.

    ``score is None`` scores the pool itself, so the stacked block is the pool.
    """
    n_pool = n_rows(pool)
    if score is None:
        return pool, n_pool, 0
    n_score = n_rows(score)
    if isinstance(pool, pd.DataFrame) and isinstance(score, pd.DataFrame):
        stacked = pd.concat([pool, score], axis=0, ignore_index=True)
    else:
        stacked = np.concatenate([np.asarray(pool), np.asarray(score)], axis=0)
    return stacked, n_pool, n_score


def integrated_variance_reduction(
    function_cov: np.ndarray,
    noise_variance: np.ndarray,
    pool_index: Sequence[int] | np.ndarray,
    score_index: Sequence[int] | np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """Greedy integrated variance reduction (Cohn, Ghahramani, Jordan, 1996).

    Each step adds the pool row whose noisy label most reduces the variance of
    the function at the score rows, then applies the rank-one conditioning.
    Returns positions into ``pool_index``'s coordinate system (the indices
    themselves, which are positions in ``function_cov``).
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}.")
    pool = [int(i) for i in pool_index]
    if batch_size > len(pool):
        raise ValueError(f"batch_size {batch_size} is larger than the pool ({len(pool)} rows).")
    cov = np.array(function_cov, dtype=np.float64, copy=True)
    noise = np.asarray(noise_variance, dtype=np.float64).reshape(-1)
    score = np.asarray(list(score_index), dtype=int)
    available = set(pool)
    chosen: list[int] = []
    for _ in range(batch_size):
        best_i = None
        best_gain = -np.inf
        for i in pool:
            if i not in available:
                continue
            denom = float(cov[i, i] + noise[i])
            if denom <= _MIN_DENOM:
                gain = 0.0
            else:
                cross = cov[score, i]
                gain = float(np.dot(cross, cross) / denom)
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i is None:
            break
        chosen.append(best_i)
        available.remove(best_i)
        denom = float(cov[best_i, best_i] + noise[best_i])
        if denom > _MIN_DENOM:
            column = cov[:, best_i].copy()
            cov -= np.outer(column, column) / denom
    return np.asarray(chosen, dtype=int)


def select_batch(
    model: Any,
    X_pool: Any,
    batch_size: int,
    X_score: Any,
    *,
    size: str,
    n_estimators: Optional[int],
    latent: bool,
    n_draws: int,
) -> np.ndarray:
    """Pick ``batch_size`` positions into ``X_pool`` by integrated variance reduction."""
    stacked, n_pool, n_score = stack_queries(X_pool, X_score)
    n_query = n_pool if X_score is None else n_pool + n_score
    estimators, draws = ensemble_width(size, n_estimators, latent, n_draws)
    require_joint_fits(n_query, estimators, draws)
    function_cov = np.asarray(model.predict_cov(stacked, noise=False), dtype=np.float64)
    aleatoric = np.asarray(model.predict_aleatoric(stacked), dtype=np.float64).reshape(-1)
    pool_index = np.arange(n_pool)
    score_index = pool_index if X_score is None else np.arange(n_pool, n_pool + n_score)
    return integrated_variance_reduction(
        function_cov,
        aleatoric**2,
        pool_index,
        score_index,
        int(batch_size),
    )


def make_kumo_epi(params: dict) -> Any:
    return require_epicl("kumo").KumoEpiRegressor(**params)


def make_copula(marginals: Any, params: dict, *, extra: str) -> Any:
    """EpICL's copula on the quantiles of another fitted model. ``extra`` is ``"tabicl"`` or ``"tabpfn"``."""
    return require_epicl(extra).EpiCopulaRegressor(marginals=marginals, **params)


class TabICLQuantileMarginals:
    """Quantile view of an already fitted TabICL regressor.

    The object has no ``fit``. ``EpiCopulaRegressor`` must be built with
    ``fit_marginals=False`` so it does not train the marginal again, and so a
    Mother estimator passed as its own marginal cannot recurse into ``fit``.
    """

    def __init__(self, regressor: Any) -> None:
        self.regressor = regressor

    def predict_quantiles(self, X: Any, alphas: Sequence[float]) -> np.ndarray:
        levels = [float(level) for level in alphas]
        quantiles = self.regressor.predict(np.asarray(X), output_type="quantiles", alphas=levels)
        return np.asarray(quantiles, dtype=np.float64)


class TabPFNQuantileMarginals:
    """Quantile view of an already fitted TabPFN regressor.

    Same contract as :class:`TabICLQuantileMarginals`: no ``fit``, so the copula
    is built with ``fit_marginals=False``. TabPFN returns one array per level,
    so the result is transposed to ``(rows, levels)``.
    """

    def __init__(self, regressor: Any) -> None:
        self.regressor = regressor

    def predict_quantiles(self, X: Any, alphas: Sequence[float]) -> np.ndarray:
        levels = [float(level) for level in alphas]
        quantiles = self.regressor.predict(X, output_type="quantiles", quantiles=levels)
        return np.asarray(quantiles, dtype=np.float64).T
