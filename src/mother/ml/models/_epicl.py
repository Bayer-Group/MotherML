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

    Args:
        extra: Name of the Mother extra of the model that needs EpICL (``"kumo"``, ``"tabicl"`` or
            ``"tabpfn"``). It is used in the error message.

    Returns:
        The imported ``epicl`` module.

    Raises:
        ExtrasDependencyImportError: If ``epicl`` cannot be imported.
    """
    try:
        import epicl
    except ImportError as exc:
        raise ExtrasDependencyImportError(extra, exc) from exc
    return epicl


def validate_epicl_size(size: str) -> None:
    """Check that ``size`` names an EpICL trunk. EpICL trunks are ``small`` and ``large``.

    Kumo's ``medium`` is not an EpICL checkpoint.

    Args:
        size: Requested EpICL trunk size.

    Raises:
        ValueError: If ``size`` is neither ``"small"`` nor ``"large"``.
    """
    if size not in ("small", "large"):
        raise ValueError(
            f"EpICL has no {size!r} trunk. Use size 'small' or 'large' (Kumo's 'medium' is not an EpICL checkpoint)."
        )


def validate_rff(rff: Optional[int]) -> None:
    """Check the number of random Fourier features (RFF) used by EpICL.

    With ``rff=None`` EpICL conditions exactly on the labelled rows. A positive number
    of random Fourier features switches to an approximate conditioning that scales
    better with the number of labelled rows.

    Args:
        rff: Number of random Fourier features, or ``None`` for exact conditioning.

    Raises:
        ValueError: If ``rff`` is not ``None`` and is smaller than 1.
    """
    if rff is not None and int(rff) < 1:
        raise ValueError(f"rff must be None or a positive number of features, got {rff!r}.")


def ensemble_width(size: str, n_estimators: Optional[int], latent: bool, n_draws: int) -> tuple[int, int]:
    """Estimators and latent draws that enter the joint-covariance byte count.

    Args:
        size: EpICL trunk size. It sets the default number of estimators: 8 for
            ``"small"`` and 16 otherwise.
        n_estimators: Number of estimators requested by the user, or ``None`` for the
            default of the trunk size.
        latent: Whether the latent model is used. Without it, there is a single draw.
        n_draws: Number of latent draws, used only when ``latent`` is ``True``.

    Returns:
        Tuple ``(estimators, draws)``. ``draws`` is at least 1.
    """
    if n_estimators is None:
        estimators = 8 if size == "small" else 16
    else:
        estimators = int(n_estimators)
    draws = int(n_draws) if latent else 1
    return estimators, max(draws, 1)


def joint_covariance_nbytes(n_rows: int, n_estimators: int, n_draws: int) -> int:
    """Return the size in bytes of a joint covariance over ``n_rows`` query rows.

    The covariance is a float64 matrix of ``n_rows x n_rows`` for every estimator and
    every latent draw, so it takes ``n_estimators * n_draws * n_rows**2 * 8`` bytes.

    Args:
        n_rows: Number of query rows in the block.
        n_estimators: Number of estimators of the EpICL ensemble.
        n_draws: Number of latent draws (1 without the latent model).

    Returns:
        Number of bytes.
    """
    return int(n_estimators) * int(n_draws) * int(n_rows) * int(n_rows) * 8


def require_joint_fits(n_rows: int, n_estimators: int, n_draws: int) -> None:
    """Refuse a query block whose joint covariance would not fit in memory.

    The limit is 2 GiB, see :func:`joint_covariance_nbytes`.

    Args:
        n_rows: Number of query rows in the block.
        n_estimators: Number of estimators of the EpICL ensemble.
        n_draws: Number of latent draws (1 without the latent model).

    Raises:
        ValueError: If the joint covariance would take more than 2 GiB.
    """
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

    Args:
        pred: Point prediction of the model, one value per row.
        knowledge: Knowledge (epistemic) uncertainty, one value per row.
        data: Data (aleatoric) uncertainty, one value per row.
        total: Total uncertainty, one value per row.
        index: Index of the returned frame, for example the index of the input
            ``DataFrame``. ``None`` gives a default ``RangeIndex``.
        mean: Mean of the predictive distribution, one value per row, or ``None``.

    Returns:
        DataFrame with the columns ``pred``, ``mean_predictions``,
        ``knowledge_uncertainty``, ``data_uncertainty`` and ``total_uncertainty``.
        Every array is flattened to one dimension and cast to ``float``.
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
    """Return the row index of ``X`` if it is a ``DataFrame``.

    Args:
        X: Input of a model, for example a ``DataFrame`` or an array.

    Returns:
        ``X.index`` for a ``DataFrame``, otherwise ``None``.
    """
    if isinstance(X, pd.DataFrame):
        return X.index
    return None


def n_rows(X: Any) -> int:
    """Return the number of rows of ``X``.

    Args:
        X: An object with a ``shape`` attribute (array, ``DataFrame``) or a sized
            sequence.

    Returns:
        ``X.shape[0]`` if ``X`` has a ``shape``, otherwise ``len(X)``.
    """
    if hasattr(X, "shape"):
        return int(X.shape[0])
    return len(X)


def stack_queries(pool: Any, score: Any) -> tuple[Any, int, int]:
    """Concatenate pool and score rows. Returns stacked X, n_pool, n_score.

    ``score is None`` scores the pool itself, so the stacked block is the pool.

    Args:
        pool: Candidate rows, as a ``DataFrame`` or an array.
        score: Rows at which the variance should fall, or ``None`` to score the
            pool against itself.

    Returns:
        Tuple ``(stacked, n_pool, n_score)``. ``stacked`` is ``pool`` alone if
        ``score`` is ``None`` (and ``n_score`` is 0), otherwise the pool rows followed
        by the score rows. It is a ``DataFrame`` with a fresh index if both inputs
        are ``DataFrame`` objects and a NumPy array otherwise.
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

    Args:
        function_cov: Joint covariance of the latent function over all query rows,
            shape ``(n_query, n_query)``. It is copied, not modified.
        noise_variance: Noise variance of the label at every query row, shape
            ``(n_query,)``.
        pool_index: Positions in ``function_cov`` of the candidate rows.
        score_index: Positions in ``function_cov`` of the rows at which the variance
            should fall.
        batch_size: Number of rows to choose.

    Returns:
        Integer array of ``batch_size`` entries taken from ``pool_index``, in the order
        in which they were chosen.

    Raises:
        ValueError: If ``batch_size`` is smaller than 1 or larger than the pool.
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
    """Pick ``batch_size`` positions into ``X_pool`` by integrated variance reduction.

    Refuses a query block whose joint covariance would not fit in memory, then asks
    the fitted EpICL model for the joint covariance of the function and the aleatoric
    noise, and runs :func:`integrated_variance_reduction`.

    Args:
        model: Fitted EpICL model with ``predict_cov`` and ``predict_aleatoric``.
        X_pool: Candidate rows.
        batch_size: Number of rows to choose.
        X_score: Rows at which the variance should fall. ``None`` scores the pool
            against itself.
        size: EpICL trunk size, used to estimate the memory of the covariance.
        n_estimators: Number of estimators, or ``None`` for the default of ``size``.
        latent: Whether the latent model is used.
        n_draws: Number of latent draws, used only if ``latent`` is ``True``.

    Returns:
        Integer array of positions into ``X_pool`` (not index labels).

    Raises:
        ValueError: If the joint covariance would not fit in memory or if
            ``batch_size`` is invalid for the pool.
    """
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
    """Build an unfitted ``epicl.KumoEpiRegressor``.

    Args:
        params: Keyword arguments of ``KumoEpiRegressor``.

    Returns:
        The new ``KumoEpiRegressor``.

    Raises:
        ExtrasDependencyImportError: If ``epicl`` cannot be imported.
    """
    return require_epicl("kumo").KumoEpiRegressor(**params)


def make_copula(marginals: Any, params: dict, *, extra: str) -> Any:
    """EpICL's copula on the quantiles of another fitted model. ``extra`` is ``"tabicl"`` or ``"tabpfn"``.

    Args:
        marginals: Object with ``predict_quantiles(X, alphas)``, for example
            :class:`TabICLQuantileMarginals`.
        params: Keyword arguments of ``epicl.EpiCopulaRegressor``.
        extra: Mother extra of the calling model, used in the import error message.

    Returns:
        The new, unfitted ``EpiCopulaRegressor``.

    Raises:
        ExtrasDependencyImportError: If ``epicl`` cannot be imported.
    """
    return require_epicl(extra).EpiCopulaRegressor(marginals=marginals, **params)


class TabICLQuantileMarginals:
    """Quantile view of an already fitted TabICL regressor.

    The object has no ``fit``. ``EpiCopulaRegressor`` must be built with
    ``fit_marginals=False`` so it does not train the marginal again, and so a
    Mother estimator passed as its own marginal cannot recurse into ``fit``.

    Args:
        regressor: Fitted TabICL regressor (for example a
            :class:`~mother.ml.models.m_tabicl.TabICLRegressorMother`).

    Attributes:
        regressor: The fitted regressor that provides the quantiles.
    """

    def __init__(self, regressor: Any) -> None:
        """Keep a reference to the fitted regressor.

        Args:
            regressor: Fitted TabICL regressor whose ``predict`` accepts
                ``output_type="quantiles"`` and ``alphas``.
        """
        self.regressor = regressor

    def predict_quantiles(self, X: Any, alphas: Sequence[float]) -> np.ndarray:
        """Predict quantiles of the target with the wrapped regressor.

        Args:
            X: Rows to predict. It is converted with ``numpy.asarray``.
            alphas: Quantile levels between 0 and 1.

        Returns:
            Float array of shape ``(n_rows, len(alphas))``, one column per level.
        """
        levels = [float(level) for level in alphas]
        quantiles = self.regressor.predict(np.asarray(X), output_type="quantiles", alphas=levels)
        return np.asarray(quantiles, dtype=np.float64)


class TabPFNQuantileMarginals:
    """Quantile view of an already fitted TabPFN regressor.

    Same contract as :class:`TabICLQuantileMarginals`: no ``fit``, so the copula
    is built with ``fit_marginals=False``. TabPFN returns one array per level,
    so the result is transposed to ``(rows, levels)``.

    Args:
        regressor: Fitted TabPFN regressor (for example a
            :class:`~mother.ml.models.m_tabpfn.TabPFNRegressorMother`).

    Attributes:
        regressor: The fitted regressor that provides the quantiles.
    """

    def __init__(self, regressor: Any) -> None:
        """Keep a reference to the fitted regressor.

        Args:
            regressor: Fitted TabPFN regressor whose ``predict`` accepts
                ``output_type="quantiles"`` and ``quantiles``.
        """
        self.regressor = regressor

    def predict_quantiles(self, X: Any, alphas: Sequence[float]) -> np.ndarray:
        """Predict quantiles of the target with the wrapped regressor.

        Args:
            X: Rows to predict, passed to the regressor unchanged.
            alphas: Quantile levels between 0 and 1.

        Returns:
            Float array of shape ``(n_rows, len(alphas))``, one column per level.
        """
        levels = [float(level) for level in alphas]
        quantiles = self.regressor.predict(X, output_type="quantiles", quantiles=levels)
        return np.asarray(quantiles, dtype=np.float64).T
