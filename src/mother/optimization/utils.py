import json
import logging
import typing
from copy import copy

import numpy as np
import pandas as pd

module_logger: logging.Logger = logging.getLogger(__name__)


def dump_best_trial_parameters(best_parameters: dict[str, typing.Any]) -> None:
    try:
        print(best_parameters)
        module_logger.info(
            "Final pipeline parameters:\n %s",
            json.dumps(best_parameters, indent=4),
        )
    except Exception as e:
        module_logger.error("Error logging final pipeline parameters: %s", e)


def clamp_starting_configs_to_bounds(
    starting_configs: list[dict],
    estimator: typing.Any,
    X: pd.DataFrame,
    y: typing.Union[pd.DataFrame, pd.Series],
) -> list[dict]:
    """
    Clamp CatBoost tree-size values of starting configurations to the data-dependent search bounds.

    CatBoost samples ``max_depth`` and ``max_leaves`` in ranges that shrink with the number of rows of X, while
    starting configurations use CatBoost's defaults (e.g. ``max_depth=6``, ``max_leaves=31``). For every
    ``max_depth``/``max_leaves`` key (also prefixed, e.g. ``"step__max_depth"``), the estimator or nested step the
    key belongs to is resolved from its prefix, and the value is clamped to the range that model samples it in.
    Keys of other models are left unchanged.

    Args:
        starting_configs: List of starting parameter dicts, possibly with prefixes.
        estimator: The model or pipeline with tunable steps.
        X: Training features (used to compute data-dependent bounds).
        y: Training targets (unused, kept for a uniform signature).

    Returns:
        List of clamped starting configurations.
    """
    if not starting_configs:
        return starting_configs

    clamped = []
    for config in starting_configs:
        clamped_config = copy(config)
        for key, value in config.items():
            prefix, _, name = key.rpartition("__")
            if name not in ("max_depth", "max_leaves"):
                continue
            bounds = _catboost_tree_size_bounds(_resolve_step(estimator, prefix), name, X)
            if bounds is None:
                continue
            low, high = bounds
            clamped_config[key] = max(low, min(high, value))
            if clamped_config[key] != value:
                module_logger.debug(f"Clamped {key} from {value} to {clamped_config[key]} (bounds: {low}–{high})")
        clamped.append(clamped_config)

    return clamped


def _resolve_step(estimator: typing.Any, prefix: str) -> typing.Any:
    """Return the estimator or the nested step that parameters with the given ``step__`` prefix belong to."""
    if not prefix:
        return estimator
    return estimator.get_params(deep=True).get(prefix)


def _catboost_tree_size_bounds(model: typing.Any, name: str, X: pd.DataFrame) -> typing.Optional[tuple[int, int]]:
    """
    Return the range in which the CatBoost ``model`` samples ``max_depth`` or ``max_leaves`` on X.

    Returns None if the model is no CatBoost model of mother or does not sample the parameter.
    """
    from mother.ml import utils as mother_ml_utils
    from mother.ml.models.m_catboost import (
        CatboostGaussianProcessRegressorMother,
        _CatboostHyperParams,
    )

    if isinstance(model, CatboostGaussianProcessRegressorMother):
        # The GP regressor samples a capped depth and no leaf count
        if name != "max_depth":
            return None
        return mother_ml_utils.calc_range_tree_depth(X, max_depth=model._MAX_TUNED_DEPTH)
    if not isinstance(model, _CatboostHyperParams):
        return None
    min_depth, max_depth = mother_ml_utils.calc_range_tree_depth(X)
    if name == "max_depth":
        return min_depth, max_depth
    # max_leaves is only sampled for Lossguide trees, in the range given by the depth range
    min_leaves, max_leaves = mother_ml_utils.depth_to_leaves_for_lossguide(min_depth, max_depth)
    return int(min_leaves), int(max_leaves)


def y_toArray(y: typing.Union[pd.DataFrame, pd.Series]) -> np.ndarray:
    """
    Converts a pandas DataFrame or Series to a NumPy array.

    This function ensures that the input `y` is a pandas DataFrame or Series and is not empty.
    It then converts the input to a NumPy array. If the resulting array is
    one-dimensional, it reshapes it to ensure compatibility with downstream processes.
    If the reshaped array has only one column, it flattens it to a one-dimensional array.

    Args:
        y (Union[pd.DataFrame, pd.Series]): The input pandas DataFrame or Series to be converted.

    Returns:
        np.ndarray: The converted NumPy array.

    Raises:
        ValueError: If `y` is not a pandas DataFrame or Series, or if it is empty.
    """
    if not isinstance(y, (pd.DataFrame, pd.Series)):
        raise ValueError("y should be a pandas DataFrame or Series")
    if y.empty:
        raise ValueError("y should not be empty")

    y_array: np.ndarray = y.to_numpy()
    if y_array.ndim == 1:
        y_array = y_array.reshape((-1, 1))
    if y_array.shape[1] == 1:
        y_array = y_array[:, 0]
    return y_array
