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
    Clamp starting configuration values to match data-dependent search bounds.

    For CatBoost starting configs with Lossguide policy or GP depth, clamp
    max_leaves and max_depth to the actual bounds computed from X, preventing
    Optuna out-of-range warnings and failures.

    Args:
        starting_configs: List of starting parameter dicts, possibly with prefixes.
        estimator: The model or pipeline with tunable steps.
        X: Training features (used to compute data-dependent bounds).
        y: Training targets (used to compute data-dependent bounds).

    Returns:
        List of clamped starting configurations.
    """
    if not starting_configs:
        return starting_configs

    clamped = []
    for config in starting_configs:
        clamped_config = copy(config)

        # Try to clamp Lossguide max_leaves and GP max_depth
        # Handle both unprefixed and prefixed keys (e.g., "step__max_leaves")
        for key in list(clamped_config.keys()):
            if "max_leaves" in key:
                _clamp_max_leaves(clamped_config, key, estimator, X, y)
            elif "max_depth" in key and _is_gp_depth_context(clamped_config, key):
                _clamp_max_depth(clamped_config, key, estimator, X, y)

        clamped.append(clamped_config)

    return clamped


def _clamp_max_leaves(
    config: dict,
    key: str,
    estimator: typing.Any,
    X: pd.DataFrame,
    y: typing.Union[pd.DataFrame, pd.Series],
) -> None:
    """Clamp max_leaves to Lossguide bounds if present in config."""
    # Check if Lossguide policy is set for this parameter
    grow_policy_key = key.replace("max_leaves", "grow_policy")
    grow_policy = config.get("grow_policy", config.get(grow_policy_key, ""))
    if key not in config or "Lossguide" not in str(grow_policy):
        return

    try:
        from mother.ml import utils as mother_ml_utils

        # For Lossguide, compute bounds from tree depth
        min_depth, max_depth = mother_ml_utils.calc_range_tree_depth(X)
        min_leaves, max_leaves = mother_ml_utils.depth_to_leaves_for_lossguide(min_depth, max_depth)

        old_value = config[key]
        config[key] = max(min_leaves, min(max_leaves, old_value))

        if config[key] != old_value:
            module_logger.debug(
                f"Clamped {key} from {old_value} to {config[key]} "
                f"(bounds: {min_leaves}–{max_leaves} for 32-row dataset)"
            )
    except Exception as e:
        module_logger.warning(f"Could not clamp {key}: {e}")


def _clamp_max_depth(
    config: dict,
    key: str,
    estimator: typing.Any,
    X: pd.DataFrame,
    y: typing.Union[pd.DataFrame, pd.Series],
) -> None:
    """Clamp max_depth to GP bounds if present in config."""
    try:
        from mother.ml import utils as mother_ml_utils
        from mother.ml.models.m_catboost import CatboostGaussianProcessRegressorMother

        min_depth, max_depth = mother_ml_utils.calc_range_tree_depth(
            X, max_depth=CatboostGaussianProcessRegressorMother._MAX_TUNED_DEPTH
        )

        old_value = config[key]
        config[key] = max(min_depth, min(max_depth, old_value))

        if config[key] != old_value:
            module_logger.debug(f"Clamped {key} from {old_value} to {config[key]} (bounds: {min_depth}–{max_depth})")
    except Exception as e:
        module_logger.warning(f"Could not clamp {key}: {e}")


def _is_gp_depth_context(config: dict, depth_key: str) -> bool:
    """Check if this max_depth is in a GP context (look for GP-specific params)."""
    gp_indicators = {"samples", "prior_iterations", "sigma", "delta", "eps", "random_score_type"}
    prefix = depth_key.removesuffix("max_depth")
    return any(prefix + ind in config for ind in gp_indicators)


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
