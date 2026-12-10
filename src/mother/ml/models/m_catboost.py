"""
CatBoost Model Wrappers for the Mother Framework

This module provides custom wrappers for CatBoost models (regression, classification, and Gaussian process regression)
with advanced hyperparameter tuning and uncertainty estimation capabilities, designed for seamless integration with the
Mother machine learning framework.

Key Features:
- Unified interfaces for CatBoostRegressor, CatBoostClassifier,
  CatBoost Gaussian Process Regressor, and CatBoost Ranker.
- Dynamic Optuna hyperparameter search spaces, including loss-specific
  and tree structure parameters.
- Consistent uncertainty estimation and active learning support via
  standardized prediction methods.
- Support for multi-quantile regression, RMSEWithUncertainty, Focal loss,
  and other advanced CatBoost features.
- Handles model serialization, parameter management, and compatibility
  with scikit-learn and Mother conventions.

Classes:
- _CatboostHyperParams: Utility for defining and managing CatBoost hyperparameter spaces.
- CatboostRegressorMother: Extended CatBoostRegressor with uncertainty estimation and quantile support.
- CatboostGaussianProcessRegressorMother: CatBoost-based Gaussian Process regressor for epistemic uncertainty.
- CatboostClassifierMother: Unified classifier for binary and multiclass tasks with loss-specific tuning.
- CatboostRankerMother: Extended CatBoostRanker with rank prediction, uncertainty estimation, and Optuna tuning support.

All classes provide methods for Optuna-based hyperparameter optimization, uncertainty-aware prediction, and
Mother framework compatibility.
"""

import copy
import json
import logging
import re
import warnings
from functools import wraps
from typing import Any, Callable, Optional, Union, cast

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor
from optuna.trial import Trial
from scipy import sparse
from sklearn import get_config as skl_get_config
from sklearn import set_config as skl_set_config
from sklearn.base import BaseEstimator
from sklearn.utils import check_X_y

import mother.ml.properties as props
from mother import errors
from mother.ml import utils
from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils as models_utils

module_logger = logging.getLogger(__name__)
DEFAULT_QUANTILES: list[float] = [0.25, 0.5, 0.75]


def _validate_ranking_group_id(group_id: np.ndarray, n_samples: int) -> np.ndarray:
    """Validate and normalise a group ID array to 1-D, aligned with X rows."""
    # Check missingness before coercion: np.asarray on a mixed string/NaN input can
    # coerce NaN to the literal string "nan" (e.g. ['a', np.nan] -> ['a', 'nan']),
    # which pd.isna would then fail to detect.
    if pd.isna(group_id).any():
        raise ValueError("group_id must not contain missing values.")
    group_arr = np.asarray(group_id)
    # A 2-D array with n_samples total elements would otherwise be silently flattened
    # into a different row-to-group mapping instead of being rejected.
    if group_arr.ndim != 1:
        raise ValueError(f"group_id must be 1-D, got shape {group_arr.shape}.")
    if group_arr.shape[0] != n_samples:
        raise ValueError(f"group_id length must match number of rows in X ({n_samples}), got {group_arr.shape[0]}.")
    return group_arr


def ensure_metadata_routing(func: Callable) -> Callable:
    """
    Decorator to ensure metadata routing is enabled before executing a function.

    This decorator checks if sklearn's metadata routing is enabled and activates it
    if necessary. It's particularly useful for initializing ranking models that require
    metadata routing for passing additional parameters like group_id.

    Parameters
    ----------
    func : Callable
        The function to be decorated (typically __init__ of a ranking model)

    Returns
    -------
    Callable
        The wrapped function with metadata routing ensured
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        use_metadata_routing: bool = bool(skl_get_config().get("enable_metadata_routing", False))
        if not use_metadata_routing:
            module_logger.warning(
                "Metadata routing is not enabled, enabling it now. This may cause issues in passing "
                "training arguments to other sklearn objects."
            )
            skl_set_config(enable_metadata_routing=True)  # NOSONAR
        return func(*args, **kwargs)

    return wrapper


def _parse_loss_function_with_settings(loss_function: str) -> tuple[str, dict[str, float]]:
    """
    Parse a CatBoost loss function string into base loss and settings.

    CatBoost loss functions with settings use the format: "LossName:param1=value1;param2=value2"
    Example: "Focal:focal_alpha=0.5;focal_gamma=1.0"

    Args
    ----
    loss_function : str
        The loss function string to parse.

    Returns
    -------
    tuple[str, dict]
        A tuple of (base_loss, settings_dict). If no settings, settings_dict is empty.
        Example: ("Focal", {"focal_alpha": 0.5, "focal_gamma": 1.0})
    """
    if ":" not in loss_function:
        return loss_function, {}

    base_loss, settings_str = loss_function.split(":", 1)
    settings: dict[str, float] = {}

    for param_pair in settings_str.split(";"):
        if "=" in param_pair:
            key, value = param_pair.split("=", 1)
            try:
                settings[key.strip()] = float(value.strip())
            except ValueError:
                module_logger.warning(f"Could not parse loss function setting '{param_pair}'")

    return base_loss, settings


def _as_dataframe(X: Any, model: Any) -> pd.DataFrame:
    """
    Return X as a DataFrame with the feature names the model was fitted with.

    Pipeline steps such as sklearn transformers without ``set_output(transform="pandas")`` pass numpy arrays, which
    have no index for the uncertainty tables. CatBoost compares the feature names of a DataFrame with the fitted ones,
    so a plain ``pd.DataFrame(X)`` would be rejected.
    """
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=model.feature_names_)


# Losses whose settings are tuned when the user fixes the loss and sets tune_loss_function=True.
# CatBoost stores the settings in the loss string ("Focal:focal_alpha=0.5;focal_gamma=2").
_LOSSES_WITH_TUNABLE_SETTINGS: dict[tuple[str, str], tuple[str, ...]] = {
    ("classification_binary", "single_target"): ("Focal",),
    ("regression", "single_target"): ("Tweedie",),
}

# Starting values of the loss settings, enqueued as a start trial. Focal: gamma=2 is the value recommended by
# Lin et al. (2017, https://arxiv.org/abs/1708.02002); their alpha=0.25 weights the rare foreground class in object
# detection, so the class-neutral 0.5 is used here and left to tuning. Tweedie: 1.5, the middle of CatBoost's
# valid range (1, 2), as in LightGBM's default.
_FOCAL_ALPHA_START: float = 0.5
_FOCAL_GAMMA_START: float = 2.0
_TWEEDIE_VARIANCE_POWER_START: float = 1.5


def _validate_loss_function_tuning(
    loss_function: Optional[str],
    tune_loss_function: bool,
    model_type: str,
    target_type: str,
) -> None:
    """
    Validate that loss function and tune_loss_function settings are compatible.

    With ``tune_loss_function=True`` a loss is accepted if

    - it is the default loss of the model (Optuna then chooses the loss and its settings), or
    - it is a loss without settings whose settings can be tuned (``_LOSSES_WITH_TUNABLE_SETTINGS``).

    Configurations without loss tuning (multiclass, multi-target) are not checked, because the flag has no effect.

    Args
    ----
    loss_function : str or None
        The provided loss function (can include settings like "Focal:focal_alpha=...").
    tune_loss_function : bool
        Whether loss function tuning is enabled.
    model_type : str
        Model type ("classification_binary", "classification_multiclass", "regression").
    target_type : str
        Target type ("single_target" or "multi_target").

    Raises
    ------
    ConfigurationError
        If the loss comes with settings, or if its settings cannot be tuned, while tune_loss_function=True.
    """
    # Only these configurations tune the loss; for the others (multiclass, multi-target) the flag has no effect
    if (
        loss_function is None
        or not tune_loss_function
        or (model_type, target_type) not in _LOSSES_WITH_TUNABLE_SETTINGS
    ):
        return

    # Check the raw settings string: list-valued settings such as "MultiQuantile:alpha=0.1,0.5" are not numbers
    base_loss, _, settings = loss_function.partition(":")

    if settings.strip():
        raise errors.ConfigurationError(
            f"Cannot pass loss function with settings when tune_loss_function=True. "
            f"Received: '{loss_function}'. "
            f"You have two options: (1) Remove the settings from the loss function string to tune them, or "
            f"(2) Set tune_loss_function=False and pass the loss function with settings as-is."
        )

    try:
        default_loss: Optional[str] = utils.default_loss_function(model_type, target_type)  # type: ignore[arg-type]
    except NotImplementedError:
        default_loss = None
    tunable_losses = _LOSSES_WITH_TUNABLE_SETTINGS.get((model_type, target_type), ())

    if base_loss != default_loss and base_loss not in tunable_losses:
        raise errors.ConfigurationError(
            f"Loss function '{base_loss}' is not yet compatible with loss function tuning "
            f"(model_type={model_type}, target_type={target_type}). "
            f"Losses whose settings can be tuned for this configuration: {list(tunable_losses)}. "
            f"Do not pass loss_function to let Optuna choose the loss, or pass loss_function='{base_loss}' "
            f"with tune_loss_function=False to train with this loss without tuning it."
        )


def _validate_ranker_loss_tuning(loss_function: Optional[str], tune_loss_function: bool, target_type: str) -> None:
    """
    Validate that the loss of a ranker is compatible with ``tune_loss_function=True``.

    With loss tuning, every trial builds its own loss from ``base_loss``, ``mode``, ``dcg_denominator`` and
    ``dcg_type``, and only ``top`` and ``max_pairs`` survive. The ranker's default loss, YetiRank (Classic mode, or
    NDCG mode with ``top``), is therefore the only loss that tuning starts from without discarding a setting. It is
    accepted bare, with ``mode=Classic``, or with ``mode=NDCG`` when ``top`` is given. Any other loss or loss setting
    would be replaced in the first trial, so it is rejected, as for the regressor and the classifier.

    Args
    ----
    loss_function : str or None
        The loss function the tuning starts from.
    tune_loss_function : bool
        Whether loss function tuning is enabled.
    target_type : str
        Target type; multi-target rankers do not tune the loss.

    Raises
    ------
    ConfigurationError
        If the loss is not the default loss of the ranker while tune_loss_function=True.
    """
    if loss_function is None or not tune_loss_function or target_type != "single_target":
        return

    base_loss, _, settings = loss_function.partition(":")
    pairs = [pair.strip() for pair in settings.split(";") if pair.strip()]
    kept = [pair for pair in pairs if pair.partition("=")[0].strip() not in ("top", "max_pairs")]
    has_top = len(kept) < len(pairs) and any(pair.partition("=")[0].strip() == "top" for pair in pairs)

    if base_loss.strip() == "YetiRank" and (
        not kept or kept == ["mode=Classic"] or (kept == ["mode=NDCG"] and has_top)
    ):
        return
    raise errors.ConfigurationError(
        f"Loss function '{loss_function}' is not compatible with loss function tuning of the ranker "
        f"(tune_loss_function=True). Every trial builds its own loss from base_loss, mode, dcg_denominator and "
        f"dcg_type, so only the default loss YetiRank (settings come from top and max_pairs) can be tuned. "
        f"Do not pass loss_function to let Optuna choose the loss, or pass loss_function='{loss_function}' "
        f"with tune_loss_function=False to train with this loss without tuning it."
    )


class _CatboostModelMotherBase(AbstractMotherPipeline):
    # True for estimators whose constructor runs _validate_loss_function_tuning on the user's input
    _validates_loss_tuning_on_init: bool = False

    def __sklearn_clone__(self):
        """Custom clone that uses content equality instead of identity.

        Newer CatBoost versions internally copy mutable constructor params
        (cat_features, embedding_features, text_features, etc.), which breaks
        sklearn.base.clone's identity check (``param1 is param2``).
        This override reconstructs the estimator from its params directly,
        bypassing that check.

        It also preserves any metadata routing requests (e.g.
        ``set_fit_request(group_id=...)``), which are stored on the instance
        and would otherwise be lost when constructing a fresh object.

        With ``tune_loss_function=True`` the clone is constructed with loss tuning switched off and the flag
        is restored afterwards, so that a loss set with ``set_params`` without ``loss_function_before_tuning``
        can be cloned; the search space checks it again. Losses sampled by loss tuning come with
        ``loss_function_before_tuning`` and pass the constructor check anyway.
        """
        klass: type = self.__class__
        params: dict = self.get_params(deep=False)
        new_params: dict = {k: copy.deepcopy(v) for k, v in params.items()}
        restore_loss_tuning = self._validates_loss_tuning_on_init and bool(new_params.get("tune_loss_function"))
        if restore_loss_tuning:
            new_params["tune_loss_function"] = False
        new_obj = klass(**new_params)
        if restore_loss_tuning:
            new_obj.tune_loss_function = True

        # Verify that mutable params were copied with equal content.
        # Use explicit type-dispatch to avoid ambiguous truth-value errors from
        # numpy arrays and pandas objects when using a plain `!=` comparison.
        cloned_params = new_obj.get_params(deep=False)
        for key, original_value in params.items():
            cloned_value = cloned_params[key]
            try:
                if isinstance(original_value, np.ndarray) or isinstance(cloned_value, np.ndarray):
                    # equal_nan=True: NaN values at the same position count as equal
                    equal = np.array_equal(original_value, cloned_value, equal_nan=True)
                elif isinstance(original_value, (pd.Series, pd.DataFrame)) and isinstance(
                    cloned_value, type(original_value)
                ):
                    equal = original_value.equals(cloned_value)
                else:
                    equal = bool(original_value == cloned_value)
                    if not equal:
                        # NaN != NaN by IEEE 754; x != x is True only for NaN
                        try:
                            equal = original_value != original_value and cloned_value != cloned_value
                        except Exception:
                            pass
            except Exception:
                # Last resort: compare reprs (handles custom types with no __eq__)
                equal = repr(original_value) == repr(cloned_value)
            if not equal:
                raise RuntimeError(
                    f"Parameter '{key}' was not correctly cloned: original={original_value!r}, cloned={cloned_value!r}"
                )

        # Preserve metadata routing requests across clone
        if hasattr(self, "_metadata_request"):
            new_obj._metadata_request = copy.deepcopy(self._metadata_request)
            # MetadataRequest does not implement __eq__, so compare via repr
            if repr(self._metadata_request) != repr(new_obj._metadata_request):
                raise RuntimeError(
                    "Metadata routing requests were not correctly cloned: "
                    f"original={self._metadata_request!r}, "
                    f"cloned={new_obj._metadata_request!r}"
                )

        return new_obj


# CatBoost's own default when ``iterations`` is left unset. Python's get_params() omits it.
_CATBOOST_DEFAULT_ITERATIONS: int = 1000
# Mother's CatBoost constructors enqueue this learning rate. The search range always contains it.
_CATBOOST_DEFAULT_LEARNING_RATE: float = 0.03
_MIN_TUNED_LEARNING_RATE: float = 1e-4
# CatBoost caps the automatic learning rate at 0.5.
_MAX_TUNED_LEARNING_RATE: float = 0.5
# One order of magnitude on either side of the rate CatBoost would pick.
_LEARNING_RATE_WINDOW: float = 10.0
# Tables no larger than this are the ones that need a learning rate near 1e-4. CatBoost's RMSE
# estimate stays near 0.02 there at 1,000 trees, so the floor is taken from the tree count.
_SMALL_DATASET_ROWS: int = 200

# CPU fits with no validation set, from catboost/libs/train_lib/options_helper.cpp (1.2.10):
# learning_rate = min(exp(A * ln(n_rows) + B) * (iterations / 1000) ** C, 0.5)
# Logloss and MultiClass leave boost_from_average off. RMSE turns it on when it is unset.
# Ranking has no fit and uses the RMSE coefficients.
_AUTO_LEARNING_RATE_COEFFICIENTS: dict[str, tuple[float, float, float]] = {
    "classification_binary": (0.427, -7.525, -0.917),
    "classification_multiclass": (0.051, -2.889, -0.845),
    "regression": (0.158, -4.287, -0.813),
}


def _iteration_count(params: dict) -> int:
    """Number of trees, accepting CatBoost's aliases and its default of 1,000."""
    for key in ("iterations", "n_estimators", "num_boost_round", "num_trees"):
        value = params.get(key)
        if value:
            return int(value)
    return _CATBOOST_DEFAULT_ITERATIONS


def _catboost_automatic_learning_rate(n_rows: int, n_iterations: int, model_type: str) -> float:
    """Learning rate CatBoost selects from the dataset size and the number of trees.

    Used only to place the Optuna range. A Mother fit sets ``learning_rate`` itself, so
    CatBoost's automatic selection does not run.
    """
    dataset_size_coeff, dataset_size_const, iteration_coeff = _AUTO_LEARNING_RATE_COEFFICIENTS.get(
        model_type, _AUTO_LEARNING_RATE_COEFFICIENTS["regression"]
    )
    n_rows = max(int(n_rows), 1)
    n_iterations = max(int(n_iterations), 1)
    at_default_iterations = np.exp(dataset_size_coeff * np.log(n_rows) + dataset_size_const)
    iteration_scale = (n_iterations / _CATBOOST_DEFAULT_ITERATIONS) ** iteration_coeff
    return float(min(at_default_iterations * iteration_scale, 0.5))


def _catboost_learning_rate_bounds(n_rows: int, n_iterations: int, model_type: str) -> tuple[float, float]:
    """Log-uniform learning-rate bounds for one CatBoost tuning trial.

    The lower end is one order of magnitude below :func:`_catboost_automatic_learning_rate`
    and never below ``1e-4``. On at most 200 rows it is also held down to an iteration-scaled
    floor that equals ``1e-4`` at 1,000 trees and rises when there are fewer trees, because a
    small table can need a slower rate than CatBoost's point estimate. The upper end stays
    ``0.5``, the cap CatBoost puts on its automatic learning rate. ``0.03`` is always inside
    the interval.
    """
    n_rows = max(int(n_rows), 1)
    n_iterations = max(int(n_iterations), 1)
    automatic = _catboost_automatic_learning_rate(n_rows, n_iterations, model_type)
    low = max(_MIN_TUNED_LEARNING_RATE, automatic / _LEARNING_RATE_WINDOW)
    if n_rows <= _SMALL_DATASET_ROWS:
        _, _, iteration_coeff = _AUTO_LEARNING_RATE_COEFFICIENTS.get(
            model_type, _AUTO_LEARNING_RATE_COEFFICIENTS["regression"]
        )
        iteration_scale = (n_iterations / _CATBOOST_DEFAULT_ITERATIONS) ** iteration_coeff
        small_data_floor = max(_MIN_TUNED_LEARNING_RATE, _MIN_TUNED_LEARNING_RATE * iteration_scale)
        low = min(low, small_data_floor)
    low = min(low, _CATBOOST_DEFAULT_LEARNING_RATE)
    return float(low), _MAX_TUNED_LEARNING_RATE


class _CatboostHyperParams(AbstractMotherPipeline):
    """
    A utility class for managing and defining hyperparameter spaces for CatBoost models.

    This class provides methods to define hyperparameter spaces for CatBoost models (e.g., CatBoostClassifier,
    CatBoostRegressor) and to post-process the suggested hyperparameters. It supports dynamic hyperparameter
    tuning using Optuna and integrates seamlessly with the Mother framework.

    All ``tune_*`` flags default to ``False``. Each enabled flag adds optional branches (categorical options with
    their own conditional parameters) to the search space, and ``additional_default_parameters`` returns one
    starting configuration per added option, which MotherTuner enqueues after the default parameters. Every
    enqueued start replaces one random start-up trial, so when enabling flags raise ``n_trials_optuna`` and
    ``n_startup_trials`` of MotherTuner (e.g. ``n_startup_trials`` by the number of extra starts and
    ``n_trials_optuna`` to 60-100 instead of 40).

    ``tune_boosting_type`` is the outlier among the flags. The other flags change what is searched at about the
    same cost per trial. Ordered boosting changes the cost: CatBoost computes the gradient of every object with
    models that have not seen that object, which avoids prediction shift and usually gives better quality on
    small data sets, but it has to maintain several supporting models during training. CatBoost's documentation
    says it "may slow down the training". In a test with 300 trees of depth 6 and 50 features on 1,000 to 50,000
    rows, an Ordered fit took about 3.5 to 4 times as long as a Plain fit; the factor depends on the data and
    the number of threads. Every Ordered trial of a tuning run costs that much, the enqueued Ordered start always
    runs one, and about half of the random trials with symmetric trees draw Ordered. Switching the flag on can
    therefore make a whole tuning run, and with nested cross-validation every fold, several times slower, for
    every CatBoost model that has it. Enable it only if that budget is available.
    Ordered boosting only works with symmetric trees. CatBoost rejects it for Depthwise and Lossguide trees, so
    ``boosting_type`` is sampled for SymmetricTree trials only and trials with another ``grow_policy`` use Plain.
    If ``grow_policy`` is fixed to a non-symmetric policy, the flag has no effect and a ``UserWarning`` says so.
    The pairwise ranking losses (YetiRankPairwise, PairLogitPairwise) require Plain as well.

    Attributes
    ----------
    tune_boosting_type : bool
        Whether to include the "boosting_type" parameter (Plain or Ordered) in the hyperparameter space for
        tuning. Ordered boosting only works with symmetric trees and makes every trial that uses it several times
        slower, see above.
    tune_tree_structure_type : bool
        Whether to include the "grow_policy" parameter in the hyperparameter space for tuning.
        If False the grow policy of the estimator (by default Symmetric Trees) is kept, which allows the use
        of i.e. object importance or monotonic constraints.
    tune_loss_function : bool
        Whether to include the loss function in the hyperparameter search space.
        If False, the loss function set on the model at construction time is kept fixed
        throughout tuning and ``suggested_params_loss`` is not called.
    tune_bootstrap_level : bool
        Whether to tune the bootstrap level (subsample for Bernoulli, bagging_temperature for Bayesian).

    Methods
    -------
    get_hyperparameter_space(X, y, trial, prefix=None) -> dict
        Defines the hyperparameter search space for CatBoost models based on the input data and trial.
    suggested_params_loss(trial, suggested_params, y, prefix) -> dict
        Adds loss-specific hyperparameters to the suggested parameters based on the target type.
    additional_default_parameters(prefix="") -> list[dict]
        Starting configurations for the search-space branches added by the enabled ``tune_*`` flags.
    """

    def __init__(
        self,
        tune_boosting_type: bool = False,
        tune_tree_structure_type: bool = False,
        tune_loss_function: bool = False,
        tune_bootstrap_level: bool = False,
    ):
        """
        Initialize the _CatboostHyperParams.

        Args:
            tune_boosting_type : bool, optional
                Whether to include the "boosting_type" parameter (Plain or Ordered) in the hyperparameter
                space for tuning. Default is ``False`` (keeps the boosting type of the estimator, "Plain" by
                default). Adds one start with ``boosting_type="Ordered"``. Use with care: Ordered boosting
                needs symmetric trees and trains about 3.5 to 4 times slower than Plain in our test, so
                every Ordered trial makes the tuning run longer.

            tune_tree_structure_type : bool, optional
                Whether to include the "grow_policy" parameter in the hyperparameter space for tuning.
                Default is ``False`` (keeps the grow policy of the estimator, by default SymmetricTree which
                allows feature importance and monotonic constraints). Set to ``True`` to compare with Depthwise
                and Lossguide policies. Adds one start per policy (Depthwise, and Lossguide with 31 leaves).

            tune_loss_function : bool, optional
                Whether to include the loss function in the hyperparameter search space.
                Default is ``False`` (keeps loss function fixed at construction time).
                If ``True`` and no loss function is provided, Optuna chooses the loss function and its
                settings. If a loss function without settings is provided, it is kept and only its settings
                are tuned (Focal, Tweedie); other losses raise a ConfigurationError. A loss function with
                settings (e.g. "Focal:focal_alpha=...") raises a ConfigurationError as well; pass it with
                ``tune_loss_function=False`` to keep it as is. Adds one start per alternative loss.

            tune_bootstrap_level : bool, optional
                Whether to include bootstrap level parameters (subsample, bagging_temperature) in
                the hyperparameter space for tuning. Default is ``False``. Adds one start for Bayesian
                (``bagging_temperature=1``) and one for Bernoulli (``subsample=0.66``), CatBoost's defaults.

        Each enabled flag adds starting configurations that replace random start-up trials; raise
        ``n_trials_optuna`` and ``n_startup_trials`` of MotherTuner accordingly.
        """
        self.tune_boosting_type = tune_boosting_type
        self.tune_tree_structure_type = tune_tree_structure_type
        self.tune_loss_function = tune_loss_function
        self.tune_bootstrap_level = tune_bootstrap_level

    def get_hyperparameter_space(self, X, y, trial: Trial, prefix: str = "") -> dict:
        """
        Define hyperparameter search space for CatBoost models.

        Parameters are selected to avoid wasting trials on bad configurations:
        - Learning rate: log-uniform. The lower end follows the rate CatBoost would choose for this many
          rows and trees, down to 1e-4 on small data, and the upper end stays 0.5. The default 0.03 is
          always inside the interval; see ``_catboost_learning_rate_bounds``
        - Tree structure: Only tuned if explicitly enabled (tune_tree_structure_type=True)
        - Boosting type: Only tuned if explicitly enabled (tune_boosting_type=True)
        - Loss function: Only tuned if explicitly enabled (tune_loss_function=True), see suggested_params_loss

        Args
        ----
        X : array-like
            Input features.
        y : array-like or pd.DataFrame
            Target variable.
        trial : optuna.trial.Trial
            Optuna trial object.
        prefix : str, optional
            Prefix for parameter names (for nested hyperparameter spaces).

        Returns
        -------
        dict
            Suggested hyperparameters for this trial.
        """
        min_depth, max_depth = utils.calc_range_tree_depth(X)
        current_params = self.get_params(deep=False)

        suggested_params = {
            prefix + "bootstrap_type": trial.suggest_categorical(
                prefix + "bootstrap_type", ("Bayesian", "MVS", "Bernoulli")
            ),
            # Follows CatBoost's automatic learning rate (rows and tree count). Small tables can go to
            # 1e-4; 0.03, the value default_parameters enqueues, is always inside the interval.
            prefix + "learning_rate": trial.suggest_float(
                prefix + "learning_rate",
                *_catboost_learning_rate_bounds(
                    X.shape[0], _iteration_count(current_params), getattr(self, "model_type", "regression")
                ),
                log=True,
            ),
            prefix + "random_strength": trial.suggest_float(prefix + "random_strength", 0, 2, log=False),
        }

        if self.tune_bootstrap_level:
            if suggested_params[prefix + "bootstrap_type"] == "Bernoulli":
                suggested_params[prefix + "subsample"] = trial.suggest_float(prefix + "subsample", 0.25, 1.0, log=False)
            elif suggested_params[prefix + "bootstrap_type"] == "Bayesian":
                suggested_params[prefix + "bagging_temperature"] = trial.suggest_float(
                    prefix + "bagging_temperature", 0.01, 10.0, log=True
                )

        if self.tune_tree_structure_type:
            suggested_params[prefix + "grow_policy"] = trial.suggest_categorical(
                prefix + "grow_policy", ("SymmetricTree", "Depthwise", "Lossguide")
            )
        else:
            suggested_params[prefix + "grow_policy"] = current_params.get("grow_policy") or "SymmetricTree"

        if suggested_params[prefix + "grow_policy"] != "SymmetricTree":
            suggested_params[prefix + "boosting_type"] = "Plain"
            if self.tune_boosting_type and not self.tune_tree_structure_type:
                warnings.warn(
                    f"tune_boosting_type=True has no effect: grow_policy is fixed to "
                    f"'{suggested_params[prefix + 'grow_policy']}' and Ordered boosting needs symmetric trees, "
                    "so boosting_type stays 'Plain'. Pass tune_tree_structure_type=True to tune it with "
                    "symmetric trees.",
                    UserWarning,
                )
        elif self.tune_boosting_type:
            suggested_params[prefix + "boosting_type"] = trial.suggest_categorical(
                prefix + "boosting_type", ("Plain", "Ordered")
            )
        else:
            suggested_params[prefix + "boosting_type"] = current_params.get("boosting_type") or "Plain"

        if suggested_params[prefix + "grow_policy"] == "Lossguide":
            suggested_params[prefix + "max_depth"] = max_depth
            (
                min_number_of_leaves,
                max_number_of_leaves,
            ) = utils.depth_to_leaves_for_lossguide(min_depth, max_depth)
            suggested_params[prefix + "max_leaves"] = trial.suggest_int(
                prefix + "max_leaves", min_number_of_leaves, max_number_of_leaves
            )
        else:
            suggested_params[prefix + "max_depth"] = trial.suggest_int(prefix + "max_depth", min_depth, max_depth)

        if self.tune_loss_function:
            suggested_params = self.suggested_params_loss(trial, suggested_params, y, prefix)

        module_logger.info(f"Suggested parameters in trial {trial.number}: {suggested_params}")

        return suggested_params

    def suggested_params_loss(self, trial: Trial, suggested_params: dict, y: pd.DataFrame, prefix: str) -> dict:
        """
        Adds loss-specific hyperparameters to the suggested parameters based on the target type.

        Args:
            trial : optuna.trial.Trial
                Optuna trial object.
            suggested_params : dict
                Current suggested parameters.
            y : pd.DataFrame
                Target data.
            prefix : str
                Parameter prefix.

        Returns:
            dict: Updated suggested parameters.
        """
        return suggested_params

    def additional_default_parameters(self, prefix: str = "") -> list[dict]:
        """
        Return one starting configuration per option added by the enabled ``tune_*`` flags.

        Every configuration is ``default_parameters`` with the option and the parameters it conditions set to
        standard values (CatBoost's defaults where they exist). ``default_parameters`` already contains the
        settings of branches the estimator fixes (a Lossguide policy, a fixed Focal or Tweedie loss). MotherTuner
        enqueues the configurations after the default parameters, so that TPE judges every option by a sensible
        configuration and not only by random samples.

        The Ordered boosting start (``tune_boosting_type``) is much more expensive than the other starts: Ordered
        boosting trains several times slower than Plain, so this one trial takes that much longer.

        Args:
            prefix : str, optional
                Optional prefix for parameter names.

        Returns:
            list[dict]: Starting configurations, empty if no ``tune_*`` flag is enabled.
        """
        defaults: dict = self.default_parameters(prefix=prefix)
        overrides: list[dict] = []
        if self.tune_tree_structure_type:
            overrides.append({"grow_policy": "Depthwise"})
            # 31 is CatBoost's default max_leaves for Lossguide
            overrides.append({"grow_policy": "Lossguide", "max_leaves": 31})
        # boosting_type is only sampled for symmetric trees; otherwise an Ordered start repeats the default trial
        grow_policy = cast(Any, self).get_params(deep=False).get("grow_policy") or "SymmetricTree"
        if self.tune_boosting_type and (self.tune_tree_structure_type or grow_policy == "SymmetricTree"):
            overrides.append({"grow_policy": "SymmetricTree", "boosting_type": "Ordered"})
        if self.tune_bootstrap_level:
            overrides.append({"bootstrap_type": "Bayesian", "bagging_temperature": 1.0})
            overrides.append({"bootstrap_type": "Bernoulli", "subsample": 0.66})
        if self.tune_loss_function:
            overrides.extend(self._loss_starting_parameters())

        return [{**defaults, **models_utils.add_prefix_to_dict_keys(override, prefix=prefix)} for override in overrides]

    def _loss_starting_parameters(self) -> list[dict]:
        """Starting configurations (without prefix) for the losses that ``suggested_params_loss`` can choose."""
        return []

    def _fixed_branch_parameters(self) -> dict:
        """
        Starting values (without prefix) of the conditional settings of branches that the estimator fixes.

        A fixed Lossguide policy still samples ``max_leaves``, and a fixed Focal or Tweedie loss with
        ``tune_loss_function=True`` samples its settings. The default trial and every start use these values,
        so that each start differs from the default trial only in its own option.
        """
        params: dict = cast(Any, self).get_params(deep=False)
        fixed: dict = {}
        if not self.tune_tree_structure_type and params.get("grow_policy") == "Lossguide":
            # Overrides SymmetricTree from the CatBoost defaults, so that the starts are recognized as Lossguide
            # and their max_leaves is clamped to the data-dependent search range
            fixed["grow_policy"] = "Lossguide"
            # 31 is CatBoost's default max_leaves for Lossguide
            fixed["max_leaves"] = params.get("max_leaves") or 31
        if self.tune_loss_function:
            fixed.update(self._fixed_loss_parameters())
        return fixed

    def _fixed_loss_parameters(self) -> dict:
        """Starting values (without prefix) of the settings of a fixed loss whose settings are tuned."""
        return {}

    def _loss_function_to_tune(self) -> Optional[str]:
        """
        Return the loss that loss tuning starts from, validated and without an empty settings section.

        This is ``loss_function_before_tuning`` once tuning has replaced ``loss_function`` with a sampled loss,
        otherwise ``loss_function``. "Focal:" is returned as "Focal", so the samplers keep the requested loss.
        If loss is None, normalizes to the default loss for the model and target type.

        Raises:
            ConfigurationError: If the loss is not compatible with loss tuning (for example after ``set_params``,
                which skips the check of the constructor).
        """
        params: dict = cast(Any, self).get_params(deep=False)
        loss_function: Optional[str] = params.get("loss_function_before_tuning") or params.get("loss_function")
        _validate_loss_function_tuning(loss_function, True, params["model_type"], params["target_type"])
        # Normalize None to default loss for the model type
        if loss_function is None:
            loss_function = utils.default_loss_function(params["model_type"], params["target_type"])
        return None if loss_function is None else loss_function.partition(":")[0]


class CatboostRegressorMother(CatBoostRegressor, _CatboostModelMotherBase, _CatboostHyperParams):
    """
    A custom implementation of CatBoostRegressor with extended functionality for hyperparameter tuning.

    This class extends the CatBoostRegressor and integrates with the Mother framework to provide
    dynamic hyperparameter tuning using Optuna. It supports loss-specific hyperparameter suggestions
    and post-processing for regression tasks.

    Methods
    -------
    default_parameters(prefix: str = "") -> dict
        Returns the default parameters for the CatBoostRegressor.
    get_params(deep=True) -> dict
        Returns the current parameters for the CatBoostRegressor.
    set_params(**params) -> self
        Sets the given parameters with new values.
    suggested_params_loss(trial, suggested_params, y, prefix) -> dict
        Adds loss-specific hyperparameters to the suggested parameters based on the target type.
    predict_uncertainty(X, n_ensembles=10, n_threads=1, uncertainty_for_opt=False) -> np.ndarray or pd.DataFrame
        Estimates target values and uncertainty.
    """

    _validates_loss_tuning_on_init = True

    def __init__(
        self,
        target_type: props.TargetType = "single_target",
        tune_tree_structure_type: bool = False,
        tune_boosting_type: bool = False,
        quantiles: list[float] | None = None,
        data_uncertainty: bool = False,
        model_type: props.ModelType = "regression",
        tune_loss_function: bool = False,
        tune_bootstrap_level: bool = False,
        loss_function_before_tuning: Optional[str] = None,
        **kwargs,
    ):
        """
        Initialize the CatboostRegressorMother.

        Args
        ----
        target_type : str, optional
            Target type ("single_target" or "multi_target"). Default: "single_target".

        tune_tree_structure_type : bool, optional
            Whether to tune grow_policy (SymmetricTree vs Depthwise vs Lossguide).
            Default: ``False`` (uses SymmetricTree which allows feature importance).

        tune_boosting_type : bool, optional
            Whether to tune boosting_type (Plain or Ordered). Default: ``False``. Ordered boosting only works with
            symmetric trees and makes every trial that uses it several times slower, so enable it only if the
            time is available (see ``_CatboostHyperParams``).

        tune_bootstrap_level : bool, optional
            Whether to tune bootstrap level parameters. Default: ``False``.

        quantiles : list[float] or None, optional
            Quantiles for multi-quantile regression. Default: ``None``.

        data_uncertainty : bool, optional
            Use RMSEWithUncertainty loss for data and model uncertainty. Default: ``False``.

        model_type : str, optional
            Model type (must be "regression"). Default: "regression".

        tune_loss_function : bool, optional
            Whether to tune loss function. Default: ``False`` (keeps loss function fixed).
            When ``True`` for single-target regression:

            - no ``loss_function`` (or the default "RMSE"): Optuna chooses between RMSE, MAE, LogCosh and,
              for non-negative targets, Tweedie with its ``variance_power``
            - ``loss_function="Tweedie"``: the loss is kept and its ``variance_power`` is tuned (CatBoost needs
              ``variance_power``, so a plain "Tweedie" only works with loss tuning)
            - other losses, and losses with settings (e.g. "Tweedie:variance_power=1.5", or the MultiQuantile
              loss created by ``quantiles``), raise a ConfigurationError; pass them with
              ``tune_loss_function=False``

            Multi-target regression has no alternative loss, so the flag has no effect there.

            **Recommendation**: The flag adds starts for MAE and LogCosh, which replace random start-up
            trials. Increase ``n_startup_trials`` of MotherTuner accordingly and ``n_trials_optuna`` to
            60-100.

        loss_function_before_tuning : str or None, optional
            Set by loss tuning, not by the user: the ``loss_function`` that loss tuning started from, after
            ``loss_function`` was replaced by a sampled loss. A tuned estimator therefore keeps the original
            request and can be cloned, rebuilt from ``get_params()`` and tuned again. Default: ``None``.

        The other ``tune_*`` flags add starting configurations as well (see ``_CatboostHyperParams``).

        **kwargs
            Additional CatBoostRegressor parameters.
        """
        # Initialize hyperparameter tuning configuration
        _CatboostHyperParams.__init__(
            self, tune_boosting_type, tune_tree_structure_type, tune_loss_function, tune_bootstrap_level
        )

        # set the correct model_type
        if model_type != "regression":
            # model_type is implemented for the consistent design with the classifier
            raise ValueError("model_type for CatboostRegressorMother must be 'regression'.")
        self.model_type = model_type

        self.target_type = target_type
        self.data_uncertainty = data_uncertainty
        self.loss_function_before_tuning = loss_function_before_tuning

        if quantiles is not None:
            if self.data_uncertainty:
                module_logger.error("data_uncertainty cannot be True when quantiles are given. It'll be reset")
                self.data_uncertainty = False
            # multi-quantile regression
            # Validate quantiles
            if not all(0 < q < 1 for q in quantiles):
                raise ValueError("Quantiles must be a list of floats between 0 and 1.")
            # Store original quantiles for sklearn clone compatibility (get_params/set_params round-trip).
            # Store the original quantiles exactly as passed (for cloning compatibility).
            self.quantiles = quantiles
            # Build extended list: ensure 0.5 for median and DEFAULT_QUANTILES (0.25, 0.75) for IQR.
            quantiles_processed = list(quantiles)

            for q in DEFAULT_QUANTILES:
                if q not in quantiles_processed:
                    quantiles_processed.append(q)
            quantiles_processed.sort()

            module_logger.info(
                "Using quantile regression with mandatory default quantiles %s and user quantiles %s; "
                "final quantiles used by the model: %s",
                DEFAULT_QUANTILES,
                self.quantiles,
                quantiles_processed,
            )

            self._quantiles_processed = quantiles_processed

            if "loss_function" not in kwargs:
                kwargs["loss_function"] = f"MultiQuantile:alpha={', '.join(map(str, quantiles_processed))}"
        else:
            self.quantiles = None
            self._quantiles_processed = None

        if data_uncertainty and quantiles is None:
            kwargs["loss_function"] = "RMSEWithUncertainty"
        elif "loss_function" not in list(kwargs):
            # A specific loss not given. Use the default loss function
            module_logger.warning("No loss_function specified. Using default loss function based on target type.")
            kwargs["loss_function"] = utils.default_loss_function(self.model_type, self.target_type)

        # Validate loss function + tuning compatibility; after tuning the request is the loss before tuning
        _validate_loss_function_tuning(
            loss_function_before_tuning or kwargs.get("loss_function"),
            tune_loss_function,
            self.model_type,
            self.target_type,
        )

        # handle posterior_sampling for uncertainty
        if "posterior_sampling" not in kwargs.keys():
            kwargs["posterior_sampling"] = True

        for key, val in self._catboost_default_parameters().items():
            if key not in list(kwargs):
                kwargs[key] = val

        CatBoostRegressor.__init__(self, **kwargs)

    def __getstate__(self):
        state = super(CatBoostRegressor, self).__getstate__()
        state.update(
            {
                "target_type": self.target_type,
                "tune_boosting_type": self.tune_boosting_type,
                "tune_loss_function": self.tune_loss_function,
                "model_type": self.model_type,
                "quantiles": self.quantiles,
                "_quantiles_processed": getattr(self, "_quantiles_processed", None),
                "data_uncertainty": self.data_uncertainty,
                "tune_tree_structure_type": self.tune_tree_structure_type,
                "tune_bootstrap_level": self.tune_bootstrap_level,
                "loss_function_before_tuning": self.loss_function_before_tuning,
            }
        )
        return state

    def __setstate__(self, state):
        self.target_type = state.pop("target_type", "single_target")
        self.tune_boosting_type = state.pop("tune_boosting_type", False)
        self.tune_loss_function = state.pop("tune_loss_function", False)
        self.loss_function_before_tuning = state.pop("loss_function_before_tuning", None)
        self.model_type = state.pop("model_type", "regression")
        self.quantiles = state.pop("quantiles", None)
        self._quantiles_processed = state.pop("_quantiles_processed", None)
        self.data_uncertainty = state.pop("data_uncertainty", False)
        self.tune_tree_structure_type = state.pop("tune_tree_structure_type", False)
        self.tune_bootstrap_level = state.pop("tune_bootstrap_level", False)

        super(CatBoostRegressor, self).__setstate__(state)

    def get_params(self, deep=True):
        """
        Returns the current parameters for the CatBoostRegressor.

        Args:
            deep : bool, optional
                Whether to return parameters of subobjects.

        Returns:
            dict: Parameter names mapped to their values.
        """
        params = super().get_params(deep=deep)
        params.update(
            {
                "quantiles": self.quantiles,
                "target_type": self.target_type,
                "tune_boosting_type": self.tune_boosting_type,
                "tune_loss_function": self.tune_loss_function,
                "model_type": self.model_type,
                "data_uncertainty": self.data_uncertainty,
                "tune_tree_structure_type": self.tune_tree_structure_type,
                "tune_bootstrap_level": self.tune_bootstrap_level,
                "loss_function_before_tuning": self.loss_function_before_tuning,
            }
        )

        return params

    def set_params(self, **params):
        """
        Sets the given parameters with new values.

        Args:
            **params
                Parameters to set.

        Returns:
            self
        """
        our_params = [
            "target_type",
            "tune_boosting_type",
            "tune_loss_function",
            "model_type",
            "quantiles",
            "data_uncertainty",
            "tune_tree_structure_type",
            "tune_bootstrap_level",
            "loss_function_before_tuning",
        ]

        # A loss set without the loss tuning started from replaces the request of an earlier tuning
        if "loss_function" in params and "loss_function_before_tuning" not in params:
            self.loss_function_before_tuning = None

        for param in our_params:
            if param in params:
                setattr(self, param, params[param])

                params.pop(param)

        return super().set_params(**params)

    def default_parameters(self, prefix: str = "") -> dict:
        """
        Returns the default recommended parameters for the CatBoostRegressor.

        Besides the CatBoost defaults, they contain the starting values of the settings of branches the estimator
        fixes: ``max_leaves`` for a Lossguide policy and ``variance_power`` (1.5) for a fixed Tweedie loss.

        Args:
            prefix : str, optional
                Optional prefix for parameter names.

        Returns:
            dict: Default parameters.
        """
        return models_utils.add_prefix_to_dict_keys(
            {**self._catboost_default_parameters(), **self._fixed_branch_parameters()}, prefix=prefix
        )

    def _catboost_default_parameters(self) -> dict:
        """CatBoost parameters (without prefix) that the constructor sets unless they are given."""
        return {
            "learning_rate": 0.03,
            "bootstrap_type": "MVS",
            "random_strength": 1,
            "grow_policy": "SymmetricTree",
            "boosting_type": "Plain",
            "max_depth": 6,
            "loss_function": "RMSE" if self.target_type != "multi_target" else "MultiRMSEWithMissingValues",
        }

    def suggested_params_loss(self, trial: Trial, suggested_params: dict, y: pd.DataFrame, prefix: str) -> dict:
        """
        Adds loss-specific hyperparameters to the suggested parameters based on the target type.

        For single-target regression with the default loss (RMSE), the loss is chosen from RMSE, MAE, LogCosh
        and, if all targets are non-negative, Tweedie. With a fixed ``loss_function="Tweedie"`` only its
        ``variance_power`` is tuned. Tweedie's ``variance_power`` is sampled from CatBoost's valid range (1, 2).
        The loss that tuning started from is returned as ``loss_function_before_tuning``, so the tuned
        estimator keeps the request.

        Args:
            trial : optuna.trial.Trial
                Optuna trial object.
            suggested_params : dict
                Current suggested parameters.
            y : pd.DataFrame
                Target data.
            prefix : str
                Parameter prefix.

        Returns:
            dict: Updated suggested parameters.

        Raises:
            ConfigurationError: If the loss function of the estimator is not compatible with loss tuning (for
                example after ``set_params``, which skips the check of the constructor).
        """
        if self.target_type != "single_target":
            return suggested_params

        loss_function = self._loss_function_to_tune()

        if loss_function == "Tweedie":
            suggested_loss_function = loss_function
        else:
            losses_for_optim = ["RMSE", "MAE", "LogCosh"]
            if np.all(y >= 0):
                module_logger.debug(
                    "Appending Tweedie loss function to hyperparameter tuning since all values are positive"
                )
                losses_for_optim.append("Tweedie")
            suggested_loss_function = trial.suggest_categorical(prefix + "loss_function", losses_for_optim)

        if suggested_loss_function == "Tweedie":
            variance_power = trial.suggest_float(prefix + "Tweedie:variance_power", 1.000001, 1.999999)
            suggested_loss_function = "Tweedie:variance_power=" + str(variance_power)

        suggested_params[prefix + "loss_function"] = suggested_loss_function
        suggested_params[prefix + "loss_function_before_tuning"] = loss_function

        return suggested_params

    def _loss_starting_parameters(self) -> list[dict]:
        """
        Starting configurations for loss tuning.

        With the default loss, one start each for MAE and LogCosh. Tweedie gets no start, because it is only
        offered for non-negative targets, which are unknown here. A fixed Tweedie loss gets no start; its
        ``variance_power`` start is part of ``default_parameters``.
        """
        if self.target_type != "single_target" or self._loss_function_to_tune() == "Tweedie":
            return []
        return [{"loss_function": "MAE"}, {"loss_function": "LogCosh"}]

    def _fixed_loss_parameters(self) -> dict:
        """``variance_power`` of a fixed Tweedie loss."""
        if self.target_type != "single_target" or self._loss_function_to_tune() != "Tweedie":
            return {}
        return {"Tweedie:variance_power": _TWEEDIE_VARIANCE_POWER_START}

    def predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """
        Predicts target values.

        Args:
            X : pd.DataFrame
                Input data.

        Returns:
            np.ndarray : Predictions
        """

        if self._init_params["loss_function"] == "RMSEWithUncertainty":
            return super().predict(data=X, **kwargs)[:, 0]  # first column
        elif self.quantiles is not None:
            # for quantile regression - return the median prediction
            return super().predict(data=X, **kwargs)[:, self._quantiles_processed.index(0.5)]
        else:
            return super().predict(data=X, **kwargs)

    def _virtual_ensemble_members(self, X: pd.DataFrame, n_ensembles: int, n_threads: int) -> np.ndarray:
        """CatBoost virtual-ensemble predictions, including for losses that reject the API.

        ``virtual_ensembles_predict`` refuses MultiRMSE. The members are still the ones
        CatBoost builds for a single target (``ApplyVirtualEnsembles``): every member
        contains the trees ``[0, begin)``, ``begin = tree_count - period * count`` and
        ``period = tree_count // (2 * count)``. Member ``k`` then adds the slices
        ``[begin, begin + (k + 1) * period)`` and, except for the last member, multiplies
        by ``(1 - learning_rate * model_shrink_rate) ** (end - tree_count)``. The trees
        overlap. The last member is the full model.

        CatBoost rejects a count that needs more than the fitted trees (two trees per
        ensemble). The count used here is the largest one CatBoost would accept, at most
        ``n_ensembles``.

        Returns:
            Array of shape ``(count, n_samples, n_targets)``.
        """
        tree_count = int(self.tree_count_)
        requested = int(n_ensembles)
        if requested < 1:
            raise ValueError(f"n_ensembles must be >= 1, got {n_ensembles}.")
        count = min(requested, tree_count // 2)
        if count < 1:
            raise ValueError(f"Not enough trees ({tree_count}) for {requested} virtual ensembles.")
        if count != requested:
            module_logger.warning(
                "Using %s virtual ensembles for %s trees; %s ensembles need at least %s trees.",
                count,
                tree_count,
                requested,
                2 * requested,
            )
        period = tree_count // (2 * count)
        begin = tree_count - period * count
        params = self.get_all_params()
        shrink = float(params["learning_rate"]) * float(params["model_shrink_rate"])

        def prediction(start: int, end: int) -> np.ndarray:
            values = np.asarray(
                self.predict(X, ntree_start=start, ntree_end=end, thread_count=n_threads, verbose=False)
            )
            if values.ndim == 1:
                return values.reshape(-1, 1)
            return values

        cumulative = prediction(0, begin)
        members: list[np.ndarray] = []
        for member_index in range(count):
            start = begin + member_index * period
            end = start + period
            cumulative = cumulative + prediction(start, end)
            if member_index != count - 1:
                members.append(cumulative * (1.0 - shrink) ** (end - tree_count))
            else:
                members.append(cumulative.copy())
        return np.stack(members, axis=0)

    def predict_uncertainty(
        self,
        X: pd.DataFrame,
        n_ensembles: int = 10,
        n_threads: int = 1,
        uncertainty_for_opt: bool = False,
        return_quantiles: bool = False,
    ) -> pd.DataFrame | np.ndarray | tuple[pd.DataFrame, np.ndarray]:
        """
        Estimate targets and uncertainty for regression.

        Args:
            X : pd.DataFrame
                Input data.
            n_ensembles : int, optional
                Number of ensembles.
            n_threads : int, optional
                Number of threads.
            uncertainty_for_opt : bool, optional
                If True, return only the uncertainty for optimization as a one-dimensional numpy array:
                ``knowledge_uncertainty`` (for several targets its maximum over the targets), or
                ``total_uncertainty`` for quantile regression.
            return_quantiles : bool, optional
                If True and using quantile regression, return tuple (output_df, quantile_array).

        Returns:
            pd.DataFrame | np.ndarray | tuple[pd.DataFrame, np.ndarray]: Predictions with uncertainty.
                Returns a tuple (uncertainty_df, quantile_array) only when
                return_quantiles=True and quantile regression is used, and a numpy array when
                uncertainty_for_opt=True; otherwise returns pd.DataFrame.
        """
        quantile_array = None
        X = _as_dataframe(X, self)
        # Get predictions from the model's predict method
        model_predictions = self.predict(X)

        if self.quantiles is not None:
            # Use the model's predict method to get multi-quantile predictions
            # return samples-by-quantiles prediction
            quantile_array = super().predict(X)
            module_logger.debug("Shape of predictions: %s", quantile_array.shape)
            if quantile_array.shape[1] != len(self._quantiles_processed):
                logging.warning("Mismatch between predictions and quantiles. Check model configuration.")

            # For quantile-based regression, the interquartile range (IQR) represents
            # the total uncertainty. In this implementation quantile regression
            # does not provide a natural decomposition into knowledge (epistemic) and
            # data (aleatoric) uncertainty components. Therefore, these fields are set
            # to None. The 'total_uncertainty' column contains the IQR (Q3 - Q1)
            # which is the primary uncertainty measure.
            # For detailed uncertainty decomposition, consider using RMSEWithUncertainty
            # loss or ensemble-based approaches (virtual ensembles).
            uncertainty_df = pd.DataFrame(
                {
                    "pred": model_predictions,
                    "mean_predictions": None,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": None,
                    "total_uncertainty": quantile_array[:, self._quantiles_processed.index(0.75)]
                    - quantile_array[:, self._quantiles_processed.index(0.25)],
                },
                index=X.index,
            )

        elif self.target_type == "single_target":
            uncertainty_df = utils.get_virtual_prediction(
                X=X,
                model=self,
                virtual_ensembles_count=n_ensembles,
                thread_count=n_threads,
            )
            # set the index of data frame
            uncertainty_df.index = X.index
            # Insert one column with model predictions
            uncertainty_df.insert(0, "pred", model_predictions)

        elif self.target_type == "multi_target":
            # MultiRMSE rejects virtual_ensembles_predict. The members are the same
            # overlapping virtual ensembles CatBoost uses for a single target, and
            # knowledge uncertainty is their standard deviation. CatBoost reports that
            # quantity as a variance; the single-target path returns its square root.
            module_logger.info("Estimating multi-target knowledge uncertainty from virtual ensembles")
            members = self._virtual_ensemble_members(X, n_ensembles, n_threads)
            mean_values = members.mean(axis=0)
            knowledge_values = members.std(axis=0, ddof=0)
            n_targets = mean_values.shape[1]
            mean_predictions = pd.DataFrame(mean_values, index=X.index)
            knowledge_uncertainty = pd.DataFrame(knowledge_values, index=X.index)
            mean_predictions.columns = [f"target_{i}_mean_predictions" for i in range(n_targets)]
            knowledge_uncertainty.columns = [f"target_{i}_knowledge_uncertainty" for i in range(n_targets)]
            target_indices = [str(i) for i in range(n_targets)]

            module_logger.info(f"Shape of mean_predictions: {mean_predictions.shape}")
            module_logger.info(f"Number of targets: {n_targets}")

            if len(target_indices) != mean_predictions.shape[1]:
                raise ValueError(
                    f"Length mismatch: target_indices has {len(target_indices)} elements, "
                    f"but mean_predictions has {mean_predictions.shape[1]} columns."
                )

            if isinstance(model_predictions, np.ndarray) and model_predictions.ndim == 1:
                model_predictions = model_predictions.reshape(-1, 1)
            y_pred_df = pd.DataFrame(model_predictions, index=X.index)
            y_pred_df.columns = [f"target_{idx}_pred" for idx in target_indices]

            # Keep the multi-target output schema aligned with single-target output.
            # Data and total uncertainty are currently unavailable in this path.
            data_uncertainty = pd.DataFrame(
                np.nan,
                index=X.index,
                columns=[f"target_{idx}_data_uncertainty" for idx in target_indices],
            )
            total_uncertainty = pd.DataFrame(
                np.nan,
                index=X.index,
                columns=[f"target_{idx}_total_uncertainty" for idx in target_indices],
            )

            # Concat in order: predictions, then means, then uncertainties
            uncertainty_df = pd.concat(
                [
                    y_pred_df,
                    mean_predictions,
                    knowledge_uncertainty,
                    data_uncertainty,
                    total_uncertainty,
                ],
                axis=1,
            )
        else:
            raise ValueError(f"Unsupported target type: {self.target_type}")

        if uncertainty_for_opt:
            if self.target_type == "multi_target":
                module_logger.warning(
                    "uncertainty_for_opt=True for multi-target regression: "
                    "returning max of per-target knowledge_uncertainty as knowledge_uncertainty."
                )
                ku_cols = [c for c in uncertainty_df.columns if c.endswith("_knowledge_uncertainty")]
                return uncertainty_df[ku_cols].astype(float).max(axis=1).to_numpy()
            elif self.quantiles is not None:
                return np.asarray(uncertainty_df["total_uncertainty"], dtype=float)
            else:
                return np.asarray(uncertainty_df["knowledge_uncertainty"], dtype=float)

        # Check if should return quantile array along with standard output
        if return_quantiles and quantile_array is not None:
            return uncertainty_df, quantile_array

        return uncertainty_df


class CatboostGaussianProcessRegressorMother(CatBoostRegressor, _CatboostModelMotherBase, _CatboostHyperParams):
    """
    Scikit-learn-compatible CatBoost Gaussian Process Regressor for Uncertainty Estimation.

    This estimator uses CatBoost's `sample_gaussian_process` method to perform
    Gaussian Process regression using an ensemble of CatBoost models, as described in
    "Gradient Boosting Performs Gaussian Process Inference" (https://arxiv.org/abs/2206.05608).
    It provides mean predictions and epistemic (knowledge) uncertainty estimates, and
    integrates with the Mother framework for hyperparameter optimization and uncertainty-aware workflows.

    After fitting, the posterior samples are merged into this estimator as a single CatBoost model whose
    plain prediction is the mean over the samples. Each sample occupies a contiguous range of trees in the
    merged model; the ranges are stored in the model metadata, so per-sample predictions and the knowledge
    uncertainty remain available after pickling or ``save_model``/``load_model``.

    Setting the number of threads for fitting is currently not supported. ``sample_gaussian_process`` has no
    ``thread_count`` argument and trains the posterior samples one after another, each with CatBoost's default
    of all available cores. A ``thread_count`` passed to this estimator is accepted and stored, but it does not
    limit the cores used by ``fit``. The prediction methods accept ``thread_count`` as in
    ``CatBoostRegressor.predict``.

    Attributes
    ----------
    posterior_tree_ranges_ : list of tuple of int
        ``(ntree_start, ntree_end)`` of every posterior sample in the merged model.
    gp_params : dict
        Dictionary of parameters used for sampling and fitting.

    Methods
    -------
    fit(X, y)
        Fit the ensemble of CatBoost models using Gaussian Process sampling.
    predict(X)
        Predict mean.
    predict_posterior_samples(X)
        Predict with every posterior sample individually.
    predict_uncertainty(X, uncertainty_for_opt=False)
        Estimate mean and uncertainty.
    get_params(deep=True)
        Get estimator parameters (scikit-learn API).
    set_params(**params)
        Set estimator parameters (scikit-learn API).
    get_hyperparameter_space(X, y, trial, prefix="")
        Defines the Optuna hyperparameter search space for this estimator.
    __getstate__()
        Support for pickling.
    __setstate__(state)
        Support for unpickling.
    """

    _POSTERIOR_SAMPLES_METADATA_KEY: str = "mother_gp_posterior_samples"
    # CatBoost's default for iterations; it is not exposed in Python and get_params() omits unset parameters
    _CATBOOST_DEFAULT_ITERATIONS: int = 1000
    # Upper bound of the tuned max_depth: 1,024 leaves per tree, about 80 MB of leaf values for 10 posterior samples
    # of 1,000 trees (depth 16 would need about 5 GB)
    _MAX_TUNED_DEPTH: int = 10

    def __init__(
        self,
        samples: int = 10,
        prior_iterations: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 6,
        sigma: float = 0.1,
        delta: float = 0,
        random_strength: float = 0.1,
        random_score_type: str = "Gumbel",
        eps: float = 1e-4,
        verbose: bool = False,
        model_type: str = "regression",
        target_type: props.TargetType = "single_target",
        **kwargs: Any,
    ) -> None:
        """
        Initialize CatboostGaussianProcessRegressorMother.

        Args:
            samples : int, default=10
                Number of posterior samples (ensemble size).
            prior_iterations : int, default=100
                Number of boosting iterations for prior. The remaining ``iterations - prior_iterations`` trees
                (CatBoost's ``iterations``, default 1000) form the posterior part of every sample.
            learning_rate : float, default=0.1
                Learning rate for boosting.
            max_depth : int, default=6
                Tree depth.
            sigma : float, default=0.1
                Kernel variance parameter.
            delta : float, default=0
                Noise variance parameter.
            random_strength : float, default=0.1
                Randomness strength for splits.
            random_score_type : str, default="Gumbel"
                Type of random score for splits.
            eps : float, default=1e-4
                Numerical stability parameter.
            verbose : bool, default=False
                Whether to print training logs during fitting.
            model_type : str, default="regression"
                The type of model. For compatibility with the Mother framework.
            target_type : str, default="single_target"
                Target type (must be "single_target").
            **kwargs : dict
                Additional parameters for CatBoost's `sample_gaussian_process` method.

        Note:
            ``tune_boosting_type``, ``tune_tree_structure_type``, ``tune_loss_function``, and ``tune_bootstrap_level``
            are not accepted here: GP posterior sampling requires a fixed
            ``boosting_type``/``grow_policy``/``loss_function`` and ignores bootstrap levels, so there is nothing for
            them to toggle. They are always ``False`` (see ``get_hyperparameter_space``
            for the GP-specific hyperparameters that *are* tunable: ``learning_rate``, ``prior_iterations``,
            ``sigma``, ``delta``, ``random_score_type``).
        """
        # GP posterior sampling requires a fixed boosting_type/grow_policy/loss_function,
        # so these tuning flags are always forced off (see get_hyperparameter_space
        # for the GP-specific hyperparameters that *are* tunable: learning_rate, max_depth, prior_iterations,
        # sigma, delta, random_score_type). Reject them here (same as set_params)
        # instead of silently forwarding them into **kwargs -> CatBoostRegressor, where an
        # unsupported name would only surface as a confusing failure during fit().
        unsupported_tune_params: set[str] = {
            "tune_boosting_type",
            "tune_tree_structure_type",
            "tune_loss_function",
            "tune_bootstrap_level",
        } & set(kwargs)
        if unsupported_tune_params:
            raise ValueError(
                f"CatboostGaussianProcessRegressorMother does not support {sorted(unsupported_tune_params)}: "
                "GP posterior sampling requires a fixed boosting_type/grow_policy/loss_function, "
                "so these flags are always False and cannot be set."
            )

        _CatboostHyperParams.__init__(
            self,
            tune_boosting_type=False,
            tune_tree_structure_type=False,
            tune_loss_function=False,
            tune_bootstrap_level=False,
        )

        # Check for 'model_type'
        if model_type != "regression":
            raise ValueError("model_type for CatboostGaussianProcessRegressorMother must be 'regression'.")

        if target_type != "single_target":
            raise ValueError(
                "target_type for CatboostGaussianProcessRegressorMother must be 'single_target'. "
                "Multi-target regression is not supported."
            )

        self.model_type = model_type
        self.target_type = target_type

        # Store GP-specific parameters as instance attributes
        self.samples = samples
        self.prior_iterations = prior_iterations
        self.sigma = sigma
        self.delta = delta
        self.eps = eps

        # Build parameters for CatBoostRegressor initialization
        catboost_params: dict[str, Any] = {
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "random_strength": random_strength,
            "random_score_type": random_score_type,
            "verbose": verbose,
        }

        # Add any additional kwargs
        catboost_params.update(kwargs)

        # Add default parameters that aren't already set; the GP-specific ones are attributes, not CatBoost params
        gp_only_params: set[str] = {"samples", "prior_iterations", "sigma", "delta", "eps"}
        for key, val in self.default_parameters().items():
            if key not in catboost_params and key not in gp_only_params:
                catboost_params[key] = val

        # Initialize CatBoostRegressor properly to ensure _init_params is set
        CatBoostRegressor.__init__(self, **catboost_params)

        # Store parameters for GP functionality (used in fit method)
        self.gp_params: dict[str, Any] = {
            "samples": samples,
            "prior_iterations": prior_iterations,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "sigma": sigma,
            "delta": delta,
            "random_strength": random_strength,
            "random_score_type": random_score_type,
            "eps": eps,
            "verbose": verbose,
        }

    def get_params(self, deep: bool = True) -> dict:
        """
        Get parameters for this estimator.

        Args:
            deep (bool): Whether to return parameters of subobjects.

        Returns:
            dict: Parameter names mapped to their values.
        """
        # Get base CatBoost parameters
        base_params: dict[str, Any] = super().get_params(deep=deep)

        # Add our custom parameters
        custom_params: dict[str, Any] = {
            "model_type": self.model_type,
            "target_type": self.target_type,
            "samples": self.samples,
            "prior_iterations": self.prior_iterations,
            "sigma": self.sigma,
            "delta": self.delta,
            "eps": self.eps,
        }

        # Merge parameters
        base_params.update(custom_params)
        return base_params

    def set_params(self, **params: Any) -> "CatboostGaussianProcessRegressorMother":
        """
        Set parameters for this estimator.

        Args:
            **params: Parameters to set.

        Returns:
            self
        """
        # Handle our custom parameters
        custom_param_names: set[str] = {
            "model_type",
            "target_type",
            "samples",
            "prior_iterations",
            "sigma",
            "delta",
            "eps",
        }

        # tune_boosting_type/tune_tree_structure_type/tune_loss_function are not accepted
        # by this estimator at all (GP posterior sampling requires a fixed boosting_type/
        # grow_policy/loss_function; other hyperparameters like learning_rate, prior_iterations,
        # sigma, delta, and random_score_type are still tunable via
        # get_hyperparameter_space); reject attempts to set them instead of silently
        # forwarding them to CatBoost's set_params, where an unsupported name would only
        # surface as a confusing failure during fit().
        unsupported_tune_params: set[str] = {
            "tune_boosting_type",
            "tune_tree_structure_type",
            "tune_loss_function",
            "tune_bootstrap_level",
        } & set(params)
        if unsupported_tune_params:
            raise ValueError(
                f"CatboostGaussianProcessRegressorMother does not support {sorted(unsupported_tune_params)}: "
                "GP posterior sampling requires a fixed boosting_type/grow_policy/loss_function, "
                "so these flags are always False and cannot be set."
            )

        # Stage custom-attribute and gp_params updates; only commit them once
        # super().set_params() actually succeeds. Otherwise a call that also includes an
        # unsupported CatBoost key (e.g. set_params(learning_rate=0.5, invalid_param=...))
        # could raise from the parent while leaving self/gp_params partially updated and
        # CatBoost's own parameters untouched -- a later fit() would then silently run
        # with a half-applied update.
        staged_custom_attrs: dict[str, Any] = {key: params[key] for key in custom_param_names if key in params}
        staged_gp_params: dict[str, Any] = {key: value for key, value in params.items() if key in self.gp_params}
        remaining_params: dict[str, Any] = {
            key: value for key, value in params.items() if key not in custom_param_names
        }

        # Let parent handle remaining parameters
        if remaining_params:
            super().set_params(**remaining_params)

        # Keep gp_params in sync with every key fit() actually reads from it (learning_rate,
        # max_depth, random_strength, random_score_type, verbose -- plus the custom GP
        # params above), not just the ones tracked as instance attributes. Otherwise
        # set_params()/Optuna updates would only patch CatBoost's own _init_params and
        # fit() would keep using the stale constructor-time gp_params values.
        self.gp_params.update(staged_gp_params)
        for key, value in staged_custom_attrs.items():
            setattr(self, key, value)

        return self

    def default_parameters(self, prefix: str = "") -> dict:
        """
        Return default hyperparameters for CatboostGaussianProcessRegressorMother.

        Args:
            prefix : str
                Optional prefix for parameter names.

        Returns:
            dict: Default parameters.
        """
        # Defaults of catboost.core.sample_gaussian_process for the parameters in get_hyperparameter_space; the
        # other GP parameters are not listed so that the first tuning trial keeps the values set by the user
        tunable_defaults: dict[str, Any] = {
            "learning_rate": 0.1,
            "max_depth": 6,
            "prior_iterations": 100,
            "sigma": 0.1,
            "delta": 0,
            "random_score_type": "Gumbel",
        }
        # Hardcoded by sample_gaussian_process for every model it trains, so they cannot be tuned
        fixed_settings: dict[str, Any] = {
            "bootstrap_type": "No",
            "grow_policy": "SymmetricTree",
            "boosting_type": "Plain",
            "loss_function": "RMSE",
        }
        base_defaults: dict[str, Any] = {**tunable_defaults, **fixed_settings}

        return models_utils.add_prefix_to_dict_keys(base_defaults, prefix=prefix)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CatboostGaussianProcessRegressorMother":
        """
        Fit the CatboostGaussianProcessRegressorMother.

        Args:
            X : pd.DataFrame
                Training data, also as numpy array or scipy sparse matrix as in CatBoostRegressor. Missing
                values are handled by CatBoost.
            y : pd.Series
                Target values, which must not contain missing values.

        Returns:
            self
        """
        if self.target_type != "single_target":
            raise ValueError(
                "target_type for CatboostGaussianProcessRegressorMother must be 'single_target'. "
                "Multi-target regression is not supported."
            )

        # X is only validated: the converted array would drop the DataFrame column names that CatBoost
        # uses to match prediction columns by name
        _, y = check_X_y(X, y, accept_sparse=True, ensure_2d=True, dtype=None, ensure_all_finite="allow-nan")
        if isinstance(X, sparse.spmatrix):
            # sample_gaussian_process calls len(X), which scipy sparse matrices do not support
            X = pd.DataFrame.sparse.from_spmatrix(X)
        elif sparse.issparse(X):
            raise TypeError(
                f"{type(X).__name__} is not supported by CatBoost; pass a scipy sparse matrix such as csr_matrix."
            )
        params: dict[str, Any] = self.get_params()
        total_iterations: int = self._total_iterations()
        posterior_iterations: int = total_iterations - self.prior_iterations
        if posterior_iterations < 1:
            raise ValueError(
                f"prior_iterations ({self.prior_iterations}) must be smaller than the number of iterations "
                f"({total_iterations}), so that each posterior sample has at least one posterior tree."
            )

        module_logger.warning(
            f"Parameter prior_iterations set to: {self.prior_iterations}, "
            f"automatically updating posterior_iterations to: {posterior_iterations}."
        )

        posterior_samples: list[CatBoostRegressor] = catboost.core.sample_gaussian_process(
            X=X,
            y=y,
            samples=self.samples,
            posterior_iterations=posterior_iterations,
            prior_iterations=self.prior_iterations,
            learning_rate=self.gp_params["learning_rate"],
            depth=self.gp_params["max_depth"],
            sigma=self.sigma,
            delta=self.delta,
            random_strength=self.gp_params["random_strength"],
            random_score_type=self.gp_params["random_score_type"],
            eps=self.eps,
            verbose=self.gp_params["verbose"],
            random_seed=params.get("random_seed", params.get("random_state")),
            cat_features=params.get("cat_features"),
            text_features=params.get("text_features"),
            embedding_features=params.get("embedding_features"),
        )
        self._merge_posterior_samples(posterior_samples)
        # feature_importances_ is a cached attribute, not part of the model; CatBoostRegressor.fit fills it
        # with this same call as its last step, and load_model leaves it unset
        self.get_feature_importance(type="PredictionValuesChange")
        return self

    def _total_iterations(self) -> int:
        """Return the number of trees per posterior sample, with the same aliases and default as CatBoost."""
        params: dict[str, Any] = self.get_params()
        return next(
            (params[key] for key in ("iterations", "n_estimators", "num_boost_round", "num_trees") if params.get(key)),
            self._CATBOOST_DEFAULT_ITERATIONS,
        )

    def _merge_posterior_samples(self, posterior_samples: list[CatBoostRegressor]) -> None:
        """
        Merge the posterior samples into this estimator as a single CatBoost model.

        The merged model is the sum of the samples with weight ``1 / n_samples`` each, so its plain prediction
        is the posterior mean. The tree range and bias of every sample are taken from the sample itself, so
        samples with different tree counts (e.g. after early stopping) are reconstructed correctly.

        Args:
            posterior_samples : list[CatBoostRegressor]
                Fitted posterior samples as returned by ``catboost.core.sample_gaussian_process``.
        """
        if not posterior_samples:
            raise ValueError("At least one posterior sample is required.")

        tree_ends: np.ndarray = np.cumsum([model.tree_count_ for model in posterior_samples])
        layout: dict[str, list[Any]] = {
            "tree_ranges": [
                [int(end - model.tree_count_), int(end)] for model, end in zip(posterior_samples, tree_ends)
            ],
            "biases": [float(model.get_scale_and_bias()[1]) for model in posterior_samples],
        }
        weight: float = 1.0 / len(posterior_samples)
        merged: CatBoostRegressor = catboost.sum_models(posterior_samples, weights=[weight] * len(posterior_samples))
        self.load_model(blob=merged._serialize_model())
        self.get_metadata()[self._POSTERIOR_SAMPLES_METADATA_KEY] = json.dumps(layout)

    def _posterior_samples_layout(self) -> dict[str, list[Any]]:
        """Return the tree ranges and biases of the posterior samples stored in the model metadata."""
        if not self.is_fitted():
            raise RuntimeError("Model has not been fitted yet. Call 'fit' first.")
        layout: Optional[str] = dict(self.get_metadata()).get(self._POSTERIOR_SAMPLES_METADATA_KEY)
        if layout is None:
            raise RuntimeError(
                "The CatBoost model contains no posterior sample layout. "
                "It was not fitted by CatboostGaussianProcessRegressorMother."
            )
        return json.loads(layout)

    @property
    def posterior_tree_ranges_(self) -> list[tuple[int, int]]:
        """``(ntree_start, ntree_end)`` of every posterior sample in the merged model."""
        return [(start, end) for start, end in self._posterior_samples_layout()["tree_ranges"]]

    def predict(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        """
        Predict regression targets.

        Args:
            X : pd.DataFrame
                Input data.
            **kwargs
                Additional keyword arguments passed to CatBoostRegressor.predict().
                Examples: prediction_type ("RawFormulaVal" or "Exponent"), thread_count, etc.

        Returns:
            np.ndarray: Mean prediction over all posterior samples.
        """
        if not self.is_fitted():
            module_logger.error("Prediction requested before model was fitted. Call 'fit' before 'predict'.")
            raise RuntimeError("Model has not been fitted yet. Call 'fit' before 'predict'.")

        if kwargs.get("prediction_type", "RawFormulaVal") != "RawFormulaVal":
            # A non-linear transform of the mean is not the mean of the transformed samples
            return self.predict_posterior_samples(X, **kwargs).mean(axis=0)
        return super().predict(X, **kwargs)

    def predict_posterior_samples(self, X: pd.DataFrame, **kwargs: Any) -> np.ndarray:
        """
        Predict with every posterior sample of the merged model.

        Args:
            X : pd.DataFrame
                Input data.
            **kwargs
                Additional keyword arguments passed to CatBoostRegressor.predict(), e.g. thread_count.
                ``prediction_type`` may be "RawFormulaVal" (default) or "Exponent".
                ``ntree_start`` and ``ntree_end`` are set per sample and cannot be passed.

        Returns:
            np.ndarray: Predictions of shape ``(n_posterior_samples, n_rows)``.
        """
        if not self.is_fitted():
            raise RuntimeError("Model has not been fitted yet. Call 'fit' before 'predict_posterior_samples'.")
        if {"ntree_start", "ntree_end"} & kwargs.keys():
            raise ValueError("ntree_start and ntree_end are set per posterior sample and cannot be passed.")
        prediction_type: str = kwargs.pop("prediction_type", "RawFormulaVal")
        if prediction_type not in ("RawFormulaVal", "Exponent"):
            raise ValueError(
                f"prediction_type {prediction_type!r} is not supported per posterior sample; "
                "use 'RawFormulaVal' or 'Exponent'."
            )

        layout: dict[str, list[Any]] = self._posterior_samples_layout()
        n_samples: int = len(layout["tree_ranges"])
        merged_bias: float = self.get_scale_and_bias()[1]
        predictions: list[np.ndarray] = []
        for (ntree_start, ntree_end), sample_bias in zip(layout["tree_ranges"], layout["biases"]):
            # The sample is rebuilt from raw tree values; a transform must be applied afterwards
            weighted_trees: np.ndarray = super().predict(
                X, ntree_start=ntree_start, ntree_end=ntree_end, prediction_type="RawFormulaVal", **kwargs
            )
            # CatBoost adds the merged model's bias only to tree ranges that start at the first tree
            if ntree_start == 0:
                weighted_trees = weighted_trees - merged_bias
            predictions.append(n_samples * weighted_trees + sample_bias)
        predictions_array: np.ndarray = np.array(predictions)
        if prediction_type == "Exponent":
            return np.exp(predictions_array)
        return predictions_array

    def predict_uncertainty(
        self, X: pd.DataFrame, uncertainty_for_opt: bool = False, **kwargs: Any
    ) -> pd.DataFrame | np.ndarray:
        """
        Estimate knowledge uncertainty for regression.

        Args:
            X : pd.DataFrame
                Input data.
            uncertainty_for_opt : bool
                If True, return only the ``knowledge_uncertainty`` values for optimization as a
                one-dimensional numpy array.
            **kwargs
                Additional keyword arguments passed to CatBoostRegressor.predict(), e.g. thread_count.

        Returns:
            pd.DataFrame | np.ndarray: Predictions with uncertainty (knowledge_uncertainty computed as std across
                posterior samples). With ``uncertainty_for_opt=True`` a one-dimensional numpy array.
        """
        if not self.is_fitted():
            raise RuntimeError("Model has not been fitted yet. Call 'fit' before 'predict_uncertainty'.")

        predictions: np.ndarray = self.predict_posterior_samples(X, **kwargs)

        mean_predictions: np.ndarray = predictions.mean(axis=0)
        knowledge_uncertainty: np.ndarray = predictions.std(axis=0)

        results: pd.DataFrame = pd.DataFrame(
            {
                "pred": mean_predictions,
                "mean_predictions": None,
                "knowledge_uncertainty": knowledge_uncertainty,
                "data_uncertainty": None,
                "total_uncertainty": None,
            },
            index=X.index if isinstance(X, pd.DataFrame) else None,
        )

        if uncertainty_for_opt:
            return np.asarray(knowledge_uncertainty, dtype=float)

        return results

    def get_hyperparameter_space(self, X: pd.DataFrame, y: pd.Series, trial: Trial, prefix: str = "") -> dict:
        """
        Define the Optuna hyperparameter search space for CatBoost Gaussian Process regression.

        Args:
            X : pd.DataFrame
                Feature data.
            y : pd.Series
                Target data.
            trial : optuna.trial.Trial
                Optuna trial object.
            prefix : str
                Optional prefix for parameter names.

        Returns:
            dict: Suggested hyperparameters for the current trial.
        """
        # sample_gaussian_process fixes the tree structure, boosting type, loss function and bootstrapping itself,
        # so the shared CatBoost space is not used here. Kept as set by the user:
        # - samples: the Monte Carlo budget, more samples only estimate the same posterior more precisely
        # - random_strength: must stay > 0 and, with sigma, sets the shrink rate that CatBoost requires below 1
        # - eps: a technical precision parameter of the prior
        max_prior_iterations: int = min(500, self._total_iterations() - 1)
        # max_depth sets the GP kernel, so it is tuned in the same data-size dependent range as the other
        # CatBoost models, but capped: the merged model stores 2**max_depth leaves per tree and posterior sample
        min_depth, max_depth = utils.calc_range_tree_depth(X, max_depth=self._MAX_TUNED_DEPTH)
        # Same learning-rate range as the other CatBoost models: CatBoost's automatic rate for this
        # many rows and trees, down to 1e-4 on small data, up to 0.5, and always including 0.03.
        learning_rate_low, learning_rate_high = _catboost_learning_rate_bounds(
            X.shape[0], self._total_iterations(), self.model_type
        )
        suggested_params: dict[str, Any] = {
            prefix + "learning_rate": trial.suggest_float(
                prefix + "learning_rate", learning_rate_low, learning_rate_high, log=True
            ),
            prefix + "max_depth": trial.suggest_int(prefix + "max_depth", min_depth, max_depth),
            # Stay below the number of trees so that every sample keeps posterior trees
            prefix + "prior_iterations": trial.suggest_int(
                prefix + "prior_iterations", min(50, max_prior_iterations), max_prior_iterations
            ),
            # Much smaller values make CatBoost's shrink rate exceed 1, larger ones let the prior dominate
            prefix + "sigma": trial.suggest_float(prefix + "sigma", 0.02, 0.5, log=True),
            prefix + "delta": trial.suggest_float(prefix + "delta", 0.0, 0.1),
            prefix + "random_score_type": trial.suggest_categorical(
                prefix + "random_score_type", ["Gumbel", "NormalWithModelSizeDecrease"]
            ),
        }

        module_logger.info(f"Suggested parameters in trial {trial.number}: {suggested_params}")
        return suggested_params

    def __getstate__(self) -> dict:
        """Get state for pickling."""
        # Get state from CatBoostRegressor
        state: dict[str, Any] = super().__getstate__()

        # Add our custom attributes. The tune_* flags are intentionally *not* included:
        # GP posterior sampling always requires a fixed boosting_type/grow_policy/
        # loss_function, so they're always False and not part of this estimator's state.
        state.update(
            {
                "model_type": self.model_type,
                "target_type": self.target_type,
                "samples": self.samples,
                "prior_iterations": self.prior_iterations,
                "sigma": self.sigma,
                "delta": self.delta,
                "eps": self.eps,
                "gp_params": getattr(self, "gp_params", {}),
            }
        )
        return state

    def __setstate__(self, state: dict) -> None:
        """Set state for unpickling."""
        # Extract our custom attributes
        self.model_type = state.pop("model_type", "regression")
        self.target_type = state.pop("target_type", "single_target")
        # GP posterior sampling always requires a fixed boosting_type/grow_policy/loss_function.
        self.tune_boosting_type = False
        self.tune_tree_structure_type = False
        self.tune_loss_function = False
        self.tune_bootstrap_level = False
        self.samples = state.pop("samples", 10)
        self.prior_iterations = state.pop("prior_iterations", 100)
        self.sigma = state.pop("sigma", 0.1)
        self.delta = state.pop("delta", 0)
        self.eps = state.pop("eps", 1e-4)
        self.gp_params = state.pop("gp_params", {})

        # Let parent handle the rest
        super().__setstate__(state)


class CatboostClassifierMother(CatBoostClassifier, _CatboostModelMotherBase, _CatboostHyperParams):
    """
    Unified CatBoost classifier for binary and multiclass classification with Optuna hyperparameter tuning,
    uncertainty estimation, and active learning support, designed for integration with the Mother framework.

    This class extends CatBoostClassifier and provides:
      - Dynamic hyperparameter search spaces for Optuna, including loss-specific and tree parameters.
      - Automatic handling of boosting type (Plain/Ordered) and grow policy.
      - Loss-specific parameter tuning (e.g., Focal loss alpha/gamma for binary classification).
      - Consistent uncertainty estimation interface for both standard and active learning workflows.
      - Support for both single-target and multi-target classification.

    Attributes
    ----------
    model_type : str
        Classification mode ("classification_binary" or "classification_multiclass").
    target_type : props.TargetType
        Target variable type.
    tune_boosting_type : bool
        Whether boosting type tuning is enabled. Ordered boosting only works with symmetric trees and is several
        times slower than Plain.
    tune_bootstrap_level : bool
        Whether bootstrap level parameter tuning is enabled.

    Methods
    -------
    default_parameters(prefix: str = "") -> dict
        Returns default hyperparameters for CatBoostClassifier.
    get_params(deep=True) -> dict
        Returns all estimator parameters, including custom Mother framework options.
    set_params(**params) -> self
        Sets estimator parameters, handling both CatBoost and Mother-specific options.
    suggested_params_loss(trial, suggested_params, y, prefix) -> dict
        Adds loss-specific hyperparameters (e.g., Focal loss alpha/gamma for binary).
    predict_uncertainty(X, uncertainty_for_opt=False, n_ensembles=10, n_threads=1) -> np.ndarray or pd.DataFrame
        Predicts class labels and estimates uncertainty.

    Notes
    -----
    - For single_target binary classification, supports both "Logloss" and "Focal" loss (with alpha/gamma tuning).
    - For multi target binary classification, uses standard MultiLogloss.
    - For multiclass, uses standard MultiClass loss (no loss-specific tuning provided).
    """

    _validates_loss_tuning_on_init = True

    def __init__(
        self,
        target_type: props.TargetType = "single_target",
        tune_boosting_type: bool = False,
        model_type: props.ModelType = "classification_binary",
        tune_tree_structure_type: bool = False,
        tune_loss_function: bool = False,
        tune_bootstrap_level: bool = False,
        loss_function_before_tuning: Optional[str] = None,
        auto_class_weights_before_tuning: Optional[str] = None,
        **kwargs,
    ):
        """
        Initialize CatboostClassifierMother.

        Args
        ----
        target_type : str, optional
            Target type ("single_target" or "multi_target"). Default: "single_target".

        tune_boosting_type : bool, optional
            Whether to tune boosting_type (Plain or Ordered). Default: ``False`` (uses "Plain" for SymmetricTree).
            Ordered boosting only works with symmetric trees and makes every trial that uses it several times
            slower, so enable it only if the time is available (see ``_CatboostHyperParams``).

        model_type : str, optional
            Model type ("classification_binary" or "classification_multiclass").
            Default: "classification_binary".

        tune_tree_structure_type : bool, optional
            Whether to tune grow_policy (SymmetricTree vs Depthwise vs Lossguide).
            Default: ``False`` (uses SymmetricTree which allows feature importance and monotonic constraints).

        tune_loss_function : bool, optional
            Whether to include loss function in the hyperparameter search space.
            Default: ``False`` (keeps loss function fixed at construction time).

            For binary single_target classification:

            - no ``loss_function`` (or the default "Logloss"): Optuna chooses between Logloss (with balanced
              class weights) and Focal loss (without class weights) with its ``focal_alpha`` and ``focal_gamma``
            - ``loss_function="Focal"``: the loss is kept and only ``focal_alpha`` and ``focal_gamma`` are tuned
              (CatBoost needs both, so a plain "Focal" only works with loss tuning)
            - other losses, and losses with settings (e.g. "Focal:focal_alpha=0.5;focal_gamma=2"), raise a
              ConfigurationError; pass them with ``tune_loss_function=False``
            - Focal parameters are sampled from alpha 0.1-0.9 and gamma 0.5-3, and a Focal start with alpha 0.5
              and gamma 2 is enqueued after the default parameters
            - **Recommendation**: The Focal start replaces a random start-up trial. Increase
              ``n_startup_trials`` of MotherTuner accordingly and ``n_trials_optuna`` to 60-100.

            For other configurations there is no alternative loss and the flag has no effect; the loss is kept.

        tune_bootstrap_level : bool, optional
            Whether to tune bootstrap level parameters. Default: ``False``.

        loss_function_before_tuning : str or None, optional
            Set by loss tuning, not by the user: the ``loss_function`` that loss tuning started from, after
            ``loss_function`` was replaced by a sampled loss. A tuned estimator therefore keeps the original
            request and can be cloned, rebuilt from ``get_params()`` and tuned again. Default: ``None``.

        auto_class_weights_before_tuning : str or None, optional
            Set by loss tuning, not by the user: the ``auto_class_weights`` from before loss tuning. Focal trials
            switch the class weights off; when a tuned estimator is tuned again, its Logloss trials use these
            weights. Default: ``None``.

        The other ``tune_*`` flags add starting configurations as well (see ``_CatboostHyperParams``).

        **kwargs
            Additional CatBoostClassifier parameters.
        """
        # Initialize hyperparameter tuning configuration
        _CatboostHyperParams.__init__(
            self, tune_boosting_type, tune_tree_structure_type, tune_loss_function, tune_bootstrap_level
        )

        self.model_type = model_type
        self.target_type = target_type
        self.loss_function_before_tuning = loss_function_before_tuning
        self.auto_class_weights_before_tuning = auto_class_weights_before_tuning

        if "loss_function" not in kwargs:
            kwargs["loss_function"] = utils.default_loss_function(
                model_type=self.model_type, target_type=self.target_type
            )

        # Validate loss function + tuning compatibility; after tuning the request is the loss before tuning
        _validate_loss_function_tuning(
            loss_function_before_tuning or kwargs.get("loss_function"),
            tune_loss_function,
            self.model_type,
            self.target_type,
        )

        # Set auto_class_weights
        if (
            self.model_type == "classification_binary"
            and self.target_type == "single_target"
            and kwargs["loss_function"] == "Logloss"
        ):
            if "auto_class_weights" not in kwargs:
                kwargs["auto_class_weights"] = "Balanced"

        elif self.model_type == "classification_multiclass" and self.target_type == "single_target":
            if "auto_class_weights" not in list(kwargs):
                kwargs["auto_class_weights"] = "Balanced"

        if "posterior_sampling" not in kwargs.keys():
            kwargs["posterior_sampling"] = True

        # Initialize with default parameters
        for key, val in self._catboost_default_parameters().items():
            if key not in list(kwargs):
                kwargs[key] = val

        super().__init__(**kwargs)

    def get_params(self, deep=True):
        """
        Get parameters for this estimator, including custom Mother parameters.

        Args:
            deep (bool): Whether to return parameters of subobjects.

        Returns:
            dict: Parameter names mapped to their values.
        """
        params = super().get_params(deep=deep)
        params.update(
            {
                "target_type": self.target_type,
                "tune_boosting_type": self.tune_boosting_type,
                "tune_loss_function": self.tune_loss_function,
                "model_type": self.model_type,
                "tune_tree_structure_type": self.tune_tree_structure_type,
                "tune_bootstrap_level": self.tune_bootstrap_level,
                "loss_function_before_tuning": self.loss_function_before_tuning,
                "auto_class_weights_before_tuning": self.auto_class_weights_before_tuning,
            }
        )
        return params

    def set_params(self, **params):
        """
        Set parameters for this estimator, including custom Mother parameters.

        Args:
            **params: Parameters to set.

        Returns:
            self
        """
        our_params = [
            "target_type",
            "tune_boosting_type",
            "tune_loss_function",
            "model_type",
            "tune_tree_structure_type",
            "tune_bootstrap_level",
            "loss_function_before_tuning",
            "auto_class_weights_before_tuning",
        ]

        # Values set without the state they had before tuning replace the request of an earlier tuning
        if "loss_function" in params and "loss_function_before_tuning" not in params:
            self.loss_function_before_tuning = None
        if "auto_class_weights" in params and "auto_class_weights_before_tuning" not in params:
            self.auto_class_weights_before_tuning = None

        for param in our_params:
            if param in params:
                setattr(self, param, params[param])
                params.pop(param, None)

        return super().set_params(**params)

    def default_parameters(self, prefix: str = "") -> dict:
        """
        Return default hyperparameters for CatBoostClassifier.

        Besides the CatBoost defaults, they contain the starting values of the settings of branches the estimator
        fixes: ``max_leaves`` for a Lossguide policy and ``alpha`` (0.5) and ``gamma`` (2) for a fixed Focal loss.

        Args:
            prefix : str, optional
                Optional prefix for parameter names.

        Returns:
            dict: Default parameters.
        """
        return models_utils.add_prefix_to_dict_keys(
            {**self._catboost_default_parameters(), **self._fixed_branch_parameters()}, prefix=prefix
        )

    def _catboost_default_parameters(self) -> dict:
        """CatBoost parameters (without prefix) that the constructor sets unless they are given."""
        return {
            "learning_rate": 0.03,
            "bootstrap_type": "MVS",
            "random_strength": 1,
            "grow_policy": "SymmetricTree",
            "boosting_type": "Plain",
            "max_depth": 6,
            "loss_function": utils.default_loss_function(model_type=self.model_type, target_type=self.target_type),
        }

    def suggested_params_loss(self, trial: Trial, suggested_params: dict, y: pd.DataFrame, prefix: str) -> dict:
        """
        Add classification loss-specific hyperparameters to the suggested parameters.

        For binary classification with single_target:
        - With the default loss (Logloss), the loss is chosen from Logloss and Focal; Focal trials switch off
          the balanced class weights, because the focal term already down-weights the easy examples
        - With a fixed ``loss_function="Focal"``, only its settings are tuned. Its ``auto_class_weights`` are kept
          as given: the constructor adds balanced weights only for Logloss, so weights next to a fixed Focal loss
          are the user's choice
        - Focal parameter ranges (Lin et al., 2017, use gamma=2 and explore gamma 0-5; alpha weights the
          positive class):
          * focal_alpha: 0.1 - 0.9 (instead of 1e-6 - 0.999999)
          * focal_gamma: 0.5 - 3 (instead of 1e-6 - 7), the usual range; gamma=5 performed worse than 2 in the
            paper. CatBoost requires gamma > 0, and towards 0 Focal reduces to an alpha-weighted Logloss, which
            the Logloss option already covers.
        - In the Focal-loss analysis about 90 % of the Focal trials in the previous ranges (together with
          learning rates below 1e-3) were bad by construction.
        - The loss that tuning started from is returned as ``loss_function_before_tuning``, and the class weights
          from before tuning as ``auto_class_weights_before_tuning``. Logloss trials use these weights, so a
          tuned estimator whose best trial was Focal compares Logloss with its original weights when tuned again.

        Single-target multiclass classification has no alternative loss; its loss (e.g. MultiClassOneVsAll) is
        kept.

        References:
        - Focal Loss for Dense Object Detection (Lin et al., 2017): https://arxiv.org/abs/1708.02002
        - Analysis: Why MotherTuner rarely picks Focal loss for CatboostClassifierMother

        Args
        ----
        trial : optuna.trial.Trial
            Optuna trial object.
        suggested_params : dict
            Current suggested parameters.
        y : pd.DataFrame
            Target data.
        prefix : str
            Parameter prefix.

        Returns
        -------
        dict
            Updated suggested parameters.

        Raises
        ------
        ConfigurationError
            If the loss function of the estimator is not compatible with loss tuning (for example after
            ``set_params``, which skips the check of the constructor).
        """
        if self.model_type == "classification_multiclass" and self.target_type == "single_target":
            return suggested_params
        if self.model_type == "classification_binary":
            if self.target_type == "multi_target":
                return suggested_params

            loss_function = self._loss_function_to_tune()

            if loss_function == "Focal":
                suggested_loss_function = loss_function
            else:
                class_weights = (
                    self.auto_class_weights_before_tuning
                    or self.get_params(deep=False).get("auto_class_weights")
                    or "None"
                )
                suggested_loss_function = trial.suggest_categorical(prefix + "loss_function", ("Logloss", "Focal"))
                suggested_params[prefix + "auto_class_weights"] = (
                    "None" if suggested_loss_function == "Focal" else class_weights
                )
                suggested_params[prefix + "auto_class_weights_before_tuning"] = class_weights

            if suggested_loss_function == "Focal":
                focal_alpha = trial.suggest_float(prefix + "alpha", 0.1, 0.9)
                focal_gamma = trial.suggest_float(prefix + "gamma", 0.5, 3.0)
                suggested_params[prefix + "loss_function"] = (
                    "Focal:focal_alpha=" + str(focal_alpha) + ";focal_gamma=" + str(focal_gamma)
                )
                module_logger.debug(
                    f"Trial {trial.number}: Focal loss suggested with alpha={focal_alpha:.4f}, gamma={focal_gamma:.4f}"
                )
            else:
                suggested_params[prefix + "loss_function"] = suggested_loss_function
            suggested_params[prefix + "loss_function_before_tuning"] = loss_function

        elif self.model_type == "classification_multiclass":
            raise NotImplementedError(
                "target_type=multi_target cannot be used with model_type==classification_multiclass."
            )

        return suggested_params

    def _loss_starting_parameters(self) -> list[dict]:
        """
        Starting configuration for loss tuning: Focal with alpha 0.5 and gamma 2 for binary single-target
        classification, so that Focal is not only judged by random samples. A fixed Focal loss gets no start;
        its settings are part of ``default_parameters``.
        """
        if self.model_type != "classification_binary" or self.target_type != "single_target":
            return []
        if self._loss_function_to_tune() == "Focal":
            return []
        return [{"loss_function": "Focal", "alpha": _FOCAL_ALPHA_START, "gamma": _FOCAL_GAMMA_START}]

    def _fixed_loss_parameters(self) -> dict:
        """``alpha`` and ``gamma`` of a fixed Focal loss."""
        if self.model_type != "classification_binary" or self.target_type != "single_target":
            return {}
        if self._loss_function_to_tune() != "Focal":
            return {}
        return {"alpha": _FOCAL_ALPHA_START, "gamma": _FOCAL_GAMMA_START}

    def __getstate__(self):
        state = super(CatBoostClassifier, self).__getstate__()
        state.update(
            {
                "target_type": self.target_type,
                "tune_boosting_type": self.tune_boosting_type,
                "tune_loss_function": self.tune_loss_function,
                "model_type": self.model_type,
                "tune_tree_structure_type": self.tune_tree_structure_type,
                "tune_bootstrap_level": self.tune_bootstrap_level,
                "loss_function_before_tuning": self.loss_function_before_tuning,
                "auto_class_weights_before_tuning": self.auto_class_weights_before_tuning,
            }
        )
        return state

    def __setstate__(self, state):
        self.target_type = state.pop("target_type", "single_target")
        self.tune_boosting_type = state.pop("tune_boosting_type", False)
        self.tune_loss_function = state.pop("tune_loss_function", False)
        self.model_type = state.pop("model_type", "classification_binary")
        self.tune_tree_structure_type = state.pop("tune_tree_structure_type", False)
        self.tune_bootstrap_level = state.pop("tune_bootstrap_level", False)
        self.loss_function_before_tuning = state.pop("loss_function_before_tuning", None)
        self.auto_class_weights_before_tuning = state.pop("auto_class_weights_before_tuning", None)
        super(CatBoostClassifier, self).__setstate__(state)

    def predict_uncertainty(
        self,
        X: pd.DataFrame,
        n_ensembles: int = 10,
        n_threads: int = 1,
        uncertainty_for_opt: bool = False,
    ) -> pd.DataFrame | np.ndarray:
        """
        Predicts class labels and estimates uncertainty for classification.

        The uncertainties come from CatBoost's virtual ensembles (``posterior_sampling``) and are entropies in
        nats: data uncertainty is the mean entropy of the virtual ensembles, total uncertainty the entropy of their
        mean prediction, and knowledge uncertainty the difference. Binary and multiclass models use CatBoost's
        TotalUncertainty; multi-label models use the binary entropy of every label (see
        ``utils.get_virtual_prediction``). Classifiers report no ``mean_predictions``; the class probabilities
        are in the ``proba_<i>`` columns.

        Args:
            X : pd.DataFrame
                Input data.
            n_ensembles : int, optional
                Number of ensembles.
            n_threads : int, optional
                Number of threads.
            uncertainty_for_opt : bool, optional
                If True, return only the ``knowledge_uncertainty`` values for optimization as a one-dimensional
                numpy array; for several labels their maximum over the labels.

        Returns:
            pd.DataFrame | np.ndarray: For binary and multiclass classification the columns ``pred`` (the standard model
            prediction), ``proba_<i>`` (positional in ``classes_``), ``knowledge_uncertainty``,
            ``data_uncertainty`` and ``total_uncertainty``. For multi-label classification
            (``target_type="multi_target"`` or ``MultiLogloss``) the same columns per label with the prefix
            ``target_<idx>_``, where ``proba_0`` and ``proba_1`` are the probabilities of the label being 0 and 1.
            A single label keeps the ``target_0_`` prefix. With ``uncertainty_for_opt=True`` a one-dimensional
            numpy array.
        """
        X = _as_dataframe(X, self)
        uncertainty_df = utils.get_virtual_prediction(
            X, model=self, virtual_ensembles_count=n_ensembles, thread_count=n_threads
        )

        if utils._is_multi_label(self):
            return self._multi_label_uncertainty(X, uncertainty_df, uncertainty_for_opt)

        # Keep standard model predictions separate from virtual-ensemble mean_predictions.
        model_predictions = np.asarray(self.predict(X)).flatten()
        pred_df = pd.DataFrame({"pred": model_predictions}, index=X.index)

        # Get model predictions probabilities
        model_predictions_proba = np.asarray(self.predict_proba(X))

        # Create DataFrame with probabilities
        if model_predictions_proba.ndim == 1:
            model_predictions_proba = model_predictions_proba.reshape(1, -1)

        if model_predictions_proba.ndim != 2:
            raise ValueError(
                "Expected predict_proba output to be a 1D or 2D array, "
                f"got array with {model_predictions_proba.ndim} dimensions"
            )

        if model_predictions_proba.shape[0] != len(X.index):
            raise ValueError(
                "Number of probability predictions does not match number of input rows: "
                f"{model_predictions_proba.shape[0]} vs {len(X.index)} rows"
            )

        n_classes = model_predictions_proba.shape[1]
        prediction_columns_proba = [f"proba_{i}" for i in range(n_classes)]
        proba_df = pd.DataFrame(
            data=model_predictions_proba,
            index=X.index,
            columns=prediction_columns_proba,
        )

        # Keep a stable output order: standard prediction, probabilities, uncertainty terms.
        uncertainty_df = pd.concat([pred_df, proba_df, uncertainty_df], axis=1)

        if uncertainty_for_opt:
            return np.asarray(uncertainty_df["knowledge_uncertainty"], dtype=float)

        return uncertainty_df

    def _multi_label_uncertainty(
        self, X: pd.DataFrame, uncertainty_df: pd.DataFrame, uncertainty_for_opt: bool
    ) -> pd.DataFrame | np.ndarray:
        """
        Per label ``pred``, ``proba_0``, ``proba_1`` and the uncertainties of ``uncertainty_df``, with the prefix
        ``target_<idx>_``.

        The prefix is applied for every label the multi-label model was fit on, including a single label. CatBoost
        returns ``predict_proba`` of shape ``(n_samples, 2)`` for one binary label, ``[P(0), P(1)]``. That width is
        the two classes of label 0. The columns stay ``target_0_*``.
        """
        if uncertainty_for_opt:
            # The most uncertain label, as for multi-target regression and the other multi-label classifiers
            knowledge_columns = [
                column for column in uncertainty_df.columns if column.endswith("_knowledge_uncertainty")
            ]
            return uncertainty_df[knowledge_columns].astype(float).max(axis=1).to_numpy()

        predictions = np.asarray(self.predict(X)).reshape(len(X.index), -1)
        # Probability of every label being 1
        probabilities = np.asarray(self.predict_proba(X)).reshape(len(X.index), -1)
        if predictions.shape[1] == 1 and probabilities.shape[1] == 2:
            # One label: CatBoost returns [P(0), P(1)], the two classes of that label.
            # Keep P(1). The columns below stay target_0_*, the multi-label layout for one label.
            probabilities = probabilities[:, 1:]
        frames = []
        for idx in range(probabilities.shape[1]):
            prefix = f"target_{idx}_"
            frames.append(
                pd.DataFrame(
                    {
                        f"{prefix}pred": predictions[:, idx],
                        f"{prefix}proba_0": 1.0 - probabilities[:, idx],
                        f"{prefix}proba_1": probabilities[:, idx],
                    },
                    index=X.index,
                )
            )
            frames.append(
                uncertainty_df[
                    [f"{prefix}{name}" for name in ("knowledge_uncertainty", "data_uncertainty", "total_uncertainty")]
                ]
            )
        return pd.concat(frames, axis=1)


def _is_meaningful_loss_param(value: Optional[int]) -> bool:
    """A `top`/`max_pairs` value is only meaningful (should end up in loss_function) if
    it's a positive, non-bool int (including NumPy integer scalars)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0


def _validate_ranking_int_param(name: str, value: Optional[int]) -> Optional[int]:
    """Validate that a `top`/`max_pairs` value is `None` or a non-negative int, and
    normalize NumPy integer scalars (e.g. `np.int64`) to a plain `int`.

    Without this, a float gets silently encoded into the loss string, a string makes
    `_is_meaningful_loss_param`'s `value > 0` check raise deep inside loss-string building,
    and `True`/`False` would be silently treated as `1`/`0`.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int or None, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value}.")
    return int(value)


def _normalize_loss_separator(loss_function: str) -> str:
    """CatBoost loss strings join the loss name to its first parameter with ":" and
    every parameter after that with ";" (e.g. "PairLogit:max_pairs=75;foo=1"). Fix up
    a caller-provided string of any loss function that wrongly uses ";" right after
    the loss name."""
    if ":" not in loss_function and ";" in loss_function:
        return loss_function.replace(";", ":", 1)
    return loss_function


def _set_loss_string_value(loss_function: str, key: str, value: Optional[int]) -> str:
    """Drop any existing `key=...` component of `loss_function` and, if `value` is
    meaningful, append a fresh `key=value` at the end. This is the single place that
    edits the loss_function string, so it's the only place that has to know how to
    keep the ":"/";" separators valid."""
    match = re.search(rf"[;:]{key}=[^;:]+", loss_function)
    if match:
        loss_function = loss_function[: match.start()] + loss_function[match.end() :]
        if ":" not in loss_function and ";" in loss_function:
            loss_function = loss_function.replace(";", ":", 1)
    if _is_meaningful_loss_param(value):
        sep = ";" if ":" in loss_function else ":"
        loss_function = f"{loss_function}{sep}{key}={value}"
    return loss_function


def _apply_top(loss_function: str, top: Optional[int]) -> str:
    """Rewrite the `top=...` part of a YetiRank/YetiRankPairwise loss string. `top`
    only makes sense outside Classic mode, so a positive `top` also switches
    `mode=Classic` to `mode=NDCG` (adding `mode=NDCG` if no mode is set at all)."""
    if _is_meaningful_loss_param(top):
        loss_function = loss_function.replace("mode=Classic", "mode=NDCG")
        if "mode=" not in loss_function:
            sep = ";" if ":" in loss_function else ":"
            loss_function = f"{loss_function}{sep}mode=NDCG"
    return _set_loss_string_value(loss_function, "top", top)


def _apply_max_pairs(loss_function: str, max_pairs: Optional[int]) -> str:
    """Rewrite the `max_pairs=...` part of a PairLogit/PairLogitPairwise loss string."""
    return _set_loss_string_value(loss_function, "max_pairs", max_pairs)


def _reject_duplicate_loss_param(loss_function: str, key: str, value: Optional[int], param_name: str) -> None:
    """Raise if `value` meaningfully sets `param_name` to something other than what's
    already baked into `loss_function` -- callers must define it in exactly one place.
    Re-supplying the *same* value that's already in the string is not a conflict (this
    is what makes sklearn's get_params()/clone() round-trip work: it always passes the
    already-resolved loss_function string back in together with the resolved `top`/
    `max_pairs` attributes)."""
    if not _is_meaningful_loss_param(value):
        return
    existing_match = re.search(rf"[;:]{key}=([^;:]+)", loss_function)
    # Compare as ints, not raw text: callers must have already validated the token via
    # `_match_embedded_loss_param`, so e.g. "top=05" and top=5 are the same value and
    # must not be treated as conflicting (this is what lets sklearn.clone() round-trip).
    if existing_match is not None and int(existing_match.group(1)) != value:
        raise ValueError(
            f"'{key}=' is already present in loss_function={loss_function!r} with a "
            f"different value than {param_name}={value}; define it in only one place -- "
            f"either bake it into the loss_function string, or pass {param_name}=..., but not both."
        )


def _sync_from_loss_function(loss_function: str, key: str, current: Optional[int]) -> Optional[int]:
    """Read `key=...` back out of an explicitly-provided loss_function string, so the
    dedicated `top`/`max_pairs` attribute always reflects the *effective* value in use --
    not just the value passed to the constructor -- regardless of whether the caller set
    it via the string or the dedicated parameter. Callers must validate the token via
    `_match_embedded_loss_param` first; by the time this runs, a non-digit token would
    otherwise silently fall back to `current` instead of raising."""
    match = re.search(rf"[;:]{key}=(\d+)", loss_function)
    return int(match.group(1)) if match else current


def _match_embedded_loss_param(loss_function: str, key: str) -> Optional[str]:
    """Return the `key=...` token embedded in loss_function, or None if absent.

    Validates the token is a non-negative integer first -- the same rule
    `_validate_ranking_int_param` applies to the dedicated `top`/`max_pairs` parameter.
    Without this, a malformed token like `top=-1` or `top=abc` doesn't match
    `_sync_from_loss_function`'s `\\d+` pattern, so it would silently fall back to
    whatever `top`/`max_pairs` already was, while leaving the invalid text in the loss
    string for CatBoost to reject later with a confusing, unrelated error.
    """
    match = re.search(rf"[;:]{key}=([^;:]*)", loss_function)
    if match is None:
        return None
    token = match.group(1)
    if not token.isdigit():
        raise ValueError(
            f"loss_function={loss_function!r} sets '{key}={token}', but '{key}' must be a non-negative integer."
        )
    return token


def _reject_top_with_classic_mode(loss_function: str) -> None:
    """'top' has no effect in Classic mode (CatBoost docs: used in all modes except
    Classic). Reject a loss_function string combining both -- regardless of whether the
    dedicated `top` parameter is also being touched this call -- instead of silently
    accepting a string CatBoost may reject later or interpret differently."""
    if re.search(r"[;:]top=", loss_function) and "mode=Classic" in loss_function:
        raise ValueError(
            f"loss_function={loss_function!r} combines 'top=' with 'mode=Classic', but "
            "'top' has no effect in Classic mode (CatBoost docs: 'top' is used in all "
            "modes except Classic). Use a different mode (e.g. 'mode=NDCG') or remove 'top='."
        )


def _reject_top_wrong_family(loss_function: str) -> None:
    """'top' is only supported for YetiRank/YetiRankPairwise (CatBoost docs). Reject
    applying 'top' -- whether baked into loss_function or passed as the dedicated
    parameter -- to any other loss family, instead of silently leaving `top`
    configured on `self` with no effect on the loss actually in use."""
    if "YetiRank" not in loss_function:
        raise ValueError(
            f"'top' is only supported for YetiRank/YetiRankPairwise losses, but "
            f"loss_function={loss_function!r} does not use one."
        )


def _reject_max_pairs_wrong_family(loss_function: str) -> None:
    """'max_pairs' is only supported for PairLogit/PairLogitPairwise (CatBoost docs).
    Reject applying 'max_pairs' -- whether baked into loss_function or passed as the
    dedicated parameter -- to any other loss family, instead of silently leaving
    `max_pairs` configured on `self` with no effect on the loss actually in use."""
    if "PairLogit" not in loss_function:
        raise ValueError(
            f"'max_pairs' is only supported for PairLogit/PairLogitPairwise losses, but "
            f"loss_function={loss_function!r} does not use one."
        )


def _splice_or_reject_top(loss_function: str, top: Optional[int]) -> str:
    """For an explicitly-provided loss_function: splice `top` in only if the string
    doesn't already define it; raise if the string and `top` define conflicting values,
    or if 'top' -- via the string or the dedicated parameter -- isn't paired with a
    YetiRank/YetiRankPairwise loss."""
    if _match_embedded_loss_param(loss_function, "top") is not None:
        _reject_top_wrong_family(loss_function)
        _reject_duplicate_loss_param(loss_function, "top", top, "top")
        # `_reject_top_with_classic_mode` (called by every caller before this) already
        # rules out an explicit 'mode=Classic'; a missing 'mode=' still defaults to
        # CatBoost's Classic, which silently makes 'top=' a no-op. Make the effective
        # mode explicit instead of returning an ambiguous string.
        if "mode=" not in loss_function:
            sep = ";" if ":" in loss_function else ":"
            loss_function = f"{loss_function}{sep}mode=NDCG"
        return loss_function
    if "YetiRank" in loss_function:
        return _apply_top(loss_function, top)
    if _is_meaningful_loss_param(top):
        _reject_top_wrong_family(loss_function)
    return loss_function


def _splice_or_reject_max_pairs(loss_function: str, max_pairs: Optional[int]) -> str:
    """For an explicitly-provided loss_function: splice `max_pairs` in only if the
    string doesn't already define it; raise if the string and `max_pairs` define
    conflicting values, or if 'max_pairs' -- via the string or the dedicated
    parameter -- isn't paired with a PairLogit/PairLogitPairwise loss."""
    if _match_embedded_loss_param(loss_function, "max_pairs") is not None:
        _reject_max_pairs_wrong_family(loss_function)
        _reject_duplicate_loss_param(loss_function, "max_pairs", max_pairs, "max_pairs")
        return loss_function
    if "PairLogit" in loss_function:
        return _apply_max_pairs(loss_function, max_pairs)
    # Unlike `top` (which always forces the loss family to YetiRank for the whole
    # tuning run), `max_pairs` is intentionally preserved on `self` across trials that
    # pick a non-PairLogit loss (see suggested_params_loss), so a meaningful dedicated
    # `max_pairs` with no family match here is not an error -- it just stays inert.
    return loss_function


class CatboostRankerMother(CatBoostRanker, _CatboostModelMotherBase, _CatboostHyperParams, BaseEstimator):
    """
    A custom implementation of CatBoostRanker with extended functionality for hyperparameter tuning.

    This class extends the CatBoostRanker and integrates with the Mother framework to provide
    dynamic hyperparameter tuning using Optuna. Callers are responsible for enabling sklearn's
    metadata routing (``sklearn.set_config(enable_metadata_routing=True)``) before calling
    ``fit()`` or ``tuner.optimize()``, as it is required for passing ``group_id`` during training.

    Ranking convention: this class always treats a larger value as more relevant/better --
    for the ``y`` labels passed to ``fit()`` (CatBoost's own convention for every ranking
    loss it supports), and for the scores/ranks returned by ``predict()`` and
    ``predict_uncertainty()`` (rank 1 = highest score). There is currently no option to
    invert this. If your target is a lower-is-better metric (e.g. an error), negate it
    yourself (e.g. ``y = -y``) before passing it to ``fit()``.

    Like the other CatBoost models, all ``tune_*`` flags default to ``False``, so the estimator keeps its own
    setting for each of them. Every flag that is switched on adds one starting configuration per option, see
    ``additional_default_parameters``.

    Attributes
    ----------
    model_type : str
        The type of model, set to "ranking".
    target_type : props.TargetType
        The type of target variable, typically "single_target" for ranking.
    tune_boosting_type : bool
        Whether to include the "boosting_type" parameter in the hyperparameter space for tuning. Ordered boosting
        only works with symmetric trees, is several times slower than Plain, and is not available for the
        pairwise losses.
    tune_tree_structure_type : bool
        Whether to include the "grow_policy" parameter in the hyperparameter space for tuning.
    tune_loss_function : bool
        Whether to include the ranking loss (``YetiRank``, ``PairLogit``, ``QueryRMSE``/``QuerySoftMax`` and its
        settings) in the hyperparameter space for tuning. The estimator's loss must then be the default loss,
        ``YetiRank``; see ``__init__``.
    loss_function_before_tuning : str or None
        Set by loss tuning, not by the user: the loss the tuning started from, kept next to the sampled
        ``loss_function`` so that a tuned estimator can be cloned and tuned again.
    tune_bootstrap_level : bool
        Whether to tune subsample for Bernoulli or bagging_temperature for Bayesian bootstrap.
        MVS sampling levels are intentionally left unchanged.
    tune_pairwise_type : bool
        Whether to include Pairwise loss functions (``YetiRankPairwise``,
        ``PairLogitPairwise``) in the hyperparameter space for tuning.
        Pairwise losses require ``grow_policy="SymmetricTree"`` and
        ``boosting_type="Plain"``; therefore pairwise tuning is only possible
        when both ``tune_tree_structure_type=False`` and
        ``tune_boosting_type=False``.

        If an incompatible combination is passed at construction time (e.g.
        ``tune_pairwise_type=True`` together with
        ``tune_tree_structure_type=True``), a warning is emitted and
        ``tune_pairwise_type`` is automatically set to ``False``.
    top : Optional[int]
        Maximum number of top samples to consider for ranking metrics (e.g., NDCG@k).
        Works with ``YetiRank`` and ``YetiRankPairwise`` in any mode except ``Classic``.
        Default is 0 (disabled).
    max_pairs : Optional[int]
        Maximum number of pairs to generate for PairLogit losses. This can significantly
        reduce computation time for large ranking tasks. Only applies to PairLogit and
        PairLogitPairwise loss functions. Default is ``None`` (no limit). Also used during
        hyperparameter tuning to set an upper limit on the number of pairs when evaluating
        PairLogit losses.

    Methods
    -------
    default_parameters(prefix: str = "") -> dict
        Returns the default parameters for the CatBoostRanker.

    Notes
    -----
        - This class does not automatically enable sklearn metadata routing.
            Callers must enable it explicitly via
            ``sklearn.set_config(enable_metadata_routing=True)`` before using
            ``group_id`` during training.
    - Passing an explicit Pairwise ``loss_function`` (e.g. ``"YetiRankPairwise"``) together
      with an incompatible ``grow_policy`` or ``boosting_type`` raises a ``ValueError``
      immediately at construction time.
    """

    _validates_loss_tuning_on_init = True

    def __init__(
        self,
        target_type: props.TargetType = "single_target",
        tune_pairwise_type: bool = False,
        tune_boosting_type: bool = False,
        tune_tree_structure_type: bool = False,
        tune_loss_function: bool = False,
        model_type: props.ModelType = "ranking",
        top: Optional[int] = 0,
        max_pairs: Optional[int] = None,
        tune_bootstrap_level: bool = False,
        loss_function_before_tuning: Optional[str] = None,
        **kwargs,
    ):
        """
        Initialize CatboostRankerMother.

        Validates compatibility between pairwise tuning flags and tree/boosting
        configuration at construction time:

        - If ``tune_pairwise_type=True`` is combined with
          ``tune_tree_structure_type=True`` or ``tune_boosting_type=True``, a
          warning is logged and ``tune_pairwise_type`` is set to ``False``
          (pairwise losses require fixed ``SymmetricTree`` + ``Plain`` and
          cannot coexist with dynamic Optuna categoricals for those params).
        - If an explicit Pairwise ``loss_function`` (e.g.
          ``"YetiRankPairwise"``) is passed together with an incompatible
          ``grow_policy`` or ``boosting_type``, a ``ValueError`` is raised.

        Args:
            target_type : props.TargetType, optional
                Target type (``"single_target"`` for ranking).
            tune_pairwise_type : bool, optional
                Whether to include Pairwise loss functions in the
                hyperparameter search space.  Requires both
                ``tune_tree_structure_type=False`` and
                ``tune_boosting_type=False``; otherwise automatically
                disabled with a warning.
            tune_boosting_type : bool, optional
                Whether to tune ``boosting_type`` (Plain or Ordered). Defaults to ``False``. Ordered boosting
                only works with symmetric trees, makes every trial that uses it several times slower, and is not
                available for the pairwise losses (see ``_CatboostHyperParams``).
            tune_tree_structure_type : bool, optional
                Whether to include the ``grow_policy`` parameter in
                hyperparameter tuning. Defaults to ``False``, so the estimator keeps its own
                tree structure; this follows the other CatBoost models. Adds one starting
                configuration per alternative tree structure.
            tune_loss_function : bool, optional
                Whether to include the loss function in the hyperparameter
                search space.  If ``False``, the loss function is fixed at
                construction time and ``suggested_params_loss`` is not called
                during Optuna tuning.  Defaults to ``False``.  If ``True``, every
                trial builds a fresh loss string (Optuna suggests its own
                ``mode``/``dcg_denominator``/``dcg_type``/base loss each trial);
                only ``top``/``max_pairs`` survive into tuning, since
                ``suggested_params_loss`` re-splices those two directly.  The loss
                of the estimator must therefore be the default loss: do not pass
                ``loss_function``, or pass ``YetiRank``, which is the loss the first
                trial uses.  Any other loss, or a ``YetiRank`` with other settings, raises a
                ``ConfigurationError``, as for the regressor and the classifier; pass it with
                ``tune_loss_function=False`` to train with it without tuning it.
            top : Optional[int], optional
                Maximum number of top samples for NDCG calculation.
                Works with ``YetiRank`` and ``YetiRankPairwise`` in any mode except ``Classic``.
            max_pairs : Optional[int], optional
                Maximum number of pairs to generate for PairLogit losses.
            tune_bootstrap_level : bool, optional
                Whether to tune bootstrap sampling or weighting levels. Defaults to ``False``.
            loss_function_before_tuning : str or None, optional
                Set by loss tuning, not by the user: the loss the tuning started from. A tuned estimator
                carries the sampled ``loss_function`` and keeps this request, so it passes the loss check
                when it is cloned or tuned again.
            **kwargs
                Additional CatBoostRanker parameters.

        Raises:
            ValueError
                If an explicit Pairwise ``loss_function`` is passed with an
                incompatible ``grow_policy`` (not ``SymmetricTree``) or
                ``boosting_type`` (not ``Plain``).
            ConfigurationError
                If ``tune_loss_function=True`` and the loss is not the default loss ``YetiRank``.
        """
        # Initialize hyperparameter tuning configuration
        _CatboostHyperParams.__init__(
            self, tune_boosting_type, tune_tree_structure_type, tune_loss_function, tune_bootstrap_level
        )

        if model_type != "ranking":
            raise ValueError("model_type for CatboostRankerMother must be 'ranking'.")

        self.model_type: props.ModelType = model_type
        self.target_type: props.TargetType = target_type
        self.tune_pairwise_type: bool = tune_pairwise_type
        self.loss_function_before_tuning: Optional[str] = loss_function_before_tuning
        self.top: Optional[int] = _validate_ranking_int_param("top", top)
        self.max_pairs: Optional[int] = _validate_ranking_int_param("max_pairs", max_pairs)

        # --- Validate pairwise tuning compatibility ---
        # Pairwise losses (YetiRankPairwise, PairLogitPairwise) require SymmetricTree + Plain
        # boosting.  When tune_tree_structure_type or tune_boosting_type is True the tree
        # structure / boosting type varies across Optuna trials, so we cannot guarantee
        # compatibility.  Adding pairwise losses to a dynamic categorical list would also
        # break Optuna (it requires a fixed set of choices per parameter name).
        if self.tune_pairwise_type:
            conflicts: list[str] = []
            if self.tune_tree_structure_type:
                conflicts.append("tune_tree_structure_type=True")
            if self.tune_boosting_type:
                conflicts.append("tune_boosting_type=True")

            if conflicts:
                module_logger.warning(
                    "tune_pairwise_type=True is incompatible with %s. "
                    "Pairwise losses require SymmetricTree grow_policy and Plain boosting_type, "
                    "but these settings vary across Optuna trials when their tuning flags are "
                    "enabled.  Pairwise losses will be excluded from the search space. "
                    "To enable pairwise tuning, set %s.",
                    " and ".join(conflicts),
                    " and ".join(c.replace("True", "False") for c in conflicts),
                )
                self.tune_pairwise_type = False

        # Validate explicit pairwise loss_function against grow_policy / boosting_type
        explicit_loss = kwargs.get("loss_function", "")
        if "Pairwise" in str(explicit_loss):
            explicit_grow = kwargs.get("grow_policy", "SymmetricTree")
            explicit_boost = kwargs.get("boosting_type", "Plain")
            incompatible: list[str] = []
            if explicit_grow != "SymmetricTree":
                incompatible.append(f"grow_policy='{explicit_grow}' (must be 'SymmetricTree')")
            if explicit_boost != "Plain":
                incompatible.append(f"boosting_type='{explicit_boost}' (must be 'Plain')")
            if incompatible:
                raise ValueError(
                    f"Pairwise loss '{explicit_loss}' requires SymmetricTree grow_policy "
                    f"and Plain boosting_type, but got {', '.join(incompatible)}."
                )
            # A fixed Pairwise loss also requires fixed tree structure and boosting type
            # during Optuna tuning; disable the flags if they would vary across trials.
            tuning_conflicts: list[str] = []
            if self.tune_tree_structure_type:
                tuning_conflicts.append("tune_tree_structure_type")
            if self.tune_boosting_type:
                tuning_conflicts.append("tune_boosting_type")
            if tuning_conflicts:
                module_logger.warning(
                    "Explicit Pairwise loss '%s' requires fixed SymmetricTree + Plain boosting, "
                    "but %s are True. Disabling them to prevent incompatible Optuna trials.",
                    explicit_loss,
                    " and ".join(tuning_conflicts),
                )
                self.tune_tree_structure_type = False
                self.tune_boosting_type = False

        # An explicit `loss_function=None` is treated the same as omitting it entirely:
        # `None` has no string to bake `top`/`max_pairs` into, so silently passing it
        # straight through to CatBoost would drop any requested cutoff/pair cap without
        # any warning (CatBoost's own default loss is not guaranteed to be one that
        # supports them anyway). Build the wrapper's own default loss instead, exactly
        # as if `loss_function` had not been passed at all.
        if "loss_function" not in list(kwargs) or kwargs["loss_function"] is None:
            if self.top is not None and self.top > 0:
                kwargs["loss_function"] = f"YetiRank:mode=NDCG;top={self.top}"
            else:
                kwargs["loss_function"] = "YetiRank:mode=Classic"
        elif isinstance(kwargs["loss_function"], str):
            # `top`/`max_pairs` must be defined in exactly one place: either baked into
            # loss_function, or passed as the dedicated parameter. If loss_function doesn't
            # already define one, splice the dedicated parameter's value in; if it does,
            # raise instead of guessing which one should win.
            loss_function = _normalize_loss_separator(kwargs["loss_function"])
            _reject_top_with_classic_mode(loss_function)
            loss_function = _splice_or_reject_top(loss_function, self.top)
            loss_function = _splice_or_reject_max_pairs(loss_function, self.max_pairs)
            kwargs["loss_function"] = loss_function
            # `top`/`max_pairs` must reflect the *effective* value in use, even when the
            # caller only wrote it into the loss_function string -- otherwise get_params()
            # would report top=0/max_pairs=None while the model actually ranks with the
            # value baked into the string.
            self.top = _sync_from_loss_function(loss_function, "top", self.top)
            self.max_pairs = _sync_from_loss_function(loss_function, "max_pairs", self.max_pairs)

        # With loss tuning the request is the loss before tuning, which is the loss of a tuned estimator
        _validate_ranker_loss_tuning(
            loss_function_before_tuning or kwargs.get("loss_function"), tune_loss_function, self.target_type
        )

        # Always enable posterior_sampling for uncertainty estimation
        if "posterior_sampling" not in kwargs:
            kwargs["posterior_sampling"] = True

        # Apply defaults, excluding building block parameters that are only for Optuna
        # These parameters (base_loss, mode, dcg_denominator, dcg_type) are combined into loss_function
        tuning_building_blocks = ("base_loss", "mode", "dcg_denominator", "dcg_type")
        for key, val in self._catboost_default_parameters().items():
            if key not in list(kwargs) and key not in tuning_building_blocks:
                kwargs[key] = val

        CatBoostRanker.__init__(self, **kwargs)

    def get_params(self, deep: bool = True) -> dict:
        """
        Override get_params to include custom parameters like target_type.
        """
        params = super().get_params(deep=deep)
        params.update(
            {
                "target_type": self.target_type,
                "model_type": self.model_type,
                "tune_pairwise_type": self.tune_pairwise_type,
                "tune_boosting_type": self.tune_boosting_type,
                "tune_tree_structure_type": self.tune_tree_structure_type,
                "tune_loss_function": self.tune_loss_function,
                "tune_bootstrap_level": self.tune_bootstrap_level,
                "top": self.top,
                "max_pairs": self.max_pairs,
                "loss_function_before_tuning": self.loss_function_before_tuning,
            }
        )
        return params

    def set_params(self, **params) -> "CatboostRankerMother":
        """
        Override set_params to handle custom parameters like target_type.
        """
        # An explicit `loss_function=None` is treated the same as not passing
        # `loss_function` at all: `None` has no string to bake `top`/`max_pairs` into,
        # so silently passing it through to CatBoost would drop any requested
        # cutoff/pair cap without warning. Fall back to whatever loss_function is
        # currently in effect instead (matching __init__'s handling of `None`).
        if "loss_function" in params and params["loss_function"] is None:
            params.pop("loss_function")
        explicit_loss_function = "loss_function" in params
        top_changed = "top" in params
        max_pairs_changed = "max_pairs" in params
        if top_changed:
            params["top"] = _validate_ranking_int_param("top", params["top"])
        if max_pairs_changed:
            params["max_pairs"] = _validate_ranking_int_param("max_pairs", params["max_pairs"])
        if "model_type" in params and params["model_type"] != "ranking":
            raise ValueError("model_type for CatboostRankerMother must be 'ranking'.")
        params.pop("model_type", None)
        self.model_type = "ranking"

        # `top`/`max_pairs` and the custom attributes below are only staged here, not
        # committed to `self` yet: if the loss-string validation below raises, self must
        # be left exactly as it was before this call, not partially updated.
        staged_top = params.pop("top") if top_changed else self.top
        staged_max_pairs = params.pop("max_pairs") if max_pairs_changed else self.max_pairs
        # A loss set without the loss tuning started from replaces the request of an earlier tuning
        staged_loss_before_tuning = (
            params.pop("loss_function_before_tuning")
            if "loss_function_before_tuning" in params
            else (None if explicit_loss_function else self.loss_function_before_tuning)
        )

        staged_custom_attrs = {
            param: params.pop(param) if param in params else getattr(self, param)
            for param in (
                "target_type",
                "tune_pairwise_type",
                "tune_boosting_type",
                "tune_tree_structure_type",
                "tune_loss_function",
                "tune_bootstrap_level",
            )
        }

        if staged_custom_attrs["tune_pairwise_type"] and (
            staged_custom_attrs["tune_tree_structure_type"] or staged_custom_attrs["tune_boosting_type"]
        ):
            module_logger.warning(
                "tune_pairwise_type=True is incompatible with tune_tree_structure_type=True or "
                "tune_boosting_type=True; disabling tune_pairwise_type."
            )
            staged_custom_attrs["tune_pairwise_type"] = False

        if explicit_loss_function or top_changed or max_pairs_changed:
            # `top`/`max_pairs` must be defined in exactly one place. If loss_function is
            # given in *this* call, only splice the dedicated parameter in when the string
            # doesn't already define it (raise if it does); otherwise (loss_function wasn't
            # given this call) the dedicated parameter is the sole source of truth, so just
            # rewrite the stored string to match it.
            loss_function = params.get("loss_function", self.get_params(deep=False).get("loss_function", ""))
            if isinstance(loss_function, str):
                loss_function = _normalize_loss_separator(loss_function)
                if explicit_loss_function:
                    _reject_top_with_classic_mode(loss_function)
                    # Validate the loss family whenever the string already bakes in
                    # 'top='/'max_pairs=', even when the dedicated parameter isn't
                    # touched this call -- otherwise e.g. loss_function="PairLogit:top=5"
                    # would slip through unvalidated below.
                    if _match_embedded_loss_param(loss_function, "top") is not None:
                        _reject_top_wrong_family(loss_function)
                    if _match_embedded_loss_param(loss_function, "max_pairs") is not None:
                        _reject_max_pairs_wrong_family(loss_function)
                    if top_changed:
                        loss_function = _splice_or_reject_top(loss_function, staged_top)
                    elif _match_embedded_loss_param(loss_function, "top") is not None:
                        # `top` wasn't touched this call, but the new loss_function string
                        # already embeds 'top=' -- route it through the same helper as the
                        # `top_changed` branch above so an embedded 'top=' without an
                        # explicit mode still gets `mode=NDCG` (CatBoost otherwise defaults
                        # to Classic, where 'top' has no effect), and any conflicting value
                        # against a previously-configured `top` still raises.
                        loss_function = _splice_or_reject_top(loss_function, staged_top)
                    elif _is_meaningful_loss_param(staged_top):
                        # `top` wasn't touched this call, but a previously-configured value
                        # must not silently conflict with a different value baked into a
                        # newly-supplied loss_function string.
                        _reject_duplicate_loss_param(loss_function, "top", staged_top, "top")
                    if max_pairs_changed:
                        loss_function = _splice_or_reject_max_pairs(loss_function, staged_max_pairs)
                    elif _is_meaningful_loss_param(staged_max_pairs):
                        _reject_duplicate_loss_param(loss_function, "max_pairs", staged_max_pairs, "max_pairs")
                    # `top`/`max_pairs` must reflect the *effective* value in use, even when
                    # the caller only wrote it into the loss_function string this call --
                    # otherwise get_params() would report a stale top/max_pairs that has
                    # nothing to do with the loss actually in effect. When the dedicated
                    # parameter wasn't touched *this call*, fall back to the disabled default
                    # (not the old attribute value) if the new string doesn't define it either --
                    # otherwise a previously-set top/max_pairs would keep reappearing on later
                    # get_params()/clone() calls even after switching to a loss_function that
                    # no longer defines it at all.
                    staged_top = _sync_from_loss_function(loss_function, "top", staged_top if top_changed else 0)
                    staged_max_pairs = _sync_from_loss_function(
                        loss_function, "max_pairs", staged_max_pairs if max_pairs_changed else None
                    )
                else:
                    if top_changed:
                        if "YetiRank" in loss_function:
                            loss_function = _apply_top(loss_function, staged_top)
                        elif _is_meaningful_loss_param(staged_top):
                            _reject_top_wrong_family(loss_function)
                    if max_pairs_changed and "PairLogit" in loss_function:
                        loss_function = _apply_max_pairs(loss_function, staged_max_pairs)
                params["loss_function"] = loss_function

        # Keep set_params invariant with __init__: explicit Pairwise losses
        # require SymmetricTree grow_policy and Plain boosting_type.
        current_params = self.get_params(deep=False)
        effective_loss = str(params.get("loss_function", current_params.get("loss_function", "")))
        if "Pairwise" in effective_loss:
            effective_grow = params.get("grow_policy", current_params.get("grow_policy", "SymmetricTree"))
            effective_boost = params.get("boosting_type", current_params.get("boosting_type", "Plain"))
            incompatible: list[str] = []
            if effective_grow != "SymmetricTree":
                incompatible.append(f"grow_policy='{effective_grow}' (must be 'SymmetricTree')")
            if effective_boost != "Plain":
                incompatible.append(f"boosting_type='{effective_boost}' (must be 'Plain')")
            if incompatible:
                # Validate before mutating tune_tree_structure_type/tune_boosting_type below,
                # so a rejected call leaves those flags exactly as they were.
                raise ValueError(
                    f"Pairwise loss '{effective_loss}' requires SymmetricTree grow_policy "
                    f"and Plain boosting_type, but got {', '.join(incompatible)}."
                )

            if staged_custom_attrs["tune_tree_structure_type"] or staged_custom_attrs["tune_boosting_type"]:
                module_logger.warning(
                    "Pairwise loss requires fixed SymmetricTree grow_policy and Plain boosting_type; "
                    "disabling pairwise-incompatible tuning flags."
                )
                staged_custom_attrs["tune_tree_structure_type"] = False
                staged_custom_attrs["tune_boosting_type"] = False

        # Apply the parent (CatBoost/sklearn) update before committing our own staged
        # state, so a rejection there (e.g. an incompatible value CatBoost itself
        # validates) leaves self.top/self.max_pairs/the tuning flags untouched too --
        # matching the "all validation succeeds before anything is committed" contract
        # the rest of this method already follows.
        result = super().set_params(**params)

        self.top = staged_top
        self.max_pairs = staged_max_pairs
        self.loss_function_before_tuning = staged_loss_before_tuning
        for param, value in staged_custom_attrs.items():
            setattr(self, param, value)

        return result

    def __getstate__(self) -> dict:
        """
        Custom getstate to handle pickling of the model.
        This ensures all necessary attributes are included when the object is pickled.

        Returns:
            dict: A dictionary containing the state of the object.
        """
        state = super().__getstate__()
        state.update(
            {
                "target_type": self.target_type,
                "model_type": self.model_type,
                "tune_pairwise_type": self.tune_pairwise_type,
                "tune_boosting_type": self.tune_boosting_type,
                "tune_tree_structure_type": self.tune_tree_structure_type,
                "tune_loss_function": self.tune_loss_function,
                "tune_bootstrap_level": self.tune_bootstrap_level,
                "top": self.top,
                "max_pairs": self.max_pairs,
                "loss_function_before_tuning": self.loss_function_before_tuning,
            }
        )
        return state

    def __setstate__(self, state: dict) -> None:
        """
        Custom setstate to handle unpickling of the model.
        This ensures all attributes are properly restored when the object is unpickled.

        Args:
            state (dict): A dictionary containing the state of the object.
        """
        self.target_type = state.pop("target_type", "single_target")
        self.model_type = state.pop("model_type", "ranking")
        self.tune_pairwise_type = state.pop("tune_pairwise_type", False)
        self.tune_boosting_type = state.pop("tune_boosting_type", False)
        self.tune_tree_structure_type = state.pop("tune_tree_structure_type", False)
        self.tune_loss_function = state.pop("tune_loss_function", False)
        self.tune_bootstrap_level = state.pop("tune_bootstrap_level", False)
        self.top = state.pop("top", 0)
        self.max_pairs = state.pop("max_pairs", None)
        self.loss_function_before_tuning = state.pop("loss_function_before_tuning", None)
        super().__setstate__(state)

    def predict(
        self,
        X: pd.DataFrame,
        ntree_start: int = 0,
        ntree_end: int = 0,
        thread_count: int = -1,
        verbose: Optional[bool] = None,
        use_ranks: bool = False,
        normalize_by_group_size: bool = False,
        **kwargs,
    ) -> np.ndarray:
        """
        Predict scores or ranks for a single query group.

        When ``use_ranks`` is False (default) the method returns raw scores as produced
        by CatBoost.  When ``use_ranks`` is True the method returns 1-based integer ranks
        where rank 1 corresponds to the highest score (descending order).  The output
        order matches the input row order.

        For datasets containing multiple query groups, use the module-level helper
        :func:`ranker_predict_for_groups` which calls this method per group.

        Note on Ranking Convention
        ---------------------------
        CatBoost assigns higher scores to better-ranked samples, so rank 1 is given to
        the sample with the highest score (descending order). This matches the standard
        "rank 1 = best" interpretation used throughout the Mother framework.

        Parameters
        ----------
        X : pd.DataFrame or array-like
            Features for the samples (n_samples, n_features).
        ntree_start, ntree_end, thread_count, verbose : passed to CatBoost ``predict``.
        use_ranks : bool
            If True, return 1-based integer ranks (rank 1 = highest score).
        normalize_by_group_size : bool
            If True and ``use_ranks`` is True, divide ranks by ``len(X)``.
            Has no effect when ``use_ranks`` is False.
        **kwargs
            Additional keyword arguments forwarded to CatBoost ``predict``.

        Returns
        -------
        np.ndarray
            If ``use_ranks`` is False: array of raw scores (floats) in the same order as ``X``.
            If ``use_ranks`` is True: array of integer ranks (1-based) corresponding to rows
            in ``X``, optionally normalised by group size.
        """
        preds = super().predict(
            X,
            ntree_start=ntree_start,
            ntree_end=ntree_end,
            thread_count=thread_count,
            verbose=verbose,
            **kwargs,
        )

        if not use_ranks:
            return preds

        rank_values: np.ndarray = utils.scores_to_ranks(preds)
        if normalize_by_group_size:
            return np.round(rank_values / len(X), 4)
        return rank_values

    def predict_uncertainty(
        self,
        X: pd.DataFrame,
        n_ensembles: int = 10,
        n_threads: int = 1,
        use_ranks: bool = False,
        uncertainty_for_opt: bool = False,
        normalize_by_group_size: bool = False,
        return_quantiles: bool = False,
        return_raw: bool = False,
    ) -> pd.DataFrame | np.ndarray | tuple[pd.DataFrame, np.ndarray]:
        """
        Estimate rank uncertainty using virtual ensembles.

        Uses CatBoost's ``virtual_ensembles_predict`` through the shared Mother utility.
        Operates on a single ranking group; for multi-group datasets use the module-level
        helper :func:`ranker_predict_uncertainty_for_groups`.

        This implementation exposes ``use_ranks`` (not ``ranks``), computes
        rank/score uncertainty from virtual-ensemble dispersion, and sets
        ``data_uncertainty`` / ``total_uncertainty`` to ``None`` for ranking.

        Args:
            X : pd.DataFrame
                Feature matrix (n_samples, n_features) for a single ranking group.
            n_ensembles : int, optional
                Number of virtual ensembles used by CatBoost for uncertainty estimation.
                Must be >= 1.
            n_threads : int, optional
                Number of threads passed to ``virtual_ensembles_predict``.
            use_ranks : bool, optional
                If True, convert virtual-ensemble scores to per-ensemble ranks and
                compute ``mean_predictions`` as the mean of those per-ensemble ranks,
                with ``knowledge_uncertainty`` as their standard deviation.
                If False (default), quantities stay on the raw score scale.
            uncertainty_for_opt : bool, optional
                If True, return only the ``knowledge_uncertainty`` values for optimisation as a
                one-dimensional numpy array.
            normalize_by_group_size : bool, optional
                If True, divide ``knowledge_uncertainty`` and ``mean_predictions``
                by ``len(X)``.  This is also forwarded to :meth:`predict` for the
                ``pred`` column, so when combined with ``use_ranks=True`` it divides
                ``pred``'s 1-based ranks by ``len(X)`` too -- ``pred`` is then no
                longer an integer rank but a normalised rank fraction. Has no effect
                on ``pred`` when ``use_ranks=False``.  Default is ``False``.
            return_quantiles : bool, optional
                If True, append score-quantile columns derived from
                ``DEFAULT_QUANTILES`` (defaults: ``score_q25``, ``score_q50``,
                ``score_q75``), computed across virtual ensembles on raw scores
                when ``use_ranks=False`` and on ensemble ranks when
                ``use_ranks=True``.
                Ignored when ``uncertainty_for_opt=True``.  Default is ``False``.
            return_raw : bool, optional
                If True, return a tuple ``(uncertainty_df, raw_scores)`` where
                ``raw_scores`` is the raw score matrix from virtual ensembles,
                shape ``(n_samples, n_ensembles)``. Useful for downstream analysis
                like ``topk_score_variance`` and ``groupwise_topk_analysis``.
                For rankers, do not set this to True when using ``mother_cv``:
                cross-validation expects one uncertainty DataFrame per fold,
                not the ``(uncertainty_df, raw_scores)`` tuple.
                Ignored when ``uncertainty_for_opt=True``.  Default is ``False``.

        Returns:
            pd.DataFrame | np.ndarray | tuple[pd.DataFrame, np.ndarray]:
                If ``uncertainty_for_opt=True``: a one-dimensional numpy array of the
                ``knowledge_uncertainty`` values.
                If ``return_raw=False`` (default): returns pd.DataFrame with columns:
                    - ``pred``: full-model prediction (raw score, or 1-based rank when
                      ``use_ranks=True``). Also normalised by group size when both
                      ``use_ranks=True`` and ``normalize_by_group_size=True`` are set
                      (see ``normalize_by_group_size`` above).
                    - ``mean_predictions``: mean of per-ensemble scores (``use_ranks=False``)
                      or mean of per-ensemble ranks (``use_ranks=True``).
                    - ``knowledge_uncertainty``: std of per-ensemble scores or ranks;
                      optionally normalised by group size.
                    - ``data_uncertainty``: ``None`` (not available for ranking).
                    - ``total_uncertainty``: ``None`` (not available for ranking).
                    - Quantile columns from ``DEFAULT_QUANTILES`` *(only when*
                        ``return_quantiles=True`` *; defaults: ``score_q25``,
                        ``score_q50``, ``score_q75``)*: empirical quantiles of score
                        or rank distributions.

                If ``return_raw=True``: returns tuple ``(uncertainty_df, raw_scores)``
                where ``raw_scores`` is np.ndarray of shape ``(n_samples, n_ensembles)``
                containing raw scores from virtual ensembles.
        """
        if n_ensembles < 1:
            raise ValueError(f"n_ensembles must be >= 1, got {n_ensembles}.")

        X = _as_dataframe(X, self)
        result_index = X.index

        quantile_levels = sorted({float(q) for q in DEFAULT_QUANTILES})
        quantile_columns = [f"score_q{int(q * 100):02d}" for q in quantile_levels]

        base_cols = [
            "pred",
            "mean_predictions",
            "knowledge_uncertainty",
            "data_uncertainty",
            "total_uncertainty",
        ]
        if return_quantiles and not uncertainty_for_opt:
            base_cols += quantile_columns
        result_df = pd.DataFrame(index=result_index, columns=base_cols)

        uncertainty_df, raw_scores = cast(
            tuple[pd.DataFrame, np.ndarray],
            utils.get_virtual_prediction(
                X=X,
                model=cast(Any, self),
                virtual_ensembles_count=n_ensembles,
                thread_count=n_threads,
            ),
        )

        mean_scores = np.asarray(uncertainty_df["mean_predictions"], dtype=float)

        if use_ranks:
            raw_scores_arr = np.asarray(raw_scores, dtype=float)
            if raw_scores_arr.ndim != 2:
                raise ValueError(f"Expected 2D raw_scores, got {raw_scores_arr.ndim}D.")

            # Reuse the matrix helper, which internally applies scores_to_ranks per ensemble column.
            rank_ensembles = utils.scores_matrix_to_ranks(raw_scores_arr)
            mean_predictions = rank_ensembles.mean(axis=1)
            ddof = 1 if rank_ensembles.shape[1] > 1 else 0
            knowledge_uncertainty = np.nan_to_num(rank_ensembles.std(axis=1, ddof=ddof), nan=0.0)
            quantile_source = rank_ensembles
        else:
            mean_predictions = mean_scores
            knowledge_uncertainty = np.asarray(uncertainty_df["knowledge_uncertainty"], dtype=float)
            quantile_source = np.asarray(raw_scores, dtype=float)

        if quantile_source.ndim != 2:
            raise ValueError(f"Expected 2D quantile_source, got {quantile_source.ndim}D.")

        if normalize_by_group_size:
            n = len(X)
            knowledge_uncertainty = np.round(knowledge_uncertainty / n, 4)
            mean_predictions = np.round(mean_predictions / n, 4)

        if uncertainty_for_opt:
            return np.asarray(knowledge_uncertainty, dtype=float)

        # `normalize_by_group_size` is forwarded as-is: when combined with `use_ranks=True`
        # this also divides `pred`'s ranks by len(X) (see docstring for normalize_by_group_size).
        result_df["pred"] = self.predict(
            X,
            use_ranks=use_ranks,
            normalize_by_group_size=normalize_by_group_size,
        )
        result_df["mean_predictions"] = mean_predictions
        result_df["knowledge_uncertainty"] = knowledge_uncertainty
        result_df["data_uncertainty"] = None
        result_df["total_uncertainty"] = None

        if return_quantiles:
            quantile_values = np.percentile(quantile_source, [q * 100 for q in quantile_levels], axis=1)
            if normalize_by_group_size:
                quantile_values = np.round(quantile_values / len(X), 4)
            for col_name, col_values in zip(quantile_columns, quantile_values):
                result_df[col_name] = col_values

        # Keep numeric columns numeric after incremental assignment through loc.
        for col in result_df.columns:
            if col not in {"data_uncertainty", "total_uncertainty"}:
                result_df[col] = pd.to_numeric(result_df[col], errors="coerce")

        # Return raw scores if requested (for downstream analysis functions)
        if return_raw and not uncertainty_for_opt:
            return result_df, np.asarray(raw_scores, dtype=float)

        return result_df

    def suggested_params_loss(
        self,
        trial: Trial,
        suggested_params: dict[str, Any],
        y: Union[pd.DataFrame, pd.Series],
        prefix: str,
    ) -> dict[str, Any]:
        """
        Add ranking-loss-specific hyperparameters to the suggested parameters.

        Builds a composite ``loss_function`` string from individually suggested
        building-block parameters (``base_loss``, ``mode``, ``dcg_denominator``,
        ``dcg_type``) and removes the building blocks afterwards so that only
        the final ``loss_function`` is passed to CatBoost.

        Pairwise losses (``YetiRankPairwise``, ``PairLogitPairwise``) are only
        included in the Optuna search space when ``tune_pairwise_type=True``
        **and** the current trial's ``grow_policy`` / ``boosting_type`` are
        compatible (``SymmetricTree`` + ``Plain``).  The ``__init__`` method
        already guarantees ``tune_pairwise_type=False`` when the tuning flags
        would conflict, so the runtime check here only inspects the actual
        trial values.

        The loss that tuning started from is returned as ``loss_function_before_tuning``, so the tuned
        estimator keeps the request and passes the loss check when it is tuned again.

        Args:
            trial : optuna.trial.Trial
                Optuna trial object.
            suggested_params : dict[str, Any]
                Current suggested parameters (mutated in place).
            y : Union[pd.DataFrame, pd.Series]
                Target data.
            prefix : str
                Parameter prefix.

        Returns:
            dict[str, Any]: Updated suggested parameters.

        Raises:
            ConfigurationError: If the loss of the estimator is not the default loss (for example after
                ``set_params``, which skips the check of the constructor).
        """
        if self.target_type == "multi_target":
            return suggested_params

        params_before_trial: dict = cast(Any, self).get_params(deep=False)
        loss_function_before_tuning: Optional[str] = params_before_trial.get(
            "loss_function_before_tuning"
        ) or params_before_trial.get("loss_function")
        _validate_ranker_loss_tuning(loss_function_before_tuning, True, self.target_type)

        # Check if target is binary (only contains 0 and 1)
        is_binary: bool = bool(np.array_equal(np.unique(y), [0, 1]))

        # Check if the current trial's tree structure and boosting type are
        # compatible with Pairwise losses (require SymmetricTree + Plain).
        # Note: __init__ already guarantees tune_pairwise_type=False when
        # tune_tree_structure_type or tune_boosting_type are True, so we only
        # need to verify the actual values chosen for this trial.
        grow_policy: Optional[str] = suggested_params.get(prefix + "grow_policy")
        boosting_type: str = suggested_params.get(
            prefix + "boosting_type",
            self.get_params(deep=False).get("boosting_type", "Plain"),
        )
        can_use_pairwise: bool = grow_policy == "SymmetricTree" and boosting_type == "Plain"

        # Build list of possible loss functions
        has_top: bool = _is_meaningful_loss_param(self.top)

        # `top` is documented (and empirically confirmed against CatBoost) to work
        # with both YetiRank and YetiRankPairwise, in any mode except Classic, so
        # YetiRankPairwise stays available here when pairwise tuning is enabled.
        suggested_base_loss: str
        if has_top:
            if self.tune_pairwise_type and can_use_pairwise:
                suggested_base_loss = trial.suggest_categorical(prefix + "base_loss", ["YetiRank", "YetiRankPairwise"])
            else:
                suggested_base_loss = "YetiRank"
        else:
            base_losses: list[str] = ["YetiRank", "PairLogit"]

            # Add QuerySoftMax if the target y is binary, otherwise use QueryRMSE
            if is_binary:
                base_losses.append("QuerySoftMax")
            else:
                base_losses.append("QueryRMSE")

            # Only add Pairwise losses when pairwise tuning is enabled and the
            # current trial's tree/boosting settings are compatible
            if self.tune_pairwise_type and can_use_pairwise:
                base_losses.extend(["YetiRankPairwise", "PairLogitPairwise"])

            suggested_base_loss = trial.suggest_categorical(prefix + "base_loss", base_losses)

        if suggested_base_loss in ["YetiRank", "YetiRankPairwise"]:
            # Suggest mode (NDCG or Classic)
            suggested_mode: str
            if has_top:
                if is_binary:
                    suggested_mode = trial.suggest_categorical(prefix + "mode", ["NDCG", "MAP"])
                else:
                    suggested_mode = "NDCG"
            else:
                if is_binary:
                    suggested_mode = trial.suggest_categorical(prefix + "mode", ["NDCG", "Classic", "MAP"])
                else:
                    suggested_mode = trial.suggest_categorical(prefix + "mode", ["NDCG", "Classic"])

            # Build loss function string
            suggested_loss_function: str = f"{suggested_base_loss}:mode={suggested_mode}"

            # Add NDCG-specific parameters
            if suggested_mode == "NDCG":
                suggested_dcg_denominator: str = trial.suggest_categorical(
                    prefix + "dcg_denominator", ["LogPosition", "Position"]
                )
                suggested_loss_function += f";dcg_denominator={suggested_dcg_denominator}"

                suggested_dcg_type: str = trial.suggest_categorical(prefix + "dcg_type", ["Base", "Exp"])
                suggested_loss_function += f";dcg_type={suggested_dcg_type}"

            if suggested_mode != "Classic" and has_top:
                suggested_loss_function += f";top={self.top}"

            suggested_params[prefix + "loss_function"] = suggested_loss_function

        else:
            # Non-YetiRank losses (QueryRMSE, QuerySoftMax, PairLogit, PairLogitPairwise)
            loss_function: str = suggested_base_loss

            # max_pairs is only documented for the PairLogit family (PairLogit,
            # PairLogitPairwise); CatBoost has no such parameter for QueryRMSE/QuerySoftMax.
            if "PairLogit" in suggested_base_loss and _is_meaningful_loss_param(self.max_pairs):
                loss_function += f":max_pairs={self.max_pairs}"

            suggested_params[prefix + "loss_function"] = loss_function

        # Re-assert max_pairs explicitly every trial, even when this trial's loss doesn't
        # use it: set_params() treats an omitted max_pairs as "clear it" (so a stale value
        # doesn't linger after switching to a loss_function that no longer defines it), but
        # here self.max_pairs is a fixed, user-configured cap meant to persist across the
        # whole tuning run. Without this, the first non-PairLogit trial would wipe it,
        # leaving every later PairLogit trial untuned.
        if _is_meaningful_loss_param(self.max_pairs):
            suggested_params[prefix + "max_pairs"] = self.max_pairs

        # Remove building block parameters — only loss_function should be passed to CatBoost
        # (similar to how Focal loss removes alpha/gamma after building the loss string)
        for param in ["base_loss", "mode", "dcg_denominator", "dcg_type"]:
            suggested_params.pop(prefix + param, None)

        suggested_params[prefix + "loss_function_before_tuning"] = loss_function_before_tuning

        return suggested_params

    def default_parameters(self, prefix: str = "") -> dict[str, Any]:
        """
        Returns the default recommended parameters for the CatBoostRanker.

        The returned dictionary includes Optuna building-block keys (``base_loss``,
        ``mode``, ``dcg_denominator``, ``dcg_type``) that are used by the tuning
        logic to compose the composite ``loss_function`` string.  These building-block
        keys are **not** passed directly to CatBoost — they are consumed and removed
        by :meth:`suggested_params_loss`.

        The default trial is the loss of the estimator: YetiRank in ``Classic`` mode, or in ``NDCG`` mode
        with CatBoost's own defaults ``dcg_denominator=LogPosition`` and ``dcg_type=Base`` when ``top`` is
        set.

        Besides the CatBoost defaults, they contain the starting value of the settings of branches the estimator
        fixes: ``max_leaves`` for a Lossguide policy.

        Args:
            prefix : str, optional
                Optional prefix for parameter names (default: ``""``).

        Returns:
            dict[str, Any]: Default parameters for the ranker.
        """
        return models_utils.add_prefix_to_dict_keys(
            {**self._catboost_default_parameters(), **self._fixed_branch_parameters()}, prefix=prefix
        )

    def _catboost_default_parameters(self) -> dict[str, Any]:
        """CatBoost parameters (without prefix) that the constructor sets unless they are given, plus the loss
        building blocks."""
        defaults: dict[str, Any] = {
            "learning_rate": 0.03,
            "bootstrap_type": "MVS",
            "random_strength": 1,
            "grow_policy": "SymmetricTree",
            "boosting_type": "Plain",
            "max_depth": 6,
            "base_loss": "YetiRank",
        }

        if self.top is not None and self.top > 0:
            defaults["mode"] = "NDCG"
            defaults["dcg_denominator"] = "LogPosition"
            defaults["dcg_type"] = "Base"
        else:
            defaults["mode"] = "Classic"

        return defaults

    def _loss_starting_parameters(self) -> list[dict]:
        """
        Starting configurations for loss tuning, one per loss family that ``suggested_params_loss`` can choose.

        The default trial is YetiRank. Without ``top`` the starts are PairLogit and YetiRank in NDCG mode (CatBoost's
        ``LogPosition`` and ``Base`` settings), and, when pairwise tuning is possible, YetiRankPairwise and
        PairLogitPairwise. With ``top`` only YetiRankPairwise is offered, so that is the only extra start.
        QueryRMSE and QuerySoftMax get no start, because which of them is offered depends on the target, which is
        unknown here. Pairwise losses need ``SymmetricTree`` and ``Plain``, which are fixed whenever pairwise
        tuning is enabled.
        """
        if self.target_type == "multi_target":
            return []
        params: dict = cast(Any, self).get_params(deep=False)
        pairwise_possible: bool = bool(
            self.tune_pairwise_type
            and (params.get("grow_policy") or "SymmetricTree") == "SymmetricTree"
            and (params.get("boosting_type") or "Plain") == "Plain"
        )
        if _is_meaningful_loss_param(self.top):
            return [{"base_loss": "YetiRankPairwise"}] if pairwise_possible else []
        starts: list[dict] = [
            {"base_loss": "PairLogit"},
            {"base_loss": "YetiRank", "mode": "NDCG", "dcg_denominator": "LogPosition", "dcg_type": "Base"},
        ]
        if pairwise_possible:
            starts.extend([{"base_loss": "YetiRankPairwise"}, {"base_loss": "PairLogitPairwise"}])
        return starts


def ranker_predict_for_groups(
    model: "CatboostRankerMother",
    X: pd.DataFrame,
    group_id: np.ndarray,
    use_ranks: bool = False,
    normalize_by_group_size: bool = False,
) -> np.ndarray:
    """Predict scores or ranks for a dataset containing multiple ranking groups.

    Calls :meth:`CatboostRankerMother.predict` independently for each group so
    that when ``use_ranks=True`` ranks are assigned within each group rather than
    globally across the whole dataset.

    Parameters
    ----------
    model : CatboostRankerMother
        A fitted ranker.
    X : pd.DataFrame
        Feature matrix (n_samples, n_features).
    group_id : np.ndarray
        Group IDs aligned with ``X`` rows (one entry per row).
    use_ranks : bool
        Forwarded to :meth:`~CatboostRankerMother.predict`.
    normalize_by_group_size : bool
        Forwarded to :meth:`~CatboostRankerMother.predict`.

    Returns
    -------
    np.ndarray
        Predictions in the original row order of ``X``.
    """
    group_arr = _validate_ranking_group_id(group_id, len(X))
    result_dtype = int if use_ranks and not normalize_by_group_size else float

    if not use_ranks:
        # Raw scores are independent of group boundaries (only rank assignment needs
        # to be scoped per group), so a single vectorized predict() call is both
        # correct and far cheaper than one CatBoost call per group.
        return np.asarray(
            model.predict(X, use_ranks=False, normalize_by_group_size=normalize_by_group_size),
            dtype=result_dtype,
        )

    result = np.empty(len(X), dtype=result_dtype)

    for _, idx in utils.iter_group_indices(group_arr):
        X_group = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
        group_pred = model.predict(
            X_group,
            use_ranks=use_ranks,
            normalize_by_group_size=normalize_by_group_size,
        )
        if result_dtype is int:
            result[idx] = np.asarray(group_pred, dtype=int)
        else:
            result[idx] = group_pred

    return result


def ranker_predict_uncertainty_for_groups(
    model: "CatboostRankerMother",
    X: pd.DataFrame,
    group_id: np.ndarray,
    **kwargs,
) -> pd.DataFrame | np.ndarray:
    """Estimate uncertainty for a dataset containing multiple ranking groups.

    Calls :meth:`CatboostRankerMother.predict_uncertainty` independently for
    each group so that rank conversion and normalisation are applied within
    group boundaries. When ``use_ranks`` and ``normalize_by_group_size`` are
    both false (the defaults), the result is independent of group boundaries,
    so a single call is made for the whole dataset instead.

    Parameters
    ----------
    model : CatboostRankerMother
        A fitted ranker.
    X : pd.DataFrame
        Feature matrix (n_samples, n_features).
    group_id : np.ndarray
        Group IDs aligned with ``X`` rows.
    **kwargs
        Forwarded to :meth:`~CatboostRankerMother.predict_uncertainty`.

    Returns
    -------
    pd.DataFrame | np.ndarray
        Concatenated uncertainty DataFrame in the original row order of ``X``,
        with the same columns as :meth:`~CatboostRankerMother.predict_uncertainty`.
        With ``uncertainty_for_opt=True`` a one-dimensional numpy array of the
        ``knowledge_uncertainty`` values in the original row order.
    """
    if kwargs.get("return_raw", False) and not kwargs.get("uncertainty_for_opt", False):
        raise ValueError(
            "ranker_predict_uncertainty_for_groups does not support return_raw=True; "
            "call predict_uncertainty separately for each group to access raw scores."
        )

    group_arr = _validate_ranking_group_id(group_id, len(X))
    X = _as_dataframe(X, model)

    use_ranks = kwargs.get("use_ranks", False)
    normalize_by_group_size = kwargs.get("normalize_by_group_size", False)
    if not use_ranks and not normalize_by_group_size:
        # Same reasoning as the score-mode fast path in ranker_predict_for_groups:
        # virtual-ensemble scores and everything derived from them here (mean,
        # std, quantiles) are computed per row, independent of group boundaries,
        # as long as we're not converting to ranks or normalizing by group size.
        # A single predict_uncertainty() call is equivalent and avoids one
        # CatBoost call per group.
        return model.predict_uncertainty(X, **kwargs)

    if kwargs.get("uncertainty_for_opt", False):
        uncertainty: np.ndarray = np.empty(len(X), dtype=float)
        for _, idx in utils.iter_group_indices(group_arr):
            X_group = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
            uncertainty[idx] = np.ravel(model.predict_uncertainty(X_group, **kwargs))
        return uncertainty

    frames: list[pd.DataFrame] = []

    for _, idx in utils.iter_group_indices(group_arr):
        X_group = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
        group_frame = cast(pd.DataFrame, model.predict_uncertainty(X_group, **kwargs))
        group_frame.index = idx
        frames.append(group_frame)

    result = pd.concat(frames).sort_index()
    result.index = X.index
    return result
