import logging
import threading
from typing import Any, Literal, Optional, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from optuna.trial import Trial
from quantile_forest import RandomForestQuantileRegressor
from scipy.special import xlogy
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils

module_logger: logging.Logger = logging.getLogger(__name__)
DEFAULT_QUANTILES: list[float] = [0.25, 0.5, 0.75]


class _RandomForestMotherBase(AbstractMotherPipeline):
    """Base class for RandomForest models with common state management methods."""

    _extra_params: dict

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_saved_params_snapshot"] = self.get_params(deep=False)
        return state

    def __setstate__(self, state: dict) -> None:
        params = state.pop("_saved_params_snapshot", None)
        self.__dict__.update(state)

        if params:
            try:
                self.set_params(**params)
            except Exception:
                pass


class RandomForestClassifierMother(RandomForestClassifier, _RandomForestMotherBase):
    """
    A RandomForest classifier pipeline for the MOTHER framework, integrating hyperparameter optimization
    via Optuna and providing default parameter management. Inherits from both scikit-learn's
    RandomForestClassifier and the AbstractMotherPipeline for seamless integration with the MOTHER
    machine learning workflow.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        class_weight: Optional[Union[dict, list, Literal["balanced", "balanced_subsample"]]] = "balanced_subsample",
        **kwargs: Any,
    ):
        """
        Initializes the RandomForestClassifierMother with optional keyword arguments. See
        https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
        for available parameters.


        Args:
            class_weight: {"balanced", "balanced_subsample"} or dict or list of dicts, or None, optional
                We use the same typing as sklearn's RandomForestClassifier.
            **kwargs: Additional keyword arguments to pass to the RandomForestClassifier constructor.
        """
        valid_class_weights = ["balanced", "balanced_subsample", None]  # Add more valid options if needed
        if isinstance(class_weight, str) and class_weight not in valid_class_weights:
            raise ValueError("Invalid class weight")

        self._extra_params = dict(kwargs)
        super().__init__(n_estimators=n_estimators, class_weight=class_weight, **kwargs)

    def get_hyperparameter_space(self, X, y, trial: Trial, prefix: str = "") -> dict:
        """
        Defines the hyperparameter search space for RandomForestClassifier using Optuna.

        Args:
            X: Feature matrix for training data.
            y: Target vector for training data.
            trial (Trial): Optuna trial object for suggesting hyperparameters.
            prefix (str, optional): Prefix to add to hyperparameter names. Defaults to "".

        Returns:
            dict: Dictionary of hyperparameter names (with prefix) and their suggested values.
        """
        return utils.add_prefix_to_dict_keys(
            {
                "criterion": trial.suggest_categorical(
                    name=prefix + "criterion", choices=["gini", "entropy", "log_loss"]
                ),
                "max_features": trial.suggest_categorical(name=prefix + "max_features", choices=["sqrt", "log2"]),
                "min_samples_leaf": trial.suggest_int(name=prefix + "min_samples_leaf", low=1, high=5, step=1),
            },
            prefix=prefix,
        )

    def default_parameters(self, prefix: str = "", **kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Returns the default hyperparameters for the RandomForestClassifier.

        Args:
            prefix (str, optional): Prefix to add to hyperparameter names. Defaults to "".

        Returns:
            dict: Dictionary of default hyperparameter names (with prefix) and their values.
        """
        _defaults: dict[str, Any] = {
            "criterion": "gini",
            "max_features": "sqrt",
            "min_samples_leaf": 1,
        }
        if kwargs:
            module_logger.warning(
                "Default parameters for RandomForestRegressorMother are being overridden by provided kwargs."
            )
            _defaults.update(kwargs)
        return utils.add_prefix_to_dict_keys(
            _defaults,
            prefix=prefix,
        )

    def get_params(self, deep: bool = True) -> dict:
        """
        Return all constructor parameters, including those passed via **kwargs
        """
        try:
            params = super().get_params(deep=deep)
        except Exception:
            params = {}

        params.update(
            {
                "n_estimators": getattr(self, "n_estimators", 500),
                "class_weight": getattr(self, "class_weight", "balanced_subsample"),
            }
        )

        params.update(getattr(self, "_extra_params", {}))
        return params

    def set_params(self, **params) -> "RandomForestClassifierMother":
        if not params:
            return self

        # Store all params that aren't in the base constructor signature as extras
        extras = {}
        for k, v in params.items():
            setattr(self, k, v)
            if k not in {"n_estimators", "class_weight"}:
                extras[k] = v

        # Update _extra_params
        if hasattr(self, "_extra_params"):
            self._extra_params.update(extras)
        else:
            self._extra_params = dict(extras)

        # Try to set params on parent class
        try:
            super().set_params(**params)
        except Exception:
            pass

        return self

    def predict_uncertainty(
        self, X: Union[pd.DataFrame, np.ndarray], uncertainty_for_opt: bool = False, **kwargs: Any
    ) -> Union[pd.DataFrame, np.ndarray]:
        """
        Predict class labels and probabilities with an entropy decomposition over the trees.

        ``predict_proba`` averages the class probabilities of the trees, where each tree predicts
        the class mix of the training samples in its leaf. With ``p_t`` the probabilities of tree
        ``t`` and ``p`` their mean, the uncertainties (in nats) are:

        - ``total_uncertainty``: entropy of the forest probabilities, ``H(p)``.
        - ``data_uncertainty``: mean entropy of the individual trees, ``mean_t H(p_t)``.
        - ``knowledge_uncertainty``: ``H(p) - mean_t H(p_t)``, the mutual information between
          prediction and tree, i.e. the disagreement between the bootstrapped trees.

        With ``min_samples_leaf=1`` every leaf is pure, so each tree predicts 0 or 1 per class.
        Data uncertainty is then 0 and knowledge uncertainty equals the total: the uncertainty is
        entirely disagreement between trees. With larger leaves, trees predict mixed probabilities
        and the decomposition separates what each tree is unsure about by itself (data) from the
        disagreement between trees (knowledge).

        Parameters:
            X: Input features.
            uncertainty_for_opt: If True, return only the ``knowledge_uncertainty`` values as a
                one-dimensional numpy array. For several target columns, the maximum over targets is returned.
            **kwargs: Ignored, for pipeline compatibility.

        Returns:
            Union[pd.DataFrame, np.ndarray]: For a single output the columns ``pred``, ``proba_<class index>``,
            ``knowledge_uncertainty``, ``data_uncertainty`` and ``total_uncertainty``, with no prefix.
            Classifiers report no ``mean_predictions``. The ``proba_<i>`` columns follow ``classes_`` of that
            output. One output is one probability matrix, including a target passed as a single column, so its
            two classes are ``proba_0`` and ``proba_1``.
            For several outputs the same columns per output with the prefix ``target_<idx>_``.
            With ``uncertainty_for_opt=True`` a one-dimensional numpy array.
        """
        check_is_fitted(self)
        index = X.index if isinstance(X, pd.DataFrame) else None
        X_validated = self._validate_X_predict(X)
        n_classes = self.n_classes_ if isinstance(self.n_classes_, list) else [self.n_classes_]

        # One pass over the trees for both components: the forest probabilities are the mean of the tree
        # probabilities (as in predict_proba), the data uncertainty the mean of the tree entropies.
        proba_sums = [np.zeros((X_validated.shape[0], k)) for k in n_classes]
        entropy_sums = [np.zeros(X_validated.shape[0]) for _ in n_classes]
        lock = threading.Lock()

        def accumulate(tree: Any) -> None:
            tree_proba = tree.predict_proba(X_validated, check_input=False)
            tree_proba = tree_proba if isinstance(tree_proba, list) else [tree_proba]
            tree_entropy = [_entropy(proba) for proba in tree_proba]
            with lock:
                for target_idx, proba in enumerate(tree_proba):
                    proba_sums[target_idx] += proba
                    entropy_sums[target_idx] += tree_entropy[target_idx]

        Parallel(n_jobs=self.n_jobs, verbose=self.verbose, require="sharedmem")(
            delayed(accumulate)(tree) for tree in self.estimators_
        )
        n_trees = len(self.estimators_)
        forest_proba = [proba_sum / n_trees for proba_sum in proba_sums]
        data_uncertainty = [entropy_sum / n_trees for entropy_sum in entropy_sums]
        total_uncertainty = [_entropy(proba) for proba in forest_proba]
        # The difference is a mutual information and only negative through rounding.
        knowledge_uncertainty = [
            np.clip(total - data, 0.0, None) for total, data in zip(total_uncertainty, data_uncertainty)
        ]

        if uncertainty_for_opt:
            # knowledge_uncertainty is one array per target. Stack first so the max is across targets, per sample.
            return np.max(np.stack(knowledge_uncertainty, axis=0), axis=0)

        classes = self.classes_ if isinstance(self.classes_, list) else [self.classes_]
        frames: list[pd.DataFrame] = []
        for target_idx, proba in enumerate(forest_proba):
            prefix = "" if len(forest_proba) == 1 else f"target_{target_idx}_"
            # Probability columns are positional in classes_ of this fit; mother_cv aligns them across folds
            frames.append(
                pd.DataFrame(
                    {
                        f"{prefix}pred": classes[target_idx][np.argmax(proba, axis=1)],
                        **{f"{prefix}proba_{i}": proba[:, i] for i in range(proba.shape[1])},
                        f"{prefix}knowledge_uncertainty": knowledge_uncertainty[target_idx],
                        f"{prefix}data_uncertainty": data_uncertainty[target_idx],
                        f"{prefix}total_uncertainty": total_uncertainty[target_idx],
                    },
                    index=index,
                )
            )
        return pd.concat(frames, axis=1)


def _entropy(proba: np.ndarray) -> np.ndarray:
    """Row-wise entropy in nats, with 0 * log(0) = 0."""
    return -xlogy(proba, proba).sum(axis=1)


class RandomForestRegressorMother(RandomForestQuantileRegressor, _RandomForestMotherBase):
    """
    A RandomForest regression pipeline for the MOTHER framework, integrating hyperparameter optimization
    via Optuna, providing default parameter management and uncertainty quantification methods.
    This class inherits from both quantile-forest's RandomForestQuantileRegressor and the
    AbstractMotherPipeline for seamless integration with the MOTHER machine learning workflow.
    """

    def __init__(self, n_estimators: int = 500, min_samples_leaf: int = 5, **kwargs: Any):
        """
        Initializes the RandomForestRegressorMother with optional keyword arguments.
        See https://zillow.github.io/quantile-forest/generated/quantile_forest.RandomForestQuantileRegressor.html
        for available parameters.

        Args:
            **kwargs: Additional keyword arguments to pass to the RandomForestRegressor constructor.
        """

        self._extra_params = dict(kwargs)

        super().__init__(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, default_quantiles="mean", **kwargs
        )

    def get_hyperparameter_space(self, X, y, trial: Trial, prefix: str = "") -> dict:
        """
        Defines the hyperparameter search space for RandomForestRegressor using Optuna.

        Args:
            X: Feature matrix for training data.
            y: Target vector for training data.
            trial (Trial): Optuna trial object for suggesting hyperparameters.
            prefix (str, optional): Prefix to add to hyperparameter names. Defaults to "".

        Returns:
            dict: Dictionary of hyperparameter names (with prefix) and their suggested values.
        """
        suggested_params: dict = {
            "max_features": trial.suggest_categorical(name=prefix + "max_features", choices=["sqrt", "log2"]),
            "min_samples_leaf": trial.suggest_int(name=prefix + "min_samples_leaf", low=1, high=5, step=1),
        }

        choices = ["squared_error", "absolute_error", "poisson"]
        if np.any(y < 0):
            module_logger.debug("Target is not strictly non-negative, removing 'poisson' from criterion choices")
            choices.remove("poisson")

        suggested_params["criterion"] = trial.suggest_categorical(name=prefix + "criterion", choices=choices)
        return utils.add_prefix_to_dict_keys(suggested_params, prefix=prefix)

    def default_parameters(self, prefix: str = "", **kwargs: dict[str, Any]) -> dict[str, Any]:
        """
        Returns the default hyperparameters for the RandomForestRegressor.

        Args:
            prefix (str, optional): Prefix to add to hyperparameter names. Defaults to "".

        Returns:
            dict: Dictionary of default hyperparameter names (with prefix) and their values.
        """
        _defaults: dict[str, Any] = {
            "criterion": "squared_error",
            "max_features": "sqrt",
            "min_samples_leaf": 5,
        }
        if kwargs:
            module_logger.warning(
                "Default parameters for RandomForestRegressorMother are being overridden by provided kwargs."
            )
            _defaults.update(kwargs)
        return utils.add_prefix_to_dict_keys(
            _defaults,
            prefix=prefix,
        )

    @staticmethod
    def _ensure_2d_array(values: Union[pd.DataFrame, pd.Series, np.ndarray, list]) -> np.ndarray:
        """Return input as a 2D numpy array (n_samples, n_targets)."""
        array = np.asarray(values)
        if array.ndim == 1:
            return array.reshape(-1, 1)
        return array

    def _build_prediction_output(
        self,
        index: Optional[pd.Index],
        output_sections: dict[str, Optional[Union[pd.DataFrame, pd.Series, np.ndarray, list]]],
    ) -> pd.DataFrame:
        """Build a standardized prediction DataFrame from named output sections.

        Each section (for example ``pred``, ``mean_predictions`` or ``total_uncertainty``)
        is normalized to a 2D array and validated to have the same shape. The final output
        keeps a consistent column schema:
        - single-target: ``<section_name>``
        - multi-target: ``target_<idx>_<section_name>``
        """
        section_arrays: dict[str, np.ndarray] = {}
        n_samples: Optional[int] = None
        n_targets: Optional[int] = None

        for section_name, section_values in output_sections.items():
            if section_values is None:
                continue

            section_array = self._ensure_2d_array(section_values)
            if n_samples is None or n_targets is None:
                n_samples, n_targets = section_array.shape
            elif section_array.shape != (n_samples, n_targets):
                raise ValueError(
                    f"Section '{section_name}' has shape {section_array.shape}, expected {(n_samples, n_targets)}."
                )

            section_arrays[section_name] = section_array

        if n_samples is None or n_targets is None:
            raise ValueError("At least one prediction section with values is required to build the output.")

        section_frames = []
        for section_name, section_values in output_sections.items():
            if section_values is None:
                section_array = np.full((n_samples, n_targets), None, dtype=object)
            else:
                section_array = section_arrays[section_name]

            columns = [section_name] if n_targets == 1 else [f"target_{idx}_{section_name}" for idx in range(n_targets)]
            section_frames.append(pd.DataFrame(section_array, index=index, columns=columns))

        return pd.concat(section_frames, axis=1)

    def predict_uncertainty(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        return_quantiles: bool = False,
        quantiles: list[float] = DEFAULT_QUANTILES,
        uncertainty_for_opt: bool = False,
        **kwargs,
    ) -> Union[
        pd.DataFrame,
        np.ndarray,
        dict[str, pd.DataFrame],
        tuple[
            Union[pd.DataFrame, dict[str, pd.DataFrame]],
            Union[pd.DataFrame, dict[str, pd.DataFrame]],
        ],
    ]:
        """
        Predict the target value and estimate the uncertainty (optional) for RandomForestQuantileRegressor.
        The knowledge uncertainty estimation uses interquartile range of each sample.

        Parameters:
        - X: pd.DataFrame
            Input data for prediction.
        - return_quantiles: bool (default: False)
            If True, return quantile values.
        - uncertainty: bool (default: False)
            Whether estimate the uncertainty or not
        - quantiles : list = [0.25, 0.5, 0.75]
            List of quantiles to calculate the uncertainty. All values must be in the range [0, 1].
        - uncertainty_for_opt: bool (default: False)
            Whether to return only the estimated total uncertainty for optimization, as a
            one-dimensional numpy array (for several targets the maximum over the targets).
            Takes precedence over `return_quantiles`.

        Returns:
            Union[pd.DataFrame, np.ndarray, tuple[pd.DataFrame, pd.DataFrame | dict[str, pd.DataFrame]]]:
                - If `uncertainty_for_opt=True`: A one-dimensional numpy array of the
                  `total_uncertainty` values.
                - If `return_quantiles=False`: A DataFrame with columns:
                    - 'pred': The point prediction for each sample, the same values as `predict()`.
                    - 'mean_predictions': Empty. The forest reports quantiles, not a mean and a standard deviation.
                    - 'knowledge_uncertainty' : Empty.
                    - 'data_uncertainty' : Empty.
                    - 'total_uncertainty': The uncertainty quantified for each sample (interquartile range).
                  For several targets every column carries the prefix ``target_<idx>_``.
                - If `return_quantiles=True`: A tuple containing:
                    - The DataFrame described above.
                    - A quantile table (`pd.DataFrame` for single-target or
                      `dict[str, pd.DataFrame]` for multi-target).

        Raises:
            ValueError: If quantiles list is empty or contains values outside [0, 1].
        """

        check_is_fitted(self)

        # Avoid mutating caller/default list while ensuring required quantiles are present.
        quantiles = list(quantiles)

        # Validate quantiles
        if not quantiles:
            raise ValueError("Quantiles list cannot be empty.")

        invalid_quantiles = [q for q in quantiles if not 0 <= q <= 1]
        if len(invalid_quantiles) > 0:
            raise ValueError(f"All quantiles must be in the range [0, 1]. Invalid values: {invalid_quantiles}")

        # Ensure DEFAULT_QUANTILES are included for IQR calculation
        for q in DEFAULT_QUANTILES:
            if q not in quantiles:
                quantiles.append(q)
        quantiles.sort()

        # Get index for DataFrame creation
        index = X.index if isinstance(X, pd.DataFrame) else None

        # Get quantile predictions
        module_logger.info(f"Using provided quantile {quantiles} for prediction")
        quantile_predictions = super().predict(X, quantiles=quantiles)

        # Use the same prediction path as user-facing predict() to keep outputs aligned.
        point_predictions = self.predict(X)

        # Check if preditions has a multitask output (n_samples, n_targets, n_quantiles
        if quantile_predictions.ndim == 3 and quantile_predictions.shape[1] > 1:
            _, n_targets, _ = quantile_predictions.shape

            total_uncertainty = np.empty((quantile_predictions.shape[0], n_targets))
            per_target_quantiles = {}

            for task_idx in range(n_targets):
                target_index = f"target_{task_idx}"
                column_names: list[str] = [f"quantile_{q}" for q in quantiles]
                target_quantiles_df = pd.DataFrame(
                    quantile_predictions[:, task_idx, :],
                    index=index,
                    columns=column_names,  # type: ignore[arg-type]
                )

                per_target_quantiles[target_index] = target_quantiles_df
                total_uncertainty[:, task_idx] = (
                    target_quantiles_df[f"quantile_{0.75}"] - target_quantiles_df[f"quantile_{0.25}"]
                )

            uncertainty_output = self._build_prediction_output(
                index=index,
                output_sections={
                    "pred": point_predictions,
                    "mean_predictions": None,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": None,
                    "total_uncertainty": total_uncertainty,
                },
            )

            if uncertainty_for_opt:
                module_logger.warning(
                    "uncertainty_for_opt=True for multi-target regression: "
                    "returning max of per-target total_uncertainty as total_uncertainty."
                )
                return total_uncertainty.max(axis=1)

            if return_quantiles:
                return uncertainty_output, per_target_quantiles

            return uncertainty_output
        else:
            if quantile_predictions.shape[1] != len(quantiles):
                module_logger.warning("Shape mismatch between predictions and quantiles. Check model configuration!")

            total_uncertainty = (
                quantile_predictions[:, quantiles.index(0.75)] - quantile_predictions[:, quantiles.index(0.25)]
            )

            uncertainty_output = self._build_prediction_output(
                index=index,
                output_sections={
                    "pred": point_predictions,
                    "mean_predictions": None,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": None,
                    "total_uncertainty": total_uncertainty,
                },
            )

            if uncertainty_for_opt:
                return np.asarray(total_uncertainty, dtype=float)
            if return_quantiles:
                quantile_table = pd.DataFrame(
                    quantile_predictions,
                    index=index,
                    columns=[f"quantile_{q}" for q in quantiles],
                )
                return uncertainty_output, quantile_table
            return uncertainty_output

    def get_params(self, deep: bool = True) -> dict:
        """
        Return all constructor parameters, including those passed via **kwargs
        """
        try:
            params = super().get_params(deep=deep)
        except Exception:
            params = {}

        params.update(
            {
                "n_estimators": getattr(self, "n_estimators", 500),
                "min_samples_leaf": getattr(self, "min_samples_leaf", 5),
            }
        )

        params.update(getattr(self, "_extra_params", {}))
        return params

    def set_params(self, **params) -> "RandomForestRegressorMother":
        if not params:
            return self

        # Store all params that aren't in the base constructor signature as extras
        extras = {}
        for k, v in params.items():
            setattr(self, k, v)
            if k not in {"n_estimators", "min_samples_leaf"}:
                extras[k] = v

        # Update _extra_params
        if hasattr(self, "_extra_params"):
            self._extra_params.update(extras)
        else:
            self._extra_params = dict(extras)

        # Try to set params on parent class
        try:
            super().set_params(**params)
        except Exception:
            pass

        return self
