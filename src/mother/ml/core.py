import inspect
import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from optuna.trial import Trial
from sklearn import compose as skl_comp
from sklearn import pipeline as skl_pipe

module_logger = logging.getLogger(__name__)

# Fields produced by predict_uncertainty for every target. Order mirrors the single-target schema.
# SCHEMA CONTRACT:
# - Regressors: (pred, mean_predictions, knowledge_uncertainty, data_uncertainty, total_uncertainty)
# - Classifiers: (pred, proba_0...proba_N, knowledge_uncertainty, data_uncertainty, total_uncertainty)
#
# Design choice: Classifiers explicitly do NOT include mean_predictions because:
# 1. "mean_predictions" implies an ensemble average of a continuous target, which is meaningless for discrete classes
# 2. Classifiers report class probabilities via proba_* columns instead, which serve as the prediction distribution
# 3. This divergence is intentional and documented to avoid confusion about classifier output semantics
# 4. Code that processes classifier outputs should check for predict_proba method to distinguish behavior
_UNCERTAINTY_SCHEMA = ("pred", "mean_predictions", "knowledge_uncertainty", "data_uncertainty", "total_uncertainty")
_UNCERTAINTY_SCHEMA_CLASSIFIER = ("pred", "knowledge_uncertainty", "data_uncertainty", "total_uncertainty")


class AbstractMotherPipeline(ABC):
    """
    The abstract Mother pipeline is a conventional sklearn estimator / transformer etc. but adds methods for
    hyperparameter definition. Furthermore, it ensures for non sklearn classes and derived classes that they are
    compatible to the sklearn pipeline interface. This is done by implementing the get_params and set_params methods.
    """

    @abstractmethod
    def get_hyperparameter_space(self, X, y, trial: Trial, prefix: str = "") -> dict:
        raise NotImplementedError

    def default_parameters(self, prefix: str = "") -> dict:
        return {}

    def get_all_params(self) -> dict:
        if hasattr(super, "get_all_params"):
            return super.get_all_params()  # type: ignore
        module_logger.warning("Could not find get_all_params method in the parent class (%s).", self.__class__.__name__)
        return {}

    @abstractmethod
    def set_params(self, **params):
        raise NotImplementedError(
            "set_params method is not implemented. Please implement this method in the derived class."
        )

    @abstractmethod
    def get_params(self, deep=True) -> dict:
        raise NotImplementedError(
            "get_params method is not implemented. Please implement this method in the derived class."
        )

    def predict_uncertainty(self, X: pd.DataFrame, uncertainty_for_opt: bool = False, **kwargs):
        """
        Coordinating method for uncertainty prediction. This is a simple fallback for models
        without a specialized predict_uncertainty implementation.

        Models with specialized uncertainty estimation (e.g., CatBoost, TabPFN, RandomForest)
        should override this method with their own implementations.

        For single-target classifiers with ``predict_proba``, the entropy of the predicted
        class probabilities (in nats) is reported as ``total_uncertainty``. A single model
        yields one probability vector, so the entropy cannot be split into data and knowledge
        uncertainty, which requires several ensemble members (trees, virtual ensembles,
        dropout samples) to compare. Both components are therefore left empty instead of
        reporting a knowledge uncertainty of 0, which would wrongly suggest the model is
        certain wherever it lacks data. The entropy is still a practical active-learning
        signal: uncertainty sampling by entropy is a well-established baseline that often
        performs close to knowledge-based selection, for example with CatBoost. Its main
        limitation is that it mostly targets samples near the decision boundary. Models whose
        confidence grows away from the training data, such as logistic regression, can
        assign low entropy to unexplored regions.

        Args:
            X (pd.DataFrame): Input features to predict target values
            uncertainty_for_opt (bool): If True, return a single uncertainty as a one-dimensional
                numpy array, preferring ``knowledge_uncertainty`` when available and otherwise
                ``total_uncertainty``. Raises ``NotImplementedError`` when neither
                uncertainty estimate is available.
            **kwargs: Additional keyword arguments

        """
        module_logger.warning(
            f"Uncertainty quantification is not implemented for {self.__class__.__name__}. "
            "predict() will be used as a fallback."
        )
        pred_res = self.predict(X)

        # make a standardised output data frame
        # this only works for single-task output (not supporting multi-task learning)
        if len(pred_res.shape) == 1:
            # single dim output
            pred_res = pd.DataFrame(
                {
                    "pred": pred_res,
                    "mean_predictions": None,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": None,
                    "total_uncertainty": None,
                },
            )
        elif (len(pred_res.shape) == 2) and (pred_res.shape[-1] == 1):
            # 2D output with one col - extract the single column using [:, 0]
            single_col = pred_res.iloc[:, -1] if isinstance(pred_res, pd.DataFrame) else pred_res[:, -1]
            pred_res = pd.DataFrame(
                {
                    "pred": single_col,
                    "mean_predictions": None,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": None,
                    "total_uncertainty": None,
                },
            )

        elif (len(pred_res.shape) == 2) and (pred_res.shape[-1] > 1):
            # Multi-target output: one column per (target, field) pair, same field order as single-target.
            # Only point predictions are available in this generic fallback.
            # Ensemble means and uncertainty fields remain unset to match the single-target contract.
            pred_array = np.asarray(pred_res)
            n_targets = pred_array.shape[1]
            # Point predictions only, so the columns include mean_predictions.
            # This branch does not write proba_* columns, including when the estimator
            # defines predict_proba. mean_predictions is omitted only once those
            # probability columns are present.
            schema = _UNCERTAINTY_SCHEMA
            pred_res = pd.DataFrame(
                {
                    f"target_{i}_{field}": (pred_array[:, i] if field == "pred" else None)
                    for i in range(n_targets)
                    for field in schema
                }
            )

        if isinstance(pred_res, pd.DataFrame) and hasattr(self, "predict_proba") and "pred" in pred_res.columns:
            module_logger.warning(
                f"Uncertainty quantification is not implemented for {self.__class__.__name__}. "
                f"predict() predict_proba() will be used as a fallback "
                f"with entropy-based uncertainty for classification tasks."
            )
            model_predictions_proba = self.predict_proba(X)  # type: ignore[attr-defined]
            if hasattr(model_predictions_proba, "shape") and len(model_predictions_proba.shape) == 2:
                # Classifiers have no mean_predictions; the class probabilities follow in proba_* columns
                pred_res = pred_res.drop(columns=["mean_predictions"], errors="ignore")

                n_classes = model_predictions_proba.shape[1]
                prediction_columns_proba = [f"proba_{i}" for i in range(n_classes)]
                proba_df = pd.DataFrame(
                    data=model_predictions_proba, index=pred_res.index, columns=prediction_columns_proba
                )

                # Entropy (nats) as a default total uncertainty estimate for classifiers.
                model_predictions_proba = np.clip(model_predictions_proba, 1e-10, 1.0)
                pred_res["total_uncertainty"] = -np.sum(
                    model_predictions_proba * np.log(model_predictions_proba), axis=1
                )

                # Keep output order aligned with CatBoost layout:
                # pred, proba_*, then the remaining uncertainty columns.
                remaining_cols = [col for col in pred_res.columns if col != "pred"]
                pred_res = pd.concat([pred_res[["pred"]], proba_df, pred_res[remaining_cols]], axis=1)

        if isinstance(X, pd.DataFrame) and isinstance(pred_res, pd.DataFrame):
            pred_res.set_index(X.index, inplace=True)

        if uncertainty_for_opt:
            if isinstance(pred_res, pd.DataFrame):
                # For optimization, return only uncertainty. Prioritize knowledge_uncertainty.
                uncertainty_cols = []
                for col in ["knowledge_uncertainty", "total_uncertainty"]:
                    if col in pred_res.columns and pred_res[col].notna().any():
                        uncertainty_cols.append(col)

                if not uncertainty_cols:
                    # No uncertainty available: raise error instead of silently returning full table
                    raise NotImplementedError(
                        f"Uncertainty quantification is not implemented for {self.__class__.__name__}. "
                        f"Cannot use uncertainty_for_opt=True as a fallback, since it requires a "
                        f"single uncertainty column for optimization/active learning. "
                        f"Please use a model with explicit uncertainty support "
                        f"(e.g., CatBoost, RandomForest, TabPFN, NODE)."
                    )

                # Prefer knowledge_uncertainty (epistemic, used for active learning)
                preferred_col = (
                    "knowledge_uncertainty" if "knowledge_uncertainty" in uncertainty_cols else "total_uncertainty"
                )
                return pred_res[preferred_col].to_numpy(dtype=float)
            else:
                # Non-DataFrame output not supported for uncertainty_for_opt
                return pred_res

        return pred_res


class _GroupIdArgInFitFunctionMixin:
    """helper class to pass the keyword 'group_id' to the fit function of a pipeline step"""

    def fit(self, X, y=None, **fit_params):
        """
        Fit the pipeline to the given data.
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The input data.
        y : array-like, shape (n_samples,) or (n_samples, n_outputs), optional
            The target values.
        **fit_params : keyword arguments
            Additional parameters to pass to the fit method of each step.
        """
        group_id = fit_params.pop("group_id", None)

        for step_name, step in getattr(self, self.iterative_steps):
            if hasattr(step, "fit"):
                if group_id is not None:
                    step.fit(X, y, group_id=group_id, **fit_params)
                else:
                    step.fit(X, y, **fit_params)

        return self


class _SklComposeWithHyperparameterRooting(AbstractMotherPipeline):
    """The _SklComposeWithHyperparameterRooting class is a utility class designed to facilitate
    the composition of hyperparameter spaces for pipeline and column transformer steps.
    It inherits from AbstractMotherPipeline, which defines the structure for hyperparameter-related methods.
    The class contains a class attribute iterative_steps, which specifies the attribute name that holds the steps
    of the pipeline or column transformer.
    The core functionality of this class is provided by the
    _dict_concatenation_on_pipelinestep_method_with_prefix method. This method takes a method name and a dictionary of
    method arguments, iterates over the steps defined in iterative_steps, and checks if each step object has the
    specified method. If the method exists, it is called with the provided arguments, and the results are concatenated
    into a single dictionary with prefixed keys to avoid naming conflicts.

    The class also defines two public methods: get_hyperparameter_space and default_parameters. These methods utilize
    _dict_concatenation_on_pipelinestep_method_with_prefix to gather and concatenate the results from the corresponding
    methods of each step object. This allows for the seamless integration and management of hyperparameters across
    different steps of a pipeline or column transformer.
    """

    # name of the attribute that contains the steps (different for Pipeline, and
    iterative_steps: str = "steps"
    # ColumnTransformer)

    def _dict_concatenation_on_pipelinestep_method_with_prefix(
        self, method_name: str, method_kwargs: dict, prefix: str
    ) -> dict:
        out = {}
        for step_ in getattr(self, self.iterative_steps):
            stepname, obj = (step_[0], step_[1]) if len(step_) > 2 else step_
            if hasattr(obj, method_name):
                method = getattr(obj, method_name)

                out = {**out, **method(**method_kwargs, prefix=prefix + stepname + "__")}

        return out

    def get_hyperparameter_space(self, X, y, trial: Trial, prefix: str = "") -> dict:
        suggested_params = self._dict_concatenation_on_pipelinestep_method_with_prefix(
            "get_hyperparameter_space", {"X": X, "y": y, "trial": trial}, prefix=prefix
        )
        return suggested_params

    def default_parameters(self, prefix: str = "") -> dict:
        return self._dict_concatenation_on_pipelinestep_method_with_prefix("default_parameters", {}, prefix=prefix)


class PipelineWithHyperparameterRooting(skl_pipe.Pipeline, _SklComposeWithHyperparameterRooting):
    iterative_steps: str = "steps"

    def predict_uncertainty(self, X, **kwargs):
        """Transform the data and apply predict_uncertainty with the final estimator.

        Call transform of each transformer in the pipeline. The transformed
        data are finally passed to the final estimator that calls predict_uncertainty.

        Step-specific parameters are passed to intermediate transformers and the final
        estimator using sklearn's naming convention (step_name__param_name). The method
        inspects the signature of each step's transform method to determine if it accepts
        keyword arguments (has **kwargs). Only steps that accept keyword arguments will
        receive their step-specific parameters.

        Parameters
        ----------
        X : array-like
            Data to predict on. Must fulfill input requirements of first step
            of the pipeline.
        **kwargs : dict
            Parameters passed to pipeline steps using sklearn's naming convention
            (step_name__param_name). For example:
            - ml_model__n_ensembles=100  -> passed to final estimator's predict_uncertainty
            - feature_selector__param=value -> passed to feature_selector's transform,
              but only if its transform method signature includes **kwargs

        Raises
        ------
        ValueError
            If any parameter does not follow the step_name__param_name convention.
        TypeError
            If any non-final pipeline step does not implement a transform method.

        Returns
        -------
        result : DataFrame or array-like
            Result of calling predict_uncertainty on the final estimator.
        """
        try:
            # Validate that all kwargs follow step__param convention (like sklearn)
            step_names = {step_name for step_name, _ in self.steps}
            unmatched_params = set()

            for key in kwargs:
                if "__" not in key:
                    unmatched_params.add(key)
                else:
                    step_prefix = key.split("__")[0]
                    if step_prefix not in step_names:
                        unmatched_params.add(key)

            if unmatched_params:
                raise ValueError(
                    f"predict_uncertainty() got unexpected keyword argument(s): {sorted(unmatched_params)}. "
                    f"Parameters must follow the pattern 'step_name__param_name' where step_name is one of: "
                    f"{sorted(step_names)}. For example: ml_model__n_ensembles=100"
                )

            # Separate kwargs by step name prefix (sklearn compatibility)
            step_kwargs = {}
            for step_name, _ in self.steps:
                step_kwargs[step_name] = {}
                prefix = step_name + "__"
                for key, value in kwargs.items():
                    if key.startswith(prefix):
                        # Remove the prefix from the parameter name
                        param_name = key[len(prefix) :]
                        step_kwargs[step_name][param_name] = value

            # Transform through all intermediate steps
            Xt = X
            for idx in range(len(self.steps) - 1):
                step_name, step = self.steps[idx]

                if not hasattr(step, "transform"):
                    raise TypeError(
                        f"Pipeline step {idx} ({type(step).__name__}) does not implement a 'transform' method. "
                        "All non-final steps must be transformers."
                    )

                # Check if transform method accepts **kwargs by inspecting its signature
                transform_signature = inspect.signature(step.transform)
                accepts_kwargs = any(
                    param.kind == inspect.Parameter.VAR_KEYWORD for param in transform_signature.parameters.values()
                )

                # Pass step-specific kwargs to transform only if the method accepts them
                if accepts_kwargs and step_kwargs[step_name]:
                    Xt = step.transform(Xt, **step_kwargs[step_name])
                else:
                    Xt = step.transform(Xt)

            final_step_name, final_estimator = self.steps[-1]

            return final_estimator.predict_uncertainty(Xt, **step_kwargs[final_step_name])
        except AttributeError as e:
            module_logger.error(
                "Error during predict_uncertainty. "
                "Ensure that all non-final steps implement .transform() "
                "and the final estimator implements .predict_uncertainty()."
            )
            raise e


class ColumnTransformerWithHyperparameterRooting(skl_comp.ColumnTransformer, _SklComposeWithHyperparameterRooting):
    """adds hyperparameter spaces from all column-transformer-steps together, and adds prefixes as necessary
    to parameter names"""

    iterative_steps: str = "transformers"

    @staticmethod
    def _coerce_column_names(X):
        """Ensure DataFrame column names are strings.

        sklearn ≥1.8 does not store ``feature_names_in_`` when columns are not
        strings, and ``get_feature_names_out()`` then generates ``x0/x1/…``
        placeholder names.  feature_engine transformers store the original
        (integer) column names in their own ``feature_names_in_``, causing a
        mismatch.  Converting once at the ColumnTransformer boundary keeps both
        layers in sync without affecting callers.
        """
        if isinstance(X, pd.DataFrame) and not all(isinstance(c, str) for c in X.columns):
            return X.rename(columns=str)
        return X

    def fit(self, X, y=None, **params):
        return super().fit(self._coerce_column_names(X), y, **params)

    def fit_transform(self, X, y=None, **params):
        return super().fit_transform(self._coerce_column_names(X), y, **params)

    def transform(self, X):
        return super().transform(self._coerce_column_names(X))


class FeatureUnionWithHyperparameterRooting(skl_pipe.FeatureUnion, _SklComposeWithHyperparameterRooting):
    iterative_steps: str = "transformer_list"
