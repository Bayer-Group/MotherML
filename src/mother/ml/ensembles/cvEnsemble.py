"""Ensembles of pre-fitted classifiers, typically the models of cross-validation folds.

A cross-validation run trains one estimator per fold. The classes in this module combine such
already fitted estimators into one scikit-learn compatible classifier and add an uncertainty
estimate that uses the disagreement between the members. The members are not refitted, and their
parameters cannot be changed through the ensemble. Only single-target classification is supported.

The module provides:

- :class:`UncertaintyType`: the kinds of uncertainty (knowledge, data and total) reported in the
  ``*_uncertainty`` columns.
- :class:`EnsembleDerivedUncertaintyMethod`: the formulas that
  :class:`EnsembleDerivedUncertaintyClassifier` can use to compute uncertainty from the member
  probabilities.
- :class:`CVEnsembleClassifierMother`: abstract base class. It validates the members, averages their
  predicted probabilities (``predict_proba``), takes the class with the highest averaged
  probability (``predict``) and leaves ``predict_uncertainty`` to the subclasses.
- :class:`EnsembleDerivedUncertaintyClassifier`: derives uncertainty from the member probabilities
  (``predict_proba`` of each member) with entropy, variance or disagreement, instead of using the
  uncertainty values of the members.
- :class:`EnsembleAverageUncertaintyClassifier`: averages the uncertainties that each member returns
  from its own ``predict_uncertainty`` method.

Example:
    >>> from mother.ml.ensembles.cvEnsemble import EnsembleDerivedUncertaintyClassifier
    >>> ensemble = EnsembleDerivedUncertaintyClassifier(estimators=fold_models)  # doctest: +SKIP
    >>> probabilities = ensemble.predict_proba(X)  # doctest: +SKIP
    >>> uncertainty = ensemble.predict_uncertainty(X, uncertainty_method="entropy")  # doctest: +SKIP
"""

import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

module_logger: logging.Logger = logging.getLogger(__name__)


class UncertaintyType(Enum):
    """Kinds of predictive uncertainty reported by the ensembles.

    The value of each member is the prefix of the corresponding ``<value>_uncertainty`` column of
    the result of ``predict_uncertainty``. :class:`EnsembleAverageUncertaintyClassifier` uses the
    values to find these columns in the output of the member estimators.

    Attributes:
        KNOWLEDGE: ``"knowledge"``. Uncertainty that comes from the model, estimated from the
            disagreement between ensemble members.
        DATA: ``"data"``. Uncertainty that comes from the data itself, estimated as the average
            uncertainty of the individual members.
        TOTAL: ``"total"``. Overall predictive uncertainty. For the entropy method it equals the
            sum of knowledge and data uncertainty.
    """

    __order__ = "KNOWLEDGE DATA TOTAL"
    KNOWLEDGE = "knowledge"
    DATA = "data"
    TOTAL = "total"


class EnsembleDerivedUncertaintyMethod(Enum):
    """Formulas used by :class:`EnsembleDerivedUncertaintyClassifier` to derive uncertainty.

    All methods work on the member probabilities with shape ``(n_estimators, n_samples,
    n_classes)``. The ``uncertainty_method`` argument of
    :meth:`EnsembleDerivedUncertaintyClassifier.predict_uncertainty` accepts a member or its
    string value.

    Attributes:
        ENTROPY: ``"entropy"``. Total uncertainty is the Shannon entropy (natural logarithm) of
            the averaged probabilities and data uncertainty is the mean entropy of the members.
            Knowledge uncertainty is their difference, clamped at zero, so that total equals
            knowledge plus data.
        VARIANCE: ``"variance"``. Knowledge uncertainty is the variance of the member
            probabilities across members, averaged over the classes. No data or total uncertainty
            is returned.
        DISAGREEMENT: ``"disagreement"``. Knowledge uncertainty is the sum over members of the
            Kullback-Leibler divergence between each member's probabilities and the averaged
            probabilities (Lakshminarayanan et al., 2017). No data or total uncertainty is
            returned.
    """

    ENTROPY = "entropy"
    VARIANCE = "variance"
    DISAGREEMENT = "disagreement"


class CVEnsembleClassifierMother(ABC, MetaEstimatorMixin, ClassifierMixin, BaseEstimator):
    """
    Homogeneous ensemble classifier that combines predictions from multiple fixed pre-fitted estimators. As it inherits
    from `BaseEstimator`, it follows the scikit-learn estimator interface. Ensembles are meta-estimators and can
    be recognized as such by scikit-learn utilities.

    Note:
        - Only single-target predictions are supported.
        - Assumes that member estimators are pre-fitted, so usage with MotherTuning or similar is not intended.
        - Can provide predicted probabilities and uncertainties with the `predict_uncertainty` method.

    Attributes:
        estimators (list): List of pre-fitted estimators to be used in the ensemble. Each estimator must have a
        `classes_` attribute and a `predict_uncertainty` method. All estimator instances have to be of the same type.

    Methods:
        get_hyperparameter_space: Returns the hyperparameter search space for the ensemble (no tunable hyperparameters
        so far, so an empty dictionary is returned).
        set_params: Rejects parameter updates; returns self unchanged when no parameters are provided.
        get_params: Gets the parameters of the ensemble.
        fit: Fits the ensemble (no-op as estimators are pre-fitted).
        predict: Predicts labels using the aggregated outputs of the ensemble members.
        predict_proba: Predicts class probabilities using the ensemble.
        predict_uncertainty: Predicts uncertainties associated with the ensemble's predictions.
    """

    def __init__(self, estimators: list):
        """Create an ensemble from pre-fitted estimators.

        The members are validated once. Afterwards ``classes_`` and, when the first member exposes
        them, ``feature_names_in_`` and ``n_features_in_`` are copied from the first member so that
        the ensemble counts as fitted.

        Args:
            estimators: Pre-fitted estimators of the same type, at least two. Each one needs a
                ``classes_`` attribute with distinct one-dimensional labels that are identical
                across members, and a ``predict_uncertainty`` method. Subclasses additionally use
                ``predict_proba`` of the members.

        Raises:
            ValueError: If there are fewer than two estimators, they are not all of the same type,
                one is not fitted, one lacks ``classes_`` or ``predict_uncertainty``, or the class
                labels are invalid or differ between members.
        """
        self.estimators = estimators
        self._validate_estimators(estimators)

        # Set fitted attribute "classes_" since member estimators are already fitted and fit() is a no-op
        self._set_fitted_attributes()

    @staticmethod
    def _validate_estimators(estimators: list) -> None:
        """
        Validate the provided estimators for the ensemble and their class label consistency.

        Args:
            estimators (list): List of pre-fitted estimators to be used in the ensemble.

        Raises:
            ValueError: If the estimators list has fewer than two members, if estimator instances are not of
            the same type, if any estimator is not fitted, if any estimator lacks the required attributes,
            or if class labels are inconsistent across estimators.
        """
        if len(estimators) < 2:
            raise ValueError("At least two estimators must be provided as ensemble members.")

        classes = None
        expected_type = type(estimators[0])
        for i, estimator in enumerate(estimators):
            # Validate that each estimator has same model type
            if not isinstance(estimator, expected_type):
                raise ValueError(f"Estimator {i} must be of type {expected_type.__name__}.")

            # Validate that each member estimator is fitted
            try:
                check_is_fitted(estimator)
            except NotFittedError as e:
                raise ValueError(f"Estimator {i} is not fitted.") from e

            # Validate that each member estimator has required attributes
            if not hasattr(estimator, "classes_"):
                raise ValueError(f"Estimator {i} must have a 'classes_' attribute.")
            if not callable(getattr(estimator, "predict_uncertainty", None)):
                raise ValueError(f"Estimator {i} must have a 'predict_uncertainty' method.")

            # Validate that member classes are one-dimensional, non-empty, and unique
            member_classes = np.asarray(estimator.classes_)
            if (
                member_classes.ndim != 1
                or len(member_classes) == 0
                or len(np.unique(member_classes)) != len(member_classes)
            ):
                raise ValueError(f"Estimator {i} must have distinct one-dimensional class labels (classes_).")
            if i == 0:
                classes = member_classes
            if not (member_classes == classes).all():
                raise ValueError("All estimators must have the same class labels.")

    def _set_fitted_attributes(self) -> None:
        """
        Set the fitted attributes for the ensemble based on its member estimators.

        Returns:
            None
        """
        if hasattr(self, "classes_") and self.classes_ is not None:
            return

        # After validating member estimators and their class labels, set the ensemble's classes_ attribute
        self.classes_ = np.asarray(self.estimators[0].classes_)

        # Set optional feature attributes, if exposed by member estimator
        self.feature_names_in_ = getattr(self.estimators[0], "feature_names_in_", None)
        self.n_features_in_ = getattr(self.estimators[0], "n_features_in_", None)

    def __sklearn_clone__(self):
        """
        Return an independent frozen ensemble, preserving fitted ensemble estimators.

        Overrides the default sklearn clone behavior.

        Returns:
            self: A deepcopy of the ensemble instance with all fitted estimators preserved.
        """
        return deepcopy(self)

    def __sklearn_tags__(self):
        """
        Returns the scikit-learn estimator tags for the ensemble.

        Advertises only real ensemble capabilities.

        Returns:
            dict: Scikit-learn tags dictionary with multi-output set to False.
        """
        tags = super().__sklearn_tags__()

        # Does not support multi-output targets
        tags.target_tags.multi_output = False

        return tags

    def set_params(self, **params):
        """
        Rejects parameter updates because ensemble members are fixed after initialization.

        Args:
            **params: Parameters to set.

        Returns:
            self: Returns the unchanged ensemble instance when no parameters are provided.

        Raises:
            ValueError: If any parameters are provided.
        """
        if params:
            raise ValueError(f"Setting parameters is not allowed for {self.__class__.__name__}")
        return self

    def get_params(self, deep: bool = False) -> dict:
        """
        Retrieves the parameters of the ensemble.

        Args:
            deep (bool): If True, will return the parameters of the estimators as well. Default is False.

        Returns:
            dict: Dictionary containing the parameters of the ensemble and its estimators.
        """
        params = {"estimators": self.estimators}

        if deep:
            params.update(
                {
                    **{
                        f"estimator_{i}__{key}": value
                        for i, est in enumerate(self.estimators)
                        for key, value in est.get_params(deep=deep).items()
                    }
                }
            )

        return params

    def fit(self, X=None, y=None, **fit_params):
        """
        No operation is performed if no data is given. Since the ensemble members are pre-fitted, this method does not
        perform any refitting.

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray): Target labels.
            **fit_params: Additional fit parameters.

        Returns:
            self: Returns the ensemble instance.

        Raises:
            ValueError: If any data or fit_params are provided.
        """
        if X or y or fit_params:
            raise ValueError(f"Ensemble members of {self.__class__.__name__} are already fitted. Cannot refit.")
        return self

    def _aggregate_probas(self, estimator_probas: np.ndarray, strategy: str = "average") -> np.ndarray:
        """
        Aggregates predicted probabilities from multiple estimators using the specified strategy.

        Args:
            estimator_probas (np.ndarray): Predicted probabilities from multiple estimators,
            shape (n_estimators, n_samples, n_classes).
            strategy (str): Strategy for aggregating predictions. Current options are:
                - "average" (default): Aggregates predicted probabilities across estimators by computing the mean for
                    each sample.

        Returns:
            np.ndarray: Aggregated predicted probabilities for each sample, shape (n_samples, n_classes).
        """

        # input validation
        if estimator_probas.ndim != 3:  # shape (n_estimators, n_samples, n_classes)
            raise ValueError(
                f"Unexpected dimension for probas: {estimator_probas.ndim}."
                + "Should be 3 (n_estimators, n_samples, n_classes)."
            )

        if strategy == "average":
            mean_probas = np.mean(
                estimator_probas, axis=0
            )  # Mean across estimators for each sample -> shape (n_samples, n_classes)
            return mean_probas
        else:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")

    def _collect_member_probas(self, X: pd.DataFrame) -> np.ndarray:
        """
        Collect predicted probabilities from all ensemble members.

        Args:
            X (pd.DataFrame): Input features.

        Returns:
            np.ndarray: Stacked probabilities, shape (n_estimators, n_samples, n_classes).
        """
        probas = []
        for estimator in self.estimators:
            prediction = estimator.predict_proba(X)
            probas.append(self._extract_member_probas(prediction))
        return np.stack(probas)

    def _extract_member_probas(self, prediction: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Extract and validate member probabilities from an estimator output.

        Args:
            prediction (pd.DataFrame | np.ndarray): Raw output from the estimator.

        Returns:
            np.ndarray: Validated class probabilities, shape (n_samples, n_classes).

        Raises:
            ValueError: If probabilities are invalid (NaN, out of [0, 1], or don't sum to 1).
        """
        member_probas = (
            prediction.filter(like="proba_").to_numpy(dtype=float)
            if isinstance(prediction, pd.DataFrame)
            else np.asarray(prediction, dtype=float)
        )

        if member_probas.ndim != 2 or member_probas.shape[1] != len(self.classes_):
            raise ValueError(
                f"Unexpected shape for member probas: got {member_probas.shape}; "
                f"expected (n_samples, {len(self.classes_)}) for {len(self.classes_)} classes."
            )

        if (
            not np.isfinite(member_probas).all()
            or np.any((member_probas < 0) | (member_probas > 1))
            or not np.allclose(np.sum(member_probas, axis=1), 1)
        ):
            raise ValueError("Estimator returned invalid class probabilities.")

        return member_probas

    @staticmethod
    def _build_result(
        X: pd.DataFrame,
        ensemble_pred: np.ndarray,
        ensemble_probas: np.ndarray,
        knowledge_uncertainty: np.ndarray | None = None,
        data_uncertainty: np.ndarray | None = None,
        total_uncertainty: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """
        Construct a results DataFrame from predictions and uncertainties.

        Args:
            X (pd.DataFrame): Input features (used for index).
            ensemble_pred (np.ndarray): Predicted class labels, shape (n_samples,).
            ensemble_probas (np.ndarray): Class probabilities, shape (n_samples, n_classes).
            knowledge_uncertainty (np.ndarray | None): Knowledge uncertainty, shape (n_samples,).
            data_uncertainty (np.ndarray | None): Data uncertainty, shape (n_samples,).
            total_uncertainty (np.ndarray | None): Total uncertainty, shape (n_samples,).

        Returns:
            pd.DataFrame: Results with 'pred', 'proba_*', and uncertainty columns.
        """
        pred_res = pd.DataFrame(
            {
                "pred": ensemble_pred,
                **{f"proba_{i}": ensemble_probas[:, i] for i in range(ensemble_probas.shape[1])},
                "knowledge_uncertainty": knowledge_uncertainty,
                "data_uncertainty": data_uncertainty,
                "total_uncertainty": total_uncertainty,
            },
            index=X.index if isinstance(X, pd.DataFrame) else None,
        )

        return pred_res

    def _probas_to_preds(self, probas: np.ndarray) -> np.ndarray:
        """
        Convert probabilities to class labels by taking argmax.

        Args:
            probas (np.ndarray): Class probabilities, shape (n_samples, n_classes).

        Returns:
            np.ndarray: Predicted class labels, shape (n_samples,).
        """
        class_indices = np.argmax(probas, axis=1)
        return self.classes_[class_indices]

    def predict(self, X: pd.DataFrame, aggregation_strategy: str = "average") -> np.ndarray:
        """
        Predict class labels for the input data X using the ensemble.

        Args:
            X (pd.DataFrame): DataFrame containing features.
            aggregation_strategy (str): Strategy to aggregate predictions from ensemble members. Default is "average".

        Returns:
            np.ndarray: Array of predicted class labels, shape (n_samples,).
        """
        aggregated_probas = self.predict_proba(X, aggregation_strategy=aggregation_strategy)
        predictions = self._probas_to_preds(aggregated_probas)
        return predictions

    def predict_proba(self, X: pd.DataFrame, aggregation_strategy: str = "average") -> np.ndarray:
        """
        Predict class probabilities for the input data X using the ensemble.

        Args:
            X (pd.DataFrame): DataFrame containing features.
            aggregation_strategy (str): Strategy to aggregate predictions from ensemble members. Default is "average".

        Returns:
            np.ndarray: Array of predicted class probabilities, shape (n_samples, n_classes).
        """
        member_probas = self._collect_member_probas(X)
        return self._aggregate_probas(member_probas, strategy=aggregation_strategy)

    @abstractmethod
    def predict_uncertainty(
        self, X: pd.DataFrame, uncertainty_for_opt: bool = False, aggregation_strategy: str = "average"
    ) -> pd.DataFrame | np.ndarray:
        """
        Predict class probabilities and estimate uncertainty for the input data X using the ensemble.

        Args:
            X (pd.DataFrame): DataFrame containing features.
            uncertainty_for_opt (bool): Flag indicating if uncertainty is for optimization purposes. Default is False.
            aggregation_strategy (str): Strategy to aggregate predictions from ensemble members. Default is "average".

        Returns:
            pd.DataFrame | np.ndarray: DataFrame containing predicted class probabilities and uncertainty estimates
            (if uncertainty_for_opt=False) or a one-dimensional numpy array with a single uncertainty estimate (if
            uncertainty_for_opt=True).
        """
        raise NotImplementedError


class EnsembleDerivedUncertaintyClassifier(CVEnsembleClassifierMother):
    """
    Ensemble classifier that derives uncertainties from ensemble predictions using mathematical formulas.

    This subclass computes uncertainty estimates directly from the ensemble's aggregated member predictions
    using methods such as entropy, variance, or disagreement, without requiring pre-computed uncertainties
    from member estimators.

    The uncertainty methods are:

    - ``entropy``: Computes the entropy of the average predicted probabilities. Provides a full decomposition:
      total uncertainty = knowledge uncertainty + data uncertainty.
    - ``variance``: Computes the variance of predicted probabilities across estimators (knowledge uncertainty only).
    - ``disagreement``: Computes disagreement using sum of Kullback-Leibler divergences among members
      (Lakshminarayanan et al., 2017; knowledge uncertainty only).

    See also:
        ``EnsembleAverageUncertaintyClassifier`` aggregates pre-computed uncertainties from member estimators.
        ``CVEnsembleClassifierMother`` is the parent class with full interface details.

    Note:
        For full interface details, including attributes, methods, and usage constraints, refer to the
        parent class ``CVEnsembleClassifierMother``.
    """

    def __init__(self, estimators: list):
        """Create an ensemble that derives uncertainty from the member probabilities.

        Args:
            estimators: Pre-fitted estimators of the same type, at least two. See
                :class:`CVEnsembleClassifierMother` for the requirements on the members; the
                members' ``predict_proba`` output is used to compute the uncertainty.

        Raises:
            ValueError: If the estimators fail the validation of
                :class:`CVEnsembleClassifierMother`.
        """
        super().__init__(estimators=estimators)

    def _calculate_uncertainty(
        self, estimator_probas: np.ndarray, uncertainty_method: EnsembleDerivedUncertaintyMethod
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Calculate uncertainty from ensemble predictions using the specified method.

        Args:
            estimator_probas (np.ndarray): Member probabilities, shape (n_estimators, n_samples, n_classes).
            uncertainty_method (EnsembleDerivedUncertaintyMethod): Method name:
                'entropy', 'variance', 'disagreement'.

        Returns:
            tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
                (knowledge_uncertainty, data_uncertainty, total_uncertainty), each shape (n_samples,).
                data_uncertainty and total_uncertainty may be None depending on method.
        """
        if uncertainty_method == EnsembleDerivedUncertaintyMethod.ENTROPY:
            # This approach approximately captures the mutual information among ensemble members and
            # resulting knowledge uncertainty equals np.mean(kl_matrix, axis=0) with close-to-zero
            # numerical difference

            ensemble_probs = np.mean(estimator_probas, axis=0)  # shape: (n_samples, n_classes)

            # rel_entr computes p * log(p / q), here q=1.0 so it simplifies to p * log(p) (zero-safe)
            total_uncertainty = -np.sum(rel_entr(ensemble_probs, 1.0), axis=-1)  # shape: (n_samples,)

            data_uncertainty = np.mean(
                -np.sum(rel_entr(estimator_probas, 1.0), axis=-1),
                axis=0,
            )  # shape (n_samples,)

            knowledge_uncertainty = np.maximum(total_uncertainty - data_uncertainty, 0)  # clamp to 0
            total_uncertainty = knowledge_uncertainty + data_uncertainty  # rebuild total uncertainty from its parts
        elif uncertainty_method == EnsembleDerivedUncertaintyMethod.VARIANCE:
            # Variance across estimator probas for each sample
            knowledge_uncertainty = np.var(estimator_probas, axis=0).mean(axis=1)  # shape (n_samples,)
            data_uncertainty = None
            total_uncertainty = None
        elif uncertainty_method == EnsembleDerivedUncertaintyMethod.DISAGREEMENT:
            # Compute prediction of ensemble per sample (by averaging member predictions)
            ensemble_probs = np.mean(estimator_probas, axis=0)  # shape: (n_samples, n_classes)

            # Compute KL divergence for each member's prediction against ensemble prediction
            kl_matrix = np.sum(
                rel_entr(estimator_probas, ensemble_probs[None, :, :]), axis=-1
            )  # shape: (n_estimators, n_samples)

            # Sum up KL divergences across members to get disagreement per sample
            disagreement_score = np.sum(kl_matrix, axis=0)  # shape: (n_samples,)

            knowledge_uncertainty = disagreement_score
            data_uncertainty = None
            total_uncertainty = None
        return knowledge_uncertainty, data_uncertainty, total_uncertainty

    def predict_uncertainty(
        self,
        X: pd.DataFrame,
        uncertainty_for_opt: bool = False,
        aggregation_strategy: str = "average",
        uncertainty_method: str = "entropy",
    ) -> pd.DataFrame | np.ndarray:
        """
        Predict class labels, probabilities, and uncertainties for input data X.

        Computes ensemble predictions by averaging member probabilities and derives uncertainty estimates
        from the ensemble predictions using one of three methods:

        - **entropy** (default): Entropy of mean predicted probabilities across estimators with decomposition
          into knowledge and data uncertainty (total = knowledge + data).
        - **variance**: Variance of predicted probabilities across estimators (knowledge uncertainty only).
        - **disagreement**: Sum of Kullback-Leibler divergences among member predictions
          (Lakshminarayanan et al., 2017; knowledge uncertainty only).

        Args:
            X (pd.DataFrame): Input features.
            uncertainty_for_opt (bool): If True, return only the knowledge uncertainty as a one-dimensional numpy
                array. Default is False.
            aggregation_strategy (str): Strategy to aggregate member probabilities. Default is "average".
            uncertainty_method (str | EnsembleDerivedUncertaintyMethod): Uncertainty estimation method
                ('entropy', 'variance', or 'disagreement').

        Returns:
            pd.DataFrame | np.ndarray: DataFrame with 'pred', 'proba_*', and uncertainty columns. If
                uncertainty_for_opt=True, a one-dimensional numpy array of the knowledge uncertainty.

        Raises:
            ValueError: If uncertainty_method is not recognized.
        """
        try:
            uncertainty_method = EnsembleDerivedUncertaintyMethod(uncertainty_method)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Unknown uncertainty estimation method for ensemble model: {uncertainty_method}") from e

        estimator_probas = self._collect_member_probas(X)
        knowledge_uncertainty, data_uncertainty, total_uncertainty = self._calculate_uncertainty(
            estimator_probas, uncertainty_method=uncertainty_method
        )

        ensemble_probas = self._aggregate_probas(estimator_probas, strategy=aggregation_strategy)
        ensemble_pred = self._probas_to_preds(ensemble_probas)

        if uncertainty_for_opt:
            return np.asarray(knowledge_uncertainty, dtype=float)

        pred_res = self._build_result(
            X, ensemble_pred, ensemble_probas, knowledge_uncertainty, data_uncertainty, total_uncertainty
        )

        return pred_res


class EnsembleAverageUncertaintyClassifier(CVEnsembleClassifierMother):
    """
    Ensemble classifier that aggregates pre-computed uncertainties from member estimators.

    This subclass collects uncertainty estimates already computed by each member estimator and aggregates them
    (typically by averaging). It preserves the uncertainty decomposition (knowledge, data, total) provided by
    member models, making it compatible with any estimator that implements `predict_uncertainty`.

    The aggregation strategy is ``average``: it computes the mean of uncertainties across all ensemble members,
    maintaining the uncertainty decomposition structure (knowledge, data, total) if available from members.

    See also:
        ``EnsembleDerivedUncertaintyClassifier`` derives uncertainties from ensemble predictions using
        mathematical formulas. ``CVEnsembleClassifierMother`` is the parent class with full interface details.

    Note:
        For full interface details, including attributes, methods, and usage constraints, refer to the
        parent class ``CVEnsembleClassifierMother``.
    """

    def __init__(self, estimators: list):
        """Create an ensemble that averages the uncertainties returned by its members.

        Args:
            estimators: Pre-fitted estimators of the same type, at least two. See
                :class:`CVEnsembleClassifierMother` for the requirements on the members. Their
                ``predict_uncertainty`` output must hold ``proba_*`` columns and at least one
                valid ``knowledge_uncertainty``, ``data_uncertainty`` or ``total_uncertainty``
                column (finite and nonnegative); every member must provide the same ones.

        Raises:
            ValueError: If the estimators fail the validation of
                :class:`CVEnsembleClassifierMother`.
        """
        super().__init__(estimators=estimators)

    def _collect_member_outputs(self, X: pd.DataFrame, **kwargs) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """
        Collect probabilities and uncertainties from all ensemble members.

        Args:
            X (pd.DataFrame): Input features.
            **kwargs: Additional arguments passed to each member's `predict_uncertainty`.

        Returns:
            tuple[np.ndarray, np.ndarray, list[str]]:
                (probabilities, uncertainties, available_types) where shapes are
                (n_estimators, n_samples, n_classes), (n_estimators, n_samples, n_types), and list of type names.

        Raises:
            ValueError: If members provide inconsistent uncertainty types or no valid uncertainties.
        """
        probas = []
        uncertainties = []
        expected_types = []

        for estimator in self.estimators:
            prediction = estimator.predict_uncertainty(X, **kwargs)
            member_probas = self._extract_member_probas(prediction)

            probas.append(member_probas)

            member_uncertainties = []
            available_types = []
            for type in UncertaintyType:
                uncertainty_type = type.value
                uncertainty_column = prediction.filter(like=f"{uncertainty_type}_uncertainty", axis=1).columns
                if len(uncertainty_column) != 1:
                    continue

                member_uncertainty = prediction[uncertainty_column[0]].to_numpy(dtype=float)

                if (
                    not np.isfinite(member_uncertainty).all()
                    or np.any(member_uncertainty < 0)
                    or np.isnan(member_uncertainty).any()
                ):
                    continue
                member_uncertainties.append(member_uncertainty)
                available_types.append(uncertainty_type)

            if expected_types:
                if available_types != expected_types:
                    raise ValueError("Inconsistent uncertainty types available across estimators")
            else:
                expected_types = available_types

            if len(available_types) > 0:
                uncertainties.append(np.stack(member_uncertainties, axis=-1))
            else:
                raise ValueError("No valid member uncertainties available for any type of {}".format(uncertainty_type))

        probas_array = np.stack(probas, axis=0)
        uncertainties_array = np.stack(uncertainties, axis=0)
        return probas_array, uncertainties_array, available_types

    def _aggregate_uncertainties(
        self, estimator_uncertainties: np.ndarray, available_uncertainties: list[str]
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Average uncertainties across all ensemble members.

        Args:
            estimator_uncertainties (np.ndarray): Uncertainties from members, shape (n_estimators, n_samples, n_types).
            available_uncertainties (list[str]): Names of available uncertainty types.

        Returns:
            tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
                (knowledge_uncertainty, data_uncertainty, total_uncertainty), each shape (n_samples,) or None.

        Raises:
            ValueError: If no uncertainties provided.
        """
        if estimator_uncertainties is not None:
            average_uncertainties = np.mean(estimator_uncertainties, axis=0)  # shape(n_samples, n_available_types)

            uncertainty_by_type = {
                uncertainty_type: average_uncertainties[:, type_index]
                for type_index, uncertainty_type in enumerate(available_uncertainties)
            }

            knowledge_uncertainty = uncertainty_by_type.get("knowledge", None)
            data_uncertainty = uncertainty_by_type.get("data", None)
            total_uncertainty = uncertainty_by_type.get("total", None)
        else:
            raise ValueError("No estimator uncertainties provided.")

        return knowledge_uncertainty, data_uncertainty, total_uncertainty

    def predict_uncertainty(
        self, X: pd.DataFrame, uncertainty_for_opt: bool = False, aggregation_strategy: str = "average", **kwargs
    ) -> pd.DataFrame | np.ndarray:
        """
        Predict class labels, probabilities, and uncertainties for input data X.

        Collects probabilities and uncertainties from all member estimators, then averages them.
        Preserves the uncertainty decomposition (knowledge, data, total) provided by members,
        making this approach compatible with any estimator that implements `predict_uncertainty`.

        Args:
            X (pd.DataFrame): Input data.
            uncertainty_for_opt (bool): If True, return only one uncertainty as a one-dimensional numpy array.
                Default is False.
            aggregation_strategy (str): Strategy to aggregate probabilities. Default is "average".
            **kwargs: Additional arguments passed to each member's `predict_uncertainty` method.

        Returns:
            pd.DataFrame | np.ndarray: DataFrame with 'pred', 'proba_*', and averaged uncertainty columns. If
                uncertainty_for_opt=True, a one-dimensional numpy array of the averaged knowledge uncertainty
                (if available; the averaged total uncertainty as a fallback otherwise).

        Raises:
            ValueError: If neither knowledge nor total uncertainty is available and uncertainty_for_opt is True.
        """
        estimator_probas, estimator_uncertainties, available_uncertainties = self._collect_member_outputs(X, **kwargs)
        ensemble_probas = self._aggregate_probas(estimator_probas, strategy=aggregation_strategy)
        ensemble_pred = self._probas_to_preds(ensemble_probas)
        knowledge_uncertainty, data_uncertainty, total_uncertainty = self._aggregate_uncertainties(
            estimator_uncertainties, available_uncertainties
        )

        if uncertainty_for_opt:
            uncertainty_values = knowledge_uncertainty if knowledge_uncertainty is not None else total_uncertainty

            if uncertainty_values is None:
                raise ValueError("Neither knowledge nor total uncertainty is available for return.")

            return np.asarray(uncertainty_values, dtype=float)

        pred_res = self._build_result(
            X, ensemble_pred, ensemble_probas, knowledge_uncertainty, data_uncertainty, total_uncertainty
        )
        return pred_res
