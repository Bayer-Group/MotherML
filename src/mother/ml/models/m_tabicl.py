"""
Purposes
--------
This module provides Mother-compatible wrappers for TabICL models and exposes
Optuna-ready hyperparameter handling through the MotherML API.

More information on the following repository: https://github.com/soda-inria/tabicl

Hyperparameters Tuned by Optuna
-------------------------------
``n_estimators`` is fixed on the model (default 8): more ensemble members
usually help until cost stops you, so Optuna does not search that knob.
The shared tuning logic in ``_TabICLHyperParams.get_hyperparameter_space`` suggests:

- softmax_temperature (only if present in model init params, typically classifier)
    - Type: float
    - Range: [0.5, 2.0]
    - Meaning: softmax temperature for probability calibration

- average_logits (only if present in model init params, typically classifier)
    - Type: categorical
    - Values: [True, False]
    - Meaning: average logits before softmax vs average probabilities after softmax
    - Forced to ``False`` when the model's fixed ``n_estimators == 1``

- outlier_threshold (only if present in model init params, typically regressor)
    - Type: float
    - Range: [2.0, 8.0]
    - Meaning: clipping threshold used to handle outlier context examples
"""

import logging
from typing import Any, Dict, Iterator, List, Literal, Optional, Self, Tuple, Union

import numpy as np
import pandas as pd
from optuna.trial import FixedTrial, Trial
from six import iteritems
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted

from mother.errors import ExtrasDependencyImportError

try:
    from tabicl import TabICLClassifier, TabICLRegressor
    from tabicl.shap import get_shap_values, plot_shap
except ImportError as import_error:
    raise ExtrasDependencyImportError("tabicl", import_error) from import_error

from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils
from mother.ml.models._epicl import (
    TabICLQuantileMarginals,
    make_copula,
    row_index,
    select_batch,
    uncertainty_frame,
    validate_epicl_size,
    validate_rff,
)

# Constructor keys that belong to Mother, not to tabicl.TabICLRegressor.
_TABICL_EPICL_KEYS = ("epicl_uncertainty", "epicl_size", "latent", "rff", "n_draws", "n_quantiles")

module_logger = logging.getLogger(__name__)

# Default quantile for regression uncertainty estimation (interquartile range)
DEFAULT_QUANTILES: list[float] = [0.25, 0.5, 0.75]


class _TabICLHyperParams(AbstractMotherPipeline):
    """Shared Mother-style parameter management mixin for TabICL estimators.

    Provides a unified implementation of ``get_params``, ``set_params``,
    ``get_hyperparameter_space`` and input validation that is inherited by
    both :class:`TabICLClassifierMother` and :class:`TabICLRegressorMother`.

    This class is not intended to be instantiated directly. It must be combined
    with a concrete ``TabICLClassifier`` or ``TabICLRegressor`` via multiple
    inheritance, and ``_store_initial_params`` must be called at the end of the
    child ``__init__`` once the parent TabICL constructor has run.

    Attributes:
        _init_params (dict): Snapshot of all constructor parameters taken after
            the parent TabICL ``__init__`` has executed. Used as the single source
            of truth by ``get_params``, ``set_params``, and the conditional logic
            in ``get_hyperparameter_space``.
        _is_fitted (bool): Guard flag set to ``True`` in ``fit``. Prevents
            parameter modification after the model has been trained.
    """

    def __init__(self) -> None:
        """Create an empty parameter store.

        Sets ``_init_params`` to an empty dict and ``_is_fitted`` to ``False``. The
        child classes call this method explicitly before the parent TabICL
        constructor runs, and fill the store afterwards with ``_store_initial_params``.
        """
        self._init_params: dict = {}
        self._is_fitted: bool = False

    def _store_initial_params(self) -> None:
        """Snapshot the current instance attributes into ``_init_params``.

        Must be called at the **end** of the child class ``__init__``, after
        ``super().__init__(**kwargs)`` has run, so that all hyperparameters
        assigned by the parent TabICL constructor (via ``self.xxx = ...``)
        are captured.
        """
        non_optimised_params = {"_init_params", "_is_fitted"}
        self._init_params = {key: value for key, value in self.__dict__.items() if key not in non_optimised_params}

    def get_hyperparameter_space(self, X: Any, y: Any, trial: Union[Trial, FixedTrial], prefix: str = "") -> dict:
        """Suggest hyperparameters for an Optuna trial.

        ``n_estimators`` is left at the model value (default 8) and is not
        searched: more ensemble members usually help until inference cost
        stops you, so burning trials on that range is wasteful.

        The set of suggested parameters depends on which keys are present in
        ``_init_params`` (populated from the concrete child class defaults):

        - ``softmax_temperature`` is suggested only for classifiers.
        - ``average_logits`` is suggested only for classifiers, and is forced
          to ``False`` when the model's ``n_estimators == 1`` (averaging is
          meaningless with a single estimator).
        - ``outlier_threshold`` is suggested only for regressors.

        All parameter names passed to Optuna are prefixed with ``prefix`` to
        avoid name collisions when multiple models share the same trial.
        The returned dict keys are also prefixed for use with
        ``set_params``.

        Args:
            X: Training features (not used directly, required by the interface).
            y: Training targets (not used directly, required by the interface).
            trial: Current Optuna trial object used to sample hyperparameter values.
            prefix: String prepended to every parameter name, both in Optuna and in
                the returned dict (e.g. ``"clf__"`` for pipeline compatibility).

        Returns:
            Mapping of prefixed parameter names to sampled values.
        """
        suggested_params: dict[str, object] = {}

        # Conditionally suggest parameters based on the model type, inferred from the presence of keys in _init_params
        is_classifier = isinstance(self, TabICLClassifier)
        is_regressor = isinstance(self, TabICLRegressor)

        if is_classifier and "softmax_temperature" in self._init_params:
            suggested_params["softmax_temperature"] = trial.suggest_float(
                prefix + "softmax_temperature", 0.5, 2.0, log=False
            )

        if is_classifier and "average_logits" in self._init_params:
            if getattr(self, "n_estimators", 8) == 1:
                suggested_params["average_logits"] = False
            else:
                suggested_params["average_logits"] = trial.suggest_categorical(prefix + "average_logits", (True, False))

        if is_regressor and "outlier_threshold" in self._init_params:
            suggested_params["outlier_threshold"] = trial.suggest_float(
                prefix + "outlier_threshold", 2.0, 8.0, log=False
            )

        if isinstance(trial, Trial):
            module_logger.info(
                "Suggested TabICL parameters in trial %s: %s",
                trial.number,
                suggested_params,
            )
        else:
            module_logger.info("Fixed Trial TabICL parameters: %s", suggested_params)

        return utils.add_prefix_to_dict_keys(suggested_params, prefix=prefix)

    def get_params(self, deep: bool = True) -> dict:
        """Return the hyperparameters stored in ``_init_params``.

        Overrides the default sklearn MRO resolution so that the Mother
        parameter store is always used instead of ``TabICLClassifier``'s
        own ``get_params``. The wrappers take ``**kwargs``, which scikit-learn's
        signature inspection would not find, while the store holds every
        constructor value. That is what ``sklearn.base.clone`` and the Mother tuner
        need to build an unfitted copy.

        Args:
            deep: Ignored; kept for sklearn API compatibility.

        Returns:
            A new dict with the current hyperparameter names and values. Changing
            it does not change the model.
        """
        return dict(self._init_params)

    def set_params(self, **params: Any) -> Self:
        """Update hyperparameter values before the model is fitted.

        Updates both ``_init_params`` (the Mother store) and the
        corresponding instance attributes so that TabICL uses the new
        values on the next ``fit`` call.

        Modification is blocked after fitting (``_is_fitted=True``) and
        an error is logged instead of raising, to keep pipeline behaviour
        predictable.

        Args:
            **params: Keyword arguments mapping parameter names to new values.
                Unknown keys (not in ``_init_params`` and not an instance
                attribute) are silently ignored.

        Returns:
            The estimator itself. After ``fit`` it is returned unchanged.
        """
        if self._is_fitted:
            module_logger.error("The model is already fitted. You cannot change the parameters in the fitted model.")
            return self

        for key, value in params.items():
            if key in self._init_params:
                self._init_params[key] = value

            if hasattr(self, key):
                setattr(self, key, value)

        return self

    @staticmethod
    def _check_input_type(X: Any, y: Optional[Union[np.ndarray, pd.Series]]) -> None:
        """Validate types and shapes of ``X`` and ``y`` before fitting.

        Raises a :exc:`TypeError` or :exc:`ValueError` early so that
        errors are surfaced before TabICL runs its own internal checks.
        NaN values are allowed because TabICL handles missing data natively.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``.
            y: Target vector of shape ``(n_samples,)``.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like (has no ``shape``).
            ValueError: If ``X`` or ``y`` is empty, or if scikit-learn's
                ``check_X_y`` rejects them (for example ``X`` is not 2D, the lengths
                differ or a value is infinite).
        """
        if not hasattr(X, "shape") or (X.shape is None):
            raise TypeError(f"X must be array-like, not {type(X)}.")
        if y is None or (not hasattr(y, "shape")) or (y.shape is None):
            raise TypeError(f"y must be np.ndarray or pd.Series, not {type(y)}")
        if (X.shape[0] == 0) or (y.shape[0] == 0):
            raise ValueError("X and y must not be empty.")

        # Allow nan values since TabICL can handle them
        # Ensure_2d is True to enforce 2D X (n_samples, n_features), y remains 1D
        check_X_y(X, y, ensure_2d=True, ensure_all_finite="allow-nan")  # type: ignore


# ======================================================================= TabICL Explainer class
class _TabICLExplainerMother(BaseEstimator):
    """Mixin adding SHAP-based explainability to TabICL Mother estimators.

    Wraps the ``tabicl.shap`` workflow (``get_shap_values`` / ``plot_shap``)
    so it can be mixed into a fitted TabICL estimator via multiple
    inheritance: ``explain`` treats ``self`` as the fitted estimator to
    explain, computes SHAP values once, and caches them on ``shap_values_``
    so ``plot_shap`` can render several plot kinds without recomputing them.

    Not meant to be instantiated on its own — combined with
    ``TabICLClassifierMother`` and ``TabICLRegressorMother``, which already
    inherit from it, so ``explain``/``plot_shap`` are called directly on a fitted
    instance of either class.

    .. warning::
        This only works on a **bare** ``TabICLClassifierMother``/
        ``TabICLRegressorMother``, not on a surrounding
        `~mother.ml.core.PipelineWithHyperparameterRooting`. ``tabicl.shap``
        masks/perturbs samples as plain NumPy arrays (column names are
        dropped) before calling ``predict``/``predict_proba``, so any
        preceding pipeline step that selects columns **by name** (e.g. a
        `~sklearn.compose.ColumnTransformer`-based feature selector) breaks.
        When the fitted model is inside a pipeline, call ``explain`` on the
        final step directly with data already transformed by the preceding
        steps, e.g. ``model.named_steps["ml_model"].explain(model[:-1].transform(X))``.

        Can be worked around by overriding predict method of PipelineWithHyperparameterRooting
        and rebuilding the X dataframe with the column's names on it before calling
        the original predict method.

    Attributes:
        shap_values_ (shap.Explanation or None): SHAP values computed by the last
            call to ``explain``. It does not exist until ``explain`` has been called.

    Example:
        >>> from mother.ml.models.m_tabicl import TabICLClassifierMother
        >>> clf = TabICLClassifierMother().fit(X_train, y_train)  # doctest: +SKIP
        >>> shap_values = clf.explain(X_test, max_evals=2 * X_test.shape[1] + 1)  # doctest: +SKIP
        >>> clf.plot_shap(kind="beeswarm")  # doctest: +SKIP
    """

    def explain(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        max_evals: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Compute SHAP values for ``X`` and cache them on ``shap_values_``.

        Args:
            X: Samples to explain, of shape ``(n_samples, n_features)``, in the same
                (raw, untransformed) shape used to ``fit`` this estimator. For a
                ``DataFrame`` the column names become the feature names of the SHAP
                values.
            max_evals: Number of model evaluations per sample allowed to estimate the
                SHAP values. ``tabicl.shap`` recommends ``2 * n_features + 1``.
                Forwarded to ``shap.Explainer`` via
                :func:`tabicl.shap.get_shap_values`. It only applies to the
                sampling-based (permutation) algorithm that SHAP selects for more
                than 10 features. With 10 or fewer features SHAP computes exact
                values, which takes ``2 ** n_features`` evaluations, so
                ``max_evals`` is ignored and a warning is logged.
            **kwargs: Additional keyword arguments forwarded to
                :func:`tabicl.shap.get_shap_values`.

        Returns:
            The computed SHAP values, also stored in ``shap_values_``.

        Raises:
            NotFittedError: If the estimator has not been fitted.
        """
        check_is_fitted(self)

        attribute_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None
        X_values = X.values if isinstance(X, pd.DataFrame) else X

        def compute(**explainer_kwargs: Any) -> Any:
            """Run ``tabicl.shap.get_shap_values`` on the samples to explain.

            Args:
                **explainer_kwargs: Keyword arguments forwarded to
                    :func:`tabicl.shap.get_shap_values`, for example ``max_evals``.

            Returns:
                The SHAP values computed for the fitted estimator.
            """
            return get_shap_values(estimator=self, X_test=X_values, attribute_names=attribute_names, **explainer_kwargs)

        if max_evals is None:
            self.shap_values_ = compute(**kwargs)
        else:
            try:
                self.shap_values_ = compute(max_evals=max_evals, **kwargs)
            except TypeError as error:
                # shap.Explainer picks the exact algorithm for 10 or fewer features. Its constructor has no
                # max_evals, because it evaluates all 2 ** n_features coalitions anyway.
                if "max_evals" not in str(error):
                    raise
                module_logger.warning(
                    "max_evals=%s is ignored: SHAP computes exact values for this explainer.", max_evals
                )
                self.shap_values_ = compute(**kwargs)
        return self.shap_values_

    def plot_shap(self, kind: Union[str, Tuple[str, ...]] = "bar", shap_values: Optional[Any] = None) -> None:
        """Plot previously computed (or supplied) SHAP values.

        Args:
            kind: Any combination of ``"bar"``, ``"beeswarm"``, and ``"scatter"``.
            shap_values: Values to plot. Defaults to ``shap_values_`` (from the last
                ``explain`` call) when ``None``.

        Raises:
            NotFittedError: If neither ``shap_values`` nor a cached ``shap_values_`` is
                available (i.e. ``explain`` has not been called yet).
        """
        values = shap_values if shap_values is not None else getattr(self, "shap_values_", None)

        if values is None:
            raise NotFittedError("No SHAP values available. Call explain(X) first or pass shap_values explicitly.")

        plot_shap(values, kind=kind)


# =========================================================== Classifier model


class TabICLClassifierMother(TabICLClassifier, _TabICLHyperParams, _TabICLExplainerMother):
    """Mother-compatible wrapper around :class:`tabicl.TabICLClassifier`.

    Combines TabICL's in-context-learning classifier with the MotherML
    hyperparameter management API (Optuna-ready, sklearn-compatible). TabICL
    does not train a model on your data: ``fit`` stores the labelled rows as the
    context and every prediction reads them in a forward pass of a pretrained
    network. The wrapper keeps all hyperparameters in a parameter store (see
    ``get_params``), refuses to change them after ``fit`` and provides the
    search space used by the Mother tuner (``softmax_temperature`` and
    ``average_logits``). SHAP explanations are available through ``explain`` and
    ``plot_shap``.

    Args:
        n_estimators: Number of ensemble estimators. Higher values improve
            stability at the cost of inference time. Default 8.
        softmax_temperature: Temperature applied to logits before the softmax.
            Values below 1.0 sharpen the distribution; values above 1.0 soften
            it. Default 0.9.
        average_logits: If ``True``, logits are averaged across estimators before
            the final softmax; otherwise the probabilities are averaged. Default
            ``True``. The tuning search space sets it to ``False`` when
            ``n_estimators == 1``.
        allow_auto_download: Whether to automatically download the model
            checkpoint if not found locally. Default ``True``.
        checkpoint_version: Identifier of the pre-trained checkpoint to load.
            Default ``"tabicl-classifier-v2-20260212.ckpt"``.
        kv_cache: Whether to use key-value caching during inference for faster
            repeated predictions on the same context. Default ``False``.
        **kwargs: Any additional keyword arguments are forwarded to
            :class:`tabicl.TabICLClassifier`. Values given here take precedence
            over the Mother defaults above.

    Attributes:
        shap_values_ (shap.Explanation or None): Set by ``explain``.
        classes_ (numpy.ndarray): Class labels known to the classifier. Set by
            ``fit`` (by ``tabicl``), like the other attributes ending in an
            underscore, for example ``model_`` and ``n_samples_in_``.

    Example:
        Basic binary classification:

        >>> import numpy as np
        >>> from mother.ml.models.m_tabicl import TabICLClassifierMother
        >>> X_train = np.random.rand(50, 8)
        >>> y_train = (X_train[:, 0] > 0.5).astype(int)
        >>> X_test = np.random.rand(10, 8)
        >>> clf = TabICLClassifierMother()
        >>> clf.fit(X_train, y_train)
        TabICLClassifierMother(...)
        >>> y_pred = clf.predict(X_test)
        >>> y_proba = clf.predict_proba(X_test)  # shape (10, 2)

        Using inside a Mother pipeline with Optuna optimisation:

        >>> from mother.ml.models.m_tabicl import TabICLClassifierMother
        >>> clf = TabICLClassifierMother(n_estimators=8, softmax_temperature=0.9)
        >>> # clf.get_hyperparameter_space(X, y, trial) returns an Optuna-ready dict
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the classifier with Mother defaults merged with user kwargs.

        Initialisation order:

        1. ``_TabICLHyperParams.__init__`` sets ``_init_params={}`` and
           ``_is_fitted=False``.
        2. ``default_parameters`` values are injected into ``kwargs`` only
           for keys not already supplied by the caller.
        3. ``super().__init__(**kwargs)`` runs ``TabICLClassifier.__init__``,
           which assigns every parameter as an instance attribute
           (``self.n_estimators = n_estimators``, etc.).
        4. ``_store_initial_params`` snapshots ``self.__dict__`` into
           ``_init_params`` for use by ``get_params`` and
           ``get_hyperparameter_space``.

        Args:
            **kwargs: Parameters of :class:`tabicl.TabICLClassifier`. See the class
                docstring for the ones Mother gives a default.
        """
        _TabICLHyperParams.__init__(self)

        # Set default parameters if not provided in kwargs, keeping user choices
        for key, value in self.default_parameters().items():
            kwargs.setdefault(key, value)

        super().__init__(**kwargs)
        self._store_initial_params()

    def get_params(self, deep: bool = True) -> dict:
        """Return the classifier's hyperparameters from the Mother store.

        Explicitly overrides ``TabICLClassifier.get_params`` (first in MRO)
        to guarantee the Mother ``_init_params`` dict is always returned. The
        constructor takes ``**kwargs``, so scikit-learn would not find the
        parameters in its signature, while the store holds all of them. This is what
        lets ``sklearn.base.clone`` and the Mother tuner rebuild an unfitted copy.

        Args:
            deep: Ignored; kept for sklearn API compatibility.

        Returns:
            A new dict with the current hyperparameter names and values. Changing
            it does not change the model.
        """
        return dict(self._init_params)

    def set_params(self, **params: Any) -> Self:
        """Update classifier hyperparameters before fitting.

        Mirrors the pattern of ``get_params``: explicitly overrides
        ``TabICLClassifier.set_params`` so that both the Mother store
        (``_init_params``) and the underlying ``TabICLClassifier`` instance
        attributes are updated in sync.

        After ``fit`` the parameters cannot be changed: an error is logged and the
        estimator is returned without any change.

        Args:
            **params: Keyword arguments mapping parameter names to new values.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a known hyperparameter. Parameters listed
                before the unknown one in the call have already been stored.
        """
        if self._is_fitted:
            module_logger.error("The model is already fitted. You cannot change the parameters in the fitted model.")
            return self

        for key, value in iteritems(params):
            if key in self._init_params.keys():
                self._init_params[key] = value

            else:
                raise ValueError(f"Unknown parameter '{key}'")

        # super class: TabICLClassifier to update the parameters
        super().set_params(**params)
        return self

    def default_parameters(self, prefix: str = "") -> dict:
        """Return the default hyperparameter values for this classifier.

        Used during ``__init__`` to fill in any parameters not explicitly
        provided by the caller, and by the MotherML tuning infrastructure
        to know which parameters exist for this model. Default parameters
        selected based on TabICL github's repository.

        Args:
            prefix: Optional prefix prepended to every key (e.g. ``"clf__"`` for
                pipeline use).

        Returns:
            Default hyperparameter names (optionally prefixed) and values:
            ``n_estimators``, ``softmax_temperature``, ``average_logits``,
            ``allow_auto_download``, ``checkpoint_version`` and ``kv_cache``.
        """
        return utils.add_prefix_to_dict_keys(
            {
                "n_estimators": 8,
                "softmax_temperature": 0.9,
                "average_logits": True,
                "allow_auto_download": True,
                "checkpoint_version": "tabicl-classifier-v2-20260212.ckpt",
                "kv_cache": False,
            },
            prefix=prefix,
        )

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> "TabICLClassifierMother":
        """Fit the TabICL classifier on labelled data.

        Validates inputs, then delegates to
        ``tabicl.TabICLClassifier.fit``. Sets ``_is_fitted=True`` to
        block further parameter modification via ``set_params``.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``. A list is
                converted to an array with a warning, and a 1-D list becomes a single
                column.
            y: Class labels (integer or string) of shape ``(n_samples,)``. A list is
                converted to an array with a warning.

        Returns:
            The fitted classifier instance.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like.
            ValueError: If ``X`` or ``y`` is empty or otherwise invalid (see
                ``_check_input_type``).
        """
        if isinstance(X, list):
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            module_logger.warning(
                "X is given as list type. It is converted into np.array with shape %s.",
                X.shape,
            )
        if isinstance(y, list):
            y = np.array(y)
            module_logger.warning(
                "y is given as list type. It is converted into np.array with shape %s.",
                y.shape,
            )

        self._check_input_type(X, y)

        # Fit the TabICLClassifier on the data
        super().fit(np.array(X), np.array(y))
        self._is_fitted = True
        return self


# =========================================================== Regressor Model
class TabICLRegressorMother(TabICLRegressor, _TabICLHyperParams, _TabICLExplainerMother):
    """Mother-compatible wrapper around :class:`tabicl.TabICLRegressor`.

    Combines TabICL's in-context-learning regressor with MotherML's
    hyperparameter and pipeline API. TabICL does not train a model on your data:
    ``fit`` stores the labelled rows as the context and every prediction reads
    them in a forward pass of a pretrained network. ``predict_uncertainty``
    reports the spread of TabICL's predicted quantiles, or, with
    ``epicl_uncertainty=True``, EpICL's split into knowledge and data
    uncertainty and batch selection with ``acquisition_batch``. The wrapper keeps
    all hyperparameters in a parameter store (see ``get_params``) and refuses
    to change them after ``fit``. The Mother tuner searches ``outlier_threshold``.

    Args:
        n_estimators: Number of ensemble estimators. Higher values typically
            improve prediction stability at the cost of runtime. Default 8. With
            ``epicl_uncertainty=True`` it is also the number of EpICL views, so
            it must be an integer.
        outlier_threshold: Clipping threshold used by TabICL to reduce
            sensitivity to extreme context examples. Default 4.0.
        allow_auto_download: Whether to automatically download model
            checkpoints if needed. Default ``True``.
        kv_cache: Whether to enable key-value cache acceleration for repeated
            inference. Default ``False``.
        epicl_uncertainty: Chooses how uncertainty is computed, in the way
            CatBoost's ``data_uncertainty`` switches to ``RMSEWithUncertainty``.
            Default ``False``.

            - ``False``: plain TabICL. ``total_uncertainty`` is the interquartile
              range of TabICL's predicted quantiles. The knowledge / data split is
              empty, because the quantiles of one predictive distribution do not
              separate the two.
            - ``True``: also fits EpICL (arXiv:2612.04473), a copula on top of
              TabICL's marginal quantiles, which are kept. The copula models the
              dependence between the predictions at different rows. That gives
              EpICL's predictive mean (``mean_predictions``), splits the total into
              ``knowledge_uncertainty`` (the model does not know, shrinks with
              more training data) and ``data_uncertainty`` (noise in the target,
              stays), and enables ``predict_mean_quantiles`` and
              ``acquisition_batch`` (batch active learning). It is the whole
              EpICL output, not only the epistemic part. It costs an extra fit of
              the copula head. ``pred`` stays TabICL's own mean. ``epicl`` is part
              of the ``tabicl`` extra.
        epicl_size: EpICL checkpoint, ``"small"`` (default) or ``"large"``. Used
            when ``epicl_uncertainty=True``.
        latent: Use EpICL's latent model, a mixture over a latent variable for
            multimodal or table-level uncertainty. Default ``False``. Used when
            ``epicl_uncertainty=True``.
        rff: Number of random Fourier features for EpICL's conditioning on the
            labelled rows. ``None`` (default) conditions exactly, which is
            comfortable up to about 10,000 rows; above that, use a number such as
            4096. Used when ``epicl_uncertainty=True``.
        n_draws: Number of latent draws, used only when ``latent=True``. Default
            32.
        n_quantiles: Number of quantile levels EpICL reads from TabICL. Default
            999, at least 9. Used when ``epicl_uncertainty=True``.
        **kwargs: Any additional keyword arguments accepted by
            :class:`tabicl.TabICLRegressor`. Values given here take precedence over
            the Mother defaults above.

    Attributes:
        epicl_model_ (epicl.EpiCopulaRegressor): The fitted EpICL copula. Set by
            ``fit`` only when ``epicl_uncertainty=True``.
        shap_values_ (shap.Explanation or None): Set by ``explain``.
        model_ (tabicl.TabICL): The loaded TabICL network. Set by ``fit`` (by
            ``tabicl``), like the other attributes ending in an underscore, for
            example ``n_samples_in_``.

    Example:
        Basic regression:

        >>> import numpy as np
        >>> from mother.ml.models.m_tabicl import TabICLRegressorMother
        >>> X_train = np.random.rand(60, 6)
        >>> y_train = X_train[:, 0] * 2.5 - X_train[:, 1] + np.random.normal(0, 0.05, 60)
        >>> X_test = np.random.rand(8, 6)
        >>> reg = TabICLRegressorMother()
        >>> reg.fit(X_train, y_train)
        TabICLRegressorMother(...)
        >>> y_pred = reg.predict(X_test)

        Regression with uncertainty estimates:

        >>> uncertainty_df = reg.predict_uncertainty(X_test)
        >>> list(uncertainty_df.columns)
        ['pred', 'mean_predictions', 'knowledge_uncertainty', 'data_uncertainty', 'total_uncertainty']
    """

    def __init__(
        self,
        *,
        epicl_uncertainty: bool = False,
        epicl_size: Literal["small", "large"] = "small",
        latent: bool = False,
        rff: Optional[int] = None,
        n_draws: int = 32,
        n_quantiles: int = 999,
        **kwargs: Any,
    ) -> None:
        """Initialise the regressor with Mother defaults merged with user kwargs.

        The EpICL switches (``epicl_uncertainty``, ``epicl_size``, ``latent``,
        ``rff``, ``n_draws`` and ``n_quantiles``) are stored on the wrapper and are
        not passed to ``tabicl.TabICLRegressor``, which does not know them. The
        defaults of ``default_parameters`` are added for keys the caller did not
        give, and ``_store_initial_params`` then snapshots all parameters, EpICL
        switches included, into ``_init_params``.

        Args:
            epicl_uncertainty: Also fit EpICL and report its uncertainty split.
            epicl_size: EpICL checkpoint, ``"small"`` or ``"large"``.
            latent: Use EpICL's latent model.
            rff: Number of random Fourier features, or ``None`` for exact
                conditioning.
            n_draws: Number of latent draws.
            n_quantiles: Number of quantile levels EpICL reads from TabICL.
            **kwargs: Parameters of :class:`tabicl.TabICLRegressor`. See the class
                docstring for the meaning of each argument.
        """
        # Mother-only switches. They must not reach TabICLRegressor.__init__.
        self.epicl_uncertainty = epicl_uncertainty
        self.epicl_size = epicl_size
        self.latent = latent
        self.rff = rff
        self.n_draws = n_draws
        self.n_quantiles = n_quantiles

        # Initialize empty hyperparameter dictionary
        _TabICLHyperParams.__init__(self)

        # Update the kwargs with hyperparameters with the defaults parameters
        for key, value in self.default_parameters().items():
            kwargs.setdefault(key, value)
        for key in _TABICL_EPICL_KEYS:
            kwargs.pop(key, None)

        # Set up the TabICLRegressor original class with the hyperparameters
        super().__init__(**kwargs)

        # Copy the hyperparameters in the child class (for optuna optimization)
        self._store_initial_params()

    def get_params(self, deep: bool = True) -> dict:
        """Return the regressor's hyperparameters from the Mother store.

        The store contains the constructor values of TabICL and the EpICL switches.
        The constructor takes ``**kwargs``, so scikit-learn would not find the
        parameters in its signature. Returning the store lets ``sklearn.base.clone``
        and the Mother tuner rebuild an unfitted copy.

        Args:
            deep: Ignored; kept for sklearn API compatibility.

        Returns:
            A new dict with the current hyperparameter names and values. Changing
            it does not change the model.
        """
        return _TabICLHyperParams.get_params(self, deep=deep)

    def set_params(self, **params: Any) -> Self:
        """Update regressor hyperparameters before fitting.

        The Mother store and the instance attributes are updated together. The EpICL
        switches stay on the wrapper, because ``tabicl.TabICLRegressor`` rejects
        them; every other parameter is also passed to ``TabICLRegressor.set_params``.

        After ``fit`` the parameters cannot be changed: an error is logged and the
        estimator is returned without any change.

        Args:
            **params: Keyword arguments mapping parameter names to new values.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a known hyperparameter. Parameters listed
                before the unknown one in the call have already been stored.
        """
        if self._is_fitted:
            module_logger.error("The model is already fitted. You cannot change the parameters in the fitted model.")
            return self

        # Update the mother wrapper class. EpICL keys stay here: TabICL rejects them.
        forward: dict = {}
        for key, value in iteritems(params):
            if key in self._init_params.keys():
                self._init_params[key] = value
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter '{key}'")
            if key not in _TABICL_EPICL_KEYS:
                forward[key] = value

        if forward:
            super().set_params(**forward)

        return self

    def default_parameters(self, prefix: str = "") -> dict:
        """Return default hyperparameter values for the regressor.

        Args:
            prefix: Optional prefix prepended to each key (for pipeline usage).

        Returns:
            Default hyperparameter names (optionally prefixed) and values:
            ``n_estimators``, ``outlier_threshold``, ``allow_auto_download`` and
            ``kv_cache``.
        """
        return utils.add_prefix_to_dict_keys(
            {
                "n_estimators": 8,
                "outlier_threshold": 4.0,
                "allow_auto_download": True,
                "kv_cache": False,
            },
            prefix=prefix,
        )

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> "TabICLRegressorMother":
        """Fit the TabICL regressor on labeled data.

        Validates the inputs and fits ``tabicl.TabICLRegressor``. With
        ``epicl_uncertainty=True`` it then fits the EpICL copula on the same data.
        Sets ``_is_fitted=True`` to block further parameter modification via
        ``set_params``.

        Args:
            X: Feature matrix of shape ``(n_samples, n_features)``. A list is
                converted to an array with a warning, and a 1-D list becomes a single
                column.
            y: Continuous target values of shape ``(n_samples,)``. A list is
                converted to an array with a warning.

        Returns:
            The fitted regressor instance.

        Raises:
            TypeError: If ``X`` or ``y`` is not array-like.
            ValueError: If ``X`` or ``y`` is empty or otherwise invalid (see
                ``_check_input_type``), or if the EpICL settings are invalid
                (``epicl_size`` not ``"small"`` or ``"large"``, ``rff`` smaller than 1,
                ``n_quantiles`` smaller than 9).
        """
        if isinstance(X, list):
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            module_logger.warning(
                "X is given as list type. It is converted into np.array with shape %s.",
                X.shape,
            )
        if isinstance(y, list):
            y = np.array(y)
            module_logger.warning(
                "y is given as list type. It is converted into np.array with shape %s.",
                y.shape,
            )

        self._check_input_type(X, y)

        # fit the original tabicl regressor class on the data as array type
        # to be consistent with the sklearn input type
        super().fit(np.array(X), np.array(y))
        self._is_fitted = True
        if self.epicl_uncertainty:
            self._fit_epicl(X, y)
        return self

    def _fit_epicl(self, X: Any, y: Any) -> None:
        """Fit the EpICL copula on top of the already fitted TabICL regressor.

        Builds an ``epicl.EpiCopulaRegressor`` whose marginals are the quantiles of
        this regressor (:class:`~mother.ml.models._epicl.TabICLQuantileMarginals`).
        The marginals are not fitted again. The copula is fitted on ``X`` and ``y``
        with a fixed ``random_state`` of 0 and stored on ``epicl_model_``.

        Args:
            X: Training features, as given to ``fit``.
            y: Training targets, as given to ``fit``.

        Raises:
            ValueError: If ``epicl_size`` is not ``"small"`` or ``"large"``, if
                ``rff`` is smaller than 1, or if ``n_quantiles`` is smaller than 9.
            ExtrasDependencyImportError: If ``epicl`` is not installed.
        """
        validate_epicl_size(self.epicl_size)
        validate_rff(self.rff)
        if int(self.n_quantiles) < 9:
            raise ValueError(f"n_quantiles must be at least 9, got {self.n_quantiles}.")
        # fit_marginals stays False: TabICL is already fitted, and passing self
        # would call this method again.
        model = make_copula(
            TabICLQuantileMarginals(self),
            {
                "fit_marginals": False,
                "n_quantiles": int(self.n_quantiles),
                "size": self.epicl_size,
                "latent": bool(self.latent),
                "n_estimators": int(self.n_estimators),
                "n_draws": int(self.n_draws),
                "rff": None if self.rff is None else int(self.rff),
                "random_state": 0,
            },
            extra="tabicl",
        )
        model.fit(X, y)
        self.epicl_model_ = model

    def predict_mean_quantiles(self, X: Any, alphas: Optional[List[float]] = None) -> np.ndarray:
        """Quantiles of the posterior of ``E[y | x]``. Requires ``epicl_uncertainty=True``.

        This describes what the model believes about the mean function at each row,
        without the noise of a single label, so it is narrower than the quantiles of
        ``y`` that ``predict_uncertainty`` returns.

        Args:
            X: Rows to predict.
            alphas: Quantile levels between 0 and 1. Defaults to
                ``[0.05, 0.5, 0.95]``.

        Returns:
            Array of shape ``(n_rows, len(alphas))``.

        Raises:
            ValueError: If ``epicl_uncertainty`` is ``False``.
            NotFittedError: If the model has not been fitted.
        """
        if not self.epicl_uncertainty:
            raise ValueError("predict_mean_quantiles requires epicl_uncertainty=True.")
        check_is_fitted(self, attributes=["epicl_model_"])
        levels = alphas if alphas is not None else [0.05, 0.5, 0.95]
        return np.asarray(self.epicl_model_.predict_mean_quantiles(X, alphas=levels), dtype=float)

    def acquisition_batch(self, X_pool: Any, batch_size: int, X_score: Any = None) -> np.ndarray:
        """Positions into ``X_pool`` chosen by integrated variance reduction.

        Requires ``epicl_uncertainty=True``. ``X_score`` is where the variance should
        fall. When it is omitted, the pool is scored against itself. Rows are
        chosen greedily, each one reducing the variance at the score rows the most
        given the rows already chosen, so the batch is not made of near neighbours.

        Args:
            X_pool: Candidate rows to label.
            batch_size: Number of rows to choose. At least 1 and at most the
                number of pool rows.
            X_score: Rows at which the variance should be reduced. ``None`` scores the
                pool against itself.

        Returns:
            Integer array of ``batch_size`` positions into ``X_pool`` (not index
            labels), in the order they were chosen. Use ``.iloc`` on a ``DataFrame``.

        Raises:
            ValueError: If ``epicl_uncertainty`` is ``False``, if ``batch_size`` is
                invalid, or if the joint covariance over the rows would not fit in
                memory (limit 2 GiB: ``n_estimators * n_draws * rows**2 * 8`` bytes).
            NotFittedError: If the model has not been fitted.
        """
        if not self.epicl_uncertainty:
            raise ValueError("acquisition_batch requires epicl_uncertainty=True.")
        check_is_fitted(self, attributes=["epicl_model_"])
        return select_batch(
            self.epicl_model_,
            X_pool,
            batch_size,
            X_score,
            size=self.epicl_size,
            n_estimators=int(self.n_estimators),
            latent=bool(self.latent),
            n_draws=int(self.n_draws),
        )

    def predict_uncertainty(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        return_quantiles: bool = False,
        quantiles: Optional[List[float]] = None,
        uncertainty_for_opt: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, np.ndarray, tuple[pd.DataFrame, np.ndarray]]:
        """Predict the target values and estimate uncertainty.

        Two choices, as on CatBoost (quantile regression or ``RMSEWithUncertainty``):

        - ``epicl_uncertainty=False`` (the default): uncertainty is the interquartile
          range of TabICL's quantiles. ``knowledge_uncertainty`` and
          ``data_uncertainty`` stay empty.
        - ``epicl_uncertainty=True``: the same quantiles, with EpICL's mean of the
          predictive distribution in ``mean_predictions`` and its split in
          ``knowledge_uncertainty`` (sigma_e), ``data_uncertainty`` (sigma_a)
          and ``total_uncertainty`` (sigma_t).

        ``return_quantiles=True`` returns ``(frame, quantile_matrix)`` in
        either mode. The matrix is TabICL's quantiles at the requested
        levels. ``uncertainty_for_opt=True`` returns one column and does not
        also return that matrix: the interquartile range by default, sigma_e
        when ``epicl_uncertainty=True``.

        Args:
            X: Input to predict and estimate the uncertainty for.
            return_quantiles: If ``True``, also return the quantile matrix. Ignored
                if ``uncertainty_for_opt=True``. Default ``False``.
            quantiles: Quantile levels to calculate. The levels 0.25, 0.5 and 0.75 are
                always added, because the interquartile range needs them. The given
                list is not modified.
            uncertainty_for_opt: If ``True``, return only one value per row as a
                one-dimensional array: ``total_uncertainty`` (interquartile range) by
                default, ``knowledge_uncertainty`` when ``epicl_uncertainty=True``.
                Default ``False``.
            **kwargs: Additional keyword arguments forwarded to
                ``TabICLRegressor.predict``.

        Returns:
            pandas.DataFrame, numpy.ndarray or tuple:
                Depending on the arguments.

                - With ``uncertainty_for_opt=True``, a one-dimensional array of floats, also if
                  ``return_quantiles=True``.
                - With ``return_quantiles=False``, a ``DataFrame`` with the columns
                  ``pred``, ``mean_predictions``, ``knowledge_uncertainty``,
                  ``data_uncertainty`` and ``total_uncertainty``. It has the index of
                  ``X`` if ``X`` is a ``DataFrame``. ``pred`` is TabICL's point
                  prediction (the mean of its predicted distribution) and does not
                  depend on the requested quantiles. ``mean_predictions`` is empty by
                  default, because TabICL has no separate ensemble mean, and is the mean
                  of EpICL's predictive distribution with ``epicl_uncertainty=True``.
                  ``knowledge_uncertainty`` and ``data_uncertainty`` are empty by
                  default and sigma_e and sigma_a with ``epicl_uncertainty=True``.
                  ``total_uncertainty`` is the interquartile range by default and sigma_t
                  with ``epicl_uncertainty=True``.
                - With ``return_quantiles=True``, a tuple of the ``DataFrame`` above and an
                  array of quantile values of shape ``(n_samples, n_levels)``. The columns
                  follow the sorted union of the requested levels and 0.25, 0.5 and 0.75.

        Raises:
            NotFittedError: If the model has not been fitted.
            TypeError: If ``TabICLRegressor.predict`` does not return the ``"mean"``
                and ``"quantiles"`` outputs that were requested.
        """
        check_is_fitted(self)
        if self.epicl_uncertainty:
            return self._predict_uncertainty_epicl(
                X,
                return_quantiles=return_quantiles,
                quantiles=quantiles,
                uncertainty_for_opt=uncertainty_for_opt,
                **kwargs,
            )

        # Build a local, sorted quantile list without mutating caller input
        quantiles_list: list[float] = list(quantiles) if quantiles is not None else []
        for q in DEFAULT_QUANTILES:
            if q not in quantiles_list:
                quantiles_list.append(q)
        quantiles_list.sort()

        q25_idx: int = quantiles_list.index(0.25)
        q75_idx: int = quantiles_list.index(0.75)

        point_pred, pred_res = self._predict_point_and_quantiles(X, quantiles_list, **kwargs)

        output: pd.DataFrame = pd.DataFrame(
            {
                "pred": point_pred.tolist(),
                "mean_predictions": None,
                "knowledge_uncertainty": None,  # Not available for this model
                "data_uncertainty": None,  # Not available for this model
                "total_uncertainty": (pred_res[:, q75_idx] - pred_res[:, q25_idx]).tolist(),
            },
        )

        # Apply the correct index if a dataframe is given as input
        if isinstance(X, pd.DataFrame):
            output.index = X.index

        # If return_quantiles is True, also return the quantiles values as a numpy array
        if uncertainty_for_opt:
            return output["total_uncertainty"].to_numpy(dtype=float)
        if return_quantiles:
            return output, pred_res

        return output

    def _predict_point_and_quantiles(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        quantiles_list: List[float],
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """TabICL's standard prediction and its quantiles from one forward pass.

        The point prediction is what ``TabICLRegressor.predict`` returns by default
        (``output_type="mean"``), so it does not depend on the requested quantile levels.

        Args:
            X: Input to predict.
            quantiles_list: Sorted quantile levels to compute.
            **kwargs: Additional keyword arguments forwarded to ``predict``.

        Returns:
            Tuple of the point prediction, a flat float array of shape ``(n_samples,)``,
            and the quantiles, a float array of shape ``(n_samples, len(quantiles_list))``.

        Raises:
            TypeError: If ``predict`` does not return a dict with the keys ``"mean"``
                and ``"quantiles"``.
        """
        pred_res = self.predict(np.array(X), output_type=["mean", "quantiles"], alphas=quantiles_list, **kwargs)
        if not isinstance(pred_res, dict) or not {"mean", "quantiles"} <= pred_res.keys():
            raise TypeError(
                "Expected TabICLRegressor.predict with output_type=['mean', 'quantiles'] to return a dict "
                f"with the keys 'mean' and 'quantiles', got {pred_res!r:.80}."
            )
        return (
            np.asarray(pred_res["mean"], dtype=float).reshape(-1),
            np.asarray(pred_res["quantiles"], dtype=float),
        )

    def _predict_uncertainty_epicl(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        return_quantiles: bool,
        quantiles: Optional[List[float]],
        uncertainty_for_opt: bool,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, np.ndarray, tuple[pd.DataFrame, np.ndarray]]:
        """EpICL split, with the same quantile matrix the default mode returns.

        The point prediction and the quantile matrix are TabICL's own, as in the
        default mode. ``knowledge_uncertainty``, ``data_uncertainty``,
        ``total_uncertainty`` and ``mean_predictions`` come from the fitted EpICL
        copula.

        Args:
            X: Input to predict.
            return_quantiles: If ``True``, also return the quantile matrix.
            quantiles: Quantile levels to calculate. 0.25, 0.5 and 0.75 are added.
            uncertainty_for_opt: If ``True``, return only ``knowledge_uncertainty``
                as a one-dimensional array.
            **kwargs: Additional keyword arguments forwarded to
                ``TabICLRegressor.predict``.

        Returns:
            The same kinds of results as :meth:`predict_uncertainty`.

        Raises:
            NotFittedError: If the model or its ``epicl_model_`` has not been fitted.
        """
        check_is_fitted(self, attributes=["epicl_model_"])
        quantiles_list: list[float] = list(quantiles) if quantiles is not None else []
        for level in DEFAULT_QUANTILES:
            if level not in quantiles_list:
                quantiles_list.append(level)
        quantiles_list.sort()

        # The point prediction stays what the quantile mode reports (TabICL's own prediction).
        # The split replaces the interquartile range.
        point_pred, pred_res = self._predict_point_and_quantiles(X, quantiles_list, **kwargs)
        knowledge = np.asarray(self.epicl_model_.predict_epistemic(X), dtype=float).reshape(-1)
        data = np.asarray(self.epicl_model_.predict_aleatoric(X), dtype=float).reshape(-1)
        total = np.asarray(self.epicl_model_.predict_std(X), dtype=float).reshape(-1)
        mean = np.asarray(self.epicl_model_.predict(X), dtype=float).reshape(-1)
        output = uncertainty_frame(point_pred, knowledge, data, total, index=row_index(X), mean=mean)
        if uncertainty_for_opt:
            return np.asarray(output["knowledge_uncertainty"], dtype=float)
        if return_quantiles:
            return output, pred_res
        return output


class TabICLEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Transformer that extracts TabICL row-interaction representations as embeddings.

    Hooks into the ``row_interactor`` output of the underlying TabICL model to
    capture per-row embedding vectors. These vectors encode both within-row
    feature interactions and the distributional context of the full dataset.

    For training data, k-fold cross-validation is used to generate out-of-fold
    embeddings and avoid data leakage. For new data, a single model fitted on
    all available training samples generates the embeddings.

    Args:
        model_type: Whether to use a :class:`tabicl.TabICLClassifier`
            (``"classification"``, default) or :class:`tabicl.TabICLRegressor`
            (``"regression"``) as the underlying model. It is replaced by the type
            of ``model`` when a pre-fitted *model* is provided.
        n_folds: Number of folds for cross-validation when generating training
            embeddings. Default 5.
        use_kfold: Whether to use k-fold cross-validation for training embeddings.
            Default ``True``. If ``False``, a single model is fitted on all data
            and its representations for the training set are stored (note: this
            introduces data leakage for the training embeddings). It is also the
            fallback when there are fewer samples than ``n_folds``.
        random_state: Random seed for the k-fold splitting. It is also passed as
            ``random_state`` to the TabICL estimators it creates. ``None``
            (default) leaves the seed of TabICL at its own default.
        embedding_column_name: Name or prefix for the output embedding columns.
            Default ``"tabiclembedding"``.
        return_separate_columns: If ``True`` (default), each embedding dimension is
            returned as a separate column (e.g. ``tabiclembedding_0``,
            ``tabiclembedding_1``, …). If ``False``, each row's embedding vector
            is stored as a single object in one column.
        model: A pre-fitted TabICL estimator. When provided the model is used
            as-is and k-fold fitting is skipped. Cannot be combined with
            ``use_kfold=True``, which is the default, so pass ``use_kfold=False``.
        **kwargs: Additional keyword arguments forwarded to
            :class:`tabicl.TabICLClassifier` or :class:`tabicl.TabICLRegressor`
            when creating new estimators.

    Attributes:
        model (TabICLClassifier or TabICLRegressor): The fitted estimator used for
            representing new data.
        train_embeddings_ (numpy.ndarray): Array of shape
            ``(n_samples, embedding_dim)`` with the out-of-fold (or full-data, when
            ``use_kfold=False``) embeddings for the training samples.
        input_features_ (list of str or None): Column names seen during ``fit``.
            ``None`` when ``X`` was a NumPy array.
        train_index_ (pandas.Index or None): Row index from the training
            ``DataFrame``. ``None`` when ``X`` was a NumPy array.

    Example:
        Classification embeddings with out-of-fold training vectors:

        >>> import pandas as pd
        >>> from mother.ml.models.m_tabicl import TabICLEmbeddingTransformer
        >>> X = pd.DataFrame({"f1": [0.1, 0.2, 0.9, 1.0], "f2": [1.0, 0.9, 0.2, 0.1]})
        >>> y = pd.Series([0, 0, 1, 1])
        >>> emb = TabICLEmbeddingTransformer(model_type="classification", n_folds=2)
        >>> X_emb_train = emb.fit_transform(X, y)
        >>> X_emb_test = emb.transform(X.iloc[:2])

        Regression embeddings as one vector column:

        >>> emb_reg = TabICLEmbeddingTransformer(
        ...     model_type="regression",
        ...     return_separate_columns=False,
        ...     n_folds=2,
        ... )
        >>> y_reg = pd.Series([1.2, 1.0, 2.5, 2.8])
        >>> X_emb = emb_reg.fit_transform(X, y_reg)
        >>> X_emb.columns.tolist()
        ['tabiclembedding']
    """

    def __init__(
        self,
        model_type: Literal["classification", "regression"] = "classification",
        n_folds: int = 5,
        use_kfold: bool = True,
        random_state: Optional[int] = None,
        embedding_column_name: str = "tabiclembedding",
        return_separate_columns: bool = True,
        model: Optional[Union[TabICLClassifier, TabICLRegressor]] = None,
        **kwargs: Any,
    ) -> None:
        """Store the parameters and check that they are consistent.

        Args:
            model_type: ``"classification"`` or ``"regression"``. Replaced by the type
                of ``model`` if one is given.
            n_folds: Number of folds for the out-of-fold training embeddings.
            use_kfold: Whether to compute the training embeddings out of fold.
            random_state: Seed for the k-fold splitting and the TabICL estimators.
            embedding_column_name: Name or prefix of the output columns.
            return_separate_columns: One column per dimension (``True``) or one column
                of vectors (``False``).
            model: A pre-fitted TabICL estimator, or ``None``.
            **kwargs: Extra keyword arguments for the TabICL estimators.

        Raises:
            TypeError: If ``model`` is given and is neither a ``TabICLClassifier`` nor
                a ``TabICLRegressor``.
            ValueError: If ``model`` is given together with ``use_kfold=True``.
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

        if self.pre_fitted:
            if isinstance(model, TabICLClassifier):
                self.model_type = "classification"
            elif isinstance(model, TabICLRegressor):
                self.model_type = "regression"
            else:
                raise TypeError(f"Unsupported model type: {type(model)}. Expected TabICLClassifier or TabICLRegressor.")

        # Populated during fit
        self.input_features_: Optional[List[str]] = None
        self.train_embeddings_: Optional[np.ndarray] = None
        self.train_index_: Optional[pd.Index] = None
        self._embedding_dim: Optional[int] = None

        if self.pre_fitted and self.use_kfold:
            raise ValueError(
                "Cannot use k-fold fitting when a pre-fitted model is already given. "
                "Set either use_kfold=False or model=None."
            )

    def get_params(self, deep: bool = True) -> dict:  # noqa: ARG002
        """Return the parameters of the transformer, including the extra keyword arguments.

        The constructor takes ``**kwargs`` for the TabICL estimators. scikit-learn's
        signature inspection ignores them, so this method returns the explicit
        parameters and adds the extra keyword arguments, which lets
        ``sklearn.base.clone`` keep them.

        Args:
            deep: Ignored; kept for sklearn API compatibility.

        Returns:
            Dict of the explicit parameters (``model_type``, ``n_folds``,
            ``use_kfold``, ``random_state``, ``embedding_column_name``,
            ``return_separate_columns`` and ``model``) updated with the extra
            keyword arguments.
        """
        params = {
            "model_type": self.model_type,
            "n_folds": self.n_folds,
            "use_kfold": self.use_kfold,
            "random_state": self.random_state,
            "embedding_column_name": self.embedding_column_name,
            "return_separate_columns": self.return_separate_columns,
            "model": self.model,
        }
        params.update(self.kwargs)
        return params

    def set_params(self, **params: Any) -> Self:
        """Set parameters of the transformer, including the extra keyword arguments.

        The explicit parameters are set as attributes. Any other name is stored as an
        extra keyword argument for the TabICL estimators, without being checked.
        Afterwards the derived state is updated like in the constructor: ``pre_fitted``
        is ``True`` when ``model`` is set, and ``model_type`` follows the class of
        that model. Unlike the model wrappers, this works after ``fit``, but it
        does not refit anything.

        Args:
            **params: Parameter names and their new values.

        Returns:
            The transformer itself.

        Raises:
            ValueError: If the result has a ``model`` together with ``use_kfold=True``.
                The attributes have been assigned at that point.
        """
        explicit_keys = {
            "model_type",
            "n_folds",
            "use_kfold",
            "random_state",
            "embedding_column_name",
            "return_separate_columns",
            "model",
        }

        for key, value in params.items():
            if key in explicit_keys:
                setattr(self, key, value)
            else:
                self.kwargs[key] = value

        # Keep derived state consistent with __init__ invariants.
        self.pre_fitted = self.model is not None
        if self.pre_fitted and self.use_kfold:
            raise ValueError(
                "Cannot use k-fold fitting when a pre-fitted model is already given. "
                "Set either use_kfold=False or model=None."
            )

        if self.pre_fitted:
            if isinstance(self.model, TabICLClassifier):
                self.model_type = "classification"
            elif isinstance(self.model, TabICLRegressor):
                self.model_type = "regression"

        return self

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _make_estimator(self) -> Union[TabICLClassifier, TabICLRegressor]:
        """Instantiate a new TabICL estimator with the configured parameters."""
        kwargs = dict(self.kwargs)

        if self.random_state is not None:
            kwargs.setdefault("random_state", self.random_state)

        if self.model_type == "classification":
            return TabICLClassifier(**kwargs)

        elif self.model_type == "regression":
            return TabICLRegressor(**kwargs)

        else:
            raise ValueError(f"Invalid model_type '{self.model_type}'. Use 'classification' or 'regression'.")

    def _extract_representations(
        self,
        fitted_estimator: Union[TabICLClassifier, TabICLRegressor],
        X_test: Union[np.ndarray, pd.DataFrame],
    ) -> np.ndarray:
        """Extract per-row representations from the row-interaction transformer.

        Registers a forward hook on ``fitted_estimator.model_.row_interactor``
        to capture its output tensor during a single ``predict_proba`` / ``predict``
        call.

        Two cases arise depending on whether KV caching is active:

        **Why the hook is placed on row_interactor:**

        TabICL's ``row_interactor`` is a *within-row* transformer: it uses learnable
        CLS tokens to aggregate the column embeddings of each row independently
        (the row axis ``T`` is a batch dimension — rows do not attend to each other
        here).  The training context is baked in *before* this step, by
        ``col_embedder``, which uses set-attention over all feature columns with
        access to the training distribution.  By the time ``row_interactor`` runs,
        the per-column embeddings already encode the dataset context, making the
        output of ``row_interactor`` the cleanest representation of each sample that
        is still upstream of the cross-row ICL predictor head.

        There is **no public API** in TabICL for extracting these representations
        (unlike TabPFN's ``get_embeddings()``).  A PyTorch forward hook is therefore
        the correct and minimal approach — it requires no modification of TabICL
        internals and is removed immediately after the forward pass.

        Two shapes arise at the hook depending on KV caching:

        * **No KV cache** (default): all rows are concatenated and passed jointly —
          ``[X_train | X_test]`` — so the hook captures tensors of shape
          ``(B, train_size + test_size, repr_dim)``.  Only the test-sample slice
          ``[:, train_size:, :]`` is kept.

        * **KV cache active** (``kv_cache="kv"`` or ``kv_cache="repr"``): training
          data is handled via pre-computed cached projections, so
          ``row_interactor`` is only called on the test samples and captures
          ``(B, test_size, repr_dim)``.  The training context is still present
          because ``col_embedder`` attended to the cached training projections
          before producing the inputs to ``row_interactor``.

        Args:
            fitted_estimator: A fully fitted TabICL estimator (``fit`` already
                called). Its type must match ``model_type``.
            X_test: Samples whose representations should be extracted, of shape
                ``(n_test_samples, n_features)``.

        Returns:
            Array of shape ``(n_test_samples, repr_dim)`` with the per-row
            representation vectors averaged over all ensemble members.

        Raises:
            NotFittedError: If ``fitted_estimator`` has no fitted ``model_``.
            TypeError: If the type of ``fitted_estimator`` does not match
                ``model_type``.
        """
        representations_list: List[np.ndarray] = []

        def _hook(module: Any, input: Any, output: Any) -> None:
            """Store the output of ``row_interactor`` during a forward pass.

            The output tensor is detached from the autograd graph, moved to the CPU and
            converted to a ``float32`` array, which is appended to ``representations_list``
            of the enclosing method.

            Args:
                module: The ``row_interactor`` module that was called.
                input: Positional inputs of the module call. Not used.
                output: Output tensor of the module, of shape ``(B, T, repr_dim)``.
            """

            # Get the output (tensor), detach from calculation graph, move the tensor on the CPU to convert it to numpy
            # array and append it to the representations list
            representations_list.append(output.detach().cpu().float().numpy())

        # Ensure a clear failure mode when a user passes an unfitted estimator via `model=`.
        check_is_fitted(fitted_estimator, attributes="model_")
        hook = fitted_estimator.model_.row_interactor.register_forward_hook(_hook)

        # Force a forward pass to trigger the hook and populate representations_list.
        try:
            if self.model_type == "classification":
                if not isinstance(fitted_estimator, TabICLClassifier):
                    raise TypeError(
                        f"model_type='classification' requires a fitted TabICLClassifier, got {type(fitted_estimator)}."
                    )
                fitted_estimator.predict_proba(self._to_array(X_test))
            else:
                if not isinstance(fitted_estimator, TabICLRegressor):
                    raise TypeError(
                        f"model_type='regression' requires a fitted TabICLRegressor, got {type(fitted_estimator)}."
                    )
                fitted_estimator.predict(self._to_array(X_test))
        # Remove the hook even if prediction fails to avoid side effects.
        finally:
            hook.remove()

        n_test: int = X_test.shape[0]

        # Get the number of training samples if KV cache is not used (train and test samples passed together to the row
        # interactor)
        train_size: int = fitted_estimator.n_samples_in_

        # Each entry in representations_list has shape (batch_B, T (number of lines in row_interactor), repr_dim).
        all_repr = np.concatenate(representations_list, axis=0)  # (total_estimators, T, repr_dim)
        T: int = all_repr.shape[1]

        if T == n_test:
            # KV cache was active: row_interactor processed only test samples.
            test_repr = all_repr
        else:
            # No cache: row_interactor processed [X_train | X_test] jointly.
            # Slice off the train rows (T == train_size + n_test).
            test_repr = all_repr[:, train_size:, :]  # (total_estimators, n_test, repr_dim)

        # Average over all ensemble members to obtain a single vector per sample (n_estimators parameters in the model
        # class).
        return test_repr.mean(axis=0)  # (n_test, repr_dim)

    def _to_array(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Return the values of ``X`` as an array.

        Args:
            X: A ``DataFrame`` or an array.

        Returns:
            ``X.values`` for a ``DataFrame``, otherwise ``X`` unchanged.
        """
        return X.values if isinstance(X, pd.DataFrame) else X

    def _to_array_y(self, y: Union[np.ndarray, pd.Series]) -> np.ndarray:
        """Return the target ``y`` as an array.

        Args:
            y: A ``Series`` or an array.

        Returns:
            ``numpy.array(y)`` for a ``Series``, otherwise ``y`` unchanged.
        """
        return np.array(y) if isinstance(y, pd.Series) else y

    # ------------------------------------------------------------------
    # sklearn API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> "TabICLEmbeddingTransformer":
        """Fit the transformer and compute training embeddings.

        Uses k-fold cross-validation (when ``use_kfold=True``) to compute
        out-of-fold embeddings for the training data, avoiding data leakage.
        A final model is fitted on all training data to enable embedding of
        new test samples via :meth:`transform`. With a pre-fitted ``model``,
        nothing is fitted and the training embeddings come from that model.

        If there are fewer samples than ``n_folds``, a single model is fitted on all
        data instead and a warning is logged. Its training embeddings are then not out
        of fold.

        Args:
            X: Training data of shape ``(n_samples, n_features)``.
            y: Target values of shape ``(n_samples,)``. Required by TabICL for
                in-context learning.
            groups: Group labels of shape ``(n_samples,)`` used for group-aware k-fold
                splitting. When provided, classification uses
                :class:`~sklearn.model_selection.StratifiedGroupKFold` and regression
                uses :class:`~sklearn.model_selection.GroupKFold`. Default ``None``.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If ``y`` is ``None``, or if ``groups`` has fewer than 2 unique
                groups.
        """
        if y is None:
            raise ValueError("TabICL requires target values (y) for fitting.")

        X_df = X if isinstance(X, pd.DataFrame) else None
        self.train_index_ = X_df.index if X_df is not None else None
        self.input_features_ = X_df.columns.tolist() if X_df is not None else None

        X_arr: np.ndarray = self._to_array(X)
        y_arr: np.ndarray = self._to_array_y(y)
        groups_arr: Optional[np.ndarray] = np.array(groups) if isinstance(groups, pd.Series) else groups

        if self.pre_fitted:
            if self.model is None:
                raise RuntimeError("Internal error: pre_fitted=True but model is None.")

            # Use the supplied model directly — no fitting required.
            module_logger.info(
                "A pre-fitted model was provided. Extracting training representations without refitting."
            )

            self.train_embeddings_ = self._extract_representations(self.model, X)

        else:
            # Train the model using kfold to avoid data leakage in the embeddings representation
            if self.use_kfold and X_arr.shape[0] >= self.n_folds:
                module_logger.info("Fitting TabICL with %d-fold cross-validation.", self.n_folds)

                fold_iterator: Iterator[Tuple[np.ndarray, np.ndarray]] = self._build_fold_iterator(
                    X_arr, y_arr, groups_arr
                )

                # List to hold (original_index, embedding) pairs for each validation fold, which will be concatenated
                # and sorted
                embedding_chunks: List[Tuple[int, np.ndarray]] = []

                for train_idx, val_idx in fold_iterator:
                    # Generate the estimator for this fold and fit it on the training split
                    fold_est = self._make_estimator()
                    X_train_fold = X_df.iloc[train_idx] if X_df is not None else X_arr[train_idx]
                    X_val_fold = X_df.iloc[val_idx] if X_df is not None else X_arr[val_idx]
                    fold_est.fit(np.array(X_train_fold), y_arr[train_idx])

                    # Extract the embeddings on the validation split to avoid data leakage
                    val_repr: np.ndarray = self._extract_representations(fold_est, np.array(X_val_fold))

                    # Save the original indices and corresponding embeddings for this fold
                    for orig_idx, emb in zip(val_idx, val_repr):
                        embedding_chunks.append((int(orig_idx), emb))

                # Restore original sample order and concatenate the embeddings in a single matrix
                embedding_chunks.sort(key=lambda chunk_tuple: chunk_tuple[0])
                self.train_embeddings_ = np.stack([emb for _, emb in embedding_chunks], axis=0)

                # Train the main model on *all* data for use during transform().
                module_logger.info("Fitting main TabICL model on full training data.")
                self.model = self._make_estimator()
                self.model.fit(np.array(X), y_arr)

            else:
                if self.use_kfold:
                    module_logger.warning(
                        "Number of samples (%d) is less than n_folds (%d). "
                        "Falling back to a single model without k-fold.",
                        X_arr.shape[0],
                        self.n_folds,
                    )
                self.model = self._make_estimator()
                self.model.fit(np.array(X), y_arr)

                # No OOF available — use self-context embeddings (data leakage risk).
                self.train_embeddings_ = self._extract_representations(self.model, np.array(X))

        self._embedding_dim = self.train_embeddings_.shape[1]
        return self

    def _build_fold_iterator(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: Optional[np.ndarray],
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Return a k-fold iterator appropriate for the task and group settings."""
        if self.model_type == "classification":
            if groups is not None:
                n_splits = min(self.n_folds, len(np.unique(groups)))
                if n_splits < 2:
                    raise ValueError(
                        f"At least 2 groups are required for group-aware k-fold splitting. "
                        f"Found {len(np.unique(groups))} unique group(s)."
                    )
                kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                return kf.split(X, y, groups=groups)
            else:
                kf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
                return kf.split(X, y)
        else:
            if groups is not None:
                n_splits = min(self.n_folds, len(np.unique(groups)))
                if n_splits < 2:
                    raise ValueError(
                        f"At least 2 groups are required for group-aware k-fold splitting. "
                        f"Found {len(np.unique(groups))} unique group(s)."
                    )
                kf = GroupKFold(n_splits=n_splits)
                return kf.split(X, y, groups=groups)
            else:
                kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
                return kf.split(X)

    def transform(
        self,
        X: Union[np.ndarray, pd.DataFrame],
    ) -> pd.DataFrame:
        """Transform samples into TabICL row-interaction representations.

        Generates embeddings for samples using the fitted model through a single forward pass with
        hook on the ``row_interactor``. The model is the one fitted on all training
        data, so for the training rows themselves use :meth:`fit_transform`, which
        returns the out-of-fold embeddings.

        Args:
            X: Samples to embed, of shape ``(n_samples, n_features)``. If the
                transformer was fitted on a ``DataFrame``, ``X`` must contain the same
                columns, which are selected in the order seen in ``fit``.

        Returns:
            pandas.DataFrame:
                Embeddings, with the index of ``X`` if it is a ``DataFrame``. The
                shape depends on ``return_separate_columns``.

                * ``True`` gives ``(n_samples, embedding_dim)`` with columns
                  ``tabiclembedding_0``, …, ``tabiclembedding_{d-1}`` (the prefix is
                  ``embedding_column_name``).
                * ``False`` gives ``(n_samples, 1)`` with a single column
                  ``tabiclembedding`` whose values are 1-D arrays.

        Raises:
            NotFittedError: If the transformer has not been fitted and has no
                ``model``.
            ValueError: If features seen in ``fit`` are missing from ``X``.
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

        embeddings = self._extract_representations(self.model, X)
        return self._to_dataframe(embeddings, index)

    def fit_transform(  # type: ignore[override]
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> pd.DataFrame:
        """Fit and return embeddings for the training data.

        Delegates to :meth:`fit` and then returns the cached
        ``train_embeddings_`` computed during fitting (out-of-fold when
        ``use_kfold=True``).

        Args:
            X: Training data of shape ``(n_samples, n_features)``.
            y: Target values of shape ``(n_samples,)``. Required.
            groups: Group labels of shape ``(n_samples,)`` for group-aware k-fold
                splitting. Default ``None``.

        Returns:
            Training embeddings (out-of-fold when ``use_kfold=True``), with the index
            of the training ``DataFrame`` if ``X`` was one. The layout is the one
            described in :meth:`transform`.

        Raises:
            ValueError: If ``y`` is ``None``, or if ``groups`` has fewer than 2 unique
                groups.
            RuntimeError: If the training embeddings were not computed during ``fit``.
        """
        self.fit(X, y, groups)

        if self.train_embeddings_ is None:
            raise RuntimeError("train_embeddings_ was not computed during fit.")

        return self._to_dataframe(self.train_embeddings_, self.train_index_)

    def get_feature_names_out(self) -> np.ndarray:
        """Return output feature names.

        Returns:
            Array of str with the column names matching the output of
            :meth:`transform`: ``{embedding_column_name}_{i}`` for every embedding
            dimension if ``return_separate_columns=True``, otherwise the single
            ``embedding_column_name``.

        Raises:
            NotFittedError: If the transformer has not been fitted.
        """
        if self._embedding_dim is None:
            raise NotFittedError("Transformer has not been fitted yet.")
        check_is_fitted(self, "model")

        if self.return_separate_columns:
            return np.array([f"{self.embedding_column_name}_{i}" for i in range(self._embedding_dim)])
        return np.array([self.embedding_column_name])

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _to_dataframe(
        self,
        embeddings: np.ndarray,
        index: Optional[pd.Index],
    ) -> pd.DataFrame:
        """Build the output ``DataFrame`` from an embedding matrix.

        Args:
            embeddings: Array of shape ``(n_samples, embedding_dim)``.
            index: Row index of the result, or ``None`` for a default index.

        Returns:
            With ``return_separate_columns=True`` one column per dimension named
            ``{embedding_column_name}_{i}``, otherwise a single
            ``embedding_column_name`` column whose values are the row vectors.
        """
        if self.return_separate_columns:
            cols: List[str] = [f"{self.embedding_column_name}_{i}" for i in range(embeddings.shape[1])]
            if index is not None:
                return pd.DataFrame(embeddings, columns=cols, index=index)
            return pd.DataFrame(embeddings, columns=cols)
        else:
            data = {self.embedding_column_name: list(embeddings)}
            if index is not None:
                return pd.DataFrame(data, index=index)
            return pd.DataFrame(data)
