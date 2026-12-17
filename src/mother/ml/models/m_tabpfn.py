"""
### **Purpose**
    These classes extend TabPFN models with advanced
    hyperparameter tuning capabilities, integrating
    seamlessly with the Mother framework and Optuna.


### **Hyper-paramters Tuned by Optuna**

Please find the details on https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/regressor.py#L198

`n_estimators` is not searched: it keeps the value set on the model, and
`_TabPFNHyperParams.get_hyperparameter_space` only reads it to decide whether
`average_before_softmax` is worth sampling.

1. **`softmax_temperature`**:
    - Type: float
    - Values: `[0.5, 2.0]`
    - Purpose: the temperature value for the soft-max function which introduces
               a randomness/confidence in the soft-max converted probabilities.

2. **`average_before_softmax`**:
    - Type: bool
    - Values: `(True, False)`
    - Purpose: Whether to average the predictions of the estimators before applying
               the softmax function. (applied only if n_estimators > 1). This is only
               applied when predicting during a post-processing. Fixed to ``False`` when
               the model's ``n_estimators`` is 1.
"""

import logging
import random
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    Union,
    cast,
)

import numpy as np
import pandas as pd
from optuna.trial import Trial
from six import iteritems
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted

from mother.errors import ExtrasDependencyImportError

try:
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn.regressor import FullOutputDict
except ImportError as import_error:
    raise ExtrasDependencyImportError("tabpfn", import_error) from import_error

from mother.ml.core import AbstractMotherPipeline
from mother.ml.models import utils
from mother.ml.models._epicl import (
    TabPFNQuantileMarginals,
    make_copula,
    row_index,
    select_batch,
    uncertainty_frame,
    validate_epicl_size,
    validate_rff,
)

module_logger = logging.getLogger(__name__)

# Constructor keys that belong to Mother, not to tabpfn.TabPFNRegressor.
_TABPFN_EPICL_KEYS = ("epicl_uncertainty", "epicl_size", "latent", "rff", "n_draws", "n_quantiles")

# sklearn >= 1.8 is the minimum required version; `ensure_all_finite` is always available.
_ALLOW_NAN_KWARG: dict = {"ensure_all_finite": "allow-nan"}
DEFAULT_QUANTILES: list[float] = [0.25, 0.5, 0.75]


class _TabPFNHyperParams(AbstractMotherPipeline):
    """Shared Mother-style hyperparameter handling for TabPFN models.

    Defines the Optuna search space (``softmax_temperature`` and
    ``average_before_softmax``) and the input validation shared by
    :class:`TabPFNRegressorMother` and :class:`TabPFNClassifierMother`, which
    inherit from it. It supports dynamic hyperparameter tuning using Optuna and
    integrates with the Mother framework. It is not meant to be instantiated
    directly: the child ``__init__`` fills ``_init_params`` after the TabPFN
    constructor has run.

    Attributes:
        _is_fitted (bool): Indicates whether the model is already fitted. It
            prevents parameter updates after ``fit``.
        _init_params (dict): The parameters of the model, a snapshot of the
            instance attributes taken at the end of the child ``__init__``. It is
            the store returned by ``get_params``.
    """

    def __init__(self) -> None:
        """Create an empty parameter store.

        Sets ``_init_params`` to an empty dict and ``_is_fitted`` to ``False``. The
        child classes call this method before the TabPFN constructor runs and fill
        ``_init_params`` after it.
        """
        # dictionary to save all tunable parameters
        self._init_params: dict = {}

        # To prevent the parameter update
        self._is_fitted: bool = False

    def get_hyperparameter_space(self, X, y, trial: Trial, prefix: str = "") -> dict:
        """Define the Optuna hyperparameter search space for TabPFN models.

        ``softmax_temperature`` is sampled from ``[0.5, 2.0]``. ``average_before_softmax``
        is sampled from ``(True, False)``, and fixed to ``False`` when the model's
        ``n_estimators`` is 1. ``n_estimators`` itself is not searched.

        Args:
            X: Feature data. Not used, required by the interface.
            y: Target data. Not used, required by the interface.
            trial: Optuna trial object used to sample the values.
            prefix: Prefix of the parameter names, both for Optuna and for the keys
                of the returned dict (for example ``"model__"`` inside a pipeline).

        Returns:
            Suggested hyperparameters for the current trial, with prefixed keys.
        """
        suggested_params: dict = {
            "softmax_temperature": trial.suggest_float(prefix + "softmax_temperature", 0.5, 2.0, log=False)
        }

        # Condition for the average_before_softmax
        if self.n_estimators == 1:
            suggested_params["average_before_softmax"] = False
        else:
            suggested_params["average_before_softmax"] = trial.suggest_categorical(
                prefix + "average_before_softmax", (True, False)
            )

        module_logger.info(f"Suggested parameters in trial {trial.number}: {suggested_params}")

        return utils.add_prefix_to_dict_keys(suggested_params, prefix=prefix)

    def _check_input_shape(self, X_shape: Union[list, tuple]) -> None:
        """Turn on ``ignore_pretraining_limits`` when the data exceeds TabPFN's limits.

        Nothing happens if the option is already on. Otherwise a warning is logged
        when the input has more than 500 features or more than 10,000 samples, and
        ``ignore_pretraining_limits`` is set to ``True`` through ``set_params``.

        Args:
            X_shape: Shape of the input, ``(n_samples, n_features)``.
        """
        if not self._init_params["ignore_pretraining_limits"]:
            if X_shape[1] > 500:
                module_logger.warning(
                    f"The input has {X_shape[1]} features, whereas TabPFN encourages users to have # features <= 500"
                )
                self.set_params(ignore_pretraining_limits=True)

            if X_shape[0] > 10000:
                module_logger.warning(
                    f"The input has {X_shape[0]} samples, whereas TabPFN encourages users to have # samples <= 10000"
                )
                self.set_params(ignore_pretraining_limits=True)

            if self._init_params["ignore_pretraining_limits"]:
                module_logger.warning("ignore_pretraining_limits option is automatically turned on")

    def _check_input_type(self, X: pd.DataFrame, y: Optional[Union[np.ndarray, pd.Series]]) -> None:
        """Check that ``X`` and ``y`` have a usable type and contain no invalid values.

        Missing values (NaN) are allowed, because TabPFN handles them.

        Args:
            X: Feature data with a ``shape`` attribute, for example a ``DataFrame``.
            y: Target values with a ``shape`` attribute, for example an array or a
                ``Series``.

        Raises:
            TypeError: If ``X`` or ``y`` has no ``shape``.
            ValueError: If ``X`` or ``y`` is empty, or if scikit-learn's
                ``check_array`` rejects them (for example because of infinite values).
        """
        if not hasattr(X, "shape") or (X.shape is None):
            raise TypeError(f"X must be pd.DataFrame not {type(X)}.")
        elif not hasattr(y, "shape") or (y.shape is None):
            raise TypeError(f"y must be np.ndarray or pd.Series not {type(y)}")
        elif (X.shape[0] == 0) or (y.shape[0] == 0):
            raise ValueError("X and y must not be empty.")

        # ensure_2d is off because of the 1D case
        check_array(X, ensure_2d=False, **_ALLOW_NAN_KWARG)
        check_array(y, ensure_2d=False, dtype=None, **_ALLOW_NAN_KWARG)


class TabPFNRegressorMother(TabPFNRegressor, _TabPFNHyperParams):
    """Mother-compatible wrapper around :class:`tabpfn.TabPFNRegressor`.

    Extends the TabPFN regressor with the hyperparameter handling of the Mother
    framework and dynamic tuning using Optuna (``softmax_temperature`` and
    ``average_before_softmax``). TabPFN does not train a model on your data:
    ``fit`` stores the data as the context and predictions read it in a forward
    pass of a pretrained network. ``predict_uncertainty`` reports the spread of
    TabPFN's predicted quantiles, or, with ``epicl_uncertainty=True``, EpICL's
    split into knowledge and data uncertainty and batch selection with
    ``acquisition_batch``. The wrapper keeps its parameters in a store (see
    ``get_params``) and refuses to change them after ``fit``.

    If no ``model_path`` is given, the V2 weights of TabPFN are used (the
    commercially licensed version), and ``softmax_temperature`` defaults to 1.

    Args:
        epicl_uncertainty: Chooses how uncertainty is computed, in the way
            CatBoost's ``data_uncertainty`` switches to ``RMSEWithUncertainty``.
            Default ``False``.

            - ``False``: plain TabPFN. ``total_uncertainty`` is the interquartile
              range of TabPFN's predicted distribution. The knowledge / data split
              is empty, because the quantiles of one predictive distribution do not
              separate the two.
            - ``True``: also fits EpICL (arXiv:2612.04473), a copula on top of
              TabPFN's marginal quantiles, which are kept. The copula models the
              dependence between the predictions at different rows. That gives
              EpICL's predictive mean (``mean_predictions``), splits the total into
              ``knowledge_uncertainty`` (the model does not know, shrinks with
              more training data) and ``data_uncertainty`` (noise in the target,
              stays), and enables ``predict_mean_quantiles`` and
              ``acquisition_batch`` (batch active learning). It is the whole
              EpICL output, not only the epistemic part. It costs an extra fit of
              the copula head, and EpICL reads ``n_quantiles`` quantiles from
              TabPFN at each prediction. ``pred`` stays TabPFN's own mean.
              ``epicl`` is part of the ``tabpfn`` extra.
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
        n_quantiles: Number of quantile levels EpICL reads from TabPFN. Default
            999, at least 9. Used when ``epicl_uncertainty=True``.
        **kwargs: Any keyword argument accepted by :class:`tabpfn.TabPFNRegressor`.
            ``n_estimators`` is TabPFN's ensemble and is also EpICL's number of
            views, so it must be an integer when ``epicl_uncertainty=True``.

    Attributes:
        epicl_model_ (epicl.EpiCopulaRegressor): The fitted EpICL copula. Set by
            ``fit`` only when ``epicl_uncertainty=True``.

    Example:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from mother.ml.models.m_tabpfn import TabPFNRegressorMother
        >>> X = pd.DataFrame(np.random.rand(100, 10))
        >>> y = pd.Series(np.random.rand(100))
        >>> regressor = TabPFNRegressorMother()  # doctest: +SKIP
        >>> regressor.fit(X, y)  # doctest: +SKIP
        >>> frame = regressor.predict_uncertainty(X.iloc[:5])  # doctest: +SKIP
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
        """Initialise the regressor with Mother defaults merged with the user kwargs.

        The EpICL switches are stored on the wrapper and are not passed to
        ``tabpfn.TabPFNRegressor``, which does not know them. If ``model_path`` is not
        given, the V2 weights are used. The values of ``default_parameters`` are added
        for keys the caller did not give. After the TabPFN constructor has run, all
        instance attributes are copied into the parameter store ``_init_params``.

        Args:
            epicl_uncertainty: Also fit EpICL and report its uncertainty split.
            epicl_size: EpICL checkpoint, ``"small"`` or ``"large"``.
            latent: Use EpICL's latent model.
            rff: Number of random Fourier features, or ``None`` for exact
                conditioning.
            n_draws: Number of latent draws.
            n_quantiles: Number of quantile levels EpICL reads from TabPFN.
            **kwargs: Parameters of :class:`tabpfn.TabPFNRegressor`. See the class
                docstring for the meaning of each argument.
        """
        _TabPFNHyperParams.__init__(self)

        # Mother-only switches. They must not reach TabPFNRegressor.__init__.
        self.epicl_uncertainty = epicl_uncertainty
        self.epicl_size = epicl_size
        self.latent = latent
        self.rff = rff
        self.n_draws = n_draws
        self.n_quantiles = n_quantiles
        for key in _TABPFN_EPICL_KEYS:
            kwargs.pop(key, None)

        # Default to commercially-licensed V2 model weights.
        # Following the official recommendation:
        #   TabPFNRegressor.create_default_for_version(ModelVersion.V2)
        if "model_path" not in kwargs:
            kwargs["model_path"] = TabPFNRegressor.create_default_for_version(ModelVersion.V2).model_path

        for key, val in self.default_parameters().items():
            if key not in list(kwargs):
                kwargs[key] = val
        super().__init__(**kwargs)

        # set up the initial parameters for optuna optimisation
        non_optimised_params: list[str] = ["_init_params", "_is_fitted"]
        for k, v in self.__dict__.items():
            if k not in non_optimised_params:
                self._init_params[k] = v

    def default_parameters(self, prefix: str = "") -> dict:
        """Return the default parameters of the Mother wrapper.

        Args:
            prefix: Optional prefix prepended to every key (for pipeline usage).

        Returns:
            Dict with ``softmax_temperature`` set to 1, with prefixed keys.
        """
        return utils.add_prefix_to_dict_keys({"softmax_temperature": 1}, prefix=prefix)

    def get_params(self, deep=True) -> dict:
        """Return the parameters of the model from the Mother store.

        The store holds the constructor values of TabPFN and the EpICL switches, which
        TabPFN does not know. Returning it makes sure that the switches are part of
        the parameters, so ``sklearn.base.clone`` and the Mother tuner keep them.

        Args:
            deep: Ignored; kept for sklearn API compatibility.

        Returns:
            The parameter store itself (not a copy), with the parameter names and
            current values.
        """
        return self._init_params

    def set_params(self, **params) -> "TabPFNRegressorMother":
        """Set new values for parameters. This is only possible before ``fit``.

        Known parameters are updated in the Mother store. The EpICL switches are
        set on the wrapper only, because ``tabpfn.TabPFNRegressor`` does not accept
        them. The other parameters are passed to ``TabPFNRegressor.set_params``.

        After ``fit`` the parameters cannot be changed: an error is logged and the
        estimator is returned without any change.

        Args:
            **params: Parameter names and their new values.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a parameter of the model (raised by
                scikit-learn's ``set_params``).
        """
        if self._is_fitted:
            module_logger.error("The model is already fitted. You cannot change the parameters in the fitted model.")
            return self

        # EpICL keys stay on the wrapper: TabPFNRegressor does not know them.
        forward: dict = {}
        for key, value in iteritems(params):
            if key in self._init_params.keys():
                self._init_params[key] = value
            if key in _TABPFN_EPICL_KEYS:
                setattr(self, key, value)
            else:
                forward[key] = value

        if forward:
            super().set_params(**forward)

        return self

    def fit(self, X: pd.DataFrame, y: Optional[Union[np.ndarray, pd.Series]]) -> "TabPFNRegressorMother":
        """Fit the model to the given data.

        The input is validated. If it exceeds the pretraining limits of TabPFN,
        ``ignore_pretraining_limits`` is turned on with a warning. With
        ``epicl_uncertainty=True`` the EpICL copula is fitted afterwards on the same
        data. Sets ``_is_fitted=True`` to block further parameter modification via
        ``set_params``.

        Args:
            X: Features of shape ``(n_samples, n_features)``. A list is converted to
                a single-column array with a warning.
            y: Target values of shape ``(n_samples,)``. A list is converted to an
                array with a warning.

        Returns:
            The fitted regressor.

        Raises:
            TypeError: If ``X`` or ``y`` has no ``shape``.
            ValueError: If ``X`` or ``y`` is empty or invalid, or if the EpICL
                settings are invalid (``epicl_size`` not ``"small"`` or ``"large"``,
                ``rff`` smaller than 1, ``n_quantiles`` smaller than 9).
        """
        if isinstance(X, list):
            X = np.array(X).reshape(-1, 1)
            module_logger.warning(f"X is given as list type. It is convereted into np.array with a shape of {X.shape}.")
        if isinstance(y, list):
            y = np.array(y)
            module_logger.warning(f"y is given as list type. It is convereted into np.array with a shape of {y.shape}.")

        self._check_input_type(X, y)
        self._check_input_shape(X.shape)

        # fit the TabPFNRegressor model
        self._is_fitted = True
        super().fit(X, y)
        if self.epicl_uncertainty:
            self._fit_epicl(X, y)
        return self

    def _fit_epicl(self, X: Any, y: Any) -> None:
        """Fit the EpICL copula on top of the already fitted TabPFN regressor.

        Builds an ``epicl.EpiCopulaRegressor`` whose marginals are the quantiles of
        this regressor (:class:`~mother.ml.models._epicl.TabPFNQuantileMarginals`).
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
        # fit_marginals stays False: TabPFN is already fitted, and passing self
        # would call this method again.
        model = make_copula(
            TabPFNQuantileMarginals(self),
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
            extra="tabpfn",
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
        X: pd.DataFrame,
        return_quantiles: bool = False,
        quantiles: Optional[List[float]] = None,
        uncertainty_for_opt: bool = False,
        **kwargs,
    ) -> Union[pd.DataFrame, np.ndarray, tuple[pd.DataFrame, np.ndarray]]:
        """Predict the target values and estimate uncertainty of given input.

        Two choices, as on CatBoost (quantile regression or ``RMSEWithUncertainty``):

        - ``epicl_uncertainty=False`` (the default): uncertainty is the interquartile
          range of TabPFN's predicted distribution. ``mean_predictions``,
          ``knowledge_uncertainty`` and ``data_uncertainty`` stay empty.
        - ``epicl_uncertainty=True``: the same quantiles, with EpICL's mean of the
          predictive distribution in ``mean_predictions`` and its split in
          ``knowledge_uncertainty`` (sigma_e), ``data_uncertainty`` (sigma_a)
          and ``total_uncertainty`` (sigma_t).

        ``return_quantiles=True`` returns ``(frame, quantile_matrix)`` in
        either mode. ``uncertainty_for_opt=True`` returns one column and does
        not also return that matrix: the interquartile range by default,
        sigma_e when ``epicl_uncertainty=True``.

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
            **kwargs: Not used.

        Returns:
            pandas.DataFrame, numpy.ndarray or tuple:
                Depending on the arguments.

                - With ``uncertainty_for_opt=True``, a one-dimensional array of floats, also if
                  ``return_quantiles=True``.
                - With ``return_quantiles=False``, a ``DataFrame`` with the columns
                  ``pred``, ``mean_predictions``, ``knowledge_uncertainty``,
                  ``data_uncertainty`` and ``total_uncertainty``. It has the index of
                  ``X`` if ``X`` is a ``DataFrame``. ``pred`` is TabPFN's point prediction
                  (the mean of its predicted distribution). ``mean_predictions`` is empty
                  by default, because TabPFN has no separate ensemble mean, and is the
                  mean of EpICL's predictive distribution with ``epicl_uncertainty=True``.
                  ``knowledge_uncertainty`` and ``data_uncertainty`` are empty by default
                  and sigma_e and sigma_a with ``epicl_uncertainty=True``.
                  ``total_uncertainty`` is the interquartile range by default and sigma_t
                  with ``epicl_uncertainty=True``.
                - With ``return_quantiles=True``, a tuple of the ``DataFrame`` above and an
                  array of quantile values of shape ``(n_samples, n_levels)``. The columns
                  follow the sorted union of the requested levels and 0.25, 0.5 and 0.75.

        Raises:
            NotFittedError: If the model (or, with ``epicl_uncertainty=True``, its
                ``epicl_model_``) has not been fitted.
        """
        check_is_fitted(self)

        # A local, sorted list. The caller's list is not changed.
        quantiles_list: list[float] = list(quantiles) if quantiles is not None else []
        for q in DEFAULT_QUANTILES:
            if q not in quantiles_list:
                quantiles_list.append(q)
        quantiles_list.sort()

        pred_res: FullOutputDict = super().predict(X=X, quantiles=quantiles_list, output_type="full")
        point_pred = np.asarray(pred_res["mean"], dtype=float).reshape(-1)
        quantile_matrix = np.array(pred_res["quantiles"]).T

        if self.epicl_uncertainty:
            check_is_fitted(self, attributes=["epicl_model_"])
            knowledge = np.asarray(self.epicl_model_.predict_epistemic(X), dtype=float).reshape(-1)
            data = np.asarray(self.epicl_model_.predict_aleatoric(X), dtype=float).reshape(-1)
            total = np.asarray(self.epicl_model_.predict_std(X), dtype=float).reshape(-1)
            mean = np.asarray(self.epicl_model_.predict(X), dtype=float).reshape(-1)
            output = uncertainty_frame(point_pred, knowledge, data, total, index=row_index(X), mean=mean)
            if uncertainty_for_opt:
                return np.asarray(output["knowledge_uncertainty"], dtype=float)
        else:
            output = pd.DataFrame(
                {
                    "pred": point_pred,
                    "mean_predictions": None,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": None,
                    "total_uncertainty": quantile_matrix[:, quantiles_list.index(0.75)]
                    - quantile_matrix[:, quantiles_list.index(0.25)],
                },
                index=row_index(X),
            )
            if uncertainty_for_opt:
                return output["total_uncertainty"].to_numpy(dtype=float)

        if return_quantiles:
            return output, quantile_matrix
        return output


class TabPFNClassifierMother(TabPFNClassifier, _TabPFNHyperParams):
    """Mother-compatible wrapper around :class:`tabpfn.TabPFNClassifier`.

    Extends the TabPFN classifier with the hyperparameter handling of the Mother
    framework and dynamic tuning using Optuna (``softmax_temperature`` and
    ``average_before_softmax``). TabPFN does not train a model on your data:
    ``fit`` stores the data as the context and predictions read it in a forward
    pass of a pretrained network. The wrapper keeps its parameters in a store (see
    ``get_params``) and refuses to change them after ``fit``.

    Mother changes these defaults: if no ``model_path`` is given, the V2 weights
    of TabPFN are used (the commercially licensed version), ``softmax_temperature``
    is 1, ``ignore_pretraining_limits`` is ``False`` and ``balance_probabilities``
    is ``True``. The constructor sets ``balance_probabilities`` to ``True`` even if
    the caller passes another value. ``set_params`` can change it before ``fit``.

    Args:
        **kwargs: Any keyword argument accepted by :class:`tabpfn.TabPFNClassifier`.

    Example:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from mother.ml.models.m_tabpfn import TabPFNClassifierMother
        >>> X = pd.DataFrame(np.random.rand(100, 10))
        >>> y = pd.Series(np.random.randint(0, 2, 100))
        >>> classifier = TabPFNClassifierMother()  # doctest: +SKIP
        >>> classifier.fit(X, y)  # doctest: +SKIP
        >>> probabilities = classifier.predict_proba(X.iloc[:5])  # doctest: +SKIP
    """

    def __init__(self, **kwargs):
        """Initialise the classifier with Mother defaults merged with the user kwargs.

        If ``model_path`` is not given, the V2 weights are used. The values of
        ``default_parameters`` are added for keys the caller did not give, and
        ``balance_probabilities`` is set to ``True`` in any case. After the TabPFN
        constructor has run, all instance attributes are copied into the parameter
        store ``_init_params``.

        Args:
            **kwargs: Parameters of :class:`tabpfn.TabPFNClassifier`.
        """
        _TabPFNHyperParams.__init__(self)

        # Default to commercially-licensed V2 model weights.
        # Following the official recommendation:
        #   TabPFNClassifier.create_default_for_version(ModelVersion.V2)
        if "model_path" not in kwargs:
            kwargs["model_path"] = TabPFNClassifier.create_default_for_version(ModelVersion.V2).model_path

        for key, val in self.default_parameters().items():
            if key not in list(kwargs):
                kwargs[key] = val

        # set balance_probabilities=True by defalut
        kwargs["balance_probabilities"] = True

        super().__init__(**kwargs)

        # set up the initial parameters for optuna optimisation
        non_optimised_params: list[str] = ["_init_params", "_is_fitted"]
        for k, v in self.__dict__.items():
            if k not in non_optimised_params:
                self._init_params[k] = v

    def default_parameters(self, prefix: str = "") -> dict:
        """Return the default parameters of the Mother wrapper.

        Args:
            prefix: Optional prefix prepended to every key (for pipeline usage).

        Returns:
            Dict with ``softmax_temperature`` (1), ``ignore_pretraining_limits``
            (``False``) and ``balance_probabilities`` (``True``), with prefixed keys.
        """
        return utils.add_prefix_to_dict_keys(
            {
                "softmax_temperature": 1,
                "ignore_pretraining_limits": False,
                "balance_probabilities": True,
            },
            prefix=prefix,
        )

    def get_params(self, deep=True) -> dict:
        """Return the parameters of the model from the Mother store.

        The store holds the constructor values of TabPFN as they were after
        initialisation. Returning it lets ``sklearn.base.clone`` and the Mother tuner
        rebuild an unfitted copy.

        Args:
            deep: Ignored; kept for sklearn API compatibility.

        Returns:
            The parameter store itself (not a copy), with the parameter names and
            current values.
        """
        return self._init_params

    def set_params(self, **params) -> "TabPFNClassifierMother":
        """Set new values for parameters. This is only possible before ``fit``.

        Known parameters are updated in the Mother store, and all parameters are passed
        to ``TabPFNClassifier.set_params``.

        After ``fit`` the parameters cannot be changed: an error is logged and the
        estimator is returned without any change.

        Args:
            **params: Parameter names and their new values.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If a name is not a parameter of the model (raised by
                scikit-learn's ``set_params``).
        """
        if self._is_fitted:
            module_logger.error("The model is already fitted. You cannot change the parameters in the fitted model.")
            return self

        for key, value in iteritems(params):
            if key in self._init_params.keys():
                self._init_params[key] = value

        # super class
        super().set_params(**params)

        return self

    def fit(self, X: pd.DataFrame, y: Optional[Union[np.ndarray, pd.Series]]) -> "TabPFNClassifierMother":
        """Fit the model to the given data.

        The input is validated. If it exceeds the pretraining limits of TabPFN,
        ``ignore_pretraining_limits`` is turned on with a warning. Sets
        ``_is_fitted=True`` to block further parameter modification via ``set_params``.

        Args:
            X: Features of shape ``(n_samples, n_features)``. A list is converted to
                a single-column array with a warning.
            y: Class labels of shape ``(n_samples,)``. A list is converted to an
                array with a warning.

        Returns:
            The fitted classifier.

        Raises:
            TypeError: If ``X`` or ``y`` has no ``shape``.
            ValueError: If ``X`` or ``y`` is empty or invalid.
        """
        if isinstance(X, list):
            X = np.array(X).reshape(-1, 1)
            module_logger.warning(f"X is given as list type. It is converted  into np.array with a shape of {X.shape}.")
        if isinstance(y, list):
            y = np.array(y)
            module_logger.warning(f"y is given as list type. It is converted  into np.array with a shape of {y.shape}.")

        self._check_input_type(X, y)
        self._check_input_shape(X.shape)

        # fit the TabPFNClassifier model
        self._is_fitted = True
        super().fit(X, y)

        return self


class TabPFNEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Transformer that extracts TabPFN embeddings using a k-fold approach for training data.

    Uses k-fold cross-validation to generate out-of-fold embeddings for training data to avoid data leakage.
    Uses a single model trained on all data to generate embeddings for new data.

    Args:
        model_type: ``"classification"`` (default) or ``"regression"``. It selects
            :class:`TabPFNClassifierMother` or :class:`TabPFNRegressorMother` for the
            models Mother fits. With a pre-fitted ``model`` it is not used to choose
            the model, but ``only_best_embeddings=True`` still uses it to score the
            embeddings (silhouette score for ``"classification"``, out-of-bag R2 of a
            random forest for ``"regression"``).
        device: Device to run the TabPFN model on (``"cpu"``, the default, or
            ``"cuda"``). Only applied when Mother fits a new model; ignored when a
            pre-fitted ``model`` is supplied (see ``model`` below).
        n_folds: Number of folds for cross-validation when generating training
            embeddings. Default 5.
        use_kfold: Whether to use k-fold strategy for training embeddings. Default
            ``True``. If ``False``, one model is fitted on all data and the
            training embeddings come from that model (so they are not out of fold).
            This is also the fallback, with a warning, if there are fewer samples
            than ``n_folds``.
        random_state: Random state for k-fold splitting. Default ``None``. If it is
            not ``None``, the constructor also seeds the global random number
            generators of Python, NumPy and torch.
        embedding_column_name: Name of the column containing the embedding vectors
            in the output DataFrame. When ``return_separate_columns=True``, used as
            the prefix for column names. Default ``"tabpfnembedding"``.
        return_separate_columns: If ``True`` (default), returns each embedding
            dimension as a separate column. If ``False``, returns embeddings as
            vectors in a single column.
        model: A pre-fitted TabPFN model instance, or ``None`` (default). If
            provided, this model will be used instead of fitting a new one, and the
            k-fold scheme will be skipped for training data (so ``use_kfold`` must be
            ``False``). The model's existing device placement is used as-is;
            ``device`` is not applied to it, so make sure the model is already on
            the device you want before passing it in. Its ``use_autocast_`` flag is
            temporarily forced to ``False`` for the duration of each
            ``get_embeddings()`` call (some torch/tabpfn builds can't convert
            bfloat16-autocast output to numpy on CPU) and restored to its original
            value immediately afterward, so the model itself is left unchanged.
        ignore_pretraining_limits: When ``True`` (default), bypasses TabPFN's
            restriction on the number of features (default 500) for the models
            Mother fits. Set to ``False`` to enforce the pretraining limits.
        **kwargs: Additional parameters passed to :class:`TabPFNClassifierMother` or
            :class:`TabPFNRegressorMother` for the models Mother fits.
            ``inference_precision`` is always set to ``torch.float32`` for them.

    Attributes:
        model (TabPFNClassifierMother or TabPFNRegressorMother or None): The model
            used to embed new data. Set by ``fit`` unless a model was given.
        pre_fitted (bool): ``True`` if a pre-fitted ``model`` was given.
        input_features_ (list of str or None): Column names seen during ``fit``.
            ``None`` when ``X`` was not a DataFrame.
        train_embeddings_ (numpy.ndarray): Embeddings of the training rows, of shape
            ``(n_samples, embedding_dim)``. Out of fold when k-fold was used.
        train_index_ (pandas.Index or None): Index of the training DataFrame.
        best_estimator_idx (int or None): Index of the ensemble member whose
            embeddings were kept when ``fit`` ran with ``only_best_embeddings=True``,
            otherwise ``None``. Only set if TabPFN returned one embedding per
            ensemble member.
    """

    def __init__(
        self,
        model_type: Literal["classification", "regression"] = "classification",
        device: str = "cpu",
        n_folds: int = 5,
        use_kfold: bool = True,
        random_state: Optional[int] = None,
        embedding_column_name: str = "tabpfnembedding",
        return_separate_columns: bool = True,
        model: Optional[Union[TabPFNClassifierMother, TabPFNRegressorMother]] = None,
        ignore_pretraining_limits: bool = True,
        **kwargs: Any,
    ):
        """Store the parameters and check that they are consistent.

        See the class docstring for the meaning of each parameter. If ``random_state``
        is not ``None``, the random number generators of Python, NumPy and torch are
        seeded here.

        Args:
            model_type: ``"classification"`` or ``"regression"``.
            device: Device for the models Mother fits.
            n_folds: Number of folds for the out-of-fold training embeddings.
            use_kfold: Whether to compute the training embeddings out of fold.
            random_state: Seed for the k-fold splitting and the global generators.
            embedding_column_name: Name or prefix of the output columns.
            return_separate_columns: One column per dimension (``True``) or one column
                of vectors (``False``).
            model: A pre-fitted TabPFN model, or ``None``.
            ignore_pretraining_limits: Passed to the models Mother fits.
            **kwargs: Extra parameters for the models Mother fits.

        Raises:
            ValueError: If a pre-fitted ``model`` is given together with
                ``use_kfold=True``.
        """
        self.model_type: Literal["classification", "regression"] = model_type
        self.device: str = device
        self.n_folds: int = n_folds
        self.use_kfold: bool = use_kfold
        self.random_state: Optional[int] = random_state
        self.embedding_column_name: str = embedding_column_name

        # TabPFNMother model and model parameters
        self.return_separate_columns: bool = return_separate_columns
        self.ignore_pretraining_limits: bool = ignore_pretraining_limits
        self.kwargs: Dict[str, Any] = kwargs
        self.model: Optional[Union[TabPFNClassifierMother, TabPFNRegressorMother]] = model
        # otherwise, the model will be fitted every time new data is given
        self.pre_fitted = self.model is not None

        # For embeddings
        self.input_features_: Optional[List[str]] = None
        self.train_embeddings_: Optional[np.ndarray] = None
        self.train_index_: Optional[pd.Index] = None
        self._embedding_dim: Optional[int] = None

        if self.pre_fitted and self.use_kfold:
            raise ValueError(
                """Cannot use k-fold fitting when a pre-trained model is already given.
                Please set either use_kfold=False or model=None."""
            )

        # set random state
        if self.random_state is not None:
            self._set_random_state()

    def _set_random_state(self) -> None:
        """Seed the global random number generators with ``random_state``.

        Seeds ``random``, ``torch`` and ``numpy``. This changes global state.
        """
        random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

    @staticmethod
    def _get_embeddings_with_safe_precision(
        model: Union[TabPFNClassifierMother, TabPFNRegressorMother], X_array: np.ndarray
    ) -> np.ndarray:
        """Get the embeddings of ``X_array`` with autocast switched off for the call.

        Some torch/tabpfn builds cannot convert the output of bfloat16 autocast to
        NumPy on CPU. The ``use_autocast_`` flag of the model is forced to ``False``
        while ``get_embeddings`` runs and restored afterwards, also if it raises.

        Args:
            model: A fitted TabPFN model.
            X_array: Samples to embed, of shape ``(n_samples, n_features)``.

        Returns:
            The result of ``model.get_embeddings``: an array of shape
            ``(n_estimators, n_samples, embedding_dim)`` for an ensemble.

        Raises:
            AssertionError: If the model has no ``use_autocast_`` attribute, which
                means it has not been fitted.
        """
        # `use_autocast_` only exists once `determine_precision` has run at fit time, so
        # an unfitted model would otherwise fail with a confusing AttributeError deep
        # inside `get_embeddings`.
        assert hasattr(model, "use_autocast_"), (
            "Model must be fitted (missing `use_autocast_`) before extracting embeddings."
        )

        # `get_embeddings` reads `model.use_autocast_`, which `determine_precision` fixes
        # once at fit time -- mutating `model.inference_precision` afterward (the previous
        # approach here) has no effect on an already-fitted model. Some torch/tabpfn builds
        # can't convert bfloat16-autocast output to numpy on CPU (TypeError: Got unsupported
        # ScalarType BFloat16), so force autocast off for the call only, then restore it.
        original_autocast = model.use_autocast_
        model.use_autocast_ = False
        try:
            return model.get_embeddings(X_array)
        finally:
            model.use_autocast_ = original_autocast

    def _get_best_embeddings(
        self,
        embeddings: np.ndarray,
        y: Optional[Union[np.ndarray, pd.Series]],
    ) -> Tuple[np.ndarray, np.intp]:
        """Select the best ensemble member and return its embeddings.

        Every member is scored. For classification the score is the silhouette
        score of its embeddings with respect to ``y``. For regression it is the
        out-of-bag R2 of a random forest fitted on its embeddings. The member with
        the highest score is kept.

        Args:
            embeddings: Array of shape ``(n_estimators, n_samples, embedding_dim)``.
            y: Target values of shape ``(n_samples,)``.

        Returns:
            Tuple of the embeddings of the best member, of shape
            ``(n_samples, embedding_dim)``, and the index of that member.

        Raises:
            ValueError: If ``embeddings`` does not have three dimensions.
        """
        if len(embeddings.shape) != 3:
            raise ValueError(
                "The input embedding must have three dimensions (n_estimators, n_samples, dim_embedding_space)"
            )

        # evaluate each embedding space
        ensemble_scores: List[float]
        if self.model_type == "classification":
            # calculate the shilouette score to find the best embedding space
            ensemble_scores = [
                silhouette_score(embeddings[i, :, :], y, random_state=self.random_state)
                for i in range(embeddings.shape[0])
            ]
        else:
            # calculate the out-of-bag (R2) score for regression
            regressor = RandomForestRegressor(oob_score=True, random_state=self.random_state)
            ensemble_scores = list()
            for i in range(embeddings.shape[0]):
                cloned_regressor = clone(regressor)
                cloned_regressor.fit(embeddings[i, :, :], y)
                ensemble_scores.append(np.mean(cloned_regressor.oob_score_))

        best_idx: np.intp = np.argmax(np.array(ensemble_scores))
        return embeddings[best_idx, :, :], best_idx

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[Union[np.ndarray, pd.Series]] = None,
        only_best_embeddings: bool = False,
    ):
        """Fit the TabPFN model to the training data and generate TabPFN embeddings.

        Uses k-fold cross-validation to generate out-of-fold embeddings for training data,
        or fits a single model if ``use_kfold=False`` or if there are fewer samples than
        ``n_folds``. With a pre-fitted model, nothing is fitted and the training
        embeddings come from that model.

        When TabPFN returns one embedding matrix per ensemble member, they are
        concatenated along the feature axis, or only the best member is kept if
        ``only_best_embeddings=True``.

        Args:
            X: Training data of shape ``(n_samples, n_features)``. It is converted to
                ``float32``.
            y: Target values of shape ``(n_samples,)``. Required, even though it is
                optional in the signature.
            groups: Group labels of shape ``(n_samples,)`` for group-based
                cross-validation. When groups are given, classification models perform
                StratifiedGroupKFold whereas regression models perform GroupKFold.
            only_best_embeddings: If ``True``, selects the best embedding space from
                multiple ensembles (see :meth:`_get_best_embeddings`). When
                ``use_kfold=True`` the best estimator index is determined from the
                out-of-fold embeddings of the fold models, then reused for the
                full-data model stored in ``self.model``. This is an approximation:
                estimator ranking may differ slightly between fold models and the
                full-data model. The index is stored in ``best_estimator_idx``.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If ``y`` is ``None``, if ``model_type`` is invalid, or if
                there are too few groups for the cross-validation.
        """
        # Store feature names if input is DataFrame
        is_dataframe: bool = isinstance(X, pd.DataFrame)
        self.train_index_ = X.index if is_dataframe else None

        if is_dataframe:
            self.input_features_ = X.columns.tolist()
            X_array: np.ndarray = X.to_numpy(dtype=np.float32)
        else:
            self.input_features_ = None
            X_array = np.asarray(X, dtype=np.float32)

        if y is None:
            raise ValueError("TabPFN requires target values for fitting when no prefitted_model is provided.")

        # Convert y to numpy array if it's a pandas Series
        y_array: np.ndarray = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)

        # Convert groups to numpy array if it's a pandas Series
        if groups is not None and isinstance(groups, pd.Series):
            groups_array: np.ndarray = groups.values
        else:
            groups_array: Optional[np.ndarray] = groups

        # If we were provided a prefitted model, use it directly
        if self.pre_fitted:
            module_logger.info(
                "A pre-fitted model has been given. The new data will not be used for fitting the model."
            )
            assert self.model is not None
            self.train_embeddings_ = self._get_embeddings_with_safe_precision(self.model, X_array)
            self._embedding_dim = self.train_embeddings_.shape[1]
        else:
            # Otherwise, follow the original fitting process

            # Select appropriate TabPFN model based on task
            if self.model_type == "classification":
                model_class: Type[Union[TabPFNClassifierMother, TabPFNRegressorMother]] = TabPFNClassifierMother
            elif self.model_type == "regression":
                model_class: Type[Union[TabPFNClassifierMother, TabPFNRegressorMother]] = TabPFNRegressorMother
            else:
                raise ValueError(f"Invalid task: {self.model_type}. Use 'classification' or 'regression'.")

            # Generate k-fold embeddings for training data if requested
            if self.use_kfold and (X_array.shape[0] >= self.n_folds):
                logging.info(f"Run K-fold to fit the model and obtain the embeddings with K={self.n_folds}")

                fold_iterator: Iterator[Tuple[np.ndarray, np.ndarray]]
                # Select CV strategy based on task and whether groups are provided
                if self.model_type == "classification":
                    if groups_array is not None:
                        # Use StratifiedGroupKFold for classification with groups
                        n_splits: int = min(self.n_folds, len(np.unique(groups_array)))
                        kf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                        fold_iterator = kf.split(X_array, y_array, groups=groups_array)
                    else:
                        # Use StratifiedKFold for classification without groups
                        kf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
                        fold_iterator = kf.split(X_array, y_array)
                else:  # regression
                    if groups_array is not None:
                        # Use GroupKFold for regression with groups
                        n_splits: int = min(self.n_folds, len(np.unique(groups_array)))
                        kf = GroupKFold(n_splits=n_splits)
                        fold_iterator = kf.split(X_array, y_array, groups=groups_array)
                    else:
                        # Use regular KFold for regression without groups
                        n_splits = self.n_folds
                        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                        fold_iterator: Iterator[Tuple[np.ndarray, np.ndarray]] = kf.split(X_array)

                # initialise the array to save embeddings
                embedding_chunks: List[Tuple[int, np.ndarray]] = []

                for train_idx, val_idx in fold_iterator:
                    # Train TabPFN model on training fold
                    fold_model: Union[TabPFNClassifierMother, TabPFNRegressorMother] = model_class(
                        device=self.device,
                        ignore_pretraining_limits=self.ignore_pretraining_limits,
                        **{**self.kwargs, "inference_precision": torch.float32},
                    )
                    fold_model.fit(X_array[train_idx], y_array[train_idx])

                    # Generate embeddings for validation fold
                    val_embeddings: np.ndarray = fold_model.get_embeddings(X_array[val_idx])

                    # Store embeddings with their original indices
                    for i, sample_idx in zip(val_idx, range(val_embeddings.shape[1])):
                        embedding_chunks.append((int(i), val_embeddings[:, sample_idx, :]))

                # Sort by original indices and extract embeddings
                embedding_chunks.sort(key=lambda x: x[0])
                self.train_embeddings_ = np.concatenate(
                    [np.expand_dims(emb, axis=1) for _, emb in embedding_chunks], axis=1
                )

                # Train a full-data model so transform() can embed unseen samples later.
                self.model = model_class(
                    device=self.device,
                    ignore_pretraining_limits=self.ignore_pretraining_limits,
                    **{**self.kwargs, "inference_precision": torch.float32},
                )
                self.model.fit(X_array, y_array)

            else:
                # Train main model on all data for transform of new data
                self.model = model_class(
                    device=self.device,
                    ignore_pretraining_limits=self.ignore_pretraining_limits,
                    **{**self.kwargs, "inference_precision": torch.float32},
                )
                self.model.fit(X_array, y_array)

                if self.use_kfold:
                    module_logger.warning(
                        f"Number of samples ({X_array.shape[0]}) is less than n_folds ({self.n_folds}). "
                        "Using main model embeddings for training data without K-Fold."
                    )

                # Store main model embeddings for training data
                self.train_embeddings_ = self.model.get_embeddings(X_array)

        # Collapse feature vectors from different estimators (3D -> 2D) (avg)
        # So each sample gets 1D feature vecture
        if len(self.train_embeddings_.shape) == 3:
            if only_best_embeddings:
                self.train_embeddings_, self.best_estimator_idx = self._get_best_embeddings(
                    self.train_embeddings_, y_array
                )
            else:
                self.train_embeddings_ = np.concatenate(self.train_embeddings_, axis=1)  # concat along the sample axis
                self.best_estimator_idx = None

        self._embedding_dim = self.train_embeddings_.shape[1]
        return self

    def transform(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        only_best_embeddings: bool = False,
    ) -> pd.DataFrame:
        """Transform new data into TabPFN embeddings using the fitted model.

        The embeddings come from the model trained on all training data. For the
        training rows themselves use :meth:`fit_transform`, which returns the
        out-of-fold embeddings.

        Args:
            X: Input data of shape ``(n_samples, n_features)``. It must be a
                DataFrame, because its index is used for the output. If the
                transformer was fitted on a DataFrame, it must contain the same
                columns, which are used in the order seen in ``fit``.
            only_best_embeddings: If ``True``, use only the embeddings of the best
                ensemble member found in ``fit`` (``best_estimator_idx``). Default
                ``False``, which concatenates the members.

        Returns:
            DataFrame with the embeddings of each sample and the index of ``X``. With
            ``return_separate_columns=True`` it has one column per dimension, named
            ``{embedding_column_name}_{i}``, otherwise one column of vectors.

        Raises:
            ValueError: If the transformer has not been fitted, or if features seen in
                ``fit`` are missing from ``X``.
            AttributeError: If ``only_best_embeddings=True`` but ``fit`` did not select
                a best member.
        """
        if self.model is None:
            raise ValueError("Transformer hasn't been fitted. Call 'fit' first or provide a pre-fitted model.")

        index = X.index
        if self.input_features_ is not None:
            # Ensure the DataFrame has the same columns as the training data
            if not all(feature in X.columns for feature in self.input_features_):
                missing_features: set = set(self.input_features_) - set(X.columns)
                raise ValueError(f"Features {missing_features} used for training are missing")
            # Use the same column order as during training
            X_array: np.ndarray = X[self.input_features_].to_numpy(dtype=np.float32)
        else:
            X_array = np.asarray(X, dtype=np.float32)

        # Get embeddings for new data using the main model
        embeddings = self._get_embeddings_with_safe_precision(self.model, X_array)
        # collapse the additional column caused by estimators (avg)
        if len(embeddings.shape) == 3:
            if only_best_embeddings:
                if self.best_estimator_idx is None:
                    raise AttributeError(
                        "best_estimator_idx is None."
                        "It seems to be the model was not fitted with only_best_embeddings=True"
                    )
                embeddings = embeddings[self.best_estimator_idx, :, :]
            else:
                embeddings = np.concatenate(embeddings, axis=1)

        # Create output DataFrame based on return_separate_columns setting
        if self.return_separate_columns:
            # Create DataFrame with separate columns
            column_names: list[str] = [f"{self.embedding_column_name}_{i}" for i in range(embeddings.shape[1])]
            if index is not None:
                df: pd.DataFrame = pd.DataFrame(embeddings, columns=column_names, index=index)
            else:
                df = pd.DataFrame(embeddings, columns=column_names)
        else:
            # Create a DataFrame with a single column containing the embedding vectors
            if index is not None:
                df = pd.DataFrame({self.embedding_column_name: list(embeddings)}, index=index)
            else:
                df = pd.DataFrame({self.embedding_column_name: list(embeddings)})

        return df

    def fit_transform(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[Union[np.ndarray, pd.Series]] = None,
        only_best_embeddings: bool = False,
    ) -> pd.DataFrame:
        """Fit the transformer and transform the training data in one step.

        Efficiently computes and returns TabPFN embeddings for the training data
        (out of fold when k-fold was used).

        Args:
            X: Training data of shape ``(n_samples, n_features)``.
            y: Target values of shape ``(n_samples,)``. Required.
            groups: Group labels of shape ``(n_samples,)`` for group-based
                cross-validation. When groups are given, classification models
                perform StratifiedGroupKFold whereas regression models perform
                GroupKFold.
            only_best_embeddings: If ``True``, selects the best embedding space from
                multiple ensembles. See :meth:`fit`.

        Returns:
            DataFrame with the training embeddings and, if ``X`` was a DataFrame, its
            index. The layout follows ``return_separate_columns`` as in
            :meth:`transform`.

        Raises:
            ValueError: If ``y`` is ``None``, if ``model_type`` is invalid, or if
                there are too few groups for the cross-validation.
        """

        self.fit(X, y, groups, only_best_embeddings)

        # Create output DataFrame based on return_separate_columns setting
        if self.return_separate_columns:
            column_names: list[str] = [
                f"{self.embedding_column_name}_{i}" for i in range(self.train_embeddings_.shape[1])
            ]
            # Create DataFrame with separate columns
            if self.train_index_ is not None:
                df: pd.DataFrame = pd.DataFrame(self.train_embeddings_, columns=column_names, index=self.train_index_)
            else:
                df = pd.DataFrame(self.train_embeddings_, columns=column_names)
        else:
            # Create a DataFrame with a single column containing the embedding vectors
            if self.train_index_ is not None:
                df = pd.DataFrame(
                    {self.embedding_column_name: list(self.train_embeddings_)},
                    index=self.train_index_,
                )
            else:
                df = pd.DataFrame({self.embedding_column_name: list(self.train_embeddings_)})
        return df

    def get_feature_names_out(self) -> np.ndarray:
        """Get output feature names for the TabPFN embeddings.

        Returns:
            Array of str with the column names matching the output of
            :meth:`transform`: ``{embedding_column_name}_{i}`` for every embedding
            dimension if ``return_separate_columns=True``, otherwise the single
            ``embedding_column_name``.

        Raises:
            ValueError: If the transformer has not been fitted.
        """
        if self.model is None:
            raise ValueError("Transformer hasn't been fitted. Call 'fit' first or provide a pre-fitted model.")

        if self.return_separate_columns:
            # Return separate column names for each embedding dimension
            feature_names: List[str] = [
                f"{self.embedding_column_name}_{i}" for i in range(cast(int, self._embedding_dim))
            ]

            return np.array(feature_names)
        else:
            # Return a single column name
            return np.array([self.embedding_column_name])
