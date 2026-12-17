"""Mother estimators for TabM, trained with skorch.

TabM is a tabular deep-learning model from Yandex Research: one MLP backbone whose weights are
mostly shared by ``k`` ensemble members, so that the members are trained together and give a
prediction and a measure of their disagreement in one pass. The network itself lives in
:mod:`mother.ml.models.tabm_network`; the training losses in :mod:`mother.ml.models.tabm_losses`.
This module wraps the network as scikit-learn estimators that follow the Mother pipeline interface
and are trained with skorch.

The module provides:

- :class:`TabMRegressorMother`: single- or multitarget regression.
- :class:`TabMClassifierMother`: single-target binary or multiclass classification and multitarget
  binary classification.

Missing target labels are masked during training in both estimators; input features must not be
missing.

Both classes share the same preprocessing (numeric scaling, one-hot encoding of categorical
columns, optional numerical embeddings), expose ensemble-based uncertainty through
``predict_uncertainty``, and define the search space and the default and starting parameters that
MotherTuner uses (``get_hyperparameter_space``, ``default_parameters`` and
``additional_default_parameters``). The estimators require the optional ``tabm`` extra (PyTorch and
skorch); without it, importing this module raises an
:class:`~mother.errors.ExtrasDependencyImportError`.

Example:
    >>> import numpy as np
    >>> import pandas as pd
    >>> from mother.ml.models.m_tabm import TabMRegressorMother
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    >>> y = X["a"] + 0.1 * rng.normal(size=60)
    >>> model = TabMRegressorMother(k=4, d_block=32, max_epochs=5)  # doctest: +SKIP
    >>> model.fit(X, y).predict(X).shape  # doctest: +SKIP
    (60,)
"""

import logging
import threading
from typing import Any, Literal, Sequence, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from optuna.trial import Trial
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import (
    LabelEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    StandardScaler,
)
from sklearn.utils import Tags
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, column_or_1d, validate_data

import mother.ml.properties as props
from mother.errors import ExtrasDependencyImportError
from mother.ml.core import AbstractMotherPipeline

try:
    import torch
    from skorch import NeuralNet
    from torch import Tensor
except ImportError as error:
    raise ExtrasDependencyImportError("tabm", error) from error

from mother.ml.models.tabm_losses import (
    CustomLoss,
    EnsembleLoss,
    focal_alpha_from_strength,
)
from mother.ml.models.tabm_network import Model, make_parameter_groups
from mother.ml.models.tabm_utils import compute_bins


def _optimization_uncertainty(frame: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return knowledge uncertainty as one float per row.

    Several targets collapse to the maximum across tasks, matching the score
    the other Mother models return for active learning.
    """
    columns = [
        name for name in frame.columns if name == "knowledge_uncertainty" or name.endswith("_knowledge_uncertainty")
    ]
    scores = frame.loc[:, columns].to_numpy(dtype=float)
    if scores.ndim == 1:
        return scores
    return scores.max(axis=1)


Features: TypeAlias = pd.DataFrame | npt.NDArray[Any]
module_logger = logging.getLogger(__name__)
# Skorch draws weight initialization, dropout masks, and batch shuffling from torch's
# process-global generators. Seeded fits reset and restore those generators, so fits
# running in parallel threads (e.g. joblib's threading backend) must not overlap.
_TORCH_RNG_LOCK = threading.Lock()
_EMBEDDING_TYPES = ("linear", "linear_relu", "periodic", "pwl")
# Lower end of the tuned epoch range; fewer epochs badly undertrain all but the smallest datasets.
_MIN_TUNED_MAX_EPOCHS = 10
# Sergazinov et al., arXiv:2609.16309, Table 11, train for 256 epochs and stop after
# 16 epochs without improvement, so their learning-rate ceiling is 1e-3. Early
# stopping is not available yet. pytabkit samples learning rates up to 3e-3 and the
# TabM repository up to 5e-3 (https://github.com/yandex-research/tabm); both use
# 0.002 as the default rate. The interval keeps the paper's floor and the
# repository's ceiling, so those defaults and ranges stay reachable. The width step
# is the one used for the MLP in the same appendix. pytabkit and the TabM starting
# configuration use width 512.
_PAPER_LEARNING_RATE = (3e-5, 1e-3)
_TABM_LEARNING_RATE = (1e-4, 5e-3)
_DEFAULT_LEARNING_RATE = 0.002
_DEFAULT_WIDTH = 512
_PAPER_WEIGHT_DECAY = (1e-4, 1e-1)
# pytabkit trains with no weight decay. The TabM repository's AdamW default is 3e-4,
# which stays inside the logarithmic range and is enqueued as an extra starting trial.
_DEFAULT_WEIGHT_DECAY = 0.0
_TABM_WEIGHT_DECAY = 3e-4
# Table 11 uses 2 to 4 blocks. The TabM paper and repository search 1 to 5
# (1 to 4 with piecewise-linear embeddings). pytabkit's default space includes
# 1 and its TabArena space includes 5, so the tuned interval is their union.
_MIN_TUNED_BLOCKS = 1
_MAX_TUNED_BLOCKS = 5
_MIN_TUNED_WIDTH = 64
_MAX_TUNED_WIDTH = 1024
_WIDTH_STEP = 16
_MIN_EMBEDDING_DIM = 8
_MAX_EMBEDDING_DIM = 32
_EMBEDDING_DIM_STEP = 4
_MIN_PWL_BINS = 2
_MAX_PWL_BINS = 128
_MIN_FOCAL_GAMMA = 0.5
_MAX_FOCAL_GAMMA = 3.0
_EMBEDDING_DEFAULTS = {
    "d_embedding": 16,
    "num_emb_n_bins": 48,
    "num_emb_n_frequencies": 48,
    "num_emb_frequency_init_scale": 0.01,
    "num_emb_activation": True,
}


def _bounds_including(low: float, high: float, included: float) -> tuple[float, float]:
    """Widen a published interval so Mother's default trial stays inside it."""
    return min(low, included), max(high, included)


def _compute_bins_allowing_constant_columns(x_num: npt.NDArray[np.float32], n_bins: int) -> list[Tensor]:
    """Compute PWL bin edges, giving constant columns the fixed edges ``[c, c + 1, c + 2]``.

    ``compute_bins`` rejects constant columns, which are common in tabular data (for example a fingerprint bit
    that is never set in a training fold). With fixed edges starting at ``c``, such a column encodes to zeros on the
    training data, carrying no information, and new values are encoded by their distance from ``c``. Two bins
    rather than one, because the encoder warns about every single-bin feature each time the network is built.
    """
    values = torch.from_numpy(x_num)
    constant = (values == values[0]).all(dim=0)
    varying = torch.nonzero(~constant).flatten()
    varying_bins = iter(compute_bins(values[:, varying], n_bins=n_bins) if len(varying) else [])
    offsets = torch.tensor([0.0, 1.0, 2.0], dtype=values.dtype)
    return [
        values[0, column] + offsets if constant[column] else next(varying_bins) for column in range(values.shape[1])
    ]


class _TabMNet(NeuralNet):
    """Skorch wrapper that configures TabM's grouped optimizer parameters."""

    def initialize_optimizer(self, triggered_directly: Any = None) -> "_TabMNet":
        """Create AdamW parameter groups during skorch initialization.

        TabM excludes biases and selected normalization/embedding parameters
        from weight decay. Skorch calls this hook after constructing the
        PyTorch module.
        """
        self.optimizer_ = self.optimizer(
            make_parameter_groups(self.module_),
            lr=self.lr,
            **self.get_params_for("optimizer"),
        )
        return self


class _BaseTabMMother(BaseEstimator, AbstractMotherPipeline):
    """Shared sklearn-style preprocessing and training for TabM estimators.

    Mother owns input validation, feature/target preprocessing, and
    model-specific dimension discovery. Skorch owns module initialization and
    the mini-batch training loop. The fitted skorch network is stored in
    ``net_``.
    """

    net_: _TabMNet

    def __init__(
        self,
        *,
        target_type: Literal["single_target", "multi_target"] = "single_target",
        model_type: props.ModelType | None = None,
        n_blocks: int | None = None,
        d_block: int = _DEFAULT_WIDTH,
        dropout: float = 0.1,
        k: int = 32,
        arch_type: Literal["tabm", "tabm-mini", "auto"] = "tabm",
        num_emb_type: Literal["none", "auto", "linear", "linear_relu", "periodic", "pwl"] = "none",
        d_embedding: int = 16,
        num_emb_n_bins: int = 48,
        num_emb_n_frequencies: int = 48,
        num_emb_frequency_init_scale: float = 0.01,
        num_emb_activation: bool = True,
        loss_function: Literal["mse", "mae", "logcosh", "huber", "tweedie", "cross_entropy", "focal"]
        | CustomLoss
        | None = None,
        tune_loss_function: bool = False,
        tweedie_variance_power: float = 1.5,
        huber_delta: float = 1.0,
        focal_alpha: float | None = None,
        focal_alpha_strength: float = -0.5,
        focal_gamma: float = 2.0,
        lr: float = 0.002,
        weight_decay: float = _DEFAULT_WEIGHT_DECAY,
        max_epochs: int = 100,
        tune_max_epochs: bool = True,
        batch_size: int = 256,
        cat_features: Sequence[str | int] | None = None,
        scale_features: bool = True,
        quantile_transform: bool = True,
        random_state: int = 42,
        device: str = "cpu",
        verbose: int = 0,
    ) -> None:
        """Configure a TabM estimator.

        Args:
            target_type: ``"single_target"`` (default) accepts one target.
                ``"multi_target"`` trains a shared network on target columns;
                classification requires two observed classes per column.
                A target vector is treated as a one-column matrix in
                multitarget mode, retaining multitarget output shapes.
                Both modes allow missing target labels, but not missing inputs.
            model_type: Task type, matching the other Mother estimators.
                Regressors accept ``"regression"``; classifiers accept
                ``"classification_binary"`` or ``"classification_multiclass"``.
                ``None`` (default) infers the task from the estimator class and
                training labels. ``"classification_binary"`` requires exactly
                two classes per task; ``"classification_multiclass"`` requires
                ``target_type="single_target"``.
            n_blocks: Number of blocks in the MLP backbone. ``None`` (default)
                follows pytabkit's depth heuristic: two blocks when PWL
                embeddings are active on numeric features, otherwise three.
                An explicit positive integer is used as given. MotherTuner
                searches depths from one to five regardless of this setting.
                The fitted depth is available as ``n_blocks_``.
            d_block: Width of each MLP block.
            dropout: Dropout rate used by the MLP backbone.
            k: Number of ensemble members. MotherTuner searches 16, 32 and 64;
                fewer members give clearly worse predictions and calibration.
            arch_type: Ensemble architecture. ``"tabm"`` (default) gives
                members their own small adjustments throughout the shared
                network. ``"tabm-mini"`` uses member-specific input adjustments
                and output heads with a shared backbone. ``"auto"`` lets
                MotherTuner compare both variants, starting with ``"tabm"``;
                direct fitting requires a specific variant. Explicit variants
                remain fixed during tuning. ``k`` controls member count for
                either variant.
            num_emb_type: Numerical input representation. ``"none"`` gives
                each numeric value directly to the network. The other options
                turn a value into learned signals: ``"linear"`` learns a
                separate rescaling and offset for each feature;
                ``"linear_relu"`` adds a threshold-like step that can treat
                lower and higher values differently; ``"periodic"`` uses
                repeating wave-like signals for cyclic patterns; and ``"pwl"``
                learns a representation across value intervals, which can
                capture different effects in different parts of a feature's
                range. These are alternative representations, not new data.
                ``"auto"`` lets MotherTuner compare no embedding and the four
                embedding types;
                choose a specific type for direct fitting.
            d_embedding: Embedding width per numeric feature when embeddings
                are enabled.
            num_emb_n_bins: Requested quantile-bin count for PWL embeddings.
            num_emb_n_frequencies: Number of learned frequencies per feature
                for periodic embeddings.
            num_emb_frequency_init_scale: Standard deviation used to initialize
                periodic embedding frequencies.
            num_emb_activation: Whether to apply ReLU after periodic
                embeddings.
            loss_function: Training loss, based on the losses MotherTuner
                searches for CatBoost. ``None`` (default) means "not chosen by
                the user": direct fitting uses ``"mse"`` for regression and
                ``"cross_entropy"`` for classification, and MotherTuner tunes
                the loss when ``tune_loss_function`` is true.
                Regressors also accept ``"mae"``, ``"logcosh"``, ``"huber"``,
                and ``"tweedie"``; Tweedie needs nonnegative targets with a
                positive value per task and predicts through a log link.
                Classifiers also accept ``"focal"`` for binary tasks.
                An explicit loss stays fixed during tuning, although the
                Tweedie power, Huber delta, or focal parameters are still
                tuned.
                A callable ``loss(predictions, targets)`` supplies a custom
                loss and is never tuned. It must return unreduced losses with
                the targets' shape, like PyTorch losses with
                ``reduction="none"``; Mother then masks missing labels,
                applies class weights, and averages over members and tasks.
                Regression and multitarget classification pass
                ``(rows, members, tasks)`` outputs and float targets, using
                standardized targets for regression. Custom regression
                outputs are treated as standardized predictions and mapped
                back with the target scaler, so the loss must compare them
                with targets directly (identity link); log-link losses such as
                Poisson are unsupported. Scale parameters such as Huber's
                ``delta`` are in target standard deviations. Single-target
                classification passes ``(rows * members, classes)`` logits and
                integer class targets. Use a module-level function or
                ``functools.partial`` so fitted models can be pickled.
            tune_loss_function: Whether MotherTuner tunes the loss. ``False``
                (default) keeps the loss and its parameters at their given
                values. With ``True`` and ``loss_function=None``, each trial
                picks a loss type from the task's losses (Tweedie and focal
                only when the data allow them) and then tunes that loss's own
                parameters. With ``True`` and an explicit loss, the loss type
                stays fixed and only its own parameters are tuned (Tweedie
                power, Huber delta, or focal alpha and gamma; MSE, MAE,
                log-cosh and cross-entropy have none). Custom callables are
                never tuned.
            tweedie_variance_power: Tweedie variance power, in (1, 2).
            huber_delta: Positive residual size, in target standard
                deviations, where Huber loss turns from quadratic to linear.
                Small values behave like MAE, large values like MSE.
            focal_alpha: Fixed focal weight of the positive class, in (0, 1),
                shared by all tasks; ``0.5`` weights both classes equally.
                ``None`` (default) derives a per-task alpha from
                ``focal_alpha_strength``.
            focal_alpha_strength: Used when ``focal_alpha`` is ``None``. Each
                task gets ``alpha = 0.5 + strength * (negative fraction -
                0.5)``: ``1`` is inverse class frequency, ``0`` equal
                weighting, and negative values down-weight the rare class.
                The default ``-0.5`` follows the focal loss paper, whose best
                setting with gamma 2 down-weighted its rare class (alpha
                0.25). In [-1, 1]; tuned together with ``focal_gamma``.
            focal_gamma: Positive focal loss exponent, shared by all tasks;
                larger values down-weight well-classified samples more
                strongly. Tuned when focal loss is used.
            lr: AdamW learning rate. MotherTuner searches a log range from
                3e-5 to 5e-3, which contains this default of 0.002, pytabkit's
                samples up to 3e-3, and the TabM repository's range. The
                agentic TabM range stops at 1e-3 because those runs use early
                stopping.
            weight_decay: AdamW weight decay for parameters not excluded by
                TabM's parameter-group rules. The default ``0`` is pytabkit's
                setting. MotherTuner can keep that or sample a log range from
                1e-4 to 0.1. The TabM repository's ``3e-4`` is an extra
                starting trial inside that range.
            max_epochs: Number of skorch training epochs. Training always
                runs all epochs; there is no early stopping. When
                ``tune_max_epochs`` is true, this is also the upper bound for
                MotherTuner, which then searches the epoch count between
                ``min(10, max_epochs)`` and ``max_epochs`` on a log scale, so
                ``max_epochs`` caps the runtime of every trial. The default
                first trial uses ``max_epochs``.
            tune_max_epochs: Whether MotherTuner tunes the epoch count up to
                ``max_epochs``. ``False`` keeps ``max_epochs`` fixed during
                tuning.
            batch_size: Number of samples per training mini-batch.
            cat_features: Categorical DataFrame column names or array column
                indices. All other columns are treated as numeric.
            scale_features: Preprocess numeric features with transforms
                fitted on the training data. ``False`` leaves them unchanged.
            quantile_transform: When ``scale_features`` is true, map each
                numeric feature to a normal distribution with sklearn's
                ``QuantileTransformer`` (default, as in the official TabM
                pipeline), which bounds heavy-tailed features and outliers.
                ``False`` standardizes to zero mean and unit variance
                instead.
            random_state: Seed used for model initialization and training.
            device: PyTorch device, such as ``"cpu"`` or ``"cuda"``.
            verbose: Verbosity level passed to skorch.
        """
        self.target_type = target_type
        self.model_type = model_type
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.k = k
        self.arch_type = arch_type
        self.num_emb_type = num_emb_type
        self.d_embedding = d_embedding
        self.num_emb_n_bins = num_emb_n_bins
        self.num_emb_n_frequencies = num_emb_n_frequencies
        self.num_emb_frequency_init_scale = num_emb_frequency_init_scale
        self.num_emb_activation = num_emb_activation
        self.loss_function = loss_function
        self.tune_loss_function = tune_loss_function
        self.tweedie_variance_power = tweedie_variance_power
        self.huber_delta = huber_delta
        self.focal_alpha = focal_alpha
        self.focal_alpha_strength = focal_alpha_strength
        self.focal_gamma = focal_gamma
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.tune_max_epochs = tune_max_epochs
        self.batch_size = batch_size
        self.cat_features = cat_features
        self.scale_features = scale_features
        self.quantile_transform = quantile_transform
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor parameters using sklearn's estimator convention.

        Args:
            deep: Whether nested estimator parameters should be included.

        Returns:
            Constructor parameters, optionally including nested parameters.
        """
        return super().get_params(deep=deep)

    def set_params(self, **params: Any) -> "_BaseTabMMother":
        """Update constructor parameters using sklearn's estimator convention.

        Args:
            **params: Parameter names and replacement values.

        Returns:
            This estimator, for chaining.
        """
        return super().set_params(**params)

    def __sklearn_tags__(self) -> Tags:
        """Return scikit-learn estimator tags that reflect ``target_type``.

        The target tags are adjusted so that scikit-learn sees a single-output estimator when
        ``target_type="single_target"`` and a multi-output estimator accepting two-dimensional
        labels when ``target_type="multi_target"``.

        Returns:
            The tags of the parent estimator with ``target_tags.multi_output``,
            ``target_tags.single_output`` and ``target_tags.two_d_labels`` set from ``target_type``.
        """
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = self.target_type == "multi_target"
        tags.target_tags.single_output = self.target_type == "single_target"
        tags.target_tags.two_d_labels = self.target_type == "multi_target"
        return tags

    def _validate_parameters(self) -> None:
        """Raise ``ValueError`` when a constructor parameter is unsupported."""
        if self.target_type not in ("single_target", "multi_target"):
            raise ValueError("target_type must be 'single_target' or 'multi_target'.")
        allowed_model_types = (
            ("classification_binary", "classification_multiclass")
            if isinstance(self, ClassifierMixin)
            else ("regression",)
        )
        if self.model_type is not None and self.model_type not in allowed_model_types:
            raise ValueError(
                f"model_type for {type(self).__name__} must be None or one of {allowed_model_types}, "
                f"got {self.model_type!r}."
            )
        if self.model_type == "classification_multiclass" and self.target_type == "multi_target":
            raise ValueError("TabM multitarget classification supports only binary tasks.")
        for name in (
            "n_blocks",
            "d_block",
            "k",
            "max_epochs",
            "batch_size",
            "d_embedding",
            "num_emb_n_frequencies",
        ):
            value = getattr(self, name)
            if name == "n_blocks" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.arch_type not in ("tabm", "tabm-mini", "auto"):
            raise ValueError("arch_type must be 'tabm', 'tabm-mini', or 'auto'.")
        if self.num_emb_type not in ("none", "auto", *_EMBEDDING_TYPES):
            raise ValueError(f"num_emb_type must be 'none', 'auto', or one of {_EMBEDDING_TYPES}.")
        if isinstance(self.num_emb_n_bins, bool) or not isinstance(self.num_emb_n_bins, int) or self.num_emb_n_bins < 2:
            raise ValueError("num_emb_n_bins must be an integer of at least 2.")
        if not np.isfinite(self.num_emb_frequency_init_scale) or self.num_emb_frequency_init_scale <= 0:
            raise ValueError("num_emb_frequency_init_scale must be positive and finite.")
        if not isinstance(self.num_emb_activation, bool):
            raise ValueError("num_emb_activation must be a boolean.")
        if not isinstance(self.scale_features, bool):
            raise ValueError("scale_features must be a boolean.")
        if not isinstance(self.tune_max_epochs, bool):
            raise ValueError("tune_max_epochs must be a boolean.")
        if not isinstance(self.quantile_transform, bool):
            raise ValueError("quantile_transform must be a boolean.")
        allowed_losses = self._task_losses()
        if (
            self.loss_function is not None
            and not callable(self.loss_function)
            and self.loss_function not in allowed_losses
        ):
            raise ValueError(
                f"loss_function for {type(self).__name__} must be None, a callable, or one of {allowed_losses}."
            )
        if not isinstance(self.tune_loss_function, bool):
            raise ValueError("tune_loss_function must be a boolean.")
        if not 1 < self.tweedie_variance_power < 2:
            raise ValueError("tweedie_variance_power must be in (1, 2).")
        if not np.isfinite(self.huber_delta) or self.huber_delta <= 0:
            raise ValueError("huber_delta must be positive and finite.")
        if self.focal_alpha is not None and (isinstance(self.focal_alpha, (bool, str)) or not 0 < self.focal_alpha < 1):
            raise ValueError("focal_alpha must be None or a number in (0, 1).")
        if isinstance(self.focal_alpha_strength, (bool, str)) or not -1 <= self.focal_alpha_strength <= 1:
            raise ValueError("focal_alpha_strength must be in [-1, 1].")
        if not np.isfinite(self.focal_gamma) or self.focal_gamma <= 0:
            raise ValueError("focal_gamma must be positive and finite.")
        if isinstance(self, ClassifierMixin) and self.auto_class_weights not in (
            "default",
            None,
            "Balanced",
            "SqrtBalanced",
            "None",
        ):
            raise ValueError("auto_class_weights must be 'default', None, 'Balanced', 'SqrtBalanced', or 'None'.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if not np.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be positive and finite.")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite.")

    def _fit_feature_scaler(self, numeric: npt.NDArray[np.float64]) -> StandardScaler | QuantileTransformer | None:
        """Fit the numeric preprocessing selected by ``scale_features`` and ``quantile_transform``."""
        if not self.scale_features:
            return None
        if not self.quantile_transform:
            return StandardScaler().fit(numeric)
        # Settings follow the official TabM pipeline: about 30 rows per quantile,
        # and tiny noise so ties in discrete features spread across quantiles.
        n_quantiles = min(max(min(len(numeric) // 30, 1000), 10), len(numeric))
        rng = np.random.default_rng(self.random_state)
        noise = rng.normal(0.0, 1e-5, numeric.shape) * np.where(numeric.std(axis=0) > 0, numeric.std(axis=0), 1.0)
        return QuantileTransformer(
            n_quantiles=n_quantiles, output_distribution="normal", subsample=10**9, random_state=self.random_state
        ).fit(numeric + noise)

    def _prepare_features(self, X: Features, *, fitting: bool) -> dict[str, npt.NDArray[Any]]:
        """Validate and encode features into the inputs expected by TabM.

        Numeric and categorical data are returned separately because the
        PyTorch module accepts them as distinct inputs. During fitting this
        method learns the feature schema and preprocessing; prediction reuses
        that fitted state.

        Args:
            X: Dense feature matrix or DataFrame.
            fitting: Reset and learn preprocessing state when true; otherwise
                validate against and reuse the fitted state.

        Returns:
            A mapping containing ``x_num`` and/or ``x_cat`` arrays.
        """
        values = validate_data(self, X, reset=fitting, dtype=None, ensure_all_finite=False)
        if fitting:
            self.categorical_indices_: list[int] = []
            for feature in self.cat_features if self.cat_features is not None else ():
                if isinstance(feature, str):
                    if not isinstance(X, pd.DataFrame) or feature not in X.columns:
                        raise ValueError(f"Categorical feature {feature!r} requires a matching DataFrame column.")
                    index = X.columns.get_loc(feature)
                    if not isinstance(index, int):
                        raise ValueError("Categorical column names must be unique.")
                elif isinstance(feature, int) and not isinstance(feature, bool) and 0 <= feature < values.shape[1]:
                    index = feature
                else:
                    raise ValueError(f"Invalid categorical feature: {feature!r}.")
                if index in self.categorical_indices_:
                    raise ValueError(f"Duplicate categorical feature: {feature!r}.")
                self.categorical_indices_.append(index)
            self.numeric_indices_ = [i for i in range(values.shape[1]) if i not in self.categorical_indices_]

        result: dict[str, npt.NDArray[Any]] = {}
        if self.numeric_indices_:
            numeric = np.asarray(values[:, self.numeric_indices_], dtype=np.float64)
            if not np.isfinite(numeric).all():
                raise ValueError("TabM numeric features must be finite; impute missing values before fitting.")
            if fitting:
                self.scaler_ = self._fit_feature_scaler(numeric)
            if self.scaler_ is not None:
                numeric = self.scaler_.transform(numeric)
            result["x_num"] = np.asarray(numeric, dtype=np.float32)

        if self.categorical_indices_:
            categorical = values[:, self.categorical_indices_]
            if pd.isna(categorical).any():
                raise ValueError("TabM categorical features must be nonmissing; impute them before fitting.")
            if fitting:
                self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.int64)
                self.encoder_.fit(categorical)
                self.cat_cardinalities_ = [len(categories) for categories in self.encoder_.categories_]
            encoded = self.encoder_.transform(categorical)
            for index, cardinality in enumerate(self.cat_cardinalities_):
                encoded[encoded[:, index] == -1, index] = cardinality
            result["x_cat"] = np.asarray(encoded, dtype=np.int64)
        elif fitting:
            self.cat_cardinalities_ = []
        return result

    def fit(self, X: Features, y: Any) -> "_BaseTabMMother":
        """Fit preprocessing and train the TabM ensemble.

        Mother derives the feature counts and output dimensions from the
        training data, then supplies them as module parameters. Skorch does not
        infer TabM's input size; it initializes that configured module and
        performs its mini-batch training loop.

        Args:
            X: Dense training features as a DataFrame or NumPy array.
            y: Target values or labels, with one column per task in
                ``multi_target`` mode. Missing labels are masked during training.

        Returns:
            This fitted estimator.

        Raises:
            ValueError: If a constructor parameter is unsupported (see ``__init__``), if
                ``arch_type`` or ``num_emb_type`` is ``"auto"`` (only supported during MotherTuner
                optimization), if ``X`` and ``y`` have different numbers of samples, if a numeric
                feature is not finite or a categorical feature is missing, if ``cat_features``
                names an unknown, duplicated or out-of-range column, or if the targets do not suit
                the task. For regression these are non-finite (infinite) targets, a task without an
                observed target, or Tweedie loss without nonnegative targets that include a
                positive value per task. For classification these are a task with fewer than two
                observed classes, a multitarget task that is not binary, a class count that
                conflicts with ``model_type="classification_binary"``, or focal loss with more
                than two classes. Piecewise-linear embeddings additionally need at least three
                training samples.
        """
        self._validate_parameters()
        # A failed refit must not expose a stale trained network with new encoders.
        if hasattr(self, "net_"):
            del self.net_
        if self.arch_type == "auto":
            raise ValueError("arch_type='auto' is only supported during MotherTuner optimization.")
        if self.num_emb_type == "auto":
            raise ValueError("num_emb_type='auto' is only supported during MotherTuner optimization.")
        loss = self.loss_ = self._resolved_loss()
        targets = self._target_array(y)
        if len(targets) != len(X):
            raise ValueError("X and y must contain the same number of samples.")
        classification = isinstance(self, ClassifierMixin)
        self.n_outputs_ = targets.shape[1]
        if classification:
            prepared_targets, output_dim = self._prepare_classification_targets(targets)
            # Multitarget output_dim counts tasks, which are already validated as binary.
            if loss == "focal" and self.target_type == "single_target" and output_dim > 2:
                raise ValueError("Focal loss supports only binary classification tasks.")
            self.focal_alpha_ = (
                focal_alpha_from_strength(prepared_targets, self.focal_alpha_strength)
                if loss == "focal" and self.focal_alpha is None
                else (0.5 if self.focal_alpha is None else self.focal_alpha)
            )
            self.class_weights_ = self._class_weights(prepared_targets, output_dim, loss)
            observed_rows = (~pd.isna(targets)).any(axis=1)
        else:
            numeric_targets = np.asarray(np.where(pd.isna(targets), np.nan, targets), dtype=np.float64)
            if np.isinf(numeric_targets).any():
                raise ValueError("TabM regression targets must be finite or missing (NaN).")
            observed_rows = np.isfinite(numeric_targets).any(axis=1)
            if not np.isfinite(numeric_targets).any(axis=0).all():
                raise ValueError("Each regression task requires at least one observed finite target.")
            if loss == "tweedie":
                if not self._tweedie_compatible(numeric_targets):
                    raise ValueError("Tweedie loss requires nonnegative targets with a positive value per task.")
                # Rescaling without centering keeps targets nonnegative for the log link.
                self.target_scaler_ = StandardScaler(with_mean=False).fit(numeric_targets)
                # Cap log-mean predictions at twice the largest training target so an
                # extreme input row cannot make exp() return astronomically large values.
                self.tweedie_log_mean_max_ = np.log(
                    2 * np.nanmax(self.target_scaler_.transform(numeric_targets), axis=0)
                )
            else:
                self.target_scaler_ = StandardScaler().fit(numeric_targets)
            prepared_targets = self.target_scaler_.transform(numeric_targets).astype(np.float32)
            output_dim = self.n_outputs_
        if not observed_rows.all():
            module_logger.warning(
                "Excluding %d training rows with no observed target labels.", int((~observed_rows).sum())
            )
            X = X.iloc[observed_rows] if isinstance(X, pd.DataFrame) else X[observed_rows]
            prepared_targets = prepared_targets[observed_rows]

        # Mother supplies the discovered dimensions and fitted preprocessing
        # artifacts; skorch receives a fully configured PyTorch module factory.
        inputs = self._prepare_features(X, fitting=True)
        self.bins_: list[Tensor] | None = None
        if self.num_emb_type == "pwl" and self.numeric_indices_:
            if len(X) < 3:
                raise ValueError("Piecewise-linear embeddings require at least 3 training samples.")
            self.bins_ = _compute_bins_allowing_constant_columns(
                inputs["x_num"], n_bins=min(self.num_emb_n_bins, len(X) - 1)
            )
        self.n_blocks_ = self.n_blocks if self.n_blocks is not None else (2 if self.bins_ is not None else 3)

        # Skorch instantiates Model from these module__ parameters, including
        # the dimensions Mother discovered from X and y.
        net = _TabMNet(
            module=Model,
            module__n_num_features=len(self.numeric_indices_),
            module__cat_cardinalities=self.cat_cardinalities_,
            module__n_classes=output_dim,
            module__backbone={
                "type": "MLP",
                "n_blocks": self.n_blocks_,
                "d_block": self.d_block,
                "dropout": self.dropout,
            },
            module__bins=self.bins_,
            module__num_embeddings=self._numerical_embedding_config(),
            module__arch_type=self.arch_type,
            module__k=self.k,
            module__share_training_batches=True,
            criterion=EnsembleLoss,
            criterion__classification=classification,
            criterion__multitarget=self.target_type == "multi_target",
            criterion__loss=loss,
            criterion__tweedie_variance_power=self.tweedie_variance_power,
            criterion__huber_delta=self.huber_delta,
            criterion__focal_alpha=self.focal_alpha_ if classification else 0.5,
            criterion__focal_gamma=self.focal_gamma,
            criterion__class_weights=(
                torch.as_tensor(self.class_weights_, dtype=torch.float32)
                if classification and self.class_weights_ is not None
                else None
            ),
            optimizer=torch.optim.AdamW,
            optimizer__weight_decay=self.weight_decay,
            lr=self.lr,
            max_epochs=self.max_epochs,
            batch_size=self.batch_size,
            iterator_train__shuffle=True,
            iterator_valid__generator=torch.Generator().manual_seed(self.random_state),
            train_split=None,
            device=self.device,
            verbose=self.verbose,
        )
        device = torch.device(self.device)
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        )
        with _TORCH_RNG_LOCK, torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.random_state)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(self.random_state)
            # Skorch now owns batching, epochs, loss evaluation, and optimizer
            # steps; its history is available on the fitted ``net_``.
            net.fit(inputs, prepared_targets)
        self.net_ = net
        return self

    def _class_weights(
        self, prepared_targets: npt.NDArray[Any], output_dim: int, loss: str
    ) -> npt.NDArray[np.float64] | None:
        """Compute CatBoost-style class weights from the observed training labels."""
        mode = self.auto_class_weights
        if mode == "default":
            mode = "Balanced" if self.target_type == "single_target" and loss == "cross_entropy" else None
        if mode in (None, "None"):
            return None
        if self.target_type == "single_target":
            counts = np.bincount(prepared_targets[prepared_targets >= 0], minlength=output_dim).astype(np.float64)
        else:
            positives = np.nansum(prepared_targets, axis=0)
            counts = np.column_stack([np.isfinite(prepared_targets).sum(axis=0) - positives, positives])
        weights = counts.max(axis=-1, keepdims=True) / counts
        return np.sqrt(weights) if mode == "SqrtBalanced" else weights

    def _task_losses(self) -> tuple[str, ...]:
        """Return the task's losses: the default first, the data-dependent one last."""
        if isinstance(self, ClassifierMixin):
            return ("cross_entropy", "focal")
        return ("mse", "mae", "logcosh", "huber", "tweedie")

    def _resolved_loss(self) -> str:
        """Return the configured loss, resolving ``None`` to the task default."""
        return self.loss_function if self.loss_function is not None else self._task_losses()[0]

    @staticmethod
    def _tweedie_compatible(targets: npt.NDArray[np.float64]) -> bool:
        """Check for nonnegative observed targets with a positive value per task."""
        observed = np.isfinite(targets)
        return bool((targets[observed] >= 0).all() and np.where(observed, targets, 0).max(axis=0).min() > 0)

    def _target_array(self, y: Any) -> npt.NDArray[Any]:
        """Validate target dimensions without replacing missing labels."""
        if self.target_type == "single_target":
            return np.asarray(column_or_1d(y))[:, None]
        values = np.asarray(y)
        if values.ndim == 1:
            values = values[:, None]
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError("multi_target requires a 2D target array with at least one column.")
        return values

    def _prepare_classification_targets(self, targets: npt.NDArray[Any]) -> tuple[npt.NDArray[Any], int]:
        """Encode observed labels independently for each classification task."""
        missing = pd.isna(targets)
        if missing.all(axis=0).any():
            raise ValueError("Each classification task requires observed labels and at least two classes.")
        self.label_encoders_: list[LabelEncoder] = []
        encoded = np.full(targets.shape, np.nan, dtype=np.float32)
        for task in range(self.n_outputs_):
            observed = targets[~missing[:, task], task]
            # Object arrays preserve missing string labels but sklearn expects
            # numeric labels to have a numeric dtype when validating their type.
            labels = pd.Series(observed).infer_objects().to_numpy()
            if labels.dtype.kind in "biuf" and not np.isfinite(labels).all():
                raise ValueError("Classification labels must be finite or missing.")
            check_classification_targets(labels)
            encoder = LabelEncoder().fit(labels)
            if len(encoder.classes_) < 2:
                raise ValueError(f"Classification task {task} requires at least two classes.")
            if self.target_type == "multi_target" and len(encoder.classes_) != 2:
                raise ValueError("Multitarget classification supports only binary tasks (two classes per column).")
            if self.model_type == "classification_binary" and len(encoder.classes_) != 2:
                raise ValueError(
                    f"model_type='classification_binary' requires two classes, but task {task} has "
                    f"{len(encoder.classes_)}. Use model_type='classification_multiclass' or None."
                )
            encoded[~missing[:, task], task] = encoder.transform(labels)
            self.label_encoders_.append(encoder)
        if self.target_type == "single_target":
            self.label_encoder_ = self.label_encoders_[0]
            self.classes_ = self.label_encoder_.classes_
            return np.where(missing[:, 0], -1, encoded[:, 0]).astype(np.int64), len(self.classes_)
        self.classes_ = [encoder.classes_ for encoder in self.label_encoders_]
        return encoded, self.n_outputs_

    def _numerical_embedding_config(self) -> dict[str, Any] | None:
        """Build the network configuration for the selected numeric embedding."""
        if not self.numeric_indices_ or self.num_emb_type == "none":
            return None
        if self.num_emb_type == "linear":
            return {"type": "LinearEmbeddings", "d_embedding": self.d_embedding}
        if self.num_emb_type == "linear_relu":
            return {"type": "LinearReLUEmbeddings", "d_embedding": self.d_embedding}
        if self.num_emb_type == "periodic":
            return {
                "type": "PeriodicEmbeddings",
                "d_embedding": self.d_embedding,
                "n_frequencies": self.num_emb_n_frequencies,
                "frequency_init_scale": self.num_emb_frequency_init_scale,
                "activation": self.num_emb_activation,
                "lite": False,
            }
        if self.num_emb_type == "pwl":
            return {
                "type": "PiecewiseLinearEmbeddings",
                "d_embedding": self.d_embedding,
                "activation": False,
                "version": "B",
            }
        raise ValueError(f"Unsupported numerical embedding type: {self.num_emb_type!r}.")

    def _member_predictions(self, X: Features) -> Tensor:
        """Run the fitted network and concatenate ensemble predictions.

        Skorch performs inference in batches; concatenating those outputs
        restores one ``(rows, members, outputs)`` tensor for Mother to
        aggregate.
        """
        check_is_fitted(self, "net_")
        inputs = self._prepare_features(X, fitting=False)
        return torch.cat(list(self.net_.forward_iter(inputs, training=False, device="cpu")), dim=0)

    def get_hyperparameter_space(self, X: Features, y: Any, trial: Trial, prefix: str = "") -> dict[str, Any]:
        """Suggest tunable TabM parameters for a MotherTuner trial.

        Args:
            X: Training features required by Mother's tuning interface; not
                accessed by this implementation.
            y: Training targets, passed to :meth:`suggested_params_loss` to
                decide which losses apply.
            trial: Optuna trial used to suggest parameter values.
            prefix: Prefix for parameter names, used by rooted pipelines.

        Returns:
            Suggested parameter values keyed by (prefixed) parameter name. It always holds
            ``lr``, ``n_blocks``, ``d_block``, ``dropout`` and ``weight_decay`` (zero, or sampled
            on a log scale, chosen through the helper flag ``weight_decay_disabled``), plus
            ``max_epochs`` when ``tune_max_epochs`` is true and a range exists below
            ``max_epochs``, ``arch_type`` and ``num_emb_type`` when those are ``"auto"``, the
            parameters of the selected numerical embedding, and the loss parameters when
            ``tune_loss_function`` is true.
        """
        learning_rate_low, learning_rate_high = _bounds_including(
            min(_PAPER_LEARNING_RATE[0], _TABM_LEARNING_RATE[0]),
            max(_PAPER_LEARNING_RATE[1], _TABM_LEARNING_RATE[1]),
            _DEFAULT_LEARNING_RATE,
        )
        parameters = {
            prefix + "lr": trial.suggest_float(prefix + "lr", learning_rate_low, learning_rate_high, log=True),
            prefix + "n_blocks": trial.suggest_int(prefix + "n_blocks", _MIN_TUNED_BLOCKS, _MAX_TUNED_BLOCKS),
            prefix + "d_block": trial.suggest_int(
                prefix + "d_block", _MIN_TUNED_WIDTH, _MAX_TUNED_WIDTH, step=_WIDTH_STEP
            ),
            prefix + "dropout": trial.suggest_float(prefix + "dropout", 0.0, 0.5),
            prefix + "weight_decay": self._suggest_weight_decay(trial, prefix),
        }
        if self._tunes_max_epochs():
            parameters[prefix + "max_epochs"] = trial.suggest_int(
                prefix + "max_epochs", min(_MIN_TUNED_MAX_EPOCHS, self.max_epochs), self.max_epochs, log=True
            )
        if self.arch_type == "auto":
            parameters[prefix + "arch_type"] = trial.suggest_categorical(prefix + "arch_type", ["tabm", "tabm-mini"])
        embedding_type = self.num_emb_type
        if embedding_type == "auto":
            embedding_type = trial.suggest_categorical(prefix + "num_emb_type", ["none", *_EMBEDDING_TYPES])
            parameters[prefix + "num_emb_type"] = embedding_type
        if embedding_type in _EMBEDDING_TYPES:
            parameters[prefix + "d_embedding"] = trial.suggest_int(
                prefix + "d_embedding", _MIN_EMBEDDING_DIM, _MAX_EMBEDDING_DIM, step=_EMBEDDING_DIM_STEP
            )
        if embedding_type == "periodic":
            parameters[prefix + "num_emb_n_frequencies"] = trial.suggest_int(
                prefix + "num_emb_n_frequencies", 8, 128, log=True
            )
            parameters[prefix + "num_emb_frequency_init_scale"] = trial.suggest_float(
                prefix + "num_emb_frequency_init_scale", 1e-3, 1e-1, log=True
            )
            parameters[prefix + "num_emb_activation"] = trial.suggest_categorical(
                prefix + "num_emb_activation", [False, True]
            )
        elif embedding_type == "pwl":
            parameters[prefix + "num_emb_n_bins"] = trial.suggest_int(
                prefix + "num_emb_n_bins", _MIN_PWL_BINS, _MAX_PWL_BINS
            )
        if self.tune_loss_function:
            parameters = self.suggested_params_loss(trial, parameters, y, prefix)
        return parameters

    def suggested_params_loss(
        self, trial: Trial, suggested_params: dict[str, Any], y: Any, prefix: str
    ) -> dict[str, Any]:
        """Add the loss and its parameters to a trial's suggestions.

        Called by :meth:`get_hyperparameter_space` when
        ``tune_loss_function`` is true. Regressors and classifiers override
        this, like the CatBoost estimators: with ``loss_function=None`` they
        pick a loss suited to ``y`` and then suggest that loss's own
        parameters, so the search space depends on the chosen loss. With an
        explicit loss they suggest only that loss's own parameters.

        Args:
            trial: Optuna trial used to suggest parameter values.
            suggested_params: Parameters suggested so far.
            y: Training targets, used to decide which losses apply.
            prefix: Prefix for parameter names, used by rooted pipelines.

        Returns:
            The updated suggested parameters.
        """
        return suggested_params

    def _tunes_max_epochs(self) -> bool:
        """Whether MotherTuner searches the epoch count, which needs a range below ``max_epochs``."""
        return self.tune_max_epochs and self.max_epochs > min(_MIN_TUNED_MAX_EPOCHS, self.max_epochs)

    def default_parameters(self, prefix: str = "") -> dict[str, Any]:
        """Return Mother's default tuning values with an optional prefix.

        The values are the first trial of a MotherTuner study: learning rate ``0.002``, three
        blocks, width ``512``, dropout ``0.1`` and no weight decay (``weight_decay_disabled`` is
        true). ``max_epochs`` is included when it is tuned, ``arch_type="tabm"`` when ``arch_type``
        is ``"auto"``, and ``num_emb_type="pwl"`` when ``num_emb_type`` is ``"auto"``. The
        defaults of the selected numerical embedding are added, and so is the loss with its
        parameters when ``tune_loss_function`` is true.

        Args:
            prefix: Prefix for parameter names, used by rooted pipelines.

        Returns:
            Default values for parameters exposed to MotherTuner, keyed by (prefixed) name.
        """
        parameters = {
            prefix + name: value
            for name, value in {
                "lr": _DEFAULT_LEARNING_RATE,
                "n_blocks": 3,
                "d_block": _DEFAULT_WIDTH,
                "dropout": 0.1,
                "weight_decay_disabled": True,
            }.items()
        }
        if self._tunes_max_epochs():
            parameters[prefix + "max_epochs"] = self.max_epochs
        if self.arch_type == "auto":
            parameters[prefix + "arch_type"] = "tabm"
        embedding_type = self.num_emb_type
        if embedding_type == "auto":
            embedding_type = "pwl"
            parameters[prefix + "num_emb_type"] = embedding_type
        if embedding_type in _EMBEDDING_TYPES:
            parameters[prefix + "d_embedding"] = _EMBEDDING_DEFAULTS["d_embedding"]
        if embedding_type == "periodic":
            parameters.update(
                {
                    prefix + "num_emb_n_frequencies": _EMBEDDING_DEFAULTS["num_emb_n_frequencies"],
                    prefix + "num_emb_frequency_init_scale": _EMBEDDING_DEFAULTS["num_emb_frequency_init_scale"],
                    prefix + "num_emb_activation": _EMBEDDING_DEFAULTS["num_emb_activation"],
                }
            )
        elif embedding_type == "pwl":
            parameters[prefix + "num_emb_n_bins"] = _EMBEDDING_DEFAULTS["num_emb_n_bins"]
        if self.tune_loss_function:
            loss = self._resolved_loss()
            if not callable(loss):
                parameters[prefix + "loss_function"] = loss
            if loss == "tweedie":
                parameters[prefix + "tweedie_variance_power"] = 1.5
            elif loss == "huber":
                parameters[prefix + "huber_delta"] = 1.0
            elif loss == "focal":
                parameters[prefix + "focal_gamma"] = 2.0
                if self.focal_alpha is None:
                    parameters[prefix + "focal_alpha_strength"] = -0.5
        return parameters

    def additional_default_parameters(self, prefix: str = "") -> list[dict[str, Any]]:
        """One starting configuration per optional architecture, embedding, and loss.

        The original TabM weight decay of 3e-4 is always included. pytabkit's default of no weight decay is the
        first trial. Each other start is ``default_parameters`` with one option switched, so TPE judges that
        option by a sensible configuration instead of only by random samples. MotherTuner enqueues these after
        the default trial. Each start replaces one random start-up trial, so raise ``n_startup_trials`` and
        ``n_trials_optuna`` by ``len(additional_default_parameters())`` when these branches are on.

        Tweedie has no start: it is offered only for nonnegative targets, which this method cannot see. Focal
        has a start only when ``model_type`` is ``classification_binary``, for the same reason. A fixed loss
        has no start; its own parameters are already in ``default_parameters``.

        Args:
            prefix: Prefix for parameter names, used by rooted pipelines.

        Returns:
            A list of complete parameter configurations: ``arch_type="tabm-mini"`` when
            ``arch_type`` is ``"auto"``; the ``"none"``, ``"linear"``, ``"linear_relu"`` and
            ``"periodic"`` embeddings when ``num_emb_type`` is ``"auto"``; the loss starts of the
            estimator when ``tune_loss_function`` is true; and, always last, the default
            configuration with the TabM repository's weight decay of ``3e-4``.
        """
        defaults = self.default_parameters(prefix)
        starts: list[dict[str, Any]] = []
        if self.arch_type == "auto":
            starts.append({**defaults, prefix + "arch_type": "tabm-mini"})
        if self.num_emb_type == "auto":
            for embedding_type in ("none", "linear", "linear_relu", "periodic"):
                starts.append(self._embedding_starting_parameters(defaults, embedding_type, prefix))
        if self.tune_loss_function:
            for override in self._loss_starting_parameters():
                starts.append({**defaults, **{prefix + key: value for key, value in override.items()}})
        starts.append(self._original_tabm_weight_decay(defaults, prefix))
        return starts

    def _suggest_weight_decay(self, trial: Trial, prefix: str) -> float:
        """pytabkit's zero, or the logarithmic range that contains the TabM repository's 3e-4."""
        disabled = trial.suggest_categorical(prefix + "weight_decay_disabled", [True, False])
        if disabled:
            return 0.0
        low, high = _bounds_including(*_PAPER_WEIGHT_DECAY, _TABM_WEIGHT_DECAY)
        return trial.suggest_float(prefix + "weight_decay", low, high, log=True)

    def _original_tabm_weight_decay(self, defaults: dict[str, Any], prefix: str) -> dict[str, Any]:
        """Default trial with the TabM repository's AdamW weight decay."""
        return {**defaults, prefix + "weight_decay_disabled": False, prefix + "weight_decay": _TABM_WEIGHT_DECAY}

    def _loss_starting_parameters(self) -> list[dict[str, Any]]:
        """Loss overrides, without a prefix. Empty unless a subclass offers an alternative loss."""
        return []

    def _embedding_starting_parameters(
        self, defaults: dict[str, Any], embedding_type: str, prefix: str
    ) -> dict[str, Any]:
        """Default trial with one non-default embedding type and only the parameters that type samples."""
        dropped = {
            prefix + name
            for name in (
                "d_embedding",
                "num_emb_n_bins",
                "num_emb_n_frequencies",
                "num_emb_frequency_init_scale",
                "num_emb_activation",
            )
        }
        start = {key: value for key, value in defaults.items() if key not in dropped}
        start[prefix + "num_emb_type"] = embedding_type
        if embedding_type in _EMBEDDING_TYPES:
            start[prefix + "d_embedding"] = _EMBEDDING_DEFAULTS["d_embedding"]
        if embedding_type == "periodic":
            start[prefix + "num_emb_n_frequencies"] = _EMBEDDING_DEFAULTS["num_emb_n_frequencies"]
            start[prefix + "num_emb_frequency_init_scale"] = _EMBEDDING_DEFAULTS["num_emb_frequency_init_scale"]
            start[prefix + "num_emb_activation"] = _EMBEDDING_DEFAULTS["num_emb_activation"]
        return start


class TabMRegressorMother(RegressorMixin, _BaseTabMMother):
    """Single- or multitarget TabM regressor with missing-label support.

    TabM is an MLP whose weights are largely shared by ``k`` ensemble members that are trained
    together by skorch. Numeric targets are standardized during fitting and converted back to
    their original units for predictions. Tweedie loss only rescales targets and maps member
    outputs through ``exp`` before averaging. The final prediction is the mean across the ensemble
    members trained by the skorch network; the spread of the members is reported as knowledge
    uncertainty by :meth:`predict_uncertainty`.
    Use ``target_type="multi_target"`` for a two-dimensional target matrix.
    Missing labels are masked; each task needs an observed finite training
    value. Input features must still be nonmissing.

    The constructor parameters are documented in :meth:`__init__`. All of them are keyword-only
    and stored unchanged, following the scikit-learn convention.

    Attributes:
        net_: Fitted skorch network; its training ``history`` is available on it.
        loss_: Loss used for training, with the ``None`` default of ``loss_function``
            resolved to ``"mse"``.
        n_outputs_: Number of tasks, 1 in single-target mode.
        n_blocks_: Number of MLP blocks used, with a ``None`` ``n_blocks`` resolved to 2 when
            piecewise-linear embeddings are used and 3 otherwise.
        numeric_indices_: Positions of the numeric input columns.
        categorical_indices_: Positions of the categorical input columns given by
            ``cat_features``.
        cat_cardinalities_: Number of categories seen during fitting for each categorical column;
            empty without categorical columns.
        encoder_: Fitted ``OrdinalEncoder`` for the categorical columns; only set when there are
            categorical columns.
        scaler_: Fitted ``QuantileTransformer`` or ``StandardScaler`` for the numeric columns, or
            ``None`` when ``scale_features`` is false; only set when there are numeric columns.
        bins_: Bin edges (one tensor per numeric feature) for piecewise-linear embeddings, or
            ``None`` when those embeddings are not used.
        target_scaler_: Fitted ``StandardScaler`` of the targets; for Tweedie loss it only
            rescales and does not center.
        tweedie_log_mean_max_: Per-task upper bound for the log-mean predictions; only set for
            Tweedie loss.
        n_features_in_: Number of input columns seen during fitting.
        feature_names_in_: Column names seen during fitting; only set when ``X`` is a DataFrame
            with string column names.

    Example:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from mother.ml.models.m_tabm import TabMRegressorMother
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
        >>> y = X["a"] + 0.1 * rng.normal(size=60)
        >>> model = TabMRegressorMother(k=4, d_block=32, max_epochs=5)  # doctest: +SKIP
        >>> model.fit(X, y)  # doctest: +SKIP
        >>> model.predict(X).shape  # doctest: +SKIP
        (60,)
        >>> model.predict_uncertainty(X).columns.tolist()  # doctest: +SKIP
        ['pred', 'mean_predictions', 'knowledge_uncertainty', 'data_uncertainty', 'total_uncertainty']
    """

    def suggested_params_loss(
        self, trial: Trial, suggested_params: dict[str, Any], y: Any, prefix: str
    ) -> dict[str, Any]:
        """Suggest a regression loss and the parameters that loss needs.

        With ``loss_function=None`` the trial chooses between MSE, log-cosh
        and Huber, plus Tweedie when every observed target is nonnegative and
        each task has a positive value. MAE is not searched because its
        constant-size gradients train neural networks poorly; Huber with a
        small delta covers that robust regime. An explicit loss stays fixed.
        Tweedie and Huber, whether chosen or fixed, also get their parameter
        tuned.

        Args:
            trial: Optuna trial used to suggest parameter values.
            suggested_params: Parameters suggested so far.
            y: Training targets.
            prefix: Prefix for parameter names, used by rooted pipelines.

        Returns:
            The updated suggested parameters.
        """
        loss = self.loss_function
        if loss is None:
            losses = ["mse", "logcosh", "huber"]
            targets = self._target_array(y)
            numeric = np.asarray(np.where(pd.isna(targets), np.nan, targets), dtype=np.float64)
            if self._tweedie_compatible(numeric):
                losses.append("tweedie")
            loss = trial.suggest_categorical(prefix + "loss_function", losses)
            suggested_params[prefix + "loss_function"] = loss
        # Range matches CatBoost's Tweedie tuning in m_catboost.py.
        if loss == "tweedie":
            suggested_params[prefix + "tweedie_variance_power"] = trial.suggest_float(
                prefix + "tweedie_variance_power", 1.000001, 1.999999
            )
        elif loss == "huber":
            # Targets are standardized, so delta is in standard deviations: 0.1
            # is nearly MAE and 3 nearly MSE for almost all residuals.
            suggested_params[prefix + "huber_delta"] = trial.suggest_float(prefix + "huber_delta", 0.1, 3.0, log=True)
        return suggested_params

    def _loss_starting_parameters(self) -> list[dict[str, Any]]:
        """One start each for log-cosh and Huber when the loss itself is searched.

        A fixed loss has no start: its own parameters, if any, are already in ``default_parameters``. Tweedie is
        omitted because it is only offered for nonnegative targets.
        """
        if self.loss_function is not None:
            return []
        return [{"loss_function": "logcosh"}, {"loss_function": "huber", "huber_delta": 1.0}]

    def _regression_members(self, X: Features) -> Tensor:
        """Return float64 member predictions in scaled target units."""
        members = self._member_predictions(X).double()
        if self.loss_ != "tweedie":
            return members
        return members.clamp(max=torch.from_numpy(self.tweedie_log_mean_max_)).exp()

    def predict(self, X: Features) -> npt.NDArray[np.float64]:
        """Predict target values in their original scale.

        Args:
            X: Dense features with the same schema used during fitting.

        Returns:
            Float64 predictions in original target units: a vector of shape ``(n_samples,)`` for
            single-target mode, or a matrix of shape ``(n_samples, n_tasks)`` with one column per
            task. Each value is the mean over the ensemble members.

        Raises:
            sklearn.exceptions.NotFittedError: If the estimator is not fitted.
            ValueError: If ``X`` does not match the fitted number of features, or contains
                nonfinite numeric or missing categorical values.
        """
        predictions = self._regression_members(X).mean(dim=1).numpy()
        restored = self.target_scaler_.inverse_transform(predictions)
        return restored.ravel() if self.target_type == "single_target" else restored

    def score(self, X: Features, y: Any, sample_weight: Any = None) -> float:
        """Return mean task R-squared, evaluating only observed target labels.

        Each task needs at least two observed evaluation labels. External
        sklearn scorers are not automatically missing-label aware.

        Args:
            X: Dense features with the same schema used during fitting.
            y: True target values, with one column per task in ``multi_target`` mode. Missing
                labels (NaN) are ignored for each task.
            sample_weight: Optional per-sample weights with one value per row of ``X``; they are
                restricted to the observed labels of each task.

        Returns:
            The R-squared score averaged over the tasks.

        Raises:
            ValueError: If the targets have a different shape from the predictions, contain
                infinite values, or a task has fewer than two observed labels. Errors from
                :meth:`predict` apply as well.
        """
        predictions = self.predict(X).reshape(len(X), self.n_outputs_)
        raw_targets = self._target_array(y)
        targets = np.asarray(np.where(pd.isna(raw_targets), np.nan, raw_targets), dtype=np.float64)
        if targets.shape != predictions.shape or np.isinf(targets).any():
            raise ValueError("Evaluation targets must match predictions and contain only finite values or NaN.")
        scores = []
        for task in range(self.n_outputs_):
            observed = np.isfinite(targets[:, task])
            if observed.sum() < 2:
                raise ValueError("Each regression task requires at least two observed labels for scoring.")
            weights = None if sample_weight is None else np.asarray(sample_weight)[observed]
            scores.append(r2_score(targets[observed, task], predictions[observed, task], sample_weight=weights))
        return float(np.mean(scores))

    def predict_uncertainty(
        self, X: Features, uncertainty_for_opt: bool = False
    ) -> pd.DataFrame | npt.NDArray[np.float64]:
        """Return member-mean predictions and population standard deviation.

        Knowledge uncertainty is member spread (ddof=0) in original target units,
        not a standard error or calibrated interval. Shared parameters can limit
        diversity. Data and total uncertainty are unavailable and remain unset.

        Args:
            X: Dense features with the same schema used during fitting.
            uncertainty_for_opt: Return knowledge uncertainty as a one-dimensional
                float array. Several tasks use the maximum across tasks.

        Returns:
            A DataFrame containing predictions and uncertainty fields.
            Multitarget columns use ``target_i_`` prefixes in task order.
            ``uncertainty_for_opt=True`` returns a float array of shape
            ``(n_samples,)`` instead of that table.

        Raises:
            sklearn.exceptions.NotFittedError: If the estimator is not fitted.
            ValueError: If ``X`` does not match the fitted number of features, or contains
                nonfinite numeric or missing categorical values.
        """
        members = self._regression_members(X)
        predictions = self.target_scaler_.inverse_transform(members.mean(dim=1).numpy())
        knowledge = members.std(dim=1, correction=0).numpy() * self.target_scaler_.scale_
        index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(predictions))
        result = pd.DataFrame(index=index)
        for task in range(self.n_outputs_):
            prefix = "" if self.target_type == "single_target" else f"target_{task}_"
            result[prefix + "pred"] = predictions[:, task]
            result[prefix + "mean_predictions"] = predictions[:, task]
            result[prefix + "knowledge_uncertainty"] = knowledge[:, task]
            result[prefix + "data_uncertainty"] = None
            result[prefix + "total_uncertainty"] = None
        if uncertainty_for_opt:
            return _optimization_uncertainty(result)
        return result


class TabMClassifierMother(ClassifierMixin, _BaseTabMMother):
    """Single-target classification or multitarget binary classification.

    TabM is an MLP whose weights are largely shared by ``k`` ensemble members that are trained
    together by skorch. Mother encodes labels as integer class indices for training and maps
    predictions back to the original labels. Each ensemble member's logits are
    converted to probabilities before the member probabilities are averaged.
    Multitarget mode uses independent sigmoid outputs and requires two observed
    classes per task; single-target mode uses softmax and also supports
    multiclass labels. Missing labels are masked in either mode. The disagreement of the members
    is reported as knowledge uncertainty by :meth:`predict_uncertainty`.

    The constructor parameters are documented in :meth:`__init__`; all of them are keyword-only and
    stored unchanged, following the scikit-learn convention. Class weights from
    ``auto_class_weights`` are used by the training loss.

    Attributes:
        net_: Fitted skorch network; its training ``history`` is available on it.
        classes_: Class labels in sorted order. A single array in single-target mode; a list with
            one two-element array per task in multitarget mode.
        label_encoder_: Fitted ``LabelEncoder``; only set in single-target mode.
        label_encoders_: One fitted ``LabelEncoder`` per task.
        loss_: Loss used for training, with the ``None`` default of ``loss_function``
            resolved to ``"cross_entropy"``.
        focal_alpha_: Positive-class weight passed to the loss: ``focal_alpha`` when given,
            otherwise derived from ``focal_alpha_strength`` for focal loss and ``0.5`` for other
            losses. A float in single-target mode and one value per task in multitarget mode when
            derived from the labels. It only affects focal loss.
        class_weights_: Class weights resolved from ``auto_class_weights`` with shape
            ``(n_classes,)`` in single-target mode and ``(n_tasks, 2)`` in multitarget mode, or
            ``None`` when no weighting applies.
        n_outputs_: Number of tasks, 1 in single-target mode.
        n_blocks_: Number of MLP blocks used, with a ``None`` ``n_blocks`` resolved to 2 when
            piecewise-linear embeddings are used and 3 otherwise.
        numeric_indices_: Positions of the numeric input columns.
        categorical_indices_: Positions of the categorical input columns given by
            ``cat_features``.
        cat_cardinalities_: Number of categories seen during fitting for each categorical column;
            empty without categorical columns.
        encoder_: Fitted ``OrdinalEncoder`` for the categorical columns; only set when there are
            categorical columns.
        scaler_: Fitted ``QuantileTransformer`` or ``StandardScaler`` for the numeric columns, or
            ``None`` when ``scale_features`` is false; only set when there are numeric columns.
        bins_: Bin edges (one tensor per numeric feature) for piecewise-linear embeddings, or
            ``None`` when those embeddings are not used.
        n_features_in_: Number of input columns seen during fitting.
        feature_names_in_: Column names seen during fitting; only set when ``X`` is a DataFrame
            with string column names.

    Example:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from mother.ml.models.m_tabm import TabMClassifierMother
        >>> rng = np.random.default_rng(0)
        >>> X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
        >>> y = (X["a"] > 0).astype(int)
        >>> model = TabMClassifierMother(k=4, d_block=32, max_epochs=5)  # doctest: +SKIP
        >>> model.fit(X, y)  # doctest: +SKIP
        >>> model.predict_proba(X).shape  # doctest: +SKIP
        (60, 2)
    """

    def __init__(
        self,
        *,
        target_type: Literal["single_target", "multi_target"] = "single_target",
        model_type: props.ModelType | None = None,
        n_blocks: int | None = None,
        d_block: int = _DEFAULT_WIDTH,
        dropout: float = 0.1,
        k: int = 32,
        arch_type: Literal["tabm", "tabm-mini", "auto"] = "tabm",
        num_emb_type: Literal["none", "auto", "linear", "linear_relu", "periodic", "pwl"] = "none",
        d_embedding: int = 16,
        num_emb_n_bins: int = 48,
        num_emb_n_frequencies: int = 48,
        num_emb_frequency_init_scale: float = 0.01,
        num_emb_activation: bool = True,
        loss_function: Literal["cross_entropy", "focal"] | CustomLoss | None = None,
        tune_loss_function: bool = False,
        tweedie_variance_power: float = 1.5,
        huber_delta: float = 1.0,
        focal_alpha: float | None = None,
        focal_alpha_strength: float = -0.5,
        focal_gamma: float = 2.0,
        auto_class_weights: Literal["default", "Balanced", "SqrtBalanced", "None"] | None = "default",
        lr: float = 0.002,
        weight_decay: float = _DEFAULT_WEIGHT_DECAY,
        max_epochs: int = 100,
        tune_max_epochs: bool = True,
        batch_size: int = 256,
        cat_features: Sequence[str | int] | None = None,
        scale_features: bool = True,
        quantile_transform: bool = True,
        random_state: int = 42,
        device: str = "cpu",
        verbose: int = 0,
    ) -> None:
        """Configure a TabM classifier.

        Parameters other than ``auto_class_weights`` are described in
        ``_BaseTabMMother.__init__``.

        Args:
            auto_class_weights: Class weighting, matching CatBoost's option.
                ``"Balanced"`` weights each class by the largest class count
                divided by its own count; ``"SqrtBalanced"`` uses the square
                root of that ratio; and ``None`` or ``"None"`` disables
                weighting. Multitarget weights are computed per task.
                ``"default"`` mirrors Mother's CatBoost classifier when the
                option is omitted: ``"Balanced"`` for single-target
                cross-entropy, otherwise no weighting.
        """
        super().__init__(
            target_type=target_type,
            model_type=model_type,
            n_blocks=n_blocks,
            d_block=d_block,
            dropout=dropout,
            k=k,
            arch_type=arch_type,
            num_emb_type=num_emb_type,
            d_embedding=d_embedding,
            num_emb_n_bins=num_emb_n_bins,
            num_emb_n_frequencies=num_emb_n_frequencies,
            num_emb_frequency_init_scale=num_emb_frequency_init_scale,
            num_emb_activation=num_emb_activation,
            loss_function=loss_function,
            tune_loss_function=tune_loss_function,
            tweedie_variance_power=tweedie_variance_power,
            huber_delta=huber_delta,
            focal_alpha=focal_alpha,
            focal_alpha_strength=focal_alpha_strength,
            focal_gamma=focal_gamma,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            tune_max_epochs=tune_max_epochs,
            batch_size=batch_size,
            cat_features=cat_features,
            scale_features=scale_features,
            quantile_transform=quantile_transform,
            random_state=random_state,
            device=device,
            verbose=verbose,
        )
        self.auto_class_weights = auto_class_weights

    def suggested_params_loss(
        self, trial: Trial, suggested_params: dict[str, Any], y: Any, prefix: str
    ) -> dict[str, Any]:
        """Suggest a classification loss and the parameters that loss needs.

        With ``loss_function=None`` binary tasks choose between cross-entropy
        and focal loss; multiclass tasks always use cross-entropy because
        focal loss is binary-only. An explicit loss stays fixed. Focal loss,
        whether chosen or fixed, also gets ``focal_gamma`` and, unless a fixed
        ``focal_alpha`` is set, ``focal_alpha_strength`` tuned together, as
        the focal loss paper tunes alpha and gamma together. Both are shared
        by all tasks, so the search space does not grow with the task count.

        Args:
            trial: Optuna trial used to suggest parameter values.
            suggested_params: Parameters suggested so far.
            y: Training labels.
            prefix: Prefix for parameter names, used by rooted pipelines.

        Returns:
            The updated suggested parameters.
        """
        loss = self.loss_function
        if loss is None:
            targets = self._target_array(y)
            binary = self.model_type != "classification_multiclass" and all(
                pd.Series(targets[:, task]).dropna().nunique() == 2 for task in range(targets.shape[1])
            )
            if not binary:
                suggested_params[prefix + "loss_function"] = "cross_entropy"
                return suggested_params
            loss = trial.suggest_categorical(prefix + "loss_function", ["cross_entropy", "focal"])
            suggested_params[prefix + "loss_function"] = loss
            if loss == "focal":
                # CatBoost disables class weights when tuning selects focal loss.
                suggested_params[prefix + "auto_class_weights"] = "None"
        # Lin et al. (2017) explore gamma up to 5 and recommend 2; gamma of 5
        # is worse than 2, and gamma near 0 is plain cross-entropy.
        if loss == "focal":
            suggested_params[prefix + "focal_gamma"] = trial.suggest_float(
                prefix + "focal_gamma", _MIN_FOCAL_GAMMA, _MAX_FOCAL_GAMMA
            )
            if self.focal_alpha is None:
                suggested_params[prefix + "focal_alpha_strength"] = trial.suggest_float(
                    prefix + "focal_alpha_strength", -1.0, 1.0
                )
        return suggested_params

    def _loss_starting_parameters(self) -> list[dict[str, Any]]:
        """A focal start for binary classification when the loss itself is searched.

        Skipped unless ``model_type`` is ``classification_binary``: multiclass trials do not offer focal, and an
        unset model type is only known to be binary after the labels are seen.
        """
        if self.loss_function is not None or self.model_type != "classification_binary":
            return []
        start = {"loss_function": "focal", "focal_gamma": 2.0}
        if self.focal_alpha is None:
            start["focal_alpha_strength"] = -0.5
        return [start]

    def predict_proba(self, X: Features) -> npt.NDArray[np.float32] | list[npt.NDArray[np.float32]]:
        """Predict class probabilities by averaging member probabilities.

        Args:
            X: Dense features with the same schema used during fitting.

        Returns:
            A class-probability matrix for single-target mode. Multitarget mode
            returns a list of two-column matrices, one per task, in each
            task's ``classes_`` order. Single-target probabilities have shape
            ``(n_samples, n_classes)`` and the columns follow ``classes_``; the dtype is float32.

        Raises:
            sklearn.exceptions.NotFittedError: If the estimator is not fitted.
            ValueError: If ``X`` does not match the fitted number of features, or contains
                nonfinite numeric or missing categorical values.
        """
        probabilities = self._classification_probabilities(X).mean(dim=1).numpy()
        if self.target_type == "single_target":
            return probabilities[:, 0, :]
        return [probabilities[:, task, :] for task in range(self.n_outputs_)]

    def _classification_probabilities(self, X: Features) -> Tensor:
        """Return member probabilities with explicit task and class axes."""
        members = self._member_predictions(X)
        if self.target_type == "single_target":
            return members.softmax(dim=-1).unsqueeze(2)
        positive = members.sigmoid()
        return torch.stack([1 - positive, positive], dim=-1)

    def predict(self, X: Features) -> npt.NDArray[Any]:
        """Predict the original class label with highest averaged probability.

        Args:
            X: Dense features with the same schema used during fitting.

        Returns:
            Decoded class labels: a vector of shape ``(n_samples,)`` in single-target mode or a
            matrix of shape ``(n_samples, n_tasks)`` with one column per task in multitarget mode.

        Raises:
            sklearn.exceptions.NotFittedError: If the estimator is not fitted.
            ValueError: If ``X`` does not match the fitted number of features, or contains
                nonfinite numeric or missing categorical values.
        """
        probabilities = self._classification_probabilities(X).mean(dim=1).numpy()
        labels = [
            encoder.inverse_transform(probabilities[:, task, :].argmax(axis=1))
            for task, encoder in enumerate(self.label_encoders_)
        ]
        if self.target_type == "single_target":
            return labels[0]
        result = np.empty((len(X), self.n_outputs_), dtype=object)
        for task, values in enumerate(labels):
            result[:, task] = values
        # Preserve ordinary numeric output dtypes when tasks share that dtype.
        if all(values.dtype == labels[0].dtype for values in labels):
            return np.column_stack(labels)
        return result

    def score(self, X: Features, y: Any, sample_weight: Any = None) -> float:
        """Return mean task accuracy using only observed evaluation labels.

        Args:
            X: Dense features with the same schema used during fitting.
            y: True labels, with one column per task in ``multi_target`` mode. Missing labels are
                ignored for each task.
            sample_weight: Optional per-sample weights with one value per row of ``X``; they are
                restricted to the observed labels of each task.

        Returns:
            The accuracy averaged over the tasks.

        Raises:
            ValueError: If the targets have a different shape from the predictions or a task has
                no observed labels. Errors from :meth:`predict` apply as well.
        """
        predictions = self.predict(X).reshape(len(X), self.n_outputs_)
        targets = self._target_array(y)
        if targets.shape != predictions.shape:
            raise ValueError("Evaluation target shape must match predictions.")
        scores = []
        for task in range(self.n_outputs_):
            observed = ~pd.isna(targets[:, task])
            if not observed.any():
                raise ValueError("Each classification task requires observed labels for scoring.")
            actual = np.asarray(targets[observed, task].tolist())
            predicted = np.asarray(predictions[observed, task].tolist())
            weights = None if sample_weight is None else np.asarray(sample_weight)[observed]
            scores.append(accuracy_score(actual, predicted, sample_weight=weights))
        return float(np.mean(scores))

    def predict_uncertainty(
        self, X: Features, uncertainty_for_opt: bool = False
    ) -> pd.DataFrame | npt.NDArray[np.float64]:
        """Decompose predictive entropy into expected member entropy and disagreement.

        All entropies use natural logarithms (nats). Data uncertainty is the mean
        member entropy; knowledge uncertainty is the generalized Jensen-Shannon
        divergence between members. Independence is not required, but shared
        parameters can limit disagreement: these are not calibrated noise or
        Bayesian posterior estimates.

        Probability columns follow ``classes_``. ``mean_predictions`` is unset
        for classification, matching Mother's classification fallback.
        Multitarget outputs use ``target_i_`` prefixes with independent
        probability and entropy fields for each binary task.

        Args:
            X: Dense features with the same schema used during fitting.
            uncertainty_for_opt: Return knowledge uncertainty as a one-dimensional
                float array. Several tasks use the maximum across tasks.

        Returns:
            A DataFrame containing decoded predictions, per-class
            probabilities, and uncertainty fields.
            ``uncertainty_for_opt=True`` returns a float array of shape
            ``(n_samples,)`` instead of that table.

        Raises:
            sklearn.exceptions.NotFittedError: If the estimator is not fitted.
            ValueError: If ``X`` does not match the fitted number of features, or contains
                nonfinite numeric or missing categorical values.
        """
        probabilities = self._classification_probabilities(X)
        mean_probabilities = probabilities.mean(dim=1).numpy()
        # Float64 and xlogy preserve small differences and define 0 * log(0) as 0.
        member_probabilities = probabilities.double()
        ensemble_mean = member_probabilities.mean(dim=1)
        total = -torch.special.xlogy(ensemble_mean, ensemble_mean).sum(dim=-1)
        data = -torch.special.xlogy(member_probabilities, member_probabilities).sum(dim=-1).mean(dim=1)
        knowledge = (total - data).clamp_min(0)
        index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(mean_probabilities))
        result = pd.DataFrame(index=index)
        for task, encoder in enumerate(self.label_encoders_):
            prefix = "" if self.target_type == "single_target" else f"target_{task}_"
            result[prefix + "pred"] = encoder.inverse_transform(mean_probabilities[:, task, :].argmax(axis=1))
            for i in range(len(encoder.classes_)):
                result[prefix + f"proba_{i}"] = mean_probabilities[:, task, i]
            result[prefix + "mean_predictions"] = None
            result[prefix + "knowledge_uncertainty"] = knowledge[:, task].numpy()
            result[prefix + "data_uncertainty"] = data[:, task].numpy()
            result[prefix + "total_uncertainty"] = total[:, task].numpy()
        if uncertainty_for_opt:
            return _optimization_uncertainty(result)
        return result
