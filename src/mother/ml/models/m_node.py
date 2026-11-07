# Neural Oblivious Decision Ensembles
# Author: Sergey Popov, Julian Qian
# https://github.com/Qwicen/node
# For license information, see https://github.com/Qwicen/node/blob/master/LICENSE.md
"""
Neural Oblivious Decision Ensembles (NODE)

This module implements NODE, a neural network architecture for tabular data that combines
the interpretability and efficiency of decision tree ensembles with the flexibility and
power of deep learning. NODE uses differentiable oblivious decision trees that can be
trained end-to-end using gradient descent.

Key Features:
- Supports both classification and regression tasks on tabular data
- Utilizes differentiable oblivious decision trees for end-to-end training
- Sparse activation functions (entmax15, sparsemax, sparsemoid) for interpretability
- Compatible with scikit-learn API through skorch wrappers
- Automatic input/output dimension detection via InputOutputShapeSetter callback
- Support for mixed data types (continuous and categorical features)
- Multiple head architectures: subset, linear, MLP, and flow (probabilistic)
- Flow head implements NodeFlow architecture (Wielopolski, Furman & Zięba, 2024)
- Hyperparameter optimization integration with Optuna via MotherTuner

Architecture Overview:
    Input Data → Embedding Layer → Dense ODST Blocks → Head Layer → Predictions

    1. Embedding Layer: Preprocesses features (normalization, categorical embeddings)
    2. Dense ODST Blocks: Core NODE computation with oblivious decision trees
    3. Head Layer: Converts tree outputs to final predictions (subset/linear/mlp/flow)

Flow Head (NodeFlow Architecture):
    NODE Embeddings → (Optional Tanh MLP + Dropout) → Conditional Normalizing Flow

    The flow head implements the NodeFlow architecture, which combines NODE with
    conditional normalizing flows for probabilistic regression. This provides:
    - Flexible uncertainty quantification
    - Flexible conditional density estimation
    - Multiple flow architectures (GMM, NICE, NAF, UNAF, NSF, BPF) via Zuko library

Usage Examples:

    # Basic Classification
    from mother.ml.models.m_node import NODEClassifier

    clf = NODEClassifier(
        num_trees=2048,
        depth=6,
        num_layers=1,
        max_epochs=100,
        lr=0.01,
        device='cpu'
    )
    clf.fit(X_train, y_train)
    predictions = clf.predict(X_test)

    # Regression with MLP Head
    from mother.ml.models.m_node import NODERegressor

    reg = NODERegressor(
        head_type='mlp',
        mlp_hidden_dims=[256, 128],
        num_trees=2048,
        max_epochs=100,
        lr=0.01
    )
    reg.fit(X_train, y_train)
    predictions = reg.predict(X_test)

    # Probabilistic Regression with Flow Head (NodeFlow)
    from mother.ml.models.m_node import NODERegressor

    reg = NODERegressor(
        head_type='flow',
        flow_type='NSF',  # Neural Spline Flow
        num_trees=2048,
        max_epochs=100,
        lr=0.01
    )
    reg.fit(X_train, y_train)
    predictions = reg.predict(X_test)  # Point predictions
    samples = reg.predict_flow_head(X_test, num_samples=1000)  # Uncertainty samples

References:
    Popov, S., Morozov, S., & Babenko, A. (2019).
    Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data.
    arXiv:1909.06312.

    Wielopolski, P., Furman, O., & Zięba, M. (2024).
    NodeFlow: Towards End-to-end Flexible Probabilistic Regression on Tabular Data.
    Entropy, 26(7), 593.
"""

import copy
import logging
import warnings
import weakref
from contextlib import contextmanager
from functools import partial
from inspect import signature
from operator import index as integer_index
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
from optuna import Trial
from sklearn.preprocessing import LabelEncoder, StandardScaler

from mother.errors import ExtrasDependencyImportError

try:
    import skorch
    import torch
    import torch.nn as nn
    from skorch import NeuralNetClassifier
    from skorch.callbacks import EarlyStopping
    from skorch.net import NeuralNet
    from skorch.utils import data_from_dataset, to_device
    from torch import Tensor
    from torch.utils.data import default_collate, default_convert
except ImportError as import_error:
    raise ExtrasDependencyImportError("node", import_error) from import_error

from mother.ml.core import AbstractMotherPipeline
from mother.ml.models.node_head_utils import (
    FlowHead,
    MLPHead,
    compute_flow_mode_and_uncertainty,
)
from mother.ml.models.node_utils import (
    DenseODSTBlock,
    Embedding1dLayer,
    Lambda,
    balsa_emd_from_mc_samples,
    entmax15,
    entmoid15,
    sparsemax,
    sparsemoid,
    validate_batch_size,
    validate_dropout_rates,
    validate_tree_chunk_size,
)


def _resolve_node_activation_functions(
    choice_function: str, bin_function: str
) -> Tuple[Callable[[Tensor, int], Tensor], Callable[[Tensor], Tensor]]:
    """Return configured NODE activation functions or reject unsupported names."""
    choice_functions: Dict[str, Callable[[Tensor, int], Tensor]] = {
        "entmax15": entmax15,
        "sparsemax": sparsemax,
    }
    bin_functions: Dict[str, Callable[[Tensor], Tensor]] = {
        "entmoid15": entmoid15,
        "sparsemoid": sparsemoid,
    }
    try:
        choice_func = choice_functions[choice_function]
    except KeyError as error:
        supported = ", ".join(repr(name) for name in choice_functions)
        raise ValueError(f"Unsupported choice_function {choice_function!r}. Expected one of: {supported}.") from error
    try:
        bin_func = bin_functions[bin_function]
    except KeyError as error:
        supported = ", ".join(repr(name) for name in bin_functions)
        raise ValueError(f"Unsupported bin_function {bin_function!r}. Expected one of: {supported}.") from error
    return choice_func, bin_func


# Setup module logger
module_logger = logging.getLogger(__name__)

# Standardized quantile defaults matching Mother convention (TabPFN, RandomForest, etc.).
# Kept as a module-level constant because it is used as a default argument value in
# method signatures (e.g. ``predict_uncertainty(quantiles=DEFAULT_QUANTILES)``),
# where ``self`` is not yet available.  Shared across NODERegressor and NODEClassifier.
DEFAULT_QUANTILES: list[float] = [0.25, 0.5, 0.75]

_DEFAULT_MLP_HIDDEN_DIMS: Tuple[int, ...] = (128, 64, 32)
# Upper bound for the tuned first MLP width; multiclass heads would otherwise reach >100M-parameter layers.
_MAX_TUNED_MLP_HIDDEN_DIM: int = 4096

# Fixed early-stopping patience used when a validation split is active.
# Defined at module level rather than as an ``__init__`` parameter because it is
# a project-wide convention, not a per-instance tunable.
_EARLY_STOPPING_PATIENCE: int = 20

_INFERENCE_ROW_ERROR = (
    "NODE inference requires every input row exactly once in input order. "
    "Use iterator_valid__shuffle=False and iterator_valid__drop_last=False; "
    "reset custom sampling with iterator_valid__sampler=None and iterator_valid__batch_sampler=None. "
    "Custom iterators and collate functions must preserve row order and batch length."
)


def _category_key(value: Any) -> str:
    """Map a category value to its encoder key; integral numbers share one key across dtypes."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _category_keys(values: pd.Series) -> pd.Series:
    """Encoder keys for a categorical column, so ``1``, ``1.0`` and ``np.int64(1)`` match."""
    return values.astype(object).map(_category_key)


class _IndexedInferenceDataset(torch.utils.data.Dataset):
    """Carry positional row identities through inference loading, including worker processes."""

    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, row_index: Any) -> Tuple[int, Any]:
        try:
            row_index = integer_index(row_index)
        except TypeError as error:
            raise ValueError(_INFERENCE_ROW_ERROR) from error
        if not 0 <= row_index < len(self):
            raise ValueError(_INFERENCE_ROW_ERROR)
        return row_index, self.dataset[row_index]


def _collate_inference_rows(rows: Any, *, collate_fn: Callable, auto_collation: bool) -> Tuple[Tensor, Any]:
    """Keep row IDs separate from the payload passed to the configured collator."""
    if not auto_collation:
        rows = [rows]
    if not rows:
        raise ValueError(_INFERENCE_ROW_ERROR)
    row_indices, samples = zip(*rows)
    batch = collate_fn(list(samples)) if auto_collation else default_collate([collate_fn(samples[0])])
    features = batch[0] if isinstance(batch, (tuple, list)) else batch
    if len(features) != len(row_indices):
        raise ValueError(_INFERENCE_ROW_ERROR)
    return torch.tensor(row_indices, dtype=torch.long), batch


# ==============================================================================
# MODULE-LEVEL HELPERS
# ==============================================================================


def _prepare_for_dataframe(
    arr: Optional[npt.NDArray[Any]],
) -> Optional[Union[npt.NDArray[Any], List[npt.NDArray[Any]]]]:
    """Reshape an array for insertion into a ``pd.DataFrame`` column.

    - ``None`` → ``None``
    - 1-D array → pass through
    - 2-D with single column → flatten to 1-D
    - 2-D multi-column → list of row vectors (one per cell)

    This avoids the ``ValueError: Must have equal len keys and value``
    that pandas raises when assigning a 2-D array to a single column.
    """
    if arr is None:
        return None
    if not hasattr(arr, "shape"):
        return arr
    if arr.ndim == 1:
        return arr
    if arr.shape[1] == 1:
        return arr.flatten()
    # Multi-target: each row becomes a list entry
    return [row for row in arr]


def _build_uncertainty_frame(
    sections: Dict[str, Optional[npt.NDArray[Any]]],
    index: Optional[pd.Index],
    n_targets: int,
    joint_fields: Tuple[str, ...] = (),
) -> pd.DataFrame:
    """Assemble ``predict_uncertainty`` output in the Mother schema.

    Single target: one column per field (``pred``, ``mean_predictions``, ...).
    Multi-target: ``target_{i}_{field}`` columns grouped by field, as the CatBoost and
    RandomForest models do; an unavailable field becomes NaN columns. Fields listed in
    ``joint_fields`` describe all targets together (e.g. flow-head entropies, which are
    one likelihood over the joint distribution and have no per-target marginal) and
    therefore stay a single column without a ``target_`` prefix.
    """
    columns: Dict[str, Any] = {}
    for field, values in sections.items():
        if n_targets == 1 or field in joint_fields:
            columns[field] = _prepare_for_dataframe(values)
            continue
        n_rows = next(len(v) for v in sections.values() if v is not None)
        per_target = None if values is None else np.asarray(values).reshape(n_rows, n_targets)
        for target_idx in range(n_targets):
            columns[f"target_{target_idx}_{field}"] = (
                np.full(n_rows, np.nan) if per_target is None else per_target[:, target_idx]
            )
    return pd.DataFrame(columns, index=index)


# ==============================================================================
# SKORCH CALLBACKS FOR AUTO DIMENSION DETECTION
# ==============================================================================


def _is_string_or_object_dtype(series: pd.Series) -> bool:
    """Check if a pandas Series has string or object dtype.

    Handles both legacy ``object`` dtype and the ``StringDtype`` introduced
    as default for string columns in pandas 3.0.
    """
    return series.dtype == "object" or pd.api.types.is_string_dtype(series)


class InputOutputShapeSetter(skorch.callbacks.Callback):
    """
    Callback to auto-detect input/output dimensions and handle categorical features.

    Handles:
    - Splitting features into categorical vs continuous based on the explicitly
      declared ``categorical_columns`` (mirroring CatBoost's ``cat_features``).
      No automatic detection is performed.
    - Setting input_dim and output_dim based on training data
    - Label encoding and embedding setup for categorical features

    Categorical features must be declared explicitly. Any non-numeric column
    that is not declared categorical raises an error.
    """

    def __init__(
        self,
        categorical_columns: Optional[List[str]] = None,
        max_embedding_dim: int = 16,
        min_embedding_dim: int = 2,
    ) -> None:
        """Store feature-type configuration; encoders and dimensions are learned during `fit`."""
        self.categorical_columns = categorical_columns
        self.max_embedding_dim = max_embedding_dim
        self.min_embedding_dim = min_embedding_dim

        # Will be set during training
        self.label_encoders_: Dict[str, LabelEncoder] = {}
        self.continuous_columns_: List[str] = []
        self.categorical_columns_: List[str] = []
        self.categorical_embedding_dims_: List[Tuple[int, int]] = []
        self.feature_names_: List[str] = []
        self._last_prepared: Optional[weakref.ref] = None

    def __getstate__(self) -> Dict[str, Any]:
        """Drop the weak reference to the last prepared batch, which cannot be pickled."""
        state = self.__dict__.copy()
        state["_last_prepared"] = None
        return state

    def _detect_feature_types(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> Tuple[List[str], List[str]]:
        """Split features into continuous vs categorical based on explicit declaration.

        Categorical columns must be declared explicitly via ``categorical_columns``
        (mirroring CatBoost's ``cat_features``). No automatic detection is
        performed: any non-numeric column that is not declared categorical raises
        an error.
        """
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique:
                raise ValueError("Feature column names must be unique.")
            self.feature_names_ = list(X.columns)

            # Only explicitly declared columns are categorical. Everything else is
            # treated as continuous (no auto-detection).
            if self.categorical_columns is not None:
                missing = [column for column in self.categorical_columns if column not in X.columns]
                if missing:
                    raise ValueError(f"Declared categorical columns are missing: {missing}.")
                categorical_cols = list(dict.fromkeys(self.categorical_columns))
            else:
                categorical_cols = []
            continuous_cols = [col for col in X.columns if col not in categorical_cols]

            # CRITICAL VALIDATION: continuous columns must be numeric. Non-numeric
            # columns (string/object or 'category' dtype) must be declared
            # categorical — NODE never auto-detects them.
            for col in continuous_cols:
                if _is_string_or_object_dtype(X[col]) or isinstance(X[col].dtype, pd.CategoricalDtype):
                    raise ValueError(
                        f"Column '{col}' has a non-numeric dtype ({X[col].dtype}) but is not "
                        f"declared categorical. NODE does not auto-detect categorical features. "
                        f"Please either: 1) List '{col}' in the 'cat_features' parameter "
                        f"(e.g. NODERegressor(cat_features=['{col}', ...])), or "
                        f"2) Convert '{col}' to numeric dtype before passing to NODE."
                    )

            return continuous_cols, categorical_cols
        else:
            # For numpy arrays, treat all as continuous (backward compatibility)
            n_features: int = X.shape[1] if hasattr(X, "shape") else len(X[0])
            self.feature_names_ = [f"feature_{i}" for i in range(n_features)]
            return self.feature_names_.copy(), []

    def _calculate_embedding_dim(self, n_categories: int) -> int:
        """Calculate appropriate embedding dimension for categorical feature."""
        embedding_dim: int = int(n_categories**0.6)  # Common heuristic: n^0.6
        return max(self.min_embedding_dim, min(self.max_embedding_dim, embedding_dim))

    def _setup_categorical_encoders(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> None:
        """Set up label encoders for categorical features."""
        self.label_encoders_ = {}
        self.categorical_embedding_dims_ = []
        if isinstance(X, pd.DataFrame) and self.categorical_columns_:
            for col in self.categorical_columns_:
                # Create and fit label encoder
                le: LabelEncoder = LabelEncoder()
                le.fit(_category_keys(X[col]))
                self.label_encoders_[col] = le

                # Calculate embedding dimension
                n_categories: int = len(le.classes_)
                embedding_dim: int = self._calculate_embedding_dim(n_categories)
                self.categorical_embedding_dims_.append((n_categories + 1, embedding_dim))

    def _prepare_data_for_node(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Preserve fitted column order and reserve the last category code for unknown values.

        Arrays are positional and must follow the fitted column order. Passing back the array this method just
        returned is a no-op, so prediction methods can hand prepared features to each other without encoding
        categorical codes twice.
        """
        if self._last_prepared is not None and self._last_prepared() is X:
            return X  # type: ignore[return-value]
        prepared = self._encode_features(X)
        self._last_prepared = weakref.ref(prepared)
        return prepared

    def _encode_features(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Encode raw features into the float32 matrix consumed by the NODE module."""
        if not isinstance(X, pd.DataFrame) and self.categorical_columns_:
            values = np.asarray(X)
            if values.ndim != 2 or values.shape[1] != len(self.feature_names_):
                raise ValueError(f"Expected a 2D array with {len(self.feature_names_)} features.")
            X = pd.DataFrame(values, columns=self.feature_names_).infer_objects()
        if isinstance(X, pd.DataFrame):
            if not X.columns.is_unique or set(X.columns) != set(self.feature_names_):
                raise ValueError("Input columns must match the columns used during fit.")
            processed = X.loc[:, self.feature_names_].copy()
            for column in self.categorical_columns_:
                encoder = self.label_encoders_[column]
                values = _category_keys(processed[column])
                known = values.isin(encoder.classes_)
                encoded = np.full(len(processed), len(encoder.classes_), dtype=np.int64)
                if known.any():
                    encoded[known] = encoder.transform(values[known])
                processed[column] = encoded
            for column in self.continuous_columns_:
                if _is_string_or_object_dtype(processed[column]) or isinstance(
                    processed[column].dtype, pd.CategoricalDtype
                ):
                    raise ValueError(f"Column '{column}' is non-numeric but is not declared categorical.")
            return processed.to_numpy(dtype=np.float32)

        values = np.asarray(X, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != len(self.feature_names_):
            raise ValueError(f"Expected a 2D array with {len(self.feature_names_)} features.")
        return values

    def on_train_begin(
        self,
        net: NeuralNet,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        y: Union[pd.Series, npt.NDArray[Any]],
    ) -> None:
        """Enhanced dimension detection with categorical feature support.

        ``fit`` and ``partial_fit`` detect feature types and fit the encoders on the raw input before training, and
        ``X`` here is already encoded, so detection only runs for a net trained without that preparation.
        """
        if not self.feature_names_:
            self.continuous_columns_, self.categorical_columns_ = self._detect_feature_types(X)
            self._setup_categorical_encoders(X)

        input_dim = len(self.feature_names_)

        # === OUTPUT DIMENSION DETECTION ===
        # Determine output dimension based on the target data
        if hasattr(y, "ndim") and y.ndim > 1 and y.shape[1] > 1:
            # Multi-dimensional output (regression with multiple targets OR multi-label classification)
            output_dim: int = y.shape[1]
            target_type: str = "multi_target"
        elif "classifier" in str(type(net)).lower():
            # Classification: count unique classes
            if hasattr(y, "numpy"):
                y_array: npt.NDArray[Any] = y.numpy()
            else:
                y_array: npt.NDArray[Any] = np.asarray(y)
            output_dim: int = len(np.unique(y_array))
            target_type: str = "single_target"
        else:
            # Single-dimensional output (single regression target)
            output_dim: int = 1
            target_type: str = "single_target"

        # === STORE PREPROCESSING INFO IN NETWORK ===
        # This allows the network to handle DataFrames during prediction
        net.categorical_columns_ = self.categorical_columns_
        net.continuous_columns_ = self.continuous_columns_
        net.label_encoders_ = self.label_encoders_
        net.categorical_embedding_dims_ = self.categorical_embedding_dims_
        net.feature_names_ = self.feature_names_
        net.target_type_ = target_type
        net._prepare_data_for_node = self._prepare_data_for_node

        # === UPDATE MODULE PARAMETERS ===
        # Only update parameters that have actually changed to avoid unnecessary re-initialization.
        # Data-detected dimensions take precedence over user-specified values.
        update_params: Dict[str, Any] = {}

        # Get current parameters
        current_params: Dict[str, Any] = net.get_params_for("module")
        detected_params = {
            "input_dim": input_dim,
            "output_dim": output_dim,
            "categorical_indices": [self.feature_names_.index(column) for column in self.categorical_columns_],
            "categorical_embedding_dims": self.categorical_embedding_dims_,
        }
        for name, value in detected_params.items():
            if current_params.get(name) != value:
                update_params[f"module__{name}"] = value

        # CRITICAL: If we're updating dimensions, preserve head_type to avoid it resetting to default
        # This ensures flow heads and other non-default heads work correctly after re-initialization
        if update_params and hasattr(net, "head_type"):
            existing_head_type = net.head_type
            if current_params.get("head_type") != existing_head_type:
                update_params["module__head_type"] = existing_head_type

        # Only update if there are actual changes
        if update_params:
            net.set_params(**update_params)

        # === LOGGING ===
        module_logger.info("InputOutputShapeSetter:")
        module_logger.info(f"  - Total input features: {input_dim}")
        module_logger.info(f"  - Output dimension: {output_dim}")
        module_logger.info(f"  - Target type: {target_type}")
        if self.continuous_columns_:
            module_logger.info(f"  - Continuous features ({len(self.continuous_columns_)}): {self.continuous_columns_}")
        if self.categorical_columns_:
            module_logger.info(
                f"  - Categorical features ({len(self.categorical_columns_)}): {self.categorical_columns_}"
            )
            module_logger.info(f"  - Categorical embeddings: {self.categorical_embedding_dims_}")


class LossFunctionSetter(skorch.callbacks.Callback):
    """
    Callback to auto-set appropriate loss function based on task type.

    Sets CrossEntropyLoss for classification (BCEWithLogitsLoss for multi-label)
    and MSELoss for regression. Only overrides if not explicitly provided by the user.
    """

    def on_train_begin(
        self,
        net: Union["NODEClassifier", "NODERegressor"],
        X: Union[pd.DataFrame, npt.NDArray[np.float32], None] = None,
        y: Union[pd.Series, npt.NDArray[Any], None] = None,
        **kwargs: Any,
    ) -> None:
        """Set appropriate loss function if not explicitly provided.

        Delegates to ``net._set_loss(y)`` which is implemented separately
        by ``NODEClassifier`` and ``NODERegressor``.
        """
        if getattr(net, "_user_provided_criterion", False):
            return

        net._set_loss(y)


# ==============================================================================
# NODE BACKBONE - DEPENDS ON DENSE ODST BLOCK AND EMBEDDING
# ==============================================================================


class NODEBackbone(nn.Module):
    """NODE backbone: assembles Embedding + Dense ODST Block from a config namespace.

    This class is used internally by ``NODEModel`` (PyTorch Tabular style) and
    constructs the core computation graph:  Dense ODST layers with sparse
    activation functions.  Embedding is built lazily via ``_build_embedding_layer``.

    Args:
        config: Namespace / object with attributes:
            ``continuous_dim``, ``embedded_cat_dim``, ``embedding_dims``,
            ``embedding_dropout``, ``batch_norm_continuous_input``,
            ``num_trees``, ``num_layers``, ``output_dim``,
            ``additional_tree_output_dim``, ``max_layers_retained``,
            ``input_dropout``, ``depth``, ``choice_function``,
            ``bin_function``, ``initialize_response``,
            ``initialize_selection_logits``, ``threshold_init_beta``,
            ``threshold_init_cutoff``.
                Optional ``tree_chunk_size`` defaults to 256; ``None`` disables tree chunking.
    """

    def __init__(self, config: Any, **kwargs: Any) -> None:
        """Build the Dense ODST block (and its activation/binning functions) from `config`."""
        super().__init__()
        self.hparams = config

        self.hparams.node_input_dim = (self.hparams.continuous_dim or 0) + (self.hparams.embedded_cat_dim or 0)

        choice_func, bin_func = _resolve_node_activation_functions(
            self.hparams.choice_function, self.hparams.bin_function
        )

        self.dense_block = DenseODSTBlock(
            input_dim=self.hparams.node_input_dim,
            num_trees=self.hparams.num_trees,
            num_layers=self.hparams.num_layers,
            tree_output_dim=self.hparams.output_dim + self.hparams.additional_tree_output_dim,
            max_layers_retained=self.hparams.max_layers_retained,
            input_dropout=self.hparams.input_dropout,
            depth=self.hparams.depth,
            choice_function=choice_func,
            bin_function=bin_func,
            initialize_response_=getattr(nn.init, self.hparams.initialize_response + "_"),
            initialize_selection_logits_=getattr(nn.init, self.hparams.initialize_selection_logits + "_"),
            threshold_init_beta=self.hparams.threshold_init_beta,
            threshold_init_cutoff=self.hparams.threshold_init_cutoff,
            tree_chunk_size=getattr(self.hparams, "tree_chunk_size", 256),
        )
        self.output_dim = self.hparams.output_dim + self.hparams.additional_tree_output_dim

    def _build_embedding_layer(self) -> Embedding1dLayer:
        """Create the embedding layer for continuous + categorical features."""
        return Embedding1dLayer(
            continuous_dim=self.hparams.continuous_dim,
            categorical_embedding_dims=self.hparams.embedding_dims,
            embedding_dropout=self.hparams.embedding_dropout,
            batch_norm_continuous_input=self.hparams.batch_norm_continuous_input,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pass features through the Dense ODST Block.

        Args:
            x: Embedded features ``[batch_size, node_input_dim]``.

        Returns:
            Tree outputs ``[batch_size, num_layers * num_trees, tree_output_dim]``.
        """
        x = self.dense_block(x)
        return x


# Note: MLPHead and FlowHead are imported from standalone modules.


class LinearHead(nn.Module):
    """Single linear projection from flattened tree outputs to ``output_dim``.

    Args:
        input_dim: Expected flattened dimension ``num_layers * num_trees * tree_output_dim``.
        output_dim: Target prediction dimension.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """Create the linear projection from `input_dim` flattened tree outputs to `output_dim`."""
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.net = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten ``[batch, trees, dim]`` → ``[batch, trees*dim]`` and project."""
        return self.net(x.reshape(x.shape[0], -1))


class NODEModel(nn.Module):
    """Full NODE model following PyTorch Tabular conventions.

    Composes ``embedding_layer → backbone (Dense ODST) → head`` and
    supports data-aware initialization of ODST thresholds.

    Note:
        This class is **not** used by the sklearn-compatible wrappers
        (``NODEClassifier`` / ``NODERegressor``).  Those use
        ``CompletePyTorchTabularNODE`` directly.  This class exists for
        PyTorch Tabular integration.
    """

    def __init__(self, config: Any, **kwargs: Any) -> None:
        """Store the config namespace and build the embedding/backbone/head submodules."""
        super().__init__()
        self.hparams = config
        self._build_network()

    def data_aware_initialization(self, datamodule: Any) -> None:
        """Performs data-aware initialization for NODE."""
        module_logger.info(
            "Data Aware Initialization of NODE using a forward pass with "
            f"{self.hparams.data_aware_init_batch_size} batch size...."
        )
        # Need a big batch to initialize properly
        alt_loader = datamodule.train_dataloader(batch_size=self.hparams.data_aware_init_batch_size)
        batch = next(iter(alt_loader))
        for k, v in batch.items():
            if isinstance(v, list) and (len(v) == 0):
                continue
            if not isinstance(v, list) and hasattr(v, "to"):
                batch[k] = v.to(self.device)

        # single forward pass to initialize the ODST
        with torch.no_grad():
            self(batch)

    @property
    def backbone(self) -> NODEBackbone:
        """The Dense ODST backbone submodule."""
        return self._backbone

    @property
    def embedding_layer(self) -> Embedding1dLayer:
        """The continuous/categorical embedding submodule."""
        return self._embedding_layer

    @property
    def head(self) -> nn.Module:
        """The prediction head submodule (subset/linear/mlp/flow)."""
        return self._head

    def _build_network(self) -> None:
        """Construct the backbone, embedding layer, and head, and wire them onto this module."""
        self._backbone = NODEBackbone(self.hparams)
        # Embedding Layer
        self._embedding_layer = self._backbone._build_embedding_layer()
        # Build the appropriate head based on head_type
        self._head = self._build_head()

    def _build_head(self) -> nn.Module:
        """Build the appropriate head based on head_type configuration."""
        head_type = getattr(self.hparams, "head_type", "subset")

        # Calculate head input dimension
        # Tree outputs are: [batch_size, num_layers, num_trees, total_output_dim]
        # Head input is the flattened tree outputs: num_layers * num_trees * total_output_dim
        head_input_dim = self.hparams.num_layers * self.hparams.num_trees * self.hparams.total_output_dim
        head_output_dim = self.hparams.output_dim

        if head_type == "subset":
            # Original NODE behavior - subset and mean
            return Lambda(self.subset)
        elif head_type == "linear":
            # Linear head (tree dropout applied before head)
            return LinearHead(head_input_dim, head_output_dim)
        elif head_type == "mlp":
            mlp_hidden_dims = getattr(self.hparams, "mlp_hidden_dims", None)
            mlp_dropout = getattr(self.hparams, "mlp_dropout", 0)
            return MLPHead(head_input_dim, head_output_dim, mlp_hidden_dims, dropout=mlp_dropout, norm="none")
        elif head_type == "flow":
            # Flow head for probabilistic regression (tree dropout applied before head)
            flow_type = getattr(self.hparams, "flow_type", "NSF")
            flow_transforms = getattr(self.hparams, "flow_transforms", 3)
            flow_bins = getattr(self.hparams, "flow_bins", 8)
            flow_degree = getattr(self.hparams, "flow_degree", 16)
            flow_signal = getattr(self.hparams, "flow_signal", 16)
            flow_components = getattr(self.hparams, "flow_components", 8)
            return FlowHead(
                head_input_dim,
                head_output_dim,
                flow_type=flow_type,
                flow_transforms=flow_transforms,
                flow_bins=flow_bins,
                flow_degree=flow_degree,
                flow_signal=flow_signal,
                flow_components=flow_components,
            )
        else:
            raise ValueError(f"Unsupported head_type: {head_type}")

    def subset(self, x: torch.Tensor) -> torch.Tensor:
        """Subset head: slice first ``output_dim`` dims and average across trees."""
        return x[..., : self.hparams.output_dim].mean(dim=-2)

    def forward(self, x_dict: Dict[str, Optional[torch.Tensor]]) -> torch.Tensor:
        """Embedding → backbone → head."""
        x = self.embedding_layer(x_dict)
        x = self.backbone(x)
        x = self.head(x)
        return x


class CompletePyTorchTabularNODE(nn.Module):
    r"""
    Complete NODE module: Embedding → Dense ODST Blocks → Head → Output.

    This is the ``nn.Module`` instantiated by ``NODEClassifier`` and
    ``NODERegressor`` via Skorch.  It combines differentiable oblivious
    decision trees with sparse activations for deep learning on tabular data.

    Supports:
    - Continuous and categorical features (via embedding layer)
    - Multiple head types: ``subset``, ``linear``, ``mlp``, ``flow``
    - Classification and regression tasks
    - Tree-level dropout for regularisation

    Args:
        input_dim: Number of input features (``None`` until auto-detected).
        output_dim: Prediction dimension (classes for clf, targets for reg).
        num_layers: Number of stacked ODST layers with dense connections.
        num_trees: Number of oblivious decision trees per layer.
        tree_chunk_size: Maximum trees per feature-selection, routing, and initialization slice (default 256).
            Smaller positive integers reduce working memory at a runtime cost.
            ``None`` disables chunking and its gradient checkpointing.
            Every tree still uses all input features and all initialization samples.
        additional_tree_output_dim: Extra per-tree output dimensions beyond
            ``output_dim``.  Acts as auxiliary capacity during training;
            only the ``subset`` head discards them at inference.
        depth: Tree depth — each tree has 2\ :sup:`depth` leaves.
        choice_function: Sparse feature selector (``"entmax15"`` or ``"sparsemax"``).
        bin_function: Soft binning function (``"entmoid15"`` or ``"sparsemoid"``).
        max_layers_retained: Cap on how many previous layers are seen by the current layer (None = all).
        input_dropout: Feature-wise dropout on the input of every ODST layer.
        input_dropout_only_input: If True, apply input dropout only to original
            input features; if False, include between-layer tree outputs.
        head_type: Prediction head — ``"subset"``, ``"linear"``, ``"mlp"``, or ``"flow"``.
        mlp_hidden_dims: Hidden sizes for MLP head (``None`` = auto funnel).
        mlp_dropout: Dropout inside MLP head.
        mlp_activation: Activation for MLP head (``"ReLU"``, ``"GELU"``, ``"LeakyReLU"``).
        tree_dropout: Probability of dropping entire trees.
        tree_dropout_only_head: If True, apply tree dropout only before the head;
            if False, apply it to every ODST layer output.
        flow_type: Normalizing flow architecture
            (``"GMM"``, ``"NICE"``, ``"NAF"``,
            ``"UNAF"``, ``"NSF"``, ``"BPF"``).
            ``"NICE"`` uses Zuko's default affine coupling transformations.
        flow_transforms: Number of flow transformation layers
            (NICE, NAF, UNAF, NSF, BPF).
        flow_bins: Number of spline bins for NSF.
        flow_degree: Polynomial degree for BPF (default 16).
        flow_signal: Hidden signal dimension for NAF/UNAF (default 16).
        flow_components: Number of mixture components for GMM (default 8).
    """

    def __init__(
        self,
        input_dim: Optional[int],
        output_dim: int,
        num_layers: int = 1,
        num_trees: int = 2048,
        additional_tree_output_dim: int = 3,
        depth: int = 6,
        choice_function: str = "entmax15",  # "entmax15" or "sparsemax"
        bin_function: str = "entmoid15",  # "entmoid15" or "sparsemoid"
        max_layers_retained: Optional[int] = None,  # None = all layers, 1 = only previous layer, etc.
        input_dropout: float = 0.0,
        input_dropout_only_input: bool = False,
        initialize_response: str = "normal",  # "uniform" or "normal"
        initialize_selection_logits: str = "uniform",  # "uniform" or "normal"
        threshold_init_beta: float = 1.0,
        threshold_init_cutoff: float = 1.0,
        embedding_dropout: float = 0.0,
        batch_norm_continuous_input: bool = False,
        head_type: str = "subset",  # "subset", "linear", "mlp", or "flow"
        mlp_hidden_dims: Optional[List[int]] = None,  # e.g. [512, 256]; None = auto funnel
        mlp_dropout: float = 0.1,  # only used when head_type="mlp"
        mlp_activation: str = "ReLU",  # "ReLU", "GELU", or "LeakyReLU"; only for head_type="mlp"
        tree_dropout: float = 0.0,  # drop entire trees (regularization)
        tree_dropout_only_head: bool = True,
        flow_type: str = "NSF",  # Flow architecture; only for head_type="flow"
        flow_transforms: int = 3,  # Transform layers (NICE, NAF, UNAF, NSF, BPF)
        flow_bins: int = 8,  # Spline bins (NSF)
        flow_degree: int = 16,  # Polynomial degree (BPF)
        flow_signal: int = 16,  # Hidden signal dim (NAF, UNAF)
        flow_components: int = 8,  # Mixture components (GMM)
        categorical_indices: Optional[List[int]] = None,
        categorical_embedding_dims: Optional[List[Tuple[int, int]]] = None,
        tree_chunk_size: Optional[int] = 256,
    ) -> None:
        """Configure and build the embedding, Dense ODST backbone, and head (see class docstring for args)."""
        super().__init__()
        validate_tree_chunk_size(tree_chunk_size)
        validate_dropout_rates(
            input_dropout=input_dropout,
            tree_dropout=tree_dropout,
            mlp_dropout=mlp_dropout,
            embedding_dropout=embedding_dropout,
        )

        # Store configuration
        self.input_dim = input_dim
        self.categorical_indices = list(categorical_indices or [])
        self.continuous_indices = [index for index in range(input_dim or 0) if index not in self.categorical_indices]
        self.continuous_dim = len(self.continuous_indices)
        self.embedding_dims = list(categorical_embedding_dims or [])
        if len(self.categorical_indices) != len(self.embedding_dims):
            raise ValueError("Each categorical input requires an embedding dimension.")
        self.embedded_cat_dim = sum(dimension for _, dimension in self.embedding_dims)
        self.embedding_dropout = embedding_dropout
        self.batch_norm_continuous_input = batch_norm_continuous_input
        self.output_dim = output_dim
        self.head_type = head_type
        self.mlp_hidden_dims = mlp_hidden_dims
        self.mlp_dropout = mlp_dropout
        self.mlp_activation = mlp_activation
        self.tree_dropout = tree_dropout
        self.tree_dropout_only_head = tree_dropout_only_head
        self.flow_type = flow_type
        self.flow_transforms = flow_transforms
        self.flow_bins = flow_bins
        self.flow_degree = flow_degree
        self.flow_signal = flow_signal
        self.flow_components = flow_components

        # ODST parameters
        self.additional_tree_output_dim = additional_tree_output_dim
        self.num_trees = num_trees
        self.num_layers = num_layers
        self.depth = depth
        self.max_layers_retained = max_layers_retained
        self.tree_chunk_size = tree_chunk_size
        self.input_dropout = input_dropout
        self.input_dropout_only_input = input_dropout_only_input
        self.choice_function = choice_function
        self.bin_function = bin_function
        self.initialize_response = initialize_response
        self.initialize_selection_logits = initialize_selection_logits
        self.threshold_init_beta = threshold_init_beta
        self.threshold_init_cutoff = threshold_init_cutoff

        # Total input dim for ODST (continuous + categorical embeddings)
        # input_dim/output_dim can be None initially — InputShapeSetter callback sets them
        self.node_input_dim = (self.continuous_dim or 0) + (self.embedded_cat_dim or 0)
        self._build_modules()

    def _build_modules(self) -> None:
        """Build the dense block, embedding layer, and head when input_dim is known."""
        choice_func, bin_func = _resolve_node_activation_functions(self.choice_function, self.bin_function)

        # Dense ODST Block
        self.dense_block = DenseODSTBlock(
            input_dim=self.node_input_dim,
            num_trees=self.num_trees,
            num_layers=self.num_layers,
            tree_output_dim=self.output_dim + self.additional_tree_output_dim,
            max_layers_retained=self.max_layers_retained,
            input_dropout=self.input_dropout,
            input_dropout_only_input=self.input_dropout_only_input,
            tree_dropout=self.tree_dropout,
            tree_dropout_only_head=self.tree_dropout_only_head,
            depth=self.depth,
            choice_function=choice_func,
            bin_function=bin_func,
            initialize_response_=getattr(nn.init, self.initialize_response + "_"),
            initialize_selection_logits_=getattr(nn.init, self.initialize_selection_logits + "_"),
            threshold_init_beta=self.threshold_init_beta,
            threshold_init_cutoff=self.threshold_init_cutoff,
            tree_chunk_size=self.tree_chunk_size,
        )

        # Embedding layer
        continuous_dim_for_embedding: int = self.continuous_dim if self.continuous_dim is not None else 1
        self.embedding_layer = Embedding1dLayer(
            continuous_dim=continuous_dim_for_embedding,
            categorical_embedding_dims=self.embedding_dims,
            embedding_dropout=self.embedding_dropout,
            batch_norm_continuous_input=self.batch_norm_continuous_input,
        )

        # Output head
        if self.head_type == "subset":
            self.head = Lambda(self.subset)

        elif self.head_type == "linear":
            total_output_dim: int = self.output_dim + self.additional_tree_output_dim
            linear_input_dim: int = self.num_layers * self.num_trees * total_output_dim
            self.head = LinearHead(input_dim=linear_input_dim, output_dim=self.output_dim)

        elif self.head_type == "mlp":
            total_output_dim: int = self.output_dim + self.additional_tree_output_dim
            mlp_input_dim: int = self.num_layers * self.num_trees * total_output_dim
            self.head = MLPHead(
                input_dim=mlp_input_dim,
                output_dim=self.output_dim,
                hidden_dims=self.mlp_hidden_dims,
                dropout=self.mlp_dropout,
                activation=self.mlp_activation,
                norm="none",  # ODST outputs need no extra batch norm; avoids crash on single-sample batch
            )

        elif self.head_type == "flow":
            total_output_dim: int = self.output_dim + self.additional_tree_output_dim
            flow_input_dim: int = self.num_layers * self.num_trees * total_output_dim
            self.head = FlowHead(
                input_dim=flow_input_dim,
                output_dim=self.output_dim,
                flow_type=self.flow_type,
                flow_transforms=self.flow_transforms,
                flow_bins=self.flow_bins,
                flow_degree=self.flow_degree,
                flow_signal=self.flow_signal,
                flow_components=self.flow_components,
            )

        else:
            raise ValueError(f"Unsupported head_type: {self.head_type}. Choose 'subset', 'linear', 'mlp', or 'flow'.")

    def subset(self, x: torch.Tensor) -> torch.Tensor:
        """Original NODE head: take first ``output_dim`` dims and mean across trees."""
        return x[..., : self.output_dim].mean(dim=-2)

    def forward_features(self, features: Tensor) -> Tensor:
        """Embed declared categories and compute tree representations before the prediction head."""
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected a 2D tensor with {self.input_dim} input features.")
        inputs = {
            "continuous": features[:, self.continuous_indices] if self.continuous_indices else None,
            "categorical": features[:, self.categorical_indices].long() if self.categorical_indices else None,
        }
        return self.dense_block(self.embedding_layer(inputs))

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass: raw features → embedding → ODST blocks → (tree dropout) → head.

        Args:
            x: [batch_size, input_dim]

        Returns:
            Predictions [batch_size, output_dim] (or flow distribution for flow heads).
        """
        x = self.forward_features(x)

        # Tree dropout: randomly drop entire trees during training.
        # With tree_dropout_only_head=False the dense block already dropped whole
        # trees as each layer produced them, so we must not draw a second mask here.
        if self.training and getattr(self, "tree_dropout", 0) > 0 and getattr(self, "tree_dropout_only_head", True):
            # x is [batch, num_layers * num_trees, tree_output_dim]; the mask has a
            # trailing singleton dim so one draw per tree covers all its outputs.
            mask = torch.bernoulli(torch.ones_like(x[..., :1]) * (1 - self.tree_dropout))
            x = x * mask / (1 - self.tree_dropout)

        x = self.head(x)
        return x


# ---------------------------------------------------------------------------
# Sklearn-compatible wrappers (skorch-based)
# ---------------------------------------------------------------------------


class _BaseNODEEstimator(NeuralNet, AbstractMotherPipeline):
    """
    Abstract base class for NODE estimators containing shared functionality.

    This class implements all common methods for both NODERegressor and NODEClassifier,
    reducing code duplication and ensuring consistent behavior across both estimators.

    ``tree_chunk_size`` defaults to 256 trees per feature-selection, routing, and
    initialization slice. Smaller positive integers reduce working memory;
    ``None`` disables chunking and checkpointing.
    This is a fixed resource setting, not an Optuna search-space parameter.

    Inherits from NeuralNet first to ensure proper MRO for sklearn compatibility methods.
    """

    # Type annotations for dynamic attributes added by InputOutputShapeSetter callback
    categorical_columns_: List[str]
    continuous_columns_: List[str]
    label_encoders_: dict
    target_encoder_: Optional[LabelEncoder]
    categorical_embedding_dims_: List[tuple]
    feature_names_: List[str]
    target_type_: str
    _prepare_data_for_node: Callable

    def _store_node_parameters(
        self,
        num_layers: int,
        num_trees: int,
        additional_tree_output_dim: int,
        depth: int,
        choice_function: str,
        bin_function: str,
        max_layers_retained: Optional[int],
        input_dropout: float,
        initialize_response: str,
        initialize_selection_logits: str,
        threshold_init_beta: float,
        threshold_init_cutoff: float,
        embedding_dropout: float,
        batch_norm_continuous_input: bool,
        head_type: str,
        mlp_hidden_dims: Optional[List[int]],
        mlp_dropout: float,
        mlp_activation: str,
        tree_dropout: float,
        flow_type: str,
        flow_transforms: int,
        flow_bins: int,
        flow_degree: int,
        flow_signal: int,
        flow_components: int,
        batch_size_tuning_upper_bound: Optional[int],
        callbacks: Optional[List[Any]],
        cat_features: Optional[List[str]] = None,
        input_dropout_only_input: bool = False,
        tree_dropout_only_head: bool = True,
        tree_chunk_size: Optional[int] = 256,
    ) -> None:
        """Persist all NODE-specific parameters as instance attributes.

        This is required for ``sklearn.clone()`` which re-creates the
        estimator from ``get_params()`` → ``__init__(**params)``.
        """
        validate_tree_chunk_size(tree_chunk_size)
        _resolve_node_activation_functions(choice_function, bin_function)
        validate_dropout_rates(
            input_dropout=input_dropout,
            tree_dropout=tree_dropout,
            mlp_dropout=mlp_dropout,
            embedding_dropout=embedding_dropout,
        )
        self.num_layers = num_layers
        self.num_trees = num_trees
        self.additional_tree_output_dim = additional_tree_output_dim
        self.depth = depth
        self.choice_function = choice_function
        self.bin_function = bin_function
        self.max_layers_retained = max_layers_retained
        self.tree_chunk_size = tree_chunk_size
        self.input_dropout = input_dropout
        self.input_dropout_only_input = input_dropout_only_input
        self.initialize_response = initialize_response
        self.initialize_selection_logits = initialize_selection_logits
        self.threshold_init_beta = threshold_init_beta
        self.threshold_init_cutoff = threshold_init_cutoff
        self.embedding_dropout = embedding_dropout
        self.batch_norm_continuous_input = batch_norm_continuous_input
        self.head_type = head_type
        self.mlp_hidden_dims = mlp_hidden_dims
        self.mlp_dropout = mlp_dropout
        self.mlp_activation = mlp_activation
        self.tree_dropout = tree_dropout
        self.tree_dropout_only_head = tree_dropout_only_head
        self.flow_type = flow_type
        self.flow_transforms = flow_transforms
        self.flow_bins = flow_bins
        self.flow_degree = flow_degree
        self.flow_signal = flow_signal
        self.flow_components = flow_components
        self.batch_size_tuning_upper_bound = batch_size_tuning_upper_bound
        self.cat_features = cat_features
        self.callbacks = callbacks
        self._original_callbacks = callbacks

    def _batch_size_candidates(self) -> List[int]:
        """Build batch-size candidates for tuning from an optional upper bound.

        If ``batch_size_tuning_upper_bound`` is unset, tuning keeps a single
        fixed candidate equal to the estimator's current ``batch_size``.
        When an upper bound is provided, tuning starts from the user-provided
        ``batch_size`` and repeatedly doubles it until the bound is reached.
        """
        upper_bound = getattr(self, "batch_size_tuning_upper_bound", None)
        start_batch_size = int(self.batch_size)

        # -1 (all rows in one batch) is not a positive size and cannot be doubled towards the bound.
        if upper_bound is None or start_batch_size <= 0:
            return [start_batch_size]

        if upper_bound < 64:
            raise ValueError("batch_size_tuning_upper_bound must be >= 64 when provided")
        if start_batch_size > int(upper_bound):
            raise ValueError("batch_size must be <= batch_size_tuning_upper_bound when provided")

        candidates = [start_batch_size]
        next_candidate = start_batch_size * 2
        while next_candidate <= int(upper_bound):
            candidates.append(next_candidate)
            next_candidate *= 2
        unique_sorted = sorted(set(candidates))
        return unique_sorted if unique_sorted else [start_batch_size]

    def _prepare_callbacks(self, callbacks: Optional[List[Any]], train_split: Optional[Any] = None) -> List[Any]:
        """Ensure essential callbacks are present.

        Always injects:
        - ``InputOutputShapeSetter`` – auto-detects input/output dimensions and
          applies the declared ``cat_features`` as categorical columns
        - ``LossFunctionSetter`` – configures criterion based on head_type

        When a validation split is active (``train_split`` is not None),
        also injects:
        - ``EarlyStopping`` (patience=20, monitor valid_loss)
        """
        callbacks_list = callbacks[:] if callbacks is not None else []
        callback_objects = [callback[1] if isinstance(callback, tuple) else callback for callback in callbacks_list]
        has_shape_setter = any(isinstance(callback, InputOutputShapeSetter) for callback in callback_objects)
        has_loss_setter = any(isinstance(callback, LossFunctionSetter) for callback in callback_objects)

        if not has_shape_setter:
            callbacks_list = [
                InputOutputShapeSetter(categorical_columns=getattr(self, "cat_features", None))
            ] + callbacks_list
        if not has_loss_setter:
            callbacks_list = [LossFunctionSetter()] + callbacks_list

        # Only add early-stopping when validation data exists
        if train_split is not None:
            if not any(isinstance(cb, EarlyStopping) for cb in callbacks_list):
                callbacks_list.append(EarlyStopping(patience=_EARLY_STOPPING_PATIENCE, monitor="valid_loss"))
        return callbacks_list

    @property
    def _is_flow_head(self) -> bool:
        """Check whether the fitted module uses a flow head."""
        return hasattr(self, "module_") and hasattr(self.module_, "head_type") and self.module_.head_type == "flow"

    @property
    def _supports_flow_configuration(self) -> bool:
        """Whether this estimator should expose flow configuration parameters."""
        return True

    def initialize_module(self) -> "_BaseNODEEstimator":
        """Build the module in float32 whatever torch's global default dtype is.

        Inputs are always prepared as float32 and the tree buffers are float32, so parameters
        created under ``torch.set_default_dtype(torch.float64)`` would fail with a dtype mismatch.
        """
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            return super().initialize_module()  # type: ignore[no-any-return]
        finally:
            torch.set_default_dtype(previous)

    def _has_active_dropout(self, *, include_mlp: bool = True) -> bool:
        """Check whether any dropout source is configured with a non-zero rate.

        Args:
            include_mlp: Whether to count MLP-head dropout. Set to ``False``
                when checking dropout for flow heads (MLP dropout is irrelevant).
        """
        if hasattr(self, "module_"):
            if self.module_.tree_dropout_only_head and self.module_.tree_dropout > 0:
                return True
            for block in self.module_.modules():
                if isinstance(block, DenseODSTBlock) and (
                    block.input_dropout > 0 or (not block.tree_dropout_only_head and block.tree_dropout > 0)
                ):
                    return True
            if (
                include_mlp
                and getattr(self.module_, "head_type", None) == "mlp"
                and any(isinstance(layer, nn.Dropout) and layer.p > 0 for layer in self.module_.head.modules())
            ):
                return True
            embedding_layer = getattr(self.module_, "embedding_layer", None)
            if (
                getattr(embedding_layer, "cat_embedding_layers", None) is not None
                and getattr(embedding_layer, "embedding_dropout", 0) > 0
                and embedding_layer.embedding_dropout_layer.p > 0
            ):
                return True
        return False

    @contextmanager
    def _temporary_dropout_rates(
        self,
        *,
        input_dropout: Optional[float] = None,
        tree_dropout: Optional[float] = None,
    ) -> Iterator[None]:
        """Temporarily override custom NODE dropout rates during inference.

        ``None`` preserves the fitted rate. Overrides are restored even when a
        prediction call fails and deliberately do not affect MLP-head dropout.
        """
        overrides = {"input_dropout": input_dropout, "tree_dropout": tree_dropout}
        for name, value in overrides.items():
            if value is not None and not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0.0, 1.0), got {value}.")

        if all(value is None for value in overrides.values()):
            yield
            return

        components = [self, self.module_]
        components.extend(module for module in self.module_.modules() if isinstance(module, DenseODSTBlock))
        original_rates = [
            (component, {name: getattr(component, name) for name in overrides}) for component in components
        ]
        try:
            for name, value in overrides.items():
                if value is not None:
                    for component in components:
                        setattr(component, name, value)
            yield
        finally:
            for component, rates in original_rates:
                for name, value in rates.items():
                    setattr(component, name, value)

    def _warn_zero_dropout_mc(self, context: str) -> None:
        """Warn when MC-dropout uncertainty is requested with all dropouts disabled."""
        msg = (
            f"{context}: input_dropout, tree_dropout, and relevant head dropout are all 0. "
            "MC-dropout repeats are deterministic, so variance-based epistemic uncertainty "
            "collapses to zero. Set at least one dropout > 0 during training, or pass "
            "input_dropout=<rate> and/or tree_dropout=<rate> to predict_uncertainty() "
            "for a temporary inference-time override."
        )
        module_logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)

    def _prepare_fit_X(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Encode training inputs with the same configured encoder used for prediction."""
        # Re-check at fit time: set_params and direct attribute assignment can change batch_size after
        # construction, and an invalid value would otherwise only fail deep inside training.
        self.batch_size = validate_batch_size(self.batch_size)
        if not isinstance(X, pd.DataFrame):
            X = np.asarray(X, dtype=np.float32)
            if X.ndim != 2:
                raise ValueError("Expected a 2D array of features.")
        # Direct attribute assignment can replace the prepared list and drop the injected callbacks.
        self.callbacks = self._prepare_callbacks(self.callbacks, train_split=self.train_split)
        callback_objects = [callback[1] if isinstance(callback, tuple) else callback for callback in self.callbacks]
        shape_setter = next(callback for callback in callback_objects if isinstance(callback, InputOutputShapeSetter))
        shape_setter.continuous_columns_, shape_setter.categorical_columns_ = shape_setter._detect_feature_types(X)
        shape_setter._setup_categorical_encoders(X)
        return shape_setter._prepare_data_for_node(X)

    def _prepare_fit_y(self, y: Any, *, fit_encoder: bool) -> npt.NDArray[Any]:
        """Convert targets to the dtype the criterion expects; implemented by each estimator."""
        raise NotImplementedError

    def partial_fit(self, X: Any, y: Any = None, classes: Any = None, **fit_params: Any) -> "_BaseNODEEstimator":
        """Continue training on raw inputs, encoding them like :meth:`fit`.

        The first call on an unfitted estimator learns the feature and target encoders; later calls reuse them, so
        the learned embeddings keep their meaning.
        """
        if fit_params.get("_routing_method") != "fit":  # fit() has already prepared X and y
            fitted = self.initialized_ and hasattr(self, "feature_names_")
            X = self._prepare_input_data(X) if fitted else self._prepare_fit_X(X)
            y = self._prepare_fit_y(y, fit_encoder=not fitted)
        return super().partial_fit(X, y, classes=classes, **fit_params)  # type: ignore[no-any-return]

    def _build_skorch_init_params(
        self,
        *,
        output_dim_placeholder: int,
        criterion: type,
        optimizer: type,
        lr: float,
        max_epochs: int,
        batch_size: int,
        iterator_train__shuffle: bool,
        train_split: Optional[Any],
        callbacks_list: List[Any],
        device: str,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Build the ``kwargs`` dict for ``super().__init__()`` (Skorch).

        Centralises the ~30 ``module__*`` parameter assignments that are
        identical between ``NODERegressor`` and ``NODEClassifier``.
        """
        return dict(
            module=CompletePyTorchTabularNODE,
            module__input_dim=1,  # placeholder — auto-detected
            module__output_dim=output_dim_placeholder,
            module__num_layers=self.num_layers,
            module__num_trees=self.num_trees,
            module__additional_tree_output_dim=self.additional_tree_output_dim,
            module__depth=self.depth,
            module__choice_function=self.choice_function,
            module__bin_function=self.bin_function,
            module__max_layers_retained=self.max_layers_retained,
            module__tree_chunk_size=self.tree_chunk_size,
            module__input_dropout=self.input_dropout,
            module__input_dropout_only_input=self.input_dropout_only_input,
            module__initialize_response=self.initialize_response,
            module__initialize_selection_logits=self.initialize_selection_logits,
            module__threshold_init_beta=self.threshold_init_beta,
            module__threshold_init_cutoff=self.threshold_init_cutoff,
            module__embedding_dropout=self.embedding_dropout,
            module__batch_norm_continuous_input=self.batch_norm_continuous_input,
            module__head_type=self.head_type,
            module__mlp_hidden_dims=self.mlp_hidden_dims,
            module__mlp_dropout=self.mlp_dropout,
            module__mlp_activation=self.mlp_activation,
            module__tree_dropout=self.tree_dropout,
            module__tree_dropout_only_head=self.tree_dropout_only_head,
            module__flow_type=self.flow_type,
            module__flow_transforms=self.flow_transforms,
            module__flow_bins=self.flow_bins,
            module__flow_degree=self.flow_degree,
            module__flow_signal=self.flow_signal,
            module__flow_components=self.flow_components,
            criterion=criterion,
            optimizer=optimizer,
            lr=lr,
            max_epochs=max_epochs,
            batch_size=validate_batch_size(batch_size),
            iterator_train__shuffle=iterator_train__shuffle,
            train_split=train_split,
            callbacks=callbacks_list,
            device=device,
            **extra,
        )

    def _create_node_module(self, output_dim_placeholder: int = 1) -> "CompletePyTorchTabularNODE":
        """Instantiate ``CompletePyTorchTabularNODE`` from stored parameters.

        Uses placeholder values for ``input_dim`` / ``output_dim`` which are
        overwritten by ``InputOutputShapeSetter`` at train time.
        """
        return CompletePyTorchTabularNODE(
            input_dim=1,  # Placeholder - auto-detected by InputOutputShapeSetter
            output_dim=output_dim_placeholder,  # Placeholder - auto-detected by InputOutputShapeSetter
            num_layers=self.num_layers,
            num_trees=self.num_trees,
            additional_tree_output_dim=self.additional_tree_output_dim,
            depth=self.depth,
            choice_function=self.choice_function,
            bin_function=self.bin_function,
            max_layers_retained=self.max_layers_retained,
            tree_chunk_size=self.tree_chunk_size,
            input_dropout=self.input_dropout,
            input_dropout_only_input=self.input_dropout_only_input,
            initialize_response=self.initialize_response,
            initialize_selection_logits=self.initialize_selection_logits,
            threshold_init_beta=self.threshold_init_beta,
            threshold_init_cutoff=self.threshold_init_cutoff,
            embedding_dropout=self.embedding_dropout,
            batch_norm_continuous_input=self.batch_norm_continuous_input,
            head_type=self.head_type,
            mlp_hidden_dims=self.mlp_hidden_dims,
            mlp_dropout=self.mlp_dropout,
            mlp_activation=self.mlp_activation,
            tree_dropout=self.tree_dropout,
            tree_dropout_only_head=self.tree_dropout_only_head,
            flow_type=self.flow_type,
            flow_transforms=self.flow_transforms,
            flow_bins=self.flow_bins,
            flow_degree=self.flow_degree,
            flow_signal=self.flow_signal,
            flow_components=self.flow_components,
        )

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """
        Get parameters for sklearn compatibility.

        Excludes dynamically constructed 'module' and 'module__*' params so
        sklearn clone() works correctly (our __init__ reconstructs the module).
        """
        # Skorch reports every attribute without a trailing underscore, including private fit state
        # (e.g. the bound feature encoder) that must not reach clone() or __init__.
        params = {key: value for key, value in super().get_params(deep=deep).items() if not key.startswith("_")}

        # Remove dynamically constructed parameters that shouldn't be passed to __init__
        params.pop("module", None)  # Module is constructed from NODE params

        # Remove all module__* parameters - they're created automatically in __init__ from NODE params
        # This prevents duplicate parameter errors during cloning
        params_to_remove = [key for key in params.keys() if key.startswith("module__")]
        for key in params_to_remove:
            params.pop(key, None)

        # Ensure we return the original callbacks list for sklearn compatibility
        if hasattr(self, "_original_callbacks"):
            params["callbacks"] = self._original_callbacks

        if not self._supports_flow_configuration:
            for key in (
                "flow_type",
                "flow_transforms",
                "flow_bins",
                "flow_degree",
                "flow_signal",
                "flow_components",
            ):
                params.pop(key, None)

        return params

    def set_params(self, **params: Any) -> "_BaseNODEEstimator":
        """
        Set parameters for sklearn compatibility.

        Syncs NODE architecture params to their module__ counterparts so
        skorch knows to re-initialize the module with new values.
        """
        for name in ("tree_chunk_size", "module__tree_chunk_size"):
            if name in params:
                validate_tree_chunk_size(params[name])
        if "batch_size" in params:
            params["batch_size"] = validate_batch_size(params["batch_size"])
        if "mlp_hidden_dims" in params and params["mlp_hidden_dims"] is None:
            params["mlp_hidden_dims"] = list(_DEFAULT_MLP_HIDDEN_DIMS)
        if "callbacks" in params:
            self._original_callbacks = params["callbacks"]
            params["callbacks"] = self._prepare_callbacks(
                params["callbacks"], train_split=params.get("train_split", self.train_split)
            )
        dropout_parameters = {"input_dropout", "tree_dropout", "mlp_dropout", "embedding_dropout"}
        validate_dropout_rates(
            **{
                name.removeprefix("module__"): value
                for name, value in params.items()
                if name.removeprefix("module__") in dropout_parameters
            }
        )
        if "criterion" in params:
            default_criterion = nn.CrossEntropyLoss if isinstance(self, NeuralNetClassifier) else nn.MSELoss
            self._user_provided_criterion = params["criterion"] is not default_criterion
        if "cat_features" in params:
            for callback in self.callbacks:
                callback = callback[1] if isinstance(callback, tuple) else callback
                if isinstance(callback, InputOutputShapeSetter):
                    callback.categorical_columns = params["cat_features"]
        if not self._supports_flow_configuration:
            if "flow" in (params.get("head_type"), params.get("module__head_type")):
                raise ValueError(
                    "head_type='flow' is not supported for classification. "
                    "Flow heads are only available for NODERegressor."
                )
            invalid_flow_params = sorted(k for k in params if k.startswith("flow_"))
            if invalid_flow_params:
                raise TypeError(
                    "NODEClassifier.set_params() got unexpected keyword argument(s): "
                    f"{invalid_flow_params}. Flow configuration is only supported by "
                    "NODERegressor(head_type='flow')."
                )

        # List of NODE parameters that need to be synced to module
        node_params = [
            "num_layers",
            "num_trees",
            "additional_tree_output_dim",
            "depth",
            "choice_function",
            "bin_function",
            "max_layers_retained",
            "tree_chunk_size",
            "input_dropout",
            "input_dropout_only_input",
            "initialize_response",
            "initialize_selection_logits",
            "threshold_init_beta",
            "threshold_init_cutoff",
            "embedding_dropout",
            "batch_norm_continuous_input",
            "head_type",
            "mlp_hidden_dims",
            "mlp_dropout",
            "mlp_activation",
            "tree_dropout",
            "tree_dropout_only_head",
            "flow_type",
            "flow_transforms",
            "flow_bins",
            "flow_degree",
            "flow_signal",
            "flow_components",
        ]

        # For each NODE parameter being set, also set the module__ version
        # This ensures skorch re-initializes the module with the new parameter
        params_to_add = {}
        for param_name in node_params:
            if param_name in params:
                # Also set module__param_name so skorch passes it to module __init__
                params_to_add[f"module__{param_name}"] = params[param_name]

        # Merge the additional module__ parameters
        params.update(params_to_add)

        iterator_params = {
            name: params.pop(name)
            for name in list(params)
            if name in {"iterator_train", "iterator_valid"} or name.startswith(("iterator_train__", "iterator_valid__"))
        }
        result = super().set_params(**params)
        for name, value in iterator_params.items():
            setattr(self, name, value)
            self._params_to_validate.add(name)
        if iterator_params and self.initialized_:
            self._validate_params()
        return result

    def __sklearn_clone__(self) -> "_BaseNODEEstimator":
        """Custom sklearn cloning: excludes 'module' which is constructed dynamically."""
        # Get clean parameters without 'module'
        params = copy.deepcopy(self.get_params(deep=False))

        # Create new instance with clean parameters
        return self.__class__(**params)

    def _prepare_input_data(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Prepare input data for prediction, handling DataFrame inputs."""
        return self._prepare_data_for_node(X)

    def _get_inference_iterator(self, dataset: Any) -> Iterator[Any]:
        """Check rows actually delivered by inference loaders without restricting sampler classes."""
        kwargs = self.get_params_for("iterator_valid")
        batch_size = kwargs.setdefault("batch_size", self.batch_size)
        if batch_size == -1:
            kwargs["batch_size"] = len(dataset)
        auto_collation = batch_size is not None or kwargs.get("batch_sampler") is not None
        collate_fn = kwargs.get("collate_fn") or (default_collate if auto_collation else default_convert)
        kwargs["collate_fn"] = partial(_collate_inference_rows, collate_fn=collate_fn, auto_collation=auto_collation)
        iterator = self.iterator_valid(_IndexedInferenceDataset(dataset), **kwargs)
        next_row = 0
        for indexed_batch in iterator:
            if not isinstance(indexed_batch, (tuple, list)) or len(indexed_batch) != 2:
                raise ValueError(_INFERENCE_ROW_ERROR)
            row_indices, batch = indexed_batch
            if not isinstance(row_indices, Tensor) or row_indices.ndim != 1:
                raise ValueError(_INFERENCE_ROW_ERROR)
            batch_end = next_row + len(row_indices)
            expected = torch.arange(next_row, batch_end, device=row_indices.device)
            if batch_end > len(dataset) or not torch.equal(row_indices, expected):
                raise ValueError(_INFERENCE_ROW_ERROR)
            next_row = batch_end
            yield batch
        if next_row != len(dataset):
            raise ValueError(_INFERENCE_ROW_ERROR)

    def forward_iter(self, X: Any, training: bool = False, device: Any = "cpu") -> Iterator[Any]:
        """Apply row checks to prediction only; fitting retains Skorch's validation iterator."""
        if training:
            yield from super().forward_iter(X, training=True, device=device)
            return
        self.check_is_fitted()
        self._set_training(False)
        for batch in self._get_inference_iterator(self.get_dataset(X)):
            yield to_device(self.evaluation_step(batch, training=False), device=device)

    def get_embeddings(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """
        Extract learned representations from NODE tree layers (before the head).

        Useful for dimensionality reduction, transfer learning, clustering, and
        understanding learned representations.

        Args:
            X: Input data (n_samples, n_features).

        Returns:
            Flattened tree outputs (n_samples, num_layers * num_trees * total_output_dim).

        Raises:
            ValueError: If model has not been fitted.
        """
        import torch

        # Ensure model is fitted
        if not hasattr(self, "module_"):
            raise ValueError("Model must be fitted before extracting embeddings. Call .fit(X, y) first.")

        # Prepare input data (handle DataFrames, scaling, etc.)
        X_prepared = self._prepare_input_data(X)

        # Set model to evaluation mode
        self.module_.eval()

        batches = []
        model_device = next(self.module_.parameters()).device
        with torch.no_grad():
            for batch in self._get_inference_iterator(X_prepared):
                features = batch[0] if isinstance(batch, (tuple, list)) else batch
                tree_outputs = self.module_.forward_features(features.to(model_device))
                batches.append(tree_outputs.flatten(start_dim=1).cpu().numpy())

        if batches:
            return np.concatenate(batches, axis=0)
        output_width = (
            self.module_.num_layers
            * self.module_.num_trees
            * (self.module_.output_dim + self.module_.additional_tree_output_dim)
        )
        return np.empty((0, output_width), dtype=np.float32)

    def _to_target_units(self, predictions: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Hook: map raw module outputs to the units supplied to ``fit``.

        Identity here (the classifier does not scale). ``NODERegressor`` overrides it to undo
        target standardization, so the shared MC-dropout code needs no regressor-specific logic.
        """
        return predictions

    def _predict_uncertainty_mc_dropout(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        num_samples: int = 100,
        quantiles: Optional[List[float]] = None,
        return_dataframe: bool = False,
        use_std: bool = True,
        return_mean: bool = False,
    ) -> Union[npt.NDArray[np.float32], pd.DataFrame, Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
        """
        Monte Carlo Dropout for uncertainty estimation (shared by regressor and classifier).

        Performs multiple forward passes with dropout active to estimate prediction uncertainty.
        Uses the model's configured dropout settings (input_dropout, tree_dropout, mlp_dropout).
        If all dropouts are 0, falls back to deterministic prediction.

        Args:
            X: Input features
            num_samples: Number of forward passes with dropout (default: 100)
            quantiles: Optional quantiles to compute (e.g., [0.025, 0.5, 0.975])
            return_dataframe: If True, return DataFrame with std/IQR and quantile columns
            use_std: If True, use standard deviation; if False, use IQR (default: True)

        Returns:
            Array of std/IQR values or DataFrame with std/IQR and quantiles
        """
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        if return_mean and (quantiles is not None or return_dataframe):
            raise ValueError("return_mean cannot be combined with quantiles or return_dataframe.")
        # Determine if this is a classifier based on the instance type
        is_classifier = isinstance(self, NeuralNetClassifier)

        # Check if ANY dropout is configured in the model
        has_dropout = self._has_active_dropout(include_mlp=True)

        # If no dropout configured, fall back to regular predict
        if not has_dropout:
            self._warn_zero_dropout_mc("predict_uncertainty (MC-dropout)")
            if is_classifier:
                predictions = self.predict_proba(X)  # type: ignore
            else:
                predictions = self.predict(X)  # type: ignore

            if return_mean:
                return np.zeros_like(predictions), predictions

            # Return zeros for IQR since there's no uncertainty
            if quantiles and return_dataframe:
                output_dim = getattr(self.module_, "output_dim", 1)
                data_dict = {}

                uncertainty_key = "std" if use_std else "iqr"
                if is_classifier:
                    # Classifier: columns like class_0_std/class_0_iqr, class_0_q_0.025, etc.
                    for class_idx in range(output_dim):
                        data_dict[f"class_{class_idx}_{uncertainty_key}"] = np.zeros(len(predictions))
                        for q in quantiles:
                            data_dict[f"class_{class_idx}_q_{q}"] = predictions[:, class_idx]
                else:
                    # Regressor: columns like target_0_std/target_0_iqr or just std/iqr
                    if output_dim == 1:
                        data_dict[uncertainty_key] = np.zeros(len(predictions))
                        for q in quantiles:
                            data_dict[f"q_{q}"] = predictions if predictions.ndim == 1 else predictions.flatten()
                    else:
                        for target_idx in range(output_dim):
                            data_dict[f"target_{target_idx}_{uncertainty_key}"] = np.zeros(len(predictions))
                            for q in quantiles:
                                data_dict[f"target_{target_idx}_q_{q}"] = predictions[:, target_idx]
                return pd.DataFrame(data_dict)
            else:
                return np.zeros_like(
                    predictions
                    if predictions.ndim > 1
                    else predictions.reshape(-1, getattr(self.module_, "output_dim", 1))
                )

        # Use model's configured dropout settings for MC Dropout
        module_logger.info(f"MC Dropout: using model's dropout configuration for {num_samples} samples")

        # Get the model and ensure it's in eval mode
        model = self.module_
        model.eval()

        # Prepare input - use the callback's data preparation (bound during fit)
        X = self._prepare_data_for_node(X)

        # Keep the whole model in eval mode (so BatchNorm uses its running statistics
        # and every other stateful layer stays deterministic) and then switch ON
        # *only* the dropout mechanisms for MC-dropout. We deliberately do NOT put the
        # entire model into training mode, which previously also enabled BatchNorm
        # training and other train-only behaviour.
        model.eval()
        # tree_dropout is gated on the top module's own self.training flag.
        model.training = True
        for _m in model.modules():
            # input_dropout is gated on each DenseODSTBlock's self.training flag;
            # mlp_dropout is implemented with standard nn.Dropout layers.
            if isinstance(_m, (DenseODSTBlock, nn.Dropout)):
                _m.training = True

        all_predictions = []

        try:
            with torch.no_grad():
                for batch in self._get_inference_iterator(X):
                    features = batch[0] if isinstance(batch, (tuple, list)) else batch
                    features = features.to(self.device)
                    sample_predictions = []
                    for _ in range(num_samples):
                        predictions = model(features)
                        sample_predictions.append(predictions.detach().cpu().numpy())
                    all_predictions.append(np.stack(sample_predictions, axis=0))
        finally:
            model.eval()

        # Stack predictions: shape (num_samples, n_samples, n_outputs)
        all_predictions_np = np.concatenate(all_predictions, axis=1)
        # Uncertainty (std/IQR/quantiles) is computed in the units supplied to ``fit``.
        all_predictions_np = self._to_target_units(all_predictions_np)

        # Compute uncertainty measure across MC samples
        if use_std:
            # Standard deviation across MC samples
            uncertainty = np.std(all_predictions_np, axis=0)
        else:
            # IQR (75th - 25th percentile) across MC samples (more robust to outliers)
            q75 = np.percentile(all_predictions_np, 75, axis=0)
            q25 = np.percentile(all_predictions_np, 25, axis=0)
            uncertainty = q75 - q25

        # If no quantiles requested, return std/IQR only
        if return_mean:
            return uncertainty, all_predictions_np.mean(axis=0)
        if quantiles is None:
            # Flatten if single output dimension
            if hasattr(self, "module_") and getattr(self.module_, "output_dim", 1) == 1 and not is_classifier:
                return uncertainty.flatten()
            else:
                return uncertainty

        # Compute requested quantiles
        quantile_values = []
        for q in quantiles:
            q_vals = np.percentile(all_predictions_np, q * 100, axis=0)
            quantile_values.append(q_vals)

        # Build result based on return_dataframe flag
        if return_dataframe:
            output_dim = getattr(self.module_, "output_dim", 1)
            data_dict = {}
            uncertainty_key = "std" if use_std else "iqr"

            if is_classifier:
                # Classifier: columns like class_0_std/class_0_iqr, class_0_q_0.025, etc.
                for class_idx in range(output_dim):
                    data_dict[f"class_{class_idx}_{uncertainty_key}"] = uncertainty[:, class_idx]
                    for i, q in enumerate(quantiles):
                        data_dict[f"class_{class_idx}_q_{q}"] = quantile_values[i][:, class_idx]
            else:
                # Regressor: columns like target_0_std/target_0_iqr or just std/iqr
                if output_dim == 1:
                    data_dict[uncertainty_key] = uncertainty.flatten()
                    for i, q in enumerate(quantiles):
                        data_dict[f"q_{q}"] = quantile_values[i].flatten()
                else:
                    for target_idx in range(output_dim):
                        data_dict[f"target_{target_idx}_{uncertainty_key}"] = uncertainty[:, target_idx]
                        for i, q in enumerate(quantiles):
                            data_dict[f"target_{target_idx}_q_{q}"] = quantile_values[i][:, target_idx]

            return pd.DataFrame(data_dict)
        else:
            # Return as numpy array
            result_list = [uncertainty] + quantile_values
            result_np = np.concatenate([arr.reshape(arr.shape[0], -1) for arr in result_list], axis=1)

            # Flatten if single output dimension (regressor only)
            if hasattr(self, "module_") and getattr(self.module_, "output_dim", 1) == 1 and not is_classifier:
                return result_np.flatten()
            else:
                return result_np

    def get_hyperparameter_space(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        y: Union[pd.Series, pd.DataFrame, npt.NDArray[Any]],
        trial: Trial,
        prefix: str = "",
    ) -> Dict[str, Any]:
        """Generic hyperparameter space for NODE models.

        Tunes architecture (layers, trees, depth), learning rate, dropout and
        sparse-activation functions.  Head-specific parameters are delegated to
        :meth:`suggested_params_head`, which is overridden by ``NODERegressor``
        and ``NODEClassifier`` to include the head types they support.

        ``num_trees`` is *derived* rather than sampled (``total_trees // num_layers``,
        keeping total capacity constant across depths) and recorded as a trial user
        attribute for traceability.
        """
        num_layers = trial.suggest_int(prefix + "num_layers", 1, 8, log=False)

        # The tuned quantity is the TOTAL tree budget; the per-layer ``num_trees``
        # handed to the model is derived from it, so capacity stays comparable
        # across depths and Optuna never models a value the estimator ignores.
        total_trees = trial.suggest_int(prefix + "total_trees", 256, 2048, step=256, log=False)
        num_trees = max(1, total_trees // num_layers)
        trial.set_user_attr(prefix + "num_trees", num_trees)

        suggested_params = {
            prefix + "num_layers": num_layers,
            prefix + "num_trees": num_trees,
            prefix + "additional_tree_output_dim": trial.suggest_int(
                prefix + "additional_tree_output_dim", 0, 3, log=False
            ),
            prefix + "depth": trial.suggest_int(prefix + "depth", 2, 6, log=False),
            # Lower bound 5e-4 covers flow heads; upper bound 1e-2 covers non-flow heads
            prefix + "lr": trial.suggest_float(prefix + "lr", 5e-4, 1e-2, log=True),
            prefix + "batch_size": trial.suggest_categorical(prefix + "batch_size", self._batch_size_candidates()),
        }

        if num_layers > 1:
            max_meaningful_retained = num_layers - 1
            if max_meaningful_retained == 1:
                suggested_params[prefix + "max_layers_retained"] = 1
            else:
                suggested_params[prefix + "max_layers_retained"] = trial.suggest_int(
                    prefix + "max_layers_retained", 1, max_meaningful_retained, log=False
                )

        # Tune dropout parameters freely as architectural regularization. A trial
        # with every applicable rate set to zero is a valid deterministic model;
        # predict_uncertainty() warns when its MC estimate is then meaningless.
        if num_layers > 1:
            input_dropout_only_input = trial.suggest_categorical(prefix + "input_dropout_only_input", (False, True))
        else:
            input_dropout_only_input = True
        suggested_params[prefix + "input_dropout_only_input"] = input_dropout_only_input
        suggested_params[prefix + "input_dropout"] = trial.suggest_float(
            prefix + "input_dropout", 0.0, 0.15, step=0.001
        )
        suggested_params[prefix + "tree_dropout"] = trial.suggest_float(prefix + "tree_dropout", 0.0, 0.35, step=0.001)
        if num_layers > 1:
            suggested_params[prefix + "tree_dropout_only_head"] = trial.suggest_categorical(
                prefix + "tree_dropout_only_head", (False, True)
            )
        else:
            suggested_params[prefix + "tree_dropout_only_head"] = True

        # Head-specific tuning is delegated entirely to subclass overrides.
        # The base implementation is a no-op; NODERegressor / NODEClassifier
        # handle both tune_head=True (suggest head type) and tune_head=False
        # (tune params for the fixed head) — same pattern as _set_loss.
        suggested_params = self.suggested_params_head(trial, suggested_params, y, prefix)

        suggested_params[prefix + "choice_function"] = trial.suggest_categorical(
            prefix + "choice_function", ("entmax15", "sparsemax")
        )
        suggested_params[prefix + "bin_function"] = trial.suggest_categorical(
            prefix + "bin_function", ("entmoid15", "sparsemoid")
        )

        return suggested_params

    def _target_output_dim(self, y: Union[pd.DataFrame, pd.Series, npt.NDArray[Any], None]) -> int:
        """Module output width for these targets, matching ``InputOutputShapeSetter``."""
        if y is None:
            return 1
        targets = np.asarray(y)
        if targets.ndim > 1 and targets.shape[1] > 1:
            return int(targets.shape[1])
        if isinstance(self, NeuralNetClassifier):
            return len(np.unique(targets))
        return 1

    def _suggest_mlp_params(
        self,
        trial: Trial,
        suggested_params: Dict[str, Any],
        prefix: str,
        y: Union[pd.DataFrame, pd.Series, npt.NDArray[Any], None] = None,
    ) -> Dict[str, Any]:
        """Suggest MLP head hyperparameters.

        Called by :meth:`suggested_params_head` when the selected (or fixed)
        head type is ``"mlp"``.  Extracted as a helper so both
        ``NODERegressor`` and ``NODEClassifier`` can reuse it.

        The hidden-width range is relative to the head input, ``num_layers * num_trees *
        (output_dim + additional_tree_output_dim)``, so it scales with the number of classes or targets.
        The number of hidden layers is tuned (1-4) unless ``mlp_hidden_dims`` was set to a
        non-default architecture, whose depth is then kept.
        """
        num_layers = suggested_params.get(prefix + "num_layers", self.num_layers)
        num_trees = suggested_params.get(prefix + "num_trees", self.num_trees)
        additional_output = suggested_params.get(prefix + "additional_tree_output_dim", self.additional_tree_output_dim)
        expected_input_dim = num_layers * num_trees * (self._target_output_dim(y) + additional_output)

        user_hidden_dims = getattr(self, "mlp_hidden_dims", None)
        if user_hidden_dims is not None and list(user_hidden_dims) != list(_DEFAULT_MLP_HIDDEN_DIMS):
            num_mlp_layers = len(user_hidden_dims)
        else:
            num_mlp_layers = trial.suggest_int(prefix + "mlp_num_layers", 1, 4)

        # Tune first hidden layer (10-50% of NODE output), derive rest with 2x compression
        max_hidden = min(expected_input_dim // 2, _MAX_TUNED_MLP_HIDDEN_DIM)
        min_hidden = min(max(64, expected_input_dim // 10), max_hidden)
        step = max(16, expected_input_dim // 64)
        max_hidden = min_hidden + ((max_hidden - min_hidden) // step) * step
        hidden_dim_1 = trial.suggest_int(prefix + "mlp_hidden_dim_1", min_hidden, max_hidden, step=step, log=False)

        # Progressive compression: [first, first//2, first//4, ...]
        mlp_hidden_dims = [hidden_dim_1]
        for i in range(1, num_mlp_layers):
            layer_dim = max(16, hidden_dim_1 // (2**i))
            mlp_hidden_dims.append(layer_dim)

        suggested_params[prefix + "mlp_hidden_dims"] = mlp_hidden_dims
        suggested_params[prefix + "mlp_dropout"] = trial.suggest_float(prefix + "mlp_dropout", 0.0, 0.5, log=False)
        suggested_params[prefix + "mlp_activation"] = trial.suggest_categorical(
            prefix + "mlp_activation", ("ReLU", "GELU", "LeakyReLU", "ELU", "SiLU")
        )
        return suggested_params

    def suggested_params_loss(
        self,
        trial: Trial,
        suggested_params: Dict[str, Any],
        y: Union[pd.DataFrame, pd.Series, npt.NDArray[Any]],
        prefix: str,
    ) -> Dict[str, Any]:
        """Hook for subclasses to add loss-specific tunable parameters; base implementation is a no-op."""
        return suggested_params

    def suggested_params_head(
        self,
        trial: Trial,
        suggested_params: Dict[str, Any],
        y: Union[pd.DataFrame, pd.Series, npt.NDArray[Any]],
        prefix: str,
    ) -> Dict[str, Any]:
        """Suggest head-type and its associated hyperparameters.

        Base implementation is a no-op.  ``NODEClassifier`` and
        ``NODERegressor`` override this to suggest head types and
        their associated parameters (MLP dims, flow architecture, etc.).
        """
        return suggested_params

    def default_parameters(self, prefix: str = "") -> Dict[str, Any]:
        """Return default hyperparameters for the general NODE architecture.

        Only covers parameters tuned by the base-class
        :meth:`get_hyperparameter_space` (backbone, dropout, activation
        functions).  Head-specific defaults are added by
        ``NODERegressor`` and ``NODEClassifier``.

        Keys must match the names Optuna *samples* (e.g. ``total_trees``, not the
        derived ``num_trees``) because this dict is enqueued as the first trial.

        These defaults are intentionally aligned with Mother's preferred
        one-layer baseline profile so the constructor defaults and the
        MotherTuner startup/enqueued parameters begin from the same practical
        configuration.
        """
        return {
            prefix + "lr": 0.005,
            prefix + "batch_size": int(self.batch_size),
            prefix + "depth": 4,
            prefix + "num_layers": 1,
            prefix + "total_trees": 512,
            prefix + "additional_tree_output_dim": 3,
            prefix + "choice_function": "entmax15",
            prefix + "bin_function": "entmoid15",
            prefix + "input_dropout": 0.05,
            prefix + "input_dropout_only_input": True,
            prefix + "tree_dropout": 0.02,
            prefix + "tree_dropout_only_head": True,
            # Keep omitted while the default NODE depth is a single layer.
            # If the default ``num_layers`` is ever raised above 1, add a matching
            # ``max_layers_retained`` default here as well so the retention policy
            # stays explicit for default Optuna startup/enqueued parameters.
            # prefix + "max_layers_retained": 1,
        }


class NODERegressor(_BaseNODEEstimator):
    """
    Neural Oblivious Decision Ensembles (NODE) for regression tasks.

    Key Features:
        - Automatic dimension detection for single/multi-target regression
        - Flow head: probabilistic predictions with sampling (head_type='flow')
        - MLP head: non-linear transformations (head_type='mlp')
        - Mixed data types: continuous and categorical features. Categorical
          columns must be declared explicitly via ``cat_features`` (like
          CatBoost); they are never auto-detected.
                - Optional batch-size tuning with ``batch_size_tuning_upper_bound``;
                    tuning starts from the user-set ``batch_size`` and explores larger
                    doubled sizes up to the bound.
        - DataFrame and numpy array support
        - Validation split + early stopping are opt-in via ``train_split``
        - Targets are standardized automatically (``scale_targets=True``),
          using only the internal training partition. Predictions, samples,
          quantiles and MC-dropout uncertainties are returned in the units
          supplied to ``fit``.

    Target scaling:
        ``scale_targets`` (bool, default ``True``) standardizes each target
        independently, for flow and non-flow heads alike. It does not scale input
        features. Non-flow heads train with MSE, so unscaled targets with large
        offsets or scales converge slowly, and in multi-target regression the
        target with the largest scale dominates the loss. Scaling is computed
        from observed values only, so multi-target regression with missing
        (NaN) targets is supported; a target without any observed value is left
        in its original units. ``predict`` and the MC-dropout std/IQR/mean are
        returned in original units, while the training and validation loss are
        computed in standardized units.

        For flow heads, start with scaling enabled, especially for targets far from zero/unit
        scale, but compare ``True`` and ``False`` on the same validation splits:
        scaling can improve optimization without improving every metric.
        A small three-seed sklearn benchmark found substantial NSF improvements
        on Diabetes and Friedman #1, but worse sampled-mode RMSE on a California
        Housing subset despite better predictive-mean RMSE and held-out likelihood.
        NICE showed smaller point-error improvements on all three datasets.

        Select the setting for your actual prediction objective: ``predict()``
        estimates the mode, whereas uncertainty APIs expose predictive means.
        Also evaluate held-out likelihood and interval coverage; scaling does not
        guarantee calibration or useful acquisition rankings. BALD and BALSA-EMD
        both support scaling, but their scores have different units and are not
        interchangeable.

        Set ``scale_targets=False`` to train on supplied targets without internal
        standardization, or when managing target transforms externally. Use a new
        estimator or a fresh ``fit`` with ``warm_start=False`` after changing the
        setting. Do not toggle it on an already fitted model and continue with a
        warm start or ``partial_fit``: those retain the original scaler.

    Example:
        >>> reg = NODERegressor(num_trees=2048, depth=6, max_epochs=100)
        >>> reg.fit(X_train, y_train)
        >>> predictions = reg.predict(X_test)

        >>> # Enable validation + early stopping (opt-in):
        >>> from skorch.dataset import ValidSplit
        >>> reg_es = NODERegressor(
        ...     train_split=ValidSplit(cv=0.15, random_state=42),
        ... )
        >>> reg_es.fit(X_train, y_train)

        >>> # Override early stopping settings via callbacks:
        >>> from skorch.callbacks import EarlyStopping
        >>> reg_es_custom = NODERegressor(
        ...     train_split=ValidSplit(cv=0.15, random_state=42),
        ...     callbacks=[EarlyStopping(patience=10, monitor="valid_loss")],
        ... )

        >>> # Declare categorical columns explicitly:
        >>> reg = NODERegressor(cat_features=["city", "education"], max_epochs=100)
        >>> reg.fit(X_train_df, y_train)

        >>> # For probabilistic predictions with flow head:
        >>> reg_prob = NODERegressor(head_type="flow", max_epochs=100)
        >>> reg_prob.fit(X_train, y_train)
        >>> predictions = reg_prob.predict(X_test)  # Mode, in original target units

        >>> # Compare target scaling using separate fits on the same validation split:
        >>> reg_scaled = NODERegressor(head_type="flow", scale_targets=True)
        >>> reg_unscaled = NODERegressor(head_type="flow", scale_targets=False)

        >>> # Batch-size tuning with only an upper bound:
        >>> # starts at batch_size=128 and can try 256, 512, 1024
        >>> reg_tune_bs = NODERegressor(batch_size=128, batch_size_tuning_upper_bound=1024)

    Note: _BaseNODEEstimator is listed first to ensure our get_params() method
    takes precedence over skorch's, which is critical for proper sklearn cloning.
    """

    def __init__(
        self,
        # ====================================================================
        # Core Architecture (most important parameters)
        # ====================================================================
        num_trees: int = 512,  # Number of trees in ensemble
        depth: int = 4,  # Tree depth (complexity)
        num_layers: int = 1,  # Number of NODE layers
        # ====================================================================
        # Head Configuration (prediction layer)
        # ====================================================================
        head_type: str = "subset",  # "subset", "linear", "mlp", or "flow" (probabilistic)
        mlp_hidden_dims: Optional[List[int]] = None,  # MLP hidden layer sizes; default [128, 64, 32]
        mlp_activation: str = "ReLU",  # "ReLU", "GELU", or "LeakyReLU" (if head_type="mlp")
        flow_type: str = "NSF",  # Flow architecture (if head_type="flow")
        flow_transforms: int = 3,  # Transform layers (NICE, NAF, UNAF, NSF, BPF)
        flow_bins: int = 8,  # Spline bins (NSF)
        flow_degree: int = 16,  # Polynomial degree (BPF)
        flow_signal: int = 16,  # Hidden signal dim (NAF, UNAF)
        flow_components: int = 8,  # Mixture components (GMM)
        # ====================================================================
        # Dropout & Regularization (for uncertainty estimation)
        # ====================================================================
        input_dropout: float = 0.05,  # Dropout on input features (low: flow heads are dropout-sensitive)
        input_dropout_only_input: bool = False,
        tree_dropout: float = 0.02,  # Mild tree dropout regularization
        tree_dropout_only_head: bool = True,
        mlp_dropout: float = 0.1,  # Dropout in MLP head (if head_type="mlp")
        embedding_dropout: float = 0.0,  # Dropout on categorical embeddings
        # ====================================================================
        # Training Configuration
        # ====================================================================
        max_epochs: int = 100,  # Number of training epochs
        lr: float = 0.005,  # Learning rate
        batch_size: int = 128,  # Batch size for training
        batch_size_tuning_upper_bound: Optional[int] = 512,  # Upper bound for tuning batch_size
        optimizer: type = torch.optim.Adam,  # Optimizer class
        criterion: type = nn.MSELoss,  # Loss function
        device: str = "cuda" if torch.cuda.is_available() else "cpu",  # Device (cuda/cpu)
        # ====================================================================
        # Advanced Architecture (usually keep defaults)
        # ====================================================================
        choice_function: str = "entmax15",  # Feature selection: "entmax15" or "sparsemax"
        bin_function: str = "entmoid15",  # Binning function: "entmoid15" or "sparsemoid"
        additional_tree_output_dim: int = 3,  # Additional output dimensions per tree
        max_layers_retained: Optional[
            int
        ] = None,  # How many previous layers are seen by the current layer (None = all)
        initialize_response: str = "normal",  # Response init: "normal" or "uniform"
        initialize_selection_logits: str = "uniform",  # Selection init: "uniform" or "normal"
        threshold_init_beta: float = 1.0,  # Beta for threshold initialization
        threshold_init_cutoff: float = 1.0,  # Cutoff for threshold initialization
        batch_norm_continuous_input: bool = False,  # Batch norm on continuous features
        # ====================================================================
        # Framework Integration (Mother/Skorch compatibility)
        # ====================================================================
        target_type: str = "single_target",  # "single_target" or "multi_target"
        model_type: str = "regression",  # Model type for Mother framework
        task_weights: Optional[List[float]] = None,  # Weights for multi-task regression
        cat_features: Optional[List[str]] = None,  # Column names to treat as categorical (like CatBoost)
        iterator_train__shuffle: bool = True,  # Shuffle training data
        train_split: Optional[Any] = None,  # Validation split (None = no validation)
        callbacks: Optional[List[Any]] = None,  # Additional Skorch callbacks
        tune_head: bool = True,  # Tune head params during hyperparameter search
        tree_chunk_size: Optional[int] = 256,
        scale_targets: bool = True,
        **kwargs: Any,
    ) -> None:
        """Configure the NODE regressor's architecture, head, dropout, and training settings (see class docstring)."""
        # Store Mother framework compatibility parameters
        if model_type != "regression":
            raise ValueError("model_type for NODERegressor must be 'regression'.")
        self.model_type = model_type
        self.target_type = target_type
        self.task_weights = task_weights
        self.scale_targets = scale_targets
        self._user_provided_criterion = criterion is not nn.MSELoss

        # Resolve mutable default for mlp_hidden_dims
        if mlp_hidden_dims is None:
            mlp_hidden_dims = list(_DEFAULT_MLP_HIDDEN_DIMS)

        # Store all NODE parameters using base class method
        self._store_node_parameters(
            num_layers,
            num_trees,
            additional_tree_output_dim,
            depth,
            choice_function,
            bin_function,
            max_layers_retained,
            input_dropout,
            initialize_response,
            initialize_selection_logits,
            threshold_init_beta,
            threshold_init_cutoff,
            embedding_dropout,
            batch_norm_continuous_input,
            head_type,
            mlp_hidden_dims,
            mlp_dropout,
            mlp_activation,
            tree_dropout,
            flow_type,
            flow_transforms,
            flow_bins,
            flow_degree,
            flow_signal,
            flow_components,
            batch_size_tuning_upper_bound,
            callbacks,
            cat_features,
            input_dropout_only_input=input_dropout_only_input,
            tree_dropout_only_head=tree_dropout_only_head,
            tree_chunk_size=tree_chunk_size,
        )

        # Prepare callbacks list (inject EarlyStopping when val split active)
        callbacks_list = self._prepare_callbacks(callbacks, train_split=train_split)

        super().__init__(
            **self._build_skorch_init_params(
                output_dim_placeholder=1,
                criterion=criterion,
                optimizer=optimizer,
                lr=lr,
                max_epochs=max_epochs,
                batch_size=batch_size,
                iterator_train__shuffle=iterator_train__shuffle,
                train_split=train_split,
                callbacks_list=callbacks_list,
                device=device,
                **kwargs,
            )
        )

        # store the tuning parameters
        self.tune_head = tune_head

    def initialize(self) -> "NODERegressor":
        """Reset target scaling when starting a fresh model, but not on warm starts."""
        self.__dict__.pop("target_scaler_", None)
        return super().initialize()

    def get_split_datasets(self, X: Any, y: Any = None, **fit_params: Any) -> Tuple[Any, Any]:
        """Learn target units from the training partition, never validation targets."""
        dataset_train, dataset_valid = super().get_split_datasets(X, y, **fit_params)
        if self.scale_targets and not hasattr(self, "target_scaler_"):
            _, targets = data_from_dataset(dataset_train)
            if isinstance(targets, Tensor):
                targets = targets.detach().cpu().numpy()
            targets = np.asarray(targets)
            if targets.ndim == 1:
                targets = targets.reshape(-1, 1)
            if self._is_flow_head:
                if not np.isfinite(targets).all():
                    raise ValueError(
                        "Flow heads require complete, finite targets; use a non-flow head for NaN masking."
                    )
                self.target_scaler_ = StandardScaler().fit(targets)
            else:
                if np.isinf(targets).any():
                    raise ValueError("Targets must not contain infinite values.")
                # StandardScaler ignores NaN, so multi-target regression with missing values is scaled per target
                # from its observed entries only. A target without observations keeps its original units.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    scaler = StandardScaler().fit(targets)
                scaler.mean_ = np.where(np.isfinite(scaler.mean_), scaler.mean_, 0.0)
                scaler.scale_ = np.where(np.isfinite(scaler.scale_) & (scaler.scale_ > 0), scaler.scale_, 1.0)
                self.target_scaler_ = scaler
        return dataset_train, dataset_valid

    def _to_target_units(self, predictions: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Undo target standardization for non-flow heads (flow heads rescale their distribution instead)."""
        if self._is_flow_head or not hasattr(self, "target_scaler_"):
            return predictions
        scaler = self.target_scaler_
        return np.asarray(predictions * scaler.scale_ + scaler.mean_, dtype=predictions.dtype)

    def _flow_in_target_units(self, distribution: torch.distributions.Distribution) -> torch.distributions.Distribution:
        """Apply the inverse target transform, including its density Jacobian."""
        if not hasattr(self, "target_scaler_"):
            return distribution
        parameter = next(self.module_.parameters())
        location = torch.as_tensor(self.target_scaler_.mean_, dtype=parameter.dtype, device=parameter.device)
        scale = torch.as_tensor(self.target_scaler_.scale_, dtype=parameter.dtype, device=parameter.device)
        return torch.distributions.TransformedDistribution(
            distribution,
            torch.distributions.AffineTransform(location, scale, event_dim=1),
        )

    def forward_iter(self, X: Any, training: bool = False, device: Any = "cpu") -> Iterator[Any]:
        """Expose flow inference distributions in original target units."""
        for prediction in super().forward_iter(X, training=training, device=device):
            if not training and self._is_flow_head:
                prediction = self._flow_in_target_units(prediction)
            yield prediction

    def _set_loss(self, y: Union[pd.Series, npt.NDArray[Any], None] = None) -> None:
        """Set appropriate loss for regression tasks.

        Defaults to ``MSELoss``.  Flow heads use their own negative
        log-likelihood internally, but ``MSELoss`` is still used by the
        skorch wrapper for validation scoring.
        """
        if not isinstance(self.criterion_, nn.MSELoss):
            module_logger.info("LossFunctionSetter: Using MSELoss for regression")
            self.criterion = nn.MSELoss
            self.criterion_ = nn.MSELoss()

    def get_loss(
        self,
        y_pred: Tensor,
        y_true: Tensor,
        X: Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        """
        Compute loss with head-type-specific handling.

        - Flow heads: negative log-probability loss
        - Other heads: standard criterion with shape alignment and NaN masking
          for multi-task regression
        """
        if self._is_flow_head:
            if self.task_weights is not None:
                raise ValueError("task_weights are only supported for non-flow regression heads.")
            if not torch.isfinite(y_true).all():
                raise ValueError("Flow heads require complete, finite targets; use a non-flow head for NaN masking.")
            # For flow heads, y_pred is the flow distribution conditioned on X
            # We need to compute the negative log probability directly
            model_device = next(self.module_.parameters()).device if hasattr(self, "module_") else y_true.device
            if y_true.device != model_device:
                y_true = y_true.to(model_device)
            if y_true.dim() == 1:
                y_true = y_true.unsqueeze(-1)  # Add feature dimension for flow head
            if hasattr(self, "target_scaler_"):
                location = y_true.new_tensor(self.target_scaler_.mean_)
                scale = y_true.new_tensor(self.target_scaler_.scale_)
                y_true = (y_true - location) / scale
            loss = -y_pred.log_prob(y_true)  # -log p(y_true | X) where y_pred = flow(X)
            loss = loss.mean()
            return loss

        # For other head types, standardize targets (NaNs stay NaN so masking below still applies)
        if hasattr(self, "target_scaler_"):
            y_true = (y_true - y_true.new_tensor(self.target_scaler_.mean_)) / y_true.new_tensor(
                self.target_scaler_.scale_
            )

        # Handle tensor shape mismatch
        if hasattr(y_pred, "dim"):
            if y_pred.dim() == 2 and y_pred.size(1) == 1 and y_true.dim() == 1:
                y_pred = y_pred.squeeze(1)  # Convert [N, 1] to [N]
            elif y_pred.dim() == 1 and y_true.dim() == 2 and y_true.size(1) == 1:
                y_true = y_true.squeeze(1)  # Convert [N, 1] to [N]

        # Handle NaN values in multi-task regression targets
        has_nan = torch.isnan(y_true).any()

        if has_nan or self.task_weights is not None:
            is_multitask = y_true.dim() > 1 and y_true.shape[-1] > 1

            if is_multitask:
                y_true = y_true.to(y_pred.device)
                mask = ~torch.isnan(y_true)
                has_any_valid = mask.any(dim=-1)

                if not has_any_valid.all():
                    # Some samples have all NaN targets - raise an informative exception
                    invalid_indices = torch.where(~has_any_valid)[0].cpu().numpy()
                    num_invalid = len(invalid_indices)
                    num_total = len(y_true)
                    raise ValueError(
                        f"Found {num_invalid} sample(s) out of {num_total} with all NaN targets "
                        f"in multi-task regression. "
                        f"Sample indices with all NaN: {invalid_indices.tolist()[:10]}"
                        f"{'...' if num_invalid > 10 else ''}. "
                        f"For multi-task regression with missing values, each sample must have "
                        f"at least one valid (non-NaN) target. "
                        f"Please remove or impute these samples before training."
                    )

                # Use reduction='none' to get per-element loss, then per-target mean
                criterion_instance = self.criterion_ if hasattr(self, "criterion_") else self.criterion()

                original_reduction = getattr(criterion_instance, "reduction", "mean")
                if hasattr(criterion_instance, "reduction"):
                    criterion_instance.reduction = "none"

                try:
                    y_true_safe = torch.where(mask, y_true, torch.zeros_like(y_true))
                    loss_all = criterion_instance(y_pred, y_true_safe)
                finally:
                    if hasattr(criterion_instance, "reduction"):
                        criterion_instance.reduction = original_reduction
                if loss_all.shape != y_true.shape:
                    raise ValueError("NaN masking and task_weights require an elementwise regression loss.")

                # Mask out losses for NaN targets, compute per-target mean
                loss_masked = torch.where(mask, loss_all, torch.tensor(0.0, device=loss_all.device))
                valid_counts = mask.sum(dim=0).float()
                loss_per_target = loss_masked.sum(dim=0) / valid_counts.clamp(min=1.0)

                # Apply task weights if provided
                if self.task_weights is not None:
                    if not isinstance(self.task_weights, Tensor):
                        task_weights_tensor = torch.tensor(
                            self.task_weights, dtype=loss_per_target.dtype, device=loss_per_target.device
                        )
                    else:
                        task_weights_tensor = self.task_weights.to(loss_per_target.device)

                    if task_weights_tensor.ndim != 1 or task_weights_tensor.numel() != loss_per_target.numel():
                        raise ValueError(
                            f"task_weights must be a vector whose length ({task_weights_tensor.numel()}) matches "
                            f"number of targets ({loss_per_target.shape[0]})"
                        )
                    if (
                        not torch.isfinite(task_weights_tensor).all()
                        or (task_weights_tensor < 0).any()
                        or task_weights_tensor.sum() <= 0
                    ):
                        raise ValueError("task_weights must be finite, non-negative, and have a positive sum.")

                    # Normalize weights so weighted avg == unweighted when all weights equal
                    normalized_weights = task_weights_tensor * len(task_weights_tensor) / task_weights_tensor.sum()
                    weighted_loss = (loss_per_target * normalized_weights).mean()
                    return weighted_loss
                else:
                    return loss_per_target.mean()
            else:
                if self.task_weights is not None:
                    raise ValueError("task_weights require multi-target regression.")
                # Single-task regression with NaN - not supported
                num_nan = torch.isnan(y_true).sum().item()
                total = y_true.numel()
                raise ValueError(
                    f"Found {num_nan} NaN value(s) out of {total} in single-target regression. "
                    f"NaN values in targets are not supported for single-target regression. "
                    f"Please remove or impute samples with NaN targets before training. "
                    f"For multi-target regression with missing values, ensure y has shape (n_samples, n_targets) "
                    f"with n_targets > 1, where each sample has at least one valid (non-NaN) target."
                )

        # Filter kwargs to only include params accepted by the criterion
        if kwargs:
            criterion_instance = self.criterion_ if hasattr(self, "criterion_") else self.criterion()
            try:
                criterion_callable = (
                    criterion_instance.forward if hasattr(criterion_instance, "forward") else criterion_instance
                )
                criterion_sig = signature(criterion_callable)
                accepted_params = set(criterion_sig.parameters.keys()) - {"self"}
                criterion_kwargs = {k: v for k, v in kwargs.items() if k in accepted_params}
            except (ValueError, TypeError):
                criterion_kwargs = {k: v for k, v in kwargs.items() if k not in ["X", "training"]}
        else:
            criterion_kwargs = kwargs

        return super().get_loss(y_pred, y_true, *args, **criterion_kwargs)

    def fit(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        y: Union[pd.Series, npt.NDArray[np.float32]],
        **fit_params: Any,
    ) -> "NODERegressor":
        """Fit on supplied targets, standardized internally by default (``scale_targets``).

        ``scale_targets=False`` disables standardization for all heads. A fresh fit relearns
        scaling; warm starts and
        ``partial_fit`` retain the original scaler to preserve the learned units.
        Compare scaling settings on held-out validation data using separate
        estimators or fresh fits with ``warm_start=False``, not by toggling a
        fitted estimator before continued training. Scaling may improve density
        fit without improving the sampled-mode predictions returned by ``predict``.
        """
        X = self._prepare_fit_X(X)
        y = self._prepare_fit_y(y, fit_encoder=True)
        return super().fit(X, y, **fit_params)  # type: ignore

    def _prepare_fit_y(self, y: Any, *, fit_encoder: bool) -> npt.NDArray[np.float32]:
        """Regression targets are float32; target scaling is learned separately from the training split."""
        return np.asarray(y, dtype=np.float32)

    def predict(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        num_samples: int = 1000,
        return_sample_distribution: bool = False,
    ) -> npt.NDArray[np.float32]:
        """
        Enhanced predict method with DataFrame support.

        Args:
            X: Input features
            num_samples: Number of samples to draw for flow head predictions (default: 1000)
                        More samples = better mode estimate but slower
            return_sample_distribution: If ``True`` and ``head_type='flow'``,
                return the full sampled predictive distribution with shape
                ``(n_molecules, num_samples, output_dim)`` so that
                ``result[i]`` gives all samples for molecule ``i``. For
                non-flow heads this option is not supported and raises
                ``ValueError``.

        Returns:
            Predictions array of shape ``(n_samples,)`` for a single target or
            ``(n_samples, n_targets)`` otherwise, or full sampled flow distribution with shape
            ``(n_molecules, num_samples, output_dim)`` when
            ``return_sample_distribution=True``.

        Note:
            For flow heads, predictions are the mode of the distribution, estimated by
            selecting the sample with highest log probability.
        """
        # Use the callback's data preparation
        X = self._prepare_data_for_node(X)

        # Check if using flow head by inspecting the actual module
        is_flow_head = (
            hasattr(self, "module_") and hasattr(self.module_, "head_type") and self.module_.head_type == "flow"
        )

        if is_flow_head:
            # For flow heads, use predict_flow_head and handle flow sampling there
            # This avoids duplicating the batching and tensor conversion logic
            predictions = self.predict_flow_head(
                X,
                num_samples=num_samples,
                return_sample_distribution=return_sample_distribution,
            )

            if return_sample_distribution:
                return predictions

            # Flatten only if output_dim is 1
            if hasattr(self, "module_") and getattr(self.module_, "output_dim", 1) == 1:
                return predictions.flatten()
            else:
                return predictions
        else:
            if return_sample_distribution:
                raise ValueError("return_sample_distribution=True is only available for flow heads (head_type='flow').")
            predictions = self._to_target_units(super().predict(X))
            # Single-target predictions are 1-D for every head, like the flow head and other Mother models.
            return predictions.ravel() if predictions.ndim == 2 and predictions.shape[1] == 1 else predictions

    def predict_flow_head(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        num_samples: int = 200,
        return_sample_distribution: bool = False,
    ) -> npt.NDArray[np.float32]:
        """
        Predict using the flow head for probabilistic regression.

        Since not all zuko flow distributions support .mode property directly,
        we approximate the mode through sampling:

        1. Sample from the flow distribution
        2. Calculate log_prob for all samples (vectorized)
        3. Select the sample with highest log_prob as the mode estimate

        Args:
            X: Input features
            num_samples: Number of samples to draw from the flow distribution.
                        More samples give better mode estimates but slower. Default: 200
            return_sample_distribution: If ``True``, return raw samples from the
                learned flow with shape ``(n_molecules, num_samples, output_dim)``
                instead of mode predictions, so that ``result[i]`` gives all
                samples for molecule ``i``.

        Returns:
            Predictions (mode) from the flow distribution, or raw sampled
            distribution with shape ``(n_molecules, num_samples, output_dim)``
            if ``return_sample_distribution=True``.

        Note:
            Targets are standardized internally by default; every prediction
            API returns values in the units supplied to ``fit``:
            ```python
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            ```
        """
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        X = self._prepare_data_for_node(X)
        self.module_.eval()
        sampled_distributions: List[Tensor] = []
        modes: List[Tensor] = []

        # Use torch.no_grad() to skip gradient computation during inference
        with torch.no_grad():
            # Use skorch's built-in forward method which handles batching and device placement
            for yp in self.forward_iter(X, training=False):
                samples = yp.sample(torch.Size([num_samples]))

                if return_sample_distribution:
                    sampled_distributions.append(samples)
                else:
                    # Compute mode from sampled points by taking the highest-density sample per row.
                    log_probs = yp.log_prob(samples)  # Shape: (num_samples, batch_size)
                    best_sample_idx = torch.argmax(log_probs, dim=0)  # Shape: (batch_size,)
                    samples_bsd = samples.permute(1, 0, 2)  # Shape: (batch_size, num_samples, output_dim)
                    row_idx = torch.arange(samples_bsd.shape[0], device=samples_bsd.device)
                    modes.append(samples_bsd[row_idx, best_sample_idx])

        if return_sample_distribution:
            merged = torch.cat(sampled_distributions, dim=1).permute(1, 0, 2)
            sampled_np: npt.NDArray[np.float32] = merged.cpu().numpy()
            return sampled_np

        # Concatenate and convert to numpy
        modes_np: npt.NDArray[np.float32] = torch.cat(modes, 0).cpu().numpy()

        # Ensure we return the right shape - predict expects 2D
        if len(modes_np.shape) == 1:
            modes_np = modes_np.reshape(-1, 1)

        return modes_np

    def predict_uncertainty(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        return_quantiles: bool = False,
        quantiles: List[float] = DEFAULT_QUANTILES,
        uncertainty_for_opt: bool = False,
        num_samples: int = 100,
        use_std: bool = True,
        knowledge_method: Literal["bald", "balsa_emd"] = "bald",
        input_dropout: Optional[float] = None,
        tree_dropout: Optional[float] = None,
        num_mc_samples: Optional[int] = None,
        num_flow_samples: int = 100,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, npt.NDArray[np.float32]]]:
        """Predict uncertainty, optionally overriding custom NODE dropout rates.

        By default, both override parameters are ``None`` and the model uses the
        dropout rates learned/configured during training. Supplying one or both
        rates is useful for sensitivity analysis or when a downstream workflow
        explicitly requires stochastic MC passes. Overrides apply only for this
        inference call and are restored afterwards; they never modify the fitted
        estimator or its subsequent deterministic :meth:`predict` calls.

        With ``return_quantiles=True``, ``DEFAULT_QUANTILES`` (``[0.25, 0.5, 0.75]``) are
        always added to ``quantiles`` and the levels are sorted, so the quantile array has one
        column per level in ``sorted(set(quantiles) | {0.25, 0.5, 0.75})``. Use
        :meth:`predict_quantiles` for exactly the requested levels.

        Args:
            input_dropout: Temporary feature-wise ODST-input dropout rate in
                ``[0.0, 1.0)``. ``None`` preserves the fitted rate.
            tree_dropout: Temporary whole-tree dropout rate in ``[0.0, 1.0)``.
                ``None`` preserves the fitted rate.
            num_mc_samples: Dropout passes for flow decomposition. ``None`` uses
                ``num_samples`` for backwards compatibility.
            num_flow_samples: Density samples per dropout pass for flow decomposition.

        Raises:
            ValueError: If either supplied rate is outside ``[0.0, 1.0)``.
        """
        with self._temporary_dropout_rates(input_dropout=input_dropout, tree_dropout=tree_dropout):
            return self._predict_uncertainty(
                X,
                return_quantiles=return_quantiles,
                quantiles=quantiles,
                uncertainty_for_opt=uncertainty_for_opt,
                num_samples=num_samples,
                use_std=use_std,
                knowledge_method=knowledge_method,
                num_mc_samples=num_mc_samples,
                num_flow_samples=num_flow_samples,
                **kwargs,
            )

    def _predict_uncertainty(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        return_quantiles: bool = False,
        quantiles: List[float] = DEFAULT_QUANTILES,
        uncertainty_for_opt: bool = False,
        num_samples: int = 100,
        use_std: bool = True,
        knowledge_method: Literal["bald", "balsa_emd"] = "bald",
        num_mc_samples: Optional[int] = None,
        num_flow_samples: int = 100,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, npt.NDArray[np.float32]]]:
        """
        Predict with uncertainty estimation for regression (Mother framework compatible).

        This method matches the interface of other Mother estimators (CatBoost, RandomForest,
        TabPFN) on the ``ranker_update`` branch, returning predictions along with uncertainty
        estimates in a standardised DataFrame.

        Three uncertainty estimation methods:
          1. **Flow head with dropout**: Estimates data uncertainty from conditional
              densities and knowledge uncertainty from MC-dropout disagreement.
        2. **Flow head without dropout**: Returns data uncertainty only from flow distribution.
        3. **Non-flow heads with dropout**: Returns knowledge uncertainty from MC Dropout.

        Args:
            X: Input features.
            return_quantiles: If True, also return quantile predictions (default False).
                Only supported for flow heads, where quantiles are sampled from the
                learned conditional distribution. Requesting quantiles for a non-flow
                (MC-dropout) head raises ``ValueError``.
            quantiles: Quantile levels to sample when ``return_quantiles=True``.
                ``DEFAULT_QUANTILES`` (``[0.25, 0.5, 0.75]``) are always added so the
                interquartile levels are reported, and the levels are sorted; the
                returned columns are therefore ``sorted(set(quantiles) | {0.25, 0.5, 0.75})``.
                Use :meth:`predict_quantiles` to get exactly the requested levels.
            uncertainty_for_opt: If True, return only a single uncertainty column
                for optimisation / active learning (default False). Returns the
                epistemic ``knowledge_uncertainty`` when available, falling back to
                ``total_uncertainty`` for a flow head without dropout, which exposes
                no epistemic estimate.
                For a flow head **with** dropout the score is *always* the sampled
                BALSA-EMD disagreement (``knowledge_method`` is overridden to
                ``"balsa_emd"``), following a distribution-disagreement acquisition
                strategy. This is a design choice, not a guarantee of better
                rankings on every dataset. BALD also uses the predictive mixture
                and captures disagreement between densities. These
                scores are Wasserstein distances on the target scale (not nats), so
                they are only meaningful as a *relative ranking* signal and are not
                additive with ``data_uncertainty``.
            num_samples: Number of samples for uncertainty estimation (default 100).
            use_std: If True, use standard deviation; if False, use IQR
                for uncertainty (default True).
            knowledge_method: Epistemic uncertainty method for flow heads with
                dropout. ``"bald"`` (default) uses the entropy decomposition
                ``total - data``. ``"balsa_emd"`` uses a sampled BALSA-EMD style
                disagreement score computed from consecutive MC-dropout flow
                samples. Ignored for non-flow heads and overridden to
                ``"balsa_emd"`` when ``uncertainty_for_opt=True``.
            **kwargs: Additional keyword arguments (ignored, for pipeline compatibility).

        Returns:
            Union[pd.DataFrame, tuple[pd.DataFrame, np.ndarray]]:
                - If ``return_quantiles=False`` (default): A DataFrame with columns:
                    - ``'pred'``: The point prediction for each sample, the same as
                      :meth:`predict` (the sampled mode for flow heads).
                    - ``'mean_predictions'``: The mean predictions for each sample.
                    - ``'knowledge_uncertainty'``: Epistemic uncertainty (from MC Dropout if
                      available, else ``None``).
                    - ``'data_uncertainty'``: Aleatoric uncertainty (from flow if available,
                      else ``None``).
                    - ``'total_uncertainty'``: Combined / primary uncertainty measure.
                      For ``knowledge_method='balsa_emd'``, this is ``NaN`` because
                      BALSA-EMD knowledge scores are not additive with entropy-based
                      data uncertainty.

                  For multi-target regression the columns follow the CatBoost layout:
                  ``target_{i}_{field}`` grouped by field (all ``pred``, then all
                  ``mean_predictions``, ...), with unavailable fields as NaN. Flow heads model
                  the targets jointly, so their ``knowledge_uncertainty``,
                  ``data_uncertainty`` and ``total_uncertainty`` stay single columns
                  (one likelihood across all targets) while ``pred`` and
                  ``mean_predictions`` are per target. Non-flow heads report per-target MC-dropout
                  ``knowledge_uncertainty``; like CatBoost, their ``data_uncertainty`` and
                  ``total_uncertainty`` are NaN for multi-target regression.
                - If ``return_quantiles=True``: A tuple containing:
                    - The DataFrame described above.
                    - ``np.ndarray`` of quantile values with shape ``(n_samples, n_levels)``
                      (``(n_samples, n_levels, n_targets)`` for multi-target), one column per
                      level in ``sorted(set(quantiles) | {0.25, 0.5, 0.75})``.
                - If ``uncertainty_for_opt=True``: a ``pd.DataFrame`` with exactly one column
                  (like CatBoost and RandomForest): ``knowledge_uncertainty`` (epistemic) —
                  BALSA-EMD scores for a flow head with dropout, MC-dropout std/IQR for a
                  non-flow head — or ``total_uncertainty`` when no epistemic estimate is
                  available (flow head without dropout). For multi-target regression with a
                  non-flow head the ``knowledge_uncertainty`` column holds the maximum
                  per-target value, the same reduction CatBoost applies.

        Example:
            >>> # Flow head with dropout (both uncertainties)
            >>> reg = NODERegressor(head_type="flow", input_dropout=0.1, max_epochs=100)
            >>> reg.fit(X_train, y_train)
            >>> results = reg.predict_uncertainty(X_test)
            >>> print(results[["mean_predictions", "total_uncertainty"]].head())
            >>> # With quantiles (like TabPFN / RandomForest); 0.25 and 0.75 are added
            >>> results, quantiles_array = reg.predict_uncertainty(
            ...     X_test, return_quantiles=True, quantiles=[0.025, 0.5, 0.975]
            ... )
            >>> lower, q25, median, q75, upper = quantiles_array.T
        """
        if num_samples < 1 or num_flow_samples < 1 or (num_mc_samples is not None and num_mc_samples < 1):
            raise ValueError("Sampling counts must be positive.")
        # Check if using flow head
        is_flow_head = (
            hasattr(self, "module_") and hasattr(self.module_, "head_type") and self.module_.head_type == "flow"
        )

        # For flow heads, only input/tree dropout influence MC uncertainty.
        has_dropout = self._has_active_dropout(include_mlp=not is_flow_head)

        if uncertainty_for_opt and is_flow_head and has_dropout:
            knowledge_method = "balsa_emd"

        if return_quantiles and not is_flow_head:
            raise ValueError(
                "Quantiles are only available for flow heads (head_type='flow'). "
                "Non-flow heads estimate uncertainty via MC-dropout, which yields a "
                "mean and std/IQR but not a calibrated predictive distribution. "
                "Set return_quantiles=False."
            )

        index = X.index if isinstance(X, pd.DataFrame) else None
        n_targets = int(getattr(self.module_, "output_dim", 1))
        # Flow entropies are one likelihood over all targets, so they stay joint (unprefixed) columns.
        joint_fields = ("knowledge_uncertainty", "data_uncertainty", "total_uncertainty") if is_flow_head else ()

        # The IQR levels are always reported, so the quantile columns are the sorted union with DEFAULT_QUANTILES.
        quantiles = sorted(set(quantiles) | set(DEFAULT_QUANTILES))

        quantile_predictions = None
        if return_quantiles and is_flow_head:
            quantile_predictions = self._flow_quantiles(
                X, quantiles, num_samples=num_samples, num_mc_samples=num_mc_samples, has_dropout=has_dropout
            )

        # Flow head with dropout: use combined uncertainty (best option)
        if is_flow_head and has_dropout:
            # Get the full stats to access total_uncertainty
            stats = self.predict_with_combined_uncertainty(
                X,
                num_mc_samples=num_samples if num_mc_samples is None else num_mc_samples,
                num_flow_samples=num_flow_samples,
                knowledge_method=knowledge_method,
                return_all=True,
            )

            knowledge_unc = stats["knowledge_uncertainty"]
            data_unc = stats["data_uncertainty"]  # Always 1D (scalar per sample)
            total_unc = stats["total_uncertainty"]  # Always 1D (scalar per sample)

            results = _build_uncertainty_frame(
                {
                    # The point prediction is the mode, as returned by predict(); the MC-pooled mean is separate.
                    "pred": self.predict(X, num_samples=num_samples),
                    "mean_predictions": stats["predictions"],
                    "knowledge_uncertainty": knowledge_unc,
                    "data_uncertainty": data_unc,  # Always scalar
                    "total_uncertainty": total_unc,  # Always scalar
                },
                index,
                n_targets,
                joint_fields,
            )

        # Flow head without dropout: use flow uncertainty only
        elif is_flow_head:
            self._warn_zero_dropout_mc("predict_uncertainty (flow head)")
            X_prep = self._prepare_data_for_node(X)
            self.module_.eval()

            all_modes = []
            all_means = []
            data_unc_list = []

            with torch.no_grad():
                for yp in self.forward_iter(X_prep, training=False):
                    # Point prediction = mode (max log_prob sample)
                    mode_pred, _ = compute_flow_mode_and_uncertainty(yp, num_samples)
                    # Data uncertainty = differential entropy H[p] (aleatoric)
                    fsamples = yp.sample(torch.Size([num_samples]))
                    entropy = -yp.log_prob(fsamples).mean(dim=0)
                    all_modes.append(mode_pred)
                    all_means.append(fsamples.mean(dim=0))
                    data_unc_list.append(entropy)

            # Concatenate and convert to numpy
            predictions = torch.cat(all_modes, 0).cpu().numpy()
            mean_predictions = torch.cat(all_means, 0).cpu().numpy()
            uncertainties = torch.cat(data_unc_list, 0).cpu().numpy().flatten()  # Always 1D

            results = _build_uncertainty_frame(
                {
                    "pred": predictions,
                    "mean_predictions": mean_predictions,
                    "knowledge_uncertainty": None,
                    "data_uncertainty": uncertainties,  # Always scalar (1D array)
                    "total_uncertainty": uncertainties,  # Always scalar (1D array)
                },
                index,
                n_targets,
                joint_fields,
            )

        # Non-flow heads: use MC Dropout (std/IQR only — no quantiles)
        else:
            predictions = self.predict(X)

            uncertainties, mean_predictions = super()._predict_uncertainty_mc_dropout(
                X,
                num_samples=num_samples,
                quantiles=None,
                return_dataframe=False,
                use_std=use_std,
                return_mean=True,
            )

            results = _build_uncertainty_frame(
                {
                    "pred": predictions,
                    "mean_predictions": mean_predictions,
                    "knowledge_uncertainty": uncertainties,
                    "data_uncertainty": None,
                    # Like CatBoost, multi-target regression leaves total_uncertainty unset (NaN).
                    "total_uncertainty": uncertainties if n_targets == 1 else None,
                },
                index,
                n_targets,
            )

        if uncertainty_for_opt:
            # One-column DataFrame, as returned by CatBoost and RandomForest.
            if n_targets > 1 and not is_flow_head:
                # Multi-target: the max of the per-target epistemic scores, named for what it holds.
                knowledge_columns = [f"target_{i}_knowledge_uncertainty" for i in range(n_targets)]
                acquisition = results[knowledge_columns].astype(float).max(axis=1)
                return pd.DataFrame({"knowledge_uncertainty": acquisition}, index=results.index)
            # Epistemic (knowledge) uncertainty is the active-learning acquisition
            # signal (BALSA-EMD for flow+dropout); fall back to total_uncertainty for
            # a flow head without dropout, which exposes no epistemic estimate.
            column = "knowledge_uncertainty" if results["knowledge_uncertainty"].notna().any() else "total_uncertainty"
            return results[[column]]

        if return_quantiles:
            return results, quantile_predictions

        return results

    def _flow_quantiles(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        quantiles: List[float],
        *,
        num_samples: int,
        num_mc_samples: Optional[int],
        has_dropout: bool,
    ) -> npt.NDArray[np.float32]:
        """Sample flow quantiles in target units, shaped ``(N, n_q)`` or ``(N, n_q, n_targets)``.

        With active dropout, samples are pooled across MC-dropout passes so the quantiles reflect total
        (epistemic + aleatoric) uncertainty, not aleatoric only.
        """
        X_prep = self._prepare_data_for_node(X)
        model = self.module_
        model.eval()

        if has_dropout:
            # Split the sample budget across MC passes.
            n_mc = num_mc_samples if num_mc_samples is not None else max(5, num_samples // 20)
            n_flow_per_pass = max(10, num_samples // n_mc)
            model.training = True
            for _m in model.modules():
                if isinstance(_m, (DenseODSTBlock, nn.Dropout)):
                    _m.training = True
            all_quantiles = []
            try:
                with torch.no_grad():
                    for batch in self._get_inference_iterator(X_prep):
                        features = batch[0] if isinstance(batch, (tuple, list)) else batch
                        features = features.to(self.device)
                        pooled = torch.cat(
                            [
                                self._flow_in_target_units(model(features)).sample(torch.Size([n_flow_per_pass]))
                                for _ in range(n_mc)
                            ],
                            dim=0,
                        )
                        all_quantiles.append(
                            torch.stack([torch.quantile(pooled, quantile, dim=0) for quantile in quantiles], dim=0)
                        )
            finally:
                model.eval()
        else:
            all_quantiles = []
            with torch.no_grad():
                for yp in self.forward_iter(X_prep, training=False):
                    samples = yp.sample(torch.Size([num_samples]))  # (S, batch, D)
                    all_quantiles.append(torch.stack([torch.quantile(samples, q, dim=0) for q in quantiles], dim=0))

        quantile_predictions = torch.cat(all_quantiles, dim=1).cpu().numpy()  # (n_q, N, D)
        quantile_predictions = np.transpose(quantile_predictions, (1, 0, 2))  # (N, n_q, D)
        if quantile_predictions.shape[2] == 1:
            quantile_predictions = quantile_predictions.squeeze(axis=2)
        return quantile_predictions  # type: ignore[no-any-return]

    def predict_quantiles(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        quantiles: Optional[List[float]] = None,
        num_samples: int = 200,
    ) -> npt.NDArray[np.float32]:
        """
        Predict quantiles at inference time (compatible with TabPFN / RandomForest interface).

        For **flow heads**, quantiles are computed by sampling from the learned
        conditional distribution $p(y \\mid x)$.
        Only supported for flow heads; non-flow heads raise ``ValueError`` because
        they do not model a predictive distribution.

        Args:
            X: Input features.
            quantiles: List of quantiles in [0, 1] to compute.
                If None, uses ``[0.025, 0.25, 0.5, 0.75, 0.975]``.
            num_samples: Number of flow samples or MC Dropout forward passes.
                Default: 200.

        Returns:
            Array of shape ``(n_samples, n_quantiles)`` for single-target or
            ``(n_samples, n_quantiles, n_targets)`` for multi-target regression.

        Example:
            >>> reg = NODERegressor(head_type="flow", flow_type="NSF")
            >>> reg.fit(X_train, y_train)
            >>> q = reg.predict_quantiles(X_test, quantiles=[0.025, 0.5, 0.975])
            >>> lower, median, upper = q[:, 0], q[:, 1], q[:, 2]
        """
        is_flow_head = (
            hasattr(self, "module_") and hasattr(self.module_, "head_type") and self.module_.head_type == "flow"
        )
        if not is_flow_head:
            raise ValueError(
                "predict_quantiles() is only available for flow heads (head_type='flow'). "
                "Non-flow heads do not model a predictive distribution."
            )

        if quantiles is None:
            quantiles = [0.025, 0.25, 0.5, 0.75, 0.975]

        # Validate
        invalid = [q for q in quantiles if not 0 <= q <= 1]
        if invalid:
            raise ValueError(f"Quantiles must be in [0, 1]. Got invalid values: {invalid}")
        if num_samples < 1:
            raise ValueError("Sampling counts must be positive.")

        return self._flow_quantiles(
            X,
            sorted(quantiles),
            num_samples=num_samples,
            num_mc_samples=None,
            has_dropout=self._has_active_dropout(include_mlp=False),
        )

    def predict_with_combined_uncertainty(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        num_mc_samples: int = 50,
        num_flow_samples: int = 100,
        knowledge_method: Literal["bald", "balsa_emd"] = "bald",
        return_all: bool = False,
    ) -> Union[
        Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.float32]],
        Dict[str, Optional[npt.NDArray[np.float32]]],
    ]:
        """
        Decompose prediction uncertainty into knowledge (epistemic) and data (aleatoric) components.

        Flow-head only. Requires dropout > 0 for knowledge uncertainty.

        Predictions, samples, MC means and MC standard deviations use the
        target units supplied to ``fit``. Data/total/per-pass entropies include
        the inverse-scaling log-Jacobian (sum of log scales for joint targets).
        BALD mutual information is invariant to this change of units; BALSA-EMD
        is computed from inverse-transformed samples. The training/validation
        loss remains negative log likelihood in standardized coordinates.

        Algorithm (information-theoretic / BALD decomposition):
            Treat the ``num_mc_samples`` MC-dropout passes as an ensemble of flows
            ``{p_t(y|x)}``. Using differential entropies estimated by Monte-Carlo
            (``H[p] = -E_{y~p}[log p(y)] ≈ -(1/S) Σ_s log p(y_s)``, ``y_s ~ p``):

            * ``data``  (aleatoric)  = ``(1/T) Σ_t H[p_t]``     — expected entropy
            * ``total``              = ``H[(1/T) Σ_t p_t]``     — mixture entropy
            * ``knowledge`` (epist.) = ``total - data``        — mutual information (≥ 0)

            ``data`` and ``total`` are differential entropies (nats) and may be
            negative for peaked flows; the mutual-information ``knowledge`` term is
            provably non-negative (clamped at 0 to absorb Monte-Carlo noise) so the
            identity ``total == data + knowledge`` holds exactly.

                        This mutual information also equals the mean KL divergence from each
                        dropout density to their mixture. It captures differences in location
                        and shape even when all component entropies are identical.

                The alternative ``balsa_emd`` score sums empirical Wasserstein-1 distances
                between consecutive dropout distributions. For multiple targets it uses
                random one-dimensional projections (sliced Wasserstein), not exact joint
                Earth Mover's Distance. This score depends on target scaling, the number
                of dropout passes, and finite-sample noise. Keep these settings fixed when
                ranking candidates; even identical densities can have positive empirical
                distance. It is not calibrated uncertainty and is not additive with entropy.

                MC dropout approximates a model ensemble; it does not guarantee calibrated
                uncertainty. Validate density quality, interval coverage, and acquisition
                performance for the intended dataset. Related methods include BALD
                (Houlsby et al., 2011), MC dropout (Gal and Ghahramani, 2016), and BALSA
                (Werner and Schmidt-Thieme, 2025).

        Args:
            X: Input features [n_samples, n_features]
            num_mc_samples: MC Dropout forward passes (default: 50)
            num_flow_samples: Samples from flow per pass (default: 100)
            knowledge_method: Epistemic uncertainty method for flow+dropout.
                ``"bald"`` uses the entropy decomposition ``total - data``
                (default, additive in nats). ``"balsa_emd"`` uses sampled
                BALSA-EMD disagreement between consecutive MC passes.
            return_all: If True, return dict with all stats; else return tuple.

        Returns:
            If return_all=False:
                (predictions, knowledge_uncertainty, data_uncertainty)
            If return_all=True:
                Dict with 'predictions', 'knowledge_uncertainty', 'data_uncertainty',
                'total_uncertainty', 'mc_means', 'mc_uncertainties', 'mc_stds'.
                For ``knowledge_method='balsa_emd'``, ``total_uncertainty`` is
                ``NaN`` because EMD scores are not in entropy units and therefore
                cannot be added to ``data_uncertainty``.
        """
        # Check if using flow head
        is_flow_head = (
            hasattr(self, "module_") and hasattr(self.module_, "head_type") and self.module_.head_type == "flow"
        )

        if not is_flow_head:
            raise ValueError(
                "predict_with_combined_uncertainty() only works with flow heads. "
                "Current head_type is not 'flow'. Use predict_uncertainty() instead."
            )

        if knowledge_method not in {"bald", "balsa_emd"}:
            raise ValueError("knowledge_method must be one of {'bald', 'balsa_emd'}.")
        if num_mc_samples < 1 or num_flow_samples < 1:
            raise ValueError("num_mc_samples and num_flow_samples must be positive.")

        # Check if ANY dropout is configured that affects the flow head.
        # Note: mlp_dropout is not relevant for flow heads (only for MLP heads).
        has_dropout = self._has_active_dropout(include_mlp=False)

        # Prepare data
        X = self._prepare_data_for_node(X)

        # If no dropout configured there is only a single flow p(y|x), so the
        # epistemic (mutual-information) term is exactly 0. Data uncertainty is the
        # flow's differential entropy H[p] = -E_{y~p}[log p(y)] (aleatoric).
        if not has_dropout:
            self._warn_zero_dropout_mc("predict_with_combined_uncertainty")
            self.module_.eval()

            all_means = []
            data_unc_list = []

            with torch.no_grad():
                for yp in self.forward_iter(X, training=False):
                    samples = yp.sample(torch.Size([num_flow_samples]))  # [S, batch, output_dim]
                    log_p = yp.log_prob(samples)  # [S, batch]
                    # Differential entropy (Monte-Carlo estimate) = data uncertainty
                    entropy = -log_p.mean(dim=0)  # [batch]
                    all_means.append(samples.mean(dim=0))  # [batch, output_dim]
                    data_unc_list.append(entropy)

            # Concatenate and convert to numpy
            predictions = torch.cat(all_means, 0).cpu().numpy()
            data_uncertainty = torch.cat(data_unc_list, 0).cpu().numpy()

            # No knowledge uncertainty without dropout
            knowledge_uncertainty = None

            # Flatten if single target
            output_dim = getattr(self.module_, "output_dim", 1)
            if output_dim == 1:
                predictions = predictions.flatten()
                data_uncertainty = data_uncertainty.flatten()

            if return_all:
                return {
                    "predictions": predictions,
                    "knowledge_uncertainty": knowledge_uncertainty,
                    "data_uncertainty": data_uncertainty,
                    "total_uncertainty": data_uncertainty,  # Only data uncertainty
                    "mc_means": None,  # No MC samples without dropout
                    "mc_stds": None,
                }
            else:
                return predictions, knowledge_uncertainty, data_uncertainty

        # ------------------------------------------------------------------
        # Flow + MC-dropout: information-theoretic (BALD) decomposition.
        #
        # Treat the T = num_mc_samples dropout passes as an ensemble of flows
        # {p_t(y|x)}.  With differential entropies estimated by Monte-Carlo
        # (H[p] = -E_{y~p}[log p(y)] ~= -(1/S) sum_s log p(y_s), y_s ~ p):
        #
        #     data  (aleatoric) = (1/T) sum_t H[p_t]            (expected entropy)
        #     total             = H[(1/T) sum_t p_t]            (mixture entropy)
        #     knowledge (epist.) = total - data                 (mutual information >= 0)
        #
        # data/total are DIFFERENTIAL entropies (nats) and may be negative for
        # peaked flows; the mutual-information (knowledge) term is provably >= 0.
        #
        # IMPORTANT: dropout is enabled but the model stays in eval() so BatchNorm
        # keeps its running statistics (see MC-dropout notes).
        # ------------------------------------------------------------------
        # Enable MC-dropout WITHOUT enabling BatchNorm training: keep the whole
        # model in eval() (so BatchNorm keeps using its running statistics and is
        # never updated) and switch ON *only* the dropout mechanisms. Mirrors
        # _predict_uncertainty_mc_dropout and keeps all three dropout paths active:
        #   * tree_dropout   - gated on the top module's own `.training` flag
        #   * input_dropout  - gated on each DenseODSTBlock's `.training` flag
        #   * mlp_dropout    - standard nn.Dropout layers (flow-head conditioner)
        model = self.module_
        model.eval()
        model.training = True
        for _m in model.modules():
            if isinstance(_m, (DenseODSTBlock, nn.Dropout)):
                _m.training = True

        # Collect, per batch, the T stochastic flow distributions and S samples
        # drawn from each.  The distribution objects are stored so we can later
        # cross-evaluate log p_{t'}(y_{t,s}) for the mixture-entropy term.
        # Call the module directly (not forward_iter) so skorch does not reset the
        # training flags per batch.
        dists_by_batch = []  # dists_by_batch[b][t]
        samples_by_batch = []  # samples_by_batch[b][t] : (S, B, D)

        try:
            with torch.no_grad():
                for batch in self._get_inference_iterator(X):
                    features = batch[0] if isinstance(batch, (tuple, list)) else batch
                    features = features.to(self.device)
                    batch_distributions = []
                    batch_samples = []
                    for _ in range(num_mc_samples):
                        distribution = self._flow_in_target_units(model(features))
                        batch_distributions.append(distribution)
                        batch_samples.append(distribution.sample(torch.Size([num_flow_samples])))
                    dists_by_batch.append(batch_distributions)
                    samples_by_batch.append(batch_samples)
        finally:
            model.eval()

        T = num_mc_samples
        log_T = float(np.log(T))

        data_list = []
        total_list = []
        pred_list = []
        per_pass_entropy_list = []  # each (T, B) -> mc_uncertainties
        per_pass_mean_list = []  # each (T, B, D) -> mc_means
        per_pass_std_list = []

        with torch.no_grad():
            for b in range(len(dists_by_batch)):
                dists_b = dists_by_batch[b]  # list length T
                samples_b = samples_by_batch[b]  # list length T of (S, B, D)

                per_source_mix = []  # each (S, B): log p-bar(y_{t,s})
                per_source_self = []  # each (S, B): log p_t(y_{t,s})
                for t in range(T):
                    samp_t = samples_b[t]  # (S, B, D)
                    if knowledge_method == "bald":
                        lp_stack = torch.stack([distribution.log_prob(samp_t) for distribution in dists_b], dim=0)
                        per_source_mix.append(torch.logsumexp(lp_stack, dim=0) - log_T)
                        per_source_self.append(lp_stack[t])
                    else:
                        per_source_self.append(dists_b[t].log_prob(samp_t))

                self_all = torch.stack(per_source_self, dim=0)  # (T, S, B)

                # Differential entropies (per sample in batch)
                if per_source_mix:
                    total_list.append(-torch.stack(per_source_mix, dim=0).mean(dim=(0, 1)))
                data_list.append(-self_all.mean(dim=(0, 1)))  # (B,)

                # Per-pass diagnostics
                per_pass_entropy_list.append(-self_all.mean(dim=1))  # (T, B)
                samp_stack = torch.stack(samples_b, dim=0)  # (T, S, B, D)
                per_pass_mean_list.append(samp_stack.mean(dim=1))  # (T, B, D)
                per_pass_std_list.append(samp_stack.std(dim=1, unbiased=False))

                # Point prediction: mean over all pooled samples
                pred_list.append(samp_stack.mean(dim=(0, 1)))  # (B, D)

        data_uncertainty = torch.cat(data_list, dim=0).detach().cpu().numpy()  # (N,)
        predictions = torch.cat(pred_list, dim=0).detach().cpu().numpy()  # (N, D)

        if knowledge_method == "bald":
            total_raw = torch.cat(total_list, dim=0).detach().cpu().numpy()
            # Knowledge = mutual information = total - data. Clamp at 0
            # (Monte-Carlo noise can push the Jensen gap slightly negative), then
            # re-derive total so total == data + knowledge holds exactly.
            knowledge_uncertainty = np.maximum(total_raw - data_uncertainty, 0.0)
            total_uncertainty = data_uncertainty + knowledge_uncertainty
        else:
            # Sample-only BALSA-EMD style disagreement score from consecutive
            # MC-dropout flow passes. This is a ranking signal, not additive with
            # entropy terms, so total_uncertainty is marked unavailable (NaN).
            knowledge_uncertainty = balsa_emd_from_mc_samples(samples_by_batch, reduction="sum")
            total_uncertainty = np.full_like(data_uncertainty, np.nan, dtype=float)

        # Per-pass diagnostics: (T, N) -> (num_mc, N, 1); means (num_mc, N, D)
        mc_unc = torch.cat(per_pass_entropy_list, dim=1).unsqueeze(-1).detach().cpu().numpy()
        mc_means = torch.cat(per_pass_mean_list, dim=1).detach().cpu().numpy()
        mc_stds = torch.cat(per_pass_std_list, dim=1).detach().cpu().numpy()

        # Flatten per-sample scores to 1D
        data_uncertainty = data_uncertainty.flatten()
        knowledge_uncertainty = knowledge_uncertainty.flatten()
        total_uncertainty = total_uncertainty.flatten()

        # Flatten predictions if single target
        output_dim = getattr(self.module_, "output_dim", 1)
        if output_dim == 1:
            predictions = predictions.flatten()

        if return_all:
            return {
                "predictions": predictions,
                "knowledge_uncertainty": knowledge_uncertainty,
                "data_uncertainty": data_uncertainty,
                "total_uncertainty": total_uncertainty,
                "knowledge_method": knowledge_method,
                "mc_means": mc_means,  # [num_mc, total_samples, output_dim]
                "mc_uncertainties": mc_unc,  # [num_mc, total_samples, 1] - per-pass entropy
                "mc_stds": mc_stds,
            }
        else:
            return predictions, knowledge_uncertainty, data_uncertainty

    def suggested_params_head(
        self,
        trial: Trial,
        suggested_params: Dict[str, Any],
        y: Union[pd.DataFrame, pd.Series, npt.NDArray[Any]],
        prefix: str,
    ) -> Dict[str, Any]:
        """Suggest head-type and associated hyperparameters for regression.

        When ``tune_head=True`` the head type is tuned among
        ``(subset, mlp, linear)``.  The ``flow`` head is **not**
        included in automatic tuning — it must be selected explicitly
        by setting ``head_type='flow'`` with ``tune_head=False``, which
        will then tune the flow-specific architecture parameters.
        """
        if self.tune_head:
            suggested_params[prefix + "head_type"] = trial.suggest_categorical(
                prefix + "head_type", ("subset", "mlp", "linear")
            )
            selected_head = suggested_params[prefix + "head_type"]
        else:
            selected_head = self.head_type

        if selected_head == "mlp":
            suggested_params = self._suggest_mlp_params(trial, suggested_params, prefix, y)

        if selected_head == "flow":
            suggested_params = self._suggest_flow_params(trial, suggested_params, prefix)

        return suggested_params

    def _suggest_flow_params(
        self,
        trial: Trial,
        suggested_params: Dict[str, Any],
        prefix: str,
    ) -> Dict[str, Any]:
        """Suggest flow head hyperparameters.

        Called by :meth:`suggested_params_head` when the selected (or fixed)
        head type is ``"flow"``.  Tunes the normalizing-flow architecture,
        number of transforms, and type-specific parameters.
        """
        suggested_params[prefix + "flow_type"] = trial.suggest_categorical(
            prefix + "flow_type",
            FlowHead.SUPPORTED_FLOW_TYPES,
        )

        selected_flow_type = suggested_params[prefix + "flow_type"]

        # Coupling / autoregressive flow transforms (every type except GMM)
        if selected_flow_type in ("NICE", "NAF", "UNAF", "NSF", "BPF"):
            suggested_params[prefix + "flow_transforms"] = trial.suggest_int(prefix + "flow_transforms", 2, 5)

        # Hidden signal dimension (NAF / UNAF)
        if selected_flow_type in ("NAF", "UNAF"):
            suggested_params[prefix + "flow_signal"] = trial.suggest_int(prefix + "flow_signal", 8, 32)

        # Mixture components (GMM)
        if selected_flow_type == "GMM":
            suggested_params[prefix + "flow_components"] = trial.suggest_int(prefix + "flow_components", 4, 16)

        # Spline bins (NSF)
        if selected_flow_type == "NSF":
            suggested_params[prefix + "flow_bins"] = trial.suggest_int(prefix + "flow_bins", 4, 16)

        # Polynomial degree (BPF)
        if selected_flow_type == "BPF":
            suggested_params[prefix + "flow_degree"] = trial.suggest_int(prefix + "flow_degree", 8, 32)

        return suggested_params

    def default_parameters(self, prefix: str = "") -> Dict[str, Any]:
        """Default hyperparameters for NODE regression.

        Extends the base architecture defaults with the default head type
        and, when head tuning is active, sensible starting points for
        MLP and flow parameters that Optuna can refine.
        """
        defaults = super().default_parameters(prefix)
        defaults[prefix + "head_type"] = "subset"

        if self.tune_head:
            # MLP defaults (Optuna starting point when MLP is sampled)
            defaults[prefix + "mlp_dropout"] = 0.1
            defaults[prefix + "mlp_activation"] = "ReLU"
            # Flow defaults (Optuna starting point when flow is sampled)
            defaults[prefix + "flow_type"] = "NSF"
            defaults[prefix + "flow_bins"] = 8
        elif self.head_type == "flow":
            # Lower lr default for fixed flow head — joint backbone+flow training is lr-sensitive.
            defaults[prefix + "lr"] = 1e-3

        return defaults


class NODEClassifier(_BaseNODEEstimator, NeuralNetClassifier):
    """
    Sklearn-compatible NODE classifier for tabular data.

    Supported:
        - Binary classification (CrossEntropyLoss)
        - Multiclass classification (CrossEntropyLoss)
        - Multi-label binary (BCEWithLogitsLoss)
        - Single-label targets are encoded internally and predictions preserve the original labels
        - Head types: subset, linear, mlp (flow is regression-only)

    Key Features:
        - Auto dimension detection via InputOutputShapeSetter callback
        - Mixed data types with categorical embeddings. Categorical columns must
          be declared explicitly via ``cat_features`` (like CatBoost); they are
          never auto-detected.
        - Head types: subset (default), linear, mlp
        - Uncertainty via Monte Carlo Dropout (requires input_dropout > 0)
                - Optional batch-size tuning with ``batch_size_tuning_upper_bound``;
                    tuning starts from the user-set ``batch_size`` and explores larger
                    doubled sizes up to the bound.
        - Validation split + early stopping are opt-in via ``train_split``

    MC Dropout Uncertainty:
        Multiple forward passes with dropout enabled produce a distribution of
        predictions. Spread (std/IQR) across passes measures model confidence.
        Low spread = confident; high spread = uncertain.

    Examples:
        >>> clf = NODEClassifier(num_trees=2048, depth=6, max_epochs=100)
        >>> clf.fit(X_train, y_train)
        >>> predictions = clf.predict(X_test)
        >>> probabilities = clf.predict_proba(X_test)

        >>> # Enable validation + early stopping (opt-in):
        >>> from skorch.dataset import ValidSplit
        >>> clf_es = NODEClassifier(
        ...     train_split=ValidSplit(cv=0.2, random_state=42),
        ... )
        >>> clf_es.fit(X_train, y_train)

        >>> # With uncertainty
        >>> clf = NODEClassifier(input_dropout=0.1, max_epochs=100)
        >>> clf.fit(X_train, y_train)
        >>> results = clf.predict_uncertainty(X_test, num_samples=100)
    """

    def __init__(
        self,
        # ====================================================================
        # Core Architecture (most important parameters)
        # ====================================================================
        num_trees: int = 512,  # Number of trees in ensemble
        depth: int = 4,  # Tree depth (complexity)
        num_layers: int = 1,  # Number of NODE layers
        # ====================================================================
        # Head Configuration (prediction layer)
        # ====================================================================
        head_type: str = "subset",  # "subset", "linear", or "mlp" (flow not supported)
        mlp_hidden_dims: Optional[List[int]] = None,  # MLP hidden layer sizes; default [128, 64, 32]
        mlp_activation: str = "ReLU",  # "ReLU", "GELU", or "LeakyReLU" (if head_type="mlp")
        # ====================================================================
        # Dropout & Regularization (for uncertainty estimation)
        # ====================================================================
        input_dropout: float = 0.0,  # Dropout on input features (use > 0 for uncertainty)
        input_dropout_only_input: bool = False,
        tree_dropout: float = 0.02,  # Mild tree dropout regularization
        tree_dropout_only_head: bool = True,
        mlp_dropout: float = 0.1,  # Dropout in MLP head (if head_type="mlp")
        embedding_dropout: float = 0.0,  # Dropout on categorical embeddings
        # ====================================================================
        # Training Configuration
        # ====================================================================
        max_epochs: int = 100,  # Number of training epochs
        lr: float = 0.005,  # Learning rate
        batch_size: int = 128,  # Batch size for training
        batch_size_tuning_upper_bound: Optional[int] = 512,  # Upper bound for tuning batch_size
        optimizer: type = torch.optim.Adam,  # Optimizer class
        criterion: type = nn.CrossEntropyLoss,  # Loss function
        device: str = "cuda" if torch.cuda.is_available() else "cpu",  # Device (cuda/cpu)
        # ====================================================================
        # Advanced Architecture (usually keep defaults)
        # ====================================================================
        choice_function: str = "entmax15",  # Feature selection: "entmax15" or "sparsemax"
        bin_function: str = "entmoid15",  # Binning function: "entmoid15" or "sparsemoid"
        additional_tree_output_dim: int = 3,  # Additional output dimensions per tree
        max_layers_retained: Optional[int] = None,  # Max previous layers seen by the current layer (None = all)
        initialize_response: str = "normal",  # Response init: "normal" or "uniform"
        initialize_selection_logits: str = "uniform",  # Selection init: "uniform" or "normal"
        threshold_init_beta: float = 1.0,  # Beta for threshold initialization
        threshold_init_cutoff: float = 1.0,  # Cutoff for threshold initialization
        batch_norm_continuous_input: bool = False,  # Batch norm on continuous features
        # ====================================================================
        # Framework Integration (Mother/Skorch compatibility)
        # ====================================================================
        model_type: str = "classification_binary",  # Model type for Mother framework
        cat_features: Optional[List[str]] = None,  # Column names to treat as categorical (like CatBoost)
        iterator_train__shuffle: bool = True,  # Shuffle training data
        train_split: Optional[Any] = None,  # Validation split (None = no validation)
        callbacks: Optional[List[Any]] = None,  # Additional Skorch callbacks
        tune_head: bool = True,  # Tune head params during hyperparameter search
        tree_chunk_size: Optional[int] = 256,
        **kwargs: Any,
    ) -> None:
        """Configure the NODE classifier's architecture, head, dropout, and training settings (see class docstring)."""
        # Store Mother framework compatibility parameters
        if model_type not in ["classification_binary", "classification_multiclass", "classification_multilabel"]:
            module_logger.warning(
                f"model_type '{model_type}' is unusual for NODEClassifier. "
                f"Expected 'classification_binary', 'classification_multiclass', or 'classification_multilabel'."
            )
        self.model_type = model_type

        # Classifier does not accept any flow-specific kwargs.
        self._user_provided_criterion = criterion is not nn.CrossEntropyLoss
        invalid_flow_kwargs = sorted(k for k in kwargs if k.startswith("flow_"))
        if invalid_flow_kwargs:
            raise TypeError(
                "NODEClassifier() got unexpected keyword argument(s): "
                f"{invalid_flow_kwargs}. Flow configuration is only supported by "
                "NODERegressor(head_type='flow')."
            )

        # Validate head_type: flow is not supported for classification
        if head_type == "flow":
            raise ValueError(
                "head_type='flow' is not supported for classification. Flow heads are only available for NODERegressor."
            )

        # Resolve mutable default for mlp_hidden_dims
        if mlp_hidden_dims is None:
            mlp_hidden_dims = list(_DEFAULT_MLP_HIDDEN_DIMS)

        # Keep internal defaults for shared base-class wiring (classifier never uses flow head).
        flow_type = "NSF"
        flow_transforms = 3
        flow_bins = 8
        flow_degree = 16
        flow_signal = 16
        flow_components = 8

        # Store all NODE parameters using base class method
        self._store_node_parameters(
            num_layers,
            num_trees,
            additional_tree_output_dim,
            depth,
            choice_function,
            bin_function,
            max_layers_retained,
            input_dropout,
            initialize_response,
            initialize_selection_logits,
            threshold_init_beta,
            threshold_init_cutoff,
            embedding_dropout,
            batch_norm_continuous_input,
            head_type,
            mlp_hidden_dims,
            mlp_dropout,
            mlp_activation,
            tree_dropout,
            flow_type,
            flow_transforms,
            flow_bins,
            flow_degree,
            flow_signal,
            flow_components,
            batch_size_tuning_upper_bound,
            callbacks,
            cat_features,
            input_dropout_only_input=input_dropout_only_input,
            tree_dropout_only_head=tree_dropout_only_head,
            tree_chunk_size=tree_chunk_size,
        )

        # Prepare callbacks list (inject EarlyStopping when val split active)
        callbacks_list = self._prepare_callbacks(callbacks, train_split=train_split)

        # Disable NeuralNetClassifier's default valid_acc scorer when a validation
        # split is active — it calls predict() on a Skorch Subset which is
        # incompatible with NODE's custom data pipeline.
        if train_split is not None:
            kwargs.setdefault("callbacks__valid_acc", None)

        super().__init__(
            **self._build_skorch_init_params(
                output_dim_placeholder=2,
                criterion=criterion,
                optimizer=optimizer,
                lr=lr,
                max_epochs=max_epochs,
                batch_size=batch_size,
                iterator_train__shuffle=iterator_train__shuffle,
                train_split=train_split,
                callbacks_list=callbacks_list,
                device=device,
                **kwargs,
            )
        )

        # Store the tuning parameters
        self.tune_head = tune_head

    @property
    def _supports_flow_configuration(self) -> bool:
        """NODEClassifier never exposes regression-only flow configuration."""
        return False

    def _set_loss(self, y: Union[pd.Series, npt.NDArray[Any], None] = None) -> None:
        """Set appropriate loss for classification tasks.

        Uses ``BCEWithLogitsLoss`` for multi-label targets (2-D *y* with
        more than one column) and ``CrossEntropyLoss`` for standard
        single-label classification.
        """
        if y is not None and hasattr(y, "shape") and len(y.shape) > 1 and y.shape[1] > 1:
            module_logger.info("LossFunctionSetter: Detected multi-label classification, using BCEWithLogitsLoss")
            self.criterion = nn.BCEWithLogitsLoss
            self.criterion_ = nn.BCEWithLogitsLoss()
        elif not isinstance(self.criterion_, nn.CrossEntropyLoss):
            module_logger.info("LossFunctionSetter: Using CrossEntropyLoss for classification")
            self.criterion = nn.CrossEntropyLoss
            self.criterion_ = nn.CrossEntropyLoss()

    def fit(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        y: Union[pd.Series, npt.NDArray[Any]],
        **fit_params: Any,
    ) -> "NODEClassifier":
        """Enhanced fit method with DataFrame support."""
        X = self._prepare_fit_X(X)
        y = self._prepare_fit_y(y, fit_encoder=True)
        return super().fit(X, y, **fit_params)  # type: ignore

    def _prepare_fit_y(self, y: Any, *, fit_encoder: bool) -> npt.NDArray[Any]:
        """Encode labels: float32 indicators for multi-label targets, int64 class indices otherwise.

        Raises:
            ValueError: For ``nn.BCELoss`` (the module outputs logits), or ``nn.BCEWithLogitsLoss`` with 1-D
                labels, whose single logit the multi-class output layer cannot provide.
        """
        if isinstance(y, (pd.DataFrame, pd.Series)):
            y = y.values
        y = np.asarray(y)
        criterion_class = self.criterion if isinstance(self.criterion, type) else type(self.criterion)
        if self._user_provided_criterion and criterion_class is nn.BCELoss:
            raise ValueError("NODEClassifier outputs logits; use nn.BCEWithLogitsLoss instead of nn.BCELoss.")

        if y.ndim > 1 and y.shape[1] > 1:
            if fit_encoder:
                self.target_encoder_ = None
            return y.astype(np.float32)

        y = y.ravel()
        if self._user_provided_criterion and criterion_class is nn.BCEWithLogitsLoss:
            raise ValueError(
                "nn.BCEWithLogitsLoss requires a 2-D multi-label indicator target of shape (n_samples, n_labels). "
                "For binary or multiclass labels, keep the default nn.CrossEntropyLoss."
            )
        if fit_encoder:
            self.target_encoder_ = LabelEncoder()
            return self.target_encoder_.fit_transform(y)
        if self.target_encoder_ is None:
            raise ValueError("Targets must be 2-D multi-label indicators, as during the first fit.")
        return self.target_encoder_.transform(y)

    @property
    def classes_(self) -> npt.NDArray[Any]:
        """Expose original labels for single-label classification."""
        encoder = getattr(self, "target_encoder_", None)
        if encoder is not None:
            return encoder.classes_
        return super().classes_

    def _decode_class_labels(self, predictions: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """Map CrossEntropy class indices back to their original target labels."""
        encoder = self.target_encoder_
        if encoder is None:
            return predictions
        return encoder.inverse_transform(np.asarray(predictions, dtype=np.int64))

    def predict(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[Any]:
        """Enhanced predict method with DataFrame support and multi-label handling."""
        X = self._prepare_input_data(X)

        # For multi-label classification (BCEWithLogitsLoss), use sigmoid threshold
        if isinstance(self.criterion_, nn.BCEWithLogitsLoss):
            # Get probabilities (sigmoid outputs) and threshold at 0.5
            probas = self.predict_proba(X)
            return (probas > 0.5).astype(int)
        else:
            # Standard multiclass classification
            return self._decode_class_labels(super().predict(X))

    def predict_proba(self, X: Union[pd.DataFrame, npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Enhanced predict_proba method with DataFrame support and multi-label handling."""
        X = self._prepare_input_data(X)

        # For multi-label classification (BCEWithLogitsLoss), apply sigmoid to logits
        if isinstance(self.criterion_, nn.BCEWithLogitsLoss):
            # Use forward_iter to get raw logits
            y_probas = []
            for yp in self.forward_iter(X, training=False):
                # yp contains raw logits, apply sigmoid
                probas = torch.sigmoid(yp).cpu().numpy()
                y_probas.append(probas)
            return np.concatenate(y_probas, 0)
        else:
            # Standard multiclass classification - use skorch's default (applies softmax)
            return super().predict_proba(X)

    def predict_uncertainty(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        return_quantiles: bool = False,
        quantiles: List[float] = DEFAULT_QUANTILES,
        uncertainty_for_opt: bool = False,
        num_samples: int = 100,
        input_dropout: Optional[float] = None,
        tree_dropout: Optional[float] = None,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, npt.NDArray[np.float32]]]:
        """Predict uncertainty, optionally overriding custom NODE dropout rates.

        ``None`` preserves the rate fitted during training. A supplied rate in
        ``[0.0, 1.0)`` is used only for this MC-dropout call, then the fitted
        input/tree dropout rates are restored. The override does not alter
        MLP-head dropout or the deterministic :meth:`predict` contract.

        Args:
            input_dropout: Temporary feature-wise ODST-input dropout rate, or
                ``None`` to use the fitted rate.
            tree_dropout: Temporary whole-tree dropout rate, or ``None`` to use
                the fitted rate.

        Raises:
            ValueError: If either supplied rate is outside ``[0.0, 1.0)``.
        """
        with self._temporary_dropout_rates(input_dropout=input_dropout, tree_dropout=tree_dropout):
            return self._predict_uncertainty(
                X,
                return_quantiles=return_quantiles,
                quantiles=quantiles,
                uncertainty_for_opt=uncertainty_for_opt,
                num_samples=num_samples,
                **kwargs,
            )

    def _predict_uncertainty(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        return_quantiles: bool = False,
        quantiles: List[float] = DEFAULT_QUANTILES,
        uncertainty_for_opt: bool = False,
        num_samples: int = 100,
        **kwargs,
    ) -> Union[pd.DataFrame, Tuple[pd.DataFrame, npt.NDArray[np.float32]]]:
        """
        Predict with uncertainty estimation for classification (Mother framework compatible).

        This method matches the interface of other Mother classifiers (CatBoost),
        returning predictions along with uncertainty estimates in a standardised
        DataFrame.

        For multi-label classification, ``pred`` and ``mean_predictions`` (probability) are
        reported per label as ``target_{i}_pred`` / ``target_{i}_mean_predictions``. The
        uncertainty columns sum the per-label Bernoulli entropies and mutual
        information; these are marginal-label summaries, not joint-label entropy, so they
        stay single columns that describe all labels together.

        Args:
            X: Input features.
            return_quantiles: Not supported for classification. Quantiles are only
                available for flow (regression) heads; passing True raises ``ValueError``.
            quantiles: Accepted for interface compatibility but unused.
            uncertainty_for_opt: If True, return only ``knowledge_uncertainty``
                for optimisation (default False).
            num_samples: Number of MC Dropout forward passes (default 100).
            use_std: If True, use std; if False, use IQR for uncertainty (default True).
            **kwargs: Additional keyword arguments (ignored, for pipeline compatibility).

        Returns:
            pd.DataFrame:
                - If ``return_quantiles=False``: DataFrame with columns (binary and
                  multiclass, CatBoost layout: ``pred``, then ``proba_0 … proba_{C-1}`` — the mean
                  MC-dropout class probabilities, positional in ``classes_`` order — then the
                  terms below):
                    - ``'pred'``: Predicted class label.
                    - ``'mean_predictions'``: Unset (``None``) for classifiers, as in CatBoost;
                      the probabilities are in the ``proba_*`` columns. (Multi-label: the
                      per-label probability, as ``target_{i}_mean_predictions``.)
                    - ``'knowledge_uncertainty'``: Epistemic uncertainty — mutual
                      information ``total - data`` (matches CatBoost).
                    - ``'data_uncertainty'``: Aleatoric uncertainty — mean per-pass
                      entropy (expected entropy) across MC-dropout passes.
                    - ``'total_uncertainty'``: Entropy of the mean predictive
                      distribution.
                - If ``uncertainty_for_opt=True``: ``pd.DataFrame`` with 1 column
                    ``'knowledge_uncertainty'`` (for multi-label classification the
                    highest per-label epistemic uncertainty of each row).

        Raises:
            ValueError: If ``return_quantiles=True`` (quantiles require a flow head).
        """
        if return_quantiles:
            raise ValueError(
                "Quantiles are only available for flow heads. Use predict_proba() "
                "or predict_uncertainty(return_quantiles=False) for classification."
            )

        from scipy.stats import entropy

        if not self._has_active_dropout(include_mlp=True):
            self._warn_zero_dropout_mc("predict_uncertainty (classification)")

        # Monte-Carlo dropout probability samples: (num_samples, n_datapoints, n_classes)
        probabilities = self._mc_dropout_proba_samples(X, num_samples)

        # Predictive (mean) distribution across MC passes.
        mean_probs = probabilities.mean(axis=0)  # (n_datapoints, n_classes)

        # Uncertainty decomposition matching CatBoost (Malinin et al.):
        #   total     = entropy of the mean predictive distribution  H(mean_p)
        #   data      = mean per-pass entropy (expected entropy)      E_t[H(p_t)]
        #   knowledge = total - data (mutual information; 0 when dropout inactive)
        per_label_knowledge: Optional[npt.NDArray[Any]] = None
        if isinstance(self.criterion_, nn.BCEWithLogitsLoss):
            pred = (mean_probs > 0.5).astype(int)
            mean_predictions = mean_probs
            mean_bernoulli = np.stack([mean_probs, 1.0 - mean_probs], axis=-1)
            per_pass_bernoulli = np.stack([probabilities, 1.0 - probabilities], axis=-1)
            per_label_total = entropy(mean_bernoulli, axis=-1)  # (n_datapoints, n_labels)
            per_label_data = entropy(per_pass_bernoulli, axis=-1).mean(axis=0)
            per_label_knowledge = np.maximum(per_label_total - per_label_data, 0.0)
            total_uncertainty = per_label_total.sum(axis=-1)
            per_pass_entropy = entropy(per_pass_bernoulli, axis=-1).sum(axis=-1)
        else:
            pred = mean_probs.argmax(axis=1)
            pred = self._decode_class_labels(pred)
            total_uncertainty = entropy(mean_probs, axis=1)
            per_pass_entropy = entropy(probabilities, axis=2)
        data_uncertainty = per_pass_entropy.mean(axis=0)
        knowledge_uncertainty = np.maximum(total_uncertainty - data_uncertainty, 0.0)
        total_uncertainty = data_uncertainty + knowledge_uncertainty

        index = X.index if isinstance(X, pd.DataFrame) else None

        if isinstance(self.criterion_, nn.BCEWithLogitsLoss):
            # Multi-label: per-label pred / mean probability. The uncertainties sum the label entropies,
            # so they describe all labels together and stay single columns (mother_cv derives the
            # per-label probability columns from predict_proba itself).
            results = _build_uncertainty_frame(
                {
                    "pred": pred,
                    "mean_predictions": mean_predictions,
                    "knowledge_uncertainty": knowledge_uncertainty,
                    "data_uncertainty": data_uncertainty,
                    "total_uncertainty": total_uncertainty,
                },
                index,
                mean_probs.shape[1],
                ("knowledge_uncertainty", "data_uncertainty", "total_uncertainty"),
            )
        else:
            # Binary / multiclass, exactly the CatBoost layout: pred, proba_<class index> (positional, in
            # ``classes_`` order), then the uncertainty terms. mean_predictions is unset for classifiers, as in
            # CatBoost. The probabilities are the MC-dropout means, consistent with ``pred``.
            proba = pd.DataFrame(mean_probs, index=index, columns=[f"proba_{i}" for i in range(mean_probs.shape[1])])
            results = pd.concat(
                [
                    pd.DataFrame({"pred": _prepare_for_dataframe(pred)}, index=index),
                    proba,
                    pd.DataFrame(
                        {
                            "mean_predictions": None,
                            "knowledge_uncertainty": knowledge_uncertainty,
                            "data_uncertainty": data_uncertainty,
                            "total_uncertainty": total_uncertainty,
                        },
                        index=index,
                    ),
                ],
                axis=1,
            )

        if uncertainty_for_opt:
            # Multi-label: the most uncertain label (max per-label epistemic score), as CatBoost does for
            # multi-target; the reported knowledge_uncertainty column is the sum over labels.
            acquisition = knowledge_uncertainty if per_label_knowledge is None else per_label_knowledge.max(axis=1)
            return pd.DataFrame({"knowledge_uncertainty": acquisition}, index=index)

        return results

    def _mc_dropout_proba_samples(
        self, X: Union[pd.DataFrame, npt.NDArray[np.float32]], num_samples: int
    ) -> npt.NDArray[np.float32]:
        """Run ``num_samples`` MC-dropout forward passes and return class probabilities.

        Dropout layers are kept active during inference so that each pass yields a
        different probability vector. Uses sigmoid for multi-label (BCE) criteria and
        softmax otherwise.

        Returns:
            Array of shape ``(num_samples, n_datapoints, n_classes)``.
        """
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        model = self.module_
        model.eval()
        X_prep = self._prepare_data_for_node(X)

        # Keep the whole model in eval mode (so BatchNorm uses its running statistics
        # and stays deterministic) and switch ON *only* the dropout mechanisms, mirroring
        # the regression MC-dropout path. We deliberately avoid ``model.train()``, which
        # would also enable BatchNorm training and mutate running stats during inference.
        model.training = True  # gates tree_dropout in the top module
        for _m in model.modules():
            # input_dropout is gated on DenseODSTBlock.training; mlp_dropout uses nn.Dropout.
            if isinstance(_m, (DenseODSTBlock, nn.Dropout)):
                _m.training = True

        use_sigmoid = isinstance(self.criterion_, nn.BCEWithLogitsLoss)
        all_probs = []
        try:
            with torch.no_grad():
                for batch in self._get_inference_iterator(X_prep):
                    features = batch[0] if isinstance(batch, (tuple, list)) else batch
                    features = features.to(self.device)
                    batch_probs = []
                    for _ in range(num_samples):
                        logits = model(features)
                        probs = torch.sigmoid(logits) if use_sigmoid else torch.softmax(logits, dim=1)
                        batch_probs.append(probs.detach().cpu().numpy())
                    all_probs.append(np.stack(batch_probs, axis=0))
        finally:
            model.eval()

        return np.concatenate(all_probs, axis=1)

    def predict_quantiles(
        self,
        X: Union[pd.DataFrame, npt.NDArray[np.float32]],
        quantiles: Optional[List[float]] = None,
        num_samples: int = 200,
    ) -> npt.NDArray[np.float32]:
        """
        Not supported for classification.

        Quantiles are only available for flow (regression) heads, which model a
        predictive distribution. NODE classification estimates uncertainty via
        MC-dropout entropy and therefore does not expose predictive quantiles.

        Raises:
            ValueError: Always, because classification has no flow head.
        """
        raise ValueError(
            "predict_quantiles() is only available for flow heads (regression). "
            "Use predict_proba() for class probabilities or predict_uncertainty() "
            "for MC-dropout uncertainty instead."
        )

    def suggested_params_head(
        self,
        trial: Trial,
        suggested_params: Dict[str, Any],
        y: Union[pd.DataFrame, pd.Series, npt.NDArray[Any]],
        prefix: str,
    ) -> Dict[str, Any]:
        """Suggest head-type and associated hyperparameters for classification.

        When ``tune_head=True`` the head type itself is tuned among
        ``(subset, mlp, linear)``.  Flow heads are not supported for
        classification.  When ``tune_head=False`` the head type is fixed
        but head-specific params (e.g. MLP dims) are still tuned.
        """
        if self.tune_head:
            suggested_params[prefix + "head_type"] = trial.suggest_categorical(
                prefix + "head_type", ("subset", "mlp", "linear")
            )
            selected_head = suggested_params[prefix + "head_type"]
        else:
            selected_head = self.head_type

        if selected_head == "mlp":
            suggested_params = self._suggest_mlp_params(trial, suggested_params, prefix, y)

        return suggested_params

    def default_parameters(self, prefix: str = "") -> Dict[str, Any]:
        """Default hyperparameters for NODE classification.

        Extends the base architecture defaults with the default head type
        and, when head tuning is active, sensible MLP starting points
        for Optuna.  Flow heads are not supported for classification.
        """
        defaults = super().default_parameters(prefix)
        defaults[prefix + "head_type"] = "subset"

        if self.tune_head:
            # MLP defaults (Optuna starting point when MLP is sampled)
            defaults[prefix + "mlp_dropout"] = 0.1
            defaults[prefix + "mlp_activation"] = "ReLU"

        return defaults
