"""Atom-JEPA molecular embeddings as Mother fingerprint transformers.

Uses the ``atom-jepa`` PyPI package (``AtomJEPA.from_pretrained`` / ``embed``).
Install with ``uv sync --extra atom_jepa`` or ``pip install 'mother-ml[atom_jepa]'``.

Default checkpoint is Atom-JEPA-Bio (``name_or_path="bio"``): the Uni-Mol molecules
encoder continued with PCBA bioassay supervision (~1.5M molecules, 1,089 assays).
Use ``name_or_path="molecules"`` for the original structure-only encoder, or
``"crystals"`` for inorganic crystals.

Default representation (Pat Walters / paper frozen baseline + tabular FM):

- ``layers="all"``, ``layer_reduce="mean"``, ``degrees=0`` → 256-d embedding averaged over
  all 8 encoder blocks.

Other options:

- ``layers="last"`` → last-block only (still 256-d with ``degrees=0``).
- Higher dim without changing the backbone: ``layer_reduce="flatten"`` (all layers → 2048)
  and/or ``degrees="all", invariant=True`` (→ 768 for last layer, more if combined with layers).
"""

from __future__ import annotations

import logging
from numbers import Integral
from typing import Any, Callable, Iterable, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from mother.errors import ExtrasDependencyImportError

module_logger = logging.getLogger(__name__)

# Channel width of the published molecular Atom-JEPA encoder (EquiformerV3 width).
_CHANNEL_DIM = 256
_N_BLOCKS = 8
_N_DEGREE_COMPONENTS = 9  # l=0 (1) + l=1 (3) + l=2 (5)
_N_INVARIANT_DEGREES = 3  # l=0 and per-channel norms of l=1, l=2

LayerReduce = Literal["mean", "flatten"]


def _check_atom_jepa() -> None:
    """Validate atom-jepa availability and raise a Mother-style extras error if missing."""
    try:
        import atom_jepa  # noqa: F401
    except ImportError as import_error:
        raise ExtrasDependencyImportError("atom_jepa", import_error) from import_error


def _n_layers(layers: Union[str, int, Sequence[int]]) -> int:
    if layers == "last":
        return 1
    if layers == "all":
        return _N_BLOCKS
    if isinstance(layers, Integral) and not isinstance(layers, bool):
        return 1
    if isinstance(layers, Sequence) and not isinstance(layers, (str, bytes)):
        return len(list(layers))
    raise ValueError(f"Unsupported layers={layers!r}; use 'last', 'all', an int, or a sequence of ints.")


def _n_degree_slots(degrees: Union[str, int, Sequence[int]], *, invariant: bool) -> int:
    if degrees == 0 or degrees == "last":
        return 1
    if degrees == "all":
        return _N_INVARIANT_DEGREES if invariant else _N_DEGREE_COMPONENTS
    if isinstance(degrees, Integral) and not isinstance(degrees, bool):
        # A single l contributes 2l+1 equivariant components, or 1 if invariant norms/scalars.
        if invariant:
            return 1
        return 2 * int(degrees) + 1
    if isinstance(degrees, Sequence) and not isinstance(degrees, (str, bytes)):
        if invariant:
            return len(list(degrees))
        return sum(2 * int(level) + 1 for level in degrees)
    raise ValueError(f"Unsupported degrees={degrees!r}; use 0, 'all', an int, or a sequence of ints.")


def expected_atom_jepa_output_dim(
    layers: Union[str, int, Sequence[int]] = "all",
    degrees: Union[str, int, Sequence[int]] = 0,
    *,
    invariant: bool = False,
    layer_reduce: LayerReduce = "mean",
    channel_dim: int = _CHANNEL_DIM,
) -> int:
    """Return the flat feature size produced by the chosen Atom-JEPA embed settings."""
    n_layers = _n_layers(layers)
    n_degrees = _n_degree_slots(degrees, invariant=invariant)
    if layer_reduce == "mean":
        return n_degrees * channel_dim
    if layer_reduce == "flatten":
        return n_layers * n_degrees * channel_dim
    raise ValueError(f"layer_reduce must be 'mean' or 'flatten', got {layer_reduce!r}.")


def _reduce_embedding(
    emb: Any,
    *,
    n_layers: int,
    layer_reduce: LayerReduce,
    output_dim: int,
) -> np.ndarray:
    """Turn an Atom-JEPA tensor into float32 ``(n_samples, output_dim)``.

    Layout is ``[S, layers?, degrees?, channels]``. With ``layer_reduce="mean"`` and more
    than one layer (Walters / paper frozen baseline), average over the layer axis first,
    then flatten any remaining non-batch axes.
    """
    arr = np.asarray(emb.detach().cpu().numpy() if hasattr(emb, "detach") else emb, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim >= 3 and n_layers > 1:
        if arr.shape[1] != n_layers:
            raise ValueError(f"Expected layer axis of size {n_layers}, got shape {arr.shape}.")
        if layer_reduce == "mean":
            arr = arr.mean(axis=1)
    flat = arr.reshape(arr.shape[0], -1)
    if flat.shape[1] != output_dim:
        raise ValueError(f"Expected embedding size {output_dim} but embedder returned {flat.shape[1]} features.")
    return flat


class _AtomJEPAEmbedder:
    """Pickleable callable wrapper around a loaded Atom-JEPA encoder."""

    def __init__(
        self,
        model: Any,
        output_dim: int,
        *,
        layers: Union[str, int, Sequence[int]] = "all",
        degrees: Union[str, int, Sequence[int]] = 0,
        invariant: bool = False,
        layer_reduce: LayerReduce = "mean",
    ) -> None:
        self.model = model
        self.output_dim = output_dim
        self.layers = layers
        self.degrees = degrees
        self.invariant = invariant
        self.layer_reduce = layer_reduce
        self.n_layers = _n_layers(layers)

    def __call__(self, smiles_batch: Sequence[str]) -> np.ndarray:
        """Embed a batch of SMILES; returns float32 ``(n, output_dim)``."""
        emb = self.model.embed(
            list(smiles_batch),
            layers=self.layers,
            degrees=self.degrees,
            invariant=self.invariant,
        )
        return _reduce_embedding(
            emb,
            n_layers=self.n_layers,
            layer_reduce=self.layer_reduce,
            output_dim=self.output_dim,
        )


def _default_atom_jepa_embedder(
    name_or_path: str = "bio",
    output_dim: Optional[int] = None,
    device: Optional[str] = None,
    *,
    layers: Union[str, int, Sequence[int]] = "all",
    degrees: Union[str, int, Sequence[int]] = 0,
    invariant: bool = False,
    layer_reduce: LayerReduce = "mean",
    precision: str = "auto",
    cuequivariance: Union[str, bool] = False,
    use_compile: bool = False,
    verbose: bool = False,
) -> Callable[[Sequence[str]], np.ndarray]:
    """Load a pretrained Atom-JEPA encoder from Hugging Face / a local path."""
    _check_atom_jepa()
    from atom_jepa import AtomJEPA

    resolved_dim = (
        output_dim
        if output_dim is not None
        else expected_atom_jepa_output_dim(layers, degrees, invariant=invariant, layer_reduce=layer_reduce)
    )
    model = AtomJEPA.from_pretrained(
        name_or_path,
        device=device,
        precision=precision,
        cuequivariance=cuequivariance,
        compile=use_compile,
        verbose=verbose,
    )
    return _AtomJEPAEmbedder(
        model,
        resolved_dim,
        layers=layers,
        degrees=degrees,
        invariant=invariant,
        layer_reduce=layer_reduce,
    )


class AtomJEPAFingerprintTransformer(BaseEstimator, TransformerMixin):
    """Sklearn transformer creating Atom-JEPA embeddings from RDKit Mol objects.

    ``return_separate_columns=True`` (default) returns a numeric matrix with feature
    names prefixed by ``embedding_column_name``. Set it to ``False`` for one
    vector-valued DataFrame column named ``embedding_column_name``.

    Defaults to Atom-JEPA-Bio (``name_or_path="bio"``) with the frozen all-layers
    mean-pooled representation used in Pat Walters' Atom-JEPA + tabular-FM comparison
    (``layers="all"``, ``layer_reduce="mean"``, 256-d). Pass ``name_or_path="molecules"``
    for the structure-only encoder. Use ``layer_reduce="flatten"`` to concatenate
    layer/degree axes into a longer vector.
    """

    def __init__(
        self,
        output_dim: Optional[int] = None,
        batch_size: int = 32,
        name_or_path: str = "bio",
        device: Optional[str] = None,
        layers: Union[str, int, Sequence[int]] = "all",
        degrees: Union[str, int, Sequence[int]] = 0,
        invariant: bool = False,
        layer_reduce: LayerReduce = "mean",
        precision: str = "auto",
        cuequivariance: Union[str, bool] = False,
        use_compile: bool = False,
        verbose: bool = False,
        embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        embedding_column_name: str = "AtomJEPAFP",
        return_separate_columns: bool = True,
    ) -> None:
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.name_or_path = name_or_path
        self.device = device
        self.layers = layers
        self.degrees = degrees
        self.invariant = invariant
        self.layer_reduce = layer_reduce
        self.precision = precision
        self.cuequivariance = cuequivariance
        self.use_compile = use_compile
        self.verbose = verbose
        self.embedder = embedder
        self.embedding_column_name = embedding_column_name
        self.return_separate_columns = return_separate_columns

    def _resolved_output_dim(self) -> int:
        if self.output_dim is not None:
            return int(self.output_dim)
        return expected_atom_jepa_output_dim(
            self.layers,
            self.degrees,
            invariant=self.invariant,
            layer_reduce=self.layer_reduce,
        )

    def _validate_params(self) -> None:
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, Integral) or self.batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size!r}.")
        if self.output_dim is not None and (
            isinstance(self.output_dim, bool) or not isinstance(self.output_dim, Integral) or self.output_dim < 1
        ):
            raise ValueError(f"output_dim must be a positive integer or None, got {self.output_dim!r}.")
        if self.layer_reduce not in {"mean", "flatten"}:
            raise ValueError(f"layer_reduce must be 'mean' or 'flatten', got {self.layer_reduce!r}.")
        # Touch helpers so invalid layers/degrees fail early.
        expected_atom_jepa_output_dim(
            self.layers,
            self.degrees,
            invariant=self.invariant,
            layer_reduce=self.layer_reduce,
        )

    def fit(self, X: Iterable, y: object | None = None) -> "AtomJEPAFingerprintTransformer":
        """Load the Atom-JEPA embedder (or use the injected one) and mark fitted."""
        self._validate_params()
        self.output_dim_ = self._resolved_output_dim()
        if self.embedder is None:
            self.embedder_ = _default_atom_jepa_embedder(
                name_or_path=self.name_or_path,
                output_dim=self.output_dim_,
                device=self.device,
                layers=self.layers,
                degrees=self.degrees,
                invariant=self.invariant,
                layer_reduce=self.layer_reduce,
                precision=self.precision,
                cuequivariance=self.cuequivariance,
                use_compile=self.use_compile,
                verbose=self.verbose,
            )
        else:
            self.embedder_ = self.embedder
        self.is_fitted_ = True
        return self

    def transform(self, X: Iterable) -> np.ndarray | pd.DataFrame:
        """Convert RDKit Mol objects to Atom-JEPA embeddings; invalid or unembeddable molecules stay NaN."""
        check_is_fitted(self, "is_fitted_")
        self._validate_params()
        output_dim = self.output_dim_

        values = np.asarray(X if hasattr(X, "__array__") else list(X), dtype=object)
        if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] != 1):
            raise ValueError("Expected a 1D sequence of molecules or a single-column table.")
        values = values.reshape(-1)
        out = np.full((len(values), output_dim), np.nan, dtype=np.float32)
        if len(values) == 0:
            return self._format_output(out, X)

        valid_mask = np.array([isinstance(compound, Chem.Mol) for compound in values], dtype=bool)
        n_invalid = int((~valid_mask).sum())
        if n_invalid:
            module_logger.info("Skipping %s invalid molecule entries during Atom-JEPA featurization", n_invalid)

        valid_mols = values[valid_mask].tolist()
        valid_smiles = [Chem.MolToSmiles(mol) for mol in valid_mols]
        if not valid_smiles:
            return self._format_output(out, X)

        valid_indices = np.flatnonzero(valid_mask)
        n_failed = 0
        last_error: Optional[Exception] = None
        for start in range(0, len(valid_smiles), self.batch_size):
            batch = valid_smiles[start : start + self.batch_size]
            batch_indices = valid_indices[start : start + len(batch)]
            try:
                batch_embeddings = self._checked_embeddings(batch, output_dim)
            except Exception as batch_error:  # noqa: BLE001 - conformer generation raises several error types
                # Atom-JEPA builds a conformer per molecule and raises when it cannot, for example "embedded 0 of 1
                # conformers" or "MMFF94 has no parameters for some atoms". Embed the batch molecule by molecule,
                # so one such molecule leaves a NaN row instead of losing the whole batch.
                module_logger.info("Atom-JEPA failed on a batch (%s); retrying one molecule at a time.", batch_error)
                for smiles_value, row in zip(batch, batch_indices):
                    try:
                        out[row, :] = self._checked_embeddings([smiles_value], output_dim)[0]
                    except Exception as error:  # noqa: BLE001
                        n_failed += 1
                        last_error = error
                        module_logger.warning(
                            "Atom-JEPA could not embed %r (%s); the row stays NaN.", smiles_value, error
                        )
                continue
            out[batch_indices, :] = batch_embeddings
        if last_error is not None and n_failed == len(valid_smiles):
            # Every molecule failed: this is a broken setup, not a few hard molecules.
            raise last_error
        return self._format_output(out, X)

    def _checked_embeddings(self, smiles_batch: Sequence[str], output_dim: int) -> np.ndarray:
        """Embed one batch and check the shape of what the embedder returned."""
        embeddings = np.asarray(self.embedder_(smiles_batch), dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("Atom-JEPA embedder must return a 2D array.")
        if embeddings.shape[1] != output_dim:
            raise ValueError(f"Expected embedding size {output_dim} but received {embeddings.shape[1]}.")
        if embeddings.shape[0] != len(smiles_batch):
            raise ValueError(f"Expected {len(smiles_batch)} embedding rows but received {embeddings.shape[0]}.")
        return embeddings

    def _format_output(self, embeddings: np.ndarray, X: Iterable) -> np.ndarray | pd.DataFrame:
        if self.return_separate_columns:
            return embeddings
        index = X.index if isinstance(X, (pd.DataFrame, pd.Series)) else None
        return pd.DataFrame({self.embedding_column_name: list(embeddings)}, index=index)

    def get_output_dimension(self) -> int:
        if hasattr(self, "output_dim_"):
            return int(self.output_dim_)
        return self._resolved_output_dim()

    def get_feature_names_out(self, input_features: Optional[Iterable[str]] = None) -> List[str]:
        dim = self.get_output_dimension()
        if self.return_separate_columns:
            return [f"{self.embedding_column_name}_{index}" for index in range(dim)]
        return [self.embedding_column_name]


class AtomJEPAFingerprintFactory:
    """Factory creating sklearn transformers for Atom-JEPA structure embeddings."""

    def __init__(
        self,
        output_dim: Optional[int] = None,
        batch_size: int = 32,
        name_or_path: str = "bio",
        device: Optional[str] = None,
        layers: Union[str, int, Sequence[int]] = "all",
        degrees: Union[str, int, Sequence[int]] = 0,
        invariant: bool = False,
        layer_reduce: LayerReduce = "mean",
        precision: str = "auto",
        cuequivariance: Union[str, bool] = False,
        use_compile: bool = False,
        verbose: bool = False,
        embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        embedding_column_name: str = "AtomJEPAFP",
        return_separate_columns: bool = True,
    ) -> None:
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.name_or_path = name_or_path
        self.device = device
        self.layers = layers
        self.degrees = degrees
        self.invariant = invariant
        self.layer_reduce = layer_reduce
        self.precision = precision
        self.cuequivariance = cuequivariance
        self.use_compile = use_compile
        self.verbose = verbose
        self.embedder = embedder
        self.embedding_column_name = embedding_column_name
        self.return_separate_columns = return_separate_columns

    def get_fingerprint_generator(self) -> AtomJEPAFingerprintTransformer:
        if self.embedder is None:
            _check_atom_jepa()
        transformer = AtomJEPAFingerprintTransformer(
            output_dim=self.output_dim,
            batch_size=self.batch_size,
            name_or_path=self.name_or_path,
            device=self.device,
            layers=self.layers,
            degrees=self.degrees,
            invariant=self.invariant,
            layer_reduce=self.layer_reduce,
            precision=self.precision,
            cuequivariance=self.cuequivariance,
            use_compile=self.use_compile,
            verbose=self.verbose,
            embedder=self.embedder,
            embedding_column_name=self.embedding_column_name,
            return_separate_columns=self.return_separate_columns,
        )
        transformer._validate_params()
        return transformer
