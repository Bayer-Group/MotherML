"""Atom-JEPA molecular embeddings as Mother fingerprint transformers.

Atom-JEPA is a pretrained, 3D-aware molecular encoder. It reads the 3D structure of a
molecule (the package builds one conformer per molecule) and returns a dense,
real-valued embedding. This module wraps the encoder as a scikit-learn transformer so
the embedding can be used like any other Mother fingerprint, for example as the input
of a ``CatboostRegressorMother`` or of a tabular foundation model, or next to Morgan
fingerprints in a ``FeatureUnion``.

The module provides:

- :class:`AtomJEPAFingerprintTransformer`: the scikit-learn transformer. It maps RDKit
  ``Mol`` objects to a ``float32`` embedding matrix (or to one vector-valued column).
- :class:`AtomJEPAFingerprintFactory`: a factory with the same parameters that returns a
  configured transformer, matching the other ``*FingerprintFactory`` classes.
- :func:`expected_atom_jepa_output_dim`: computes the number of features for a given
  combination of ``layers``, ``degrees``, ``invariant`` and ``layer_reduce`` without
  loading the model.

The encoder comes from the ``atom-jepa`` PyPI package (``AtomJEPA.from_pretrained`` and
``AtomJEPA.embed``), which is an optional dependency. Install it with
``uv sync --extra atom_jepa`` or ``pip install 'mother-ml[atom_jepa]'``. Without it,
constructing the factory or fitting the transformer raises an
:class:`~mother.errors.ExtrasDependencyImportError`. Weights are downloaded from
Hugging Face on first use and cached, or loaded from a local checkpoint path.

Checkpoints (``name_or_path``):

- ``"bio"`` (default): Atom-JEPA-Bio, the Uni-Mol molecules encoder continued with PCBA
  bioassay supervision (~1.5M molecules, 1,089 assays).
- ``"molecules"``: the original structure-only encoder.
- ``"crystals"``: the encoder for inorganic crystals.
- A path to a local checkpoint.

Default representation (Pat Walters / paper frozen baseline + tabular FM):

- ``layers="all"``, ``layer_reduce="mean"``, ``degrees=0`` → 256-d embedding averaged over
  all 8 encoder blocks.

Other options:

- ``layers="last"`` → last-block only (still 256-d with ``degrees=0``).
- Higher dim without changing the backbone: ``layer_reduce="flatten"`` (all layers → 2048)
  and/or ``degrees="all", invariant=True`` (→ 768 for last layer, more if combined with layers).

Molecules that are not RDKit ``Mol`` objects, or for which no conformer can be built,
produce a row of ``NaN`` instead of an error, so the row count always matches the input.
Handle these rows downstream, for example by imputing or by dropping them.

Example:
    >>> from rdkit import Chem
    >>> from mother.feature_generation import AtomJEPAFingerprintFactory
    >>> generator = AtomJEPAFingerprintFactory().get_fingerprint_generator()  # doctest: +SKIP
    >>> mols = [Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1O"]]
    >>> features = generator.fit_transform(mols)  # doctest: +SKIP
    >>> features.shape  # doctest: +SKIP
    (2, 256)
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
    """Check that the optional ``atom-jepa`` package can be imported.

    Raises:
        ExtrasDependencyImportError: If ``atom_jepa`` is not installed. The error names
            the ``atom_jepa`` extra and the install command.
    """
    try:
        import atom_jepa  # noqa: F401
    except ImportError as import_error:
        raise ExtrasDependencyImportError("atom_jepa", import_error) from import_error


def _n_layers(layers: Union[str, int, Sequence[int]]) -> int:
    """Count the encoder blocks selected by a ``layers`` setting.

    Args:
        layers: ``"last"`` (one block), ``"all"`` (all 8 blocks), a single block number,
            or a sequence of block numbers.

    Returns:
        The number of selected blocks.

    Raises:
        ValueError: If ``layers`` has none of the supported forms.
    """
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
    """Count the entries per channel that a ``degrees`` setting adds to the embedding.

    The encoder is equivariant. Degree ``l`` has ``2l + 1`` components per channel. With
    ``invariant=True`` the components of every ``l > 0`` are replaced by one norm per
    channel, so each degree contributes one entry.

    Args:
        degrees: ``0`` or ``"last"`` (the scalar part only), ``"all"`` (degrees 0 to 2),
            a single degree, or a sequence of degrees.
        invariant: Whether the ``l > 0`` components are replaced by their per-channel norm.

    Returns:
        The number of entries per channel, which multiplies the channel width.

    Raises:
        ValueError: If ``degrees`` has none of the supported forms.
    """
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
    """Return the number of features produced by a set of Atom-JEPA embed settings.

    This is pure arithmetic. It does not load the model, so it can be used to size
    downstream components or to check a configuration up front.

    With ``layer_reduce="mean"`` the layer axis is averaged away and the size is
    ``n_degree_slots * channel_dim``. With ``"flatten"`` the layers are kept and the size is
    ``n_layers * n_degree_slots * channel_dim``.

    Args:
        layers: Encoder blocks to use: ``"last"``, ``"all"`` (8 blocks), a block number
            or a sequence of block numbers.
        degrees: Equivariant degrees to include: ``0`` (scalar part only), ``"all"``,
            a single degree or a sequence of degrees.
        invariant: Replace the ``l > 0`` components by their per-channel norm. This gives
            one entry per degree instead of ``2l + 1``.
        layer_reduce: ``"mean"`` averages over the selected layers, ``"flatten"``
            concatenates them.
        channel_dim: Channel width of the encoder. The default, 256, is the width of the
            published molecular encoder.

    Returns:
        The length of one flat feature vector.

    Raises:
        ValueError: If ``layers``, ``degrees`` or ``layer_reduce`` is not supported.

    Example:
        >>> expected_atom_jepa_output_dim()
        256
        >>> expected_atom_jepa_output_dim(layer_reduce="flatten")
        2048
        >>> expected_atom_jepa_output_dim("last", "all", invariant=True)
        768
    """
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

    Args:
        emb: Output of ``AtomJEPA.embed``: a torch tensor (detached and moved to the CPU
            here) or anything ``numpy`` can convert. A one-dimensional input is treated as
            a single sample.
        n_layers: Number of layers that were requested. The layer axis is only expected,
            and only reduced, when this is greater than one.
        layer_reduce: ``"mean"`` averages the layer axis, ``"flatten"`` keeps it.
        output_dim: The number of features the result must have.

    Returns:
        A ``float32`` array of shape ``(n_samples, output_dim)``.

    Raises:
        ValueError: If the layer axis does not have size ``n_layers``, or the flattened
            width differs from ``output_dim``.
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
    """Pickleable callable wrapper around a loaded Atom-JEPA encoder.

    Calling the object with SMILES strings runs ``model.embed`` with the stored settings
    and reduces the result to a flat ``float32`` matrix. It is the default ``embedder_`` of
    :class:`AtomJEPAFingerprintTransformer`. Any callable with the same signature can be
    injected instead, which is how the unit tests avoid downloading weights.

    Attributes:
        model: The loaded ``atom_jepa.AtomJEPA`` model.
        output_dim: Expected number of features per molecule.
        layers: Encoder blocks passed to ``embed``.
        degrees: Equivariant degrees passed to ``embed``.
        invariant: Whether ``embed`` returns per-channel norms for ``l > 0``.
        layer_reduce: How the layer axis is reduced, ``"mean"`` or ``"flatten"``.
        n_layers: Number of selected layers, derived from ``layers``.
    """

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
        """Store the model and the embedding settings.

        Args:
            model: A loaded ``atom_jepa.AtomJEPA`` model (anything with a compatible
                ``embed`` method).
            output_dim: Number of features each embedding must have. Used to validate the
                output of ``model.embed``.
            layers: Encoder blocks to embed with: ``"last"``, ``"all"``, a block number or a
                sequence of block numbers.
            degrees: Equivariant degrees to include: ``0``, ``"all"``, a degree or a
                sequence of degrees.
            invariant: Replace the ``l > 0`` components by their per-channel norm.
            layer_reduce: ``"mean"`` or ``"flatten"``, see :func:`expected_atom_jepa_output_dim`.

        Raises:
            ValueError: If ``layers`` is not a supported value.
        """
        self.model = model
        self.output_dim = output_dim
        self.layers = layers
        self.degrees = degrees
        self.invariant = invariant
        self.layer_reduce = layer_reduce
        self.n_layers = _n_layers(layers)

    def __call__(self, smiles_batch: Sequence[str]) -> np.ndarray:
        """Embed a batch of SMILES strings.

        Args:
            smiles_batch: SMILES of the molecules to embed. The encoder builds a conformer
                for each one.

        Returns:
            A ``float32`` array of shape ``(len(smiles_batch), output_dim)``.

        Raises:
            ValueError: If the model output does not have the expected shape.
            Exception: Errors of the encoder, for example when no conformer can be built,
                are passed on unchanged.
        """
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
    """Load a pretrained Atom-JEPA encoder and wrap it as an embedding callable.

    Args:
        name_or_path: ``"bio"``, ``"molecules"``, ``"crystals"`` (downloaded from Hugging
            Face and cached) or the path of a local checkpoint.
        output_dim: Expected number of features. Computed with
            :func:`expected_atom_jepa_output_dim` when ``None``.
        device: Torch device. ``None`` lets ``atom_jepa`` choose, which is CUDA when
            available and the CPU otherwise.
        layers: Encoder blocks to embed with: ``"last"``, ``"all"``, a block number or a
            sequence of block numbers.
        degrees: Equivariant degrees to include: ``0``, ``"all"``, a degree or a sequence
            of degrees.
        invariant: Replace the ``l > 0`` components by their per-channel norm.
        layer_reduce: ``"mean"`` averages over the layers, ``"flatten"`` concatenates them.
        precision: Numerical precision, passed to ``AtomJEPA.from_pretrained``. ``"auto"``
            uses bf16 on a suitable CUDA GPU and fp32 otherwise.
        cuequivariance: Whether to use the cuEquivariance kernels. Passed to
            ``AtomJEPA.from_pretrained``, where ``"auto"`` uses them if installed. The
            default here is ``False``.
        use_compile: Compile the transformer blocks (CUDA only). Passed as ``compile``.
        verbose: Let ``atom_jepa`` print loading information.

    Returns:
        A callable that maps a sequence of SMILES strings to a ``float32`` array of shape
        ``(n, output_dim)``.

    Raises:
        ExtrasDependencyImportError: If the ``atom_jepa`` extra is not installed.
        ValueError: If ``layers``, ``degrees`` or ``layer_reduce`` is not supported.
    """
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

    Atom-JEPA is a pretrained, 3D-aware molecular encoder. The transformer feeds the
    canonical SMILES of each molecule to the encoder, which builds a conformer and returns
    a dense embedding. The encoder is frozen: ``fit`` only loads it, nothing is learned
    from ``X`` or ``y``. Together with CheMeleon, Atom-JEPA is the pretrained alternative
    to the RDKit descriptors and fingerprints.

    ``return_separate_columns=True`` (default) returns a numeric matrix with feature
    names prefixed by ``embedding_column_name``. Set it to ``False`` for one
    vector-valued DataFrame column named ``embedding_column_name``.

    Defaults to Atom-JEPA-Bio (``name_or_path="bio"``) with the frozen all-layers
    mean-pooled representation used in Pat Walters' Atom-JEPA + tabular-FM comparison
    (``layers="all"``, ``layer_reduce="mean"``, 256-d). Pass ``name_or_path="molecules"``
    for the structure-only encoder. Use ``layer_reduce="flatten"`` to concatenate
    layer/degree axes into a longer vector.

    Entries of ``X`` that are not RDKit ``Mol`` objects, and molecules for which the
    encoder cannot build a conformer, give a row of ``NaN``. If every molecule fails, the
    last error is raised, because that points to a broken setup.

    Args:
        output_dim: Number of features per molecule. ``None`` (default) computes it from
            ``layers``, ``degrees``, ``invariant`` and ``layer_reduce`` with
            :func:`expected_atom_jepa_output_dim`. Set it only if a custom ``embedder``
            returns a different width.
        batch_size: Number of molecules embedded per call of the encoder. Must be a
            positive integer.
        name_or_path: Checkpoint to load: ``"bio"`` (default), ``"molecules"``,
            ``"crystals"`` or the path of a local checkpoint. Ignored if ``embedder`` is
            given.
        device: Torch device, for example ``"cuda"`` or ``"cpu"``. ``None`` lets
            ``atom_jepa`` choose (CUDA if available).
        layers: Encoder blocks to use: ``"last"`` (final block), ``"all"`` (all 8 blocks),
            a block number from 1 to 8, or a sequence of block numbers.
        degrees: Equivariant degrees to include: ``0`` (default, the scalar part only),
            ``"all"``, a degree or a sequence of degrees.
        invariant: Replace the ``l > 0`` components by their per-channel norm, which makes
            the features invariant to rotations.
        layer_reduce: ``"mean"`` (default) averages over the selected layers.
            ``"flatten"`` concatenates them, which gives a longer vector.
        precision: Numerical precision of the encoder. ``"auto"`` (default) uses bf16 on a
            suitable CUDA GPU and fp32 otherwise.
        cuequivariance: Use the cuEquivariance kernels (``True``, ``False`` or ``"auto"``).
            Default ``False``.
        use_compile: Compile the transformer blocks. CUDA only.
        verbose: Let ``atom_jepa`` print loading information.
        embedder: A callable that maps a sequence of SMILES strings to a 2D array of shape
            ``(n, output_dim)``. If given, no model is loaded. Use it to inject a
            precomputed or fake encoder, for example in tests.
        embedding_column_name: Prefix of the feature names, and the column name when
            ``return_separate_columns=False``.
        return_separate_columns: ``True`` (default) returns a ``float32`` ``numpy`` array
            with one column per feature. ``False`` returns a ``DataFrame`` with one column
            of vectors.

    Attributes:
        output_dim_: Number of features per molecule. Set by ``fit``.
        embedder_: The callable used to embed SMILES. Set by ``fit``.
        is_fitted_: ``True`` after ``fit``.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import AtomJEPAFingerprintTransformer
        >>> mols = [Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1O"]]
        >>> transformer = AtomJEPAFingerprintTransformer(layers="last")  # doctest: +SKIP
        >>> features = transformer.fit_transform(mols)  # doctest: +SKIP
        >>> features.shape  # doctest: +SKIP
        (2, 256)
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
        """Store the parameters. Nothing is validated or loaded until ``fit``.

        See the class docstring for the meaning of each parameter.
        """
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
        """Return ``output_dim`` if set, otherwise the width implied by the embed settings."""
        if self.output_dim is not None:
            return int(self.output_dim)
        return expected_atom_jepa_output_dim(
            self.layers,
            self.degrees,
            invariant=self.invariant,
            layer_reduce=self.layer_reduce,
        )

    def _validate_params(self) -> None:
        """Check the parameters and fail early on invalid values.

        Raises:
            ValueError: If ``batch_size`` or ``output_dim`` is not a positive integer, or if
                ``layer_reduce``, ``layers`` or ``degrees`` is not supported.
        """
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
        """Load the Atom-JEPA encoder (or use the injected ``embedder``) and mark the transformer fitted.

        The encoder is pretrained and frozen, so no information is taken from the data.

        Args:
            X: Ignored. Present for scikit-learn compatibility.
            y: Ignored. Present for scikit-learn compatibility.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If a parameter is invalid.
            ExtrasDependencyImportError: If no ``embedder`` was given and the
                ``atom_jepa`` extra is not installed.
        """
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
        """Convert RDKit Mol objects to Atom-JEPA embeddings.

        Molecules are embedded in batches of ``batch_size``. If a batch fails, for example
        because no conformer can be built for one molecule, it is repeated molecule by
        molecule so that only the failing molecules are lost. Entries that are not RDKit
        ``Mol`` objects and molecules that fail stay ``NaN``.

        Args:
            X: A one-dimensional sequence (list, array or ``Series``) of RDKit ``Mol``
                objects, or a single-column table of them.

        Returns:
            A ``float32`` array of shape ``(n_molecules, output_dim_)`` if
            ``return_separate_columns`` is ``True``. Otherwise a ``DataFrame`` with one
            column named ``embedding_column_name`` that holds one vector per row. The
            ``DataFrame`` keeps the index of ``X`` if ``X`` is a ``DataFrame`` or ``Series``.

        Raises:
            NotFittedError: If ``fit`` was not called.
            ValueError: If ``X`` is not one-dimensional or a single column, or if the
                embedder returns an array of the wrong shape.
            Exception: The last encoder error, if every molecule failed.
        """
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
        """Embed one batch and check the shape of what the embedder returned.

        Args:
            smiles_batch: SMILES strings to embed.
            output_dim: Expected number of features per molecule.

        Returns:
            A ``float32`` array of shape ``(len(smiles_batch), output_dim)``.

        Raises:
            ValueError: If the embedder does not return a 2D array with one row per SMILES
                and ``output_dim`` columns.
        """
        embeddings = np.asarray(self.embedder_(smiles_batch), dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("Atom-JEPA embedder must return a 2D array.")
        if embeddings.shape[1] != output_dim:
            raise ValueError(f"Expected embedding size {output_dim} but received {embeddings.shape[1]}.")
        if embeddings.shape[0] != len(smiles_batch):
            raise ValueError(f"Expected {len(smiles_batch)} embedding rows but received {embeddings.shape[0]}.")
        return embeddings

    def _format_output(self, embeddings: np.ndarray, X: Iterable) -> np.ndarray | pd.DataFrame:
        """Return the embeddings in the layout selected by ``return_separate_columns``.

        Args:
            embeddings: Array of shape ``(n_molecules, output_dim_)``.
            X: The input given to ``transform``. Its index is reused if it is a
                ``DataFrame`` or ``Series`` and a ``DataFrame`` is returned.

        Returns:
            ``embeddings`` unchanged, or a one-column ``DataFrame`` of vectors.
        """
        if self.return_separate_columns:
            return embeddings
        index = X.index if isinstance(X, (pd.DataFrame, pd.Series)) else None
        return pd.DataFrame({self.embedding_column_name: list(embeddings)}, index=index)

    def get_output_dimension(self) -> int:
        """Return the number of features per molecule.

        Works before ``fit``: the value is then computed from the embed settings, without
        loading the model.

        Returns:
            The embedding width.
        """
        if hasattr(self, "output_dim_"):
            return int(self.output_dim_)
        return self._resolved_output_dim()

    def get_feature_names_out(self, input_features: Optional[Iterable[str]] = None) -> List[str]:
        """Return the names of the output features.

        Args:
            input_features: Ignored. Present for scikit-learn compatibility.

        Returns:
            ``["<embedding_column_name>_0", ..., "<embedding_column_name>_<n-1>"]`` if
            ``return_separate_columns`` is ``True``, otherwise ``[embedding_column_name]``.
        """
        dim = self.get_output_dimension()
        if self.return_separate_columns:
            return [f"{self.embedding_column_name}_{index}" for index in range(dim)]
        return [self.embedding_column_name]


class AtomJEPAFingerprintFactory:
    """Factory creating sklearn transformers for Atom-JEPA structure embeddings.

    The factory follows the pattern of the other ``*FingerprintFactory`` classes: it holds
    the configuration, and ``get_fingerprint_generator`` returns the configured
    :class:`AtomJEPAFingerprintTransformer`. All parameters are passed on unchanged, see
    :class:`AtomJEPAFingerprintTransformer` for their meaning and defaults.

    Args:
        output_dim: Number of features per molecule. ``None`` (default) derives it from the
            embed settings.
        batch_size: Number of molecules embedded per call of the encoder.
        name_or_path: ``"bio"`` (default), ``"molecules"``, ``"crystals"`` or the path of a
            local checkpoint.
        device: Torch device. ``None`` lets ``atom_jepa`` choose.
        layers: Encoder blocks to use: ``"last"``, ``"all"``, a block number or a sequence
            of block numbers.
        degrees: Equivariant degrees to include: ``0``, ``"all"``, a degree or a sequence
            of degrees.
        invariant: Replace the ``l > 0`` components by their per-channel norm.
        layer_reduce: ``"mean"`` or ``"flatten"``.
        precision: Numerical precision of the encoder, ``"auto"`` by default.
        cuequivariance: Use the cuEquivariance kernels. Default ``False``.
        use_compile: Compile the transformer blocks. CUDA only.
        verbose: Let ``atom_jepa`` print loading information.
        embedder: A callable that replaces the pretrained encoder. If given, the ``atom_jepa``
            package is not needed.
        embedding_column_name: Prefix of the feature names, or the column name if
            ``return_separate_columns=False``.
        return_separate_columns: One column per feature (``True``, default) or one column
            of vectors (``False``).

    Example:
        >>> from mother.feature_generation import AtomJEPAFingerprintFactory
        >>> factory = AtomJEPAFingerprintFactory(layer_reduce="flatten")  # doctest: +SKIP
        >>> generator = factory.get_fingerprint_generator()  # doctest: +SKIP
        >>> generator.get_output_dimension()  # doctest: +SKIP
        2048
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
        """Store the configuration. See the class docstring for the parameters."""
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
        """Create the Atom-JEPA transformer for the stored configuration.

        The returned transformer is not fitted. The model is loaded when ``fit`` (or
        ``fit_transform``) is called.

        Returns:
            A new :class:`AtomJEPAFingerprintTransformer` with the factory's parameters.

        Raises:
            ExtrasDependencyImportError: If no ``embedder`` was given and the ``atom_jepa``
                extra is not installed.
            ValueError: If a parameter is invalid.
        """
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
