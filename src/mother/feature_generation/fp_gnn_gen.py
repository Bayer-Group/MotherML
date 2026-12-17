"""CheMeleon molecular embeddings as Mother fingerprint transformers.

CheMeleon is a pretrained Chemprop message-passing neural network (a graph neural network over
the atoms and bonds of a molecule). It maps a molecule to a dense, real-valued vector, the
CheMeleon fingerprint, with 2048 entries by default. This module wraps the pretrained network as a
scikit-learn transformer, so the embedding can be used like any other Mother fingerprint, for
example as the input of a model or next to Morgan fingerprints in a ``FeatureUnion``.

The module provides:

- :class:`CheMeleonFingerprintTransformer`: the scikit-learn transformer. It maps RDKit ``Mol``
  objects to a ``float32`` matrix (or to one vector-valued column).
- :class:`CheMeleonFingerprintFactory`: a factory with the same parameters that returns a configured
  transformer, matching the other ``*FingerprintFactory`` classes.
- :func:`get_default_chemeleon_checkpoint`: returns the path of the pretrained weights and
  downloads them on first use.

The network is run by the ``chemprop`` package, an optional dependency. Install it with
``uv sync --extra chemprop`` or ``pip install 'mother-ml[chemprop]'``. Without it, fitting the
transformer or building a transformer with the factory raises an
:class:`~mother.errors.ExtrasDependencyImportError`, unless a custom ``embedder`` is passed.
Using an ``embedder`` replaces the pretrained network, so neither ``chemprop`` nor a download is
needed.

The weights (``chemeleon_mp.pt``) are downloaded from Zenodo the first time they are needed
(in ``fit``), checked against a SHA-256 hash and cached in ``~/.cache/mother/chemeleon_mp.pt``.
Pass ``checkpoint_path`` to use a local copy of the file instead. The network runs on the CPU by
default. Pass ``device="cuda"`` (any device string accepted by ``torch``) to run it on a GPU.

Entries that are not RDKit ``Mol`` objects (for example the ``None`` returned by
``Chem.MolFromSmiles`` for an invalid SMILES) give a row of ``NaN``, so the row count always
matches the input. Handle these rows downstream, for example by imputing or by dropping them.

Example:
    >>> from rdkit import Chem
    >>> from mother.feature_generation import CheMeleonFingerprintFactory
    >>> factory = CheMeleonFingerprintFactory(device="cpu")
    >>> generator = factory.get_fingerprint_generator()  # doctest: +SKIP
    >>> mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("c1ccccc1O")]
    >>> features = generator.fit_transform(mols)  # doctest: +SKIP
    >>> features.shape  # doctest: +SKIP
    (2, 2048)
"""

import hashlib
import logging
import shutil
import tempfile
import urllib.request
from numbers import Integral
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from mother.errors import ExtrasDependencyImportError

module_logger = logging.getLogger(__name__)

_CHEMELEON_ZENODO_URL = "https://zenodo.org/records/15460715/files/chemeleon_mp.pt"
# Resolved lazily so importing this module never depends on HOME; tests may override it.
_CHEMELEON_CACHE_PATH: Optional[Path] = None
_CHEMELEON_SHA256 = "c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651"


def _sha256(path: Path) -> str:
    """Compute the SHA256 hex digest of a file, reading it in 1 MiB chunks.

    Args:
        path: The file to hash.

    Returns:
        The hex digest as a lowercase string.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_default_chemeleon_checkpoint() -> Path:
    """Return the path of the CheMeleon weights ``chemeleon_mp.pt``, downloading them on first use.

    The file is cached in ``~/.cache/mother/chemeleon_mp.pt``. A cached file is used only if its
    SHA-256 hash matches the expected one. Otherwise a warning is logged and the file is downloaded
    again from Zenodo (https://zenodo.org/records/15460715). The download goes to a temporary file
    that is checked and then moved into place, so an interrupted download leaves no partial file
    behind. This function needs network access only if there is no valid cached file.

    Returns:
        The path of the verified checkpoint file.

    Raises:
        RuntimeError: If the downloaded file does not match the expected SHA-256 hash.
        OSError: If the download fails (``urllib.error.URLError`` is an ``OSError``) or the cache
            directory cannot be written.

    Example:
        >>> from mother.feature_generation.fp_gnn_gen import get_default_chemeleon_checkpoint
        >>> get_default_chemeleon_checkpoint().name  # doctest: +SKIP
        'chemeleon_mp.pt'
    """
    cache_path = _CHEMELEON_CACHE_PATH or Path.home() / ".cache" / "mother" / "chemeleon_mp.pt"
    if cache_path.exists() and _sha256(cache_path) == _CHEMELEON_SHA256:
        return cache_path

    if cache_path.exists():
        module_logger.warning("Cached CheMeleon checkpoint failed SHA256 verification; replacing it.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        module_logger.info("Downloading CheMeleon checkpoint from Zenodo to %s", cache_path)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".tmp",
            prefix="chemeleon_mp.",
            dir=cache_path.parent,
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with urllib.request.urlopen(_CHEMELEON_ZENODO_URL, timeout=60) as response:
                shutil.copyfileobj(response, tmp_file)

        if _sha256(tmp_path) != _CHEMELEON_SHA256:
            raise RuntimeError("Downloaded CheMeleon checkpoint failed SHA256 verification.")
        tmp_path.replace(cache_path)  # atomic on POSIX; avoids partial files
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return cache_path


def _check_chemprop() -> None:
    """Validate chemprop availability and raise a Mother-style extras error if missing.

    Raises:
        ExtrasDependencyImportError: If ``chemprop`` cannot be imported. The error names the
            ``chemprop`` extra and the install command.
    """
    try:
        import chemprop  # noqa: F401
    except ImportError as import_error:
        raise ExtrasDependencyImportError("chemprop", import_error) from import_error


class _CheMeleonEmbedder:
    """Pickleable callable wrapper around a loaded Chemprop encoder.

    Calling the object with SMILES strings runs them through the message-passing network and
    returns the fingerprints. It is the default ``embedder_`` of
    :class:`CheMeleonFingerprintTransformer`.

    Attributes:
        model: The loaded ``chemprop.models.MPNN`` in evaluation mode.
        output_dim: The expected embedding width.
        device: The torch device the model runs on.
    """

    def __init__(self, model: Any, output_dim: int, device: str) -> None:
        """Store the model and inference settings without capturing local state.

        Args:
            model: The loaded Chemprop model, which has a ``fingerprint`` method.
            output_dim: The embedding width that a call has to return.
            device: The torch device string the model was moved to.
        """
        self.model = model
        self.output_dim = output_dim
        self.device = device

    def __call__(self, smiles_batch: Sequence[str]) -> np.ndarray:
        """Run a batch of SMILES through the loaded CheMeleon MPNN.

        Args:
            smiles_batch: SMILES strings, one per molecule.

        Returns:
            A ``float32`` array of shape ``(len(smiles_batch), output_dim)``.

        Raises:
            ValueError: If the network does not return a 2D array with ``output_dim`` columns.
        """
        import torch
        from chemprop.data import MoleculeDatapoint, MoleculeDataset, collate_batch

        dataset = MoleculeDataset([MoleculeDatapoint.from_smi(smi) for smi in smiles_batch])
        batch = collate_batch([dataset[i] for i in range(len(dataset))])
        bmg, V_d, X_d, *_ = batch

        # BatchMolGraph.to mutates in-place and returns None.
        bmg.to(self.device)
        if V_d is not None:
            V_d = V_d.to(self.device)
        if X_d is not None:
            X_d = X_d.to(self.device)

        with torch.no_grad():
            fps = self.model.fingerprint(bmg, V_d, X_d)
        arr = np.asarray(fps.detach().cpu().numpy(), dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("CheMeleon embedder must return a 2D array.")
        if arr.shape[1] != self.output_dim:
            raise ValueError(
                f"Expected embedding size {self.output_dim} but embedder returned {arr.shape[1]} features."
            )
        return arr


def _default_chemeleon_embedder(
    checkpoint_path: Optional[str] = None,
    output_dim: int = 2048,
    device: str = "cpu",
) -> Callable[[Sequence[str]], np.ndarray]:
    """Build a default CheMeleon embedder callable from current chemprop.

    The checkpoint holds the weights of the bond message-passing layers. They are loaded into a
    Chemprop ``MPNN`` with mean aggregation, which is switched to evaluation mode and kept in
    ``float32``.

    Args:
        checkpoint_path: Path of a CheMeleon checkpoint. ``None`` uses
            :func:`get_default_chemeleon_checkpoint`, which downloads the file if needed.
        output_dim: The embedding width that the checkpoint must have.
        device: The torch device to move the model to.

    Returns:
        A callable that maps a sequence of SMILES strings to a ``float32`` embedding matrix.

    Raises:
        ExtrasDependencyImportError: If ``chemprop`` is not installed.
        RuntimeError: If the checkpoint is not a dictionary with ``hyper_parameters`` and
            ``state_dict``.
        ValueError: If ``output_dim`` differs from the embedding size of the checkpoint.
    """
    _check_chemprop()
    import torch
    from chemprop import models as cp_models  # type: ignore
    from chemprop import nn as cnn  # type: ignore

    if checkpoint_path is None:
        checkpoint_path = str(get_default_chemeleon_checkpoint())

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "hyper_parameters" not in ckpt or "state_dict" not in ckpt:
        raise RuntimeError(
            "Unsupported CheMeleon checkpoint format for current chemprop loader. "
            "Expected a dict with 'hyper_parameters' and 'state_dict'."
        )

    mp = cnn.BondMessagePassing(**ckpt["hyper_parameters"])
    if mp.output_dim != output_dim:
        raise ValueError(
            f"output_dim={output_dim} does not match the CheMeleon checkpoint embedding size {mp.output_dim}."
        )
    mp.load_state_dict(ckpt["state_dict"])
    agg = cnn.MeanAggregation()
    ffn = cnn.RegressionFFN(input_dim=mp.output_dim)
    # Chemprop's collate_batch builds float32 features, so pin the weights to float32 even if the
    # application changed torch's global default dtype.
    model = cp_models.MPNN(mp, agg, ffn, batch_norm=False).to(device=device, dtype=torch.float32).eval()

    return _CheMeleonEmbedder(model, output_dim, device)


class CheMeleonFingerprintTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer creating CheMeleon embeddings from RDKit Mol objects.

    The transformer runs the pretrained CheMeleon message-passing network on every valid molecule
    and returns its fingerprint. The network is pretrained and frozen, so ``fit`` learns nothing
    from the data. It only loads the network (or takes the injected ``embedder``). Molecules are
    converted to canonical SMILES (``Chem.MolToSmiles``) and processed in batches of
    ``batch_size``. The network and its weights need the optional ``chemprop`` extra. The weights
    are downloaded from Zenodo on the first ``fit`` and cached, see
    :func:`get_default_chemeleon_checkpoint`, unless ``checkpoint_path`` or ``embedder`` is given.

    The output is a ``float32`` array of shape ``(n_molecules, output_dim)``. Entries of ``X`` that
    are not RDKit ``Mol`` objects give a row of ``NaN``. ``return_separate_columns=True`` (default)
    returns that matrix, with feature names ``<embedding_column_name>_0`` to
    ``<embedding_column_name>_<output_dim-1>``. ``False`` returns a ``DataFrame`` with one
    vector-valued column named ``embedding_column_name`` and preserves the index of a pandas
    input.

    The parameters are checked in ``fit`` and again in ``transform`` (so values changed with
    ``set_params`` are checked as well), and ``get_params``, ``set_params`` and
    ``sklearn.base.clone`` work.

    Args:
        output_dim: Number of embedding dimensions. Default 2048, the size of the CheMeleon
            checkpoint. With the default network a different value raises ``ValueError`` in
            ``fit``. With a custom ``embedder`` it has to match the width the embedder returns.
            Must be a positive integer.
        batch_size: Number of molecules per call of the embedder. Default 256. Must be a positive
            integer.
        checkpoint_path: Path of a local CheMeleon checkpoint file (``chemeleon_mp.pt``). ``None``
            (default) uses the cached, hash-checked Zenodo download.
        device: Torch device string for the network, for example ``"cpu"`` (default) or
            ``"cuda"``. Not validated by this class. An invalid device fails in ``fit`` when
            ``torch`` moves the model.
        embedder: A callable that maps a sequence of SMILES strings to an array of shape
            ``(len(smiles), output_dim)`` and replaces the pretrained network. Useful for tests or
            a custom encoder. If given, ``chemprop`` and the checkpoint are not needed and
            ``checkpoint_path`` and ``device`` are ignored.
        embedding_column_name: Prefix of the feature names, or the column name if
            ``return_separate_columns=False``. Default ``"CheMeleonGNNFP"``.
        return_separate_columns: One numeric column per feature (``True``, default) or one column
            of vectors (``False``).

    Attributes:
        embedder_ (Callable): The embedder in use, set in ``fit``.
        is_fitted_ (bool): ``True`` after ``fit``.

    Example:
        >>> import numpy as np
        >>> from rdkit import Chem
        >>> from mother.feature_generation import CheMeleonFingerprintTransformer
        >>> mols = [Chem.MolFromSmiles("CCO"), None]
        >>> transformer = CheMeleonFingerprintTransformer(device="cpu")  # doctest: +SKIP
        >>> transformer.fit_transform(mols).shape  # doctest: +SKIP
        (2, 2048)

        A custom embedder replaces the pretrained network, which keeps the example offline:

        >>> def embedder(smiles):
        ...     return np.ones((len(smiles), 4))
        >>> transformer = CheMeleonFingerprintTransformer(output_dim=4, embedder=embedder)
        >>> transformer.fit_transform(mols).tolist()  # the entry ``None`` gives a NaN row
        [[1.0, 1.0, 1.0, 1.0], [nan, nan, nan, nan]]
        >>> transformer.get_feature_names_out()
        ['CheMeleonGNNFP_0', 'CheMeleonGNNFP_1', 'CheMeleonGNNFP_2', 'CheMeleonGNNFP_3']
    """

    def __init__(
        self,
        output_dim: int = 2048,
        batch_size: int = 256,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
        embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        embedding_column_name: str = "CheMeleonGNNFP",
        return_separate_columns: bool = True,
    ) -> None:
        """Store the CheMeleon embedding configuration; it is validated in `fit` and `transform`.

        See the class docstring for the parameters. Nothing is loaded or downloaded here.
        """
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.embedder = embedder
        self.embedding_column_name = embedding_column_name
        self.return_separate_columns = return_separate_columns

    def _validate_params(self) -> None:
        """Check the current parameters, so values changed through `set_params` get the same checks.

        Raises:
            ValueError: If ``output_dim`` or ``batch_size`` is not a positive integer (``bool``
                values are rejected).
        """
        for name in ("output_dim", "batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")

    def fit(self, X: Iterable, y: object | None = None) -> "CheMeleonFingerprintTransformer":
        """Load the CheMeleon embedder (or use the injected one) and mark the transformer as fitted.

        The network is pretrained and frozen, so no information is taken from the data. Without an
        injected ``embedder`` this loads the checkpoint, and downloads it first if ``checkpoint_path``
        is ``None`` and no valid cached copy exists.

        Args:
            X: Ignored. Present for scikit-learn compatibility.
            y: Ignored. Present for scikit-learn compatibility.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If ``output_dim`` or ``batch_size`` is not a positive integer, or if
                ``output_dim`` differs from the embedding size of the checkpoint.
            ExtrasDependencyImportError: If no ``embedder`` was given and the ``chemprop`` extra
                is not installed.
            RuntimeError: If the checkpoint has an unsupported format, or a downloaded checkpoint
                fails the SHA-256 check.
            OSError: If the checkpoint has to be downloaded and the download fails.
        """
        self._validate_params()
        if self.embedder is None:
            self.embedder_ = _default_chemeleon_embedder(
                checkpoint_path=self.checkpoint_path,
                output_dim=self.output_dim,
                device=self.device,
            )
        else:
            self.embedder_ = self.embedder
        self.is_fitted_ = True
        return self

    def transform(self, X: Iterable) -> np.ndarray | pd.DataFrame:
        """Convert RDKit Mol objects to CheMeleon fingerprints, NaN-filling any invalid molecules.

        Entries that are not ``rdkit.Chem.Mol`` objects are skipped (an info message with their
        number is logged) and their rows stay ``NaN``. The valid molecules are converted to
        canonical SMILES and embedded in batches of ``batch_size``. An empty input gives an empty
        result of shape ``(0, output_dim)``.

        Args:
            X: A one-dimensional sequence (list, array or ``Series``) of RDKit ``Mol`` objects, or a
                single-column table of them.

        Returns:
            A ``float32`` array of shape ``(n_molecules, output_dim)`` if
            ``return_separate_columns`` is ``True``. Otherwise a ``DataFrame`` with one column named
            ``embedding_column_name`` that holds one vector per row. The ``DataFrame`` keeps the
            index of ``X`` if ``X`` is a ``DataFrame`` or ``Series``.

        Raises:
            NotFittedError: If ``fit`` was not called.
            ValueError: If a parameter is invalid, if ``X`` is not one-dimensional or a single
                column, or if the embedder returns an array that is not 2D, has other than
                ``output_dim`` columns or has other than one row per molecule of the batch.
        """
        check_is_fitted(self, "is_fitted_")
        self._validate_params()  # set_params may have changed batch_size or output_dim after fit

        values = np.asarray(X if hasattr(X, "__array__") else list(X), dtype=object)
        if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] != 1):
            raise ValueError("Expected a 1D sequence of molecules or a single-column table.")
        values = values.reshape(-1)
        out = np.full((len(values), self.output_dim), np.nan, dtype=np.float32)
        if len(values) == 0:
            return self._format_output(out, X)

        valid_mask = np.array([isinstance(compound, Chem.Mol) for compound in values], dtype=bool)

        n_invalid = int((~valid_mask).sum())
        if n_invalid:
            module_logger.info("Skipping %s invalid molecule entries during CheMeleon featurization", n_invalid)

        valid_mols = values[valid_mask].tolist()
        valid_smiles = [Chem.MolToSmiles(mol) for mol in valid_mols]
        if not valid_smiles:
            return self._format_output(out, X)

        valid_indices = np.flatnonzero(valid_mask)
        for start in range(0, len(valid_smiles), self.batch_size):
            batch = valid_smiles[start : start + self.batch_size]
            batch_embeddings = np.asarray(self.embedder_(batch), dtype=np.float32)
            if batch_embeddings.ndim != 2:
                raise ValueError("CheMeleon embedder must return a 2D array.")
            if batch_embeddings.shape[1] != self.output_dim:
                raise ValueError(f"Expected embedding size {self.output_dim} but received {batch_embeddings.shape[1]}.")
            if batch_embeddings.shape[0] != len(batch):
                raise ValueError(f"Expected {len(batch)} embedding rows but received {batch_embeddings.shape[0]}.")
            batch_indices = valid_indices[start : start + len(batch)]
            out[batch_indices, :] = batch_embeddings
        return self._format_output(out, X)

    def _format_output(self, embeddings: np.ndarray, X: Iterable) -> np.ndarray | pd.DataFrame:
        """Apply the requested column layout without changing embedding values or row order.

        Args:
            embeddings: Array of shape ``(n_molecules, output_dim)``.
            X: The input given to ``transform``. Its index is reused if it is a ``DataFrame`` or
                ``Series`` and a ``DataFrame`` is returned.

        Returns:
            ``embeddings`` unchanged, or a one-column ``DataFrame`` of vectors.
        """
        if self.return_separate_columns:
            return embeddings
        index = X.index if isinstance(X, (pd.DataFrame, pd.Series)) else None
        return pd.DataFrame({self.embedding_column_name: list(embeddings)}, index=index)

    def get_output_dimension(self) -> int:
        """Return the number of embedding dimensions produced by this transformer.

        Works before ``fit``. The value is the ``output_dim`` parameter.

        Returns:
            The embedding width, 2048 by default.
        """
        return self.output_dim

    def get_feature_names_out(self, input_features: Optional[Iterable[str]] = None) -> List[str]:
        """Return output column names for the selected embedding layout.

        Args:
            input_features: Ignored. Present for scikit-learn compatibility.

        Returns:
            ``["<embedding_column_name>_0", ..., "<embedding_column_name>_<output_dim-1>"]`` if
            ``return_separate_columns`` is ``True``, otherwise ``[embedding_column_name]``.
        """
        if self.return_separate_columns:
            return [f"{self.embedding_column_name}_{index}" for index in range(self.output_dim)]
        return [self.embedding_column_name]


class CheMeleonFingerprintFactory:
    """Factory creating sklearn transformers for CheMeleon GNN fingerprints.

    The factory follows the pattern of the other ``*FingerprintFactory`` classes: it holds the
    configuration, and ``get_fingerprint_generator`` returns the configured
    :class:`CheMeleonFingerprintTransformer`. All parameters are passed on unchanged, see
    :class:`CheMeleonFingerprintTransformer` for their meaning and defaults.
    ``embedding_column_name`` and ``return_separate_columns`` are forwarded to the transformer to
    choose expanded numeric features or one embedding column.

    Args:
        output_dim: Number of embedding dimensions. Default 2048.
        batch_size: Number of molecules per call of the embedder. Default 256.
        checkpoint_path: Path of a local CheMeleon checkpoint. ``None`` (default) uses the cached
            Zenodo download.
        device: Torch device string, ``"cpu"`` by default. ``"cuda"`` runs the network on a GPU.
        embedder: A callable that replaces the pretrained network. If given, the ``chemprop``
            package is not needed.
        embedding_column_name: Prefix of the feature names, or the column name if
            ``return_separate_columns=False``. Default ``"CheMeleonGNNFP"``.
        return_separate_columns: One numeric column per feature (``True``, default) or one column
            of vectors (``False``).

    Example:
        >>> from mother.feature_generation import CheMeleonFingerprintFactory
        >>> factory = CheMeleonFingerprintFactory(device="cpu")
        >>> generator = factory.get_fingerprint_generator()  # doctest: +SKIP
        >>> generator.get_output_dimension()  # doctest: +SKIP
        2048
        >>> CheMeleonFingerprintFactory(embedder=lambda smiles: None).get_fingerprint_generator().device
        'cpu'
    """

    def __init__(
        self,
        output_dim: int = 2048,
        batch_size: int = 256,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
        embedder: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
        embedding_column_name: str = "CheMeleonGNNFP",
        return_separate_columns: bool = True,
    ) -> None:
        """Store the configuration used to build fingerprint transformers (validated when one is built).

        See the class docstring for the parameters. Nothing is loaded or downloaded here.
        """
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.embedder = embedder
        self.embedding_column_name = embedding_column_name
        self.return_separate_columns = return_separate_columns

    def get_fingerprint_generator(self) -> CheMeleonFingerprintTransformer:
        """Build a `CheMeleonFingerprintTransformer` using this factory's stored configuration.

        The stored output_dim and batch_size are validated here, so values changed after construction are
        checked as well. The returned transformer is not fitted. The network is loaded, and the
        weights are downloaded if needed, when ``fit`` (or ``fit_transform``) is called.

        Returns:
            A new :class:`CheMeleonFingerprintTransformer` with the factory's parameters.

        Raises:
            ExtrasDependencyImportError: If no ``embedder`` was given and the ``chemprop`` extra
                is not installed.
            ValueError: If ``output_dim`` or ``batch_size`` is not a positive integer.
        """
        if self.embedder is None:
            # Keep dependency optional until the factory is actively used.
            _check_chemprop()
        transformer = CheMeleonFingerprintTransformer(
            output_dim=self.output_dim,
            batch_size=self.batch_size,
            checkpoint_path=self.checkpoint_path,
            device=self.device,
            embedder=self.embedder,
            embedding_column_name=self.embedding_column_name,
            return_separate_columns=self.return_separate_columns,
        )
        transformer._validate_params()
        return transformer
