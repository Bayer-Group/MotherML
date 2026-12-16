"""Unit tests for Atom-JEPA fingerprint transformers (injectable embedder; no HF download)."""

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from mother.errors import ExtrasDependencyImportError
from mother.feature_generation import (
    AtomJEPAFingerprintFactory,
    AtomJEPAFingerprintTransformer,
    fp_atom_jepa,
)
from mother.feature_generation.fp_atom_jepa import expected_atom_jepa_output_dim


@pytest.mark.parametrize(
    ("layers", "degrees", "invariant", "layer_reduce", "expected"),
    [
        ("last", 0, False, "mean", 256),
        ("all", 0, False, "mean", 256),  # Walters / paper frozen: mean over 8 blocks
        ("all", 0, False, "flatten", 2048),
        ("last", "all", True, "mean", 768),
        ("all", "all", True, "flatten", 6144),
    ],
)
def test_expected_atom_jepa_output_dim(layers, degrees, invariant, layer_reduce, expected) -> None:
    assert expected_atom_jepa_output_dim(layers, degrees, invariant=invariant, layer_reduce=layer_reduce) == expected


def test_atom_jepa_defaults_are_walters_all_layers_mean() -> None:
    assert expected_atom_jepa_output_dim() == 256
    transformer = AtomJEPAFingerprintTransformer(
        embedder=lambda smiles: np.zeros((len(smiles), 256), dtype=np.float32),
    )
    assert transformer.layers == "all"
    assert transformer.layer_reduce == "mean"
    assert transformer.name_or_path == "bio"
    factory = AtomJEPAFingerprintFactory(
        embedder=lambda smiles: np.zeros((len(smiles), 256), dtype=np.float32),
    )
    assert factory.layers == "all"
    assert factory.layer_reduce == "mean"
    assert factory.name_or_path == "bio"


def test_atom_jepa_mean_reduce_all_layers_keeps_channel_dim() -> None:
    # Simulate Atom-JEPA layers="all" output [S, 8, 256] and Walters-style mean pooling.
    fake = np.arange(2 * 8 * 256, dtype=np.float32).reshape(2, 8, 256)

    class _Model:
        def embed(self, smiles, layers="last", degrees=0, invariant=False):  # noqa: ANN001
            assert layers == "all"
            return fake[: len(smiles)]

    embedder = fp_atom_jepa._AtomJEPAEmbedder(
        _Model(),
        256,
        layers="all",
        degrees=0,
        invariant=False,
        layer_reduce="mean",
    )
    out = embedder(["CCO", "CC"])
    assert out.shape == (2, 256)
    np.testing.assert_allclose(out, fake.mean(axis=1))


def test_atom_jepa_transform_flattens_single_column_object_array() -> None:
    molecule = Chem.MolFromSmiles("CCO")
    transformer = AtomJEPAFingerprintTransformer(
        output_dim=2,
        embedder=lambda smiles: np.ones((len(smiles), 2), dtype=np.float32),
    ).fit([molecule])

    result = transformer.transform(np.array([[molecule]], dtype=object))

    assert result.shape == (1, 2)
    assert np.all(result == 1.0)


@pytest.mark.parametrize(
    "input_factory",
    [list, np.asarray, lambda values: np.asarray(values).reshape(-1, 1), pd.Series, pd.DataFrame, iter],
    ids=["list", "array", "column_array", "series", "dataframe", "generator"],
)
def test_atom_jepa_transform_preserves_molecule_rows(input_factory) -> None:
    molecules = [Chem.MolFromSmiles(smiles) for smiles in ["CCO", "CC", "C"]]
    transformer = AtomJEPAFingerprintTransformer(
        output_dim=2,
        embedder=lambda smiles_batch: np.asarray([[len(smiles), 1] for smiles in smiles_batch], dtype=np.float32),
    )

    result = transformer.fit_transform(input_factory(molecules))

    np.testing.assert_array_equal(result, [[3, 1], [2, 1], [1, 1]])
    assert result.dtype == np.float32
    assert transformer.get_feature_names_out() == ["AtomJEPAFP_0", "AtomJEPAFP_1"]


def test_atom_jepa_batching_preserves_invalid_rows() -> None:
    batches: list[list[str]] = []

    def embedder(smiles_batch):
        batches.append(list(smiles_batch))
        return np.full((len(smiles_batch), 2), len(batches), dtype=np.float32)

    molecules = [Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("CC"), Chem.MolFromSmiles("C")]
    transformer = AtomJEPAFingerprintTransformer(output_dim=2, batch_size=1, embedder=embedder)

    result = transformer.fit_transform(molecules)

    assert batches == [["CCO"], ["CC"], ["C"]]
    np.testing.assert_array_equal(result[[0, 2, 3]], [[1, 1], [2, 2], [3, 3]])
    assert np.isnan(result[1]).all()
    assert transformer.transform([]).shape == (0, 2)
    assert np.isnan(transformer.transform([None, "invalid"])).all()


def test_atom_jepa_molecule_that_cannot_be_embedded_leaves_a_nan_row(caplog) -> None:
    """Atom-JEPA raises for molecules it has no conformer or force-field parameters for. Only that row is lost."""
    calls: list[list[str]] = []

    def embedder(smiles_batch):
        calls.append(list(smiles_batch))
        if "CC" in smiles_batch:
            raise RuntimeError("'CC': embedded 0 of 1 conformers")
        return np.arange(len(smiles_batch) * 2, dtype=np.float32).reshape(len(smiles_batch), 2) + 1

    molecules = [Chem.MolFromSmiles(smiles) for smiles in ["CCO", "CC", "C", "CCC"]]
    transformer = AtomJEPAFingerprintTransformer(output_dim=2, batch_size=4, embedder=embedder)

    with caplog.at_level("WARNING"):
        result = transformer.fit_transform(molecules)

    assert result.shape == (4, 2)
    assert np.isnan(result[1]).all()
    assert np.isfinite(result[[0, 2, 3]]).all()
    assert calls[0] == ["CCO", "CC", "C", "CCC"]  # the whole batch first, then one molecule at a time
    assert calls[1:] == [["CCO"], ["CC"], ["C"], ["CCC"]]
    assert "'CC'" in caplog.text


def test_atom_jepa_raises_when_no_molecule_can_be_embedded() -> None:
    def embedder(smiles_batch):
        raise RuntimeError("model could not be run")

    transformer = AtomJEPAFingerprintTransformer(output_dim=2, batch_size=2, embedder=embedder)
    with pytest.raises(RuntimeError, match="model could not be run"):
        transformer.fit_transform([Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CC")])


def test_atom_jepa_wrong_embedding_shape_still_raises() -> None:
    transformer = AtomJEPAFingerprintTransformer(
        output_dim=2, batch_size=2, embedder=lambda smiles: np.zeros((len(smiles), 3), dtype=np.float32)
    )
    with pytest.raises(ValueError, match="Expected embedding size 2 but received 3"):
        transformer.fit_transform([Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CC")])


@pytest.mark.parametrize("return_separate_columns", [True, False])
def test_atom_jepa_factory_vector_column_layout(return_separate_columns) -> None:
    molecules = pd.Series(
        [Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("c1ccccc1")],
        index=pd.Index([10, 11, 12], name="molecule_id"),
    )
    factory = AtomJEPAFingerprintFactory(
        output_dim=3,
        batch_size=2,
        embedder=lambda smiles: np.arange(len(smiles) * 3, dtype=np.float32).reshape(len(smiles), 3),
        return_separate_columns=return_separate_columns,
    )
    result = factory.get_fingerprint_generator().fit_transform(molecules)

    if return_separate_columns:
        assert result.shape == (3, 3)
        assert np.isnan(result[1]).all()
    else:
        pd.testing.assert_index_equal(result.index, molecules.index)
        stacked = np.stack(result["AtomJEPAFP"])
        assert stacked.shape == (3, 3)
        assert np.isnan(stacked[1]).all()


def test_atom_jepa_rejects_bad_batch_size() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        AtomJEPAFingerprintFactory(batch_size=0, embedder=lambda s: np.zeros((len(s), 256))).get_fingerprint_generator()


def test_atom_jepa_check_extra_message(monkeypatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):  # noqa: ANN001
        if name == "atom_jepa" or name.startswith("atom_jepa."):
            raise ImportError("No module named 'atom_jepa'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ExtrasDependencyImportError, match=r"mother-ml\[atom_jepa\]"):
        fp_atom_jepa._check_atom_jepa()


@pytest.mark.slow
def test_atom_jepa_real_package_embed_smoke() -> None:
    pytest.importorskip("atom_jepa")
    molecules = [Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1"]]
    transformer = AtomJEPAFingerprintFactory(device="cpu", batch_size=2, verbose=False).get_fingerprint_generator()
    embeddings = transformer.fit_transform(molecules)
    assert embeddings.shape == (2, 256)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
    assert not np.allclose(embeddings[0], embeddings[1])
