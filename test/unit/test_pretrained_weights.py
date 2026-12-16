"""Molecular embedders with the real pretrained weights, on tiny inputs and on CPU.

``test_atom_jepa.py`` and ``test_chemeleon_integration.py`` replace the pretrained encoders with fakes or
with a randomly initialised network. These tests load the published weights instead, so a broken download, a
moved or changed checkpoint, or an interface change in ``atom_jepa`` or ``chemprop`` fails here and not at the
first real use.

- CheMeleon: the checkpoint is downloaded from Zenodo into a temporary cache (a fresh machine), verified
  against its SHA256 and reused by the second call.
- Atom-JEPA: both published encoders (``bio`` and ``molecules``) are loaded from the Hugging Face Hub, or
  from the Hugging Face cache after the first run.

The tabular foundation models (TabPFN, TabICL, Kumo) are covered with their real weights in
``test_tabpfn.py``, ``test_tabicl.py`` and ``test_kumo.py``.
"""

import numpy as np
import pytest
from rdkit import Chem

pytestmark = pytest.mark.slow

_SMILES = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "C1CCNCC1", "OC(=O)CCl"]
# Different SMILES strings of the first two molecules above: the transformers canonicalise before embedding.
_NON_CANONICAL_SMILES = ["OCC", "Oc1ccccc1"]


def _mols(smiles):
    return [Chem.MolFromSmiles(smi) for smi in smiles]


def _assert_sane_embeddings(embeddings: np.ndarray, n_rows: int, n_features: int) -> None:
    assert embeddings.shape == (n_rows, n_features)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
    # Distinct molecules must get distinct embeddings, so a constant or collapsed output cannot pass.
    assert len(np.unique(embeddings.round(4), axis=0)) == n_rows
    assert embeddings.std() > 0


class TestCheMeleonRealWeights:
    @pytest.fixture(scope="class")
    @staticmethod
    def checkpoint(tmp_path_factory):
        pytest.importorskip("chemprop")
        from mother.feature_generation import fp_gnn_gen

        cache_path = tmp_path_factory.mktemp("chemeleon_cache") / "mother" / "chemeleon_mp.pt"
        assert not cache_path.exists()
        original = fp_gnn_gen._CHEMELEON_CACHE_PATH
        fp_gnn_gen._CHEMELEON_CACHE_PATH = cache_path
        try:
            # Downloads from Zenodo and verifies the SHA256 inside; a mismatch raises.
            path = fp_gnn_gen.get_default_chemeleon_checkpoint()
            assert path == cache_path
            yield path
        finally:
            fp_gnn_gen._CHEMELEON_CACHE_PATH = original

    def test_download_is_verified_and_complete(self, checkpoint):
        from mother.feature_generation import fp_gnn_gen

        assert checkpoint.stat().st_size > 10_000_000
        assert fp_gnn_gen._sha256(checkpoint) == fp_gnn_gen._CHEMELEON_SHA256
        assert not list(checkpoint.parent.glob("*.tmp")), "temporary download files must be cleaned up"

    def test_second_call_reuses_the_verified_cache(self, checkpoint, monkeypatch):
        from mother.feature_generation import fp_gnn_gen

        def _no_download(*args, **kwargs):
            raise AssertionError("a verified cached checkpoint must not be downloaded again")

        monkeypatch.setattr(fp_gnn_gen.urllib.request, "urlopen", _no_download)
        modified = checkpoint.stat().st_mtime_ns
        assert fp_gnn_gen.get_default_chemeleon_checkpoint() == checkpoint
        assert checkpoint.stat().st_mtime_ns == modified

    def test_checkpoint_has_the_expected_format(self, checkpoint):
        torch = pytest.importorskip("torch")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert {"hyper_parameters", "state_dict"} <= set(ckpt)

    def test_embeddings_with_the_published_weights(self, checkpoint):
        from mother.feature_generation import CheMeleonFingerprintFactory

        factory = CheMeleonFingerprintFactory(batch_size=2, checkpoint_path=str(checkpoint))
        transformer = factory.get_fingerprint_generator()
        embeddings = transformer.fit_transform(_mols(_SMILES))
        _assert_sane_embeddings(embeddings, len(_SMILES), 2048)

        # Deterministic.
        np.testing.assert_array_equal(embeddings, transformer.transform(_mols(_SMILES)))
        # The batch size must not change the values (full batches, a partial one, and one row at a time).
        single = CheMeleonFingerprintFactory(batch_size=1, checkpoint_path=str(checkpoint))
        np.testing.assert_allclose(
            single.get_fingerprint_generator().fit_transform(_mols(_SMILES)), embeddings, rtol=1e-4, atol=1e-5
        )
        # Another SMILES string of the same molecule gives the same embedding.
        np.testing.assert_allclose(
            transformer.transform(_mols(_NON_CANONICAL_SMILES)), embeddings[:2], rtol=1e-5, atol=1e-6
        )

    def test_invalid_molecule_gives_nan_row_between_real_embeddings(self, checkpoint):
        from mother.feature_generation import CheMeleonFingerprintFactory

        transformer = CheMeleonFingerprintFactory(checkpoint_path=str(checkpoint)).get_fingerprint_generator()
        mols = _mols(_SMILES[:2]) + [None] + _mols(_SMILES[2:3])
        embeddings = transformer.fit_transform(mols)
        assert embeddings.shape == (4, 2048)
        assert np.isnan(embeddings[2]).all()
        assert np.isfinite(np.delete(embeddings, 2, axis=0)).all()


class TestAtomJEPARealWeights:
    @pytest.fixture(scope="class")
    @staticmethod
    def embeddings():
        """``{name: (transformer, embeddings of _SMILES)}`` for both published encoders."""
        pytest.importorskip("atom_jepa")
        from mother.feature_generation import AtomJEPAFingerprintFactory

        result = {}
        for name in ("bio", "molecules"):
            factory = AtomJEPAFingerprintFactory(name_or_path=name, device="cpu", batch_size=2, verbose=False)
            transformer = factory.get_fingerprint_generator()
            result[name] = (transformer, transformer.fit_transform(_mols(_SMILES)))
        return result

    @pytest.mark.parametrize("name", ["bio", "molecules"])
    def test_published_encoder_loads_and_embeds(self, embeddings, name):
        _transformer, values = embeddings[name]
        _assert_sane_embeddings(values, len(_SMILES), 256)

    @pytest.mark.parametrize("name", ["bio", "molecules"])
    def test_embeddings_are_deterministic_and_batch_invariant(self, embeddings, name):
        transformer, values = embeddings[name]
        np.testing.assert_allclose(transformer.transform(_mols(_SMILES)), values, rtol=1e-5, atol=1e-6)
        transformer.set_params(batch_size=1)
        try:
            np.testing.assert_allclose(transformer.transform(_mols(_SMILES)), values, rtol=1e-4, atol=1e-5)
        finally:
            transformer.set_params(batch_size=2)

    def test_bio_and_molecules_encoders_are_different_models(self, embeddings):
        assert not np.allclose(embeddings["bio"][1], embeddings["molecules"][1], atol=1e-3)

    def test_flatten_reduction_keeps_all_eight_blocks(self, embeddings):
        from mother.feature_generation import AtomJEPAFingerprintFactory

        factory = AtomJEPAFingerprintFactory(device="cpu", layer_reduce="flatten", verbose=False)
        flat = factory.get_fingerprint_generator().fit_transform(_mols(_SMILES[:2]))
        assert flat.shape == (2, 2048)
        # The default mean over the eight blocks is the mean of the flattened blocks.
        mean = flat.reshape(2, 8, 256).mean(axis=1)
        np.testing.assert_allclose(mean, embeddings["bio"][1][:2], rtol=1e-4, atol=1e-5)

    def test_molecule_without_force_field_parameters_leaves_a_nan_row(self, embeddings):
        """A boronic ester: the encoder raises 'MMFF94 has no parameters for some atoms' for it."""
        transformer = embeddings["bio"][0]
        mols = _mols(["CCO", "CCCC1(C)COB(c2ccc(C)cc2)OC1", "c1ccccc1O"])
        result = transformer.transform(mols)
        assert result.shape == (3, 256)
        assert np.isnan(result[1]).all()
        assert np.isfinite(result[[0, 2]]).all()
        np.testing.assert_allclose(result[[0, 2]], embeddings["bio"][1][:2], rtol=1e-4, atol=1e-5)
