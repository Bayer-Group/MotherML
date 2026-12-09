import numpy as np
import pandas as pd
import pytest
import sklearn.base as skl_base
from rdkit import Chem
from sklearn import exceptions
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import FeatureUnion

from mother.feature_generation import config as fg_config
from mother.feature_generation.core import (
    AtomPairFingerprints,
    ChemicalDescriptors,
    FingerprintsGeneric,
    MaccsFingerprints,
    MorganFingerprints,
    RDKitFingerprints,
    TopologicalTorsionFingerprints,
)


@pytest.fixture(
    params=[
        "ChemicalDescriptors",
        "MorganFingerprints",
        "MaccsFingerprints",
        "RDKitFingerprints",
        "TopologicalTorsionFingerprints",
    ]
)
def transformer(request):
    if request.param == "ChemicalDescriptors":
        return ChemicalDescriptors, fg_config.ChemicalDescriptorsParams
    elif request.param == "MorganFingerprints":
        return MorganFingerprints, fg_config.MorganFingerprintsParams
    elif request.param == "MaccsFingerprints":
        return MaccsFingerprints, fg_config.MaccsFingerprintsParams
    elif request.param == "RDKitFingerprints":
        return RDKitFingerprints, fg_config.RDKitFingerprintsParams
    elif request.param == "TopologicalTorsionFingerprints":
        return TopologicalTorsionFingerprints, fg_config.TopologicalTorsionFingerprintsParams


class TestTransformers:
    def test_transformers(self, transformer, mols):
        transformer, config = transformer

        # initialize with default parameters
        conf: fg_config.FingerprintParams = config()
        fg = transformer(**conf.model_dump())

        # fit and transfirm
        fg.fit()
        features = fg.transform(mols)
        assert isinstance(features, np.ndarray)

        # set output to pandas
        fg.set_output(transform="pandas")
        features = fg.fit_transform(mols)
        for col in features.columns:
            assert features[col].notna().all
        assert isinstance(features, pd.DataFrame)
        assert features.shape[0] == len(mols)

    def test_set_params(self, mols):
        fg = MorganFingerprints(radius=2)
        features_radius_2 = fg.fit_transform(mols)

        fg.set_params(radius=3)
        features_radius_3 = fg.fit_transform(mols)
        assert not np.array_equal(features_radius_2, features_radius_3)

        fg.set_params(fpSize=64)
        features_fpSize_64 = fg.fit_transform(mols)
        assert features_fpSize_64.shape[1] == 64

    def test_invalid_molecule(self, transformer, invalid_compounds):
        transformer, config = transformer

        # initialize with default parameters
        conf: fg_config.FingerprintParams = config()
        fg = transformer(**conf.model_dump())

        # fit and transfosrm
        fg.fit()
        features = fg.transform(invalid_compounds)
        assert np.isnan(features[-1]).all()


@pytest.fixture
def feature_generator():
    return FeatureUnion(
        [
            ("maccs", MaccsFingerprints(**fg_config.MaccsFingerprintsParams().model_dump())),
            ("morgan", MorganFingerprints(**fg_config.MorganFingerprintsParams().model_dump())),
            ("desc", ChemicalDescriptors(**fg_config.ChemicalDescriptorsParams().model_dump())),
        ]
    )


class TestFeatureGenerator:
    def test_assert_is_fitted(self, feature_generator, mols):
        # assert is fitted
        with pytest.raises(exceptions.NotFittedError):
            feature_generator.transform(mols)

    def test_training_and_format(self, feature_generator, mols):
        feature_generator.fit(mols)
        features = feature_generator.transform(mols)
        assert isinstance(features, np.ndarray)

        feature_generator.set_output(transform="pandas")
        features = feature_generator.fit_transform(mols)
        assert isinstance(features, pd.DataFrame)


def test_clone_works():
    model = ChemicalDescriptors(descriptor_list=["MolWt", "MolLogP"])
    cloned_model = skl_base.clone(model)
    assert model.descriptor_list == cloned_model.descriptor_list


def test_chemical_descriptors_column_transformer():
    """
    Test if the ChemicalDescriptors class is compatible with ColumnTransformer.
    """
    # Initialize the ChemicalDescriptors instance
    descriptor_transformer = ChemicalDescriptors(
        descriptor_list=["MolWt", "MolLogP"]  # Example subset of descriptors
    )

    # Create a ColumnTransformer
    column_transformer = ColumnTransformer(
        transformers=[
            ("chemical_features", descriptor_transformer, "Molecule"),
        ],
        remainder="drop",
    )

    # Example data as a pandas DataFrame
    data = pd.DataFrame(
        {
            "Molecule": [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CCN")],
        }
    )

    # Fit and transform the data
    transformed_features = column_transformer.fit_transform(data)

    # Check if the output is a valid numpy array
    assert transformed_features is not None, "Transformed features are None"
    assert transformed_features.shape[1] == len(descriptor_transformer.descriptor_list), (
        "Number of output features does not match the number of descriptors"
    )


def test_check_descriptor_list():
    """
    Test the _check_descriptor_list method of the ChemicalDescriptors class.
    """
    # Case 1: descriptor_list is None
    descriptor_transformer = ChemicalDescriptors()
    with pytest.raises(NotFittedError, match="This ChemicalDescriptors instance is not fitted yet."):
        descriptor_transformer._check_descriptor_list()

    # Case 2: descriptor_list is an empty list
    descriptor_transformer = ChemicalDescriptors(descriptor_list=[])
    with pytest.raises(NotFittedError, match="This ChemicalDescriptors instance is not fitted yet."):
        descriptor_transformer._check_descriptor_list()

    # Case 3: descriptor_list is properly set
    descriptor_transformer = ChemicalDescriptors(descriptor_list=["MolWt", "MolLogP"])
    try:
        descriptor_transformer._check_descriptor_list()  # Should not raise an error
    except NotFittedError:
        pytest.fail("_check_descriptor_list raised NotFittedError unexpectedly.")

    print("All tests for _check_descriptor_list passed.")


def _finite_rows(values: np.ndarray) -> np.ndarray:
    """Drop rows that are missing because the input molecule was invalid."""
    return values[~np.isnan(values).any(axis=1)]


def test_morgan_params_dump_is_applied(mols):
    """Options from MorganFingerprintsParams must reach the RDKit generator."""
    dumped = fg_config.MorganFingerprintsParams(
        radius=2,
        fpSize=128,
        useBondTypes=False,
        includeRedundantEnvironments=True,
    ).model_dump()
    fingerprint = MorganFingerprints(**dumped, use_counts=True)
    fingerprint.fit(mols)

    assert fingerprint.parameters["useBondTypes"] is False
    assert fingerprint.parameters["includeRedundantEnvironments"] is True
    assert fingerprint.parameters["countSimulation"] is False
    assert fingerprint.parameters["radius"] == 2
    generic = FingerprintsGeneric("MorganFP", fingerprint.parameters, use_counts=True)
    assert np.array_equal(_finite_rows(fingerprint.transform(mols)), _finite_rows(generic.fit_transform(mols)))


def test_morgan_generator_options_change_the_fingerprint(mols):
    baseline = MorganFingerprints(radius=2, fpSize=128).fit_transform(mols)
    without_bond_types = MorganFingerprints(radius=2, fpSize=128, useBondTypes=False).fit_transform(mols)
    with_redundant_environments = MorganFingerprints(
        radius=2, fpSize=128, includeRedundantEnvironments=True
    ).fit_transform(mols)
    binary = MorganFingerprints(radius=2, fpSize=128, use_counts=False).fit_transform(mols)
    simulated_counts = MorganFingerprints(radius=2, fpSize=128, use_counts=False, countSimulation=True).fit_transform(
        mols
    )

    assert not np.array_equal(_finite_rows(baseline), _finite_rows(without_bond_types))
    assert not np.array_equal(_finite_rows(baseline), _finite_rows(with_redundant_environments))
    assert not np.array_equal(_finite_rows(binary), _finite_rows(simulated_counts))


def test_include_chirality_alias_changes_chiral_fingerprints():
    molecules = np.array([Chem.MolFromSmiles("C[C@H](O)F"), Chem.MolFromSmiles("C[C@@H](O)F")])
    without_chirality = MorganFingerprints(radius=2, fpSize=256).fit_transform(molecules)
    from_snake_case = MorganFingerprints(radius=2, fpSize=256, include_chirality=True).fit_transform(molecules)
    from_rdkit_name = MorganFingerprints(radius=2, fpSize=256, includeChirality=True).fit_transform(molecules)

    assert not np.array_equal(without_chirality, from_rdkit_name)
    assert np.array_equal(from_snake_case, from_rdkit_name)


def test_unknown_morgan_keyword_raises():
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        MorganFingerprints(not_a_morgan_option=True)


def test_disagreeing_chirality_names_raise():
    with pytest.raises(ValueError, match="disagree"):
        MorganFingerprints(include_chirality=True, includeChirality=False)


def test_morgan_generator_options_survive_clone_and_set_params(mols):
    fingerprint = MorganFingerprints(radius=2, fpSize=64, useBondTypes=False, countSimulation=True)
    cloned = clone(fingerprint)
    assert cloned.get_params()["useBondTypes"] is False
    assert cloned.get_params()["countSimulation"] is True
    assert np.array_equal(_finite_rows(fingerprint.fit_transform(mols)), _finite_rows(cloned.fit_transform(mols)))

    tuned = MorganFingerprints(radius=2, fpSize=64)
    tuned.set_params(includeRingMembership=False, include_chirality=True)
    tuned.fit(mols)
    assert tuned.parameters["includeRingMembership"] is False
    assert tuned.parameters["includeChirality"] is True
    assert tuned.includeChirality is True


def test_other_rdkit_fingerprint_params_dump_is_applied(mols):
    """A params-model dump must reach the RDKit generator for every convenience class."""
    cases = [
        (
            AtomPairFingerprints,
            "AtomPairFP",
            fg_config.AtomPairFingerprintsParams(fpSize=128, minDistance=3, use2D=True),
            {"minDistance": 3, "use2D": True, "countSimulation": False},
        ),
        (
            RDKitFingerprints,
            "RDKitFP",
            fg_config.RDKitFingerprintsParams(fpSize=128, useBondOrder=False, maxPath=3),
            {"useBondOrder": False, "maxPath": 3, "countSimulation": False},
        ),
        (
            TopologicalTorsionFingerprints,
            "TopologicalTorsionFP",
            fg_config.TopologicalTorsionFingerprintsParams(fpSize=128, torsionAtomCount=3),
            {"torsionAtomCount": 3, "countSimulation": False},
        ),
    ]
    for cls, fp_type, params, expected in cases:
        fingerprint = cls(**params.model_dump())
        fingerprint.fit(mols)
        for name, value in expected.items():
            assert fingerprint.parameters[name] == value
        generic = FingerprintsGeneric(fp_type, fingerprint.parameters, use_counts=True)
        assert np.array_equal(_finite_rows(fingerprint.transform(mols)), _finite_rows(generic.fit_transform(mols)))


def test_other_rdkit_generator_options_change_the_fingerprint(mols):
    atom_pair = AtomPairFingerprints(fpSize=128, use2D=True).fit_transform(mols)
    wider_pairs = AtomPairFingerprints(fpSize=128, use2D=True, minDistance=3).fit_transform(mols)
    rdkit_fp = RDKitFingerprints(fpSize=128).fit_transform(mols)
    without_bond_order = RDKitFingerprints(fpSize=128, useBondOrder=False).fit_transform(mols)
    torsion = TopologicalTorsionFingerprints(fpSize=128).fit_transform(mols)
    shorter_torsion = TopologicalTorsionFingerprints(fpSize=128, torsionAtomCount=3).fit_transform(mols)

    assert not np.array_equal(_finite_rows(atom_pair), _finite_rows(wider_pairs))
    assert not np.array_equal(_finite_rows(rdkit_fp), _finite_rows(without_bond_order))
    assert not np.array_equal(_finite_rows(torsion), _finite_rows(shorter_torsion))


def test_count_simulation_changes_bit_fingerprints(mols):
    """countSimulation folds repetition into a bit vector and does not replace use_counts."""
    for cls in (AtomPairFingerprints, RDKitFingerprints, TopologicalTorsionFingerprints):
        extra = {"use2D": True} if cls is AtomPairFingerprints else {}
        binary = cls(fpSize=128, use_counts=False, **extra).fit_transform(mols)
        simulated = cls(fpSize=128, use_counts=False, countSimulation=True, **extra).fit_transform(mols)
        assert not np.array_equal(_finite_rows(binary), _finite_rows(simulated))


def test_atom_pair_defaults_match_rdkit_and_the_generic_class(mols):
    """The default AtomPairFingerprints() is the same fingerprint as FingerprintsGeneric("AtomPairFP")."""
    fingerprint = AtomPairFingerprints()
    assert fingerprint.use_counts is True
    assert fingerprint.use2D is True
    assert fingerprint.countSimulation is False
    generic = FingerprintsGeneric(fp_type="AtomPairFP", parameters={"fpSize": 2048})
    assert np.array_equal(_finite_rows(fingerprint.fit_transform(mols)), _finite_rows(generic.fit_transform(mols)))


def test_atom_pair_params_model_uses_the_same_2d_default():
    """AtomPairFingerprintsParams, the settings path, uses the same use2D=True default as the classes."""
    assert fg_config.AtomPairFingerprintsParams().use2D is True
    from_dump = AtomPairFingerprints(**fg_config.AtomPairFingerprintsParams().model_dump())
    assert from_dump.get_params()["use2D"] is True
    assert from_dump.get_params()["use_counts"] is True
    assert from_dump.get_params()["includeChirality"] is False


def test_other_fingerprint_chirality_aliases_match():
    # Butan-2-ol has a 4-atom torsion, so topological torsion can see the chiral center.
    molecules = np.array([Chem.MolFromSmiles("CC[C@H](C)O"), Chem.MolFromSmiles("CC[C@@H](C)O")])
    for cls in (AtomPairFingerprints, TopologicalTorsionFingerprints):
        extra = {"use2D": True} if cls is AtomPairFingerprints else {}
        without_chirality = cls(fpSize=256, **extra).fit_transform(molecules)
        from_snake_case = cls(fpSize=256, include_chirality=True, **extra).fit_transform(molecules)
        from_rdkit_name = cls(fpSize=256, includeChirality=True, **extra).fit_transform(molecules)
        assert not np.array_equal(without_chirality, from_rdkit_name)
        assert np.array_equal(from_snake_case, from_rdkit_name)


@pytest.mark.parametrize(
    "cls",
    [AtomPairFingerprints, RDKitFingerprints, TopologicalTorsionFingerprints],
)
def test_unknown_fingerprint_keyword_raises(cls):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        cls(not_a_generator_option=True)


@pytest.mark.parametrize("cls", [AtomPairFingerprints, TopologicalTorsionFingerprints])
def test_other_fingerprint_disagreeing_chirality_names_raise(cls):
    with pytest.raises(ValueError, match="disagree"):
        cls(include_chirality=True, includeChirality=False)


def test_other_fingerprint_options_survive_clone_and_set_params(mols):
    atom_pair = AtomPairFingerprints(fpSize=64, use2D=True, minDistance=3, countSimulation=True)
    cloned = clone(atom_pair)
    assert cloned.get_params()["minDistance"] == 3
    assert cloned.get_params()["countSimulation"] is True
    assert cloned.get_params()["use_counts"] is True
    assert np.array_equal(_finite_rows(atom_pair.fit_transform(mols)), _finite_rows(cloned.fit_transform(mols)))

    tuned = AtomPairFingerprints(fpSize=64, use2D=True)
    tuned.set_params(minDistance=4, include_chirality=True)
    tuned.fit(mols)
    assert tuned.parameters["minDistance"] == 4
    assert tuned.parameters["includeChirality"] is True
    assert tuned.includeChirality is True

    rdkit_fp = RDKitFingerprints(fpSize=64)
    rdkit_fp.set_params(useHs=False, branchedPaths=False)
    rdkit_fp.fit(mols)
    assert rdkit_fp.parameters["useHs"] is False
    assert rdkit_fp.parameters["branchedPaths"] is False
    cloned_rdkit = clone(rdkit_fp)
    assert cloned_rdkit.get_params()["useHs"] is False
    assert np.array_equal(_finite_rows(rdkit_fp.transform(mols)), _finite_rows(cloned_rdkit.fit_transform(mols)))

    torsion = TopologicalTorsionFingerprints(fpSize=64)
    torsion.set_params(torsionAtomCount=3, includeChirality=True)
    torsion.fit(mols)
    assert torsion.parameters["torsionAtomCount"] == 3
    assert torsion.parameters["includeChirality"] is True
    assert torsion.include_chirality is True


# --- include_chirality from a settings file, through the config model and the pipeline ---

# Butan-2-ol has a 4-atom torsion, so all three chirality-aware generators can see the stereocentre.
_CHIRAL_SMILES = ["CC[C@H](C)O", "CC[C@@H](C)O"]


@pytest.mark.parametrize(
    "params_class",
    [
        fg_config.MorganFingerprintsParams,
        fg_config.AtomPairFingerprintsParams,
        fg_config.TopologicalTorsionFingerprintsParams,
    ],
)
def test_config_maps_include_chirality_to_the_rdkit_name(params_class):
    """The snake_case key is renamed, not stored as an extra field that RDKit rejects."""
    dumped = params_class(include_chirality=True).model_dump()
    assert dumped["includeChirality"] is True
    assert "include_chirality" not in dumped
    assert params_class(include_chirality=False, includeChirality=True).model_dump()["includeChirality"] is True
    with pytest.raises(ValueError, match="disagree"):
        params_class(include_chirality=True, includeChirality=False)


def test_config_keeps_include_chirality_extra_where_the_generator_has_no_such_option():
    """RDKitFP has no chirality option, so the key is left alone and not silently renamed."""
    dumped = fg_config.RDKitFingerprintsParams(include_chirality=True).model_dump()
    assert dumped["include_chirality"] is True
    assert "includeChirality" not in dumped


@pytest.mark.parametrize("fp_type", ["MorganFP", "AtomPairFP", "TopologicalTorsionFP"])
def test_pipeline_include_chirality_from_settings_changes_the_fingerprint(fp_type):
    """A YAML ``include_chirality`` reaches RDKit through the feature-generation pipeline."""
    from mother import pipeline_utils

    molecules = pd.Series([Chem.MolFromSmiles(smiles) for smiles in _CHIRAL_SMILES])

    def run(key: str, value: bool) -> np.ndarray:
        options = {key: value, "fpSize": 256, **({"use2D": True} if fp_type == "AtomPairFP" else {})}
        config = fg_config.FeatureGenerationConfig(fingerprints=[{fp_type: options}])
        settings = type("Settings", (), {"feature_generation": config})()
        return pipeline_utils.get_feature_generation_pipeline(settings).fit_transform(molecules)

    plain = run("includeChirality", False)
    from_snake_case = run("include_chirality", True)
    from_rdkit_name = run("includeChirality", True)
    np.testing.assert_array_equal(from_snake_case, from_rdkit_name)
    assert not np.array_equal(from_snake_case, plain)


def test_fingerprints_generic_accepts_include_chirality_in_parameters():
    """Direct use with a snake_case key also reaches RDKit, and the estimator can still be cloned."""
    molecules = [Chem.MolFromSmiles(smiles) for smiles in _CHIRAL_SMILES]
    snake = FingerprintsGeneric("MorganFP", {"include_chirality": True, "fpSize": 256})
    camel = FingerprintsGeneric("MorganFP", {"includeChirality": True, "fpSize": 256})
    plain = FingerprintsGeneric("MorganFP", {"fpSize": 256})
    np.testing.assert_array_equal(snake.fit_transform(molecules), camel.fit_transform(molecules))
    assert not np.array_equal(snake.transform(molecules), plain.fit_transform(molecules))
    clone(snake)
