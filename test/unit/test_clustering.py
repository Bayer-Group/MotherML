import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import sklearn.base as skl_base
import sklearn.exceptions
from rdkit import Chem
from sklearn.model_selection import GroupKFold

import mother.cv as cv_module
from mother.cv import core, cv_methods


def test_np_to_bv():
    sample_array = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    bit_vector = cv_methods.np_to_bv(sample_array)
    assert len(bit_vector) == len(sample_array), "Bit vector length mismatch."
    expected_bits = [1, 3, 4, 7]
    for index in expected_bits:
        assert bit_vector[index], f"Bit at index {index} should be set."


@pytest.fixture
def smiles_test_cases():
    return {
        "COc1ccc(C(=O)N(C)C)cc1": {
            "Murcko": "c1ccccc1",
            "GenericMurcko": "CCC1CCC(C(C)C(C)C)CC1",
            "NoScaffold": "COc1ccc(C(=O)N(C)C)cc1",
        },
        "CCc1cnccn1": {
            "Murcko": "c1cnccn1",
            "GenericMurcko": "CCC1CCCCC1",
            "NoScaffold": "CCc1cnccn1",
        },
        "CCCCCCCO": {
            "Murcko": "CCCCCCCO",
            "GenericMurcko": "CCCCCCCC",
            "NoScaffold": "CCCCCCCO",
        },
        "CNC(=O)c1ccccc1": {
            "Murcko": "c1ccccc1",
            "GenericMurcko": "CCC(C)C1CCCCC1",
            "NoScaffold": "CNC(=O)c1ccccc1",
        },
    }


@pytest.mark.parametrize("scaffold_option", ["Murcko", "GenericMurcko", "NoScaffold"])
def test_murcko_scaffold_reduction(
    smiles_test_cases,
    scaffold_option,
):
    for smiles, expected in smiles_test_cases.items():
        mol = Chem.MolFromSmiles(smiles)
        result = cv_methods.murcko_scaffold_reduction([mol], scaffold=scaffold_option)[0]
        expected_smiles = expected[scaffold_option]
        expected_mol = Chem.MolFromSmiles(expected_smiles)

        assert Chem.MolToSmiles(result) == Chem.MolToSmiles(expected_mol)


def test_empty_input():
    result = cv_methods.murcko_scaffold_reduction([], scaffold="Murcko")
    assert result == []


class TestKMedoidsClustering:
    @pytest.fixture(autouse=True)
    def setup_method(self):
        """Setup method to initialize sample fingerprints for testing."""
        self.fingerprints = np.array([[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 1, 0]])

    def test_default_parameters(self):
        """Test k-medoids clustering with default parameters."""
        clusters = cv_methods.kmedoids_clustering(self.fingerprints)
        assert len(clusters) == 2  # Expecting 2 clusters (default)
        assert all(isinstance(k, int) for k in clusters.keys())  # Check that keys are integers

    def test_custom_cluster_number(self):
        """Test k-medoids clustering with a custom number of clusters."""
        clusters = cv_methods.kmedoids_clustering(self.fingerprints, clusters_number=3)
        assert len(clusters) == 3  # Expecting 3 clusters
        assert all(isinstance(k, int) for k in clusters.keys())

    def test_random_state_reproducibility(self):
        """Test that using a random state produces the same clusters."""
        clusters1 = cv_methods.kmedoids_clustering(self.fingerprints, random_state=42)
        clusters2 = cv_methods.kmedoids_clustering(self.fingerprints, random_state=42)
        assert clusters1 == clusters2  # Clusters should be the same


@pytest.fixture
def test_cases():
    return [
        Chem.MolFromSmiles(mol)
        for mol in [
            "c1ccccc1",
            "c1ccncc1",
            "c1ccoc1",
            "c1ccsc1",
            "CCCCCC",
            "CC(C)CC(C)C",
            "CC(C)C1CCC(C(C)C)CC1",
            "Nc1cccc(C(=O)Nc2ccnc(NC(=O)CO)c2)c1F",
            "Cc1c(N)cccc1C(=O)Nc1ccnc(NC(=O)CC(C)C)c1",
            "COc1cccc(C(=O)Nc2ccnc(Nc3cc(C)cc(C)c3)c2)c1",
            "Cc1c(N)cccc1C(=O)Nc1ccnc(NC(=O)NCc2ccccc2)c1",
            "Cc1cc(Nc2cc(NC(=O)c3ccc(O)cc3Cl)ccn2)nc(N(C)C)n1",
            "C1CCCCC1C2=CC=CC=C2",
            "O=C(Nc1ccnc(NC(=O)C2CCC2)c1)c1c(Cl)cccc1Cl",
            "Brc1cccc(Nc2ncnc3cc4ccccc4cc23)c1",
            "CCOc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OCC",
            "CN(C)c1cc2c(Nc3cccc(Br)c3)ncnc2cn1",
            "Brc1cccc(Nc2ncnc3cc4[nH]cnc4cc23)c1",
            "CNc1cc2c(Nc3cccc(Br)c3)ncnc2cn1",
        ]
    ]


@pytest.mark.parametrize("scaffold_option", ["NoScaffold", "Murcko", "GenericMurcko"])
@pytest.mark.parametrize("iteration_method", ["random", "build"])
@pytest.mark.parametrize("max_iter", [10, 100])
@pytest.mark.parametrize("clusters_number", [2, 5])
class TestKMedoids:
    def test_clustering_on_mols(self, test_cases, scaffold_option, iteration_method, max_iter, clusters_number):
        groups_engine = core.KMedoidsGroupingFromMols(
            clusters_number=clusters_number,
            scaffold=scaffold_option,
            iteration_method=iteration_method,
            max_iter=max_iter,
            random_state=42,
        )

        groups = groups_engine.set_output(transform="pandas").fit_transform(test_cases)

        assert groups is not None, "Groups attribute is not initialized"
        assert "kmedoids-group" in groups.columns, "Failed to generate clustering data"
        assert groups["kmedoids-group"].nunique() >= 1, "Unexpected number of clusters"
        assert not groups.empty, "Clustering result is empty"

        scaffolds = groups_engine.get_murcko_scaffolds_out()

        assert len(scaffolds) == len(test_cases)
        assert scaffolds is not None, "Scaffolds attribute is not initialized"


@pytest.mark.parametrize("scaffold_option", ["NoScaffold", "Murcko", "GenericMurcko"])
class TestHdbscan:
    def test_clustering_on_mols(self, test_cases, scaffold_option):
        groups_engine = core.HdbscanGroupingFromMols(scaffold=scaffold_option)
        groups = groups_engine.set_output(transform="pandas").fit_transform(test_cases)
        if groups["hdbscan-group"].nunique() <= 1:
            pytest.skip(f"HDBSCAN failed to find multiple clusters for scaffold option: {scaffold_option}")

        assert groups is not None, "Groups attribute is not initialized"
        assert "hdbscan-group" in groups.columns, "Failed to generate clustering data"
        assert groups["hdbscan-group"].isnull().sum() == 0, "Failed to assign compounds to the clusters"
        assert groups["hdbscan-group"].nunique() >= 1, "Unexpected number of clusters"
        assert not groups.empty, "Clustering result is empty"
        scaffolds = groups_engine.get_murcko_scaffolds_out()
        assert scaffolds is not None, "Scaffolds attribute is not initialized"
        assert len(scaffolds) == len(test_cases)


def test_hdbscan_transform_accepts_iterator(test_cases):
    """murcko_scaffold_reduction consumes the input; group labels must still match molecule count."""
    groups_engine = core.HdbscanGroupingFromMols(min_cluster_size=5)
    groups_engine.fit(test_cases)
    groups = groups_engine.transform(iter(test_cases))
    assert groups.shape == (len(test_cases), 1)
    assert not np.isnan(groups).any()


def test_outliers_to_singletons_assigns_unique_ids():
    labels = np.array([[0.0], [1.0], [-1.0], [-1.0], [1.0], [-1.0]])
    result = cv_methods.outliers_to_singletons(labels)
    assert (result != -1).all()
    assert result[0, 0] == 0.0
    assert result[1, 0] == 1.0
    assert result[4, 0] == 1.0
    singleton_ids = result[[2, 3, 5], 0]
    assert len(set(singleton_ids.tolist())) == 3
    assert singleton_ids.min() == 2.0


def test_outliers_to_singletons_all_outliers_start_at_zero():
    labels = np.array([-1, -1, -1], dtype=float)
    result = cv_methods.outliers_to_singletons(labels)
    np.testing.assert_array_equal(result, np.array([0.0, 1.0, 2.0]))


def test_hdbscan_outliers_as_singletons_toggle(test_cases):
    default = core.HdbscanGroupingFromMols(min_cluster_size=5)
    shared = core.HdbscanGroupingFromMols(min_cluster_size=5, outliers_as_singletons=False)
    unique = core.HdbscanGroupingFromMols(min_cluster_size=5, outliers_as_singletons=True)
    shared_groups = shared.fit_transform(test_cases).ravel()
    unique_groups = unique.fit_transform(test_cases).ravel()
    default_groups = default.fit_transform(test_cases).ravel()

    assert default.outliers_as_singletons is False
    np.testing.assert_array_equal(default_groups, shared_groups)
    n_outliers = int((shared_groups == -1).sum())
    if n_outliers == 0:
        pytest.skip("HDBSCAN produced no outliers on the test set")

    assert (unique_groups != -1).all()
    assert len(np.unique(unique_groups)) == len(np.unique(shared_groups)) + n_outliers - 1
    # Non-outlier labels are unchanged.
    in_cluster = shared_groups != -1
    np.testing.assert_array_equal(unique_groups[in_cluster], shared_groups[in_cluster])


class TestDefaultGrouping:
    @pytest.fixture
    def grouping(self):
        """Create a DefaultGrouping instance for testing"""
        return core.DefaultGrouping()

    @pytest.fixture
    def valid_input(self):
        """Create valid numeric input data"""
        return np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])

    def test_initialization(self, grouping: cv_module.DefaultGrouping):
        """Test the initialization of DefaultGrouping"""
        assert grouping.name == "groups"

    def test_fit_returns_self(self, grouping: cv_module.DefaultGrouping, valid_input):
        """Test that fit returns self and sets is_fitted"""
        result = grouping.fit(valid_input)
        assert result is grouping
        assert hasattr(result, "is_fitted")
        assert result.is_fitted is True

    def test_get_output_dimension(self, grouping: cv_module.DefaultGrouping):
        """Test get_output_dimension returns 1"""
        assert grouping.get_output_dimension() == 1

    def test_get_feature_names_out(self, grouping: cv_module.DefaultGrouping):
        """Test get_feature_names_out returns correct name"""
        names = grouping.get_feature_names_out()
        assert isinstance(names, list)
        assert len(names) == 1
        assert names[0] == "groups"

    def test_fit_with_valid_input(self, grouping: cv_module.DefaultGrouping, valid_input):
        """Test fit method with valid input"""
        result = grouping.fit(valid_input)
        assert result.is_fitted is True  # Check if the instance is fitted

    def test_transform_with_valid_input(self, grouping: cv_module.DefaultGrouping, valid_input):
        """Test transform with valid input after fitting"""
        grouping.fit(valid_input)  # Fit the model first
        transformed = grouping.transform(valid_input)
        assert np.array_equal(transformed, valid_input)  # Check if the transformation is as expected

    def test_transform_with_non_numeric_input(self, grouping: cv_module.DefaultGrouping):
        """Test transform raises ValueError with non-numeric input"""
        grouping.fit(np.array([[1.0], [2.0], [3.0]]))  # Fit the model first
        non_numeric_input = np.array([["a"], ["b"], ["c"]])  # Non-numeric input
        with pytest.raises(ValueError, match="Input contains non-numeric data"):
            grouping.transform(non_numeric_input)

    def test_transform_with_na_value(self, grouping: cv_module.DefaultGrouping):
        """Test transform raises ValueError with NA values"""
        grouping.fit(np.array([[1.0], [2.0], [3.0]]))  # Fit the model first
        na_input = np.array([[1.0], [np.nan], [3.0]])  # Input with NA
        with pytest.raises(ValueError, match="'NA' value found in provided list"):
            grouping.transform(na_input)


class TestTanimoto:
    def test_tanimoto_on_mols(self, test_cases, grouping_params: cv_module.TanimotoSimilarityParams) -> None:
        tanimoto_engine = core.TanimotoGroupingFromMols(similarity_threshold=grouping_params.similarity_threshold)
        groups = tanimoto_engine.set_output(transform="pandas").fit_transform(test_cases)

        if groups["tanimoto-group"].nunique() <= 1:
            pytest.skip("Tanimoto failed to find clusters")

        assert groups is not None, "Groups attribute is not initialized"
        assert "tanimoto-group" in groups.columns, "Failed to generate clustering data"
        assert groups["tanimoto-group"].isnull().sum() == 0, "Failed to assign compounds to the clusters"
        assert not groups.empty, "Clustering result is empty"

    def test_tanimoto_on_series_with_gapped_index(self, test_cases) -> None:
        """A Series index is not a position. RDKit must still see every molecule."""
        gapped = pd.Series(test_cases, index=[0, 1, *range(3, len(test_cases) + 1)])
        engine = core.TanimotoGroupingFromMols(similarity_threshold=0.3)
        from_series = engine.fit_transform(gapped)
        from_list = engine.fit_transform(test_cases)
        assert np.array_equal(from_series, from_list)

    @pytest.mark.parametrize("missing", [None, float("nan")], ids=["None", "NaN"])
    def test_tanimoto_missing_molecules_get_nan_group(self, test_cases, missing) -> None:
        """Issue #185: a missing molecule used to segfault RDKit's LeaderPicker.

        Rows without a molecule keep their position, get NaN, and do not change the
        grouping of the remaining molecules.
        """
        with_missing = [missing, *test_cases[:6], missing, *test_cases[6:], missing]
        missing_positions = [0, 7, len(with_missing) - 1]
        engine = core.TanimotoGroupingFromMols(similarity_threshold=0.3)

        groups = engine.fit_transform(with_missing)

        assert groups.shape == (len(with_missing), 1)
        assert np.isnan(groups[missing_positions, 0]).all()
        valid = np.ones(len(with_missing), dtype=bool)
        valid[missing_positions] = False
        assert not np.isnan(groups[valid, 0]).any()
        assert np.array_equal(groups[valid], engine.fit_transform(test_cases))

    def test_tanimoto_missing_molecules_are_logged(self, test_cases, caplog) -> None:
        engine = core.TanimotoGroupingFromMols(similarity_threshold=0.3)
        with caplog.at_level("WARNING", logger="mother.cv.core"):
            engine.fit_transform([None, *test_cases])
        assert any("1 of" in record.getMessage() and "NaN group" in record.getMessage() for record in caplog.records)

    def test_tanimoto_missing_molecules_with_pandas_output(self, test_cases) -> None:
        molecules = pd.Series([None, *test_cases], dtype=object)
        engine = core.TanimotoGroupingFromMols(similarity_threshold=0.3)

        groups = engine.set_output(transform="pandas").fit_transform(molecules)

        assert len(groups) == len(molecules)
        assert groups["tanimoto-group"].isna().tolist() == [True] + [False] * len(test_cases)

    def test_tanimoto_only_missing_molecules(self) -> None:
        engine = core.TanimotoGroupingFromMols(similarity_threshold=0.3)
        groups = engine.fit_transform([None, None, None])
        assert groups.shape == (3, 1)
        assert np.isnan(groups).all()

    def test_tanimoto_empty_input(self) -> None:
        groups = core.TanimotoGroupingFromMols(similarity_threshold=0.3).fit_transform([])
        assert groups.shape == (0, 1)

    def test_tanimoto_rejects_non_molecule_entries(self, test_cases) -> None:
        """Only missing values are skipped. A SMILES string is a user error, not a missing molecule."""
        engine = core.TanimotoGroupingFromMols(similarity_threshold=0.3)
        with pytest.raises(TypeError, match="RDKit molecules"):
            engine.fit_transform([*test_cases, "CCO"])


class TestFingerprintValidation:
    """RDKit's LazyBitVectorPick segfaults on None. Python must raise before it gets there."""

    def test_clustering_raises_value_error_for_none_fingerprint(self) -> None:
        fingerprints = [cv_methods.np_to_bv(np.array([1, 0, 1, 0])), None, cv_methods.np_to_bv(np.array([0, 1, 0, 1]))]
        with pytest.raises(ValueError, match=r"1 fingerprint\(s\) are None \(positions: 1\)"):
            cv_methods.tanimoto_sphere_exclusion_clustering(fingerprints, similarity_threshold=0.5)

    def test_pick_centroids_raises_instead_of_swallowing(self) -> None:
        """_pick_centroids catches generic exceptions; the None check must sit outside that handler."""
        with pytest.raises(ValueError, match="None"):
            cv_methods._pick_centroids([None], distance_threshold=0.5)

    def test_error_message_truncates_long_position_lists(self) -> None:
        with pytest.raises(ValueError, match=r"15 fingerprint\(s\) are None.*\.\.\."):
            cv_methods._validate_fingerprints([None] * 15)

    def test_valid_fingerprints_pass(self) -> None:
        cv_methods._validate_fingerprints([cv_methods.np_to_bv(np.array([1, 0, 1]))])
        cv_methods._validate_fingerprints([])


class TestTimeSeriesGrouping:
    @pytest.fixture
    def grouping(self):
        """Create a TimeSeriesGrouping instance for testing"""
        return core.TimeSeriesGrouping(datetime_fmt="%Y-%m-%d")

    def test_initialization(self, grouping: cv_module.TimeSeriesGrouping):
        """Test the initialization of TimeSeriesGrouping"""
        assert grouping.datetime_fmt == "%Y-%m-%d"

    def test_fit_valid_datetime(self, grouping: cv_module.TimeSeriesGrouping):
        """Test fitting with valid datetime objects"""
        valid_dates = [datetime(2022, 1, 1), datetime(2022, 1, 2)]
        result = grouping.fit(valid_dates)
        assert result.is_fitted is True

    def test_fit_valid_string_datetime(self, grouping: cv_module.TimeSeriesGrouping):
        """Test fitting with valid datetime strings"""
        valid_dates = ["2022-01-01", "2022-01-02"]
        result = grouping.fit(valid_dates)
        assert result.is_fitted is True

    def test_fit_invalid_string_datetime(self, grouping: cv_module.TimeSeriesGrouping):
        """Test fitting with an invalid datetime string"""
        invalid_dates = ["2022-01-01", "invalid_date"]
        with pytest.raises(ValueError, match="Element 'invalid_date' does not match the datetime format '%Y-%m-%d'"):
            grouping.fit(invalid_dates)

    def test_transform_sorted_dates(self, grouping: cv_module.TimeSeriesGrouping):
        """Test transform with sorted datetime objects"""
        valid_dates = [datetime(2022, 1, 1), datetime(2022, 1, 2)]
        grouping.fit(valid_dates)
        transformed = grouping.transform(valid_dates)
        assert np.array_equal(transformed, np.array(valid_dates, dtype="datetime64"))

    def test_transform_sorted_string_dates(self, grouping: cv_module.TimeSeriesGrouping):
        """Test transform with sorted datetime strings"""
        valid_dates = ["2022-01-01", "2022-01-02"]
        grouping.fit(valid_dates)
        transformed = grouping.transform(valid_dates)
        assert np.array_equal(transformed, np.array([datetime(2022, 1, 1), datetime(2022, 1, 2)], dtype="datetime64"))

    def test_transform_unsorted_dates(self, grouping: cv_module.TimeSeriesGrouping):
        """Test transform with unsorted datetime objects"""
        unsorted_dates = [datetime(2022, 1, 2), datetime(2022, 1, 1)]
        grouping.fit(unsorted_dates)
        with pytest.raises(ValueError, match="Provided data are not sorted and can not be used for Time Series Split."):
            grouping.transform(unsorted_dates)

    def test_transform_unsorted_string_dates(self, grouping: cv_module.TimeSeriesGrouping):
        """Test transform with unsorted datetime strings"""
        unsorted_dates = ["2022-01-02", "2022-01-01"]
        grouping.fit(unsorted_dates)
        with pytest.raises(ValueError, match="Provided data are not sorted and can not be used for Time Series Split."):
            grouping.transform(unsorted_dates)


def test_tanimoto_grouping_pickle_clone(test_cases):
    """Test that TanimotoGroupingFromMols can be pickled and unpickled with all parameters preserved"""

    original = cv_module.TanimotoGroupingFromMols(
        similarity_threshold=0.75,
        radius=3,
        fp_size=2048,
        include_chirality=False,
    )

    ## check if pickle/unpickle works

    pickled = pickle.dumps(original)
    unpickled = pickle.loads(pickled)

    assert unpickled.similarity_threshold == original.similarity_threshold
    assert unpickled.radius == original.radius
    assert unpickled.fp_size == original.fp_size
    assert unpickled.include_chirality == original.include_chirality
    assert unpickled.name == original.name

    original.fit(test_cases)
    unpickled.fit(test_cases)

    result_original = original.transform(test_cases)
    result_unpickled = unpickled.transform(test_cases)

    # Check that both instances produce the same clustering results
    assert (result_original == result_unpickled).all()
    cloned_model = skl_base.clone(original)

    assert original.similarity_threshold == cloned_model.similarity_threshold
    assert original.radius == cloned_model.radius
    assert original.fp_size == cloned_model.fp_size


def test_hdbscan_grouping_pickle_clone(test_cases):
    """Test that HdbscanGroupingFromMols can be pickled and unpickled with all parameters preserved"""

    hdbscan_engine = core.HdbscanGroupingFromMols(
        radius=3,
        fp_size=2048,
        include_chirality=False,
        min_cluster_size=3,
        outliers_as_singletons=False,
    )

    ## check if pickle/unpickle works

    pickled = pickle.dumps(hdbscan_engine)
    unpickled_engine = pickle.loads(pickled)

    assert hdbscan_engine.fp_size == unpickled_engine.fp_size
    assert hdbscan_engine.radius == unpickled_engine.radius
    assert hdbscan_engine.include_chirality == unpickled_engine.include_chirality
    assert hdbscan_engine.scaffold == unpickled_engine.scaffold
    assert hdbscan_engine.min_cluster_size == unpickled_engine.min_cluster_size
    assert hdbscan_engine.outliers_as_singletons == unpickled_engine.outliers_as_singletons

    hdbscan_engine.fit(test_cases)
    unpickled_engine.fit(test_cases)

    result_original = hdbscan_engine.transform(test_cases)
    result_unpickled = unpickled_engine.transform(test_cases)

    # Check that both instances produce the same clustering results
    assert (result_original == result_unpickled).all()
    cloned_model = skl_base.clone(hdbscan_engine)

    assert hdbscan_engine.fp_size == cloned_model.fp_size
    assert hdbscan_engine.radius == cloned_model.radius
    assert hdbscan_engine.include_chirality == cloned_model.include_chirality
    assert hdbscan_engine.scaffold == cloned_model.scaffold
    assert hdbscan_engine.min_cluster_size == cloned_model.min_cluster_size
    assert hdbscan_engine.outliers_as_singletons == cloned_model.outliers_as_singletons

    cloned_model.fit(test_cases)
    result_cloned = cloned_model.transform(test_cases)
    assert (result_original == result_cloned).all()


def test_kmedoids_grouping_pickle_clone(test_cases):
    """Test that KmedoidsGroupingFromMols can be pickled and unpickled with all parameters preserved"""

    kmedoids_engine = core.KMedoidsGroupingFromMols(
        scaffold="GenericMurcko",
        clusters_number=10,
        radius=1,
        fp_size=1024,
        include_chirality=True,
        iteration_method="random",
        max_iter=100,
        random_state=112,
    )

    ## check if pickle/unpickle works

    pickled = pickle.dumps(kmedoids_engine)
    unpickled_engine = pickle.loads(pickled)

    assert kmedoids_engine.fp_size == unpickled_engine.fp_size
    assert kmedoids_engine.radius == unpickled_engine.radius
    assert kmedoids_engine.include_chirality == unpickled_engine.include_chirality
    assert kmedoids_engine.scaffold == unpickled_engine.scaffold
    assert kmedoids_engine.clusters_number == unpickled_engine.clusters_number
    assert kmedoids_engine.iteration_method == unpickled_engine.iteration_method

    kmedoids_engine.fit(test_cases)
    unpickled_engine.fit(test_cases)

    result_original = kmedoids_engine.transform(test_cases)
    result_unpickled = unpickled_engine.transform(test_cases)

    # Check that both instances produce the same clustering results
    assert (result_original == result_unpickled).all()

    # check if cloning works
    cloned_model = skl_base.clone(kmedoids_engine)

    assert kmedoids_engine.fp_size == cloned_model.fp_size
    assert kmedoids_engine.radius == cloned_model.radius
    assert kmedoids_engine.include_chirality == cloned_model.include_chirality
    assert kmedoids_engine.clusters_number == cloned_model.clusters_number
    assert kmedoids_engine.iteration_method == cloned_model.iteration_method

    cloned_model.fit(test_cases)
    result_cloned = cloned_model.transform(test_cases)
    assert (result_original == result_cloned).all()


# %%
# TODO join with test_pipeline groups and move to conftest.py
# @pytest.fixture(params=[{"tanimoto_grouping": {"parameters": {"smiliarity_threshold": 0.3}}}])
# def groups(mols: Iterable, request) -> pd.DataFrame:
#     cv_conf: cv_module.CVSettings = cv_module.CVSettings(**request.param)
#     cv_settings: cv_module.GenericCVModel = cv_conf.get_cv_settings()
#     groups: pd.DataFrame
#     if cv_conf.cv_type == cv_module.CVtype.TANIMOTO_GROUPING:
#         groups_engine: BaseEstimator = cv_module.TanimotoGroupingFromMols(**cv_settings.model_dump())
#         groups = groups_engine.set_output(transform="pandas").fit_transform(mols)  # type: ignore
#     elif cv_conf.cv_type == cv_module.CVtype.TIME_SERIES:
#         groups_engine: BaseEstimator = cv_module.TimeSeriesGrouping(**cv_settings.model_dump())
#         groups = groups_engine.set_output(transform="pandas").fit_transform(mols)  # type: ignore
#     elif cv_conf.cv_type == cv_module.CVtype.GROUPS:
#         groups_engine: BaseEstimator = cv_module.TimeSeriesGrouping(**cv_settings.model_dump())
#         groups = groups_engine.set_output(transform="pandas").fit_transform(mols)  # type: ignore
#     assert len(groups) == len(list(mols))
#     assert isinstance(groups, pd.DataFrame)
#     return groups


def _mols(*smiles):
    return [Chem.MolFromSmiles(smi) for smi in smiles]


def _murcko_groups(smiles, scaffold="Murcko"):
    mols = _mols(*smiles)
    grouping = cv_module.MurckoScaffoldGroupingFromMols(scaffold=scaffold)
    grouping.fit(mols)
    return grouping.transform(mols).flatten().astype(int).tolist()


class TestMurckoScaffoldGrouping:
    @pytest.mark.parametrize("scaffold", ["NoScaffold", "Murcko", "GenericMurcko"])
    def test_transform_returns_groups(self, test_cases, scaffold):
        grouping = cv_module.MurckoScaffoldGroupingFromMols(scaffold=scaffold)
        grouping.fit(test_cases)
        groups = grouping.transform(test_cases)

        assert groups.shape == (len(test_cases), 1)
        assert not np.isnan(groups).any()
        # ids are consecutive integers starting at 0
        assert sorted(set(groups.flatten().tolist())) == list(range(len(set(groups.flatten().tolist()))))

    def test_murcko_molecules_with_same_scaffold_share_a_group(self):
        # benzene, toluene and ethylbenzene share the benzene scaffold; pyridine does not
        groups = _murcko_groups(["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccncc1"])

        assert groups[0] == groups[1] == groups[2]
        assert groups[3] != groups[0]

    def test_murcko_group_ids_follow_first_appearance_order(self):
        groups = _murcko_groups(["c1ccncc1", "c1ccccc1", "Cc1ccncc1", "Cc1ccccc1"])

        assert groups == [0, 1, 0, 1]

    def test_murcko_acyclic_molecules_keep_their_own_group(self):
        # molecules without a ring have no scaffold, so each distinct molecule is its own group
        groups = _murcko_groups(["CCO", "CCCC", "CCO"])

        assert groups[0] == groups[2]
        assert groups[0] != groups[1]

    def test_no_scaffold_groups_only_identical_molecules(self):
        groups = _murcko_groups(["c1ccccc1", "Cc1ccccc1", "c1ccccc1", "CCO"], scaffold="NoScaffold")

        assert groups == [0, 1, 0, 2]

    def test_generic_murcko_ignores_atom_types(self):
        # benzene, cyclohexane and pyridine are the same generic (all-carbon, single-bond) ring
        groups = _murcko_groups(["c1ccccc1", "C1CCCCC1", "c1ccncc1", "c1ccoc1"], scaffold="GenericMurcko")

        assert groups[0] == groups[1] == groups[2]
        assert groups[3] != groups[0]  # five-membered ring is a different topology

    def test_groups_are_deterministic(self, test_cases):
        first = cv_module.MurckoScaffoldGroupingFromMols(scaffold="Murcko").fit(test_cases).transform(test_cases)
        second = cv_module.MurckoScaffoldGroupingFromMols(scaffold="Murcko").fit(test_cases).transform(test_cases)

        np.testing.assert_array_equal(first, second)

    def test_transform_before_fit_raises(self, test_cases):
        grouping = cv_module.MurckoScaffoldGroupingFromMols()

        with pytest.raises(sklearn.exceptions.NotFittedError):
            grouping.transform(test_cases)

    def test_invalid_molecule_is_not_silently_grouped(self):
        grouping = cv_module.MurckoScaffoldGroupingFromMols(scaffold="Murcko")
        grouping.fit([])

        with pytest.raises(Exception):
            grouping.transform([None])

    def test_clone_and_pickle_keep_scaffold_setting(self):
        grouping = cv_module.MurckoScaffoldGroupingFromMols(scaffold="GenericMurcko")

        assert skl_base.clone(grouping).scaffold == "GenericMurcko"
        assert pickle.loads(pickle.dumps(grouping)).scaffold == "GenericMurcko"

    def test_groups_work_with_group_kfold(self):
        # a scaffold must never be split between train and test folds
        smiles = ["c1ccccc1", "Cc1ccccc1", "CCc1ccccc1", "c1ccncc1", "Cc1ccncc1", "c1ccoc1", "Cc1ccoc1", "C1CCCCC1"]
        mols = _mols(*smiles)
        grouping = cv_module.MurckoScaffoldGroupingFromMols(scaffold="Murcko").fit(mols)
        groups = grouping.transform(mols).flatten()

        for train_idx, test_idx in GroupKFold(n_splits=3).split(mols, groups=groups):
            assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
