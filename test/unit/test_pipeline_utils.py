import logging
import typing

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import sklearn.feature_selection as skl_feature_sel
from feature_engine.selection import DropConstantFeatures, SmartCorrelatedSelection
from rdkit import Chem
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mother import ml
from mother.ml import estimators as mother_estimators
from mother.ml.estimators import MotherBorutaPy, MotherGreedyBorutaPy
from mother.pipeline_utils import (
    get_cv_folds,
    get_feature_generation_pipeline,
    get_feature_importance,
    get_feature_selection_pipeline,
    get_groups,
    get_importance_selector,
    get_model,
    get_preprocessing_pipeline,
    get_preprocessing_steps,
    get_ranking_pipeline,
    report_feature_selection,
)
from mother.settings import MotherSettings


def test_get_groups_tanimoto_grouping(settings: MotherSettings) -> None:
    assert settings.cv is not None
    molecule_col: str = "Molecule"
    settings.cv.parameters["similarity_threshold"] = 0.9

    mol_data = pd.DataFrame({"smiles": ["CCO", "CCN"]})
    mol_data[molecule_col] = mol_data["smiles"].apply(Chem.MolFromSmiles)

    result = get_groups(settings, mol_data[molecule_col])

    assert isinstance(result, pd.DataFrame)
    assert len(result[result.columns[0]].value_counts()) == len(mol_data)


def test_get_groups_timeseries_grouping(settings: MotherSettings) -> None:
    assert settings is not None
    settings.cv = {"cv_type": "time_series", "n_splits": 2, "parameters": {"datetime_fmt": "%Y-%m-%d"}}

    time_col = "date"

    mol_data = pd.DataFrame({"smiles": ["CCO", "CCN", "CC(=O)C"]})
    mol_data[time_col] = pd.Series(["2023-01-01", "2023-01-02", "2023-01-02"])

    result = get_groups(settings, mol_data[time_col])

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(mol_data)
    assert result[result.columns[0]].nunique() == mol_data[time_col].nunique()


def test_get_groups_murcko_scaffold(settings: MotherSettings) -> None:
    assert settings.cv is not None
    molecule_col: str = "Molecule"
    settings.cv.cv_type = "murcko_scaffold"
    settings.cv.parameters = {"scaffold": "Murcko"}

    mol_data = pd.DataFrame({"smiles": ["CCO", "CCN", "c1ccccc1"]})
    mol_data[molecule_col] = mol_data["smiles"].apply(Chem.MolFromSmiles)

    result = get_groups(settings, mol_data[molecule_col])

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(mol_data)


def test_get_groups_hdbscan(settings: MotherSettings) -> None:
    assert settings.cv is not None
    molecule_col: str = "Molecule"
    settings.cv.cv_type = "hdbscan"
    settings.cv.parameters = {"min_cluster_size": 2, "radius": 2, "fp_size": 2048}

    mol_data = pd.DataFrame({"smiles": ["CCO", "CCN", "c1ccccc1", "c1ccccc1C"]})
    mol_data[molecule_col] = mol_data["smiles"].apply(Chem.MolFromSmiles)

    result = get_groups(settings, mol_data[molecule_col])

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(mol_data)


def test_get_groups_kmedoids(settings: MotherSettings) -> None:
    assert settings.cv is not None
    molecule_col: str = "Molecule"
    settings.cv.cv_type = "kmedoids"
    settings.cv.parameters = {"clusters_number": 2, "random_state": 42}

    mol_data = pd.DataFrame({"smiles": ["CCO", "CCN", "c1ccccc1", "c1ccccc1C"]})
    mol_data[molecule_col] = mol_data["smiles"].apply(Chem.MolFromSmiles)

    result = get_groups(settings, mol_data[molecule_col])

    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(mol_data)


def test_get_feature_selection_pipeline_no_feature_selection(
    settings: MotherSettings,
) -> None:
    settings.model.feature_selection_flags = []
    settings.pipeline.remainder = "passthrough"
    settings.pipeline.verbose_feature_names_out = False

    data: pd.DataFrame = pd.DataFrame({"A": [1, 2], "B": [3, 4]})

    transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data)
    transformer.set_output(transform=settings.pipeline.transform)
    result: pd.DataFrame = transformer.fit_transform(data)
    pdt.assert_frame_equal(data, result)


def test_get_feature_selection_pipeline_impute_categorical(
    settings: MotherSettings,
) -> None:
    settings.model.feature_selection_flags = ["IMPUTE_CATEGORICAL"]
    settings.model.categorical_features = ["A"]
    settings.pipeline.remainder = "passthrough"

    data: pd.DataFrame = pd.DataFrame({"A": ["cat", "dog", None], "B": [3, 4, 5]})
    assert data[settings.model.categorical_features].isnull().any().any()

    transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data)
    assert transformer is not None
    transformer.set_output(transform=settings.pipeline.transform)
    result: pd.DataFrame = transformer.fit_transform(data)
    assert result[settings.model.categorical_features].notnull().any().any()
    assert any("categorical_encoder" in step for step in transformer.named_transformers_)


def test_get_feature_selection_pipeline_drop_duplicates(
    settings: MotherSettings,
) -> None:
    settings.model.feature_selection_flags = ["DROP_DUPLICATES"]
    settings.model.categorical_features = []
    settings.pipeline.remainder = "passthrough"

    data: pd.DataFrame = pd.DataFrame({"A": [1, 0], "B": [1, 0]})

    transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data)
    assert transformer is not None
    transformer.set_output(transform=settings.pipeline.transform)
    result: pd.DataFrame = transformer.fit_transform(data)  # type: ignore
    assert any("feature_selector" in step for step in transformer.named_transformers_)
    for trans in transformer.named_transformers_:
        assert any("duplicate_selector" in name for name, sel in transformer.named_transformers_[trans].steps)
    assert len(result.columns) == 1


def test_get_feature_selection_pipeline_drop_constant(settings: MotherSettings) -> None:
    settings.model.feature_selection_flags = ["DROP_CONSTANT"]
    settings.model.feature_selection_type = "catboost"
    settings.pipeline.remainder = "passthrough"
    data: pd.DataFrame = pd.DataFrame({"A": [1, 1], "B": [3, 3], "remaining_feature": [1, 0]})

    transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data)
    assert transformer is not None
    transformer.set_output(transform=settings.pipeline.transform)
    result: pd.DataFrame = transformer.fit_transform(data)  # type: ignore
    for trans in transformer.named_transformers_:
        assert any("constant_selector" in name for name, sel in transformer.named_transformers_[trans].steps)
    assert len(result.columns) == 1
    assert "remaining_feature" in result.columns


def test_get_feature_selection_pipeline_categorical_features_mismatch(
    settings: MotherSettings,
) -> None:
    settings.model.feature_selection_flags = ["DROP_CONSTANT"]
    settings.pipeline.remainder = "passthrough"
    settings.model.categorical_features = ["A"]

    data: pd.DataFrame = pd.DataFrame({"A": ["cat", "dog"], "B": [3, 4], "C": ["foo", "bar"]})

    with pytest.raises(
        ValueError,
        match="Categorical features are not matching the provided categorical features list",
    ):
        get_feature_selection_pipeline(settings=settings, data=data)


@pytest.fixture
def pearson_correlation_callable():
    """
    Fixture that returns a callable for Pearson correlation,
    which only returns the correlation score.
    """

    def pearson_correlation_only(x, y):
        return pearsonr(x, y)[0]

    return pearson_correlation_only


@pytest.fixture(params=["default", "string", "callable"])
def correlation_type_fixture(request):
    """
    Fixture that returns three different strings for requests.
    """
    return request.param


@pytest.mark.parametrize(
    "algorithm, model_type, parameters",
    [
        ("catboost", "regression", None),
        ("catboost", "classification_multiclass", None),
        ("lasso", "regression", {"alpha": 0.1}),
        ("lasso", "classification_binary", {"C": 0.1}),
        ("lasso", "classification_multiclass", {"C": 0.1}),
        ("randomforest", "regression", {"n_estimators": 100}),
        ("randomforest", "classification_multiclass", {"n_estimators": 100}),
        ("randomforest", "classification_binary", {"n_estimators": 100}),
        ("tabicl", "regression", {"n_estimators": 6}),
        # ("tabicl", "classification", {"outlier_threshold": 3.0}),
        ("tabpfn", "regression", {"n_estimators": 4}),
        # ("tabpfn", "classification", {"softmax_temperature": 0.2}),
    ],
)
def test_get_model(
    settings: MotherSettings,
    algorithm: str,
    model_type: str,
    parameters: typing.Optional[dict],
) -> None:
    settings.model.algorithm = algorithm
    settings.model.model_type = model_type  # type: ignore
    if parameters is not None:
        settings.model.parameters = parameters
    model = get_model(settings)
    assert model is not None
    assert isinstance(model, ml.AbstractMotherPipeline)


def test_get_model_raises_error(settings: MotherSettings) -> None:
    settings.model.algorithm = "unsupported_algo"
    settings.model.model_type = "regression"  # type: ignore
    with pytest.raises(ValueError, match="Unsupported algorithm: unsupported_algo"):
        get_model(settings)


def test_get_model_raises_invalid_parameters(settings: MotherSettings) -> None:
    settings.model.algorithm = "lasso"
    settings.model.model_type = "regression"  # type: ignore
    # Invalid parameter for Lasso
    settings.model.parameters = {"invalid_param": "value"}
    with pytest.raises(ValueError, match="Invalid parameters for"):
        get_model(settings)


@pytest.mark.parametrize("target_type", ["single_target", "multi_target"])
def test_get_model_passes_target_type_to_lasso_regressor(settings: MotherSettings, target_type: str) -> None:
    settings.model.algorithm = "lasso"
    settings.model.model_type = "regression"  # type: ignore
    settings.model.target_type = target_type  # type: ignore
    settings.model.parameters = {}
    assert get_model(settings).target_type == target_type


@pytest.mark.parametrize("model_type", ["classification_binary", "classification_multiclass"])
def test_get_model_passes_single_target_to_lasso_classifier(settings: MotherSettings, model_type: str) -> None:
    settings.model.algorithm = "lasso"
    settings.model.model_type = model_type  # type: ignore
    settings.model.target_type = "single_target"  # type: ignore
    settings.model.parameters = {}
    assert get_model(settings).target_type == "single_target"

    settings.model.target_type = "multi_target"  # type: ignore
    with pytest.raises(ValueError, match="must be 'single_target'"):
        get_model(settings)


@pytest.mark.parametrize("clear_categorical_features", [False, True])
def test_default_settings_numeric_pipeline_fit(clear_categorical_features: bool) -> None:
    settings = MotherSettings.create()
    if clear_categorical_features:
        settings.model.categorical_features = []
    settings.model.parameters.update(
        iterations=3,
        max_depth=2,
        verbose=False,
        thread_count=1,
        allow_writing_files=False,
    )
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size=(30, 3)), columns=["A", "B", "C"])
    targets = data["A"].to_numpy() + data["B"].to_numpy()
    selector = get_feature_selection_pipeline(settings, data=data).set_output(transform="pandas")
    pipeline = Pipeline([("features", selector), ("model", get_model(settings))])

    pipeline.fit(data, targets)
    predictions = pipeline.predict(data.iloc[:5])

    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("model_type", ["regression", "classification_binary", "classification_multiclass", "ranking"])
def test_get_model_native_feature_declarations(settings, as_dict, model_type):
    settings.model.model_type = model_type
    settings.model.categorical_features = ["category"]
    settings.model.text_features = ["description"]
    settings.model.embedding_features = ["embedding"]
    settings.model.parameters = {"iterations": 2, "verbose": False, "thread_count": 1}
    original = settings.model.model_dump()

    model = get_model(original if as_dict else settings)
    cloned = clone(model)

    for parameter, expected in (
        ("cat_features", ["category"]),
        ("text_features", ["description"]),
        ("embedding_features", ["embedding"]),
    ):
        assert model.get_params()[parameter] == expected
        assert cloned.get_params()[parameter] == expected
    assert settings.model.model_dump() == original


@pytest.mark.parametrize(
    "setting, parameter",
    [
        ("categorical_features", "cat_features"),
        ("text_features", "text_features"),
        ("embedding_features", "embedding_features"),
    ],
)
def test_get_model_native_feature_parameter_compatibility(settings, setting, parameter):
    settings.model.categorical_features = []
    settings.model.parameters = {parameter: ["native"]}
    assert get_model(settings).get_params()[parameter] == ["native"]
    setattr(settings.model, setting, ["native"])
    assert get_model(settings).get_params()[parameter] == ["native"]
    settings.model.parameters[parameter] = ["other"]
    assert get_model(settings).get_params()[parameter] == ["other"]


@pytest.fixture
def native_feature_data():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(
        {
            "numeric": rng.normal(size=120),
            "constant": np.ones(120),
            "category": ["red", "blue", "green"] * 40,
            "description": ["red apple sweet fruit", "blue berry fresh fruit", "green pear ripe fruit"] * 40,
            "embedding": list(rng.normal(size=(120, 4))),
        }
    )
    return data, data["numeric"].to_numpy() + np.tile([0, 1, 2], 40)


@pytest.mark.parametrize("provide_data", [False, True])
@pytest.mark.parametrize("classification", [False, True])
def test_native_feature_selection_and_catboost_fit(settings, native_feature_data, provide_data, classification):
    data, targets = native_feature_data
    if classification:
        settings.model.model_type = "classification_binary"
        targets = (targets > np.median(targets)).astype(int)
    settings.model.categorical_features = ["category"]
    settings.model.text_features = ["description"]
    settings.model.embedding_features = ["embedding"]
    settings.model.feature_selection_flags = ["DROP_CONSTANT", "DROP_DUPLICATES"]
    settings.model.parameters = {
        "iterations": 3,
        "max_depth": 2,
        "verbose": False,
        "thread_count": 1,
        "allow_writing_files": False,
        "feature_calcers": ["BoW"],
    }
    settings.pipeline.remainder = "passthrough"
    settings.pipeline.verbose_feature_names_out = False
    selector = get_feature_selection_pipeline(settings, data=data if provide_data else None).set_output(
        transform="pandas"
    )
    selected = selector.fit_transform(data, targets)

    assert "constant" not in selected
    pdt.assert_frame_equal(
        selected[["category", "description", "embedding"]], data[["category", "description", "embedding"]]
    )
    assert list(selector.named_transformers_["feature_selector"].feature_names_in_) == ["numeric", "constant"]
    pipeline = Pipeline([("features", clone(selector)), ("model", get_model(settings))])
    pipeline.fit(data, targets)
    predictions = pipeline.predict(data.iloc[:5])
    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("provide_data", [False, True])
def test_integer_categorical_feature_survives_numeric_selection(settings, provide_data):
    settings.model.categorical_features = ["category"]
    settings.model.feature_selection_flags = ["DROP_CONSTANT"]
    settings.model.parameters = {
        "iterations": 3,
        "max_depth": 2,
        "verbose": False,
        "thread_count": 1,
        "allow_writing_files": False,
    }
    data = pd.DataFrame(
        {"numeric": np.arange(30, dtype=float), "constant": np.ones(30), "category": np.ones(30, dtype=np.int64)}
    )
    targets = data["numeric"].to_numpy()
    selector = get_feature_selection_pipeline(settings, data=data if provide_data else None).set_output(
        transform="pandas"
    )
    pipeline = Pipeline([("features", selector), ("model", get_model(settings))])

    pipeline.fit(data, targets)

    selected = selector.transform(data)
    assert "constant" not in selected
    pdt.assert_series_equal(selected["category"], data["category"])
    assert list(selector.named_transformers_["feature_selector"].feature_names_in_) == ["numeric", "constant"]
    predictions = pipeline.predict(data.iloc[:5])
    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()


def test_native_features_with_categorical_imputation(settings, native_feature_data):
    data, targets = native_feature_data
    data["category"] = data["category"].astype(str)
    data.loc[0, "category"] = None
    settings.model.categorical_features = ["category"]
    settings.model.text_features = ["description"]
    settings.model.embedding_features = ["embedding"]
    settings.model.feature_selection_flags = ["IMPUTE_CATEGORICAL", "DROP_CONSTANT"]
    selector = get_feature_selection_pipeline(settings, data=data).set_output(transform="pandas")
    selected = selector.fit_transform(data, targets)
    assert selected["category"].notna().all()
    pdt.assert_frame_equal(selected[["description", "embedding"]], data[["description", "embedding"]])


def test_get_feature_selection_pipeline_drop_correlated(
    settings: MotherSettings,
    pearson_correlation_callable,
    correlation_type_fixture,
    caplog,
) -> None:
    caplog.set_level(logging.INFO)

    settings.model.feature_selection_flags = ["DROP_CORRELATED"]
    settings.pipeline.remainder = "passthrough"
    settings.model.categorical_features = ["categorical_A"]
    data: pd.DataFrame = pd.DataFrame(
        {
            "constant_A": [1, 1],
            "constant_B": [3, 3],
            "correlated_A": [1, 2],
            "correlated_B": [1, 2],
            "remaining_feature": [1, 9],
            "dupl_A": [1, 0],
            "dupl_B": [1, 0],
            "categorical_A": ["cat", None],
        }
    )

    if correlation_type_fixture == "default":
        transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data)
        assert "The default correlation method is used" in caplog.text
    elif correlation_type_fixture == "string":
        transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data, method="spearman")
        assert "A string was passed as the correlation method" in caplog.text
    else:
        transformer: ColumnTransformer = get_feature_selection_pipeline(
            settings=settings, data=data, method=pearson_correlation_callable
        )
        assert "A callable was passed as the correlation method" in caplog.text
    assert transformer is not None
    transformer.set_output(transform=settings.pipeline.transform)
    result: pd.DataFrame = transformer.fit_transform(data)  # type: ignore
    assert len(result.columns) == 4


def test_get_feature_selection_pipeline_multiple(settings: MotherSettings) -> None:
    settings.model.feature_selection_flags = [
        "DROP_CONSTANT",
        "DROP_CORRELATED",
        "DROP_DUPLICATES",
        "IMPUTE_CATEGORICAL",
    ]
    settings.pipeline.remainder = "passthrough"
    settings.model.categorical_features = ["categorical_A"]
    data: pd.DataFrame = pd.DataFrame(
        {
            "constant_A": [1, 1],
            "constant_B": [3, 3],
            "correlated_A": [1, 2],
            "correlated_B": [1, 2],
            "remaining_feature": [1, 9],
            "dupl_A": [1, 0],
            "dupl_B": [1, 0],
            "categorical_A": ["cat", None],
        }
    )
    transformer: ColumnTransformer = get_feature_selection_pipeline(settings=settings, data=data)
    assert transformer is not None
    transformer.set_output(transform=settings.pipeline.transform)
    result: pd.DataFrame = transformer.fit_transform(data)  # type: ignore
    assert len(result.columns) == 2


def test_report_feature_selection_logs_info(caplog, settings: MotherSettings):
    caplog.set_level(logging.INFO)

    data = pd.DataFrame({"A": [1, 2, 3, 4], "B": [5, 6, 7, 8], "C": [9, 10, 11, 12]})

    transformer = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ["A", "B"],
            )
        ]
    )

    transformer.fit(data)
    report_feature_selection(transformer, data)

    assert "Analyzing feature selection pipeline" in caplog.text
    assert "Analyzing num transformer" in caplog.text
    assert "Nested pipeline found" in caplog.text
    assert "Pipeline step: imputer" in caplog.text
    assert "Pipeline step: scaler" in caplog.text


def test_report_feature_selection_with_correlated_features(caplog, settings: MotherSettings):
    caplog.set_level(logging.INFO)

    data = pd.DataFrame({"A": [1, 2, 3, 4], "B": [1, 2, 3, 4], "C": [9, 10, 11, 12]})

    transformer = ColumnTransformer(
        transformers=[
            (
                "correlation_selector",
                SmartCorrelatedSelection(threshold=0.9),
                ["A", "B"],
            )
        ]
    )

    transformer.fit(data)
    report_feature_selection(transformer, data)

    assert "Analyzing feature selection pipeline" in caplog.text
    assert "Analyzing correlation_selector transformer" in caplog.text
    assert "Correlated features: " in caplog.text


def test_report_feature_selection_with_features_to_drop(caplog, settings: MotherSettings):
    caplog.set_level(logging.INFO)

    data: pd.DataFrame = pd.DataFrame({"A": [1, 1, 1, 1], "B": [2, 2, 2, 2], "C": [3, 4, 5, 6]})

    transformer = ColumnTransformer(
        transformers=[("constant_selector", DropConstantFeatures(), ["A", "B", "C"])],
        **settings.pipeline.model_dump(include={"remainder", "n_jobs", "verbose_feature_names_out"}),
    )

    transformer.fit(data)
    report_feature_selection(transformer, data)

    assert "Analyzing feature selection pipeline" in caplog.text
    assert "Analyzing constant_selector transformer" in caplog.text
    assert "Features to drop: " in caplog.text


@pytest.fixture(params=[True, False])
def use_boruta(request):
    """
    Fixture that provides True and False values for testing the use of Boruta.
    """
    return request.param


@pytest.fixture(params=[True, False])
def greedy_boruta(request):
    """
    Fixture that provides True and False values for choosing Greedy or standard Boruta.
    """
    return request.param


def test_get_importance_selector_catboost(
    settings: MotherSettings, features: pd.DataFrame, data: pd.DataFrame, use_boruta, greedy_boruta
) -> None:
    settings.model.algorithm = "catboost"
    settings.model.model_type = "regression"
    settings.model.feature_selection_type = "catboost"
    settings.model.feature_selection_threshold = 0.01
    settings.model.feature_selection_max_features = 10

    if use_boruta:
        selector_boruta = get_importance_selector(
            model_settings=settings.model.model_dump(), cv=None, use_boruta=use_boruta, greedy_boruta=greedy_boruta
        )
        assert isinstance(selector_boruta, MotherGreedyBorutaPy if greedy_boruta else MotherBorutaPy)
    else:
        selector: skl_feature_sel.SelectFromModel = get_importance_selector(
            model_settings=settings.model.model_dump(), cv=None, use_boruta=use_boruta, greedy_boruta=greedy_boruta
        )
        assert selector.threshold == 0.01
        assert selector.max_features == 10
        assert selector is not None
        assert isinstance(selector.estimator, mother_estimators.MotherCatboostImportance)
        # selector.fit_transform(features, data[settings.target_columns])


def test_get_importance_selector_permutation(
    settings: MotherSettings, features: pd.DataFrame, cv, use_boruta, greedy_boruta
) -> None:
    settings.model.algorithm = "catboost"
    settings.model.model_type = "classification_binary"
    settings.model.feature_selection_type = "permutation"
    settings.model.feature_selection_threshold = 0.01
    settings.model.feature_selection_max_features = 10

    if use_boruta:
        selector_boruta = get_importance_selector(
            model_settings=settings.model.model_dump(), cv=None, use_boruta=use_boruta, greedy_boruta=greedy_boruta
        )
        assert isinstance(selector_boruta, MotherGreedyBorutaPy if greedy_boruta else MotherBorutaPy)
    else:
        selector: skl_feature_sel.SelectFromModel = get_importance_selector(
            model_settings=settings.model.model_dump(), cv=cv, use_boruta=use_boruta, greedy_boruta=greedy_boruta
        )
        assert selector is not None
        assert isinstance(selector.estimator, mother_estimators.MotherPermutationImportance)
        assert selector.threshold == 0.01
        assert selector.max_features == 10


def test_get_importance_selector_boruta_defaults_to_greedy(settings: MotherSettings) -> None:
    settings.model.algorithm = "catboost"
    settings.model.model_type = "regression"
    settings.model.feature_selection_type = "catboost"

    selector = get_importance_selector(model_settings=settings.model.model_dump(), cv=None, use_boruta=True)
    assert isinstance(selector, MotherGreedyBorutaPy)


def _multi_target_data(case: str) -> typing.Tuple[pd.DataFrame, np.ndarray, str]:
    """Target 0 depends only on feature_0 and target 1 only on feature_1; the rest is noise.

    Selecting both features therefore requires that both targets enter the importances.
    Returns X, y and the model type.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f"feature_{i}" for i in range(6)])
    signal = np.column_stack([3 * X["feature_0"], 2 * X["feature_1"]])
    if case == "classification_binary":
        return X, (signal > 0).astype(int), "classification_binary"
    y = signal + rng.normal(scale=0.1, size=signal.shape)
    if case == "regression_with_missing":
        y[::7, 0] = np.nan
        y[3::11, 1] = np.nan
    return X, y, "regression"


@pytest.mark.parametrize("case", ["regression", "regression_with_missing", "classification_binary"])
@pytest.mark.parametrize("greedy_boruta", [True, False])
def test_get_importance_selector_boruta_multi_target(settings: MotherSettings, case, greedy_boruta) -> None:
    X, y, model_type = _multi_target_data(case)
    settings.model.algorithm = "catboost"
    settings.model.model_type = model_type
    settings.model.target_type = "multi_target"
    settings.model.feature_selection_type = "catboost"

    selector = get_importance_selector(
        model_settings=settings.model.model_dump(), cv=None, use_boruta=True, greedy_boruta=greedy_boruta
    )
    if not greedy_boruta:
        selector.set_params(max_iter=10)
    X_selected = selector.set_output(transform="pandas").fit_transform(X, y)

    assert isinstance(selector, MotherGreedyBorutaPy if greedy_boruta else MotherBorutaPy)
    assert X_selected.shape[0] == X.shape[0]
    if greedy_boruta:
        # Greedy Boruta confirms a feature after a single hit, so it keeps both relevant
        # features but may also keep some noise features.
        assert {"feature_0", "feature_1"} <= set(X_selected.columns)
    else:
        assert list(X_selected.columns) == ["feature_0", "feature_1"]


@pytest.mark.parametrize("greedy_boruta", [True, False])
def test_get_feature_selection_pipeline_boruta_multi_target_with_missing(settings: MotherSettings, greedy_boruta):
    X, y, model_type = _multi_target_data("regression_with_missing")
    settings.model.algorithm = "catboost"
    settings.model.model_type = model_type
    settings.model.target_type = "multi_target"
    settings.model.feature_selection_type = "catboost"
    settings.model.feature_selection_flags = ["DROP_UNIMPORTANT"]

    pipeline = get_feature_selection_pipeline(
        settings=settings, data=X, use_boruta=True, greedy_boruta=greedy_boruta
    ).set_output(transform="pandas")
    if not greedy_boruta:
        pipeline.set_params(feature_selector__importance_selector__max_iter=10)
    X_selected = pipeline.fit_transform(X, y)

    importance_selector = pipeline.named_transformers_["feature_selector"].named_steps["importance_selector"]
    assert type(importance_selector) is (MotherGreedyBorutaPy if greedy_boruta else MotherBorutaPy)
    assert X_selected.shape[0] == X.shape[0]
    if greedy_boruta:
        assert {"feature_0", "feature_1"} <= set(X_selected.columns)
    else:
        assert list(X_selected.columns) == ["feature_0", "feature_1"]


def test_get_importance_selector_unsupported_algorithm(settings: MotherSettings, features: pd.DataFrame) -> None:
    settings.model.algorithm = "unsupported_algo"
    with pytest.raises(ValueError, match="Unsupported algorithm: unsupported_algo"):
        get_importance_selector(model_settings=settings.model.model_dump(), cv=None)


@pytest.mark.slow
@pytest.mark.serial
@pytest.mark.parametrize("cv_cross_validation", [False, True], indirect=True, ids=["no_cv", "with_cv"])
def test_get_ranking_pipeline(modeling_data, cv_cross_validation, preserve_metadata_routing):
    features, output_type, target, categorical_features, ranking_groups, cv_groups = modeling_data
    if "ranking" not in output_type:
        pytest.skip("Skipping ranking pipeline test as output_type does not include 'ranking'.")

    pipeline, tuner = get_ranking_pipeline(
        categorical_features=categorical_features,
        k_scorer=3,
        model_kwargs={"num_trees": 10},
        tuner_kwargs={
            "n_trials_optuna": 3,
        },
    )
    pipeline.set_params(
        feature_selection__feature_selector__importance_selector__estimator__estimator__iterations=50,
        feature_selection__feature_selector__importance_selector__estimator__cv=KFold(n_splits=2),
    )

    # Metadata routing must be enabled for ranking fit and optimize calls.
    # get_ranking_pipeline() no longer sets this permanently; the
    # preserve_metadata_routing fixture restores the original value on teardown.
    import sklearn as _sklearn

    _sklearn.set_config(enable_metadata_routing=True)

    # test fitting
    pipeline["model"].fit(features, target, group_id=ranking_groups)
    pipeline.fit(features, target, group_id=ranking_groups)

    # test prediction
    _ = pipeline.predict(features)

    # test hyperparameter optimization
    _ = tuner.optimize(
        pipeline,
        X=features,
        y=target,
        cross_validation=cv_cross_validation,
        groups=cv_groups if isinstance(cv_cross_validation, GroupKFold) else None,
        ranking_groups=ranking_groups,
    )


def test_get_cv_folds_groups(settings: MotherSettings) -> None:
    """Test get_cv_folds with GROUPS cv_type"""
    from mother import cv as cv_module

    settings.cv.cv_type = cv_module.CVtype.GROUPS
    settings.cv.n_splits = 3
    settings.model.model_type = "regression"

    group_data = pd.DataFrame({"group": [1, 1, 2, 2, 3, 3]})

    cv = get_cv_folds(settings, group_data)
    assert isinstance(cv, GroupKFold)
    assert cv.n_splits == 3


def test_get_cv_folds_tanimoto_grouping(settings: MotherSettings) -> None:
    """Test get_cv_folds with TANIMOTO_GROUPING cv_type"""
    from mother import cv as cv_module

    settings.cv.cv_type = cv_module.CVtype.TANIMOTO_GROUPING
    settings.cv.n_splits = 2
    settings.model.model_type = "classification_binary"

    group_data = pd.DataFrame({"group": [1, 1, 2, 2]})

    cv = get_cv_folds(settings, group_data)
    from sklearn.model_selection import StratifiedGroupKFold

    assert isinstance(cv, StratifiedGroupKFold)
    assert cv.n_splits == 2


@pytest.mark.parametrize("cv_type", ["murcko_scaffold", "hdbscan", "kmedoids"])
@pytest.mark.parametrize("model_type", ["regression", "classification_binary"])
def test_get_cv_folds_molecular_grouping(settings: MotherSettings, cv_type: str, model_type: str) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    settings.cv.cv_type = cv_type
    settings.cv.n_splits = 3
    settings.model.model_type = model_type
    group_data = pd.DataFrame({"group": [1, 1, 2, 2, 3, 3]})
    y = [0, 1, 0, 1, 0, 1]

    cv = get_cv_folds(settings, group_data)

    expected_type = GroupKFold if model_type == "regression" else StratifiedGroupKFold
    assert isinstance(cv, expected_type)
    splits = list(cv.split(group_data, y, groups=group_data["group"]))
    assert len(splits) == 3
    for train, test in splits:
        assert set(group_data["group"].iloc[train]).isdisjoint(group_data["group"].iloc[test])


@pytest.mark.parametrize("cv_type", ["murcko_scaffold", "hdbscan", "kmedoids"])
def test_get_cv_folds_molecular_grouping_requires_valid_groups(settings: MotherSettings, cv_type: str) -> None:
    settings.cv.cv_type = cv_type

    with pytest.raises(ValueError, match="Group data is required"):
        get_cv_folds(settings)
    with pytest.raises(ValueError, match="Group column contains missing values"):
        get_cv_folds(settings, pd.DataFrame({"group": [1, None]}))


@pytest.mark.parametrize("model_type", ["regression", "classification_binary"])
def test_get_cv_folds_future_grouping(settings: MotherSettings, model_type: str) -> None:
    from sklearn.model_selection import StratifiedGroupKFold

    settings.cv = settings.cv.model_copy(update={"cv_type": "future_grouping"})
    settings.model.model_type = model_type
    group_data = pd.DataFrame({"group": [1, 1, 2, 2, 3, 3]})

    with pytest.raises(ValueError, match="Group data is required"):
        get_cv_folds(settings)
    with pytest.raises(ValueError, match="Group column contains missing values"):
        get_cv_folds(settings, pd.DataFrame({"group": [1, None]}))
    expected_type = GroupKFold if model_type == "regression" else StratifiedGroupKFold
    assert isinstance(get_cv_folds(settings, group_data), expected_type)


def test_get_cv_folds_time_series(settings: MotherSettings) -> None:
    """Test get_cv_folds with TIME_SERIES cv_type"""
    from sklearn.model_selection import TimeSeriesSplit

    from mother import cv as cv_module

    settings.cv.cv_type = cv_module.CVtype.TIME_SERIES
    settings.cv.n_splits = 4

    cv = get_cv_folds(settings)
    assert isinstance(cv, TimeSeriesSplit)
    assert cv.n_splits == 4


def test_get_cv_folds_missing_group_data(settings: MotherSettings) -> None:
    """Test get_cv_folds raises error when group data is required but not provided"""
    from mother import cv as cv_module

    settings.cv.cv_type = cv_module.CVtype.GROUPS
    with pytest.raises(ValueError, match="Group data is required for group-based cross-validation"):
        get_cv_folds(settings, group_data=None)


def test_get_cv_folds_with_nan_groups(settings: MotherSettings) -> None:
    """Test get_cv_folds raises error when group data contains NaN"""
    from mother import cv as cv_module

    settings.cv.cv_type = cv_module.CVtype.GROUPS
    group_data = pd.DataFrame({"group": [1, 2, None, 4]})

    with pytest.raises(ValueError, match="Group column contains missing values"):
        get_cv_folds(settings, group_data)


def test_get_preprocessing_steps(settings: MotherSettings) -> None:
    """Test get_preprocessing_steps returns correct steps"""
    steps = get_preprocessing_steps(settings, molecule_col="mol_col", smiles_col="smi_col")

    assert len(steps) == 2
    assert steps[0][0] == "smiles_standardizer"
    assert steps[1][0] == "smiles_to_mol"

    from mother.preprocessing.core import (
        SmilesToMolTransformer,
        StandardizerTransformer,
    )

    assert isinstance(steps[0][1], StandardizerTransformer)
    assert isinstance(steps[1][1], SmilesToMolTransformer)


def test_get_preprocessing_pipeline(settings: MotherSettings) -> None:
    """Test get_preprocessing_pipeline returns a valid pipeline"""
    pipeline = get_preprocessing_pipeline(settings)

    assert isinstance(pipeline, Pipeline)
    assert len(pipeline.steps) == 2
    assert "smiles_standardizer" in pipeline.named_steps
    assert "smiles_to_mol" in pipeline.named_steps


def test_get_feature_generation_pipeline_with_maccs(settings: MotherSettings) -> None:
    """Test get_feature_generation_pipeline with MACCS fingerprints"""
    settings.feature_generation.maccs = True
    settings.feature_generation.chemical_descriptors = None
    settings.feature_generation.fingerprints = []

    pipeline = get_feature_generation_pipeline(settings)

    assert isinstance(pipeline, ml.FeatureUnionWithHyperparameterRooting)
    assert len(pipeline.transformer_list) == 1
    assert pipeline.transformer_list[0][0] == "Maccs"


def test_get_feature_generation_pipeline_with_descriptors(
    settings: MotherSettings,
) -> None:
    """Test get_feature_generation_pipeline with chemical descriptors"""
    from mother.feature_generation.config import ChemicalDescriptorsParams

    settings.feature_generation.maccs = False
    settings.feature_generation.chemical_descriptors = ChemicalDescriptorsParams()
    settings.feature_generation.fingerprints = []

    pipeline = get_feature_generation_pipeline(settings)

    assert isinstance(pipeline, ml.FeatureUnionWithHyperparameterRooting)
    assert len(pipeline.transformer_list) == 1
    assert pipeline.transformer_list[0][0] == "Desc"


def test_get_feature_generation_pipeline_with_multiple_fingerprints(
    settings: MotherSettings,
) -> None:
    """Test get_feature_generation_pipeline with multiple fingerprint types"""
    settings.feature_generation.maccs = True
    settings.feature_generation.chemical_descriptors = None
    settings.feature_generation.fingerprints = [
        {"AtomPairFP": {"nBits": 2048}},
        {"MorganFP": {"radius": 2, "nBits": 2048}},
    ]

    pipeline = get_feature_generation_pipeline(settings)

    assert isinstance(pipeline, ml.FeatureUnionWithHyperparameterRooting)
    assert len(pipeline.transformer_list) == 3  # Maccs + AtomPair + Morgan
    transformer_names = [t[0] for t in pipeline.transformer_list]
    assert "Maccs" in transformer_names
    assert "AtomPairFP" in transformer_names
    assert "MorganFP" in transformer_names


def test_get_feature_importance_no_importance_attribute() -> None:
    """Test get_feature_importance raises error when model doesn't have feature importance"""
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    y = pd.Series([1, 2, 3])

    model = LinearRegression()
    pipeline = Pipeline([("model", model)], memory=None)
    pipeline.fit(X, y)

    with pytest.raises(ValueError, match="Model does not have feature importance"):
        get_feature_importance(pipeline, model_step_name="model")
