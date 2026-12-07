import logging
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from optuna.trial import FixedTrial
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold

from mother.ml.core import PipelineWithHyperparameterRooting
from mother.ml.models.m_randomForest import (
    RandomForestClassifierMother,
    RandomForestRegressorMother,
)
from mother.pipeline_utils import _align_proba_columns_to_classes, mother_cv

SEED = 42


@pytest.fixture
def clf_sample_data():
    generator = np.random.default_rng(SEED)
    X = pd.DataFrame(generator.random((20, 4)))
    y = generator.integers(0, 2, size=20)
    return X, y


@pytest.fixture
def reg_sample_data():
    generator = np.random.default_rng(SEED)
    X = pd.DataFrame(generator.random((20, 4)))
    y = generator.random(20)
    return X, y


def test_classifier_mother_init_and_fit_predict(clf_sample_data):
    X, y = clf_sample_data
    clf = RandomForestClassifierMother(n_estimators=10)
    clf.fit(X, y)
    preds = clf.predict(X)
    assert preds.shape == (20,)
    assert set(preds).issubset({0, 1})


def test_classifier_mother_predict_uncertainty_includes_probabilities(clf_sample_data):
    X, y = clf_sample_data
    clf = RandomForestClassifierMother(n_estimators=10)
    clf.fit(X, y)

    preds = clf.predict(X)
    preds_with_uncertainty = clf.predict_uncertainty(X)

    assert isinstance(preds_with_uncertainty, pd.DataFrame)
    assert preds_with_uncertainty.shape[0] == X.shape[0]
    assert "pred" in preds_with_uncertainty.columns
    # mean_predictions is NOT included for classifiers
    assert "mean_predictions" not in preds_with_uncertainty.columns
    assert "proba_0" in preds_with_uncertainty.columns
    assert "proba_1" in preds_with_uncertainty.columns
    assert np.allclose(preds_with_uncertainty["proba_0"] + preds_with_uncertainty["proba_1"], 1.0)
    np.testing.assert_array_equal(preds_with_uncertainty["pred"].to_numpy(), preds)


def test_regressor_mother_init_and_fit_predict(reg_sample_data):
    X, y = reg_sample_data
    reg = RandomForestRegressorMother(n_estimators=10)
    reg.fit(X, y)
    preds = reg.predict(X)
    assert preds.shape == (20,)
    assert np.issubdtype(preds.dtype, np.floating)


def test_regressor_mother_init_and_fit_predict_uncertainty(reg_sample_data):
    X, y = reg_sample_data
    reg = RandomForestRegressorMother(n_estimators=10)
    reg.fit(X, y)
    preds = reg.predict_uncertainty(X)
    assert isinstance(preds, pd.DataFrame)
    assert preds.shape == (20, 5)
    required_columns = pd.Index(
        ["pred", "mean_predictions", "knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]
    )
    assert required_columns.isin(preds.columns).all()


def test_regressor_mother_init_and_fit_predict_uncertainty_for_opt(reg_sample_data):
    X, y = reg_sample_data
    reg = RandomForestRegressorMother(n_estimators=10)
    reg.fit(X, y)
    preds_2 = reg.predict_uncertainty(X, quantiles=[0.10, 0.5, 0.9], uncertainty_for_opt=True)
    assert isinstance(preds_2, np.ndarray)
    assert preds_2.shape == (20,)
    full = reg.predict_uncertainty(X, quantiles=[0.10, 0.5, 0.9])
    np.testing.assert_array_equal(preds_2, full["total_uncertainty"].to_numpy(dtype=float))
    # uncertainty_for_opt takes precedence over return_quantiles
    preds_3 = reg.predict_uncertainty(X, quantiles=[0.10, 0.5, 0.9], uncertainty_for_opt=True, return_quantiles=True)
    np.testing.assert_array_equal(preds_3, preds_2)


def test_regressor_mother_init_and_fit_predict_return_quantiles(reg_sample_data):
    X, y = reg_sample_data
    reg = RandomForestRegressorMother(n_estimators=10)
    reg.fit(X, y)
    _, quantiles = reg.predict_uncertainty(X, quantiles=[0.10, 0.5, 0.9], return_quantiles=True)
    assert isinstance(quantiles, pd.DataFrame)
    # DEFAULT_QUANTILES [0.25, 0.5, 0.75] are automatically added
    assert quantiles.shape == (20, 5)
    expected_quantile_columns = ["quantile_0.1", "quantile_0.25", "quantile_0.5", "quantile_0.75", "quantile_0.9"]
    assert list(quantiles.columns) == expected_quantile_columns


def test_regressor_mother_predict_uncertainty_multitarget():
    generator = np.random.default_rng(SEED)
    X = pd.DataFrame(generator.random((20, 4)), index=[f"sample_{idx}" for idx in range(20)])
    y = pd.DataFrame(generator.random((20, 3)), columns=["a", "b", "c"], index=X.index)

    reg = RandomForestRegressorMother(n_estimators=10)
    reg.fit(X, y)

    preds = reg.predict_uncertainty(X)
    expected_columns = pd.Index(
        [
            "target_0_pred",
            "target_1_pred",
            "target_2_pred",
            "target_0_mean_predictions",
            "target_1_mean_predictions",
            "target_2_mean_predictions",
            "target_0_knowledge_uncertainty",
            "target_1_knowledge_uncertainty",
            "target_2_knowledge_uncertainty",
            "target_0_data_uncertainty",
            "target_1_data_uncertainty",
            "target_2_data_uncertainty",
            "target_0_total_uncertainty",
            "target_1_total_uncertainty",
            "target_2_total_uncertainty",
        ]
    )

    assert isinstance(preds, pd.DataFrame)
    assert preds.columns.equals(expected_columns)
    assert preds.index.equals(X.index)

    pred_values = reg.predict(X)
    np.testing.assert_allclose(preds[["target_0_pred", "target_1_pred", "target_2_pred"]].to_numpy(), pred_values)
    assert (
        preds[["target_0_knowledge_uncertainty", "target_1_knowledge_uncertainty", "target_2_knowledge_uncertainty"]]
        .isna()
        .all()
        .all()
    )
    assert (
        preds[["target_0_data_uncertainty", "target_1_data_uncertainty", "target_2_data_uncertainty"]]
        .isna()
        .all()
        .all()
    )

    preds_opt = reg.predict_uncertainty(X, uncertainty_for_opt=True)
    assert isinstance(preds_opt, np.ndarray)
    assert preds_opt.shape == (len(X),)
    total_columns = ["target_0_total_uncertainty", "target_1_total_uncertainty", "target_2_total_uncertainty"]
    np.testing.assert_allclose(preds_opt, preds[total_columns].to_numpy(dtype=float).max(axis=1))


def test_classifier_mother_default_parameters():
    clf = RandomForestClassifierMother()
    defaults = clf.default_parameters()
    assert "criterion" in defaults
    assert "max_features" in defaults
    assert "min_samples_leaf" in defaults
    assert defaults["criterion"] in ["gini", "entropy", "log_loss"]


def test_regressor_mother_default_parameters():
    reg = RandomForestRegressorMother()
    defaults = reg.default_parameters()
    assert "criterion" in defaults
    assert "max_features" in defaults
    assert "min_samples_leaf" in defaults
    assert defaults["criterion"] == "squared_error"


def test_classifier_mother_hyperparameter_space(clf_sample_data):
    X, y = clf_sample_data
    trial = FixedTrial(
        {
            "criterion": "gini",
            "max_features": "sqrt",
            "min_samples_leaf": 2,
        }
    )
    clf = RandomForestClassifierMother()
    params = clf.get_hyperparameter_space(X, y, trial)  # type: ignore
    assert params["criterion"] == "gini"
    assert params["max_features"] == "sqrt"
    assert params["min_samples_leaf"] == 2


def test_regressor_mother_hyperparameter_space_with_negative_y(reg_sample_data):
    X, y = reg_sample_data
    trial = FixedTrial(
        {
            "max_features": "log2",
            "min_samples_leaf": 3,
            "criterion": "squared_error",
        }
    )
    reg = RandomForestRegressorMother()
    params = reg.get_hyperparameter_space(X, y, trial)
    assert params["max_features"] == "log2"
    assert params["min_samples_leaf"] == 3
    assert params["criterion"] == "squared_error"


def test_regressor_mother_hyperparameter_space_with_positive_y():
    generator = np.random.default_rng(SEED)
    X = generator.random((10, 2))
    y = generator.uniform(0, 6, size=10)

    trial = FixedTrial(
        {
            "max_features": "sqrt",
            "min_samples_leaf": 1,
            "criterion": "poisson",
        }
    )
    reg = RandomForestRegressorMother()
    params = reg.get_hyperparameter_space(X, y, trial)
    assert params["criterion"] == "poisson"
    assert params["max_features"] == "sqrt"
    assert params["min_samples_leaf"] == 1


@pytest.fixture
def multitask_sample_data():
    generator = np.random.default_rng(SEED)
    X = pd.DataFrame(generator.random((100, 5)), columns=[f"feature_{i}" for i in range(5)])
    y = pd.DataFrame({f"target_{i}": generator.standard_normal(100) for i in range(2)})
    return X, y


def test_model_fit_and_predict_multiclass(multitask_sample_data):
    X, y = multitask_sample_data
    model = RandomForestRegressorMother()
    model.fit(X, y)
    predictions = model.predict(X)
    assert isinstance(predictions, np.ndarray)
    assert predictions.shape[0] == X.shape[0]
    assert predictions.shape[1] == y.shape[1]


def test_uncertainty_for_opt_multitask_regression(multitask_sample_data):
    X, y = multitask_sample_data
    model = RandomForestRegressorMother()
    model.fit(X, y)
    output = model.predict_uncertainty(X, uncertainty_for_opt=True)
    assert isinstance(output, np.ndarray)
    assert output.shape == (X.shape[0],)
    assert (output >= 0).all()


def test_regressor_pickle_clone(reg_sample_data):
    X, y = reg_sample_data
    additional_params = {"max_samples": 0.8, "bootstrap": True}
    model = RandomForestRegressorMother(**additional_params)

    assert np.isclose(getattr(model, "max_samples", None), 0.8)
    assert getattr(model, "bootstrap", None) is True
    assert np.isclose(getattr(model, "max_features", None), 1.0)  # default for base class

    cloned_model = clone(model)
    assert np.isclose(getattr(cloned_model, "max_samples", None), 0.8)
    assert getattr(cloned_model, "bootstrap", None) is True
    assert np.isclose(getattr(cloned_model, "max_features", None), 1.0)

    cloned_model.fit(X, y)
    pickled_model = pickle.dumps(cloned_model)
    unpickled_model = pickle.loads(pickled_model)

    assert np.isclose(getattr(unpickled_model, "max_samples", None), 0.8)
    assert getattr(unpickled_model, "bootstrap", None) is True
    assert np.isclose(getattr(unpickled_model, "max_features", None), 1.0)


def test_classifier_pickle_clone(clf_sample_data):
    X, y = clf_sample_data
    additional_params = {"max_samples": 0.8, "bootstrap": True}
    model = RandomForestClassifierMother(**additional_params)

    assert getattr(model, "n_estimators", None) == 500
    assert getattr(model, "bootstrap", None) is True
    # default for scikit-learn's implementation
    assert getattr(model, "max_features", None) == "sqrt"

    cloned_model = clone(model)
    assert getattr(cloned_model, "n_estimators", None) == 500
    assert getattr(cloned_model, "bootstrap", None) is True
    assert getattr(cloned_model, "max_features", None) == "sqrt"

    cloned_model.fit(X, y)

    pickled_model = pickle.dumps(cloned_model)
    unpickled_model = pickle.loads(pickled_model)

    assert getattr(unpickled_model, "n_estimators", None) == 500
    assert getattr(unpickled_model, "bootstrap", None) is True
    assert getattr(unpickled_model, "max_features", None) == "sqrt"


def test_classifier_mother_init_invalid_class_weight():
    with pytest.raises(ValueError, match="Invalid class weight"):
        RandomForestClassifierMother(class_weight="invalid_weight")


def test_classifier_mother_default_parameters_with_kwargs():
    clf = RandomForestClassifierMother()
    custom_defaults = clf.default_parameters(custom_param=42)
    assert custom_defaults["custom_param"] == 42
    assert "custom_param" in custom_defaults


def test_regressor_mother_default_parameters_with_kwargs():
    reg = RandomForestRegressorMother()
    custom_defaults = reg.default_parameters(custom_param=99)
    assert custom_defaults["custom_param"] == 99
    assert "custom_param" in custom_defaults


def test_classifier_mother_logging_on_kwargs_override(caplog):
    clf = RandomForestClassifierMother(n_estimators=10)
    with caplog.at_level(logging.WARNING):
        clf.default_parameters(n_estimators=20)
    assert "Default parameters for RandomForestRegressorMother are being overridden by provided kwargs." in caplog.text


def test_regressor_mother_logging_on_kwargs_override(caplog):
    reg = RandomForestRegressorMother(min_samples_leaf=3)
    with caplog.at_level(logging.WARNING):
        reg.default_parameters(min_samples_leaf=10)
    assert "Default parameters for RandomForestRegressorMother are being overridden by provided kwargs." in caplog.text


def test_classifier_mother_fit_empty_data():
    X_empty = pd.DataFrame(columns=["feature_1", "feature_2", "feature_3", "feature_4"])
    y_empty = pd.Series(dtype=int)
    clf = RandomForestClassifierMother(n_estimators=10)
    with pytest.raises(ValueError, match="while a minimum of 1 is required by RandomForestClassifierMother."):
        clf.fit(X_empty, y_empty)


def test_regressor_mother_fit_empty_data():
    X_empty = pd.DataFrame(columns=["feature_1", "feature_2", "feature_3", "feature_4"])
    y_empty = pd.Series(dtype=float)
    reg = RandomForestRegressorMother(n_estimators=10)
    with pytest.raises(ValueError, match="while a minimum of 1 is required by RandomForestRegressorMother."):
        reg.fit(X_empty, y_empty)


def test_classifier_clone_after_set_params(clf_sample_data):
    """Test that cloning works after setting params via set_params (Optuna scenario)."""
    X, y = clf_sample_data

    # Create base instance
    model = RandomForestClassifierMother(n_estimators=100)

    # Set params via set_params (like Optuna does)
    model.set_params(criterion="gini", max_depth=5, min_samples_split=3)

    # Verify params are set
    params = model.get_params()
    assert params["criterion"] == "gini"
    assert params["max_depth"] == 5
    assert params["min_samples_split"] == 3

    # Clone should work without KeyError
    cloned_model = clone(model)

    # Verify all params are preserved
    cloned_params = cloned_model.get_params()
    assert cloned_params["criterion"] == "gini"
    assert cloned_params["max_depth"] == 5
    assert cloned_params["min_samples_split"] == 3
    assert cloned_params["n_estimators"] == 100

    # Verify cloned model can be fitted
    cloned_model.fit(X, y)
    predictions = cloned_model.predict(X)
    assert len(predictions) == len(y)


def test_regressor_clone_after_set_params(reg_sample_data):
    """Test that cloning works after setting params via set_params (Optuna scenario)."""
    X, y = reg_sample_data

    # Create base instance
    model = RandomForestRegressorMother(n_estimators=100)

    # Set params via set_params (like Optuna does)
    model.set_params(criterion="absolute_error", max_depth=10, min_samples_split=2)

    # Verify params are set
    params = model.get_params()
    assert params["criterion"] == "absolute_error"
    assert params["max_depth"] == 10
    assert params["min_samples_split"] == 2

    # Clone should work without KeyError
    cloned_model = clone(model)

    # Verify all params are preserved
    cloned_params = cloned_model.get_params()
    assert cloned_params["criterion"] == "absolute_error"
    assert cloned_params["max_depth"] == 10
    assert cloned_params["min_samples_split"] == 2
    assert cloned_params["n_estimators"] == 100

    # Verify cloned model can be fitted
    cloned_model.fit(X, y)
    predictions = cloned_model.predict(X)
    assert len(predictions) == len(y)


def test_classifier_optuna_optimization_with_cv(clf_sample_data):
    """Test actual Optuna optimization with cross-validation (real-world scenario)."""
    import optuna
    from sklearn.model_selection import cross_val_score

    X, y = clf_sample_data

    def objective(trial):
        # Create base model
        model = RandomForestClassifierMother(n_estimators=50)

        # Get hyperparameter suggestions
        params = model.get_hyperparameter_space(X, y, trial)

        # Set parameters (this is where the bug would occur)
        model.set_params(**params)

        # Cross-validation with cloning (this triggers the bug if not fixed)
        scores = cross_val_score(model, X, y, cv=3, scoring="accuracy")

        return scores.mean()

    # Run Optuna study
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=3, show_progress_bar=False)

    # Verify we got valid results
    assert len(study.trials) == 3
    assert all(trial.value is not None for trial in study.trials)
    assert all(0 <= trial.value <= 1 for trial in study.trials)

    # Verify best params can be used to create a working model
    best_params = study.best_params
    final_model = RandomForestClassifierMother(n_estimators=50)
    final_model.set_params(**best_params)
    final_model.fit(X, y)
    predictions = final_model.predict(X)
    assert len(predictions) == len(y)


def test_regressor_optuna_optimization_with_cv(reg_sample_data):
    """Test actual Optuna optimization with cross-validation (real-world scenario)."""
    import optuna
    from sklearn.model_selection import cross_val_score

    X, y = reg_sample_data

    def objective(trial):
        # Create base model
        model = RandomForestRegressorMother(n_estimators=50)

        # Get hyperparameter suggestions
        params = model.get_hyperparameter_space(X, y, trial)

        # Set parameters (this is where the bug would occur)
        model.set_params(**params)

        # Cross-validation with cloning (this triggers the bug if not fixed)
        scores = cross_val_score(model, X, y, cv=3, scoring="neg_mean_squared_error")

        return scores.mean()

    # Run Optuna study
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=3, show_progress_bar=False)

    # Verify we got valid results
    assert len(study.trials) == 3
    assert all(trial.value is not None for trial in study.trials)
    assert all(trial.value <= 0 for trial in study.trials)  # negative MSE

    # Verify best params can be used to create a working model
    best_params = study.best_params
    final_model = RandomForestRegressorMother(n_estimators=50)
    final_model.set_params(**best_params)
    final_model.fit(X, y)
    predictions = final_model.predict(X)
    assert len(predictions) == len(y)


# ---------------------------------------------------------------------------
# Issue #444 — point 2: uncertainty_for_opt logs a warning for multi-task
# ---------------------------------------------------------------------------


def test_rf_regressor_uncertainty_for_opt_multitarget_warns(caplog):
    """RandomForestRegressorMother logs a warning and returns total_uncertainty for multi-target uncertainty_for_opt."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((60, 5)), columns=[f"f_{i}" for i in range(5)])
    y = pd.DataFrame(rng.random((60, 2)), columns=["t0", "t1"])
    X_train, X_test = X.iloc[:50], X.iloc[50:]

    model = RandomForestRegressorMother(n_estimators=20)
    model.fit(X_train, y.iloc[:50])

    with caplog.at_level(logging.WARNING, logger="mother.ml.models.m_randomForest"):
        result = model.predict_uncertainty(X_test, uncertainty_for_opt=True)

    assert any("max of per-target" in m for m in caplog.messages), (
        f"Expected a 'max of per-target' warning; got: {caplog.messages}"
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (len(X_test),)


def _classification_data(n_classes: int):
    X, y = make_classification(
        n_samples=240, n_features=6, n_informative=4, n_redundant=0, n_classes=n_classes, flip_y=0.1, random_state=SEED
    )
    return pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])]), y


def _entropy(proba: np.ndarray) -> np.ndarray:
    return -np.sum(proba * np.log(np.where(proba > 0, proba, 1.0)), axis=1)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("min_samples_leaf", [1, 5])
def test_classifier_predict_uncertainty_entropy_decomposition(n_classes, min_samples_leaf, caplog):
    X, y = _classification_data(n_classes)
    clf = RandomForestClassifierMother(n_estimators=30, min_samples_leaf=min_samples_leaf, random_state=SEED)
    clf.fit(X.iloc[:160], y[:160])
    X_test = X.iloc[160:]

    with caplog.at_level(logging.WARNING):
        result = clf.predict_uncertainty(X_test)

    assert "Uncertainty quantification is not implemented" not in caplog.text
    proba_columns = [f"proba_{i}" for i in range(n_classes)]
    # mean_predictions is NOT included for classifiers
    assert list(result.columns) == [
        "pred",
        *proba_columns,
        "knowledge_uncertainty",
        "data_uncertainty",
        "total_uncertainty",
    ]
    assert result.index.equals(X_test.index)
    np.testing.assert_array_equal(result["pred"].to_numpy(), clf.predict(X_test))
    np.testing.assert_allclose(result[proba_columns].to_numpy(), clf.predict_proba(X_test))

    tree_proba = np.stack([tree.predict_proba(X_test.to_numpy()) for tree in clf.estimators_])
    np.testing.assert_allclose(result["total_uncertainty"], _entropy(clf.predict_proba(X_test)))
    np.testing.assert_allclose(result["data_uncertainty"], np.mean([_entropy(p) for p in tree_proba], axis=0))
    np.testing.assert_allclose(
        result["knowledge_uncertainty"] + result["data_uncertainty"], result["total_uncertainty"], atol=1e-12
    )
    assert (result["knowledge_uncertainty"] >= 0).all()


def test_classifier_predict_uncertainty_pure_leaves_is_all_knowledge():
    """With min_samples_leaf=1 every tree predicts 0 or 1, so all uncertainty is tree disagreement."""
    X, y = _classification_data(n_classes=2)
    clf = RandomForestClassifierMother(n_estimators=30, min_samples_leaf=1, random_state=SEED).fit(X, y)

    result = clf.predict_uncertainty(X)

    np.testing.assert_allclose(result["data_uncertainty"], 0.0, atol=1e-12)
    np.testing.assert_allclose(result["knowledge_uncertainty"], result["total_uncertainty"])
    assert (result["total_uncertainty"] > 0).any()


def test_classifier_predict_uncertainty_mixed_leaves_has_data_uncertainty():
    X, y = _classification_data(n_classes=2)
    clf = RandomForestClassifierMother(n_estimators=30, min_samples_leaf=10, random_state=SEED).fit(X, y)

    result = clf.predict_uncertainty(X)

    assert (result["data_uncertainty"] > 0).any()
    assert (result["knowledge_uncertainty"] < result["total_uncertainty"]).any()


def test_classifier_predict_uncertainty_for_opt_returns_knowledge():
    X, y = _classification_data(n_classes=3)
    clf = RandomForestClassifierMother(n_estimators=20, min_samples_leaf=3, random_state=SEED).fit(X, y)

    result = clf.predict_uncertainty(X, uncertainty_for_opt=True)

    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    np.testing.assert_array_equal(result, clf.predict_uncertainty(X)["knowledge_uncertainty"].to_numpy(dtype=float))


def test_classifier_predict_uncertainty_multi_output():
    X, y = _classification_data(n_classes=3)
    y_multi = np.column_stack([y, (y == 1).astype(int)])
    clf = RandomForestClassifierMother(n_estimators=20, min_samples_leaf=3, random_state=SEED).fit(X, y_multi)

    result = clf.predict_uncertainty(X)
    opt = clf.predict_uncertainty(X, uncertainty_for_opt=True)

    # mean_predictions is NOT included for classifiers
    fields = ["knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]
    assert list(result.columns) == [
        "target_0_pred",
        *[f"target_0_proba_{i}" for i in range(3)],
        *[f"target_0_{field}" for field in fields],
        "target_1_pred",
        *[f"target_1_proba_{i}" for i in range(2)],
        *[f"target_1_{field}" for field in fields],
    ]
    np.testing.assert_array_equal(result[["target_0_pred", "target_1_pred"]].to_numpy(), clf.predict(X))
    for target_idx, proba in enumerate(clf.predict_proba(X)):
        np.testing.assert_allclose(result[f"target_{target_idx}_total_uncertainty"], _entropy(proba))
    assert isinstance(opt, np.ndarray)
    np.testing.assert_allclose(
        opt, result[["target_0_knowledge_uncertainty", "target_1_knowledge_uncertainty"]].max(axis=1)
    )


def test_classifier_predict_uncertainty_through_pipeline_and_mother_cv():
    X, y = _classification_data(n_classes=2)
    pipeline = PipelineWithHyperparameterRooting(
        [("ml_model", RandomForestClassifierMother(n_estimators=20, min_samples_leaf=3, random_state=SEED))]
    )

    pipeline.fit(X, y)
    result = pipeline.predict_uncertainty(X)
    assert {"knowledge_uncertainty", "data_uncertainty", "total_uncertainty"} <= set(result.columns)
    assert result["knowledge_uncertainty"].notna().all()

    cv_table = mother_cv(
        pipeline, X=X, y=pd.Series(y, index=X.index), cv=KFold(n_splits=2, shuffle=True, random_state=0)
    )
    assert cv_table.shape[0] == X.shape[0]
    assert "pred_knowledge_uncertainty" in cv_table.columns
    assert cv_table["pred_knowledge_uncertainty"].notna().all()


def test_classifier_predict_uncertainty_uses_a_single_forest_pass(monkeypatch):
    X, y = _classification_data(n_classes=3)
    clf = RandomForestClassifierMother(n_estimators=10, min_samples_leaf=3, random_state=SEED).fit(X, y)
    expected = clf.predict_proba(X)
    # The probabilities come from the same pass over the trees as the tree entropies
    monkeypatch.setattr(clf, "predict_proba", lambda *args, **kwargs: pytest.fail("second forest pass"))

    result = clf.predict_uncertainty(X)

    np.testing.assert_allclose(result[[f"proba_{i}" for i in range(3)]], expected)


def test_classifier_predict_uncertainty_parallel_matches_serial():
    X, y = _classification_data(n_classes=3)
    serial = RandomForestClassifierMother(n_estimators=10, min_samples_leaf=3, random_state=SEED).fit(X, y)
    parallel = clone(serial).set_params(n_jobs=2).fit(X, y)

    pd.testing.assert_frame_equal(serial.predict_uncertainty(X), parallel.predict_uncertainty(X), atol=1e-12)


def _data_with_class_missing_in_second_half():
    """Labels 5, 7, 9; label 7 only occurs in the first half, so KFold(2) trains one fold without it."""
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "c"])
    y = pd.Series(np.r_[np.tile([5, 7, 9], 7)[:20], np.tile([5, 9], 10)], index=X.index, name="y")
    return X, y


def test_mother_cv_aligns_proba_columns_to_all_classes():
    X, y = _data_with_class_missing_in_second_half()
    clf = RandomForestClassifierMother(n_estimators=10, random_state=SEED)

    cv_table = mother_cv(clf, X=X, y=y, cv=KFold(n_splits=2))

    # The fold tested on the first half was trained on the second half, which lacks label 7 (position 1)
    fold_model = clone(clf).fit(X.iloc[20:], y.iloc[20:])
    first_half = cv_table.set_index("test_index").loc[range(20)]
    expected = fold_model.predict_proba(X.iloc[:20])
    np.testing.assert_allclose(first_half["pred_proba_0"].astype(float), expected[:, 0])
    np.testing.assert_allclose(first_half["pred_proba_1"].astype(float), 0.0)
    np.testing.assert_allclose(first_half["pred_proba_2"].astype(float), expected[:, 1])
    proba = cv_table[["pred_proba_0", "pred_proba_1", "pred_proba_2"]].astype(float)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_mother_cv_aligns_proba_columns_per_target():
    X, y_first = _data_with_class_missing_in_second_half()
    y = pd.DataFrame({"y": y_first, "z": np.arange(len(X)) % 2}, index=X.index)
    clf = RandomForestClassifierMother(n_estimators=10, random_state=SEED)

    cv_table = mother_cv(clf, X=X, y=y, cv=KFold(n_splits=2))

    first_half = cv_table.set_index("test_index").loc[range(20)]
    np.testing.assert_allclose(first_half["pred_target_0_proba_1"].astype(float), 0.0)
    assert {"pred_target_0_proba_2", "pred_target_1_proba_0", "pred_target_1_proba_1"} <= set(cv_table.columns)
    assert "pred_target_1_proba_2" not in cv_table.columns


def test_align_proba_columns_follows_the_class_order_of_the_fold_model():
    # All classes are present, but classes_ follows encounter order instead of the sorted target classes
    estimator = SimpleNamespace(classes_=np.array([9, 7, 5]))
    predictions = pd.DataFrame(
        {
            "pred": [9, 7],
            "proba_0": [0.6, 0.1],
            "proba_1": [0.3, 0.7],
            "proba_2": [0.1, 0.2],
            "total_uncertainty": [0.5, 0.4],
        }
    )

    aligned = _align_proba_columns_to_classes(predictions, estimator, pd.Series([5, 7, 9, 9]))

    # proba_<j> refers to the j-th of the sorted target classes 5, 7, 9
    assert list(aligned.columns) == ["pred", "proba_0", "proba_1", "proba_2", "total_uncertainty"]
    np.testing.assert_allclose(aligned[["proba_0", "proba_1", "proba_2"]], [[0.1, 0.3, 0.6], [0.2, 0.7, 0.1]])


def test_align_proba_columns_places_later_targets_from_the_original_frame():
    """Growing the first target must not push the next target's probabilities out of their own block.

    The second target lists ``proba_1`` before ``proba_0``, so the first probability name is not the
    leftmost probability column. Both targets are aligned from the original frame.
    """
    predictions = pd.DataFrame(
        {
            "target_0_pred": [5, 9],
            "target_0_proba_0": [0.4, 0.2],  # class 5
            "target_0_proba_1": [0.6, 0.8],  # class 9
            "target_0_knowledge_uncertainty": [0.1, 0.2],
            "target_1_proba_1": [0.7, 0.1],  # class 0
            "target_1_pred": [1, 0],
            "target_1_proba_0": [0.3, 0.9],  # class 1
            "target_1_data_uncertainty": [0.4, 0.5],
        }
    )
    estimator = SimpleNamespace(classes_=[np.array([5, 9]), np.array([1, 0])])
    y = pd.DataFrame({"y": [5, 7, 9, 9], "z": [0, 1, 0, 1]})

    aligned = _align_proba_columns_to_classes(predictions, estimator, y)

    assert list(aligned.columns) == [
        "target_0_pred",
        "target_0_proba_0",
        "target_0_proba_1",
        "target_0_proba_2",
        "target_0_knowledge_uncertainty",
        "target_1_proba_0",
        "target_1_proba_1",
        "target_1_pred",
        "target_1_data_uncertainty",
    ]
    np.testing.assert_allclose(aligned["target_0_proba_0"], [0.4, 0.2])
    np.testing.assert_allclose(aligned["target_0_proba_1"], 0.0)
    np.testing.assert_allclose(aligned["target_0_proba_2"], [0.6, 0.8])
    # Sorted classes of the second target are 0, 1. Class 0 was stored in proba_1.
    np.testing.assert_allclose(aligned["target_1_proba_0"], [0.7, 0.1])
    np.testing.assert_allclose(aligned["target_1_proba_1"], [0.3, 0.9])


@pytest.mark.parametrize("pipeline", [False, True])
def test_mother_cv_rejects_uncertainty_for_opt(pipeline):
    X, y = _classification_data(n_classes=2)
    estimator = RandomForestClassifierMother(n_estimators=5, random_state=SEED)
    kwargs = {"uncertainty_for_opt": True}
    if pipeline:
        estimator = PipelineWithHyperparameterRooting([("ml_model", estimator)])
        kwargs = {"ml_model__uncertainty_for_opt": True}

    with pytest.raises(ValueError, match="uncertainty_for_opt=True"):
        mother_cv(estimator, X=X, y=pd.Series(y, index=X.index), cv=KFold(n_splits=2), **kwargs)
