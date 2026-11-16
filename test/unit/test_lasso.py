import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_regression
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import (
    ARDRegression,
    Lasso,
    LogisticRegression,
    MultiTaskLasso,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from mother import ml
from mother.ml.models.m_lasso import LassoClassifierMother, LassoRegressorMother
from mother.optimization.core import MotherTuner


def _scaled(loader):
    X, y = loader(return_X_y=True)
    return StandardScaler().fit_transform(X), y


@pytest.mark.parametrize("scale", [True, False])
def test_binary_matches_previous_liblinear_model(scale):
    X, y = load_breast_cancer(return_X_y=True)
    if scale:
        X = StandardScaler().fit_transform(X)
    previous = LogisticRegression(
        l1_ratio=1, solver="liblinear", C=1, class_weight="balanced", max_iter=3000, random_state=42
    ).fit(X, y)

    model = LassoClassifierMother().fit(X, y)

    assert model.solver_ == "liblinear"
    assert model.solver == "auto"
    np.testing.assert_array_equal(model.coef_, previous.coef_)
    np.testing.assert_array_equal(model.predict(X), previous.predict(X))


@pytest.mark.parametrize("loader", [load_iris, load_wine])
def test_multiclass_uses_saga_and_converges(loader):
    X, y = _scaled(loader)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LassoClassifierMother(model_type="classification_multiclass").fit(X, y)

    assert model.solver_ == "saga"
    assert model.solver == "auto"
    assert model.coef_.shape == (len(np.unique(y)), X.shape[1])
    assert set(model.predict(X)) <= set(np.unique(y))
    assert model.predict_proba(X).shape == (len(y), len(np.unique(y)))


@pytest.mark.parametrize("loader", [load_breast_cancer, load_iris, load_wine])
def test_coefficients_are_sparse(loader):
    X, y = _scaled(loader)
    model = LassoClassifierMother().fit(X, y)
    assert (model.coef_ == 0).any()


def test_user_solver_is_respected():
    X, y = _scaled(load_breast_cancer)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = LassoClassifierMother(solver="saga").fit(X, y)
    assert model.solver == "saga"
    assert model.solver_ == "saga"

    X, y = _scaled(load_iris)
    with pytest.raises(ValueError, match="liblinear"):
        LassoClassifierMother(solver="liblinear").fit(X, y)


@pytest.mark.parametrize("params", [{"solver": "unknown"}, {"model_type": "regression"}])
def test_invalid_parameters_raise(params):
    X, y = _scaled(load_iris)
    with pytest.raises(ValueError, match=next(iter(params))):
        LassoClassifierMother(**params).fit(X, y)


def test_params_round_trip():
    model = LassoClassifierMother(C=0.3, solver="saga", model_type="classification_multiclass")
    assert clone(model).get_params() == model.get_params()

    model.set_params(solver="auto", C=2.0)
    assert model.get_params()["solver"] == "auto"
    assert model.get_params()["C"] == 2.0

    X, y = _scaled(load_iris)
    fitted = LassoClassifierMother().fit(X, y)
    assert fitted.get_params()["solver"] == "auto"
    assert clone(fitted).get_params() == LassoClassifierMother().get_params()


def test_no_warning_on_construction(caplog):
    with caplog.at_level(logging.WARNING), warnings.catch_warnings():
        warnings.simplefilter("error")
        clone(LassoClassifierMother(model_type="classification_multiclass"))
    assert not caplog.records


@pytest.mark.parametrize("model_type", ["classification_binary", "classification_multiclass"])
def test_registry_returns_lasso_classifier_mother(model_type):
    assert ml.get_model_class_by_algorithm_and_type("lasso", model_type) is LassoClassifierMother


@pytest.mark.parametrize("loader", [load_breast_cancer, load_iris])
def test_tuner_tunes_c(loader):
    X, y = _scaled(loader)
    X, y = pd.DataFrame(X), pd.Series(y)
    model = LassoClassifierMother()
    tuner = MotherTuner(scorer="accuracy", n_trials_optuna=4, n_startup_trials=2)

    tuner.optimize(
        model,
        X=X,
        y=y,
        cross_validation=StratifiedKFold(n_splits=3, shuffle=True, random_state=0),
        default_parameters=model.default_parameters(),
    )

    assert len(tuner.study.trials) == 4
    assert all("C" in trial.params for trial in tuner.study.trials)
    assert len({trial.params["C"] for trial in tuner.study.trials}) > 1


@pytest.fixture()
def multi_target_data():
    X, Y = make_regression(n_samples=200, n_features=30, n_informative=5, n_targets=3, noise=5, random_state=0)
    return pd.DataFrame(X), pd.DataFrame(Y, columns=["a", "b", "c"])


def test_regressor_single_target_matches_lasso(multi_target_data):
    X, Y = multi_target_data
    for y in (Y["a"], Y[["a"]]):
        model = LassoRegressorMother(alpha=1.0).fit(X, y)
        np.testing.assert_allclose(model.coef_, Lasso(alpha=1.0).fit(X, y).coef_)


def test_regressor_single_target_rejects_several_targets(multi_target_data):
    X, Y = multi_target_data
    with pytest.raises(ValueError, match="target_type='multi_target'"):
        LassoRegressorMother().fit(X, Y)


def test_regressor_single_target_supports_positive(multi_target_data):
    X, Y = multi_target_data
    model = LassoRegressorMother(alpha=1.0, positive=True).fit(X, Y["a"])
    assert (model.coef_ >= 0).all()


def test_regressor_multi_target_matches_multitask_lasso(multi_target_data):
    X, Y = multi_target_data
    weights = np.random.RandomState(0).rand(len(X))

    model = LassoRegressorMother(alpha=1.0, target_type="multi_target").fit(X, Y, sample_weight=weights)
    reference = MultiTaskLasso(alpha=1.0).fit(X, Y, sample_weight=weights)

    np.testing.assert_allclose(model.coef_, reference.coef_)
    np.testing.assert_allclose(model.predict(X), reference.predict(X))
    used = model.coef_ != 0
    assert (used == used[0]).all(), "MultiTaskLasso selects the same features for all targets"


@pytest.mark.parametrize(
    "params, target, match",
    [
        ({"target_type": "multi_target"}, "1d", "2-D target"),
        ({"target_type": "multi_target", "positive": True}, "2d", "positive"),
        ({"target_type": "unknown"}, "2d", "target_type"),
    ],
)
def test_regressor_invalid_multi_target_input_raises(multi_target_data, params, target, match):
    X, Y = multi_target_data
    with pytest.raises(ValueError, match=match):
        LassoRegressorMother(**params).fit(X, Y["a"] if target == "1d" else Y)


def test_regressor_params_round_trip():
    model = LassoRegressorMother(alpha=0.1, target_type="multi_target")
    assert clone(model).get_params() == model.get_params()
    assert model.set_params(target_type="single_target").get_params()["target_type"] == "single_target"


@pytest.mark.parametrize("target_type", ["single_target", "multi_target"])
def test_tuner_tunes_alpha(multi_target_data, target_type):
    X, Y = multi_target_data
    model = LassoRegressorMother(target_type=target_type)
    tuner = MotherTuner(scorer="r2", n_trials_optuna=4, n_startup_trials=2)

    tuner.optimize(
        model,
        X=X,
        y=Y if target_type == "multi_target" else Y["a"],
        cross_validation=KFold(n_splits=3, shuffle=True, random_state=0),
        default_parameters=model.default_parameters(),
    )

    assert len(tuner.study.trials) == 4
    assert len({trial.params["alpha"] for trial in tuner.study.trials}) > 1


@pytest.fixture()
def single_target_data():
    X, y = make_regression(n_samples=300, n_features=40, n_informative=5, noise=5, random_state=0)
    index = range(100, 400)
    return pd.DataFrame(X, index=index), pd.Series(y, index=index)


def test_regressor_uncertainty_matches_ard(single_target_data):
    X, y = single_target_data
    model = LassoRegressorMother(uncertainty=True).fit(X, y)
    reference = ARDRegression(max_iter=1000, tol=1e-4).fit(X, y)
    mean, std = reference.predict(X, return_std=True)

    np.testing.assert_allclose(model.coef_, reference.coef_)
    np.testing.assert_allclose(model.predict(X), mean)

    result = model.predict_uncertainty(X)
    assert list(result.columns) == [
        "pred",
        "mean_predictions",
        "knowledge_uncertainty",
        "data_uncertainty",
        "total_uncertainty",
    ]
    assert result.index.equals(X.index)
    np.testing.assert_allclose(result["pred"], mean)
    np.testing.assert_allclose(result["total_uncertainty"], std)
    np.testing.assert_allclose(
        result["total_uncertainty"] ** 2, result["knowledge_uncertainty"] ** 2 + result["data_uncertainty"] ** 2
    )
    assert result["data_uncertainty"].nunique() == 1
    assert list(model.predict_uncertainty(X, uncertainty_for_opt=True).columns) == ["total_uncertainty"]


@pytest.mark.parametrize(
    "params, target, fit_kwargs, match",
    [
        ({"uncertainty": True, "target_type": "multi_target"}, "2d", {}, "ARDRegression only supports a single"),
        ({"uncertainty": True, "positive": True}, "1d", {}, "positive"),
        ({"uncertainty": True}, "1d", {"sample_weight": "ones"}, "sample_weight"),
        ({"uncertainty": True}, "2d", {}, "target_type='multi_target'"),
    ],
)
def test_regressor_uncertainty_invalid_combinations_raise(single_target_data, params, target, fit_kwargs, match):
    X, y = single_target_data
    target_values = pd.concat([y, y], axis=1) if target == "2d" else y
    if fit_kwargs.get("sample_weight") == "ones":
        fit_kwargs = {"sample_weight": np.ones(len(y))}
    with pytest.raises(ValueError, match=match):
        LassoRegressorMother(**params).fit(X, target_values, **fit_kwargs)


def test_regressor_uncertainty_defaults_and_space():
    lasso = LassoRegressorMother()
    ard = LassoRegressorMother(uncertainty=True)
    assert lasso.default_parameters("m__") == {"m__alpha": 1e-3}
    assert set(ard.default_parameters("m__")) == {
        "m__alpha_1",
        "m__alpha_2",
        "m__lambda_1",
        "m__lambda_2",
        "m__threshold_lambda",
    }
    assert clone(ard).get_params()["uncertainty"] is True


def test_tuner_tunes_ard_priors(single_target_data):
    X, y = single_target_data
    model = LassoRegressorMother(uncertainty=True)
    tuner = MotherTuner(scorer="r2", n_trials_optuna=4, n_startup_trials=2)

    tuner.optimize(
        model,
        X=X,
        y=y,
        cross_validation=KFold(n_splits=3, shuffle=True, random_state=0),
        default_parameters=model.default_parameters(),
    )

    assert all(
        set(trial.params) == {"alpha_1", "alpha_2", "lambda_1", "lambda_2", "threshold_lambda"}
        for trial in tuner.study.trials
    )
