"""Unit tests for the Gaussian process regressor."""

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.base import clone

pytest.importorskip("gpytorch")
pytest.importorskip("skorch")

from mother import ml  # noqa: E402
from mother.ml.models.m_gaussianProcesses import (  # noqa: E402
    GaussianProcessesRegressorMother,
)

UNCERTAINTY_COLUMNS = [
    "pred",
    "mean_predictions",
    "knowledge_uncertainty",
    "data_uncertainty",
    "total_uncertainty",
]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 2, size=(30, 16)).astype(float), index=[f"mol_{i}" for i in range(30)])
    y = X.iloc[:, :4].sum(axis=1).to_numpy() + 0.1 * rng.standard_normal(30)
    return X, y


def test_is_registered():
    model_class = ml.get_model_class_by_algorithm_and_type("gaussianprocesses", "regression")
    assert model_class is GaussianProcessesRegressorMother


def test_clone_keeps_device_unresolved():
    model = clone(GaussianProcessesRegressorMother(max_epochs=2))
    assert model.device is None
    assert model.get_params()["max_epochs"] == 2


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"warped": True, "warp_terms": 2},
        {"approximate": True, "num_inducing": 8, "likelihood_type": "student_t"},
        {"approximate": True, "num_inducing": 8, "kernel_type": "rbf"},
    ],
)
def test_fit_predict_uncertainty(data, params):
    X, y = data
    model = GaussianProcessesRegressorMother(max_epochs=3, device="cpu", **params).fit(X, y)

    assert model.predict(X).shape == (len(X),)
    result = model.predict_uncertainty(X)

    assert list(result.columns) == UNCERTAINTY_COLUMNS
    assert result.index.equals(X.index)
    assert np.all(np.isfinite(result.to_numpy(dtype=float)))
    np.testing.assert_allclose(
        result["total_uncertainty"] ** 2,
        result["knowledge_uncertainty"] ** 2 + result["data_uncertainty"] ** 2,
        rtol=1e-4,
    )
    assert list(model.predict_uncertainty(X, uncertainty_for_opt=True).columns) == ["total_uncertainty"]


def test_multi_target_fits_independent_gps(data):
    X, y = data
    Y = np.column_stack([y, -2.0 * y])
    model = GaussianProcessesRegressorMother(max_epochs=3, device="cpu").fit(X, Y)

    assert model.predict(X).shape == (len(X), 2)
    result = model.predict_uncertainty(X)
    expected = [f"target_{i}_{field}" for field in UNCERTAINTY_COLUMNS for i in range(2)]
    assert list(result.columns) == expected
    assert result.index.equals(X.index)

    opt = model.predict_uncertainty(X, uncertainty_for_opt=True)
    np.testing.assert_allclose(
        opt["total_uncertainty"], result[["target_0_total_uncertainty", "target_1_total_uncertainty"]].max(axis=1)
    )


def test_censored_fit_with_flags(data):
    X, y = data
    flags = np.zeros(len(y))
    flags[:5] = -1
    model = GaussianProcessesRegressorMother(
        approximate=True, likelihood_type="censored", num_inducing=8, max_epochs=3, device="cpu"
    )
    model.fit(X, y, censor_flags=flags)
    assert np.all(np.isfinite(model.predict(X)))


def test_censored_fit_requires_flags(data):
    X, y = data
    model = GaussianProcessesRegressorMother(approximate=True, likelihood_type="censored", device="cpu")
    with pytest.raises(ValueError, match="censor_flags"):
        model.fit(X, y)


def test_invalid_combinations_raise(data):
    X, y = data
    with pytest.raises(ValueError, match="approximate=False"):
        GaussianProcessesRegressorMother(warped=True, approximate=True, device="cpu").fit(X, y)
    with pytest.raises(ValueError, match="non-negative"):
        GaussianProcessesRegressorMother(device="cpu").fit(X - 1.0, y)


def test_hyperparameter_space_respects_feature_range(data):
    X, y = data
    model = GaussianProcessesRegressorMother()
    study = optuna.create_study()

    trial = study.ask()
    space = model.get_hyperparameter_space(X, y, trial, prefix="gp__")
    assert set(space) == {"gp__kernel_type", "gp__lr"}

    trial = study.ask()
    assert model.get_hyperparameter_space(X - 1.0, y, trial)["kernel_type"] in {"rbf", "matern"}
    assert set(model.default_parameters(prefix="gp__")) == {"gp__kernel_type", "gp__lr"}
