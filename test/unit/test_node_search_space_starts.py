"""Tests for the NODE starting configurations (``additional_default_parameters``).

With ``tune_head=True`` the mlp and linear heads, and with a fixed flow head every other flow type, get a start
that MotherTuner enqueues after the default parameters. These tests only build search spaces and train nothing.
"""

import warnings

import numpy as np
import optuna
import pandas as pd
import pytest

pytest.importorskip("skorch")
pytest.importorskip("torch")
pytest.importorskip("zuko")

from mother.ml.models.m_node import NODEClassifier, NODERegressor  # noqa: E402
from mother.ml.models.node_head_utils import FlowHead  # noqa: E402


@pytest.fixture
def X() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(64, 4)), columns=["a", "b", "c", "d"])


def _assert_starts_lie_in_search_space(model, X, y) -> list[dict]:
    study = optuna.create_study()
    sampled = []
    for start in model.additional_default_parameters():
        study.enqueue_trial(start)
        trial = study.ask()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Optuna warns about enqueued values outside the space
            model.get_hyperparameter_space(X, y, trial)
        assert all(start[name] == value for name, value in trial.params.items() if name in start), trial.params
        sampled.append(trial.params)
        study.tell(trial, 0.0)
    return sampled


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
def test_tune_head_adds_mlp_and_linear_starts(X, model_class):
    model = model_class(tune_head=True)
    defaults = model.default_parameters(prefix="node__")

    starts = model.additional_default_parameters(prefix="node__")

    assert defaults["node__head_type"] == "subset"
    assert [start["node__head_type"] for start in starts] == ["mlp", "linear"]
    assert starts[0]["node__mlp_activation"] == "ReLU"
    assert all(
        start.items() >= {k: v for k, v in defaults.items() if k != "node__head_type"}.items() for start in starts
    )

    y = pd.Series(np.arange(len(X)) % 2) if model_class is NODEClassifier else pd.Series(X["a"])
    sampled = _assert_starts_lie_in_search_space(model, X, y)
    assert [params["head_type"] for params in sampled] == ["mlp", "linear"]


@pytest.mark.parametrize("model_class", [NODERegressor, NODEClassifier])
def test_fixed_non_flow_head_adds_no_starts(model_class):
    assert model_class(tune_head=False, head_type="mlp").additional_default_parameters() == []


def test_fixed_flow_head_starts_from_its_own_flow_and_adds_the_other_flow_types(X):
    model = NODERegressor(tune_head=False, head_type="flow", flow_type="NSF", flow_bins=12)

    defaults = model.default_parameters()
    starts = model.additional_default_parameters()

    assert (defaults["head_type"], defaults["flow_type"], defaults["flow_bins"], defaults["lr"]) == (
        "flow",
        "NSF",
        12,
        1e-3,
    )
    assert [start["flow_type"] for start in starts] == [t for t in FlowHead.SUPPORTED_FLOW_TYPES if t != "NSF"]
    gmm_start = next(start for start in starts if start["flow_type"] == "GMM")
    assert gmm_start["flow_components"] == model.flow_components
    assert "flow_transforms" not in gmm_start

    sampled = _assert_starts_lie_in_search_space(model, X, pd.Series(X["a"]))
    assert [params["flow_type"] for params in sampled] == [start["flow_type"] for start in starts]


def test_flow_settings_outside_the_default_ranges_lie_in_the_search_space(X):
    # The default trial and the flow-type starts use the estimator's settings, so the ranges include them
    model = NODERegressor(tune_head=False, head_type="flow", flow_type="NSF", flow_transforms=1, flow_bins=20)
    y = pd.Series(X["a"])
    study = optuna.create_study()
    study.enqueue_trial(model.default_parameters())
    trial = study.ask()

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Optuna warns about enqueued values outside the space
        model.get_hyperparameter_space(X, y, trial)

    assert (trial.params["flow_transforms"], trial.params["flow_bins"]) == (1, 20)
    assert (trial.distributions["flow_transforms"].low, trial.distributions["flow_bins"].high) == (1, 20)
    _assert_starts_lie_in_search_space(model, X, y)


def test_tune_head_regressor_does_not_enqueue_flow_settings():
    # Flow is not among the tuned heads, so its settings do not belong to the default parameters
    defaults = NODERegressor(tune_head=True).default_parameters()
    assert not any(key.startswith("flow_") for key in defaults)
