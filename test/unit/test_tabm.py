import pickle
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.trial import FixedTrial
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

pytest.importorskip("torch")
pytest.importorskip("skorch")

import torch
from skorch import NeuralNet
from torch import nn

from mother import ml
from mother import utils as mother_utils
from mother.ml.core import PipelineWithHyperparameterRooting
from mother.ml.models.m_tabm import TabMClassifierMother, TabMRegressorMother, _TabMNet
from mother.ml.models.tabm_losses import (
    EnsembleLoss,
    focal_alpha_from_strength,
    inverse_frequency_alpha,
)
from mother.ml.models.tabm_utils import (
    PiecewiseLinearEmbeddings,
    PiecewiseLinearEncoding,
    compute_bins,
)
from mother.optimization.core import MotherTuner
from mother.pipeline_utils import get_model, mother_cv
from mother.settings import MotherSettings


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    return X, (2 * X["a"] - X["b"]).to_numpy(dtype=np.float32)


@pytest.fixture
def small_params():
    return {"n_blocks": 1, "d_block": 16, "k": 4, "max_epochs": 2, "batch_size": 32}


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_clone_and_parameters(estimator, small_params):
    model = estimator(**small_params, cat_features=["category"])
    cloned = clone(model)
    assert cloned.get_params() == model.get_params()
    cloned.set_params(lr=0.01)
    assert cloned.lr == 0.01
    assert model.lr != cloned.lr
    assert is_classifier(model) == (estimator is TabMClassifierMother)
    assert is_regressor(model) == (estimator is TabMRegressorMother)
    with pytest.raises(NotFittedError):
        model.predict(np.ones((2, 3), dtype=np.float32))


@pytest.mark.parametrize("as_frame", [False, True])
def test_regression_fit_prediction_and_serialization(data, small_params, as_frame):
    X, y = data
    X = X if as_frame else X.to_numpy(dtype=np.float32)
    model = TabMRegressorMother(**small_params).fit(X, y)
    assert isinstance(model.net_, NeuralNet)
    predictions = model.predict(X[:5])
    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(restored.predict(X[:5]), predictions)
    if as_frame:
        assert list(model.feature_names_in_) == list(X.columns)
    result = model.predict_uncertainty(X[:5])
    assert list(result.columns) == [
        "pred",
        "mean_predictions",
        "knowledge_uncertainty",
        "data_uncertainty",
        "total_uncertainty",
    ]
    np.testing.assert_allclose(result["pred"], predictions)
    np.testing.assert_allclose(result["mean_predictions"], predictions)
    assert np.isfinite(result["knowledge_uncertainty"]).all()
    assert (result["knowledge_uncertainty"] >= 0).all()
    assert result["data_uncertainty"].isna().all()
    assert result["total_uncertainty"].isna().all()
    optimization = model.predict_uncertainty(X[:5], uncertainty_for_opt=True)
    assert isinstance(optimization, np.ndarray)
    assert optimization.shape == (5,)
    np.testing.assert_allclose(optimization, result["knowledge_uncertainty"].to_numpy())


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("num_emb_type", ["none", "pwl"])
@pytest.mark.parametrize("as_frame", [False, True])
def test_feature_scaling_preserves_large_offset_variation(small_params, estimator, num_emb_type, as_frame):
    values = np.array([[100000001.0], [100000002.0], [100000003.0]])
    X = pd.DataFrame(values, columns=["offset"]) if as_frame else values
    model = estimator(**small_params, num_emb_type=num_emb_type, quantile_transform=False).fit(X, np.array([0, 1, 0]))
    expected = StandardScaler().fit(values)
    np.testing.assert_array_equal(model.scaler_.mean_, expected.mean_)
    np.testing.assert_array_equal(model.scaler_.scale_, expected.scale_)
    prepared = model._prepare_features(X, fitting=False)["x_num"]
    assert prepared.dtype == np.float32
    np.testing.assert_allclose(prepared, expected.transform(values).astype(np.float32), rtol=0, atol=0)
    assert np.unique(prepared).size == 3
    shifted = pd.DataFrame(values + 1, columns=["offset"]) if as_frame else values + 1
    np.testing.assert_allclose(
        model._prepare_features(shifted, fitting=False)["x_num"],
        expected.transform(values + 1).astype(np.float32),
        rtol=0,
        atol=0,
    )


def test_target_scaling_and_outputs_preserve_large_offset_variation(small_params, monkeypatch):
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([100000001.0, 100000002.0, 100000003.0])
    expected_scaler = StandardScaler().fit(y[:, None])
    original_fit = _TabMNet.fit
    captured = {}

    def capture_fit(net, inputs, targets):
        captured["targets"] = targets.copy()
        return original_fit(net, inputs, targets)

    monkeypatch.setattr(_TabMNet, "fit", capture_fit)
    model = TabMRegressorMother(**small_params).fit(X, y)
    np.testing.assert_array_equal(model.target_scaler_.mean_, expected_scaler.mean_)
    np.testing.assert_array_equal(model.target_scaler_.scale_, expected_scaler.scale_)
    standardized = expected_scaler.transform(y[:, None]).astype(np.float32)
    assert captured["targets"].dtype == np.float32
    np.testing.assert_array_equal(captured["targets"], standardized)
    assert np.unique(captured["targets"]).size == 3

    members = torch.from_numpy(np.stack([standardized - 0.25, standardized + 0.25], axis=1))
    monkeypatch.setattr(model, "_member_predictions", lambda inputs: members)
    expected = expected_scaler.inverse_transform(members.double().mean(dim=1).numpy()).ravel()
    predictions = model.predict(X)
    assert predictions.dtype == np.float64
    np.testing.assert_allclose(predictions, expected, rtol=0, atol=1e-8)
    np.testing.assert_allclose(predictions, y, rtol=0, atol=1e-7)
    assert np.unique(predictions).size == 3
    result = model.predict_uncertainty(X)
    for name in ("pred", "mean_predictions"):
        assert result[name].dtype == np.float64
        np.testing.assert_array_equal(result[name], predictions)
    np.testing.assert_allclose(
        result["knowledge_uncertainty"],
        members.double().std(dim=1, correction=0).numpy().ravel() * expected_scaler.scale_[0],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("arch_type", ["tabm", "tabm-mini"])
@pytest.mark.parametrize("scale_features", [False, True])
def test_piecewise_embeddings(data, small_params, estimator, arch_type, scale_features):
    X, y = data
    if estimator is TabMClassifierMother:
        y = np.where(y > 0, "yes", "no")
    X = X.assign(category=np.tile(["red", "green", "blue"], len(X) // 3))
    model = estimator(
        **small_params,
        arch_type=arch_type,
        num_emb_type="pwl",
        d_embedding=5,
        num_emb_n_bins=8,
        cat_features=["category"],
        scale_features=scale_features,
    )
    cloned = clone(model)
    assert cloned.get_params() == model.get_params()
    state = torch.random.get_rng_state().clone()
    model.fit(X, y)
    assert isinstance(model.net_.module_.num_module, PiecewiseLinearEmbeddings)
    # Mirror the estimator: transform in float64, then convert to float32.
    numeric = X[["a", "b", "c"]].to_numpy(dtype=np.float64)
    if model.scaler_ is not None:
        numeric = model.scaler_.transform(numeric)
    numeric = numeric.astype(np.float32)
    expected = torch.quantile(torch.from_numpy(numeric), torch.linspace(0, 1, 9), dim=0).T
    for actual, edges in zip(model.bins_, expected):
        torch.testing.assert_close(actual, edges.unique())
    embedded = model.net_.module_.num_module(torch.from_numpy(numeric))
    assert embedded.shape == (len(X), 3, 5)
    original_bins = [edges.clone() for edges in model.bins_]
    model.predict(X.assign(a=X.a + 1000))
    for actual, edges in zip(model.bins_, original_bins):
        torch.testing.assert_close(actual, edges)
    predictions = model.predict(X[:5])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X[:5]), predictions)
    np.testing.assert_array_equal(cloned.fit(X, y).predict(X[:5]), predictions)
    result = model.predict_uncertainty(X[:5])
    assert np.isfinite(result["knowledge_uncertainty"]).all()
    if estimator is TabMClassifierMother:
        np.testing.assert_allclose(model.predict_proba(X[:5]).sum(axis=1), 1, atol=1e-6)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    model.set_params(num_emb_type="none").fit(X, y)
    assert model.bins_ is None
    assert model.net_.module_.num_module is None


def test_piecewise_bins_are_fold_local_and_capped(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, num_emb_type="pwl", num_emb_n_bins=48, quantile_transform=False)
    splitter = KFold(2)
    results = cross_validate(model, X, y, cv=splitter, return_estimator=True)
    for fitted, (train, _) in zip(results["estimator"], splitter.split(X)):
        numeric = fitted.scaler_.transform(X.iloc[train].to_numpy(dtype=np.float32))
        expected = torch.quantile(torch.from_numpy(numeric), torch.linspace(0, 1, len(train)), dim=0).T
        for actual, edges in zip(fitted.bins_, expected):
            torch.testing.assert_close(actual, edges.unique())
    model.fit(X.iloc[:3], y[:3])
    assert all(len(edges) <= 3 for edges in model.bins_)
    model.fit(X + 100, y)
    np.testing.assert_allclose(model.scaler_.mean_, X.mean() + 100, atol=1e-5)


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("quantile_transform", [True, False])
def test_piecewise_embeddings_accept_constant_columns(data, small_params, estimator, quantile_transform):
    X, y = data
    if estimator is TabMClassifierMother:
        y = (y > 0).astype(int)
    # A never-set fingerprint bit: constant within the training data.
    X = X.assign(constant=0.0)
    model = estimator(**small_params, num_emb_type="pwl", num_emb_n_bins=8, quantile_transform=quantile_transform)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model.fit(X, y)

    numeric = model._prepare_features(X, fitting=False)["x_num"]
    expected = compute_bins(torch.from_numpy(numeric[:, :3]), n_bins=8)
    for actual, edges in zip(model.bins_[:3], expected):
        torch.testing.assert_close(actual, edges)
    torch.testing.assert_close(model.bins_[3], numeric[0, 3] + torch.tensor([0.0, 1.0, 2.0]))
    assert np.isfinite(model.predict(X.assign(constant=1.0))).all()


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("arch_type", ["tabm", "tabm-mini"])
@pytest.mark.parametrize("num_emb_type", ["none", "pwl", "linear", "linear_relu", "periodic"])
def test_automatic_depth(data, small_params, estimator, arch_type, num_emb_type):
    X, y = data
    if estimator is TabMClassifierMother:
        y = (y > 0).astype(int)
    assert estimator().n_blocks is None
    model = estimator(**(small_params | {"n_blocks": None}), arch_type=arch_type, num_emb_type=num_emb_type)
    model.fit(X, y)
    expected_depth = 2 if num_emb_type == "pwl" else 3
    assert model.n_blocks is None
    assert model.n_blocks_ == expected_depth
    assert len(model.net_.module_.backbone.blocks) == expected_depth
    assert model.predict(X[:5]).shape == (5,)
    assert clone(model).n_blocks is None
    restored = pickle.loads(pickle.dumps(model))
    assert restored.n_blocks_ == expected_depth
    np.testing.assert_array_equal(restored.predict(X[:5]), model.predict(X[:5]))

    model.set_params(n_blocks=4).fit(X, y)
    assert model.n_blocks_ == 4
    assert len(model.net_.module_.backbone.blocks) == 4
    model.set_params(n_blocks=None, num_emb_type="none" if num_emb_type == "pwl" else "pwl").fit(X, y)
    assert model.n_blocks_ == (3 if num_emb_type == "pwl" else 2)


@pytest.mark.parametrize("n_blocks", [None, 2])
def test_tuning_overrides_depth(data, small_params, n_blocks):
    X, y = data
    model = TabMRegressorMother(**(small_params | {"n_blocks": n_blocks}), num_emb_type="pwl")
    trial = FixedTrial(model.default_parameters() | {"n_blocks": 4})
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert suggested["n_blocks"] == 4
    assert trial.distributions["n_blocks"].low == 1
    assert trial.distributions["n_blocks"].high == 5
    assert (trial.distributions["lr"].low, trial.distributions["lr"].high, trial.distributions["lr"].log) == (
        3e-5,
        5e-3,
        True,
    )
    width = trial.distributions["d_block"]
    assert (width.low, width.high, width.step) == (64, 1024, 16)
    assert suggested["weight_decay"] == 0.0
    assert set(trial.distributions["weight_decay_disabled"].choices) == {True, False}
    positive = FixedTrial(model.default_parameters() | {"weight_decay_disabled": False, "weight_decay": 3e-4})
    assert model.get_hyperparameter_space(X, y, positive)["weight_decay"] == 3e-4
    decay = positive.distributions["weight_decay"]
    assert (decay.low, decay.high, decay.log) == (1e-4, 0.1, True)
    assert "k" not in trial.distributions
    embedding = trial.distributions["d_embedding"]
    assert (embedding.low, embedding.high, embedding.step) == (8, 32, 4)
    bins = trial.distributions["num_emb_n_bins"]
    assert (bins.low, bins.high, bins.log) == (2, 128, False)
    fitted = clone(model).set_params(**suggested).fit(X, y)
    assert fitted.n_blocks_ == 4
    assert model.n_blocks == n_blocks


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_tuning_searches_epochs_up_to_max_epochs(data, small_params, estimator):
    X, y = data
    model = estimator(**(small_params | {"max_epochs": 40}))
    assert model.default_parameters()["max_epochs"] == 40

    trial = FixedTrial(model.default_parameters() | {"max_epochs": 12})
    suggested = model.get_hyperparameter_space(X, y, trial)

    assert suggested["max_epochs"] == 12
    distribution = trial.distributions["max_epochs"]
    assert (distribution.low, distribution.high, distribution.log) == (10, 40, True)
    assert model.max_epochs == 40


@pytest.mark.parametrize("params", [{"max_epochs": 40, "tune_max_epochs": False}, {"max_epochs": 10}])
def test_fixed_or_short_epoch_budgets_are_not_tuned(data, small_params, params):
    X, y = data
    model = TabMRegressorMother(**(small_params | params))
    trial = FixedTrial(model.default_parameters())
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert "max_epochs" not in suggested
    assert "max_epochs" not in model.default_parameters()


def test_tune_max_epochs_must_be_boolean(data, small_params):
    X, y = data
    with pytest.raises(ValueError, match="tune_max_epochs must be a boolean"):
        TabMRegressorMother(**small_params, tune_max_epochs="yes").fit(X, y)


@pytest.mark.parametrize("num_emb_type", ["none", "pwl"])
def test_categorical_only_skips_numerical_embeddings(data, small_params, num_emb_type):
    X, y = data
    X = pd.DataFrame({"category": np.tile(["red", "green", "blue"], len(X) // 3)})
    model = TabMRegressorMother(
        **(small_params | {"n_blocks": None}),
        cat_features=["category"],
        num_emb_type=num_emb_type,
    ).fit(X, y)
    assert model.bins_ is None
    assert model.net_.module_.num_module is None
    assert model.n_blocks_ == 3
    assert np.isfinite(model.predict(X)).all()


def test_piecewise_embeddings_reject_unsupported_training_data(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, num_emb_type="pwl")
    with pytest.raises(ValueError, match="at least 3 training samples"):
        model.fit(X.iloc[:2], y[:2])
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_piecewise_encoding_with_unequal_bin_counts_accepts_any_batch_shape():
    # Three bins for the first feature and one for the second, so padding has to be masked out.
    encoding = PiecewiseLinearEncoding([torch.tensor([0.0, 1.0, 2.0, 3.0]), torch.tensor([0.0, 1.0])])
    x = torch.tensor([[0.5, 0.2], [2.5, 0.9], [1.5, 0.4], [3.0, 0.0], [0.0, 1.0], [1.0, 0.5]])
    expected = encoding(x)
    assert expected.shape == (6, 4)
    torch.testing.assert_close(encoding(x[0]), expected[0])
    torch.testing.assert_close(encoding(x.reshape(2, 3, 2)), expected.reshape(2, 3, 4))


def test_auto_embeddings_require_tuning(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, num_emb_type="auto")
    with pytest.raises(ValueError, match="only supported during MotherTuner"):
        model.fit(X, y)


@pytest.mark.parametrize("values, expected_std", [([1.0, 3.0], 1.0), ([2.0, 2.0], 0.0), ([2.0], 0.0)])
@pytest.mark.parametrize("as_frame", [False, True])
def test_regression_uncertainty_population_std_and_target_scale(
    data, small_params, monkeypatch, values, expected_std, as_frame
):
    X, y = data
    model = TabMRegressorMother(**small_params).fit(X, y)
    members = torch.tensor([[values], [values]], dtype=torch.float32).transpose(1, 2)
    calls = []

    def predict_members(X):
        calls.append(len(X))
        return members

    monkeypatch.setattr(model, "_member_predictions", predict_members)
    inputs = X.iloc[[4, 1]] if as_frame else X.iloc[[4, 1]].to_numpy()
    result = model.predict_uncertainty(inputs)
    assert calls == [2]
    expected_members = model.target_scaler_.inverse_transform(np.array(values)[:, None]).ravel()
    np.testing.assert_allclose(result["knowledge_uncertainty"], expected_std * model.target_scaler_.scale_[0])
    np.testing.assert_allclose(result["knowledge_uncertainty"], expected_members.std(ddof=0))
    np.testing.assert_allclose(result["mean_predictions"], expected_members.mean(), rtol=1e-6)
    np.testing.assert_array_equal(result["pred"], model.predict(inputs))
    assert result.index.tolist() == ([4, 1] if as_frame else [0, 1])
    assert result[["data_uncertainty", "total_uncertainty"]].isna().all().all()


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classification_labels_probabilities_and_serialization(data, small_params, n_classes):
    X, y = data
    labels = np.array(["low", "medium", "high"][:n_classes])
    targets = labels[np.arange(len(y)) % n_classes]
    model = TabMClassifierMother(**small_params).fit(X, targets)
    probabilities = model.predict_proba(X[:5])
    assert probabilities.shape == (5, n_classes)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_array_equal(model.predict(X[:5]), model.classes_[probabilities.argmax(axis=1)])
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict_proba(X[:5]), probabilities)
    result = model.predict_uncertainty(X[:5])
    assert all(f"proba_{i}" in result for i in range(n_classes))
    assert list(result.columns) == ["pred"] + [f"proba_{i}" for i in range(n_classes)] + [
        "mean_predictions",
        "knowledge_uncertainty",
        "data_uncertainty",
        "total_uncertainty",
    ]
    pd.testing.assert_index_equal(result.index, X[:5].index)
    np.testing.assert_array_equal(result["pred"], model.predict(X[:5]))
    np.testing.assert_allclose(result[[f"proba_{i}" for i in range(n_classes)]], probabilities)
    np.testing.assert_allclose(
        result["total_uncertainty"], result["data_uncertainty"] + result["knowledge_uncertainty"], atol=1e-12
    )
    terms = result[["knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]]
    assert np.isfinite(terms).all().all()
    assert (terms >= -1e-12).all().all()
    assert (terms <= np.log(n_classes) + 1e-6).all().all()
    optimization = model.predict_uncertainty(X[:5], uncertainty_for_opt=True)
    assert isinstance(optimization, np.ndarray)
    assert optimization.shape == (5,)
    np.testing.assert_allclose(optimization, result["knowledge_uncertainty"].to_numpy())


@pytest.mark.parametrize(
    "member_logits, expected",
    [
        ([[1000.0, -1000.0], [1000.0, -1000.0]], (0.0, 0.0, 0.0)),
        ([[1000.0, -1000.0], [-1000.0, 1000.0]], (np.log(2), 0.0, np.log(2))),
        ([[0.0, 0.0], [0.0, 0.0]], (0.0, np.log(2), np.log(2))),
        ([[0.0, 0.0]], (0.0, np.log(2), np.log(2))),
        (
            [[1000.0, -1000.0, -1000.0], [-1000.0, 1000.0, -1000.0], [-1000.0, -1000.0, 1000.0]],
            (np.log(3), 0.0, np.log(3)),
        ),
    ],
)
def test_entropy_decomposition_known_cases(data, small_params, monkeypatch, member_logits, expected):
    X, _ = data
    logits = torch.tensor([member_logits])
    n_classes = logits.shape[-1]
    model = TabMClassifierMother(**small_params).fit(X, np.arange(len(X)) % n_classes)
    calls = []

    def predict_members(X):
        calls.append(len(X))
        return logits

    monkeypatch.setattr(model, "_member_predictions", predict_members)
    result = model.predict_uncertainty(X.iloc[[3]])
    assert calls == [1]
    actual = result[["knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]].to_numpy()[0]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert result["mean_predictions"].isna().all()
    assert result.index.tolist() == [3]
    array_result = model.predict_uncertainty(X.iloc[[3]].to_numpy())
    assert array_result.index.tolist() == [0]


@pytest.mark.parametrize("integer_categories", [False, True])
@pytest.mark.parametrize("categorical_only", [False, True])
def test_declared_categories_and_unseen_values(data, small_params, integer_categories, categorical_only):
    X, y = data
    categories = [0, 1, 2] if integer_categories else ["red", "green", "blue"]
    X["category"] = np.tile(categories, len(X) // 3)
    if categorical_only:
        X = X[["category"]]
    model = TabMRegressorMother(**small_params, cat_features=["category"]).fit(X, y)
    unseen = X.iloc[:5].copy()
    unseen["category"] = 100 if integer_categories else "unseen"
    assert model.cat_cardinalities_ == [3]
    assert model.predict(unseen).shape == (5,)
    assert np.isfinite(model.predict(unseen)).all()
    assert list(model.encoder_.categories_[0]) == sorted(categories)


def test_categorical_indices_for_arrays(data, small_params):
    X, y = data
    X["category"] = np.tile([1, 2, 3], len(X) // 3)
    model = TabMRegressorMother(**small_params, cat_features=[3]).fit(X.to_numpy(), y)
    assert model.numeric_indices_ == [0, 1, 2]
    assert model.predict(X.to_numpy()[:5]).shape == (5,)


def test_ensemble_loss_trains_each_member():
    predictions = torch.tensor([[[0.0], [2.0]], [[1.0], [3.0]]], requires_grad=True)
    targets = torch.tensor([[1.0], [2.0]])
    loss = EnsembleLoss(classification=False)(predictions, targets)
    assert loss.item() == pytest.approx(1.0)
    assert nn.functional.mse_loss(predictions.mean(dim=1), targets).item() == 0
    loss.backward()
    assert (predictions.grad != 0).all()

    logits = torch.tensor([[[2.0, -1.0], [-1.0, 2.0]], [[0.0, 1.0], [1.0, 0.0]]])
    labels = torch.tensor([0, 1])
    expected = torch.stack([nn.functional.cross_entropy(logits[:, i], labels) for i in range(2)]).mean()
    torch.testing.assert_close(EnsembleLoss(classification=True)(logits, labels), expected)


@pytest.mark.parametrize("classification", [False, True])
def test_masked_multitarget_loss_and_gradients(classification):
    predictions = torch.tensor(
        [[[0.2, 1.0, 2.0], [0.8, 2.0, 3.0]], [[0.3, 3.0, 4.0], [0.7, 4.0, 5.0]]],
        requires_grad=True,
    )
    targets = torch.tensor([[1.0, 0.0, float("nan")], [0.0, float("nan"), float("nan")]])
    loss = EnsembleLoss(classification=classification, multitarget=True)(predictions, targets)
    task_losses = []
    for task in range(2):
        observed = targets[:, task].isfinite()
        expected_targets = targets[observed, task, None].expand(-1, 2)
        if classification:
            task_losses.append(
                nn.functional.binary_cross_entropy_with_logits(predictions[observed, :, task], expected_targets)
            )
        else:
            task_losses.append(nn.functional.mse_loss(predictions[observed, :, task], expected_targets))
    torch.testing.assert_close(loss, torch.stack(task_losses).mean())
    loss.backward()
    assert predictions.grad.isfinite().all()
    assert (predictions.grad[:, :, 2] == 0).all()
    assert (predictions.grad[1, :, 1] == 0).all()
    assert (predictions.grad[:, :, 0] != 0).all()
    with pytest.raises(ValueError, match="at least one observed"):
        EnsembleLoss(classification=classification, multitarget=True)(predictions, torch.full((2, 3), float("nan")))


def test_alternative_losses_match_reference_formulas():
    log_mean = torch.tensor([[[0.5], [-0.2]], [[1.0], [0.1]]])
    targets = torch.tensor([[2.0], [0.0]])
    power = 1.3
    expanded = targets.unsqueeze(1).expand_as(log_mean)
    expected = (
        -expanded * torch.exp((1 - power) * log_mean) / (1 - power) + torch.exp((2 - power) * log_mean) / (2 - power)
    ).mean()
    loss = EnsembleLoss(classification=False, loss="tweedie", tweedie_variance_power=power)(log_mean, targets)
    torch.testing.assert_close(loss, expected)

    logits = torch.tensor([[[2.0, -1.0], [-1.0, 2.0]], [[0.0, 1.0], [1.0, 0.0]]])
    labels = torch.tensor([0, 1])
    focal = EnsembleLoss(classification=True, loss="focal", focal_alpha=0.5, focal_gamma=0.0)(logits, labels)
    cross_entropy = EnsembleLoss(classification=True)(logits, labels)
    torch.testing.assert_close(focal, 0.5 * cross_entropy)
    sharper = EnsembleLoss(classification=True, loss="focal", focal_alpha=0.5, focal_gamma=2.0)(logits, labels)
    assert sharper < focal

    binary_logits = logits[..., :1]
    binary_targets = torch.tensor([[1.0], [0.0]])
    focal = EnsembleLoss(classification=True, multitarget=True, loss="focal", focal_alpha=0.5, focal_gamma=0.0)
    cross_entropy = EnsembleLoss(classification=True, multitarget=True)
    torch.testing.assert_close(focal(binary_logits, binary_targets), 0.5 * cross_entropy(binary_logits, binary_targets))


@pytest.mark.parametrize("multitarget", [False, True])
def test_focal_loss_gradients_finite_for_small_gamma(multitarget):
    # Confidently correct samples have p_t == 1, where d/dx x^gamma is infinite for gamma < 1.
    if multitarget:
        logits = torch.tensor([[[60.0]], [[-60.0]]], requires_grad=True)
        targets = torch.tensor([[1.0], [0.0]])
    else:
        logits = torch.tensor([[[-60.0, 60.0]], [[60.0, -60.0]]], requires_grad=True)
        targets = torch.tensor([1, 0])
    loss = EnsembleLoss(classification=True, multitarget=multitarget, loss="focal", focal_alpha=0.9, focal_gamma=0.5)
    loss(logits, targets).backward()
    assert torch.isfinite(logits.grad).all()


def test_tweedie_gradients_finite_for_zero_and_missing_targets():
    # exp(0.5 * 300) overflows float32: an observed zero target with a very negative log-mean
    # hits it in the target term, and a missing label with a large log-mean in the mean term.
    log_means = torch.tensor([[[-300.0, 0.5]], [[300.0, 0.2]]], requires_grad=True)
    targets = torch.tensor([[0.0, 1.0], [float("nan"), 2.0]])
    loss = EnsembleLoss(classification=False, multitarget=True, loss="tweedie", tweedie_variance_power=1.5)
    value = loss(log_means, targets)
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(log_means.grad).all()
    assert log_means.grad[1, 0, 0] == 0


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("arch_type", ["tabm", "tabm-mini"])
def test_multitarget_missing_labels(data, small_params, estimator, as_frame, arch_type, caplog):
    X, y = data
    targets = np.column_stack([y.astype(np.float64) + 1e8, y * 100])
    if estimator is TabMClassifierMother:
        targets = np.column_stack([(y > 0).astype(float), (y > np.median(y)).astype(float)])
    targets[::3, 0] = np.nan
    targets[1::3, 1] = np.nan
    targets[-1] = np.nan
    input_targets = pd.DataFrame(targets, columns=["task_a", "task_b"]) if as_frame else targets
    model = estimator(
        **small_params, target_type="multi_target", num_emb_type="pwl", arch_type=arch_type, quantile_transform=False
    ).fit(X, input_targets)
    assert "no observed target labels" in caplog.text
    observed_rows = np.isfinite(targets).any(axis=1)
    np.testing.assert_allclose(model.scaler_.mean_, X.loc[observed_rows].mean(), atol=1e-12)
    predictions = model.predict(X)
    assert predictions.shape == targets.shape
    assert np.isfinite(predictions).all()
    assert np.isfinite(model.score(X, input_targets))
    assert model.net_.module_.output.weight.shape[-1] == 2
    assert np.isfinite(model.net_.history[-1]["train_loss"])
    cloned = clone(model)
    assert cloned.get_params() == model.get_params()
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), predictions)
    result = model.predict_uncertainty(X)
    pd.testing.assert_index_equal(result.index, X.index)
    for task in range(2):
        np.testing.assert_array_equal(result[f"target_{task}_pred"], predictions[:, task])
        assert np.isfinite(result[f"target_{task}_knowledge_uncertainty"]).all()
    optimization = model.predict_uncertainty(X, uncertainty_for_opt=True)
    assert isinstance(optimization, np.ndarray)
    assert optimization.shape == (len(X),)
    per_task = result[[f"target_{task}_knowledge_uncertainty" for task in range(2)]]
    np.testing.assert_allclose(optimization, per_task.max(axis=1).to_numpy())
    if estimator is TabMRegressorMother:
        # The first task has a 1e8 offset, where one float64 step is about 1.5e-8, so an absolute tolerance below
        # that demands bit-identical sums. A few steps of relative tolerance still catches any loss of precision.
        np.testing.assert_allclose(model.target_scaler_.mean_, np.nanmean(targets, axis=0), rtol=1e-15, atol=0)
        np.testing.assert_allclose(model.target_scaler_.scale_, np.nanstd(targets, axis=0), atol=1e-7)
        assert predictions.dtype == np.float64
        for task in range(2):
            assert result[f"target_{task}_data_uncertainty"].isna().all()
    else:
        probabilities = model.predict_proba(X)
        assert isinstance(probabilities, list)
        assert len(probabilities) == 2
        assert len(model.classes_) == 2
        for task in range(2):
            assert probabilities[task].shape == (len(X), 2)
            np.testing.assert_allclose(probabilities[task].sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(
                predictions[:, task], model.classes_[task][probabilities[task].argmax(axis=1)]
            )
            np.testing.assert_allclose(
                result[f"target_{task}_total_uncertainty"],
                result[f"target_{task}_knowledge_uncertainty"] + result[f"target_{task}_data_uncertainty"],
                atol=1e-12,
            )
    # Refit with another target layout must not retain task-specific state.
    single_targets = (y > 0).astype(int) if estimator is TabMClassifierMother else y
    model.set_params(target_type="single_target").fit(X, single_targets)
    assert model.predict(X).shape == (len(X),)


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_single_target_missing_labels(data, small_params, estimator):
    X, y = data
    targets = y.astype(np.float64) if estimator is TabMRegressorMother else (y > 0).astype(float)
    targets[::3] = np.nan
    model = estimator(**small_params).fit(X, targets)
    assert model.predict(X).shape == (len(X),)
    assert np.isfinite(model.score(X, targets))
    assert np.isfinite(model.net_.history[-1]["train_loss"])


def test_missing_multiclass_labels_and_masked_loss(data, small_params):
    X, y = data
    targets = (np.arange(len(y)) % 3).astype(float)
    targets[::4] = np.nan
    model = TabMClassifierMother(**small_params).fit(X, targets)
    assert model.predict_proba(X).shape == (len(X), 3)
    assert np.isfinite(model.score(X, targets))
    logits = torch.tensor([[[2.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]], requires_grad=True)
    loss = EnsembleLoss(classification=True)(logits, torch.tensor([0, -1]))
    torch.testing.assert_close(loss, nn.functional.cross_entropy(logits[0], torch.tensor([0, 0])))
    loss.backward()
    assert (logits.grad[1] == 0).all()


@pytest.mark.parametrize("labels", [np.array(["a", "b", "c"]), np.array([0, 1, 2])])
def test_classification_score_with_unseen_labels(data, small_params, labels):
    X, y = data
    model = TabMClassifierMother(**small_params).fit(X, labels[(y > 0).astype(int)])
    predictions = model.predict(X)
    targets = pd.Series(predictions).astype(object)
    targets.iloc[0] = labels[2]
    targets.iloc[1] = None
    weights = np.arange(1, len(X) + 1)
    expected = weights[2:].sum() / (weights[0] + weights[2:].sum())
    assert model.score(X, targets, sample_weight=weights) == pytest.approx(expected)


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_multitarget_one_column_shapes(data, small_params, estimator):
    X, y = data
    targets = y[:, None] if estimator is TabMRegressorMother else (y[:, None] > 0).astype(float)
    model = estimator(**small_params, target_type="multi_target").fit(X, targets)
    assert model.predict(X).shape == (len(X), 1)
    optimization = model.predict_uncertainty(X, uncertainty_for_opt=True)
    assert isinstance(optimization, np.ndarray)
    assert optimization.shape == (len(X),)
    if estimator is TabMClassifierMother:
        probabilities = model.predict_proba(X)
        assert isinstance(probabilities, list)
        assert len(probabilities) == 1
        assert probabilities[0].shape == (len(X), 2)


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("as_frame", [True, False])
def test_multitarget_one_task_cv_and_tuning(data, small_params, estimator, as_frame):
    X, y = data
    targets = y.astype(float) if estimator is TabMRegressorMother else (y > 0).astype(float)
    targets[::4] = np.nan
    labels = pd.DataFrame({"task": targets}) if as_frame else pd.Series(targets, name="task")
    model = estimator(**small_params, target_type="multi_target")
    result = mother_cv(model, X=X, y=labels, cv=KFold(2))
    assert len(result) == len(X)
    assert result["pred_target_0_pred"].notna().all()
    pipeline = PipelineWithHyperparameterRooting([("model", model)])
    tuner = MotherTuner(
        scorer=lambda fitted, features, values: fitted.score(features, values),
        n_trials_optuna=1,
        n_startup_trials=1,
    )
    fitted = tuner.optimize(pipeline, X, labels, cross_validation=KFold(2))
    assert fitted.predict(X).shape == (len(X), 1)
    assert np.isfinite(fitted.score(X, labels))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_multitarget_cuda_missing_labels(data, small_params, estimator):
    X, y = data
    targets = np.column_stack([y, -y]).astype(np.float64)
    if estimator is TabMClassifierMother:
        targets = (targets > 0).astype(float)
    targets[::3, 0] = np.nan
    targets[1::3, 1] = np.nan
    state = torch.cuda.get_rng_state().clone()
    model = estimator(**small_params, target_type="multi_target", device="cuda").fit(X, targets)
    assert model.predict(X).shape == targets.shape
    assert np.isfinite(model.score(X, targets))
    torch.testing.assert_close(torch.cuda.get_rng_state(), state)


def test_multitarget_string_labels_and_nullable_targets(data, small_params):
    X, y = data
    targets = pd.DataFrame(
        {
            "first": pd.Series(np.where(y > 0, "yes", "no"), dtype="string"),
            "second": pd.Series((y > np.median(y)).astype(int), dtype="Int64"),
        }
    )
    targets.iloc[::3, 0] = pd.NA
    targets.iloc[1::3, 1] = pd.NA
    model = TabMClassifierMother(**small_params, target_type="multi_target").fit(X, targets)
    predictions = model.predict(X)
    assert set(predictions[:, 0]) <= {"yes", "no"}
    assert set(predictions[:, 1]) <= {0, 1}
    assert np.isfinite(model.score(X, targets))
    regression_targets = pd.DataFrame({"a": pd.Series(y, dtype="Float64"), "b": y * 2})
    regression_targets.iloc[::3, 0] = pd.NA
    regressor = TabMRegressorMother(**small_params, target_type="multi_target").fit(X, regression_targets)
    assert np.isfinite(regressor.predict(X)).all()


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_multitarget_invalid_labels(data, small_params, estimator):
    X, y = data
    model = estimator(**small_params, target_type="multi_target")
    with pytest.raises(ValueError, match="2D"):
        model.fit(X, np.zeros((len(X), 1, 1)))
    with pytest.raises(ValueError, match="observed"):
        model.fit(X, np.column_stack([y, np.full(len(y), np.nan)]))
    targets = np.column_stack([(y > 0).astype(float), (y > 0).astype(float)])
    targets[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        model.fit(X, targets)
    if estimator is TabMClassifierMother:
        with pytest.raises(ValueError, match="only binary"):
            model.fit(X, np.column_stack([np.arange(len(y)) % 3, np.arange(len(y)) % 2]))
        with pytest.raises(ValueError, match="at least two classes"):
            model.fit(X, np.column_stack([np.zeros(len(y)), np.arange(len(y)) % 2]))


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_multitarget_settings_cv_and_tuning(data, small_params, estimator):
    X, y = data
    targets = np.column_stack([y, y * 2]).astype(np.float64)
    if estimator is TabMClassifierMother:
        targets = (targets > 0).astype(float)
    targets[::4, 0] = np.nan
    targets[1::4, 1] = np.nan
    targets = pd.DataFrame(targets, columns=["a", "b"])
    settings = MotherSettings.create()
    settings.model.algorithm = "tabm"
    settings.model.model_type = "regression" if estimator is TabMRegressorMother else "classification_binary"
    settings.model.target_type = "multi_target"
    settings.model.parameters = small_params
    model = get_model(settings)
    assert isinstance(model, estimator)
    assert model.target_type == "multi_target"
    assert model.__sklearn_tags__().target_tags.multi_output
    scores = cross_val_score(model, X, targets, cv=KFold(2))
    assert np.isfinite(scores).all()
    result = mother_cv(model, X=X, y=targets, cv=KFold(2))
    assert len(result) == len(X)
    for task in range(2):
        assert result[f"pred_target_{task}_pred"].notna().all()
        assert result[f"pred_target_{task}_knowledge_uncertainty"].notna().all()
    pipeline = PipelineWithHyperparameterRooting([("model", model)])
    tuner = MotherTuner(
        scorer=lambda fitted, features, labels: fitted.score(features, labels),
        n_trials_optuna=1,
        n_startup_trials=1,
    )
    fitted = tuner.optimize(pipeline, X, targets, cross_validation=KFold(2))
    assert fitted.predict(X[:5]).shape == (5, 2)
    assert np.isfinite(fitted.score(X, targets))
    settings.model.model_type = "classification_multiclass"
    with pytest.raises(ValueError, match="only binary"):
        get_model(settings)


@pytest.mark.parametrize("feature_setting", ["text_features", "embedding_features"])
def test_get_model_rejects_catboost_only_feature_settings(feature_setting):
    settings = MotherSettings.create()
    settings.model.algorithm = "tabm"
    settings.model.model_type = "regression"
    setattr(settings.model, feature_setting, ["column"])
    with pytest.raises(ValueError, match=f"does not support {feature_setting}"):
        get_model(settings)


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_multitarget_learning_with_missing_labels(data, estimator):
    X, y = data
    targets = np.column_stack([y, -y]).astype(np.float64)
    if estimator is TabMClassifierMother:
        targets = (targets > 0).astype(float)
    targets[::3, 0] = np.nan
    targets[1::3, 1] = np.nan
    model = estimator(
        target_type="multi_target",
        n_blocks=1,
        d_block=32,
        k=4,
        max_epochs=50,
        batch_size=60,
        lr=0.03,
        dropout=0,
    ).fit(X, targets)
    assert model.score(X, targets) > 0.8
    assert model.net_.history[-1]["train_loss"] < model.net_.history[0]["train_loss"]


def test_multitarget_uncertainty_known_predictions(data, small_params, monkeypatch):
    X, y = data
    targets = np.column_stack([y, y * 100 + 1e8])
    model = TabMRegressorMother(**small_params, target_type="multi_target").fit(X, targets)
    members = torch.tensor([[[1.0, -2.0], [3.0, 2.0]]], dtype=torch.float32)
    monkeypatch.setattr(model, "_member_predictions", lambda inputs: members)
    result = model.predict_uncertainty(X.iloc[:1])
    expected = model.target_scaler_.inverse_transform(np.array([[2.0, 0.0]]))
    for task, spread in enumerate([1.0, 2.0]):
        assert result[f"target_{task}_pred"].iloc[0] == pytest.approx(expected[0, task])
        assert result[f"target_{task}_knowledge_uncertainty"].iloc[0] == pytest.approx(
            spread * model.target_scaler_.scale_[task]
        )
    expected_score = max(spread * model.target_scaler_.scale_[task] for task, spread in enumerate([1.0, 2.0]))
    np.testing.assert_allclose(model.predict_uncertainty(X.iloc[:1], uncertainty_for_opt=True), [expected_score])
    classifier = TabMClassifierMother(**small_params, target_type="multi_target").fit(X, (targets > targets.mean(0)))
    logits = torch.tensor([[[10.0, 0.0], [-10.0, 0.0]]])
    monkeypatch.setattr(classifier, "_member_predictions", lambda inputs: logits)
    result = classifier.predict_uncertainty(X.iloc[:1])
    assert result["target_0_knowledge_uncertainty"].iloc[0] > 0.69
    assert result["target_0_data_uncertainty"].iloc[0] < 0.001
    assert result["target_1_knowledge_uncertainty"].iloc[0] == pytest.approx(0)
    assert result["target_1_data_uncertainty"].iloc[0] == pytest.approx(np.log(2))
    np.testing.assert_allclose(
        classifier.predict_uncertainty(X.iloc[:1], uncertainty_for_opt=True),
        [result["target_0_knowledge_uncertainty"].iloc[0]],
    )


def test_prediction_aggregation(data, small_params, monkeypatch):
    X, y = data
    classifier = TabMClassifierMother(**small_params).fit(X, (y > 0).astype(int))
    logits = torch.tensor([[[4.0, 0.0], [0.0, 1.0]]])
    monkeypatch.setattr(classifier, "_member_predictions", lambda X: logits)
    expected = logits.softmax(dim=-1).mean(dim=1).numpy()
    np.testing.assert_allclose(classifier.predict_proba(X[:1]), expected)
    assert not np.allclose(expected, logits.mean(dim=1).softmax(dim=-1).numpy())

    regressor = TabMRegressorMother(**small_params).fit(X, y)
    members = torch.tensor([[[1.0], [3.0]]])
    monkeypatch.setattr(regressor, "_member_predictions", lambda X: members)
    expected_regression = regressor.target_scaler_.inverse_transform([[2.0]]).ravel()
    np.testing.assert_allclose(regressor.predict(X[:1]), expected_regression)


@pytest.mark.parametrize("arch_type", ["tabm", "tabm-mini"])
def test_training_learns_and_is_reproducible(data, arch_type):
    X, y = data
    params = dict(n_blocks=1, d_block=16, k=4, max_epochs=25, batch_size=60, lr=0.03, dropout=0, arch_type=arch_type)
    state = torch.random.get_rng_state().clone()
    first = TabMRegressorMother(**params).fit(X, y)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    second = TabMRegressorMother(**params).fit(X, y)
    np.testing.assert_allclose(first.predict(X), second.predict(X))
    assert first.score(X, y) > 0.8
    assert first.net_.history[-1]["train_loss"] < first.net_.history[0]["train_loss"]
    classifier = TabMClassifierMother(**params).fit(X, np.where(y > 0, "yes", "no"))
    assert accuracy_score(np.where(y > 0, "yes", "no"), classifier.predict(X)) > 0.85


def test_threaded_fits_match_sequential_fits(data):
    # Seeded fits reset torch's process-global generators, so threaded fits must not interleave.
    X, y = data
    params = dict(n_blocks=1, d_block=16, k=4, max_epochs=3, batch_size=16, dropout=0.1)
    seeds = [0, 1, 2, 3]
    expected = [TabMRegressorMother(**params, random_state=seed).fit(X, y).predict(X) for seed in seeds]
    state = torch.random.get_rng_state().clone()
    with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
        models = list(pool.map(lambda seed: TabMRegressorMother(**params, random_state=seed).fit(X, y), seeds))
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    for model, predictions in zip(models, expected):
        np.testing.assert_allclose(model.predict(X), predictions)


def test_optimizer_weight_decay_groups(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, weight_decay=0.1).fit(X, y)
    groups = model.net_.optimizer_.param_groups
    assert [group["weight_decay"] for group in groups] == [0.1, 0.0]
    bias_ids = {id(p) for name, p in model.net_.module_.named_parameters() if name.endswith("bias")}
    assert bias_ids <= {id(p) for p in groups[1]["params"]}
    all_params = [id(p) for group in groups for p in group["params"]]
    assert len(all_params) == len(set(all_params))


@pytest.mark.parametrize("model_type", ["regression", "classification_binary", "classification_multiclass"])
def test_registry_and_settings_builder(small_params, model_type):
    settings = MotherSettings.create()
    settings.model.algorithm = "tabm"
    settings.model.model_type = model_type
    settings.model.parameters = small_params | {"num_emb_type": "pwl", "d_embedding": 8, "num_emb_n_bins": 12}
    estimator = get_model(settings)
    expected = TabMRegressorMother if model_type == "regression" else TabMClassifierMother
    assert isinstance(estimator, expected)
    assert ml.get_model_class_by_algorithm_and_type("tabm", model_type) is expected
    assert estimator.get_params()["k"] == 4
    assert estimator.model_type == model_type
    assert estimator.num_emb_type == "pwl"
    assert estimator.d_embedding == 8
    assert estimator.num_emb_n_bins == 12


def test_model_type_validation(data, small_params):
    X, y = data
    assert TabMRegressorMother(**small_params, model_type="regression").fit(X, y).model_type == "regression"
    with pytest.raises(ValueError, match="model_type for TabMRegressorMother"):
        TabMRegressorMother(**small_params, model_type="classification_binary").fit(X, y)
    with pytest.raises(ValueError, match="model_type for TabMClassifierMother"):
        TabMClassifierMother(**small_params, model_type="regression").fit(X, (y > 0).astype(int))
    multiclass = np.arange(len(X)) % 3
    with pytest.raises(ValueError, match="requires two classes"):
        TabMClassifierMother(**small_params, model_type="classification_binary").fit(X, multiclass)
    TabMClassifierMother(**small_params, model_type="classification_multiclass").fit(X, multiclass)
    with pytest.raises(ValueError, match="only binary"):
        TabMClassifierMother(**small_params, model_type="classification_multiclass", target_type="multi_target").fit(
            X, np.column_stack([y > 0, y > 1])
        )


@pytest.mark.parametrize("num_emb_type", ["none", "pwl", "auto"])
def test_pipeline_cross_validation_and_tuning_contract(data, small_params, num_emb_type):
    X, y = data
    model = TabMRegressorMother(**small_params, num_emb_type=num_emb_type)
    pipeline = PipelineWithHyperparameterRooting([("scale", StandardScaler()), ("model", model)])
    trial = FixedTrial({"model__" + name: value for name, value in model.default_parameters().items()})
    suggested = pipeline.get_hyperparameter_space(X, y, trial)
    assert suggested == _resolved_weight_decay(pipeline.default_parameters())
    assert clone(pipeline).set_params(**suggested).get_params()["model__k"] == small_params["k"]
    if num_emb_type == "pwl":
        assert {"model__d_embedding", "model__num_emb_n_bins"} <= suggested.keys()
        assert "model__num_emb_type" not in suggested
    elif num_emb_type == "auto":
        assert suggested["model__num_emb_type"] == "pwl"
        assert {"model__d_embedding", "model__num_emb_n_bins"} <= suggested.keys()
    else:
        assert {"model__d_embedding", "model__num_emb_n_bins", "model__num_emb_type"}.isdisjoint(suggested)
    cv_model = clone(model).set_params(num_emb_type="pwl") if num_emb_type == "auto" else model
    scores = cross_val_score(Pipeline([("model", cv_model)]), X, y, cv=2, scoring="neg_mean_squared_error")
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_embedding_tuning_ranges_and_nondefault_values(data, small_params, estimator):
    X, y = data
    if estimator is TabMClassifierMother:
        y = (y > 0).astype(int)
    model = estimator(**small_params, num_emb_type="pwl")
    values = model.default_parameters() | {"d_embedding": 12, "num_emb_n_bins": 13}
    trial = FixedTrial(values)
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert suggested == _resolved_weight_decay(values)
    embedding = trial.distributions["d_embedding"]
    assert (embedding.low, embedding.high, embedding.step) == (8, 32, 4)
    bins = trial.distributions["num_emb_n_bins"]
    assert (bins.low, bins.high, bins.log) == (2, 128, False)
    fitted = clone(model).set_params(**suggested).fit(X, y)
    assert fitted.net_.module_.num_module(torch.zeros(2, 3)).shape == (2, 3, 12)
    assert all(len(edges) <= 14 for edges in fitted.bins_)
    assert fitted.predict(X[:5]).shape == (5,)


@pytest.mark.parametrize(
    "embedding_type, extra_params, expected_module",
    [
        ("linear", {}, "LinearEmbeddings"),
        ("linear_relu", {}, "LinearReLUEmbeddings"),
        (
            "periodic",
            {
                "num_emb_n_frequencies": 12,
                "num_emb_frequency_init_scale": 0.02,
                "num_emb_activation": False,
            },
            "PeriodicEmbeddings",
        ),
        ("pwl", {"num_emb_n_bins": 12}, "PiecewiseLinearEmbeddings"),
    ],
)
def test_auto_embedding_type_tuning(data, small_params, embedding_type, extra_params, expected_module):
    X, y = data
    model = TabMRegressorMother(**small_params, num_emb_type="auto")
    values = _base_values(model)
    values.update({"num_emb_type": embedding_type, "d_embedding": 12} | extra_params)

    trial = FixedTrial(values)
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert suggested["num_emb_type"] == embedding_type
    assert suggested["d_embedding"] == 12
    assert trial.distributions["num_emb_type"].choices == ("none", "linear", "linear_relu", "periodic", "pwl")
    fitted = clone(model).set_params(**suggested).fit(X, y)
    assert fitted.net_.module_.num_module.__class__.__name__ == expected_module
    assert fitted.predict(X[:5]).shape == (5,)

    if embedding_type == "periodic":
        assert suggested["num_emb_n_frequencies"] == 12
        assert suggested["num_emb_frequency_init_scale"] == 0.02
        assert suggested["num_emb_activation"] is False
        assert trial.distributions["num_emb_n_frequencies"].log
        assert trial.distributions["num_emb_frequency_init_scale"].log
    elif embedding_type == "pwl":
        assert suggested["num_emb_n_bins"] == 12
    else:
        assert "num_emb_n_bins" not in suggested


def test_auto_embedding_tuning_can_select_none(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, num_emb_type="auto")
    trial = FixedTrial(_base_values(model) | {"num_emb_type": "none"})
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert suggested["num_emb_type"] == "none"
    assert {"d_embedding", "num_emb_n_bins", "num_emb_n_frequencies"}.isdisjoint(suggested)
    fitted = clone(model).set_params(**suggested).fit(X, y)
    assert fitted.net_.module_.num_module is None
    assert fitted.predict(X[:5]).shape == (5,)


def _resolved_weight_decay(params):
    """Turn the search switch into the weight decay passed to the estimator."""
    resolved = dict(params)
    disabled_keys = [
        key for key in resolved if key == "weight_decay_disabled" or key.endswith("__weight_decay_disabled")
    ]
    if not disabled_keys:
        return resolved
    disabled = resolved.pop(disabled_keys[0])
    if disabled:
        key = disabled_keys[0]
        prefix = "" if key == "weight_decay_disabled" else key[: -len("weight_decay_disabled")]
        resolved[prefix + "weight_decay"] = 0.0
    return resolved


def _base_values(model):
    defaults = model.default_parameters()
    values = {name: defaults[name] for name in ("lr", "n_blocks", "d_block", "dropout", "weight_decay_disabled")}
    if not defaults["weight_decay_disabled"]:
        values["weight_decay"] = defaults["weight_decay"]
    return values


@pytest.mark.parametrize("target_type", ["single_target", "multi_target"])
def test_loss_tuning_selects_tweedie(data, small_params, target_type):
    X, y = data
    y = np.exp(y / 2)
    if target_type == "multi_target":
        y = np.column_stack([y, 2 * y])
        y[::4, 1] = np.nan
    model = TabMRegressorMother(**small_params, target_type=target_type, tune_loss_function=True)
    assert model.default_parameters()["loss_function"] == "mse"
    trial = FixedTrial(_base_values(model) | {"loss_function": "tweedie", "tweedie_variance_power": 1.4})
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert trial.distributions["loss_function"].choices == ("mse", "logcosh", "huber", "tweedie")
    assert suggested["tweedie_variance_power"] == 1.4
    fitted = clone(model).set_params(**suggested).fit(X, y)
    assert fitted.net_.criterion_.loss == "tweedie"
    predictions = fitted.predict(X[:5])
    assert (predictions > 0).all()
    result = fitted.predict_uncertainty(X[:5])
    prefix = "" if target_type == "single_target" else "target_0_"
    np.testing.assert_allclose(result[prefix + "pred"], predictions if predictions.ndim == 1 else predictions[:, 0])
    assert (result[prefix + "knowledge_uncertainty"] >= 0).all()


def test_tweedie_requires_nonnegative_targets(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, tune_loss_function=True)
    trial = FixedTrial(_base_values(model) | {"loss_function": "mse"})
    model.get_hyperparameter_space(X, y, trial)
    assert trial.distributions["loss_function"].choices == ("mse", "logcosh", "huber")
    with pytest.raises(ValueError, match="nonnegative"):
        TabMRegressorMother(**small_params, loss_function="tweedie").fit(X, y)
    with pytest.raises(ValueError, match="loss_function for TabMRegressorMother"):
        TabMRegressorMother(**small_params, loss_function="auto").fit(X, y)
    with pytest.raises(ValueError, match="loss_function for TabMRegressorMother"):
        TabMRegressorMother(**small_params, loss_function="focal").fit(X, y)
    with pytest.raises(ValueError, match="tweedie_variance_power"):
        TabMRegressorMother(**small_params, tweedie_variance_power=2.0).fit(X, y)
    with pytest.raises(ValueError, match="huber_delta"):
        TabMRegressorMother(**small_params, huber_delta=0.0).fit(X, y)


@pytest.mark.parametrize("target_type", ["single_target", "multi_target"])
def test_loss_tuning_selects_focal(data, small_params, target_type):
    X, y = data
    labels = (y > 0).astype(int)
    if target_type == "multi_target":
        labels = np.column_stack([labels, (X["c"] > 0).astype(int)])
    model = TabMClassifierMother(**small_params, target_type=target_type, tune_loss_function=True)
    assert model.default_parameters()["loss_function"] == "cross_entropy"
    values = {"loss_function": "focal", "focal_gamma": 1.5, "focal_alpha_strength": -0.3}
    trial = FixedTrial(_base_values(model) | values)
    suggested = model.get_hyperparameter_space(X, labels, trial)
    assert trial.distributions["loss_function"].choices == ("cross_entropy", "focal")
    assert {name: suggested[name] for name in values} == values
    assert "focal_alpha" not in trial.distributions
    assert suggested["auto_class_weights"] == "None"
    fitted = clone(model).set_params(**suggested).fit(X, labels)
    assert fitted.net_.criterion_.loss == "focal"
    assert fitted.predict(X[:5]).shape == labels[:5].shape


def test_focal_loss_with_three_binary_tasks(data, small_params):
    X, y = data
    labels = np.column_stack([(y > 0), (X["a"] > 0), (X["c"] > 0)]).astype(float)
    labels[::5, 2] = np.nan
    model = TabMClassifierMother(**small_params, target_type="multi_target", tune_loss_function=True)
    trial = FixedTrial(
        _base_values(model) | {"loss_function": "focal", "focal_gamma": 2.0, "focal_alpha_strength": 0.5}
    )
    suggested = model.get_hyperparameter_space(X, labels, trial)
    assert trial.distributions["loss_function"].choices == ("cross_entropy", "focal")
    fitted = clone(model).set_params(**suggested).fit(X, labels)
    assert fitted.net_.criterion_.loss == "focal"
    assert fitted.predict(X[:5]).shape == (5, 3)
    explicit = TabMClassifierMother(**small_params, target_type="multi_target", loss_function="focal").fit(X, labels)
    assert explicit.predict_proba(X[:5])[2].shape == (5, 2)


def test_inverse_frequency_alpha_matches_focal_paper():
    # Lin et al. (2017): alpha by inverse class frequency gives the negative-class fraction.
    assert inverse_frequency_alpha(np.array([1, 0, 0, 0, -1])) == 0.75
    labels = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, np.nan], [0.0, 1.0]])
    np.testing.assert_allclose(inverse_frequency_alpha(labels), [0.75, 1 / 3])


def test_focal_alpha_from_strength():
    labels = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, np.nan], [0.0, 1.0]])
    np.testing.assert_allclose(focal_alpha_from_strength(labels, 1.0), [0.75, 1 / 3])
    np.testing.assert_allclose(focal_alpha_from_strength(labels, 0.0), [0.5, 0.5])
    np.testing.assert_allclose(focal_alpha_from_strength(labels, -0.5), [0.375, 7 / 12])


@pytest.mark.parametrize("target_type", ["single_target", "multi_target"])
def test_focal_alpha_is_computed_per_task(data, small_params, target_type):
    X, y = data
    labels = (y > 1).astype(float)
    if target_type == "multi_target":
        labels = np.column_stack([labels, (X["c"] > -1).astype(float)])
        labels[::5, 1] = np.nan
    model = TabMClassifierMother(
        **small_params, target_type=target_type, loss_function="focal", tune_loss_function=True
    ).fit(X, labels)
    assert model.default_parameters()["focal_alpha_strength"] == -0.5
    negatives = 1 - np.nanmean(labels, axis=0)
    expected = 0.5 - 0.5 * (negatives - 0.5)
    np.testing.assert_allclose(model.net_.criterion_.focal_alpha.numpy(), expected, rtol=1e-6)
    inverse = clone(model).set_params(focal_alpha_strength=1.0).fit(X, labels)
    np.testing.assert_allclose(inverse.net_.criterion_.focal_alpha.numpy(), negatives, rtol=1e-6)
    fixed = clone(model).set_params(focal_alpha=0.3).fit(X, labels)
    np.testing.assert_allclose(fixed.net_.criterion_.focal_alpha.numpy(), 0.3, rtol=1e-6)
    assert "focal_alpha_strength" not in fixed.default_parameters()
    trial = FixedTrial(_base_values(fixed) | {"focal_gamma": 2.0})
    assert "focal_alpha_strength" not in fixed.get_hyperparameter_space(X, labels, trial)
    with pytest.raises(ValueError, match="focal_alpha_strength"):
        clone(model).set_params(focal_alpha_strength=1.5).fit(X, labels)


def test_focal_requires_binary_labels(data, small_params):
    X, _ = data
    labels = np.arange(len(X)) % 3
    model = TabMClassifierMother(**small_params, tune_loss_function=True)
    trial = FixedTrial(_base_values(model))
    suggested = model.get_hyperparameter_space(X, labels, trial)
    assert suggested["loss_function"] == "cross_entropy"
    assert "loss_function" not in trial.distributions
    with pytest.raises(ValueError, match="Focal loss supports only binary"):
        TabMClassifierMother(**small_params, loss_function="focal").fit(X, labels)
    with pytest.raises(ValueError, match="focal_alpha"):
        TabMClassifierMother(**small_params, focal_alpha=1.0).fit(X, labels)
    with pytest.raises(ValueError, match="focal_gamma"):
        TabMClassifierMother(**small_params, focal_gamma=0.0).fit(X, labels)


@pytest.mark.parametrize(
    ("loss_function", "loss_params"), [("mae", {}), ("logcosh", {}), ("huber", {"huber_delta": 0.5})]
)
def test_robust_regression_losses(data, small_params, loss_function, loss_params):
    X, y = data
    model = TabMRegressorMother(**small_params, loss_function=loss_function, tune_loss_function=True)
    trial = FixedTrial(_base_values(model) | loss_params)
    suggested = model.get_hyperparameter_space(X, y, trial)
    assert {"tweedie_variance_power", "focal_alpha", "focal_gamma"}.isdisjoint(suggested)
    assert {name: suggested[name] for name in loss_params} == loss_params
    fitted = clone(model).set_params(**suggested).fit(X, y)
    assert fitted.net_.criterion_.loss == loss_function
    if loss_params:
        assert fitted.net_.criterion_.huber_delta == loss_params["huber_delta"]
    assert np.isfinite(fitted.predict(X[:5])).all()


@pytest.mark.parametrize(
    ("estimator", "loss_function", "loss_params"),
    [
        (TabMRegressorMother, "mae", {}),
        (TabMRegressorMother, "tweedie", {"tweedie_variance_power": 1.3}),
        (TabMRegressorMother, "huber", {"huber_delta": 2.0}),
        (TabMClassifierMother, "focal", {"focal_gamma": 1.0, "focal_alpha_strength": 0.2}),
    ],
)
def test_explicit_loss_is_fixed_but_its_parameters_are_tuned(data, small_params, estimator, loss_function, loss_params):
    X, y = data
    model = estimator(**small_params, loss_function=loss_function, tune_loss_function=True)
    assert model.default_parameters()["loss_function"] == loss_function
    trial = FixedTrial(_base_values(model) | loss_params)
    targets = np.abs(y) if estimator is TabMRegressorMother else (y > 0).astype(int)
    suggested = model.get_hyperparameter_space(X, targets, trial)
    assert "loss_function" not in trial.distributions
    assert {name: suggested[name] for name in loss_params} == loss_params


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
def test_tune_loss_function_false_keeps_default_loss(data, small_params, estimator):
    X, y = data
    targets = y if estimator is TabMRegressorMother else (y > 0).astype(int)
    model = estimator(**small_params, tune_loss_function=False)
    trial = FixedTrial(_base_values(model))
    suggested = model.get_hyperparameter_space(X, targets, trial)
    assert not {"loss_function", "tweedie_variance_power", "huber_delta", "focal_alpha", "focal_gamma"} & set(
        trial.distributions
    )
    assert "loss_function" not in suggested
    with pytest.raises(ValueError, match="tune_loss_function must be a boolean"):
        estimator(**small_params, tune_loss_function="yes").fit(X, targets)


@pytest.mark.parametrize(
    ("estimator", "loss_function", "loss_params"),
    [
        (TabMRegressorMother, "huber", {"huber_delta": 0.3}),
        (TabMRegressorMother, "tweedie", {"tweedie_variance_power": 1.2}),
        (TabMClassifierMother, "focal", {"focal_alpha": 0.25, "focal_gamma": 3.0}),
    ],
)
def test_explicit_loss_with_tuning_off_keeps_its_parameters(data, small_params, estimator, loss_function, loss_params):
    X, y = data
    targets = np.abs(y) if estimator is TabMRegressorMother else (y > 0).astype(int)
    model = estimator(**small_params, loss_function=loss_function, tune_loss_function=False, **loss_params)
    trial = FixedTrial(_base_values(model))
    suggested = model.get_hyperparameter_space(X, targets, trial)
    assert not {"loss_function", *loss_params} & set(trial.distributions)
    fitted = clone(model).set_params(**suggested).fit(X, targets)
    assert fitted.net_.criterion_.loss == loss_function
    assert {name: getattr(fitted.net_.criterion_, name) for name in loss_params} == loss_params


def test_robust_regression_loss_values():
    predictions = torch.tensor([[[0.0], [3.0]], [[50.0], [-2.0]]], dtype=torch.float64)
    targets = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    residuals = predictions - targets.unsqueeze(1)
    mae = EnsembleLoss(classification=False, loss="mae")(predictions, targets)
    torch.testing.assert_close(mae, residuals.abs().mean())
    logcosh = EnsembleLoss(classification=False, loss="logcosh")(predictions, targets)
    torch.testing.assert_close(logcosh, torch.log(torch.cosh(residuals)).mean())
    huber = EnsembleLoss(classification=False, loss="huber", huber_delta=1.5)(predictions, targets)
    abs_residuals = residuals.abs()
    expected = torch.where(abs_residuals <= 1.5, 0.5 * residuals.square(), 1.5 * (abs_residuals - 0.75))
    torch.testing.assert_close(huber, expected.mean())


def test_custom_regression_loss_is_used_and_not_tuned(data, small_params):
    X, y = data
    huber = partial(nn.functional.huber_loss, reduction="none", delta=0.5)
    model = TabMRegressorMother(**small_params, loss_function=huber, target_type="multi_target")
    targets = np.column_stack([y, -y])
    targets[::3, 1] = np.nan
    defaults = model.default_parameters()
    assert {"loss_function", "tweedie_variance_power"}.isdisjoint(defaults)
    trial = FixedTrial(defaults)
    assert model.get_hyperparameter_space(X, targets, trial) == _resolved_weight_decay(defaults)
    assert "loss_function" not in trial.distributions
    fitted = clone(model).fit(X, targets)
    assert fitted.net_.criterion_.loss is fitted.loss_function
    predictions = fitted.predict(X[:5])
    np.testing.assert_allclose(pickle.loads(pickle.dumps(fitted)).predict(X[:5]), predictions)

    predictions = torch.tensor([[[0.0], [3.0]], [[2.0], [-2.0]]], dtype=torch.float64)
    loss_targets = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    expected = huber(predictions, loss_targets.unsqueeze(1).expand_as(predictions)).mean()
    torch.testing.assert_close(EnsembleLoss(classification=False, loss=huber)(predictions, loss_targets), expected)


@pytest.mark.parametrize("target_type", ["single_target", "multi_target"])
def test_custom_classification_loss(data, small_params, target_type):
    X, y = data
    labels = (y > 0).astype(int)
    if target_type == "single_target":
        custom = partial(nn.functional.cross_entropy, reduction="none", label_smoothing=0.1)
    else:
        custom = partial(nn.functional.binary_cross_entropy_with_logits, reduction="none")
        labels = np.column_stack([labels, (X["c"] > 0).astype(int)])
    model = TabMClassifierMother(**small_params, target_type=target_type, loss_function=custom)
    assert "loss_function" not in model.default_parameters()
    fitted = model.fit(X, labels)
    assert fitted.net_.criterion_.loss is custom
    assert fitted.class_weights_ is None
    assert fitted.predict(X[:5]).shape == labels[:5].shape


def test_custom_loss_must_be_unreduced(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, loss_function=nn.functional.mse_loss)
    with pytest.raises(ValueError, match="reduction='none'"):
        model.fit(X, y)


def test_mother_cv(data, small_params):
    X, y = data
    result = mother_cv(
        TabMRegressorMother(**small_params),
        X=X,
        y=pd.Series(y, name="target"),
        cv=KFold(2, shuffle=True, random_state=42),
        return_estimators=False,
    )
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(X)
    assert result["pred_target"].notna().all()
    assert result["pred_knowledge_uncertainty"].notna().all()
    assert "pred_total_uncertainty" not in result


def test_classification_uncertainty_mother_cv(data, small_params):
    X, y = data
    result = mother_cv(
        TabMClassifierMother(**small_params),
        X=X,
        y=pd.Series(np.where(y > 0, "yes", "no"), name="label"),
        cv=KFold(2, shuffle=True, random_state=42),
    )
    assert len(result) == len(X)
    terms = result[["pred_knowledge_uncertainty", "pred_data_uncertainty", "pred_total_uncertainty"]]
    assert np.isfinite(terms).all().all()
    np.testing.assert_allclose(terms.iloc[:, 2], terms.iloc[:, 0] + terms.iloc[:, 1], atol=1e-12)


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("Balanced", [1.0, 3.5, 7.0]),
        ("SqrtBalanced", np.sqrt([1.0, 3.5, 7.0])),
        ("None", None),
        (None, None),
        ("default", [1.0, 3.5, 7.0]),
    ],
)
def test_class_weights_match_catboost(small_params, mode, expected):
    # Expected values are CatBoost's class_weights for 70/20/10 class counts.
    X = np.random.default_rng(0).normal(size=(100, 2))
    labels = np.repeat([0, 1, 2], [70, 20, 10])
    model = TabMClassifierMother(**small_params, auto_class_weights=mode).fit(X, labels)
    if expected is None:
        assert model.class_weights_ is None
        assert model.net_.criterion_.class_weights is None
    else:
        np.testing.assert_allclose(model.class_weights_, expected)
        np.testing.assert_allclose(model.net_.criterion_.class_weights.numpy(), expected, rtol=1e-6)


def test_default_class_weights_follow_catboost(data, small_params):
    X, y = data
    labels = (y > 1).astype(int)
    assert TabMClassifierMother().auto_class_weights == "default"
    assert TabMClassifierMother(**small_params).fit(X, labels).class_weights_ is not None
    assert TabMClassifierMother(**small_params, loss_function="focal").fit(X, labels).class_weights_ is None
    multitarget = np.column_stack([labels, (X["c"] > 0).astype(int)])
    model = TabMClassifierMother(**small_params, target_type="multi_target")
    assert model.fit(X, multitarget).class_weights_ is None
    weighted = model.set_params(auto_class_weights="Balanced").fit(X, multitarget).class_weights_
    counts = np.stack([(multitarget == 0).sum(axis=0), (multitarget == 1).sum(axis=0)], axis=1)
    np.testing.assert_allclose(weighted, counts.max(axis=1, keepdims=True) / counts)
    assert "auto_class_weights" not in TabMRegressorMother().get_params()
    with pytest.raises(TypeError, match="auto_class_weights"):
        TabMRegressorMother(**small_params, auto_class_weights="Balanced")
    with pytest.raises(ValueError, match="auto_class_weights must be"):
        TabMClassifierMother(**small_params, auto_class_weights="balanced").fit(X, labels)


def test_class_weighted_losses_are_weighted_means():
    logits = torch.tensor([[[2.0, -1.0], [-1.0, 2.0]], [[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    labels = torch.tensor([0, 1])
    weights = torch.tensor([1.0, 3.0], dtype=torch.float64)
    sample_weights = weights[labels].repeat_interleave(2)
    per_sample = nn.functional.cross_entropy(logits.flatten(0, 1), labels.repeat_interleave(2), reduction="none")
    expected = (sample_weights * per_sample).sum() / sample_weights.sum()
    torch.testing.assert_close(EnsembleLoss(classification=True, class_weights=weights)(logits, labels), expected)

    focal = EnsembleLoss(classification=True, loss="focal", class_weights=weights)(logits, labels)
    log_pt = logits.flatten(0, 1).log_softmax(-1).gather(1, labels.repeat_interleave(2)[:, None]).squeeze(1)
    focal_terms = -0.5 * (1 - log_pt.exp()).pow(2.0) * log_pt
    torch.testing.assert_close(focal, (sample_weights * focal_terms).sum() / sample_weights.sum())

    binary_logits = torch.tensor([[[0.5, 1.0]], [[-0.5, 2.0]], [[1.5, 0.0]]], dtype=torch.float64)
    binary_targets = torch.tensor([[1.0, 0.0], [0.0, float("nan")], [0.0, 1.0]], dtype=torch.float64)
    task_weights = torch.tensor([[1.0, 2.0], [4.0, 1.0]], dtype=torch.float64)
    loss = EnsembleLoss(classification=True, multitarget=True, class_weights=task_weights)
    task_losses = []
    for task in range(2):
        observed = binary_targets[:, task].isfinite()
        target = binary_targets[observed, task]
        terms = nn.functional.binary_cross_entropy_with_logits(
            binary_logits[observed, 0, task], target, reduction="none"
        )
        sample = torch.where(target == 1, task_weights[task, 1], task_weights[task, 0])
        task_losses.append((sample * terms).sum() / sample.sum())
    torch.testing.assert_close(loss(binary_logits, binary_targets), torch.stack(task_losses).mean())


@pytest.mark.parametrize("arch_type", ["tabm", "tabm-mini", "auto"])
@pytest.mark.parametrize("num_emb_type", ["none", "pwl", "auto"])
def test_mother_tuner(data, small_params, num_emb_type, arch_type):
    X, y = data
    pipeline = PipelineWithHyperparameterRooting(
        [("model", TabMRegressorMother(**small_params, num_emb_type=num_emb_type, arch_type=arch_type))]
    )
    tuner = MotherTuner(scorer="neg_mean_squared_error", n_trials_optuna=1, n_startup_trials=1)
    fitted = tuner.optimize(pipeline, X, pd.Series(y), cross_validation=KFold(2))
    assert fitted.predict(X[:5]).shape == (5,)
    assert tuner.study is not None
    completed = [trial for trial in tuner.study.trials if trial.state.name == "COMPLETE"]
    assert len(completed) == 1
    if arch_type == "auto":
        assert tuner.study.best_params["model__arch_type"] == "tabm"
    else:
        assert "model__arch_type" not in tuner.study.best_params
    assert fitted.named_steps["model"].arch_type == ("tabm" if arch_type == "auto" else arch_type)
    if num_emb_type in ("pwl", "auto"):
        if num_emb_type == "auto":
            assert tuner.study.best_params["model__num_emb_type"] == "pwl"
        assert tuner.study.best_params["model__d_embedding"] == 16
        assert tuner.study.best_params["model__num_emb_n_bins"] == 48
        assert fitted.named_steps["model"].net_.module_.num_module is not None


@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("arch_type", ["tabm", "tabm-mini"])
def test_auto_architecture_tuning(data, small_params, estimator, arch_type):
    X, y = data
    if estimator is TabMClassifierMother:
        y = (y > 0).astype(int)
    model = estimator(**small_params, arch_type="auto")
    assert clone(model).get_params() == model.get_params()
    with pytest.raises(ValueError, match="arch_type='auto'.*MotherTuner"):
        model.fit(X, y)

    pipeline = PipelineWithHyperparameterRooting([("model", model)])
    values = pipeline.default_parameters() | {"model__arch_type": arch_type}
    assert pipeline.default_parameters()["model__arch_type"] == "tabm"
    trial = FixedTrial(values)
    suggested = pipeline.get_hyperparameter_space(X, y, trial)
    assert suggested == _resolved_weight_decay(values)
    assert trial.distributions["model__arch_type"].choices == ("tabm", "tabm-mini")
    fitted = clone(pipeline).set_params(**suggested).fit(X, y)
    module = fitted.named_steps["model"].net_.module_
    assert module.arch_type == arch_type
    assert (module.minimal_ensemble_adapter is not None) == (arch_type == "tabm-mini")
    assert fitted.predict(X[:5]).shape == (5,)
    assert model.arch_type == "auto"


@pytest.mark.parametrize(
    "params, message",
    [
        ({"k": 0}, "k must"),
        ({"n_blocks": 0}, "n_blocks"),
        ({"n_blocks": True}, "n_blocks"),
        ({"n_blocks": 2.5}, "n_blocks"),
        ({"n_blocks": "auto"}, "n_blocks"),
        ({"arch_type": "tabm-packed"}, "arch_type"),
        ({"num_emb_type": "fourier"}, "num_emb_type"),
        ({"d_embedding": 0}, "d_embedding"),
        ({"d_embedding": True}, "d_embedding"),
        ({"num_emb_n_bins": 1}, "num_emb_n_bins"),
        ({"num_emb_n_bins": 2.5}, "num_emb_n_bins"),
        ({"num_emb_n_bins": True}, "num_emb_n_bins"),
        ({"dropout": 1}, "dropout"),
        ({"lr": float("nan")}, "lr must"),
        ({"weight_decay": -1}, "weight_decay"),
        ({"cat_features": ["missing"]}, "matching DataFrame"),
        ({"cat_features": [-1]}, "Invalid categorical"),
        ({"cat_features": ["a", "a"]}, "Duplicate categorical"),
    ],
)
def test_invalid_parameters(data, small_params, params, message):
    X, y = data
    with pytest.raises(ValueError, match=message):
        TabMRegressorMother(**(small_params | params)).fit(X, y)


def test_invalid_data_and_feature_schema(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params)
    with pytest.raises(ValueError, match="1d array"):
        model.fit(X, np.column_stack([y, y]))
    with pytest.raises(ValueError, match="finite"):
        model.fit(X, np.full(len(y), np.nan))
    with pytest.raises(ValueError, match="same number"):
        model.fit(X, y[:-1])
    with pytest.raises(ValueError, match="at least two classes"):
        TabMClassifierMother(**small_params).fit(X, np.zeros(len(y)))
    invalid = X.copy()
    invalid.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.fit(invalid, y)
    categorical = X.assign(category="known")
    categorical.loc[0, "category"] = None
    with pytest.raises(ValueError, match="nonmissing"):
        TabMRegressorMother(**small_params, cat_features=["category"]).fit(categorical, y)
    model.fit(X, y)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(X[["c", "b", "a"]])
    with pytest.raises(ValueError):
        model.fit(invalid, y)
    with pytest.raises(NotFittedError):
        model.predict(X)


@pytest.mark.parametrize(
    ("scale_features", "quantile_transform", "scaler_type"),
    [
        (True, True, QuantileTransformer),
        (True, False, StandardScaler),
        (False, True, type(None)),
        (False, False, type(None)),
    ],
)
def test_feature_preprocessing_options(data, small_params, scale_features, quantile_transform, scaler_type):
    X, y = data
    params = {"scale_features": scale_features, "quantile_transform": quantile_transform}
    model = TabMRegressorMother(**small_params, **params).fit(X, y)
    assert type(model.scaler_) is scaler_type
    defaults = TabMRegressorMother().get_params()
    assert defaults["scale_features"] is True and defaults["quantile_transform"] is True
    for name in params:
        with pytest.raises(ValueError, match=name):
            TabMRegressorMother(**small_params, **{name: "standard"}).fit(X, y)


def test_quantile_scaling_bounds_extreme_feature_values(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params).fit(X, y)
    extreme = X.iloc[:2].copy()
    extreme["a"] = [1e6, -1e6]
    prepared = model._prepare_features(extreme, fitting=False)["x_num"]
    assert np.abs(prepared).max() < 6
    assert np.isfinite(model.predict(extreme)).all()


def test_tweedie_predictions_are_capped(data, small_params, monkeypatch):
    X, y = data
    targets = np.column_stack([np.exp(y / 2), 3 * np.exp(y / 2)])
    model = TabMRegressorMother(**small_params, target_type="multi_target", loss_function="tweedie").fit(X, targets)
    monkeypatch.setattr(model, "_member_predictions", lambda X: torch.full((len(X), 4, 2), 1000.0))
    predictions = model.predict(X[:3])
    np.testing.assert_allclose(predictions, np.broadcast_to(2 * targets.max(axis=0), (3, 2)), rtol=1e-6)
    uncertainty = model.predict_uncertainty(X[:3])
    np.testing.assert_allclose(uncertainty[["target_0_pred", "target_1_pred"]].to_numpy(), predictions)


def test_preprocessing_is_training_only_and_refit_resets(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, quantile_transform=False).fit(X, y)
    np.testing.assert_allclose(model.scaler_.mean_, X.mean(), atol=1e-6)
    predictions = model.predict(X[:5])
    model.predict(X + 1000)
    np.testing.assert_allclose(model.predict(X[:5]), predictions)
    model.fit(X + 100, y)
    np.testing.assert_allclose(model.scaler_.mean_, X.mean() + 100, atol=1e-5)


def test_optional_skorch_dependency_does_not_break_other_models():
    code = """
import importlib.abc
import sys

class BlockSkorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "skorch":
            raise ModuleNotFoundError("skorch is unavailable", name="skorch")

sys.meta_path.insert(0, BlockSkorch())
from mother import ml
from mother.errors import ExtrasDependencyImportError
assert ml.algo_is_supported("catboost")
assert not ml.algo_is_supported("tabm")
try:
    from mother.ml.models.m_tabm import TabMRegressorMother
except ExtrasDependencyImportError as error:
    assert "mother-ml[tabm]" in str(error)
else:
    raise AssertionError("Expected a missing-extra error")
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_tabm_documentation_without_optional_dependencies():
    code = """
import importlib.abc
import pathlib
import runpy
import sys

class BlockSkorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "skorch":
            raise ModuleNotFoundError("skorch is unavailable", name="skorch")

sys.meta_path.insert(0, BlockSkorch())
checker = runpy.run_path("scripts/check_docs_python_fences.py")
blocks = checker["_extract_python_blocks"](pathlib.Path("docs/mother/models.md").read_text())
namespace = {}
skipped = 0
for block in blocks:
    try:
        exec(block, namespace, namespace)
    except Exception as error:
        if error.__class__.__name__ != "ExtrasDependencyImportError":
            raise
        skipped += 1
assert skipped >= 3
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("estimator", [TabMRegressorMother, TabMClassifierMother])
@pytest.mark.parametrize("num_emb_type", ["none", "pwl"])
def test_cuda_training_and_rng_restoration(data, small_params, estimator, num_emb_type):
    X, y = data
    if estimator is TabMClassifierMother:
        y = np.where(y > 0, "yes", "no")
    device = torch.cuda.current_device()
    gpu_state = torch.cuda.get_rng_state(device).clone()
    cpu_state = torch.random.get_rng_state().clone()
    model = estimator(**small_params, device=f"cuda:{device}", num_emb_type=num_emb_type).fit(X, y)
    assert model.predict(X[:5]).shape == (5,)
    if estimator is TabMClassifierMother:
        assert np.isfinite(model.predict_proba(X[:5])).all()
        uncertainty = model.predict_uncertainty(X[:5])
        assert np.isfinite(uncertainty["knowledge_uncertainty"]).all()
    else:
        assert np.isfinite(model.predict(X[:5])).all()
        uncertainty = model.predict_uncertainty(X[:5])
        assert np.isfinite(uncertainty["knowledge_uncertainty"]).all()
    assert next(model.net_.module_.parameters()).device.type == "cuda"
    torch.testing.assert_close(torch.cuda.get_rng_state(device), gpu_state)
    torch.testing.assert_close(torch.random.get_rng_state(), cpu_state)
    estimator(**small_params).fit(X, y)
    torch.testing.assert_close(torch.cuda.get_rng_state(device), gpu_state)


def _assert_starts_lie_in_search_space(model, X, y) -> list[dict]:
    study = optuna.create_study()
    sampled = []
    for start in [model.default_parameters(), *model.additional_default_parameters()]:
        study.enqueue_trial(start)
        trial = study.ask()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.get_hyperparameter_space(X, y, trial)
        assert all(start[name] == value for name, value in trial.params.items() if name in start), trial.params
        sampled.append(trial.params)
        study.tell(trial, 0.0)
    return sampled


def test_fixed_tabm_starts_from_the_original_weight_decay(small_params):
    for model in (
        TabMRegressorMother(**small_params),
        TabMClassifierMother(**small_params, tune_loss_function=True),
    ):
        starts = model.additional_default_parameters()
        assert len(starts) == 1
        assert starts[0]["weight_decay_disabled"] is False
        assert starts[0]["weight_decay"] == 3e-4
        assert model.default_parameters()["weight_decay_disabled"] is True


def test_optional_branches_get_one_start_each(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, arch_type="auto", num_emb_type="auto", tune_loss_function=True)
    defaults = model.default_parameters()
    starts = model.additional_default_parameters()

    assert defaults["arch_type"] == "tabm"
    assert defaults["num_emb_type"] == "pwl"
    assert defaults["loss_function"] == "mse"
    assert [start["arch_type"] for start in starts] == ["tabm-mini", *["tabm"] * 7]
    assert [start["num_emb_type"] for start in starts] == [
        "pwl",
        "none",
        "linear",
        "linear_relu",
        "periodic",
        "pwl",
        "pwl",
        "pwl",
    ]
    assert [start["loss_function"] for start in starts] == [*["mse"] * 5, "logcosh", "huber", "mse"]
    assert starts[-1]["weight_decay_disabled"] is False
    assert starts[-1]["weight_decay"] == 3e-4
    assert starts[-2]["huber_delta"] == 1.0
    assert "num_emb_n_bins" not in starts[1]
    assert starts[2]["d_embedding"] == 16
    periodic = starts[4]
    assert periodic["num_emb_n_frequencies"] == 48
    assert "num_emb_n_bins" not in periodic
    assert "tweedie_variance_power" not in starts[-2]

    sampled = _assert_starts_lie_in_search_space(model, X, y)
    assert sampled[0]["loss_function"] == "mse"
    assert [params["loss_function"] for params in sampled[-3:-1]] == ["logcosh", "huber"]
    assert sampled[-1]["weight_decay"] == 3e-4


def test_fixed_loss_and_multiclass_add_no_loss_start(data, small_params):
    X, y = data
    huber = TabMRegressorMother(**small_params, loss_function="huber", tune_loss_function=True)
    huber_starts = huber.additional_default_parameters()
    assert len(huber_starts) == 1
    assert huber_starts[0]["loss_function"] == "huber"
    assert huber_starts[0]["weight_decay"] == 3e-4
    assert huber.default_parameters()["huber_delta"] == 1.0
    _assert_starts_lie_in_search_space(huber, X, np.abs(y))

    binary = TabMClassifierMother(**small_params, model_type="classification_binary", tune_loss_function=True)
    labels = (y > 0).astype(int)
    focal = binary.additional_default_parameters()
    assert len(focal) == 2
    assert focal[0]["loss_function"] == "focal"
    assert focal[0]["focal_gamma"] == 2.0
    assert focal[0]["focal_alpha_strength"] == -0.5
    assert focal[1]["weight_decay"] == 3e-4
    _assert_starts_lie_in_search_space(binary, X, labels)

    multiclass = TabMClassifierMother(**small_params, model_type="classification_multiclass", tune_loss_function=True)
    multiclass_starts = multiclass.additional_default_parameters()
    assert len(multiclass_starts) == 1
    assert multiclass_starts[0]["loss_function"] == multiclass.default_parameters()["loss_function"]
    assert multiclass_starts[0]["weight_decay"] == 3e-4


def test_pipeline_completes_starts_and_custom_spaces_drop_them(data, small_params):
    X, y = data
    model = TabMRegressorMother(**small_params, arch_type="auto")
    pipeline = PipelineWithHyperparameterRooting([("model", model)])
    starts = pipeline.additional_default_parameters()
    assert len(starts) == 2
    assert starts[0]["model__arch_type"] == "tabm-mini"
    assert starts[1]["model__weight_decay"] == 3e-4
    assert set(starts[0]) == set(pipeline.default_parameters())

    derived = mother_utils.get_additional_default_parameters(None, None, None, model)
    assert derived == model.additional_default_parameters()
    assert mother_utils.get_additional_default_parameters(None, model.default_parameters(), None, model) == []
    assert mother_utils.get_additional_default_parameters(None, None, lambda trial, X, y: {}, model) == []
    _assert_starts_lie_in_search_space(model, X, y)
