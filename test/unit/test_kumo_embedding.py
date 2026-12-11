"""KumoEmbeddingTransformer: row embeddings from a hook on ``row_embedding``.

These tests replace the Kumo network with a tiny torch module. They do not
download Kumo weights.
"""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

pytest.importorskip("sdm")
torch = pytest.importorskip("torch")

from mother.ml.models.m_kumo import (  # noqa: E402
    KumoClassifierMother,
    KumoEmbeddingTransformer,
    KumoRegressorMother,
    _as_dataframe,
)

DIM = 4


class _RowEmbedding(torch.nn.Module):
    """Linear row embedding that also shifts by the context size.

    The shift makes the embedding depend on how many rows the model was fitted
    with, the way Kumo's embedding depends on its context.
    """

    def __init__(self, n_features: int, n_context: int, batched: bool) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.weight = torch.randn(n_features, DIM, generator=generator)
        self.n_context = n_context
        self.batched = batched

    def forward(self, x: Any) -> Any:
        out = x @ self.weight + float(self.n_context)
        if self.batched:
            return torch.stack([out, out + 2.0])  # two estimators batched: [E, R, D]
        return out


def _fake_fit(self: Any, X: Any, y: Any, *, task: str) -> None:
    X_df = _as_dataframe(X)
    self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)
    self.n_features_in_ = X_df.shape[1]
    self.device_ = "cpu"
    self.stypes_ = {}
    row_embedding = _RowEmbedding(X_df.shape[1], len(X_df), batched=False)
    network = SimpleNamespace(row_embedding=row_embedding)
    self.model_ = SimpleNamespace(models={"regression": network, "classification": network})
    self._is_fitted = True


def _run_network(self: Any, X: Any) -> np.ndarray:
    X_df = _as_dataframe(X, feature_names=list(self.feature_names_in_))
    x = torch.tensor(X_df.to_numpy(dtype=float), dtype=torch.float32)
    network = self.model_.models["regression"]
    for _ in range(int(self.num_estimators)):  # one hook call per estimator, like Kumo
        network.row_embedding(x)
    return np.zeros(len(X_df))


@pytest.fixture(autouse=True)
def fake_kumo(monkeypatch):
    for cls in (KumoRegressorMother, KumoClassifierMother):
        monkeypatch.setattr(cls, "_fit_kumo", _fake_fit)
    monkeypatch.setattr(KumoRegressorMother, "predict", _run_network)
    monkeypatch.setattr(
        KumoClassifierMother,
        "predict_proba",
        lambda self, X: np.tile([0.5, 0.5], (len(_run_network(self, X)), 1)),
    )


def _data(n: int = 12):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"], index=np.arange(10, 10 + n))
    y_reg = pd.Series(rng.normal(size=n), index=X.index)
    y_clf = pd.Series(np.tile([0, 1], n // 2), index=X.index)
    return X, y_reg, y_clf


def _expected(model_weight_source: Any, X: pd.DataFrame, n_context: int) -> np.ndarray:
    network = model_weight_source.model_.models["regression"]
    return (X.to_numpy(dtype=np.float32) @ network.row_embedding.weight.numpy()) + float(n_context)


def test_transform_returns_row_embeddings_with_the_query_index():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression", n_folds=3, num_estimators=2)
    emb.fit(X, y)
    new = X.iloc[:5]
    out = emb.transform(new)
    assert out.shape == (5, DIM)
    assert list(out.columns) == [f"kumoembedding_{i}" for i in range(DIM)]
    assert list(out.index) == list(new.index)
    np.testing.assert_allclose(out.to_numpy(), _expected(emb.model, new, n_context=len(X)), rtol=1e-5)
    assert list(emb.get_feature_names_out()) == list(out.columns)


def test_training_embeddings_are_out_of_fold():
    X, y, _ = _data(12)
    emb = KumoEmbeddingTransformer(model_type="regression", n_folds=3, num_estimators=2, random_state=0)
    train = emb.fit_transform(X, y)
    assert train.shape == (12, DIM)
    assert list(train.index) == list(X.index)
    # Each fold model saw 8 of the 12 rows, the final model saw all 12.
    np.testing.assert_allclose(train.to_numpy(), _expected(emb.model, X, n_context=8), rtol=1e-5)
    assert not np.allclose(train.to_numpy(), emb.transform(X).to_numpy())


def test_without_kfold_the_training_rows_use_the_full_context():
    X, y, _ = _data(12)
    emb = KumoEmbeddingTransformer(model_type="regression", use_kfold=False, num_estimators=2)
    train = emb.fit_transform(X, y)
    np.testing.assert_allclose(train.to_numpy(), emb.transform(X).to_numpy())


def test_group_aware_folds_keep_a_group_out_of_its_own_context():
    X, y, y_clf = _data(12)
    groups = np.repeat([0, 1, 2], 4)
    for model_type, target in [("regression", y), ("classification", y_clf)]:
        emb = KumoEmbeddingTransformer(model_type=model_type, n_folds=3, num_estimators=1, random_state=0)
        train = emb.fit_transform(X, target, groups=groups)
        assert train.shape == (12, DIM)
        np.testing.assert_allclose(train.to_numpy(), _expected(emb.model, X, n_context=8), rtol=1e-5)

    with pytest.raises(ValueError, match="At least 2 groups"):
        KumoEmbeddingTransformer(model_type="regression", n_folds=3).fit(X, y, groups=np.zeros(12))


def test_classifier_and_numpy_input():
    X, _, y_clf = _data(12)
    emb = KumoEmbeddingTransformer(model_type="classification", n_folds=3, num_estimators=2, random_state=0)
    train = emb.fit_transform(X.to_numpy(), y_clf.to_numpy())
    assert train.shape == (12, DIM)
    assert list(train.index) == list(range(12))
    assert emb.transform(X.to_numpy()[:3]).shape == (3, DIM)


def test_estimator_members_stacked_in_one_tensor_are_averaged():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression", use_kfold=False, num_estimators=1)
    emb.fit(X, y)
    emb.model.model_.models["regression"].row_embedding.batched = True
    out = emb.transform(X.iloc[:4])
    # Members are out and out + 2, so their mean is out + 1.
    np.testing.assert_allclose(out.to_numpy(), _expected(emb.model, X.iloc[:4], n_context=len(X)) + 1.0, rtol=1e-5)


def test_single_column_output():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression", n_folds=3, return_separate_columns=False, num_estimators=1)
    out = emb.fit_transform(X, y)
    assert list(out.columns) == ["kumoembedding"]
    assert np.asarray(out["kumoembedding"].iloc[0]).shape == (DIM,)
    assert list(emb.get_feature_names_out()) == ["kumoembedding"]


def test_hook_is_removed_after_extraction_and_after_a_failure():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression", use_kfold=False, num_estimators=1)
    emb.fit(X, y)

    good = torch.nn.Identity()  # returns its [R, 3] input, so R matches the query rows
    emb.model.model_.models["regression"] = SimpleNamespace(row_embedding=good)
    assert emb.transform(X).shape == (len(X), 3)
    assert len(good._forward_hooks) == 0

    class _DropRows(torch.nn.Module):
        def forward(self, x: Any) -> Any:
            return x[:1]

    bad = _DropRows()
    emb.model.model_.models["regression"] = SimpleNamespace(row_embedding=bad)
    with pytest.raises(RuntimeError, match="query rows"):
        emb.transform(X)
    assert len(bad._forward_hooks) == 0


def test_no_row_embedding_call_is_reported():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression", use_kfold=False, num_estimators=1)
    emb.fit(X, y)
    emb.model.num_estimators = 0  # the fake network is then never called
    with pytest.raises(RuntimeError, match="did not call row_embedding"):
        emb.transform(X)


def test_missing_features_and_column_order():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression", use_kfold=False, num_estimators=1).fit(X, y)
    with pytest.raises(ValueError, match="missing"):
        emb.transform(X[["a", "b"]])
    np.testing.assert_allclose(emb.transform(X[["c", "a", "b"]]).to_numpy(), emb.transform(X).to_numpy())


def test_prefitted_model_is_used_as_is():
    X, y, _ = _data()
    fitted = KumoRegressorMother(num_estimators=2).fit(X, y)
    emb = KumoEmbeddingTransformer(model=fitted, use_kfold=False)
    assert emb.model_type == "regression"
    train = emb.fit_transform(X, y)
    assert emb.model is fitted
    np.testing.assert_allclose(train.to_numpy(), _expected(fitted, X, n_context=len(X)), rtol=1e-5)

    with pytest.raises(ValueError, match="k-fold"):
        KumoEmbeddingTransformer(model=fitted, use_kfold=True)
    with pytest.raises(TypeError, match="Unsupported model type"):
        KumoEmbeddingTransformer(model=object(), use_kfold=False)  # type: ignore[arg-type]


class _FakeEpICL:
    """The parts of ``epicl.KumoEpiRegressor`` that the embedding hook reads.

    ``predict`` follows EpICL's pass: query blocks of ``query_batch_size`` outside, the
    estimators inside. Each call embeds ``context + queries + context copies`` rows, or the
    queries only with ``kv_cache``. It keeps its last prediction, like EpICL does.
    """

    def __init__(self, view_rows, *, kv_cache=False, query_batch_size=1024, shared=True, n_features=3):
        self.row_embedding = _RowEmbedding(n_features, 0, batched=False)
        self._contexts = [np.random.default_rng(i).normal(size=(n, n_features)) for i, n in enumerate(view_rows)]
        self.views_ = SimpleNamespace(xc=list(self._contexts))  # what the hook reads. The pass uses _contexts
        self.kv_cache = kv_cache
        self.query_batch_size = query_batch_size
        self.fit_ = {"shared": shared}
        self._cache = None
        self.passes = 0

    def _net(self):
        return SimpleNamespace(net=SimpleNamespace(row_embedding=self.row_embedding))

    def predict(self, X):
        if self._cache is not None:
            return self._cache
        self.passes += 1
        X = torch.tensor(np.asarray(X, dtype=float), dtype=torch.float32)
        for start in range(0, len(X), self.query_batch_size):
            block = X[start : start + self.query_batch_size]
            for xc in self._contexts:
                context = torch.tensor(xc, dtype=torch.float32)
                rows = block if self.kv_cache else torch.cat([context, block, context])
                self.row_embedding(rows)
        self._cache = np.zeros(len(X))
        return self._cache


def _epicl_regressor(view_rows, **kwargs):
    fitted = KumoRegressorMother(num_estimators=len(view_rows), epicl_uncertainty=True)
    fitted.model_ = _FakeEpICL(view_rows, **kwargs)
    fitted._is_fitted = True
    return fitted


@pytest.mark.parametrize("kv_cache", [False, True])
@pytest.mark.parametrize("query_batch_size", [1024, 2])
def test_epicl_regressor_embeddings_read_the_query_rows_of_the_trunk_pass(kv_cache, query_batch_size):
    X, y, _ = _data(n=12)
    fitted = _epicl_regressor([7, 9], kv_cache=kv_cache, query_batch_size=query_batch_size)
    emb = KumoEmbeddingTransformer(model=fitted, use_kfold=False)
    train = emb.fit_transform(X, y)
    expected = X.to_numpy(dtype=np.float32) @ fitted.model_.row_embedding.weight.numpy()
    np.testing.assert_allclose(train.to_numpy(), expected, rtol=1e-5)
    assert list(train.index) == list(X.index)

    # EpICL keeps its last prediction. A second call must still run the network.
    again = emb.transform(X.iloc[:5])
    np.testing.assert_allclose(again.to_numpy(), expected[:5], rtol=1e-5)
    assert fitted.model_.passes == 2


def test_epicl_embeddings_with_kfold_use_epicl_estimators(monkeypatch):
    X, y, _ = _data(n=12)
    seen = []

    def fake_fit(self, X, y):
        seen.append(self.epicl_uncertainty)
        self.model_ = _FakeEpICL([len(X)])
        self._is_fitted = True
        return self

    monkeypatch.setattr(KumoRegressorMother, "fit", fake_fit)
    emb = KumoEmbeddingTransformer(model_type="regression", n_folds=3, epicl_uncertainty=True)
    out = emb.fit_transform(X, y)
    assert out.shape == (12, DIM)
    assert seen == [True] * 4  # three folds and the final model


def test_epicl_embeddings_need_the_shared_trunk():
    X, y, _ = _data()
    fitted = _epicl_regressor([8], shared=False)
    with pytest.raises(ValueError, match="shared_trunk"):
        KumoEmbeddingTransformer(model=fitted, use_kfold=False).fit(X, y)


def test_epicl_layout_that_cannot_be_placed_is_reported():
    X, y, _ = _data()
    fitted = _epicl_regressor([8])
    fitted.model_.views_.xc = [np.zeros((5, 3))]  # the pass embeds 8 + T + 8 rows, not 5 + T + 5
    with pytest.raises(RuntimeError, match="Unexpected row_embedding"):
        KumoEmbeddingTransformer(model=fitted, use_kfold=False).fit(X, y)

    fitted = _epicl_regressor([8, 8])
    fitted.model_.views_.xc = [np.zeros((8, 3))]  # one estimator fewer than the pass ran
    with pytest.raises(RuntimeError, match="row_embedding calls"):
        KumoEmbeddingTransformer(model=fitted, use_kfold=False).fit(X, y)

    fitted = _epicl_regressor([8])
    del fitted.model_.views_  # an epicl release that dropped what the hook reads
    with pytest.raises(RuntimeError, match="epicl version"):
        KumoEmbeddingTransformer(model=fitted, use_kfold=False).fit(X, y)


def test_epicl_uncertainty_is_regression_only():
    assert KumoEmbeddingTransformer(model_type="regression", epicl_uncertainty=True).kwargs["epicl_uncertainty"]
    with pytest.raises(ValueError, match="regression"):
        KumoEmbeddingTransformer(model_type="classification", epicl_uncertainty=True)


def test_kwargs_reach_the_kumo_estimator_and_params_round_trip():
    emb = KumoEmbeddingTransformer(model_type="regression", size="large", num_estimators=3, random_state=5)
    estimator = emb._make_estimator()
    assert isinstance(estimator, KumoRegressorMother)
    assert (estimator.size, estimator.num_estimators, estimator.random_state) == ("large", 3, 5)
    assert isinstance(KumoEmbeddingTransformer()._make_estimator(), KumoClassifierMother)

    params = emb.get_params()
    assert params["size"] == "large" and params["n_folds"] == 5
    copy = clone(emb)
    assert copy.get_params() == params
    emb.set_params(n_folds=2, size="small")
    assert emb.n_folds == 2 and emb.kwargs["size"] == "small"
    emb.set_params(epicl_uncertainty=True)
    assert emb._make_estimator().epicl_uncertainty is True
    with pytest.raises(ValueError, match="regression"):
        KumoEmbeddingTransformer().set_params(epicl_uncertainty=True)


def test_unfitted_and_target_errors():
    X, y, _ = _data()
    emb = KumoEmbeddingTransformer(model_type="regression")
    with pytest.raises(Exception, match="fitted"):
        emb.transform(X)
    with pytest.raises(Exception, match="fitted"):
        emb.get_feature_names_out()
    with pytest.raises(ValueError, match="target"):
        emb.fit(X)
    with pytest.raises(TypeError, match="does not match"):
        emb._extract_representations(KumoClassifierMother(num_estimators=1).fit(X, _data()[2]), X)


def test_too_few_rows_for_kfold_fall_back_to_one_model():
    X, y, _ = _data(4)
    emb = KumoEmbeddingTransformer(model_type="regression", n_folds=10, num_estimators=1)
    train = emb.fit_transform(X, y)
    np.testing.assert_allclose(train.to_numpy(), emb.transform(X).to_numpy())
