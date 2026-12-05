"""EpICL uncertainty choice: quantiles stay, the split is the other option.

These tests inject a fake backend. They do not download EpICL weights.
"""

import numpy as np
import pandas as pd
import pytest

from mother.errors import ExtrasDependencyImportError
from mother.ml.models._epicl import (
    integrated_variance_reduction,
    require_joint_fits,
    uncertainty_frame,
)


def test_quantile_frame_and_split_frame_are_different_choices():
    index = pd.Index([3, 4])
    quantiles = np.array([[0.0, 1.0, 4.0], [0.0, 2.0, 6.0]])
    iqr = uncertainty_frame(
        pred=quantiles[:, 1],
        knowledge=np.array([np.nan, np.nan]),
        data=np.array([np.nan, np.nan]),
        total=quantiles[:, 2] - quantiles[:, 0],
        index=index,
    )
    assert list(iqr["total_uncertainty"]) == [4.0, 6.0]
    assert list(iqr.index) == [3, 4]

    split = uncertainty_frame(
        pred=quantiles[:, 1],
        knowledge=np.array([1.0, 1.0]),
        data=np.array([2.0, 2.0]),
        total=np.array([np.sqrt(5.0), np.sqrt(5.0)]),
        index=index,
    )
    variance = split["knowledge_uncertainty"] ** 2 + split["data_uncertainty"] ** 2
    assert np.allclose(variance, split["total_uncertainty"] ** 2)


def test_integrated_variance_reduction_takes_one_row_from_each_cluster():
    covariance = np.array(
        [
            [1.0, 0.99, 0.0, 0.0],
            [0.99, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.99],
            [0.0, 0.0, 0.99, 1.0],
        ]
    )
    chosen = integrated_variance_reduction(
        covariance,
        noise_variance=np.full(4, 0.01),
        pool_index=np.arange(4),
        score_index=np.arange(4),
        batch_size=2,
    )
    assert len(set(chosen.tolist())) == 2
    assert len({int(i) // 2 for i in chosen}) == 2


def test_integrated_variance_reduction_rejects_a_batch_larger_than_the_pool():
    with pytest.raises(ValueError, match="larger than the pool"):
        integrated_variance_reduction(np.eye(2), np.ones(2), [0, 1], [0, 1], batch_size=3)


def test_joint_covariance_refuses_an_oversized_pool():
    with pytest.raises(ValueError, match="Joint covariance"):
        require_joint_fits(n_rows=20_000, n_estimators=16, n_draws=32)


def test_missing_epicl_extra_names_the_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "epicl" or name.startswith("epicl."):
            raise ImportError("no epicl")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    from mother.ml.models._epicl import require_epicl

    with pytest.raises(ExtrasDependencyImportError, match=r"mother-ml\[epicl\]"):
        require_epicl()


class _FakeLaw:
    """Stand-in for an EpICL regressor. Quantiles and the split are both present."""

    def fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.zeros(len(np.asarray(X)))

    def predict_quantiles(self, X, alphas):
        levels = np.asarray(list(alphas), dtype=float)
        return np.tile(levels, (len(np.asarray(X)), 1))

    def predict_epistemic(self, X):
        return np.ones(len(np.asarray(X)))

    def predict_aleatoric(self, X):
        return np.full(len(np.asarray(X)), 2.0)

    def predict_std(self, X):
        return np.full(len(np.asarray(X)), np.sqrt(5.0))

    def predict_mean_quantiles(self, X, alphas):
        return np.zeros((len(np.asarray(X)), len(list(alphas))))

    def predict_cov(self, X, noise=True):
        del noise
        return np.eye(len(np.asarray(X)))


def test_epicl_regressor_keeps_return_quantiles(monkeypatch):
    from mother.ml.models.m_epicl import EpICLRegressorMother

    monkeypatch.setattr("mother.ml.models.m_epicl.make_epicl", lambda params: _FakeLaw())
    model = EpICLRegressorMother(size="small", n_estimators=1)
    X = np.arange(12, dtype=float).reshape(4, 3)
    model.fit(X, np.arange(4, dtype=float))

    frame = model.predict_uncertainty(X)
    variance = frame["knowledge_uncertainty"] ** 2 + frame["data_uncertainty"] ** 2
    assert np.allclose(variance, frame["total_uncertainty"] ** 2)

    frame_q, matrix = model.predict_uncertainty(X, return_quantiles=True, quantiles=[0.1, 0.9])
    assert matrix.shape == (4, 2)
    assert np.allclose(matrix[0], [0.1, 0.9])
    assert list(frame_q.columns)[:1] == ["pred"]

    scores = model.predict_uncertainty(X, uncertainty_for_opt=True)
    assert np.allclose(scores.to_numpy(), frame["knowledge_uncertainty"].to_numpy())
    assert not isinstance(scores, tuple)


def test_tabicl_epistemic_keeps_return_quantiles_and_the_default_stays_iqr(monkeypatch):
    from tabicl import TabICLRegressor

    from mother.ml.models.m_tabicl import TabICLRegressorMother

    def fake_fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fake_predict(self, X, output_type="mean", alphas=None, **kwargs):
        del self, kwargs
        rows = len(np.asarray(X))
        if output_type == "quantiles":
            levels = np.asarray(list(alphas), dtype=float)
            return np.tile(levels, (rows, 1))
        return np.zeros(rows)

    monkeypatch.setattr(TabICLRegressor, "fit", fake_fit)
    monkeypatch.setattr(TabICLRegressor, "predict", fake_predict)

    captured = {}

    def make_copula(marginals, params):
        captured["params"] = params
        assert params["fit_marginals"] is False
        assert not hasattr(marginals, "fit")
        return _FakeLaw()

    monkeypatch.setattr("mother.ml.models.m_tabicl.make_tabicl_copula", make_copula)

    X = np.arange(18, dtype=float).reshape(6, 3)
    y = np.arange(6, dtype=float)

    default = TabICLRegressorMother(n_estimators=2)
    default.fit(X, y)
    iqr_frame, iqr_matrix = default.predict_uncertainty(X, return_quantiles=True, quantiles=[0.1])
    assert iqr_matrix.shape == (6, 4)  # 0.1 plus 0.25, 0.5, 0.75
    assert iqr_frame["knowledge_uncertainty"].iloc[0] is None
    assert np.allclose(iqr_frame["total_uncertainty"], 0.75 - 0.25)
    iqr_scores = default.predict_uncertainty(X, uncertainty_for_opt=True)
    assert np.allclose(iqr_scores.to_numpy(), iqr_frame["total_uncertainty"].to_numpy())

    epistemic = TabICLRegressorMother(epistemic=True, n_quantiles=9, n_estimators=2)
    epistemic.fit(X, y)
    assert captured["params"]["fit_marginals"] is False
    split_frame, split_matrix = epistemic.predict_uncertainty(X, return_quantiles=True, quantiles=[0.1])
    assert split_matrix.shape == iqr_matrix.shape
    assert np.allclose(split_matrix, iqr_matrix)
    assert np.allclose(split_frame["knowledge_uncertainty"], 1.0)
    assert np.allclose(split_frame["data_uncertainty"], 2.0)
    scores = epistemic.predict_uncertainty(X, uncertainty_for_opt=True)
    assert np.allclose(scores.to_numpy(), 1.0)


def test_tabicl_set_params_does_not_forward_epistemic_keys(monkeypatch):
    from tabicl import TabICLRegressor

    from mother.ml.models.m_tabicl import TabICLRegressorMother

    seen = {}

    def spy_set_params(self, **params):
        seen["params"] = params
        return self

    monkeypatch.setattr(TabICLRegressor, "set_params", spy_set_params)
    model = TabICLRegressorMother(epistemic=True, epicl_size="small", n_quantiles=9)
    model.set_params(outlier_threshold=3.5, epistemic=False, n_quantiles=11)
    assert model.epistemic is False
    assert model.n_quantiles == 11
    assert seen["params"] == {"outlier_threshold": 3.5}
    assert "epistemic" not in seen["params"]
    with pytest.raises(ValueError, match="Unknown parameter"):
        model.set_params(not_a_parameter=1)


def test_kumo_medium_is_rejected_when_epistemic():
    pytest.importorskip("sdm")
    from mother.ml.models.m_kumo import KumoRegressorMother

    model = KumoRegressorMother(size="medium", epistemic=True)
    X = np.ones((4, 2))
    with pytest.raises(ValueError, match="medium"):
        model.fit(X, np.arange(4, dtype=float))


def test_kumo_epistemic_keeps_return_quantiles(monkeypatch):
    pytest.importorskip("sdm")
    from mother.ml.models.m_kumo import KumoRegressorMother

    monkeypatch.setattr("mother.ml.models.m_kumo.make_kumo_epi", lambda params: _FakeLaw())
    model = KumoRegressorMother(size="small", epistemic=True, num_estimators=2)
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]}, index=[10, 11, 12, 13])
    model.fit(X, pd.Series([0.0, 1.0, 0.0, 1.0], index=X.index))

    frame, matrix = model.predict_uncertainty(X, return_quantiles=True, quantiles=[0.2])
    assert list(matrix[0])[0] == 0.2
    assert 0.5 in list(matrix[0])
    assert list(frame.index) == [10, 11, 12, 13]
    assert np.allclose(frame["pred"], 0.5)
    assert np.allclose(frame["knowledge_uncertainty"], 1.0)
    scores = model.predict_uncertainty(X, uncertainty_for_opt=True)
    assert np.allclose(scores.to_numpy(), 1.0)
    assert list(scores.index) == [10, 11, 12, 13]
