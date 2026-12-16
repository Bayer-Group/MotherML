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
    assert iqr["mean_predictions"].isna().all()

    split = uncertainty_frame(
        pred=quantiles[:, 1],
        knowledge=np.array([1.0, 1.0]),
        data=np.array([2.0, 2.0]),
        total=np.array([np.sqrt(5.0), np.sqrt(5.0)]),
        index=index,
    )
    variance = split["knowledge_uncertainty"] ** 2 + split["data_uncertainty"] ** 2
    assert np.allclose(variance, split["total_uncertainty"] ** 2)

    with_mean = uncertainty_frame(
        pred=quantiles[:, 1],
        knowledge=np.array([1.0, 1.0]),
        data=np.array([2.0, 2.0]),
        total=np.array([np.sqrt(5.0), np.sqrt(5.0)]),
        index=index,
        mean=np.array([2.5, 3.5]),
    )
    assert list(with_mean["mean_predictions"]) == [2.5, 3.5]
    assert list(with_mean["pred"]) == [1.0, 2.0]  # the point prediction is not replaced by the mean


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


@pytest.mark.parametrize("extra", ["kumo", "tabicl", "tabpfn"])
def test_missing_epicl_names_the_extra_of_the_model(monkeypatch, extra):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "epicl" or name.startswith("epicl."):
            raise ImportError("no epicl")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    from mother.ml.models._epicl import require_epicl

    with pytest.raises(ExtrasDependencyImportError, match=rf"mother-ml\[{extra}\]"):
        require_epicl(extra)


class _FakeLaw:
    """Stand-in for an EpICL regressor. Quantiles and the split are both present."""

    def fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.full(len(np.asarray(X)), 0.3)  # the predictive mean, not the median 0.5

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


def test_tabicl_epicl_uncertainty_keeps_return_quantiles_and_the_default_stays_iqr(monkeypatch):
    from tabicl import TabICLRegressor

    from mother.ml.models.m_tabicl import TabICLRegressorMother

    def fake_fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fake_predict(self, X, output_type="mean", alphas=None, **kwargs):
        del self, kwargs
        rows = len(np.asarray(X))

        def one(kind):
            if kind == "quantiles":
                return np.tile(np.asarray(list(alphas), dtype=float), (rows, 1))
            return np.full(rows, 0.7)  # TabICL's standard "mean" output

        if isinstance(output_type, list):
            return {kind: one(kind) for kind in output_type}
        return one(output_type)

    monkeypatch.setattr(TabICLRegressor, "fit", fake_fit)
    monkeypatch.setattr(TabICLRegressor, "predict", fake_predict)

    captured = {}

    def make_copula(marginals, params, *, extra):
        captured["params"] = params
        assert params["fit_marginals"] is False
        assert not hasattr(marginals, "fit")
        return _FakeLaw()

    monkeypatch.setattr("mother.ml.models.m_tabicl.make_copula", make_copula)

    X = np.arange(18, dtype=float).reshape(6, 3)
    y = np.arange(6, dtype=float)

    default = TabICLRegressorMother(n_estimators=2)
    default.fit(X, y)
    iqr_frame, iqr_matrix = default.predict_uncertainty(X, return_quantiles=True, quantiles=[0.1])
    assert iqr_matrix.shape == (6, 4)  # 0.1 plus 0.25, 0.5, 0.75
    assert iqr_frame["knowledge_uncertainty"].iloc[0] is None
    assert iqr_frame["mean_predictions"].iloc[0] is None
    assert np.allclose(iqr_frame["total_uncertainty"], 0.75 - 0.25)
    # The point prediction is TabICL's own mean output, whatever quantile levels are asked for.
    assert np.allclose(iqr_frame["pred"], 0.7)
    iqr_scores = default.predict_uncertainty(X, uncertainty_for_opt=True)
    assert isinstance(iqr_scores, np.ndarray) and iqr_scores.ndim == 1
    assert np.allclose(iqr_scores, iqr_frame["total_uncertainty"].to_numpy())

    epicl_uncertainty = TabICLRegressorMother(epicl_uncertainty=True, n_quantiles=9, n_estimators=2)
    epicl_uncertainty.fit(X, y)
    assert captured["params"]["fit_marginals"] is False
    split_frame, split_matrix = epicl_uncertainty.predict_uncertainty(X, return_quantiles=True, quantiles=[0.1])
    assert split_matrix.shape == iqr_matrix.shape
    assert np.allclose(split_matrix, iqr_matrix)
    assert np.allclose(split_frame["knowledge_uncertainty"], 1.0)
    assert np.allclose(split_frame["data_uncertainty"], 2.0)
    assert np.allclose(split_frame["pred"], 0.7)
    assert np.allclose(split_frame["mean_predictions"].astype(float), 0.3)  # EpICL's own mean of the law
    scores = epicl_uncertainty.predict_uncertainty(X, uncertainty_for_opt=True)
    assert np.allclose(scores, 1.0)


def test_tabicl_set_params_does_not_forward_epicl_keys(monkeypatch):
    from tabicl import TabICLRegressor

    from mother.ml.models.m_tabicl import TabICLRegressorMother

    seen = {}

    def spy_set_params(self, **params):
        seen["params"] = params
        return self

    monkeypatch.setattr(TabICLRegressor, "set_params", spy_set_params)
    model = TabICLRegressorMother(epicl_uncertainty=True, epicl_size="small", n_quantiles=9)
    model.set_params(outlier_threshold=3.5, epicl_uncertainty=False, n_quantiles=11)
    assert model.epicl_uncertainty is False
    assert model.n_quantiles == 11
    assert seen["params"] == {"outlier_threshold": 3.5}
    assert "epicl_uncertainty" not in seen["params"]
    with pytest.raises(ValueError, match="Unknown parameter"):
        model.set_params(not_a_parameter=1)


def _fake_tabpfn(monkeypatch):
    pytest.importorskip("tabpfn")
    from tabpfn import TabPFNRegressor

    def fake_fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fake_predict(self, X, output_type="mean", quantiles=None, **kwargs):
        del self, kwargs
        rows = len(np.asarray(X))
        per_level = [np.full(rows, float(level)) for level in (quantiles or [])]
        if output_type == "quantiles":
            return per_level  # one array per level, as TabPFN returns them
        if output_type == "full":
            return {"mean": np.full(rows, 0.7), "quantiles": per_level}
        return np.full(rows, 0.7)

    monkeypatch.setattr(TabPFNRegressor, "fit", fake_fit)
    monkeypatch.setattr(TabPFNRegressor, "predict", fake_predict)
    return TabPFNRegressor


def test_tabpfn_quantile_marginals_are_rows_by_levels(monkeypatch):
    TabPFNRegressor = _fake_tabpfn(monkeypatch)
    from mother.ml.models._epicl import TabPFNQuantileMarginals

    regressor = TabPFNRegressor()
    quantiles = TabPFNQuantileMarginals(regressor).predict_quantiles(np.zeros((4, 2)), [0.1, 0.5, 0.9])
    assert quantiles.shape == (4, 3)
    assert np.allclose(quantiles[0], [0.1, 0.5, 0.9])


def test_tabpfn_epicl_uncertainty_keeps_return_quantiles_and_the_default_stays_iqr(monkeypatch):
    _fake_tabpfn(monkeypatch)
    from mother.ml.models.m_tabpfn import TabPFNRegressorMother

    captured = {}

    def make_copula(marginals, params, *, extra):
        captured["params"] = params
        assert not hasattr(marginals, "fit")
        assert marginals.predict_quantiles(np.zeros((2, 3)), [0.25, 0.75]).shape == (2, 2)
        return _FakeLaw()

    monkeypatch.setattr("mother.ml.models.m_tabpfn.make_copula", make_copula)

    X = pd.DataFrame(np.arange(18, dtype=float).reshape(6, 3), index=list("abcdef"))
    y = np.arange(6, dtype=float)

    default = TabPFNRegressorMother(n_estimators=2)
    default.fit(X, y)
    asked = [0.1]
    iqr_frame, iqr_matrix = default.predict_uncertainty(X, return_quantiles=True, quantiles=asked)
    assert asked == [0.1]  # the caller's list is not extended
    assert iqr_matrix.shape == (6, 4)  # 0.1 plus 0.25, 0.5, 0.75
    assert list(iqr_frame.index) == list("abcdef")
    assert iqr_frame["knowledge_uncertainty"].iloc[0] is None
    assert np.allclose(iqr_frame["total_uncertainty"], 0.75 - 0.25)
    assert np.allclose(iqr_frame["pred"], 0.7)
    assert np.allclose(default.predict_uncertainty(X, uncertainty_for_opt=True), 0.5)
    with pytest.raises(ValueError, match="epicl_uncertainty=True"):
        default.acquisition_batch(X, 2)

    model = TabPFNRegressorMother(epicl_uncertainty=True, n_quantiles=9, n_estimators=2)
    model.fit(X.to_numpy(), y)
    assert captured["params"]["fit_marginals"] is False
    assert captured["params"]["n_quantiles"] == 9
    assert captured["params"]["n_estimators"] == 2
    split_frame, split_matrix = model.predict_uncertainty(X.to_numpy(), return_quantiles=True, quantiles=[0.1])
    assert np.allclose(split_matrix, iqr_matrix)
    assert list(split_frame.index) == list(range(6))  # numpy input has no index to keep
    assert np.allclose(split_frame["knowledge_uncertainty"], 1.0)
    assert np.allclose(split_frame["data_uncertainty"], 2.0)
    assert np.allclose(split_frame["pred"], 0.7)  # TabPFN's own mean
    assert np.allclose(split_frame["mean_predictions"].astype(float), 0.3)  # EpICL's mean of the law
    assert np.allclose(model.predict_uncertainty(X.to_numpy(), uncertainty_for_opt=True), 1.0)
    assert model.predict_mean_quantiles(X.to_numpy()).shape == (6, 3)


def test_tabpfn_epicl_keys_stay_on_the_wrapper(monkeypatch):
    TabPFNRegressor = _fake_tabpfn(monkeypatch)
    from sklearn.base import clone

    from mother.ml.models.m_tabpfn import TabPFNRegressorMother

    seen = {}

    def spy_set_params(self, **params):
        seen["params"] = params
        return self

    model = TabPFNRegressorMother(epicl_uncertainty=True, epicl_size="large", n_quantiles=9, n_estimators=3)
    copy = clone(model)
    assert (copy.epicl_uncertainty, copy.epicl_size, copy.n_quantiles, copy.n_estimators) == (True, "large", 9, 3)

    monkeypatch.setattr(TabPFNRegressor, "set_params", spy_set_params)
    model.set_params(softmax_temperature=0.8, epicl_uncertainty=False, n_quantiles=11)
    assert model.epicl_uncertainty is False
    assert model.n_quantiles == 11
    assert model.get_params()["n_quantiles"] == 11
    assert seen["params"] == {"softmax_temperature": 0.8}


def test_kumo_medium_is_rejected_with_epicl_uncertainty():
    pytest.importorskip("sdm")
    from mother.ml.models.m_kumo import KumoRegressorMother

    model = KumoRegressorMother(size="medium", epicl_uncertainty=True)
    X = np.ones((4, 2))
    with pytest.raises(ValueError, match="medium"):
        model.fit(X, np.arange(4, dtype=float))


def test_kumo_epicl_uncertainty_keeps_return_quantiles(monkeypatch):
    pytest.importorskip("sdm")
    from mother.ml.models.m_kumo import KumoRegressorMother

    monkeypatch.setattr("mother.ml.models.m_kumo.make_kumo_epi", lambda params: _FakeLaw())
    model = KumoRegressorMother(size="small", epicl_uncertainty=True, num_estimators=2)
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [1.0, 0.0, 1.0, 0.0]}, index=[10, 11, 12, 13])
    model.fit(X, pd.Series([0.0, 1.0, 0.0, 1.0], index=X.index))

    frame, matrix = model.predict_uncertainty(X, return_quantiles=True, quantiles=[0.2])
    assert list(matrix[0])[0] == 0.2
    assert 0.5 in list(matrix[0])
    assert list(frame.index) == [10, 11, 12, 13]
    # pred is the mean (EpICL's KumoEpiRegressor.predict), not the median that sits in the matrix.
    assert np.allclose(frame["pred"], 0.3)
    assert np.allclose(frame["mean_predictions"].astype(float), 0.3)
    assert np.allclose(model.predict(X), 0.3)
    assert np.allclose(frame["knowledge_uncertainty"], 1.0)
    scores = model.predict_uncertainty(X, uncertainty_for_opt=True)
    assert isinstance(scores, np.ndarray) and scores.shape == (4,)
    assert np.allclose(scores, 1.0)


def test_kumo_default_pred_is_the_mean_of_the_999_quantiles(monkeypatch):
    pytest.importorskip("sdm")
    from mother.ml.models.m_kumo import KumoRegressorMother

    levels = np.arange(1, 1000) / 1000
    skewed = levels**3  # right-skewed: median 0.125, mean about 0.25
    table = pd.DataFrame(np.tile(skewed, (3, 1)), columns=[f"q{i:03d}" for i in range(1, 1000)])

    class _Table:
        def to_pandas(self):
            return table

    monkeypatch.setattr(KumoRegressorMother, "_predict_table", lambda self, X: _Table())
    model = KumoRegressorMother()
    model.model_ = object()  # marks it fitted for check_is_fitted
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0]}, index=[5, 6, 7])

    expected = float(skewed.mean())
    assert expected > 0.2
    assert np.allclose(model.predict(X), expected)

    frame = model.predict_uncertainty(X)
    assert np.allclose(frame["pred"], expected)
    assert not np.allclose(frame["pred"], skewed[499])  # not the median
    assert frame["mean_predictions"].isna().all()
    assert np.allclose(frame["total_uncertainty"], skewed[749] - skewed[249])

    frame_q, matrix = model.predict_uncertainty(X, return_quantiles=True, quantiles=[0.1])
    assert np.allclose(frame_q["pred"], expected)
    assert matrix.shape == (3, 4)  # 0.1, 0.25, 0.5, 0.75
