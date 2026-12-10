"""predict_uncertainty of the CatBoost models accepts numpy input, e.g. from sklearn transformers in a pipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from mother.ml.core import (
    ColumnTransformerWithHyperparameterRooting,
    PipelineWithHyperparameterRooting,
)
from mother.ml.models.m_catboost import (
    CatboostClassifierMother,
    CatboostGaussianProcessRegressorMother,
    CatboostRankerMother,
    CatboostRegressorMother,
    ranker_predict_uncertainty_for_groups,
)

N_ROWS = 64
CATBOOST_KWARGS = {"iterations": 20, "verbose": 0, "thread_count": 1}


@pytest.fixture(scope="module")
def data() -> dict:
    rng = np.random.default_rng(0)
    index = pd.Index([f"row_{i}" for i in range(N_ROWS)])
    X = pd.DataFrame(rng.normal(size=(N_ROWS, 4)), columns=[f"f{i}" for i in range(4)], index=index)
    y = pd.Series(2 * X["f0"] + rng.normal(size=N_ROWS), index=index)
    binary = (y > 0).astype(int)
    return {
        "X": X,
        "regression": y,
        "multi_target": pd.DataFrame({"a": y, "b": -y}),
        "binary": binary,
        "multiclass": pd.Series(np.digitize(y, [-1, 1]), index=index),
        "multi_label": pd.DataFrame({"a": binary, "b": 1 - binary}),
        "groups": np.repeat(np.arange(N_ROWS // 8), 8),
    }


def _fit(model, data: dict, target: str):
    if isinstance(model, CatboostRankerMother):
        return model.fit(data["X"], data["multiclass"], group_id=data["groups"])
    return model.fit(data["X"], data[target])


@pytest.mark.parametrize(
    "make_model, target, predict_kwargs",
    [
        (lambda: CatboostRegressorMother(**CATBOOST_KWARGS), "regression", {}),
        (lambda: CatboostRegressorMother(**CATBOOST_KWARGS), "regression", {"uncertainty_for_opt": True}),
        (lambda: CatboostRegressorMother(**CATBOOST_KWARGS, loss_function="RMSEWithUncertainty"), "regression", {}),
        (lambda: CatboostRegressorMother(**CATBOOST_KWARGS, quantiles=[0.25, 0.5, 0.75]), "regression", {}),
        (lambda: CatboostRegressorMother(**CATBOOST_KWARGS, target_type="multi_target"), "multi_target", {}),
        (lambda: CatboostGaussianProcessRegressorMother(**{**CATBOOST_KWARGS, "iterations": 120}), "regression", {}),
        (lambda: CatboostClassifierMother(**CATBOOST_KWARGS), "binary", {}),
        (
            lambda: CatboostClassifierMother(**CATBOOST_KWARGS, model_type="classification_multiclass"),
            "multiclass",
            {},
        ),
        (lambda: CatboostClassifierMother(**CATBOOST_KWARGS, target_type="multi_target"), "multi_label", {}),
        (lambda: CatboostRankerMother(**CATBOOST_KWARGS), "ranking", {}),
        (lambda: CatboostRankerMother(**CATBOOST_KWARGS), "ranking", {"use_ranks": True, "return_quantiles": True}),
    ],
)
def test_numpy_input_gives_the_dataframe_result_with_a_range_index(data, make_model, target, predict_kwargs):
    model = _fit(make_model(), data, target)

    from_frame = model.predict_uncertainty(data["X"], **predict_kwargs)
    from_numpy = model.predict_uncertainty(data["X"].to_numpy(), **predict_kwargs)

    if isinstance(from_frame, np.ndarray):
        np.testing.assert_allclose(from_numpy, from_frame)
        return
    assert list(from_frame.index) == list(data["X"].index)
    assert list(from_numpy.index) == list(range(N_ROWS))
    pd.testing.assert_frame_equal(
        from_numpy.reset_index(drop=True).astype(float), from_frame.reset_index(drop=True).astype(float)
    )


def test_ranker_group_helper_accepts_numpy_input(data):
    model = _fit(CatboostRankerMother(**CATBOOST_KWARGS), data, "ranking")

    from_frame = ranker_predict_uncertainty_for_groups(model, data["X"], data["groups"], use_ranks=True)
    from_numpy = ranker_predict_uncertainty_for_groups(model, data["X"].to_numpy(), data["groups"], use_ranks=True)

    assert list(from_numpy.index) == list(range(N_ROWS))
    pd.testing.assert_frame_equal(
        from_numpy.reset_index(drop=True).astype(float), from_frame.reset_index(drop=True).astype(float)
    )


def test_pipeline_with_a_numpy_transformer_predicts_uncertainty(data):
    pipeline = PipelineWithHyperparameterRooting(
        [
            ("scale", ColumnTransformerWithHyperparameterRooting([("num", StandardScaler(), list(data["X"].columns))])),
            ("model", CatboostRegressorMother(**CATBOOST_KWARGS)),
        ]
    ).fit(data["X"], data["regression"])

    result = pipeline.predict_uncertainty(data["X"])

    assert len(result) == N_ROWS
    assert list(result.columns) == [
        "pred",
        "mean_predictions",
        "knowledge_uncertainty",
        "data_uncertainty",
        "total_uncertainty",
    ]
