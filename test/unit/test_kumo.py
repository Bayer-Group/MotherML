"""Kumo, mostly with the real pretrained weights, on tiny data and on CPU.

``test_kumo_embedding.py`` and ``test_epicl.py`` replace the Kumo network with a fake. These tests
use the real checkpoints instead, so a broken download, a moved checkpoint, or a changed ``sdm`` or
``epicl`` interface fails here and not at the first real use.

They stay cheap enough for the default suite and need no GPU:

- ``device="cpu"`` is set explicitly, so the result does not depend on whether a GPU is present.
- Only the ``small`` checkpoints are used, with 30 context rows and ``num_estimators=1``.
- The Hub checks read metadata and one 423-byte file. The 110 MB checkpoints are downloaded by
  the first ``fit`` (a CI cache miss, or a fresh machine) and read from the Hugging Face cache after that.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
from optuna.trial import FixedTrial
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold

pytest.importorskip("sdm")
pytest.importorskip("torch")
huggingface_hub = pytest.importorskip("huggingface_hub")

from mother.ml import PipelineWithHyperparameterRooting  # noqa: E402
from mother.ml.models.m_kumo import (  # noqa: E402
    KumoClassifierMother,
    KumoEmbeddingTransformer,
    KumoRegressorMother,
)
from mother.optimization import MotherTuner  # noqa: E402

REPO_ID = "nvidia/Kumo-Tabular"
REVISION = "v1.0.1"  # the revision ``sdm.models.KumoTabular`` loads
CHECKPOINTS = ("small/regressor.pt", "small/classifier.pt")
MIN_CHECKPOINT_BYTES = 10_000_000
N_CONTEXT = 30
EMBEDDING_DIM = 512


@pytest.fixture(scope="module")
def tiny():
    """Forty rows: the first thirty are the context, the last ten are the query."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    y_regression = 2 * X["a"] - X["b"] + rng.normal(scale=0.1, size=40)
    y_class = pd.Series(np.where(X["a"] + X["b"] > 0, "pos", "neg"), index=X.index)
    return {
        "X_context": X.iloc[:N_CONTEXT],
        "X_query": X.iloc[N_CONTEXT:],
        "y_regression": y_regression,
        "y_class": y_class,
    }


@pytest.fixture(scope="module")
def regressor(tiny):
    model = KumoRegressorMother(size="small", num_estimators=1, device="cpu", random_state=0)
    return model.fit(tiny["X_context"], tiny["y_regression"].iloc[:N_CONTEXT])


def _epicl_regressor(**options) -> KumoRegressorMother:
    return KumoRegressorMother(
        size="small", epicl_uncertainty=True, num_estimators=1, n_draws=4, device="cpu", random_state=0, **options
    )


@pytest.fixture(scope="module")
def epicl_regressor(tiny):
    return _epicl_regressor().fit(tiny["X_context"], tiny["y_regression"].iloc[:N_CONTEXT])


def _rmse_against_the_mean(model, tiny) -> tuple[float, float]:
    """RMSE of ``model`` on the query rows, and the RMSE of predicting the context mean."""
    truth = tiny["y_regression"].iloc[N_CONTEXT:].to_numpy()
    rmse = float(np.sqrt(np.mean((model.predict(tiny["X_query"]) - truth) ** 2)))
    baseline = float(np.sqrt(np.mean((tiny["y_regression"].iloc[:N_CONTEXT].mean() - truth) ** 2)))
    return rmse, baseline


def _cached_checkpoint(filename: str) -> str:
    """Path of ``filename`` in the local Hugging Face cache, without touching the network."""
    return huggingface_hub.hf_hub_download(REPO_ID, filename, revision=REVISION, local_files_only=True)


needs_hub = pytest.mark.skipif(huggingface_hub.constants.HF_HUB_OFFLINE, reason="HF_HUB_OFFLINE is set")


@needs_hub
def test_pinned_checkpoints_exist_on_the_hub():
    api = huggingface_hub.HfApi()
    for filename in (*CHECKPOINTS, "config.json"):
        assert api.file_exists(REPO_ID, filename, revision=REVISION), f"{filename} is missing at {REVISION}"


@needs_hub
def test_hub_download_into_an_empty_cache(tmp_path):
    """The Hub is reachable and serves the pinned revision, using a cache that starts empty."""
    path = huggingface_hub.hf_hub_download(REPO_ID, "config.json", revision=REVISION, cache_dir=tmp_path)
    assert str(path).startswith(str(tmp_path))
    with open(path) as handle:
        assert isinstance(json.load(handle), dict)


def test_regressor_fit_leaves_a_checkpoint_in_the_cache(regressor):
    assert os.path.getsize(_cached_checkpoint("small/regressor.pt")) > MIN_CHECKPOINT_BYTES


def test_regressor_predicts_better_than_the_mean(regressor, tiny):
    prediction = regressor.predict(tiny["X_query"])
    assert prediction.shape == (len(tiny["X_query"]),)
    assert np.isfinite(prediction).all()
    rmse, baseline = _rmse_against_the_mean(regressor, tiny)
    assert rmse < 0.5 * baseline


def test_regressor_quantiles_are_ordered_and_match_the_prediction(regressor, tiny):
    frame, quantiles = regressor.predict_uncertainty(tiny["X_query"], return_quantiles=True)
    assert quantiles.shape == (len(tiny["X_query"]), 3)
    assert (np.diff(quantiles, axis=1) >= 0).all()
    assert np.isfinite(frame["total_uncertainty"].to_numpy(dtype=float)).all()
    assert (frame["total_uncertainty"].to_numpy(dtype=float) > 0).all()
    np.testing.assert_allclose(frame["pred"].to_numpy(dtype=float), regressor.predict(tiny["X_query"]))


def test_classifier_fit_and_predict_with_string_labels(tiny):
    y = tiny["y_class"]
    model = KumoClassifierMother(size="small", num_estimators=1, device="cpu", random_state=0)
    model.fit(tiny["X_context"], y.iloc[:N_CONTEXT])
    assert os.path.getsize(_cached_checkpoint("small/classifier.pt")) > MIN_CHECKPOINT_BYTES

    probabilities = model.predict_proba(tiny["X_query"])
    assert probabilities.shape == (len(tiny["X_query"]), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    predicted = model.predict(tiny["X_query"])
    assert set(predicted) <= {"neg", "pos"}
    assert float(np.mean(predicted == y.iloc[N_CONTEXT:].to_numpy())) >= 0.8


def test_epicl_uncertainty_splits_into_knowledge_and_data(epicl_regressor, tiny):
    frame = epicl_regressor.predict_uncertainty(tiny["X_query"])

    knowledge = frame["knowledge_uncertainty"].to_numpy(dtype=float)
    data = frame["data_uncertainty"].to_numpy(dtype=float)
    total = frame["total_uncertainty"].to_numpy(dtype=float)
    assert np.isfinite(np.stack([knowledge, data, total])).all()
    assert (knowledge >= 0).all() and (data >= 0).all()
    np.testing.assert_allclose(total**2, knowledge**2 + data**2, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(frame["pred"].to_numpy(dtype=float), frame["mean_predictions"].to_numpy(dtype=float))

    mean_quantiles = epicl_regressor.predict_mean_quantiles(tiny["X_query"])
    assert mean_quantiles.shape == (len(tiny["X_query"]), 3)
    assert (np.diff(mean_quantiles, axis=1) >= 0).all()


def test_epicl_uncertainty_for_opt_and_quantiles(epicl_regressor, tiny):
    """``uncertainty_for_opt`` is the knowledge column that Bayesian optimization uses."""
    X_query = tiny["X_query"]
    frame, quantiles = epicl_regressor.predict_uncertainty(X_query, return_quantiles=True)
    assert quantiles.shape == (len(X_query), 3)
    assert (np.diff(quantiles, axis=1) >= 0).all()

    for_opt = epicl_regressor.predict_uncertainty(X_query, uncertainty_for_opt=True)
    assert for_opt.shape == (len(X_query),)
    np.testing.assert_allclose(for_opt, frame["knowledge_uncertainty"].to_numpy(dtype=float))


@pytest.mark.parametrize("option", [{"kv_cache": True}, {"latent": True}], ids=["kv_cache", "latent"])
def test_epicl_options_still_predict_with_sensible_uncertainty(tiny, option):
    model = _epicl_regressor(**option).fit(tiny["X_context"], tiny["y_regression"].iloc[:N_CONTEXT])
    rmse, baseline = _rmse_against_the_mean(model, tiny)
    assert rmse < 0.5 * baseline

    frame = model.predict_uncertainty(tiny["X_query"])
    uncertainties = frame[["knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]].to_numpy(dtype=float)
    assert np.isfinite(uncertainties).all()
    assert (uncertainties >= 0).all()


def test_acquisition_batch_returns_distinct_pool_positions(epicl_regressor, tiny):
    pool = tiny["X_query"]
    batch = epicl_regressor.acquisition_batch(pool, 3)
    assert batch.shape == (3,)
    assert np.issubdtype(batch.dtype, np.integer)
    assert len(set(batch.tolist())) == 3
    assert ((batch >= 0) & (batch < len(pool))).all()

    np.testing.assert_array_equal(epicl_regressor.acquisition_batch(pool, 3), batch)  # deterministic
    assert epicl_regressor.acquisition_batch(pool, 1)[0] == batch[0]  # greedy: the first pick does not change
    assert sorted(epicl_regressor.acquisition_batch(pool, len(pool))) == list(range(len(pool)))

    scored_elsewhere = epicl_regressor.acquisition_batch(pool, 3, X_score=tiny["X_context"])
    assert len(set(scored_elsewhere.tolist())) == 3


def test_acquisition_batch_picks_the_far_out_point_first(epicl_regressor, tiny):
    """A row that repeats the context is not informative. A row far from every context row is."""
    outlier = pd.DataFrame([[8.0, 8.0, 8.0, 8.0]], columns=tiny["X_query"].columns)
    pool = pd.concat([tiny["X_context"].iloc[[0]], tiny["X_query"].iloc[:4], outlier], ignore_index=True)
    first = epicl_regressor.acquisition_batch(pool, 1, X_score=pool)[0]
    assert first == len(pool) - 1


def test_acquisition_batch_validates_its_inputs(epicl_regressor, regressor, tiny):
    with pytest.raises(ValueError, match="larger than the pool"):
        epicl_regressor.acquisition_batch(tiny["X_query"], len(tiny["X_query"]) + 1)
    with pytest.raises(ValueError, match="requires epicl_uncertainty=True"):
        regressor.acquisition_batch(tiny["X_query"], 2)
    with pytest.raises(ValueError, match="requires epicl_uncertainty=True"):
        regressor.predict_mean_quantiles(tiny["X_query"])


def test_embedding_transformer_returns_the_checkpoint_embedding_width(tiny):
    transformer = KumoEmbeddingTransformer(
        model_type="regression", n_folds=3, random_state=0, size="small", num_estimators=1, device="cpu"
    )
    transformer.fit(tiny["X_context"], tiny["y_regression"].iloc[:N_CONTEXT])
    embeddings = transformer.transform(tiny["X_query"])
    assert embeddings.shape == (len(tiny["X_query"]), EMBEDDING_DIM)
    assert np.isfinite(embeddings.to_numpy(dtype=float)).all()
    assert len(transformer.get_feature_names_out()) == EMBEDDING_DIM


@pytest.mark.parametrize("kv_cache", [False, True], ids=["no_cache", "kv_cache"])
def test_embedding_transformer_with_epicl(tiny, kv_cache):
    transformer = KumoEmbeddingTransformer(
        model_type="regression",
        n_folds=3,
        random_state=0,
        size="small",
        num_estimators=1,
        n_draws=4,
        device="cpu",
        epicl_uncertainty=True,
        kv_cache=kv_cache,
    )
    transformer.fit(tiny["X_context"], tiny["y_regression"].iloc[:N_CONTEXT])
    embeddings = transformer.transform(tiny["X_query"])
    assert embeddings.shape == (len(tiny["X_query"]), EMBEDDING_DIM)
    assert np.isfinite(embeddings.to_numpy(dtype=float)).all()


def test_search_space_offers_medium_only_without_epicl(tiny):
    """EpICL ships small and large checkpoints, so ``medium`` is not offered to it. No weights are loaded."""
    X, y = tiny["X_context"], tiny["y_regression"].iloc[:N_CONTEXT]
    plain = KumoRegressorMother(device="cpu")
    assert plain.get_hyperparameter_space(X, y, FixedTrial({"size": "medium"})) == {"size": "medium"}
    prefixed = plain.get_hyperparameter_space(X, y, FixedTrial({"est__size": "small"}), prefix="est__")
    assert prefixed == {"est__size": "small"}
    with pytest.raises(ValueError):
        _epicl_regressor().get_hyperparameter_space(X, y, FixedTrial({"size": "medium"}))


def test_mother_tuner_runs_with_the_real_weights(tiny):
    """A short study through ``MotherTuner``, restricted to the small checkpoint so nothing else downloads."""
    pipeline = PipelineWithHyperparameterRooting(
        [("regressor", KumoRegressorMother(size="small", num_estimators=1, device="cpu", random_state=0))]
    )

    def space(trial, X, y):
        return {
            "regressor__size": trial.suggest_categorical("regressor__size", ["small"]),
            "regressor__num_estimators": trial.suggest_int("regressor__num_estimators", 1, 2),
        }

    tuner = MotherTuner(
        scorer="neg_root_mean_squared_error", n_trials_optuna=3, n_startup_trials=1, n_threads_optuna=1, seed=0
    )
    best = tuner.optimize(
        estimator=pipeline,
        X=tiny["X_context"],
        y=tiny["y_regression"].iloc[:N_CONTEXT],
        cross_validation=KFold(2, shuffle=True, random_state=0),
        hyperparameter_space_function=space,
        default_parameters={"regressor__size": "small", "regressor__num_estimators": 1},
    )
    assert len(tuner.study.trials) == 3
    assert np.isfinite(tuner.study.best_value)
    assert np.isfinite(best.predict(tiny["X_query"])).all()


# ----------------------------------------------------------------------------------------------------------------------
# The checks that TabPFN and TabICL have as well: parameters, invalid input, data containers and class labels
# ----------------------------------------------------------------------------------------------------------------------

ESTIMATORS = [KumoRegressorMother, KumoClassifierMother]
ESTIMATOR_IDS = ["regressor", "classifier"]


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_default_parameters_and_prefix(estimator):
    defaults = estimator().default_parameters()
    assert defaults == {"size": "small", "device": None, "pretrained": True, "random_state": None}
    assert estimator().default_parameters(prefix="est__") == {f"est__{key}": value for key, value in defaults.items()}


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_set_and_get_params(estimator):
    model = estimator()
    assert model.set_params(size="large", num_estimators=2) is model
    params = model.get_params()
    assert params["size"] == "large"
    assert params["num_estimators"] == 2
    assert params["pretrained"] is True
    assert model.size == "large"


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_set_params_raises_error_on_unknown_keys(estimator):
    with pytest.raises(ValueError, match="Unknown parameter 'not_a_parameter'"):
        estimator().set_params(not_a_parameter=1)


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=ESTIMATOR_IDS)
@pytest.mark.parametrize("invalid_input", [(None, None), (1, 2), (0.1, 0.2)], ids=["None", "int", "float"])
def test_invalid_input_raises(estimator, invalid_input):
    with pytest.raises(TypeError):
        estimator(device="cpu").fit(*invalid_input)


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_empty_and_mismatched_input_raise(estimator):
    model = estimator(device="cpu")
    with pytest.raises(ValueError, match="must not be empty"):
        model.fit(pd.DataFrame({"a": []}), pd.Series([], dtype=float))
    with pytest.raises(ValueError, match="length mismatch"):
        model.fit(pd.DataFrame({"a": [1.0, 2.0, 3.0]}), pd.Series([0.0, 1.0]))


@pytest.mark.parametrize("estimator", ESTIMATORS, ids=ESTIMATOR_IDS)
def test_predict_before_fit_raises(estimator, tiny):
    with pytest.raises(NotFittedError):
        estimator(device="cpu").predict(tiny["X_query"])


def test_classifier_search_space_offers_all_sizes(tiny):
    X, y = tiny["X_context"], tiny["y_class"].iloc[:N_CONTEXT]
    model = KumoClassifierMother(device="cpu")
    assert model.get_hyperparameter_space(X, y, FixedTrial({"size": "medium"})) == {"size": "medium"}
    assert model.get_hyperparameter_space(X, y, FixedTrial({"est__size": "large"}), prefix="est__") == {
        "est__size": "large"
    }


def test_set_params_after_fit_does_not_change_the_fitted_model(regressor, tiny):
    before = regressor.predict(tiny["X_query"])
    regressor.set_params(size="large", num_estimators=5)
    assert (regressor.size, regressor.num_estimators) == ("small", 1)
    np.testing.assert_array_equal(regressor.predict(tiny["X_query"]), before)


def test_predictions_do_not_depend_on_the_container_of_x(regressor, tiny):
    """A model fitted on a DataFrame predicts the same for an array, a list, and a frame with other column names."""
    X_query = tiny["X_query"]
    expected = regressor.predict(X_query)
    for container in (X_query.to_numpy(), X_query.to_numpy().tolist(), X_query.set_axis(list("wxyz"), axis=1)):
        np.testing.assert_allclose(regressor.predict(container), expected, rtol=1e-5, atol=1e-6)


def test_predict_with_the_wrong_number_of_features_raises(regressor, tiny):
    with pytest.raises(ValueError):
        regressor.predict(tiny["X_query"].iloc[:, :3])


@pytest.mark.parametrize("container", ["numpy", "list"])
def test_fit_accepts_arrays_and_lists(tiny, container):
    X = tiny["X_context"].to_numpy()
    y = tiny["y_regression"].iloc[:N_CONTEXT].to_numpy()
    if container == "list":
        X, y = X.tolist(), y.tolist()
    model = KumoRegressorMother(size="small", num_estimators=1, device="cpu", random_state=0).fit(X, y)
    assert list(model.feature_names_in_) == ["f0", "f1", "f2", "f3"]
    assert model.n_features_in_ == 4
    rmse, baseline = _rmse_against_the_mean(model, tiny)
    assert rmse < 0.5 * baseline


def test_multiclass_probabilities_follow_the_order_of_classes(tiny):
    """Three labels, given in a non-alphabetical first-seen order: the columns follow ``classes_``."""
    score = tiny["X_context"]["a"] + tiny["X_context"]["b"]
    labels = np.where(score < -0.7, "low", np.where(score > 0.7, "high", "mid"))
    assert len(set(labels)) == 3
    model = KumoClassifierMother(size="small", num_estimators=1, device="cpu", random_state=0)
    model.fit(tiny["X_context"], labels)
    assert list(model.classes_) == list(dict.fromkeys(labels))

    probabilities = model.predict_proba(tiny["X_query"])
    assert probabilities.shape == (len(tiny["X_query"]), 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(model.predict(tiny["X_query"]), model.classes_[probabilities.argmax(axis=1)])


def test_embedding_transformer_classification_with_groups_arrays_and_one_column(tiny):
    X = tiny["X_context"].to_numpy()
    y = tiny["y_class"].iloc[:N_CONTEXT].to_numpy()
    groups = np.arange(N_CONTEXT) // 3
    transformer = KumoEmbeddingTransformer(
        model_type="classification",
        n_folds=2,
        random_state=0,
        size="small",
        num_estimators=1,
        device="cpu",
        return_separate_columns=False,
    )
    transformer.fit(X, y, groups=groups)

    assert transformer.train_embeddings_.shape == (N_CONTEXT, EMBEDDING_DIM)
    assert np.isfinite(transformer.train_embeddings_).all()
    embeddings = transformer.transform(tiny["X_query"].to_numpy())
    assert list(embeddings.columns) == ["kumoembedding"]
    assert len(embeddings) == len(tiny["X_query"])
    assert all(len(vector) == EMBEDDING_DIM for vector in embeddings["kumoembedding"])
    assert list(transformer.get_feature_names_out()) == ["kumoembedding"]
