import pickle

import numpy as np
import pandas as pd
import pytest
import sklearn.base as sk_base
from scipy.special import rel_entr
from sklearn.base import BaseEstimator, MetaEstimatorMixin
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from mother.ml.core import AbstractMotherPipeline
from mother.ml.ensembles.cvEnsemble import (
    CVEnsembleClassifierMother,
    EnsembleAverageUncertaintyClassifier,
    EnsembleDerivedUncertaintyClassifier,
    EnsembleDerivedUncertaintyMethod,
)
from mother.pipeline_utils import mother_cv

AGGREGATION_STRATEGIES = ["average"]
UNCERTAINTY_METHODS = [
    EnsembleDerivedUncertaintyMethod.ENTROPY,
    EnsembleDerivedUncertaintyMethod.VARIANCE,
    EnsembleDerivedUncertaintyMethod.DISAGREEMENT,
]


class _FakeClassifier(AbstractMotherPipeline, BaseEstimator):
    """Minimal fitted classifier exposing the ``predict_uncertainty`` contract used by the ensemble."""

    def __init__(self, probas, uncertainties, classes, data_uncertainties=None, total_uncertainties=None):
        self.probas = np.asarray(probas, dtype=float)
        self.uncertainties = np.asarray(uncertainties, dtype=float)
        self.classes_ = np.asarray(classes)
        self.n_features_in_ = self.probas.shape[1]
        self.feature_names_in_ = [f"f{i}" for i in range(self.n_features_in_)]
        self.data_uncertainties = None if data_uncertainties is None else np.asarray(data_uncertainties, dtype=float)
        self.total_uncertainties = None if total_uncertainties is None else np.asarray(total_uncertainties, dtype=float)

    def fit(self, X, y=None):
        return self

    def get_params(self, deep=True):
        return {
            "param_1_key": "param_1_value",
            "param_2_key": "param_2_value",
        }

    def set_params(self, **params):
        return self

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        return {}

    def predict_proba(self, X):
        probas = self.probas[: len(X)]
        columns = {f"proba_{i}": probas[:, i] for i in range(probas.shape[1])}
        return pd.DataFrame(columns)

    def predict_uncertainty(self, X, **kwargs):
        probas = self.probas[: len(X)]
        labels = self.classes_[np.argmax(probas, axis=1)]
        columns = {f"proba_{i}": probas[:, i] for i in range(probas.shape[1])}
        prediction = {
            "pred": labels,
            **columns,
            "prefix_knowledge_uncertainty": self.uncertainties[: len(X)],
        }
        if self.data_uncertainties is not None:
            prediction["prefix_data_uncertainty"] = self.data_uncertainties[: len(X)]
        if self.total_uncertainties is not None:
            prediction["prefix_total_uncertainty"] = self.total_uncertainties[: len(X)]
        return pd.DataFrame(prediction)


class _ClassifierWithoutKnowledgeUncertaintyValues(AbstractMotherPipeline, BaseEstimator):
    def __init__(self, probas, classes):
        self.probas = np.asarray(probas, dtype=float)
        self.classes_ = np.asarray(classes)
        self.n_features_in_ = self.probas.shape[1]
        self.feature_names_in_ = [f"f{i}" for i in range(self.n_features_in_)]

    def fit(self, X, y=None):
        return self

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        return {}

    def predict_proba(self, X):
        probas = self.probas[: len(X)]
        columns = {f"proba_{i}": probas[:, i] for i in range(probas.shape[1])}
        return pd.DataFrame(columns)

    def predict_uncertainty(self, X, **kwargs):
        probas = self.probas[: len(X)]
        labels = self.classes_[np.argmax(probas, axis=1)]
        columns = {f"proba_{i}": probas[:, i] for i in range(probas.shape[1])}
        return pd.DataFrame({"pred": labels, **columns, "prefix_knowledge_uncertainty": np.nan})


class _ClassifierWithoutClasses(AbstractMotherPipeline, BaseEstimator):
    def __init__(self):
        self.fitted_ = True

    def fit(self, X, y=None):
        return self

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        return {}

    def predict_uncertainty(self, X, y=None):
        return pd.DataFrame()


class _ClassifierWithoutPredictUncertainty(BaseEstimator):
    def __init__(self):
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        return {}


class _UnfittedClassifier(AbstractMotherPipeline, BaseEstimator):
    """Estimator without any fitted attribute, so ``check_is_fitted`` fails."""

    def fit(self, X, y=None):
        return self

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        return {}


@pytest.fixture
def binary_probas():
    first = np.array([[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]])
    second = np.array([[0.7, 0.3], [0.4, 0.6], [0.3, 0.7]])
    return first, second


@pytest.fixture
def multiclass_probas():
    first = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    second = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.3, 0.1, 0.6]])
    return first, second


@pytest.fixture
def knowledge_uncertainties():
    first = np.array([0.1, 0.3, 0.5])
    second = np.array([0.3, 0.5, 0.7])
    return first, second


@pytest.fixture
def X():
    return pd.DataFrame({"f0": [0.0, 1.0, 2.0], "f1": [3.0, 4.0, 5.0]})


@pytest.fixture
def binary_ensemble(binary_probas, knowledge_uncertainties):
    first_proba, second_proba = binary_probas
    first_unc, second_unc = knowledge_uncertainties
    return EnsembleDerivedUncertaintyClassifier(
        [
            _FakeClassifier(first_proba, first_unc, classes=[0, 1]),
            _FakeClassifier(second_proba, second_unc, classes=[0, 1]),
        ]
    )


@pytest.fixture
def multiclass_ensemble(multiclass_probas, knowledge_uncertainties):
    first_proba, second_proba = multiclass_probas
    first_unc, second_unc = knowledge_uncertainties
    return EnsembleDerivedUncertaintyClassifier(
        [
            _FakeClassifier(first_proba, first_unc, classes=[0, 1, 2]),
            _FakeClassifier(second_proba, second_unc, classes=[0, 1, 2]),
        ]
    )


def _expected_uncertainty(probas: np.ndarray, method: EnsembleDerivedUncertaintyMethod) -> np.ndarray:
    if method == EnsembleDerivedUncertaintyMethod.VARIANCE:
        return np.var(probas, axis=0).mean(axis=1)
    ensemble_probas = np.mean(probas, axis=0)
    if method == EnsembleDerivedUncertaintyMethod.ENTROPY:
        total_uncertainty = -np.sum(rel_entr(ensemble_probas, 1.0), axis=-1)
        data_uncertainty = np.mean(-np.sum(rel_entr(probas, 1.0), axis=-1), axis=0)
        return total_uncertainty - data_uncertainty
    return np.sum([np.sum(rel_entr(member, ensemble_probas), axis=1) for member in probas], axis=0)


class TestEnsembleClassifierInitialization:
    def test_initialization(self, binary_ensemble):
        assert binary_ensemble is not None
        assert len(binary_ensemble.estimators) == 2

    def test_base_class_is_abstract(self):
        with pytest.raises(TypeError, match="abstract"):
            CVEnsembleClassifierMother([])

    def test_single_estimator_raises(self, binary_probas, knowledge_uncertainties):
        with pytest.raises(ValueError, match=r"At least two estimators"):
            EnsembleDerivedUncertaintyClassifier(
                [_FakeClassifier(binary_probas[0], knowledge_uncertainties[0], classes=[0, 1])]
            )

    def test_empty_estimator_list_raises(self):
        with pytest.raises(ValueError, match=r"At least two estimators"):
            EnsembleDerivedUncertaintyClassifier([])

    def test_unfitted_estimator_raises(self):
        with pytest.raises(ValueError, match=r"is not fitted"):
            EnsembleDerivedUncertaintyClassifier(
                [
                    _UnfittedClassifier(),
                    _UnfittedClassifier(),
                ]
            )

    def test_noncallable_predict_uncertainty_raises(self, binary_probas, knowledge_uncertainties):
        with pytest.raises(ValueError, match=r"must have a 'predict_uncertainty' method"):
            EnsembleDerivedUncertaintyClassifier(
                [
                    _ClassifierWithoutPredictUncertainty(),
                    _ClassifierWithoutPredictUncertainty(),
                ]
            )

    def test_missing_class_labels_raise(self, binary_probas, knowledge_uncertainties):
        with pytest.raises(ValueError, match=r"must have a 'classes_' attribute"):
            EnsembleDerivedUncertaintyClassifier(
                [
                    _ClassifierWithoutClasses(),
                    _ClassifierWithoutClasses(),
                ]
            )

    def test_estimators_must_have_same_type(self, binary_probas, knowledge_uncertainties):
        first_proba, second_proba = binary_probas
        first_unc, second_unc = knowledge_uncertainties
        with pytest.raises(ValueError, match=r"must be of type _FakeClassifier"):
            EnsembleDerivedUncertaintyClassifier(
                [
                    _FakeClassifier(first_proba, first_unc, classes=[0, 1]),
                    _ClassifierWithoutClasses(),
                ]
            )

    def test_inconsistent_class_labels_raise(self, binary_probas, knowledge_uncertainties):
        first_proba, second_proba = binary_probas
        first_unc, second_unc = knowledge_uncertainties
        with pytest.raises(ValueError, match=r"same class labels"):
            EnsembleDerivedUncertaintyClassifier(
                [
                    _FakeClassifier(first_proba, first_unc, classes=[0, 1]),
                    _FakeClassifier(second_proba, second_unc, classes=["active", "inactive"]),
                ]
            )


class TestSklearnCompatibility:
    def test_pickle_round_trip_preserves_fitted_state(self, binary_ensemble, X, tmp_path):
        expected_proba = binary_ensemble.predict_proba(X)
        expected_pred = binary_ensemble.predict(X)
        expected_uncertainty = binary_ensemble.predict_uncertainty(X)
        model_path = tmp_path / "ensemble.pkl"

        with model_path.open("wb") as model_file:
            pickle.dump(binary_ensemble, model_file)
        with model_path.open("rb") as model_file:
            restored = pickle.load(model_file)

        assert restored is not binary_ensemble
        assert type(restored) is type(binary_ensemble)
        np.testing.assert_array_equal(restored.classes_, binary_ensemble.classes_)
        assert len(restored.estimators) == len(binary_ensemble.estimators)
        for original, loaded in zip(binary_ensemble.estimators, restored.estimators):
            assert type(loaded) is type(original)
            assert loaded.get_params() == original.get_params()
            np.testing.assert_array_equal(loaded.classes_, original.classes_)

        np.testing.assert_array_equal(restored.predict_proba(X), expected_proba)
        np.testing.assert_array_equal(restored.predict(X), expected_pred)
        pd.testing.assert_frame_equal(restored.predict_uncertainty(X), expected_uncertainty)

    def test_cloning_preserves_fitted_state(self, binary_ensemble, X):
        clone = sk_base.clone(binary_ensemble)
        assert clone is not binary_ensemble
        assert clone.estimators is not binary_ensemble.estimators
        for original, cloned in zip(binary_ensemble.estimators, clone.estimators):
            assert cloned is not original
            assert original.get_params() == cloned.get_params()
            np.testing.assert_array_equal(cloned.classes_, original.classes_)

        expected_proba = binary_ensemble.predict_proba(X)
        expected_pred = binary_ensemble.predict(X)
        np.testing.assert_array_equal(clone.predict_proba(X), expected_proba)
        np.testing.assert_array_equal(clone.predict(X), expected_pred)

    def test_classifier_recognition(self, binary_ensemble):
        assert sk_base.is_classifier(binary_ensemble)

    def test_concrete_variants_inherit_meta_estimator_base(self, binary_ensemble):
        averaging_ensemble = EnsembleAverageUncertaintyClassifier(binary_ensemble.estimators)
        assert isinstance(binary_ensemble, CVEnsembleClassifierMother)
        assert isinstance(averaging_ensemble, CVEnsembleClassifierMother)
        assert isinstance(binary_ensemble, MetaEstimatorMixin)
        assert isinstance(averaging_ensemble, MetaEstimatorMixin)
        assert sk_base.is_classifier(averaging_ensemble)

    def test_only_single_output(self, binary_ensemble):
        tags = sk_base.get_tags(binary_ensemble)
        assert tags.target_tags.multi_output is False

    def test_fitted_state(self, binary_ensemble):
        assert hasattr(binary_ensemble, "classes_")
        np.testing.assert_array_equal(binary_ensemble.classes_, np.array([0, 1]))
        np.testing.assert_array_equal(binary_ensemble.classes_, binary_ensemble.estimators[0].classes_)

    def test_pipeline_use(self, binary_ensemble):
        pipeline = Pipeline([("model", binary_ensemble)])
        assert sk_base.is_classifier(pipeline)


class TestEnsembleClassifierParameters:
    def test_get_params_shallow(self, binary_ensemble):
        params = binary_ensemble.get_params(deep=False)
        assert list(params) == ["estimators"]
        assert params["estimators"] is binary_ensemble.estimators

    def test_get_params_deep(self, binary_ensemble):
        params = binary_ensemble.get_params(deep=True)
        first_estimator_keys = binary_ensemble.estimators[0].get_params().keys()
        assert len(first_estimator_keys) > 0
        assert set(params) >= {
            "estimators",
            "estimator_0__param_1_key",
            "estimator_0__param_2_key",
        }

    def test_set_params_rejects_updates_and_returns_self_without_params(self, binary_ensemble):
        estimators_before = list(binary_ensemble.estimators)
        assert binary_ensemble.set_params() is binary_ensemble
        with pytest.raises(ValueError, match="Setting parameters is not allowed"):
            binary_ensemble.set_params(estimators=[])
        assert binary_ensemble.estimators == estimators_before

    def test_fit_is_a_noop(self, binary_ensemble, X):
        estimators_before = list(binary_ensemble.estimators)
        assert binary_ensemble.fit() is binary_ensemble
        with pytest.raises(ValueError):
            binary_ensemble.fit(X, np.array([0, 1, 1]))
        assert binary_ensemble.estimators == estimators_before


class TestEnsembleClassifierPredictions:
    def test_cv_fitted_classifier_pipelines_on_held_out_data(self):
        class ForestPipeline(Pipeline, AbstractMotherPipeline):
            def get_hyperparameter_space(self, X, y, trial, prefix=""):
                return {}

            def predict_uncertainty(self, X, **kwargs):
                probabilities = self.predict_proba(X)
                tree_probabilities = np.stack([tree.predict_proba(np.asarray(X)) for tree in self[-1].estimators_])
                return pd.DataFrame(
                    {
                        "pred": self.classes_[probabilities.argmax(axis=1)],
                        **{f"proba_{i}": probabilities[:, i] for i in range(len(self.classes_))},
                        "knowledge_uncertainty": tree_probabilities.var(axis=0).mean(axis=1),
                    },
                    index=X.index,
                )

        features, labels = load_iris(return_X_y=True, as_frame=True)
        X_train, X_test, y_train, _ = train_test_split(
            features, labels, test_size=0.2, stratify=labels, random_state=42
        )
        pipeline = ForestPipeline([("classifier", RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1))])
        _, estimator_dict = mother_cv(
            pipeline,
            X=X_train,
            y=y_train,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            return_estimators=True,
        )
        estimators = estimator_dict["estimators"]
        assert len(estimators) == 3
        member_probabilities = []
        for estimator in estimators:
            probabilities = estimator.predict_proba(X_test)
            assert isinstance(probabilities, np.ndarray)
            assert probabilities.shape == (len(X_test), 3)
            member_probabilities.append(probabilities)
        expected_probabilities = np.mean(member_probabilities, axis=0)

        for ensemble_type in (EnsembleDerivedUncertaintyClassifier, EnsembleAverageUncertaintyClassifier):
            ensemble = ensemble_type(estimators)
            probabilities = ensemble.predict_proba(X_test)
            assert probabilities.shape == (len(X_test), 3)
            np.testing.assert_allclose(probabilities, expected_probabilities)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)

            result = ensemble.predict_uncertainty(X_test)
            assert {
                "pred",
                "proba_0",
                "proba_1",
                "proba_2",
                "knowledge_uncertainty",
                "data_uncertainty",
                "total_uncertainty",
            }.issubset(result.columns)
            assert len(result) == len(X_test)
            pd.testing.assert_index_equal(result.index, X_test.index)
            np.testing.assert_allclose(result[["proba_0", "proba_1", "proba_2"]], expected_probabilities)
            np.testing.assert_array_equal(result["pred"], ensemble.classes_[expected_probabilities.argmax(axis=1)])
            assert np.isfinite(result["knowledge_uncertainty"]).all()

            reordered = ensemble.predict_uncertainty(X_test.iloc[::-1])
            pd.testing.assert_frame_equal(reordered, result.iloc[::-1])

    def test_predict_probas_shape(self, binary_ensemble, binary_probas, X):
        probas = binary_ensemble._collect_member_probas(X)
        assert probas.shape == (2, len(X), 2)
        np.testing.assert_allclose(probas[0], binary_probas[0])
        np.testing.assert_allclose(probas[1], binary_probas[1])

    def test_predict_uncertainty_result(self, binary_ensemble, X):
        result = binary_ensemble.predict_uncertainty(X)
        assert {
            "pred",
            "proba_0",
            "proba_1",
            "knowledge_uncertainty",
            "data_uncertainty",
            "total_uncertainty",
        }.issubset(result.columns)
        # Classifiers report no mean_predictions; the probabilities are in proba_*
        assert "mean_predictions" not in result.columns
        assert len(result) == len(X)
        assert result.index.equals(X.index)
        np.testing.assert_allclose(
            result["knowledge_uncertainty"] + result["data_uncertainty"], result["total_uncertainty"]
        )

    def test_uncertainty_for_optimization_returns_only_knowledge(self, binary_ensemble, X):
        result = binary_ensemble.predict_uncertainty(X, uncertainty_for_opt=True)
        assert list(result.columns) == ["knowledge_uncertainty"]
        assert result.index.equals(X.index)

    def test_entropy_kl_div_method_agreement(self, binary_ensemble, X):
        entropy_result = binary_ensemble.predict_uncertainty(
            X, uncertainty_method=EnsembleDerivedUncertaintyMethod.ENTROPY
        )
        disagreement_result = binary_ensemble.predict_uncertainty(
            X, uncertainty_method=EnsembleDerivedUncertaintyMethod.DISAGREEMENT
        )
        assert "knowledge_uncertainty" in entropy_result.columns
        assert "knowledge_uncertainty" in disagreement_result.columns
        np.testing.assert_allclose(
            entropy_result["knowledge_uncertainty"].to_numpy(),
            disagreement_result["knowledge_uncertainty"].to_numpy() / len(binary_ensemble.estimators),
        )

    @pytest.mark.parametrize("method", UNCERTAINTY_METHODS)
    def test_string_uncertainty_method(self, binary_ensemble, X, method):
        enum_result = binary_ensemble.predict_uncertainty(X, uncertainty_method=method)
        string_result = binary_ensemble.predict_uncertainty(X, uncertainty_method=method.value)

        pd.testing.assert_frame_equal(string_result, enum_result)

    @pytest.mark.parametrize("strategy", AGGREGATION_STRATEGIES)
    @pytest.mark.parametrize("method", UNCERTAINTY_METHODS)
    def test_binary_predict_uncertainty(
        self,
        binary_ensemble,
        binary_probas,
        X,
        strategy,
        method,
    ):
        result = binary_ensemble.predict_uncertainty(X, aggregation_strategy=strategy, uncertainty_method=method)

        assert len(result) == len(X)
        np.testing.assert_array_equal(result["pred"].to_numpy(), np.array([0, 1, 1]))
        np.testing.assert_allclose(
            result["knowledge_uncertainty"].to_numpy(),
            _expected_uncertainty(np.stack(binary_probas, axis=0), method),
        )

    @pytest.mark.parametrize("strategy", AGGREGATION_STRATEGIES)
    @pytest.mark.parametrize("method", UNCERTAINTY_METHODS)
    def test_multiclass_predict_uncertainty(
        self,
        multiclass_ensemble,
        multiclass_probas,
        X,
        strategy,
        method,
    ):
        result = multiclass_ensemble.predict_uncertainty(X, aggregation_strategy=strategy, uncertainty_method=method)

        np.testing.assert_array_equal(result["pred"].to_numpy(), np.array([0, 1, 2]))
        np.testing.assert_allclose(
            result["knowledge_uncertainty"].to_numpy(),
            _expected_uncertainty(np.stack(multiclass_probas, axis=0), method),
        )

    @pytest.mark.parametrize("strategy", AGGREGATION_STRATEGIES)
    @pytest.mark.parametrize("method", UNCERTAINTY_METHODS)
    def test_string_class_labels(self, binary_probas, knowledge_uncertainties, X, strategy, method):
        first_proba, second_proba = binary_probas
        first_unc, second_unc = knowledge_uncertainties
        labels = np.array(["active", "inactive"])
        ensemble = EnsembleDerivedUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_unc, classes=labels),
                _FakeClassifier(second_proba, second_unc, classes=labels),
            ]
        )

        result = ensemble.predict_uncertainty(X, aggregation_strategy=strategy, uncertainty_method=method)

        np.testing.assert_array_equal(result["pred"].to_numpy(), np.array(["active", "inactive", "inactive"]))

    @pytest.mark.parametrize("method", UNCERTAINTY_METHODS)
    def test_identical_members_have_zero_uncertainty(self, binary_probas, knowledge_uncertainties, X, method):
        first_proba = binary_probas[0]
        first_unc = knowledge_uncertainties[0]
        ensemble = EnsembleDerivedUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_unc, classes=[0, 1]),
                _FakeClassifier(first_proba.copy(), first_unc.copy(), classes=[0, 1]),
            ]
        )

        result = ensemble.predict_uncertainty(X, uncertainty_method=method)

        np.testing.assert_allclose(result["knowledge_uncertainty"].to_numpy(), np.zeros(len(X)), atol=1e-12)
        np.testing.assert_array_equal(result["pred"].to_numpy(), np.array([0, 1, 0]))

    def test_predict_proba(self, binary_ensemble, binary_probas, X):
        result = binary_ensemble.predict_proba(X)

        expected = np.mean(np.stack(binary_probas, axis=0), axis=0)
        assert result.shape == expected.shape
        np.testing.assert_allclose(np.sum(result, axis=1), 1)
        np.testing.assert_allclose(result, expected)

    def test_predict(self, binary_ensemble, binary_probas, X):
        result = binary_ensemble.predict(X)

        expected = np.argmax(np.stack(binary_probas, axis=0).mean(axis=0), axis=1)
        np.testing.assert_array_equal(result, expected)

    def test_three_members(self, binary_probas, knowledge_uncertainties, X):
        first, second = binary_probas
        third = np.array([[0.1, 0.9], [0.1, 0.9], [0.2, 0.8]])
        first_unc, second_unc = knowledge_uncertainties
        third_unc = np.array([0.9, 0.8, 0.2])
        ensemble = EnsembleDerivedUncertaintyClassifier(
            [
                _FakeClassifier(first, first_unc, classes=[0, 1]),
                _FakeClassifier(second, second_unc, classes=[0, 1]),
                _FakeClassifier(third, third_unc, classes=[0, 1]),
            ]
        )

        result = ensemble.predict_uncertainty(X)
        expected = np.argmax(np.mean(np.stack([first, second, third], axis=0), axis=0), axis=1)

        assert ensemble._collect_member_probas(X).shape == (3, len(X), 2)
        np.testing.assert_array_equal(result["pred"].to_numpy(), expected)


class TestEnsembleClassifierErrorHandling:
    def test_predict_uncertainty_rejects_member_probability_shape_mismatch(
        self, binary_probas, knowledge_uncertainties, X
    ):
        first_proba, _ = binary_probas
        first_uncertainty, second_uncertainty = knowledge_uncertainties
        mismatched_proba = np.array([[0.6, 0.3, 0.1], [0.2, 0.7, 0.1], [0.4, 0.5, 0.1]])
        ensemble = EnsembleDerivedUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_uncertainty, [0, 1]),
                _FakeClassifier(mismatched_proba, second_uncertainty, [0, 1]),
            ]
        )

        with pytest.raises(ValueError, match=r"Unexpected shape for member probas"):
            ensemble.predict_uncertainty(X)

    def test_predict_uncertainty_rejects_invalid_member_probabilities(self, binary_probas, knowledge_uncertainties, X):
        first_proba, _ = binary_probas
        first_uncertainty, second_uncertainty = knowledge_uncertainties
        invalid_proba = np.array([[1.1, -0.1], [0.2, 0.8], [0.3, 0.7]])
        ensemble = EnsembleDerivedUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_uncertainty, [0, 1]),
                _FakeClassifier(invalid_proba, second_uncertainty, [0, 1]),
            ]
        )

        with pytest.raises(ValueError, match=r"invalid class probabilities"):
            ensemble.predict_uncertainty(X)

    def test_averaging_optimization_uncertainty_uses_knowledge_uncertainty(
        self, binary_probas, knowledge_uncertainties, X
    ):
        first_proba, second_proba = binary_probas
        first_knowledge, second_knowledge = knowledge_uncertainties
        indexed_X = X.set_axis([10, 20, 30])
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_knowledge, [0, 1]),
                _FakeClassifier(second_proba, second_knowledge, [0, 1]),
            ]
        )

        result = ensemble.predict_uncertainty(indexed_X, uncertainty_for_opt=True)

        assert list(result.columns) == ["knowledge_uncertainty"]
        np.testing.assert_allclose(result["knowledge_uncertainty"], (first_knowledge + second_knowledge) / 2)
        pd.testing.assert_index_equal(result.index, indexed_X.index)

    def test_averaging_optimization_uncertainty_falls_back_to_total(self, binary_probas, X):
        first_proba, second_proba = binary_probas
        first_total = np.array([0.3, 0.5, 0.7])
        second_total = np.array([0.5, 0.7, 0.9])
        indexed_X = X.set_axis([10, 20, 30])
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, np.full(3, np.nan), [0, 1], total_uncertainties=first_total),
                _FakeClassifier(second_proba, np.full(3, np.nan), [0, 1], total_uncertainties=second_total),
            ]
        )

        result = ensemble.predict_uncertainty(indexed_X, uncertainty_for_opt=True)

        assert list(result.columns) == ["total_uncertainty"]
        np.testing.assert_allclose(result["total_uncertainty"], (first_total + second_total) / 2)
        pd.testing.assert_index_equal(result.index, indexed_X.index)

    def test_averaging_optimization_uncertainty_rejects_data_only_members(self, binary_probas, X):
        first_proba, second_proba = binary_probas
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _FakeClassifier(
                    first_proba,
                    np.full(3, np.nan),
                    [0, 1],
                    data_uncertainties=np.array([0.1, 0.2, 0.3]),
                ),
                _FakeClassifier(
                    second_proba,
                    np.full(3, np.nan),
                    [0, 1],
                    data_uncertainties=np.array([0.3, 0.4, 0.5]),
                ),
            ]
        )

        with pytest.raises(ValueError):
            ensemble.predict_uncertainty(X, uncertainty_for_opt=True)

    def test_empty_uncertainty_raises(self, binary_probas, knowledge_uncertainties, X):
        first, second = binary_probas
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _ClassifierWithoutKnowledgeUncertaintyValues(first, classes=[0, 1]),
                _ClassifierWithoutKnowledgeUncertaintyValues(second, classes=[0, 1]),
            ]
        )
        with pytest.raises(ValueError, match=r"No valid member uncertainties available"):
            ensemble.predict_uncertainty(X)

    def test_averaging_classifier_averages_available_uncertainties(self, binary_probas, knowledge_uncertainties, X):
        first_proba, second_proba = binary_probas
        first_knowledge, second_knowledge = knowledge_uncertainties
        first_data = np.array([0.2, 0.4, 0.6])
        second_data = np.array([0.4, 0.6, 0.8])
        first_total = first_knowledge + first_data
        second_total = second_knowledge + second_data
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _FakeClassifier(
                    first_proba, first_knowledge, [0, 1], data_uncertainties=first_data, total_uncertainties=first_total
                ),
                _FakeClassifier(
                    second_proba,
                    second_knowledge,
                    [0, 1],
                    data_uncertainties=second_data,
                    total_uncertainties=second_total,
                ),
            ]
        )

        result = ensemble.predict_uncertainty(X)
        np.testing.assert_allclose(result["knowledge_uncertainty"], (first_knowledge + second_knowledge) / 2)
        np.testing.assert_allclose(result["data_uncertainty"], (first_data + second_data) / 2)
        np.testing.assert_allclose(result["total_uncertainty"], (first_total + second_total) / 2)

    def test_averaging_classifier_requires_consistent_uncertainty_types(
        self, binary_probas, knowledge_uncertainties, X
    ):
        first_proba, second_proba = binary_probas
        first_uncertainty, second_uncertainty = knowledge_uncertainties
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_uncertainty, [0, 1]),
                _FakeClassifier(
                    second_proba,
                    second_uncertainty,
                    [0, 1],
                    data_uncertainties=np.array([0.1, 0.2, 0.3]),
                ),
            ]
        )

        with pytest.raises(ValueError, match=r"Inconsistent uncertainty types"):
            ensemble.predict_uncertainty(X)

    def test_averaging_classifier_ignores_negative_member_uncertainty(self, binary_probas, knowledge_uncertainties, X):
        first_proba, second_proba = binary_probas
        first_uncertainty, second_uncertainty = knowledge_uncertainties
        negative_uncertainty = np.array([0.1, -0.2, 0.3])
        ensemble = EnsembleAverageUncertaintyClassifier(
            [
                _FakeClassifier(first_proba, first_uncertainty, [0, 1]),
                _FakeClassifier(
                    second_proba,
                    second_uncertainty,
                    [0, 1],
                    data_uncertainties=negative_uncertainty,
                ),
            ]
        )

        result = ensemble.predict_uncertainty(X)
        assert result["data_uncertainty"].isna().all()
        np.testing.assert_allclose(result["knowledge_uncertainty"], (first_uncertainty + second_uncertainty) / 2)

    def test_unknown_aggregation_strategy_raises(self, binary_ensemble, X):
        with pytest.raises(ValueError, match=r"Unknown aggregation strategy"):
            binary_ensemble.predict_uncertainty(X, aggregation_strategy="unknown")

    def test_unknown_uncertainty_method_raises(self, binary_ensemble, X):
        with pytest.raises(ValueError, match=r"Unknown uncertainty estimation method"):
            binary_ensemble.predict_uncertainty(X, uncertainty_method="unknown")

    @pytest.mark.parametrize("shape", [(3, 2), (2, 3, 2, 1)])
    def test_aggregate_probas_requires_3d_input(self, binary_ensemble, shape):
        with pytest.raises(ValueError, match=r"Unexpected dimension for probas"):
            binary_ensemble._aggregate_probas(np.zeros(shape))
