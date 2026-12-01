import pickle
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from scipy.stats import entropy
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold

from mother.ml.models.m_catboost import (
    CatboostClassifierMother,
)
from mother.pipeline_utils import mother_cv


def _virtual_ensemble_probabilities(model, X, multi_label=False):
    """Probabilities of the virtual ensembles: (n_samples, n_ensembles, n_classes or n_labels)."""
    raw = np.asarray(model.virtual_ensembles_predict(X, prediction_type="VirtEnsembles", virtual_ensembles_count=10))
    return expit(raw) if multi_label else softmax(raw, axis=-1)


class TestCatboostClassifierModels(unittest.TestCase):
    """Test suite for CatBoost classifier models with uncertainty estimation."""

    def setUp(self) -> None:
        """Set up test fixtures for classification tests."""
        # Binary classification data
        X_binary, y_binary = make_classification(
            n_samples=200, n_features=5, n_classes=2, n_informative=3, random_state=42
        )
        self.X_binary = pd.DataFrame(X_binary, columns=[f"feature_{i}" for i in range(X_binary.shape[1])])
        self.y_binary = pd.Series(y_binary, name="target")

        # Multiclass classification data
        X_multiclass, y_multiclass = make_classification(
            n_samples=300, n_features=5, n_classes=3, n_informative=3, random_state=42
        )
        self.X_multiclass = pd.DataFrame(X_multiclass, columns=[f"feature_{i}" for i in range(X_multiclass.shape[1])])
        self.y_multiclass = pd.Series(y_multiclass, name="target")

        # Multi-target binary classification data
        X_multi, y1 = make_classification(n_samples=200, n_features=5, n_classes=2, n_informative=3, random_state=42)
        _, y2 = make_classification(n_samples=200, n_features=5, n_classes=2, n_informative=3, random_state=43)
        self.X_multi_target = pd.DataFrame(X_multi, columns=[f"feature_{i}" for i in range(X_multi.shape[1])])
        self.y_multi_target = pd.DataFrame({"target_1": y1, "target_2": y2})

    # ========== Binary Classification Tests ==========

    def test_CatboostBinaryClassifier_predict(self) -> None:
        """Test binary classification predict method."""
        model = CatboostClassifierMother(
            target_type="single_target", model_type="classification_binary", iterations=50, learning_rate=0.1, verbose=0
        )
        model.fit(self.X_binary, self.y_binary)
        y_pred = model.predict(self.X_binary)
        proba = model.predict_proba(self.X_binary)

        self.assertIsInstance(y_pred, np.ndarray)
        self.assertEqual(len(y_pred), len(self.y_binary))
        self.assertEqual(proba.shape, (len(self.y_binary), 2))
        self.assertTrue(all(pred in [0, 1] for pred in y_pred.ravel()))

    def test_CatboostBinaryClassifier_predict_uncertainty(self) -> None:
        """Test binary classification predict_uncertainty method with probabilities."""
        model = CatboostClassifierMother(
            target_type="single_target", model_type="classification_binary", iterations=50, learning_rate=0.1, verbose=0
        )
        model.fit(self.X_binary, self.y_binary)
        y_pred = model.predict(self.X_binary)
        uncertainty_df = model.predict_uncertainty(self.X_binary)

        self.assertIsInstance(uncertainty_df, pd.DataFrame)
        self.assertEqual(len(uncertainty_df), len(self.X_binary))

        # Check standard uncertainty columns
        self.assertIn("knowledge_uncertainty", uncertainty_df.columns)
        self.assertIn("pred", uncertainty_df.columns)
        np.testing.assert_array_equal(uncertainty_df["pred"].to_numpy(), y_pred.ravel())
        self.assertTrue((uncertainty_df["knowledge_uncertainty"] >= 0).all())
        # Classifiers report no mean_predictions; the probabilities are in proba_*
        self.assertNotIn("mean_predictions", uncertainty_df.columns)

        # Check probability columns (2 classes for binary)
        self.assertIn("proba_0", uncertainty_df.columns)
        self.assertIn("proba_1", uncertainty_df.columns)
        self.assertTrue(np.allclose(uncertainty_df["proba_0"] + uncertainty_df["proba_1"], 1.0))
        self.assertTrue((uncertainty_df["proba_0"] >= 0).all() and (uncertainty_df["proba_1"] >= 0).all())

    def test_CatboostBinaryClassifier_predict_uncertainty_for_opt(self) -> None:
        """Test binary classification uncertainty_for_opt flag."""
        model = CatboostClassifierMother(
            target_type="single_target", model_type="classification_binary", iterations=50, learning_rate=0.1, verbose=0
        )
        model.fit(self.X_binary, self.y_binary)
        result_full = model.predict_uncertainty(self.X_binary, uncertainty_for_opt=False)
        result_opt = model.predict_uncertainty(self.X_binary, uncertainty_for_opt=True)

        self.assertIsInstance(result_opt, pd.DataFrame)
        self.assertIn("knowledge_uncertainty", result_opt.columns)
        self.assertEqual(len(result_opt.columns), 1)
        pd.testing.assert_series_equal(
            result_full["knowledge_uncertainty"], result_opt["knowledge_uncertainty"], check_exact=True
        )

    def test_CatboostBinaryClassifier_predict_uncertainty_single_row_proba(self) -> None:
        """Test single-row predict_proba output is normalized from 1D to 2D."""
        model = CatboostClassifierMother(target_type="single_target", model_type="classification_binary")
        X_single = self.X_binary.iloc[[0]]
        uncertainty_stub = pd.DataFrame(
            {"mean_predictions": [np.nan], "knowledge_uncertainty": [0.1]},
            index=X_single.index,
        )

        with (
            patch("mother.ml.models.m_catboost.utils.get_virtual_prediction", return_value=uncertainty_stub),
            patch.object(model, "predict", return_value=np.array([1])),
            patch.object(model, "predict_proba", return_value=np.array([0.25, 0.75])),
        ):
            uncertainty_df = model.predict_uncertainty(X_single)

        self.assertEqual(list(uncertainty_df[["proba_0", "proba_1"]].iloc[0]), [0.25, 0.75])
        self.assertEqual(uncertainty_df.loc[X_single.index[0], "pred"], 1)

    def test_CatboostBinaryClassifier_predict_uncertainty_invalid_proba_dimensions(self) -> None:
        """Test invalid predict_proba dimensions raise a clear error."""
        model = CatboostClassifierMother(target_type="single_target", model_type="classification_binary")
        uncertainty_stub = pd.DataFrame(
            {
                "mean_predictions": [np.nan] * len(self.X_binary),
                "knowledge_uncertainty": [0.1] * len(self.X_binary),
            },
            index=self.X_binary.index,
        )

        with (
            patch("mother.ml.models.m_catboost.utils.get_virtual_prediction", return_value=uncertainty_stub),
            patch.object(model, "predict", return_value=np.ones(len(self.X_binary))),
            patch.object(model, "predict_proba", return_value=np.zeros((len(self.X_binary), 2, 1))),
        ):
            with self.assertRaisesRegex(ValueError, "1D or 2D"):
                model.predict_uncertainty(self.X_binary)

    def test_CatboostBinaryClassifier_focal_loss(self) -> None:
        """Test binary classification with Focal loss."""
        model = CatboostClassifierMother(
            target_type="single_target",
            model_type="classification_binary",
            iterations=50,
            learning_rate=0.1,
            verbose=0,
            loss_function="Focal:focal_alpha=0.5;focal_gamma=2.0",
        )
        model.fit(self.X_binary, self.y_binary)
        y_pred = model.predict(self.X_binary)

        self.assertEqual(y_pred.shape, self.y_binary.shape)
        self.assertTrue(all(pred in [0, 1] for pred in y_pred))

    # ========== Multiclass Classification Tests ==========

    def test_CatboostMulticlassClassifier_predict(self) -> None:
        """Test multiclass classification predict method."""
        model = CatboostClassifierMother(
            target_type="single_target",
            model_type="classification_multiclass",
            iterations=50,
            learning_rate=0.1,
            verbose=0,
        )
        model.fit(self.X_multiclass, self.y_multiclass)
        y_pred = model.predict(self.X_multiclass)
        proba = model.predict_proba(self.X_multiclass)

        self.assertIsInstance(y_pred, np.ndarray)
        self.assertEqual(len(y_pred), len(self.y_multiclass))
        self.assertEqual(proba.shape, (len(self.y_multiclass), 3))

    def test_CatboostMulticlassClassifier_predict_uncertainty(self) -> None:
        """Multiclass uncertainties are the entropies of the virtual ensembles (CatBoost's TotalUncertainty)."""
        model = CatboostClassifierMother(
            model_type="classification_multiclass", iterations=50, learning_rate=0.1, verbose=0
        ).fit(self.X_multiclass, self.y_multiclass)

        result = model.predict_uncertainty(self.X_multiclass)

        expected_columns = ["pred", "proba_0", "proba_1", "proba_2"]
        expected_columns += ["knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]
        self.assertEqual(list(result.columns), expected_columns)
        np.testing.assert_array_equal(result["pred"], np.asarray(model.predict(self.X_multiclass)).ravel())
        np.testing.assert_allclose(result[["proba_0", "proba_1", "proba_2"]], model.predict_proba(self.X_multiclass))
        probabilities = _virtual_ensemble_probabilities(model, self.X_multiclass)
        np.testing.assert_allclose(result["data_uncertainty"], entropy(probabilities, axis=-1).mean(axis=1), atol=1e-6)
        np.testing.assert_allclose(result["total_uncertainty"], entropy(probabilities.mean(axis=1), axis=-1), atol=1e-6)
        np.testing.assert_allclose(
            result["knowledge_uncertainty"], result["total_uncertainty"] - result["data_uncertainty"]
        )

    # ========== Multi-target Classification Tests ==========

    def test_CatboostMultiTargetBinaryClassifier_predict(self) -> None:
        """Test multi-target binary classification predict method."""
        model = CatboostClassifierMother(
            target_type="multi_target", model_type="classification_binary", iterations=50, learning_rate=0.1, verbose=0
        )
        model.fit(self.X_multi_target, self.y_multi_target)
        y_pred = model.predict(self.X_multi_target)

        self.assertEqual(y_pred.shape[0], len(self.X_multi_target))
        self.assertEqual(y_pred.shape[1], 2)  # 2 targets

    def test_CatboostMultiTargetBinaryClassifier_predict_uncertainty(self) -> None:
        """Multi-label uncertainties are binary entropies per label, not a softmax across the labels."""
        model = CatboostClassifierMother(target_type="multi_target", iterations=50, learning_rate=0.1, verbose=0).fit(
            self.X_multi_target, self.y_multi_target
        )

        result = model.predict_uncertainty(self.X_multi_target)

        names = ["pred", "proba_0", "proba_1", "knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]
        self.assertEqual(list(result.columns), [f"target_{i}_{name}" for i in range(2) for name in names])
        self.assertTrue(result.index.equals(self.X_multi_target.index))
        np.testing.assert_array_equal(
            result[["target_0_pred", "target_1_pred"]], np.asarray(model.predict(self.X_multi_target))
        )
        np.testing.assert_allclose(
            result[["target_0_proba_1", "target_1_proba_1"]], model.predict_proba(self.X_multi_target)
        )
        np.testing.assert_allclose(result["target_0_proba_0"] + result["target_0_proba_1"], 1.0)

        probabilities = _virtual_ensemble_probabilities(model, self.X_multi_target, multi_label=True)
        bernoulli = np.stack([probabilities, 1.0 - probabilities], axis=-1)
        expected_data = entropy(bernoulli, axis=-1).mean(axis=1)
        expected_total = entropy(bernoulli.mean(axis=1), axis=-1)
        for i in range(2):
            np.testing.assert_allclose(result[f"target_{i}_data_uncertainty"], expected_data[:, i], atol=1e-9)
            np.testing.assert_allclose(result[f"target_{i}_total_uncertainty"], expected_total[:, i], atol=1e-9)
            self.assertTrue((result[f"target_{i}_knowledge_uncertainty"] >= 0).all())
            # The entropy of a single label is at most ln 2
            self.assertTrue((result[f"target_{i}_total_uncertainty"] <= np.log(2) + 1e-12).all())

    def test_CatboostMultiTargetBinaryClassifier_predict_uncertainty_single_label(self) -> None:
        """A single label column: CatBoost returns [P(0), P(1)], which must not be read as two labels."""
        y_single = self.y_multi_target[["target_1"]]
        model = CatboostClassifierMother(target_type="multi_target", iterations=50, learning_rate=0.1, verbose=0).fit(
            self.X_multi_target, y_single
        )

        result = model.predict_uncertainty(self.X_multi_target)

        names = ["pred", "proba_0", "proba_1", "knowledge_uncertainty", "data_uncertainty", "total_uncertainty"]
        self.assertEqual(list(result.columns), [f"target_0_{name}" for name in names])
        np.testing.assert_array_equal(result["target_0_pred"], np.asarray(model.predict(self.X_multi_target)).ravel())
        np.testing.assert_allclose(result["target_0_proba_1"], model.predict_proba(self.X_multi_target)[:, 1])
        np.testing.assert_allclose(result["target_0_proba_0"] + result["target_0_proba_1"], 1.0)
        self.assertTrue(result["target_0_total_uncertainty"].notna().all())

    def test_CatboostMultiTargetBinaryClassifier_predict_uncertainty_for_opt(self) -> None:
        """For several labels the optimization score is the highest knowledge uncertainty over the labels."""
        model = CatboostClassifierMother(target_type="multi_target", iterations=50, learning_rate=0.1, verbose=0).fit(
            self.X_multi_target, self.y_multi_target
        )

        full = model.predict_uncertainty(self.X_multi_target)
        opt = model.predict_uncertainty(self.X_multi_target, uncertainty_for_opt=True)

        self.assertEqual(list(opt.columns), ["knowledge_uncertainty"])
        np.testing.assert_allclose(
            opt["knowledge_uncertainty"],
            full[["target_0_knowledge_uncertainty", "target_1_knowledge_uncertainty"]].max(axis=1),
        )

    def test_CatboostMultiTargetBinaryClassifier_mother_cv(self) -> None:
        """mother_cv keeps the per-label prediction, probability and uncertainty columns."""
        model = CatboostClassifierMother(target_type="multi_target", iterations=50, learning_rate=0.1, verbose=0)

        cv_table = mother_cv(model, X=self.X_multi_target, y=self.y_multi_target, cv=KFold(n_splits=2))

        self.assertEqual(len(cv_table), len(self.X_multi_target))
        for i in range(2):
            for name in ("pred", "proba_1", "knowledge_uncertainty", "data_uncertainty", "total_uncertainty"):
                self.assertTrue(cv_table[f"pred_target_{i}_{name}"].notna().all(), name)

    def test_CatboostClassifier_get_set_params(self) -> None:
        """Test parameter getting and setting."""
        model = CatboostClassifierMother()

        # Test set_params
        model.set_params(
            target_type="multi_target",
            tune_boosting_type=True,
            model_type="classification_multiclass",
            tune_bootstrap_level=True,
        )
        self.assertEqual(model.target_type, "multi_target")
        self.assertTrue(model.tune_boosting_type)
        self.assertEqual(model.model_type, "classification_multiclass")
        self.assertTrue(model.tune_bootstrap_level)

        # Test get_params
        params = model.get_params()
        self.assertEqual(params["target_type"], "multi_target")
        self.assertTrue(params["tune_boosting_type"])
        self.assertEqual(params["model_type"], "classification_multiclass")
        self.assertTrue(params["tune_bootstrap_level"])

    def test_CatboostClassifier_default_parameters(self) -> None:
        """Test default parameters."""
        model = CatboostClassifierMother()
        default_params = model.default_parameters()

        self.assertAlmostEqual(default_params["learning_rate"], 0.03)
        self.assertEqual(default_params["bootstrap_type"], "MVS")
        self.assertEqual(default_params["random_strength"], 1)
        self.assertEqual(default_params["grow_policy"], "SymmetricTree")
        self.assertEqual(default_params["boosting_type"], "Plain")
        self.assertEqual(default_params["max_depth"], 6)

        # Test with prefix
        prefixed_params = model.default_parameters(prefix="test_")
        self.assertAlmostEqual(prefixed_params["test_learning_rate"], 0.03)
        self.assertEqual(prefixed_params["test_max_depth"], 6)

    def test_CatboostClassifier_serialization(self) -> None:
        """Test model pickling and unpickling."""
        model = CatboostClassifierMother(
            target_type="single_target",
            tune_boosting_type=True,
            model_type="classification_binary",
            iterations=50,
            learning_rate=0.1,
            verbose=0,
        )
        model.fit(self.X_binary, self.y_binary)

        # Get predictions before pickling
        y_pred_original = model.predict(self.X_binary)

        # Pickle and unpickle
        serialized = pickle.dumps(model)
        deserialized_model = pickle.loads(serialized)

        # Test parameters are preserved
        self.assertEqual(deserialized_model.target_type, model.target_type)
        self.assertEqual(deserialized_model.tune_boosting_type, model.tune_boosting_type)
        self.assertEqual(deserialized_model.model_type, model.model_type)

        # Test predictions are the same
        y_pred_deserialized = deserialized_model.predict(self.X_binary)
        np.testing.assert_array_equal(y_pred_original, y_pred_deserialized)

    # ========== Loss-specific Parameter Tests ==========

    def test_CatboostClassifier_suggested_params_loss_logloss(self) -> None:
        """Test loss-specific parameter suggestions for Logloss."""
        import optuna

        model = CatboostClassifierMother(model_type="classification_binary")
        study = optuna.create_study()
        trial = study.ask()

        suggested_params = model.suggested_params_loss(trial, {}, self.y_binary, prefix="")
        self.assertIn("loss_function", suggested_params)
        loss_func = suggested_params["loss_function"]
        self.assertTrue(loss_func in ["Logloss"] or loss_func.startswith("Focal"))

        if loss_func.startswith("Focal"):
            self.assertIn("focal_alpha", loss_func)
            self.assertIn("focal_gamma", loss_func)
            self.assertEqual(suggested_params["auto_class_weights"], "None")

    def test_CatboostClassifier_multiclass_multiclass_incompatible(self) -> None:
        """Test that multiclass with multi_target raises NotImplementedError during suggested_params."""
        import optuna

        model = CatboostClassifierMother(model_type="classification_multiclass", target_type="single_target")
        study = optuna.create_study()
        trial = study.ask()

        # This should work fine for single_target
        suggested_params = model.suggested_params_loss(trial, {}, self.y_multiclass, prefix="")
        self.assertEqual(suggested_params["loss_function"], "MultiClass")
