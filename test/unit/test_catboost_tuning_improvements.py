"""Tests for the CatBoost hyperparameter search spaces and their starting configurations.

Covers:
- Validation of ``loss_function`` together with ``tune_loss_function``.
- Loss tuning: Optuna chooses the loss for the default loss, a fixed Focal or Tweedie loss keeps the loss and
  only tunes its settings, and sampled losses survive cloning during cross-validation.
- Search-space ranges (learning rate, Focal alpha and gamma) and settings kept when their flag is off.
- ``additional_default_parameters``: one start per option of every enabled ``tune_*`` flag, enqueued by
  MotherTuner after the default parameters.
- Tree depth tuning of ``CatboostGaussianProcessRegressorMother``.

References:
- Focal Loss: https://arxiv.org/abs/1708.02002
- Analysis: Why MotherTuner rarely picks Focal loss for CatboostClassifierMother
"""

import pickle
import warnings

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.trial import FixedTrial
from sklearn.base import clone
from sklearn.model_selection import KFold

from mother import pipeline_utils
from mother import utils as mother_utils
from mother.errors import ConfigurationError
from mother.ml import utils as ml_utils
from mother.ml.core import PipelineWithHyperparameterRooting
from mother.ml.models.m_catboost import (
    CatboostClassifierMother,
    CatboostGaussianProcessRegressorMother,
    CatboostRegressorMother,
    _catboost_automatic_learning_rate,
    _catboost_learning_rate_bounds,
    _parse_loss_function_with_settings,
    _validate_loss_function_tuning,
)
from mother.optimization import utils as optimization_utils
from mother.optimization.core import MotherTuner

_BASE_TRIAL_PARAMS = {
    "bootstrap_type": "MVS",
    "learning_rate": 0.05,
    "random_strength": 1.0,
    "max_depth": 4,
}


@pytest.fixture
def X() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(80, 4)), columns=["a", "b", "c", "d"])


@pytest.fixture
def y_binary(X) -> pd.Series:
    return pd.Series((X["a"] + X["b"] > 0).astype(int))


@pytest.fixture
def y_positive(X) -> pd.Series:
    return pd.Series(np.exp(X["a"]))


def _enqueued_trial(params: dict) -> optuna.trial.Trial:
    study = optuna.create_study()
    study.enqueue_trial(params)
    return study.ask()


class TestLossFunctionParsing:
    """Test loss function string parsing."""

    def test_parse_loss_without_settings(self):
        base, settings = _parse_loss_function_with_settings("Logloss")
        assert base == "Logloss"
        assert settings == {}

    def test_parse_focal_loss_with_settings(self):
        base, settings = _parse_loss_function_with_settings("Focal:focal_alpha=0.5;focal_gamma=1.0")
        assert base == "Focal"
        assert settings == {"focal_alpha": 0.5, "focal_gamma": 1.0}

    def test_parse_empty_settings(self):
        base, settings = _parse_loss_function_with_settings("SomeLoss:")
        assert base == "SomeLoss"
        assert settings == {}


class TestLossFunctionTuningValidation:
    """Test validation of loss function + tuning compatibility."""

    def test_validation_pass_no_tuning(self):
        _validate_loss_function_tuning(
            "Focal:focal_alpha=0.5;focal_gamma=1.0",
            tune_loss_function=False,
            model_type="classification_binary",
            target_type="single_target",
        )

    def test_validation_pass_no_loss_function(self):
        _validate_loss_function_tuning(
            None, tune_loss_function=True, model_type="classification_binary", target_type="single_target"
        )

    @pytest.mark.parametrize(
        "loss_function, model_type",
        [
            ("Focal:focal_alpha=0.5;focal_gamma=1.0", "classification_binary"),
            ("Tweedie:variance_power=1.5", "regression"),
            # List-valued settings are no numbers, but they are settings all the same
            ("MultiQuantile:alpha=0.1,0.5,0.9", "regression"),
        ],
    )
    def test_validation_error_settings_with_tuning(self, loss_function, model_type):
        with pytest.raises(
            ConfigurationError, match="Cannot pass loss function with settings when tune_loss_function=True"
        ):
            _validate_loss_function_tuning(
                loss_function, tune_loss_function=True, model_type=model_type, target_type="single_target"
            )

    @pytest.mark.parametrize(
        "loss_function, model_type, tunable",
        [
            ("Tweedie", "classification_binary", "['Focal']"),
            ("CrossEntropy", "classification_binary", "['Focal']"),
            ("MAE", "regression", "['Tweedie']"),
            ("RMSEWithUncertainty", "regression", "['Tweedie']"),
        ],
    )
    def test_validation_error_lists_losses_with_tunable_settings(self, loss_function, model_type, tunable):
        with pytest.raises(ConfigurationError, match="not yet compatible with loss function tuning") as error:
            _validate_loss_function_tuning(
                loss_function, tune_loss_function=True, model_type=model_type, target_type="single_target"
            )
        assert tunable in str(error.value)
        assert "tune_loss_function=False" in str(error.value)

    @pytest.mark.parametrize(
        "model_type, target_type, accepted_losses",
        [
            ("classification_binary", "single_target", ["Logloss", "Focal"]),
            ("classification_binary", "multi_target", ["MultiLogloss"]),
            ("classification_multiclass", "single_target", ["MultiClass"]),
            ("regression", "single_target", ["RMSE", "Tweedie"]),
            ("regression", "multi_target", ["MultiRMSEWithMissingValues"]),
        ],
    )
    def test_default_loss_and_losses_with_tunable_settings_are_accepted(self, model_type, target_type, accepted_losses):
        for loss in accepted_losses:
            _validate_loss_function_tuning(
                loss, tune_loss_function=True, model_type=model_type, target_type=target_type
            )

    @pytest.mark.parametrize(
        "model_class, kwargs",
        [
            (CatboostRegressorMother, {"target_type": "multi_target", "loss_function": "MultiRMSE"}),
            (
                CatboostClassifierMother,
                {"model_type": "classification_multiclass", "loss_function": "MultiClassOneVsAll"},
            ),
            (CatboostClassifierMother, {"target_type": "multi_target", "loss_function": "MultiCrossEntropy"}),
        ],
    )
    def test_configurations_without_loss_tuning_accept_any_loss(self, model_class, kwargs):
        # The flag has no effect here, so it must not reject a valid fixed loss
        model = model_class(tune_loss_function=True, **kwargs)
        assert model.get_params()["loss_function"] == kwargs["loss_function"]
        assert model.additional_default_parameters() == []

    def test_multiclass_loss_is_kept_when_loss_tuning_is_a_no_op(self, X):
        model = CatboostClassifierMother(
            model_type="classification_multiclass", loss_function="MultiClassOneVsAll", tune_loss_function=True
        )

        params = model.get_hyperparameter_space(X, pd.Series(np.arange(len(X)) % 3), optuna.create_study().ask())

        assert "loss_function" not in params
        assert clone(model).set_params(**params).get_params()["loss_function"] == "MultiClassOneVsAll"

    def test_quantile_regression_rejects_loss_tuning(self):
        with pytest.raises(ConfigurationError, match="with settings"):
            CatboostRegressorMother(quantiles=[0.1, 0.9], tune_loss_function=True)


class TestTuningFlagDefaults:
    """All tune_* flags are opt-in."""

    @pytest.mark.parametrize("model_class", [CatboostClassifierMother, CatboostRegressorMother])
    def test_default_tuning_flags_false(self, model_class):
        model = model_class(iterations=10)
        assert model.tune_tree_structure_type is False
        assert model.tune_loss_function is False
        assert model.tune_boosting_type is False
        assert model.tune_bootstrap_level is False

    @pytest.mark.parametrize("model_class", [CatboostClassifierMother, CatboostRegressorMother])
    def test_tuning_flags_round_trip_through_get_params(self, model_class):
        model = model_class(
            iterations=10, tune_tree_structure_type=True, tune_loss_function=True, tune_boosting_type=True
        )
        params = model.get_params()
        model2 = model_class(**params)
        assert model2.tune_tree_structure_type is True
        assert model2.tune_loss_function is True
        assert model2.tune_boosting_type is True

    def test_loss_function_validation_on_init(self):
        with pytest.raises(
            ConfigurationError, match="Cannot pass loss function with settings when tune_loss_function=True"
        ):
            CatboostClassifierMother(
                iterations=10, tune_loss_function=True, loss_function="Focal:focal_alpha=0.5;focal_gamma=1.0"
            )


class TestSearchSpaceRanges:
    """Ranges without settings that are bad by construction."""

    def test_learning_rate_range_follows_rows_and_trees(self, X, y_binary):
        trial = optuna.create_study().ask()
        CatboostClassifierMother().get_hyperparameter_space(X, y_binary, trial)
        distribution = trial.distributions["learning_rate"]
        expected_low, expected_high = _catboost_learning_rate_bounds(len(X), 1000, "classification_binary")

        assert distribution.log is True
        assert distribution.low == pytest.approx(expected_low)
        assert distribution.high == pytest.approx(expected_high)
        assert distribution.low <= 0.03 <= distribution.high
        assert 1e-4 <= distribution.low and distribution.high == 0.5

    def test_more_trees_lower_the_learning_rate_range(self, X, y_binary):
        def bounds(iterations: int) -> tuple[float, float]:
            trial = optuna.create_study().ask()
            CatboostClassifierMother(iterations=iterations).get_hyperparameter_space(X, y_binary, trial)
            distribution = trial.distributions["learning_rate"]
            return distribution.low, distribution.high

        low_few, high_few = bounds(100)
        low_many, high_many = bounds(5000)
        assert low_many < low_few
        assert high_few == high_many == 0.5
        assert low_few <= 0.03 <= high_few
        assert low_many <= 0.03 <= high_many

    def test_automatic_learning_rate_matches_catboost_formula(self):
        # options_helper.cpp: Logloss, CPU, no validation set, boost_from_average off.
        n_rows, n_iterations = 80, 1000
        expected = min(np.exp(0.427 * np.log(n_rows) - 7.525), 0.5)
        assert _catboost_automatic_learning_rate(n_rows, n_iterations, "classification_binary") == pytest.approx(
            expected
        )
        # More trees scale the same rate by (iterations / 1000) ** C.
        scaled = expected * (4000 / 1000) ** -0.917
        assert _catboost_automatic_learning_rate(n_rows, 4000, "classification_binary") == pytest.approx(scaled)

    def test_small_data_reaches_1e_4_and_larger_data_stays_above_1e_3(self):
        small_low, small_high = _catboost_learning_rate_bounds(20, 1000, "regression")
        large_low, large_high = _catboost_learning_rate_bounds(2000, 1000, "classification_binary")

        assert small_low == pytest.approx(1e-4)
        assert small_low <= 0.03 <= small_high
        assert large_low > 1e-3
        assert large_low <= 0.03 <= large_high
        assert large_high == 0.5

    def test_focal_ranges_are_narrow_and_gamma_strictly_positive(self, X, y_binary):
        trial = _enqueued_trial({**_BASE_TRIAL_PARAMS, "loss_function": "Focal"})
        params = CatboostClassifierMother(tune_loss_function=True).get_hyperparameter_space(X, y_binary, trial)

        assert (trial.distributions["alpha"].low, trial.distributions["alpha"].high) == (0.1, 0.9)
        assert (trial.distributions["gamma"].low, trial.distributions["gamma"].high) == (0.5, 3.0)
        assert params["loss_function"].startswith("Focal:focal_alpha=")
        # Focal trials do not combine the focal term with balanced class weights
        assert params["auto_class_weights"] == "None"


class TestLossTuning:
    """Choosing the loss vs. tuning the settings of a fixed loss."""

    def test_classifier_chooses_between_logloss_and_focal_by_default(self, X, y_binary):
        trial = optuna.create_study().ask()
        CatboostClassifierMother(tune_loss_function=True).get_hyperparameter_space(X, y_binary, trial)
        assert trial.distributions["loss_function"].choices == ("Logloss", "Focal")

    def test_classifier_keeps_explicit_focal_and_tunes_its_settings(self, X, y_binary):
        model = CatboostClassifierMother(loss_function="Focal", tune_loss_function=True)
        trial = _enqueued_trial({**_BASE_TRIAL_PARAMS, "alpha": 0.3, "gamma": 2.5})

        params = model.get_hyperparameter_space(X, y_binary, trial)

        assert "loss_function" not in trial.distributions
        assert params["loss_function"] == "Focal:focal_alpha=0.3;focal_gamma=2.5"
        # The class weights are the user's choice when the loss is fixed
        assert "auto_class_weights" not in params

    def test_regressor_chooses_loss_and_offers_tweedie_for_non_negative_targets(self, X, y_positive):
        trial = optuna.create_study().ask()
        CatboostRegressorMother(tune_loss_function=True).get_hyperparameter_space(X, y_positive, trial)
        assert trial.distributions["loss_function"].choices == ("RMSE", "MAE", "LogCosh", "Tweedie")

        trial = optuna.create_study().ask()
        CatboostRegressorMother(tune_loss_function=True).get_hyperparameter_space(X, y_positive - 10, trial)
        assert "Tweedie" not in trial.distributions["loss_function"].choices

    def test_regressor_keeps_explicit_tweedie_and_tunes_variance_power(self, X, y_positive):
        model = CatboostRegressorMother(loss_function="Tweedie", tune_loss_function=True)
        trial = _enqueued_trial({**_BASE_TRIAL_PARAMS, "Tweedie:variance_power": 1.3})

        params = model.get_hyperparameter_space(X, y_positive, trial)

        assert "loss_function" not in trial.distributions
        assert params["loss_function"] == "Tweedie:variance_power=1.3"

    @pytest.mark.parametrize(
        "model, y_name",
        [
            (CatboostClassifierMother(loss_function="CrossEntropy"), "y_binary"),
            (CatboostRegressorMother(loss_function="MAE"), "y_positive"),
        ],
    )
    def test_set_params_enabling_incompatible_loss_tuning_raises_when_tuning(self, X, model, y_name, request):
        # set_params skips the constructor check, so the search space checks again
        model.set_params(tune_loss_function=True)
        with pytest.raises(ConfigurationError, match="not yet compatible"):
            model.get_hyperparameter_space(X, request.getfixturevalue(y_name), optuna.create_study().ask())

    @pytest.mark.parametrize(
        "model, sampled_loss",
        [
            (CatboostClassifierMother(tune_loss_function=True), "Focal:focal_alpha=0.3;focal_gamma=2.5"),
            (CatboostClassifierMother(loss_function="Focal", tune_loss_function=True), "Focal:focal_alpha=0.3"),
            (CatboostRegressorMother(tune_loss_function=True), "MAE"),
            (CatboostRegressorMother(tune_loss_function=True), "Tweedie:variance_power=1.3"),
        ],
    )
    def test_sampled_loss_survives_cloning(self, model, sampled_loss):
        # MotherTuner sets the sampled parameters, then cross-validation clones the estimator
        candidate = clone(model).set_params(loss_function=sampled_loss)

        cloned = clone(candidate)

        assert cloned.get_params()["loss_function"] == sampled_loss
        assert cloned.tune_loss_function is True

    def test_sampled_focal_loss_cross_validates(self, X, y_binary):
        model = CatboostClassifierMother(tune_loss_function=True, iterations=5, verbose=0)
        trial = _enqueued_trial({**_BASE_TRIAL_PARAMS, "loss_function": "Focal", "alpha": 0.5, "gamma": 2.0})
        candidate = clone(model).set_params(**model.get_hyperparameter_space(X, y_binary, trial))

        clone(candidate).fit(X, y_binary)

    @pytest.mark.parametrize(
        "model, y_name, sampled_prefix",
        [
            (CatboostClassifierMother(loss_function="Focal:", tune_loss_function=True), "y_binary", "Focal:focal_"),
            (CatboostRegressorMother(loss_function="Tweedie:", tune_loss_function=True), "y_positive", "Tweedie:"),
        ],
    )
    def test_loss_with_empty_settings_is_kept(self, X, model, y_name, sampled_prefix, request):
        trial = optuna.create_study().ask()

        params = model.get_hyperparameter_space(X, request.getfixturevalue(y_name), trial)

        # Only the settings are tuned; "Focal:" does not become a choice between Logloss and Focal
        assert "loss_function" not in trial.distributions
        assert params["loss_function"].startswith(sampled_prefix)


class TestTunedEstimatorIsReusable:
    """A tuned estimator keeps the loss that tuning started from in loss_function_before_tuning."""

    @pytest.mark.parametrize(
        "model, y_name, sampled",
        [
            (CatboostClassifierMother(tune_loss_function=True), "y_binary", {"loss_function": "Focal"}),
            (CatboostClassifierMother(loss_function="Focal", tune_loss_function=True), "y_binary", {}),
            (CatboostRegressorMother(tune_loss_function=True), "y_positive", {"loss_function": "MAE"}),
            (CatboostRegressorMother(tune_loss_function=True), "y_positive", {"loss_function": "Tweedie"}),
        ],
    )
    def test_tuned_estimator_can_be_rebuilt_and_tuned_again(self, X, model, y_name, sampled, request):
        y = request.getfixturevalue(y_name)
        trial = _enqueued_trial({**_BASE_TRIAL_PARAMS, **sampled})
        tuned = clone(model).set_params(**model.get_hyperparameter_space(X, y, trial))
        assert tuned.get_params()["loss_function"] != model.get_params()["loss_function"]

        rebuilt = type(tuned)(**tuned.get_params())

        assert rebuilt.get_params()["loss_function"] == tuned.get_params()["loss_function"]
        assert rebuilt.get_params()["loss_function_before_tuning"] == model.get_params()["loss_function"]
        # Tuning again starts from the original request, with the same search space and starts
        again = optuna.create_study().ask()
        rebuilt.get_hyperparameter_space(X, y, again)
        assert ("loss_function" in again.distributions) == ("loss_function" in trial.distributions)
        assert rebuilt.additional_default_parameters() == model.additional_default_parameters()

    def test_mother_tuner_result_can_be_tuned_again(self, X, y_binary):
        model = CatboostClassifierMother(tune_loss_function=True, iterations=5, verbose=0, thread_count=1)

        tuned = MotherTuner(scorer="roc_auc", n_trials_optuna=2, n_startup_trials=10).optimize(
            model, X=X, y=y_binary, cross_validation=KFold(n_splits=2)
        )
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=2, n_startup_trials=10)
        tuner.optimize(tuned, X=X, y=y_binary, cross_validation=KFold(n_splits=2))

        assert tuned.get_params()["loss_function_before_tuning"] == "Logloss"
        # The second run evaluates the Focal start again
        assert tuner.study.trials[1].params["loss_function"] == "Focal"


class TestStateBeforeTuning:
    """The loss and class weights from before tuning survive pickling and are reset by the user's own values."""

    @pytest.mark.parametrize(
        "model, tuned_params",
        [
            (
                CatboostClassifierMother(tune_loss_function=True, iterations=5, verbose=0),
                {
                    "loss_function": "Focal:focal_alpha=0.3;focal_gamma=2.5",
                    "loss_function_before_tuning": "Logloss",
                    "auto_class_weights": "None",
                    "auto_class_weights_before_tuning": "Balanced",
                },
            ),
            (
                CatboostRegressorMother(tune_loss_function=True, iterations=5, verbose=0),
                {"loss_function": "MAE", "loss_function_before_tuning": "RMSE"},
            ),
        ],
    )
    def test_state_before_tuning_survives_pickling(self, X, y_binary, model, tuned_params):
        tuned = clone(model).set_params(**tuned_params).fit(X, y_binary)

        restored = pickle.loads(pickle.dumps(tuned))

        assert restored.get_params().items() >= tuned_params.items()
        clone(restored)

    @pytest.mark.parametrize("model_class", [CatboostClassifierMother, CatboostRegressorMother])
    def test_setting_a_loss_resets_the_loss_before_tuning(self, model_class):
        tuned = model_class(tune_loss_function=True).set_params(
            loss_function="MAE" if model_class is CatboostRegressorMother else "Logloss",
            loss_function_before_tuning="RMSE" if model_class is CatboostRegressorMother else "Logloss",
        )

        tuned.set_params(loss_function="Tweedie" if model_class is CatboostRegressorMother else "Focal")

        assert tuned.get_params()["loss_function_before_tuning"] is None

    def test_setting_class_weights_resets_the_weights_before_tuning(self):
        tuned = CatboostClassifierMother(tune_loss_function=True).set_params(
            auto_class_weights="None", auto_class_weights_before_tuning="Balanced"
        )

        tuned.set_params(auto_class_weights="SqrtBalanced")

        assert tuned.get_params()["auto_class_weights_before_tuning"] is None

    @pytest.mark.parametrize(
        "kwargs, weights", [({}, "Balanced"), ({"auto_class_weights": "SqrtBalanced"}, "SqrtBalanced")]
    )
    def test_logloss_trials_of_a_retuned_estimator_use_the_weights_before_tuning(self, X, y_binary, kwargs, weights):
        model = CatboostClassifierMother(tune_loss_function=True, **kwargs)
        focal = _enqueued_trial({**_BASE_TRIAL_PARAMS, "loss_function": "Focal", "alpha": 0.5, "gamma": 2.0})
        tuned = clone(model).set_params(**model.get_hyperparameter_space(X, y_binary, focal))
        assert tuned.get_params()["auto_class_weights"] == "None"

        logloss = _enqueued_trial({**_BASE_TRIAL_PARAMS, "loss_function": "Logloss"})
        params = tuned.get_hyperparameter_space(X, y_binary, logloss)

        assert (params["auto_class_weights"], params["auto_class_weights_before_tuning"]) == (weights, weights)


class TestSettingsKeptWhenNotTuned:
    """Settings of the estimator are kept when their tune_* flag is off."""

    @pytest.mark.parametrize("model_class", [CatboostClassifierMother, CatboostRegressorMother])
    def test_boosting_type_is_kept(self, X, y_binary, model_class):
        trial = optuna.create_study().ask()
        params = model_class(boosting_type="Ordered").get_hyperparameter_space(X, y_binary, trial)
        assert params["boosting_type"] == "Ordered"
        assert "boosting_type" not in trial.distributions

    @pytest.mark.parametrize("model_class", [CatboostClassifierMother, CatboostRegressorMother])
    def test_grow_policy_is_kept(self, X, y_binary, model_class):
        trial = optuna.create_study().ask()
        params = model_class(grow_policy="Lossguide").get_hyperparameter_space(X, y_binary, trial)
        assert params["grow_policy"] == "Lossguide"
        assert params["boosting_type"] == "Plain"
        assert "max_leaves" in trial.distributions
        assert "grow_policy" not in trial.distributions


class TestAdditionalDefaultParameters:
    """One starting configuration per option of every enabled tune_* flag."""

    @pytest.mark.parametrize("model_class", [CatboostClassifierMother, CatboostRegressorMother])
    def test_no_starts_without_flags(self, model_class):
        assert model_class().additional_default_parameters() == []

    @pytest.mark.parametrize(
        "flags, expected_overrides",
        [
            (
                {"tune_tree_structure_type": True},
                [{"grow_policy": "Depthwise"}, {"grow_policy": "Lossguide", "max_leaves": 31}],
            ),
            ({"tune_boosting_type": True}, [{"grow_policy": "SymmetricTree", "boosting_type": "Ordered"}]),
            (
                {"tune_bootstrap_level": True},
                [
                    {"bootstrap_type": "Bayesian", "bagging_temperature": 1.0},
                    {"bootstrap_type": "Bernoulli", "subsample": 0.66},
                ],
            ),
            ({"tune_loss_function": True}, [{"loss_function": "Focal", "alpha": 0.5, "gamma": 2.0}]),
        ],
    )
    def test_classifier_starts_per_flag(self, flags, expected_overrides):
        model = CatboostClassifierMother(**flags)
        defaults = model.default_parameters(prefix="clf__")

        starts = model.additional_default_parameters(prefix="clf__")

        expected = [{**defaults, **{"clf__" + k: v for k, v in o.items()}} for o in expected_overrides]
        assert starts == expected

    def test_regressor_loss_starts(self):
        defaults = CatboostRegressorMother().default_parameters()
        starts = CatboostRegressorMother(tune_loss_function=True).additional_default_parameters()
        assert starts == [{**defaults, "loss_function": "MAE"}, {**defaults, "loss_function": "LogCosh"}]

        # A fixed Tweedie loss starts from variance_power=1.5 in the default trial, so it needs no start
        fixed = CatboostRegressorMother(loss_function="Tweedie", tune_loss_function=True)
        assert fixed.default_parameters() == {**defaults, "Tweedie:variance_power": 1.5}
        assert fixed.additional_default_parameters() == []

    def test_classifier_fixed_focal_settings_are_in_the_defaults(self):
        defaults = CatboostClassifierMother().default_parameters()
        fixed = CatboostClassifierMother(loss_function="Focal", tune_loss_function=True, tune_bootstrap_level=True)

        assert fixed.default_parameters() == {**defaults, "alpha": 0.5, "gamma": 2.0}
        # Every start keeps the Focal settings of the default trial
        starts = fixed.additional_default_parameters()
        assert [start["bootstrap_type"] for start in starts] == ["Bayesian", "Bernoulli"]
        assert all((start["alpha"], start["gamma"]) == (0.5, 2.0) for start in starts)

    @pytest.mark.parametrize("kwargs, max_leaves", [({}, 31), ({"max_leaves": 20}, 20)])
    def test_fixed_lossguide_max_leaves_is_in_the_defaults(self, kwargs, max_leaves):
        model = CatboostClassifierMother(grow_policy="Lossguide", tune_loss_function=True, **kwargs)

        assert model.default_parameters()["max_leaves"] == max_leaves
        assert [start["max_leaves"] for start in model.additional_default_parameters()] == [max_leaves]
        # With tune_tree_structure_type the policy is sampled, and the Lossguide start sets max_leaves
        tuned_policy = CatboostClassifierMother(grow_policy="Lossguide", tune_tree_structure_type=True)
        assert "max_leaves" not in tuned_policy.default_parameters()

    @pytest.mark.parametrize(
        "model, y_name",
        [
            (CatboostClassifierMother(loss_function="Focal", tune_loss_function=True), "y_binary"),
            (CatboostRegressorMother(loss_function="Tweedie", tune_loss_function=True), "y_positive"),
            (CatboostClassifierMother(grow_policy="Lossguide", tune_loss_function=True), "y_binary"),
        ],
    )
    def test_default_trial_and_starts_sample_nothing_at_random_for_fixed_branches(self, X, model, y_name, request):
        y = request.getfixturevalue(y_name)
        for parameters in [model.default_parameters(), *model.additional_default_parameters()]:
            trial = _enqueued_trial(parameters)
            model.get_hyperparameter_space(X, y, trial)
            assert trial.params.items() <= parameters.items(), (parameters, trial.params)

    @pytest.mark.parametrize(
        "model",
        [
            CatboostClassifierMother(model_type="classification_multiclass", tune_loss_function=True),
            CatboostClassifierMother(target_type="multi_target", tune_loss_function=True),
            CatboostRegressorMother(target_type="multi_target", tune_loss_function=True),
        ],
    )
    def test_no_loss_starts_without_alternative_loss(self, model):
        assert model.additional_default_parameters() == []

    @pytest.mark.parametrize(
        "model, y_name",
        [
            (
                CatboostClassifierMother(
                    tune_tree_structure_type=True,
                    tune_boosting_type=True,
                    tune_bootstrap_level=True,
                    tune_loss_function=True,
                ),
                "y_binary",
            ),
            (
                CatboostRegressorMother(
                    tune_tree_structure_type=True,
                    tune_boosting_type=True,
                    tune_bootstrap_level=True,
                    tune_loss_function=True,
                ),
                "y_positive",
            ),
            (CatboostRegressorMother(loss_function="Tweedie", tune_loss_function=True), "y_positive"),
        ],
    )
    def test_every_start_lies_in_the_search_space(self, X, model, y_name, request):
        y = request.getfixturevalue(y_name)
        study = optuna.create_study()
        for start in model.additional_default_parameters():
            study.enqueue_trial(start)
            trial = study.ask()
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # Optuna warns about enqueued values outside the space
                model.get_hyperparameter_space(X, y, trial)
            # Every sampled parameter takes the value of the start
            assert all(start[name] == value for name, value in trial.params.items()), (start, trial.params)
            study.tell(trial, 0.0)

    @pytest.mark.parametrize(
        "kwargs, has_ordered_start",
        [
            ({}, True),
            ({"grow_policy": "Depthwise"}, False),
            ({"grow_policy": "Depthwise", "tune_tree_structure_type": True}, True),
        ],
    )
    def test_ordered_start_only_when_symmetric_trees_are_reachable(self, kwargs, has_ordered_start):
        starts = CatboostRegressorMother(tune_boosting_type=True, **kwargs).additional_default_parameters()
        assert any(start["boosting_type"] == "Ordered" for start in starts) is has_ordered_start

    def test_transformed_target_wrapper_delegates_starts(self):
        regressor = CatboostRegressorMother(tune_tree_structure_type=True)
        wrapper = ml_utils.MotherTransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)

        assert wrapper.additional_default_parameters(prefix="reg__") == regressor.additional_default_parameters(
            prefix="reg__regressor__"
        )
        assert len(wrapper.additional_default_parameters()) == 2
        pipeline_starts = PipelineWithHyperparameterRooting([("ml_model", wrapper)]).additional_default_parameters()
        assert [start["ml_model__regressor__grow_policy"] for start in pipeline_starts] == ["Depthwise", "Lossguide"]

    def test_starts_are_only_derived_for_the_estimators_own_search_space(self):
        model = CatboostClassifierMother(tune_loss_function=True)

        def custom_space(X, y, trial, prefix=""):
            return {"loss_function": trial.suggest_categorical("loss_function", ["Logloss"])}

        def derive(**kwargs):
            return mother_utils.get_additional_default_parameters(
                **{"params": None, "default_parameters": None, "hyperparameter_space_function": None, **kwargs},
                estimator=model,
            )

        assert derive() == model.additional_default_parameters()
        assert derive(hyperparameter_space_function=model.get_hyperparameter_space) == derive()
        assert derive(hyperparameter_space_function=custom_space) == []
        assert derive(default_parameters=model.default_parameters()) == []
        # Explicit starts are always used
        assert derive(hyperparameter_space_function=custom_space, params=[{"loss_function": "Logloss"}]) == [
            {"loss_function": "Logloss"}
        ]

    def test_pipeline_completes_step_starts_with_all_defaults(self):
        pipeline = PipelineWithHyperparameterRooting(
            [("first", CatboostRegressorMother()), ("model", CatboostClassifierMother(tune_loss_function=True))]
        )
        defaults = pipeline.default_parameters()

        starts = pipeline.additional_default_parameters()

        assert starts == [{**defaults, "model__loss_function": "Focal", "model__alpha": 0.5, "model__gamma": 2.0}]


class TestMotherTunerEnqueuesStarts:
    """MotherTuner evaluates the default parameters first and the extra starts afterwards."""

    def test_starts_are_evaluated_after_the_defaults(self, X, y_binary):
        model = CatboostClassifierMother(
            tune_tree_structure_type=True, tune_loss_function=True, iterations=5, verbose=0, thread_count=1
        )
        starts = model.additional_default_parameters()
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=1 + len(starts), n_startup_trials=10)

        tuner.optimize(model, X=X, y=y_binary, cross_validation=KFold(n_splits=2))

        trials = tuner.study.trials
        assert trials[0].params["loss_function"] == "Logloss"
        assert "grow_policy" in trials[0].params and trials[0].params["grow_policy"] == "SymmetricTree"
        assert [t.params.get("grow_policy") for t in trials[1:]] == ["Depthwise", "Lossguide", "SymmetricTree"]
        assert trials[2].params["max_leaves"] == 31
        assert trials[3].params["loss_function"] == "Focal"
        assert (trials[3].params["alpha"], trials[3].params["gamma"]) == (0.5, 2.0)

    def test_fixed_lossguide_starts_are_clamped_to_the_leaf_range(self, X, y_binary):
        # Few rows shrink the Lossguide leaf range below CatBoost's default of 31 leaves
        X_small, y_small = X.iloc[:32], y_binary.iloc[:32]
        model = CatboostClassifierMother(
            grow_policy="Lossguide",
            tune_loss_function=True,
            tune_bootstrap_level=True,
            iterations=5,
            verbose=0,
            thread_count=1,
        )
        starts = model.additional_default_parameters()
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=1 + len(starts), n_startup_trials=10)

        tuner.optimize(model, X=X_small, y=y_small, cross_validation=KFold(n_splits=2))

        trials = tuner.study.trials
        distribution = trials[1].distributions["max_leaves"]
        assert distribution.high < 31
        # Every start is recognized as Lossguide, so its max_leaves is clamped into the sampled range
        assert all(t.params["max_leaves"] == distribution.high for t in trials[1:]), [t.params for t in trials]

    def test_caller_provided_starts_are_not_clamped(self, X, y_binary):
        # 31 leaves lies outside the built-in Lossguide range on 32 rows, but inside the custom range
        X_small, y_small = X.iloc[:32], y_binary.iloc[:32]

        def custom_space(X, y, trial, prefix=""):
            return {"grow_policy": "Lossguide", "max_leaves": trial.suggest_int("max_leaves", 20, 40)}

        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=2, n_startup_trials=10)

        tuner.optimize(
            CatboostClassifierMother(iterations=5, verbose=0, thread_count=1),
            X=X_small,
            y=y_small,
            cross_validation=KFold(n_splits=2),
            hyperparameter_space_function=custom_space,
            default_parameters={"max_leaves": 25},
            additional_default_parameters=[{"grow_policy": "Lossguide", "max_leaves": 31}],
        )

        assert tuner.study.trials[1].params["max_leaves"] == 31

    @pytest.mark.parametrize(
        "kwargs, name, expected",
        [
            ({}, "max_depth", 5),
            ({"grow_policy": "Lossguide"}, "max_leaves", 17),
            ({"grow_policy": "Lossguide", "max_leaves": 20}, "max_leaves", 17),
        ],
    )
    def test_estimator_default_trial_is_clamped_to_the_search_space(self, X, y_binary, kwargs, name, expected):
        # On 32 rows CatBoost samples max_depth in [1, 5] and Lossguide max_leaves in [2, 17]
        model = CatboostClassifierMother(iterations=5, verbose=0, thread_count=1, **kwargs)
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=1, n_startup_trials=10)

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Fixed parameter")  # Optuna's out-of-range warning
            tuner.optimize(model, X=X.iloc[:32], y=y_binary.iloc[:32], cross_validation=KFold(n_splits=2))

        assert tuner.study.trials[0].params[name] == expected

    def test_caller_provided_defaults_are_not_clamped(self, X, y_binary):
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=1, n_startup_trials=10)

        with pytest.warns(UserWarning, match="Fixed parameter max_depth"):
            tuner.optimize(
                CatboostClassifierMother(iterations=5, verbose=0, thread_count=1),
                X=X.iloc[:32],
                y=y_binary.iloc[:32],
                cross_validation=KFold(n_splits=2),
                default_parameters={"max_depth": 6},
            )

        assert tuner.study.trials[0].params["max_depth"] == 6


class TestClampStartingConfigs:
    """Starts are clamped per estimator to the tree-size range that estimator samples on the data."""

    @pytest.mark.parametrize(
        "model, y_name",
        [
            (
                CatboostClassifierMother(
                    tune_tree_structure_type=True,
                    tune_boosting_type=True,
                    tune_bootstrap_level=True,
                    tune_loss_function=True,
                ),
                "y_binary",
            ),
            (CatboostRegressorMother(tune_tree_structure_type=True, tune_loss_function=True), "y_positive"),
            (CatboostClassifierMother(grow_policy="Lossguide", tune_loss_function=True), "y_binary"),
        ],
    )
    def test_clamped_starts_lie_in_the_search_space_on_small_data(self, X, model, y_name, request):
        # 32 rows shrink the depth range to [1, 5], below CatBoost's default max_depth=6
        X_small, y_small = X.iloc[:32], request.getfixturevalue(y_name).iloc[:32]
        starts = optimization_utils.clamp_starting_configs_to_bounds(
            model.additional_default_parameters(), model, X_small, y_small
        )
        study = optuna.create_study()
        for start in starts:
            study.enqueue_trial(start)
            trial = study.ask()
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # Optuna warns about enqueued values outside the space
                model.get_hyperparameter_space(X_small, y_small, trial)
            assert all(start[name] == value for name, value in trial.params.items()), (start, trial.params)
            assert all(type(start[name]) is int for name in ("max_depth", "max_leaves") if name in start), start
            study.tell(trial, 0.0)

    def test_nested_steps_are_resolved_by_prefix(self, X, y_binary):
        from sklearn.tree import DecisionTreeClassifier

        pipeline = PipelineWithHyperparameterRooting(
            [("tree", DecisionTreeClassifier()), ("model", CatboostClassifierMother(tune_tree_structure_type=True))]
        )
        start = {"tree__max_depth": 12, "model__grow_policy": "Depthwise", "model__max_depth": 12}

        [clamped] = optimization_utils.clamp_starting_configs_to_bounds([start], pipeline, X.iloc[:32], y_binary)

        # Only the CatBoost step is clamped; another model's max_depth keeps its value
        assert clamped == {**start, "model__max_depth": 5}

    def test_gaussian_process_depth_uses_its_capped_range(self):
        # 4096 rows give a depth range up to 12, which the GP regressor caps at _MAX_TUNED_DEPTH
        X_large = pd.DataFrame({"a": np.zeros(4096)})
        y_large = pd.Series(np.zeros(4096))
        start = {"max_depth": 12}

        [gp] = optimization_utils.clamp_starting_configs_to_bounds(
            [start], CatboostGaussianProcessRegressorMother(), X_large, y_large
        )
        [regressor] = optimization_utils.clamp_starting_configs_to_bounds(
            [start], CatboostRegressorMother(), X_large, y_large
        )

        assert gp["max_depth"] == CatboostGaussianProcessRegressorMother._MAX_TUNED_DEPTH
        assert regressor["max_depth"] == 12

    def test_user_defaults_switch_off_estimator_starts(self, X, y_binary):
        model = CatboostClassifierMother(tune_loss_function=True, iterations=5, verbose=0, thread_count=1)
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=2, n_startup_trials=10, seed=0)

        tuner.optimize(
            model,
            X=X,
            y=y_binary,
            cross_validation=KFold(n_splits=2),
            default_parameters={"learning_rate": 0.1, "loss_function": "Logloss"},
        )

        assert tuner.study.trials[0].params["learning_rate"] == 0.1
        assert tuner.study.trials[1].params.get("alpha") != 0.5


class TestNestedCrossValidationStarts:
    """mother_cv forwards its unresolved arguments, so nested tuning keeps the estimator's starts."""

    def test_nested_tuning_enqueues_the_starts(self, X, y_binary):
        # mother_cv predicts with 10 virtual ensembles, which needs more than a handful of trees
        model = CatboostClassifierMother(tune_loss_function=True, iterations=50, verbose=0, thread_count=1)
        tuner = MotherTuner(scorer="roc_auc", n_trials_optuna=2, n_startup_trials=10)

        pipeline_utils.mother_cv(
            estimator=model,
            cv=KFold(n_splits=2),
            inner_cv=KFold(n_splits=2),
            X=X,
            y=y_binary,
            tuner=tuner,
        )

        trials = tuner.study.trials
        assert trials[0].params["loss_function"] == "Logloss"
        assert (trials[1].params["loss_function"], trials[1].params["alpha"], trials[1].params["gamma"]) == (
            "Focal",
            0.5,
            2.0,
        )


class TestGaussianProcessDepth:
    """GP CatBoost tunes max_depth in the data-size dependent range of the other CatBoost models."""

    def test_max_depth_is_tuned_in_data_size_range(self, X, y_positive):
        trial = optuna.create_study().ask()
        params = CatboostGaussianProcessRegressorMother().get_hyperparameter_space(X, y_positive, trial)

        min_depth, max_depth = ml_utils.calc_range_tree_depth(X)
        assert (trial.distributions["max_depth"].low, trial.distributions["max_depth"].high) == (min_depth, max_depth)
        assert min_depth <= params["max_depth"] <= max_depth

    def test_max_depth_is_capped_for_large_data(self):
        # Without the cap, 50,000 rows would allow depth 16: 65,536 leaves per tree and posterior sample
        X_large = pd.DataFrame(np.zeros((50_000, 2)))
        trial = optuna.create_study().ask()
        CatboostGaussianProcessRegressorMother().get_hyperparameter_space(X_large, pd.Series(np.zeros(50_000)), trial)
        assert ml_utils.calc_range_tree_depth(X_large)[1] == 16
        assert trial.distributions["max_depth"].high == 10

    def test_max_depth_default_is_the_sampler_default(self):
        assert CatboostGaussianProcessRegressorMother().default_parameters()["max_depth"] == 6
        assert CatboostGaussianProcessRegressorMother().additional_default_parameters() == []

    def test_default_trial_depth_is_clamped_on_small_data(self, X, y_positive):
        # On 32 rows the GP samples max_depth in [1, 5], below the default of 6
        tuner = MotherTuner(scorer="neg_mean_squared_error", n_trials_optuna=1, n_startup_trials=10)

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Fixed parameter")  # Optuna's out-of-range warning
            tuner.optimize(
                CatboostGaussianProcessRegressorMother(samples=2, thread_count=1),
                X=X.iloc[:32],
                y=y_positive.iloc[:32],
                cross_validation=KFold(n_splits=2),
            )

        assert tuner.study.trials[0].params["max_depth"] == 5

    def test_tuned_max_depth_reaches_the_sampler(self, X, y_positive):
        model = CatboostGaussianProcessRegressorMother(samples=2, iterations=20, prior_iterations=5)
        trial = FixedTrial(
            {
                "learning_rate": 0.1,
                "max_depth": 3,
                "prior_iterations": 5,
                "sigma": 0.1,
                "delta": 0.0,
                "random_score_type": "Gumbel",
            }
        )
        candidate = clone(model).set_params(**model.get_hyperparameter_space(X, y_positive, trial))
        assert candidate.gp_params["max_depth"] == 3
