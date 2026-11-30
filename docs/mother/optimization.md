# Hyperparameter optimization (`mother.optimization`)

Mother uses Optuna to search model hyperparameters. Mother model wrappers expose
their search spaces, and Mother-aware scikit-learn compositions collect those
spaces across nested pipeline steps.

## Configure a tuner

`MotherTuner` selects parameters by cross-validation score. The scorer must be a
scikit-learn scorer name or callable. The default sampler is Optuna's TPE sampler.

```python
from mother.optimization import MotherTuner
from mother.settings import MotherSettings

settings = MotherSettings.create()
tuner = MotherTuner(
    scorer=settings.tuning.scorer,
    tuning_direction=settings.tuning.direction,
    n_trials_optuna=settings.tuning.n_trials_optuna,
    n_threads_optuna=settings.tuning.n_threads_optuna,
    n_startup_trials=settings.tuning.n_startup_trials,
    seed=settings.tuning.seed,
    early_stopping_optuna=settings.tuning.early_stopping_optuna,
)
```

The `tuning` settings control:

| Setting | Purpose |
|---|---|
| `scorer` | A valid scikit-learn scorer name, such as `"r2"` for regression. |
| `direction` | `"maximize"` or `"minimize"` the scorer. |
| `n_trials_optuna` | Number of parameter trials. |
| `n_threads_optuna` | Maximum number of parallel CV jobs used during tuning. |
| `n_startup_trials` | Random-sampling trials before TPE-guided search. |
| `seed` | Random seed for the default sampler. |
| `early_stopping_optuna` | Enable Optuna's termination callback; requires the `torch` extra. |

`MotherSettings` stores these options but does not start a search on its own.

## Tune inside nested cross-validation

Pass the tuner and an inner cross-validator to `mother_cv`. The outer cross-
validator estimates generalization; the inner cross-validation selects
hyperparameters on each outer training fold. Without a tuner, `mother_cv` runs
ordinary cross-validation.

```python
from mother.pipeline_utils import mother_cv

# `pipeline`, `X`, `y`, `outer_cv`, and `inner_cv` depend on your dataset.
# results = mother_cv(
#     estimator=pipeline,
#     X=X,
#     y=y,
#     cv=outer_cv,
#     inner_cv=inner_cv,
#     tuner=tuner,
# )
```

Use a Mother-aware pipeline composition, such as
`PipelineWithHyperparameterRooting`, if the search should include model
parameters from nested pipeline steps. An ordinary `sklearn.pipeline.Pipeline`
does not provide this search-space aggregation by itself.

## Search custom estimators

To make a custom model tunable by Mother, implement
`get_hyperparameter_space(X, y, trial, prefix)` and `default_parameters(prefix)`.
See [Models](./models.md#providing-your-own-model) for an example. The
[hyperparameter optimization tutorial](../examples.md) demonstrates a custom
Optuna workflow.
