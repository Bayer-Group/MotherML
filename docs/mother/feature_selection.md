# Feature selection

Feature selection in Mother removes columns that do not help a model before the model sees them. It is built from
scikit-learn transformers, so it fits into the same pipelines as the rest of Mother: it can be cross-validated, tuned
with `MotherTuner` and cached. Each step is one of three kinds:

- **Cleaning** steps remove columns that carry no information: duplicates, constant columns and columns that are
  strongly correlated with another column. They are deterministic and need no model.
- **Importance** steps fit a CatBoost model and keep the features that the model uses. They can use a threshold, which
  Optuna tunes, or [Boruta](#boruta), which decides the number of features itself.
- **Categorical imputation** fills missing values of categorical columns so that they are kept.

The entry point for all of them is `get_feature_selection_pipeline` in `mother.pipeline_utils`. It reads the settings
of the model (the `model` section of `MotherSettings`, or a plain dictionary) and returns a scikit-learn
`ColumnTransformer`.

## Index

- [Quick start](#quick-start)
- [Settings reference](#settings-reference)
- [Which steps run, and in which order](#which-steps-run-and-in-which-order)
- [Cleaning steps](#cleaning-steps): [duplicates](#drop_duplicates), [constant features](#drop_constant),
  [correlated features](#drop_correlated)
- [Categorical imputation](#impute_categorical)
- [Importance-based selection](#importance-based-selection): [where the importances come from](#where-the-importances-come-from),
  [percentiles instead of feature counts](#percentiles-instead-of-feature-counts),
  [threshold and maximum number of features](#threshold-and-maximum-number-of-features)
- [Boruta](#boruta): [Greedy Boruta](#greedy-boruta-the-default), [standard Boruta](#standard-boruta),
  [which one to use](#which-boruta-to-use)
- [Keeping native CatBoost features](#keeping-native-catboost-features)
- [Tuning feature selection](#tuning-feature-selection)
- [Using a selector on its own](#using-a-selector-on-its-own)
- [Checklist and common pitfalls](#checklist-and-common-pitfalls)

## Quick start

The `remainder` setting decides what happens to columns that no step touches. `"passthrough"` keeps them, and `"drop"` removes them, which
matters if you have no importance step.

`.set_output(transform="pandas")` keeps the column names. Without it the output is a NumPy array.

## Settings reference

These keys of the model settings control feature selection. Only the keys of the steps you enable are read.

| Key | Used by | Meaning | Default |
|---|---|---|---|
| `feature_selection_flags` | all steps | List of the flags to apply, see [Which steps run](#which-steps-run-and-in-which-order) | `[]` (no step) |
| `feature_selection_type` | importance steps | Where the importances come from: `"catboost"` or `"permutation"` | required |
| `correlation_threshold` | `DROP_CORRELATED` | Pearson correlation above which two features count as correlated | `0.9` |
| `feature_selection_threshold` | `DROP_UNIMPORTANT` without Boruta | Keep features whose importance is at least this value (signed percentile) | `None`, see [threshold](#threshold-and-maximum-number-of-features) |
| `feature_selection_max_features` | `DROP_UNIMPORTANT` without Boruta | Keep at most this many features, the most important ones first | `None` (no limit) |
| `categorical_features` | all steps | Columns that are categorical. They are never passed to the numeric steps | `[]` |
| `model_type`, `target_type` | importance steps | Select the regression or classification CatBoost model and its loss | required |

Two keyword arguments of `get_feature_selection_pipeline` are not in the settings:

| Argument | Used by | Meaning | Default |
|---|---|---|---|
| `cv` | `"permutation"` importances | Cross-validator for the out-of-fold importances, for example a `GroupKFold` for grouped data | `RepeatedKFold(3 splits, 3 repeats)` when `None` |
| `use_boruta`, `greedy_boruta` | `DROP_UNIMPORTANT` | Select with Boruta, and which Boruta variant | `False`, `True` |

Two more keyword arguments configure `DROP_CORRELATED`: `selection_method` (default `"variance"`) and `method` (default
`"pearson"`). Their meaning is described [below](#drop_correlated).

## Which steps run, and in which order

Each flag adds one step. The numeric steps run in the order of this table, and the categorical imputer is separate.

| Flag | Step | Columns | What it does |
|---|---|---|---|
| `IMPUTE_CATEGORICAL` | `CategoricalImputer` | categorical | Replaces missing values of categorical columns by the label `"missing"` |
| `DROP_DUPLICATES` | `DropDuplicateFeatures` | numeric | Keeps the first of several columns with identical values |
| `DROP_CONSTANT` | `DropConstantFeatures` | numeric | Removes columns with a single value; missing values are ignored |
| `DROP_CORRELATED` | `SmartCorrelatedSelection` | numeric | In each group of correlated columns, keeps one column |
| `DROP_UNIMPORTANT` | importance selector | numeric | Keeps the features the model finds important: by threshold, or with Boruta |

The numeric columns are those that are numeric and not listed in `categorical_features`. The steps run on these columns
only. If the data has a categorical column (for example a column of strings) that is not listed in `categorical_features`,
`get_feature_selection_pipeline` raises a `ValueError` and asks you to declare it.

An empty flag list means that no step runs. Every column then goes to the `remainder`. That is `"drop"` unless you set
it, the scikit-learn default. Use `"passthrough"` to keep all columns without selection.

## Cleaning steps

These steps need no model and no target, so they are cheap and deterministic.

### DROP_DUPLICATES

`DropDuplicateFeatures` compares the values of the numeric columns and removes every column that is identical to an
earlier one. Only the first column of each identical set is kept, as in the quick start, where `copy_of_x0` is removed.

### DROP_CONSTANT

`DropConstantFeatures` removes columns that have one unique value. It is configured with `missing_values="ignore"`, so
missing values are not counted as a second value. A column of ones and missing values is therefore constant.

### DROP_CORRELATED

`SmartCorrelatedSelection` finds groups of numeric columns whose pairwise Pearson correlation is at least
`correlation_threshold` (0.9 by default), and keeps one column from each group. The choice is set with
`selection_method`:

| `selection_method` | Keeps from each correlated group |
|---|---|
| `"variance"` (default) | the column with the highest variance |
| `"missing_values"` | the column with the fewest missing values |
| `"cardinality"` | the column with the most distinct values |
| `"corr_with_target"` | the column with the highest absolute correlation with the target; needs `y` |
| `"model_performance"` | the column that a model finds most important when trained on each member of the group |

The correlation method is `method="pearson"` unless you pass a different string or a callable, as the feature_engine
documentation describes. Missing values are ignored by default (`missing_values="ignore"`).

!!! tip

    `selection_method` decides which column of a correlated group survives. It does not change which groups are found.
    Use `"corr_with_target"` when the column closest to the endpoint should survive, and `"variance"` when the scale of
    the columns should decide.

## Categorical imputation

`IMPUTE_CATEGORICAL` needs `categorical_features` to be non-empty. Otherwise `get_feature_selection_pipeline` raises a
`ConfigurationError`. Missing values in the declared categorical columns are replaced with the label `"missing"`, so
they become a category of their own instead of being lost. Categorical columns never enter the numeric steps.

## Importance-based selection

The `DROP_UNIMPORTANT` flag fits a model and keeps the features with the highest importance. The model is a CatBoost
model with the loss for the task (`model_type` and `target_type`). Its constructor is fixed in the selection code: it
silences the output, allows constant labels, and uses CatBoost's default number of iterations. The `parameters` of the
model settings are not used for the selector, so a `iterations` or `depth` setting in the model section does not
change the selection.

### Where the importances come from

`feature_selection_type` decides how the importances are computed.

| `feature_selection_type` | Importance | Data it is computed on | Notes |
|---|---|---|---|
| `"catboost"` | CatBoost's `PredictionValuesChange`, the change of the prediction when a feature is used | The statistics of the trees of one fitted model, on the training data | Fast. Because it uses the training data, it can favour features the model overfits to |
| `"permutation"` | CatBoost's `LossFunctionChange`, the change of the loss when a feature is shuffled | The held-out folds of `cv` | Slower, one model per fold. Shows whether a feature generalises. Multi-target data uses sklearn's permutation importance on six random seeds |

With `"permutation"`, the importance of each feature is the average over the folds of `cv`. Pass a cross-validator that
respects your data structure, for example a `GroupKFold` for compounds from the same series. Without `cv`, Mother warns
and uses a `RepeatedKFold` with three splits and three repeats.

Both types convert the importances into signed percentiles: positive and negative importances are ranked separately, the
most important feature gets 1, and the least important positive feature gets a value close to 0. A feature whose
removal improves the model has a negative value. Zero stays zero.

### Percentiles instead of feature counts

The threshold is a number between 0 and 1, not a count of features and not a raw importance. Mother gets this by
turning the importances into percentiles before the selector sees them:

1. The positive importances are ranked among themselves. The rank divided by the number of positive importances is the
   percentile, so the most important feature gets 1.
2. The negative importances are ranked the same way, separately, and get negative percentiles. The most harmful feature
   gets -1.
3. Zero stays zero.

This has three practical effects:

- **Units do not matter.** CatBoost's `PredictionValuesChange` and the loss change of permutation importance are on
  different scales. After the transform both are a rank, so the same threshold means the same thing for either.
- **The number of features does not matter.** A threshold of 0.5 is "the upper half" whether the data has 6 columns or
  600. The search space of the threshold is therefore always 0 to 1, and Optuna can use it for any dataset without
  knowing the scale of the importances.
- **Outliers do not squash the rest.** One very large importance does not push all other features towards zero, because
  only ranks are used.

The percentiles are relative to the features that have a positive importance, not to all features. If only three of 20
features have a positive importance, a threshold of 0.5 keeps about two of those three, not half of the 20 columns.

`feature_selection_max_features` is the exception. It is an integer count, because scikit-learn caps the number of
selected features with the largest importances, so it cannot take a fraction. To keep a fraction of the columns, compute
the count from the number of features yourself, for example `math.ceil(0.2 * n_features)`.

### Threshold and maximum number of features

Without Boruta, `MotherSelectFromModel` keeps features whose percentile importance is at least
`feature_selection_threshold`, and at most `feature_selection_max_features` of them, starting with the most important.

- **Threshold not set.** If `feature_selection_threshold` is `None` (the default), the selector uses the mean of the
  importances, so features at or above the average are kept. Set the threshold explicitly to control the selection.
- **Default threshold for tuning.** The first trial of a tuning run uses a threshold of the smallest positive float, so
  every feature with a positive importance is kept.
- **Tuned threshold.** Optuna samples the threshold from 0 to 1 in steps of 0.25. A threshold `t` keeps about the top
  `1 - t` share of the features with a positive importance, so 0.5 keeps roughly half of them and 1 keeps only the most
  important feature.

Negative importances are removed by every threshold of zero or more, which is the intended behaviour: those features
make the model worse.

A threshold of exactly 0 keeps the zero-importance features too, because the comparison is `>=`. That is why the default
is the smallest positive float: it removes the zeros and keeps every positive feature. Optuna's search space includes 0,
so a tuned threshold can be 0 and keep features that the model does not use at all.

## Boruta

Boruta is a wrapper method. It adds a shuffled copy of every feature (a *shadow* feature), fits a model on the extended
table many times, and compares each real feature with the best shadow feature. A feature that beats the shadows
consistently is important. Mother uses Boruta with the same importance estimators as above, so the Boruta selector
also works with `"catboost"` and `"permutation"` importances.

Set `use_boruta=True` as a keyword argument of `get_feature_selection_pipeline`. Boruta then decides how many features to
keep. The threshold and `feature_selection_max_features` are not used, and Optuna does not tune the selection step.
The Boruta selector uses a fixed random seed of 42.

### Greedy Boruta (the default)

With `use_boruta=True`, Mother uses Greedy Boruta (`MotherGreedyBorutaPy`), because `greedy_boruta` defaults to `True`.
It differs from standard Boruta in three ways:

- A feature is confirmed as soon as it beats the best shadow feature once.
- The number of iterations is fixed in advance, from `alpha` and the number of features (9 for 20 features). Standard
  Boruta runs up to 100.
- There are no tentative features. A feature without any hit is rejected.

The result keeps all relevant features reliably, and it also lets some noise features through, roughly a third of them
for 20 features. On a small table the share is higher: in a test with six columns, two of them relevant, Greedy Boruta kept every column,
while standard Boruta kept the two relevant ones. The downstream model still weights the remaining
features, so a few extra noise features cost little, and the selection is much faster.

### Standard Boruta

`use_boruta=True, greedy_boruta=False` uses standard Boruta (`MotherBorutaPy`). It tests each feature statistically over
up to 100 iterations, confirms or rejects it, and keeps the tentative features out of the result. It rejects noise
features reliably but takes considerably longer.

### Which Boruta to use

| | Greedy Boruta (default) | Standard Boruta |
|---|---|---|
| Argument | `use_boruta=True` | `use_boruta=True, greedy_boruta=False` |
| Class | `MotherGreedyBorutaPy` | `MotherBorutaPy` |
| Iterations | Fixed, from `alpha` and the number of features | Up to `max_iter` (100) with a test per feature |
| Tentative features | None | Excluded from the output by default |
| Noise features | Some get through | Rejected reliably |
| Speed | Fast | Considerably slower |
| Use when | The downstream model should decide, and speed matters | The selected features are interpreted or reported |

Both variants handle single- and multi-target data, including missing target values for multi-target regression.

## Keeping native CatBoost features

Text and embedding columns, and categorical columns that CatBoost should handle itself, are not numeric and must not be
transformed by the numeric steps. Mother keeps them in the `remainder`. For CatBoost to see them with their names:

- use `remainder="passthrough"` in `pipeline_settings`,
- use `.set_output(transform="pandas")`, and
- set `verbose_feature_names_out=False`.

Declare categorical, text and embedding columns in `categorical_features`, `text_features` and `embedding_features` of the
model settings. The feature-selection builder checks that every categorical column is declared. Values of text and
embedding columns must be valid and not missing, because the imputer does not touch them. Use column names, not positions,
because feature selection can reorder or remove columns. For the full set of rules see the
[configurator chapter](configurator.md).

## Tuning feature selection

With `DROP_UNIMPORTANT` and the threshold selector, the threshold is a hyperparameter of the pipeline. `MotherTuner`
tunes it together with the model, and the parameter has the nested name of the selector in the pipeline. The cleaning
steps have no hyperparameters except `correlation_threshold`, which is a setting and not tuned.

The first trial is the default configuration of the pipeline, which has the threshold of the smallest positive float.
Optuna's other trials then sample the threshold and the model parameters. Boruta selectors have no threshold, so the
search space contains no selection parameter when `use_boruta=True`.

## Using a selector on its own

`get_importance_selector` returns the selector of the importance step, without the rest of the pipeline. It takes the
model settings and the cross-validator, and the Boruta options as keyword arguments. Use it to inspect the importances
or to combine the selector with your own steps.

The selector is a `MotherSelectFromModel` wrapping a `MotherCatboostImportance` or `MotherPermutationImportance`, or a
`MotherGreedyBorutaPy` or `MotherBorutaPy` wrapping one of them. After `fit`, `estimator_.feature_importances_` holds the
percentile importances of the wrapped estimator, and `threshold_` holds the threshold that was applied.

The classes are documented in `mother.ml.estimators`. The selector functions are documented in `mother.pipeline_utils`.

## Checklist and common pitfalls

- **Empty flags remove everything under `remainder="drop"`.** With no flag, no step runs and the default remainder
  drops every column. Use `remainder="passthrough"` to keep the columns.
- **Set the threshold yourself.** Without `feature_selection_threshold`, the selector keeps features at or above the mean
  importance. Tune it, or set it, so the selection does not depend on the mean of the data.
- **Use a grouped `cv` for permutation importances.** Otherwise related compounds can be in the training and test folds
  of the same importance estimate.
- **Mind the threshold of 0.** It keeps zero-importance features, because the comparison is `>=`. Use a small positive
  threshold, such as the default, when only features the model uses should stay.
- **Boruta ignores the threshold.** Setting `feature_selection_threshold` together with `use_boruta=True` has no effect.
- **Declare the categorical features.** Undeclared categorical columns raise an error, and declared categorical columns
  are never passed to the numeric steps.
- **Keep the names.** Call `.set_output(transform="pandas")` and `verbose_feature_names_out=False` to see column names,
  which the CatBoost native features need.
- **Mind the refits.** A threshold selector is refitted in every Optuna trial. Boruta has no hyperparameters, so with
  `settings.pipeline.memory` set, its fitted selector can be cached and reused across trials.
