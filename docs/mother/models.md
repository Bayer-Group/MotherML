# Using different Models

Although mother is build around catboost it basically supports other models from the ML community (like all sklearn estimators). For example, `RandomForest` is already supported. Furthermore, [own models](#providing-your-own-model) can be provided.

## Currently supported models

Mother discovers available model wrappers from `src/mother/ml/models/m_*.py`.
At the moment, the built-in algorithm groups are:

- `catboost`
- `randomforest`
- `lasso`
- `tabpfn`
- `node`
- `tabicl`
- `tabm` (optional `tabm` extra)

`node` and `tabicl` (like `tabpfn`) are optional extras and require their dependencies to be
installed before they show up in the registry, e.g.:

```bash
pip install 'mother-ml[node]'
pip install 'mother-ml[tabicl]'
```

You can always verify what is available in your environment:

```python
from mother import ml

print(ml.get_available_algorithms())
print(ml.get_supported_models())
```

### Built-in model classes

| Algorithm key | Main model classes |
|---|---|
| `catboost` | `CatboostRegressorMother`, `CatboostGaussianProcessRegressorMother`, `CatboostClassifierMother`, `CatboostRankerMother` |
| `randomforest` | `RandomForestRegressorMother`, `RandomForestClassifierMother` |
| `lasso` | `LassoRegressorMother`, `LassoClassifierMother` |
| `tabpfn` | `TabPFNRegressorMother`, `TabPFNClassifierMother` |
| `node` | `NODERegressor`, `NODEClassifier` |
| `tabicl` | `TabICLRegressorMother`, `TabICLClassifierMother` |
| `tabm` | `TabMRegressorMother`, `TabMClassifierMother` |

`node` wraps Neural Oblivious Decision Ensembles (NODE), a neural network architecture for tabular
data with differentiable oblivious decision trees, optionally paired with a probabilistic "flow"
head (NodeFlow) for uncertainty-aware regression. `tabicl` wraps
[TabICL](https://github.com/soda-inria/tabicl), an in-context tabular foundation model.
`tabm` wraps [TabM](https://github.com/yandex-research/tabm), a batch-trained neural ensemble,
through skorch. Install it with `pip install 'mother-ml[tabm]'`.

### Easy usage patterns

The easiest way is to ask Mother for the model class by algorithm and task type, then instantiate it.

```python
from mother import ml

# Regressor (catboost)
reg_cls = ml.get_model_class_by_algorithm_and_type("catboost", "regression")
reg = reg_cls()

# Classifier (random forest)
clf_cls = ml.get_model_class_by_algorithm_and_type("randomForest", "classification")
clf = clf_cls()
```

Use an explicit subtype when needed:

```python
from mother import ml

# Lasso multiclass classifier
lasso_multi_cls = ml.get_model_class_by_algorithm_and_type(
    "lasso", "classification_multiclass"
)
lasso_multi = lasso_multi_cls()
```

Or retrieve all classes for one algorithm and pick one:

```python
from mother import ml

all_catboost_models = ml.get_model_class_by_algorithm("catboost")
print([m.__name__ for m in all_catboost_models])
```

## TabM with skorch

For a runnable tour of the supported functionality, see the
[TabM integration notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/06_tabm_skorch_integration.ipynb).

Install the optional dependencies with `pip install 'mother-ml[tabm]'` or
`uv sync --extra tabm`. TabM uses PyTorch and skorch; installing pytabkit is
not required. The neural architecture is adapted from
[pytabkit's TabM implementation](https://github.com/dholzmueller/pytabkit/blob/main/pytabkit/models/nn_models/tabm.py),
based on [TabM](https://github.com/yandex-research/tabm).

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from mother.ml.models.m_tabm import TabMRegressorMother, TabMClassifierMother

X, y = make_regression(
    n_samples=120, n_features=6, noise=5.0, random_state=42,
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42,
)
demo_parameters = dict(
    n_blocks=1, d_block=32, k=4, max_epochs=5, batch_size=32,
)
regressor = TabMRegressorMother(
    **demo_parameters,
)
regressor.fit(X_train, y_train)
predictions = regressor.predict(X_test)
assert predictions.shape == (len(X_test),)

class_labels = np.where(y_train >= np.median(y_train), "high", "low")
classifier = TabMClassifierMother(**demo_parameters)
classifier.fit(X_train, class_labels)
probabilities = classifier.predict_proba(X_test)
assert probabilities.shape == (len(X_test), 2)
np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
```

This self-contained smoke example uses a deliberately small training budget,
not a recommended configuration for model-quality evaluation.

The estimators support single- and multitarget regression, single-target binary
or multiclass classification, and multitarget binary classification. Missing
target labels are supported for both regression and classification. Both pandas
DataFrames and dense NumPy arrays are accepted. For DataFrames, feature column
names and order must match at prediction time. Sparse inputs, multitarget
multiclass classification, mixed regression/classification tasks in one
estimator, and flow heads are not supported.

### Multitask learning and missing labels

Regression and classification remain separate estimators. Use
`target_type="multi_target"` and a two-dimensional target matrix or DataFrame
to train multiple tasks together. The tasks share one neural backbone, rather
than fitting a separate network per target. Regression uses one output per task;
multitarget binary classification uses one sigmoid output per task.
A target vector or Series is also accepted as a one-column target matrix,
including when CV or tuning flattens a one-column DataFrame. Predictions retain
their two-dimensional multitarget shape, and probabilities remain a list with
one array per task.

```text
                  Shared TabM backbone
                          |
                +---------+---------+
                |                   |
             Task 0              Task 1
                |                   |
           Observed label?     Observed label?
                |                   |
         Yes: include loss   No: mask this loss
```

For classification, each task column must contain exactly two observed classes.
Labels are encoded independently per task; different tasks may use different
label sets. Single-target classification still supports more than two classes.

Like the CatBoost estimators, both TabM classes accept `model_type`
(`"regression"`, `"classification_binary"`, or `"classification_multiclass"`).
The default `None` infers the task from the class and labels; an explicit
`"classification_binary"` rejects labels with more than two classes.
`get_model` passes `model.model_type` from MotherSettings automatically.

```python
from mother.ml.models.m_tabm import TabMRegressorMother, TabMClassifierMother

# Reuse X_train, X_test, y_train, and demo_parameters from the example above.
# Target matrices have shape (n_samples, n_tasks). Missing entries may be NaN.
regression_targets = np.column_stack([y_train, -2.0 * y_train])
binary_targets = np.column_stack([
    (y_train > np.median(y_train)).astype(float),
    (X_train[:, 0] > np.median(X_train[:, 0])).astype(float),
])
regression_targets[::4, 0] = np.nan
regression_targets[1::4, 1] = np.nan
binary_targets[::4, 0] = np.nan
binary_targets[1::4, 1] = np.nan

regressor = TabMRegressorMother(**demo_parameters, target_type="multi_target")
regressor.fit(X_train, regression_targets)
regression_predictions = regressor.predict(X_test)  # (n_test, n_tasks), float64
assert regression_predictions.shape == (len(X_test), 2)
assert np.isfinite(regression_predictions).all()

classifier = TabMClassifierMother(**demo_parameters, target_type="multi_target")
classifier.fit(X_train, binary_targets)
classification_predictions = classifier.predict(X_test)  # (n_test, n_tasks)
task_probabilities = classifier.predict_proba(X_test)
# List of (n_test, 2) probability arrays, one per task.
# classifier.classes_[task] gives the label order for that array.
assert classification_predictions.shape == (len(X_test), 2)
assert len(task_probabilities) == 2
for probabilities in task_probabilities:
    assert probabilities.shape == (len(X_test), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
```

In MotherSettings, set `model.target_type="multi_target"` and use
`model.model_type="regression"` or `"classification_binary"`. Constructor
parameters such as network width remain in `model.parameters`.

Missing labels (`NaN`, `None`, or pandas missing values) are masked, not imputed.
For each mini-batch, the loss first averages over the observed labels and
ensemble members within each task, then averages over tasks that have an
observed label in that batch. Tasks without labels in a batch contribute no
loss. This gives each present task equal weight rather than giving tasks with
more observed labels a larger weight.

Rows with no observed target labels are excluded from training with a warning,
before fitting feature preprocessing or PWL bins. Every regression task needs
at least one observed finite training value; each classification task needs both
classes in the training fold. Infinities are rejected. Numeric and categorical
**input features must still be nonmissing** and should be imputed upstream.

Regression target scaling uses observed values separately for each task and
keeps the missing-label mask intact. This also prevents a target with large
numeric units from dominating solely because of its scale.

Multitarget uncertainty outputs use `target_0_`, `target_1_`, etc., regardless of
the original target column names:

| Output | Multitarget regression | Multitarget binary classification |
|---|---|---|
| `target_i_pred` | Mean member prediction in task units | Decoded class label |
| `target_i_mean_predictions` | Same as `target_i_pred` | Unset |
| `target_i_proba_0`, `target_i_proba_1` | Not returned | Mean class probabilities in task class order |
| `target_i_knowledge_uncertainty` | Member standard deviation in task units | Member disagreement in nats |
| `target_i_data_uncertainty` | Unset | Mean member entropy in nats |
| `target_i_total_uncertainty` | Unset | Entropy of mean probabilities in nats |

`uncertainty_for_opt=True` returns a one-dimensional float array of shape
`(n_samples,)`, the maximum of the per-task knowledge uncertainties. The full
table still has one knowledge column per task. Single-target prediction shapes
and unprefixed uncertainty column names are unchanged.

The estimators' `.score()` methods mask missing evaluation labels. Regression
returns the mean per-task R-squared and requires at least two observed labels
per evaluated task. Classification returns mean per-task accuracy, not
all-tasks-correct subset accuracy, and requires observed labels in each
evaluated task. Evaluation classes absent from training count as incorrect
predictions rather than raising a label-encoding error.
With complete single-target labels, these match the usual
sklearn scoring definitions.

For missing-label CV, use an appropriate splitter such as `KFold`, ensuring
each training fold contains enough observations/classes for every task.
Standard stratification cannot consume arbitrary missing multitask labels.
External sklearn scorers such as `"neg_mean_squared_error"` do not become
missing-label aware automatically. To use the estimator's masked scoring in
MotherTuner, pass a scorer callable:

```python
from mother.optimization.core import MotherTuner

def observed_target_score(estimator, X, y):
    return estimator.score(X, y)

tuner = MotherTuner(scorer=observed_target_score)
```

### Categorical inputs and preprocessing

Declare categorical columns explicitly with `cat_features=["category"]` for a
DataFrame or positional indices for an array. This includes integer-valued
categories. Columns not declared categorical must be finite numeric values.
Impute missing numeric and categorical values upstream.

The estimator fits its numeric scaler, category encoder, and regression-target
scaler on the data supplied to each `fit()` call. Prediction reuses those fitted
transforms; unseen categories use the network's all-zero unknown-category
encoding. Numeric features are preprocessed with `scale_features` and
`quantile_transform` (both default `True`):

- `quantile_transform=True` (default, as in the official TabM pipeline) maps each feature to
  a normal distribution with sklearn's `QuantileTransformer`. It uses about 30
  training rows per quantile (10 to 1000 quantiles) and adds tiny noise before
  fitting so ties in discrete features spread across quantiles. Outliers and
  values outside the training range stay within about ±5, so a single extreme
  row cannot make the network extrapolate wildly. Without this, one row with a
  standardized value of about 1600 in California housing raised log-cosh and
  MSE fold RMSE from about 0.6 to 3 and Tweedie predictions to about 1e91.
- `quantile_transform=False` standardizes to zero mean and unit variance.
- `scale_features=False` leaves numeric features unchanged, whatever
  `quantile_transform` is.

Regression targets are standardized internally and predictions are converted
back to the original target scale. With Tweedie loss, the predicted log mean is
capped so predictions cannot exceed twice the largest training target of each
task.

Numeric feature scaling and regression-target scaling use float64 precision
before converting the prepared training arrays to float32 for the network.
This preserves small differences around large offsets during scaling.
Regression predictions, including the prediction columns in uncertainty
outputs, are restored to original units in float64. With feature scaling
disabled, numeric inputs are still converted to float32 for the network, so
small differences around large offsets may be lost.

When combining TabM with upstream feature selection, preserve its categorical
columns and their names yourself; declaring `cat_features` in TabM does not
configure a separate ColumnTransformer. For configuration-driven construction,
use `model.algorithm="tabm"` and put TabM constructor options, including
`cat_features`, in `model.parameters`.

### Optional numerical embeddings

Numerical embeddings are disabled by default (`num_emb_type="none"`), preserving
the ordinary numeric-input workflow. An embedding changes how each numeric
value is presented to the neural network. Instead of giving the network one
number directly, it gives it a small set of learned signals that can make
useful patterns easier to recognize. The embedding does not create new
measurements; it changes the representation of the values you already have.

Choose an embedding based on the kinds of patterns you expect:

- `"linear"` learns a simple, feature-specific rescaling and offset. This is a
  straightforward way to give each numeric feature its own learned input
  representation.
- `"linear_relu"` adds a threshold-like step to the linear version. This can
  help the model treat values below and above a learned point differently.
- `"periodic"` represents a value with repeating wave-like signals. This can
  help when a feature has a repeating pattern, such as an hour of day or a
  seasonal cycle. For genuinely cyclic features, make sure their numeric
  encoding reflects that cycle (for example, hour-of-day values wrap around).
- `"pwl"` splits the observed range into intervals and learns how the value
  should be represented in each interval. This can help when a feature's effect
  changes across its range, such as a stronger effect at low values and a
  flatter effect at high values.

These are options to try, not guarantees that one representation will work
better. If you are unsure, keep embeddings disabled or use
`num_emb_type="auto"` with MotherTuner to compare no embedding with the four
embedding types.

For example, PWL uses the same configuration as
[pytabkit's TabM adapter](https://github.com/dholzmueller/pytabkit/blob/main/pytabkit/models/alg_interfaces/tabm_interface.py):

```python
from mother.ml.models.m_tabm import TabMRegressorMother

embedded_regressor = TabMRegressorMother(
    **demo_parameters,
    num_emb_type="pwl",
    d_embedding=16,
    num_emb_n_bins=48,
)
embedded_regressor.fit(X_train, y_train)
assert embedded_regressor.predict(X_test).shape == (len(X_test),)
```

The same options work for `TabMClassifierMother` and can be supplied through
`model.parameters` in MotherSettings. PWL uses a piecewise-linear embedding
with quantile-based intervals, fitted from training data only. Its internal
implementation uses version `"B"` without an extra ReLU. `d_embedding`
defaults to 16 for each embedding type; for PWL, `num_emb_n_bins` defaults to
48. The effective number of intervals is capped by the training sample count,
and repeated quantile boundaries are removed, so some features may end up with
fewer intervals.

PWL bins are fitted only on the numeric training data, after optional numeric
scaling, on every `fit()` call (and therefore separately within each CV fold).
Prediction reuses the fitted bins; serialization preserves them. Each numeric
feature is represented with `d_embedding` values inside the model, increasing
the backbone's input size and computational cost without adding new measured
information.
Categorical encoding is unchanged; categorical-only inputs do not use numerical
embeddings. PWL training requires at least three rows. Numeric columns that are
constant in the training data (for example a fingerprint bit that is never set
in a fold) get fixed intervals starting at their value: they encode to zeros
during training and carry no information, and new values at prediction time are
encoded by their distance from the training value.

By default, `n_blocks=None` follows pytabkit's automatic-depth heuristic: use
two blocks when PWL embeddings are active on numeric features, otherwise three.
Linear, linear/ReLU, periodic, and categorical-only inputs therefore use three
blocks. This is a fixed rule, not a search for the best depth. Set
`n_blocks` to a positive integer to use that depth during ordinary fitting;
the actual fitted depth is stored in `n_blocks_` without changing the constructor
parameter. MotherTuner continues to search depths from one to five, overriding
either `None` or an explicit depth, with three blocks in its default first trial.
This changes the untuned PWL default from three blocks to two; specify
`n_blocks=3` to retain the previous depth.

With a fixed embedding type, MotherTuner tunes its settings: `d_embedding`
(integers 4–64, logarithmic sampling) for all types; `num_emb_n_bins` (integers
2–128, logarithmic sampling) for PWL; and `num_emb_n_frequencies` (integers
8–128, logarithmic sampling), `num_emb_frequency_init_scale` (0.001–0.1,
logarithmic sampling), and `num_emb_activation` for periodic embeddings. The
periodic defaults are 48 frequencies, scale 0.01, and activation enabled.

Set `num_emb_type="auto"` to let MotherTuner choose among `"none"` (no
embedding), `"linear"`, `"linear_relu"`, `"periodic"`, and `"pwl"`, then tune
that type's settings. The
default first trial uses PWL with width 16 and 48 bins. `"auto"` is for tuning;
direct `.fit()` requires a specific embedding type. Embeddings remain opt-in:
`num_emb_type="none"` does not search or enable them. Rooted pipelines
automatically prefix these parameters like the other model hyperparameters.

### Recommended configuration

PWL embeddings with the `"tabm-mini"` architecture, the TabM paper's
recommended variant, are worth trying, but compare them with the defaults on
your data:

```python
from mother.ml.models.m_tabm import TabMRegressorMother

pwl_mini_regressor = TabMRegressorMother(num_emb_type="pwl", arch_type="tabm-mini")
```

In benchmarks on scikit-learn datasets, this combination gave the best TabM
result on California housing (R² 0.858 against 0.845 with the defaults, 20,640
rows), Friedman #1 (0.953 against 0.948) and breast cancer (accuracy 0.979
against 0.974), and `"tabm-mini"` on its own did not help. On synthetic
classification data with Gaussian features it was worse than the defaults,
however: accuracy 0.918 against 0.941 on `make_gaussian_quantiles` and 0.841
against 0.875 on `make_classification` (20 features, 3 classes). Use
`num_emb_type="auto"` and `arch_type="auto"` with MotherTuner to let tuning
decide.

On very small datasets the defaults can overfit, because training runs for
the full `max_epochs`. On diabetes (442 rows), the default R² was 0.39, while
25 epochs gave 0.49, on par with ridge regression, and PWL slightly reduced
accuracy. Fewer epochs or a smaller network help there; MotherTuner tunes the
epoch count up to `max_epochs` (see below).

The benchmark also showed that ensemble size matters: with `k=1`, R² dropped
by 0.04 to 0.08 and classification log loss rose sharply, so keep `k` at 16
or more. Feature scaling should stay on unless features are already on a
small, comparable range: without it, California R² fell to about 0.

### Training, tuning, and predictions

- `arch_type="tabm"` is the default. Ensemble members share the main network
  but have their own small adjustments throughout its layers. With
  `"tabm-mini"`, members have their own input adjustments and output heads,
  while sharing the intervening network. Mini has fewer member-specific
  parameters, not fewer members; `k` controls ensemble size for both variants.
- Set `arch_type="auto"` to let MotherTuner compare `"tabm"` and
  `"tabm-mini"`. The first default trial uses `"tabm"`. Explicit choices stay
  fixed during tuning. Like embedding `"auto"`, architecture `"auto"` is for
  tuning; direct `.fit()` requires a specific variant. Architecture and
  embedding selection can be tuned together.
- `loss_function=None` (default) means you have not chosen a loss. Direct
  `.fit()` then trains with squared error for regression and cross-entropy for
  classification, and MotherTuner tunes the loss (see below). The alternatives
  mirror the losses MotherTuner searches for CatBoost. Regressors also accept
  `"mae"`, `"logcosh"`, `"huber"` (`huber_delta` > 0 in target standard
  deviations, default 1.0), and `"tweedie"` (`tweedie_variance_power` in (1, 2),
  default 1.5). Tweedie needs nonnegative targets with a positive value per
  task, such as skewed counts or amounts. Targets are then rescaled without
  centering, and member outputs are log means that are exponentiated before
  averaging. Classifiers also accept `"focal"` for binary tasks, which
  down-weights well-classified samples with a positive `focal_gamma` (default
  2.0, shared by all tasks). Alpha weights the positive class, and each task
  gets its own alpha from one shared `focal_alpha_strength` s in [-1, 1]:
  `alpha = 0.5 + s * (negative fraction - 0.5)`. With s = 1 this is the
  inverse class frequency that the focal loss paper (Lin et al., 2017,
  Section 3.1) mentions for weighted cross-entropy; s = 0 weights both classes
  equally; negative s down-weights the rare class. For focal loss itself the
  paper tuned alpha together with gamma and, perhaps counterintuitively, found
  the rare class works best down-weighted (alpha 0.25 with gamma 2, Section
  4.1), because the focal term already removes most loss from the easy,
  frequent class. The default s = -0.5 follows that finding. Set
  `focal_alpha` to a number in (0, 1) to use one fixed alpha for all tasks
  instead.
- Loss tuning follows CatBoost. The shared `get_hyperparameter_space` calls
    `suggested_params_loss`, which `TabMRegressorMother` and
    `TabMClassifierMother` each implement. What MotherTuner tunes depends on
    `loss_function` and `tune_loss_function`:

    | `loss_function` | `tune_loss_function=True` | `tune_loss_function=False` (default) |
    |---|---|---|
    | `None` (default) | Loss type **and** its parameters are tuned | Default loss (MSE / cross-entropy), nothing tuned |
    | Explicit, e.g. `"huber"` | Loss type fixed, only its own parameters tuned | Loss and its parameters fixed at the given values |
    | Custom callable | Used as given, never tuned | Used as given, never tuned |

    So setting a loss explicitly picks the loss but still tunes what it needs,
    and `tune_loss_function=False` pins a parameter such as `huber_delta`.
    When the type is tuned, each trial first picks a loss —
    `"mse"`, `"logcosh"`, `"huber"`, or `"tweedie"` for regression, and
    `"cross_entropy"` or `"focal"` for classification — and then tunes only that
    loss's parameters. MSE, MAE, log-cosh and cross-entropy have no parameters.
    MAE is not searched because its constant-size gradients
    train neural networks poorly; Huber with a small delta covers that robust
    regime. The Tweedie variance power uses CatBoost's range, 1.000001 to
    1.999999. Ranges for the other losses suit neural networks: `huber_delta`
    0.1 to 3 (log scale), `focal_gamma` 0.5 to 3, and `focal_alpha_strength`
    -1 to 1, tuned together as in the paper. Both are shared by all tasks, so
    the search space does not grow with the task count. A fixed `focal_alpha`
    is not tuned.
    Tweedie is offered only for valid nonnegative targets and focal only when
    every task is binary (multiclass always uses cross-entropy). When tuning
    selects focal loss, class weighting is turned off. When loss tuning is on,
    `default_parameters()` includes `loss_function`, so the first trial uses
    the default loss.
- `loss_function` also accepts your own callable `loss(predictions, targets)`.
  A custom loss is used as given and is not tuned. It must return one loss per
  target element, like PyTorch losses with `reduction="none"`; Mother then
  masks missing labels, applies class weights, and averages over members and
  tasks. Regression and multitarget classification pass
  `(rows, members, tasks)` outputs with float targets (standardized for
  regression); single-target classification passes `(rows * members, classes)`
  logits with integer class targets. Custom losses get no class weighting by
  default. Use a module-level function or `functools.partial` so fitted models
  can be pickled, for example
  `TabMRegressorMother(loss_function=partial(functional.huber_loss, reduction="none", delta=0.5))`
  with `from torch.nn import functional`.
- The losses live in `mother.ml.models.nn_losses` (`EnsembleLoss` and
  `inverse_frequency_alpha`) so other PyTorch estimators can reuse them.
  Models without ensemble members pass a members axis of size 1.
- `TabMClassifierMother` accepts CatBoost's `auto_class_weights` (regressors
  do not offer it): `"Balanced"` weights each
  class by the largest class count divided by its count, `"SqrtBalanced"` uses
  the square root of that ratio, and `None` or `"None"` disables weighting.
  As with Mother's CatBoost classifier, omitting the option (the `"default"`
  value) uses `"Balanced"` for single-target cross-entropy and no weighting
  for focal loss or multitarget models. When
  tuning selects focal loss, class weighting is turned off, as for CatBoost.
  Explicit multitarget weights are computed per task. Weighting shifts
  predicted probabilities toward rarer classes.
- Each member is trained against the target separately. Regression predictions
  are averaged; single-target classification applies softmax to each member,
  while multitarget binary classification applies a sigmoid per task.
  Probabilities are averaged across members before decoding labels using
  `classes_`.
- Training uses skorch mini-batches and AdamW, retaining upstream zero-weight-decay
  parameter groups. Training always runs all `max_epochs` epochs: this version has
  no internal validation split or early stopping.
- `max_epochs` is also the runtime cap for tuning. With `tune_max_epochs=True`
  (default), MotherTuner searches the epoch count between `min(10, max_epochs)`
  and `max_epochs` on a logarithmic scale, so no trial trains longer than the
  cap you set; the default first trial uses `max_epochs`. Set
  `tune_max_epochs=False` to keep the epoch count fixed. With `max_epochs` of 10
  or less there is no range to search, and the value stays fixed.
- CPU is the default; use `device="cuda"` for an available CUDA device.
  `random_state` seeds training while restoring the caller's PyTorch CPU and
  selected CUDA generator state afterward. GPU execution is not guaranteed to
  be bitwise deterministic.
- Mother discovers the wrappers under `algorithm="tabm"`. They support sklearn
  cloning, serialization, pipelines, cross-validation, and MotherTuner.
  The tuning space follows the TabM ranges in Sergazinov et al.
  (arXiv:2609.16309, Table 11), widened so the pytabkit and TabM-repository
  settings stay inside it. Learning rate is on a log scale from 3e-5 to 5e-3:
  the paper stops at 1e-3 because those runs use early stopping, pytabkit
  samples up to 3e-3, and the TabM repository samples up to 5e-3. The default
  rate is 0.002. Depth runs from 1 to 5 blocks: Table 11 uses 2 to 4, the
  TabM paper and repository search 1 to 5, and pytabkit samples both 1 and 5.
  Width runs from 64 to 1024 in steps
  of 16 (the default width is 512, matching pytabkit and the TabM starting
  configuration), dropout from 0 to 0.5, and weight decay either off or on a
  log scale from 1e-4 to 0.1. The default is pytabkit's zero weight decay.
  Ensemble size `k` stays at the value set on the estimator (default 32).
  Piecewise-linear embeddings use 2 to 128 bins and an embedding size from 8
  to 32 in steps of 4. The epoch count is still searched up to `max_epochs`,
  because training always runs every epoch until early stopping is added.
  Loss tuning is off unless `tune_loss_function=True`. MotherTuner always
  enqueues the TabM repository's weight decay of 3e-4 after the default trial.
  With `arch_type="auto"`, `num_emb_type="auto"`, or `tune_loss_function=True`,
  it also enqueues one extra starting trial per option (the mini architecture,
  each embedding other than piecewise-linear, and log-cosh plus Huber, or
  focal for binary classification). Tweedie has no starting trial, because it
  is only offered for nonnegative targets.
  Each starting trial counts toward `n_trials_optuna` and `n_startup_trials`.
- `predict_uncertainty()` reports regression member spread and the classification
  entropy decomposition described below.

### Regression knowledge uncertainty from TabM members

For member predictions \(f_k(x)\) in the original target units, regression returns
their mean in both `pred` and `mean_predictions`, and their population standard
deviation in `knowledge_uncertainty`:

\[
\sigma_{\mathrm{knowledge}}(x) =
\sqrt{\frac{1}{K}\sum_{k=1}^{K}(f_k(x)-\bar f(x))^2}.
\]

This uses `ddof=0`, so a single member or identical predictions produce zero
spread. The target scaler is accounted for: uncertainty is in the same units as
the predictions, not standardized units. This is member disagreement, **not**
the standard error of the mean (there is no division by \(\sqrt K\)), a calibrated
prediction interval, or a measure of observed-label noise. Shared parameters
can reduce member diversity; low spread does not guarantee a correct prediction.

`data_uncertainty` and `total_uncertainty` remain unset because this adapter
does not estimate observation noise. The returned DataFrame preserves the input
index. `uncertainty_for_opt=True` returns `knowledge_uncertainty` as a
one-dimensional float array, and for several tasks the maximum across tasks.

### Classification uncertainty from TabM members

For each input, let \(p_k(c)\) be member \(k\)'s class probabilities,
\(\bar p = K^{-1}\sum_k p_k\), and \(H(p)=-\sum_c p(c)\log p(c)\).
TabM classification returns:

| Output | Definition | Interpretation |
|---|---|---|
| `total_uncertainty` | \(H(\bar p)\) | Entropy of the averaged prediction |
| `data_uncertainty` | \(K^{-1}\sum_k H(p_k)\) | Average uncertainty within members |
| `knowledge_uncertainty` | \(H(\bar p)-K^{-1}\sum_k H(p_k)\) | Disagreement between members |

These values are in **nats**, use all fitted members, and satisfy
`total_uncertainty = data_uncertainty + knowledge_uncertainty` up to numerical
precision. The knowledge term is the generalized Jensen-Shannon divergence.
Confident members that disagree produce high knowledge uncertainty; members
that all predict the same uncertain distribution produce data uncertainty but
no knowledge uncertainty. With one member, knowledge uncertainty is zero.

This entropy-based interpretation is analogous to CatBoost's virtual-ensemble
classification uncertainty. Independence is not required for the decomposition:
TabM members share parameters and CatBoost virtual ensembles share trees.
Dependence can reduce diversity, however, so disagreement is an epistemic proxy,
not a calibrated Bayesian posterior estimate. Expected member entropy is a
data-uncertainty proxy, not a guaranteed isolation of irreducible label noise.
Low disagreement does not prove that a prediction is correct.

For single-target classification, the returned DataFrame preserves the input
index and contains `pred`, `proba_i` in `classes_` order, unset
`mean_predictions`, and the three uncertainty columns. Both binary and multiclass
classification are supported. Multitarget binary classification uses the
per-task columns documented above. No target labels are
needed; this uses predicted probabilities, not observed-label likelihood or
negative log-likelihood. `uncertainty_for_opt=True` returns
`knowledge_uncertainty` as a one-dimensional float array for
acquisition and optimization. Several tasks use the maximum across tasks.

Non-shared training batches are not exposed by this adapter. Numerical
embeddings remain opt-in as described above.

## NODE memory usage

`NODERegressor` and `NODEClassifier` accept `tree_chunk_size`, defaulting to `256`
trees per slice. The same limit applies to feature selection, tree routing, and
first-batch initialization. Use a smaller positive integer to reduce working
memory, or a larger value for fewer slices. Setting
`None` evaluates all trees together and disables the associated gradient checkpointing.
Smaller chunks can add computation overhead; this setting does not change the model's
tree count or training batch size.

```python
from mother.ml.models.m_node import NODEClassifier, NODERegressor

regressor = NODERegressor(tree_chunk_size=64)
classifier = NODEClassifier(tree_chunk_size=None)
```

The setting is preserved by scikit-learn cloning and is not tuned automatically by
Optuna. Each tree still selects from all input features, and initialization uses
all samples in the initial batch with the same percentile draws. During training,
feature selection is recomputed inside each tree slice's checkpoint to avoid
retaining all selector activations. Model parameters, gradients, optimizer state,
and final outputs still consume memory independently of the chunk size.

## Ranking with `CatboostRankerMother`

`CatboostRankerMother` wraps CatBoost's learning-to-rank (`CatBoostRanker`) for tasks where the goal is to
*order* items within a group (e.g. rank candidates within one experiment batch) rather than predict an
isolated value per item. Every ranking row must carry a `group_id` identifying which group it belongs to;
ranks are only ever compared within a group, never across groups.

```python
import numpy as np
import pandas as pd
import sklearn

from mother.ml.models.m_catboost import CatboostRankerMother

sklearn.set_config(enable_metadata_routing=True)

rng = np.random.default_rng(0)
X_features = pd.DataFrame(rng.random((12, 3)), columns=["f0", "f1", "f2"])
y = pd.Series(rng.random(12))
groups = pd.Series([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

ranker = CatboostRankerMother(logging_level="Silent", num_trees=200).set_fit_request(group_id="group_id")
ranker.fit(X=X_features, y=y, group_id=groups)
```

By default CatBoost uses the `YetiRank` loss. Other ranking losses (`YetiRankPairwise`, `PairLogit`,
`PairLogitPairwise`, `QueryRMSE`, `QuerySoftMax`) can be set via `loss_function`, or left to Optuna to choose
automatically during hyperparameter tuning. Two convenience parameters are folded into the `loss_function`
string automatically:

- `top`: restricts `NDCG`/`MAP`-style losses to the top-`k` items per group (any mode except `Classic`).
- `max_pairs`: caps how many item pairs the `PairLogit` family samples per group, to keep training fast on
  large groups.

### Predicting and estimating uncertainty per group

Because ranks and rank uncertainty only make sense within a group, use the module-level helpers instead of
calling `predict`/`predict_uncertainty` directly on a mixed-group `X`:

```python
from mother.ml.models.m_catboost import (
    ranker_predict_for_groups,
    ranker_predict_uncertainty_for_groups,
)

ranks = ranker_predict_for_groups(ranker, X_features, group_id=groups, use_ranks=True)
uncertainty = ranker_predict_uncertainty_for_groups(ranker, X_features, group_id=groups, use_ranks=True)
```

`predict_uncertainty` estimates ranking confidence using CatBoost's virtual ensembles: several slightly
different versions of the trained model are compared, and how much they disagree on an item's score/rank
indicates how stable that item's ranking is. `mother.ml.utils.groupwise_topk_analysis` builds on this to flag
which top-`k` selections are unstable across groups.

See the [ranking tutorial notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/04_ranking_model.ipynb)
for a full worked example, including groupwise uncertainty and out-of-fold validation.

!!! tip

    If you are unsure about exact class names or capabilities, use:

    ```python
    from mother import ml
    print(ml.describe_model("RandomForestClassifierMother"))
    ```

## Prediction and Uncertainty Interface

Starting with the 1.0.1 release line, model wrappers expose a more consistent prediction interface:

- `predict(...)` returns aligned outputs across model backends.
- `predict_uncertainty(...)` provides uncertainty outputs for models that support it.

`predict_uncertainty(X)` returns a DataFrame with the same index as `X` and these columns:

| Model type | Columns |
|---|---|
| Regressors | `pred`, `mean_predictions`, `knowledge_uncertainty`, `data_uncertainty`, `total_uncertainty` |
| Classifiers | `pred`, `proba_0` … `proba_<C-1>`, `knowledge_uncertainty`, `data_uncertainty`, `total_uncertainty` |

Uncertainty columns a model does not estimate are left empty. `pred` is always the point prediction of `predict()`.
`mean_predictions` is reported only when it is a separate quantity from `pred`, namely the mean of the distribution the
uncertainty is computed from. `pred` is always the point prediction of `predict()`. For CatBoost with virtual ensembles,
`mean_predictions` is the mean of the ensemble members, which differs from the full model's `pred`. For NODE, `pred` is the
mode of the predictive distribution, and `mean_predictions` is the mean of the Monte Carlo samples (flow samples or dropout
passes). Where `pred` already is that mean, the column stays empty. `LassoRegressorMother(uncertainty=True)` is one such
case, because `pred` is the ARD posterior mean. Random Forest, TabPFN and TabICL report quantiles instead of a mean and a
standard deviation, and their `total_uncertainty` is the interquartile range. `CatboostGaussianProcessRegressorMother` also
leaves the column empty. This holds for one target and for several targets alike.
Classifier uncertainties are entropies in nats:
`data_uncertainty` is the mean entropy of the ensemble members, `total_uncertainty` the entropy of their mean
prediction, and `knowledge_uncertainty` the difference.

CatBoost sets the probability names. `proba_<i>` is class `i` in `classes_`. For a binary label, `proba_1` is the
probability that the label is 1 and `proba_0` is `1 - proba_1`.

| Classifier | Probability columns |
|---|---|
| CatBoost, Random Forest and NODE, binary or multiclass | `proba_0` … `proba_<C-1>` |
| CatBoost and NODE multi-label, including one label | `target_<idx>_proba_0`, `target_<idx>_proba_1` |
| Random Forest with several outputs | `target_<idx>_proba_<i>` for each output |
| Random Forest with one output | `proba_0` … `proba_<C-1>`, as a single-target CatBoost classifier |
| Lasso, TabPFN and TabICL classifiers | `proba_0` … `proba_<C-1>`. Each classifies one target, and the shared fallback writes `predict_proba` |
| `EnsembleDerivedUncertaintyClassifier` and `EnsembleAverageUncertaintyClassifier` | `proba_0` … `proba_<C-1>` |

A single CatBoost or NODE label stays on `target_0_`. CatBoost's `predict_proba` returns `[P(0), P(1)]` for that
label, and Mother stores `P(1)`. CatBoost's own `TotalUncertainty` would softmax across the labels
([catboost#2926](https://github.com/catboost/catboost/discussions/2926)). Multi-target regression repeats the
regressor block under `target_<idx>_`.

`CatboostRegressorMother` with `target_type="multi_target"` trains with `MultiRMSE`, which rejects
`virtual_ensembles_predict`. Knowledge uncertainty is the standard deviation of the virtual ensembles CatBoost builds
for a single target. Every member shares the first half of the trees and then adds one more slice of the second half,
and every member except the last is unshrunk. The last member is the full model. `mean_predictions` is the mean of the
members. Data and total uncertainty stay empty, as they do for single-target RMSE. CatBoost needs two trees per
ensemble, so a smaller model uses the largest count that call accepts, at most `n_ensembles`.

NODE classifiers, including multi-label, use the CatBoost columns. A multi-label label has its own
`knowledge_uncertainty`, `data_uncertainty` and `total_uncertainty`, the Bernoulli entropy of that label.
`uncertainty_for_opt=True` returns the highest per-label knowledge. NODE multi-target regressors with a non-flow head
use the per-target regressor columns.

A multi-target flow regressor reports `target_<idx>_pred` and `target_<idx>_mean_predictions`. The three uncertainty
columns stay unprefixed, because the flow is one density over all targets. `uncertainty_for_opt=True` returns that
joint knowledge, or the joint total uncertainty when the flow has no dropout.

With `uncertainty_for_opt=True`, all models return a one-dimensional float numpy array of shape `(n_samples,)` for
active learning and Bayesian optimization, so it can be passed directly to acquisition functions of active learning
packages. It holds `knowledge_uncertainty` where the model can separate it (epistemic/model uncertainty), otherwise
`total_uncertainty`; for several targets the maximum over the targets, except for a NODE flow regressor as above. The fallback of
`AbstractMotherPipeline` raises `NotImplementedError` when no uncertainty is available, e.g. for
`LassoRegressorMother(uncertainty=False)`, ensuring that optimization workflows fail visibly rather than silently
receiving an unusable full-table output.

`mother_cv` aligns the `proba_<i>` columns of all folds to the classes of the complete target, so a fold that was
trained without a class gets probability 0 for it. `mother_cv` does not accept `uncertainty_for_opt=True`, because that
output contains no predictions.

!!! note

    `mother_cv` now has improved return typing and estimator-return behavior to better support workflows that inspect trained estimators after CV.

!!! tip

    === "Getting a list of provided algorithms"
        ```python exec="on" source="tabbed-left"
        from mother import ml
        print(ml.get_available_algorithms())
        ```

    === "Getting a list of oob models"
        ```python exec="on" source="tabbed-left"
        from mother import ml
        print(ml.get_supported_models())
        ```


    === "Getting information on a model class"
        ```python exec="on" source="tabbed-left"
        from mother import ml
        print(ml.describe_model("RandomForestClassifierMother"))
        ```

## Breaking Changes in v3.8.0+

### NODE multi-label columns
Each label now has CatBoost's block, including a fit on one label: `target_<idx>_pred`, `target_<idx>_proba_0`,
`target_<idx>_proba_1`, and its own `knowledge_uncertainty`, `data_uncertainty` and `total_uncertainty`. `proba_1` is
the probability that the label is 1. The previous uncertainty columns were one sum over the labels.

**Migration:** Read `target_<idx>_proba_1` for the probability that the label is 1, and
`target_<idx>_knowledge_uncertainty` for that label. The old uncertainty column was the sum of those values.

### Classifier schema: `mean_predictions` column removed
Classifier `predict_uncertainty()` outputs no longer include `mean_predictions` (for several targets
`target_<idx>_mean_predictions`), because an ensemble mean has no meaning for discrete classes; the class probabilities
are in the `proba_<i>` columns. This applies to the CatBoost, Random Forest and NODE classifiers and to the generic
fallback. Regressors keep the column.

**Migration:** Read the class probabilities from `proba_<i>`. Code that drops the column with
`df.drop(columns=["mean_predictions"], errors="ignore")` works with both the old and the new output.

### `uncertainty_for_opt` return type: numpy array for all models
`predict_uncertainty(uncertainty_for_opt=True)` now returns a one-dimensional float numpy array for every model and
ensemble. Previously CatBoost, Random Forest, NODE, Lasso, the CV ensembles and the generic fallback returned a
one-column DataFrame, while TabICL and TabPFN returned a Series. The array has no index or column name; it follows the
row order of `X`. `uncertainty_for_opt=True` also takes precedence over `return_quantiles=True` for Random Forest,
TabICL and TabPFN, so the result is always a single array.

**Migration:** Use the result directly as an array. Wrap it as `pd.Series(result, index=X.index)` if an index is needed.

### Lasso (ARD) optimization score
`LassoRegressorMother(uncertainty=True)` now returns the epistemic `knowledge_uncertainty` instead of the total
predictive standard deviation for `uncertainty_for_opt=True`.

**Migration:** Use `predict_uncertainty(X)["total_uncertainty"]` if the previous score is needed.

### CatBoost multi-target regression
`uncertainty_for_opt=True` still returns the maximum per-target `knowledge_uncertainty`. Those values are the standard
deviation of the virtual ensembles above. The previous release used the spread of the boosting prefixes. The column
name is unchanged.

### Optimization output of models without their own uncertainty
`uncertainty_for_opt=True` used to be ignored by the generic fallback of `AbstractMotherPipeline`, which returned the
full prediction table. Now:

- Single-target classifiers without their own implementation (e.g. `LassoClassifierMother`) return the entropy of
  `predict_proba` (`total_uncertainty`).
- `RandomForestClassifierMother` has its own implementation and returns `knowledge_uncertainty` (for several targets
  its maximum over the targets).
- Models without any uncertainty estimate, e.g. `LassoRegressorMother(uncertainty=False)`, raise
  `NotImplementedError`.

**Migration:** Use a model with uncertainty support, or catch `NotImplementedError`.

### NODE flow heads: optimization score follows `knowledge_method`
For flow heads with dropout, `uncertainty_for_opt=True` used to always return the BALSA-EMD score. It now returns the
score selected by `knowledge_method`, the same as in the full output: BALD mutual information in nats by default. BALD
is more expensive (see the `num_mc_samples` and `num_flow_samples` docs of `NODERegressor.predict_uncertainty`).

**Migration:** Pass `knowledge_method="balsa_emd"` to keep the previous score.

### `mother_cv`: optimization output rejected, probabilities aligned across folds
`mother_cv` raises `ValueError` for `uncertainty_for_opt=True` (also as a pipeline step parameter such as
`ml_model__uncertainty_for_opt`), because that output contains no predictions. Its `proba_<i>` columns now refer to the
classes of the complete target in every fold; a class a fold was not trained on gets probability 0.

**Migration:** Call `predict_uncertainty(X, uncertainty_for_opt=True)` on the fitted estimators, e.g. from
`mother_cv(..., return_estimators=True)`.

## Using Lasso with Hyperparameter Tuning

### Providing your own Model

To provide your own model and make this step as easy as possible, we provide the `AbstractMotherPipelineClass`.

::: mother.ml.core.AbstractMotherPipeline

Your own model just has to inherit from that class and implement the required functions that provide the hyperparameters you want to tune. For example, see the implementation of the Lasso model. Since lasso basically has one parameter to be tuned, the implementation is fairly easy.

~~~python title="Lasso with Hyperparameter Tuning"
--8<-- "src/mother/ml/models/m_lasso.py"
~~~

## Registering your model using MotherModelRegistry

To register your own model and use it easily within the mother framework you can register your model with the available decorator.

::: mother.ml

 See the following example how to implement your custom RandomForest Classifier.

!!! example
    ```python
    from mother import ml
    from sklearn.ensemble import RandomForestClassifier

    @ml.register_model("custom_rf")
    class CustomRandomForestMother(RandomForestClassifier, ml.AbstractMotherPipeline):
        def get_hyperparameter_space(self, X, y, trial, prefix=""):
            return {
                f"{prefix}n_estimators": trial.suggest_int("n_estimators", 10, 100),
                f"{prefix}max_depth": trial.suggest_int("max_depth", 3, 10),
            }

        def default_parameters(self, prefix=""):
            return {f"{prefix}n_estimators": 50, f"{prefix}max_depth": 5}

    print(ml.get_model_class_by_algorithm("custom_rf"))
    ```
