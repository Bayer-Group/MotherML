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
- `kumo`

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
| `kumo` | `KumoRegressorMother`, `KumoClassifierMother` |

`node` wraps Neural Oblivious Decision Ensembles (NODE), a neural network architecture for tabular
data with differentiable oblivious decision trees, optionally paired with a probabilistic "flow"
head (NodeFlow) for uncertainty-aware regression. `tabicl` wraps
[TabICL](https://github.com/soda-inria/tabicl), an in-context tabular foundation model.
`kumo` wraps NVIDIA Kumo Tabular. `KumoEmbeddingTransformer` returns Kumo's per-row
embeddings (512 dimensions for the default `small` size) from a hook on the network's
`row_embedding`, with out-of-fold vectors for the training data like
`TabICLEmbeddingTransformer`; it also works on a regressor with `epicl_uncertainty=True` (with `shared_trunk=True`), because EpICL runs Kumo's own `row_embedding`. On `KumoRegressorMother`, `TabICLRegressorMother`
and `TabPFNRegressorMother` the default uncertainty is the interquartile range, and `return_quantiles=True` still
returns the quantile matrix. `epicl_uncertainty=True` is the other choice, the way CatBoost's
`data_uncertainty=True` selects `RMSEWithUncertainty`: the quantiles stay, and EpICL
fills the mean of the predictive distribution (`mean_predictions`) and the knowledge and
data columns. On TabICL and TabPFN, `pred` stays the model's own mean. EpICL is part of the
`kumo`, `tabicl` and `tabpfn` extras. With `epicl_uncertainty=True`, `acquisition_batch`
is the batch rule from EpICL's active-learning notebook: positions into a pool, chosen so the labels
shrink the variance of the function at `X_score`. The worked example is
[09_epicl_batch_active_learning.ipynb](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/09_epicl_batch_active_learning.ipynb).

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

## Tuning CatBoost models

`MotherTuner` tunes a CatBoost model through `get_hyperparameter_space`. The first trial is `default_parameters()`.
The configurations from `additional_default_parameters()` come next, and the sampler's own random trials after those.

### Why the search space is built this way

The default sampler is TPE. It draws random configurations until `n_startup_trials` trials have finished. Only then
does it model which values led to good scores and sample from those regions. Three design choices follow from this.

**Starting configurations.** TPE judges a categorical option, such as a loss function or a tree structure, by the
trials that used it. If those trials are random configurations, a single unlucky draw (for example Focal loss with an
extreme `alpha`) makes TPE avoid the whole option, even though a good configuration exists. Mother therefore enqueues
one sensible configuration for every option that is switched on. Each start is the default configuration with only
that option changed, so its score reflects the option and not the other settings.

**Opt-in options.** Every option adds categories and conditional parameters, and each of them needs trials before TPE
can judge it fairly. With a fixed trial budget, more options mean fewer trials per option. The `tune_*` flags are
therefore off by default and the estimator keeps its own setting for each of them. Switch a flag on when the option
is worth the part of the budget it uses.

!!! warning "Changed defaults"

    On `CatboostRegressorMother`, `CatboostClassifierMother` and `CatboostRankerMother`, `tune_tree_structure_type`
    and `tune_loss_function` used to default to `True` and now default to `False`. Models that relied on the old
    defaults no longer tune the tree structure or the loss function. Pass `True` to restore the previous search
    space.

**Data-dependent ranges.** A fixed range is wrong for either small or large tables. The learning rate that suits 100
rows is not the one that suits 100,000, and a tree deeper than `log2(rows)` cannot fill its leaves. The ranges follow
the number of rows and trees, as described below, so that trials are not spent on settings that are poor by
construction. The same bounds are applied to the starting configurations. CatBoost's own defaults (such as
`max_depth=6`) can lie outside the range on small data, and Optuna would warn about values outside the search space.

### Starts and the random phase

Each enqueued configuration is a finished trial. It counts towards `n_trials_optuna` and towards `n_startup_trials`,
so it replaces one random start-up trial. With `n_startup_trials=12` and two starts, only 10 trials are random.
To keep the random phase as long as before, raise both `n_startup_trials` and `n_trials_optuna` by
`len(model.additional_default_parameters())`. Without that, the random phase is shorter by that many trials, and on a
very small budget it can disappear.

### Which starts does the tuner use?

You do not have to pass anything. `MotherTuner.optimize` (and `mother_cv`, which hands its arguments to the tuner)
asks the estimator for both the first trial and the extra starts. For a pipeline, the starts of all steps are
collected with their `step__` prefixes. An estimator without `additional_default_parameters()` has no extra starts.

| You pass to `optimize` / `mother_cv` | First trial | Extra starts |
|---|---|---|
| nothing | `estimator.default_parameters()` | `estimator.additional_default_parameters()` |
| `additional_default_parameters=[...]` | `estimator.default_parameters()` | your list, instead of the estimator's |
| `additional_default_parameters=[]` | `estimator.default_parameters()` | none |
| `default_parameters={...}` | your dict | none |
| `default_parameters={}` | none | none |
| `hyperparameter_space_function=f` | `estimator.default_parameters()` | none |
| `hyperparameter_space_function=f` and `additional_default_parameters=[...]` | `estimator.default_parameters()` | your list |

The estimator's starts are always variations of its own default trial inside its own search space, for example
"the default with Depthwise trees". If you give your own `default_parameters` or your own search space, they may
not fit, so the tuner leaves them out. You can still pass a list of starts yourself, which is then used as it is,
without clamping. So the difference between passing and not passing `default_parameters` is only where the first
trial comes from, but passing it also turns off the estimator's extra starts.

Every start that is used is a finished trial. It counts towards `n_trials_optuna` and `n_startup_trials`, as
described above.

### What is tuned by default

With every `tune_*` flag left at `False`, the estimator keeps its own tree structure, boosting type and loss, and
does not tune the bootstrap level (`subsample`, `bagging_temperature`). Optuna always samples `bootstrap_type`,
`learning_rate`, `random_strength` and the tree depth (or the leaf count for Lossguide trees).
`learning_rate` is drawn on a log scale around the rate
CatBoost would choose for this number of rows and trees. That automatic rate is
`min(exp(A·ln(n) + B) · (iterations / 1000)^C, 0.5)`, the CPU fit CatBoost uses when `learning_rate` is left
unset and there is no validation set (Logloss for binary classification, MultiClass for multiclass, RMSE for
regression and ranking). The lower end of the search is that rate divided by 10, and never below `0.0001`.
On at most 200 rows it is held down to a floor that equals `0.0001` at 1,000 trees and rises when there are
fewer trees, so a small table can try a slower rate than CatBoost's point estimate. The upper end stays `0.5`,
the cap CatBoost puts on its automatic learning rate.
Mother's default `0.03` is always inside the interval. A data set of a few thousand rows at the default 1,000
trees keeps the lower end above `0.001`.

`max_depth` follows the number of rows: the upper end is the depth whose `2**depth` is closest to that number, and
the lower end is `1`. On 32 rows the depth range is `[1, 5]`.

`CatboostGaussianProcessRegressorMother` does not use the flags. Posterior sampling fixes the tree structure,
boosting type, loss and bootstrap. It tunes `learning_rate` on the same log-scale range as the other CatBoost
models. The constructor and the first tuning trial still use `learning_rate=0.1`. It also tunes `max_depth`,
`prior_iterations`, `sigma`, `delta` and `random_score_type`. Its depth uses the same row-count rule, capped at 10,
because each tree stores `2**max_depth` leaves for every posterior sample.

### Opt-in branches

The flags add branches to the search space. All of them default to `False`.

| Flag | Adds to the search space | Starting configurations |
|---|---|---|
| `tune_tree_structure_type` | `grow_policy` (SymmetricTree, Depthwise, Lossguide) | Depthwise; Lossguide with `max_leaves=31` |
| `tune_boosting_type` | `boosting_type` (Plain, Ordered), for symmetric trees. **Slow, see below.** | Ordered, with `grow_policy="SymmetricTree"` |
| `tune_bootstrap_level` | `subsample` (Bernoulli), `bagging_temperature` (Bayesian) | Bayesian, `bagging_temperature=1`; Bernoulli, `subsample=0.66` |
| `tune_loss_function` | the loss and its settings | binary classifier: Focal with `alpha=0.5`, `gamma=2`; regressor: MAE and LogCosh; ranker: PairLogit and YetiRank in NDCG mode |

The loss starts cover the losses whose offer does not depend on the target. Tweedie (only offered when all targets
are non-negative) and the ranker's QueryRMSE and QuerySoftMax (chosen by the target) therefore get no start.
`CatboostRankerMother` follows the same flags. With `tune_pairwise_type=True`, which needs `tune_tree_structure_type`
and `tune_boosting_type` to stay `False`, YetiRankPairwise and PairLogitPairwise get a start as well. With `top` set
the base loss is fixed to YetiRank, so only YetiRankPairwise is added.

The ranker's first trial is its own loss. Without `top` that is YetiRank in `Classic` mode, with `top` it is YetiRank
in `NDCG` mode with CatBoost's own settings `dcg_denominator=LogPosition` and `dcg_type=Base`. The starts above are
the other losses.

A fixed `grow_policy="Lossguide"` still samples `max_leaves`. The default trial records that policy and CatBoost's
default of 31 leaves, so the leaf count is clamped with the other starts. A fixed Focal or Tweedie loss with
`tune_loss_function=True` keeps the loss and tunes its settings. With `tune_loss_function=True` and no
`loss_function`, Optuna chooses the loss and its settings (binary classifier: Logloss or Focal; regressor: RMSE,
MAE, LogCosh or, for non-negative targets, Tweedie). Passing `"Focal"` or `"Tweedie"` keeps that loss and only
tunes its settings. Other losses, and losses that already contain settings such as
`"Focal:focal_alpha=0.5;focal_gamma=2"`, raise `ConfigurationError`. Pass those with `tune_loss_function=False`.

The ranker follows the same rules. Every ranker trial builds its loss from `base_loss`, `mode`, `dcg_denominator` and
`dcg_type`, and only `top` and `max_pairs` survive, so the only loss that can be tuned without discarding a setting
is the default, YetiRank. With `tune_loss_function=True`, do not pass `loss_function`, or pass `"YetiRank"` (also
`"YetiRank:mode=Classic"`, or `"YetiRank:mode=NDCG;top=k"` with `top`). Optuna then chooses the loss family
(YetiRank, PairLogit, QueryRMSE or QuerySoftMax, and the pairwise losses with `tune_pairwise_type=True`) and its
settings. Any other loss, such as `"PairLogit"`, `"QueryRMSE"`, `"YetiRankPairwise"` or a YetiRank with other
settings, raises `ConfigurationError`, because the first trial would silently replace it. Pass it with
`tune_loss_function=False` to train with it.

As for the regressor and the classifier, the loss that tuning started from is stored as `loss_function_before_tuning`
next to the sampled `loss_function`. A tuned ranker can therefore be cloned and tuned again. Setting a new
`loss_function` clears it.

### `tune_boosting_type` is the expensive flag

!!! warning "Ordered boosting makes every trial that uses it several times slower"

    The other flags change what is searched at about the same cost per trial. `tune_boosting_type` changes the
    cost. Switching it on can make a tuning run, and with nested cross-validation every outer fold, several times
    slower, for every CatBoost model that has the flag.

Ordered boosting is CatBoost's scheme against prediction shift. It computes the gradient of every object with models
that have not seen that object. CatBoost documents it as giving better quality, usually on small data sets, at the
price that it "may slow down the training". It has to maintain several supporting models while it trains.

- **Cost.** In a test with 300 trees of depth 6 and 50 features, an Ordered fit took about 3.5 to 4 times as long
  as a Plain fit, from 1,000 to 50,000 rows. The factor depends on your data and the number of threads, so time one
  Ordered fit before you enable the flag.
- **Effect on tuning.** The Ordered start always runs one such trial. In the random phase about half of the trials
  with symmetric trees draw Ordered, and TPE can keep choosing it if it scores well.
- **Symmetric trees only.** CatBoost rejects Ordered boosting for Depthwise and Lossguide trees. Mother therefore
  samples `boosting_type` only for SymmetricTree trials and trains the other trials with Plain. With
  `tune_tree_structure_type=True`, only the trials that draw SymmetricTree can be Ordered. If you fix
  `grow_policy` to Depthwise or Lossguide, the flag adds no start.
- **Not for the pairwise ranking losses.** YetiRankPairwise and PairLogitPairwise require Plain. This is why
  `CatboostRankerMother` switches `tune_pairwise_type` off when `tune_boosting_type` is on.
- **Default.** CatBoost itself uses Plain by default, and so does Mother, so Ordered boosting only runs when you ask
  for it. `CatboostGaussianProcessRegressorMother` has no `tune_*` flags and never tunes the boosting type.

Switch the flag on when the data set is small and the extra time is available. Otherwise compare Ordered boosting
once, outside the tuning run, and set `boosting_type="Ordered"` on the model if it helps.

### Bounds on the first trials

CatBoost's own defaults (`max_depth=6`, Lossguide `max_leaves=31`) can lie outside the range Optuna is allowed to
sample. `MotherTuner` clamps `max_depth` and `max_leaves` of the estimator-derived default trial and of
`additional_default_parameters()` into the range that model samples on the rows it is given. On 32 rows a default
depth of 6 becomes 5, and 31 Lossguide leaves become 17. In a pipeline, `step__max_depth` is clamped to that
step's range. This includes a CatBoost model wrapped by `MotherTransformedTargetRegressor`.

Configurations you pass yourself as `default_parameters` or `additional_default_parameters` are not clamped. They
may belong to a search space you defined. Passing either of them, or your own `hyperparameter_space_function`,
also turns off the estimator's extra starts.

`mother_cv` forwards these arguments to the tuner and does not resolve them before the loop. Each outer-fold
training set is tuned on its own, so the depth and leaf bounds follow that fold.

### NODE

NODE uses the same starting configurations. With `tune_head=True` (the default) the first trial uses the subset
head, and further starts cover the mlp and linear heads. A fixed `head_type="flow"` with `tune_head=False` adds
one start for every flow type other than the estimator's own `flow_type`, five in total.

Unlike the CatBoost starts, the head starts exist with the default settings, so they are always enqueued. Two starts
for `tune_head=True` and five for a fixed flow head each count as a finished trial. They shorten the random phase
as described above, so raise `n_startup_trials` and `n_trials_optuna` by that number to keep it as long as before.

See `examples/notebooks/05_advanced/09_catboost_search_space_settings.ipynb` for a walk-through.

## Using Lasso with Hyperparameter Tuning

### Providing your own Model

To provide your own model and make this step as easy as possible, we provide the `AbstractMotherPipelineClass`.

::: mother.ml.core.AbstractMotherPipeline

Your own model just has to inherit from that class and implement the required functions that provide the hyperparameters you want to tune. For example, see the implementation of the Lasso model. Since lasso basically has one parameter to be tuned, the implementation is fairly easy.

The method `additional_default_parameters` is optional. It returns further complete starting configurations for the
optional branches of your search space, one per branch, and `MotherTuner` runs them after `default_parameters`. A
model that does not define it, or inherits the default, gets no extra starts and is tuned as before. This also holds
for plain estimators that only implement `get_hyperparameter_space` and `default_parameters`. See
[Why the search space is built this way](#why-the-search-space-is-built-this-way) for when starts help.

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
