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
