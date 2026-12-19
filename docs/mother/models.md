# Models

Mother wraps a range of machine-learning models behind one interface. Every model works in a scikit-learn
`Pipeline`, with `mother_cv` and with `MotherTuner`, and every model that can estimate uncertainty returns the same
table from `predict_uncertainty`, see [Prediction and Uncertainty Interface](#prediction-and-uncertainty-interface).
Although Mother is built around CatBoost, it supports other models from the ML community (like all scikit-learn
estimators). [Own models](#providing-your-own-model) can be provided as well.

This page has one chapter for each algorithm, grouped by family. A chapter starts with what the algorithm does and
what makes it different from the others, describes its model classes, and ends with what `MotherTuner` tunes.

## Overview and index

### Models at a glance

| Family | Algorithm | Model classes | Tasks | Known for | Extra |
|---|---|---|---|---|---|
| Tree-based | [CatBoost](#catboost) (`catboost`) | `CatboostRegressorMother`, `CatboostClassifierMother`, `CatboostGaussianProcessRegressorMother`, `CatboostRankerMother` | Regression, classification, Gaussian-process-like regression, learning-to-rank | Strong default for tabular and fingerprint data; native categorical features and missing values; uncertainty from virtual ensembles | none |
| Tree-based | [Random forest](#random-forest) (`randomforest`) | `RandomForestRegressorMother`, `RandomForestClassifierMother` | Regression, classification | Robust baseline that needs little tuning; prediction intervals from a quantile regression forest | none |
| Linear | [Lasso](#lasso) (`lasso`) | `LassoRegressorMother`, `LassoClassifierMother` | Regression, classification | Sparse, interpretable coefficients and built-in feature selection; optional Bayesian (ARD) uncertainty | none |
| Foundation model | [TabPFN](#tabpfn) (`tabpfn`) | `TabPFNRegressorMother`, `TabPFNClassifierMother` | Regression, classification | Pretrained; strong on small tables (up to about 10,000 rows) with little or no tuning | `tabpfn` |
| Foundation model | [TabICL](#tabicl) (`tabicl`) | `TabICLRegressorMother`, `TabICLClassifierMother` | Regression, classification | Pretrained; scales to larger tables than TabPFN; SHAP explanations | `tabicl` |
| Foundation model | [Kumo](#kumo) (`kumo`) | `KumoRegressorMother`, `KumoClassifierMother` | Regression, classification | NVIDIA Kumo Tabular, pretrained; mean and quantile output; EpICL option | `kumo` |
| Neural network | [NODE](#node) (`node`) | `NODERegressor`, `NODEClassifier` | Regression, classification | CatBoost-style trees trained by gradient descent; full predictive distributions with flow heads | `node` |
| Neural network | [TabM](#tabm) (`tabm`) | `TabMRegressorMother`, `TabMClassifierMother` | Regression, classification | Batch-trained neural ensemble; multi-task learning with missing labels | `tabm` |

The foundation models and EpICL (`epicl_uncertainty=True`) share their uncertainty options. They are described in
[Tabular foundation models](#tabular-foundation-models).

### Which model should I use?

- **Start with CatBoost.** It is a strong default on fingerprints, descriptors and mixed tables, and the model that
  Mother's feature selection and search spaces are built around.
- **Few labelled molecules?** Try [TabPFN](#tabpfn), [TabICL](#tabicl) or [Kumo](#kumo). They are pretrained, so
  `fit` only stores your rows, and they need little or no tuning. With EpICL they also choose which rows to label
  next.
- **Larger tables.** TabICL scales to larger tables than TabPFN. CatBoost and the neural networks are trained on all
  rows of your table, so compare them with the foundation models as the table grows.
- **Prediction intervals without a distribution assumption.** A [random forest](#random-forest) predicts quantiles
  directly.
- **Many features, few samples, or coefficients you want to read.** Use [Lasso](#lasso).
- **Only the order inside a group matters.** Use the [CatBoost ranker](#ranking-with-catboostrankermother).
- **A full predictive distribution, or several tasks with missing labels in one network.** Look at
  [NODE](#node) with a flow head and at [TabM](#tabm).
- **Not sure?** All models take the same inputs, so compare them with `mother_cv` on the grouped splits you will
  also use for your final evaluation.

### Contents

- [Finding and using models](#finding-and-using-models)
- [Tree-based models](#tree-based-models)
    - [CatBoost](#catboost): [regressor](#catboostregressormother), [classifier](#catboostclassifiermother),
      [Gaussian process regressor](#catboostgaussianprocessregressormother),
      [ranker](#ranking-with-catboostrankermother), [tuning](#tuning-catboost-models)
    - [Random forest](#random-forest): [regressor](#randomforestregressormother),
      [classifier](#randomforestclassifiermother), [tuning](#tuning-random-forest-models)
- [Linear models](#linear-models)
    - [Lasso](#lasso): [tuning](#using-lasso-with-hyperparameter-tuning)
- [Tabular foundation models](#tabular-foundation-models)
    - [TabPFN](#tabpfn), [TabICL](#tabicl), [Kumo](#kumo)
    - [Uncertainty without EpICL](#uncertainty-without-epicl),
      [Uncertainty and batch selection with EpICL](#uncertainty-and-batch-selection-with-epicl),
      [Embeddings](#embeddings)
- [Neural network models](#neural-network-models)
    - [NODE](#node): [classes](#node-model-classes), [relation to CatBoost](#how-node-relates-to-catboost),
      [heads](#node-prediction-heads), [uncertainty](#node-uncertainty), [memory](#node-memory-usage),
      [tuning](#tuning-node)
    - [TabM](#tabm): [multitask learning](#multitask-learning-and-missing-labels),
      [preprocessing](#categorical-inputs-and-preprocessing), [embeddings](#optional-numerical-embeddings),
      [tuning](#tuning-tabm-with-mothertuner), [uncertainty](#regression-knowledge-uncertainty-from-tabm-members)
- [Prediction and Uncertainty Interface](#prediction-and-uncertainty-interface): [output columns](#output-columns),
  [probability names](#probability-column-names), [multi-target models](#multi-target-models),
  [`uncertainty_for_opt`](#one-uncertainty-value-for-active-learning-uncertainty_for_opt),
  [cross-validation](#uncertainty-in-cross-validation)
- [Providing your own Model](#providing-your-own-model): [what a model consists of](#what-a-mother-model-consists-of),
  [search space](#the-search-space-get_hyperparameter_space),
  [starting points](#starting-points-default_parameters-and-additional_default_parameters),
  [complete example](#a-complete-example), [cloning](#cloning-get_params-and-set_params),
  [checklist](#checklist)
- [Registering your model](#registering-your-model-using-mothermodelregistry)

## Finding and using models

### Currently supported models

Mother discovers available model wrappers from `src/mother/ml/models/m_*.py`.
At the moment, the built-in algorithm groups are:

- `catboost`
- `randomforest`
- `lasso`
- `tabpfn`
- `node`
- `tabicl`
- `kumo`
- `tabm`

`node` , `tabicl` , `tabpfn` , `kumo` and `tabm` are optional extras and require their dependencies to be
installed before they show up in the registry, e.g.:

```bash
pip install 'mother-ml[node]'
pip install 'mother-ml[tabicl]'
pip install 'mother-ml[kumo]'
```

You can always verify what is available in your environment:

```python
from mother import ml

print(ml.get_available_algorithms())
print(ml.get_supported_models())
```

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

!!! tip

    If you are unsure about exact class names or capabilities, use:

    ```py
    from mother import ml
    print(ml.describe_model("RandomForestClassifierMother"))
    ```

## Tree-based models

Tree-based models predict by combining many decision trees. They need little preprocessing, handle fingerprints and
descriptors side by side, and are a safe first choice for molecular data sets of moderate size. Mother offers two of
them. [CatBoost](#catboost) grows its trees one after the other, each correcting the errors of the previous ones
(gradient boosting). A [random forest](#random-forest) grows independent trees and averages them.

### CatBoost

CatBoost is gradient boosting on decision trees. By default it grows *symmetric* (oblivious) trees, in which every
node on one level uses the same split. Such trees are fast to evaluate and act as a regulariser. CatBoost handles
categorical features and missing values natively and gives good results with its defaults, which is why it is
Mother's standard model: the default setups in this documentation, and feature selection with
`feature_selection_type="catboost"`, are built around it.

What Mother adds:

- **Uncertainty without extra models.** Knowledge uncertainty comes from *virtual ensembles*, several truncated
  versions of the one trained model. `data_uncertainty=True` adds the data and total uncertainty for regression.
- **Several targets.** Multi-target regression, also with missing labels, and multi-label classification.
- **Losses for imbalanced and skewed data.** Focal loss for classification and Tweedie, MAE and LogCosh for
  regression can be tuned.
- **Search spaces that follow the size of the data**, see [Tuning CatBoost models](#tuning-catboost-models).
- **Two more models on the same engine**: a Gaussian-process-like regressor and a learning-to-rank model.

| Class | Task | Use it when | Uncertainty |
|---|---|---|---|
| `CatboostRegressorMother` | Regression, single or multi-target | A continuous endpoint | Virtual ensembles; with `data_uncertainty=True` also data and total |
| `CatboostClassifierMother` | Binary, multiclass and multi-label classification | A class label, also with imbalanced classes | Entropy of the virtual ensemble |
| `CatboostGaussianProcessRegressorMother` | Regression | You want Gaussian-process-like knowledge uncertainty on a larger table | Ensemble of posterior samples |
| `CatboostRankerMother` | Ranking inside groups | Only the order within a series or assay matters | Virtual ensembles on score and rank |

#### CatboostRegressorMother

`CatboostRegressorMother` predicts a continuous value. With `target_type="multi_target"` it trains one model for
several targets (`MultiRMSE`, and `MultiRMSEWithMissingValues` when labels are missing). `quantiles=[...]` switches
to multi-quantile regression. With `data_uncertainty=True` it trains with `RMSEWithUncertainty`, which lets the model
estimate the noise in the target.

```python
import numpy as np
import pandas as pd

from mother import ml

rng = np.random.default_rng(0)
X_catboost = pd.DataFrame(rng.random((100, 5)), columns=[f"f{i}" for i in range(5)])
y_catboost = pd.Series(2 * X_catboost["f0"] + rng.normal(scale=0.1, size=100), name="target")

regressor = ml.CatboostRegressorMother(
    target_type="single_target", data_uncertainty=True, iterations=50, logging_level="Silent", random_seed=0
)
regressor.fit(X_catboost, y_catboost)
regressor.predict_uncertainty(X_catboost.head(3))  # pred, mean_predictions, knowledge/data/total uncertainty
```

#### CatboostClassifierMother

`CatboostClassifierMother` covers binary, multiclass and multi-label problems. It uses balanced class weights by
default, and tuning can compare Logloss with Focal loss for imbalanced data. Its `model_type` is
`"classification_binary"` by default; pass `"classification_multiclass"` for more than two classes (`get_model` sets it
from `MotherSettings`). Knowledge and data uncertainty come from the entropy of the virtual ensemble, per label for
multi-label targets.

```python
labels = (y_catboost > y_catboost.median()).astype(int).rename("class")

classifier = ml.CatboostClassifierMother(
    target_type="single_target", iterations=50, logging_level="Silent", random_seed=0
)
classifier.fit(X_catboost, labels)
classifier.predict_uncertainty(X_catboost.head(3))  # pred, proba_0, proba_1, knowledge/data/total uncertainty
```

#### CatboostGaussianProcessRegressorMother

`CatboostGaussianProcessRegressorMother` uses CatBoost's `sample_gaussian_process` to perform Gaussian process
inference with an ensemble of boosted models ([Ustimenko et al.](https://arxiv.org/abs/2206.05608), "Gradient
Boosting Performs Gaussian Process Inference"). It returns the mean over the posterior samples and the knowledge
uncertainty, the spread between the samples. An exact Gaussian process becomes impractical for large data sets or
many, mixed features. This model scales to them.

```py
from mother import ml

gp_regressor = ml.CatboostGaussianProcessRegressorMother(samples=10)  # number of posterior samples
gp_regressor.fit(X_catboost, y_catboost)
gp_regressor.predict_uncertainty(X_catboost.head(3))  # pred and knowledge_uncertainty
gp_regressor.predict_posterior_samples(X_catboost.head(3))  # one prediction per posterior sample
```

After fitting, the posterior samples are merged into one CatBoost model, so the estimator pickles like any other.
Posterior sampling fixes the tree structure, boosting type, loss and bootstrap, so the `tune_*` flags do not apply,
see [What is tuned by default](#what-is-tuned-by-default). Fitting does not honour `thread_count`: the posterior
samples are trained one after another, each with all available cores.

#### Ranking with `CatboostRankerMother`

`CatboostRankerMother` wraps CatBoost's learning-to-rank (`CatBoostRanker`) for tasks where the goal is to
*order* items within a group (e.g. rank candidates within one experiment batch) rather than predict an
isolated value per item. Every ranking row must carry a `group_id` identifying which group it belongs to;
ranks are only ever compared within a group, never across groups.

A larger value always means *more relevant*: for the labels passed to `fit`, and for the scores and ranks that
`predict` and `predict_uncertainty` return (rank 1 is the highest score). If your target is lower-is-better, for
example an error, negate it (`y = -y`) before `fit`.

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

##### Predicting and estimating uncertainty per group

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

#### Tuning CatBoost models

`MotherTuner` tunes a CatBoost model through `get_hyperparameter_space`. The first trial is `default_parameters()`.
The configurations from `additional_default_parameters()` come next, and the sampler's own random trials after those.

##### Why the search space is built this way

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

##### Starts and the random phase

Each enqueued configuration is a finished trial. It counts towards `n_trials_optuna` and towards `n_startup_trials`,
so it replaces one random start-up trial. With `n_startup_trials=12` and two starts, only 10 trials are random.
To keep the random phase as long as before, raise both `n_startup_trials` and `n_trials_optuna` by
`len(model.additional_default_parameters())`. Without that, the random phase is shorter by that many trials, and on a
very small budget it can disappear.

##### Which starts does the tuner use?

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

##### What is tuned by default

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

##### Opt-in branches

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

##### `tune_boosting_type` is the expensive flag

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

##### Bounds on the first trials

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

See `examples/notebooks/05_advanced/09_catboost_search_space_settings.ipynb` for a walk-through.

### Random forest

A random forest grows many decision trees on bootstrap samples of the training data and averages their predictions.
The trees are independent of each other, unlike the boosted trees of CatBoost. That makes the forest robust,
low-variance and hard to overfit on small data sets, and it needs little tuning, so it is a good baseline to compare a
more complex model against.

| Class | Task | What is special |
|---|---|---|
| `RandomForestRegressorMother` | Regression, single or multi-target | A *quantile regression forest*: it predicts any quantile, so you get prediction intervals without assuming a distribution |
| `RandomForestClassifierMother` | Classification | Balanced class weights by default; knowledge and data uncertainty from the entropy of the trees |

Both start with 500 trees (`n_estimators=500`) and accept every parameter of the underlying scikit-learn or
`quantile-forest` class as a keyword argument.

#### RandomForestRegressorMother

`RandomForestRegressorMother` is built on the quantile regression forest of the
[quantile-forest](https://zillow.github.io/quantile-forest/) package. `predict` returns the mean. The forest also keeps the
training targets of each leaf, so it can predict quantiles. `predict_uncertainty` reports the interquartile range
of the 0.25 and 0.75 quantiles as `total_uncertainty`. The mean and the knowledge and data columns stay empty,
because the quantiles alone cannot separate the two kinds of uncertainty. `return_quantiles=True` also returns the
quantile table, and `quantiles=[...]` chooses the levels (0.25, 0.5 and 0.75 are always included). `min_samples_leaf`
is 5 by default.

```python
from mother.ml.models.m_randomForest import RandomForestRegressorMother

forest = RandomForestRegressorMother(n_estimators=100, random_state=0)
forest.fit(X_catboost, y_catboost)
forest.predict_uncertainty(X_catboost.head(3))  # pred and total_uncertainty (interquartile range)
table, quantiles = forest.predict_uncertainty(X_catboost.head(3), return_quantiles=True, quantiles=[0.05, 0.95])
```

#### RandomForestClassifierMother

`RandomForestClassifierMother` uses `class_weight="balanced_subsample"` by default. Each tree predicts the class mix of
the training samples in its leaf, and the forest averages them. With \(p_t\) the probabilities of tree \(t\) and
\(p\) their mean, the uncertainties are entropies in nats: `total_uncertainty` is \(H(p)\), `data_uncertainty` is
the mean tree entropy and `knowledge_uncertainty` is the difference, the disagreement between the trees. With
`min_samples_leaf=1` every leaf is pure, so the data uncertainty is 0 and the knowledge uncertainty equals the total.
Use larger leaves if you want the two to be separated.

```python
from mother.ml.models.m_randomForest import RandomForestClassifierMother

forest_classifier = RandomForestClassifierMother(n_estimators=100, min_samples_leaf=3, random_state=0)
forest_classifier.fit(X_catboost, labels)
forest_classifier.predict_uncertainty(X_catboost.head(3))  # pred, proba_0, proba_1, knowledge/data/total
```

#### Tuning Random Forest models

Both classes bring their own search space, so `MotherTuner.optimize` tunes them without anything else. The first trial
is `default_parameters()`. The number of trees is not tuned: more trees rarely hurt and only cost time.

| Model | Tuned parameters | First trial |
|---|---|---|
| `RandomForestRegressorMother` | `criterion` (`squared_error`, `absolute_error`, and `poisson` only when no target is negative), `max_features` (`sqrt` or `log2`), `min_samples_leaf` (integers 1 to 5) | `squared_error`, `sqrt`, 5 |
| `RandomForestClassifierMother` | `criterion` (`gini`, `entropy`, `log_loss`), `max_features` (`sqrt` or `log2`), `min_samples_leaf` (integers 1 to 5) | `gini`, `sqrt`, 1 |

## Linear models

Linear models predict from a weighted sum of the features. They are fast to fit and their coefficients can be read
directly. With an L1 penalty (the Lasso) most coefficients become exactly zero, so the model also selects features.
That makes them a good baseline when there are many more features than samples, for example in gene expression data.

### Lasso

The `lasso` algorithm provides sparse linear models. What makes it different from the tree and neural models: it is
the smallest complete Mother model, it selects features as part of the fit, and `LassoRegressorMother(uncertainty=True)`
gives a Bayesian uncertainty from an Automatic Relevance Determination (ARD) fit.

| Class | Task | What is special |
|---|---|---|
| `LassoRegressorMother` | Regression | Single target (`Lasso`) or several targets with a shared feature selection (`target_type="multi_target"`, `MultiTaskLasso`); `uncertainty=True` fits an `ARDRegression` instead |
| `LassoClassifierMother` | Classification | L1-penalised logistic regression with balanced class weights by default; `liblinear` for binary and `saga` for multiclass targets |

#### Using Lasso with Hyperparameter Tuning

`LassoRegressorMother` and `LassoClassifierMother` bring their own search space, so `MotherTuner.optimize` tunes them
without anything else. The first trial is `default_parameters()`. Optuna's own trials come after it, as described in
[Tuning CatBoost models](#tuning-catboost-models). Lasso is the smallest complete Mother model, which makes it a good
starting point before you [provide your own model](#providing-your-own-model).

| Model | Tuned parameters | Search range (log scale) | First trial |
|---|---|---|---|
| `LassoRegressorMother` | `alpha`, the strength of the L1 penalty | 1e-6 to 10 | `alpha=1e-3` |
| `LassoRegressorMother(uncertainty=True)` | `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2`, the Gamma priors of the ARD fit | 1e-9 to 1e-3 | all four 1e-6 |
| | `threshold_lambda`, the precision above which ARD prunes a feature | 1e2 to 1e6 | 1e4 |
| `LassoClassifierMother` | `C`, the inverse strength of the L1 penalty | 1e-6 to 10 | `C=1` |

~~~py
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import KFold

from mother.ml.models.m_lasso import LassoRegressorMother
from mother.optimization.core import MotherTuner

X_array, y_array = make_regression(n_samples=200, n_features=30, n_informative=5, noise=5.0, random_state=0)
X_lasso = pd.DataFrame(X_array, columns=[f"x{i}" for i in range(30)])
y_lasso = pd.Series(y_array)  # MotherTuner expects pandas objects

lasso_tuner = MotherTuner(scorer="r2", n_trials_optuna=15, n_startup_trials=5, n_threads_optuna=1)
tuned_lasso = lasso_tuner.optimize(
    LassoRegressorMother(), X_lasso, y_lasso, cross_validation=KFold(3, shuffle=True, random_state=0)
)
print(lasso_tuner.study.best_params)  # the chosen alpha
print(f"{(tuned_lasso.coef_ != 0).sum()} of {X_lasso.shape[1]} coefficients are not zero")
~~~

The result is a fitted copy of the estimator with the best parameters. A larger `alpha` sets more coefficients to
exactly zero, so tuning also decides how many features the model keeps. `LassoClassifierMother` is used the same way
with a classification scorer such as `"roc_auc"`. Smaller `C` means a stronger penalty there.

- **Target type.** Set `target_type` explicitly. `"single_target"` (default) fits a `Lasso`, and `"multi_target"`
  fits a `MultiTaskLasso` that keeps or drops a feature for all targets together. The classifier supports only
  `"single_target"`.
- **Uncertainty.** `LassoRegressorMother(uncertainty=True)` fits an `ARDRegression` instead of a `Lasso`, so there is
  no `alpha` to tune, and the ARD parameters in the table are searched instead. It requires a single target,
  `positive=False` and no `sample_weight`. The [Prediction and Uncertainty Interface](#prediction-and-uncertainty-interface)
  chapter describes what `predict_uncertainty` returns.
- **Classifier solver.** `solver="auto"` uses `liblinear` for binary and `saga` for multiclass targets, and
  `class_weight="balanced"` is the default. `saga` converges much better on standardised features, so scale the
  inputs for multiclass targets.
- **Missing targets** are not supported. Remove or impute those rows first.

See `examples/notebooks/03_classification/01_lasso_classification.ipynb` for a classification walk-through.

## Tabular foundation models

`tabpfn`, `tabicl` and `kumo` wrap pretrained **in-context** models. They do not train on your data: `fit` stores the
labelled rows and the pretrained network reads them when it predicts. That makes fitting fast and gives good results
with few labels, which is the typical situation in early drug-discovery projects. The weights are downloaded on first
use.

| Algorithm key | Classes | Extra | Weights |
|---|---|---|---|
| `tabpfn` | `TabPFNRegressorMother`, `TabPFNClassifierMother` | `tabpfn` | TabPFN V2 checkpoints. Strong on small tables (up to about 10,000 rows) |
| `tabicl` | `TabICLRegressorMother`, `TabICLClassifierMother` | `tabicl` | TabICL checkpoint. Scales to larger tables; SHAP explanations with `explain` and `plot_shap` |
| `kumo` | `KumoRegressorMother`, `KumoClassifierMother` | `kumo` | NVIDIA Kumo Tabular from Hugging Face, `size="small"` (default), `"medium"` or `"large"` |

All of them are used like any other Mother model, in a pipeline, with `mother_cv` or with `MotherTuner`.

```py
from mother.ml.models.m_kumo import KumoRegressorMother

model = KumoRegressorMother(size="small", num_estimators=1, random_state=0)
model.fit(X_train, y_train)
model.predict(X_test)  # mean of the predicted distribution
model.predict_uncertainty(X_test)  # total_uncertainty is the interquartile range
```

### TabPFN

TabPFN is a transformer that was pretrained on a very large number of synthetic tabular data sets. `fit` stores your
labelled rows, and the network predicts new rows in a single forward pass by reading the stored rows as context. No
gradient training happens on your data, so fitting is fast, and the model gives strong results on small tables with
little or no tuning. Mother uses the TabPFN V2 checkpoint by default.

| Class | Task | Uncertainty |
|---|---|---|
| `TabPFNRegressorMother` | Regression | Predicted quantiles: `total_uncertainty` is the interquartile range. With `epicl_uncertainty=True` also the mean, the knowledge and data split and `acquisition_batch` |
| `TabPFNClassifierMother` | Classification | Entropy of `predict_proba`: `total_uncertainty` |

- **Size limits.** TabPFN is meant for up to about 10,000 samples and 500 features. If your table is larger, Mother logs a
  warning and switches `ignore_pretraining_limits` on for you. The model still runs, but without the guarantees of the
  pretraining range, so compare it with CatBoost on such data.
- **Checkpoint.** The weights are downloaded on first use.
- **Embeddings.** `TabPFNEmbeddingTransformer` returns the per-row embeddings, see [Embeddings](#embeddings).

```py
from mother.ml.models.m_tabpfn import TabPFNRegressorMother

model = TabPFNRegressorMother()
model.fit(X_train, y_train)
model.predict_uncertainty(X_test)  # pred and total_uncertainty (interquartile range)
```

**Tuning.** `MotherTuner` tunes `softmax_temperature` (0.5 to 2.0) and, when `n_estimators` is above 1,
`average_before_softmax`. `n_estimators` stays as set: more ensemble members usually help until inference cost
stops you. The notebooks
[TabPFN integration](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/02_tabpfn_integration.ipynb)
and
[uncertainty prediction with TabPFN](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/03_uncertainty_prediction_tabpfn.ipynb)
show both.

### TabICL

[TabICL](https://github.com/soda-inria/tabicl) is a pretrained in-context-learning foundation model that, like
TabPFN, predicts by reading your labelled rows. It scales to larger tables than TabPFN, and it comes with SHAP
explanations. `n_estimators` (the ensemble of views) is 8 by default.

| Class | Task | Uncertainty |
|---|---|---|
| `TabICLRegressorMother` | Regression | Predicted quantiles: `total_uncertainty` is the interquartile range. With `epicl_uncertainty=True` also the mean, the knowledge and data split and `acquisition_batch` |
| `TabICLClassifierMother` | Classification | Entropy of `predict_proba`: `total_uncertainty` |

```py
from mother.ml.models.m_tabicl import TabICLRegressorMother

tabicl_model = TabICLRegressorMother().fit(X_train, y_train)
tabicl_model.predict_uncertainty(X_test)  # pred and total_uncertainty (interquartile range)
tabicl_model.explain(X_test.iloc[:5])  # SHAP values for five rows
tabicl_model.plot_shap(kind="beeswarm")
```

**Tuning.** The classifier tunes `softmax_temperature` (0.5 to 2.0) and `average_logits` (only with more than one
estimator). The regressor tunes `outlier_threshold` (2 to 8). `n_estimators` is not searched. The embeddings are in
[07_tabicl_embedding_transformer.ipynb](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/07_tabicl_embedding_transformer.ipynb).

### Kumo

Kumo wraps NVIDIA Kumo Tabular (`sdm.models.KumoTabular`) from the `structured-data-models` package, another pretrained
in-context tabular model. The weights come from Hugging Face. `size` is `"small"` (the Mother default), `"medium"` or
`"large"`, `num_estimators` is 8 by default, and `device=None` uses CUDA when it is available.

| Class | Task | Uncertainty |
|---|---|---|
| `KumoRegressorMother` | Regression | `predict` is the mean of the predicted distribution. `total_uncertainty` is the interquartile range of 999 predicted quantiles, and `return_quantiles=True` also returns that matrix. With `epicl_uncertainty=True` the mean, the knowledge and data split and `acquisition_batch` are filled as well |
| `KumoClassifierMother` | Classification | Entropy of `predict_proba`: `total_uncertainty` |

```py
from mother.ml.models.m_kumo import KumoRegressorMother

model = KumoRegressorMother(size="small", num_estimators=1, random_state=0)
model.fit(X_train, y_train)
model.predict(X_test)  # mean of the predicted distribution
model.predict_uncertainty(X_test)  # total_uncertainty is the interquartile range
```

**Tuning.** `MotherTuner` tunes `size`: `small`, `medium` or `large`, and only `small` or `large` when
`epicl_uncertainty=True`, because `medium` is not an EpICL checkpoint.

### Uncertainty without EpICL

On `KumoRegressorMother`, `TabICLRegressorMother` and `TabPFNRegressorMother` the default uncertainty comes from the
predicted quantiles. `total_uncertainty` is the interquartile range, and `return_quantiles=True` also returns the
quantile matrix. The mean and the knowledge and data columns stay empty, because the quantiles alone cannot separate
the two kinds of uncertainty.

### Uncertainty and batch selection with EpICL

`epicl_uncertainty=True` adds the [EpICL](https://arxiv.org/abs/2612.04473) head to a regressor. It is available on
Kumo, TabICL and TabPFN, and the extras of all three include it. The quantiles stay, and you also get:

| Output | Meaning |
|---|---|
| `mean_predictions` | Mean of the predictive distribution. On Kumo it equals `pred`. On TabICL and TabPFN, `pred` stays the model's own mean and `mean_predictions` is EpICL's, which is close but not identical |
| `knowledge_uncertainty` | What the model has not learned yet. It is large far from the labelled rows and shrinks when you label nearby rows |
| `data_uncertainty` | Noise in the target. More labels do not remove it |
| `total_uncertainty` | The two combined: `total² = knowledge² + data²` |
| `acquisition_batch(X_pool, batch_size, X_score=None)` | Chooses a batch of rows to label next |
| `predict_mean_quantiles` | Quantiles of the posterior of the mean `E[y \| x]` (default levels 0.05, 0.5, 0.95) |

`predict_uncertainty(X, uncertainty_for_opt=True)` returns the knowledge uncertainty, one number per row, for
active-learning and Bayesian-optimization loops that rank a pool row by row.

Ranking row by row has a weakness: if one region is poorly covered, all its rows score high, and the top rows are
neighbours, so most of the batch is redundant. EpICL also predicts how the errors at *different* rows go together, so
`acquisition_batch` chooses rows whose labels would together reduce the variance the most at the rows in `X_score`
(integrated variance reduction). It returns **positions** into `X_pool`, not index labels, so use `.iloc[positions]`
on a DataFrame. Leave `X_score` out to score the pool against itself. It raises when `epicl_uncertainty=False`, so an
existing loop never silently falls back to a per-row ranking.

```py
model = KumoRegressorMother(size="small", num_estimators=1, epicl_uncertainty=True, random_state=0)
model.fit(X_labelled, y_labelled)

frame = model.predict_uncertainty(X_pool)  # pred, mean_predictions, knowledge/data/total_uncertainty
positions = model.acquisition_batch(X_pool, batch_size=10, X_score=X_test)
next_to_label = X_pool.iloc[positions]
```

Things to keep in mind:

- EpICL is for regression. The classifiers have no `epicl_uncertainty` option.
- Kumo's `size="medium"` is not an EpICL checkpoint. Use `small` or `large`.
- Conditioning on the labelled rows is exact, which is comfortable up to about 10,000 rows. Above that, pass `rff=4096`.
- A joint covariance over `X_score` costs `n_estimators * n_draws * rows² * 8` bytes. Keep `X_score` to a few hundred
  rows. `acquisition_batch` refuses a block that would not fit.
- Uncertainty values are not comparable between models. Use them to rank rows within one model.

The notebook [11_kumo_epicl_uncertainty_and_batch_selection.ipynb](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/11_kumo_epicl_uncertainty_and_batch_selection.ipynb)
walks through all of this on a real two-feature dataset that can be drawn on a map, including a labelling loop that
compares random, per-row and batch selection.

### Embeddings

`KumoEmbeddingTransformer`, `TabICLEmbeddingTransformer` and `TabPFNEmbeddingTransformer` return the model's per-row
embeddings (512 dimensions for Kumo `small`), with out-of-fold vectors for the training rows so they can feed a
downstream model without leaking labels. `KumoEmbeddingTransformer` also works on a regressor with
`epicl_uncertainty=True` and `shared_trunk=True`. See
[07_tabicl_embedding_transformer.ipynb](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/07_tabicl_embedding_transformer.ipynb).

## Neural network models

Neural network models learn their parameters by gradient descent on mini-batches. They use PyTorch (the `node` and
`tabm` extras install it) and run much faster on a GPU: pass `device="cuda"`. In return they train several targets in
one model, can learn embeddings for categorical columns, and can report uncertainty from the network itself. Mother
offers two: [NODE](#node), which turns CatBoost-style trees into a neural network, and [TabM](#tabm), a batch-trained
ensemble of networks.

### NODE

NODE (Neural Oblivious Decision Ensembles, [Popov et al., 2019](https://arxiv.org/abs/1909.06312)) is a neural network
built from decision trees. The `node` algorithm wraps it with the Mother interface, optionally with a probabilistic
"flow" head (NodeFlow, Wielopolski, Furman and Zięba, 2024) for uncertainty-aware regression.

#### NODE model classes

| Class | Task | Uncertainty |
|---|---|---|
| `NODERegressor` | Single and multi-target regression, also with missing targets | MC dropout, or a full predictive distribution with the `flow` head |
| `NODEClassifier` | Binary, multiclass and multi-label classification | MC dropout: entropy over the dropout passes |

Both are skorch estimators, so they work in pipelines, with `mother_cv` and with `MotherTuner`. Categorical columns
are declared explicitly with `cat_features` (as for CatBoost) and are never detected automatically. Regression targets
are standardised internally (`scale_targets=True`) and predictions come back in the units you passed. Training runs for
all `max_epochs` unless you opt in to a validation split with `train_split`, which then also enables early stopping.

```py
from mother.ml.models.m_node import NODERegressor

regressor = NODERegressor(num_trees=512, depth=4, max_epochs=100, device="cpu")
regressor.fit(X_train, y_train)
regressor.predict_uncertainty(X_test)  # MC dropout; the defaults keep dropout above 0
```

#### How NODE relates to CatBoost

If you know CatBoost, think of NODE as CatBoost as a neural network. Both are ensembles of *oblivious* trees: a tree of
depth \(d\) uses one feature and one threshold per level, so it is a table of \(2^d\) leaf values reached by \(d\)
comparisons. The differences are in how the trees are built and trained:

| | CatBoost | NODE |
|---|---|---|
| Tree | Oblivious (symmetric) decision tree | Oblivious tree made *differentiable*: the feature of each level is a sparse soft selection (`choice_function`, `entmax15` or `sparsemax`) and the threshold a soft step (`bin_function`, `entmoid15` or `sparsemoid`) |
| Training | Trees are added one after another, each fitted to the errors of the previous ones (boosting) | All trees are trained together by backpropagation, like the layers of any neural network |
| Depth of the model | One ensemble | `num_layers` stacked ensembles, each layer seeing the outputs of the previous ones (`max_layers_retained` limits how many) |
| Outputs | Prediction from summing the trees | A *head* turns the tree outputs into the prediction, see below |
| Strengths | Strong with little tuning, fast on a CPU | Several targets in one model, learned embeddings for categorical features, flexible heads including a full predictive distribution, GPU training |

The price is that NODE needs more tuning and training time than CatBoost, and memory grows with the number of trees,
see [NODE memory usage](#node-memory-usage). Try CatBoost first and use NODE when you need one of the strengths above.

Defaults of `NODERegressor` that matter most: `num_trees=512` per layer, `depth=4`, `num_layers=1`, `max_epochs=100`,
`lr=0.005`, `batch_size=128`, `input_dropout=0.05` and `tree_dropout=0.02`. `NODEClassifier` has the same defaults,
except that `input_dropout` is `0.0`: set it above 0 before you ask a classifier for uncertainty.

#### NODE prediction heads

`head_type` chooses how the tree outputs become a prediction.

| Head | What it does | Tasks |
|---|---|---|
| `subset` (default) | The original NODE head: takes the first output dimensions of every tree response and averages over the trees | Regression, classification |
| `linear` | One linear layer over all tree outputs | Regression, classification |
| `mlp` | A small multi-layer perceptron over all tree outputs (`mlp_hidden_dims`, by default `[128, 64, 32]`) | Regression, classification |
| `flow` | A conditional normalising flow (NodeFlow, via `zuko`) that models the whole distribution of the target. `flow_type` is `GMM`, `NICE`, `NAF`, `UNAF`, `NSF` (default) or `BPF` | Regression only |

#### NODE uncertainty

- **MC dropout.** The classifier and the regressors without a flow head keep dropout switched on for several forward
  passes (`num_samples`, 100 by default). The spread across the passes measures how unsure the network is: low spread
  means confident. This needs dropout, so keep `input_dropout` above 0 (the classifier default is 0.0). A trial of a
  tuning run with every rate at 0 is a valid deterministic model, but then `predict_uncertainty` warns that its
  estimate is meaningless.
- **Flow head.** The regressor samples from the predicted distribution. `pred` is the mode of the distribution and
  `mean_predictions` the mean of the samples. With dropout, the passes are treated as an ensemble of flows, and the
  uncertainty splits into data and knowledge uncertainty: BALD mutual information by default, or sampled BALSA-EMD
  disagreement with `knowledge_method="balsa_emd"`. The cost of BALD grows with the square of `num_mc_samples`, so
  lower that first for large pools. `predict_quantiles` returns quantiles of the distribution.

The columns are described in the [Prediction and Uncertainty Interface](#prediction-and-uncertainty-interface),
including the exceptions for NODE. `input_dropout` and `tree_dropout` can be overridden for a single call of
`predict_uncertainty`, which is useful for a sensitivity analysis. The
[NODE notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/05_NODE.ipynb) covers
regression, classification, heads, uncertainty and tuning.

#### NODE memory usage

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

#### Tuning NODE

NODE brings its own search space, so `MotherTuner.optimize` tunes it without anything else. The first trial is
`default_parameters()`: the `subset` head with `lr=0.005`, `depth=4`, `num_layers=1` and 512 trees.

| Parameter | Search range |
|---|---|
| `num_layers` | integers 1 to 8 |
| `total_trees` | 256 to 2048 in steps of 256. The trees per layer are `total_trees // num_layers`, so the capacity stays comparable across depths |
| `depth` | integers 2 to 6 |
| `additional_tree_output_dim` | integers 0 to 3 |
| `lr` | 5e-4 to 1e-2, logarithmic |
| `batch_size` | The estimator's own value, or with `batch_size_tuning_upper_bound` (512 by default) that value and its doublings up to the bound, for example 128, 256 and 512 |
| `input_dropout`, `tree_dropout` | 0 to 0.15 and 0 to 0.35 |
| `max_layers_retained`, `input_dropout_only_input`, `tree_dropout_only_head` | Only with more than one layer |
| `choice_function`, `bin_function` | `entmax15` or `sparsemax`, and `entmoid15` or `sparsemoid` |
| Head | With `tune_head=True` (the default): `subset`, `mlp` or `linear`, and for `mlp` the number of layers (1 to 4), the width, `mlp_dropout` (0 to 0.5) and the activation. The `flow` head is never chosen by tuning. Set `head_type="flow"` and `tune_head=False` to tune the flow type and its parameters |

NODE uses the same starting configurations. With `tune_head=True` (the default) the first trial uses the subset
head, and further starts cover the mlp and linear heads. A fixed `head_type="flow"` with `tune_head=False` adds
one start for every flow type other than the estimator's own `flow_type`, five in total.

Unlike the CatBoost starts, the head starts exist with the default settings, so they are always enqueued. Two starts
for `tune_head=True` and five for a fixed flow head each count as a finished trial. They shorten the random phase
as described above, so raise `n_startup_trials` and `n_trials_optuna` by that number to keep it as long as before.

### TabM

TabM is a tabular deep-learning model from Yandex Research: a multi-layer perceptron that behaves like an ensemble of
\(k\) networks. The members share most of their weights, so training \(k\) of them costs far less than training \(k\)
separate networks, while averaging their predictions usually improves accuracy. The spread between the members is the
uncertainty. Mother wraps it through skorch as `TabMRegressorMother` and `TabMClassifierMother` (algorithm `tabm`).
What makes TabM useful in Mother: it trains several tasks in one network and masks missing labels, it takes categorical
columns, and it offers optional numerical embeddings.

| Class | Task | Uncertainty |
|---|---|---|
| `TabMRegressorMother` | Single and multi-target regression, also with missing labels | Spread of the member predictions |
| `TabMClassifierMother` | Single-target binary and multiclass, and multi-target binary classification, also with missing labels | Entropy split over the members |

For a runnable tour of the supported functionality, see the
[TabM integration notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/10_tabm_skorch_integration.ipynb).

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

#### Multitask learning and missing labels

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

#### Categorical inputs and preprocessing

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

#### Optional numerical embeddings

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
(integers 8–32 in steps of 4) for all types; `num_emb_n_bins` (integers
2–128) for PWL; and `num_emb_n_frequencies` (integers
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

#### Recommended configuration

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

#### Training, tuning, and predictions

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
- The losses live in `mother.ml.models.tabm_losses` (`EnsembleLoss` and
  `inverse_frequency_alpha`). The module is named after TabM, its only user for
  now, but it does not depend on TabM, so other PyTorch estimators can reuse it.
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
  cloning, serialization, pipelines, cross-validation, and MotherTuner. The
  search space, the starting trials, and the cost of tuning are described in
  [Tuning TabM with MotherTuner](#tuning-tabm-with-mothertuner).
- `predict_uncertainty()` reports regression member spread and the classification
  entropy decomposition described below.

#### Tuning TabM with MotherTuner

`TabMRegressorMother` and `TabMClassifierMother` bring their own search space and their own starting trials, so
`MotherTuner.optimize` needs nothing else to tune them. Inside a rooted pipeline the parameter names carry the step
name as a prefix, for example `ml_model__lr`. The first trial is `default_parameters()`, the trials from
`additional_default_parameters()` follow, and the sampler's own trials come after those, as described in
[Tuning CatBoost models](#tuning-catboost-models).

```python
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.model_selection import KFold

from mother.ml.models.m_tabm import TabMRegressorMother
from mother.optimization.core import MotherTuner

X_array, y_array = make_regression(n_samples=150, n_features=6, noise=5.0, random_state=0)
X_tune = pd.DataFrame(X_array, columns=[f"x{i}" for i in range(6)])
y_tune = pd.Series(y_array)  # MotherTuner expects pandas objects

tabm = TabMRegressorMother(
    max_epochs=10,  # also the runtime cap for every trial; use 60 or more on real data
    k=4,  # small so that this example runs in seconds; keep k at 16 or more for real models
    # device="cuda",  # recommended for real data when a GPU is available
    arch_type="auto",  # optional branches, see the table below
    num_emb_type="auto",
    tune_loss_function=True,
)
starts = len(tabm.additional_default_parameters())  # 8 for this regressor
tabm_tuner = MotherTuner(
    scorer="r2",
    n_trials_optuna=starts + 3,  # real studies need far more, for example 30 + starts
    n_startup_trials=starts + 1,  # every start is a finished trial and counts toward both numbers
    n_threads_optuna=1,  # TabM fits do not run in parallel, see "Cost" below
)
tuned_tabm = tabm_tuner.optimize(tabm, X_tune, y_tune, cross_validation=KFold(3, shuffle=True, random_state=0))
print(tabm_tuner.study.best_params)  # the chosen configuration
print(tabm_tuner.study.trials_dataframe()[["number", "value", "state"]])
```

The result is a fitted copy of the estimator with the best parameters. `"auto"` values exist only for tuning: the
returned model has a concrete `arch_type` and `num_emb_type`, and `.fit()` on an estimator that still holds `"auto"`
raises an error.

##### Always tuned

These parameters are searched in every study, whatever you passed to the constructor. During tuning the constructor
values of `lr`, `n_blocks`, `d_block`, `dropout` and `weight_decay` are replaced by the sampled ones, and the first
trial uses the defaults in the last column instead of your values.

| Parameter | Search range | First trial |
|---|---|---|
| `lr` | 3e-5 to 5e-3, logarithmic | 0.002 |
| `n_blocks` | integers 1 to 5 | 3 |
| `d_block` | integers 64 to 1024 in steps of 16 | 512 |
| `dropout` | 0 to 0.5 | 0.1 |
| `weight_decay` | off (0), or 1e-4 to 0.1 logarithmic. Whether it is off is itself sampled, about half of the random trials each | off |
| `max_epochs` | integers `min(10, max_epochs)` to `max_epochs`, logarithmic (only with `tune_max_epochs=True`, the default, and `max_epochs` above 10) | `max_epochs` |

Because training always runs every epoch, `max_epochs` is the longest any trial can take. The ranges follow Sergazinov
et al. (arXiv:2609.16309, Table 11), widened so that the settings of pytabkit and of the TabM repository stay
inside them. The paper stops the learning rate at 1e-3 because its runs use early stopping, pytabkit samples up to
3e-3, and the TabM repository up to 5e-3. Depth 1 to 5 is the union of Table 11 (2 to 4), the TabM paper and
repository (1 to 5), and pytabkit (1 and 5). The width step of 16 is the one Table 11 uses for its MLP.

##### Optional branches

Each flag adds categories and conditional parameters, and every category needs trials before the sampler can judge
it. The flags are therefore off by default, and an explicit value on the estimator is kept as it is.

| Setting | Adds to the search space | Starting trials |
|---|---|---|
| `arch_type="auto"` | `arch_type`: `"tabm"` or `"tabm-mini"` | `"tabm-mini"` |
| `num_emb_type="auto"` | `num_emb_type`: `"none"`, `"linear"`, `"linear_relu"`, `"periodic"` or `"pwl"`, and the settings of the chosen type: `d_embedding` (integers 8 to 32 in steps of 4); `num_emb_n_bins` (integers 2 to 128, PWL); `num_emb_n_frequencies` (integers 8 to 128, logarithmic), `num_emb_frequency_init_scale` (0.001 to 0.1, logarithmic) and `num_emb_activation` (periodic) | `"none"`, `"linear"`, `"linear_relu"`, `"periodic"` |
| `tune_loss_function=True` | `loss_function` and the settings of the chosen loss, see the loss rules above. Regression: `"mse"`, `"logcosh"`, `"huber"`, and `"tweedie"` for nonnegative targets. Binary classification: `"cross_entropy"` or `"focal"`. Multiclass: nothing, it stays cross-entropy | regression: `"logcosh"`, `"huber"`; binary classification: `"focal"` |

A fixed embedding type such as `num_emb_type="pwl"` is not switched on or off by tuning, but its own settings are
tuned. With `num_emb_type="none"` nothing about embeddings is searched. A fixed `arch_type` stays as set. With
`tune_loss_function=True`, a fixed loss keeps the loss and tunes only the settings it needs. With the default
`tune_loss_function=False` neither the loss nor its settings are tuned. A custom loss function is used as given. The ensemble
size `k`, `batch_size`, `device`, `scale_features`, `quantile_transform`, `cat_features` and `target_type` are never
tuned.

The `n_blocks` search overrides `n_blocks=None`, so the automatic depth rule (2 blocks with PWL embeddings, otherwise
3) does not apply during tuning. The first trial always uses 3 blocks, also when it uses PWL embeddings.

##### Starting trials

TPE judges a category by the trials that used it. If those are random configurations, one unlucky draw can make it
avoid an option that works well. Mother therefore enqueues sensible configurations after the default trial. Each is
the default trial with one option changed, so its score reflects that option:

- The TabM repository's weight decay of 3e-4, always. The default trial itself uses pytabkit's setting of no weight
  decay.
- One trial per option switched on in the table above. With `num_emb_type="auto"` the default trial uses PWL with width
  16 and 48 bins, which is why PWL has no extra start.
- The loss starts only cover losses that do not depend on the target. Tweedie, which is offered only for
  nonnegative targets, has none, and focal has one only when `model_type` is `"classification_binary"`. Mother's
  settings and `get_model` always set it.

Every start is a finished trial. It counts toward `n_trials_optuna` and toward `n_startup_trials`, so it replaces one
random start-up trial. Raise both numbers by `len(estimator.additional_default_parameters())` to keep the random
phase as long as it would be without the starts. This is how many trials are fixed before the sampler is free:

| Estimator | Default trial plus starts |
|---|---|
| no flags | 2 |
| regressor, `tune_loss_function=True` only | 4 |
| binary classifier, `tune_loss_function=True` only | 3 |
| regressor with all three flags | 9 |
| binary classifier with all three flags | 8 |
| multiclass classifier with all three flags | 7 |

The default of `MotherTuner` is `n_startup_trials=12`. With all three flags on a regressor, the 9 fixed trials
already use most of them, so only 3 random trials are left before the sampler starts to model the scores. A short
study with all flags on is therefore mostly a comparison of the options, not a search over the other parameters.

##### Cost

- **Cost per trial.** A trial trains the model once per CV fold, and then the best configuration is trained once
  more. The cost of a fit grows with `k`, the number of blocks, the square of the width, the number of epochs and the
  number of rows. The ranges above let it differ by well over an order of magnitude between trials. The first trial,
  with width 512 and 3 blocks, is a typical one.
- **CPU and GPU.** Use `device="cuda"` for anything beyond small tables. In our checks on small tables with `k=8` and
  30 epochs, a tuning run took about 10 to 20 seconds on an NVIDIA A10G and one to three minutes on three CPU
  cores, and the tuned scores agreed between the two. With the default `k=32` the CPU is slower still, so tune on a
  GPU, or lower `max_epochs` and `k`, when none is available. A lower `k` makes tuning cheaper, but keep `k` at 16
  or more for the final model.
- **No parallel trials.** Every fit holds a process-wide lock while it trains, because seeded fits reset and restore
  PyTorch's global random state. Fits in several threads therefore run one after another: `n_threads_optuna` above 1
  and parallel cross-validation folds do not speed TabM up. Leave `n_threads_optuna=1`.
- **Failures are not hidden.** `MotherTuner` raises an error from a failed trial instead of scoring it as bad, so a
  configuration that does not train is visible at once.
- **Reproducibility.** The same `random_state` and tuner `seed` give the same trials on a CPU. GPU runs are not
  guaranteed to be bitwise identical.

##### Judging a tuned model

The study picks the configuration with the best mean CV score, which on a small table is partly noise. With few rows,
few folds, and a flag set that offers many options, the winner can score worse on new data than the default, even
though its CV score was higher. Use five or more folds, or a repeated split, on small tables, and compare
the tuned model with the untuned one on data that the study did not see. The first trial is the default
configuration and the best trial is chosen by CV score, so the chosen configuration never has a lower CV score than
that default trial.

##### With MotherSettings

Put the options in `settings.model.parameters` and the budget in `settings.tuning`:

```python
from mother.settings import MotherSettings

tabm_settings = MotherSettings.create()
tabm_settings.model.algorithm = "tabm"
tabm_settings.model.model_type = "regression"
tabm_settings.model.parameters = {"arch_type": "auto", "num_emb_type": "auto", "tune_loss_function": True}
tabm_settings.tuning.n_trials_optuna = 40
tabm_settings.tuning.n_startup_trials = 18
tabm_settings.tuning.n_threads_optuna = 1
```

`mother_cv` passes these to the tuner for every outer fold, so each fold is tuned on its own training data. The
cost above applies per fold. A scorer that ignores missing labels is needed for multi-target models with missing
labels; pass a function that calls `estimator.score(X, y)`.

#### Regression knowledge uncertainty from TabM members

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

#### Classification uncertainty from TabM members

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

## Prediction and Uncertainty Interface

Every model answers the same two calls, so models can be swapped in a pipeline, in `mother_cv`
and in `MotherTuner` without changing the code around them. Starting with the 1.0.1 release line, model wrappers
expose a consistent prediction interface:

- `predict(...)` returns aligned outputs across model backends.
- `predict_uncertainty(...)` provides uncertainty outputs for models that support it.

This chapter describes what `predict_uncertainty` returns. How each model obtains its uncertainty is described in the
chapter of that model:

| Model | Where the uncertainty comes from | Details |
|---|---|---|
| CatBoost | Virtual ensembles; with `data_uncertainty=True` also the data and total uncertainty | [CatBoost](#catboost) |
| Random forest | The spread over the trees (quantiles for regression, an entropy decomposition for classification) | [Random forest](#random-forest) |
| Lasso | The ARD posterior, with `uncertainty=True` | [Lasso](#lasso) |
| TabPFN, TabICL, Kumo | Quantiles of the predictive distribution; with `epicl_uncertainty=True` also mean, knowledge and data uncertainty | [Uncertainty without EpICL](#uncertainty-without-epicl), [Uncertainty and batch selection with EpICL](#uncertainty-and-batch-selection-with-epicl) |
| NODE | Monte Carlo samples: dropout passes or samples from a flow head | [NODE uncertainty](#node-uncertainty) |
| TabM | The members of the ensemble | [TabM](#regression-knowledge-uncertainty-from-tabm-members) |

### Output columns

`predict_uncertainty(X)` returns a DataFrame with the same index as `X` and these columns:

| Model type | Columns |
|---|---|
| Regressors | `pred`, `mean_predictions`, `knowledge_uncertainty`, `data_uncertainty`, `total_uncertainty` |
| Classifiers | `pred`, `proba_0` … `proba_<C-1>`, `knowledge_uncertainty`, `data_uncertainty`, `total_uncertainty` |

Uncertainty columns a model does not estimate are left empty. `pred` is always the point prediction of `predict()`.

`mean_predictions` is reported only when it is a separate quantity from `pred`, namely the mean of the distribution
the uncertainty is computed from. Where `pred` already is that mean, the column stays empty. This holds for one target
and for several targets alike.

- **CatBoost** with virtual ensembles: `mean_predictions` is the mean of the ensemble members, which differs from the
  full model's `pred`.
- **NODE:** `pred` is the mode of the predictive distribution, and `mean_predictions` is the mean of the Monte Carlo
  samples (flow samples or dropout passes).
- **`LassoRegressorMother(uncertainty=True)`:** `pred` is the ARD posterior mean, so the column stays empty.
- **Random Forest, TabPFN, TabICL and Kumo** report quantiles instead of a mean and a standard deviation, and their
  `total_uncertainty` is the interquartile range. With `epicl_uncertainty=True` on TabPFN, TabICL and Kumo
  regressors, the mean and the knowledge and data columns are filled as well.
- **`CatboostGaussianProcessRegressorMother`** also leaves the column empty.

Classifier uncertainties are entropies in nats: `data_uncertainty` is the mean entropy of the ensemble members,
`total_uncertainty` the entropy of their mean prediction, and `knowledge_uncertainty` the difference.

### Probability column names

CatBoost sets the probability names. `proba_<i>` is class `i` in `classes_`. For a binary label, `proba_1` is the
probability that the label is 1 and `proba_0` is `1 - proba_1`.

| Classifier | Probability columns |
|---|---|
| CatBoost, Random Forest and NODE, binary or multiclass | `proba_0` … `proba_<C-1>` |
| CatBoost and NODE multi-label, including one label | `target_<idx>_proba_0`, `target_<idx>_proba_1` |
| Random Forest with several outputs | `target_<idx>_proba_<i>` for each output |
| Random Forest with one output | `proba_0` … `proba_<C-1>`, as a single-target CatBoost classifier |
| Lasso, TabPFN, TabICL and Kumo classifiers | `proba_0` … `proba_<C-1>`. Each classifies one target, and the shared fallback writes `predict_proba` |
| `EnsembleDerivedUncertaintyClassifier` and `EnsembleAverageUncertaintyClassifier` | `proba_0` … `proba_<C-1>` |

A single CatBoost or NODE label stays on `target_0_`. CatBoost's `predict_proba` returns `[P(0), P(1)]` for that
label, and Mother stores `P(1)`. CatBoost's own `TotalUncertainty` would softmax across the labels
([catboost#2926](https://github.com/catboost/catboost/discussions/2926)). Multi-target regression repeats the
regressor block under `target_<idx>_`.

### Multi-target models

**CatBoost.** `CatboostRegressorMother` with `target_type="multi_target"` trains with `MultiRMSE`, which rejects
`virtual_ensembles_predict`. Knowledge uncertainty is the standard deviation of the virtual ensembles CatBoost builds
for a single target. Every member shares the first half of the trees and then adds one more slice of the second half,
and every member except the last is unshrunk. The last member is the full model. `mean_predictions` is the mean of the
members. Data and total uncertainty stay empty, as they do for single-target RMSE. CatBoost needs two trees per
ensemble, so a smaller model uses the largest count that call accepts, at most `n_ensembles`.

**NODE classifiers**, including multi-label, use the CatBoost columns. A multi-label label has its own
`knowledge_uncertainty`, `data_uncertainty` and `total_uncertainty`, the Bernoulli entropy of that label.
`uncertainty_for_opt=True` returns the highest per-label knowledge. NODE multi-target regressors with a non-flow head
use the per-target regressor columns.

**NODE flow regressors.** A multi-target flow regressor reports `target_<idx>_pred` and
`target_<idx>_mean_predictions`. The three uncertainty columns stay unprefixed, because the flow is one density over
all targets. `uncertainty_for_opt=True` returns that joint knowledge, or the joint total uncertainty when the flow has
no dropout.

### One uncertainty value for active learning: `uncertainty_for_opt`

With `uncertainty_for_opt=True`, all models return a one-dimensional float numpy array of shape `(n_samples,)` for
active learning and Bayesian optimization, so it can be passed directly to acquisition functions of active learning
packages. It holds `knowledge_uncertainty` where the model can separate it (epistemic/model uncertainty), otherwise
`total_uncertainty`; for several targets the maximum over the targets, except for a NODE flow regressor as above.

The fallback of `AbstractMotherPipeline` raises `NotImplementedError` when no uncertainty is available, e.g. for
`LassoRegressorMother(uncertainty=False)`, ensuring that optimization workflows fail visibly rather than silently
receiving an unusable full-table output.

### Uncertainty in cross-validation

`mother_cv` aligns the `proba_<i>` columns of all folds to the classes of the complete target, so a fold that was
trained without a class gets probability 0 for it. `mother_cv` does not accept `uncertainty_for_opt=True`, because that
output contains no predictions.

!!! note

    `mother_cv` now has improved return typing and estimator-return behavior to better support workflows that inspect trained estimators after CV.

## Providing your own Model

Every Mother model is a scikit-learn estimator that also answers three more questions: *which hyperparameters are worth
tuning*, *in which ranges*, and *where should the search start*. The `AbstractMotherPipeline` class is the interface
for these answers. A model that provides them works in a `Pipeline`, with `mother_cv` and with `MotherTuner`, exactly
like the built-in models.

::: mother.ml.core.AbstractMotherPipeline

### What a Mother model consists of

| Method | Required | What it does |
|---|---|---|
| `fit`, `predict` (and `predict_proba` for classifiers) | Yes | The usual scikit-learn interface. A scikit-learn base class already provides them. |
| `get_params`, `set_params` | Yes | Read and write the hyperparameters. `MotherTuner` clones the model for every trial and sets the sampled values with `set_params`. A scikit-learn base class provides them in the standard case, see [Cloning: get_params and set_params](#cloning-get_params-and-set_params). |
| `get_hyperparameter_space` | Yes | Asks Optuna for one value per tunable hyperparameter and returns them as a dictionary. |
| `default_parameters` | No | The configuration the tuner tries first. Returns `{}` if you do not define it. |
| `additional_default_parameters` | No | More complete starting configurations, one per optional branch of the search space. Returns `[]` if you do not define it. |
| `predict_uncertainty` | No | Uncertainty estimates. A fallback based on `predict` (and the entropy of `predict_proba` for classifiers) is inherited, see [Prediction and Uncertainty Interface](#prediction-and-uncertainty-interface). |

When you inherit from a scikit-learn estimator, `get_hyperparameter_space` is the only method you have to write.
`get_params` and `set_params` are abstract in `AbstractMotherPipeline` as well, but a scikit-learn base class listed
*before* it in the class definition already implements them.

### The search space: `get_hyperparameter_space`

The method receives the training data `X` and `y`, an Optuna `trial` and a `prefix`. It calls `trial.suggest_*` once
for every hyperparameter and returns a dictionary that maps the **parameter name** to the **sampled value**. The
tuner passes that dictionary to `set_params` on a clone of the model.

Three rules keep the method working inside pipelines:

1. **Dictionary keys are `prefix + name`.** The name is the one `set_params` accepts. Inside a pipeline, the prefix
   is `"<step name>__"`, for example `"model__"`, and that is how scikit-learn addresses the parameter of a step.
2. **Optuna parameter names are `prefix + name` as well.** Optuna identifies a parameter by the name you give to
   `suggest_*`. Two steps that both tune `alpha` would otherwise overwrite each other.
3. **Do not mutate the model.** Sample, return the dictionary and leave the rest to the tuner.

Because the method receives `X` and `y`, ranges may depend on the data, as the CatBoost search space does with the
number of rows. Constructor arguments can switch parts of the space on or off. This is the pattern behind the
`tune_*` flags of the CatBoost models.

### Starting points: `default_parameters` and `additional_default_parameters`

`MotherTuner` does not begin with random samples. The first trial it runs is `default_parameters()`: a dictionary
with the same keys as the search space and values that you know to be sensible. The tuner then runs every
configuration from `additional_default_parameters()`, and Optuna's own trials come after those. All of them count
towards `n_trials_optuna`.

Defaults matter for two reasons. The best cross-validation score of the search can never be below the score of the
starting point you chose, and they give the sampler a good reference point. `additional_default_parameters` helps when the search space
has optional branches. TPE judges a categorical option by the trials that used it, and one unlucky random trial makes
it avoid the whole option. If you enqueue one sensible configuration per option, every option is judged by that
configuration. [Why the search space is built this way](#why-the-search-space-is-built-this-way) explains this in
detail.

Follow these rules:

- Use the same keys as `get_hyperparameter_space`, with the same `prefix`, and values inside the sampled ranges.
- Return only keys that the search space contains **in the current configuration**. If a flag removes a parameter
  from the space, leave it out of the defaults as well.
- Return **complete** configurations from `additional_default_parameters`: the defaults plus the overrides for one
  option. The tuner does not merge them with the defaults.
- Both methods are optional. Without `default_parameters`, Optuna starts with random samples.

!!! note

    The tuner derives `additional_default_parameters` from the estimator only if you passed neither
    `default_parameters` nor a custom `hyperparameter_space_function` to `optimize`. Configurations you pass yourself
    replace the derived ones, because they are tied to the estimator's own search space.

### A complete example

The first example wraps `Ridge`. It lists `AbstractMotherPipeline` after the scikit-learn class, so `fit`, `predict`,
`get_params` and `set_params` come from `Ridge`, and only the three Mother methods are new. The model tunes the
regularisation strength `alpha`. If you set `tune_positive=True`, it also decides whether the coefficients must be
non-negative, which is an optional branch of the search space with its own starting configuration.

```python
import numpy as np
import pandas as pd
from optuna.trial import FixedTrial
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from mother import ml
from mother.optimization.core import MotherTuner


class RidgeMother(Ridge, ml.AbstractMotherPipeline):
    def __init__(self, alpha=1.0, fit_intercept=True, positive=False, tune_positive=False):
        super().__init__(alpha=alpha, fit_intercept=fit_intercept, positive=positive)
        self.tune_positive = tune_positive  # stored under the argument's name, so get_params finds it

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        space = {f"{prefix}alpha": trial.suggest_float(f"{prefix}alpha", 1e-3, 1e3, log=True)}
        if self.tune_positive:
            space[f"{prefix}positive"] = trial.suggest_categorical(f"{prefix}positive", [False, True])
        return space

    def default_parameters(self, prefix=""):
        defaults = {f"{prefix}alpha": 1.0}
        if self.tune_positive:
            defaults[f"{prefix}positive"] = False
        return defaults

    def additional_default_parameters(self, prefix=""):
        if not self.tune_positive:
            return []
        # One complete configuration per option: the defaults, with the option switched on
        return [{**self.default_parameters(prefix), f"{prefix}positive": True}]


X_array, y_array = make_regression(n_samples=150, n_features=10, n_informative=4, noise=5.0, random_state=0)
X_ridge = pd.DataFrame(X_array, columns=[f"x{i}" for i in range(10)])
y_ridge = pd.Series(y_array)  # MotherTuner expects pandas objects

model = RidgeMother(tune_positive=True)
print(model.default_parameters())
print(model.additional_default_parameters())

tuner = MotherTuner(scorer="r2", n_trials_optuna=8, n_startup_trials=3, n_threads_optuna=1)
tuned = tuner.optimize(model, X_ridge, y_ridge, cross_validation=KFold(3, shuffle=True, random_state=0))
print(tuner.study.best_params)
print(tuner.study.trials_dataframe()[["number", "value", "params_alpha", "params_positive"]].head(3))
```

The first two rows of the trial table are the starting points: trial 0 is `default_parameters()` and trial 1 is the
`positive=True` configuration from `additional_default_parameters()`. The result `tuned` is a fitted copy of the model
with the best parameters.

#### In a pipeline

A `PipelineWithHyperparameterRooting` collects the search spaces and defaults of all its steps, and adds the
`"<step>__"` prefix to every name. Steps without these methods, such as `StandardScaler`, are skipped. This is the
reason for the first two rules above. With `FixedTrial` you can see the result without running a search:

```python
pipe = ml.PipelineWithHyperparameterRooting([("scaler", StandardScaler()), ("model", RidgeMother(tune_positive=True))])
print(pipe.default_parameters())
print(pipe.additional_default_parameters())
print(pipe.get_hyperparameter_space(X_ridge, y_ridge, FixedTrial({"model__alpha": 0.5, "model__positive": True})))

pipe_tuner = MotherTuner(scorer="r2", n_trials_optuna=6, n_startup_trials=3, n_threads_optuna=1)
tuned_pipe = pipe_tuner.optimize(pipe, X_ridge, y_ridge, cross_validation=KFold(3, shuffle=True, random_state=0))
print(pipe_tuner.study.best_params)
```

`PipelineWithHyperparameterRooting`, `ColumnTransformerWithHyperparameterRooting` and
`FeatureUnionWithHyperparameterRooting` do this for nested pipelines as well. An additional starting configuration of
a step is completed with the defaults of all other steps.

### Cloning: `get_params` and `set_params`

`MotherTuner` never touches the model you pass in. For every trial it calls scikit-learn's `clone(estimator)`, sets
the sampled values with `set_params` and cross-validates the clone. After the search it clones once more, sets the
best parameters and fits the result. scikit-learn's cross-validation utilities clone as well. This only works if two
methods are exact:

- `get_params(deep=True)` returns **everything needed to build the same, unfitted model again**: a dictionary of
  constructor arguments and their current values.
- `set_params(**params)` changes those values and returns `self`.

`clone` calls `get_params(deep=False)`, copies the values, builds `klass(**params)` and then checks that the new
object's `get_params()` returns the very same values. If a parameter is missing, the clone silently loses it. If the
constructor changes a value, `clone` raises `Cannot clone object ..., as the constructor either does not set or
modifies parameter`.

**When scikit-learn does it for you.** `BaseEstimator.get_params` reads the arguments of your `__init__` signature
and returns the attributes with the same names. This covers every model that follows scikit-learn's rules, such as
`RidgeMother` above:

- every argument of `__init__` is stored unchanged in an attribute of the same name, and nothing else happens in
  `__init__`, such as scaling a value or building sub-objects (do this in `fit`);
- there are no `*args`, and no `**kwargs` that you want to keep.

For such a model you write neither `get_params` nor `set_params`. Adding a new constructor argument, such as
`tune_positive` above, needs no more than storing it under its own name.

**When you need explicit methods.** Write `get_params` and `set_params` yourself if the rules do not fit. These are the
usual cases, and each of them occurs in the models that ship with Mother:

| Situation | What to do | Built-in example |
|---|---|---|
| The constructor takes `**kwargs` and passes them on to a base class or a wrapped model. scikit-learn does not see them. | Keep them in a dictionary and return them from `get_params`; accept them in `set_params`. | `RandomForestRegressorMother`, `RandomForestClassifierMother` (`_extra_params`) |
| The model has Mother-specific arguments that the base class knows nothing about. | Start from `super().get_params(deep)` and add them. In `set_params`, set your own attributes and pass the rest to `super().set_params`. | `CatboostRegressorMother` (`target_type`, `quantiles`, `tune_*`), `LassoRegressorMother` (`target_type`, `uncertainty`, ARD priors) |
| The model wraps an object that is not a scikit-learn estimator, so all hyperparameters live in one place. | Keep a parameter dictionary, return a copy from `get_params` and update it in `set_params`. Build the wrapped object in `fit`. | `TabICLRegressorMother`, `TabICLClassifierMother` (`_init_params`) |
| A parameter is a mutable object, such as a list of column names, and the model or its base class copies it. `clone` then fails its identity check. | Add `__sklearn_clone__` that rebuilds the model with `klass(**deepcopy(params))`. | The CatBoost models |

The next example is the third case in its simplest form. The model keeps its hyperparameters in a dictionary and builds
a `Ridge` in `fit`. First, the failure that explicit methods prevent:

```python
from sklearn.base import BaseEstimator, RegressorMixin, clone


class SilentlyLossyModel(BaseEstimator):
    def __init__(self, **kwargs):
        self.kwargs = kwargs


print(clone(SilentlyLossyModel(alpha=3.0)).kwargs)  # {}: the clone has lost alpha
```

With explicit methods, the clone keeps its settings and `set_params` on the clone does not change the original:

```python
class RidgeFromKwargsMother(BaseEstimator, RegressorMixin, ml.AbstractMotherPipeline):
    def __init__(self, **kwargs):
        self._params = {"alpha": 1.0, **kwargs}

    def get_params(self, deep=True):
        return dict(self._params)  # a copy: nobody can change the model by editing the result

    def set_params(self, **params):
        self._params.update(params)
        return self  # scikit-learn expects set_params to return the estimator

    def get_hyperparameter_space(self, X, y, trial, prefix=""):
        return {f"{prefix}alpha": trial.suggest_float(f"{prefix}alpha", 1e-3, 1e3, log=True)}

    def default_parameters(self, prefix=""):
        return {f"{prefix}alpha": 1.0}

    def fit(self, X, y):
        self.model_ = Ridge(**self._params).fit(X, y)  # build the wrapped model here, not in __init__
        return self

    def predict(self, X):
        return self.model_.predict(X)


original = RidgeFromKwargsMother(alpha=3.0, fit_intercept=False)
copy_of_model = clone(original)
copy_of_model.set_params(alpha=0.1)
print(original.get_params(), copy_of_model.get_params())

kwargs_tuner = MotherTuner(scorer="r2", n_trials_optuna=5, n_startup_trials=2, n_threads_optuna=1)
tuned_kwargs_model = kwargs_tuner.optimize(
    original, X_ridge, y_ridge, cross_validation=KFold(3, shuffle=True, random_state=0)
)
print(tuned_kwargs_model.get_params())  # alpha is tuned, fit_intercept=False is kept
```

### Checklist

- **Clone it.** `sklearn.base.clone(model).get_params() == model.get_params()` must hold, and `clone` must not raise.
  Run it before tuning for the first time.
- **Names match.** Every key of `get_hyperparameter_space` and `default_parameters` is a name that `set_params`
  accepts, with the prefix in front of it.
- **Prefix twice.** Use the prefix in the dictionary keys and in the Optuna parameter names.
- **Defaults live in the space.** Values of `default_parameters` lie inside the ranges you sample, and flags that
  remove a parameter from the space remove it from the defaults too.
- **Complete starts.** Each configuration of `additional_default_parameters` is a full dictionary.
- **No work in `__init__`.** Store arguments, nothing else. Build models, scalers and arrays in `fit`.
- **`set_params` returns `self`.** Several scikit-learn utilities chain it.
- **Pandas in, pandas out.** `MotherTuner` expects pandas objects, so check that your `fit` and `predict` accept a
  `DataFrame`.

### A complete reference implementation

The Lasso models are the smallest complete Mother models. They extend the scikit-learn classes, add Mother-specific
constructor arguments, extend `get_params` and `set_params`, and define a search space and defaults that depend on
those arguments. The whole source follows.

~~~python title="LassoRegressorMother and LassoClassifierMother (m_lasso.py)"
--8<-- "src/mother/ml/models/m_lasso.py"
~~~

The CatBoost models, `NODERegressor`, `NODEClassifier` and the TabM models implement `additional_default_parameters`
as well, with one start per optional branch. Read it in `m_catboost.py` to see the pattern at its largest.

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
                f"{prefix}n_estimators": trial.suggest_int(f"{prefix}n_estimators", 10, 100),
                f"{prefix}max_depth": trial.suggest_int(f"{prefix}max_depth", 3, 10),
            }

        def default_parameters(self, prefix=""):
            return {f"{prefix}n_estimators": 50, f"{prefix}max_depth": 5}

    print(ml.get_model_class_by_algorithm("custom_rf"))
    ```

Registering a model adds it to the lists Mother reports. These calls show what is available in your environment and
how a registered class describes itself:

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
