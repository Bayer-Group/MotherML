# Cross-validation (`mother.cv`)

Cross-validation estimates how well a model generalizes to data not used for
training. Molecular datasets often contain close chemical analogues, so a random
split can put very similar structures in both training and validation folds.
Mother provides grouping transformers to keep related molecules together, as
well as a time-series option for ordered data.

## Choose a grouping strategy

| `cv_type` | Grouping approach | Useful when |
|---|---|---|
| `tanimoto_grouping` | Groups molecules by fingerprint similarity. | Similar compounds should be kept in the same fold. |
| `murcko_scaffold` | Groups molecules by Murcko scaffold. | You want to test generalization across core structures. |
| `hdbscan` | Finds density-based clusters in molecular fingerprints. | Cluster structure is unknown and should be inferred. |
| `kmedoids` | Partitions fingerprints into a specified number of clusters. | You need a chosen number of representative groups. |
| `groups` | Uses group labels supplied in your data. | Groups such as batches or projects are already known. |
| `time_series` | Preserves time order using a time-series split. | The order of observations matters. |

For molecular strategies, `get_groups` requires RDKit molecule objects; it
does not convert SMILES strings. Convert SMILES first using
`SmilesToMolTransformer` or `rdkit.Chem.MolFromSmiles`. For `groups`, provide
your own group labels. For `time_series`, provide sorted date values matching
`datetime_fmt`; unsorted dates raise an error.

## Configure grouping

Set `cv_type` and its strategy-specific `parameters` on `MotherSettings.cv`.
`n_splits` controls the number of folds.

```python
from mother.cv import CVtype
from mother.settings import MotherSettings

settings = MotherSettings.create()
settings.cv.cv_type = CVtype.MURCKO_SCAFFOLD
settings.cv.parameters = {"scaffold": "Murcko"}
settings.cv.n_splits = 5
```

### Tanimoto similarity

`similarity_threshold` is between 0 and 1; the default is `0.3`. Molecules
meeting the configured fingerprint-similarity threshold are grouped together.

```yaml
cv:
  cv_type: "tanimoto_grouping"
  n_splits: 5
  parameters:
    similarity_threshold: 0.8
```

### Murcko scaffolds

Choose `scaffold` as `"Murcko"`, `"GenericMurcko"`, or `"NoScaffold"`.

```yaml
cv:
  cv_type: "murcko_scaffold"
  parameters:
    scaffold: "Murcko"
```

### HDBSCAN

HDBSCAN clusters Morgan fingerprints. `min_cluster_size` controls the minimum
cluster size; `scaffold`, `radius`, `fp_size`, and `include_chirality` control
the molecular representation.

```yaml
cv:
  cv_type: "hdbscan"
  parameters:
    min_cluster_size: 10
    radius: 2
    fp_size: 2048
    include_chirality: true
```

### K-medoids

K-medoids partitions fingerprints into `clusters_number` clusters. It supports
the same scaffold and fingerprint options as HDBSCAN, plus `iteration_method`
(`"random"`, `"first"`, or `"build"`), `max_iter`, and `random_state`.

This strategy requires the optional `clustering` extra:

```shell
pip install 'mother-ml[clustering]'
# Or:
uv add mother-ml --extra clustering
```

```yaml
cv:
  cv_type: "kmedoids"
  parameters:
    clusters_number: 10
    iteration_method: "random"
    random_state: 42
    radius: 2
```

### Supplied groups and time series

For supplied groups, set `input.group_col` to the group column in your data and
select `cv_type: "groups"`. For time-series grouping, Mother checks that the
dates match the configured format and are sorted. When using scikit-learn's
`TimeSeriesSplit`, configure split options such as `gap` directly on that
splitter.

```yaml
input:
  group_col: "batch"
cv:
  cv_type: "groups"
  n_splits: 5
  parameters: {}
```

## Generate groups and evaluate

Use `mother.pipeline_utils.get_groups` to generate groups for molecular inputs.
Use `get_cv_folds` to create the matching scikit-learn cross-validator: pass
group data for every grouping strategy except time series. For time-series
inputs, keep observations in chronological order. `mother_cv` returns
fold-level predictions and uncertainty information supported by the estimator.

`get_cv_folds` uses `GroupKFold` for regression and `StratifiedGroupKFold` for
classification. For time series it uses `TimeSeriesSplit`; pass split options
such as `gap` as keyword arguments to `get_cv_folds`.
New CV types are treated as group-based unless explicitly handled otherwise.

```python
from mother import pipeline_utils
from mother.pipeline_utils import mother_cv

# Configure settings, `molecules` (or sorted dates), `pipeline`, `X`, and `y`
# for your application before running this workflow.
# groups = pipeline_utils.get_groups(settings, molecules)
# splitter = pipeline_utils.get_cv_folds(settings, groups)
# results = mother_cv(estimator=pipeline, X=X, y=y, cv=splitter, groups=groups)
```

The split strategy should reflect the intended use of the model. For example,
use scaffold-based splits to assess performance on new cores, or a time-series
split when predicting future observations.
