# Configure a Mother workflow

`MotherSettings` keeps the shared configuration for a molecular ML workflow in
one validated object. It can be loaded from YAML or changed directly in Python.
This page covers configuration as a whole; for detailed, module-specific
settings, see [preprocessing](../standardization.md),
[feature generation](../feature_generation.md), [cross-validation](./cv.md),
[models and feature selection](./models.md), and
[hyperparameter optimization](./optimization.md).

## Create, load, and save settings

`MotherSettings.create()` loads the bundled defaults. Pass a path to also write
those defaults to a new YAML file. Use `load_from_yaml` to load a project
configuration and `dump_to_yaml` to save changes.

```python
from mother.settings import MotherSettings

settings = MotherSettings.create()
settings.preprocessing.flags = ["STANDARDIZE", "NEUTRALIZE"]

# Save or load a project configuration when needed:
# settings.dump_to_yaml("mother_config.yaml")
# project_settings = MotherSettings.load_from_yaml("mother_config.yaml")
```

The bundled configuration is also shown below:

~~~yaml title="Bundled mother_config.yaml"
--8<-- "src/mother/data/mother_config.yaml"
~~~

## What settings do and do not do

The settings object holds input metadata and configuration for pipeline,
preprocessing, feature generation, cross-validation, model selection, and
optimization. It validates these values, but does not load your dataset, choose
your train/test split, or start model tuning by itself.

Mother's factory functions in `mother.pipeline_utils` can build preprocessing,
feature-generation, feature-selection, and model components from settings. You
can also construct individual components directly and compose them with
scikit-learn. See the [tutorials](../examples.md) for complete workflows.

## Input settings

The `input` section records the dataset path and relevant column names for use by
your application:

| Setting | Purpose |
|---|---|
| `file` | Input file path. |
| `separator` | Delimiter for a delimited text file; defaults to `","`. |
| `structure_col` | Column containing molecular structures, typically SMILES. |
| `target_columns` | Column names containing target values. |
| `group_col` | Optional column containing supplied group labels or values used to derive groups. |

These settings describe your data; they do not load or transform it. Load the
data in your application, prepare `X` and `y`, and pass them to your pipeline or
cross-validation workflow.

## Pipeline settings

The `pipeline` section provides options used when Mother builds scikit-learn
compositions:

| Setting | Purpose |
|---|---|
| `memory` | Optional scikit-learn pipeline cache location or `Memory` object. |
| `verbose` | Enable verbose output in composed pipelines. |
| `transform` | Output format for compatible components: `"pandas"` or `"default"`. |
| `n_jobs` | Parallel jobs for supported composed transformers. |
| `remainder` | How a `ColumnTransformer` handles unselected columns: `"drop"` or `"passthrough"`. |
| `verbose_feature_names_out` | Whether `ColumnTransformer` prefixes output feature names. |

Prefer `"pandas"` when downstream steps use DataFrame column names. Choose
`remainder: "passthrough"` to retain columns not selected by a transformer, or
`"drop"` when only explicitly transformed columns should continue.

## Configure by workflow stage

Settings are grouped by the component they affect. Follow the relevant guide for
available options and examples:

- `preprocessing`: [SMILES standardization and molecule conversion](../standardization.md)
- `feature_generation`: [fingerprints and chemical descriptors](../feature_generation.md)
- `cv`: [grouping strategies and cross-validation](./cv.md)
- `model`: [model backends and feature selection](./models.md)
- `tuning`: [Optuna hyperparameter optimization](./optimization.md)

For transcriptomics, `mother.ml.rna.RNA` is configured directly rather than
through `MotherSettings`; see the [RNA preprocessing guide](./rna.md).
