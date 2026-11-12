# Mother workflow overview

Mother helps you assemble and evaluate machine-learning workflows for molecular and
transcriptomics data. You can use its components individually, combine them with
scikit-learn estimators, or configure a complete molecular workflow with
[`MotherSettings`](./configurator.md).

## What you can do

| Workflow stage | What it is for | Where to start |
|---|---|---|
| Preprocessing | Standardize SMILES and convert structures to RDKit molecules. | [Standardization](../standardization.md) |
| Feature generation | Turn molecules into fingerprints and chemical descriptors. | [Feature generation](../feature_generation.md) |
| Feature selection | Remove redundant or uninformative features before modeling. | [Configuration guide](./configurator.md#model-and-feature-selection) |
| Modeling | Train supported regressors, classifiers, and ranking models, or register a custom model. | [Models](./models.md) |
| Cross-validation | Evaluate generalization using similarity-, scaffold-, cluster-, group-, or time-based splits. | [CV configuration](./configurator.md#cross-validation-settings-cv) |
| Hyperparameter tuning | Search model parameters with Optuna, including nested CV workflows. | [Configuration guide](./configurator.md#hyperparameter-tuning) |
| RNA preprocessing | Normalize transcriptomics counts, select genes, and discretize expression values. | [RNA guide](./rna.md) |

Mother components follow scikit-learn estimator conventions, so they can be used
inside `Pipeline`, `ColumnTransformer`, and `FeatureUnion` alongside your own
transformers and estimators. Mother provides hyperparameter-aware pipeline
compositions so model search spaces can be collected across nested workflows.

## Typical molecular workflow

For molecular property prediction, data commonly flows through these stages:

1. Load a table containing structures and target values.
2. Standardize the structures and convert SMILES to RDKit molecule objects.
3. Generate one or more molecular feature sets.
4. Optionally select features and choose a model.
5. Evaluate with a split strategy that reflects how the model will be used.
6. Optionally tune parameters using an inner cross-validation loop.

The [configuration guide](./configurator.md) explains the settings for each stage.
It also describes which parts Mother assembles for you and which data-loading or
experiment-specific choices remain in your application.

## Configuration and composition

`MotherSettings` is a validated Pydantic settings object that can be loaded from
or written to YAML. It is a convenience for keeping settings together, not a
requirement: individual transformers and estimators can also be constructed
directly with their own parameters.

Mother's factory functions in `mother.pipeline_utils` can build preprocessing,
feature-generation, feature-selection, and model components from settings. If
your workflow needs a different order or includes non-Mother components, compose
the objects directly with scikit-learn instead. For example, the
[tutorials](../examples.md) show both settings-based and custom workflows.

## Optional capabilities

Some model backends and analysis features are optional dependencies. Install the
extra for the capability you need; the [installation instructions](../development/dev.md)
list the available extras. RNA processing, for example, requires the `rna` extra.
