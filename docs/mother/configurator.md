# Using mother in your ML project

Here, I want to give an overview on how mother can be used in a project scope. As mentioned earlier, multiple examples can be found in the [examples folder](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks). The beauty of the current mother implementation is, that every step can be performed individually (in case you have the appropriate input for the step).
To achieve that, the code of each step is put into separate submodules. Examples for the most important submodules will be given below. A comprehensive overview can be found in the examples.

To faciliatate configuration of the ML project a `MotherSettings` class is created. In the following usage of that settings class (that is based on a simple yaml file) is shown. Project specific configuration files can be loaded as well. The example below shows the python code in the 'Source' tab and the result(print) in the 'Result' tab.

!!! example

    === "Complete Training or Inference Pipeline"

        ~~~python exec="on" source="tabbed-left"
        import typing
        from mother import pipeline_utils as mother_takes_care
        from mother import ml
        from mother.settings import MotherSettings
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn import set_config
        import sklearn.model_selection as skl_model_sel
        mother_settings: MotherSettings = MotherSettings.create()
        model_steps: typing.Sequence[
            typing.Tuple[str, typing.Union[Pipeline, FeatureUnion, ml.AbstractMotherPipeline, typing.Any]]
        ] = []
        model_steps.append(("preprocessor", mother_takes_care.get_preprocessing_pipeline(settings=mother_settings)))
        model_steps.append(("feature_generator", mother_takes_care.get_feature_generation_pipeline(settings=mother_settings)))
        model_steps.append(("feature_selector", mother_takes_care.get_feature_selection_pipeline(settings=mother_settings, cv=skl_model_sel.GroupKFold(n_splits=5))))
        model_steps.append(("model", mother_takes_care.get_model(settings=mother_settings)))
        training_pipeline: Pipeline = Pipeline(steps=model_steps)
        training_pipeline.set_output(transform="pandas")
        print(training_pipeline)
        # training_pipeline.fit(X_train, y_train)
        #inference_pipeline = training_pipeline
        # inference_pipeline.predict(["CCC"])
        ~~~

    === "Configuration"

        ~~~python exec="on" source="tabbed-left"
        from mother.settings import MotherSettings
        # generate some default settings
        my_settings: MotherSettings = MotherSettings.create()
        # settings override example
        my_settings.preprocessing.flags = ["STANDARDIZE", "NEUTRALIZE", "FLATTEN_STEREOCHEMISTRY"]
        print(my_settings)
        ~~~

    === "Preprocessing"

        ~~~python exec="on" source="tabbed-left"
        from mother.preprocessing import PreprocessingConfig, SmilesToMolTransformer, StandardizerTransformer
        from sklearn import pipeline as sklearn_pipeline
        from mother.settings import MotherSettings
        my_settings: MotherSettings = MotherSettings.create()
        preprocessor: sklearn_pipeline.Pipeline = sklearn_pipeline.Pipeline(
            [
                (
                    "smiles_standardizer",
                    StandardizerTransformer(**my_settings.preprocessing.model_dump()),
                ),
                ("smiles_to_mol", SmilesToMolTransformer()),
                # Add other column transformations here if needed
            ],
            memory=None,
        ).set_output(transform="pandas")
        print(preprocessor)
        ~~~

    === "Feature Generation"

        ~~~python exec="on" source="tabbed-left"
        from mother.feature_generation import ChemicalDescriptors, MaccsFingerprints, MorganFingerprints
        from mother.settings import MotherSettings
        my_settings: MotherSettings = MotherSettings.create()
        from sklearn import pipeline as sklearn_pipeline
        feature_generator = sklearn_pipeline.FeatureUnion(transformer_list=[
            ("maccs", MaccsFingerprints()),
            ("morgan", MorganFingerprints(my_settings.feature_generation.fingerprints[0]["MorganFP"])),
            ("desc", ChemicalDescriptors(**my_settings.feature_generation.chemical_descriptors.model_dump())),
            ],
        ).set_output(transform="pandas")
        print(feature_generator)
        ~~~

    === "Feature Selection and Model Training"

        ~~~python exec="on" source="tabbed-left"
        from sklearn import pipeline as sklearn_pipeline
        import sklearn.model_selection as skl_model_sel
        import mother.pipeline_utils as mother_takes_care
        from mother import ml
        from mother.settings import MotherSettings
        my_settings: MotherSettings = MotherSettings.create()
        model = sklearn_pipeline.FeatureUnion(transformer_list=[
        (
            "feature_selector",
            mother_takes_care.get_feature_selection_pipeline(
                settings=my_settings,
                cv=skl_model_sel.GroupKFold(n_splits=5),
            ).set_output(transform="pandas"),
        ),
        ("ml_model", ml.CatboostRegressorMother(target_type=my_settings.model.target_type, logging_level="Silent")),
        ])
        print(model)
        ~~~

## MotherSettings class

The mother settings class can be used as convenience to store all project relevant settings in one place. To jump start your project a yaml file containing some defaults (examples) is provided. The MotherSettings class is based on [pydantic models](https://docs.pydantic.dev/latest/concepts/models/). This design choice was made to validate the input directly. Thus, avoiding a lot of if/else cases in the source code to handle user errors by wrong configuration. Thus, using the MotherSettings class is highly recommended and avoids a lot of configuration isues. Nevertheless, every transformer and a complete training pipeline can be created with this class.

::: mother.settings.MotherSettings

To dump the default configuration as yaml file and to be able to modify it to your needs you can use the provided function described above. In the same way, the created yaml file can be loaded again (see above).

### Configuration Subsections

In the following every highlighted subsection represents the settings for a different transformer. A specialty is the `model` section which contains also the information for feature selection which can be used to create a more complex feature selection pipeline. For example, `pipeline` contains all the required parameters to configure a scikit learn pipeline. Thus, parameters can be set once and reused at different stages of your pipeline.

### Native CatBoost feature types

Declare native feature columns in the `model` section using the same list-of-column-names interface:

```yaml
model:
  algorithm: catboost
  categorical_features: ["category"]
  text_features: ["description"]
  embedding_features: ["embedding"]
```

The runtime YAML template loaded by `MotherSettings.create()` defaults all three
native-feature lists to `[]`, so numeric-only workflows need no overrides.
Direct `ModelConfig` construction also defaults omitted lists to `[]`.
Populate only the feature types present in your data, as in the example above.
Column names must refer to the data reaching the
estimator, not columns discarded by an earlier preprocessing or feature-generation step.

| Setting | Value in each DataFrame cell | CatBoost parameter |
|---|---|---|
| `categorical_features` | Category label, such as a string or integer | `cat_features` |
| `text_features` | Raw text string | `text_features` |
| `embedding_features` | Fixed-length numeric vector, such as a list or NumPy array | `embedding_features` |

An embedding column contains **one vector per row**. It is not a string containing
a serialized vector or a list of separate scalar feature columns. Already expanded
numeric descriptors or fingerprint dimensions can remain ordinary numeric features.
Mother does not automatically generate embeddings or convert raw text into vectors;
CatBoost processes the declared native inputs.

```python
from mother.settings import MotherSettings
from mother.pipeline_utils import get_model

native_settings = MotherSettings.create()
native_settings.model.algorithm = "catboost"
native_settings.model.categorical_features = ["category"]
native_settings.model.text_features = ["description"]
native_settings.model.embedding_features = ["embedding"]
native_settings.pipeline.remainder = "passthrough"
native_settings.pipeline.verbose_feature_names_out = False
native_model = get_model(native_settings)
assert native_model.get_params()["text_features"] == ["description"]
assert native_model.get_params()["embedding_features"] == ["embedding"]
```

The feature-selection builder applies numeric selection to numeric columns,
excluding declared categorical columns even when their labels are integers.
These categorical columns pass through the remainder unless categorical imputation
is enabled, in which case they are handled by the categorical imputer.
Text and vector-valued embedding columns also pass through the remainder.
Use `remainder="passthrough"`, pandas output
(`.set_output(transform="pandas")`), and `verbose_feature_names_out=False` to retain
those columns and their original names for CatBoost. `IMPUTE_CATEGORICAL` still
applies only to categorical columns; supply valid, nonmissing text and embedding
values yourself.

Direct CatBoost declarations under `model.parameters` remain supported:
`cat_features`, `text_features`, and `embedding_features`. Use column names rather
than positional indices when feature selection can reorder or remove columns.
Explicit declarations in `model.parameters` take precedence over the corresponding
top-level lists. Keep the top-level lists consistent with the columns passed
through feature selection. These settings are used for CatBoost; they do not
add native text or embedding support to other models.
CatBoost's own restrictions for the chosen task, loss, and processing options
still apply.

~~~yaml hl_lines="8 15 18 31 36 45" title="mother/data/mother_config.yaml"
--8<-- "src/mother/data/mother_config.yaml"
~~~

### Cross-Validation Settings (cv)

The `cv` section configures how molecules are grouped for cross-validation. Different grouping strategies are available, each suited to different scenarios:

#### Available Grouping Strategies

**1. TANIMOTO_GROUPING (default)**

Groups molecules by Tanimoto similarity threshold. This is useful when you want chemically similar molecules to stay together during cross-validation.

Parameters:
- `similarity_threshold` (float, 0.0-1.0, default 0.3): Similarity threshold for grouping. Higher values = stricter grouping.

Example:
```yaml
cv:
  cv_type: "tanimoto_grouping"
  parameters:
    similarity_threshold: 0.8
```

**2. MURCKO_SCAFFOLD**

Groups molecules by their Murcko scaffold (core chemically meaningful substructure). This ensures chemically related compounds stay together and is more interpretable than similarity-based grouping.

Parameters:
- `scaffold` (str, default "Murcko"): Type of scaffold reduction
  - "Murcko": Standard Murcko scaffold
  - "GenericMurcko": Generic (atom types removed) Murcko scaffold
  - "NoScaffold": Use molecules as-is (useful for simple compounds)

Example:
```yaml
cv:
  cv_type: "murcko_scaffold"
  parameters:
    scaffold: "Murcko"
```

**3. HDBSCAN**

Density-based clustering on molecular fingerprints. Useful when you have enough molecules and want automatic cluster detection based on density.

Parameters:
- `scaffold` (str, default "NoScaffold"): Scaffold reduction before clustering
- `min_cluster_size` (int, default 5): Minimum cluster size. Smaller values → more clusters; larger values → fewer clusters
- `radius` (int, default 2): Radius for Morgan fingerprint generation
- `fp_size` (int, default 2048): Length of generated fingerprints
- `include_chirality` (bool, default true): Include chirality in fingerprints

Example:
```yaml
cv:
  cv_type: "hdbscan"
  parameters:
    min_cluster_size: 10
    radius: 2
    fp_size: 2048
    include_chirality: true
```

**4. KMEDOIDS**

K-medoids partitioning on molecular fingerprints. Use when you need a specific number of groups with medoid-based (representative) clustering.

Parameters:
- `scaffold` (str, default "NoScaffold"): Scaffold reduction before clustering
- `clusters_number` (int, default 2): Target number of clusters
- `iteration_method` (str, default "random"): Initialization method: "random", "first", or "build"
- `max_iter` (int, default 100): Maximum iterations
- `random_state` (int | null, default null): Random seed for reproducibility
- `radius` (int, default 2): Radius for Morgan fingerprint generation
- `fp_size` (int, default 2048): Length of generated fingerprints
- `include_chirality` (bool, default true): Include chirality in fingerprints

Example:
```yaml
cv:
  cv_type: "kmedoids"
  parameters:
    clusters_number: 10
    iteration_method: "random"
    random_state: 42
    radius: 2
```

**5. TIME_SERIES**

Time series split preserving temporal order. Use when your data is time-dependent and you need to prevent temporal leakage. **Important: Ensure your data is sorted by time!**

Parameters:
- `datetime_fmt` (str, default "%Y-%m-%d"): Format string for parsing datetime strings
- `max_train_size` (int | null, default null): Maximum training set size per fold
- `test_size` (int | null, default null): Test set size per fold
- `gap` (int, default 0): Number of samples to exclude between train and test

Example:
```yaml
cv:
  cv_type: "time_series"
  parameters:
    datetime_fmt: "%Y-%m-%d"
    max_train_size: 1000
    gap: 10
```

**6. GROUPS**

Uses pre-computed group column from input data (specified by `group_col` in the `input` section). Use when you already have meaningful group assignments.

Example:
```yaml
input:
  group_col: "my_group_column"  # Must exist in your data!
cv:
  cv_type: "groups"
  parameters: {}
```

#### Choosing a Strategy

- **Chemical similarity matters** → Use `TANIMOTO_GROUPING` or `MURCKO_SCAFFOLD`
- **Want interpretable, chemistry-based groups** → Use `MURCKO_SCAFFOLD`
- **Have many molecules, want automatic clustering** → Use `HDBSCAN`
- **Need specific number of groups** → Use `KMEDOIDS`
- **Time-dependent data** → Use `TIME_SERIES`
- **Already have group assignments** → Use `GROUPS`

#### Programmatic Configuration

You can also configure CV settings programmatically:

```python
from mother.settings import MotherSettings
from mother.cv import CVtype

settings = MotherSettings.create()

# Switch to Murcko scaffold-based grouping
settings.cv.cv_type = CVtype.MURCKO_SCAFFOLD
settings.cv.parameters = {"scaffold": "Murcko"}

# Or use HDBSCAN with custom parameters
settings.cv.cv_type = CVtype.HDBSCAN
settings.cv.parameters = {
    "min_cluster_size": 15,
    "radius": 3,
    "fp_size": 1024
}
```

### Input Settings (`input`)

The `input` section records the dataset path and the column names used by your
application:

| Setting | Purpose |
|---|---|
| `file` | Path to the input file. |
| `separator` | Delimiter for a delimited text file; defaults to `","`. |
| `structure_col` | Column containing molecular structures, typically as SMILES. |
| `target_columns` | One or more columns containing the values to predict. |
| `group_col` | Optional column containing supplied groups, such as a batch, scaffold, or date. |

These settings describe your data; they do not load the file or automatically
select columns for every transformer. Load the data in your application, prepare
`X` and `y`, and pass them to the pipeline or cross-validation function. For
group-based CV, provide the configured group values to the CV workflow.

### Pipeline Settings (`pipeline`)

The `pipeline` section controls shared scikit-learn composition options:

| Setting | Purpose |
|---|---|
| `memory` | Optional scikit-learn pipeline cache location or `Memory` object. |
| `verbose` | Show step timing/progress from pipelines that support it. |
| `transform` | Output format for compatible components: `"pandas"` or `"default"`. |
| `n_jobs` | Parallel jobs for supported composed transformers; `null` uses the scikit-learn default. |
| `remainder` | How `ColumnTransformer` handles unselected columns: `"drop"` or `"passthrough"`. |
| `verbose_feature_names_out` | Whether `ColumnTransformer` prefixes output feature names. |

Prefer `"pandas"` when downstream steps use DataFrame column names. Set
`remainder: "passthrough"` to retain columns not selected by a transformer; use
`"drop"` when only explicitly transformed columns should continue.

### Preprocessing Settings (`preprocessing`)

`preprocessing.flags` controls which SMILES standardization operations are
applied before conversion to RDKit molecules. The bundled defaults are
`STANDARDIZE`, `NEUTRALIZE`, and `DESALT`.

Supported flags are:

- `STANDARDIZE`: basic cleanup, normalization, and reionization.
- `NEUTRALIZE`: normalize formal charges where possible.
- `DESALT`: remove salts and select a main fragment.
- `CANONICAL_TAUTOMER`: normalize tautomers to a canonical form.
- `FLATTEN_STEREOCHEMISTRY`: remove stereochemical annotations.

For example, retain salts and stereochemistry while performing basic cleanup:

```yaml
preprocessing:
  flags: ["STANDARDIZE", "NEUTRALIZE"]
```

Standardization changes the representation of the input molecules, so select
flags according to the chemistry and intended use of your data. See
[Molecule Standardisation](../standardization.md) for the operation order,
predefined flag combinations, and direct `Standardizer` usage.

### Feature Generation Settings (`feature_generation`)

Enable the feature families you need. Multiple fingerprint families and
descriptors can be combined in the generated feature set.

```yaml
feature_generation:
  maccs: true
  use_counts: true
  fingerprints:
    - MorganFP:
        radius: 2
        fpSize: 2048
        includeChirality: false
    - RDKitFP:
        fpSize: 1024
  chemical_descriptors:
    descriptor_prefix: "rdkit_"
    omit_prefixes: ["fr_", "FpDensity"]
    descriptor_list: ["MolWt", "MolLogP"]
```

`fingerprints` accepts `MorganFP`, `AtomPairFP`, `RDKitFP`, and
`TopologicalTorsionFP`; each entry contains the parameters for that fingerprint
family. `maccs` enables the fixed MACCS keys. `use_counts` selects count vectors
when true and binary presence/absence vectors when false. Set
`chemical_descriptors` to `null` to disable descriptors; when enabled,
`descriptor_list: null` uses the available RDKit descriptors after omitted
prefixes are filtered out.

Fingerprint size, radius, chirality, and count-vs-binary representation change
what the model can learn and the size of the feature matrix. For more detail,
including direct transformer usage, see [Feature Generation](../feature_generation.md).

### Model and Feature Selection

The `model` section configures the task, model backend, model parameters, and
optional feature selection:

| Setting | Purpose |
|---|---|
| `model_type` | Task: `regression`, `classification_binary`, `classification_multiclass`, or `ranking`. |
| `target_type` | `single_target` or `multi_target`. |
| `algorithm` | Model registry key, such as `catboost`, `randomforest`, or `lasso`. |
| `parameters` | Backend-specific constructor parameters. |
| `categorical_features` | Names of categorical columns that should be treated as such. |
| `feature_selection_flags` | Feature-selection and cleaning operations to apply. |
| `feature_selection_type` | Importance method for `DROP_UNIMPORTANT`: `catboost` or `permutation`. |
| `feature_selection_threshold` | Importance threshold used by importance-based selection. |
| `feature_selection_max_features` | Optional maximum number of important features to retain. |
| `correlation_threshold` | Correlation cutoff when `DROP_CORRELATED` is enabled. |

Available `feature_selection_flags` are:

- `IMPUTE_CATEGORICAL`: impute missing values in the configured categorical columns.
- `DROP_DUPLICATES`: remove duplicate features.
- `DROP_CONSTANT`: remove constant features.
- `DROP_CORRELATED`: remove correlated numeric features using `correlation_threshold`.
- `DROP_UNIMPORTANT`: select features by model or permutation importance.

For example, this configuration removes duplicate, constant, and highly
correlated features, then applies CatBoost importance selection:

```yaml
model:
  model_type: "regression"
  target_type: "single_target"
  algorithm: "catboost"
  categorical_features: []
  feature_selection_flags:
    - "DROP_DUPLICATES"
    - "DROP_CONSTANT"
    - "DROP_CORRELATED"
    - "DROP_UNIMPORTANT"
  feature_selection_type: "catboost"
  correlation_threshold: 0.9
  feature_selection_threshold: 0
  parameters:
    iterations: 500
    learning_rate: 0.03
```

Choose only the feature-selection flags needed for your workflow. If you do not
want a feature-selection stage, omit that builder from your custom pipeline. The
`parameters` dictionary is passed to the selected model backend, so use
parameters supported by that backend. See
[Models](./models.md) for the built-in algorithms and model-specific guidance.

### Hyperparameter Tuning

The `tuning` section holds Optuna settings, including the scoring metric,
optimization direction, number of trials, parallel threads, startup trials, and
random seed. The bundled example uses the `r2` scorer and a small trial count;
increase `n_trials_optuna` when you want to explore a larger search.

`MotherSettings` stores these values but does not start optimization by itself.
Construct a `MotherTuner` and pass it to `mother_cv` to enable nested
cross-validation: the outer `cv` estimates generalization, while `inner_cv` is
used to select parameters.

```python
from mother.settings import MotherSettings
from mother.optimization import MotherTuner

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

Then pass the tuner to `mother_cv` together with an outer and inner
cross-validator. Without a tuner, `mother_cv` performs ordinary cross-validation.
Early stopping for Optuna requires the optional `torch` extra.

```python
from mother.pipeline_utils import mother_cv

# result = mother_cv(
#     estimator=pipeline,
#     X=X,
#     y=y,
#     cv=outer_cv,
#     inner_cv=inner_cv,
#     tuner=tuner,
#     groups=groups,
# )
```

For individual transformer and estimator classes, you can also set parameters
directly instead of using `MotherSettings`. The
[tutorials](../examples.md) include complete examples of both approaches.
