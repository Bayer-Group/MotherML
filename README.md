# Mother-ML - A ML framework that takes care.

Mother is a machine-learning framework for predicting properties of mainly chemical molecules. The major features are:

- 🔬 **SMILES** preprocessing and standardisation
- 💾 Generation of **feature vectors** from molecules: RDKit descriptors, Morgan, MACCS and other RDKit fingerprints, and the pretrained embeddings **CheMeleon** (graph neural network) and **Atom-JEPA** (3D structure encoder)
- 📈 Grouping and cross-validation based on chemical similarity, scaffolds or time
- 💻 Model training with CatBoost (regression, classification, Gaussian-process regression and the CatBoost ranker for learning-to-rank), random forest and lasso, the tabular foundation models TabPFN, TabICL and NVIDIA Kumo, and the NODE and TabM neural networks, plus feature selection
- 🎯 A common **uncertainty** interface (`predict_uncertainty`) across model backends
- 🚴 Cross-validation and hyperparameter optimisation of complete pipelines with Optuna
- 🌀 Handling of gene expression data from transcriptomics experiments, including different normalisation techniques
- ✨ Explainability with *SHAP* for TabICL models (support for other models will follow)

Mother provides methods for each of these steps in the form of sklearn transformer objects. By that, all methods are designed to be easily accessible and usable in a modular way. The methods can be combined to ML workflows with [sklearn pipelines, column transformers, and feature unions](https://scikit-learn.org/dev/modules/compose.html).

All methods can be used as sklearn `transformer` or `estimator`. Combination with other methods, or own methods and models (e.g. using mother preprocessing with other model) is therefore straightforward. To be as compatible as possible, every transformer can be constructed using a dictionary containing the required parameters. However, to provide some convenience to the users, a settings class [MotherSettings](https://github.com/Bayer-Group/MotherML/blob/main/src/mother/settings.py) is provided. This class can be used to store all relevant settings for your ML project.

📖 **Documentation:** [bayer-group.github.io/MotherML](https://bayer-group.github.io/MotherML/)

## Why Mother?

Mother keeps the parts of a molecular ML workflow connected without requiring you to leave the scikit-learn ecosystem.

- **Tune an entire workflow from one place.** Mother model wrappers define their own Optuna search spaces, and `PipelineWithHyperparameterRooting`, `ColumnTransformerWithHyperparameterRooting`, and `FeatureUnionWithHyperparameterRooting` collect them across nested steps using familiar `step__parameter` names. You can therefore tune preprocessing, feature selection, and the final estimator together while retaining scikit-learn composition.
- **Exchange compatible transformers and estimators.** Preprocessing, molecular feature generation, feature selection, cross-validation grouping, and models follow scikit-learn's estimator and transformer interfaces. Mother components work in `Pipeline`, `ColumnTransformer`, and `FeatureUnion`, and can be combined with your own scikit-learn components.
- **Use consistent, analysis-ready outputs.** Components preserve pandas-friendly tabular data where appropriate. `predict_uncertainty(...)` exposes a common prediction and uncertainty schema across model backends, while `mother_cv(...)` returns fold-level predictions together with evaluation metadata for straightforward comparison and downstream analysis.
- **Evaluate chemical models more realistically.** Chemistry-aware grouping, including Tanimoto-similarity and Murcko-scaffold groups, makes it practical to use group-aware splits that better test generalisation to dissimilar compounds.
- **Choose models without rewriting the workflow.** The model registry discovers integrated model wrappers and presents a common interface for CatBoost (including the CatBoost ranker), random forest, lasso, TabPFN, TabICL, NVIDIA Kumo, NODE and TabM (when their extras are installed), and compatible custom models.
- **Make workflows reproducible and configurable.** `MotherSettings` keeps input, preprocessing, feature generation, cross-validation, model, and tuning configuration in one validated object that can be loaded from or written to YAML.

## Install

Mother supports Python 3.12 to 3.14.

```bash
uv add mother-ml
# or
pip install mother-ml
```

> [!CAUTION]
> There is also a different `mother` package on PyPI. Be sure to install `mother-ml`.

> [!NOTE]
> On a minimal Linux system (a container or a bare cloud image, for example), RDKit's drawing module and the CheMeleon
> backend need the system libraries `libXrender` and `libXext`. If you see `ImportError: libXrender.so.1: cannot open
> shared object file` or the same error for `libXext.so.6`, install both with your package manager, for example
> `sudo apt-get install libxrender1 libxext6` on Debian or Ubuntu, or `sudo dnf install libXrender libXext` on Fedora and
> Amazon Linux. The report functions in `mother.cv.report` and the CheMeleon fingerprints (`chemprop` extra) import them.

### Optional Features and Extras

To keep the package size small, some dependencies are added as optional extras. The extras are grouped below by what they enable.

**Models**

| Extra | Enables | Key Packages | Notes |
|-------|---------|--------------|-------|
| `tabpfn` | TabPFN models, and EpICL (`epicl_uncertainty=True`) | tabpfn, epicl, torch | Tabular foundation model; downloads a checkpoint on first use |
| `tabicl` | TabICL models, SHAP explainability and EpICL (`epicl_uncertainty=True`) | tabicl[shap], epicl, torch, matplotlib | Tabular foundation model; downloads a checkpoint on first use |
| `kumo` | NVIDIA Kumo Tabular models, and EpICL (`epicl_uncertainty=True`) | structured-data-models, epicl, torch | In-context tabular FM; downloads weights from Hugging Face on first use. EpICL adds a knowledge/data split and batch acquisition (weights under OpenMDW-1.1, downloaded on first use) |
| `node` | NODE neural networks with uncertainty heads | skorch, zuko, torch | Neural oblivious decision ensembles |
| `tabm` | TabM regression and classification | torch, skorch | Neural ensembles trained with mini-batches |

CatBoost, random forest and lasso need no extra.

**Molecular feature generation**

| Extra | Enables | Key Packages | Notes |
|-------|---------|--------------|-------|
| `chemprop` | CheMeleon embeddings (`CheMeleonFingerprintFactory`) | chemprop | Pretrained graph neural network; downloads the checkpoint on first use |
| `atom_jepa` | Atom-JEPA embeddings (`AtomJEPAFingerprintFactory`) | atom-jepa[rdkit], torch | Pretrained 3D structure encoder that builds a conformer for each molecule; loads a checkpoint on first use |

**Visualisation, reporting and chemical-space analysis**

| Extra | Enables | Key Packages | Notes |
|-------|---------|--------------|-------|
| `report` | Plots, cluster reports and Optuna QC | matplotlib, seaborn, plotly, umap-learn, igraph, leidenalg | Visualisation and reporting tools |
| `clustering` | K-medoids compound clustering | kmedoids | Needed for `KMedoidsGroupingFromMols` |

**Other data types**

| Extra | Enables | Key Packages | Notes |
|-------|---------|--------------|-------|
| `rna` | Gene expression (transcriptomics) preprocessing | anndata, scanpy | Needed for `mother.ml.rna` |

**Building block**

| Extra | Enables | Key Packages | Notes |
|-------|---------|--------------|-------|
| `torch` | PyTorch on its own, for your own neural-network code. Also enables early stopping in Optuna (`MotherTuner(early_stopping_optuna=True)`) | torch | **Adds several GB to the environment!** The `tabpfn`, `tabicl`, `kumo`, `node`, `tabm` and `atom_jepa` extras already include it |

The extras that pull in torch (`tabpfn`, `tabicl`, `kumo`, `node`, `tabm`, `atom_jepa` and `torch`) add several GB to the environment.
`uv sync --all-extras` installs every extra when you develop Mother itself.

#### Installation Examples

**Using pip:**

```bash
# Install with report generation support
pip install 'mother-ml[report]'

# Install with TabICL support (includes torch)
pip install 'mother-ml[tabicl]'

# Install the pretrained molecular embeddings CheMeleon and Atom-JEPA
pip install 'mother-ml[chemprop,atom_jepa]'

# Install multiple extras
pip install 'mother-ml[report,tabpfn,tabicl,node]'
```

**Using uv:**

```bash
# Install with specific extras
uv add mother-ml --extra report --extra tabicl --extra node
```

## Usage

A basic example can be found in the [example regression notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/02_regression/01_basic_regression.ipynb). Other
examples are in the [examples folder](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks) (see [Examples](#examples) below).

### 🔬 SMILES preprocessing and mol-object generation

SMILES preprocessing is done with the `StandardizerTransformer` class. The class is used to preprocess SMILES strings to construct a pipeline from SMILES to rdkit mol-objects with:

```python
import pandas as pd
from sklearn import pipeline as sklearn_pipeline
from mother.preprocessing.core import SmilesToMolTransformer, StandardizerTransformer

structure_data = pd.DataFrame(
    {
        "smiles": [
            "CCO",
            "CCN",
            "c1ccccc1",
            "CC(=O)O",
            "CC(C)O",
            "CCCC",
        ]
    }
)

preprocessor: sklearn_pipeline.Pipeline = sklearn_pipeline.Pipeline(
    [
        (
            "smiles_standardizer",
            StandardizerTransformer(
                flags=["STANDARDIZE", "DESALT", "NEUTRALIZE"],
                smiles_col="smiles",
            ),
        ),
        ("smiles_to_mol", SmilesToMolTransformer(molecule_col="Molecule")),
        # Add other column transformations here if needed
    ],
    memory=None,
).set_output(transform="pandas")

mol_data: pd.DataFrame = preprocessor.fit_transform(structure_data)

```

Customise by changing the `flags` attribute. All available flags are described in the [standardisation docs](https://bayer-group.github.io/MotherML/standardization/).

### 💾 Feature Generation

Mother provides three kinds of feature generators. All of them are scikit-learn transformers that take RDKit `Mol` objects, so they can be combined freely:

| Kind | Classes | Output | Extra |
|------|---------|--------|-------|
| RDKit fingerprints and descriptors | `MorganFingerprints`, `MaccsFingerprints`, `AtomPairFingerprints`, `RDKitFingerprints`, `TopologicalTorsionFingerprints`, `FingerprintsGeneric`, `ChemicalDescriptors` | Bit or count vectors and physico-chemical descriptors | none |
| **CheMeleon** | `CheMeleonFingerprintFactory`, `CheMeleonFingerprintTransformer` | 2048 learned values per molecule from a pretrained graph neural network | `chemprop` |
| **Atom-JEPA** | `AtomJEPAFingerprintFactory`, `AtomJEPAFingerprintTransformer` | 256 learned values per molecule from a pretrained 3D structure encoder | `atom_jepa` |

#### RDKit fingerprints and descriptors

Among the RDKit-based generators are `MaccsFingerprints`, `MorganFingerprints`, and `ChemicalDescriptors`:

```python
from sklearn import pipeline as sklearn_pipeline
from mother.feature_generation.core import (
    ChemicalDescriptors,
    MaccsFingerprints,
    MorganFingerprints,
)

feature_generator = sklearn_pipeline.FeatureUnion(
    transformer_list=[
        ("maccs", MaccsFingerprints()),
        ("morgan", MorganFingerprints()),
        ("desc", ChemicalDescriptors()),
    ],
).set_output(transform="pandas")

features: pd.DataFrame = feature_generator.fit_transform(mol_data["Molecule"])

```

The `FeatureUnion` class is used to combine the feature generators. Each feature generator can be configured.
Count fingerprints are the default for `MorganFingerprints`, `AtomPairFingerprints`, `RDKitFingerprints`, `TopologicalTorsionFingerprints`, and `FingerprintsGeneric`. Set `use_counts=False` for bit vectors. Each convenience class forwards its RDKit generator options (`includeChirality` is also accepted as `include_chirality`).

The same fingerprint types (`RDKitFP`, `MorganFP`, `AtomPairFP`, `TopologicalTorsionFP`) are available through `FingerprintsGeneric`:

```python
from mother.feature_generation import FingerprintsGeneric

atom_pairs = FingerprintsGeneric(fp_type="AtomPairFP", parameters={"fpSize": 2048})
atom_pair_features = atom_pairs.fit_transform(mol_data["Molecule"])
```

#### Pretrained embeddings: CheMeleon and Atom-JEPA

**CheMeleon** and **Atom-JEPA** are pretrained models that turn each molecule into a vector of learned values. They are used exactly like the fingerprint classes above, and each comes as a factory and a transformer that share the same settings.

- **CheMeleon** (`chemprop` extra) is a message-passing graph neural network. It reads the molecular graph and returns 2048 numeric columns.
- **Atom-JEPA** (`atom_jepa` extra) is a pretrained 3D structure encoder. It builds a conformer for each molecule, so its input is the 3D geometry and not only the molecular graph. The default `"bio"` checkpoint is the structure encoder continued with PCBA bioassay supervision. The default output is 256 numeric columns, averaged over the 8 encoder blocks.

```py
import mother.feature_generation as fg

# CheMeleon: 2048 numeric columns
chemeleon = fg.CheMeleonFingerprintFactory().get_fingerprint_generator()
chemeleon_features = chemeleon.fit_transform(mol_data["Molecule"])

# Atom-JEPA: 256 numeric columns from the Bio checkpoint
atom_jepa = fg.AtomJEPAFingerprintFactory().get_fingerprint_generator()
atom_jepa_features = atom_jepa.fit_transform(mol_data["Molecule"])
```

Molecules that cannot be featurised become `NaN` rows, so drop or impute them before fitting a model that needs complete input. Both can be combined with the RDKit generators in a `FeatureUnion`, for example Morgan counts next to Atom-JEPA embeddings:

```py
from sklearn.pipeline import FeatureUnion

features = FeatureUnion(
    [
        ("morgan", fg.MorganFingerprints(radius=2, fpSize=2048)),
        ("atom_jepa", fg.AtomJEPAFingerprintFactory().get_fingerprint_generator()),
    ]
).fit_transform(mol_data["Molecule"])
```

The [feature generation docs](https://bayer-group.github.io/MotherML/feature_generation/#pretrained-molecular-embeddings) describe the settings, the output layout and the handling of failed molecules. The notebooks
[CheMeleon fingerprints](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/04_chemeleon_fingerprints.ipynb),
[Atom-JEPA fingerprints](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/05_atom_jepa_fingerprints.ipynb) and
[ECFP, CheMeleon, Atom-JEPA and Monroe embeddings on BBBP](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/06_monroe_embeddings.ipynb)
show them in use.

### 📈 Grouping and Cross-Validation

For cross-validation, or test-set selection based on chemical similarity, mother provides transformer classes for
generating groups, for example `TanimotoGroupingFromMols`:

```python
import mother.cv as cv_module

groups_engine = cv_module.TanimotoGroupingFromMols(similarity_threshold=0.3)

groups: pd.DataFrame = groups_engine.set_output(transform="pandas").fit_transform(mol_data["Molecule"])

```

These groups can be used, e.g. in the `GroupKFold` class from the `sklearn.model_selection` module:

```python
from sklearn.model_selection import GroupKFold

cv = GroupKFold(n_splits=3)
```

Other grouping strategies:

| Class | Groups molecules by | Typical use |
|-------|---------------------|-------------|
| `TanimotoGroupingFromMols` | Tanimoto similarity clusters (sphere exclusion) | Default for testing generalisation to dissimilar compounds |
| `MurckoScaffoldGroupingFromMols` | Bemis-Murcko scaffold | Testing generalisation to new scaffolds |
| `TimeSeriesGrouping` | Time / date column | Prospective validation (train on the past, test on the future) |
| `HdbscanGroupingFromMols`, `KMedoidsGroupingFromMols` (in `mother.cv.core`) | Density- or medoid-based clusters | Alternative cluster-based splits; k-medoids needs the `clustering` extra |
| `DefaultGrouping` | No grouping (one group per row) | Random splits |

### 💻 Model Training

The standard model setup of Mother consists of a `feature selection`, and a classification- or regression
model. Both are based on `Catboost`. The standard setup for a regression task would be:

```python
import mother.pipeline_utils as mother_takes_care
from mother import ml

model_settings = {
    "feature_selection_flags": ["DROP_CORRELATED", "DROP_CONSTANT", "DROP_DUPLICATES"],
    "correlation_threshold": 0.9,
    "categorical_features": [],
    "feature_selection_type": "catboost",
    "model_type": "regression",
    "target_type": "single_target",
}
pipeline_settings = {
    "remainder": "drop",
    "verbose_feature_names_out": False,
}

model = ml.PipelineWithHyperparameterRooting(
    [
        (
            "feature_selector",
            mother_takes_care.get_feature_selection_pipeline(
                settings=model_settings,
                pipeline_settings=pipeline_settings,
                data=features,
                cv=cv,
            ).set_output(transform="pandas"),
        ),
        (
            "ml_model",
            ml.CatboostRegressorMother(
                target_type="single_target",
                logging_level="Silent",
                random_seed=42,
                iterations=10,
            ),
        ),
    ]
)

targets = pd.Series([0.2, 0.4, 0.7, 1.1, 1.5, 2.0], name="target")
model.fit(features, targets)
```

Here, we use the extended sklearn pipeline `PipelineWithHyperparameterRooting` for some additional methods for hyperparameter
tuning.

With `DROP_UNIMPORTANT` in `feature_selection_flags`, unimportant features are dropped by an importance threshold
(`feature_selection_type` is `"catboost"` or `"permutation"`). Optuna tunes that threshold. Pass `use_boruta=True` to
select with Boruta instead. Boruta then decides how many features to keep, so the threshold and
`feature_selection_max_features` are not used and the selection step is not re-tuned.

`use_boruta=True` uses Greedy Boruta (`MotherGreedyBorutaPy`), because `greedy_boruta` defaults to `True`. It still
compares each feature with shuffled shadow copies, but confirms a feature as soon as it beats the best shadow once and
runs a fixed number of iterations taken from `alpha` and the number of features (9 for 20 features), instead of up to
100. There are no tentative features. It keeps the relevant features and also lets some noise features through. That is
usually enough: the downstream model still weights the remaining features, and the selection is much faster.

`use_boruta=True, greedy_boruta=False` uses standard Boruta (`MotherBorutaPy`). It confirms or rejects each feature
with a statistical test over up to 100 iterations and rejects noise features reliably. Use it when the selected
features themselves are interpreted or reported. `greedy_boruta` has no effect when `use_boruta` is `False`.

```python
mother_takes_care.get_feature_selection_pipeline(
    settings=model_settings,
    pipeline_settings=pipeline_settings,
    data=features,
    cv=cv,
    use_boruta=True,  # Greedy Boruta; pass greedy_boruta=False for standard Boruta
)
```

The comparison is in the
[Boruta notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/02_boruta_feature_selection.ipynb).

Without feature selection, this is simplified:

```python
model = ml.CatboostRegressorMother(target_type="single_target", logging_level="Silent")
```

Any other sklearn model, or own model can be used instead of `CatboostRegressorMother`. An example, on how a custom
preprocessing step is added to the model, can be found in the
[example notebook on custom preprocessing](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/01_basics/03_custom_preprocessing.ipynb).

#### Available models

| Algorithm key | Model class | Unique selling points | Extra |
|---------------|-------------|-----------------------|-------|
| `catboost` | `CatboostRegressorMother` | Strong, fast default for tabular and fingerprint data; handles categorical features and missing values natively; multi-target regression with missing labels (`MultiRMSEWithMissingValues`); knowledge uncertainty from virtual ensembles, plus data uncertainty with `data_uncertainty=True` | — |
| `catboost` | `CatboostClassifierMother` | Binary, multiclass and multi-label classification; tunes Logloss against Focal loss for imbalanced data; balanced class weights by default; knowledge and data uncertainty from the entropy of the virtual ensemble, per label for multi-label | — |
| `catboost` | `CatboostGaussianProcessRegressorMother` | Gaussian-process-like knowledge uncertainty from an ensemble of posterior samples ([Ustimenko et al.](https://arxiv.org/abs/2206.05608)); scales to large datasets and many or mixed features where an exact Gaussian process becomes impractical | — |
| `catboost` | `CatboostRankerMother` | CatBoost ranker (`CatBoostRanker`) for learning-to-rank within groups (e.g. series or assays) with YetiRank, PairLogit and other ranking losses; returns ranks and uncertainty; useful when only the order matters or measurements are not comparable across groups | — |
| `randomforest` | `RandomForestRegressorMother` | Robust baseline that needs little tuning; quantile regression forest, so it predicts arbitrary quantiles and prediction intervals without assuming a distribution | — |
| `randomforest` | `RandomForestClassifierMother` | Robust, low-variance classification baseline with balanced class weights; hard to overfit on small datasets; knowledge and data uncertainty from the entropy of the trees | — |
| `lasso` | `LassoRegressorMother`, `LassoClassifierMother` | Sparse linear models: fast, interpretable coefficients and built-in feature selection; good baseline for small datasets with many features (e.g. gene expression) | — |
| `tabpfn` | `TabPFNRegressorMother`, `TabPFNClassifierMother` | Pretrained tabular foundation model: strong accuracy on small datasets (up to about 10,000 samples) with little or no tuning; regression uncertainty from predicted quantiles (`return_quantiles=True` still returns them); `epicl_uncertainty=True` keeps those quantiles and adds EpICL's predictive mean (`mean_predictions`), knowledge/data split and `acquisition_batch`; embeddings via `TabPFNEmbeddingTransformer` | `tabpfn` |
| `tabicl` | `TabICLRegressorMother`, `TabICLClassifierMother` | Pretrained in-context-learning foundation model that scales to larger tables than TabPFN; SHAP explanations via `explain` and `plot_shap`; regression uncertainty from predicted quantiles (`return_quantiles=True` still returns them); `epicl_uncertainty=True` keeps those quantiles and adds EpICL's predictive mean (`mean_predictions`), knowledge/data split and `acquisition_batch`; embeddings via `TabICLEmbeddingTransformer` | `tabicl` |
| `kumo` | `KumoRegressorMother`, `KumoClassifierMother` | NVIDIA Kumo Tabular pretrained ICL model (`sdm.models.KumoTabular`); mean prediction (Kumo's standard point output) and IQR uncertainty from 999 quantiles by default, with `return_quantiles=True` still returning that matrix; `epicl_uncertainty=True` adds the EpICL copula and fills `mean_predictions` and the knowledge/data split, the way CatBoost's `data_uncertainty=True` chooses `RMSEWithUncertainty` instead of quantile loss. Mother default size is `small`; embeddings via `KumoEmbeddingTransformer` (plain Kumo, or the EpICL regressor with `shared_trunk=True`) | `kumo` |
| `node` | `NODERegressor`, `NODEClassifier` | Differentiable decision-tree ensembles (neural oblivious decision ensembles); full predictive distributions with normalising-flow heads; data and knowledge uncertainty via MC dropout (BALD or BALSA-EMD); multi-target, categorical features and learned embeddings | `node` |
| `tabm` | `TabMRegressorMother`, `TabMClassifierMother` | Batch-trained neural ensemble (TabM via skorch); categorical columns; regression uncertainty from member spread and classification uncertainty from an entropy split | `tabm` |

The model registry lists what is available in your environment and returns model classes by algorithm and task:

```python
from mother import ml

print(ml.get_available_algorithms())

regressor_class = ml.get_model_class_by_algorithm_and_type("catboost", "regression")
```

Own models can be registered with the `@ml.register_model` decorator; see the
[models documentation](https://bayer-group.github.io/MotherML/mother/models/).

### 🎯 Uncertainty

Models that estimate uncertainty implement `predict_uncertainty(X)`. It returns one table with the index of `X` and the
same column names for every backend, so a model can be swapped without changing the code around it.

```python
uncertainty_model = ml.CatboostRegressorMother(
    target_type="single_target",
    data_uncertainty=True,
    logging_level="Silent",
    iterations=100,
)
uncertainty_model.fit(features, targets)
uncertainty = uncertainty_model.predict_uncertainty(features)
print(uncertainty.columns.tolist())
# ['pred', 'mean_predictions', 'knowledge_uncertainty', 'data_uncertainty', 'total_uncertainty']
```

`data_uncertainty=True` trains CatBoost with `RMSEWithUncertainty`, which adds the data and total uncertainty. Without
it CatBoost reports the knowledge uncertainty only, taken from virtual ensembles, and leaves the other two empty.

#### Columns

| Column | Regressors | Classifiers |
|--------|------------|-------------|
| `pred` | Point prediction, the same values as `predict()` | Predicted class |
| `mean_predictions` | Mean of the distribution the uncertainty comes from, reported only when it differs from `pred` (for example CatBoost virtual ensembles and NODE samples), see the table below | Never reported |
| `proba_<i>` | — | Probability of class `i` in `classes_` |
| `knowledge_uncertainty` | Epistemic: lack of similar training data | Entropy of the mean prediction minus the mean entropy of the members |
| `data_uncertainty` | Aleatoric: noise in the labels | Mean entropy of the members |
| `total_uncertainty` | Knowledge and data uncertainty together | Entropy of the mean prediction |

Classifier uncertainties are entropies in nats. A column a model does not estimate is left empty, and the column is
still there. For several targets every column gets the prefix `target_<idx>_`, for example `target_0_pred` and
`target_1_total_uncertainty`.

#### What each model provides

Every model fills `pred`. The table lists the columns it fills in addition.

| Model | Source of the uncertainty | Also filled |
|-------|---------------------------|-------------|
| `CatboostRegressorMother` | Virtual ensembles | `mean_predictions`, `knowledge_uncertainty`; with `data_uncertainty=True` also `data_uncertainty` and `total_uncertainty` |
| `CatboostGaussianProcessRegressorMother` | Ensemble of posterior samples | `knowledge_uncertainty` |
| `RandomForestRegressorMother`, `TabPFNRegressorMother`, `TabICLRegressorMother` | Predicted quantiles | `total_uncertainty`, the interquartile range. They predict quantiles instead of a mean and a standard deviation, so `mean_predictions` stays empty |
| `LassoRegressorMother(uncertainty=True)` | Bayesian ARD regression | `knowledge_uncertainty`, `data_uncertainty`, `total_uncertainty`; `mean_predictions` stays empty because `pred` already is the posterior mean |
| `NODERegressor` | MC dropout or a normalising-flow head | Depends on the head, see the [interface documentation][interface] |
| `CatboostClassifierMother`, `RandomForestClassifierMother`, `NODEClassifier` | Entropy of the virtual ensemble, the trees or the MC dropout samples | `proba_<i>` and all three uncertainty columns |
| `LassoClassifierMother`, `TabPFNClassifierMother`, `TabICLClassifierMother` | Entropy of `predict_proba` | `proba_<i>` and `total_uncertainty` |

`LassoRegressorMother` estimates no uncertainty unless `uncertainty=True` is set. Random Forest, TabPFN and TabICL
also return the quantiles themselves with `return_quantiles=True`; pass `quantiles=[...]` to choose them.

#### Uncertainty for optimization

For active learning and Bayesian optimization, `predict_uncertainty(X, uncertainty_for_opt=True)` returns one score per
row as a one-dimensional float numpy array of shape `(n_samples,)`, in the row order of `X`:

```python
scores = uncertainty_model.predict_uncertainty(features, uncertainty_for_opt=True)
print(scores.shape)
```

The score is `knowledge_uncertainty` where the model can separate it and `total_uncertainty` otherwise. For several
targets it is the maximum over the targets. A model without any uncertainty estimate, such as
`LassoRegressorMother(uncertainty=False)`, raises `NotImplementedError`, so an optimization loop fails visibly instead
of receiving an unusable table. `mother_cv` rejects the flag because the array holds no predictions, and it aligns the
`proba_<i>` columns of every fold to the classes of the full target.

The full column layout, the NODE exceptions and the migration notes are in the
[prediction and uncertainty interface][interface] documentation. A walk-through with runnable examples for regression,
classification and several targets is in the
[uncertainty interface notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/01_basics/06_predict_predict_uncertainty_interface.ipynb).

[interface]: https://github.com/Bayer-Group/MotherML/blob/main/docs/mother/models.md#prediction-and-uncertainty-interface

### Cross-validation

Having used any sklearn `pipeline`, or sklearn `estimator` or `transformer` classes, we can use the sklearn
methods for e.g. cross-validation (`cross_validate`):

```python
from sklearn.model_selection import cross_validate

cross_validate(model, features, targets, groups=groups.values.ravel(), cv=cv, n_jobs=1)
```

A more convenient method is provided by mother. It returns the out-of-fold predictions, and the uncertainties if the model
supports them, together with the fold and group of each row:

```python
import mother.pipeline_utils as mother_takes_care

mother_takes_care.mother_cv(
    estimator=model,
    X=features,
    y=targets,
    groups=groups,
    cv=cv,
)
```

With `return_estimators=True`, mother_cv can provide all *k* fitted estimators from k-fold cross validation.

```python
import mother.pipeline_utils as mother_takes_care

cv_results, estimator_dict = mother_takes_care.mother_cv(
    estimator=model,
    X=features,
    y=targets,
    groups=groups,
    cv=cv,
    return_estimators=True,
)
```

If the base estimator model is a classifier, returned fitted estimators can be combined as a *CV Ensemble Classifier* in mother.
The ensemble model can be used for predictions, i.e. with `predict_uncertainty()`:

```python
from sklearn.model_selection import StratifiedKFold

from mother.ml.ensembles.cvEnsemble import EnsembleAverageUncertaintyClassifier

classifier = ml.CatboostClassifierMother(target_type="single_target", logging_level="Silent", iterations=100)
classes = pd.Series([0, 1, 0, 1, 0, 1], name="class")
_, classifier_dict = mother_takes_care.mother_cv(
    estimator=classifier,
    X=features,
    y=classes,
    groups=groups,
    cv=cv,
    return_estimators=True,
)

ensemble = EnsembleAverageUncertaintyClassifier(estimators=classifier_dict["estimators"])
ensemble_prediction = ensemble.predict_uncertainty(X=features)
```

### 🚴 Hyperparameter Optimization

The Mother object `MotherTuner` uses optuna to optimize hyperparameters:

```python
import mother.optimization as opt

tuner = opt.MotherTuner(
    scorer="r2",
    n_trials_optuna=2,
    n_threads_optuna=1,
)

model_tuned = tuner.optimize(
    model,
    features,
    targets,
    cv,
    groups=groups.values.ravel(),
)
```

The function `model.get_hyperparameter_space` returns the hyperparameter space for the model. It is implemented for all
Mother models and is collected automatically through `PipelineWithHyperparameterRooting` and the other
`*WithHyperparameterRooting` classes.

For examples, on how to customize the hyperparameter optimization, or define hyperparameters for your own
models, see the [example notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/01_custom_hyperparameter_optimization.ipynb).

CatBoost and NODE add optional search-space branches and enqueued starting configurations. The first trials are
kept inside the data-dependent tree-size bounds, including inside nested cross-validation. See
[Tuning CatBoost models](https://github.com/Bayer-Group/MotherML/blob/main/docs/mother/models.md#tuning-catboost-models)
and the
[CatBoost search-space notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/09_catboost_search_space_settings.ipynb).

### ✨ Explainability

TabICL models provide SHAP values directly (with the `tabicl` extra):

```python
import numpy as np
import pandas as pd
from mother.ml.models.m_tabicl import TabICLRegressorMother

rng = np.random.default_rng(42)
features = pd.DataFrame(rng.normal(size=(60, 4)), columns=[f"feature_{i}" for i in range(4)])
targets = pd.Series(2 * features["feature_0"] + rng.normal(scale=0.1, size=60), name="target")

tabicl_model = TabICLRegressorMother().fit(features, targets)
tabicl_model.explain(features.iloc[:5])
tabicl_model.plot_shap(kind="beeswarm")
```

### 🌀 Handling Gene expression data from transcriptomics experiments including different normalisation techniques

The RNA processing pipeline is implemented in the RNA class, which incorporates various preprocessing steps tailored for RNA sequencing data. All RNA code can be found in the rna.py file and needs the `rna` extra.

The pipeline includes normalization, feature selection, and discretization, utilizing the power of the scikit-learn framework. The normalization methods available are "Scanpy," "UQ," "CUF," and "CPM.". You can customise the pipeline to your needs, or try different normalisation
methods and bin sizes in hyper-parameter tuning. The pipeline can be fitted and re-applied to avoid data-leakage during the normalisation.

Here's how to set up and use the RNA processing pipeline:

```python
from mother.ml.rna import RNA
import numpy as np
import pandas as pd

rna_model = RNA(
    n_features=3,  # Number of features (=genes) to keep for the prediction.
    n_bins=20,  # Number of bins to use for the discretisation of the target variable.
    normalisation_method="UQ",  # Which normalisation to use
)

rng = np.random.default_rng(42)
rna_data_train = pd.DataFrame(
    rng.integers(0, 200, size=(20, 8)),
    columns=[f"gene_{i}" for i in range(8)],
)
rna_data_test = pd.DataFrame(
    rng.integers(0, 200, size=(5, 8)),
    columns=rna_data_train.columns,
)
y_train = (rna_data_train["gene_0"] > 100).astype(int).rename("class")

# Fit the pipeline to your RNA sequencing data
transformed_train_data: pd.DataFrame = rna_model.fit_transform(rna_data_train, y_train)
transformed_test_data: pd.DataFrame = rna_model.transform(rna_data_test)

```

A complete walkthrough of the RNA functionality is found in the [example notebook](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/03_rna_preprocessing.ipynb).

## Examples

The [example notebooks](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks) are grouped by topic:

| Folder | Topics |
|--------|--------|
| [`01_basics`](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks/01_basics) | Framework overview, configuration with `MotherSettings`, custom preprocessing, compound clustering, the prediction and uncertainty interface |
| [`02_regression`](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks/02_regression) | CatBoost and random forest regression, regression with uncertainty, multi-task models, TabICL |
| [`03_classification`](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks/03_classification) | Lasso, binary classification with uncertainty, ordinal classification, TabICL |
| [`04_feature_engineering`](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks/04_feature_engineering) | Feature selection, Boruta, RNA preprocessing, CheMeleon and Atom-JEPA fingerprints, and a comparison of ECFP, CheMeleon, Atom-JEPA and Monroe embeddings |
| [`05_advanced`](https://github.com/Bayer-Group/MotherML/tree/main/examples/notebooks/05_advanced) | Custom hyperparameter optimisation, TabPFN, learning-to-rank with the CatBoost ranker, NODE, CheMeleon with CatBoost, TabICL embeddings, Kumo and EpICL (uncertainty and batch selection), TabM |

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/Bayer-Group/MotherML/blob/main/CONTRIBUTING.md) for the
pull-request workflow and the [development docs](https://bayer-group.github.io/MotherML/development/dev/) for setting up the
environment, running the tests and the conventional-commit messages used for automatic releases.

## Acknowledgements

Thank you to the following contributors:

- Thomas Wolf
- Lukas Hebing
- Kai Sommer
- Yunhee Jeong
- Agata Zieba

and [all the others](https://github.com/Bayer-Group/MotherML/blob/main/pyproject.toml).
