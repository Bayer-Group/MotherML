# Mother Tutorial Notebooks

Welcome to the comprehensive tutorial collection for the Mother machine learning framework!
These notebooks provide hands-on guidance for molecular property prediction, cheminformatics, and advanced ML techniques.

## 🎯 Learning Path

### For Beginners: Start Here
If you're new to the Mother framework, follow this recommended learning sequence:

1. **📚 Framework Basics** → `01_basics/01_mother_framework_overview.ipynb`
2. **⚙️ Configuration** → `01_basics/02_configuration_settings.ipynb`
3. **🔬 Simple Regression** → `02_regression/01_basic_regression.ipynb`
4. **🎯 Binary Classification** → `03_classification/02_binary_classification_uncertainty.ipynb`

### For Intermediate Users
Once comfortable with basics, explore specialized techniques:

5. **🏗️ Custom Preprocessing** → `01_basics/03_custom_preprocessing.ipynb`
6. **🌲 Random Forest Models** → `02_regression/02_random_forest_regression.ipynb`
7. **📊 Feature Selection** → `04_feature_engineering/01_feature_selection.ipynb`
8. **🎲 Uncertainty Quantification** → `02_regression/03_regression_with_uncertainty.ipynb`
9. **🔌 Prediction and Uncertainty Interface** → `01_basics/06_predict_predict_uncertainty_interface.ipynb`

### For Advanced Users
Dive into sophisticated methods and specialized algorithms:

10. **🔧 Hyperparameter Optimization** → `05_advanced/01_custom_hyperparameter_optimization.ipynb`
11. **🧬 TabPFN Integration** → `05_advanced/02_tabpfn_integration.ipynb`
12. **📈 Ordinal Classification** → `03_classification/03_ordinal_classification.ipynb`
13. **🧪 Multi-task Learning** → `02_regression/04_multitask_random_forest.ipynb`
14. **🌳 NODE** → `05_advanced/05_NODE.ipynb`
15. **🧬 CheMeleon Fingerprints** → `05_advanced/06_chemeleon.ipynb`
16. **📊 TabICL Embeddings** → `05_advanced/07_tabicl_embedding_transformer.ipynb`
17. **🎛️ CatBoost Search-Space Settings** → `05_advanced/09_catboost_search_space_settings.ipynb`
18. **🔮 Kumo and EpICL: Uncertainty and Batch Selection** → `05_advanced/11_kumo_epicl_uncertainty_and_batch_selection.ipynb`
19. **⚛️ Atom-JEPA and Monroe Embeddings** → `04_feature_engineering/05_atom_jepa_fingerprints.ipynb`, `04_feature_engineering/06_monroe_embeddings.ipynb`

## 🧰 Requirements

Most notebooks run with the base installation (`pip install mother-ml`, or `uv sync` from the repository root). Some
notebooks need an optional extra. Install it with `uv sync --extra <name>` from the repository root, or with
`pip install 'mother-ml[<name>]'`, and select the repository's `.venv` as the notebook kernel. The extras that pull in
torch add several GB to the environment. See the [main README](../../README.md#install) for all extras.

| Notebooks | Extra |
|-----------|-------|
| `05_tabicl_regression`, `04_tabicl_classification`, `07_tabicl_embedding_transformer` | `tabicl` |
| `02_tabpfn_integration`, `03_uncertainty_prediction_tabpfn` | `tabpfn` |
| `11_kumo_epicl_uncertainty_and_batch_selection` | `kumo`, plus `tabicl` and `tabpfn` for the model comparison |
| `05_NODE` | `node`, plus `report` for the plots |
| `10_tabm_skorch_integration` | `tabm` |
| `04_chemeleon_fingerprints`, `06_chemeleon` | `chemprop` (`06_chemeleon` also uses `report`) |
| `05_atom_jepa_fingerprints` | `atom_jepa` |
| `03_rna_preprocessing` | `rna` |
| `05_compound_clustering` | `clustering` |
| `06_monroe_embeddings` | A separate environment with Monroe installed, see the first section of the notebook |

Notebooks that plot need the `report` extra. On a minimal Linux system, `mother.cv.report` and the CheMeleon
fingerprints also need the system libraries `libXrender` and `libXext`. Install both with
`sudo apt-get install libxrender1 libxext6` on Debian or Ubuntu, or `sudo dnf install libXrender libXext` on Fedora and
Amazon Linux. See the [main README](../../README.md#install) for details.

## 📂 Tutorial Categories

### 01_basics/ - Framework Fundamentals 🏗️
**Start here if you're new to Mother!**

| Notebook | Description | Difficulty | Duration |
|----------|-------------|------------|----------|
| `01_mother_framework_overview.ipynb` | Core concepts, algorithms, model registration | 🟢 Beginner | 15 min |
| `02_configuration_settings.ipynb` | Configuration system and customization | 🟢 Beginner | 10 min |
| `03_custom_preprocessing.ipynb` | Custom preprocessing pipelines | 🟡 Intermediate | 20 min |
| `04_pipeline_with_settings.ipynb` | Complete ML pipelines with configs | 🟡 Intermediate | 25 min |
| `05_compound_clustering.ipynb` | Molecular clustering and scaffold analysis | 🟡 Intermediate | 20 min |
| `06_predict_predict_uncertainty_interface.ipynb` | How `predict()` and `predict_uncertainty()` work across estimators: the shared uncertainty columns, which model fills which, and swapping models without changing code | 🟡 Intermediate | 15 min |

### 02_regression/ - Continuous Property Prediction 📈
**Learn to predict molecular properties like solubility, logP, etc.**

| Notebook | Description | Difficulty | Duration |
|----------|-------------|------------|----------|
| `01_basic_regression.ipynb` | Standard regression workflow | 🟢 Beginner | 20 min |
| `02_random_forest_regression.ipynb` | Random Forest for molecular properties | 🟡 Intermediate | 15 min |
| `03_regression_with_uncertainty.ipynb` | Uncertainty: GP CatBoost, virtual ensembles, RMSEWithUncertainty, MultiQuantile, bootstrap | 🔴 Advanced | 90 min |
| `04_multitask_random_forest.ipynb` | Multi-task learning with Random Forest | 🔴 Advanced | 30 min |
| `05_tabicl_regression.ipynb` | Regression using TabICL model with built-in SHAP explainability | 🔴 Advanced | 20 min |

### 03_classification/ - Categorical Property Prediction 🎯
**Classify molecules into categories (active/inactive, toxic/safe, etc.)**

| Notebook | Description | Difficulty | Duration |
|----------|-------------|------------|----------|
| `01_lasso_classification.ipynb` | Lasso regularized classification | 🟡 Intermediate | 20 min |
| `02_binary_classification_uncertainty.ipynb` | Binary classification + uncertainty | 🟡 Intermediate | 25 min |
| `03_ordinal_classification.ipynb` | Ranked categorical predictions | 🔴 Advanced | 35 min |
| `04_tabicl_classification.ipynb` | Classification using TabICL with built-in SHAP explainability | 🔴 Advanced | 20 min |
| `05_logloss_tuning_for_calibrated_outputs.ipynb` | Hyperparameter tuning with different scorers | 🟡 Intermediate | 10 min* |
**Estimate for view-only tutorial. If tuning is performed with new parameters, total execution including optimization takes substantially longer*

### 04_feature_engineering/ - Molecular Descriptors & Selection 🔬
**Master molecular feature generation and selection techniques**

| Notebook | Description | Difficulty | Duration |
|----------|-------------|------------|----------|
| `01_feature_selection.ipynb` | Automated feature selection strategies | 🟡 Intermediate | 25 min |
| `02_boruta_feature_selection.ipynb` | Standard Boruta and Greedy Boruta. Greedy Boruta is the default when `use_boruta=True`; `greedy_boruta=False` keeps standard Boruta | 🔴 Advanced | 30 min |
| `03_rna_preprocessing.ipynb` | RNA data preprocessing | 🔴 Advanced | 25 min |
| `04_chemeleon_fingerprints.ipynb` | Quick start: pretrained CheMeleon embeddings from SMILES | 🟢 Beginner | 5 min |
| `05_atom_jepa_fingerprints.ipynb` | Quick start: pretrained Atom-JEPA embeddings from SMILES, with the checkpoint, layer pooling and invalid-molecule options | 🟢 Beginner | 5 min |
| `06_monroe_embeddings.ipynb` | Monroe embeddings and a benchmark of ECFP, CheMeleon, Atom-JEPA and Monroe on BBBP with scaffold-aware folds. Needs a separate Monroe environment | 🔴 Advanced | 60 min |

### 05_advanced/ - Advanced Techniques 🚀
**Cutting-edge techniques and specialized algorithms**

| Notebook | Description | Difficulty | Duration |
|----------|-------------|------------|----------|
| `01_custom_hyperparameter_optimization.ipynb` | Advanced hyperparameter tuning | 🔴 Advanced | 40 min |
| `02_tabpfn_integration.ipynb` | TabPFN for small datasets | 🔴 Advanced | 25 min |
| `03_uncertainty_prediction_tabpfn.ipynb` | Uncertainty quantification with TabPFN | 🔴 Advanced | 35 min |
| `04_ranking_model.ipynb` | Learning-to-Rank using CatboostRanker | 🔴 Advanced | 5 min* |
| `05_NODE.ipynb` | NODE architecture, prediction heads, uncertainty, and tuning | 🔴 Advanced | 45 min |
| `06_chemeleon.ipynb` | Generate CheMeleon fingerprints for CatBoost regression | 🔴 Advanced | 30 min |
| `07_tabicl_embedding_transformer.ipynb` | Extract and visualize TabICL molecular embeddings | 🔴 Advanced | 30 min |
| `08_cv_ensemble_classification.ipynb` | Ensembling with CV-fitted estimators | 🔴 Advanced | 10 min |
| `09_catboost_search_space_settings.ipynb` | CatBoost tuning flags, loss tuning and enqueued starting configurations | 🟡 Intermediate | 10 min |
| `10_tabm_skorch_integration.ipynb` | How TabM works; regression, classification, embeddings, losses, categories, multitask learning with missing labels, tuning, and uncertainty | 🟡 Intermediate | 10 min |
| `11_kumo_epicl_uncertainty_and_batch_selection.ipynb` | Kumo foundation model, EpICL joint uncertainty (`epicl_uncertainty=True`) and choosing the next batch to label | 🔴 Advanced | 30 min |

**w/o the last optimization section. > 1h to run the optimization section*
