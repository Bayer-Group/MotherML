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

### For Advanced Users
Dive into sophisticated methods and specialized algorithms:

9. **🔧 Hyperparameter Optimization** → `05_advanced/01_custom_hyperparameter_optimization.ipynb`
10. **🧬 TabPFN Integration** → `05_advanced/02_tabpfn_integration.ipynb`
11. **📈 Ordinal Classification** → `03_classification/03_ordinal_classification.ipynb`
12. **🧪 Multi-task Learning** → `02_regression/04_multitask_random_forest.ipynb`
13. **🌳 NODE** → `05_advanced/05_NODE.ipynb`
14. **🧬 CheMeleon Fingerprints** → `05_advanced/06_chemeleon.ipynb`
15. **📊 TabICL Embeddings** → `05_advanced/07_tabicl_embedding_transformer.ipynb`
16. **🎛️ CatBoost Search-Space Settings** → `05_advanced/09_catboost_search_space_settings.ipynb`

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
| `04_tabicl_classification.ipynb` | Classification using tabicl with build-in SHAP explainability | 🔴 Advanced | 20 min |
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

### 05_advanced/
**Cutting-edge techniques and specialized algorithms**

| Notebook | Description | Difficulty | Duration |
|----------|-------------|------------|----------|
| `01_custom_hyperparameter_optimization.ipynb` | Advanced hyperparameter tuning | 🔴 Advanced | 40 min |
| `02_tabpfn_integration.ipynb` | TabPFN for small datasets | 🔴 Advanced | 25 min |
| `03_uncertainty_prediction_tabpfn.ipynb` | Uncertainty quantification with TabPFN | 🔴 Advanced | 35 min |
| `04_ranking_model.ipynb` | Learning-to-Rank using CatboostRanker | 🔴 Advanced | 5 min* |
| `05_NODE.ipynb` | NODE architecture, prediction heads, uncertainty, and tuning | 🔴 Advanced | 45 min |
| `06_chemeleon.ipynb` | Generate CheMeleon fingerprints for CatBoost regression | 🔴 Advanced | 30 min |
| `06_tabm_skorch_integration.ipynb` | How TabM works; regression, classification, embeddings, losses, categories, multitask learning with missing labels, tuning, and uncertainty | 🟡 Intermediate | 10 min |
| `07_tabicl_embedding_transformer.ipynb` | Extract and visualize TabICL molecular embeddings | 🔴 Advanced | 30 min |
| `08_cv_ensemble_classification.ipynb` | Ensembling with CV-fitted estimators | 🔴 Advanced | 10 min |
| `09_catboost_search_space_settings.ipynb` | CatBoost tuning flags, loss tuning and enqueued starting configurations | 🟡 Intermediate | 10 min |

**w/o the last optimization section. > 1h to run the optimization section*
