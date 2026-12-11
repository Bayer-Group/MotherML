# Mother tutorial

Here, you can find `.ipynb` files explaining how to effectively use Mother for chemical data procesing and model training:


| Category         | Tutorial Title                           | Description                                                                                                       | Link                                      |
|------------------|-----------------------------------------|-------------------------------------------------------------------------------------------------------------------|-------------------------------------------|
| Data Processing   | 01_feature_selection.ipynb         | Use a default feature selection pipeline in Mother.                                                              | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/01_feature_selection.ipynb)         |
| Data Processing   | 02_boruta_feature_selection.ipynb  | Compare standard Boruta with Greedy Boruta. `use_boruta=True` selects Greedy Boruta; `greedy_boruta=False` keeps standard Boruta. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/02_boruta_feature_selection.ipynb) |

| Data Processing   | 03_custom_preprocessing.ipynb     | Design a custom preprocessing pipeline accordingly with Mother.                                                  | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/01_basics/03_custom_preprocessing.ipynb)       |
| Model Training    | 01_basic_regression.ipynb               | Predict a continuous target value from molecular structure using CatboostRegressor implemented in Mother. This tutorial includes group k-fold cross-validation. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/02_regression/01_basic_regression.ipynb)                 |
| Model Training    | 06_predict_predict_uncertainty_interface.ipynb | Demonstrates the unified `predict` and `predict_uncertainty` interface, including uncertainty outputs and model-specific behavior. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/01_basics/06_predict_predict_uncertainty_interface.ipynb) |
| Model Training    | 02_binary_classification_uncertainty.ipynb | Binary classification with CatBoost virtual-ensemble uncertainty, and `uncertainty_for_opt` as a numpy array. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/03_classification/02_binary_classification_uncertainty.ipynb) |
| Model Training    | 05_tabicl_regression.ipynb            | Predict continuous molecular properties using the TabICL regressor. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/02_regression/05_tabicl_regression.ipynb) |
| Model Training    | 01_lasso_classification.ipynb           | Classify molecules using a Lasso-based model in Mother.                                                          | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/03_classification/01_lasso_classification.ipynb)               |
| Model Training    | 04_tabicl_classification.ipynb         | Classify molecules using the TabICL classifier. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/03_classification/04_tabicl_classification.ipynb) |
| Optimisation      | 04_pipeline_with_settings.ipynb    | Use MotherSettings to create a pipeline with Mother, including data preprocessing, feature generation and selection, and model training. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/01_basics/04_pipeline_with_settings.ipynb)     |
| Optimisation      | 01_custom_hyperparameter_optimization.ipynb | Customize hyperparameter optimization with Mother, following a baseline design of Optuna.                        | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/01_custom_hyperparameter_optimization.ipynb) |
| Optimisation      | 09_catboost_search_space_settings.ipynb | CatBoost tuning flags, loss tuning, enqueued starting configurations and data-dependent tree bounds. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/09_catboost_search_space_settings.ipynb) |
| Model Training    | 04_ranking_model.ipynb                   | Fit a `CatboostRankerMother` learning-to-rank model with groupwise structure, and quantify ranking stability with virtual-ensemble uncertainty and `groupwise_topk_analysis`. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/04_ranking_model.ipynb) |
| Model Training    | 05_NODE.ipynb                            | Explore NODE regression, classification, prediction heads, uncertainty, and hyperparameter tuning. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/05_NODE.ipynb) |
| Feature Generation | 04_chemeleon_fingerprints.ipynb         | Quick start: generate pretrained CheMeleon molecular embeddings from SMILES with `CheMeleonFingerprintFactory`. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/04_chemeleon_fingerprints.ipynb) |
| Feature Generation | 06_chemeleon.ipynb                      | Generate CheMeleon molecular fingerprints and use them for CatBoost regression. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/06_chemeleon.ipynb) |
| Model Training    | 06_tabm_skorch_integration.ipynb | Learn how TabM works and use it for regression, classification, numerical embeddings, loss functions, categorical inputs, multitask learning with missing labels, pipelines, cross-validation, tuning, serialization, and uncertainty (member spread and entropy decomposition). | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/06_tabm_skorch_integration.ipynb) |
| Model Training    | 07_tabicl_embedding_transformer.ipynb    | Extract TabICL embeddings from molecular data and visualize them with PCA. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/07_tabicl_embedding_transformer.ipynb) |
| Model Training    | 09_epicl_batch_active_learning.ipynb     | Label a batch with EpICL's integrated variance reduction. `return_quantiles` stays available. The per-row score and `acquisition_batch` are the two rules from the EpICL active-learning notebook. | [View Tutorial](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/09_epicl_batch_active_learning.ipynb) |


Use [MotherSettings](https://github.com/Bayer-Group/MotherML/blob/main/src/mother/settings.py) to create a pipeline with Mother.

The pipeline can include all: data preprocessing, feature generation and selection, and model training.

Customise a hyperparameter optimisation with Mother.

This follows a baseline design of [Optuna](https://github.com/optuna/optuna).
