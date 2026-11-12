# RNA and transcriptomics preprocessing

The `mother.ml.rna.RNA` transformer builds a scikit-learn-compatible pipeline for
transcriptomics expression data. It normalizes counts, selects a fixed number of
genes with L1 logistic regression, and discretizes the selected values into
geometric-width bins.

## Install the optional dependency

RNA support is an optional extra:

```shell
uv add "mother-ml[rna]"
```

The extra installs Scanpy and AnnData. The RNA module requires these dependencies
when it is imported, including when you choose one of the normalization methods
that does not use Scanpy.

## Input and output

Pass a pandas DataFrame with samples in rows and genes in columns. Supply labels
to `fit` or `fit_transform`, because the gene-selection step is supervised. Fit
on the training data, then use the fitted transformer to transform held-out
samples; putting it inside a scikit-learn pipeline helps avoid fitting the gene
selector on validation data.

```python
from mother.ml.rna import RNA

rna_pipeline = RNA(
    normalisation_method="UQ",
    n_features=20,
    n_bins=10,
    random_state=42,
)

# Fit only on the training expression matrix and its labels:
# X_train_processed = rna_pipeline.fit_transform(X_train_counts, y_train)
# X_test_processed = rna_pipeline.transform(X_test_counts)
```

## Configure the processing steps

| Parameter | Default | Effect |
|---|---:|---|
| `normalisation_method` | `"Scanpy"` | Selects the normalization method: `"Scanpy"`, `"UQ"` (upper quartile), `"CUF"` (counts adjusted with upper-quartile factors), or `"CPM"` (counts per million). |
| `n_features` | `20` | Number of genes selected by the L1 logistic-regression selector. |
| `n_bins` | `20` | Number of geometric-width bins used to discretize selected expression values. |
| `random_state` | `42` | Random seed used by the feature-selection estimator. |

The normalization name is case-sensitive. For example:

```python
rna_pipeline.set_params(normalisation_method="CPM", n_features=50, n_bins=8)
```

Choose a normalization method that matches your input and analysis. `CPM`, `UQ`,
and `CUF` are count-oriented normalizers; `"Scanpy"` uses the Scanpy preprocessing
implementation. The `RNA` transformer is separate from the molecular
`MotherSettings` configuration: configure it directly and compose it with
scikit-learn components as needed.
