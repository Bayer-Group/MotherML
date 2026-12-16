# Feature Generation in Cheminformatics

Feature generation is the process of extracting meaningful numerical values from chemical structures. These features capture important chemical properties and patterns, enabling machine learning models to learn relationships between molecular structure and target properties.

---

## Chemical Features supported by Mother

The **Mother** framework provides tools to automate feature generation:

1. **Descriptors**
    - Numerical values summarizing molecular properties (e.g., Molecular weight, LogP (hydrophobicity), number of rotatable bonds, topological polar surface area).
    - Mother supports all descriptors provided by [rdkit.Chem.Descriptors](https://www.rdkit.org/docs/source/rdkit.Chem.Descriptors.html). You can check the full list of available descriptors:
```python
from rdkit.Chem import Descriptors

for k, v in Descriptors.descList:
    print(k)
```


2. **Fingerprints**
    - Binary or count vectors encoding the presence or absence of specific substructures
    - Mother supports
        - MACCS keys `MaccsFingerprints`
        - Convenience classes that forward every RDKit generator option:
            - `MorganFingerprints` (`GetMorganGenerator`)
            - `AtomPairFingerprints` (`GetAtomPairGenerator`)
            - `RDKitFingerprints` (`GetRDKitFPGenerator`)
            - `TopologicalTorsionFingerprints` (`GetTopologicalTorsionGenerator`)
        - `FingerprintsGeneric`, which takes an `fp_type` of `MorganFP`, `AtomPairFP`, `RDKitFP`, or `TopologicalTorsionFP` and a parameter dictionary

    #### Binary vs. Count Fingerprints

    Count vectors are the default for `FingerprintsGeneric` and for every RDKit convenience class (`MorganFingerprints`, `AtomPairFingerprints`, `RDKitFingerprints`, and `TopologicalTorsionFingerprints`). A count vector records ***how many times*** each substructure occurs. Set `use_counts=False` for a bit vector of `0` and `1`.

    | Mode | Parameter | Output values | Use case |
    |------|-----------|---------------|----------|
    | Count (default) | `use_counts=True` | 0, 1, 2, ... | When substructure frequency matters |
    | Binary | `use_counts=False` | 0 or 1 | When only substructure presence matters |

    `use_counts` is separate from RDKit's `countSimulation`. Count simulation folds repetition into a bit fingerprint while generating it. It does not replace `use_counts`, and it stays `False` unless you set it.

```python
from rdkit import Chem
from mother.feature_generation import (
    AtomPairFingerprints,
    FingerprintsGeneric,
    MorganFingerprints,
    RDKitFingerprints,
    TopologicalTorsionFingerprints,
)

molecule_objects = [Chem.MolFromSmiles(smi) for smi in ["CCO", "CCN", "c1ccccc1"]]

# Count-based Morgan fingerprints are the default
morgan_counts = MorganFingerprints(radius=2, fpSize=2048)
features = morgan_counts.fit_transform(molecule_objects)

# The same default applies to the other RDKit convenience classes
atom_pairs = AtomPairFingerprints(fpSize=2048, use2D=True)
rdkit_fp = RDKitFingerprints(fpSize=2048)
torsions = TopologicalTorsionFingerprints(fpSize=2048)

# Count-based fingerprints via the generic class (works with any supported fp_type)
fp_counts = FingerprintsGeneric(
    fp_type="AtomPairFP",
    parameters={"fpSize": 2048},
)
features = fp_counts.fit_transform(molecule_objects)

# Opt in to binary Morgan fingerprints
morgan_binary = MorganFingerprints(radius=2, fpSize=2048, use_counts=False)
```

    !!! note
        `use_counts` is a standard scikit-learn parameter — it is preserved through `set_params()`, `get_params()`, and `sklearn.base.clone()`.

    #### Generator options

    Each convenience class accepts the arguments of the matching RDKit generator, under RDKit's names, with the same defaults as the corresponding params model. Splatting that model works:

    - `MorganFingerprints(**MorganFingerprintsParams(...).model_dump())` — also accepts `bondInvariantsGenerator`, which the params model does not list. `radius` stays `2`.
    - `AtomPairFingerprints(**AtomPairFingerprintsParams(...).model_dump())` — `use2D=True` by default everywhere. Set `use2D=False` to use 3D conformer distances instead, which needs a conformer.
    - `RDKitFingerprints(**RDKitFingerprintsParams(...).model_dump())`
    - `TopologicalTorsionFingerprints(**TopologicalTorsionFingerprintsParams(...).model_dump())`

    `includeChirality` and `include_chirality` are the same setting on Morgan, atom-pair, and topological-torsion fingerprints. Pass one of them. If both are passed and they differ while `include_chirality` is `True`, construction raises `ValueError`. `RDKitFingerprints` has no chirality argument.

    An unknown keyword raises `TypeError` rather than being ignored. The options are constructor parameters, so `set_params()`, `get_params()`, and `sklearn.base.clone()` keep them, and the next `fit` rebuilds the generator from those attributes.

```python
morgan = MorganFingerprints(
    radius=2,
    fpSize=2048,
    useBondTypes=False,
    includeRedundantEnvironments=True,
)
```


3. **Pretrained Molecular Embeddings**
    - Learned vectors from pretrained encoders, instead of hand-designed descriptors or substructure keys.
    - Mother supports
        - CheMeleon, a pretrained Chemprop message-passing network: `CheMeleonFingerprintFactory` (`chemprop` extra)
        - Atom-JEPA, a pretrained 3D molecular encoder: `AtomJEPAFingerprintFactory` (`atom_jepa` extra)
    - See [Pretrained molecular embeddings](#pretrained-molecular-embeddings) below.

4. **Custom Features from Machine Learning Models**
    - Features generated by trained machine learning models
    - Any input data can be provided as input to the final machine learning object.

### Usage Example

```python
from mother.feature_generation import ChemicalDescriptors

# Example: Generate molecular weight and LogP descriptors
descriptor_generator = ChemicalDescriptors(descriptor_list=["RingCount", "MolLogP"])
features = descriptor_generator.fit_transform(molecule_objects)
```

You can combine multiple feature generators using scikit-learn’s `FeatureUnion`:

```python
from sklearn.pipeline import FeatureUnion
from rdkit import Chem
from mother.feature_generation import ChemicalDescriptors, MorganFingerprints

molecule_objects = [Chem.MolFromSmiles(smi) for smi in ["CCO", "CCN", "c1ccccc1"]]

feature_generator = FeatureUnion(
    [
        ("descriptors", ChemicalDescriptors(descriptor_list=["MolWt", "MolLogP"])),
        ("morgan_fp", MorganFingerprints(radius=2, fpSize=2048)),
    ]
)
features = feature_generator.fit_transform(molecule_objects)
```

---

## Pretrained molecular embeddings

CheMeleon and Atom-JEPA turn each molecule into a vector learned by a pretrained model. Like the fingerprint classes above, they are scikit-learn transformers that take RDKit `Mol` objects, and each comes as a factory and a transformer with the same settings. Both need an optional extra. They download pretrained weights on first use, unless you point them to a local copy (`checkpoint_path` for CheMeleon, a local `name_or_path` for Atom-JEPA).

| | CheMeleon | Atom-JEPA |
|---|---|---|
| Extra | `chemprop` | `atom_jepa` |
| Classes | `CheMeleonFingerprintFactory`, `CheMeleonFingerprintTransformer` | `AtomJEPAFingerprintFactory`, `AtomJEPAFingerprintTransformer` |
| Model | Pretrained Chemprop message-passing network | Pretrained 3D encoder that builds a conformer for each molecule. The default `"bio"` checkpoint is the structure encoder continued with PCBA bioassay supervision |
| Default output | 2048 columns | 256 columns, the mean over the 8 encoder blocks |
| Weights | Downloaded from Zenodo, checked against a SHA-256 hash and cached in `~/.cache/mother/chemeleon_mp.pt` | Loaded through the `atom-jepa` package: `name_or_path` is `"bio"` (default), `"molecules"` (structure only) or a local path |
| Default `device` | `"cpu"` | `None`: CUDA when available, otherwise CPU |
| Default `batch_size` | 256 | 32 |

```py
from rdkit import Chem

import mother.feature_generation as fg

molecule_objects = [Chem.MolFromSmiles(smi) for smi in ["CCO", "CCN", "c1ccccc1"]]

# CheMeleon: 2048 numeric columns
chemeleon = fg.CheMeleonFingerprintFactory(device="cpu").get_fingerprint_generator()
chemeleon_features = chemeleon.fit_transform(molecule_objects)  # shape (3, 2048)

# Atom-JEPA: 256 numeric columns from the Bio checkpoint
atom_jepa = fg.AtomJEPAFingerprintFactory(device="cuda").get_fingerprint_generator()
atom_jepa_features = atom_jepa.fit_transform(molecule_objects)  # shape (3, 256)

# The structure-only encoder, with the eight blocks concatenated instead of averaged
atom_jepa_flat = fg.AtomJEPAFingerprintFactory(
    name_or_path="molecules", layer_reduce="flatten"
).get_fingerprint_generator()  # 2048 columns
```

Both factories and transformers take the same settings, so you can construct the transformer directly. The factory
checks that the extra is installed when you call `get_fingerprint_generator()` and raises an error that names it.
Install the extras with `pip install 'mother-ml[chemprop]'` or `pip install 'mother-ml[atom_jepa]'`.

### How settings are handled

The embedding classes follow the same rules as the RDKit fingerprint classes above.

- **Settings are constructor parameters.** `get_params()`, `set_params()` and `sklearn.base.clone()` keep every one of them.
- **Settings are checked, not ignored.** They are validated in `fit` and again in `transform`, so a value changed with `set_params` after fitting gets the same checks. A factory checks values changed after construction when it builds the transformer. Invalid values raise `ValueError`: `batch_size` and `output_dim` must be positive integers, and for Atom-JEPA `layer_reduce` must be `"mean"` or `"flatten"` and `layers` and `degrees` must be valid selections.
- **The output width is checked.** If the encoder returns a different number of columns than `output_dim`, the transformer raises an error instead of returning a mismatched matrix.
- **Atom-JEPA derives its width from its settings.** `layers`, `degrees`, `invariant` and `layer_reduce` decide the number of columns, unless you set `output_dim`. `fg.expected_atom_jepa_output_dim(layers=..., degrees=..., invariant=..., layer_reduce=...)` returns it. For example `layer_reduce="flatten"` gives 2048 columns.

### Output layout and failed molecules

By default the result is a numeric matrix with columns named `<embedding_column_name>_<i>`, for example
`CheMeleonGNNFP_0` or `AtomJEPAFP_0`. With `return_separate_columns=False` you get a DataFrame with one vector-valued
column named `embedding_column_name` instead, and the index of a pandas input is kept.

Entries that are not valid molecules become a row of `NaN`. Atom-JEPA builds a conformer for each molecule, so a molecule
for which RDKit cannot embed one, or has no force-field parameters, also leaves a `NaN` row and logs a warning, while the
rest of the batch is embedded normally. If no molecule at all can be embedded, the underlying error is raised, because
that points to a broken setup. Drop or impute `NaN` rows before fitting a model that needs complete input.

### Using them in a pipeline

`MotherSettings.feature_generation` selects RDKit fingerprints, MACCS keys and descriptors. CheMeleon and Atom-JEPA are not
available there, and an unknown fingerprint type raises `ValueError`. Build the transformer yourself and combine it with
the others, for example with `FeatureUnion`:

```py
from sklearn.pipeline import FeatureUnion

embedding_features = FeatureUnion(
    [
        ("morgan", fg.MorganFingerprints(radius=2, fpSize=2048)),
        ("chemeleon", fg.CheMeleonFingerprintFactory().get_fingerprint_generator()),
    ]
)
features = embedding_features.fit_transform(molecule_objects)  # 2048 + 2048 columns
```

The notebooks
[`04_chemeleon_fingerprints.ipynb`](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/04_chemeleon_fingerprints.ipynb)
and
[`05_atom_jepa_fingerprints.ipynb`](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/05_atom_jepa_fingerprints.ipynb)
are quick starts,
[`06_chemeleon.ipynb`](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/05_advanced/06_chemeleon.ipynb)
fits CatBoost on CheMeleon fingerprints, and
[`06_monroe_embeddings.ipynb`](https://github.com/Bayer-Group/MotherML/blob/main/examples/notebooks/04_feature_engineering/06_monroe_embeddings.ipynb)
compares ECFP, CheMeleon, Atom-JEPA and Monroe embeddings on BBBP.

---

## Further Reading

- [RDKit Descriptor Documentation](https://www.rdkit.org/docs/GettingStartedInPython.html#descriptor-calculation)
- [RDKit Fingerprints Documentation](https://www.rdkit.org/docs/GettingStartedInPython.html#fingerprinting-and-molecular-similarity)
- [CheMeleon checkpoint on Zenodo](https://zenodo.org/records/15460715)
- [Atom-JEPA on PyPI](https://pypi.org/project/atom-jepa/)
