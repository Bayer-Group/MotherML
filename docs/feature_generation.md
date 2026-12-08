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
    - `AtomPairFingerprints(**AtomPairFingerprintsParams(...).model_dump())` — the params model sets `use2D=False`, so RDKit uses a 3D conformer. `AtomPairFingerprints()` uses RDKit's `use2D=True` default (the same as `FingerprintsGeneric("AtomPairFP")`), which needs no conformer.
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


3. **Custom Features from Machine Learning Models**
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

## Further Reading

- [RDKit Descriptor Documentation](https://www.rdkit.org/docs/GettingStartedInPython.html#descriptor-calculation)
- [RDKit Fingerprints Documentation](https://www.rdkit.org/docs/GettingStartedInPython.html#fingerprinting-and-molecular-similarity)
