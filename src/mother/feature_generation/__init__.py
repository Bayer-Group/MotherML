"""Feature generation for molecules: fingerprints, descriptors and pretrained embeddings.

The transformers take RDKit ``Mol`` objects and return numeric feature matrices. They follow the
scikit-learn transformer API (``fit``, ``transform``, ``get_feature_names_out``), so they can be
used in a ``Pipeline`` or a ``FeatureUnion``. Entries that are not valid molecules give a row of
``NaN``.

Exported names (all listed in ``__all__``):

- Settings model:

  - :class:`FeatureGenerationConfig`: selects the fingerprints, MACCS keys and descriptors that the
    settings-driven pipeline calculates.

- RDKit fingerprints and descriptors (``core`` module):

  - :class:`MorganFingerprints`, :class:`AtomPairFingerprints`, :class:`RDKitFingerprints` and
    :class:`TopologicalTorsionFingerprints`: one RDKit fingerprint each, with explicit generator
    options.
  - :class:`FingerprintsGeneric`: any of these fingerprints, selected by a type name and a
    parameter dictionary.
  - :class:`MaccsFingerprints`: the 167 MACCS keys.
  - :class:`ChemicalDescriptors`: the RDKit 2D descriptors.

- CheMeleon embeddings (``fp_gnn_gen`` module, ``chemprop`` extra):

  - :class:`CheMeleonFingerprintTransformer` and :class:`CheMeleonFingerprintFactory`: embeddings
    from a pretrained Chemprop message-passing network (2048 columns by default).

- Atom-JEPA embeddings (``fp_atom_jepa`` module, ``atom_jepa`` extra):

  - :class:`AtomJEPAFingerprintTransformer` and :class:`AtomJEPAFingerprintFactory`: embeddings
    from the pretrained 3D-aware Atom-JEPA encoder (256 columns by default).
  - :func:`expected_atom_jepa_output_dim`: the number of Atom-JEPA features for a set of embed
    settings, without loading the model.

The parameter models of the RDKit fingerprints (for example ``MorganFingerprintsParams``) and
``FingerprintFactory`` are not exported here. Import them from
``mother.feature_generation.config`` and ``mother.feature_generation.fp_gen``.

Example:
    >>> from rdkit import Chem
    >>> from mother.feature_generation import MorganFingerprints
    >>> mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("c1ccccc1O")]
    >>> MorganFingerprints(radius=2, fpSize=128).fit_transform(mols).shape
    (2, 128)
"""

from mother.feature_generation.config import FeatureGenerationConfig
from mother.feature_generation.core import (
    AtomPairFingerprints,
    ChemicalDescriptors,
    FingerprintsGeneric,
    MaccsFingerprints,
    MorganFingerprints,
    RDKitFingerprints,
    TopologicalTorsionFingerprints,
)
from mother.feature_generation.fp_atom_jepa import (
    AtomJEPAFingerprintFactory,
    AtomJEPAFingerprintTransformer,
    expected_atom_jepa_output_dim,
)
from mother.feature_generation.fp_gnn_gen import (
    CheMeleonFingerprintFactory,
    CheMeleonFingerprintTransformer,
)

__all__ = [
    "FeatureGenerationConfig",
    "MorganFingerprints",
    "AtomPairFingerprints",
    "RDKitFingerprints",
    "TopologicalTorsionFingerprints",
    "MaccsFingerprints",
    "ChemicalDescriptors",
    "FingerprintsGeneric",
    "CheMeleonFingerprintFactory",
    "CheMeleonFingerprintTransformer",
    "AtomJEPAFingerprintFactory",
    "AtomJEPAFingerprintTransformer",
    "expected_atom_jepa_output_dim",
]
