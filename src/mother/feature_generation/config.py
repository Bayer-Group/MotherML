"""Pydantic settings models for fingerprint and descriptor generation.

The models describe the ``feature_generation`` block of the Mother settings. The pipeline
builder (``mother.pipeline_utils``) reads a :class:`FeatureGenerationConfig`, looks up the
parameter model of every requested fingerprint with :func:`get_params_for_fp_type`, validates
the user's options with it and passes ``model_dump()`` as ``parameters`` to
:class:`~mother.feature_generation.core.FingerprintsGeneric`. The field names of the
fingerprint parameter models are therefore the keyword arguments of the RDKit generator
functions in ``rdkit.Chem.rdFingerprintGenerator``.

The module provides:

- :class:`FeatureGenerationConfig`: which fingerprints, MACCS keys and descriptors to generate.
- :class:`MaccsFingerprintsParams`: the (empty) parameters of the MACCS keys.
- :class:`FingerprintParams` and its subclasses :class:`MorganFingerprintsParams`,
  :class:`AtomPairFingerprintsParams`, :class:`RDKitFingerprintsParams` and
  :class:`TopologicalTorsionFingerprintsParams`: options of one fingerprint type.
- :class:`ChemicalDescriptorsParams`: the options of
  :class:`~mother.feature_generation.core.ChemicalDescriptors`.
- :func:`get_params_for_fp_type`: maps a fingerprint type name to its parameter model.

The parameter models allow extra fields (``extra="allow"``) and validate assignments. The
``env_prefix`` and ``env_file`` entries in their ``model_config`` have no effect, because the
classes derive from ``pydantic.BaseModel`` and not from ``pydantic_settings.BaseSettings``:
environment variables are not read by these models.

Example:
    >>> from mother.feature_generation.config import FeatureGenerationConfig, get_params_for_fp_type
    >>> config = FeatureGenerationConfig(fingerprints=[{"MorganFP": {"radius": 3}}])
    >>> config.fingerprints
    [{'MorganFP': {'radius': 3}}]
    >>> params = get_params_for_fp_type("MorganFP")(radius=3)
    >>> params.radius, params.fpSize
    (3, 2048)
"""

from typing import Any, Dict, List, Optional, Tuple, Type

import dotenv
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import SettingsConfigDict
from rdkit.Chem import rdFingerprintGenerator as rdFG

from .fp_gen import FingerprintFactory, normalize_chirality_alias


class MaccsFingerprintsParams(BaseModel):
    """Parameters of the MACCS fingerprints.

    The MACCS keys are fixed, so there is nothing to configure and the model has no fields.
    ``model_dump()`` returns an empty dictionary, which is what
    :class:`~mother.feature_generation.core.MaccsFingerprints` expects as keyword arguments.
    """


class FingerprintParams(BaseModel):
    """Options shared by all RDKit fingerprint generators.

    The field names are the keyword arguments of the RDKit generator functions. Subclasses add
    the options of one fingerprint type. Extra fields are allowed and kept, and assignments to
    fields are validated. An unknown extra field is passed on to RDKit by
    :class:`~mother.feature_generation.fp_gen.FingerprintFactory`, where RDKit rejects it.

    If a subclass has an ``includeChirality`` field, the snake_case key ``include_chirality`` is
    accepted as an alias and renamed to ``includeChirality`` before validation. If both are given
    with different values, a ``True`` ``include_chirality`` raises ``ValueError``.

    Attributes:
        fpSize (int): Number of columns of the fingerprint, which is the size the hashed features
            are folded to. Default 2048.
        countSimulation (bool): Use RDKit's count simulation, which represents a count by several
            bits of a bit vector. Default ``False``. This is RDKit's ``countSimulation`` option
            (RDKit's own default is ``True`` for atom pairs and topological torsions).
        countBounds (Optional[Any]): Bounds for count simulation. The corresponding bit is set if
            the count is higher than the bound at that position. Default ``None``, which leaves
            RDKit's default.
        atomInvariantsGenerator (Optional[Any]): RDKit atom-invariants generator to use instead of
            the default atom invariants. Default ``None``.

    Example:
        >>> from mother.feature_generation.config import MorganFingerprintsParams
        >>> params = MorganFingerprintsParams(include_chirality=True)
        >>> params.includeChirality
        True
        >>> params.fpSize
        2048
    """

    fpSize: int = Field(default=2048, description="Size of the fingerprint")
    countSimulation: bool = Field(default=False, description="Use countSimulation for fingerprint")
    countBounds: Optional[Any] = Field(
        default=None,
        description="""boundaries for count simulation, corresponding bit will be
        set if the count is higher than the number provided for that spot""",
    )
    atomInvariantsGenerator: Optional[Any] = Field(
        default=None, description="atom invariants to be used during fingerprint generation"
    )

    @model_validator(mode="before")
    @classmethod
    def _map_include_chirality(cls, data: Any) -> Any:
        """Accept ``include_chirality`` for generators with RDKit's ``includeChirality`` option.

        Args:
            data: The raw input of the model. Only dictionaries are changed.

        Returns:
            The input with ``include_chirality`` renamed to ``includeChirality`` (on a copy), or
            the unchanged input if the model has no ``includeChirality`` field.

        Raises:
            ValueError: If both names are given, ``include_chirality`` is ``True`` and the values
                differ.
        """
        if isinstance(data, dict) and "includeChirality" in cls.model_fields:
            return normalize_chirality_alias(dict(data))
        return data

    model_config = SettingsConfigDict(
        env_prefix="mother_fingerprint_",
        case_sensitive=True,
        use_enum_values=False,
        extra="allow",  # set to forbid?!?
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
    )


class MorganFingerprintsParams(FingerprintParams):
    """Options of the Morgan fingerprint, as for ``rdFingerprintGenerator.GetMorganGenerator``.

    The fields of :class:`FingerprintParams` apply as well. ``radius`` defaults to 2 here, while
    RDKit's own default is 3. :class:`~mother.feature_generation.core.MorganFingerprints` takes the
    same options as constructor arguments.

    Attributes:
        radius (int): Number of iterations used to grow the fingerprint, that is the largest
            environment radius in bonds. Default 2.
        includeChirality (bool): Add chirality information to the fingerprint. Default ``False``.
            ``include_chirality`` is accepted as an alias.
        useBondTypes (bool): Include bond types in the default bond invariants. Default ``True``.
        includeRedundantEnvironments (bool): Keep environments that cover the same atoms as an
            environment already seen. Default ``False``.
        includeRingMembership (bool): Include ring membership in the default atom invariants.
            Default ``True``.
        onlyNonzeroInvariants (bool): RDKit option that restricts the fingerprint to atoms with
            nonzero invariants. Default ``False``.
    """

    radius: int = Field(default=2, description="the number of iterations to grow the fingerprint")
    includeChirality: bool = Field(default=False, description="Whether to include chirality in the fingerprints")
    useBondTypes: bool = Field(
        default=True, description="if set, bond types will be included as a part of the default bond invariants"
    )
    includeRedundantEnvironments: bool = Field(default=False, description="if set, use redundant environments")
    includeRingMembership: bool = Field(default=True, description="if set, include ring membership")
    onlyNonzeroInvariants: bool = Field(default=False, description="???")

    model_config = SettingsConfigDict(
        env_prefix="mother_fingerprint_",
        case_sensitive=True,
        use_enum_values=False,
        extra="allow",  # set to forbid?!?
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
    )


class AtomPairFingerprintsParams(FingerprintParams):
    """Options of the atom-pair fingerprint, as for ``rdFingerprintGenerator.GetAtomPairGenerator``.

    The fields of :class:`FingerprintParams` apply as well.
    :class:`~mother.feature_generation.core.AtomPairFingerprints` takes the same options as
    constructor arguments.

    Attributes:
        includeChirality (bool): Use chirality in the atom invariants. RDKit ignores it if
            ``atomInvariantsGenerator`` is given. Default ``False``. ``include_chirality`` is
            accepted as an alias.
        minDistance (int): Minimum distance, in bonds, between the atoms of a pair. Default 1.
        maxDistance (int): Maximum distance, in bonds, between the atoms of a pair. Default 30.
        use2D (bool): Use the 2D (topological) distance matrix, which is also RDKit's default.
            ``False`` uses 3D distances, which needs a conformer. Default ``True``.
    """

    includeChirality: bool = Field(default=False, description="Include chirality in the fingerprint")
    minDistance: int = Field(
        default=1, description="Minimum distance between atoms to be considered in a pair, default is 1 bond"
    )
    maxDistance: int = Field(
        default=30,
        description="Maximum distance between atoms to be considered in a pair, default is maxPathLen-1 bonds",
    )
    use2D: bool = Field(
        default=True,
        description="Use the 2D (topological) distance matrix, the RDKit default. False uses 3D distances.",
    )

    model_config = SettingsConfigDict(
        env_prefix="mother_fingerprint_",
        case_sensitive=True,
        use_enum_values=False,
        extra="allow",  # set to forbid?!?
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
    )


class RDKitFingerprintsParams(FingerprintParams):
    """Options of the RDKit path fingerprint, as for ``rdFingerprintGenerator.GetRDKitFPGenerator``.

    The fields of :class:`FingerprintParams` apply as well. This generator has no chirality
    option. :class:`~mother.feature_generation.core.RDKitFingerprints` takes the same options as
    constructor arguments.

    Attributes:
        minPath (int): Minimum path length, in bonds. Default 1.
        maxPath (int): Maximum path length, in bonds. Default 7.
        useHs (bool): Include hydrogens in the paths, if the molecule has explicit hydrogens.
            Default ``True``.
        branchedPaths (bool): Generate branched subgraphs, not only linear paths. Default ``True``.
        useBondOrder (bool): Include bond orders in the path hashes. Default ``True``.
        numBitsPerFeature (int): Number of bits set per path or subgraph. Default 2.
    """

    minPath: int = Field(default=1, description="Minimum path length to be included in the fingerprint")
    maxPath: int = Field(default=7, description="Maximum path length to be included in the fingerprint")
    useHs: bool = Field(default=True, description="Include Hs in the fingerprint")
    branchedPaths: bool = Field(default=True, description="Include branched paths in the fingerprint")
    useBondOrder: bool = Field(default=True, description="Use bond order in the fingerprint")
    numBitsPerFeature: int = Field(default=2, description="The number of bits set per path/subgraph found")

    model_config = SettingsConfigDict(
        env_prefix="mother_fingerprint_",
        case_sensitive=True,
        use_enum_values=False,
        extra="allow",  # set to forbid?!?
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
    )


class TopologicalTorsionFingerprintsParams(FingerprintParams):
    """Options of the topological-torsion fingerprint.

    The fields match ``rdFingerprintGenerator.GetTopologicalTorsionGenerator``, plus those of
    :class:`FingerprintParams`. :class:`~mother.feature_generation.core.TopologicalTorsionFingerprints`
    takes the same options as constructor arguments.

    Attributes:
        includeChirality (bool): Include chirality in the default atom invariants and in the
            fingerprint arguments. Default ``False``. ``include_chirality`` is accepted as an alias.
        torsionAtomCount (int): Number of atoms in a torsion. Default 4.
    """

    includeChirality: bool = Field(default=False, description="Include chirality during descriptor calculation")
    torsionAtomCount: int = Field(default=4, description="The number of atoms to include in the torsions")

    model_config = SettingsConfigDict(
        env_prefix="mother_fingerprint_",
        case_sensitive=True,
        use_enum_values=False,
        extra="allow",  # set to forbid?!?
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
    )


class ChemicalDescriptorsParams(BaseModel):
    """Options of the chemical descriptors.

    The fields are the constructor arguments of
    :class:`~mother.feature_generation.core.ChemicalDescriptors`. Extra fields are allowed and
    assignments are validated.

    Attributes:
        omit_prefixes (Tuple[str, ...]): Descriptors whose name starts with one of these prefixes
            are left out when all descriptors are used. Default ``()``.
        descriptor_prefix (str): Prefix added to every descriptor column name. Default ``""``.
        descriptor_list (Optional[List[str]]): Names of the RDKit descriptors to calculate. The
            names are not checked here. ``None`` (default) means all descriptors.

    Example:
        >>> from mother.feature_generation.config import ChemicalDescriptorsParams
        >>> ChemicalDescriptorsParams(omit_prefixes=["fr_"]).omit_prefixes
        ('fr_',)
    """

    omit_prefixes: Tuple[str, ...] = Field(default=(), description="Prefixes to omit in descriptor methods")
    descriptor_prefix: str = Field(default="", description="Prefix for the descriptor name")
    descriptor_list: Optional[List[str]] = Field(default=None, description="List of available rdkit descriptors")

    # @field_validator("descriptor_list")
    # def validate_descriptors(self, v):
    #     # validate using pydantic validator (before?!)
    #     if not set(v).issubset([descriptor for descriptor, _ in Descriptors.descList]):
    #         raise ValidationError("Invalid rdkit descriptor")
    #     return v

    model_config = SettingsConfigDict(
        env_prefix="mother_fingerprint_",
        case_sensitive=True,
        use_enum_values=False,
        extra="allow",  # set to forbid?!?
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
    )


class FeatureGenerationConfig(BaseModel):
    """Selects which features the feature-generation pipeline calculates.

    This is the ``feature_generation`` block of the Mother settings. Unknown fields are ignored
    and assignments are validated.

    Attributes:
        fingerprints (List[Dict[str, Any]]): The fingerprints to calculate. Each entry is a
            dictionary with exactly one key, the fingerprint type (``"MorganFP"``,
            ``"AtomPairFP"``, ``"RDKitFP"`` or ``"TopologicalTorsionFP"``), and as value the
            options of that fingerprint. The options are validated with the matching parameter
            model (see :func:`get_params_for_fp_type`) when the pipeline is built. Default: no
            fingerprints.
        maccs (bool): Calculate the MACCS keys. Default ``False``.
        chemical_descriptors (Optional[ChemicalDescriptorsParams]): Options of the chemical
            descriptors. ``None`` (default) means no descriptors.
        use_counts (bool): Return count fingerprints (``True``, default) or bit fingerprints
            (``False``). Applies to all entries of ``fingerprints``.

    Example:
        >>> from mother.feature_generation.config import FeatureGenerationConfig
        >>> config = FeatureGenerationConfig(fingerprints=[{"MorganFP": {"radius": 2}}], maccs=True)
        >>> config.maccs, config.use_counts
        (True, True)
        >>> try:
        ...     FeatureGenerationConfig(fingerprints=[{"UnknownFP": {}}])
        ... except ValueError:  # pydantic's ValidationError is a ValueError
        ...     print("rejected")
        rejected
    """

    fingerprints: List[Dict[str, Any]] = Field(default=[], description="List of fingerprint generator settings")
    maccs: bool = Field(default=False, description="Flag if maccs fingerprints should be generated")
    chemical_descriptors: Optional[ChemicalDescriptorsParams] = Field(default=None)
    use_counts: bool = Field(default=True, description="Whether to use count fingerprints")

    @field_validator("fingerprints", mode="before")
    @classmethod
    def validate_fp(cls, v: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Check that every fingerprint entry has exactly one key and that it is a supported type.

        Runs before the standard validation. Only the type names are checked, not the options.

        Args:
            v: The list of fingerprint entries, each a dictionary ``{fp_type: options}``.

        Returns:
            The unchanged list.

        Raises:
            ValueError: If an entry does not have exactly one key, or the key is not a type in
                ``FingerprintFactory.supported_types``. Pydantic reports it as a
                ``ValidationError``, which is a ``ValueError``.
        """
        # return v if v.
        # check if fp_type is supported
        # TODO implement
        # FingerprintFactory.is_supported(v.key)
        for value in v:
            if not (len(value.keys()) == 1 and FingerprintFactory.is_supported(next(iter(value.keys())))):
                val_keys = rdFG.FPType.names.keys()
                raise ValueError(f"Unknown fingerprint type: {next(iter(value.keys()))}. Allowed types are: {val_keys}")
        return v

    model_config = SettingsConfigDict(
        env_prefix="mother_",
        case_sensitive=False,
        use_enum_values=False,
        extra="ignore",
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
        arbitrary_types_allowed=True,
    )


def get_params_for_fp_type(fp_type: str) -> Type[FingerprintParams]:
    """Return the parameter model class for a fingerprint type.

    The class is returned, not an instance. Instantiate it with the user's options to validate
    them and fill in the defaults.

    Args:
        fp_type: The type of fingerprint. Allowed values are ``"MorganFP"``, ``"AtomPairFP"``,
            ``"RDKitFP"`` and ``"TopologicalTorsionFP"``.

    Returns:
        The matching subclass of :class:`FingerprintParams`: :class:`MorganFingerprintsParams`,
        :class:`AtomPairFingerprintsParams`, :class:`RDKitFingerprintsParams` or
        :class:`TopologicalTorsionFingerprintsParams`.

    Raises:
        ValueError: If the provided fingerprint type is not supported.

    Example:
        >>> from mother.feature_generation.config import get_params_for_fp_type
        >>> get_params_for_fp_type("RDKitFP").__name__
        'RDKitFingerprintsParams'
    """
    if fp_type == "MorganFP":
        return MorganFingerprintsParams
    elif fp_type == "AtomPairFP":
        return AtomPairFingerprintsParams
    elif fp_type == "RDKitFP":
        return RDKitFingerprintsParams
    elif fp_type == "TopologicalTorsionFP":
        return TopologicalTorsionFingerprintsParams
    else:
        raise ValueError(
            f"Unknown fingerprint type: {fp_type}. Allowed types are: {FingerprintFactory.supported_types}"
        )
