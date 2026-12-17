"""Scikit-learn transformers that turn RDKit molecules into fingerprints and descriptors.

The classes in this module share one contract. ``transform`` takes a sequence of RDKit
``Mol`` objects and returns a two-dimensional ``float64`` array with one row per input, in
the input order. Entries that are not ``Mol`` objects (for example the ``None`` returned by
``Chem.MolFromSmiles`` for an invalid SMILES) are not computed and give a row of ``NaN``, so
the row count always matches the input. Handle these rows downstream, for example by imputing
or by dropping them. Every transformer is a scikit-learn estimator: ``fit`` learns nothing
from the data (it only marks the transformer as fitted), ``get_params``, ``set_params`` and
``sklearn.base.clone`` work, and ``get_feature_names_out`` returns the column names.

The module provides:

- :class:`MaccsFingerprints`: the 167 MACCS structural keys.
- :class:`FingerprintsGeneric`: any RDKit fingerprint generator, configured with a type name
  and a parameter dictionary. This is what the settings-driven pipeline builds.
- :class:`MorganFingerprints`, :class:`AtomPairFingerprints`, :class:`RDKitFingerprints` and
  :class:`TopologicalTorsionFingerprints`: :class:`FingerprintsGeneric` with explicit
  constructor arguments for the options of the matching RDKit generator.
- :class:`ChemicalDescriptors`: the RDKit 2D descriptors from ``rdkit.Chem.Descriptors``.

Bit and count fingerprints are folded to ``fpSize`` columns and named ``<type>_<i>``, for
example ``MorganFP_0``. ``use_counts=True`` (the default) returns counts, ``False`` returns
0/1 bits. ``include_chirality`` is accepted as an alias of RDKit's ``includeChirality`` option
wherever the generator has one.

Example:
    >>> from rdkit import Chem
    >>> import numpy as np
    >>> from mother.feature_generation.core import MorganFingerprints
    >>> mols = [Chem.MolFromSmiles("CCO"), None]  # None stands for an invalid molecule
    >>> features = MorganFingerprints(radius=2, fpSize=64).fit_transform(mols)
    >>> features.shape
    (2, 64)
    >>> bool(np.isnan(features[1]).all())
    True
"""

import logging
from abc import abstractmethod
from typing import Any, Iterable, List, Optional, Tuple, final

import numpy as np
from numpy.typing import ArrayLike
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import rdFingerprintGenerator as rdFG
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from mother import chem
from mother.feature_generation.fp_gen import FingerprintFactory

module_logger: logging.Logger = logging.getLogger(__name__)


class _TransformOnlyValidMols:
    """Mixin that computes features for valid RDKit molecules only and fills the rest with ``NaN``.

    Subclasses implement :meth:`_transform_molecules` and :meth:`get_output_dimension`. The
    final :meth:`transform` filters the input, calls them and puts the result back in the
    original row order.
    """

    @abstractmethod
    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        """Compute the features of molecules that are known to be valid.

        Args:
            valid_compounds: RDKit ``Mol`` objects. Entries that are not molecules have been
                removed already.

        Returns:
            An array with one row per molecule and :meth:`get_output_dimension` columns.

        Raises:
            NotImplementedError: Always, in the base class. Subclasses must override it.
        """
        raise NotImplementedError

    @final
    def transform(self, compounds: Iterable) -> np.ndarray:
        """Compute features for the valid RDKit molecules and fill the other rows with ``NaN``.

        An entry is valid if it is an instance of ``rdkit.Chem.Mol``. Only valid entries
        reach :meth:`_transform_molecules`.

        Args:
            compounds: A sequence of RDKit ``Mol`` objects. Other entries, such as ``None``,
                are allowed and give a ``NaN`` row. The input is flattened to one dimension.

        Returns:
            A ``float64`` array of shape ``(n_compounds, get_output_dimension())``. Rows of
            invalid entries are ``NaN``.
        """
        valid_compounds: ArrayLike = np.array(compounds).reshape(-1)
        mask_valid: ArrayLike = np.array([isinstance(compound, chem.Chem.Mol) for compound in valid_compounds])

        y = np.full((len(valid_compounds), self.get_output_dimension()), np.nan)
        y_valid = self._transform_molecules(valid_compounds[mask_valid])
        if len(y_valid) > 0:
            y[mask_valid, :] = y_valid
        return y

    @abstractmethod
    def get_output_dimension(self) -> int:
        """Return the number of feature columns produced per molecule.

        Returns:
            The number of columns of the array returned by ``transform``.

        Raises:
            NotImplementedError: Always, in the base class. Subclasses must override it.
        """
        raise NotImplementedError


class MaccsFingerprints(BaseEstimator, TransformerMixin, _TransformOnlyValidMols):
    """Calculate the MACCS structural keys of RDKit molecules.

    MACCS keys are a fixed set of 166 predefined substructure questions. RDKit returns them as a
    167-bit vector in which bit 0 is unused and always 0. The transformer has no parameters.

    The output is a ``float64`` array of shape ``(n_molecules, 167)`` with values 0 and 1.
    Entries that are not RDKit ``Mol`` objects give a row of ``NaN``. The columns are named
    ``maccs_0`` to ``maccs_166``.

    Example:
        >>> import numpy as np
        >>> from rdkit import Chem
        >>> from mother.feature_generation import MaccsFingerprints
        >>> mols = [Chem.MolFromSmiles("CCO"), None]
        >>> features = MaccsFingerprints().fit_transform(mols)
        >>> features.shape
        (2, 167)
        >>> bool(np.isnan(features[1]).all())  # the entry ``None`` gives a NaN row
        True
        >>> MaccsFingerprints().get_feature_names_out()[:2]
        ['maccs_0', 'maccs_1']
    """

    def get_output_dimension(self) -> int:
        """Return the number of MACCS columns.

        Returns:
            Always 167.
        """
        return 167

    def fit(self, *args, **kwargs) -> BaseEstimator:
        """Mark the transformer as fitted. Nothing is learned from the data.

        Args:
            *args: Ignored. Present for scikit-learn compatibility (``X``, ``y``).
            **kwargs: Ignored.

        Returns:
            The fitted transformer.
        """
        self.is_fitted_ = True
        return self

    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        """Calculate the MACCS keys of valid molecules.

        Args:
            valid_compounds: RDKit ``Mol`` objects.

        Returns:
            An array of shape ``(n_molecules, 167)`` with the key bits.

        Raises:
            NotFittedError: If ``fit`` was not called.
        """
        check_is_fitted(self, "is_fitted_")
        module_logger.info("Calculating MACCS fingerprints")
        return np.array([chem.maccs(compound) for compound in valid_compounds])

    def get_feature_names_out(self, *args, **kwargs) -> List[str]:
        """Return the names of the output columns.

        Args:
            *args: Ignored. Present for scikit-learn compatibility.
            **kwargs: Ignored.

        Returns:
            ``["maccs_0", ..., "maccs_166"]``.
        """
        return [f"maccs_{i}" for i in range(self.get_output_dimension())]


class FingerprintsGeneric(BaseEstimator, TransformerMixin, _TransformOnlyValidMols):
    """Calculate any RDKit fingerprint, chosen by a type name and a parameter dictionary.

    The transformer builds an RDKit fingerprint generator with :class:`FingerprintFactory` and
    applies it to every valid molecule. ``parameters`` are passed to the RDKit generator function
    as keyword arguments, so they use RDKit's option names (for example ``radius``,
    ``fpSize``, ``includeChirality``). The settings-driven feature pipeline builds this class
    from the ``model_dump()`` of the parameter models in :mod:`mother.feature_generation.config`.
    Use :class:`MorganFingerprints`, :class:`AtomPairFingerprints`, :class:`RDKitFingerprints` or
    :class:`TopologicalTorsionFingerprints` for explicit constructor arguments.

    The generator is created in ``transform``, not in ``fit``. The factory updates the
    ``parameters`` dictionary in place (see :class:`FingerprintFactory`): ``include_chirality``
    is renamed to ``includeChirality`` (except for ``"RDKitFP"``, which has no chirality
    option), and ``countSimulation=False`` and ``fpSize=2048`` are added if missing. ``fpSize``
    has to be in ``parameters`` before the first ``transform`` call, because the output width is
    read from it.

    The output is a ``float64`` array of shape ``(n_molecules, fpSize)``. Rows of entries that are
    not RDKit ``Mol`` objects are ``NaN``. The columns are named ``<fp_type>_<i>``, for example
    ``MorganFP_0``.

    Args:
        fp_type: The fingerprint type. One of ``"RDKitFP"``, ``"MorganFP"``, ``"AtomPairFP"`` and
            ``"TopologicalTorsionFP"`` (see ``FingerprintFactory.supported_types``). An unknown
            type raises ``ValueError`` in ``transform``.
        parameters: Keyword arguments of the RDKit generator function that matches ``fp_type``
            (``GetMorganGenerator``, ``GetAtomPairGenerator``, ``GetRDKitFPGenerator`` or
            ``GetTopologicalTorsionGenerator``). Must contain ``fpSize``, the number of columns.
            An option the generator does not know makes RDKit raise an error.
        use_counts: If ``True`` (default), return count vectors (``GetCountFingerprintAsNumPy``).
            If ``False``, return bit vectors with values 0 and 1 (``GetFingerprintAsNumPy``).

    Attributes:
        fp_type (str): The fingerprint type.
        parameters (dict): The generator keyword arguments, as updated by the factory.
        use_counts (bool): Whether counts or bits are returned.
        is_fitted_ (bool): ``True`` after ``fit``.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import FingerprintsGeneric
        >>> mols = [Chem.MolFromSmiles("CCO")]
        >>> generator = FingerprintsGeneric("MorganFP", {"radius": 2, "fpSize": 8}, use_counts=False)
        >>> generator.fit_transform(mols).tolist()
        [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]]
        >>> generator.get_feature_names_out()[:2]
        ['MorganFP_0', 'MorganFP_1']
    """

    def __init__(self, fp_type: str, parameters: dict, use_counts: bool = True) -> None:
        """Store the fingerprint type, generator parameters and count flag.

        Nothing is validated here. An unknown ``fp_type`` raises in ``transform``.

        Args:
            fp_type: The fingerprint type, for example ``"MorganFP"``.
            parameters: Keyword arguments of the RDKit generator function. Must contain ``fpSize``.
            use_counts: Return counts (``True``) or bits (``False``).
        """
        self.fp_type: str = fp_type
        self.parameters: dict = parameters
        self.use_counts: bool = use_counts

    def fit(self, *args, **kwargs) -> BaseEstimator:
        """Mark the transformer as fitted. Nothing is learned from the data.

        Args:
            *args: Ignored. Present for scikit-learn compatibility (``X``, ``y``).
            **kwargs: Ignored.

        Returns:
            The fitted transformer.
        """
        self.is_fitted_ = True
        return self

    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        """Calculate the fingerprints of valid molecules.

        If RDKit raises ``ValueError("Bad Conformer Id")`` for a molecule (an atom-pair
        fingerprint with ``use2D=False`` on a molecule without conformer), a conformer is
        embedded with :meth:`handle_bad_conformer` and the fingerprint is calculated again.

        Args:
            valid_compounds: RDKit ``Mol`` objects.

        Returns:
            An integer array of shape ``(n_molecules, fpSize)`` holding counts or bits.

        Raises:
            NotFittedError: If ``fit`` was not called.
            ValueError: If ``fp_type`` is unknown, or if RDKit fails with any other
                ``ValueError``.
        """
        check_is_fitted(self, "is_fitted_")
        module_logger.info(
            "Calculating %s fingerprints using parameters: %s",
            self.fp_type,
            self.parameters,
        )
        generator: rdFG.FingerprintGenerator64 = FingerprintFactory(
            self.fp_type, self.parameters
        ).get_fingerprint_generator()
        fingerprints: np.ndarray = np.empty((len(list(valid_compounds)), self.parameters["fpSize"]), dtype=np.int64)
        for idx, compound in enumerate(valid_compounds):
            try:
                if self.use_counts:
                    fingerprint = generator.GetCountFingerprintAsNumPy(compound)
                else:
                    fingerprint = generator.GetFingerprintAsNumPy(compound)
                fingerprints[idx] = fingerprint
            except ValueError as e:
                if str(e) == "Bad Conformer Id":
                    compound = self.handle_bad_conformer(compound, e)
                    if self.use_counts:
                        fingerprint = generator.GetCountFingerprintAsNumPy(compound)
                    else:
                        fingerprint = generator.GetFingerprintAsNumPy(compound)
                    fingerprints[idx] = fingerprint
                else:
                    raise
        return fingerprints

    def get_feature_names_out(self, *args, **kwargs) -> List[str]:
        """Return the names of the output columns.

        Args:
            *args: Ignored. Present for scikit-learn compatibility.
            **kwargs: Ignored.

        Returns:
            ``["<fp_type>_0", ..., "<fp_type>_<fpSize-1>"]``, for example ``["MorganFP_0", ...]``.

        Raises:
            KeyError: If ``parameters`` has no ``fpSize`` entry.
        """
        return [f"{self.fp_type}_{i}" for i in range(self.get_output_dimension())]

    def get_output_dimension(self) -> int:
        """Return the number of fingerprint columns.

        Returns:
            The value of ``parameters["fpSize"]``.

        Raises:
            KeyError: If ``parameters`` has no ``fpSize`` entry.
        """
        return self.parameters["fpSize"]

    def handle_bad_conformer(self, compound, error) -> Chem.rdchem.Mol:
        """Return a copy of a molecule with explicit hydrogens and an embedded 3D conformer.

        Called when a fingerprint that needs 3D coordinates fails with ``"Bad Conformer Id"``.
        The input molecule is not modified. A warning is logged. The conformer comes from
        ``AllChem.EmbedMolecule`` with its default settings, whose return value is not checked.
        If embedding fails, the fingerprint calculation that follows can fail again.

        Args:
            compound: The RDKit molecule without a usable conformer.
            error: The ``ValueError`` raised by RDKit. Only used for the log message.

        Returns:
            A new molecule with hydrogens added and, if embedding succeeded, one conformer.
        """
        module_logger.warning(f"Handling bad conformer for compound: {compound}, error: {error}")
        module_logger.debug("AtomPairFP requires a valid conformer, embedding one now")
        compound = Chem.AddHs(compound)
        AllChem.EmbedMolecule(compound)  # type: ignore
        return compound


def _resolve_include_chirality(include_chirality: bool, include_chirality_alias: Optional[bool]) -> bool:
    """Map ``include_chirality`` and the RDKit name ``includeChirality`` onto one value.

    ``MorganFingerprintsParams.model_dump()`` always sends ``includeChirality``. ``False`` is also
    the default of ``include_chirality``, so a lone ``includeChirality`` value is used in that case.
    Passing both names with different values, when ``include_chirality`` is ``True``, is an error.

    Args:
        include_chirality: The snake_case argument. Defaults to ``False`` in the constructors.
        include_chirality_alias: The RDKit-style argument, or ``None`` if it was not given.

    Returns:
        The chirality flag to use.

    Raises:
        ValueError: If the two values differ and ``include_chirality`` is ``True``.
    """
    if include_chirality_alias is None or include_chirality_alias == include_chirality:
        return include_chirality
    if not include_chirality:
        return include_chirality_alias
    raise ValueError(
        "include_chirality and includeChirality disagree "
        f"({include_chirality} vs {include_chirality_alias}). Pass only one."
    )


class _ChiralityAliasMixin(FingerprintsGeneric):
    """Keep ``include_chirality`` and RDKit's ``includeChirality`` as one value.

    Both names are constructor arguments of the subclasses, so ``get_params`` returns both. The
    mixin keeps them equal in ``set_params`` and checks them in ``fit``, and it rebuilds the
    generator ``parameters`` from the attributes in ``fit``.
    """

    include_chirality: bool
    includeChirality: bool
    parameters: dict

    def _generator_parameters(self) -> dict:
        """Build the RDKit generator keyword arguments from the current attributes.

        Returns:
            A dictionary of generator options, keyed by RDKit's option names.

        Raises:
            NotImplementedError: Always, in the mixin. Subclasses must override it.
        """
        raise NotImplementedError

    def set_params(self, **params: Any) -> BaseEstimator:
        """Set parameters and keep ``include_chirality`` and ``includeChirality`` equal.

        If only one of the two names is given, the other is set to the same value. Setting
        one name does not rebuild ``parameters``. That happens in ``fit``.

        Args:
            **params: Estimator parameters, as for ``sklearn.base.BaseEstimator.set_params``.

        Returns:
            The estimator.

        Raises:
            ValueError: If both names are given with different values.
        """
        if "includeChirality" in params and "include_chirality" in params:
            if params["includeChirality"] != params["include_chirality"]:
                raise ValueError(
                    "include_chirality and includeChirality disagree "
                    f"({params['include_chirality']} vs {params['includeChirality']}). Pass only one."
                )
        elif "includeChirality" in params:
            params["include_chirality"] = params["includeChirality"]
        elif "include_chirality" in params:
            params["includeChirality"] = params["include_chirality"]
        return BaseEstimator.set_params(self, **params)

    def fit(self, *args: Any, **kwargs: Any) -> BaseEstimator:
        """Rebuild the generator parameters from the attributes and mark the transformer as fitted.

        Nothing is learned from the data. Rebuilding makes values changed with ``set_params``
        or attribute assignment take effect.

        Args:
            *args: Ignored. Present for scikit-learn compatibility (``X``, ``y``).
            **kwargs: Ignored.

        Returns:
            The fitted transformer.

        Raises:
            ValueError: If ``include_chirality`` and ``includeChirality`` have different values.
        """
        if self.includeChirality != self.include_chirality:
            raise ValueError(
                "include_chirality and includeChirality disagree "
                f"({self.include_chirality} vs {self.includeChirality}). Pass only one."
            )
        self.parameters = self._generator_parameters()
        return super().fit(*args, **kwargs)


class MorganFingerprints(_ChiralityAliasMixin):
    """Calculate Morgan (circular, ECFP-like) fingerprints of RDKit molecules.

    A Morgan fingerprint describes every atom by its environment up to ``radius`` bonds. The
    environments are hashed and folded into ``fpSize`` columns. The class wraps RDKit's
    ``GetMorganGenerator`` and passes all generator options through, so they take effect. The
    explicit arguments use RDKit's option names and match ``MorganFingerprintsParams``;
    ``include_chirality`` is the snake_case alias of RDKit's ``includeChirality``.

    ``use_counts`` decides between a count vector and a bit vector. It is separate from
    ``countSimulation``, which is an RDKit option for bit vectors. Count fingerprints
    (``use_counts=True``) are the default.

    The options are constructor parameters, so ``get_params``, ``set_params`` and
    ``sklearn.base.clone`` keep them. ``fit`` rebuilds the generator ``parameters`` from the current
    attribute values, so run ``fit`` after changing a value with ``set_params``. An unknown keyword
    argument raises ``TypeError``, as for any Python function.

    The output is a ``float64`` array of shape ``(n_molecules, fpSize)``. Rows of entries that are
    not RDKit ``Mol`` objects are ``NaN``. The columns are named ``MorganFP_0`` to
    ``MorganFP_<fpSize-1>``.

    Args:
        radius: Number of iterations used to grow the environments, that is the largest
            environment radius in bonds. ``radius=2`` corresponds to ECFP4. Default 2 (RDKit's
            own default is 3).
        fpSize: Number of columns. Default 2048.
        include_chirality: Add chirality information to the atom invariants. Default ``False``.
            Alias of ``includeChirality``.
        use_counts: ``True`` (default) returns counts, ``False`` returns bits (0 and 1).
        countSimulation: Use RDKit's count simulation. Count simulation represents a count by
            several bits of a bit vector. Default ``False``.
        useBondTypes: Include bond types in the default bond invariants. Default ``True``.
        includeRedundantEnvironments: Keep environments that cover the same atoms as an
            environment already seen. Default ``False``.
        includeRingMembership: Include ring membership in the default atom invariants.
            Default ``True``.
        onlyNonzeroInvariants: RDKit option that restricts the fingerprint to atoms with
            nonzero invariants. Default ``False``.
        countBounds: Bounds for count simulation. The corresponding bit is set if the count is
            higher than the bound at that position. ``None`` (default) leaves RDKit's default.
        atomInvariantsGenerator: RDKit atom-invariants generator that replaces the default atom
            invariants. ``None`` (default) uses RDKit's default.
        bondInvariantsGenerator: RDKit bond-invariants generator that replaces the default bond
            invariants. ``None`` (default) uses RDKit's default.
        includeChirality: RDKit spelling of ``include_chirality``. ``None`` (default) means it was
            not given. If only one of the two names is given, that value is used. If both are
            given, they must agree, unless ``include_chirality`` is ``False``, in which case
            ``includeChirality`` is used.

    Attributes:
        include_chirality (bool): The resolved chirality flag.
        includeChirality (bool): The same value, under RDKit's name.
        parameters (dict): Keyword arguments of ``GetMorganGenerator``, refreshed in ``fit``.
        fp_type (str): ``"MorganFP"``.
        is_fitted_ (bool): ``True`` after ``fit``.

    Raises:
        ValueError: In the constructor, if ``include_chirality`` is ``True`` and
            ``includeChirality`` is ``False``.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import MorganFingerprints
        >>> mols = [Chem.MolFromSmiles("CCO"), None]
        >>> generator = MorganFingerprints(radius=2, fpSize=8)
        >>> generator.fit_transform(mols).tolist()  # the entry ``None`` gives a NaN row
        [[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0], [nan, nan, nan, nan, nan, nan, nan, nan]]
        >>> MorganFingerprints(includeChirality=True).include_chirality
        True
        >>> float(MorganFingerprints(fpSize=8, use_counts=False).fit_transform(mols[:1]).max())
        1.0
    """

    def __init__(
        self,
        radius: int = 2,
        fpSize: int = 2048,
        include_chirality: bool = False,
        use_counts: bool = True,
        countSimulation: bool = False,
        useBondTypes: bool = True,
        includeRedundantEnvironments: bool = False,
        includeRingMembership: bool = True,
        onlyNonzeroInvariants: bool = False,
        countBounds: Optional[Any] = None,
        atomInvariantsGenerator: Optional[Any] = None,
        bondInvariantsGenerator: Optional[Any] = None,
        includeChirality: Optional[bool] = None,
    ) -> None:
        """Store the Morgan generator options. See the class docstring for the parameters.

        Raises:
            ValueError: If ``include_chirality`` is ``True`` and ``includeChirality`` is ``False``.
        """
        resolved_chirality = _resolve_include_chirality(include_chirality, includeChirality)
        self.radius = radius
        self.fpSize = fpSize
        self.include_chirality = resolved_chirality
        self.includeChirality = resolved_chirality
        self.use_counts = use_counts
        self.countSimulation = countSimulation
        self.useBondTypes = useBondTypes
        self.includeRedundantEnvironments = includeRedundantEnvironments
        self.includeRingMembership = includeRingMembership
        self.onlyNonzeroInvariants = onlyNonzeroInvariants
        self.countBounds = countBounds
        self.atomInvariantsGenerator = atomInvariantsGenerator
        self.bondInvariantsGenerator = bondInvariantsGenerator
        super().__init__("MorganFP", self._generator_parameters(), use_counts=use_counts)

    def _generator_parameters(self) -> dict:
        """Build the keyword arguments of ``rdFingerprintGenerator.GetMorganGenerator``.

        Returns:
            A dictionary with ``radius``, ``fpSize``, ``includeChirality``, ``countSimulation``,
            ``useBondTypes``, ``includeRedundantEnvironments``, ``includeRingMembership``,
            ``onlyNonzeroInvariants``, ``countBounds``, ``atomInvariantsGenerator`` and
            ``bondInvariantsGenerator``.
        """
        return {
            "radius": self.radius,
            "fpSize": self.fpSize,
            "includeChirality": self.include_chirality,
            "countSimulation": self.countSimulation,
            "useBondTypes": self.useBondTypes,
            "includeRedundantEnvironments": self.includeRedundantEnvironments,
            "includeRingMembership": self.includeRingMembership,
            "onlyNonzeroInvariants": self.onlyNonzeroInvariants,
            "countBounds": self.countBounds,
            "atomInvariantsGenerator": self.atomInvariantsGenerator,
            "bondInvariantsGenerator": self.bondInvariantsGenerator,
        }


class AtomPairFingerprints(_ChiralityAliasMixin):
    """Calculate atom-pair fingerprints of RDKit molecules.

    An atom-pair fingerprint describes every pair of atoms by the two atom invariants and the
    distance between them, from ``minDistance`` to ``maxDistance`` bonds. The pairs are hashed
    and folded into ``fpSize`` columns. The class wraps RDKit's ``GetAtomPairGenerator``.

    Defaults match RDKit's ``GetAtomPairGenerator``, ``AtomPairFingerprintsParams`` and
    ``FingerprintsGeneric("AtomPairFP")``: ``use2D=True`` (2D distance matrix, no conformer
    needed). ``countSimulation=False`` is set explicitly, because RDKit's own default is ``True``.
    ``use_counts=True`` is the default, so the transform returns a count vector. With
    ``use2D=False`` the 3D distance matrix is used. A molecule without conformer then gets one
    embedded (see :meth:`FingerprintsGeneric.handle_bad_conformer`).

    The options are constructor parameters, so ``get_params``, ``set_params`` and
    ``sklearn.base.clone`` keep them. ``fit`` rebuilds the generator ``parameters`` from the
    current attribute values. An unknown keyword argument raises ``TypeError``.

    The output is a ``float64`` array of shape ``(n_molecules, fpSize)``. Rows of entries that are
    not RDKit ``Mol`` objects are ``NaN``. The columns are named ``AtomPairFP_0`` to
    ``AtomPairFP_<fpSize-1>``.

    Args:
        minDistance: Minimum distance, in bonds, between the atoms of a pair. Default 1.
        maxDistance: Maximum distance, in bonds, between the atoms of a pair. Default 30.
        fpSize: Number of columns. Default 2048.
        include_chirality: Use chirality in the atom invariants. Default ``False``. RDKit ignores
            it if ``atomInvariantsGenerator`` is given. Alias of ``includeChirality``.
        use_counts: ``True`` (default) returns counts, ``False`` returns bits (0 and 1).
        use2D: Use the 2D (topological) distance matrix. Default ``True``. ``False`` uses 3D
            distances.
        countSimulation: Use RDKit's count simulation. Count simulation represents a count by
            several bits of a bit vector. Default ``False``.
        countBounds: Bounds for count simulation. The corresponding bit is set if the count is
            higher than the bound at that position. ``None`` (default) leaves RDKit's default.
        atomInvariantsGenerator: RDKit atom-invariants generator that replaces the default atom
            invariants. ``None`` (default) uses RDKit's default.
        includeChirality: RDKit spelling of ``include_chirality``. ``None`` (default) means it was
            not given. If only one of the two names is given, that value is used. If both are
            given, they must agree, unless ``include_chirality`` is ``False``, in which case
            ``includeChirality`` is used.

    Attributes:
        include_chirality (bool): The resolved chirality flag.
        includeChirality (bool): The same value, under RDKit's name.
        parameters (dict): Keyword arguments of ``GetAtomPairGenerator``, refreshed in ``fit``.
        fp_type (str): ``"AtomPairFP"``.
        is_fitted_ (bool): ``True`` after ``fit``.

    Raises:
        ValueError: In the constructor, if ``include_chirality`` is ``True`` and
            ``includeChirality`` is ``False``.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import AtomPairFingerprints
        >>> mols = [Chem.MolFromSmiles("CCO")]
        >>> features = AtomPairFingerprints(fpSize=64).fit_transform(mols)
        >>> features.shape
        (1, 64)
        >>> AtomPairFingerprints(fpSize=64).get_feature_names_out()[:2]
        ['AtomPairFP_0', 'AtomPairFP_1']
    """

    def __init__(
        self,
        minDistance: int = 1,
        maxDistance: int = 30,
        fpSize: int = 2048,
        include_chirality: bool = False,
        use_counts: bool = True,
        use2D: bool = True,
        countSimulation: bool = False,
        countBounds: Optional[Any] = None,
        atomInvariantsGenerator: Optional[Any] = None,
        includeChirality: Optional[bool] = None,
    ) -> None:
        """Store the atom-pair generator options. See the class docstring for the parameters.

        Raises:
            ValueError: If ``include_chirality`` is ``True`` and ``includeChirality`` is ``False``.
        """
        resolved_chirality = _resolve_include_chirality(include_chirality, includeChirality)
        self.minDistance = minDistance
        self.maxDistance = maxDistance
        self.fpSize = fpSize
        self.include_chirality = resolved_chirality
        self.includeChirality = resolved_chirality
        self.use_counts = use_counts
        self.use2D = use2D
        self.countSimulation = countSimulation
        self.countBounds = countBounds
        self.atomInvariantsGenerator = atomInvariantsGenerator
        super().__init__("AtomPairFP", self._generator_parameters(), use_counts=use_counts)

    def _generator_parameters(self) -> dict:
        """Build the keyword arguments of ``rdFingerprintGenerator.GetAtomPairGenerator``.

        Returns:
            A dictionary with ``minDistance``, ``maxDistance``, ``fpSize``, ``includeChirality``,
            ``use2D``, ``countSimulation``, ``countBounds`` and ``atomInvariantsGenerator``.
        """
        return {
            "minDistance": self.minDistance,
            "maxDistance": self.maxDistance,
            "fpSize": self.fpSize,
            "includeChirality": self.include_chirality,
            "use2D": self.use2D,
            "countSimulation": self.countSimulation,
            "countBounds": self.countBounds,
            "atomInvariantsGenerator": self.atomInvariantsGenerator,
        }


class RDKitFingerprints(FingerprintsGeneric):
    """Calculate RDKit path (topological) fingerprints of RDKit molecules.

    The RDKit fingerprint hashes the linear and branched subgraphs of a molecule with
    ``minPath`` to ``maxPath`` bonds and sets ``numBitsPerFeature`` bits per subgraph in a vector
    of ``fpSize`` columns. The class wraps RDKit's ``GetRDKitFPGenerator``. This generator has no
    chirality option.

    Defaults match ``RDKitFingerprintsParams``. ``use_counts=True`` is the default, so the
    transform returns a count vector. ``countSimulation`` is an RDKit option for bit vectors
    and does not replace ``use_counts``.

    The options are constructor parameters, so ``get_params``, ``set_params`` and
    ``sklearn.base.clone`` keep them. ``fit`` rebuilds the generator ``parameters`` from the
    current attribute values. An unknown keyword argument raises ``TypeError``.

    The output is a ``float64`` array of shape ``(n_molecules, fpSize)``. Rows of entries that are
    not RDKit ``Mol`` objects are ``NaN``. The columns are named ``RDKitFP_0`` to
    ``RDKitFP_<fpSize-1>``.

    Args:
        minPath: Minimum path length, in bonds. Default 1.
        maxPath: Maximum path length, in bonds. Default 7.
        fpSize: Number of columns. Default 2048.
        useHs: Include hydrogens in the paths, if the molecule has explicit hydrogens.
            Default ``True``.
        branchedPaths: Generate branched subgraphs, not only linear paths. Default ``True``.
        useBondOrder: Include bond orders in the path hashes. Default ``True``.
        numBitsPerFeature: Number of bits set per path or subgraph. Default 2.
        use_counts: ``True`` (default) returns counts, ``False`` returns bits (0 and 1).
        countSimulation: Use RDKit's count simulation. Count simulation represents a count by
            several bits of a bit vector. Default ``False``.
        countBounds: Bounds for count simulation. The corresponding bit is set if the count is
            higher than the bound at that position. ``None`` (default) leaves RDKit's default.
        atomInvariantsGenerator: RDKit atom-invariants generator that replaces the default atom
            invariants. ``None`` (default) uses RDKit's default.

    Attributes:
        parameters (dict): Keyword arguments of ``GetRDKitFPGenerator``, refreshed in ``fit``.
        fp_type (str): ``"RDKitFP"``.
        is_fitted_ (bool): ``True`` after ``fit``.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import RDKitFingerprints
        >>> mols = [Chem.MolFromSmiles("CCO")]
        >>> generator = RDKitFingerprints(maxPath=5, fpSize=8, use_counts=False)
        >>> generator.fit_transform(mols).shape
        (1, 8)
        >>> generator.get_feature_names_out()[:2]
        ['RDKitFP_0', 'RDKitFP_1']
    """

    def __init__(
        self,
        minPath: int = 1,
        maxPath: int = 7,
        fpSize: int = 2048,
        useHs: bool = True,
        branchedPaths: bool = True,
        useBondOrder: bool = True,
        numBitsPerFeature: int = 2,
        use_counts: bool = True,
        countSimulation: bool = False,
        countBounds: Optional[Any] = None,
        atomInvariantsGenerator: Optional[Any] = None,
    ) -> None:
        """Store the RDKit path generator options. See the class docstring for the parameters."""
        self.minPath = minPath
        self.maxPath = maxPath
        self.fpSize = fpSize
        self.useHs = useHs
        self.branchedPaths = branchedPaths
        self.useBondOrder = useBondOrder
        self.numBitsPerFeature = numBitsPerFeature
        self.use_counts = use_counts
        self.countSimulation = countSimulation
        self.countBounds = countBounds
        self.atomInvariantsGenerator = atomInvariantsGenerator
        super().__init__("RDKitFP", self._generator_parameters(), use_counts=use_counts)

    def _generator_parameters(self) -> dict:
        """Build the keyword arguments of ``rdFingerprintGenerator.GetRDKitFPGenerator``.

        Returns:
            A dictionary with ``minPath``, ``maxPath``, ``fpSize``, ``useHs``, ``branchedPaths``,
            ``useBondOrder``, ``numBitsPerFeature``, ``countSimulation``, ``countBounds`` and
            ``atomInvariantsGenerator``.
        """
        return {
            "minPath": self.minPath,
            "maxPath": self.maxPath,
            "fpSize": self.fpSize,
            "useHs": self.useHs,
            "branchedPaths": self.branchedPaths,
            "useBondOrder": self.useBondOrder,
            "numBitsPerFeature": self.numBitsPerFeature,
            "countSimulation": self.countSimulation,
            "countBounds": self.countBounds,
            "atomInvariantsGenerator": self.atomInvariantsGenerator,
        }

    def fit(self, *args: Any, **kwargs: Any) -> BaseEstimator:
        """Rebuild the generator parameters from the attributes and mark the transformer as fitted.

        Nothing is learned from the data. Rebuilding makes values changed with ``set_params``
        or attribute assignment take effect.

        Args:
            *args: Ignored. Present for scikit-learn compatibility (``X``, ``y``).
            **kwargs: Ignored.

        Returns:
            The fitted transformer.
        """
        self.parameters = self._generator_parameters()
        return super().fit(*args, **kwargs)


class TopologicalTorsionFingerprints(_ChiralityAliasMixin):
    """Calculate topological-torsion fingerprints of RDKit molecules.

    A topological torsion is a path of ``torsionAtomCount`` bonded atoms, described by the
    invariants of its atoms. The torsions are hashed and folded into ``fpSize`` columns. The class
    wraps RDKit's ``GetTopologicalTorsionGenerator``.

    Defaults match ``TopologicalTorsionFingerprintsParams``, including ``countSimulation=False``
    (RDKit's own default is ``True``). ``use_counts=True`` is the default, so the transform
    returns a count vector.

    The options are constructor parameters, so ``get_params``, ``set_params`` and
    ``sklearn.base.clone`` keep them. ``fit`` rebuilds the generator ``parameters`` from the
    current attribute values. An unknown keyword argument raises ``TypeError``.

    The output is a ``float64`` array of shape ``(n_molecules, fpSize)``. Rows of entries that are
    not RDKit ``Mol`` objects are ``NaN``. The columns are named ``TopologicalTorsionFP_0`` to
    ``TopologicalTorsionFP_<fpSize-1>``.

    Args:
        torsionAtomCount: Number of atoms in a torsion. Default 4.
        fpSize: Number of columns. Default 2048.
        include_chirality: Include chirality in the default atom invariants and in the
            fingerprint arguments. Default ``False``. Alias of ``includeChirality``.
        use_counts: ``True`` (default) returns counts, ``False`` returns bits (0 and 1).
        countSimulation: Use RDKit's count simulation. Count simulation represents a count by
            several bits of a bit vector. Default ``False``.
        countBounds: Bounds for count simulation. The corresponding bit is set if the count is
            higher than the bound at that position. ``None`` (default) leaves RDKit's default.
        atomInvariantsGenerator: RDKit atom-invariants generator that replaces the default atom
            invariants. ``None`` (default) uses RDKit's default.
        includeChirality: RDKit spelling of ``include_chirality``. ``None`` (default) means it was
            not given. If only one of the two names is given, that value is used. If both are
            given, they must agree, unless ``include_chirality`` is ``False``, in which case
            ``includeChirality`` is used.

    Attributes:
        include_chirality (bool): The resolved chirality flag.
        includeChirality (bool): The same value, under RDKit's name.
        parameters (dict): Keyword arguments of ``GetTopologicalTorsionGenerator``, refreshed
            in ``fit``.
        fp_type (str): ``"TopologicalTorsionFP"``.
        is_fitted_ (bool): ``True`` after ``fit``.

    Raises:
        ValueError: In the constructor, if ``include_chirality`` is ``True`` and
            ``includeChirality`` is ``False``.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import TopologicalTorsionFingerprints
        >>> mols = [Chem.MolFromSmiles("CCCC")]
        >>> generator = TopologicalTorsionFingerprints(fpSize=32)
        >>> generator.fit_transform(mols).shape
        (1, 32)
        >>> int(generator.transform(mols).sum())
        1
    """

    def __init__(
        self,
        torsionAtomCount: int = 4,
        fpSize: int = 2048,
        include_chirality: bool = False,
        use_counts: bool = True,
        countSimulation: bool = False,
        countBounds: Optional[Any] = None,
        atomInvariantsGenerator: Optional[Any] = None,
        includeChirality: Optional[bool] = None,
    ) -> None:
        """Store the topological-torsion generator options. See the class docstring.

        Raises:
            ValueError: If ``include_chirality`` is ``True`` and ``includeChirality`` is ``False``.
        """
        resolved_chirality = _resolve_include_chirality(include_chirality, includeChirality)
        self.torsionAtomCount = torsionAtomCount
        self.fpSize = fpSize
        self.include_chirality = resolved_chirality
        self.includeChirality = resolved_chirality
        self.use_counts = use_counts
        self.countSimulation = countSimulation
        self.countBounds = countBounds
        self.atomInvariantsGenerator = atomInvariantsGenerator
        super().__init__("TopologicalTorsionFP", self._generator_parameters(), use_counts=use_counts)

    def _generator_parameters(self) -> dict:
        """Build the keyword arguments of ``rdFingerprintGenerator.GetTopologicalTorsionGenerator``.

        Returns:
            A dictionary with ``torsionAtomCount``, ``fpSize``, ``includeChirality``,
            ``countSimulation``, ``countBounds`` and ``atomInvariantsGenerator``.
        """
        return {
            "torsionAtomCount": self.torsionAtomCount,
            "fpSize": self.fpSize,
            "includeChirality": self.include_chirality,
            "countSimulation": self.countSimulation,
            "countBounds": self.countBounds,
            "atomInvariantsGenerator": self.atomInvariantsGenerator,
        }


class ChemicalDescriptors(BaseEstimator, TransformerMixin, _TransformOnlyValidMols):
    """Calculate RDKit 2D chemical descriptors of RDKit molecules.

    The descriptors are the functions listed in ``rdkit.Chem.Descriptors.descList`` (molecular
    weight, ``TPSA``, ``MolLogP``, fragment counts ``fr_*`` and so on). Which ones are
    calculated is decided in ``fit``: the transformer is fitted by resolving ``descriptor_list``.
    Use ``transform`` only after ``fit``. Before that, ``get_output_dimension``,
    ``get_feature_names_out`` and ``transform`` raise ``NotFittedError`` if ``descriptor_list`` is
    ``None`` or empty.

    The output is a ``float64`` array of shape ``(n_molecules, len(descriptor_list))``. Rows of
    entries that are not RDKit ``Mol`` objects are ``NaN``. If RDKit fails for one descriptor of
    a valid molecule, the error is logged and that single value is ``NaN``. The columns are named
    ``<descriptor_prefix><descriptor name>``, for example ``MolWt``.

    Args:
        omit_prefixes: Descriptors whose name starts with one of these prefixes are left out
            when all descriptors are used, for example ``("fr_",)`` to drop the fragment counts.
            Ignored if ``descriptor_list`` is given. Default ``()``.
        descriptor_prefix: Prefix added to every column name. Default ``""``.
        descriptor_list: Names of the descriptors to calculate, as in
            ``rdkit.Chem.Descriptors.descList``. ``None`` or an empty list (default) means all
            descriptors, without those matched by ``omit_prefixes``. A name that RDKit does
            not know raises ``KeyError`` in ``transform``.

    Attributes:
        omit_prefixes (Tuple[str, ...]): The prefixes to omit.
        descriptor_prefix (str): The column-name prefix.
        descriptor_list (Optional[List[str]]): The descriptor names. ``fit`` replaces ``None`` or
            an empty list by the resolved list of all descriptors, so this attribute changes
            when the transformer is fitted. Later changes of ``omit_prefixes`` then have no effect
            on a fitted instance.

    Example:
        >>> from rdkit import Chem
        >>> from mother.feature_generation import ChemicalDescriptors
        >>> mols = [Chem.MolFromSmiles("CCO"), None]
        >>> descriptors = ChemicalDescriptors(descriptor_list=["MolWt", "TPSA"], descriptor_prefix="rd_")
        >>> descriptors.fit_transform(mols).tolist()
        [[46.069, 20.23], [nan, nan]]
        >>> descriptors.get_feature_names_out()
        ['rd_MolWt', 'rd_TPSA']
    """

    def __init__(
        self,
        omit_prefixes: Tuple[str, ...] = (),
        descriptor_prefix: str = "",
        descriptor_list: Optional[List[str]] = None,
    ):
        """Store the descriptor selection. See the class docstring for the parameters.

        Nothing is resolved or validated here. ``fit`` resolves ``descriptor_list``.
        """
        self.omit_prefixes: Tuple[str, ...] = omit_prefixes
        self.descriptor_prefix: str = descriptor_prefix
        self.descriptor_list: Optional[List[str]] = descriptor_list

    def _check_descriptor_list(self):
        """Check that ``descriptor_list`` is set and not empty.

        Raises:
            NotFittedError: If ``descriptor_list`` is ``None`` or an empty list, that is if
                ``fit`` has not resolved it yet.
        """
        if not self.descriptor_list:
            raise NotFittedError(
                "This ChemicalDescriptors instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator."
            )

    def fit(self, *args, **kwargs):
        """Resolve the list of descriptors to calculate.

        If ``descriptor_list`` is ``None`` or empty, it is set to the names of all RDKit
        descriptors (``rdkit.Chem.Descriptors.descList``) that do not start with one of
        ``omit_prefixes``. Nothing is learned from the data.

        Args:
            *args: Ignored. Present for scikit-learn compatibility (``X``, ``y``).
            **kwargs: Ignored.

        Returns:
            The fitted transformer.
        """
        # Ensure descriptor_list is resolved during fit
        if not self.descriptor_list:
            self.descriptor_list = [
                descriptor
                for descriptor, _ in Descriptors.descList
                if not any(descriptor.startswith(prefix) for prefix in self.omit_prefixes)
            ]
        return self

    def get_output_dimension(self) -> int:
        """Return the number of descriptors to calculate.

        Returns:
            The length of ``descriptor_list``.

        Raises:
            NotFittedError: If ``descriptor_list`` is ``None`` or empty.
        """
        self._check_descriptor_list()
        return len(self.descriptor_list)

    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        """Calculate the descriptors of valid RDKit molecules.

        A descriptor that fails with an RDKit exception is logged and set to ``NaN``.

        Args:
            valid_compounds: RDKit ``Mol`` objects.

        Returns:
            A ``float64`` array of shape ``(n_molecules, len(descriptor_list))``.

        Raises:
            NotFittedError: If ``descriptor_list`` is ``None`` or empty.
            KeyError: If ``descriptor_list`` contains a name that is not an RDKit descriptor.
        """
        self._check_descriptor_list()
        phys_chem_properties = np.full((len(list(valid_compounds)), self.get_output_dimension()), np.nan)

        # Resolve descriptor functions dynamically as only strings were stored
        descriptor_functions = {
            descriptor: func for descriptor, func in Descriptors.descList if descriptor in self.descriptor_list
        }

        for mol_idx, mol_ in enumerate(valid_compounds):
            for i, descriptor in enumerate(self.descriptor_list):
                func = descriptor_functions[descriptor]
                try:
                    module_logger.debug("Using function %s", descriptor)
                    phys_chem_properties[mol_idx, i] = chem.calculate_descriptor(func, mol_)
                except chem.RDKitException as exc:
                    chem.handle_rdkit_exception(
                        col_id=mol_idx,
                        name=f"mother.preprocessing.add_descriptors -> {descriptor}",
                        exception=exc,
                    )
                    phys_chem_properties[mol_idx, i] = np.nan

        return phys_chem_properties

    def get_feature_names_out(self, *args, **kwargs) -> List[str]:
        """Return the names of the output columns.

        Args:
            *args: Ignored. Present for scikit-learn compatibility.
            **kwargs: Ignored.

        Returns:
            ``descriptor_prefix`` followed by each descriptor name, in the order of
            ``descriptor_list``.

        Raises:
            NotFittedError: If ``descriptor_list`` is ``None`` or empty.
        """
        self._check_descriptor_list()
        return [f"{self.descriptor_prefix}{desc}" for desc in self.descriptor_list]
