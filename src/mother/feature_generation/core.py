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
    """helper class for transforming only valid rdkit-mols, and putting np.nan in the rest"""

    @abstractmethod
    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        raise NotImplementedError

    @final
    def transform(self, compounds: Iterable) -> np.ndarray:
        """helper function for passing only valid rdkit-mols to the transformation function"""
        valid_compounds: ArrayLike = np.array(compounds).reshape(-1)
        mask_valid: ArrayLike = np.array([isinstance(compound, chem.Chem.Mol) for compound in valid_compounds])

        y = np.full((len(valid_compounds), self.get_output_dimension()), np.nan)
        y_valid = self._transform_molecules(valid_compounds[mask_valid])
        if len(y_valid) > 0:
            y[mask_valid, :] = y_valid
        return y

    @abstractmethod
    def get_output_dimension(self) -> int:
        raise NotImplementedError


class MaccsFingerprints(BaseEstimator, TransformerMixin, _TransformOnlyValidMols):
    """calculates MACCS fingerprints from rdkit-mol objects"""

    def get_output_dimension(self) -> int:
        return 167

    def fit(self, *args, **kwargs) -> BaseEstimator:
        self.is_fitted_ = True
        return self

    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        check_is_fitted(self, "is_fitted_")
        module_logger.info("Calculating MACCS fingerprints")
        return np.array([chem.maccs(compound) for compound in valid_compounds])

    def get_feature_names_out(self, *args, **kwargs) -> List[str]:
        return [f"maccs_{i}" for i in range(self.get_output_dimension())]


class FingerprintsGeneric(BaseEstimator, TransformerMixin, _TransformOnlyValidMols):
    """calculates fingerprints from rdkit-mol objects
    the type and configuration of the fingerprint is determined by the parameters
    """

    def __init__(self, fp_type: str, parameters: dict, use_counts: bool = True) -> None:
        self.fp_type: str = fp_type
        self.parameters: dict = parameters
        self.use_counts: bool = use_counts

    def fit(self, *args, **kwargs) -> BaseEstimator:
        self.is_fitted_ = True
        return self

    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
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
        return [f"{self.fp_type}_{i}" for i in range(self.get_output_dimension())]

    def get_output_dimension(self) -> int:
        return self.parameters["fpSize"]

    def handle_bad_conformer(self, compound, error) -> Chem.rdchem.Mol:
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
    """Keep ``include_chirality`` and RDKit's ``includeChirality`` as one value."""

    include_chirality: bool
    includeChirality: bool
    parameters: dict

    def _generator_parameters(self) -> dict:
        raise NotImplementedError

    def set_params(self, **params: Any) -> BaseEstimator:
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
        if self.includeChirality != self.include_chirality:
            raise ValueError(
                "include_chirality and includeChirality disagree "
                f"({self.include_chirality} vs {self.includeChirality}). Pass only one."
            )
        self.parameters = self._generator_parameters()
        return super().fit(*args, **kwargs)


class MorganFingerprints(_ChiralityAliasMixin):
    """Morgan fingerprints, including the generator options of ``GetMorganGenerator``.

    ``radius``, ``fpSize``, ``include_chirality``, and ``use_counts`` keep their previous
    defaults. The remaining arguments are RDKit Morgan generator options and use RDKit's names,
    matching ``MorganFingerprintsParams``. ``includeChirality`` is the RDKit spelling of
    ``include_chirality``. ``use_counts`` chooses a count vector or a bit vector and is separate
    from ``countSimulation``. Count fingerprints (``use_counts=True``) are the default.

    An unknown keyword raises ``TypeError``. These options are constructor parameters, so
    ``set_params``, ``get_params``, and ``sklearn.base.clone`` keep them.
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
    """Atom-pair fingerprints, including the generator options of ``GetAtomPairGenerator``.

    Defaults match RDKit's ``GetAtomPairGenerator`` and ``FingerprintsGeneric("AtomPairFP")``:
    ``use2D=True`` (2D distance matrix, no conformer needed). ``countSimulation=False`` is set
    explicitly. ``AtomPairFingerprintsParams`` keeps its own default of ``use2D=False``; pass it
    through ``model_dump()`` to use that. ``use_counts=True`` is the default, so the transform
    returns a count vector. ``includeChirality`` is the RDKit spelling of ``include_chirality``.
    An unknown keyword raises ``TypeError``.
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
    """RDKit path fingerprints, including the generator options of ``GetRDKitFPGenerator``.

    Defaults match ``RDKitFingerprintsParams``. ``use_counts=True`` is the default, so the
    transform returns a count vector. ``countSimulation`` folds counts into a bit fingerprint and
    does not replace ``use_counts``. An unknown keyword raises ``TypeError``.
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
        self.parameters = self._generator_parameters()
        return super().fit(*args, **kwargs)


class TopologicalTorsionFingerprints(_ChiralityAliasMixin):
    """Topological-torsion fingerprints from ``GetTopologicalTorsionGenerator``.

    Defaults match ``TopologicalTorsionFingerprintsParams``, including ``countSimulation=False``.
    ``use_counts=True`` is the default, so the transform returns a count vector.
    ``includeChirality`` is the RDKit spelling of ``include_chirality``. An unknown keyword raises
    ``TypeError``.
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
        return {
            "torsionAtomCount": self.torsionAtomCount,
            "fpSize": self.fpSize,
            "includeChirality": self.include_chirality,
            "countSimulation": self.countSimulation,
            "countBounds": self.countBounds,
            "atomInvariantsGenerator": self.atomInvariantsGenerator,
        }


class ChemicalDescriptors(BaseEstimator, TransformerMixin, _TransformOnlyValidMols):
    """
    Calculates chemical descriptors from RDKit molecule objects.

    Parameters
    ----------
    omit_prefixes : Tuple[str, ...], default=()
        List of prefix strings to omit descriptor methods.
    descriptor_prefix : str, default=""
        Prefix for the descriptor names.
    descriptor_list : Optional[List[str]], default=None
        List of descriptor names to calculate. If None or an empty list,
        all available descriptors are used.
    """

    def __init__(
        self,
        omit_prefixes: Tuple[str, ...] = (),
        descriptor_prefix: str = "",
        descriptor_list: Optional[List[str]] = None,
    ):
        self.omit_prefixes: Tuple[str, ...] = omit_prefixes
        self.descriptor_prefix: str = descriptor_prefix
        self.descriptor_list: Optional[List[str]] = descriptor_list

    def _check_descriptor_list(self):
        """
        Internal method to check if the 'descriptor_list' attribute is set and not None
        or an empty list.

        Raises
        ------
        NotFittedError
            If the 'descriptor_list' attribute is None or not set.
        """
        if not self.descriptor_list:
            raise NotFittedError(
                "This ChemicalDescriptors instance is not fitted yet. "
                "Call 'fit' with appropriate arguments before using this estimator."
            )

    def fit(self, *args, **kwargs):
        """
        Fit the transformer.

        Returns
        -------
        self : object
            Returns self.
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
        """
        Returns the number of descriptors to calculate.
        """
        self._check_descriptor_list()
        return len(self.descriptor_list)

    def _transform_molecules(self, valid_compounds: Iterable) -> np.ndarray:
        """
        Internal method to calculate descriptors for valid RDKit molecules.

        Parameters
        ----------
        valid_compounds : Iterable
            Iterable of valid RDKit molecule objects.

        Returns
        -------
        np.ndarray
            Array of calculated descriptors.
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
        """
        Returns the names of the output features.

        Returns
        -------
        List[str]
            List of output feature names.
        """
        self._check_descriptor_list()
        return [f"{self.descriptor_prefix}{desc}" for desc in self.descriptor_list]
