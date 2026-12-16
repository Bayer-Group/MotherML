"""Base class for grouping/clustering algorithms."""

import logging
from datetime import datetime
from typing import Any, Iterable, List, Literal, Optional

import numpy as np
import numpy.typing as npt
from rdkit import Chem, DataStructs
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from mother import chem
from mother.cv import cv_methods
from mother.feature_generation.fp_gen import FingerprintFactory

module_logger: logging.Logger = logging.getLogger(__name__)


class _InstantiateFingerprintGenerator(BaseEstimator):
    """A base class for generating molecular fingerprints.

    This class provides functionality for creating and managing molecular fingerprint
    generators, with support for pickling/unpickling. It inherits from scikit-learn's
    BaseEstimator for compatibility with scikit-learn's API.

    Attributes:
        radius (int): The radius for Morgan fingerprint generation. Defaults to 2.
        fp_size (int): The size (length) of generated fingerprints. Defaults to 2048.
        include_chirality (bool): Whether to include chirality information in fingerprints.
            Defaults to True.
        generator: The fingerprint generator instance. Initially None, created during fit.
    """

    def __init__(self, radius: int = 2, fp_size: int = 2048, include_chirality: bool = True):
        """Initialize the fingerprint generator.

        Args:
            radius (int, optional): The radius for Morgan fingerprint generation. Defaults to 2.
            fp_size (int, optional): The size of generated fingerprints. Defaults to 2048.
            include_chirality (bool, optional): Whether to include chirality. Defaults to True.
        """
        self.radius = radius
        self.fp_size = fp_size
        self.include_chirality = include_chirality
        self.generator = None

    def fit(
        self,
        X: Any = None,
        y: Any = None,
    ) -> BaseEstimator:
        """Create and initialize the fingerprint generator.

        This method creates a new fingerprint generator using the configured parameters.
        X and y parameters exist for compatibility with scikit-learn's API but are not used.

        Args:
            X (Any, optional): Ignored. Exists for scikit-learn compatibility.
            y (Any, optional): Ignored. Exists for scikit-learn compatibility.

        Returns:
            BaseEstimator: The fitted estimator (self).
        """

        self.generator = FingerprintFactory(
            "MorganFP",
            {
                "radius": self.radius,
                "fpSize": self.fp_size,
                "includeChirality": self.include_chirality,
            },
        ).get_fingerprint_generator()

        return self


class DefaultGrouping(BaseEstimator, TransformerMixin):
    """A base class for grouping and clustering algorithms.

    This class provides default functionality for grouping data, implementing
    scikit-learn's BaseEstimator and TransformerMixin interfaces.

    Attributes:
        name (str): The name of the grouping, used in feature naming.
        is_fitted (bool): Whether the estimator has been fitted.
    """

    def __init__(self) -> None:
        """Initialize the DefaultGrouping instance."""
        self.name: str = "groups"
        self.is_fitted: bool = False

    def fit(self, X: Iterable[Any]) -> BaseEstimator:
        """Fit the grouping estimator.

        This method marks the estimator as fitted. Should be called before transform.

        Args:
            X (Iterable[Any]): The training data.

        Returns:
            BaseEstimator: The fitted estimator (self).
        """
        self.is_fitted = True
        return self

    def transform(self, X: Iterable[Any]) -> npt.NDArray[Any]:
        check_is_fitted(self, "is_fitted")
        try:
            X_np: npt.NDArray[np.float64] = np.asarray(X, dtype=np.float64)
        except ValueError as e:
            raise ValueError("Input contains non-numeric data, which cannot be converted to a numeric type.") from e
        if np.isnan(X_np).any():
            raise ValueError("'NA' value found in provided list. Please check your Input.")

        return X_np

    def get_output_dimension(self) -> int:
        return 1

    def get_feature_names_out(self, *args: Any, **kwargs: Any) -> List[str]:
        return [self.name]


class TimeSeriesGrouping(DefaultGrouping):
    """A class for grouping time series data.

    This class extends DefaultGrouping to handle datetime-based grouping,
    ensuring data is properly formatted and sorted for time series analysis.

    Args:
        datetime_fmt (str): Format string for parsing datetime strings.
    """

    def __init__(self, datetime_fmt: str) -> None:
        self.name = "time-series-group"
        self.datetime_fmt: str = datetime_fmt

    def fit(self, X: Iterable[Any], y=None) -> BaseEstimator:
        module_logger.debug(
            "Checking if all elements in input are of type datetime or can be formatted to the given format string"
        )
        for element in list(X):
            if not isinstance(element, datetime):
                try:
                    datetime.strptime(element, self.datetime_fmt)
                except ValueError:
                    raise ValueError(f"Element '{element}' does not match the datetime format '{self.datetime_fmt}'")
        self.is_fitted: bool = True
        return self

    def transform(self, X: Iterable[Any]) -> npt.NDArray[np.datetime64]:
        module_logger.info("Check if input is sorted and can be used for Time Series Split")
        module_logger.debug("Raise if input is not sorted")
        check_is_fitted(self, "is_fitted")
        X: List[datetime] = [
            datetime.strptime(element, self.datetime_fmt) if not isinstance(element, datetime) else element
            for element in X
        ]
        if X != sorted(X):
            raise ValueError("Provided data are not sorted and can not be used for Time Series Split.")
        module_logger.info("Data is sorted")
        return np.array(X, dtype="datetime64")


class TanimotoGroupingFromMols(
    _InstantiateFingerprintGenerator,
    DefaultGrouping,
):
    """Clustering, based on Tanimoto similarity. Will be calculated on user-specified
    features (Usually morgan fingerprints)"""

    def __init__(
        self,
        similarity_threshold: float = 0.8,
        radius: int = 2,
        fp_size: int = 2048,
        include_chirality: bool = True,
    ) -> None:
        """
        Parameters:
        ----------
        similarity_threshold: float, default=0.8
            The Tanimoto similarity threshold for clustering.
        radius: int, default=2
            Radius for the Morgan fingerprint generator.
        fp_size: int, default=2048
            Length of the generated fingerprint.
        include_chirality: bool, default=True
            Whether to include chirality in the fingerprint generation.
        """
        super().__init__(radius, fp_size, include_chirality)
        self.similarity_threshold: float = similarity_threshold
        self.name = "tanimoto-group"

    def transform(self, valid_compounds: Iterable[chem.Chem.Mol], **kwargs: Any) -> npt.NDArray[np.float64]:
        """Assign a Tanimoto cluster id to every molecule.

        The output has one row per input entry, in the input order. Entries without a molecule
        (``None`` or ``NaN``, for example from a missing or unparsable SMILES) are left out of
        the clustering and receive ``NaN`` as their group id, matching how the fingerprint
        generators mark such rows. Downstream, ``get_cv_folds`` rejects ``NaN`` groups, so drop
        those rows (for example ``groups.notna()``) before running group-based cross validation.

        Raises:
            TypeError: If an entry is neither an RDKit molecule nor a missing value.
        """
        check_is_fitted(self, "generator")

        # RDKit indexes this sequence by position. A pandas Series indexes by label, so a
        # gap in the index (for example after dropna) raises KeyError. A list is positional.
        molecules = list(valid_compounds)
        valid_positions: npt.NDArray[np.intp] = self._valid_molecule_positions(molecules)

        y: npt.NDArray[np.float64] = np.full((len(molecules), 1), np.nan)
        if valid_positions.size == 0:
            if molecules:
                module_logger.warning("No molecule available for Tanimoto grouping; all groups are NaN")
            return y

        # A missing molecule must never reach the fingerprint list: RDKit's LeaderPicker
        # segfaults on a None entry instead of raising.
        fingerprints: tuple[DataStructs.ExplicitBitVect, ...] = self.generator.GetFingerprints(
            [molecules[position] for position in valid_positions], kwargs.get("numThreads", 1)
        )

        clusters: dict[int, List[int]] = cv_methods.tanimoto_sphere_exclusion_clustering(
            fingerprints, similarity_threshold=self.similarity_threshold
        )

        for cluster, member in clusters.items():
            y[valid_positions[member], 0] = cluster

        return y

    @staticmethod
    def _valid_molecule_positions(molecules: List[Any]) -> npt.NDArray[np.intp]:
        """Return the positions of entries that hold an RDKit molecule.

        Missing values (``None`` or a float ``NaN``) are skipped with a warning.

        Raises:
            TypeError: If an entry is neither a molecule nor a missing value.
        """
        valid: List[int] = []
        n_missing: int = 0
        for position, molecule in enumerate(molecules):
            if isinstance(molecule, Chem.Mol):
                valid.append(position)
            elif molecule is None or (isinstance(molecule, float) and np.isnan(molecule)):
                n_missing += 1
            else:
                raise TypeError(
                    f"Tanimoto grouping expects RDKit molecules, got {type(molecule).__name__} at position {position}"
                )
        if n_missing:
            module_logger.warning(
                f"{n_missing} of {len(molecules)} entries have no molecule (missing or unparsable SMILES); "
                "they are excluded from Tanimoto clustering and get a NaN group."
            )
        return np.asarray(valid, dtype=np.intp)


class MurckoScaffoldGroupingFromMols(DefaultGrouping):
    """Group molecules by their Murcko (or Generic Murcko) scaffold.

    Molecules sharing the same scaffold receive the same group id, which makes
    this grouping well suited for scaffold-aware cross validation.
    """

    def __init__(self, scaffold: Literal["Murcko", "GenericMurcko", "NoScaffold"] = "Murcko") -> None:
        super().__init__()
        self.scaffold = scaffold
        self.name = "murcko-scaffold-group"

    def transform(self, valid_compounds: Iterable[Any], **kwargs: Any) -> npt.NDArray[np.float64]:
        # `check_is_fitted(self, "is_fitted")` would always pass here: the attribute exists from __init__.
        if not self.is_fitted:
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. Call 'fit' first.")

        scaffolds = cv_methods.murcko_scaffold_reduction(valid_compounds, scaffold=self.scaffold)

        groups = np.full((len(scaffolds), 1), np.nan, dtype=np.float64)
        scaffold_to_id: dict[str, int] = {}
        for index, scaffold_mol in enumerate(scaffolds):
            # SMILES strings are already a canonical-enough key; rdkit mols are converted explicitly
            # (no broad exception handling, so invalid input surfaces instead of silently splitting groups).
            scaffold_key = scaffold_mol if isinstance(scaffold_mol, str) else Chem.MolToSmiles(scaffold_mol)
            if scaffold_key not in scaffold_to_id:
                scaffold_to_id[scaffold_key] = len(scaffold_to_id)
            groups[index, 0] = scaffold_to_id[scaffold_key]

        return groups


class HdbscanGroupingFromMols(_InstantiateFingerprintGenerator, DefaultGrouping):
    """HDBSCAN clustering of molecules (or Murcko scaffolds) for group-based CV.

    By default this keeps HDBSCAN's standard labelling: dense clusters get non-negative
    IDs and all noise points share label ``-1``. That shared outlier group cannot be split
    by ``GroupKFold``. If you judge that the ``-1`` group is too large for your CV setup,
    pass ``outliers_as_singletons=True`` yourself so each outlier gets its own group ID;
    Mother does not switch this automatically.
    """

    def __init__(
        self,
        scaffold: Literal["NoScaffold", "Murcko", "GenericMurcko"] = "NoScaffold",
        min_cluster_size: int = 5,
        outliers_as_singletons: bool = False,
        radius: int = 2,
        fp_size: int = 2048,
        include_chirality: bool = True,
    ) -> None:
        """
        Parameters:
        ----------
        scaffold: (Literal["NoScaffold", "Murcko", "GenericMurcko"])Literal ()
            A string literal that specifies the type of scaffold to be used.
            Must be one of the following values:
            - "NoScaffold": Indicates no scaffold is used.
            - "Murcko": Indicates the use of the Murcko scaffold.
            - "GenericMurcko": Indicates a generic version of the Murcko scaffold.
        min_cluster_size: int, default = 5
            Integer indicating the smallest size grouping which should be considered a cluster.
        outliers_as_singletons: bool, default = False
            How to assign HDBSCAN noise points (label ``-1``). This flag is never flipped
            automatically; the caller chooses the mode:

            - ``False`` (default): keep standard HDBSCAN behaviour — all outliers share
              one group ID (``-1``). Preserves previous Mother behaviour (no breaking change).
            - ``True``: give each outlier a distinct singleton ID (starting after the
              largest cluster ID). Pass this yourself when the shared ``-1`` group is too
              large for ``GroupKFold`` and you want outliers free to land in different folds.
        radius: int, default=2
            Radius for the Morgan fingerprint generator.
        fp_size: int, default=2048
            Length of the generated fingerprint.
        include_chirality: bool, default=True
            Whether to include chirality in the fingerprint generation.

        """

        super().__init__(radius, fp_size, include_chirality)
        self.scaffold: Literal["NoScaffold", "Murcko", "GenericMurcko"] = scaffold
        self.min_cluster_size: int = min_cluster_size
        self.outliers_as_singletons: bool = outliers_as_singletons
        self.name: str = "hdbscan-group"

    def transform(self, valid_compounds: Iterable[chem.Chem.Mol], **kwargs: Any) -> npt.NDArray[np.float64]:
        check_is_fitted(self, "generator")

        self.molecules: List[Chem.Mol] = cv_methods.murcko_scaffold_reduction(
            mol_series=valid_compounds, scaffold=self.scaffold
        )

        fingerprints: tuple[DataStructs.ExplicitBitVect, ...] = self.generator.GetFingerprints(
            self.molecules, kwargs.get("numThreads", 1)
        )

        clusters: dict[int, List[int]] = cv_methods.hdbscan_clustering(
            fingerprints, min_cluster_size=self.min_cluster_size
        )

        # Use self.molecules: murcko_scaffold_reduction already consumed valid_compounds.
        y: npt.NDArray[np.float64] = np.full((len(self.molecules), 1), np.nan)
        for cluster, member in clusters.items():
            y[member, 0] = cluster

        if self.outliers_as_singletons:
            y = cv_methods.outliers_to_singletons(y)

        return y

    def get_murcko_scaffolds_out(self) -> List[Chem.Mol]:
        """
        If performed, returns the outcome of the Murcko scaffolding.
        Scaffolds were generated from the input molecules. If no scaffolding was performed,
        the input molecules are returned.

        Returns:
        -------
        self.molecules: List[Chem.Mol]
            List of generated molecular representatives as Murcko scaffolds or same molecules,
            each represented as RDKit molecular objects
        """
        return self.molecules


class KMedoidsGroupingFromMols(_InstantiateFingerprintGenerator, DefaultGrouping):
    """Apply K-medoids (PAM) on molecular fingerprints"""

    def __init__(
        self,
        scaffold: Literal["NoScaffold", "GenericMurcko", "Murcko"] = "NoScaffold",
        clusters_number: int = 2,
        iteration_method: str = "random",
        max_iter: int = 100,
        random_state: Optional[int] = None,
        radius: int = 2,
        fp_size: int = 2048,
        include_chirality: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        scaffold: Literal["NoScaffold", "Murcko", "GenericMurcko"], default="NoScaffold"
            Type of scaffold to use
        clusters_number: int, default=5
            Number of clusters to generate
        initiation_method: str, default="random"
            Method to initialize medoids ("random", "first" or "build")
        max_iter: int, default=100
            Maximum number of iterations for the algorithm
        random_state: Optional[int], default=None
            Random seed for reproducibility
        radius: int, default=2
            Radius for Morgan fingerprint generation
        fp_size: int, default=2048
            Length of generated fingerprint
        include_chirality: bool, default=True
            Whether to include chirality in fingerprint generation
        """

        super().__init__(radius, fp_size, include_chirality)

        self.name = "kmedoids-group"
        self.scaffold = scaffold
        self.clusters_number = clusters_number
        self.iteration_method = iteration_method
        self.max_iter = max_iter
        self.random_state = random_state

    def transform(self, valid_compounds: Iterable[chem.Chem.Mol], **kwargs: Any) -> npt.NDArray[np.float64]:
        check_is_fitted(self, "generator")

        self.molecules: List[Chem.Mol] = cv_methods.murcko_scaffold_reduction(
            mol_series=valid_compounds, scaffold=self.scaffold
        )

        fingerprints: tuple[DataStructs.ExplicitBitVect, ...] = self.generator.GetFingerprints(
            self.molecules, kwargs.get("numThreads", 1)
        )

        clusters = cv_methods.kmedoids_clustering(
            fingerprints,
            clusters_number=self.clusters_number,
            random_state=self.random_state,
            initiation_method=self.iteration_method,
            max_iter=self.max_iter,
        )

        # Use self.molecules: murcko_scaffold_reduction already consumed valid_compounds.
        y: npt.NDArray[np.float64] = np.full((len(self.molecules), 1), np.nan)
        for cluster, members in clusters.items():
            y[members, 0] = cluster

        return y

    def get_murcko_scaffolds_out(self) -> List[Chem.Mol]:
        """
        Returns the Murcko scaffolds if scaffolding was performed,
        otherwise returns the input molecules.

        Returns
        -------
        List[Chem.Mol]
            List of molecular representatives as Murcko scaffolds or original molecules
        """
        return self.molecules
