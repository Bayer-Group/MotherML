import logging
from enum import Enum
from typing import Any, Dict, Literal, Optional

import dotenv
from pydantic import BaseModel, Field
from pydantic_settings import SettingsConfigDict

module_logger: logging.Logger = logging.Logger(__name__)
# Type alias for scaffold reduction options.
ScaffoldType = Literal["Murcko", "GenericMurcko", "NoScaffold"]


class CVtype(str, Enum):
    """Supported cross-validation grouping strategies for molecular data."""

    TANIMOTO_GROUPING = "tanimoto_grouping"
    """Groups molecules by Tanimoto similarity threshold (chemical similarity-based)."""
    TIME_SERIES = "time_series"
    """Time series split preserving temporal order."""
    GROUPS = "groups"
    """Use pre-computed group column from input data."""
    MURCKO_SCAFFOLD = "murcko_scaffold"
    """Groups molecules by Murcko scaffold (chemically meaningful substructure)."""
    HDBSCAN = "hdbscan"
    """Density-based clustering on molecular fingerprints."""
    KMEDOIDS = "kmedoids"
    """K-medoids partitioning on molecular fingerprints."""


class GenericCVModel(BaseModel):
    model_config = SettingsConfigDict(
        env_prefix="mother_cv_",
        case_sensitive=False,
        use_enum_values=False,
        extra="forbid",
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
        arbitrary_types_allowed=True,
    )


class TanimotoSimilarityParams(GenericCVModel):
    """Parameters for Tanimoto similarity-based grouping.

    Groups molecules based on Tanimoto similarity threshold, useful for
    ensuring chemically similar molecules are kept together.
    """

    similarity_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Tanimoto similarity threshold [0.0-1.0] for grouping molecules",
    )


class MurckoScaffoldParams(GenericCVModel):
    """Parameters for Murcko scaffold-based grouping.

    Groups molecules by their Murcko scaffold, a chemically meaningful
    core structure. This is useful for ensuring chemically related compounds
    are in the same fold.
    """

    scaffold: ScaffoldType = Field(
        default="Murcko",
        description="Type of scaffold reduction to apply",
    )


class HdbscanParams(GenericCVModel):
    """Parameters for HDBSCAN-based grouping.

    Performs density-based clustering on molecular fingerprints. Useful when
    molecule count is sufficient and density-based separation is meaningful.
    """

    scaffold: ScaffoldType = Field(
        default="NoScaffold",
        description="Type of scaffold reduction to apply before clustering",
    )
    min_cluster_size: int = Field(
        default=5,
        ge=1,
        description="Minimum cluster size; smaller values accept more clusters",
    )
    radius: int = Field(default=2, ge=1, description="Radius for Morgan fingerprint generation")
    fp_size: int = Field(default=2048, ge=128, description="Length of generated fingerprints")
    include_chirality: bool = Field(default=True, description="Include chirality in fingerprint generation")


class KmedoidsParams(GenericCVModel):
    """Parameters for K-medoids-based grouping.

    Partitions molecules into k clusters using k-medoids algorithm on
    molecular fingerprints. Useful when a specific number of groups is required.
    """

    scaffold: ScaffoldType = Field(
        default="NoScaffold",
        description="Type of scaffold reduction to apply before clustering",
    )
    clusters_number: int = Field(
        default=2,
        ge=2,
        description="Target number of clusters for k-medoids partitioning",
    )
    iteration_method: str = Field(
        default="random",
        description="Method to initialize medoids: 'random', 'first', or 'build'",
    )
    max_iter: int = Field(default=100, ge=1, description="Maximum iterations for the algorithm")
    random_state: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    radius: int = Field(default=2, ge=1, description="Radius for Morgan fingerprint generation")
    fp_size: int = Field(default=2048, ge=128, description="Length of generated fingerprints")
    include_chirality: bool = Field(default=True, description="Include chirality in fingerprint generation")


class TimeSeriesParams(GenericCVModel):
    """Parameters for time series-based grouping.

    Preserves temporal order when splitting data. Useful for time-dependent data
    where temporal leakage must be prevented.
    """

    datetime_fmt: str = Field(default="%Y-%m-%d", description="Datetime format to convert string to datetime object")
    max_train_size: Optional[int] = Field(default=None, description="Maximum training set size")
    test_size: Optional[int] = Field(default=None, description="Used to limit the size of the test set.")
    gap: int = Field(
        default=0, description="Number of samples to exclude from the end of each train set before the test set."
    )


class CVSettings(BaseModel):
    """Configuration for cross-validation grouping strategy.

    Select a grouping strategy via `cv_type` and provide type-specific parameters
    in the `parameters` dictionary. The parameters will be validated and converted
    to the corresponding parameter class.

    Available strategies:
    - TANIMOTO_GROUPING: Similarity-based grouping (default)
    - MURCKO_SCAFFOLD: Scaffold-based grouping
    - HDBSCAN: Density-based clustering
    - KMEDOIDS: K-medoids partitioning
    - TIME_SERIES: Temporal preserving split
    - GROUPS: Pre-computed group column

    Example:
        >>> settings = CVSettings(cv_type=CVtype.HDBSCAN, parameters={"min_cluster_size": 10, "radius": 2})
    """

    cv_type: CVtype = Field(
        default=CVtype.TANIMOTO_GROUPING, description="Define supported types to perform cross validation."
    )
    n_splits: int = Field(default=5, description="Number of splits for cross-validation")
    parameters: Dict[str, Any] = Field(
        default_factory=lambda: {"similarity_threshold": 0.3},
        description="Type-specific parameters for the selected cv_type",
    )

    def get_cv_settings(self) -> GenericCVModel:
        """Convert parameters dictionary to the appropriate parameter class.

        Returns:
            GenericCVModel: Validated parameters for the selected cv_type.

        Raises:
            ValueError: If cv_type is not supported.
        """
        if self.cv_type == CVtype.TANIMOTO_GROUPING:
            return TanimotoSimilarityParams(**self.parameters)
        elif self.cv_type == CVtype.MURCKO_SCAFFOLD:
            return MurckoScaffoldParams(**self.parameters)
        elif self.cv_type == CVtype.HDBSCAN:
            return HdbscanParams(**self.parameters)
        elif self.cv_type == CVtype.KMEDOIDS:
            return KmedoidsParams(**self.parameters)
        elif self.cv_type == CVtype.TIME_SERIES:
            return TimeSeriesParams(**self.parameters)
        elif self.cv_type == CVtype.GROUPS:
            # provided group data
            return GenericCVModel(**self.parameters)
        else:
            raise ValueError(f"Provided cv type '{self.cv_type}' is not supported")

    model_config = SettingsConfigDict(
        env_prefix="mother_cv_",
        case_sensitive=False,
        use_enum_values=False,
        extra="ignore",
        env_file=dotenv.find_dotenv(filename=".env"),
        validate_assignment=True,
        env_file_encoding="utf-8",
        arbitrary_types_allowed=True,
    )
