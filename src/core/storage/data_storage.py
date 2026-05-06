from typing import List, Optional
import numpy as np
from numpy.typing import NDArray

from ..galaxy_calculator import FeatureExtractor


class DataStorage:
    """Container for galaxy feature time-series storage.

    This class collects and organizes physical quantities extracted
    from each simulation snapshot during the feature extraction pipeline.

    The stored data is designed for:
    - Time-series analysis across multiple snapshots or orientations
    - Statistical post-processing (e.g., ML training, regression)
    - Visualization of galaxy structural evolution

    Data is organized into three categories:

    1. Scalar time-series features (per snapshot)
        - half_mass_radius (Re)
        - tidal_break_radius
        - sigma_los
        - mass
        - distance_2d

    2. Vector-valued morphological features
        - axis_ratios (b/a at different radial scales)

    3. Global / auxiliary properties
        - distance_3d (single scalar value for the system)

    Notes:
        - Each list entry corresponds to one processed snapshot
        - Missing or failed computations are stored as None
        - This class is NOT responsible for computation, only storage
    """

    def __init__(self) -> None:
        # Time-series storage containers
        self.half_mass_radius: List[Optional[float]] = []
        self.tidal_break_radius: List[Optional[float]] = []
        self.sigma_los: List[Optional[float]] = []
        self.distance_2d: List[Optional[float]] = []
        self.mass: List[Optional[float]] = []

        # Morphology (vector output per snapshot)
        self.axis_ratios: List[Optional[NDArray[np.float64]]] = []

        # Global / auxiliary scalar
        self.distance_3d: Optional[float] = None

    def append_features(self, extractor: FeatureExtractor) -> None:
        """Append extracted features from a FeatureExtractor instance.

        This method performs a structured extraction of computed physical
        quantities and appends them into corresponding storage lists.

        It acts as a bridge between:
            FeatureExtractor (computation layer)
            DataStorage (data accumulation layer)

        Args:
            extractor: Fully processed FeatureExtractor instance containing
                    computed galaxy properties.

        Notes:
            - Assumes extractor.process() has already been called
            - No computation is performed here (pure data transfer)
        """
        f = extractor.features

        self.half_mass_radius.append(f.results.Re)
        self.tidal_break_radius.append(f.results.r_tidal)
        self.sigma_los.append(f.results.sigma_los)
        self.axis_ratios.append(f.results.axis_ratios)
        self.mass.append(f.results.mass_within_re)
        self.distance_2d.append(f.debug.dist_2d)

    def empty_features(self) -> None:
        """Append placeholder values for failed feature extraction.

        This method ensures alignment of time-series data when feature
        extraction fails for a given snapshot or configuration.

        All scalar/vector features are filled with None to preserve
        dataset shape consistency.

        Notes:
            - Must match structure of append_features()
            - Used in exception handling paths
        """
        self.half_mass_radius.append(None)
        self.tidal_break_radius.append(None)
        self.sigma_los.append(None)
        self.distance_2d.append(None)
        self.axis_ratios.append(None)
        self.mass.append(None)

    def reset(self) -> None:
        """Clear all stored data to prevent cross-snapshot contamination."""
        self.half_mass_radius.clear()
        self.tidal_break_radius.clear()
        self.sigma_los.clear()
        self.distance_2d.clear()
        self.mass.clear()
        self.axis_ratios.clear()
        self.distance_3d = None

    