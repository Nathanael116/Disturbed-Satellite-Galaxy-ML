from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import KDTree

from ..config import GalaxyAnalysisConfig

from .dataio import SnapshotLoader
from .snapshot import NBodySnapshot
from .features import GalaxyFeatures, GalaxyDebug, GalaxyInternal, GalaxyResults

from .calculators import *

class FeatureExtractor:
    """Orchestrate galaxy feature extraction from simulation snapshots.

    This class coordinates data loading, coordinate transformation, and
    calls to physics calculators to produce structured galaxy features.

    Outputs are organized into:
        - results: quantities for analysis / ML
        - internal: intermediate states required for computation
        - debug: diagnostic data for visualization
    """

    def __init__(
        self,
        filename: Union[str, Path],
        config: GalaxyAnalysisConfig = GalaxyAnalysisConfig(),
    ) -> None:
        """Initialize extractor with snapshot data and configuration.

        Args:
            filename: Path to the snapshot file.
            config: Analysis configuration parameters.
        """

        # Configuration
        self.config = config

        # Raw data input (snapshot)
        self.snapshot: NBodySnapshot = SnapshotLoader.load(filename)

        # Rotated state (populated after coordinate transformation)
        self._star_pos_rot: Optional[NDArray[np.float64]] = None
        self._star_vel_rot: Optional[NDArray[np.float64]] = None
        self._dm_pos_rot: Optional[NDArray[np.float64]] = None

        # Spatial indexing structures (KDTree for fast neighbor search)
        self._star_kd_tree: Optional[KDTree] = None

        # Output / computed features (final results container)
        self.features: GalaxyFeatures = GalaxyFeatures(
            results=GalaxyResults(),
            internal=GalaxyInternal(),
            debug=GalaxyDebug()
        )

    def compute_3d_center(
        self,
        k: Optional[int] = None,
    ) -> Tuple[NDArray[np.float64], float]:
        """Compute 3D density-weighted center and origin distance."""

        if k is None:
            k = self.config.knn_3d_neighbor_count

        center_3d, dist_3d = CenterCalculator.compute_3d_density_weighted(
            positions=self.snapshot.stars.positions,
            k=k
        )

        return center_3d, dist_3d
        
    def coordinate_transformation(
        self,
        theta: float,
        psi: float,
        *,
        cache: bool = True,
    ) -> Tuple[NDArray[np.float64],...]:
        """Apply 3D rotation to star and dark matter coordinates."""

        star_pos, star_vel, dm_pos = CoordinateTransformer.rotate_3d(
            star_positions=self.snapshot.stars.positions,
            star_velocities=self.snapshot.stars.velocities,
            dm_positions=self.snapshot.dark_matter.positions,
            theta=theta,
            psi=psi
            )

        if cache:
            self._star_pos_rot = star_pos
            self._star_vel_rot = star_vel
            self._dm_pos_rot = dm_pos

            self._star_kd_tree = KDTree(star_pos[:,:2])

        return star_pos, star_vel, dm_pos

    def process(
        self,
        *, k: Optional[int] = None,
        multipliers: Optional[Sequence[float]] = None
    ) -> GalaxyFeatures:
        """Run the full feature extraction pipeline.

        Steps:
            1. Ensure coordinate system (default: no rotation)
            2. Compute density-weighted center
            3. Estimate radii (R_tidal, Re)
            4. Compute mass within Re
            5. Compute LOS velocity dispersion
            6. Compute axis ratios

        Args:
            k: Number of neighbors for density estimation.
            multipliers: Radius scaling factors for axis ratios.

        Returns:
            GalaxyFeatures container with all computed quantities.
        """

        if k is None:
            k = self.config.knn_2d_neighbor_count

        if multipliers is None:
            multipliers = [1.0]

        self.features.internal.multipliers = np.asarray(multipliers)

        # ensure coordinate system exists
        if self._star_kd_tree is None:
            self.coordinate_transformation(theta=0., psi=0.)

        self._center_calculation(k)
        self._get_radius()
        self._get_mass()
        self._get_dispersion()
        self._get_ratio(multipliers)

        return self.features

    def _center_calculation(self, k: int) -> None:
        """Compute and store 2D density-weighted center."""

        if self._star_kd_tree is None or self._star_pos_rot is None:
            raise RuntimeError("Coordinate transformation not initialized.")

        center, dist_2d = CenterCalculator.compute_2d_density_weighted(
            star_pos_rot=self._star_pos_rot,
            star_kd_tree=self._star_kd_tree,
            k=k
        )

        self.features.internal.center = center
        self.features.debug.dist_2d = dist_2d

    def _get_radius(self) -> None:
        """Compute and store tidal radius and half-mass radius."""

        if self._star_pos_rot is None or self.features.internal.center is None:
            raise RuntimeError("Coordinate transformation not initialized.")

        r_tidal, Re, debug_data = RadiusCalculator.compute_all_radii(
            star_pos_rot=self._star_pos_rot,
            center=self.features.internal.center,
            config=self.config
        )

        self.features.results.r_tidal = r_tidal
        self.features.results.Re = Re
        self.features.debug.debug_data = debug_data

    def _get_mass(self) -> None:
        """Compute total mass within Re(half mass radius)."""

        if self.features.internal.center is None or self.features.results.Re is None:
            raise RuntimeError("Coordinate transformation not initialized")
        if self._star_pos_rot is None or self._dm_pos_rot is None:
            raise RuntimeError("stellar/dm positions not initialized")

        total_mass = MassCalculator.compute_mass_within_re(
            star_pos_rot=self._star_pos_rot,
            dm_pos_rot=self._dm_pos_rot,
            star_masses=self.snapshot.stars.masses,
            dm_masses=self.snapshot.dark_matter.masses,
            center=self.features.internal.center,
            r_cut=self.features.results.Re
        )
        self.features.results.mass_within_re = total_mass

    def _get_dispersion(self) -> None:
        """Compute line-of-sight velocity dispersion within half-mass radius (Re)."""

        if self._star_pos_rot is None or self._star_vel_rot is None:
            raise RuntimeError("Required preprocessing not initialized.")
        if self.features.internal.center is None or self.features.results.Re is None:
            raise RuntimeError("Required preprocessing not initialized.")

        sigma_los = DispersionCalculator.compute_los_dispersion(
            star_pos_rot=self._star_pos_rot,
            star_vel_rot=self._star_vel_rot,
            center=self.features.internal.center,
            re_radius=self.features.results.Re
        )

        self.features.results.sigma_los = sigma_los

    def _get_ratio(self, multipliers: Sequence[float]) -> None:
        """Compute axis ratios (b/a) at multiple half-mass radii."""

        if self._star_pos_rot is None or self.features.internal.center is None or self.features.results.Re is None:
            raise RuntimeError("Required preprocessing not initialized.")

        ratios = AxisRatioCalculator.compute_axis_ratios(
            star_pos_rot=self._star_pos_rot,
            center=self.features.internal.center,
            re_radius=self.features.results.Re,
            multipliers=multipliers
            )
        
        self.features.results.axis_ratios = np.asarray(ratios)