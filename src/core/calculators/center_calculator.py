from math import pi

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import KDTree


class CenterCalculator:
    """Stateless algorithms for galaxy density-weighted center estimation."""

    @staticmethod
    def compute_2d_density_weighted(
        star_pos_rot: NDArray[np.float64],
        star_kd_tree: KDTree,
        k: int,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute 2D density-weighted center in projected space.

        Uses K-nearest neighbor (KNN) density estimation to identify
        high-density stellar regions, then calculates a weighted centroid.

        Args:
            star_pos_rot: Rotated stellar positions of shape (N, 3).
            star_kd_tree: KDTree built on projected (x, y) coordinates.
            k: Number of nearest neighbors used for density estimation.

        Returns:
            center: 2D density-weighted center (shape: (2,)).
            dist_2d: Euclidean distance from origin to the center.
        """
        dist, _ = star_kd_tree.query(star_pos_rot[:, :2], k=k+1)
        r_k = dist[:, -1]

        sigma = k / (pi * r_k**2)

        mask = sigma > np.percentile(sigma, 99)
        pos_top = star_pos_rot[mask, :2]
        weights = sigma[mask]

        center = np.average(pos_top, axis=0, weights=weights**2)
        dist_2d = float(np.linalg.norm(center))

        return center, dist_2d

    @staticmethod
    def compute_3d_density_weighted(
        positions: NDArray[np.float64],
        k: int,
    ) -> tuple[NDArray[np.float64], float]:
        """Compute 3D density-weighted center in full space.

        Applies KNN-based density estimation in 3D space to identify
        dense stellar regions and compute a weighted centroid.

        Args:
            positions: Stellar positions of shape (N, 3).
            k: Number of nearest neighbors for density estimation.

        Returns:
            center_3d: 3D density-weighted center (shape: (3,)).
            dist_3d: Euclidean distance from origin to the center.
        """
        kd_tree = KDTree(positions)

        dists, _ = kd_tree.query(positions, k=k+1)
        r_k = dists[:, -1]

        # 3D density estimator
        sigma = (3 * k) / (4 * pi * r_k**3)

        mask = sigma > np.percentile(sigma, 99)
        pos_high = positions[mask]
        weights = sigma[mask]

        center_3d = np.average(pos_high, axis=0, weights=weights**2)
        dist_3d = float(np.linalg.norm(center_3d))

        return center_3d, dist_3d