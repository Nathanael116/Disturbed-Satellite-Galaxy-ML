import numpy as np
from numpy.typing import NDArray

class DispersionCalculator:
    """Compute line-of-sight (LOS) velocity dispersion for stellar systems."""

    @staticmethod
    def compute_los_dispersion(
        star_pos_rot: NDArray[np.float64],
        star_vel_rot: NDArray[np.float64],
        center: NDArray[np.float64],
        re_radius: float
    ) -> float:
        """Compute LOS velocity dispersion within the half-mass radius.

        This method evaluates the velocity dispersion along the line-of-sight
        direction (assumed to be the z-axis) for stellar particles located
        within the projected half-mass radius.

        The implementation follows the original logic without modification.

        Args:
            star_pos_rot: Rotated stellar positions of shape (N, 3).
            star_vel_rot: Rotated stellar velocities of shape (N, 3).
            center: 2D galaxy center coordinates (x, y).
            re_radius: Half-mass radius (Re).

        Returns:
            Standard deviation of the line-of-sight (z-axis) velocities
            for stars within the given radius.

        Notes:
            - Only the projected (x, y) distance is used for radial selection.
            - The LOS direction is assumed to align with the z-axis.
        """
        # Compute squared projected distance to the center
        dx = star_pos_rot[:, 0] - center[0]
        dy = star_pos_rot[:, 1] - center[1]
        r2 = dx**2 + dy**2
        
        # Select particles within Re
        mask = r2 <= re_radius**2
        
        # Extract LOS velocity (z-axis) and compute dispersion
        vz = star_vel_rot[mask, 2]
        sigma_los = float(np.std(vz))

        return sigma_los