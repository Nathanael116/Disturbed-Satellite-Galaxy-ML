import numpy as np
from numpy.typing import NDArray
from typing import Sequence

class AxisRatioCalculator:
    """Compute projected galaxy axis ratios (b/a) from inertia tensor eigenvalues."""

    @staticmethod
    def compute_axis_ratios(
        star_pos_rot: NDArray[np.float64],
        center: NDArray[np.float64],
        re_radius: float,
        multipliers: Sequence[float]
    ) -> NDArray[np.float64]:
        """Compute axis ratios (b/a) at multiple radii.

        This method evaluates the projected axis ratio of a stellar system
        using the eigenvalues of the 2D inertia tensor. The computation is
        performed at multiple radii defined as multiples of the half-mass
        radius (Re).

        The implementation strictly follows the original inertia tensor
        formulation and eigenvalue-based axis ratio definition.

        Args:
            star_pos_rot: Rotated stellar positions of shape (N, 3).
            center: 2D galaxy center coordinates (x, y).
            re_radius: Half-mass radius (Re).
            multipliers: Sequence of scaling factors applied to Re
                (e.g., [1.0, 2.0, 3.0]).

        Returns:
            Array of axis ratios (b/a) corresponding to each multiplier.

        Notes:
            - Axis ratio is defined as sqrt(lambda_min / lambda_max),
              where lambda are the eigenvalues of the inertia tensor.
            - Only projected (x, y) coordinates are used.
            - Returns NaN for a radius if fewer than 3 particles are available.
        """
        multipliers_arr = np.sort(np.asarray(multipliers, dtype=float))
        
        # Compute relative coordinates and projected radii
        dx = star_pos_rot[:, 0] - center[0]
        dy = star_pos_rot[:, 1] - center[1]
        r = np.sqrt(dx**2 + dy**2)

        ratios = []
        for m in multipliers_arr:
            mask = r <= m * re_radius
            dx_sel = dx[mask]
            dy_sel = dy[mask]

            # Edge case: insufficient particles
            if len(dx_sel) < 3:
                ratios.append(np.nan)
                continue

            # Compute 2D inertia tensor
            Ixx = np.mean(dx_sel**2)
            Iyy = np.mean(dy_sel**2)
            Ixy = np.mean(dx_sel * dy_sel)
            I = np.array([[Ixx, Ixy], [Ixy, Iyy]])

            # Eigenvalues and axis ratio
            eigvals = np.linalg.eigvalsh(I)
            eigvals = np.sort(eigvals)[::-1]
            ratios.append(np.sqrt(eigvals[1] / eigvals[0]))

        return np.asarray(ratios)