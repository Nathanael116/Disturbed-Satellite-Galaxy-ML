from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from math import sin, cos


class CoordinateTransformer:
    """Utility class for 3D coordinate and velocity transformations.

    This class provides reusable, stateless methods for applying geometric
    transformations to particle data (e.g., stars and dark matter).
    It is fully decoupled from domain-specific logic and suitable for
    unit testing and reuse.
    """

    @staticmethod
    def rotate_3d(
        star_positions: NDArray[np.float64],
        star_velocities: NDArray[np.float64],
        dm_positions: NDArray[np.float64],
        theta: float,
        psi: float,
    ) -> Tuple[ NDArray[np.float64],...]:
        """Apply a 3D rotation to particle positions and velocities.

        The rotation is performed in two steps:
            1. Rotation around the x-axis by angle ``theta``
            2. Rotation around the y-axis by angle ``psi``

        The combined rotation matrix is given by:
            R = R_x(theta) @ R_y(psi)

        Args:
            star_positions: Array of stellar positions with shape (N, 3).
            star_velocities: Array of stellar velocities with shape (N, 3).
            dm_positions: Array of dark matter positions with shape (M, 3).
            theta: Rotation angle around the x-axis (in radians).
            psi: Rotation angle around the y-axis (in radians).

        Returns:
            A tuple containing:
                - star_pos_rot: Rotated stellar positions, shape (N, 3)
                - star_vel_rot: Rotated stellar velocities, shape (N, 3)
                - dm_pos_rot: Rotated dark matter positions, shape (M, 3)
        """
        st, ct = sin(theta), cos(theta)
        sp, cp = sin(psi), cos(psi)

        # Rotation matrix around x-axis
        R_x = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, ct, -st],
                [0.0, st, ct],
            ]
        )

        # Rotation matrix around y-axis
        R_y = np.array(
            [
                [cp, 0.0, sp],
                [0.0, 1.0, 0.0],
                [-sp, 0.0, cp],
            ]
        )

        # Combined rotation
        R = R_x @ R_y

        # Apply rotation
        star_pos_rot = star_positions @ R.T
        star_vel_rot = star_velocities @ R.T
        dm_pos_rot = dm_positions @ R.T

        return star_pos_rot, star_vel_rot, dm_pos_rot