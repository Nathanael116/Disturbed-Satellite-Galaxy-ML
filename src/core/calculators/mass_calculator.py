import numpy as np
from numpy.typing import NDArray


class MassCalculator:
    """Compute enclosed mass within a given projected radius.

    This class provides a stateless method to calculate the total mass
    (stellar + dark matter) within a specified radius from the galaxy center.
    """

    @staticmethod
    def compute_mass_within_re(
        star_pos_rot: NDArray[np.float64],
        dm_pos_rot: NDArray[np.float64],
        star_masses: NDArray[np.float64],
        dm_masses: NDArray[np.float64],
        center: NDArray[np.float64],
        r_cut: float
    ) -> float:
        """Compute total mass within a projected radius.

        The mass is computed by selecting all stellar and dark matter particles
        whose projected distance (in the x–y plane) from the galaxy center is
        smaller than the given cutoff radius.

        Notes:
            - Distance is computed in projected 2D space (x, y), not full 3D.
            - This is consistent with the definition of half-mass radius (Re)
              derived from projected stellar distribution.
            - The method performs a simple summation over selected particles.

        Args:
            star_pos_rot: Rotated stellar positions of shape (N_star, 3).
            dm_pos_rot: Rotated dark matter positions of shape (N_dm, 3).
            star_masses: Stellar particle masses of shape (N_star,).
            dm_masses: Dark matter particle masses of shape (N_dm,).
            center: Galaxy center coordinates in projected 2D (shape: (2,)).
            r_cut: Cutoff radius (typically half-mass radius Re).

        Returns:
            Total mass within the specified radius (float).
        """

        def radial_distance(pos: NDArray[np.float64]) -> NDArray[np.float64]:
            """Compute projected radial distance from galaxy center.

            Args:
                pos: Particle positions of shape (N, 3).

            Returns:
                Radial distances in projected 2D space (shape: (N,)).
            """
            delta = pos[:, :2] - center
            return np.linalg.norm(delta, axis=1)

        # Compute projected distances
        r_star = radial_distance(star_pos_rot)
        r_dm = radial_distance(dm_pos_rot)

        # Select particles within cutoff radius
        star_mask = r_star < r_cut
        dm_mask = r_dm < r_cut

        # Sum masses of selected particles
        total_mass = (
            float(np.sum(star_masses[star_mask]))
            + float(np.sum(dm_masses[dm_mask]))
        )

        return total_mass