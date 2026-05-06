import numpy as np
from numpy.typing import NDArray

from ...config import GalaxyAnalysisConfig


class RadiusCalculator:
    """Compute structural radii of a galaxy from stellar distribution.

    This class provides stateless algorithms to estimate:
    - Tidal break radius (r_tidal)
    - Half-mass radius (Re)

    The implementation follows a smoothed cumulative surface density
    approach with log-log slope analysis.
    """

    @staticmethod
    def compute_all_radii(
        star_pos_rot: NDArray[np.float64],
        center: NDArray[np.float64],
        config: GalaxyAnalysisConfig
    ) -> tuple[float, float, dict]:
        """Compute tidal radius and half-mass radius from stellar distribution.

        The algorithm consists of the following steps:
        1. Compute projected radial distances from galaxy center
        2. Estimate cumulative surface density profile
        3. Perform logarithmic radial binning
        4. Estimate local slope via sliding-window linear regression
        5. Identify tidal break radius based on slope stabilization
        6. Iteratively compute half-mass radius within tidal boundary

        Notes:
            - Surface density is defined as cumulative estimator:
              n(<r) / (π r²), providing a smoothed profile.
            - Slope is computed via local linear fit in log-log space
              using a sliding window of size `w` (typically 7 points).
            - The tidal radius corresponds to the first location where
              slope stabilizes around the theoretical value (-2).

        Args:
            star_pos_rot: Rotated stellar positions of shape (N, 3).
            center: 2D galaxy center coordinates (x, y).
            config: Configuration object containing algorithm parameters.

        Returns:
            r_tidal: Estimated tidal break radius.
            Re: Half-mass radius computed within tidal boundary.
            debug_data: Dictionary containing intermediate arrays:
                - log_r: Logarithmic radial bins
                - log_density: Logarithmic surface density
                - slope_r: Radii corresponding to slope estimates
                - slopes: Local log-log slopes
        """

        # 1. Compute projected radial distances
        delta = star_pos_rot[:, :2] - center
        r = np.linalg.norm(delta, axis=1)
        r_sorted = np.sort(r)
        n = np.arange(1, len(r_sorted) + 1)

        # 2. Cumulative surface density estimator
        surface_density = n / (np.pi * r_sorted ** 2)

        # 3. Logarithmic radial binning
        bins = np.geomspace(r_sorted.min(), r_sorted.max(), 800)
        bin_r, bin_density = [], []
        for i in range(len(bins) - 1):
            mask = (r_sorted >= bins[i]) & (r_sorted < bins[i + 1])
            if np.sum(mask) >= 5:
                bin_r.append(np.sqrt(bins[i] * bins[i + 1]))
                bin_density.append(np.mean(surface_density[mask]))

        bin_r = np.asarray(bin_r)
        bin_density = np.asarray(bin_density)

        # 4. Log-log slope estimation via sliding window linear fit
        log_r = np.log(bin_r)
        log_density = np.log(bin_density)

        w = config.density_slope_window_size  # typically 7
        h = w // 2

        slopes = np.array([
            np.polyfit(
                log_r[i - h:i + h + 1],
                log_density[i - h:i + h + 1],
                1
            )[0]
            for i in range(h, len(log_r) - h)
        ])

        slope_r = bin_r[h: len(bin_r) - h]

        # 5. Identify tidal break radius
        r_tidal = RadiusCalculator._find_tidal_break(
            slope_r, slopes, config=config
        )

        # 6. Iterative half-mass radius computation
        inside = r_sorted < r_tidal
        r_in = r_sorted[inside]

        Re = np.median(r_in)

        while True:
            cut = np.searchsorted(r_in, 3 * Re)
            new_Re = np.median(r_in[:cut])

            if abs(new_Re - Re) / Re < 1e-5:
                break

            Re = new_Re

        # 7. Debug data for visualization and validation
        debug_data = {
            "log_r": np.asarray(log_r),
            "log_density": np.asarray(log_density),
            "slope_r": np.asarray(slope_r),
            "slopes": np.asarray(slopes),
        }

        return r_tidal, Re, debug_data

    @staticmethod
    def _find_tidal_break(
        radius: NDArray[np.float64],
        slope: NDArray[np.float64],
        config: GalaxyAnalysisConfig,
        target: float = -2.0
    ) -> float:
        """Identify tidal break radius from slope stabilization.

        The tidal break is defined as the first radius where the log-log
        slope remains close to a theoretical value (default: -2) over a
        consecutive window of points.

        A mean deviation criterion is used instead of strict thresholding
        to improve robustness against noise.

        Args:
            radius: Radial positions corresponding to slope values.
            slope: Log-log slope values of surface density profile.
            config: Configuration object providing:
                - slope_stability_tolerance
                - min_stable_slope_points
            target: Expected asymptotic slope (default: -2).

        Returns:
            Estimated tidal break radius. Falls back to 90th percentile
            if no stable region is found.
        """

        tol = config.slope_stability_tolerance
        min_points = config.min_stable_slope_points

        start = int(len(radius) * 0.1)
        r = radius[start:]
        s = slope[start:]

        for i in range(len(s) - min_points):
            window = s[i:i + min_points]

            if np.mean(np.abs(window - target)) < tol:
                return float(r[i])

        return float(np.percentile(r, 90))