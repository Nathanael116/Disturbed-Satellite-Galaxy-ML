from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

@dataclass(frozen=True)
class GalaxyAnalysisConfig:
    """Configuration for galaxy physical feature extraction.

    This configuration controls numerical parameters used in
    density estimation, slope analysis, and stability criteria.

    Attributes:
        density_slope_window_size: Window size for local linear fitting
            of log-density slope (must be odd, e.g., 7).
        knn_3d_neighbor_count: Number of neighbors for 3D density estimation.
        knn_2d_neighbor_count: Number of neighbors for 2D density estimation.
        min_stable_slope_points: Minimum consecutive points required to
            identify a stable slope region.
        slope_stability_tolerance: Allowed deviation from target slope
            when detecting tidal break radius.
    """
    density_slope_window_size: int = 7
    knn_3d_neighbor_count: int = 48
    knn_2d_neighbor_count: int = 64
    min_stable_slope_points: int = 8
    slope_stability_tolerance: float = 0.04


@dataclass(frozen=True)
class DataPackagingConfig:
    """Configuration for dataset generation and storage.

    This configuration defines how simulation data is sampled,
    transformed, and stored for downstream analysis or ML pipelines.

    Attributes:
        compression: HDF5 compression algorithm (e.g., "gzip").
        compression_opts: Compression level (0-9).
        multipliers: Radii scaling factors (multiples of Re).
        theta_range: Rotation range for theta (start, end, steps) in radians.
        psi_range: Rotation range for psi (start, end, steps) in radians.
        processed_subdir: Name of subdirectory for processed outputs.
    """
    compression: str = "gzip"
    compression_opts: int = 4

    multipliers: Tuple[float, ...] = tuple(float(i) for i in range(1, 11))

    theta_range: Tuple[float, float, int] = (np.pi / 10, np.pi, 5)
    psi_range: Tuple[float, float, int] = (np.pi / 5, 2 * np.pi, 5)

    processed_subdir: str = "processed"

@dataclass(frozen=True)
class LoggerConfig:
    backup_count: int = 7
    date_format: str = "%Y-%m-%d %H:%M:%S"
    log_dir: Path = Path("./logs")
    log_file: str = "galaxy_process.log"
    log_format: str = "%(asctime)s | %(name)-15s | %(levelname)-8s | %(message)s"
    log_level: int = logging.INFO

class GeneralPlotConfig:
    matplotlib_rc_params: Dict[str, Any] = {
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic',
        'mathtext.bf': 'Times New Roman:bold',
        'mathtext.default': 'regular',
    }

class BasicPlotConfig:
    DEFAULT_CONFIG: Dict[str, Any] = {
        # 2D plot configuration
        "2d": {
            "figsize": (10, 10),
            "mosaic": [['A', 'B'], ['C', '.']],
            "dm": {"color": 'b', "s": 0.1, "alpha": 0.1},
            "star": {"color": 'r', "s": 0.1, "alpha": 0.1}
        },
        # 3D plot configuration
        "3d": {
            "n_star": 100000,
            "n_dm": 300000,
            "star_marker": {"size": 2, "opacity": 0.2, "color": 'red'},
            "dm_marker": {"size": 1, "opacity": 0.1, "color": 'blue'},
            "aspectmode": 'data'
        }
    }