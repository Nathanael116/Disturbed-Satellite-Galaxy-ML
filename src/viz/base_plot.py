import itertools
from pathlib import Path
from typing import Generator, Optional, Dict, Any, Union

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pynbody
import plotly.graph_objects as go
import tqdm

from ..core.galaxy_calculator import FeatureExtractor
from ..config import GeneralPlotConfig, BasicPlotConfig

class BasicPlot:
    """
    Base class for visualizing astrophysical snapshot data, supporting 2D and 3D 
    particle distribution plotting for stars and dark matter.

    Attributes:
        snapshot_path (Path): Path to the snapshot file
        snapshot (Optional[pynbody.snapshot.SimSnap]): Loaded snapshot object
        star_pos (Optional[np.ndarray]): Star particle position array with shape (N, 3)
        dm_pos (Optional[np.ndarray]): Dark matter particle position array with shape (N, 3)
        config (Dict[str, Any]): Plot configuration parameters
    """

    # Default plot configuration (can be overridden via initialization parameters)
    DEFAULT_CONFIG = BasicPlotConfig().DEFAULT_CONFIG

    def __init__(self, snapshot_path: str, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize the plotter, load snapshot file and initialize configuration.

        Args:
            snapshot_path: Path to the snapshot file (string format)
            config: Custom plot configuration (overrides default config if provided)
        
        Raises:
            FileNotFoundError: If snapshot file does not exist
            RuntimeError: If snapshot loading fails
            ValueError: If no valid particle data found in snapshot
        """
        # Normalize file path for cross-platform compatibility
        self.snapshot_path = Path(snapshot_path)
        # Merge default config with custom config
        self.config = self._update_config(config)

        self.snapshot: Optional[pynbody.snapshot.SimSnap] = None
        self.star_pos: Optional[np.ndarray] = None
        self.dm_pos: Optional[np.ndarray] = None

        # Load snapshot and extract particle positions on initialization
        self._load_snapshot()
        self._extract_particle_positions()

    def _update_config(self, custom_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Merge default configuration with custom configuration.
        
        Custom configuration values will override default values for matching keys.

        Args:
            custom_config: User-provided custom configuration dictionary
        
        Returns:
            Merged configuration dictionary
        """
        updated = self.DEFAULT_CONFIG.copy()
        if custom_config:
            for key, value in custom_config.items():
                if isinstance(value, dict) and key in updated:
                    updated[key].update(value)
                else:
                    updated[key] = value
        return updated

    def _load_snapshot(self) -> None:
        """
        Load snapshot file with error handling and unit conversion.
        
        Converts snapshot to physical units for consistent 3D plotting.

        Raises:
            FileNotFoundError: If snapshot file does not exist at specified path
            RuntimeError: If snapshot loading fails due to format/IO issues
        """
        try:
            if not self.snapshot_path.exists():
                raise FileNotFoundError(f"Snapshot file not found: {self.snapshot_path}")
            
            self.snapshot = pynbody.load(str(self.snapshot_path))
            self.snapshot.physical_units()
            
        except FileNotFoundError as e:
            raise e 
        except Exception as e:
            raise RuntimeError(f"Failed to load snapshot: {str(e)}") from e

    def _extract_particle_positions(self) -> None:
        """
        Extract position data for star and dark matter particles from snapshot.
        
        Converts particle positions to numpy arrays for visualization compatibility.

        Raises:
            RuntimeError: If snapshot not loaded before calling this method
            ValueError: If no star/dark matter particles found in snapshot
        """
        if self.snapshot is None:
            raise RuntimeError("Snapshot not loaded - call _load_snapshot() first")
        
        # Extract positions and convert to float64 numpy arrays (consistent precision)
        self.star_pos = np.array(self.snapshot.star['pos'], dtype=np.float64)
        self.dm_pos = np.array(self.snapshot.dm['pos'], dtype=np.float64)

        # Validate particle data presence
        if len(self.star_pos) == 0:
            raise ValueError("No star particles found in snapshot")
        if len(self.dm_pos) == 0:
            raise ValueError("No dark matter particles found in snapshot")

    def _sample_particles(self, pos: np.ndarray, n_samples: int) -> np.ndarray:
        """
        Randomly sample particle positions to reduce plotting load.
        
        Ensures sample size does not exceed total particle count to prevent errors.

        Args:
            pos: Original particle position array with shape (N, 3)
            n_samples: Desired number of samples
        
        Returns:
            Sampled position array with shape (min(n_samples, N), 3)
        """
        n_total = len(pos)
        # Ensure sample size does not exceed available particles
        n_samples = min(n_samples, n_total)
        # Random sampling without replacement
        idx = np.random.choice(n_total, size=n_samples, replace=False)
        return pos[idx]

    def plot_2d(self, filepath: Optional[Union[str, Path]]=None) -> None:
        """
        Create 2D particle distribution plots (XY, YZ, XZ projections).
        
        Generates a mosaic plot with three projections of star and dark matter particles.

        Returns:
            Tuple containing:
                - matplotlib Figure object
                - Dictionary of matplotlib Axes objects (keys: 'A', 'B', 'C')

        Raises:
            RuntimeError: If particle positions not extracted before plotting
        """
        if self.star_pos is None or self.dm_pos is None:
            raise RuntimeError("Particle positions not extracted - check snapshot data")
        
        # Get 2D plot configuration
        cfg = self.config["2d"]
        
        # Create plot mosaic
        fig, axes = plt.subplot_mosaic(
            mosaic=cfg["mosaic"],
            figsize=cfg["figsize"]
        )

        # Plot dark matter particles (blue, low opacity for density visualization)
        axes['A'].scatter(self.dm_pos[:, 0], self.dm_pos[:, 1], **cfg["dm"], label='DM')
        axes['B'].scatter(self.dm_pos[:, 2], self.dm_pos[:, 1], **cfg["dm"])
        axes['C'].scatter(self.dm_pos[:, 0], self.dm_pos[:, 2], **cfg["dm"])

        # Plot star particles (red, low opacity for density visualization)
        axes['A'].scatter(self.star_pos[:, 0], self.star_pos[:, 1], **cfg["star"], label='Star')
        axes['B'].scatter(self.star_pos[:, 2], self.star_pos[:, 1], **cfg["star"])
        axes['C'].scatter(self.star_pos[:, 0], self.star_pos[:, 2], **cfg["star"])

        # Improve plot readability with labels and legend
        axes['A'].set_xlabel('X (physical units)')
        axes['A'].set_ylabel('Y (physical units)')
        axes['B'].set_xlabel('Z (physical units)')
        axes['B'].set_ylabel('Y (physical units)')
        axes['C'].set_xlabel('X (physical units)')
        axes['C'].set_ylabel('Z (physical units)')
        axes['A'].legend(loc='upper right')
        plt.tight_layout()

        if filepath is not None:
            savepath = Path(filepath).expanduser().resolve()
            savedir = savepath.parent

            if not savedir.exists():
                raise FileNotFoundError(
                    f"Output directory does not exist: {savedir}\n"
                    "Please create the directory before saving files."
                )
            
            if not savedir.is_dir():
                raise NotADirectoryError(f"Path is not a directory: {savedir}")
            
            plt.savefig(savepath, dpi=300)
        else:
            plt.show()

    def plot_3d(self) -> go.Figure:
        """
        Create interactive 3D particle distribution plot (sampled particles).
        
        Uses Plotly for interactive visualization with proper sampling to handle large datasets.

        Returns:
            Plotly Figure object with 3D scatter plot of stars and dark matter

        Raises:
            RuntimeError: If particle positions not extracted before plotting
        """
        if self.star_pos is None or self.dm_pos is None:
            raise RuntimeError("Particle positions not extracted - check snapshot data")
        
        # Get 3D plot configuration
        cfg = self.config["3d"]
        
        # Sample particles to optimize plotting performance
        star_pos_sampled = self._sample_particles(self.star_pos, cfg["n_star"])
        dm_pos_sampled = self._sample_particles(self.dm_pos, cfg["n_dm"])

        # Create 3D figure
        fig = go.Figure()

        # Add star particles trace
        fig.add_trace(go.Scatter3d(
            x=star_pos_sampled[:, 0],
            y=star_pos_sampled[:, 1],
            z=star_pos_sampled[:, 2],
            mode='markers',
            marker=cfg["star_marker"],
            name='stars'
        ))

        # Add dark matter particles trace
        fig.add_trace(go.Scatter3d(
            x=dm_pos_sampled[:, 0],
            y=dm_pos_sampled[:, 1],
            z=dm_pos_sampled[:, 2],
            mode='markers',
            marker=cfg["dm_marker"],
            name='dark matter'
        ))

        # Update layout with proper aspect ratio and title
        fig.update_layout(
            scene=dict(aspectmode=cfg["aspectmode"]),
            title="3D Particle Distribution (Star & Dark Matter)",
            title_x=0.5  # Center title
        )
        fig.show()

        return fig
        
class FeaturePlotter:
    """
    Scientific plotting class for simulation snapshot post-processing.
    Designed to extract physical quantities and generate standardized
    evolution curves with reproducible computation and journal-style layout.

    Attributes:
        dirpath (Path): Absolute directory path of snapshot files
        snapshot_ids (List[int]): Sequence of simulation snapshot indices
        distances (List[float]): Physical distance data from snapshots
        R_cut (List[float]): Cutoff radius dataset
        Re (List[float]): Half-mass radius dataset
    """


    def __init__(self, raw_dirpath: Union[str,Path]) -> None:
        self.distances    : list[float] = []
        self.Re           : list[float] = []
        self.R_cut        : list[float] = []
        self.radius_ratios: list[float] = []

        self.dirpath: Path = FeaturePlotter._get_dirpath(raw_dirpath)
        self._SNAPSHOT_FMT: str = "snapshot_{:03d}"

        plt.rcParams.update(GeneralPlotConfig.matplotlib_rc_params)
        
    def distance_plot(self,
                      ax: Axes,
                      min_idx: int, 
                      max_idx: int, 
                      step: int = 1,
                      ) -> None:
        """
        Plot temporal evolution of characteristic distance versus snapshot index.

        Args:
            ax: Matplotlib Axes object for curve rendering
            min_idx: Lower bound of snapshot index range
            max_idx: Upper bound of snapshot index range
            step: Sampling step for snapshot iteration
        """
        self._reset_data()

        kwargs = {
            "desc":"Extracting distance data",
            "unit":"snapshot",
            "ascii":True,
            "ncols":120
        }

        for extractor in self._get_extractor(min_idx=min_idx,
                                             max_idx=max_idx,
                                             step=step,
                                             kwargs=kwargs):

            _, distance = extractor.compute_3d_center()
            self.distances.append(distance)


        distances_array = np.array(self.distances)/1000
        snapshot_ids = np.arange(min_idx, max_idx, step)

        ax.plot(snapshot_ids, 
                distances_array, 
                color="#1f77b4", 
                label="Characteristic Distance")
        
        ax.grid(True, linestyle="--")
        ax.set_ylabel(r"Distance / kpc")
        ax.set_title("Evolution of Characteristic Distance") 
        ax.tick_params(axis='both', labelsize=10)


    def radius_ratio_plot(self, 
        ax: Axes,
        min_idx: int, 
        max_idx: int, 
        step: int = 1,
        ) -> None:
        """
        Plot evolution ratio of cutoff radius to half-mass radius.
        Adopts reproducible random coordinate transformation for consistency.

        Args:
            ax: Matplotlib Axes object for curve rendering
            min_idx: Lower bound of snapshot index range
            max_idx: Upper bound of snapshot index range
            step: Sampling step for snapshot iteration
        """
        self._reset_data()
        
        tqdm_dict={
            "desc":"Extracting radius data",
            "unit":"snapshot",
            "ascii":True,
            "ncols":120
        }

        theta_values = np.linspace(0, 2*np.pi, 8, endpoint=False)
        psi_values   = np.linspace(0, np.pi, 8, endpoint=False)

        for extractor in self._get_extractor(min_idx=min_idx,
                                            max_idx=max_idx,
                                            step=step,
                                            kwargs=tqdm_dict):
            
            Re_list, R_cut_list = [], []
            
            for theta, psi in itertools.product(theta_values, psi_values):
                extractor.coordinate_transformation(theta, psi)
                extractor.process()

                Re_list.append(extractor.features.results.Re)
                R_cut_list.append(extractor.features.results.r_tidal)
            
            Re_arr = np.array(Re_list)
            R_cut_arr = np.array(R_cut_list)
            radius_ratio = np.sort(Re_arr/R_cut_arr)

            n = len(radius_ratio)
            start = int(n * 0.4); end = int(n * 0.6)
            radius_ratio_selected = float(np.mean(radius_ratio[start:end]))

            self.radius_ratios.append(radius_ratio_selected)

        snap_array = np.arange(min_idx, max_idx, step)
        radius_ratios = np.array(self.radius_ratios)
        
        ax.plot(snap_array, 
                radius_ratios, 
                color="#ff7f0e", 
                label=r"$R_{\rm cut} / R_{\rm e}$")
        ax.grid(True, linestyle="--")
        ax.set_xlabel("Snapshot Index")
        ax.set_ylabel(r"$R_{\rm cut}/R_{\rm e}$") 
        ax.set_title("Evolution of Tidal-to-Half-Mass Radius Ratio")
        ax.tick_params(axis='both', labelsize=10)
        ax.legend()

    def scatter_distribution_plot(self, 
        ax1:Axes, 
        ax2: Axes,
        idx: int
    ) -> None:
        
        for extractor in self._get_extractor(min_idx=idx):
            extractor.process()
            R_cut = extractor.features.results.r_tidal
            debug_data = extractor.features.debug.debug_data

            if R_cut is None or debug_data is None:
                raise RuntimeError("Tidal Radius not initialized.")
            
            # ============================== ax1 ==============================
            ax1.scatter(debug_data["log_r"], debug_data["log_density"], 
                    s=1, color='#2F5796', alpha=0.7)
            
            ax1.axvline(np.log(R_cut), 
                        color='crimson', 
                        linestyle='--', linewidth=1,
                        label=f'$\\text{{Tidal Break}} = {R_cut/1000:.2f} \\text{{kpc}}$')
            
            ax1.set_xlabel(r'$\ln d$', fontsize=12)
            ax1.set_ylabel(r'$\ln \nu$', fontsize=12)
            ax1.set_title('Smoothed Cumulative Surface Density', fontsize=13, pad=10)
            ax1.legend(loc='best', framealpha=0.9)
            ax1.grid(alpha=0.2, linestyle=':')

            # ============================== ax2 ==============================
            ax2.scatter(debug_data["slope_r"]/1000, debug_data["slopes"], 
                        s=1, color='#2364AA', alpha=0.7)
            
            ax2.axhline(y=-2, color='dimgray', 
                        linestyle=':', 
                        linewidth=1, 
                        label=f'$\\text{{slope}} = -2$ (theoretical)')
            
            ax2.axvline(R_cut/1000, 
                        color='crimson', 
                        linestyle='--', 
                        linewidth=1,
                        label=f'$R_\\mathrm{{cut}} = {R_cut/1000:.2f} \\text{{kpc}}$')
            
            ax2.set_xlabel('Distance (kpc)', fontsize=12)
            ax2.set_ylabel(f'Slope $\\mathrm{{d}}\\ln\\nu/\\mathrm{{d}}\\ln d$', fontsize=12)
            ax2.set_ylim(-5, 1)
            ax2.legend(loc='best', framealpha=0.9)
            ax2.grid(alpha=0.2, linestyle=':')
    
    def _get_extractor(
        self,
        *,
        min_idx: int,
        max_idx: Optional[int] = None,
        step: int = 1,
        kwargs: Optional[dict] = None
    ) -> Generator[FeatureExtractor, None, None]:
        """Generate FeatureExtractor instances with optional tqdm progress bar.

        Supports both single snapshot (one index) and batch processing (range).
        Accepts a tqdm configuration dict for progress bar display.

        Args:
            min_idx: Starting snapshot index
            max_idx: Ending snapshot index (exclusive), auto +1 for single snapshot
            step: Iteration step size
            kwargs: Dictionary of tqdm parameters (desc, colour, leave, etc.)
                        If provided, shows progress bar for batch tasks

        Yields:
            Initialized FeatureExtractor instance for external angle setup
        """
        if max_idx is None:
            max_idx = min_idx + 1

        idx_range = range(min_idx, max_idx, step)
        total_tasks = len(idx_range)
        dirpath = self._get_dirpath(self.dirpath)

        if kwargs is not None and total_tasks > 1:
            idx_iter = tqdm.tqdm(idx_range, **kwargs)
        else:
            idx_iter = idx_range

        for idx in idx_iter:
            filename = dirpath / self._SNAPSHOT_FMT.format(idx)
            extractor = FeatureExtractor(filename)

            yield extractor

    
    def _reset_data(self) -> None:
        """Clear all cached datasets to prevent data overlay."""
        self.distances.clear()
        self.Re.clear()
        self.R_cut.clear()
        self.radius_ratios.clear()

    @staticmethod
    def _get_dirpath(raw_dirpath: Union[str, Path]) -> Path:
        """
        Standardize input directory path with validity check.

        Args:
            raw_dirpath: Raw user-defined directory path

        Returns:
            Resolved absolute Path object

        Raises:
            FileExistsError: If target path is a regular file instead of directory
        """
        dirpath = Path(raw_dirpath).expanduser().resolve()
        dirpath.mkdir(parents=True, exist_ok=True)

        if not dirpath.is_dir():
            raise FileExistsError(f"Path exists but is not a directory:{dirpath}")

        return dirpath