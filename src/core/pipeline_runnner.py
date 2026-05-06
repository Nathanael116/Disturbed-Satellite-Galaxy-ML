import hashlib
import itertools 
import logging
from pathlib import Path
from typing import Union, List, Tuple, Dict, Any, Optional

import numpy as np
from numpy.typing import NDArray
from tqdm import tqdm

from ..config import DataPackagingConfig

from .galaxy_calculator import FeatureExtractor
from .storage import DataStorage
from .dataio import FeatureIO, FeatureSchema

# Configure logger
logger = logging.getLogger(__name__)

class DataPackaging:
    """
    Class for extracting, packaging, reading, and merging astrophysical feature data
    
    Handles feature extraction via FeatureExtractor, HDF5 serialization,
    and batch merging of processed snapshot data with robust error handling.
    """
    
    def __init__(self, config: Optional[DataPackagingConfig] = None) -> None:
        """
        Initialize DataPackaging with optional custom configuration
        
        Args:
            config: Custom configuration (uses defaults if None)
        """
        # Use default config if none provided
        self.config = config or DataPackagingConfig()
        
        # Initialize data storage with strict type annotations
        self.storage = DataStorage()

    def get_data(self, raw_data_path: Union[str, Path], visualize: bool=False) -> None:
        """
        Extract features from raw snapshot data and save to HDF5
        
        Processes snapshot data across theta/psi angle grids, extracts features
        via FeatureExtractor, and serializes results to standardized HDF5 format.
        
        Args:
            raw_data_path: Path to raw snapshot file
            visualize: Whether to enable visualization of density/radius (default: False)
        
        Raises:
            FileNotFoundError: If raw data path doesn't exist
            RuntimeError: If feature extraction fails
            OSError: If HDF5 file writing fails
        """
        # Reset storage to avoid data leakage from previous runs
        self.storage.reset()
        
        # Resolve and validate raw path
        
        extractor = FeatureExtractor(raw_data_path)
        
        seed = int(hashlib.md5(str(raw_data_path).encode()).hexdigest()[:8], 16) % 1000000
        np.random.seed(seed)

        theta_start, theta_end, theta_steps = self.config.theta_range
        psi_start, psi_end, psi_steps = self.config.psi_range
        
        # Add random offset to sampling angles (theta/psi) to simulate real observational perspective randomness
        delta_theta = -theta_start * np.random.rand()
        delta_psi   = -psi_start   * np.random.rand()

        theta_values = np.linspace(theta_start, theta_end, theta_steps) + delta_theta
        psi_values = np.linspace(psi_start, psi_end, psi_steps) + delta_psi
        
        total_iterations = len(theta_values) * len(psi_values)
        logger.info(f"Starting feature extraction for {total_iterations} angle combinations")

        angle_pairs = itertools.product(theta_values, psi_values)

        for (theta, psi) in tqdm(
            angle_pairs,
            total=total_iterations,
            desc="Extracting features",
            unit="pair",
            position=1,
            leave=False
        ):
            try:
                extractor.coordinate_transformation(theta, psi)
                extractor.process(multipliers=self.config.multipliers)

                # Store extracted features
                self.storage.append_features(extractor=extractor)

            
            except Exception as e:
                # Append None to maintain list length consistency
                self.storage.empty_features()
                logger.error(f"Failed to process theta={theta:.3f}, psi={psi:.3f}: {str(e)}")
                # Get distance information

                raise RuntimeError(f"Failed to get distance information: {str(e)}") from e

        try:
            _, self.storage.distance_3d = extractor.compute_3d_center()
            logger.info("Extracted 3D distance: %.2e", self.storage.distance_3d)
        except Exception as e:
            raise RuntimeError(f"Failed to compute 3D center: {str(e)}") from e

        data_arrays = {
            "Re": np.array(self.storage.half_mass_radius, dtype=np.float64),
            "Rcut": np.array(self.storage.tidal_break_radius, dtype=np.float64),
            "losvd": np.array(self.storage.sigma_los, dtype=np.float64),
            "ratio": np.array(self.storage.axis_ratios, dtype=np.float64),
            "mass": np.array(self.storage.mass, dtype=np.float64),
            "multipliers": np.array(self.config.multipliers, dtype=np.float64),
            "distance": np.array(self.storage.distance_3d if self.storage.distance_3d is not None else np.nan, dtype=np.float64),
            "distance_2d": np.array(self.storage.distance_2d, dtype=np.float64),
        }

        result_path = self._get_processed_path(raw_data_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)

        FeatureIO.write(result_path, data_arrays)
        logger.info(f"Successfully wrote processed data to: {result_path}")


    def merge_data(self, 
                   idx_list: List[int],
                   input_dir: Union[str, Path] = "data/processed",
                   output_filename: Optional[str] = None
                   ) -> Path:
        """
        Merge multiple processed snapshot files into a single HDF5 file
        
        Args:
            idx_list: all the snapshot index to merge
            input_dir: Directory containing processed HDF5 files
            output_filename: Custom output filename (defaults to "data_merged.h5")
        
        Returns:
            Path to merged HDF5 file
        
        Raises:
            FileNotFoundError: If no valid snapshot files found
            RuntimeError: If inconsistent multipliers/distance across files
        """
        merged_data: Dict[str, Any] = {key: [] for key in FeatureSchema.ALL_KEYS}

        global_multipliers = None

        missing_files = []
        for idx in idx_list:
            file_path = Path(input_dir)/f"result_snapshot_{idx:03d}.h5"
            
            try:
                Re, r_tidal, losvd, ratio, mass, multipliers, distance, distance_2d = DataPackaging.read_data(file_path, detail=True)

                if global_multipliers is None:
                    global_multipliers = multipliers
                elif not np.array_equal(global_multipliers, multipliers):
                    raise RuntimeError(
                        f"Inconsistent multipliers in {file_path}: "
                        f"expected {global_multipliers}, got {multipliers}"
                    )
                
                distance = distance.item() if isinstance(distance, np.ndarray) else float(distance)

                row = [Re, r_tidal, losvd, ratio, mass, distance, distance_2d]

                for k, v in zip(FeatureSchema.ALL_KEYS, row):
                    merged_data[k].append(v)

                logger.info(f"Merged snapshot {idx:03d} from {file_path}")
            
            except FileNotFoundError:
                missing_files.append(str(file_path))
                logger.warning(f"Snapshot file {file_path} not found - skipping")

        # Check if any data was merged
        if not merged_data["Re"]:
            raise FileNotFoundError(
                f"No valid snapshot files found in {input_dir} for list {idx_list}\n"
                f"Missing files: {missing_files}"
            )

        # Convert to numpy arrays
        final_arrays = {
            k: np.asarray(merged_data[k], dtype=np.float64)
            for k in FeatureSchema.ALL_KEYS
        }
        assert global_multipliers is not None
        final_arrays["multipliers"] = global_multipliers

        # Generate output path
        if output_filename is None:
            output_filename = f"data_merged.h5"
        output_path = Path(input_dir)/output_filename

        # Write merged data to HDF5
        try:
            FeatureIO.write(output_path, final_arrays)
            logger.info(f"Successfully merged {len(merged_data['Re'])} files into {output_path}")
            return output_path

        except OSError as e:
            raise OSError(f"Failed to write merged HDF5 file: {str(e)}") from e
        
    @staticmethod
    def read_data(path: Union[str, Path], detail: bool = False) -> Tuple[NDArray[np.float64], ...]:
        """
        Read processed galaxy feature data from HDF5 storage.

        This is a high-level interface over FeatureIO.read(), designed as a
        stable entry point for downstream ML / analysis pipelines.

        It intentionally decouples external code from the underlying storage
        implementation (HDF5, schema structure, compression strategy), allowing
        future migration to alternative backends without changing caller code.

        This layer can also be extended to include:
        - data validation (NaN / shape checks)
        - dtype normalization
        - feature filtering or reordering for ML pipelines

        Args:
            path: Path to processed HDF5 feature file.
            detail: If True, returns full feature set; otherwise returns ML-core subset.

        Returns:
            Tuple of feature arrays.

            If detail=False:
                (Re, sigma_los, axis_ratios, mass)

            If detail=True:
                (Re, Rcut, sigma_los, axis_ratios, multipliers,S
                mass, distance, distance_2d)

        Notes:
            This function does not modify data and preserves strict 1:1 mapping
            with FeatureIO.read().
        """
        args = FeatureIO.read(path=path, detail=detail)
        return args
    
    def _get_processed_path(self, raw_path: Union[str,Path]) -> Path:
        """
        Generate standardized path for processed HDF5 output
        
        Args:
            raw_path: Resolved path to raw snapshot file
        
        Returns:
            Resolved path to processed HDF5 file
        """
        raw_path = Path(raw_path).expanduser().resolve()
        processed_dir = raw_path.parents[1] / self.config.processed_subdir
        result_filename = f"result_{raw_path.name}.h5"
        return processed_dir / result_filename