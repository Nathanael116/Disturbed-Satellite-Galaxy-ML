import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Union

import h5py
import numpy as np
from numpy.typing import NDArray

from ...config import DataPackagingConfig

from .schema import FeatureSchema

logger = logging.getLogger(__name__)


class FeatureIO:
    """HDF5-based I/O utility for galaxy feature datasets.

    This class provides a minimal and consistent interface for:
    - Writing extracted galaxy features to HDF5 format
    - Reading ML-ready numerical arrays from disk

    The design assumes all features are stored as NumPy-compatible arrays.
    """

    @classmethod
    def write(cls, path: Union[str, Path], data: Dict[str, Any]) -> None:
        """Write feature dictionary into an HDF5 file.

        Each key in `data` is stored as an individual dataset.

        Args:
            path: Output HDF5 file path.
            data: Dictionary mapping feature names to values.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with h5py.File(path, "w") as f:
            for key, value in data.items():
                cls._create_dataset(f, key,np.asarray(value, dtype=np.float64))

    @classmethod
    def read(cls, path: Union[str,Path], detail: bool = False) -> Tuple[NDArray, ...]:
        """Load feature arrays from an HDF5 file.

        The returned fields are defined in FeatureSchema.

        Args:
            path: Path to HDF5 feature file.
            detail: If True, returns full feature set.

        Returns:
            Tuple of feature arrays.

            If detail=False:
                Returns CORE feature set defined in FeatureSchema.CORE_KEYS

            If detail=True:
                Returns full feature set defined in FeatureSchema.ALL_KEYS
        """
        path = Path(path).expanduser().resolve()

        full_keys = FeatureSchema.ALL_KEYS
        ml_keys = FeatureSchema.CORE_KEYS

        try:
            with h5py.File(path, "r") as f:
                missing_keys = [k for k in full_keys if k not in f]
                if missing_keys:
                    raise KeyError(f"Missing datasets in HDF5 file: {missing_keys}")

                data = {k: np.asarray(f[k], dtype=np.float64) for k in full_keys}

        except OSError as e:
            raise OSError(f"Failed to read HDF5 file {path}: {str(e)}") from e

        # ---- schema-driven unpacking ----
        keys = full_keys if detail else ml_keys
        return tuple(data[k] for k in keys)


    @staticmethod
    def _create_dataset(
        f: h5py.File,
        key: str,
        data: np.ndarray
    ) -> None:
        """Create a dataset with optional compression.

        Compression is applied only to multi-element arrays.

        Args:
            f: Open HDF5 file handle.
            key: Dataset name.
            data: NumPy array to store.
        """
        kwargs: Dict[str, Any] = {
            "data": data,
            "dtype": np.float64,
        }

        if data.ndim > 0:
            kwargs.update(
                compression=DataPackagingConfig.compression,
                compression_opts=DataPackagingConfig.compression_opts,
            )

        f.create_dataset(key, **kwargs)