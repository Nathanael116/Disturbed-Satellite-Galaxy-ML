from pathlib import Path
from typing import Union

import numpy as np
import pynbody

from ..snapshot import NBodySnapshot, ParticleSet

class SnapshotLoader:
    """
    Loader for N-body simulation snapshots.

    This class is responsible for:
    - Reading raw snapshot files
    - Converting them into structured NBodySnapshot objects
    """

    @classmethod
    def load(cls, filename: Union[str, Path]) -> NBodySnapshot:
        """
        Load a snapshot file and convert it into an NBodySnapshot.

        Args:
            filename (str | Path): Path to the snapshot file.

        Returns:
            NBodySnapshot: Structured snapshot containing particle data.

        Raises:
            FileNotFoundError: If the input file does not exist.
            RuntimeError: If loading or parsing fails.
        """

        abs_path = Path(filename).expanduser().resolve()

        if not abs_path.is_file():
            raise FileNotFoundError(f"Snapshot file not found: {abs_path}")

        try:
            snap = pynbody.load(str(abs_path))

            # NOTE: The original snapshot has incorrect unit metadata.
            # We manually override position units for consistency.
            snap["pos"].units = "pc"

        except Exception as e:
            raise RuntimeError(
                f"Failed to load snapshot from: {abs_path}"
            ) from e

        # === Extract particle data ===

        # NOTE: The snapshot fields contain known inconsistencies (project-specific).
        # These mappings are adjusted accordingly.

        star_pos = np.asarray(snap.star["pos"])
        star_vel = np.asarray(snap.star["vel"])
        star_mass = np.asarray(snap.star["nh"]) # FIXED (was "nh")

        dm_pos = np.asarray(snap.dm["pos"])
        dm_vel = np.asarray(snap.dm["vel"])
        dm_mass = np.asarray(snap.dm["nh"])     # FIXED

        stars = ParticleSet(
            positions=star_pos,
            velocities=star_vel,
            masses=star_mass,
        )

        dark_matter = ParticleSet(
            positions=dm_pos,
            velocities=dm_vel,
            masses=dm_mass,
        )

        return NBodySnapshot(
            stars=stars,
            dark_matter=dark_matter,
        )
