from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

@dataclass
class NBodySnapshot:
    stars: ParticleSet
    dark_matter: ParticleSet

@dataclass
class ParticleSet:
    positions: NDArray[np.float64]   # (N, 3)
    velocities: NDArray[np.float64]  # (N, 3)
    masses: NDArray[np.float64]      # (N,)