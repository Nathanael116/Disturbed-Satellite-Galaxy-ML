from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

@dataclass
class GalaxyFeatures:
    results: GalaxyResults
    internal: GalaxyInternal
    debug: GalaxyDebug

@dataclass
class GalaxyResults:
    Re: Optional[float] = None                         # geometry
    r_tidal: Optional[float] = None                    # geometry
    sigma_los: Optional[float] = None                  # kinematics
    axis_ratios: Optional[NDArray[np.float64]] = None  # morphology
    mass_within_re: Optional[float] = None             # mass

@dataclass
class GalaxyInternal:
    center: Optional[NDArray[np.float64]] = None       # geometry
    multipliers: Optional[NDArray[np.float64]] = None  # morphology

@dataclass
class GalaxyDebug:
    dist_2d: Optional[float] = None                    # environment
    debug_data: Optional[dict[str, NDArray[np.float64]]] = None