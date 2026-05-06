class FeatureSchema:
    """Defines expected HDF5 dataset keys for galaxy features."""

    CORE_KEYS = ["Re", "Rcut", "losvd", "ratio", "mass"]

    AUX_KEYS = ["multipliers", "distance", "distance_2d"]

    ALL_KEYS = CORE_KEYS + AUX_KEYS