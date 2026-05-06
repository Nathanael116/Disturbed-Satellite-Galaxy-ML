from typing import List

import numpy as np
from sklearn.preprocessing import StandardScaler

from ..core import DataPackaging

G = 4.30091e-3


def load_data(data_dir: str, galaxy_ids: List[int]):
    return [
        DataPackaging.read_data(f"{data_dir}/galaxy_{idx}.h5")
        for idx in galaxy_ids
    ]


def build_features(all_data):
    galaxy_count = len(all_data)
    snapshot_count, direction_count = all_data[0][0].shape[:2]

    sample_count = galaxy_count * snapshot_count * direction_count

    Re, sigma_los, axis_ratios, mass = [
        np.array(arr).reshape(sample_count, -1)
        for arr in zip(*all_data)
    ]

    baseline = 6 * Re * (sigma_los ** 2) / G

    X = np.concatenate([
        np.log(Re),
        np.log(sigma_los),
        axis_ratios
    ], axis=-1)

    y = np.log10(mass / baseline)

    return X, y, baseline.flatten(), mass.flatten()


def preprocess(data_dir: str, train_ids, val_ids):
    train_data = load_data(data_dir, train_ids)
    val_data = load_data(data_dir, val_ids)

    train_X, train_y, train_baseline, train_mass = build_features(train_data)
    val_X, val_y, val_baseline, val_mass = build_features(val_data)

    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_X)
    val_X = scaler.transform(val_X)

    return (
        train_X, train_y, train_baseline, train_mass,
        val_X, val_y, val_baseline, val_mass,
        scaler
    )