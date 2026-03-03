from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

TARGET_COL = "含水率"
SAMPLE_COL = "sample number"
SPECIES_NUM_COL = "species number"
SPECIES_NAME_COL = "樹種"


def load_train(
    data_dir: str,
    exclude_species: list | None = None,
    max_moisture: float | None = None,
) -> Dict[str, np.ndarray]:
    """
    Load training data with optional filtering.

    Args:
        exclude_species: list of species names (Japanese) to drop
        max_moisture: drop samples with moisture above this value

    Returns dict with keys:
        sample_numbers, species_numbers, species_names,
        spectra (n, 1555), target (n,), wavenumbers (1555,)
    """
    df = pd.read_csv(Path(data_dir) / "train.csv", encoding="shift_jis")

    if exclude_species:
        df = df[~df[SPECIES_NAME_COL].isin(exclude_species)]
    if max_moisture is not None:
        df = df[df[TARGET_COL] <= max_moisture]

    meta_cols = {SAMPLE_COL, SPECIES_NUM_COL, SPECIES_NAME_COL, TARGET_COL}
    spectral_cols = [c for c in df.columns if c not in meta_cols]
    wavenumbers = np.array([float(c) for c in spectral_cols])

    return {
        "sample_numbers": df[SAMPLE_COL].values.astype(int),
        "species_numbers": df[SPECIES_NUM_COL].values.astype(int),
        "species_names": df[SPECIES_NAME_COL].values,
        "spectra": df[spectral_cols].values.astype(np.float64),
        "target": df[TARGET_COL].values.astype(np.float64),
        "wavenumbers": wavenumbers,
    }


def load_test(data_dir: str) -> Dict[str, np.ndarray]:
    """
    Load test data.

    Returns dict with keys:
        sample_numbers, species_numbers, species_names,
        spectra (n, 1555), wavenumbers (1555,)
    """
    df = pd.read_csv(Path(data_dir) / "test.csv", encoding="shift_jis")

    meta_cols = {SAMPLE_COL, SPECIES_NUM_COL, SPECIES_NAME_COL}
    spectral_cols = [c for c in df.columns if c not in meta_cols]
    wavenumbers = np.array([float(c) for c in spectral_cols])

    return {
        "sample_numbers": df[SAMPLE_COL].values.astype(int),
        "species_numbers": df[SPECIES_NUM_COL].values.astype(int),
        "species_names": df[SPECIES_NAME_COL].values,
        "spectra": df[spectral_cols].values.astype(np.float64),
        "wavenumbers": wavenumbers,
    }
