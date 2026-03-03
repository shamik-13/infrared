from typing import List, Optional

import numpy as np
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression

from src.interfaces import Preprocessor


class SNVPreprocessor(Preprocessor):
    """
    Standard Normal Variate: z-score each spectrum (row) independently.
    Removes additive baseline shift caused by light scattering differences.
    Stateless — no fit required.
    """

    def transform(self, spectra: np.ndarray) -> np.ndarray:
        mean = spectra.mean(axis=1, keepdims=True)
        std = spectra.std(axis=1, keepdims=True, ddof=0)
        std = np.where(std == 0, 1.0, std)
        return (spectra - mean) / std


class MSCPreprocessor(Preprocessor):
    """
    Multiplicative Scatter Correction.
    fit(): computes mean reference spectrum from training data.
    transform(): regresses each spectrum against reference,
                 corrects for slope (multiplicative) and intercept (additive).
    """

    def __init__(self, **params):
        super().__init__(**params)
        self.reference_ = None

    def fit(self, spectra: np.ndarray, y=None) -> "MSCPreprocessor":
        self.reference_ = spectra.mean(axis=0)
        return self

    def transform(self, spectra: np.ndarray) -> np.ndarray:
        if self.reference_ is None:
            raise RuntimeError("MSCPreprocessor must be fit before transform")
        corrected = np.zeros_like(spectra)
        for i in range(spectra.shape[0]):
            coef = np.polyfit(self.reference_, spectra[i], deg=1)
            slope, intercept = coef[0], coef[1]
            corrected[i] = (spectra[i] - intercept) / slope
        return corrected


class SavitzkyGolayPreprocessor(Preprocessor):
    """
    Savitzky-Golay smoothing or derivative filter.
    Applies along the wavenumber axis (axis=1) of the spectra matrix.

    Params:
        window_length: filter window size (odd integer, default 11)
        polyorder: polynomial order for fitting (default 2)
        deriv: derivative order (0=smooth, 1=1st deriv, 2=2nd deriv, default 1)
    """

    def __init__(self, window_length: int = 11, polyorder: int = 2, deriv: int = 1):
        super().__init__(window_length=window_length, polyorder=polyorder, deriv=deriv)
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def transform(self, spectra: np.ndarray) -> np.ndarray:
        return savgol_filter(
            spectra,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=self.deriv,
            axis=1,
        )


class ConcatDerivatives(Preprocessor):
    """
    Concatenate multiple Savitzky-Golay derivative features along the wavelength axis.
    Creates a richer feature space (e.g., SG1+SG2 = 2x features) for PLS.
    Stateless — no fit required.
    """

    def __init__(self, configs=None):
        if configs is None:
            configs = [
                {"window_length": 11, "polyorder": 2, "deriv": 1},
                {"window_length": 21, "polyorder": 3, "deriv": 2},
            ]
        super().__init__(configs=configs)
        self.configs = configs

    def transform(self, spectra: np.ndarray) -> np.ndarray:
        parts = []
        for cfg in self.configs:
            parts.append(savgol_filter(
                spectra, cfg["window_length"], cfg["polyorder"],
                deriv=cfg["deriv"], axis=1,
            ))
        return np.hstack(parts)


class WavelengthSelector(Preprocessor):
    """
    Select a subset of wavelength columns before other preprocessing.

    Strategies:
        top_pct  – keep top `pct`% wavelengths by PLS coefficient magnitude (needs y)
        top_k    – keep top `k` wavelengths by PLS coefficient magnitude (needs y)
        range    – keep wavelengths within given wavenumber_ranges (needs wavenumbers)
        trim     – drop first/last N columns
        indices  – keep explicit column indices
    """

    def __init__(
        self,
        strategy: str = "top_pct",
        pct: float = 30,
        k: int = 100,
        n_components: int = 7,
        wavenumber_ranges: Optional[List[List[float]]] = None,
        trim_front: int = 0,
        trim_back: int = 0,
        indices: Optional[List[int]] = None,
    ):
        super().__init__(
            strategy=strategy, pct=pct, k=k, n_components=n_components,
            wavenumber_ranges=wavenumber_ranges, trim_front=trim_front,
            trim_back=trim_back, indices=indices,
        )
        self.strategy = strategy
        self.pct = pct
        self.k = k
        self.n_components = n_components
        self.wavenumber_ranges = wavenumber_ranges
        self.trim_front = trim_front
        self.trim_back = trim_back
        self.indices = indices
        self.selected_indices_: Optional[np.ndarray] = None
        self.wavenumbers_: Optional[np.ndarray] = None

    def set_wavenumbers(self, wavenumbers: np.ndarray):
        self.wavenumbers_ = wavenumbers

    def fit(self, spectra: np.ndarray, y: Optional[np.ndarray] = None) -> "WavelengthSelector":
        n_features = spectra.shape[1]

        if self.strategy in ("top_pct", "top_k"):
            if y is None:
                raise ValueError(f"WavelengthSelector strategy '{self.strategy}' requires y")
            pls = PLSRegression(n_components=self.n_components)
            pls.fit(spectra, y)
            importance = np.abs(pls.coef_.ravel())
            if self.strategy == "top_pct":
                n_keep = max(1, int(n_features * self.pct / 100.0))
            else:
                n_keep = min(self.k, n_features)
            self.selected_indices_ = np.argsort(importance)[-n_keep:]
            self.selected_indices_.sort()

        elif self.strategy == "range":
            if self.wavenumbers_ is None:
                raise ValueError("WavelengthSelector strategy 'range' requires wavenumbers (call set_wavenumbers)")
            mask = np.zeros(n_features, dtype=bool)
            for lo, hi in self.wavenumber_ranges:
                mask |= (self.wavenumbers_ >= lo) & (self.wavenumbers_ <= hi)
            self.selected_indices_ = np.where(mask)[0]

        elif self.strategy == "trim":
            start = self.trim_front
            end = n_features - self.trim_back if self.trim_back > 0 else n_features
            self.selected_indices_ = np.arange(start, end)

        elif self.strategy == "indices":
            self.selected_indices_ = np.array(self.indices)

        else:
            raise ValueError(f"Unknown WavelengthSelector strategy: {self.strategy}")

        return self

    def transform(self, spectra: np.ndarray) -> np.ndarray:
        if self.selected_indices_ is None:
            raise RuntimeError("WavelengthSelector must be fit before transform")
        return spectra[:, self.selected_indices_]
