from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from src.interfaces import DimensionReducer


class PCAReducer(DimensionReducer):
    """PCA-based dimensionality reduction."""

    def __init__(self, n_components: int = 20):
        super().__init__(n_components=n_components)
        self.n_components = n_components
        self.pca_ = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "PCAReducer":
        self.pca_ = PCA(n_components=self.n_components)
        self.pca_.fit(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca_.transform(X)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self.pca_.explained_variance_ratio_


class NoReduction(DimensionReducer):
    """Passthrough — no dimensionality reduction.
    Use when the model handles high-dim input natively (e.g. PLS)."""

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "NoReduction":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X
