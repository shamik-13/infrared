from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class Preprocessor(ABC):
    """
    Spectral preprocessor. Transforms raw spectra arrays.

    fit() is optional (no-op by default) for stateless transforms like SNV/SG.
    Stateful transforms like MSC override fit() to learn a reference from training data.

    Input/Output: np.ndarray of shape (n_samples, n_wavenumbers)
    """

    def __init__(self, **params):
        self.params = params

    def fit(self, spectra: np.ndarray, y: Optional[np.ndarray] = None) -> "Preprocessor":
        return self

    @abstractmethod
    def transform(self, spectra: np.ndarray) -> np.ndarray: ...

    def fit_transform(self, spectra: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        self.fit(spectra, y)
        return self.transform(spectra)

    def get_params(self) -> Dict[str, Any]:
        return self.params


class DimensionReducer(ABC):
    """
    Dimensionality reduction with fit/transform pattern.

    Input:  (n_samples, n_features)
    Output: (n_samples, n_components)
    """

    def __init__(self, **params):
        self.params = params

    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "DimensionReducer": ...

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray: ...

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)

    def get_params(self) -> Dict[str, Any]:
        return self.params


class Model(ABC):
    """
    Regression model with fit/predict interface.

    fit:     X (n_samples, n_features), y (n_samples,)
    predict: X (n_samples, n_features) -> y (n_samples,)
    """

    def __init__(self, **params):
        self.params = params

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Model": ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def get_params(self) -> Dict[str, Any]:
        return self.params
