import numpy as np
from lightgbm import LGBMRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.interfaces import Model


class PLSModel(Model):
    """
    Partial Least Squares regression.
    PLS extracts its own latent variables, so it can work directly on
    high-dimensional preprocessed spectra (use with NoReduction),
    or on PCA-reduced features.
    """

    def __init__(self, n_components: int = 10, max_iter: int = 500):
        super().__init__(n_components=n_components, max_iter=max_iter)
        self.n_components = n_components
        self.max_iter = max_iter
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSModel":
        self.model_ = PLSRegression(
            n_components=self.n_components,
            max_iter=self.max_iter,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X).ravel()


class XGBModel(Model):
    """
    XGBoost gradient boosted trees regression.
    Best used after PCA dimensionality reduction (e.g. 30-100 components).
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBModel":
        self.model_ = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


class LGBMModel(Model):
    """LightGBM gradient boosted trees regression."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        num_leaves: int = 31,
        random_state: int = 42,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            num_leaves=num_leaves,
            random_state=random_state,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.num_leaves = num_leaves
        self.random_state = random_state
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LGBMModel":
        self.model_ = LGBMRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            num_leaves=self.num_leaves,
            random_state=self.random_state,
            verbosity=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


class RandomForestModel(Model):
    """Random Forest regression."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 10,
        min_samples_leaf: int = 5,
        random_state: int = 42,
    ):
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestModel":
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)
