import copy
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut

from src.interfaces import DimensionReducer, Model, Preprocessor
from src.utils import TargetTransformer


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "max_error": float(np.max(np.abs(y_true - y_pred))),
    }


def _build_splits(strategy, spectra, y, groups, n_splits, random_state):
    """Build CV splits based on strategy name."""
    if strategy == "loso":
        if groups is None:
            raise ValueError("LOSO requires groups (species_numbers)")
        logo = LeaveOneGroupOut()
        return list(logo.split(spectra, y, groups))
    elif strategy == "group_kfold":
        if groups is None:
            raise ValueError("group_kfold requires groups (species_numbers)")
        kf = GroupKFold(n_splits=n_splits)
        return list(kf.split(spectra, y, groups))
    else:  # "kfold"
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(kf.split(spectra, y))


def cross_validate(
    spectra: np.ndarray,
    y: np.ndarray,
    preprocessors: List[Preprocessor],
    reducer: DimensionReducer,
    model: Model,
    n_splits: int = 5,
    groups: Optional[np.ndarray] = None,
    random_state: int = 42,
    strategy: str = "kfold",
    species_names: Optional[np.ndarray] = None,
    target_transformer: Optional[TargetTransformer] = None,
) -> Dict[str, Any]:
    """
    Cross-validation over the full pipeline.

    Strategies:
        - "loso": Leave-One-Species-Out. Each fold holds out ALL samples of
          one species. Best proxy for LB (zero species overlap). Requires groups.
        - "group_kfold": GroupKFold on species. Multiple species per fold.
        - "kfold": Standard KFold. Species may leak across folds.

    Returns:
        fold_metrics: list of per-fold metric dicts
        mean_metrics: averaged metrics with std (for loso: includes median)
        oof_predictions: out-of-fold predictions array
        per_species_metrics: (loso only) dict mapping species -> metrics
    """
    splits = _build_splits(strategy, spectra, y, groups, n_splits, random_state)

    oof_preds = np.full(len(y), np.nan)
    fold_metrics: List[Dict[str, float]] = []
    fold_labels: List[str] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        X_train, X_val = spectra[train_idx].copy(), spectra[val_idx].copy()
        y_train, y_val = y[train_idx], y[val_idx]

        # Label for this fold (species name for LOSO)
        if strategy == "loso" and groups is not None:
            fold_group = groups[val_idx[0]]
            if species_names is not None:
                fold_label = species_names[val_idx[0]]
            else:
                fold_label = str(fold_group)
            fold_labels.append(fold_label)

        # Forward-transform target for model fitting
        y_train_fit = target_transformer.forward(y_train) if target_transformer else y_train

        # Preprocessing: fit on fold-train, transform both
        for pp_template in preprocessors:
            pp = copy.deepcopy(pp_template)
            pp.fit(X_train, y_train_fit)
            X_train = pp.transform(X_train)
            X_val = pp.transform(X_val)

        # Dimensionality reduction
        red = copy.deepcopy(reducer)
        X_train = red.fit_transform(X_train, y_train_fit)
        X_val = red.transform(X_val)

        # Model
        mdl = copy.deepcopy(model)
        mdl.fit(X_train, y_train_fit)
        preds = mdl.predict(X_val)

        # Inverse-transform predictions to original scale for metrics
        if target_transformer is not None:
            preds = target_transformer.inverse(preds)

        oof_preds[val_idx] = preds
        fold_metrics.append(compute_metrics(y_val, preds))

    # Aggregate
    mean_metrics: Dict[str, float] = {}
    for key in fold_metrics[0]:
        values = [fm[key] for fm in fold_metrics]
        mean_metrics[key] = float(np.mean(values))
        mean_metrics[f"{key}_std"] = float(np.std(values))

    # For LOSO, also compute median (robust to outlier species) and pooled RMSE
    result: Dict[str, Any] = {
        "fold_metrics": fold_metrics,
        "mean_metrics": mean_metrics,
        "oof_predictions": oof_preds,
    }

    if strategy == "loso":
        rmse_values = [fm["rmse"] for fm in fold_metrics]
        mean_metrics["rmse_median"] = float(np.median(rmse_values))
        pooled_rmse = float(np.sqrt(np.mean((y - oof_preds) ** 2)))
        mean_metrics["rmse_pooled"] = pooled_rmse

        # Per-species breakdown
        if fold_labels:
            per_species = {}
            for label, fm in zip(fold_labels, fold_metrics):
                per_species[label] = fm
            result["per_species_metrics"] = per_species

    return result
