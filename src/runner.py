import copy
import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.data_loader import load_test, load_train
from src.evaluation import compute_metrics, cross_validate
from src.interfaces import DimensionReducer, Model, Preprocessor
from src.registry import get_model, get_preprocessor, get_reducer
from src.utils import (
    TargetTransformer,
    create_experiment_dir,
    save_config,
    save_metrics,
    setup_logger,
)


def build_components(config: Dict[str, Any]):
    preprocessors = [
        get_preprocessor(pp["name"], pp.get("params", {}))
        for pp in config.get("preprocessing", [])
    ]
    reducer = get_reducer(
        config["dim_reduction"]["name"],
        config["dim_reduction"].get("params", {}),
    )
    model = get_model(
        config["model"]["name"],
        config["model"].get("params", {}),
    )
    return preprocessors, reducer, model


def build_sub_pipeline(sub_config: Dict[str, Any]):
    """Build components for one sub-pipeline in an ensemble."""
    preprocessors = [
        get_preprocessor(pp["name"], pp.get("params", {}))
        for pp in sub_config.get("preprocessing", [])
    ]
    reducer = get_reducer(
        sub_config["dim_reduction"]["name"],
        sub_config["dim_reduction"].get("params", {}),
    )
    model = get_model(
        sub_config["model"]["name"],
        sub_config["model"].get("params", {}),
    )
    return preprocessors, reducer, model


def _inject_wavenumbers(preprocessors: List[Preprocessor], wavenumbers: np.ndarray):
    """Inject wavenumbers into any preprocessor that supports set_wavenumbers (duck typing)."""
    for pp in preprocessors:
        if hasattr(pp, "set_wavenumbers"):
            pp.set_wavenumbers(wavenumbers)


def apply_pipeline(
    spectra_train: np.ndarray,
    spectra_test: np.ndarray,
    y_train: np.ndarray,
    preprocessors: List[Preprocessor],
    reducer: DimensionReducer,
    model: Model,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply full pipeline (preprocess, reduce, fit, predict). Returns (train_preds, test_preds)."""
    X_train = spectra_train.copy()
    X_test = spectra_test.copy()

    for pp_template in preprocessors:
        pp = copy.deepcopy(pp_template)
        pp.fit(X_train, y_train)
        X_train = pp.transform(X_train)
        X_test = pp.transform(X_test)

    red = copy.deepcopy(reducer)
    X_train = red.fit_transform(X_train, y_train)
    X_test = red.transform(X_test)

    mdl = copy.deepcopy(model)
    mdl.fit(X_train, y_train)

    return mdl.predict(X_train), mdl.predict(X_test)


def run_pipeline(config: Dict[str, Any]) -> Path:
    """Execute full pipeline. Returns path to experiment directory."""

    # --- Setup ---
    exp_dir = create_experiment_dir(
        config["output_dir"],
        config.get("experiment_name", ""),
    )
    save_config(config, exp_dir)
    logger = setup_logger("pipeline", exp_dir)

    logger.info(f"Experiment directory: {exp_dir}")
    logger.info(f"Config: {config}")

    # --- Load data ---
    logger.info("Loading data...")
    filter_cfg = config.get("data_filter", {})
    train_data = load_train(
        config["data_dir"],
        exclude_species=filter_cfg.get("exclude_species"),
        max_moisture=filter_cfg.get("max_moisture"),
    )
    test_data = load_test(config["data_dir"])

    spectra_train = train_data["spectra"]
    y_train = train_data["target"]
    spectra_test = test_data["spectra"]
    test_sample_numbers = test_data["sample_numbers"]

    logger.info(
        f"Train: {spectra_train.shape[0]} samples, {spectra_train.shape[1]} features"
    )
    logger.info(
        f"Test:  {spectra_test.shape[0]} samples, {spectra_test.shape[1]} features"
    )
    logger.info(
        f"Target range: [{y_train.min():.2f}, {y_train.max():.2f}], mean={y_train.mean():.2f}"
    )

    # --- Target transformation ---
    tt_method = config.get("target_transform", None)
    target_transformer = TargetTransformer(tt_method) if tt_method else None
    if tt_method:
        logger.info(f"Target transform: {tt_method}")

    # --- Wavenumber injection ---
    wavenumbers = train_data["wavenumbers"]

    # --- Detect ensemble vs single mode ---
    is_ensemble = "pipelines" in config
    cv_config = config.get("cv", {})

    # CV strategy: "loso" (default), "group_kfold", or "kfold"
    # Legacy support: group_by_species=true maps to "group_kfold"
    if "strategy" in cv_config:
        cv_strategy = cv_config["strategy"]
    elif cv_config.get("group_by_species", False):
        cv_strategy = "group_kfold"
    else:
        cv_strategy = "loso"

    needs_groups = cv_strategy in ("loso", "group_kfold")
    groups = train_data["species_numbers"] if needs_groups else None
    species_names = train_data["species_names"] if needs_groups else None
    n_splits = cv_config.get("n_splits", 5)
    cv_mode = cv_strategy.upper()

    if is_ensemble:
        # --- Ensemble mode ---
        sub_pipelines = config["pipelines"]
        n_pipes = len(sub_pipelines)
        logger.info(f"Ensemble mode: {n_pipes} sub-pipelines, CV={cv_mode}")

        all_oof = []
        all_test_preds = []
        all_cv_metrics = []

        for i, sub_cfg in enumerate(sub_pipelines):
            pipe_name = sub_cfg.get("name", f"pipe_{i}")
            logger.info(f"--- Sub-pipeline {i}: {pipe_name} ---")

            preprocessors, reducer, model = build_sub_pipeline(sub_cfg)
            _inject_wavenumbers(preprocessors, wavenumbers)

            # CV for this sub-pipeline
            cv_results = cross_validate(
                spectra=spectra_train,
                y=y_train,
                preprocessors=preprocessors,
                reducer=reducer,
                model=model,
                n_splits=n_splits,
                groups=groups,
                random_state=config.get("random_state", 42),
                strategy=cv_strategy,
                species_names=species_names,
                target_transformer=target_transformer,
            )

            cv_rmse = cv_results["mean_metrics"]["rmse"]
            logger.info(f"  CV RMSE: {cv_rmse:.4f}")
            all_oof.append(cv_results["oof_predictions"])
            all_cv_metrics.append(
                {"name": pipe_name, **cv_results["mean_metrics"]}
            )

            # Save per-pipeline metrics
            save_metrics(
                cv_results["mean_metrics"], exp_dir, f"metrics_{pipe_name}.json"
            )

            # Train on full data and predict test
            y_train_fit = target_transformer.forward(y_train) if target_transformer else y_train
            train_preds_raw, test_preds_raw = apply_pipeline(
                spectra_train, spectra_test, y_train_fit,
                preprocessors, reducer, model,
            )
            if target_transformer:
                train_preds = target_transformer.inverse(train_preds_raw)
                test_preds_raw = target_transformer.inverse(test_preds_raw)
            else:
                train_preds = train_preds_raw
            all_test_preds.append(test_preds_raw)

            train_rmse = np.sqrt(np.mean((y_train - train_preds) ** 2))
            logger.info(f"  Train RMSE: {train_rmse:.4f}")

        # Average OOF and test predictions (with optional weights)
        weights = config.get("ensemble_weights", None)
        if weights is None:
            ensemble_oof = np.mean(all_oof, axis=0)
            ensemble_test = np.mean(all_test_preds, axis=0)
        else:
            w = np.array(weights, dtype=float)
            w /= w.sum()
            ensemble_oof = np.average(all_oof, axis=0, weights=w)
            ensemble_test = np.average(all_test_preds, axis=0, weights=w)

        ensemble_cv_metrics = compute_metrics(y_train, ensemble_oof)
        logger.info("Ensemble CV Results:")
        for key, val in ensemble_cv_metrics.items():
            logger.info(f"  {key}: {val:.4f}")

        # Save ensemble metrics
        save_metrics(ensemble_cv_metrics, exp_dir, "metrics.json")
        save_metrics(all_cv_metrics, exp_dir, "per_pipeline_metrics.json")
        np.save(exp_dir / "oof_predictions.npy", ensemble_oof)

        test_preds = np.clip(ensemble_test, 0, None)

    else:
        # --- Single model mode ---
        preprocessors, reducer, model = build_components(config)
        _inject_wavenumbers(preprocessors, wavenumbers)

        logger.info(f"Running CV ({cv_mode})...")
        cv_results = cross_validate(
            spectra=spectra_train,
            y=y_train,
            preprocessors=preprocessors,
            reducer=reducer,
            model=model,
            n_splits=n_splits,
            groups=groups,
            random_state=config.get("random_state", 42),
            strategy=cv_strategy,
            species_names=species_names,
            target_transformer=target_transformer,
        )

        logger.info("CV Results (mean):")
        for key, val in cv_results["mean_metrics"].items():
            logger.info(f"  {key}: {val:.4f}")

        if "per_species_metrics" in cv_results:
            logger.info("Per-species LOSO RMSE:")
            species_rmse = {
                sp: m["rmse"]
                for sp, m in cv_results["per_species_metrics"].items()
            }
            for sp, rmse in sorted(species_rmse.items(), key=lambda x: x[1]):
                logger.info(f"  {sp}: {rmse:.2f}")

        save_metrics(cv_results["mean_metrics"], exp_dir, "metrics.json")
        save_metrics(cv_results["fold_metrics"], exp_dir, "fold_metrics.json")
        if "per_species_metrics" in cv_results:
            save_metrics(
                cv_results["per_species_metrics"], exp_dir, "per_species_metrics.json"
            )
        np.save(exp_dir / "oof_predictions.npy", cv_results["oof_predictions"])

        # Train final model on all training data
        logger.info("Training final model on full training data...")
        y_train_fit = target_transformer.forward(y_train) if target_transformer else y_train
        train_preds_raw, test_preds_raw = apply_pipeline(
            spectra_train, spectra_test, y_train_fit,
            preprocessors, reducer, model,
        )

        # Inverse-transform predictions back to original scale
        if target_transformer:
            train_preds = target_transformer.inverse(train_preds_raw)
            test_preds_raw = target_transformer.inverse(test_preds_raw)
        else:
            train_preds = train_preds_raw

        train_metrics = compute_metrics(y_train, train_preds)
        logger.info("Final model train metrics:")
        for key, val in train_metrics.items():
            logger.info(f"  {key}: {val:.4f}")
        save_metrics(train_metrics, exp_dir, "train_metrics.json")

        test_preds = np.clip(test_preds_raw, 0, None)

    # --- Save submission ---
    logger.info(
        f"Test prediction range: [{test_preds.min():.2f}, {test_preds.max():.2f}]"
    )
    submission_path = exp_dir / "submission.csv"
    with open(submission_path, "w", newline="") as f:
        writer = csv.writer(f)
        for sample_num, pred in zip(test_sample_numbers, test_preds):
            writer.writerow([sample_num, f"{pred:.6f}"])
    logger.info(f"Submission saved to {submission_path}")

    logger.info("Done.")
    return exp_dir
