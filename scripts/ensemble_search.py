"""
Ensemble search over cached OOF predictions from sweep experiments.

Usage:
    python scripts/ensemble_search.py [--output-dir output] [--data-dir raw_data] [--pattern "sweep_*"] [--max-k 5] [--top-n 10]

Loads OOF predictions from experiment directories, searches all (N choose K)
combinations for K=2..max_k, tries equal weights + scipy-optimized weights,
and reports the top-N combinations by LOSO median RMSE.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_train


def compute_loso_median_rmse(y_true, y_pred, species_numbers):
    """Compute median per-species RMSE (LOSO metric)."""
    unique_species = np.unique(species_numbers)
    rmses = []
    for sp in unique_species:
        mask = species_numbers == sp
        if mask.sum() == 0:
            continue
        rmse = np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2))
        rmses.append(rmse)
    return float(np.median(rmses))


def compute_pooled_rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _softmax(x):
    """Numerically stable softmax."""
    e = np.exp(x - np.max(x))
    return e / e.sum()


def optimize_weights(oof_list, y_true, species_numbers):
    """Find optimal weights via scipy to minimize LOSO median RMSE."""
    n = len(oof_list)
    if n == 1:
        return np.array([1.0]), compute_loso_median_rmse(
            y_true, oof_list[0], species_numbers
        )

    oof_arr = np.array(oof_list)

    def objective(w_raw):
        w = _softmax(w_raw)
        blend = oof_arr.T @ w
        return compute_loso_median_rmse(y_true, blend, species_numbers)

    best_x = np.zeros(n)
    best_score = objective(best_x)

    # Try multiple random starts
    for seed in range(20):
        rng = np.random.RandomState(seed)
        x0 = rng.randn(n) * 0.5
        res = minimize(objective, x0, method="Nelder-Mead",
                       options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-5})
        if res.fun < best_score:
            best_score = res.fun
            best_x = res.x

    w = _softmax(best_x)
    return w, best_score


def find_experiments(output_dir, pattern):
    """Find experiment directories matching pattern, that have oof_predictions.npy."""
    output_path = Path(output_dir)
    experiments = {}
    for d in sorted(output_path.iterdir()):
        if not d.is_dir():
            continue
        oof_path = d / "oof_predictions.npy"
        config_path = d / "config.yaml"
        if not oof_path.exists():
            continue
        # Extract experiment name from directory (timestamp_name format)
        name_parts = d.name.split("_", 2)
        if len(name_parts) >= 3:
            exp_name = name_parts[2]
        else:
            exp_name = d.name

        # Filter by pattern
        if pattern and not _matches_pattern(exp_name, pattern):
            continue

        experiments[exp_name] = {
            "dir": d,
            "oof_path": oof_path,
            "config_path": config_path,
        }
    return experiments


def _matches_pattern(name, pattern):
    """Simple glob-like matching: 'sweep_*' matches anything starting with 'sweep_'."""
    if pattern.endswith("*"):
        return name.startswith(pattern[:-1])
    return pattern in name


def main():
    parser = argparse.ArgumentParser(description="Ensemble search over OOF predictions")
    parser.add_argument("--output-dir", default="output", help="Directory with experiment outputs")
    parser.add_argument("--data-dir", default="raw_data", help="Raw data directory")
    parser.add_argument("--pattern", default="sweep_", help="Filter experiment names (prefix match)")
    parser.add_argument("--max-k", type=int, default=5, help="Max ensemble size to search")
    parser.add_argument("--top-n", type=int, default=10, help="Number of top results to show")
    args = parser.parse_args()

    # Load training data for ground truth
    print("Loading training data...")
    train_data = load_train(args.data_dir)
    y_true = train_data["target"]
    species_numbers = train_data["species_numbers"]
    n_samples = len(y_true)

    # Find experiments
    experiments = find_experiments(args.output_dir, args.pattern)
    if not experiments:
        print(f"No experiments found matching pattern '{args.pattern}' in {args.output_dir}")
        return

    print(f"\nFound {len(experiments)} experiments:")
    exp_names = sorted(experiments.keys())

    # Load OOF predictions and compute individual scores
    oof_dict = {}
    print(f"\n{'Experiment':<45} {'LOSO Median':>12} {'Pooled RMSE':>12}")
    print("-" * 72)
    for name in exp_names:
        oof = np.load(experiments[name]["oof_path"])
        if len(oof) != n_samples:
            print(f"  SKIP {name}: OOF size {len(oof)} != {n_samples}")
            continue
        oof_dict[name] = oof
        med = compute_loso_median_rmse(y_true, oof, species_numbers)
        pooled = compute_pooled_rmse(y_true, oof)
        print(f"  {name:<43} {med:>12.4f} {pooled:>12.4f}")

    if len(oof_dict) < 2:
        print("\nNeed at least 2 experiments for ensemble search.")
        return

    names = sorted(oof_dict.keys())
    oof_array = [oof_dict[n] for n in names]

    # Search all combinations
    all_results = []

    for k in range(2, min(args.max_k, len(names)) + 1):
        print(f"\nSearching {k}-way ensembles ({len(list(combinations(range(len(names)), k)))} combos)...")
        for combo_idx in combinations(range(len(names)), k):
            combo_names = [names[i] for i in combo_idx]
            combo_oof = [oof_array[i] for i in combo_idx]

            # Equal weights
            eq_blend = np.mean(combo_oof, axis=0)
            eq_score = compute_loso_median_rmse(y_true, eq_blend, species_numbers)

            all_results.append({
                "names": combo_names,
                "k": k,
                "method": "equal",
                "weights": [1.0 / k] * k,
                "loso_median": eq_score,
                "pooled_rmse": compute_pooled_rmse(y_true, eq_blend),
            })

            # Optimized weights
            opt_w, opt_score = optimize_weights(combo_oof, y_true, species_numbers)
            opt_blend = np.average(combo_oof, axis=0, weights=opt_w)

            all_results.append({
                "names": combo_names,
                "k": k,
                "method": "optimized",
                "weights": opt_w.tolist(),
                "loso_median": opt_score,
                "pooled_rmse": compute_pooled_rmse(y_true, opt_blend),
            })

    # Sort by LOSO median
    all_results.sort(key=lambda x: x["loso_median"])

    # Report top N
    print(f"\n{'='*80}")
    print(f"TOP {args.top_n} ENSEMBLES BY LOSO MEDIAN RMSE")
    print(f"{'='*80}")
    for rank, r in enumerate(all_results[:args.top_n], 1):
        weights_str = ", ".join(f"{w:.3f}" for w in r["weights"])
        print(f"\n#{rank}: LOSO Median={r['loso_median']:.4f}  Pooled={r['pooled_rmse']:.4f}  "
              f"({r['method']}, k={r['k']})")
        for name, w in zip(r["names"], r["weights"]):
            print(f"    {w:.3f}  {name}")

    # Save results to JSON
    results_path = Path(args.output_dir) / "ensemble_search_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results[:50], f, indent=2)
    print(f"\nFull results saved to {results_path}")


if __name__ == "__main__":
    main()
