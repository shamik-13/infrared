import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml


class TargetTransformer:
    """Reversible target transformation (sqrt, log1p, or identity)."""

    def __init__(self, method: Optional[str] = None):
        if method not in (None, "sqrt", "log1p"):
            raise ValueError(f"Unknown target_transform: {method}")
        self.method = method

    def forward(self, y: np.ndarray) -> np.ndarray:
        if self.method == "sqrt":
            return np.sqrt(y)
        elif self.method == "log1p":
            return np.log1p(y)
        return y

    def inverse(self, y: np.ndarray) -> np.ndarray:
        if self.method == "sqrt":
            return np.square(y)
        elif self.method == "log1p":
            return np.expm1(y)
        return y


def create_experiment_dir(output_base: str, experiment_name: str = "") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dirname = f"{timestamp}_{experiment_name}" if experiment_name else timestamp
    exp_dir = Path(output_base) / dirname
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], exp_dir: Path):
    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)


def save_metrics(metrics: Dict[str, Any], path: Path, filename: str = "metrics.json"):
    with open(path / filename, "w") as f:
        json.dump(metrics, f, indent=2)


def setup_logger(name: str, exp_dir: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # Clear existing handlers to avoid duplicates across runs
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(exp_dir / "run.log")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
