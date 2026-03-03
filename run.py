import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.runner import run_pipeline
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser(description="NIR Spectroscopy ML Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sg_pls.yaml",
        help="Path to experiment config YAML",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    exp_dir = run_pipeline(config)
    print(f"\nExperiment completed. Artifacts in: {exp_dir}")


if __name__ == "__main__":
    main()
