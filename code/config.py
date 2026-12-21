"""Resolve the project root and validate run configurations.

The run name is used as a directory name for checkpoints, noise arrays and
results, so it is validated here once for both training and evaluation.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_config(filename):
    """Read a JSON configuration from configuration/ and validate its run name."""
    path = ROOT / "configuration" / filename
    with path.open(encoding="utf-8") as file:
        config = json.load(file)

    name = config["RUN_NAME"] if filename == "pipeline.json" else config["run_name"]
    # Reject names that could escape the project tree or collide with parent paths.
    if not name.strip() or name in (".", "..") or Path(name).name != name:
        raise ValueError("Run name must be a single directory name")
    return config
