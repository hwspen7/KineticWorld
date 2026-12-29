"""Resolve source-checkout paths independently of the caller's working directory."""

from pathlib import Path
import os


def project_root() -> Path:
    configured = os.environ.get("KINETICWORLD_HOME")
    if configured:
        root = Path(configured).expanduser().resolve()
        if not (root / "configs").is_dir():
            raise RuntimeError(f"KINETICWORLD_HOME has no configs directory: {root}")
        return root
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    # Non-editable installations may use a working directory containing configs.
    return Path.cwd().resolve()
