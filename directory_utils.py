from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent / "csv_clean"


def fetch_dirs(project):
    """Return the input and output paths for a project."""
    return ROOT / project / "input", ROOT / project / "output"


def ensure_dirs(config):
    """Create missing project directories."""
    for project in config.PROJECTS:
        for directory in fetch_dirs(project):
            directory.mkdir(parents=True, exist_ok=True)


def verify_dirs(project):
    """checking if input/output paths exist"""
    for path in fetch_dirs(project):
        if os.path.exists(path) and path.is_dir():
            pass
        else:
            raise FileNotFoundError(f"folder does not exist: {path}")
