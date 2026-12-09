import os
from pathlib import Path


def project_root() -> Path:
    override = os.environ.get("YUMEMI_HOME")
    if override:
        return Path(override).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def data_dir() -> Path:
    return project_root() / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def cache_dir() -> Path:
    return data_dir() / "cache"


def datasets_dir() -> Path:
    return data_dir() / "datasets"


def checkpoints_dir() -> Path:
    return data_dir() / "checkpoints"


def runs_dir() -> Path:
    return project_root() / "runs"


def configs_dir() -> Path:
    return project_root() / "configs"
