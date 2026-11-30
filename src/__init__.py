"""Automated Garment Detail Correction Pipeline with Mathematical Pixel-Lock Guarantee."""

from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _resolve_package_version() -> str:
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject_path.is_file():
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        project = data.get("project")
        if isinstance(project, dict) and isinstance(project.get("version"), str):
            return project["version"]
    try:
        return version("garment-fix-pipeline")
    except PackageNotFoundError:
        return "0.0.0+unknown"


__version__ = _resolve_package_version()
