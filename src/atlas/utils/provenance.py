"""Provenance metadata helper logged alongside every experiment output."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def get_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scipy", "sklearn", "torch", "gymnasium", "stable_baselines3"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[pkg] = "unavailable"
    return versions


def write_provenance(
    output_dir: str | Path,
    *,
    config_path: str,
    seeds: list[int],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write provenance.json capturing commit, config path, seeds, and library versions."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "git_commit": get_git_commit(),
        "config_path": config_path,
        "seeds": seeds,
        "library_versions": get_library_versions(),
        "extra": extra or {},
    }
    path = out / "provenance.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
