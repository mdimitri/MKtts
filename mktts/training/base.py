from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from ..config import PROJECT_ROOT


def get_git_state() -> dict[str, Any]:
    """Capture current Git commit hash and dirty status for scientific traceability."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": False}


class BaseRunner(ABC):
    """Pluggable interface for TTS training backends (Piper, Matcha-TTS, etc.)."""

    architecture: str = "base"

    @abstractmethod
    def check_environment(self) -> dict[str, Any]:
        """Return availability info (installed, cuda_available, message)."""

    @abstractmethod
    def build_command(self, run_dir: Path, config: dict[str, Any], resume_ckpt: Path | None) -> list[str]:
        """Return CLI command to launch real training."""
