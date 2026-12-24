from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_config(cfg: dict[str, Any]) -> None:
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def resolve_path(rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_paths(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    paths_cfg = cfg.get("paths", {})
    paths = {
        "root": PROJECT_ROOT,
        "input": resolve_path(paths_cfg.get("input_dir", "input")),
        "legacy_dataset": resolve_path(paths_cfg.get("legacy_dataset_dir", "dataset")),
        "processed": resolve_path(paths_cfg.get("processed_dir", "processed")),
        "runs": resolve_path(paths_cfg.get("runs_dir", "runs")),
        "db": resolve_path(paths_cfg.get("db_path", "mktts.db")),
    }
    for key in ("input", "processed", "runs"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths
