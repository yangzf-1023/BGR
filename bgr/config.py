from __future__ import annotations

import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "main.json"


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PACKAGE_ROOT / cfg_path
    cfg_path = cfg_path.resolve()
    payload = json.loads(cfg_path.read_text())
    payload["_config_path"] = str(cfg_path)
    return payload


def resolve_root(config: dict, override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override).resolve()
    root = Path(config.get("root", "."))
    if root.is_absolute():
        return root
    config_path = Path(config.get("_config_path", DEFAULT_CONFIG)).resolve()
    base = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    return (base / root).resolve()


def format_path(template: str, root: Path, scene: str | int) -> Path:
    rendered = template.format(scene=scene, scene_pad=f"{int(scene):03d}")
    path = Path(rendered)
    return path if path.is_absolute() else root / path
