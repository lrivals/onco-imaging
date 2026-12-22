"""Chemins du dépôt et des données (data/ hors git, remplaçable par DATA_DIR)."""

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
SPLITS_DIR = ROOT / "data" / "splits"  # versionné (identifiants de cas publics, pas d'images)


def data_dir() -> Path:
    """Dossier des données : $DATA_DIR, sinon data/ à la racine du dépôt."""
    return Path(os.environ.get("DATA_DIR", ROOT / "data"))


def load_config(name: str = "data") -> dict:
    """Lit configs/<name>.yaml."""
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
