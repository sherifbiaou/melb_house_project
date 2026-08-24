"""Chargement de la configuration du projet (configs/config.yaml)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

RACINE_PROJET = Path(__file__).resolve().parents[2]


def charger_config(chemin: str | Path = RACINE_PROJET / "configs" / "config.yaml") -> dict[str, Any]:
    """Charge le fichier de configuration YAML du projet.

    Args:
        chemin: chemin vers le fichier config.yaml.

    Returns:
        Dictionnaire de configuration.
    """
    chemin = Path(chemin)
    with open(chemin, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
