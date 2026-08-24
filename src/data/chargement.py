"""Chargement des données brutes du projet Melbourne Housing."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)


def charger_donnees_brutes(chemin: str | Path) -> pd.DataFrame:
    """Charge le fichier CSV brut de ventes immobilières.

    Args:
        chemin: chemin vers le fichier CSV (ex: data/raw/melb_data.csv).

    Returns:
        DataFrame brut, sans aucune transformation.
    """
    chemin = Path(chemin)
    logger.info("Chargement des données brutes depuis %s", chemin)
    df = pd.read_csv(chemin)
    logger.info("Données chargées : %d lignes, %d colonnes", *df.shape)
    return df


def sauvegarder(df: pd.DataFrame, chemin: str | Path) -> None:
    """Sauvegarde un DataFrame en CSV, en créant le dossier parent si besoin.

    Args:
        df: DataFrame à sauvegarder.
        chemin: chemin de destination.
    """
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(chemin, index=False)
    logger.info("Fichier sauvegardé : %s (%d lignes)", chemin, len(df))
