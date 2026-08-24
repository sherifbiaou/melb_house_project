"""Chargement d'un modèle entraîné et prédiction sur de nouvelles données."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def sauvegarder_modele(modele: Any, chemin: str | Path) -> None:
    """Sérialise un modèle entraîné sur disque (.pkl).

    Args:
        modele: modèle entraîné (scikit-learn ou xgboost).
        chemin: chemin de destination, ex: models/ml/random_forest.pkl.
    """
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, chemin)


def charger_modele(chemin: str | Path) -> Any:
    """Charge un modèle sérialisé depuis le disque.

    Args:
        chemin: chemin du fichier .pkl.

    Returns:
        Modèle désérialisé, prêt pour .predict().
    """
    return joblib.load(chemin)


def predire(modele: Any, X: pd.DataFrame) -> pd.Series:
    """Génère des prédictions de prix pour de nouvelles observations.

    Args:
        modele: modèle entraîné.
        X: features au même format que lors de l'entraînement (mêmes colonnes, même ordre).

    Returns:
        Series des prix prédits, indexée comme X.
    """
    return pd.Series(modele.predict(X), index=X.index, name="Price_predit")
