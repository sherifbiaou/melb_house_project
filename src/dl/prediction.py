"""Sauvegarde, chargement et prédiction avec le réseau de neurones entraîné."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from src.dl.preparation import destandardiser
from src.dl.reseaux import MLPRegression


def sauvegarder_reseau(modele: MLPRegression, chemin: str | Path, params_construction: dict) -> None:
    """Sauvegarde les poids du réseau ainsi que les paramètres nécessaires pour le recharger.

    Args:
        modele: réseau entraîné.
        chemin: chemin de destination (.pt), ex: models/dl/mlp_regression.pt.
        params_construction: dict {n_features, couches_cachees, taux_dropout} pour
            pouvoir reconstruire l'architecture exacte au chargement.
    """
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": modele.state_dict(), "params_construction": params_construction}, chemin)


def charger_reseau(chemin: str | Path) -> MLPRegression:
    """Recharge un réseau sauvegardé avec sauvegarder_reseau.

    Args:
        chemin: chemin du fichier .pt.

    Returns:
        Instance de MLPRegression avec les poids restaurés, en mode évaluation.
    """
    checkpoint = torch.load(chemin, weights_only=False)
    modele = MLPRegression(**checkpoint["params_construction"])
    modele.load_state_dict(checkpoint["state_dict"])
    modele.eval()
    return modele


def predire(modele: MLPRegression, X: pd.DataFrame, params_standardisation: dict) -> pd.Series:
    """Prédit le prix réel (dollars) pour de nouvelles observations standardisées.

    Args:
        modele: réseau entraîné.
        X: features standardisées (mêmes colonnes/ordre que l'entraînement).
        params_standardisation: dict {moyenne, ecart_type} de la cible d'origine.

    Returns:
        Series des prix prédits en dollars, indexée comme X.
    """
    modele.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X.values, dtype=torch.float32)
        predictions_std = modele(X_tensor).numpy().ravel()
    predictions = destandardiser(predictions_std, params_standardisation)
    return pd.Series(predictions, index=X.index, name="Price_predit")
