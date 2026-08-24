"""Évaluation du réseau de neurones sur un DataLoader."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dl.preparation import destandardiser
from src.ml.evaluation import calculer_metriques


def predire_loader(modele: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Génère les prédictions du réseau sur un DataLoader complet.

    Args:
        modele: réseau entraîné.
        loader: DataLoader (val ou test).

    Returns:
        Tuple (y_reel, y_predit) en arrays numpy, à l'échelle standardisée.
    """
    modele.eval()
    y_reel_liste, y_predit_liste = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            predictions = modele(X_batch)
            y_reel_liste.append(y_batch.numpy())
            y_predit_liste.append(predictions.numpy())
    return np.concatenate(y_reel_liste).ravel(), np.concatenate(y_predit_liste).ravel()


def evaluer_reseau(modele: nn.Module, loader: DataLoader, params_standardisation: dict) -> dict:
    """Évalue le réseau et retourne les métriques à l'échelle réelle des prix (dollars).

    Args:
        modele: réseau entraîné.
        loader: DataLoader (val ou test).
        params_standardisation: dict {moyenne, ecart_type} issu de standardiser_cible,
            utilisé pour ramener les prédictions à l'échelle des prix réels.

    Returns:
        Dictionnaire de métriques (MAE, RMSE, MAPE_%, R2) en dollars réels.
    """
    y_reel_std, y_predit_std = predire_loader(modele, loader)
    y_reel = destandardiser(y_reel_std, params_standardisation)
    y_predit = destandardiser(y_predit_std, params_standardisation)
    return calculer_metriques(y_reel, y_predit)
