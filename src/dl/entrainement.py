"""Boucle d'entraînement du réseau de neurones avec early stopping."""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)


def entrainer_reseau(
    modele: nn.Module,
    loader_train: DataLoader,
    loader_val: DataLoader,
    n_epochs: int = 100,
    taux_apprentissage: float = 1e-3,
    patience: int = 10,
) -> dict:
    """Entraîne le réseau avec Adam, MSE loss, et early stopping sur la perte de validation.

    Args:
        modele: instance de MLPRegression (ou compatible).
        loader_train: DataLoader d'entraînement.
        loader_val: DataLoader de validation.
        n_epochs: nombre maximal d'époques.
        taux_apprentissage: learning rate de l'optimiseur Adam.
        patience: nombre d'époques sans amélioration avant arrêt anticipé.

    Returns:
        Dictionnaire {"historique_train": [...], "historique_val": [...], "meilleure_epoch": int}.
        Le modèle passé en argument est modifié en place : ses poids sont ceux
        de la meilleure époque (restaurés après l'entraînement).
    """
    optimiseur = torch.optim.Adam(modele.parameters(), lr=taux_apprentissage, weight_decay=1e-5)
    fonction_perte = nn.MSELoss()

    meilleure_perte_val = float("inf")
    meilleurs_poids = copy.deepcopy(modele.state_dict())
    compteur_patience = 0
    historique_train, historique_val = [], []

    for epoch in range(1, n_epochs + 1):
        modele.train()
        perte_train_cumulee = 0.0
        for X_batch, y_batch in loader_train:
            optimiseur.zero_grad()
            predictions = modele(X_batch)
            perte = fonction_perte(predictions, y_batch)
            perte.backward()
            optimiseur.step()
            perte_train_cumulee += perte.item() * len(X_batch)
        perte_train = perte_train_cumulee / len(loader_train.dataset)

        modele.eval()
        perte_val_cumulee = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader_val:
                predictions = modele(X_batch)
                perte_val_cumulee += fonction_perte(predictions, y_batch).item() * len(X_batch)
        perte_val = perte_val_cumulee / len(loader_val.dataset)

        historique_train.append(perte_train)
        historique_val.append(perte_val)

        if perte_val < meilleure_perte_val:
            meilleure_perte_val = perte_val
            meilleurs_poids = copy.deepcopy(modele.state_dict())
            compteur_patience = 0
        else:
            compteur_patience += 1

        if epoch == 1 or epoch % 10 == 0:
            logger.info("Époque %3d | perte train: %.4f | perte val: %.4f", epoch, perte_train, perte_val)

        if compteur_patience >= patience:
            logger.info("Early stopping à l'époque %d (patience=%d atteinte).", epoch, patience)
            break

    modele.load_state_dict(meilleurs_poids)
    return {
        "historique_train": historique_train,
        "historique_val": historique_val,
        "meilleure_perte_val": meilleure_perte_val,
    }
