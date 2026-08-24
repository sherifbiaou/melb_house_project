"""Architectures de réseaux de neurones pour la régression tabulaire."""
from __future__ import annotations

import torch
from torch import nn


class MLPRegression(nn.Module):
    """Perceptron multi-couches pour la régression du prix immobilier.

    Architecture : couches denses décroissantes avec BatchNorm, ReLU et Dropout,
    adaptée à des données tabulaires de taille modeste (~13k lignes) où un
    réseau trop profond surapprendrait rapidement.
    """

    def __init__(self, n_features: int, couches_cachees: tuple[int, ...] = (128, 64, 32), taux_dropout: float = 0.2):
        super().__init__()
        blocs = []
        dim_entree = n_features
        for dim_sortie in couches_cachees:
            blocs += [
                nn.Linear(dim_entree, dim_sortie),
                nn.BatchNorm1d(dim_sortie),
                nn.ReLU(),
                nn.Dropout(taux_dropout),
            ]
            dim_entree = dim_sortie
        blocs.append(nn.Linear(dim_entree, 1))
        self.reseau = nn.Sequential(*blocs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.reseau(x)
