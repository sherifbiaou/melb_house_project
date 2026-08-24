"""Préparation des tenseurs PyTorch à partir des données tabulaires."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class DatasetImmobilier(Dataset):
    """Dataset PyTorch enveloppant les features et la cible sous forme de tenseurs."""

    def __init__(self, X: pd.DataFrame, y: pd.Series):
        self.X = torch.tensor(X.values, dtype=torch.float32)
        self.y = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def creer_dataloaders(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    taille_batch: int = 64,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Construit les DataLoaders PyTorch pour train/val/test.

    Args:
        X_train, y_train, X_val, y_val, X_test, y_test: splits déjà standardisés
            (voir src.ml.preparation.standardiser — la cible est aussi souvent
            standardisée séparément, voir standardiser_cible).
        taille_batch: taille des mini-lots.

    Returns:
        Tuple (loader_train, loader_val, loader_test).
    """
    loader_train = DataLoader(DatasetImmobilier(X_train, y_train), batch_size=taille_batch, shuffle=True)
    loader_val = DataLoader(DatasetImmobilier(X_val, y_val), batch_size=taille_batch, shuffle=False)
    loader_test = DataLoader(DatasetImmobilier(X_test, y_test), batch_size=taille_batch, shuffle=False)
    return loader_train, loader_val, loader_test


def standardiser_cible(y_train: pd.Series, y_val: pd.Series, y_test: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, dict]:
    """Standardise la cible (moyenne 0, écart-type 1) — les réseaux de neurones
    convergent nettement mieux sur une cible à faible amplitude que sur des prix
    bruts en centaines de milliers de dollars.

    Args:
        y_train, y_val, y_test: cibles brutes.

    Returns:
        Tuple (y_train_std, y_val_std, y_test_std, params) où params contient
        moyenne et écart-type du train, nécessaires pour dé-standardiser les
        prédictions ensuite.
    """
    moyenne, ecart_type = y_train.mean(), y_train.std()
    params = {"moyenne": moyenne, "ecart_type": ecart_type}
    return (
        (y_train - moyenne) / ecart_type,
        (y_val - moyenne) / ecart_type,
        (y_test - moyenne) / ecart_type,
        params,
    )


def destandardiser(y_std: np.ndarray, params: dict) -> np.ndarray:
    """Ramène des prédictions standardisées à l'échelle réelle des prix.

    Args:
        y_std: array de valeurs standardisées.
        params: dictionnaire {moyenne, ecart_type} retourné par standardiser_cible.

    Returns:
        Array de valeurs à l'échelle originale (dollars).
    """
    return y_std * params["ecart_type"] + params["moyenne"]
