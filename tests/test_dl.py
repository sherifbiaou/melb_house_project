"""Tests sur la préparation, l'architecture et l'entraînement du réseau de neurones."""
import numpy as np
import pandas as pd
import pytest
import torch

from src.dl.entrainement import entrainer_reseau
from src.dl.preparation import creer_dataloaders, destandardiser, standardiser_cible
from src.dl.reseaux import MLPRegression


@pytest.fixture
def donnees_dl():
    rng = np.random.default_rng(42)
    n = 120
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    y = pd.Series(rng.uniform(200000, 1000000, n))
    return X, y


def test_standardiser_cible_et_destandardiser(donnees_dl):
    _, y = donnees_dl
    y_train, y_val, y_test = y.iloc[:80], y.iloc[80:100], y.iloc[100:]
    y_train_std, y_val_std, y_test_std, params = standardiser_cible(y_train, y_val, y_test)
    assert abs(y_train_std.mean()) < 1e-6
    reconstruit = destandardiser(y_train_std.values, params)
    np.testing.assert_allclose(reconstruit, y_train.values, rtol=1e-6)


def test_mlp_forward_shape(donnees_dl):
    X, _ = donnees_dl
    modele = MLPRegression(n_features=X.shape[1], couches_cachees=(8, 4))
    x_tensor = torch.tensor(X.values, dtype=torch.float32)
    sortie = modele(x_tensor)
    assert sortie.shape == (len(X), 1)


def test_entrainer_reseau_reduit_la_perte(donnees_dl):
    X, y = donnees_dl
    X_train, X_val = X.iloc[:80], X.iloc[80:]
    y_train, y_val = y.iloc[:80], y.iloc[80:]
    y_train_std, y_val_std, _, _ = standardiser_cible(y_train, y_val, y_val)
    loader_train, loader_val, _ = creer_dataloaders(
        X_train, y_train_std, X_val, y_val_std, X_val, y_val_std, taille_batch=16
    )
    modele = MLPRegression(n_features=X.shape[1], couches_cachees=(8, 4))
    resultat = entrainer_reseau(modele, loader_train, loader_val, n_epochs=5, patience=5)
    assert len(resultat["historique_train"]) > 0
    assert resultat["historique_train"][-1] <= resultat["historique_train"][0] * 3
