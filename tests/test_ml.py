"""Tests sur la préparation, l'entraînement et l'évaluation des modèles ML."""
import numpy as np
import pandas as pd
import pytest

from src.ml.entrainement import entrainer_modele
from src.ml.evaluation import calculer_metriques, comparer_modeles
from src.ml.preparation import split_train_val_test, standardiser


@pytest.fixture
def df_ml():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "sale_year": rng.integers(2016, 2018, n),
        "Rooms": rng.integers(1, 6, n),
        "Distance": rng.uniform(1, 30, n),
        "Price": rng.uniform(200000, 1500000, n),
    })


def test_split_chronologique_tailles(df_ml):
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df_ml, cible="Price", colonne_date="sale_year", taille_val=0.15, taille_test=0.15
    )
    assert len(X_train) + len(X_val) + len(X_test) == len(df_ml)
    assert "Price" not in X_train.columns


def test_standardiser_moyenne_nulle(df_ml):
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df_ml, cible="Price", colonne_date="sale_year"
    )
    X_train_s, X_val_s, X_test_s, scaler = standardiser(X_train, X_val, X_test)
    assert abs(X_train_s.mean().mean()) < 1e-6


def test_entrainer_modele_regression_lineaire(df_ml):
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df_ml, cible="Price", colonne_date="sale_year"
    )
    modele = entrainer_modele("regression_lineaire", X_train, y_train)
    predictions = modele.predict(X_val)
    assert len(predictions) == len(X_val)


def test_calculer_metriques():
    y_reel = np.array([100.0, 200.0, 300.0])
    y_predit = np.array([110.0, 190.0, 310.0])
    metriques = calculer_metriques(y_reel, y_predit)
    assert set(metriques.keys()) == {"MAE", "RMSE", "MAPE_%", "R2"}
    assert metriques["MAE"] > 0


def test_comparer_modeles(df_ml):
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df_ml, cible="Price", colonne_date="sale_year"
    )
    modele = entrainer_modele("regression_lineaire", X_train, y_train)
    comparaison = comparer_modeles({"regression_lineaire": modele}, X_val, y_val)
    assert "RMSE" in comparaison.columns
