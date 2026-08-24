"""Préparation des données pour les modèles ML : split, scaling."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)


def split_train_val_test(
    df: pd.DataFrame,
    cible: str = "Price",
    colonne_date: str | None = "sale_year",
    taille_val: float = 0.15,
    taille_test: float = 0.15,
    graine: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Découpe le dataset en train/validation/test.

    Si colonne_date est fournie, le split est chronologique (trie par date puis
    coupe) pour éviter toute fuite d'information du futur vers le passé — un
    point méthodologique déjà validé pour ce projet (voir mémoire projet).
    Sinon, split aléatoire stratifié classique.

    Args:
        df: DataFrame prêt pour la modélisation (features + cible).
        cible: nom de la colonne cible.
        colonne_date: colonne à utiliser pour trier avant un split chronologique.
            Passer None pour un split aléatoire.
        taille_val: proportion réservée à la validation.
        taille_test: proportion réservée au test.
        graine: graine aléatoire (utilisée seulement si colonne_date est None).

    Returns:
        Tuple (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    X = df.drop(columns=[cible])
    y = df[cible]

    if colonne_date and colonne_date in df.columns:
        ordre = df[colonne_date].sort_values().index
        X, y = X.loc[ordre], y.loc[ordre]
        n = len(df)
        n_test = int(n * taille_test)
        n_val = int(n * taille_val)
        X_train, y_train = X.iloc[: n - n_val - n_test], y.iloc[: n - n_val - n_test]
        X_val, y_val = X.iloc[n - n_val - n_test : n - n_test], y.iloc[n - n_val - n_test : n - n_test]
        X_test, y_test = X.iloc[n - n_test :], y.iloc[n - n_test :]
        logger.info("Split chronologique sur '%s' effectué.", colonne_date)
    else:
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=taille_val + taille_test, random_state=graine)
        ratio_test = taille_test / (taille_val + taille_test)
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=ratio_test, random_state=graine)
        logger.info("Split aléatoire effectué (graine=%d).", graine)

    logger.info(
        "Tailles -> train: %d | val: %d | test: %d", len(X_train), len(X_val), len(X_test)
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def standardiser(
    X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Standardise les variables numériques (moyenne 0, écart-type 1).

    Le scaler est fit UNIQUEMENT sur X_train pour éviter la fuite de données,
    puis appliqué en transform sur val/test.

    Args:
        X_train: features d'entraînement (déjà entièrement numériques).
        X_val: features de validation.
        X_test: features de test.

    Returns:
        Tuple (X_train_scaled, X_val_scaled, X_test_scaled, scaler entraîné).
    """
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_val_s = pd.DataFrame(scaler.transform(X_val), columns=X_val.columns, index=X_val.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    return X_train_s, X_val_s, X_test_s, scaler
