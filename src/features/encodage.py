"""Encodage des variables catégorielles."""
from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder


def encoder_frequence(df: pd.DataFrame, colonne: str) -> pd.Series:
    """Encode une variable catégorielle par sa fréquence d'apparition.

    Utile pour les variables à forte cardinalité (ex: Suburb, ~350 modalités)
    où le one-hot exploserait la dimensionnalité.

    Args:
        df: DataFrame source.
        colonne: nom de la colonne catégorielle à encoder.

    Returns:
        Series numérique (fréquence relative de chaque modalité).
    """
    freq = df[colonne].value_counts(normalize=True)
    return df[colonne].map(freq)


def encoder_cible(
    df_train: pd.DataFrame, y_train: pd.Series, colonnes: list[str]
) -> tuple[pd.DataFrame, TargetEncoder]:
    """Encode des variables catégorielles par la moyenne (lissée) de la cible.

    IMPORTANT : le TargetEncoder doit être *fit* uniquement sur le train pour
    éviter la fuite de données (data leakage), puis appliqué en transform sur
    validation/test avec le même encodeur.

    Args:
        df_train: DataFrame d'entraînement.
        y_train: cible d'entraînement (Price).
        colonnes: liste des colonnes catégorielles à encoder.

    Returns:
        Tuple (DataFrame train encodé, encodeur entraîné à réutiliser en transform).
    """
    encodeur = TargetEncoder(target_type="continuous", random_state=42)
    df_train = df_train.copy()
    df_train[colonnes] = encodeur.fit_transform(df_train[colonnes], y_train)
    return df_train, encodeur


def encoder_ordinal(df: pd.DataFrame, colonnes: list[str]) -> tuple[pd.DataFrame, OrdinalEncoder]:
    """Encode des variables catégorielles à faible cardinalité en entiers.

    Args:
        df: DataFrame source.
        colonnes: colonnes catégorielles à encoder (ex: Type, Method, Regionname).

    Returns:
        Tuple (DataFrame encodé, encodeur entraîné à réutiliser en transform).
    """
    encodeur = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df = df.copy()
    df[colonnes] = encodeur.fit_transform(df[colonnes])
    return df, encodeur
