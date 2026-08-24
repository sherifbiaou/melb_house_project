"""Sélection des variables candidates pour la modélisation."""
from __future__ import annotations

import pandas as pd


def matrice_correlation_cible(df: pd.DataFrame, cible: str = "Price") -> pd.Series:
    """Calcule la corrélation de Pearson entre chaque variable numérique et la cible.

    Args:
        df: DataFrame avec variables numériques déjà encodées.
        cible: nom de la colonne cible.

    Returns:
        Series triée par corrélation absolue décroissante (cible exclue).
    """
    numeriques = df.select_dtypes(include="number")
    correlations = numeriques.corr()[cible].drop(cible)
    return correlations.reindex(correlations.abs().sort_values(ascending=False).index)


def supprimer_colonnes_fuite(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les colonnes qui ne doivent jamais entrer dans un modèle.

    Address et SellerG sont des identifiants à trop forte cardinalité et sans
    valeur prédictive généralisable (l'agent immobilier n'influence pas le
    prix physique du bien). Date brute est remplacée par les variables
    temporelles dérivées.

    Args:
        df: DataFrame après feature engineering.

    Returns:
        DataFrame sans les colonnes à risque.
    """
    a_retirer = [c for c in ["Address", "SellerG", "Date"] if c in df.columns]
    return df.drop(columns=a_retirer)
