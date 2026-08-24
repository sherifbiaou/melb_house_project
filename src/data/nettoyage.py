"""Nettoyage du dataset Melbourne Housing.

Problèmes réels identifiés sur ce dataset (voir notebook 02) :
- YearBuilt : min=1196 (impossible, erreur de saisie), ~40% de manquants
- BuildingArea : max=44515 m² (aberrant pour du résidentiel), 17 valeurs à 0, ~47% manquants
- Landsize : 1939 valeurs à 0 (terrain nul = probablement non renseigné, pas un vrai 0)
- CouncilArea : ~10% manquants
- 5 doublons sur (Address, Date) : même bien vendu revalidé/republié
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)

ANNEE_CONSTRUCTION_MIN_PLAUSIBLE = 1840  # plus vieux bâtiment colonial de Melbourne
ANNEE_CONSTRUCTION_MAX_PLAUSIBLE = 2018  # dernière année du dataset


def supprimer_doublons(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les doublons stricts (Address, Date) en gardant la première occurrence.

    Args:
        df: DataFrame brut.

    Returns:
        DataFrame sans doublons.
    """
    avant = len(df)
    df = df.drop_duplicates(subset=["Address", "Date"], keep="first").copy()
    logger.info("Doublons supprimés : %d lignes retirées", avant - len(df))
    return df


def corriger_valeurs_impossibles(df: pd.DataFrame) -> pd.DataFrame:
    """Met à NaN les valeurs physiquement impossibles avant imputation.

    Règles :
        - YearBuilt hors [1840, 2018] -> NaN (ex: 1196 est une erreur de saisie).
        - BuildingArea == 0 -> NaN (une surface habitable nulle n'a pas de sens).
        - Landsize == 0 -> NaN (traité comme "non renseigné", pas comme terrain nul,
          car 1939 lignes à 0 est trop élevé pour être un vrai terrain de taille 0).

    Args:
        df: DataFrame après suppression des doublons.

    Returns:
        DataFrame avec les valeurs impossibles remplacées par NaN.
    """
    df = df.copy()
    masque_annee = (df["YearBuilt"] < ANNEE_CONSTRUCTION_MIN_PLAUSIBLE) | (
        df["YearBuilt"] > ANNEE_CONSTRUCTION_MAX_PLAUSIBLE
    )
    n_annees_corrigees = int(masque_annee.sum())
    df.loc[masque_annee, "YearBuilt"] = np.nan

    n_surface_nulle = int((df["BuildingArea"] == 0).sum())
    df.loc[df["BuildingArea"] == 0, "BuildingArea"] = np.nan

    n_terrain_nul = int((df["Landsize"] == 0).sum())
    df.loc[df["Landsize"] == 0, "Landsize"] = np.nan

    logger.info(
        "Valeurs impossibles corrigées : %d années, %d surfaces=0, %d terrains=0",
        n_annees_corrigees,
        n_surface_nulle,
        n_terrain_nul,
    )
    return df


def imputer_manquants(df: pd.DataFrame) -> pd.DataFrame:
    """Impute les valeurs manquantes selon une stratégie par variable.

    Stratégie :
        - BuildingArea, Landsize : médiane par (Suburb, Type) puis médiane globale en repli.
        - YearBuilt : médiane par Suburb puis médiane globale en repli.
        - CouncilArea : mode par Suburb puis "Inconnu" en repli.
        - Car : 0 (absence de garage renseignée = pas de place de parking).

    Args:
        df: DataFrame après correction des valeurs impossibles.

    Returns:
        DataFrame sans valeurs manquantes sur ces colonnes.
    """
    df = df.copy()

    for col in ["BuildingArea", "Landsize"]:
        df[col] = df.groupby(["Suburb", "Type"])[col].transform(lambda s: s.fillna(s.median()))
        df[col] = df[col].fillna(df[col].median())

    df["YearBuilt"] = df.groupby("Suburb")["YearBuilt"].transform(lambda s: s.fillna(s.median()))
    df["YearBuilt"] = df["YearBuilt"].fillna(df["YearBuilt"].median())

    mode_par_quartier = df.groupby("Suburb")["CouncilArea"].transform(
        lambda s: s.fillna(s.mode().iloc[0] if not s.mode().empty else "Inconnu")
    )
    df["CouncilArea"] = mode_par_quartier.fillna("Inconnu")

    df["Car"] = df["Car"].fillna(0)

    restants = df.isna().sum()
    restants = restants[restants > 0]
    if len(restants):
        logger.warning("Colonnes encore incomplètes après imputation :\n%s", restants)
    else:
        logger.info("Imputation terminée : plus aucune valeur manquante.")
    return df


def pipeline_nettoyage(df: pd.DataFrame) -> pd.DataFrame:
    """Exécute le pipeline complet de nettoyage dans l'ordre correct.

    Args:
        df: DataFrame brut (sortie de charger_donnees_brutes).

    Returns:
        DataFrame nettoyé, prêt pour le feature engineering.
    """
    df = supprimer_doublons(df)
    df = corriger_valeurs_impossibles(df)
    df = imputer_manquants(df)
    return df
