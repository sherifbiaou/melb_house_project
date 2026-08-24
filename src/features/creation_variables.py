"""Création de nouvelles variables à partir des données nettoyées."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)


def ajouter_variables_temporelles(df: pd.DataFrame, colonne_date: str = "Date") -> pd.DataFrame:
    """Extrait année, mois, jour de semaine et trimestre à partir de la date de vente.

    Args:
        df: DataFrame contenant une colonne date au format jour/mois/année.
        colonne_date: nom de la colonne date source.

    Returns:
        DataFrame enrichi des colonnes sale_year, sale_month, sale_dayofweek, sale_quarter.
    """
    df = df.copy()
    dates = pd.to_datetime(df[colonne_date], format="%d/%m/%Y", errors="coerce")
    df["sale_year"] = dates.dt.year
    df["sale_month"] = dates.dt.month
    df["sale_dayofweek"] = dates.dt.dayofweek
    df["sale_quarter"] = dates.dt.quarter
    return df


def ajouter_age_bien(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule l'âge du bien au moment de la vente (sale_year - YearBuilt).

    Args:
        df: DataFrame contenant YearBuilt et sale_year (voir ajouter_variables_temporelles).

    Returns:
        DataFrame enrichi de la colonne property_age, plancher à 0.
    """
    df = df.copy()
    df["property_age"] = (df["sale_year"] - df["YearBuilt"]).clip(lower=0)
    return df


def ajouter_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des ratios structurels utiles pour capturer la densité/l'efficacité du bien.

    Args:
        df: DataFrame nettoyé contenant Rooms, BuildingArea, Landsize, Bathroom.

    Returns:
        DataFrame enrichi de room_size_ratio, land_to_building_ratio, bathroom_per_room.
    """
    df = df.copy()
    df["room_size_ratio"] = df["BuildingArea"] / df["Rooms"].replace(0, np.nan)
    df["land_to_building_ratio"] = df["Landsize"] / df["BuildingArea"].replace(0, np.nan)
    df["bathroom_per_room"] = df["Bathroom"] / df["Rooms"].replace(0, np.nan)
    df[["room_size_ratio", "land_to_building_ratio", "bathroom_per_room"]] = df[
        ["room_size_ratio", "land_to_building_ratio", "bathroom_per_room"]
    ].fillna(0)
    return df


def ajouter_distance_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """Discrétise la distance au centre-ville en tranches interprétables.

    Args:
        df: DataFrame contenant la colonne Distance (km au CBD).

    Returns:
        DataFrame enrichi de la colonne distance_bucket (catégorielle ordonnée).
    """
    df = df.copy()
    bornes = [-0.01, 5, 10, 20, 30, np.inf]
    etiquettes = ["0-5km", "5-10km", "10-20km", "20-30km", "30km+"]
    df["distance_bucket"] = pd.cut(df["Distance"], bins=bornes, labels=etiquettes)
    return df


def pipeline_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Applique l'ensemble des transformations de création de variables.

    Args:
        df: DataFrame nettoyé (sortie de pipeline_nettoyage).

    Returns:
        DataFrame enrichi de toutes les nouvelles variables.
    """
    df = ajouter_variables_temporelles(df)
    df = ajouter_age_bien(df)
    df = ajouter_ratios(df)
    df = ajouter_distance_bucket(df)
    logger.info("Feature engineering terminé : %d colonnes au total", df.shape[1])
    return df
