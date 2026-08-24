"""Validation de la qualité des données : valeurs manquantes, doublons, cohérence."""
from __future__ import annotations

import pandas as pd

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)


def rapport_valeurs_manquantes(df: pd.DataFrame) -> pd.DataFrame:
    """Construit un tableau du taux de valeurs manquantes par colonne.

    Args:
        df: DataFrame à analyser.

    Returns:
        DataFrame trié par taux de manquants décroissant, colonnes
        ['colonne', 'n_manquants', 'pct_manquants'].
    """
    n_manquants = df.isna().sum()
    pct = (n_manquants / len(df) * 100).round(2)
    rapport = (
        pd.DataFrame({"colonne": df.columns, "n_manquants": n_manquants.values, "pct_manquants": pct.values})
        .sort_values("pct_manquants", ascending=False)
        .reset_index(drop=True)
    )
    return rapport


def rapport_doublons(df: pd.DataFrame, colonnes_cles: list[str] | None = None) -> dict:
    """Détecte les lignes dupliquées, sur toutes les colonnes ou un sous-ensemble.

    Args:
        df: DataFrame à analyser.
        colonnes_cles: sous-ensemble de colonnes définissant l'unicité (ex: adresse).
            Si None, utilise toutes les colonnes.

    Returns:
        Dictionnaire avec le nombre et le pourcentage de doublons.
    """
    subset = colonnes_cles if colonnes_cles else None
    n_doublons = int(df.duplicated(subset=subset).sum())
    return {
        "n_doublons": n_doublons,
        "pct_doublons": round(n_doublons / len(df) * 100, 2),
        "colonnes_verifiees": colonnes_cles or "toutes",
    }


def rapport_valeurs_aberrantes(df: pd.DataFrame, colonne: str, methode: str = "iqr") -> dict:
    """Détecte les valeurs aberrantes d'une colonne numérique via la méthode IQR.

    Args:
        df: DataFrame à analyser.
        colonne: nom de la colonne numérique.
        methode: méthode de détection ("iqr" uniquement pour l'instant).

    Returns:
        Dictionnaire avec bornes, nombre et pourcentage de valeurs hors bornes.
    """
    serie = df[colonne].dropna()
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    borne_basse, borne_haute = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_aberrants = int(((serie < borne_basse) | (serie > borne_haute)).sum())
    return {
        "colonne": colonne,
        "borne_basse": round(borne_basse, 2),
        "borne_haute": round(borne_haute, 2),
        "n_aberrants": n_aberrants,
        "pct_aberrants": round(n_aberrants / len(serie) * 100, 2),
    }


def resume_qualite(df: pd.DataFrame) -> dict:
    """Résumé global de la qualité du dataset (forme, manquants, doublons, types).

    Args:
        df: DataFrame à analyser.

    Returns:
        Dictionnaire de synthèse utilisé dans le notebook 01 et le rapport.
    """
    manquants = rapport_valeurs_manquantes(df)
    doublons = rapport_doublons(df)
    return {
        "n_lignes": len(df),
        "n_colonnes": df.shape[1],
        "colonnes_avec_manquants": int((manquants["n_manquants"] > 0).sum()),
        "pct_cellules_manquantes": round(df.isna().sum().sum() / df.size * 100, 2),
        "n_doublons_stricts": doublons["n_doublons"],
        "types": df.dtypes.astype(str).value_counts().to_dict(),
    }
