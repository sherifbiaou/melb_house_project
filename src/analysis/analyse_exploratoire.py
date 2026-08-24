"""Orchestration de l'analyse exploratoire : assemble les briques de statistiques.py
en un rapport structuré, réutilisable depuis un notebook ou un script.
"""
from __future__ import annotations

import pandas as pd

from src.analysis.statistiques import comparaison_groupes, resume_numerique, test_anova
from src.features.selection import matrice_correlation_cible


def rapport_eda(df: pd.DataFrame, cible: str = "Price") -> dict:
    """Construit un rapport EDA structuré sur la variable cible et ses facteurs.

    Args:
        df: DataFrame nettoyé et enrichi (post feature engineering).
        cible: variable cible du projet (Price).

    Returns:
        Dictionnaire contenant : résumé de la cible, effet du type de bien,
        effet de la région, corrélations numériques principales.
    """
    rapport: dict = {
        "resume_cible": resume_numerique(df, cible),
        "effet_type_bien": comparaison_groupes(df, cible, "Type").to_dict(orient="records"),
        "effet_region": comparaison_groupes(df, cible, "Regionname").to_dict(orient="records"),
        "anova_type_bien": test_anova(df, cible, "Type"),
        "anova_region": test_anova(df, cible, "Regionname"),
    }

    numeriques = df.select_dtypes(include="number")
    if cible in numeriques.columns:
        rapport["correlations_top10"] = matrice_correlation_cible(numeriques, cible).head(10).to_dict()

    return rapport
