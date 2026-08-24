"""Statistiques descriptives et tests pour l'EDA."""
from __future__ import annotations

import pandas as pd
from scipy import stats


def resume_numerique(df: pd.DataFrame, colonne: str) -> dict:
    """Résumé statistique complet d'une variable numérique.

    Args:
        df: DataFrame source.
        colonne: nom de la colonne numérique.

    Returns:
        Dictionnaire avec moyenne, médiane, écart-type, min, max, skewness, kurtosis.
    """
    serie = df[colonne].dropna()
    return {
        "moyenne": round(serie.mean(), 2),
        "mediane": round(serie.median(), 2),
        "ecart_type": round(serie.std(), 2),
        "min": round(serie.min(), 2),
        "max": round(serie.max(), 2),
        "asymetrie": round(stats.skew(serie), 3),
        "kurtosis": round(stats.kurtosis(serie), 3),
    }


def comparaison_groupes(df: pd.DataFrame, colonne_num: str, colonne_groupe: str) -> pd.DataFrame:
    """Compare la moyenne d'une variable numérique entre modalités d'une variable catégorielle.

    Args:
        df: DataFrame source.
        colonne_num: variable numérique (ex: Price).
        colonne_groupe: variable catégorielle définissant les groupes (ex: Type).

    Returns:
        DataFrame trié par moyenne décroissante, colonnes [groupe, moyenne, mediane, n].
    """
    agg = (
        df.groupby(colonne_groupe)[colonne_num]
        .agg(moyenne="mean", mediane="median", n="count")
        .round(2)
        .sort_values("moyenne", ascending=False)
        .reset_index()
    )
    return agg


def test_anova(df: pd.DataFrame, colonne_num: str, colonne_groupe: str) -> dict:
    """Test ANOVA à un facteur : la moyenne de colonne_num diffère-t-elle entre groupes ?

    Args:
        df: DataFrame source.
        colonne_num: variable numérique dépendante.
        colonne_groupe: variable catégorielle indépendante.

    Returns:
        Dictionnaire avec la statistique F, la p-value et la conclusion à 5%.
    """
    groupes = [g[colonne_num].dropna().values for _, g in df.groupby(colonne_groupe)]
    f_stat, p_value = stats.f_oneway(*groupes)
    return {
        "f_statistique": round(f_stat, 3),
        "p_value": p_value,
        "significatif_5pct": bool(p_value < 0.05),
    }
