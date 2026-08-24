"""Évaluation et comparaison des modèles de régression."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score


def calculer_metriques(y_reel: np.ndarray, y_predit: np.ndarray) -> dict:
    """Calcule les métriques standard de régression.

    Args:
        y_reel: valeurs réelles.
        y_predit: valeurs prédites.

    Returns:
        Dictionnaire avec MAE, RMSE, MAPE (%) et R².
    """
    return {
        "MAE": round(mean_absolute_error(y_reel, y_predit), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_reel, y_predit))), 2),
        "MAPE_%": round(mean_absolute_percentage_error(y_reel, y_predit) * 100, 2),
        "R2": round(r2_score(y_reel, y_predit), 4),
    }


def evaluer_modele(modele: Any, X: pd.DataFrame, y: pd.Series) -> dict:
    """Évalue un modèle entraîné sur un jeu de données donné.

    Args:
        modele: modèle entraîné disposant d'une méthode .predict().
        X: features.
        y: cible réelle.

    Returns:
        Dictionnaire de métriques (voir calculer_metriques).
    """
    y_predit = modele.predict(X)
    return calculer_metriques(y.values, y_predit)


def comparer_modeles(modeles: dict[str, Any], X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Évalue plusieurs modèles sur le même jeu de données et compare leurs performances.

    Args:
        modeles: dictionnaire {nom: modele_entraine}.
        X: features.
        y: cible réelle.

    Returns:
        DataFrame trié par RMSE croissant (meilleur modèle en premier).
    """
    lignes = []
    for nom, modele in modeles.items():
        metriques = evaluer_modele(modele, X, y)
        metriques["modele"] = nom
        lignes.append(metriques)
    df = pd.DataFrame(lignes).set_index("modele").sort_values("RMSE")
    return df


def importance_variables(modele: Any, colonnes: list[str], top_n: int = 15) -> pd.DataFrame:
    """Extrait l'importance des variables d'un modèle à base d'arbres.

    Args:
        modele: modèle entraîné disposant de .feature_importances_ (RF, XGBoost, arbre).
        colonnes: noms des variables dans le même ordre que X_train.
        top_n: nombre de variables les plus importantes à retourner.

    Returns:
        DataFrame trié par importance décroissante.
    """
    importances = pd.DataFrame({"variable": colonnes, "importance": modele.feature_importances_})
    return importances.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
