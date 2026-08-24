"""Entraînement des modèles ML candidats."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)

MODELES_PAR_DEFAUT: dict[str, Any] = {
    "regression_lineaire": LinearRegression(),
    "arbre_decision": DecisionTreeRegressor(max_depth=12, random_state=42),
    "random_forest": RandomForestRegressor(n_estimators=300, max_depth=16, n_jobs=-1, random_state=42),
    "xgboost": XGBRegressor(
        n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1,
    ),
}


def entrainer_modele(nom: str, X_train: pd.DataFrame, y_train: pd.Series, modeles: dict | None = None) -> Any:
    """Entraîne un modèle nommé sur les données d'entraînement.

    Args:
        nom: clé du modèle dans le dictionnaire (voir MODELES_PAR_DEFAUT).
        X_train: features d'entraînement.
        y_train: cible d'entraînement.
        modeles: dictionnaire de modèles à utiliser (MODELES_PAR_DEFAUT si None).

    Returns:
        Modèle scikit-learn / xgboost entraîné.
    """
    modeles = modeles or MODELES_PAR_DEFAUT
    modele = modeles[nom]
    logger.info("Entraînement de '%s' sur %d observations...", nom, len(X_train))
    modele.fit(X_train, y_train)
    return modele


def entrainer_tous(X_train: pd.DataFrame, y_train: pd.Series, modeles: dict | None = None) -> dict[str, Any]:
    """Entraîne tous les modèles candidats et retourne le dictionnaire des modèles entraînés.

    Args:
        X_train: features d'entraînement.
        y_train: cible d'entraînement.
        modeles: dictionnaire de modèles à utiliser (MODELES_PAR_DEFAUT si None).

    Returns:
        Dictionnaire {nom_modele: modele_entraine}.
    """
    modeles = modeles or MODELES_PAR_DEFAUT
    return {nom: entrainer_modele(nom, X_train, y_train, modeles) for nom in modeles}
