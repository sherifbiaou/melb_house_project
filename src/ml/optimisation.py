"""Optimisation des hyperparamètres par recherche aléatoire validée par cross-validation."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV
from xgboost import XGBRegressor

from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)

GRILLES_PAR_DEFAUT: dict[str, dict] = {
    "random_forest": {
        "n_estimators": [200, 300, 500, 700],
        "max_depth": [8, 12, 16, 20, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", 0.5, 0.8],
    },
    "xgboost": {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
    },
}

ESTIMATEURS: dict[str, Any] = {
    "random_forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "xgboost": XGBRegressor(random_state=42, n_jobs=-1),
}


def optimiser_modele(
    nom: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = 20,
    cv: int = 5,
    grille: dict | None = None,
) -> RandomizedSearchCV:
    """Recherche aléatoire d'hyperparamètres avec validation croisée K-Fold.

    Args:
        nom: clé du modèle ("random_forest" ou "xgboost").
        X_train: features d'entraînement.
        y_train: cible d'entraînement.
        n_iter: nombre de combinaisons testées.
        cv: nombre de folds pour la validation croisée.
        grille: grille d'hyperparamètres à utiliser (GRILLES_PAR_DEFAUT si None).

    Returns:
        Objet RandomizedSearchCV ajusté (.best_estimator_ contient le meilleur modèle).
    """
    grille = grille or GRILLES_PAR_DEFAUT[nom]
    recherche = RandomizedSearchCV(
        estimator=ESTIMATEURS[nom],
        param_distributions=grille,
        n_iter=n_iter,
        cv=KFold(n_splits=cv, shuffle=True, random_state=42),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    logger.info("Optimisation de '%s' : %d combinaisons x %d folds...", nom, n_iter, cv)
    recherche.fit(X_train, y_train)
    logger.info("Meilleurs paramètres pour '%s' : %s", nom, recherche.best_params_)
    logger.info("Meilleur RMSE (CV) : %.2f", -recherche.best_score_)
    return recherche
