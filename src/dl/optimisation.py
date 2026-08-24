"""Recherche d'hyperparamètres pour le réseau de neurones (grid search manuelle).

PyTorch n'a pas d'équivalent natif à GridSearchCV : on boucle sur une petite
grille de configurations, on entraîne à chaque fois avec early stopping, et on
garde la configuration minimisant la perte de validation.
"""
from __future__ import annotations

import itertools

from torch.utils.data import DataLoader

from src.dl.entrainement import entrainer_reseau
from src.dl.reseaux import MLPRegression
from src.utils.logging import obtenir_logger

logger = obtenir_logger(__name__)

GRILLE_PAR_DEFAUT = {
    "couches_cachees": [(64, 32), (128, 64, 32), (256, 128, 64)],
    "taux_dropout": [0.1, 0.2, 0.3],
    "taux_apprentissage": [1e-3, 5e-4],
}


def rechercher_hyperparametres(
    n_features: int,
    loader_train: DataLoader,
    loader_val: DataLoader,
    grille: dict | None = None,
    n_epochs: int = 60,
    patience: int = 8,
) -> dict:
    """Teste toutes les combinaisons de la grille et retourne la meilleure configuration.

    Args:
        n_features: nombre de variables d'entrée du réseau.
        loader_train: DataLoader d'entraînement.
        loader_val: DataLoader de validation.
        grille: dictionnaire de listes d'hyperparamètres (GRILLE_PAR_DEFAUT si None).
        n_epochs: nombre maximal d'époques par configuration.
        patience: patience de l'early stopping par configuration.

    Returns:
        Dictionnaire {"meilleurs_params": dict, "meilleur_modele": MLPRegression,
        "meilleure_perte_val": float, "tous_resultats": list[dict]}.
    """
    grille = grille or GRILLE_PAR_DEFAUT
    combinaisons = list(itertools.product(*grille.values()))
    cles = list(grille.keys())

    meilleure_perte = float("inf")
    meilleurs_params, meilleur_modele = None, None
    tous_resultats = []

    for combo in combinaisons:
        params = dict(zip(cles, combo))
        modele = MLPRegression(
            n_features=n_features,
            couches_cachees=params["couches_cachees"],
            taux_dropout=params["taux_dropout"],
        )
        resultat = entrainer_reseau(
            modele, loader_train, loader_val,
            n_epochs=n_epochs, taux_apprentissage=params["taux_apprentissage"], patience=patience,
        )
        perte_val = resultat["meilleure_perte_val"]
        tous_resultats.append({**params, "perte_val": perte_val})
        logger.info("Config %s -> perte_val=%.4f", params, perte_val)

        if perte_val < meilleure_perte:
            meilleure_perte = perte_val
            meilleurs_params = params
            meilleur_modele = modele

    logger.info("Meilleure configuration : %s (perte_val=%.4f)", meilleurs_params, meilleure_perte)
    return {
        "meilleurs_params": meilleurs_params,
        "meilleur_modele": meilleur_modele,
        "meilleure_perte_val": meilleure_perte,
        "tous_resultats": tous_resultats,
    }
