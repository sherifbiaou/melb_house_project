"""Pipeline complet du projet : données brutes -> nettoyage -> features -> ML -> DL -> évaluation.

Usage :
    python main.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.chargement import charger_donnees_brutes, sauvegarder
from src.data.nettoyage import pipeline_nettoyage
from src.dl.entrainement import entrainer_reseau
from src.dl.evaluation import evaluer_reseau
from src.dl.preparation import creer_dataloaders, standardiser_cible
from src.dl.prediction import sauvegarder_reseau
from src.dl.reseaux import MLPRegression
from src.features.creation_variables import pipeline_feature_engineering
from src.features.encodage import encoder_ordinal
from src.features.selection import supprimer_colonnes_fuite
from src.ml.entrainement import entrainer_tous
from src.ml.evaluation import comparer_modeles
from src.ml.prediction import sauvegarder_modele
from src.ml.preparation import split_train_val_test, standardiser
from src.utils.configuration import charger_config
from src.utils.logging import obtenir_logger
from src.utils.reproductibilite import fixer_graine

logger = obtenir_logger(__name__)


def main() -> None:
    config = charger_config()
    fixer_graine(config["projet"]["graine_aleatoire"])
    cible = config["donnees"]["cible"]

    # 1. Chargement + nettoyage --------------------------------------------------
    df_brut = charger_donnees_brutes(config["donnees"]["fichier_brut"])
    df_propre = pipeline_nettoyage(df_brut)
    sauvegarder(df_propre, config["donnees"]["fichier_interim"])

    # 2. Feature engineering ------------------------------------------------------
    df_features = pipeline_feature_engineering(df_propre)
    df_features = supprimer_colonnes_fuite(df_features)

    colonnes_categorielles = df_features.select_dtypes(include=["object", "category", "str"]).columns.tolist()
    df_encode, encodeur = encoder_ordinal(df_features, colonnes_categorielles)
    sauvegarder(df_encode, config["donnees"]["fichier_clean"])

    import joblib
    joblib.dump(encodeur, Path(config["chemins"]["preprocessing"]) / "encoder.pkl")

    # 3. Split train / val / test --------------------------------------------------
    X_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(
        df_encode, cible=cible, colonne_date=config["split"]["colonne_chronologique"],
        taille_val=config["split"]["taille_validation"], taille_test=config["split"]["taille_test"],
    )
    for nom, obj in [("X_train", X_train), ("X_val", X_val), ("X_test", X_test),
                      ("y_train", y_train), ("y_val", y_val), ("y_test", y_test)]:
        chemin = Path("data/processed") / f"{nom}.csv"
        obj.to_csv(chemin, index=False, header=True)
    logger.info("Splits sauvegardés dans data/processed/")

    # 4. Modèles ML -----------------------------------------------------------------
    modeles_ml = entrainer_tous(X_train, y_train)
    comparaison_val = comparer_modeles(modeles_ml, X_val, y_val)
    logger.info("Comparaison des modèles ML sur validation :\n%s", comparaison_val)

    for nom, modele in modeles_ml.items():
        sauvegarder_modele(modele, Path(config["chemins"]["modeles_ml"]) / f"{nom}.pkl")

    meilleur_nom_ml = comparaison_val.index[0]
    sauvegarder_modele(modeles_ml[meilleur_nom_ml], Path(config["chemins"]["modeles_ml"]) / "modele_ml_final.pkl")
    comparaison_test_ml = comparer_modeles({meilleur_nom_ml: modeles_ml[meilleur_nom_ml]}, X_test, y_test)
    logger.info("Meilleur modèle ML (%s) sur test :\n%s", meilleur_nom_ml, comparaison_test_ml)

    # 5. Modèle DL --------------------------------------------------------------------
    X_train_s, X_val_s, X_test_s, scaler = standardiser(X_train, X_val, X_test)
    joblib.dump(scaler, Path(config["chemins"]["preprocessing"]) / "scaler.pkl")

    y_train_std, y_val_std, y_test_std, params_std = standardiser_cible(y_train, y_val, y_test)
    loader_train, loader_val, loader_test = creer_dataloaders(
        X_train_s, y_train_std, X_val_s, y_val_std, X_test_s, y_test_std,
        taille_batch=config["dl"]["taille_batch"],
    )

    params_reseau = dict(
        n_features=X_train_s.shape[1],
        couches_cachees=tuple(config["dl"]["couches_cachees"]),
        taux_dropout=config["dl"]["taux_dropout"],
    )
    reseau = MLPRegression(**params_reseau)
    entrainer_reseau(
        reseau, loader_train, loader_val,
        n_epochs=config["dl"]["n_epochs_max"],
        taux_apprentissage=config["dl"]["taux_apprentissage"],
        patience=config["dl"]["patience_early_stopping"],
    )
    metriques_dl_test = evaluer_reseau(reseau, loader_test, params_std)
    logger.info("Réseau de neurones sur test : %s", metriques_dl_test)
    sauvegarder_reseau(reseau, Path(config["chemins"]["modeles_dl"]) / "mlp_regression.pt", params_reseau)

    logger.info("Pipeline terminé avec succès.")


if __name__ == "__main__":
    main()
