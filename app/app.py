"""Application Streamlit : prédiction du prix d'un bien immobilier à Melbourne.

Lancement de l'appli :
    streamlit run app/app.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))

from interface import afficher_metriques, formulaire_bien 
from src.dl.prediction import charger_reseau
from src.dl.prediction import predire as predire_dl  
from src.ml.evaluation import evaluer_modele  

RACINE = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="Prévision Prix Immobilier - Melbourne", page_icon="🏠", layout="wide")


@st.cache_resource
def charger_ressources():
    """Charge une seule fois le modèle ML, le réseau DL, l'encodeur, le scaler et X_train."""
    modele_ml = joblib.load(RACINE / "models" / "ml" / "modele_ml_final.pkl")
    encodeur = joblib.load(RACINE / "preprocessing" / "encoder.pkl")
    scaler = joblib.load(RACINE / "preprocessing" / "scaler.pkl")
    X_train = pd.read_csv(RACINE / "data" / "processed" / "X_train.csv")
    y_train = pd.read_csv(RACINE / "data" / "processed" / "y_train.csv").iloc[:, 0]
    reseau = None
    chemin_dl = RACINE / "models" / "dl" / "mlp_regression.pt"
    if chemin_dl.exists():
        reseau = charger_reseau(chemin_dl)
    return modele_ml, encodeur, scaler, X_train, y_train, reseau


def construire_ligne_prediction(saisie: dict, X_train: pd.DataFrame, encodeur) -> pd.DataFrame:
    """Construit une ligne complète de features à partir de la saisie utilisateur.

    Les colonnes non saisies (Suburb, Postcode, coordonnées GPS, Method...) sont
    complétées par la médiane du jeu d'entraînement — hypothèse simplificatrice
    assumée pour cette démo, documentée dans le README.

    Args:
        saisie: dictionnaire retourné par formulaire_bien().
        X_train: jeu d'entraînement encodé, utilisé comme référence de colonnes/médianes.
        encodeur: OrdinalEncoder entraîné, pour encoder Type et Regionname.

    Returns:
        DataFrame à une ligne, avec les mêmes colonnes et le même ordre que X_train.
    """
    ligne = X_train.median(numeric_only=True).to_dict()

    aujourdhui = date.today()
    ligne["Rooms"] = saisie["Rooms"]
    ligne["Bathroom"] = saisie["Bathroom"]
    ligne["Car"] = saisie["Car"]
    ligne["Distance"] = saisie["Distance"]
    ligne["Landsize"] = saisie["Landsize"]
    ligne["BuildingArea"] = saisie["BuildingArea"]
    ligne["YearBuilt"] = saisie["YearBuilt"]
    ligne["sale_year"] = aujourdhui.year
    ligne["sale_month"] = aujourdhui.month
    ligne["sale_dayofweek"] = aujourdhui.weekday()
    ligne["sale_quarter"] = (aujourdhui.month - 1) // 3 + 1
    ligne["property_age"] = max(aujourdhui.year - saisie["YearBuilt"], 0)
    ligne["room_size_ratio"] = saisie["BuildingArea"] / saisie["Rooms"] if saisie["Rooms"] else 0
    ligne["land_to_building_ratio"] = (
        saisie["Landsize"] / saisie["BuildingArea"] if saisie["BuildingArea"] else 0
    )
    ligne["bathroom_per_room"] = saisie["Bathroom"] / saisie["Rooms"] if saisie["Rooms"] else 0

    # Colonnes encodées par l'OrdinalEncoder, dans l'ordre où il a été entraîné.
    colonnes_encodees = ["Suburb", "Type", "Method", "CouncilArea", "Regionname", "distance_bucket"]
    bornes = [-0.01, 5, 10, 20, 30, np.inf]
    etiquettes = ["0-5km", "5-10km", "10-20km", "20-30km", "30km+"]
    bucket = pd.cut([saisie["Distance"]], bins=bornes, labels=etiquettes)[0]

    for i, col in enumerate(colonnes_encodees):
        categories = list(encodeur.categories_[i])
        if col == "Type":
            valeur = saisie["Type"]
        elif col == "Regionname":
            valeur = saisie["Regionname"]
        elif col == "distance_bucket":
            valeur = str(bucket)
        else:
            valeur = None  # Suburb, Method, CouncilArea non saisis -> valeur la plus fréquente

        if valeur is not None and valeur in categories:
            ligne[col] = float(categories.index(valeur))
        else:
            ligne[col] = float(X_train[col].mode().iloc[0])

    return pd.DataFrame([ligne])[X_train.columns]


def main() -> None:
    st.title("Prévision du prix immobilier de Melbourne")
    st.caption(
        "Projet data sur le dataset 'Melbourne Housing Market'. "
        "Renseignez les caractéristiques d'un bien pour estimer son prix de vente."
    )

    modele_ml, encodeur, scaler, X_train, y_train, reseau = charger_ressources()

    onglet_prediction, onglet_performance = st.tabs(["Prédiction", "Performance des modèles"])

    with onglet_prediction:
        st.subheader("Caractéristiques du bien")
        saisie = formulaire_bien()

        if st.button("Estimer le prix", type="primary"):
            ligne = construire_ligne_prediction(saisie, X_train, encodeur)
            prix_ml = modele_ml.predict(ligne)[0]

            st.divider()
            col1, col2 = st.columns(2)
            col1.metric("Estimation XGBoost (ML)", f"{prix_ml:,.0f} $ AUD")

            if reseau is not None:
                ligne_scaled = pd.DataFrame(scaler.transform(ligne), columns=ligne.columns)
                params_std = {"moyenne": y_train.mean(), "ecart_type": y_train.std()}
                prix_dl = predire_dl(reseau, ligne_scaled, params_std).iloc[0]
                col2.metric("Estimation réseau de neurones (DL)", f"{prix_dl:,.0f} $ AUD")

            st.info(
                "Les champs non saisis (quartier précis, méthode de vente, coordonnées GPS...) "
                "sont complétés par la valeur médiane du jeu d'entraînement — l'estimation est "
                "donc indicative, pas une expertise immobilière.",
                icon="🤚",
            )

    with onglet_performance:
        st.subheader("Performance sur le jeu de test")
        X_test = pd.read_csv(RACINE / "data" / "processed" / "X_test.csv")
        y_test = pd.read_csv(RACINE / "data" / "processed" / "y_test.csv").iloc[:, 0]
        metriques_ml = evaluer_modele(modele_ml, X_test, y_test)
        st.markdown("**XGBoost (meilleur modèle ML)**")
        afficher_metriques(metriques_ml)

        chemin_comparaison = RACINE / "reports" / "tables" / "comparaison_finale.csv"
        if chemin_comparaison.exists():
            st.markdown("**Comparaison ML vs DL** (voir `notebooks/14_comparaison_ml_dl.ipynb`)")
            st.dataframe(pd.read_csv(chemin_comparaison, index_col=0))


if __name__ == "__main__":
    main()
