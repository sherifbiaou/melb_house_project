"""Composants réutilisables de l'interface Streamlit (formulaire, affichage résultats)."""
from __future__ import annotations

import pandas as pd
import streamlit as st


def formulaire_bien() -> dict:
    """Affiche le formulaire de saisie des caractéristiques d'un bien et retourne les valeurs.

    Returns:
        Dictionnaire des caractéristiques saisies par l'utilisateur.
    """
    col1, col2, col3 = st.columns(3)
    with col1:
        rooms = st.number_input("Nombre de pièces", 1, 10, 3)
        bathroom = st.number_input("Salles de bain", 0, 5, 1)
        car = st.number_input("Places de parking", 0, 5, 1)
    with col2:
        distance = st.number_input("Distance au centre-ville (km)", 0.0, 50.0, 10.0)
        landsize = st.number_input("Surface du terrain (m²)", 0.0, 2000.0, 400.0)
        building_area = st.number_input("Surface habitable (m²)", 0.0, 500.0, 150.0)
    with col3:
        year_built = st.number_input("Année de construction", 1840, 2018, 1990)
        type_bien = st.selectbox("Type de bien", ["h", "u", "t"], help="h=maison, u=appartement, t=maison mitoyenne")
        region = st.selectbox(
            "Région",
            ["Northern Metropolitan", "Southern Metropolitan", "Western Metropolitan",
             "Eastern Metropolitan", "South-Eastern Metropolitan"],
        )
    return {
        "Rooms": rooms, "Bathroom": bathroom, "Car": car, "Distance": distance,
        "Landsize": landsize, "BuildingArea": building_area, "YearBuilt": year_built,
        "Type": type_bien, "Regionname": region,
    }


def afficher_metriques(metriques: dict) -> None:
    """Affiche un dictionnaire de métriques de régression sous forme de cartes Streamlit.

    Args:
        metriques: dictionnaire {"MAE": ..., "RMSE": ..., "MAPE_%": ..., "R2": ...}.
    """
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("MAE", f"{metriques['MAE']:,.0f} $")
    col2.metric("RMSE", f"{metriques['RMSE']:,.0f} $")
    col3.metric("MAPE", f"{metriques['MAPE_%']:.1f} %")
    col4.metric("R²", f"{metriques['R2']:.3f}")
