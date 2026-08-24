"""Tests sur le chargement, la validation et le nettoyage des données."""
import pandas as pd
import pytest

from src.data.nettoyage import corriger_valeurs_impossibles, pipeline_nettoyage, supprimer_doublons
from src.data.validation import rapport_doublons, rapport_valeurs_manquantes


@pytest.fixture
def df_brut():
    return pd.DataFrame({
        "Address": ["1 A St", "2 B St", "1 A St"],
        "Date": ["1/01/2017", "2/01/2017", "1/01/2017"],
        "Suburb": ["X", "Y", "X"],
        "Type": ["h", "u", "h"],
        "YearBuilt": [1995, 1196, 2000],
        "BuildingArea": [120.0, 0.0, 90.0],
        "Landsize": [300.0, 0.0, 250.0],
        "CouncilArea": ["C1", None, "C1"],
        "Car": [1.0, None, 2.0],
        "Price": [500000.0, 300000.0, 450000.0],
    })


def test_supprimer_doublons(df_brut):
    resultat = supprimer_doublons(df_brut)
    assert len(resultat) == 2


def test_corriger_valeurs_impossibles(df_brut):
    resultat = corriger_valeurs_impossibles(df_brut)
    assert pd.isna(resultat.loc[1, "YearBuilt"])  # 1196 est impossible
    assert pd.isna(resultat.loc[1, "BuildingArea"])  # 0 devient NaN
    assert pd.isna(resultat.loc[1, "Landsize"])  # 0 devient NaN


def test_pipeline_nettoyage_sans_manquants(df_brut):
    resultat = pipeline_nettoyage(df_brut)
    assert resultat.isna().sum().sum() == 0


def test_rapport_valeurs_manquantes(df_brut):
    rapport = rapport_valeurs_manquantes(df_brut)
    assert "colonne" in rapport.columns
    assert (rapport["pct_manquants"] >= 0).all()


def test_rapport_doublons(df_brut):
    rapport = rapport_doublons(df_brut, colonnes_cles=["Address", "Date"])
    assert rapport["n_doublons"] == 1
