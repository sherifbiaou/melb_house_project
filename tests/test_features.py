"""Tests sur la création de variables et l'encodage."""
import pandas as pd
import pytest

from src.features.creation_variables import ajouter_age_bien, ajouter_variables_temporelles
from src.features.encodage import encoder_ordinal
from src.features.selection import supprimer_colonnes_fuite


@pytest.fixture
def df_propre():
    return pd.DataFrame({
        "Address": ["1 A St", "2 B St"],
        "SellerG": ["Agent1", "Agent2"],
        "Date": ["15/06/2017", "20/03/2018"],
        "YearBuilt": [2000.0, 1990.0],
        "Type": ["h", "u"],
        "Price": [500000.0, 400000.0],
    })


def test_ajouter_variables_temporelles(df_propre):
    resultat = ajouter_variables_temporelles(df_propre)
    assert resultat.loc[0, "sale_year"] == 2017
    assert resultat.loc[0, "sale_month"] == 6


def test_ajouter_age_bien(df_propre):
    df = ajouter_variables_temporelles(df_propre)
    resultat = ajouter_age_bien(df)
    assert resultat.loc[0, "property_age"] == 17  # 2017 - 2000


def test_supprimer_colonnes_fuite(df_propre):
    resultat = supprimer_colonnes_fuite(df_propre)
    for col in ["Address", "SellerG", "Date"]:
        assert col not in resultat.columns


def test_encoder_ordinal(df_propre):
    resultat, encodeur = encoder_ordinal(df_propre, ["Type"])
    assert resultat["Type"].dtype != object
    assert encodeur is not None
