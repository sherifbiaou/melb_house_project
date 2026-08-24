"""Fonctions de visualisation réutilisables pour l'EDA et l'évaluation des modèles."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def _sauvegarder(fig: plt.Figure, chemin: str | Path | None) -> None:
    if chemin is not None:
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin, dpi=150, bbox_inches="tight")


def histogramme(df: pd.DataFrame, colonne: str, titre: str = "", chemin: str | Path | None = None) -> plt.Figure:
    """Trace l'histogramme d'une variable numérique avec sa courbe de densité.

    Args:
        df: DataFrame source.
        colonne: variable numérique à tracer.
        titre: titre du graphique.
        chemin: si fourni, sauvegarde la figure à ce chemin (reports/figures/...).

    Returns:
        Objet Figure matplotlib.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[colonne].dropna(), kde=True, ax=ax, color="#2E5266")
    ax.set_title(titre or f"Distribution de {colonne}")
    ax.set_xlabel(colonne)
    _sauvegarder(fig, chemin)
    return fig


def boxplot_par_groupe(
    df: pd.DataFrame, colonne_num: str, colonne_groupe: str, titre: str = "", chemin: str | Path | None = None
) -> plt.Figure:
    """Trace un boxplot d'une variable numérique par modalité d'une variable catégorielle.

    Args:
        df: DataFrame source.
        colonne_num: variable numérique (axe y).
        colonne_groupe: variable catégorielle (axe x).
        titre: titre du graphique.
        chemin: si fourni, sauvegarde la figure.

    Returns:
        Objet Figure matplotlib.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x=colonne_groupe, y=colonne_num, ax=ax, hue=colonne_groupe, legend=False, palette="crest")
    ax.set_title(titre or f"{colonne_num} par {colonne_groupe}")
    ax.tick_params(axis="x", rotation=30)
    _sauvegarder(fig, chemin)
    return fig


def heatmap_correlation(df: pd.DataFrame, colonnes: list[str] | None = None, chemin: str | Path | None = None) -> plt.Figure:
    """Trace une heatmap de corrélation entre variables numériques.

    Args:
        df: DataFrame source.
        colonnes: sous-ensemble de colonnes numériques à inclure (toutes si None).
        chemin: si fourni, sauvegarde la figure.

    Returns:
        Objet Figure matplotlib.
    """
    data = df[colonnes] if colonnes else df.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, square=True)
    ax.set_title("Matrice de corrélation")
    _sauvegarder(fig, chemin)
    return fig


def nuage_points(
    df: pd.DataFrame, x: str, y: str, hue: str | None = None, titre: str = "", chemin: str | Path | None = None
) -> plt.Figure:
    """Trace un nuage de points entre deux variables numériques.

    Args:
        df: DataFrame source.
        x: variable en abscisse.
        y: variable en ordonnée.
        hue: variable catégorielle optionnelle pour la couleur.
        titre: titre du graphique.
        chemin: si fourni, sauvegarde la figure.

    Returns:
        Objet Figure matplotlib.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, alpha=0.4, ax=ax, palette="crest")
    ax.set_title(titre or f"{y} en fonction de {x}")
    _sauvegarder(fig, chemin)
    return fig


def courbe_predictions_vs_reel(
    y_reel: np.ndarray, y_predit: np.ndarray, titre: str = "", chemin: str | Path | None = None
) -> plt.Figure:
    """Trace le nuage prédictions vs valeurs réelles avec la diagonale idéale (y=x).

    Args:
        y_reel: valeurs réelles de la cible.
        y_predit: valeurs prédites par le modèle.
        titre: titre du graphique.
        chemin: si fourni, sauvegarde la figure.

    Returns:
        Objet Figure matplotlib.
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_reel, y_predit, alpha=0.3, color="#2E5266")
    borne = [min(y_reel.min(), y_predit.min()), max(y_reel.max(), y_predit.max())]
    ax.plot(borne, borne, "r--", label="Prédiction parfaite")
    ax.set_xlabel("Prix réel")
    ax.set_ylabel("Prix prédit")
    ax.set_title(titre or "Prédictions vs réel")
    ax.legend()
    _sauvegarder(fig, chemin)
    return fig
