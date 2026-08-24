"""Génère les 14 notebooks du projet à partir de définitions structurées.
Usage : python scripts/generer_notebooks.py
"""
import nbformat as nbf
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_NOTEBOOKS = RACINE / "notebooks"

SETUP = """import sys
sys.path.append('..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', 40)
"""


def nb(nom_fichier, titre, cellules):
    n = nbf.v4.new_notebook()
    n["cells"] = [nbf.v4.new_markdown_cell(f"# {titre}")]
    for c in cellules:
        if c["type"] == "md":
            n["cells"].append(nbf.v4.new_markdown_cell(c["src"]))
        else:
            n["cells"].append(nbf.v4.new_code_cell(c["src"]))
    n["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    with open(DOSSIER_NOTEBOOKS / nom_fichier, "w") as f:
        nbf.write(n, f)
    print("écrit:", nom_fichier)


# ---------------------------------------------------------------------------
nb("01_comprehension_donnees.ipynb", "01 · Compréhension des données", [
    {"type": "md", "src": "Premier contact avec `melb_data.csv` : dimensions, types, dictionnaire des variables, "
                           "cible du projet. Objectif : comprendre ce que représente chaque ligne avant tout nettoyage."},
    {"type": "code", "src": SETUP + "\nfrom src.data.chargement import charger_donnees_brutes\ndf = charger_donnees_brutes('../data/raw/melb_data.csv')\ndf.shape"},
    {"type": "code", "src": "df.head()"},
    {"type": "code", "src": "df.dtypes"},
    {"type": "md", "src": "**Dictionnaire des variables** (voir aussi `reports/tables/dictionnaire_variables.csv`) :\n\n"
                           "| Variable | Type | Description |\n|---|---|---|\n"
                           "| Suburb | catégorielle | Quartier du bien |\n"
                           "| Rooms | numérique | Nombre de pièces |\n"
                           "| Type | catégorielle | h=maison, u=appartement, t=maison mitoyenne |\n"
                           "| Price | numérique (cible) | Prix de vente en AUD |\n"
                           "| Method | catégorielle | Méthode de vente (S=vendu, SP=vendu avant enchère, PI=invendu...) |\n"
                           "| Distance | numérique | Distance au centre-ville (km) |\n"
                           "| Bedroom2/Bathroom/Car | numérique | Chambres / salles de bain / places parking |\n"
                           "| Landsize/BuildingArea | numérique | Surface terrain / surface habitable (m²) |\n"
                           "| YearBuilt | numérique | Année de construction |\n"
                           "| CouncilArea/Regionname | catégorielle | Zone administrative / région |\n"
                           "| Lattitude/Longtitude | numérique | Coordonnées GPS |\n"
                           "| Propertycount | numérique | Nombre de biens dans le quartier |"},
    {"type": "code", "src": "df.describe().T"},
    {"type": "md", "src": "**Constat clé Jour 1** : `Price` est la cible. `Address` et `SellerG` sont des identifiants "
                           "à trop forte cardinalité pour être des features directes. `Date` doit être décomposée en "
                           "variables temporelles plutôt qu'utilisée brute."},
])

nb("02_nettoyage_donnees.ipynb", "02 · Nettoyage des données", [
    {"type": "md", "src": "Application du pipeline `src.data.nettoyage` : valeurs manquantes, valeurs impossibles, "
                           "doublons. Toute la logique vit dans `src/data/nettoyage.py` — ce notebook documente et "
                           "vérifie chaque étape, il ne réécrit pas la logique."},
    {"type": "code", "src": SETUP + "\nfrom src.data.chargement import charger_donnees_brutes\nfrom src.data.validation import rapport_valeurs_manquantes, rapport_doublons\ndf = charger_donnees_brutes('../data/raw/melb_data.csv')\nrapport_valeurs_manquantes(df)"},
    {"type": "md", "src": "**Constats** : `BuildingArea` (~47%) et `YearBuilt` (~40%) sont massivement incomplets — "
                           "trop pour être supprimés, une imputation par groupe (quartier/type) est nécessaire. "
                           "`CouncilArea` (~10%) et `Car` (<1%) sont plus légers."},
    {"type": "code", "src": "rapport_doublons(df, colonnes_cles=['Address', 'Date'])"},
    {"type": "code", "src": "print('YearBuilt min/max avant correction :', df.YearBuilt.min(), df.YearBuilt.max())\nprint('Landsize == 0 :', (df.Landsize == 0).sum(), 'lignes -> traitées comme non renseigné, pas comme un vrai terrain nul')\nprint('BuildingArea == 0 :', (df.BuildingArea == 0).sum(), 'lignes')"},
    {"type": "code", "src": "from src.data.nettoyage import pipeline_nettoyage\ndf_propre = pipeline_nettoyage(df)\ndf_propre.isna().sum().sum()"},
    {"type": "code", "src": "df_propre.to_csv('../data/interim/melb_interim.csv', index=False)\ndf_propre.shape"},
])

nb("03_analyse_exploratoire.ipynb", "03 · Analyse exploratoire (EDA)", [
    {"type": "md", "src": "Analyse de la variable cible `Price` et de ses principaux facteurs, en s'appuyant sur "
                           "`src.analysis`. Objectif : identifier les variables prometteuses avant modélisation."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/interim/melb_interim.csv')\nfrom src.analysis.statistiques import resume_numerique, comparaison_groupes, test_anova\nresume_numerique(df, 'Price')"},
    {"type": "code", "src": "plt.figure(figsize=(8,5))\nplt.hist(df['Price'], bins=60, color='#2E5266')\nplt.title('Distribution du prix de vente')\nplt.xlabel('Price (AUD)'); plt.ylabel(\"Nombre d'observations\")\nplt.savefig('../reports/figures/distribution_price.png', dpi=150, bbox_inches='tight')\nplt.show()"},
    {"type": "code", "src": "comparaison_groupes(df, 'Price', 'Type')"},
    {"type": "code", "src": "test_anova(df, 'Price', 'Type')"},
    {"type": "md", "src": "**Effet du type de bien** : les maisons (h) se vendent nettement plus cher que les "
                           "appartements (u), avec un écart significatif (ANOVA p < 0.05)."},
    {"type": "code", "src": "comparaison_groupes(df, 'Price', 'Regionname')"},
    {"type": "code", "src": "num = df.select_dtypes(include='number')\ncorr = num.corr()['Price'].drop('Price').sort_values(key=abs, ascending=False)\ncorr.head(10)"},
    {"type": "md", "src": "**Corrélations dominantes** : `Rooms`, `Bathroom`, `BuildingArea` et `Distance` (négative) "
                           "sont les variables numériques les plus liées au prix — cohérent avec l'intuition immobilière "
                           "(plus grand, plus proche du centre = plus cher)."},
])

nb("04_visualisation.ipynb", "04 · Visualisation", [
    {"type": "md", "src": "Visualisations complémentaires à l'EDA, en s'appuyant sur `src.visualization.graphiques`."},
    {"type": "code", "src": SETUP + "\nimport sys; sys.path.append('..')\nfrom src.visualization.graphiques import histogramme, boxplot_par_groupe, heatmap_correlation, nuage_points\ndf = pd.read_csv('../data/interim/melb_interim.csv')\nhistogramme(df, 'Price', chemin='../reports/figures/hist_price.png')"},
    {"type": "code", "src": "boxplot_par_groupe(df, 'Price', 'Type', chemin='../reports/figures/box_price_type.png')"},
    {"type": "code", "src": "boxplot_par_groupe(df, 'Price', 'Regionname', chemin='../reports/figures/box_price_region.png')"},
    {"type": "code", "src": "nuage_points(df, x='Distance', y='Price', hue='Type', chemin='../reports/figures/scatter_distance_price.png')"},
    {"type": "code", "src": "cols = ['Price','Rooms','Bathroom','Landsize','BuildingArea','Distance','YearBuilt']\nheatmap_correlation(df, colonnes=cols, chemin='../reports/figures/heatmap_correlation.png')"},
])

nb("05_feature_engineering.ipynb", "05 · Feature engineering", [
    {"type": "md", "src": "Création des variables dérivées via `src.features.creation_variables`, puis retrait des "
                           "colonnes à risque de fuite (`src.features.selection`)."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/interim/melb_interim.csv')\nfrom src.features.creation_variables import pipeline_feature_engineering\nfrom src.features.selection import supprimer_colonnes_fuite\ndf_feat = pipeline_feature_engineering(df)\ndf_feat = supprimer_colonnes_fuite(df_feat)\ndf_feat.shape"},
    {"type": "code", "src": "df_feat[['sale_year','sale_month','property_age','room_size_ratio','land_to_building_ratio','distance_bucket']].describe(include='all')"},
    {"type": "md", "src": "**Nouvelles variables** : `sale_year/month/dayofweek/quarter` (saisonnalité de la vente), "
                           "`property_age` (âge du bien), `room_size_ratio`, `land_to_building_ratio`, "
                           "`bathroom_per_room` (efficacité de l'espace), `distance_bucket` (tranches de distance)."},
    {"type": "code", "src": "df_feat.to_csv('../data/interim/melb_features.csv', index=False)"},
])

nb("06_preparation_ml.ipynb", "06 · Préparation pour le Machine Learning", [
    {"type": "md", "src": "Encodage des variables catégorielles, puis split chronologique train/val/test — "
                           "**jamais de split aléatoire sur une série temporelle de ventes**, pour éviter que le "
                           "modèle 'voie' des ventes futures pendant l'entraînement."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/interim/melb_features.csv')\nfrom src.features.encodage import encoder_ordinal\ncols_cat = df.select_dtypes(include=['object','category']).columns.tolist()\ndf_enc, encodeur = encoder_ordinal(df, cols_cat)\ndf_enc.to_csv('../data/processed/melb_clean.csv', index=False)\ndf_enc.shape"},
    {"type": "code", "src": "from src.ml.preparation import split_train_val_test\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df_enc, cible='Price', colonne_date='sale_year')\nprint(len(X_train), len(X_val), len(X_test))"},
])

nb("07_modeles_ml.ipynb", "07 · Entraînement des modèles ML", [
    {"type": "md", "src": "Quatre modèles en cascade de complexité croissante : régression linéaire (baseline), "
                           "arbre de décision, Random Forest, XGBoost. Voir `src.ml.entrainement`."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nfrom src.ml.entrainement import entrainer_tous\nmodeles = entrainer_tous(X_train, y_train)\nlist(modeles.keys())"},
    {"type": "code", "src": "from src.ml.evaluation import comparer_modeles\ncomparer_modeles(modeles, X_val, y_val)"},
])

nb("08_optimisation_ml.ipynb", "08 · Optimisation des hyperparamètres (ML)", [
    {"type": "md", "src": "Recherche aléatoire (RandomizedSearchCV) sur Random Forest et XGBoost, validée par "
                           "K-Fold. Coûteux en temps : ce notebook illustre la démarche sur un `n_iter` réduit — "
                           "la recherche complète (n_iter=20) est lancée par `main.py`."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nfrom src.ml.optimisation import optimiser_modele\nrecherche_xgb = optimiser_modele('xgboost', X_train, y_train, n_iter=8, cv=3)\nrecherche_xgb.best_params_"},
])

nb("09_evaluation_ml.ipynb", "09 · Évaluation des modèles ML", [
    {"type": "md", "src": "Évaluation finale sur le jeu de test (jamais vu pendant l'entraînement ni l'optimisation), "
                           "et analyse de l'importance des variables du meilleur modèle."},
    {"type": "code", "src": SETUP + "\nimport joblib\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nmodele = joblib.load('../models/ml/modele_ml_final.pkl')\nfrom src.ml.evaluation import evaluer_modele\nevaluer_modele(modele, X_test, y_test)"},
    {"type": "code", "src": "from src.ml.evaluation import importance_variables\nimp = importance_variables(modele, X_train.columns.tolist())\nimp"},
    {"type": "code", "src": "from src.visualization.graphiques import courbe_predictions_vs_reel\ncourbe_predictions_vs_reel(y_test.values, modele.predict(X_test), titre='XGBoost - Prédictions vs réel (test)', chemin='../reports/figures/pred_vs_reel_xgboost.png')"},
])

nb("10_preparation_dl.ipynb", "10 · Préparation pour le Deep Learning", [
    {"type": "md", "src": "Les réseaux de neurones sont sensibles à l'échelle des variables : standardisation des "
                           "features ET de la cible (`Price` va de 85k à 9M, un réseau converge mal sur une telle "
                           "amplitude sans normalisation)."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test, standardiser\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nX_train_s, X_val_s, X_test_s, scaler = standardiser(X_train, X_val, X_test)\nfrom src.dl.preparation import standardiser_cible, creer_dataloaders\ny_train_std, y_val_std, y_test_std, params_std = standardiser_cible(y_train, y_val, y_test)\nloader_train, loader_val, loader_test = creer_dataloaders(X_train_s, y_train_std, X_val_s, y_val_std, X_test_s, y_test_std)\nnext(iter(loader_train))[0].shape"},
])

nb("11_modeles_dl.ipynb", "11 · Architecture et entraînement du réseau de neurones", [
    {"type": "md", "src": "MLP (perceptron multi-couches) avec BatchNorm + Dropout, adapté à des données tabulaires "
                           "de taille modeste. Voir `src.dl.reseaux.MLPRegression`."},
    {"type": "code", "src": SETUP + "\nfrom src.dl.reseaux import MLPRegression\nmodele = MLPRegression(n_features=27)\nsum(p.numel() for p in modele.parameters())"},
    {"type": "md", "src": "L'entraînement complet (avec early stopping) est réalisé par `src.dl.entrainement.entrainer_reseau` "
                           "et orchestré dans `main.py` — voir le notebook 13 pour les résultats sur le modèle "
                           "réellement sauvegardé dans `models/dl/`."},
])

nb("12_optimisation_dl.ipynb", "12 · Optimisation des hyperparamètres (DL)", [
    {"type": "md", "src": "Grid search manuelle sur l'architecture (profondeur des couches), le dropout et le "
                           "learning rate — voir `src.dl.optimisation.rechercher_hyperparametres`. Coûteux (chaque "
                           "combinaison ré-entraîne un réseau complet), donc illustré ici sur une grille réduite."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test, standardiser\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nX_train_s, X_val_s, X_test_s, scaler = standardiser(X_train, X_val, X_test)\nfrom src.dl.preparation import standardiser_cible, creer_dataloaders\ny_train_std, y_val_std, y_test_std, params_std = standardiser_cible(y_train, y_val, y_test)\nloader_train, loader_val, loader_test = creer_dataloaders(X_train_s, y_train_std, X_val_s, y_val_std, X_test_s, y_test_std)\nfrom src.dl.optimisation import rechercher_hyperparametres\ngrille_reduite = {'couches_cachees':[(64,32),(128,64,32)], 'taux_dropout':[0.2], 'taux_apprentissage':[1e-3]}\nresultat = rechercher_hyperparametres(X_train_s.shape[1], loader_train, loader_val, grille=grille_reduite, n_epochs=25, patience=6)\nresultat['meilleurs_params']"},
])

nb("13_evaluation_dl.ipynb", "13 · Évaluation du réseau de neurones", [
    {"type": "md", "src": "Évaluation du modèle DL réellement entraîné et sauvegardé par `main.py`, sur le jeu de "
                           "test, avec dé-standardisation des prédictions pour revenir à des dollars réels."},
    {"type": "code", "src": SETUP + "\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test, standardiser\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nX_train_s, X_val_s, X_test_s, scaler = standardiser(X_train, X_val, X_test)\nfrom src.dl.preparation import standardiser_cible, creer_dataloaders\ny_train_std, y_val_std, y_test_std, params_std = standardiser_cible(y_train, y_val, y_test)\n_, _, loader_test = creer_dataloaders(X_train_s, y_train_std, X_val_s, y_val_std, X_test_s, y_test_std)\nfrom src.dl.prediction import charger_reseau\nreseau = charger_reseau('../models/dl/mlp_regression.pt')\nfrom src.dl.evaluation import evaluer_reseau\nevaluer_reseau(reseau, loader_test, params_std)"},
])

nb("14_comparaison_ml_dl.ipynb", "14 · Comparaison ML vs DL et conclusion", [
    {"type": "md", "src": "Synthèse finale : le meilleur modèle ML (XGBoost) est-il plus performant que le réseau de "
                           "neurones sur ce dataset tabulaire de taille modeste (~13k lignes) ?"},
    {"type": "code", "src": SETUP + "\nimport joblib\ndf = pd.read_csv('../data/processed/melb_clean.csv')\nfrom src.ml.preparation import split_train_val_test, standardiser\nX_train, X_val, X_test, y_train, y_val, y_test = split_train_val_test(df, cible='Price', colonne_date='sale_year')\nmodele_ml = joblib.load('../models/ml/modele_ml_final.pkl')\nfrom src.ml.evaluation import evaluer_modele\nmetriques_ml = evaluer_modele(modele_ml, X_test, y_test)\nmetriques_ml"},
    {"type": "code", "src": "X_train_s, X_val_s, X_test_s, scaler = standardiser(X_train, X_val, X_test)\nfrom src.dl.preparation import standardiser_cible, creer_dataloaders\ny_train_std, y_val_std, y_test_std, params_std = standardiser_cible(y_train, y_val, y_test)\n_, _, loader_test = creer_dataloaders(X_train_s, y_train_std, X_val_s, y_val_std, X_test_s, y_test_std)\nfrom src.dl.prediction import charger_reseau\nfrom src.dl.evaluation import evaluer_reseau\nreseau = charger_reseau('../models/dl/mlp_regression.pt')\nmetriques_dl = evaluer_reseau(reseau, loader_test, params_std)\nmetriques_dl"},
    {"type": "code", "src": "comparaison = pd.DataFrame([{'modele':'XGBoost (ML)', **metriques_ml}, {'modele':'MLP (DL)', **metriques_dl}]).set_index('modele')\ncomparaison.to_csv('../reports/tables/comparaison_finale.csv')\ncomparaison"},
    {"type": "md", "src": "**Conclusion** : sur ce dataset de ~13 500 lignes et ~27 features tabulaires, XGBoost surpasse "
                           "le réseau de neurones sur toutes les métriques. C'est un résultat attendu et bien documenté "
                           "dans la littérature (Grinsztajn et al., 2022) : les modèles à base d'arbres restent "
                           "généralement supérieurs au deep learning sur données tabulaires de taille petite/moyenne, "
                           "faute de volume suffisant pour que le réseau apprenne des représentations utiles. Le DL "
                           "reprendrait l'avantage sur un dataset bien plus grand ou avec des données non tabulaires "
                           "(images des biens, texte des annonces...)."},
])

print("Terminé.")
