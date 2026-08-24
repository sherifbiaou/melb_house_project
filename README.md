# 🏠 Prévision des prix immobiliers — Melbourne Housing Market

Projet data science complet (EDA → Feature Engineering → Machine Learning → Deep Learning → déploiement) sur le dataset **Melbourne Housing Market** (13 580 transactions immobilières, 2016-2018).

Objectif : prédire le prix de vente (`Price`) d'un bien à partir de ses caractéristiques structurelles (pièces, surface, type), de sa localisation (quartier, distance au centre, région) et de facteurs temporels (date de vente).

## Résultats

| Modèle | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| **XGBoost (ML, retenu)** | 163 965 $ | 309 077 $ | 15.0 % | **0.753** |
| Random Forest | — | — | — | 0.78 (validation) |
| MLP / réseau de neurones (DL) | 190 878 $ | 342 971 $ | 17.7 % | 0.696 |
| Régression linéaire (baseline) | 289 999 $ | 414 396 $ | 34.2 % | 0.507 |

**XGBoost surpasse le réseau de neurones sur ce dataset** — résultat attendu : sur des données tabulaires de taille modeste (~13k lignes), les modèles à base d'arbres restent généralement plus performants que le deep learning, qui a besoin de bien plus de données pour apprendre des représentations utiles (voir Grinsztajn et al., 2022). Détail complet dans `notebooks/14_comparaison_ml_dl.ipynb`.

Les variables les plus importantes pour XGBoost : `Rooms`, `BuildingArea`, `Distance`, `Suburb`, `Regionname` (voir `notebooks/09_evaluation_ml.ipynb`).

## Démarche

Le projet suit un pipeline structuré en 5 phases, documenté dans 14 notebooks numérotés et implémenté dans des modules `src/` réutilisables et testés :

1. **Compréhension & nettoyage** (`01`, `02`) — dictionnaire des variables, détection et correction des valeurs impossibles (années de construction aberrantes, surfaces à 0), imputation par groupe (quartier/type de bien).
2. **EDA & visualisation** (`03`, `04`) — distribution de la cible, effet du type de bien et de la région (test ANOVA), corrélations.
3. **Feature engineering** (`05`, `06`) — variables temporelles (année/mois/jour de vente), âge du bien, ratios structurels (surface/pièce, terrain/bâti), encodage ordinal des catégorielles.
4. **Machine Learning** (`07`-`09`) — 4 modèles en cascade de complexité (régression linéaire → arbre → Random Forest → XGBoost), optimisation par recherche aléatoire + validation croisée, évaluation finale sur test.
5. **Deep Learning** (`10`-`13`) — MLP (PyTorch) avec BatchNorm/Dropout, standardisation features + cible, early stopping.
6. **Comparaison finale** (`14`) — ML vs DL, conclusion.

### Point méthodologique clé

**Split chronologique, jamais aléatoire.** Les données sont des ventes datées sur 2016-2018 : un split aléatoire laisserait le modèle s'entraîner sur des ventes futures pour prédire des ventes passées (fuite d'information). Le split respecte l'ordre chronologique (`sale_year`) : train = ventes les plus anciennes, test = ventes les plus récentes.

## Structure du projet

```
melbourne_housing_project/
├── data/{raw,interim,processed}/     # données brutes, intermédiaires, prêtes pour la modélisation
├── notebooks/                        # 14 notebooks numérotés, exécutés (voir Démarche)
├── src/                              # code réutilisable et testé (data, features, analysis,
│                                      # visualization, ml, dl, utils)
├── models/{ml,dl}/                   # modèles entraînés sérialisés (.pkl, .pt)
├── preprocessing/                    # encoder.pkl, scaler.pkl
├── reports/{figures,tables}/         # graphiques et tableaux exportés
├── tests/                            # tests unitaires (pytest) sur data/features/ml/dl
├── app/                              # application Streamlit de démonstration
├── configs/config.yaml               # configuration centralisée du pipeline
└── main.py                           # exécute le pipeline complet de bout en bout
```

## Installation

```bash
git clone <url-du-repo>
cd melbourne_housing_project
python -m venv venv && source venv/bin/activate  # ou venv\Scripts\activate sous Windows
pip install -r requirements.txt
```

## Utilisation

**Exécuter le pipeline complet** (nettoyage → features → entraînement ML+DL → sauvegarde des modèles) :

```bash
python main.py
```

**Lancer l'application de démonstration** :

```bash
streamlit run app/app.py
```

**Explorer l'analyse pas à pas** : ouvrir les notebooks dans l'ordre (`01` à `14`) avec Jupyter ou VS Code.

**Lancer les tests** :

```bash
pytest tests/ -v
```

## Stack technique

Python · pandas · scikit-learn · XGBoost · PyTorch · matplotlib/seaborn · Streamlit · pytest

## Limites connues et pistes d'amélioration

- L'imputation de `BuildingArea` (47 % manquant à l'origine) et `YearBuilt` (40 %) par médiane de groupe est une approximation ; un modèle d'imputation dédié (KNNImputer, IterativeImputer) affinerait probablement les résultats.
- Le MLP n'a pas été poussé en profondeur d'architecture (grille d'optimisation volontairement restreinte pour un temps de calcul raisonnable) — un tuning plus large ou l'ajout d'embeddings pour `Suburb` (haute cardinalité) pourrait réduire l'écart avec XGBoost.
- L'application Streamlit complète les champs non saisis (quartier précis, méthode de vente...) par la médiane du jeu d'entraînement : les estimations sont indicatives, pas une expertise immobilière.

## Auteur

Sherif — [Ecostatech](https://youtube.com/@ecostatech.2.0)
