# Problématique

# Jeu de données

Le projet utilise les deux fichiers `kidney_disease_train.csv` et `kidney_disease_test.csv` du jeu Chronic Kidney Disease publié par `colearninglounge` sur [Kaggle](https://www.kaggle.com/datasets/colearninglounge/chronic-kidney-disease/data) (source d’origine UCI, licence CC BY 4.0). Les deux fichiers téléchargés restent dans `data/` et ne doivent pas être commités. Le fichier train contient la cible `classification`; le fichier test contient les variables patient sans cible et sert à l'inférence, pas à l'évaluation supervisée. Pour mesurer les performances, réserver un découpage stratifié du train et ne pas ajuster le prétraitement sur les données d'évaluation.

Le nettoyage est disponible dans `src/cleaning/ckd.py` :

```python
import pandas as pd

from src.cleaning.ckd import apply_ckd_plausibility, normalize_ckd_values

train_raw = pd.read_csv("data/kidney_disease_train.csv")
test_raw = pd.read_csv("data/kidney_disease_test.csv")
train_normalized, train_parse_counts = normalize_ckd_values(train_raw)
train_cleaned, train_plausibility_counts = apply_ckd_plausibility(train_normalized)
test_normalized, test_parse_counts = normalize_ckd_values(test_raw)
test_cleaned, test_plausibility_counts = apply_ckd_plausibility(test_normalized)
```

La normalisation retire les espaces/tabulations, harmonise la casse, traite les marqueurs de données manquantes et convertit les 11 mesures numériques. `sg`, `al` et `su` restent des catégories, conformément au dictionnaire UCI. `parse_counts` compte les valeurs numériques non interprétables. `plausibility_counts` compte par colonne les valeurs impossibles remplacées par `NaN`. Les catégories admises sont `sg` = 1,005/1,010/1,015/1,020/1,025 et `al`/`su` = entiers de 0 à 5. Les bornes numériques sont larges : âge de 0 à 120 ans, mesures biologiques strictement positives. La documentation UCI décrit `bp` comme une pression artérielle en mmHg sans préciser systolique ou diastolique ; la plage retenue (30 à 250 mmHg) est volontairement large et n'applique pas la borne systolique de 70 mmHg proposée en exemple dans le sujet. Le jeu ne contenant pas de colonne IMC, aucune règle BMI n’est appliquée.

# Rôles

| Rôle | Membre A « Données et imputation » | Membre B « Diagnostic et restitution » |
| --- | --- | --- |
| Données | Exploration, cartographie des manquants, nettoyage | Règles de plausibilité médicale, encodage |
| Manquants | Analyse du mécanisme, protocole d'injection | Colonnes indicatrices, cas du nouveau patient incomplet |
| Méthodes | Toutes les imputations, RMSE | Modèles de diagnostic, fusion de modalités |
| Évaluation | Stabilité sur répétitions | AUC, calibration, SHAP, test inter-hôpitaux |
| Restitution | Note RGPD et rapport sur les limites | Tableau de bord |
| En commun | Expérience centrale, interprétation, rapport, présentation | Expérience centrale, interprétation, rapport, présentation |



# Utilisation

## installation

```bash
python -m pip install -r requirements.txt
```

## téléchargement des données

```bash
python scripts/download.py
```

Le script crée `data/` si nécessaire et y télécharge les fichiers train et test depuis Kaggle. Les deux fichiers sont vérifiés avant de remplacer les copies locales.

## commandes pour reproduire chaque tableau