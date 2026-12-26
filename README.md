# Classification ACR d'images IRM mammaires (ACR2 / ACR3 / ACR4 / ACR5)

Projet semestriel 4, sujet 1, Polytechnique Sousse (Dr.Ing Rihab Laajili).

> **Prototype académique. Non destiné au diagnostic médical.**
> Le modèle final ne généralise pas à de nouvelles patientes (voir [Résultats](#résultats)).

**But :** classer une image IRM du sein dans une des quatre catégories ACR, avec un pipeline complet :
- exploration des données et sélection des coupes qui montrent une lésion ;
- séparation des données par patiente ;
- trois approches : CNN entraîné à partir de zéro, ResNet18 gelé, fine-tuning ;
- évaluation (macro-F1) et suivi des expériences ;
- explicabilité avec Grad-CAM ;
- application Streamlit.

Le rapport est dans [`report/rapport.md`](report/rapport.md), sans les images IRM.

## Confidentialité

- Le dépôt GitHub est public. Il ne contient ni les images IRM ni le jeu de données, qui sont confidentiels.
- Les images IRM ne sont **pas** dans ce dépôt et ne doivent jamais y être ajoutées.
- Git ignore `data/`, `models/`, `outputs/private/`, `report/private/` et `submission/`.
- Les figures qui contiennent des IRM sont seulement dans le rapport Word remis sur Google Classroom.
- Les fichiers CSV avec les numéros de patientes sont remis de la même façon, jamais sur GitHub.
- L'application garde l'image en mémoire et ne l'enregistre pas.

## Installation

Testé avec Windows 11 et **Python 3.13**. Toutes les commandes se lancent dans PowerShell, depuis le
dossier du projet.

**1. Récupérer le code** (inutile si vous avez le zip de Google Classroom : décompressez-le) :

```powershell
git clone https://github.com/SalahEddineGhezaiel/classification_IRM.git
cd classification_IRM
```

**2. Créer l'environnement :**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Si PowerShell refuse d'activer l'environnement, lancez d'abord
`Set-ExecutionPolicy -Scope Process RemoteSigned`, puis recommencez.

**3. Installer les bibliothèques, au choix :**

Avec un GPU NVIDIA (CUDA 12.6, plusieurs Go à télécharger) :

```powershell
pip install -r requirements.txt
```

Sans GPU NVIDIA (mêmes versions, téléchargement plus petit) :

```powershell
(Get-Content requirements.txt) -replace 'cu126', 'cpu' | Set-Content requirements-cpu.txt
pip install -r requirements-cpu.txt
```

Le CPU suffit pour les tests, la prédiction, Grad-CAM et l'application. Seul l'entraînement est
beaucoup plus lent.

**4. Placer le modèle et les données.** Ces fichiers ne sont pas sur GitHub :

| Fichier | Où le placer | D'où il vient | Utile pour |
|---|---|---|---|
| `e2_resnet18_frozen.pt` | `models/real/` | zip de Google Classroom | l'application |
| `selection.csv`, `patient_split.csv`, `splits.csv` | `data/` | zip de Google Classroom | refaire les expériences |
| dossiers `ACR2/`, `ACR3/`, `ACR4/`, `ACR5/` | `data/raw/` | fournis par l'enseignante | refaire les expériences |

Dans le zip, le modèle et les CSV sont déjà à leur place.

**5. Vérifier l'installation :**

```powershell
python -m pytest
```

Les tests créent eux-mêmes des images synthétiques dans `data/fake/`. Sans le modèle final, 2 tests
sont ignorés (`skipped`) : c'est normal.

## Lancer l'application

```powershell
python -m streamlit run app.py
```

La page s'ouvre sur http://localhost:8501. Si Streamlit demande un e-mail au premier lancement,
appuyez sur Entrée. Pour arrêter : `Ctrl+C`.

L'application affiche l'image, la classe prédite, les 4 scores et la carte Grad-CAM. Elle attend une
image après injection (`W1` à `W7`), avec un seul sein. Sans IRM, on peut l'essayer avec une image
synthétique de `data/fake/`, créée par les tests.

Pour prédire une image sans l'application :

```powershell
python -m src.predict chemin/vers/image.jpg
```

## Commandes de chaque étape

`--data fake` utilise les images synthétiques (pour tester le code), `--data real` les vraies images.
Les résultats sur images synthétiques n'ont aucune valeur et ne sont jamais rapportés.

| Étape | Commande |
|---|---|
| Créer les images synthétiques | `python -m src.make_fake_data` |
| Vérifier le format des données | `python -m src.check_format --data real` |
| Exploration | `python -m src.eda --data real` |
| Score de rehaussement des coupes | `python -m src.select_slices --data real` |
| Revue manuelle des coupes (touches L / N / U / B) | `python -m src.review --data real` |
| Séparation par patiente | `python -m src.split --data real` |
| Entraînement d'une expérience | `python -m src.train --data real --config configs/e2_resnet18_frozen.yaml` |
| Évaluation sur la validation | `python -m src.evaluate --data real --names e2_resnet18_frozen` |
| Tableau comparatif | `python -m src.evaluate --data real --compare` |
| Références du hasard | `python -m src.evaluate --data real --baselines` |
| Grad-CAM sur la validation | `python -m src.gradcam --data real --name e2_resnet18_frozen` |
| Rapport Word (Word et figures privées nécessaires) | `python -m src.build_report --author "Prénom Nom"` |
| Zip à remettre | `python -m src.make_submission` |

À savoir avant de relancer une étape sur les vraies données :
- **Entraînement :** il remplace le modèle du même nom dans `models/real/`, ses courbes et son journal.
- **Revue des coupes :** elle est terminée et ne doit plus changer, car les résultats en dépendent.
- **Séparation :** elle est figée dans `data/patient_split.csv`. La commande la recopie, sans nouveau tirage.

> **Ensemble de test : `--final` a été utilisé une seule fois**, le 25 décembre 2026, après le choix du
> modèle. Il ne doit **pas** être relancé pour choisir ou régler un modèle : le test ne serait plus
> indépendant. Le script refuse d'ailleurs de recalculer un résultat de test réel déjà enregistré.

## Résultats

Résultats réels, mesurés sur les coupes sélectionnées. Le modèle final a été choisi avec le **macro-F1 de
validation**, avant d'utiliser le test.

**Validation** (433 images, 7 patientes) :

| Expérience | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 par cas |
|---|---|---|---|---|
| `e1_cnn_scratch` (approche 1) | 0,439 | 0,273 | 0,335 | 0,208 |
| **`e2_resnet18_frozen` (approche 2, modèle final)** | 0,349 | **0,349** | 0,327 | 0,454 |
| `e2_all_images` (e2 entraîné sur toutes les coupes) | 0,303 | 0,285 | 0,270 | 0,368 |
| `e3a_finetune` (approche 3) | 0,268 | 0,243 | 0,274 | 0,125 |
| `e3b_weighted` (approche 3) | 0,219 | 0,216 | 0,214 | 0,181 |
| `e3c_augment` (approche 3) | 0,289 | 0,264 | 0,267 | 0,359 |
| *Hasard* | 0,250 | 0,246 | 0,253 | 0,229 |
| *Toujours ACR5* | 0,337 | 0,126 | - | - |

**Test** (497 images, 7 autres patientes, utilisé une seule fois) :

| Expérience | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 par cas |
|---|---|---|---|---|
| `e1_cnn_scratch` | 0,147 | 0,131 | 0,096 | 0,183 |
| **`e2_resnet18_frozen` (modèle final)** | 0,159 | **0,099** | 0,094 | 0,115 |
| `e3c_augment` | 0,135 | 0,135 | 0,113 | 0,222 |
| *Hasard* | 0,250 | 0,237 | 0,263 | 0,229 |
| *Toujours ACR5* | 0,197 | 0,082 | - | - |

- Un *cas* est une classe et une patiente : on fait la moyenne des scores de ses images.
- **Le modèle final ne généralise pas** : sur de nouvelles patientes, son score est sous le hasard.
- Il n'y a que 36 patientes au total, donc les scores varient beaucoup d'une patiente à l'autre.
- L'analyse complète est dans les sections 7 et 8 du [rapport](report/rapport.md).

## Suivi des expériences

- [`docs/experiments.csv`](docs/experiments.csv) : les 6 exécutions réelles, avec l'architecture, les
  hyperparamètres, le prétraitement, les métriques et une observation écrite.
- `outputs/results/real/`, `outputs/logs/real/` et `outputs/figures/real/` : métriques, journaux par
  époque, courbes et matrices de confusion.
- [`docs/decisions.md`](docs/decisions.md) : les choix méthodologiques et leurs raisons.
- [`docs/code_guide.md`](docs/code_guide.md) : explication simple du code, fichier par fichier (en anglais).

Chaque nouvel entraînement est aussi enregistré dans MLflow, dans la base locale `mlflow.db`. Cette base
n'est pas fournie. Pour consulter vos propres exécutions :

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`python -m src.evaluate --data real --export` remplace `docs/experiments.csv` par le contenu de la base
locale. Ne le lancez pas sans la base d'origine.

## Structure du projet

| Chemin | Contenu |
|---|---|
| `src/data.py` | Lecture des images, identifiant patiente, prétraitement, augmentation, Dataset |
| `src/check_format.py` | Vérification du format des données réelles (affiche uniquement des nombres) |
| `src/make_fake_data.py` | Images synthétiques au même format, pour tester le code |
| `src/eda.py` | Statistiques et figures d'exploration |
| `src/select_slices.py`, `src/review.py` | Score de rehaussement et revue manuelle des coupes |
| `src/split.py` | Séparation par patiente, 60/20/20 |
| `src/models.py` | `SmallCNN` et ResNet18 |
| `src/train.py` | Entraînement, arrêt anticipé, MLflow |
| `src/evaluate.py` | Métriques, matrice de confusion, résultat par cas, tableau comparatif |
| `src/gradcam.py` | Grad-CAM écrit à la main |
| `src/predict.py`, `app.py` | Prédiction d'une image et application Streamlit |
| `src/build_report.py`, `src/make_submission.py` | Rapport Word et zip à remettre |
| `configs/` | Un fichier YAML par expérience |
| `tests/` | Tests `pytest`, sur images synthétiques |
| `docs/` | Cahier des charges, décisions, expériences, vérification des nombres du rapport |
| `outputs/` | Résultats et graphiques sans image IRM |
| `report/rapport.md` | Rapport, sans les images IRM |

Le modèle utilisé par l'application est défini par `FINAL_MODEL` dans `src/predict.py`. Le fichier `.pt`
contient les poids, la configuration, l'ordre des classes et les paramètres de prétraitement.

## Reproductibilité

- La graine 42 est fixée pour Python, NumPy et PyTorch, avec des algorithmes déterministes si possible.
- Les versions exactes sont dans `requirements.txt`.
- La séparation des patientes est figée dans `data/patient_split.csv`.
- Un autre matériel (CPU ou autre GPU) peut donner des scores d'entraînement un peu différents.

## Licences et sources

- PyTorch et torchvision (BSD-3-Clause), avec les poids ResNet18 ImageNet de torchvision ;
- scikit-learn, NumPy, pandas, SciPy (BSD-3-Clause) ;
- Matplotlib (type PSF), Pillow (MIT-CMU) ;
- MLflow et Streamlit (Apache 2.0) ;
- PyYAML, pytest et python-docx (MIT).

Les données médicales appartiennent à leurs auteurs. Elles sont utilisées uniquement dans le cadre
pédagogique du projet.
