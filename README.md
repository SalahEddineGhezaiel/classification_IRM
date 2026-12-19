# Classification ACR d'images IRM mammaires (ACR2 / ACR3 / ACR4 / ACR5)

Projet semestriel 4, sujet 1, Polytechnique Sousse (Dr.Ing Rihab Laajili).

> **Prototype académique. Non destiné au diagnostic médical.**

Ce projet est un pipeline complet de deep learning :
- exploration des données et sélection des coupes contenant une lésion ;
- séparation des données par patiente ;
- trois approches : CNN à partir de zéro, ResNet18 gelé, fine-tuning ;
- évaluation (macro-F1) et suivi des expériences avec MLflow ;
- explicabilité avec Grad-CAM ;
- une application Streamlit.

Le rapport (en français) se trouve dans [`report/rapport.md`](report/rapport.md).

## Données (confidentielles)

Les images ne sont **pas** dans ce dépôt et ne doivent jamais y être ajoutées : `data/` est
ignoré par git. Pour reproduire les résultats, placez les dossiers fournis par l'enseignante dans
`data/raw/` :

```
data/raw/ACR2/  data/raw/ACR3/  data/raw/ACR4/  data/raw/ACR5/
```

Ajoutez aussi `data/selection.csv`, `data/patient_split.csv` et `data/splits.csv`. Ces fichiers
sont fournis avec le rendu sur Google Classroom, pas sur GitHub.

Toutes les commandes acceptent `--data fake` (images synthétiques, pour tester le code) ou
`--data real`. Les résultats obtenus sur les images synthétiques n'ont aucune valeur et ne sont
jamais rapportés.

## Installation

Python 3, sous Windows, avec un GPU NVIDIA (CUDA 12.6). Le CPU fonctionne aussi, mais plus
lentement.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

## Exécution

```powershell
# 0. Tester le code sur des images synthétiques
python -m src.make_fake_data
python -m pytest

# 1. Exploration et sélection des coupes avec lésion
python -m src.eda --data real
python -m src.select_slices --data real
python -m src.review --data real          # fenêtre locale, touches L / N / U / B

# 2. Séparation par patiente (déjà figée dans data/patient_split.csv)
python -m src.split --data real

# 3. Entraînement (une configuration YAML par expérience)
python -m src.train --data real --config configs/e1_cnn_scratch.yaml

# 4. Évaluation : validation par défaut, test une seule fois avec --final
python -m src.evaluate --data real --names e1_cnn_scratch e2_resnet18_frozen
python -m src.evaluate --data real --compare
python -m src.evaluate --data real --export      # MLflow -> docs/experiments.csv

# 5. Grad-CAM (figure enregistrée dans outputs/private/, non publiée)
python -m src.gradcam --data real --name e2_resnet18_frozen

# 6. Application
streamlit run app.py
```

Pour consulter les expériences : `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Le modèle utilisé par l'application est défini par `FINAL_MODEL` dans `src/predict.py`. Le
checkpoint contient la configuration, l'ordre des classes et les paramètres de prétraitement.

## Structure

| Chemin | Contenu |
|---|---|
| `src/data.py` | Lecture des images, identifiant patiente, prétraitement, augmentation, Dataset |
| `src/check_format.py` | Vérification du format des données réelles (affiche uniquement des nombres) |
| `src/make_fake_data.py` | Images synthétiques au même format, pour tester le code |
| `src/eda.py` | Statistiques et figures d'exploration |
| `src/select_slices.py`, `src/review.py` | Score de rehaussement et revue manuelle des coupes |
| `src/split.py` | Séparation par patiente, 60/20/20 |
| `src/models.py` | `SmallCNN`, ResNet18 |
| `src/train.py` | Entraînement, arrêt anticipé, MLflow |
| `src/evaluate.py` | Métriques, matrice de confusion, résultat par cas, tableau comparatif |
| `src/gradcam.py` | Grad-CAM écrit à la main |
| `src/predict.py`, `app.py` | Prédiction d'une image et application Streamlit |
| `configs/` | Un fichier YAML par expérience |
| `tests/` | Tests `pytest` (sur données synthétiques) |
| `docs/decisions.md` | Choix méthodologiques et leurs raisons |
| `docs/experiments.csv` | Export des exécutions MLflow réelles |

## Résultats

[À COMPLÉTER après la session 3 : tableau validation / test des expériences réelles et modèle
final retenu.]

## Reproductibilité

- La graine 42 est fixée pour Python, NumPy et PyTorch, avec des algorithmes déterministes.
- Les versions exactes sont dans `requirements.txt`.
- La séparation des données est figée dans `data/patient_split.csv`.

## Licences et sources

Ce projet utilise :
- PyTorch et torchvision (BSD-3-Clause), avec les poids ResNet18 ImageNet de torchvision ;
- scikit-learn, NumPy, pandas, SciPy (BSD-3-Clause) ;
- Matplotlib, Pillow ;
- MLflow et Streamlit (Apache 2.0).

Les données médicales appartiennent à leurs auteurs. Elles sont utilisées uniquement dans le
cadre pédagogique du projet.
