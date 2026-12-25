# Vérification des nombres du rapport (partie 4A, 25 décembre 2026)

Aucun modèle n'a été relancé et le jeu de test n'a pas été réutilisé. Un script a relu les tableaux et les
phrases de `report/rapport.md` et les a comparés aux fichiers sources.

| Partie du rapport | Fichier source | Valeurs ou lignes comparées | Correspond |
|---|---|---|---|
| 7.2 scores de validation | outputs/results/real/*_{val,test}.json | 24 | OUI |
| 7.2 / 7.5 hasard | outputs/results/real/baselines/chance.json | 4 | OUI |
| 7.2 toujours ACR5 | outputs/results/real/*_{val,test}.json | 2 | OUI |
| 7.2 F1 par classe (val.) | outputs/results/real/*_{val,test}.json | 24 | OUI |
| 7.2 précision / rappel (val.) | outputs/results/real/*_{val,test}.json | 24 | OUI |
| 7.5 validation et test | outputs/results/real/*_{val,test}.json | 24 | OUI |
| 7.5 hasard val. / test | chance.json | 8 | OUI |
| 7.5 toujours ACR5 | outputs/results/real/*_{val,test}.json | 4 | OUI |
| 7.5 F1 par classe | outputs/results/real/*_{val,test}.json | 24 | OUI |
| 7.5 précision / rappel (test) | outputs/results/real/*_{val,test}.json | 12 | OUI |
| 7.3 tableau des courbes | outputs/logs/real/*.log | 30 | OUI |
| 7.3 texte | outputs/logs/real/*.log | 4 | OUI |
| 7.6 types d'erreur | outputs/results/real/*_{val,test}.json (matrices) | 5 | OUI |
| 7.5-7.6 confusions du modèle final | outputs/results/real/*_{val,test}.json (matrices) | 10 | OUI |
| 7.6 par cas | outputs/results/real/*_{val,test}.json (case) ; chance.json | 7 | OUI |
| 7.5-7.7 écarts | outputs/results/real/*_{val,test}.json | 6 | OUI |
| 7.1 / 4.2 effectifs | data/splits.csv, data/selection.csv (privés) | 12 | OUI |
| 7.6 / 7.8 / 4.2 causes possibles | data/selection.csv, data/splits.csv (privés) | 9 | OUI |
| 3.1 / 4.1 images, patientes, revue, sélection | data/raw (noms), data/selection.csv (privés) | 14 | OUI |
| 7.5 accuracy sur l'entraînement | docs/decisions.md (3C) | 1 | OUI |
| 3.2 raccourcis | docs/decisions.md (3A) | 2 | OUI |
| 5-6 hyperparamètres | configs/*.yaml, src/train.py, docs/experiments.csv | 5 | OUI |

Autres nombres, vérifiés séparément :

| Partie du rapport | Source | Correspond |
|---|---|---|
| 2 : résultats de [1], [2], [3] | Textes intégraux de PubMed Central, principaux nombres recherchés un par un | OUI, après 2 corrections : [1] dit que la BI-RADS **n'est pas** ordinale ; AUC de [3] : 0,5 à 1,0 |
| 2.3 : résultats de [4] | Résumé PubMed (PMID 42804814), seul texte lu | OUI |
| 3.1 / 3.2 : tailles, médianes, images par cas, doublons, côté et texte | Recalcul avec `src/eda.py` sur les 12494 images | OUI |
| 3.2 : côté du thorax en validation (ACR4 84, ACR5 146) | Recalcul avec `src/data.py` | CORRIGÉ : à droite, pas à gauche |
| 3.2 : 76 désaccords thorax / texte (21, 54, 1), 99,4 %, 75 en W0 ou W1 ; entrées de la forêt ; hasard 0,246 | Recalcul sur les 12494 images, sans réentraîner la forêt | OUI |
| 3.3 : images qui atteignent 255 | Recalcul sur les 12494 images | CORRIGÉ : 60 %, pas 55 % |
| 3.3 : rapport W1-W7 / W0 et corrélation | Recalcul sur 300 coupes tirées au hasard | CORRIGÉ : 1,15 à 1,20 et 0,95 |
| 3.1 : images quasi identiques (corrélation >= 0,99) | `docs/decisions.md`, non recalculé | OUI |
| 3.2 : macro-F1 des raccourcis (0,371 / 0,240 et 0,278 / 0,273) | `docs/decisions.md`, non recalculé (pas de nouvel entraînement) | OUI |
| 4.2 : graines de `StratifiedGroupKFold` ; 4.3 : seuils du masque ; 10.1 : 1,5 % cachés | `docs/decisions.md`, `src/data.py`, non recalculés | OUI |
| 7.5 : accuracy de 0,707 sur l'entraînement ; 20 images apprises | `docs/decisions.md`, non recalculé | OUI |
| 8 : description Grad-CAM (19 images) | Description de l'étudiant, enregistrée en 3C | OUI |
