# Classification automatique des images IRM mammaires (ACR2 à ACR5) par Deep Learning

> Prototype académique. Non destiné au diagnostic médical.
> Les figures contenant des images IRM ne sont pas sur GitHub (données confidentielles) :
> elles se trouvent uniquement dans la version Word/PDF remise sur Google Classroom.

## 1. Introduction et problématique

L'IRM mammaire avec injection de produit de contraste (IRM dynamique) sert à analyser les
tissus du sein et à repérer les anomalies. Le radiologue classe ensuite chaque sein dans une
catégorie ACR (BI-RADS) selon le niveau de suspicion :
- ACR2 : bénin ;
- ACR3 : probablement bénin ;
- ACR4 : suspect ;
- ACR5 : très évocateur de malignité.

**Objectif.** Construire un pipeline complet qui classe des images IRM mammaires dans ces quatre
catégories : exploration et préparation des données, trois approches de deep learning, évaluation
comparative, explicabilité, puis une application interactive.

**Difficultés principales :**
- Peu de patientes : 36 au total.
- Beaucoup d'images très semblables pour une même patiente.
- Des classes déséquilibrées.
- Une lésion visible seulement sur une partie des coupes.
- Une tâche multiclasse ordonnée, plus difficile que la classification bénin / malin étudiée dans
  la plupart des travaux (section 2).

## 2. État de l'art et synthèse bibliographique

Les quatre références indicatives du cahier des charges ont été étudiées :
- [1], [2] et [3] ont été lues en texte intégral sur PubMed Central (19 décembre 2026). Pour
  [3], le texte a été lu en entier, mais la fin de la liste de références n'a pas pu être
  récupérée ;
- pour [4], **seul le résumé PubMed a été lu**. Les informations absentes du résumé sont
  indiquées comme non précisées.

### 2.1 Classification binaire bénin / malin

**[1] Whitney et al., 2019 (Proceedings of the IEEE).** Comparaison de trois façons de classer
une lésion mammaire en IRM dynamique (DCE, 3 T) comme bénigne ou maligne :
- des caractéristiques radiomiques calculées à la main (38 caractéristiques 3D : taille, forme,
  marges, texture, cinétique), classées par SVM ;
- des caractéristiques extraites d'un VGG19 pré-entraîné sur ImageNet (sorties des cinq couches
  de max-pooling), classées par SVM ;
- un VGG19 fine-tuné (premières couches gelées, nouvelle tête à 2 classes) ;
- et des fusions de ces classifieurs (moyenne de leurs sorties).

Point intéressant pour notre projet : les phases **avant injection, première et deuxième phase
après injection** sont placées dans les 3 canaux RGB de l'image d'entrée. Le réseau voit donc
directement la prise de contraste.

Données : 1494 lésions malignes et 496 bénignes, examens de 2015 à 2017. L'évaluation est
**temporelle** : entraînement sur 2015-2016, test indépendant sur 2017 (une lésion par patiente).

Résultats (AUC sur le test) : radiomique 0,89 ; extraction VGG19 0,85 ; VGG19 fine-tuné 0,89 ;
meilleure fusion 0,91. Les auteurs indiquent que certains gains de la fusion ne sont pas
statistiquement significatifs.

Limites :
- La séparation des patientes entre entraînement et validation n'est pas décrite.
- Une lésion doit d'abord être localisée par un radiologue.
- La tâche est binaire et la BI-RADS des radiologues n'est donnée qu'à titre de comparaison.

**[2] Bakay, 2026 (BMC Medical Informatics and Decision Making).** Classification binaire
bénin / malin de coupes IRM.

Architecture hybride : la même image passe dans un VGG16 et un MobileNetV2 pré-entraînés. Leurs
caractéristiques (après global average pooling) sont concaténées, puis classées par des couches
denses.

Entraînement en deux étapes :
1. backbone gelé, Adam, taux d'apprentissage 1e-3 ;
2. dégel des 20 dernières couches, taux d'apprentissage 1e-5.

Le reste de la méthode est proche du nôtre : images 224 x 224, flips et rotations,
early stopping.

Données : 88 patientes et 8904 coupes (5300 pour l'entraînement, 3604 pour le test). Le résumé de
l'article annonce « environ 25 000 » images, ce qui ne correspond pas à la section Méthodes. Le
découpage est décrit comme fait par patiente, avec en plus une validation croisée à 5 plis.

Résultats :
- Sur le test, le modèle hybride obtient une accuracy de 97,8 % et une AUC de 0,998.
- VGG16 seul obtient 97,7 % et une AUC de 0,998.
- Les tests de DeLong et de McNemar de l'article ne montrent **pas de différence significative**
  entre le modèle hybride et VGG16 seul.

Notre lecture critique :
- Avec seulement 88 patientes et des scores proches de 100 %, il faudrait connaître le nombre de
  patientes par ensemble, ce qui n'est pas donné.
- La conclusion présente le gain du modèle hybride comme important, alors que les tests
  statistiques de l'article ne le confirment pas.
- Le modèle n'est pas testé sur des données externes.

Limites reconnues par l'auteur : données d'un seul centre sans validation externe (la validation
croisée ne compense qu'en partie), étiquettes tirées des comptes rendus d'anatomopathologie par
mots-clés, sans étude d'accord entre lecteurs, et peu d'architectures testées. Les données
viennent d'une base publique (TCIA, BREAST-DIAGNOSIS).

### 2.2 Revue de la littérature

**[3] Adam et al., 2023 (Breast Cancer Research).** Revue systématique (méthode PRISMA) de
18 études de deep learning en IRM mammaire. Le résumé donne une recherche de 2015 à 2022 et la
section Méthodes de 2017 à 2022.

Tâches : surtout la classification bénin / malin et la détection sur IRM dynamique. La revue ne
mentionne aucune étude de classification BI-RADS ou multiclasse.

Architectures :
- des CNN dans toutes les études (AlexNet, ResNet18/50, DenseNet 3D, InceptionResNetV2,
  RetinaNet, Mask R-CNN) ;
- le transfer learning aide : un AlexNet pré-entraîné atteint une AUC de 0,76, contre 0,68
  entraîné à partir de zéro (Marrone et al.).

Données : presque toujours **privées, mono-centriques et rétrospectives** (une seule étude
prospective), de 42 à 690 patientes selon les études, ce que les auteurs jugent petit pour du
deep learning. Seule la base ISPY-1 est publique. 5 études sur 18 utilisent l'IRM
multiparamétrique et 4 sur 18 montrent des cartes de chaleur. La plupart utilisent une
validation croisée à 5 ou 10 plis.

Résultats : selon les auteurs, l'AUC varie de 0,5 à 1,0, la plupart des études se situant entre
0,8 et 0,9. Certaines études annoncent une accuracy de 0,96 à 0,98.

Limites et défis cités :
- petite taille des jeux de données et coût de l'annotation ;
- risque de sur-apprentissage, notamment quand certaines classes sont rares ;
- manque de diversité des données, donc des modèles biaisés ou qui se généralisent mal à de
  nouvelles patientes ;
- modèles peu interprétables (« boîtes noires ») ;
- questions éthiques (sécurité, responsabilité, confidentialité, équité) ;
- besoins de mémoire des modèles 3D.

Une étude montre aussi la sensibilité à la quantité de données : l'AUC passe de 0,88 à 0,83
quand on n'utilise que la moitié des données d'entraînement (Truhn et al.).

### 2.3 Prédiction BI-RADS évaluée en bénin / malin

**[4] Brader et al., 2026 (European Journal of Radiology).** *Seul le résumé a été lu.*

Objectif : prédire automatiquement la catégorie BI-RADS à partir d'une IRM mammaire, puis vérifier
le modèle sur des données indépendantes.

Architecture : non précisée dans le résumé.

Données :
- Entraînement : 12 421 examens d'IRM dynamique avec injection, issus de 3 établissements, de 2012
  à 2024, sur des machines de 1,5 T et 3 T (étude rétrospective).
- Étiquettes : catégories BI-RADS données par les radiologues.
- Test externe : 158 examens d'un autre centre, avec d'autres machines et d'autres protocoles
  (21 malins, 137 bénins).

Point important : le modèle **apprend à partir des catégories BI-RADS**, mais les résultats du
résumé sont **mesurés en bénin / malin**. Le résumé ne donne aucun résultat par catégorie BI-RADS.
Ce n'est donc pas une évaluation multiclasse.

Résultats sur le test externe :
- AUC du modèle 0,767 (IC 95 % : 0,693 à 0,830), contre 0,913 pour les radiologues
  (IC 95 % : 0,857 à 0,952). L'écart de 0,146 est significatif (test de DeLong, P = 0,0001).
- Avec un seuil BI-RADS supérieur à 3, le modèle classe 54,7 % des examens bénins comme à faible
  risque, avec une valeur prédictive négative de 97,4 %.

Selon les auteurs, le modèle sépare moins bien les cas que les radiologues, mais garde une bonne
sensibilité à ce seuil. Une étude prospective reste nécessaire avant tout usage clinique.

**Lien avec notre projet :** même avec plus de 12 000 examens d'entraînement, les performances
restent limitées sur les patientes d'un autre centre (AUC 0,767, contre 0,913 pour les
radiologues). Nous n'avons que 36 patientes, toutes
issues de la même base : nos résultats devront être interprétés avec beaucoup de prudence, et ils
ne disent rien de la performance sur d'autres machines ou d'autres protocoles.

### 2.4 Bilan : aucune évaluation par catégorie ACR

Notre tâche (4 catégories ACR2 à ACR5) est **multiclasse et ordonnée**. **Aucun des quatre
articles étudiés ne donne de résultats par catégorie ACR / BI-RADS :**
- [1] et [2] classent les lésions en bénin / malin. [1] cite la BI-RADS des radiologues
  uniquement comme référence (AUC 0,92) et précise qu'elle est ordinale, donc pas directement
  comparable.
- [3] ne mentionne aucune étude BI-RADS.
- [4] apprend à partir des catégories BI-RADS, mais n'évalue qu'en bénin / malin dans son résumé.

C'est ce qui fait **l'intérêt** de notre projet : il mesure directement la séparation des quatre
catégories. C'est aussi ce qui fait sa **difficulté** :
- les catégories voisines (ACR3 / ACR4) sont proches, même pour un radiologue ;
- une erreur d'une catégorie ne compte pas autant qu'une erreur grave (ACR5 prédit ACR2) ;
- chaque classe a moins d'exemples qu'une tâche à 2 classes.

Nos résultats (macro-F1 sur 4 classes) ne sont donc pas directement comparables aux AUC
binaires ci-dessus.

### 2.5 Synthèse comparative

| | [1] Whitney 2019 | [2] Bakay 2026 | [3] Adam 2023 (revue) | [4] Brader 2026 (résumé seul) | Notre projet |
|---|---|---|---|---|---|
| Problème | Bénin / malin | Bénin / malin | Surtout bénin / malin, détection | Prédire la BI-RADS ; résultats mesurés en bénin / malin | **ACR2 / 3 / 4 / 5** |
| Architecture | Radiomique + SVM, VGG19 (extraction et fine-tuning), fusion | VGG16 + MobileNetV2 concaténés | CNN 2D/3D, ResNet, DenseNet, transfer learning | Non précisée dans le résumé | CNN simple, ResNet18 gelé, fine-tuning de `layer4` |
| Données | 1990 lésions, 3 T, mono-centre | 88 patientes, 8904 coupes, base publique TCIA | 42 à 690 patientes, surtout privées | 12 421 examens, 3 centres, 2012-2024, 1,5 T et 3 T ; test externe de 158 examens (21 malins, 137 bénins) | 36 patientes, 58 cas, 12494 images |
| Validation | Test temporel (année 2017) | Hold-out + validation croisée 5 plis, par patiente | Surtout validation croisée 5 ou 10 plis | Test externe : autre centre, autres machines et protocoles | Par patiente 60/20/20, test utilisé une seule fois |
| Métriques | AUC (IC 95 %), sensibilité, spécificité | Accuracy, F1, AUC, DeLong, McNemar | AUC, accuracy | AUC (IC 95 %), comparaison aux radiologues (DeLong), valeur prédictive négative | Macro-F1, F1 par classe, matrice de confusion, résultat par cas |
| Résultat | AUC 0,85 à 0,91 | Accuracy 97,8 %, AUC 0,998 | AUC 0,80 à 0,93 | AUC 0,767 contre 0,913 pour les radiologues ; VPN 97,4 % au seuil BI-RADS > 3 | [À COMPLÉTER] |
| Apport | Fusion radiomique + deep, phases en canaux | Fusion de deux backbones, Grad-CAM | Vue d'ensemble, limites | Validation externe, comparaison aux radiologues | Tâche multiclasse ACR, sélection des coupes avec lésion |
| Limites | Lésion localisée à la main, binaire | Peu de patientes, un seul centre, gain non significatif, pas de test externe | Données petites, privées et mono-centriques, généralisation, interprétabilité | Moins bon que les radiologues, aucun résultat par catégorie BI-RADS, étude prospective nécessaire | Très peu de patientes, sélection par un étudiant |

**Ce que nous en retenons pour nos choix :**
- Le transfer learning depuis ImageNet est l'approche la plus courante quand les données sont
  peu nombreuses ([1], [2], [3]). C'est la raison des approches 2 et 3.
- Le fine-tuning progressif (tête seule, puis dernières couches avec un petit taux
  d'apprentissage) est utilisé dans [2]. C'est ce que fait notre approche 3.
- La prise de contraste est l'information clé en IRM dynamique ([1] met les phases dans les
  canaux). Nous l'utilisons pour sélectionner les coupes avec lésion (soustraction W0 / phase
  précoce).
- Avec si peu de patientes, une séparation stricte par patiente et un test unique sont
  indispensables. Des scores proches de 100 % doivent être regardés avec prudence.
- Même un modèle entraîné sur plus de 12 000 examens reste limité sur les patientes d'un autre
  centre (AUC 0,767 contre 0,913 pour les radiologues, [4]). Nos résultats, obtenus sur 36 patientes d'une seule base, ne se généralisent pas
  automatiquement.

## 3. Présentation et analyse du jeu de données

### 3.1 Structure

Quatre dossiers `ACR2/`, `ACR3/`, `ACR4/` et `ACR5/` contiennent des images JPEG 8 bits en niveaux
de gris, de 226 ou 227 x 311 pixels. Chaque nom de fichier suit le motif
`ACR{classe}_{patiente}_W{phase}_{indice}` :
- le deuxième champ identifie la patiente ;
- `W0` à `W7` sont les phases de l'IRM dynamique, avant (`W0`) et après injection ;
- l'indice désigne une coupe d'un sein après conversion DICOM vers JPEG.

Les 12494 noms de fichiers respectent tous ce motif, et la classe du nom correspond toujours au
dossier.

| Classe | Images | Patientes |
|---|---|---|
| ACR2 | 3574 | 17 |
| ACR3 | 4209 | 20 |
| ACR4 | 2670 | 12 |
| ACR5 | 2041 | 9 |
| **Total** | **12494** | **36 distinctes** |

Points importants pour la suite :
- **36 patientes distinctes**, dont 22 apparaissent dans deux classes. Chaque sein peut avoir sa
  propre catégorie ACR, ce qui donne 58 *cas* (classe + patiente) et 1612 coupes.
- Le rapport entre la plus grande et la plus petite classe est d'environ 2,1 en images. En
  patientes, ACR5 n'en compte que 9.
- Cinq patientes ACR3 ont une lettre `d` ou `g` (droite / gauche) après leur numéro. La patiente
  reste identifiée par le numéro seul.
- Deux cas n'ont pas de phase `W0`.
- Aucun doublon entre classes : 0 copie exacte (hash) et 0 image quasi identique (corrélation
  >= 0,99).

### 3.2 Distribution, exemples et qualité

![Images et patientes par classe, images par cas](../outputs/figures/real/eda_counts.png)

- **Distribution :** de 56 à 520 images par cas, médiane 169.
- **Qualité :** aucune image corrompue et aucune copie exacte parmi les 12494 images. Une seule image
  (ACR4, phase W4) est presque noire.

![Intensité moyenne par classe et par phase](../outputs/figures/real/eda_intensity.png)

**Recherche de raccourcis.** Un modèle pourrait reconnaître la classe grâce à un détail technique
au lieu du tissu. Les mesures globales ne montrent rien, car leurs médianes sont proches :

| Classe | Largeur | Intensité moyenne | Écart-type | Intensité des bords | Netteté (variance du laplacien) |
|---|---|---|---|---|---|
| ACR2 | 226 | 25,7 | 36,0 | 27,8 | 1024 |
| ACR3 | 227 | 25,9 | 38,3 | 29,5 | 908 |
| ACR4 | 227 | 25,4 | 35,9 | 27,2 | 930 |
| ACR5 | 226 | 27,5 | 37,8 | 28,5 | 992 |

La lecture visuelle d'une grille d'exemples a en revanche révélé **deux raccourcis** :
1. **un texte incrusté** dans un coin bas de l'image, à droite ou à gauche ;
2. **le côté du sein** : le thorax, clair et en haut de l'image, est à gauche ou à droite.

Ils ont la même origine : chaque IRM a été coupée en deux images, une par sein. Le texte et le thorax
sont donc toujours dans des coins opposés. La mesure sur les 12494 images confirme un lien avec la
classe, réel mais partiel :

| Classe | Thorax à gauche (luminosité) | Thorax à droite (luminosité) | Texte à gauche | Texte à droite |
|---|---|---|---|---|
| ACR2 | 2379 | 1195 | 1216 | 2358 |
| ACR3 | 1815 | 2394 | 2340 | 1869 |
| ACR4 | 704 | 1966 | 1967 | 703 |
| ACR5 | 1162 | 879 | 879 | 1162 |

Dans les images de validation sélectionnées, le lien est total pour deux classes : toutes les images
ACR4 et ACR5 ont le thorax à gauche. Les deux raccourcis ont été supprimés dans le prétraitement
(section 4.3), avant tout entraînement. Une forêt aléatoire qui ne voit que le côté et le texte,
testée sur des patientes qu'elle n'a pas vues, donne (hasard : environ 0,25) :

| Images | Macro-F1 avant correction | Macro-F1 après correction |
|---|---|---|
| Toutes | 0,371 | 0,240 |
| Sélectionnées | 0,278 | 0,273 |

Exemples d'images : [À COMPLÉTER : grille `eda_examples.png` (figure privée) et observations.]

### 3.3 Phases et prise de contraste

`W0` est plus sombre que les phases suivantes au 99e percentile (rapport de 1,14 à 1,19), et les
phases `W1` à `W7` sont fortement corrélées entre elles (0,94 à 0,95). `W0` est donc la seule
phase avant injection. En moyenne sur toute l'image, `W1` est pourtant plus sombre que `W0` : la
conversion a probablement changé l'échelle de chaque image. La soustraction est donc une aide
visuelle qui aide à repérer les zones qui prennent le contraste, pas une mesure. Environ 55 % des images atteignent la valeur 255 : la conversion vers JPEG a
probablement écrêté les valeurs les plus fortes.

## 4. Méthodologie de préparation des données

### 4.1 Sélection des coupes contenant la lésion

La lésion n'est pas visible sur toutes les coupes. À la demande de l'enseignante, l'étudiant a
indiqué pour chaque coupe si une lésion est visible (oui / non / incertain). Il n'y a ni boîte ni
contour : la segmentation est un autre sujet.

1. `select_slices.py` calcule pour chaque coupe un **score de rehaussement** :
   - différence entre la première phase après injection (`W1`) et `W0`, lissée par un filtre
     gaussien (sigma = 2) pour que le bruit ne ressemble pas à un rehaussement ;
   - puis 99e percentile de la partie positive de cette différence, à l'intérieur du sein.

   Ce score n'est qu'une aide. Il n'élimine aucune coupe.
2. `review.py` affiche chaque coupe (`W0`, phase précoce, différence) dans un ordre aléatoire,
   **sans la classe ni la patiente**, pour que le choix ne soit pas influencé par l'étiquette.
3. Sont gardées les coupes « lésion » et « incertain ». Si un cas a moins de 3 coupes gardées, ses
   3 coupes au score le plus élevé sont ajoutées, pour qu'aucune patiente ne disparaisse.
4. L'entraînement et l'évaluation utilisent les coupes sélectionnées, **phases après injection
   seulement**. `W0` est exclue car elle ne montre pas la prise de contraste.

**Résultats de la revue.** Les 1612 coupes ont été examinées avant tout entraînement :

| Classe | Lésion | Aucune | Incertain | Total | Cas | Cas avec moins de 3 coupes gardées | dont 0 |
|---|---|---|---|---|---|---|---|
| ACR2 | 0 | 426 | 22 | 448 | 17 | 15 | 8 |
| ACR3 | 1 | 529 | 43 | 573 | 20 | 14 | 9 |
| ACR4 | 29 | 250 | 56 | 335 | 12 | 3 | 2 |
| ACR5 | 43 | 155 | 58 | 256 | 9 | 2 | 1 |
| **Total** | **73** | **1360** | **179** | **1612** | **58** | **34** | **20** |

34 cas sur 58 ont été complétés. La sélection finale contient 352 coupes :

| Classe | Lésion | Incertain | Ajoutées automatiquement | Coupes sélectionnées |
|---|---|---|---|---|
| ACR2 | 0 | 22 | 45 | 67 |
| ACR3 | 1 | 43 | 40 | 84 |
| ACR4 | 29 | 56 | 9 | 94 |
| ACR5 | 43 | 58 | 6 | 107 |
| **Total** | **73** | **179** | **100** | **352** |

Limites de cette sélection :
- Elle est faite par un étudiant, pas par un radiologue.
- Les vaisseaux et le tissu normal prennent aussi le contraste.
- Les classes ACR2 et ACR3 n'ont presque aucune lésion nette (1 coupe en tout). Beaucoup de leurs
  coupes (45 sur 67 et 40 sur 84) viennent de l'ajout automatique, pas du choix de l'étudiant.
- La conversion JPEG a pu modifier les intensités.

### 4.2 Séparation entraînement / validation / test

La séparation est faite **par patiente**, jamais par image. Toutes les images d'une patiente, y
compris ses deux seins s'ils sont dans deux classes différentes, vont dans un seul ensemble. Sinon
le modèle reconnaîtrait la patiente au lieu de la lésion (fuite de données).

Règle, décidée avant tout entraînement à partir des seuls effectifs :
- tirage aléatoire des 36 patientes, en 60 / 20 / 20 % (22 / 7 / 7 patientes) ;
- au moins 2 patientes par classe en validation et en test ;
- graines essayées à partir de 42, la première valide est gardée (graine 46) ;
- découpage figé dans un fichier.

`StratifiedGroupKFold` a été écarté : sur 100 graines il ne donnait que 3 découpages différents,
et il laissait toujours une seule patiente ACR4 en validation ou en test.

| Classe | Patientes train / val / test |
|---|---|
| ACR2 | 10 / 4 / 3 |
| ACR3 | 13 / 3 / 4 |
| ACR4 | 6 / 3 / 3 |
| ACR5 | 5 / 2 / 2 |

Contenu de chaque ensemble après la revue (coupes sélectionnées, phases après injection) :

| Classe | Images train / val / test | Coupes train / val / test |
|---|---|---|
| ACR2 | 273 / 119 / 77 | 39 / 17 / 11 |
| ACR3 | 360 / 84 / 91 | 59 / 12 / 13 |
| ACR4 | 342 / 84 / 231 | 49 / 12 / 33 |
| ACR5 | 504 / 146 / 98 | 72 / 21 / 14 |

Avec 2 à 4 patientes par classe en validation et en test, chaque résultat dépend fortement de
quelques patientes. C'est une limite importante (section 10). Dans le test, une seule patiente
fournit 76 % des coupes ACR4, et une autre 71 % des coupes ACR5.

### 4.3 Prétraitement

Une seule fonction, `preprocess()`, est utilisée par l'entraînement, l'évaluation et
l'application. Elle applique les étapes suivantes :
1. **Niveaux de gris**, en `float32`.
2. **Orientation** (`orient()`) : l'image est retournée si besoin pour que le thorax soit toujours à
   gauche. Le côté est lu grâce au coin du texte, identique dans toutes les phases d'une coupe : une
   coupe est donc toujours retournée en entier. La luminosité ne sert que pour une image sans texte.
3. **Masquage du texte** (`mask_text()`) : les 18 lignes du bas et un rectangle de 34 x 42 pixels dans
   chaque coin bas sont mis à 0. La zone est la même sur toutes les images, sinon le masque
   lui-même indiquerait quel texte était présent.
4. **Écrêtage aux 1er et 99e percentiles de l'image**, puis mise à l'échelle entre 0 et 1. Quelques
   pixels extrêmes ne fixent plus le contraste : c'est le tissu qui le fixe. Le calcul est fait
   image par image, donc il n'utilise aucune statistique des autres ensembles (pas de fuite).
5. **Redimensionnement à 224 x 224 avec marges noires** (padding) plutôt qu'en étirant l'image :
   la forme réelle du sein est conservée. 224 est la taille attendue par ResNet18.
6. **3 canaux et normalisation ImageNet** (moyenne et écart-type des images ImageNet), car les
   poids pré-entraînés de ResNet18 ont appris sur des images normalisées ainsi.

**Images presque vides :** une image est exclue de toutes les expériences si, une fois le texte masqué,
moins de 1 % de ses pixels dépassent 20 sur 255. La règle ne regarde que le contenu, jamais la classe.
Elle retire une seule image après injection (ACR4, hors sélection) : ses pixels visibles sont à 0 %,
contre au moins 9 % pour toutes les autres.

**Réduction du bruit :** aucun débruitage n'est appliqué à l'entrée du modèle. Aucune image n'est
corrompue, et un lissage pourrait effacer de petites lésions ou leurs contours. L'écrêtage aux
percentiles limite déjà l'effet des pixels extrêmes. Le lissage n'est utilisé que pour le score de
rehaussement.

### 4.4 Augmentation des données

L'augmentation est appliquée **à l'entraînement seulement**. La validation et le test voient les
images telles quelles.
- **Légère** (par défaut) :
  - rotation jusqu'à 10 degrés ;
  - petite variation de luminosité et de contraste (10 %).
- **Forte** (e3c) : en plus, un petit zoom (95 à 105 %) et un décalage de 5 %.
- **Aucune symétrie**, ni horizontale ni verticale : toutes les images sont déjà orientées de la même
  façon (section 4.3). Une symétrie créerait une orientation qui n'apparaît jamais.

### 4.5 Déséquilibre des classes

- **Métrique principale : macro-F1.** Toutes les classes comptent autant, même la plus petite.
- **e3b : perte pondérée par classe.** Le poids d'une classe est n / (k x n_c), calculé sur
  l'ensemble d'entraînement uniquement : les classes rares pèsent plus.
- **Référence :** le score obtenu en prédisant toujours la classe la plus fréquente. Tout modèle
  doit faire mieux.

## 5. Architectures et stratégies d'entraînement

### 5.1 Approche 1 : CNN entraîné à partir de zéro (`SmallCNN`)

Quatre blocs identiques (32, 64, 128 puis 256 filtres). Chaque bloc contient :

| Couche | Rôle |
|---|---|
| Convolution 3 x 3 (padding 1) | Détecte des motifs locaux (bords, textures). Deux convolutions 3 x 3 successives voient la même zone qu'une 5 x 5 avec moins de poids |
| BatchNorm | Normalise les activations, ce qui rend l'entraînement plus stable et plus rapide |
| ReLU | Non-linéarité simple, qui évite l'écrasement des gradients des fonctions sigmoïdes |
| MaxPool 2 x 2 | Divise la taille par 2 : les couches suivantes voient des zones plus grandes et le calcul diminue |

Le nombre de filtres double quand la taille diminue : les couches profondes combinent des motifs
plus nombreux et plus abstraits.

Après les 4 blocs :
- **Global Average Pooling** : un nombre par filtre (256). Beaucoup moins de poids qu'un
  `Flatten` suivi d'une grande couche dense, donc moins de sur-apprentissage.
- **Dropout (0,3)** : éteint des neurones au hasard pendant l'entraînement, contre le
  sur-apprentissage.
- **Couche linéaire 256 vers 4** : un score par classe. Softmax les transforme en probabilités.

Hyperparamètres : taux d'apprentissage 1e-3, weight decay 1e-4, au plus 40 époques, arrêt après
8 époques sans progrès.

### 5.2 Approche 2 : transfer learning, ResNet18 gelé

**Pourquoi ResNet18 :**
- Pré-entraîné sur ImageNet : les premières couches détectent déjà des bords et des textures
  utiles à toute image.
- Petit (environ 11 millions de paramètres), adapté à 4 Go de mémoire GPU et à un jeu de données
  limité.
- Ses connexions résiduelles facilitent l'entraînement.
- C'est un choix courant dans la littérature IRM (section 2, [3]).

Les réseaux plus grands (ResNet50, DenseNet) auraient plus de paramètres à adapter pour très peu
de patientes.

**Stratégie :**
- Toutes les couches pré-entraînées sont gelées. Seule une nouvelle couche finale à 4 classes
  apprend (taux d'apprentissage 1e-3).
- Les couches BatchNorm gelées restent en mode évaluation, sinon leurs statistiques changeraient
  quand même.

### 5.3 Approche 3 : amélioration par étapes

Chaque expérience ne change qu'**une seule chose** par rapport à la précédente, pour mesurer
l'effet de chaque changement.

| Expérience | Changement | Pourquoi |
|---|---|---|
| e3a | Dégel du dernier bloc `layer4`, taux 1e-4 (tête 1e-3) | Adapter les caractéristiques de haut niveau à l'IRM. Le petit taux évite d'effacer ce qui a été appris sur ImageNet |
| e3b | e3a + perte pondérée par classe | Traiter le déséquilibre |
| e3c | Meilleur de e3a / e3b + augmentation forte + weight decay 1e-2 | Régularisation contre le sur-apprentissage |

Expérience de contrôle **e2_all_images** : comme e2, mais entraînée sur toutes les coupes et
évaluée sur les mêmes coupes sélectionnées. Elle mesure l'effet de la sélection des coupes.

### 5.4 Entraînement (commun à toutes les expériences)

- **Perte : entropie croisée.** C'est la perte standard en classification multiclasse : elle
  pénalise fortement une forte confiance dans la mauvaise classe.
- **Optimiseur : AdamW.** Il adapte le pas de chaque poids, donc il est peu sensible au réglage
  du taux d'apprentissage. Son weight decay est découplé du gradient, donc il régularise
  correctement.
- **Lots de 32 images et précision mixte** (float16 sur GPU) : moins de mémoire et plus de
  vitesse sur une RTX 3050 de 4 Go.
- **Arrêt anticipé :** au plus 30 époques, arrêt après 5 époques sans progrès (40 et 8 pour le CNN
  à partir de zéro). On garde l'époque qui a le **meilleur macro-F1 de validation**.
- **Reproductibilité :**
  - graine 42 pour Python, NumPy et PyTorch ;
  - algorithmes déterministes ;
  - versions exactes dans `requirements.txt`.

## 6. Configurations expérimentales

Chaque expérience a un fichier YAML dans `configs/`. Chaque exécution est enregistrée dans MLflow
(base locale `mlflow.db`) avec :
- l'architecture et tous les hyperparamètres ;
- le prétraitement et l'augmentation ;
- les courbes de perte et d'accuracy (entraînement et validation) ;
- les métriques de validation ;
- une observation écrite.

Les exécutions réelles sont exportées dans `docs/experiments.csv`.

| Config | Modèle | Couches entraînées | Taux (corps / tête) | Pondération | Augmentation | Weight decay |
|---|---|---|---|---|---|---|
| e1_cnn_scratch | SmallCNN | toutes | 1e-3 | non | légère | 1e-4 |
| e2_resnet18_frozen | ResNet18 | tête | - / 1e-3 | non | légère | 0 |
| e2_all_images | ResNet18, toutes les coupes | tête | - / 1e-3 | non | légère | 0 |
| e3a_finetune | ResNet18 | `layer4` + tête | 1e-4 / 1e-3 | non | légère | 0 |
| e3b_weighted | ResNet18 | `layer4` + tête | 1e-4 / 1e-3 | oui | légère | 0 |
| e3c_augment | ResNet18 | `layer4` + tête | 1e-4 / 1e-3 | non (e3a meilleur que e3b) | forte | 1e-2 |

Matériel : NVIDIA RTX 3050 (4 Go), PyTorch 2.14.1 avec CUDA 12.6.

## 7. Résultats et comparaison des modèles

Toutes les valeurs proviennent des exécutions réelles. Le jeu de test n'a été utilisé qu'une
fois, après le choix du modèle final sur la validation.

### 7.1 Validation

Validation : 433 images, 7 patientes, 12 cas.

| Expérience | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 par cas |
|---|---|---|---|---|
| e1_cnn_scratch | 0,439 | 0,273 | 0,335 | 0,208 |
| **e2_resnet18_frozen** | 0,349 | **0,349** | 0,327 | 0,454 |
| e2_all_images | 0,303 | 0,285 | 0,270 | 0,368 |
| e3a_finetune | 0,268 | 0,243 | 0,274 | 0,125 |
| e3b_weighted | 0,219 | 0,216 | 0,214 | 0,181 |
| e3c_augment | 0,289 | 0,264 | 0,267 | 0,359 |
| Toujours prédire ACR5 | 0,337 | 0,126 | - | - |

F1 par classe :

| Expérience | ACR2 | ACR3 | ACR4 | ACR5 |
|---|---|---|---|---|
| e1_cnn_scratch | 0,53 | 0,00 | 0,00 | 0,56 |
| e2_resnet18_frozen | 0,48 | 0,33 | 0,46 | 0,12 |
| e2_all_images | 0,46 | 0,31 | 0,30 | 0,08 |
| e3a_finetune | 0,56 | 0,04 | 0,09 | 0,28 |
| e3b_weighted | 0,44 | 0,12 | 0,22 | 0,08 |
| e3c_augment | 0,64 | 0,14 | 0,20 | 0,07 |

Les résultats sont faibles : le hasard donne un macro-F1 d'environ 0,25. L'accuracy seule serait
trompeuse, car e1 a la meilleure (0,439) sans reconnaître une seule image ACR3 ou ACR4.

### 7.2 Courbes d'apprentissage

![Courbes e1](../outputs/figures/real/curves_e1_cnn_scratch.png)
![Courbes e2](../outputs/figures/real/curves_e2_resnet18_frozen.png)
![Courbes e3a](../outputs/figures/real/curves_e3a_finetune.png)
![Courbes e3c](../outputs/figures/real/curves_e3c_augment.png)

- **Sur-apprentissage** dans toutes les expériences : l'accuracy d'entraînement atteint 0,85 à 1,00
  alors que la validation reste basse. Avec `layer4` dégelé, elle atteint 0,999 dès l'époque 2.
- **Pas de sous-apprentissage** : tous les modèles apprennent bien les images d'entraînement.
- Avec 22 patientes d'entraînement, les modèles apprennent probablement les patientes plutôt que la
  catégorie ACR.

### 7.3 Choix du modèle final

Le modèle retenu est **`e2_resnet18_frozen`**, qui a le meilleur macro-F1 de validation (0,349). C'est le
critère fixé avant l'entraînement. Le choix a été écrit dans `docs/decisions.md` avant toute
utilisation du test. La meilleure époque est choisie sur ces mêmes 7 patientes, donc 0,349 est
probablement optimiste.

### 7.4 Test final

Test : 497 images, 7 patientes, 12 cas, utilisé une seule fois. Chaque case donne validation / test.

| Expérience | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 par cas |
|---|---|---|---|---|
| e1_cnn_scratch | 0,439 / 0,147 | 0,273 / 0,131 | 0,335 / 0,096 | 0,208 / 0,183 |
| **e2_resnet18_frozen (final)** | 0,349 / 0,159 | 0,349 / **0,099** | 0,327 / 0,094 | 0,454 / 0,115 |
| e3c_augment | 0,289 / 0,135 | 0,264 / 0,135 | 0,267 / 0,113 | 0,359 / 0,222 |
| Toujours prédire ACR5 | 0,337 / 0,197 | 0,126 / 0,082 | - | - |

F1 par classe (validation / test) :

| Expérience | ACR2 | ACR3 | ACR4 | ACR5 |
|---|---|---|---|---|
| e1_cnn_scratch | 0,53 / 0,18 | 0,00 / 0,02 | 0,00 / 0,00 | 0,56 / 0,33 |
| e2_resnet18_frozen | 0,48 / 0,03 | 0,33 / 0,29 | 0,46 / 0,08 | 0,12 / 0,00 |
| e3c_augment | 0,64 / 0,35 | 0,14 / 0,11 | 0,20 / 0,08 | 0,07 / 0,00 |

Précision et rappel du modèle final sur le test :

| Classe | Précision | Rappel | F1 | Images |
|---|---|---|---|---|
| ACR2 | 0,03 | 0,03 | 0,03 | 77 |
| ACR3 | 0,18 | 0,71 | 0,29 | 91 |
| ACR4 | 0,16 | 0,05 | 0,08 | 231 |
| ACR5 | 0,00 | 0,00 | 0,00 | 98 |

![Matrice de confusion du modèle final sur le test](../outputs/figures/real/cm_e2_resnet18_frozen_test.png)

**Le modèle final ne généralise pas à de nouvelles patientes.** Son macro-F1 de test (0,099) est plus bas
que le hasard (environ 0,24 avec ces effectifs). Il prédit ACR3 pour 362 images sur 497 et ne reconnaît
aucune image ACR5. Le modèle choisi reste e2, car le choix a été fait avant le test.

### 7.5 Analyse

[À COMPLÉTER :
- meilleures et plus faibles classes ;
- confusions entre classes voisines (ACR3 / ACR4) et confusions graves (ACR5 prédit ACR2) ;
- influence du déséquilibre ;
- effet de chaque changement de l'approche 3 ;
- effet de la sélection des coupes (e2 contre e2_all_images).]

## 8. Interprétabilité et analyse des erreurs

**Méthode : Grad-CAM**, écrit à la main dans `src/gradcam.py`.
1. On récupère les cartes de caractéristiques du dernier bloc convolutif (`layer4` de ResNet18,
   cartes 7 x 7 ; dernier bloc du SmallCNN, cartes 14 x 14) et le gradient du score de la classe
   par rapport à ces cartes.
2. Chaque carte est pondérée par la moyenne de son gradient : son importance pour la classe.
3. On fait la somme des cartes pondérées et on garde la partie positive (ReLU).
4. On agrandit le résultat à 224 x 224 et on le superpose à l'image.

Quand le backbone est gelé, aucun poids ne demande de gradient. On demande donc un gradient sur
l'image d'entrée, sinon rien ne remonterait jusqu'aux cartes.

**Exemples.** Les figures privées `gradcam_e2_resnet18_frozen_test.png` (4 images correctes, 4 erreurs)
et `gradcam_e2_resnet18_frozen_val.png` (7 correctes, 4 erreurs) montrent chaque image avec sa carte.
L'étudiant les a décrites à l'œil. Il s'agit d'une lecture d'étudiant, pas d'un avis médical : les
zones rouges ne sont **pas une localisation de lésion validée médicalement**.

Test :

| N° | Vraie classe → prédiction | Zone la plus marquée |
|---|---|---|
| 1 | ACR3 → ACR3 | Tissu central du sein |
| 2 | ACR3 → ACR3 | Haut du sein près du thorax, déborde sur le fond |
| 3 | ACR4 → ACR4 | Centre du sein, recouvre des points brillants rehaussés |
| 4 | ACR4 → ACR4 | Haut du sein et structures brillantes près du thorax |
| 5 | ACR5 → ACR2 (erreur) | Haut et centre du sein ; la masse brillante à droite n'est qu'au bord de la zone rouge |
| 6 | ACR2 → ACR3 (erreur) | Centre du sein |
| 7 | ACR4 → ACR3 (erreur) | Zone large sur le sein, recouvre des points brillants et déborde |
| 8 | ACR3 → ACR4 (erreur) | Bas du sein, près de la pointe |

Validation :

| N° | Zone la plus marquée |
|---|---|
| 1, 6, 9, 11 | Tissu central ou inférieur du sein |
| 2 | Sein, déborde sur le fond |
| 3, 4 | Haut du sein, près du thorax |
| 5 (ACR4 correcte), 7 (ACR5 correcte) | Surtout la région du thorax, en haut |
| 8 (ACR5 → ACR4, erreur) | Tissu central inférieur, proche de la zone brillante irrégulière mais pas dessus |
| 10 (ACR3 → ACR2, erreur) | Au-dessus du point brillant, pas dessus |

**Lecture d'ensemble :**
- Les cartes forment de **grandes taches**. Les cartes de `layer4` n'ont que 7 x 7 cases : une fois
  agrandies à 224 x 224, chaque case couvre 32 x 32 pixels. Une petite lésion ne peut donc pas être
  délimitée, et un débordement sur le fond peut venir de cet agrandissement.
- La zone rouge est **rarement exactement sur une lésion apparente**. Elle recouvre parfois des points
  brillants, mais une tache aussi large peut les recouvrir par hasard.
- Elle est parfois sur le **thorax**, même pour des prédictions correctes (validation 5 et 7). Ces
  réussites ne semblent donc pas toutes venir de la lésion.
- Elle n'est **jamais sur les coins masqués**. C'est cohérent avec la suppression du raccourci du texte
  (section 4.3), sans être une preuve à soi seul.
- Les cartes des bonnes et des mauvaises prédictions **se ressemblent**. Grad-CAM ne permet donc pas de
  savoir quand faire confiance au modèle, ce qui va dans le sens des faibles résultats du test.

**Couverture des exemples :** la figure ne garde qu'une phase par coupe. Sur le test, aucune image ACR5
n'est correcte, et les 2 seules images ACR2 correctes (une même coupe) ne sont pas affichées. Sur la
validation, une seule image ACR5 correcte est affichée. Les autres classes ont 2 exemples corrects.

**Limites de Grad-CAM :**
- La carte n'est **pas une localisation de lésion validée médicalement**.
- Sa résolution est faible (7 x 7 pour ResNet18).
- Les gradients sont moyennés en un poids par carte. Une zone peut donc apparaître sur la carte
  sans avoir réellement contribué au score : nous l'avons vérifié pendant les tests.
- Une carte plausible ne prouve pas que le modèle a raisonné comme un radiologue.

## 9. Présentation de l'application

Application **Streamlit** (`streamlit run app.py`). Elle permet de :
1. charger une image IRM (JPEG ou PNG) ;
2. afficher l'image prétraitée (224 x 224) ;
3. obtenir la classe ACR prédite et les **scores des 4 catégories** (diagramme en barres) ;
4. voir la **carte Grad-CAM** superposée à l'image.

Choix :
- Le modèle est chargé **une seule fois** (cache) et n'est jamais réentraîné.
- Le prétraitement est le **même** que pour l'entraînement : un test vérifie que l'application
  donne exactement les mêmes scores que `evaluate.py`.
- Un fichier invalide affiche un message d'erreur clair. Les images envoyées restent en mémoire et
  ne sont jamais enregistrées.
- Messages permanents :
  - « Prototype académique. Non destiné au diagnostic médical. » ;
  - le modèle attend une phase après injection et un seul sein par image ;
  - un avertissement rouge si le modèle chargé a été entraîné sur des images synthétiques.

[À COMPLÉTER : capture de l'application avec le modèle final (figure privée).]

## 10. Difficultés, limites et perspectives

**Limites connues dès maintenant :**
- 36 patientes seulement, et 2 à 4 patientes par classe en validation et en test : les métriques
  varient fortement d'une patiente à l'autre.
- Sélection des coupes faite par un étudiant, pas par un radiologue.
- ACR2 et ACR3 n'ont presque aucune lésion nette (1 coupe sur les 73 marquées « lésion »), et
  beaucoup de leurs coupes viennent de l'ajout automatique (45 sur 67 et 40 sur 84). Voir les
  tableaux de la section 4.1.
- Le modèle peut donc apprendre en partie la **visibilité d'une lésion** plutôt que la catégorie
  ACR exacte.
- **Côté du sein :** chaque classe vient de seins différents, et les côtés ne sont pas équilibrés
  entre les classes. L'orientation commune supprime le sens de l'image, mais pas toutes les
  différences entre un sein gauche et un sein droit (le cœur, par exemple).
- Le masque du texte peut cacher un peu de tissu en bas de l'image : au plus 1,5 % des pixels clairs
  d'une image sélectionnée, sans compter le tissu déjà recouvert par le texte. Sur quelques coupes
  ACR3 et ACR4 où le sein atteint le bas de l'image, le masque en bas à gauche coupe une petite partie
  du bord ou de la pointe du sein. Aucune lésion n'est cachée sur les 24 images vérifiées à l'œil.
- La validation et le test n'ont pas la même difficulté : aucune coupe ACR4 de validation n'est
  marquée « lésion », contre 14 sur 33 dans le test.
- Images JPEG 8 bits issues d'une conversion DICOM, souvent écrêtées à 255.
- Le modèle travaille sur une coupe 2D et une phase à la fois, sans la cinétique complète.
- Grad-CAM : voir section 8.

**Difficultés rencontrées :** [À COMPLÉTER]

**Perspectives :** [À COMPLÉTER]
Exemples possibles :
- mettre plusieurs phases dans les canaux, comme dans [1] ;
- validation croisée par patiente ;
- annotation par un radiologue ;
- validation sur des données d'un autre centre.

**Utilisation d'outils d'IA :** Claude Code (Anthropic) a servi d'assistant pour écrire le code et
structurer le rapport. Toutes les décisions, la revue des coupes et l'analyse des résultats sont
de l'étudiant, qui reste responsable du code remis.

## 11. Conclusion et références

### Conclusion

[À COMPLÉTER]

### Références bibliographiques


1. Whitney HM, Li H, Ji Y, Liu P, Giger ML. Comparison of Breast MRI Tumor Classification Using
   Human-Engineered Radiomics, Transfer Learning From Deep Convolutional Neural Networks, and
   Fusion Methods. *Proc IEEE*. 2019;108(1):163-177. doi:10.1109/JPROC.2019.2950187
2. Bakay MS. A hybrid deep learning framework for accurate breast cancer classification using MRI
   images. *BMC Med Inform Decis Mak*. 2026;26:262. doi:10.1186/s12911-026-03557-3
3. Adam R, Dell'Aquila K, Hodges L, Maldjian T, Duong TQ. Deep learning applications to breast
   cancer detection by magnetic resonance imaging: a literature review. *Breast Cancer Res*.
   2023;25:87. doi:10.1186/s13058-023-01687-4
4. Brader P, Spick C, Szolar D, Preidler K, Polanec SH, Prantl M, Wasserbauer D, Mee S,
   Baltzer PA. Development and external validation of a deep learning-based BI-RADS prediction
   model for breast MRI. *Eur J Radiol*. 2026. doi:10.1016/j.ejrad.2026.113267. PMID 42804814.
   (Résumé seul consulté.)

### Bibliothèques, modèle pré-entraîné et licences

- PyTorch et torchvision (licence BSD-3-Clause), poids ResNet18 `IMAGENET1K_V1` fournis par
  torchvision. Le modèle vient de : He K. et al., Deep Residual Learning for Image Recognition,
  CVPR 2016.
- Grad-CAM : Selvaraju R.R. et al., Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization, ICCV 2017.
- scikit-learn (BSD-3-Clause), NumPy (BSD-3-Clause), pandas (BSD-3-Clause), Matplotlib
  (licence Matplotlib, de type PSF), Pillow (MIT-CMU), SciPy (BSD-3-Clause).
- MLflow (Apache 2.0), Streamlit (Apache 2.0).

[À COMPLÉTER en 4A : vérifier chaque licence.]
