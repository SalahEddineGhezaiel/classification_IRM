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
- le transfer learning semble aider : un AlexNet pré-entraîné atteint une AUC de 0,76, contre 0,68
  pour la variante que la revue présente comme entraînée à partir de zéro (Marrone et al.).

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

Notre tâche (4 catégories ACR2 à ACR5) est **multiclasse**, avec un niveau de suspicion croissant. **Aucun des quatre
articles étudiés ne donne de résultats par catégorie ACR / BI-RADS :**
- [1] et [2] classent les lésions en bénin / malin. [1] cite la BI-RADS des radiologues
  uniquement comme référence (AUC 0,92). L'article demande de lire cette valeur avec prudence, car la
  BI-RADS n'est pas une vraie échelle ordinale, ce que l'analyse ROC demande.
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
| Résultat | AUC 0,85 à 0,91 | Accuracy 97,8 %, AUC 0,998 | AUC de 0,5 à 1,0, surtout 0,8 à 0,9 | AUC 0,767 contre 0,913 pour les radiologues ; VPN 97,4 % au seuil BI-RADS > 3 | Macro-F1 0,349 en validation et **0,099 sur le test** (hasard : 0,237) : le modèle ne généralise pas |
| Apport | Fusion radiomique + deep, phases en canaux | Fusion de deux backbones, Grad-CAM | Vue d'ensemble, limites | Validation externe, comparaison aux radiologues | Tâche multiclasse ACR, sélection des coupes avec lésion |
| Limites | Lésion localisée à la main, binaire | Peu de patientes, un seul centre, gain non significatif, pas de test externe | Données petites, privées et mono-centriques, généralisation, interprétabilité | *Résumé seul lu.* Moins bon que les radiologues, aucun résultat par catégorie BI-RADS, étude prospective nécessaire | Très peu de patientes, sélection par un étudiant |

**Ce que nous en retenons pour nos choix :**
- Le transfer learning depuis ImageNet est l'approche la plus courante quand les données sont
  peu nombreuses ([1], [2], [3]). C'est la raison des approches 2 et 3.
- Le fine-tuning progressif (tête seule, puis dernières couches avec un petit taux
  d'apprentissage) est utilisé dans [2]. Contrairement à [2], `layer4` et la nouvelle tête sont
  entraînés ensemble dès le début, à partir des poids ImageNet.
- La prise de contraste est l'information clé en IRM dynamique ([1] met les phases dans les
  canaux). Nous l'utilisons pour sélectionner les coupes avec lésion (soustraction W0 / phase
  précoce).
- Avec si peu de patientes, une séparation stricte par patiente et un test unique sont
  indispensables. Des scores proches de 100 % doivent être regardés avec prudence.
- Même un modèle entraîné sur plus de 12 000 examens reste limité sur les patientes d'un autre
  centre (AUC 0,767 contre 0,913 pour les radiologues, [4], résumé seul). Nos résultats, obtenus sur
  36 patientes d'une seule base, ne disent rien sur d'autres centres.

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

![Figure 1 : Images et patientes par classe, et nombre d'images par cas](../outputs/figures/real/eda_counts.png)

- **Distribution :** de 56 à 520 images par cas, médiane 169.
- **Qualité :** aucune image corrompue et aucune copie exacte parmi les 12494 images. Une seule image
  (ACR4, phase W4) est presque noire.

![Figure 2 : Intensité moyenne des images par classe et par phase](../outputs/figures/real/eda_intensity.png)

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
sont donc dans des coins opposés. Les deux mesures le confirment sur 12418 des 12494 images (99,4 %). Le
lien avec la classe est réel mais partiel :

| Classe | Thorax à gauche (luminosité) | Thorax à droite (luminosité) | Texte à gauche | Texte à droite |
|---|---|---|---|---|
| ACR2 | 2379 | 1195 | 1216 | 2358 |
| ACR3 | 1815 | 2394 | 2340 | 1869 |
| ACR4 | 704 | 1966 | 1967 | 703 |
| ACR5 | 1162 | 879 | 879 | 1162 |

Les 76 images restantes (21 ACR2, 54 ACR3, 1 ACR4) expliquent les petits écarts du tableau. Ce sont des
erreurs de la mesure de luminosité : 75 sont en phase W0 ou W1, et les autres phases des mêmes coupes donnent
le bon côté. Le prétraitement utilise donc le texte, présent dans un seul coin sur toutes les images.

Dans les images de validation sélectionnées, le lien est total pour deux classes : toutes les images
ACR4 et ACR5 (84 et 146) ont le thorax à droite. Les deux raccourcis ont été supprimés dans le prétraitement
(section 4.3), avant tout entraînement. Une forêt aléatoire qui ne voit que le côté et le texte,
testée sur des patientes qu'elle n'a pas vues, donne (hasard : environ 0,25) :

| Images | Macro-F1 avant correction | Macro-F1 après correction |
|---|---|---|
| Toutes | 0,371 | 0,240 |
| Sélectionnées | 0,278 | 0,273 |

**Quelles données pour cette vérification ?**
- Ligne « Toutes » : les 12494 images des 36 patientes, phases W0 à W7. Elle contient donc aussi les
  patientes de validation et de test.
- Ligne « Sélectionnées » : les 2409 images sélectionnées après injection, des mêmes 36 patientes.
- La forêt ne reçoit que 3 nombres continus par image, jamais l'image elle-même : la différence de
  luminosité entre les deux coins du haut (côté du thorax), et la part de pixels clairs dans chacun des
  deux coins du bas (texte). Ils sont mesurés sur l'image brute, puis sur l'image prétraitée. Elle est testée par validation croisée à 5 plis, séparés par patiente.
- Aucun modèle ACR n'était encore entraîné, et aucun score de test n'a servi à choisir la correction.

**Ce que cela montre :** après la correction, le côté et le texte ne permettent plus de deviner la classe
mieux que le hasard. Sur les images sélectionnées, le raccourci était déjà faible avant (0,278). Cela ne
prouve pas qu'il n'existe aucun autre raccourci.

**Pourquoi 0,240 et pas environ 0,10 ?** Après la correction, les deux mesures du texte valent 0 partout, mais
la différence de luminosité varie encore d'une image à l'autre. La forêt ne reçoit donc pas des entrées
constantes : son score est celui du hasard (0,246), pas celui d'une réponse toujours identique (0,07 à 0,13).

**Exemples d'images.** La figure 3 montre 6 images tirées au hasard par classe, toutes phases confondues,
après le prétraitement (thorax à gauche, texte masqué). C'est sur la version brute de cette grille que les
deux raccourcis ont été vus.

[Figure 3 (privée) : Six images tirées au hasard pour chaque classe, après prétraitement](../outputs/private/real/eda_examples.png)

### 3.3 Phases et prise de contraste

`W0` est plus sombre que les phases suivantes au 99e percentile (rapport d'environ 1,15 à 1,20), et les
phases `W1` à `W7` sont fortement corrélées entre elles (environ 0,95). `W0` est donc la seule
phase avant injection. En moyenne sur toute l'image, `W1` est pourtant plus sombre que `W0` : la
conversion a probablement changé l'échelle de chaque image. La soustraction aide donc à repérer
les zones qui prennent le contraste, mais ce n'est pas une mesure. Environ 60 % des images atteignent la
valeur 255 : la conversion vers JPEG a probablement écrêté les valeurs les plus fortes.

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
- **Références :** le score obtenu en prédisant toujours la classe la plus fréquente, et celui du hasard
  (section 7.1). Un modèle utile doit faire mieux que les deux.

## 5. Architectures et stratégies d'entraînement

### 5.1 Approche 1 : CNN entraîné à partir de zéro (`SmallCNN`)

Quatre blocs identiques (32, 64, 128 puis 256 filtres). Chaque bloc contient :

| Couche | Rôle |
|---|---|
| Convolution 3 x 3 (padding 1) | Détecte des motifs locaux (bords, textures) avec peu de poids. La zone de l'image vue par chaque filtre s'agrandit d'un bloc à l'autre, grâce aux convolutions successives et au pooling |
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

Chaque expérience reprend la **configuration** d'une précédente, pas ses poids entraînés : elle repart des
poids ImageNet, avec une nouvelle tête. Elle change peu de choses, pour mesurer l'effet de chaque
changement. e3a et e3b changent **une seule chose**. e3c en change deux, dont les effets ne peuvent donc
pas être séparés.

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

Toutes les valeurs viennent des exécutions réelles enregistrées. Le jeu de test n'a été utilisé
qu'une fois, après le choix du modèle final sur la validation.

**À retenir : aucun modèle ne généralise à de nouvelles patientes. Le modèle final n'est pas
utilisable pour le diagnostic.**

### 7.1 Effectifs et références

| Ensemble | Images | Patientes | Cas | Coupes |
|---|---|---|---|---|
| Entraînement | 1479 | 22 | 34 | 219 |
| Validation | 433 | 7 | 12 | 62 |
| Test | 497 | 7 | 12 | 71 |

Un *cas* est une classe et une patiente. Pour le résultat par cas, on fait la moyenne des scores de
toutes les images du cas, puis on prédit une seule classe.

Les images d'une même patiente se ressemblent beaucoup. Le vrai nombre d'exemples indépendants est donc
proche du nombre de patientes (7), pas du nombre d'images.

Deux références servent de comparaison :
- **Classe majoritaire :** on prédit toujours ACR5, la classe qui a le plus d'images d'entraînement
  (504 sur 1479).
- **Hasard :** on tire une des 4 classes avec une probabilité de 1/4 pour chaque image. Le calcul
  n'utilise que le nombre d'images par classe, sans aucun modèle : 10 000 tirages simulés
  (graine 42), puis la moyenne des scores. Le même calcul est fait sur les 12 cas.

### 7.2 Résultats de validation

| Expérience | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 par cas |
|---|---|---|---|---|
| e1_cnn_scratch | 0,439 | 0,273 | 0,335 | 0,208 |
| **e2_resnet18_frozen** | 0,349 | 0,349 | 0,327 | 0,454 |
| e2_all_images | 0,303 | 0,285 | 0,270 | 0,368 |
| e3a_finetune | 0,268 | 0,243 | 0,274 | 0,125 |
| e3b_weighted | 0,219 | 0,216 | 0,214 | 0,181 |
| e3c_augment | 0,289 | 0,264 | 0,267 | 0,359 |
| Toujours ACR5 | 0,337 | 0,126 | - | - |
| Hasard | 0,250 | 0,246 | 0,253 | 0,229 |

F1 par classe :

| Expérience | ACR2 | ACR3 | ACR4 | ACR5 |
|---|---|---|---|---|
| e1_cnn_scratch | 0,53 | 0,00 | 0,00 | 0,56 |
| **e2_resnet18_frozen** | 0,48 | 0,33 | 0,46 | 0,12 |
| e2_all_images | 0,46 | 0,31 | 0,30 | 0,08 |
| e3a_finetune | 0,56 | 0,04 | 0,09 | 0,28 |
| e3b_weighted | 0,44 | 0,12 | 0,22 | 0,08 |
| e3c_augment | 0,64 | 0,14 | 0,20 | 0,07 |
| *Images* | 119 | 84 | 84 | 146 |

Précision / rappel par classe :

| Expérience | ACR2 | ACR3 | ACR4 | ACR5 |
|---|---|---|---|---|
| e1_cnn_scratch | 0,39 / 0,86 | 0,00 / 0,00 | 0,00 / 0,00 | 0,52 / 0,60 |
| **e2_resnet18_frozen** | 0,54 / 0,44 | 0,23 / 0,60 | 0,48 / 0,45 | 0,29 / 0,08 |
| e2_all_images | 0,44 / 0,47 | 0,21 / 0,56 | 0,36 / 0,25 | 0,24 / 0,05 |
| e3a_finetune | 0,55 / 0,56 | 0,04 / 0,05 | 0,09 / 0,10 | 0,32 / 0,25 |
| e3b_weighted | 0,41 / 0,47 | 0,08 / 0,23 | 0,41 / 0,15 | 0,18 / 0,05 |
| e3c_augment | 0,59 / 0,71 | 0,11 / 0,20 | 0,20 / 0,20 | 0,13 / 0,05 |

- Le meilleur modèle, e2, dépasse le hasard (0,349 contre 0,246), mais le score reste faible.
- e3a et e3b sont au niveau du hasard ou en dessous. e1, e2_all_images et e3c sont à peine au-dessus.
- L'accuracy seule serait trompeuse : e1 a la meilleure (0,439) sans reconnaître une seule image ACR3
  ou ACR4.

### 7.3 Courbes d'apprentissage

![Figure 4 : Courbes de e1_cnn_scratch (perte et accuracy, entraînement et validation)](../outputs/figures/real/curves_e1_cnn_scratch.png)

![Figure 5 : Courbes de e2_resnet18_frozen, le modèle final](../outputs/figures/real/curves_e2_resnet18_frozen.png)

![Figure 6 : Courbes de e2_all_images](../outputs/figures/real/curves_e2_all_images.png)

![Figure 7 : Courbes de e3a_finetune](../outputs/figures/real/curves_e3a_finetune.png)

![Figure 8 : Courbes de e3b_weighted](../outputs/figures/real/curves_e3b_weighted.png)

![Figure 9 : Courbes de e3c_augment](../outputs/figures/real/curves_e3c_augment.png)

| Expérience | Époque gardée | Accuracy entraînement (époque gardée) | Accuracy validation (époque gardée) | Accuracy entraînement maximale | Perte de validation : première → dernière époque |
|---|---|---|---|---|---|
| e1_cnn_scratch | 4 sur 12 | 0,688 | 0,439 | 0,891 | 1,68 → 4,50 |
| **e2_resnet18_frozen** | 2 sur 7 | 0,651 | 0,349 | 0,852 | 1,66 → 1,82 |
| e2_all_images | 2 sur 7 | 0,783 | 0,303 | 0,894 | 1,96 → 2,31 |
| e3a_finetune | 11 sur 16 | 0,998 | 0,268 | 1,000 | 2,47 → 5,13 |
| e3b_weighted | 4 sur 9 | 0,998 | 0,219 | 1,000 | 2,43 → 5,66 |
| e3c_augment | 10 sur 15 | 0,997 | 0,289 | 1,000 | 2,15 → 3,43 |

L'accuracy d'entraînement est mesurée pendant l'époque, sur des images augmentées.

**Sur-apprentissage : oui, dans toutes les expériences.**
- L'accuracy d'entraînement monte alors que celle de validation reste basse.
- La perte de validation est plus haute à la dernière époque qu'à la première, dans les 6 expériences.
- C'est très fort quand `layer4` est dégelé : l'accuracy d'entraînement dépasse 0,99 dès l'époque 2.
- Pour e1, la perte de validation est très instable (de 1,68 à 8,06).

**Sous-apprentissage : ce n'est pas le problème principal.**
- À la première époque, e1 (0,45) et e2 (0,48) n'ont pas encore bien appris les images d'entraînement.
  C'est normal en début d'entraînement.
- Le modèle final est gardé à l'époque 2, avec une accuracy d'entraînement de 0,651. Il n'a donc pas tout
  appris. Mais continuer n'aide pas : l'entraînement monte à 0,852 et la validation ne progresse plus.
- Comme son corps est gelé, une part de sous-apprentissage reste possible : les caractéristiques
  d'ImageNet ne sont peut-être pas adaptées à l'IRM.

### 7.4 Choix du modèle final

Le modèle retenu est **`e2_resnet18_frozen`**, qui a le meilleur macro-F1 de validation (0,349). C'est le
critère fixé avant l'entraînement. Le choix a été écrit dans `docs/decisions.md` avant toute
utilisation du test.

La meilleure époque et le meilleur des 6 modèles ont été choisis sur les mêmes 7 patientes. Le score de
0,349 est donc probablement optimiste.

### 7.5 Test final

Trois modèles ont été évalués une seule fois sur le test : e1, e2 et e3c (la meilleure expérience de
l'approche 3 en validation). e2_all_images, e3a et e3b n'ont pas de résultat de test.

| Expérience | Accuracy val. | Accuracy test | Macro-F1 val. | Macro-F1 test | Weighted-F1 val. | Weighted-F1 test | Macro-F1 par cas val. | Macro-F1 par cas test |
|---|---|---|---|---|---|---|---|---|
| e1_cnn_scratch | 0,439 | 0,147 | 0,273 | 0,131 | 0,335 | 0,096 | 0,208 | 0,183 |
| **e2_resnet18_frozen** | 0,349 | 0,159 | 0,349 | 0,099 | 0,327 | 0,094 | 0,454 | 0,115 |
| e3c_augment | 0,289 | 0,135 | 0,264 | 0,135 | 0,267 | 0,113 | 0,359 | 0,222 |
| Toujours ACR5 | 0,337 | 0,197 | 0,126 | 0,082 | - | - | - | - |
| Hasard | 0,250 | 0,250 | 0,246 | 0,237 | 0,253 | 0,263 | 0,229 | 0,229 |
| *Images (patientes)* | 433 (7) | 497 (7) | 433 (7) | 497 (7) | 433 (7) | 497 (7) | 12 cas (7) | 12 cas (7) |

F1 par classe :

| Expérience | ACR2 val. | ACR2 test | ACR3 val. | ACR3 test | ACR4 val. | ACR4 test | ACR5 val. | ACR5 test |
|---|---|---|---|---|---|---|---|---|
| e1_cnn_scratch | 0,53 | 0,18 | 0,00 | 0,02 | 0,00 | 0,00 | 0,56 | 0,33 |
| **e2_resnet18_frozen** | 0,48 | 0,03 | 0,33 | 0,29 | 0,46 | 0,08 | 0,12 | 0,00 |
| e3c_augment | 0,64 | 0,35 | 0,14 | 0,11 | 0,20 | 0,08 | 0,07 | 0,00 |
| *Images* | 119 | 77 | 84 | 91 | 84 | 231 | 146 | 98 |

Précision / rappel par classe sur le test :

| Expérience | ACR2 | ACR3 | ACR4 | ACR5 |
|---|---|---|---|---|
| e1_cnn_scratch | 0,11 / 0,53 | 0,04 / 0,01 | 0,00 / 0,00 | 0,34 / 0,32 |
| **e2_resnet18_frozen** | 0,03 / 0,03 | 0,18 / 0,71 | 0,16 / 0,05 | 0,00 / 0,00 |
| e3c_augment | 0,30 / 0,42 | 0,07 / 0,25 | 0,21 / 0,05 | 0,00 / 0,00 |

![Figure 10 : Matrice de confusion du modèle final sur la validation (433 images, 7 patientes)](../outputs/figures/real/cm_e2_resnet18_frozen_val.png)

![Figure 11 : Matrice de confusion du modèle final sur le test (497 images, 7 patientes)](../outputs/figures/real/cm_e2_resnet18_frozen_test.png)

![Figure 12 : Matrice de confusion de e1_cnn_scratch sur le test](../outputs/figures/real/cm_e1_cnn_scratch_test.png)

![Figure 13 : Matrice de confusion de e3c_augment sur le test](../outputs/figures/real/cm_e3c_augment_test.png)

**Le modèle final ne généralise pas.** Son macro-F1 passe de 0,349 en validation à 0,099 sur le test. C'est
moins que le hasard (0,237) et à peine plus que la classe majoritaire (0,082). Les deux autres modèles
testés sont aussi sous le hasard. **Aucun ne peut servir à un diagnostic, même comme aide.**

**Pourquoi moins que le hasard ?** Le modèle prédit ACR3 pour 362 images sur 497 (73 %). Un modèle qui
répond presque toujours la même classe a un F1 proche de 0 sur les autres, donc un macro-F1 bas. Prédire
toujours ACR3 donnerait 0,077. Cela ne veut pas dire que le modèle a appris « l'inverse » de la réalité.

**Pourquoi garder e2 alors que e3c a un meilleur score de test (0,135 contre 0,099) ?**
- La règle était fixée avant : choisir sur la validation. Changer après avoir vu le test reviendrait à
  utiliser le test pour choisir le modèle. Il ne resterait alors aucune donnée indépendante pour le juger.
- L'écart est petit (0,037), avec une seule graine et 7 patientes. Il ne prouve pas que e3c est meilleur.
  Les écarts sont calculés avant arrondi.
- e3c est lui aussi sous le hasard : il ne serait pas plus utilisable.

**Ce n'est probablement pas un bug.** Ces vérifications ont été faites :
- la classe du nom correspond au dossier pour toutes les images sélectionnées ;
- avec le même code d'évaluation, e2 obtient une accuracy de 0,707 sur ses images d'entraînement ;
- chaque architecture peut apprendre parfaitement 20 images ;
- l'application donne les mêmes scores que `evaluate.py`.

### 7.6 Analyse des classes et des confusions (modèle final)

**Meilleures et plus faibles classes :**
- **Validation :** les meilleures sont ACR2 (F1 de 0,48) et ACR4 (0,46). La plus faible est ACR5 (0,12).
- **Test :** la meilleure est ACR3 (0,29), la plus faible est ACR5 (0,00 : aucune image reconnue sur 98).
- Le score d'ACR3 est trompeur. Sa précision (0,18) est égale à la part des images ACR3 dans le test
  (91 sur 497, soit 18 %). Prédire toujours ACR3 donnerait même un F1 un peu plus haut (0,31). Le modèle
  ne reconnaît donc pas vraiment ACR3 : il la prédit presque partout.
- Le classement des classes change entre la validation et le test, et d'un modèle à l'autre. Sur le test,
  la meilleure classe est ACR5 pour e1 (0,33) et ACR2 pour e3c (0,35). On ne peut donc pas dire qu'une
  classe est plus facile qu'une autre.

**Confusions voisines ou graves :**

| Type d'erreur | Validation (282 erreurs) | Test (418 erreurs) |
|---|---|---|
| Une catégorie d'écart (ACR3 / ACR4 par exemple) | 137 (49 %) | 350 (84 %) |
| Deux catégories d'écart (ACR5 prédit ACR3) | 133 (47 %) | 56 (13 %) |
| Trois catégories d'écart (ACR5 / ACR2) | 12 (4 %) | 12 (3 %) |

- Sur le test, la confusion principale est ACR4 prédit ACR3 (197 images sur 231), puis ACR2 prédit ACR3
  (70 sur 77) et ACR5 prédit ACR4 (56 sur 98).
- La plupart des erreurs de test sont voisines, mais ce n'est **pas** un signe que le modèle comprend
  l'ordre des catégories. ACR3 est voisine d'ACR2 et d'ACR4 : la prédire presque toujours produit
  automatiquement des erreurs voisines.
- **Erreurs les plus graves :** 12 images ACR5 sur 98 sont prédites ACR2, donc une image très suspecte est
  classée bénigne.
- Une erreur d'une seule catégorie peut aussi être grave : ACR3 est « probablement bénin » et ACR4
  « suspect ». Au total, **260 des 329 images ACR4 et ACR5 du test (79 %) sont prédites ACR2 ou ACR3**, contre
  139 sur 230 (60 %) en validation. En pratique, ce serait dangereux.

**Résultats par cas :**

| Vraie classe | Validation : cas corrects | Test : cas corrects |
|---|---|---|
| ACR2 | 2 sur 4 | 0 sur 3 |
| ACR3 | 2 sur 3 | 3 sur 4 |
| ACR4 | 2 sur 3 | 0 sur 3 |
| ACR5 | 0 sur 2 | 0 sur 2 |
| **Total** | **6 sur 12** | **3 sur 12** |

- Sur le test, le modèle prédit ACR3 pour 9 cas sur 12. Les 3 cas corrects sont tous ACR3.
- Faire la moyenne des images d'un cas n'améliore donc pas le résultat.
- Avec 12 cas seulement, le hasard donne un macro-F1 par cas entre 0 et 0,50 dans 95 % des tirages. Même
  le 0,454 de validation est dans cet intervalle : ces scores par cas ne prouvent rien.
- Le regroupement utilise la vraie classe pour séparer les deux seins d'une patiente. C'est possible pour
  une évaluation, mais pas dans une utilisation réelle, où il faudrait regrouper par sein.

**Influence du déséquilibre :**
- Dans les données complètes, ACR3 a le plus d'images. Après la sélection, c'est ACR5 (504 images
  d'entraînement contre 273 pour ACR2, soit un rapport de 1,8).
- Pourtant ACR5 est la classe la moins bien reconnue par e2. Avoir beaucoup d'images ne suffit donc pas.
- Le déséquilibre important est peut-être celui des **patientes** : ACR5 n'en a que 5 à l'entraînement, et une
  seule fournit 189 de ses 504 images. ACR3 en a 13.
- La perte pondérée (e3b) n'a pas aidé. Elle compte les images, pas les patientes.

### 7.7 Effet de chaque expérience

Les écarts portent sur le macro-F1 de validation. Les écarts sont calculés avant arrondi.

| Comparaison | Question | Écart | Lecture |
|---|---|---|---|
| e2 contre e1 | Le transfer learning aide-t-il ? | +0,076 | Oui en validation, mais pas sur le test (0,099 contre 0,131) |
| e2_all_images contre e2 | Faut-il garder toutes les coupes ? | -0,064 | 4,4 fois plus d'images n'ont pas aidé |
| e3a contre e2 | Faut-il dégeler `layer4` ? | -0,106 | N'a pas aidé : sur-apprentissage plus fort |
| e3b contre e3a | Faut-il pondérer la perte ? | -0,028 | N'a pas aidé, écart petit |
| e3c contre e3a | Augmentation forte et weight decay ? | +0,021 | Écart trop petit pour parler d'amélioration, toujours sous e2 |

- **L'approche 3 n'a pas amélioré l'approche 2.** C'est un résultat valable : avec si peu de patientes, rendre
  plus de couches entraînables a surtout permis de mieux mémoriser l'entraînement.
- e3c change deux choses à la fois (augmentation et weight decay). On ne peut pas séparer leurs effets.
- Chaque expérience a été lancée avec **une seule graine** et validée sur **7 patientes**. Ces écarts donnent
  une direction, pas une preuve. Le classement e2 puis e1 puis e3c de la validation n'est d'ailleurs pas
  confirmé sur le test.

### 7.8 Causes possibles de l'échec

Ce sont des **hypothèses**. Aucune n'a été prouvée par une expérience.

1. **Trop peu de patientes.** Avec 22 patientes d'entraînement, le modèle reconnaît peut-être des détails
   propres à chaque patiente plutôt que la catégorie ACR.
2. **Peu de lésions nettes.** Sur les 352 coupes sélectionnées, seules 73 ont une lésion nette. 179 sont
   incertaines et 100 ont été ajoutées par le score de rehaussement. Beaucoup d'images ne montrent
   peut-être rien qui corresponde à leur catégorie.
3. **Des coupes différentes d'un ensemble à l'autre.** Pour ACR5, 32 coupes sur 72 ont une lésion nette à
   l'entraînement, contre 1 sur 14 dans le test. Pour ACR4, c'est 0 sur 12 en validation et 14 sur 33
   dans le test. Le modèle a peut-être appris « lésion bien visible » au lieu de « ACR5 ».
4. **Une sélection faite par un étudiant.** Un radiologue aurait peut-être choisi d'autres coupes.
5. **Le poids d'une seule patiente.** Une patiente fournit 175 des 231 images ACR4 du test. Si le modèle se
   trompe sur elle, tout le score d'ACR4 baisse.
6. **Un choix fait sur 7 patientes.** e2 est le meilleur de 6 modèles sur seulement 7 patientes de validation.
   Il a peut-être été en partie choisi par chance.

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

**Exemples.** Les figures 14 (test : 4 images correctes, 4 erreurs) et 15 (validation : 7 correctes,
4 erreurs) montrent chaque image prétraitée (texte masqué) au-dessus de sa carte.
L'étudiant les a décrites à l'œil. Il s'agit d'une lecture d'étudiant, pas d'un avis médical : les
zones rouges ne sont **pas une localisation de lésion validée médicalement**.

[Figure 14 (privée) : Grad-CAM du modèle final sur le test. Titre noir : prédiction correcte, titre rouge : erreur](../outputs/private/real/gradcam_e2_resnet18_frozen_test.png)

[Figure 15 (privée) : Grad-CAM du modèle final sur la validation. Titre noir : prédiction correcte, titre rouge : erreur](../outputs/private/real/gradcam_e2_resnet18_frozen_val.png)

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
n'est correcte, et les 2 seules images ACR2 correctes ne sont pas affichées. Sur la
validation, une seule image ACR5 correcte est affichée. Les autres classes ont 2 exemples corrects.

**Limites de Grad-CAM :**
- La carte n'est **pas une localisation de lésion validée médicalement**.
- Sa résolution est faible (7 x 7 pour ResNet18).
- Les gradients sont moyennés en un poids par carte. Une zone peut donc apparaître sur la carte
  sans avoir réellement contribué au score.
- Chaque carte est mise à l'échelle de son propre maximum. Une zone rouge apparaît donc même quand
  l'indice est faible.
- Une carte plausible ne prouve pas que le modèle a raisonné comme un radiologue.
- La lecture porte sur 19 images seulement, faite par une seule personne qui connaissait la vraie classe et
  la prédiction (elles sont écrites sur la figure).

**Analyse des erreurs.** Les erreurs sont comptées et classées par gravité dans la section 7.6. Grad-CAM ne
donne pas d'explication claire de ces erreurs, puisque les cartes correctes et fausses se ressemblent.

## 9. Présentation de l'application

Application **Streamlit** (`streamlit run app.py`). Elle permet de :
1. charger une image IRM (JPEG ou PNG) ;
2. afficher l'image originale et, à côté, l'image prétraitée (224 x 224) ;
3. obtenir la classe ACR prédite et les **scores des 4 catégories** (diagramme en barres) ;
4. voir la **carte Grad-CAM** superposée à l'image.

Choix :
- Le modèle est chargé **une seule fois** (cache) et n'est jamais réentraîné.
- Le prétraitement est le **même** que pour l'entraînement : un test vérifie que l'application
  donne les mêmes scores que `evaluate.py`, à 1e-5 près, sur des images synthétiques.
- Un fichier invalide affiche un message d'erreur clair. Les images envoyées restent en mémoire et
  ne sont jamais enregistrées.
- Messages permanents :
  - « Prototype académique. Non destiné au diagnostic médical. » ;
  - le modèle attend une phase après injection et un seul sein par image ;
  - un avertissement rouge si le modèle chargé a été entraîné sur des images synthétiques.

La figure 16 montre l'application avec le modèle final. L'image a été tirée au hasard dans la validation.
Le modèle **se trompe** sur cet exemple : il prédit ACR4 alors que la vraie classe est ACR5.

[Figure 16 (privée) : Application avec le modèle final, sur une image de validation tirée au hasard (vraie classe ACR5, prédiction ACR4) (capture prise avant l'ajout de l'image originale)](../outputs/private/real/app.png)

L'application sert à montrer le fonctionnement du pipeline. Comme le modèle ne généralise pas
(section 7.5), ses prédictions n'ont **aucune valeur médicale**.

## 10. Difficultés, limites et perspectives

### 10.1 Limites

- **Le modèle ne généralise pas** : macro-F1 de 0,099 sur le test, sous le hasard (0,237).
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
- Une seule graine par expérience et un seul découpage des patientes : la variation des scores n'est pas
  mesurée.
- La vérification des raccourcis a utilisé toutes les patientes, y compris celles du test (section 3.2).
- Grad-CAM : voir section 8.

### 10.2 Difficultés rencontrées

- **Comprendre les données.** Une même patiente peut être dans deux classes, une par sein (22 patientes sur 36).
  Il a fallu la garder dans un seul ensemble.
- **Découper avec peu de patientes.** `StratifiedGroupKFold` laissait une seule patiente ACR4 en validation
  ou en test. Il a été remplacé par un tirage par patiente avec un minimum de 2 patientes par classe.
- **Trouver les coupes utiles.** Il a fallu regarder 1612 coupes sans être radiologue. 179 sont restées
  incertaines.
- **Voir les raccourcis.** Les statistiques globales n'avaient rien montré. C'est en regardant les images que
  le texte et le côté du sein ont été repérés.
- **Protéger les données.** Les images réelles ne devaient pas être publiées.
  Les scripts n'affichent que des nombres, et les figures avec IRM restent hors de GitHub.
- **Accepter un mauvais résultat.** Le test a été utilisé une seule fois, et rien n'a été modifié ensuite pour
  améliorer le score.

### 10.3 Perspectives

- **Plus de patientes**, surtout ACR4 et ACR5. C'est sans doute le besoin principal.
- **Annotation par un radiologue** des coupes qui montrent la lésion.
- **Validation croisée par patiente avec plusieurs graines**, pour mesurer la variation des scores au lieu de
  dépendre de 7 patientes.
- **Plusieurs phases dans les canaux** de l'image, comme dans [1], pour que le modèle voie la prise de contraste.
- **Commencer par une tâche plus simple**, par exemple ACR2-3 contre ACR4-5, puis revenir aux 4 classes.
- **Une perte qui tient compte de la gravité**, pour pénaliser plus une erreur ACR5 → ACR2 qu'une erreur voisine.
- **Validation sur un autre centre**, si un modèle réussit d'abord sur nos propres patientes de test.

Ces idées devraient être évaluées sur de **nouvelles patientes** : le test actuel a déjà été utilisé.

### 10.4 Utilisation d'outils d'IA

Claude Code (Anthropic) a été utilisé comme assistant pour :
- écrire et tester une grande partie du code ;
- lancer les scripts ;
- rédiger et structurer ce rapport, y compris des propositions d'analyse à partir des résultats enregistrés.

Claude (chat) a aussi été utilisé pour vérifier les comptes rendus d'avancement et préparer les instructions
données à Claude Code.

L'étudiant a :
- examiné à la main les 1612 coupes ;
- repéré les deux raccourcis sur les images ;
- décrit les cartes Grad-CAM ;
- relu et validé les choix.

Les images réelles n'ont pas été montrées à Claude Code : il n'a lu que des nombres et des graphiques sans
IRM. L'étudiant reste responsable de la compréhension et de la justification du code remis.

## 11. Conclusion et références

### Conclusion

Ce projet a construit un pipeline complet pour classer des images IRM mammaires en ACR2, ACR3, ACR4 et
ACR5 : préparation des données, trois approches, évaluation, Grad-CAM et application.

**Le résultat principal est négatif.** Le modèle final, un ResNet18 gelé, obtient un macro-F1 de 0,349 en
validation, mais 0,099 sur 7 nouvelles patientes, moins que le hasard (0,237). Il ne reconnaît aucune image
ACR5 du test. **Il ne généralise pas et n'est pas utilisable pour le diagnostic.**

Le fine-tuning, la perte pondérée et l'augmentation plus forte n'ont pas dépassé le modèle gelé. Les causes les
plus probables sont le petit nombre de patientes et le manque de lésions nettes, mais ce sont des hypothèses.

Le projet montre surtout l'importance de la méthode :
- séparer les données par patiente ;
- chercher les raccourcis avant d'entraîner ;
- choisir le modèle sur la validation et n'utiliser le test qu'une fois.

Sans ces précautions, un score plus élevé mais trompeur aurait pu être présenté.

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

- **PyTorch** et **torchvision** : licence BSD-3-Clause (le paquet PyTorch contient aussi des composants sous
  Apache-2.0, MIT, BSD-2-Clause et BSL-1.0).
- **Poids ResNet18 `IMAGENET1K_V1`**, fournis par torchvision et entraînés sur ImageNet. Torchvision précise que
  les modèles pré-entraînés peuvent avoir leurs propres conditions, liées au jeu de données d'entraînement.
  Ils sont utilisés ici uniquement dans un cadre pédagogique. Architecture : He K. et al., Deep Residual
  Learning for Image Recognition, CVPR 2016.
- Grad-CAM : Selvaraju R.R. et al., Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization, ICCV 2017.
- **scikit-learn, NumPy, pandas, SciPy** : BSD-3-Clause.
- **Matplotlib** : licence Matplotlib, de type PSF. **Pillow** : MIT-CMU.
- **MLflow, Streamlit** : Apache-2.0.
- **PyYAML, pytest, python-docx** : MIT.

Les licences ont été vérifiées dans les métadonnées des paquets installés. Les données IRM ont été fournies par
l'enseignante, pour ce projet uniquement.
