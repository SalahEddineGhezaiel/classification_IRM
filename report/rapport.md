# Classification automatique des images IRM mammaires (ACR2 à ACR5) par Deep Learning

## 2. État de l'art et synthèse bibliographique

Les quatre références indicatives du cahier des charges ont été recherchées. Trois ont été lues
en texte intégral sur PubMed Central (19 décembre 2026). La quatrième n'a pas pu être ouverte
(voir 2.4) : elle n'est donc pas résumée.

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

### 2.2 Revue de la littérature

**[3] Adam et al., 2023 (Breast Cancer Research).** Revue systématique (méthode PRISMA) de
18 études de deep learning en IRM mammaire. Le résumé donne une recherche de 2015 à 2022 et la
section Méthodes de 2017 à 2022.

Tâches : surtout la classification bénin / malin et la détection sur IRM dynamique. Dans la partie
lue, aucune étude ne porte sur une classification BI-RADS ou multiclasse.

Architectures :
- des CNN dans toutes les études (AlexNet, ResNet18/50, DenseNet 3D, InceptionResNetV2,
  RetinaNet, Mask R-CNN) ;
- le transfer learning aide : un AlexNet pré-entraîné atteint une AUC de 0,76, contre 0,68
  entraîné à partir de zéro (Marrone et al.).

Données : presque toujours **privées et mono-centriques**, de 42 à 690 patientes selon les études.

Résultats : AUC entre 0,80 et 0,93 environ ; certaines études annoncent une accuracy de 0,96 à
0,98.

Limites citées :
- petite taille des jeux de données ;
- risque de sur-apprentissage quand certaines classes sont rares ;
- peu de validation sur des données indépendantes ;
- besoins de mémoire des modèles 3D.

Une étude montre aussi la sensibilité à la quantité de données : l'AUC passe de 0,88 à 0,83
quand on n'utilise que la moitié des données d'entraînement (Truhn et al.).

### 2.3 Classification multiclasse ACR / BI-RADS

Notre tâche (4 catégories ACR2 à ACR5) est **multiclasse et ordonnée**. Elle est plus difficile
que la classification bénin / malin. Les trois articles lus traitent tous de la classification
binaire :
- [1] cite la BI-RADS uniquement comme référence radiologique (AUC 0,92). Les auteurs précisent
  qu'elle est ordinale et pas directement comparable.
- [3] ne mentionne pas d'étude BI-RADS dans la partie lue.

La seule référence multiclasse du cahier des charges est l'article [4]. Il n'a pas pu être lu.
Nos résultats ne sont donc pas directement comparables aux AUC binaires ci-dessus.

### 2.4 Article non consulté

**[4] « Development and External Validation of a Deep Learning-Based BI-RADS Prediction Model
for Breast MRI »** (PubMed 42804814). La page PubMed affiche une vérification anti-robot
(reCAPTCHA) qui n'a pas été franchie. Cet article n'est donc pas résumé ici. [À COMPLÉTER si
l'article est consulté.]

### 2.5 Synthèse comparative

| | [1] Whitney 2019 | [2] Bakay 2026 | [3] Adam 2023 (revue) | Notre projet |
|---|---|---|---|---|
| Problème | Bénin / malin | Bénin / malin | Surtout bénin / malin, détection | **ACR2 / 3 / 4 / 5** |
| Architecture | Radiomique + SVM, VGG19 (extraction et fine-tuning), fusion | VGG16 + MobileNetV2 concaténés | CNN 2D/3D, ResNet, DenseNet, transfer learning | CNN simple, ResNet18 gelé, fine-tuning de `layer4` |
| Données | 1990 lésions, 3 T, mono-centre | 88 patientes, 8904 coupes | 42 à 690 patientes, surtout privées | 36 patientes, 58 cas, 12494 images |
| Validation | Test temporel (année 2017) | Hold-out + validation croisée 5 plis, par patiente | Variable | Par patiente 60/20/20, test utilisé une seule fois |
| Métriques | AUC (IC 95 %), sensibilité, spécificité | Accuracy, F1, AUC, DeLong, McNemar | AUC, accuracy | Macro-F1, F1 par classe, matrice de confusion, résultat par cas |
| Résultat | AUC 0,85 à 0,91 | Accuracy 97,8 %, AUC 0,998 | AUC 0,80 à 0,93 | [À COMPLÉTER] |
| Apport | Fusion radiomique + deep, phases en canaux | Fusion de deux backbones, Grad-CAM | Vue d'ensemble, limites | Tâche multiclasse ACR, sélection des coupes avec lésion |
| Limites | Lésion localisée à la main, binaire | Peu de patientes, gain non significatif, pas de test externe | Données petites et privées, peu de validation externe | Très peu de patientes, sélection par un étudiant |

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

### Références

1. Whitney HM, Li H, Ji Y, Liu P, Giger ML. Comparison of Breast MRI Tumor Classification Using
   Human-Engineered Radiomics, Transfer Learning From Deep Convolutional Neural Networks, and
   Fusion Methods. *Proc IEEE*. 2019;108(1):163-177. doi:10.1109/JPROC.2019.2950187
2. Bakay MS. A hybrid deep learning framework for accurate breast cancer classification using MRI
   images. *BMC Med Inform Decis Mak*. 2026;26:262. doi:10.1186/s12911-026-03557-3
3. Adam R, Dell'Aquila K, Hodges L, Maldjian T, Duong TQ. Deep learning applications to breast
   cancer detection by magnetic resonance imaging: a literature review. *Breast Cancer Res*.
   2023;25:87. doi:10.1186/s13058-023-01687-4
4. Development and External Validation of a Deep Learning-Based BI-RADS Prediction Model for
   Breast MRI. PubMed 42804814. (Non consulté.)
