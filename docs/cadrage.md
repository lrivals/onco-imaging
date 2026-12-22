# Cadrage

Synthèse du cadrage de départ (22/12/2026). Tout ce qui suit est une intention, rien n'est encore mesuré.

## Objectif et limites

Plateforme modulaire d'analyse oncologique :

1. détecter les lésions suspectes ;
2. les localiser ;
3. les segmenter ;
4. extraire des caractéristiques morphologiques et radiologiques (taille, volume, forme, nombre, localisation) ;
5. caractériser les tumeurs quand les annotations le permettent ;
6. prédire T, N, M et le stade global quand les données nécessaires existent ;
7. donner chaque prédiction avec une probabilité calibrée et une incertitude.

Deux niveaux de prédiction, à ne pas confondre :

- **A, analyse radiologique** : ce que l'image montre (taille, volume, morphologie, atteinte des tissus voisins).
- **B, stadification clinique** : T, N, M et stade. L'image seule ne suffit pas : il faut des examens couvrant les
  régions concernées, des données cliniques et souvent l'anatomopathologie.

Précautions :

- Pas de classifieur I à IV commun à tous les cancers : un stade III du poumon n'a pas la définition d'un stade III du
  sein. Têtes TNM propres à chaque cancer et règles de stadification de la version de classification utilisée.
- Distinguer stade clinique préthérapeutique, stade anatomopathologique après chirurgie et stades après traitement :
  ce ne sont pas des cibles interchangeables.
- Prédire une métastase ganglionnaire n'équivaut pas à prédire N.
- Un label de segmentation n'est pas un label de stade : audit des données cliniques avant la phase 4.
- La fusion multimodale n'a de sens que sur des données d'un même patient.
- Une carte Grad-CAM ne prouve pas que le modèle utilise les bons critères médicaux.

## Architecture visée

Multi-task learning + transfer learning + encodeurs propres à chaque modalité.

| Module | Architecture | Rôle |
|---|---|---|
| Encodeur IRM | 3D ResNet / Swin UNETR | volumes |
| Encodeur CT | 3D ResNet | volumes |
| Encodeur histologie | UNI / Virchow ou ResNet | tissus (patchs de lames entières) |
| Encodeur mammographie | EfficientNet / ViT | 2D |
| Fusion | Transformer / cross-attention | images, embeddings, métadonnées cliniques |
| Segmentation | nnU-Net / U-Net | masques tumoraux |
| Détection | RetinaNet / Faster R-CNN | localisation |
| Stadification | MLP / Transformer | T, N, M, stade |
| Fiabilité | Grad-CAM, calibration, OOD, contrôle qualité | confiance, refus |

Perte multitâche de la stadification : L = λT·LT + λN·LN + λM·LM + λS·LS.

Au début, la boîte englobante se tire du masque de segmentation : pas de modèle de détection séparé tant que ce n'est
pas nécessaire.

## Jeux de données

Licences, accès et annotations à vérifier avant tout téléchargement.

| Jeu | Cancer | Modalité | Tâche | Priorité |
|---|---|---|---|---|
| [BraTS](https://www.med.upenn.edu/cbica/brats/) | gliomes | IRM T1, T1ce, T2, FLAIR | segmentation | haute |
| [Medical Segmentation Decathlon](https://medicaldecathlon.com/) ([AWS](https://registry.opendata.aws/msd/)) | foie, poumon, pancréas, prostate, cerveau, côlon | CT, IRM | segmentation | haute |
| [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) ([pylidc](https://pylidc.github.io/)) | nodules pulmonaires | CT thoracique, 1 010 sujets | détection, segmentation, caractérisation | moyenne |
| Duke-Breast-Cancer-MRI ([TCIA](https://www.cancerimagingarchive.net/)) | sein | IRM dynamique | segmentation, classification | basse |
| [CAMELYON16](https://camelyon16.grand-challenge.org/) | métastases ganglionnaires du sein | lames entières | détection, localisation | moyenne |
| CPTAC ([TCIA](https://www.cancerimagingarchive.net/browse-data/)) | plusieurs | CT, IRM, PET, histologie + clinique | fusion, stadification | phase 3-4 |

## Prétraitement

- CT : garder les unités Hounsfield, fenêtrage propre à l'organe.
- IRM : normalisation par volume ou par région.
- Histologie : normalisation des couleurs, extraction de patchs.
- Commun : lecture DICOM/NIfTI, orientation (RAS), espacement des voxels harmonisé, patchs, augmentations qui
  gardent l'alignement image/masque.

Outils : PyTorch, MONAI, TorchIO, SimpleITK, NiBabel, OpenCV, Albumentations, scikit-learn, MLflow ou TensorBoard.

## Phases

| Phase | Contenu | Livrable |
|---|---|---|
| 1. Données (sem. 1-2) | télécharger BraTS, MSD, LIDC ; scripts de conversion ; splits par patient ; distributions | pipeline de données reproductible |
| 2. Segmentation et détection (sem. 3-5) | 3D U-Net, nnU-Net, détection des nodules, visualisation | premiers modèles spécialisés |
| 3. Généralisation (sem. 6-8) | transfert, encodeur partagé, adaptateurs par modalité | architecture généraliste expérimentale |
| 4. Multimodalité et TNM (sem. 9-11) | données cliniques, fusion, têtes TNM | premier prototype de stadification |
| 5. Évaluation (sem. 12) | validation externe, ablations, analyse d'erreurs, démonstrateur | rapport et prototype |

Le calendrier est celui d'un prototype intensif ; une stadification sérieuse sur plusieurs cancers prendra plus longtemps.

## Expériences

| Id | Modèle | Question |
|---|---|---|
| E1 | 3D U-Net | quelle baseline de segmentation ? |
| E2 | nnU-Net | quel gain avec une configuration spécialisée ? |
| E3 | Swin UNETR | les Transformers améliorent-ils la segmentation ? |
| E4 | encodeur préentraîné | quel gain du transfert ? |
| E5 | encodeur partagé | peut-on généraliser entre cancers ? |
| E6 | cross-attention | quel apport de la fusion multimodale ? |
| E7 | multitâche | prédire ensemble aide-t-il ? |
| E8 | TNM multimodal | les données cliniques améliorent-elles la stadification ? |

Ablations : sans données cliniques, sans PET, sans cross-attention, sans préentraînement, sans segmentation préalable.

## Métriques et validation

| Tâche | Métriques |
|---|---|
| Détection | mAP, sensibilité, précision |
| Segmentation | Dice, IoU, HD95 |
| Classification | sensibilité, spécificité, F1 macro, AUC |
| TNM, stade | F1 macro par composante, matrice de confusion |
| Calibration, incertitude | Brier, ECE, couverture sélective |

La sensibilité compte plus que l'exactitude : manquer des lésions n'est pas acceptable.
Découpage 70/15/15 **par patient** ; validation interne, externe (autre cohorte ou établissement), et entre
modalités seulement quand des annotations compatibles existent.

## Calcul

Machine personnelle + Google Colab. Ordres de grandeur en 3D : 8-12 Go de VRAM pour un 3D U-Net à petits patchs,
16-24 Go pour être à l'aise. Précision mixte, accumulation de gradient, patchs, gradient checkpointing,
CacheDataset/PersistentDataset, inférence par fenêtre glissante. Pas de Swin UNETR lourd avant d'avoir la baseline.

Entraînements longs sur Colab, avec le même montage qu'ECV (skill `drive-data-archives`) : chaque jeu de données est
archivé en un seul tar sur le Drive (`MyDrive/OncoImaging/data/`), envoyé et récupéré par rclone sur le PC, lu en une
fois depuis le Drive monté sur Colab puis extrait sur le disque local ; les sorties suivent le chemin du dépôt sous
`MyDrive/OncoImaging/runs/` et reviennent sur le PC. Le dossier Drive reste privé : les licences de BraTS et de TCIA
interdisent de redistribuer les données.

## Décisions à prendre

1. **Architecture générale** : modèles indépendants par cancer, encodeur partagé avec têtes spécialisées (recommandé),
   ou modèle multimodal généraliste.
2. **Priorité scientifique** : segmentation et détection d'abord puis TNM (recommandé), les trois en parallèle, ou
   fusion et stadification d'abord.
3. **Forme du développement** : projet Python modulaire avec notebooks et scripts, avec interface graphique, ou
   projet de recherche reproductible avec MLflow.
4. **Mémoire GPU disponible** sur la machine (fixe la taille des patchs et les modèles possibles).
