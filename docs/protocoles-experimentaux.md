# Protocoles expérimentaux

Plan du 23/12/2026, écrit avant toute mesure de modèle. Il fixe pour chaque expérience la question, les données sans
fuite, les métriques et le critère de succès ou d'arrêt. Rien n'est encore entraîné. Les chiffres de la littérature
viennent des articles cités ; ceux du projet viennent du fichier indiqué entre parenthèses.

Les choix déjà faits s'appliquent partout : un encodeur partagé avec une tête par cancer ; la segmentation et la
détection avant le TNM ; le code dans `src/onco` avec scripts, notebooks Colab, MLflow et configs YAML ; les
entraînements 3D sur Colab.

## 1. Ce que dit l'état de l'art pour ce projet

1. **À protocole égal, un U-Net bien réglé reste la référence.** Isensee et al., 2024, « nnU-Net Revisited »
   (arXiv:2404.09556), Table 1 : sur BraTS 2021 (1 251 cas, CV 5 plis), nnU-Net obtient un Dice moyen de 91,24 %
   et Swin UNETR 90,68 % ; sur LiTS (131 cas), 80,09 % contre 76,50 %. *Lacune : des comparaisons de Dice non
   reproductibles.* → P3.
2. **Les écarts publiés sont souvent plus petits que leur incertitude, et l'incertitude n'est pas donnée.**
   Hatamizadeh et al., 2022, « Swin UNETR » (arXiv:2201.01266), Table 2 : Dice moyen ET/WT/TC de 0,913 pour Swin
   UNETR et de 0,908 pour nnU-Net rejoué, en CV 5 plis sur BraTS 2021, sans écart-type ni test. Rainio et Klén,
   2025, revue systématique : les Dice de deux études ne se comparent pas directement. *Lacune : comparaisons non
   reproductibles.* → P1, P3 (graines, intervalles de confiance).
3. **La vérité terrain a un seul annotateur, et l'accord entre lecteurs borne ce qu'un écart veut dire.** Baid et
   al., 2021, « BraTS 2021 » (arXiv:2107.02314) : l'accord entre annotateurs ne peut pas être évalué. Antonelli et
   al., 2021, « The Medical Segmentation Decathlon » : un seul annotateur. Bilic et al., « LiTS » (arXiv:1901.04056,
   §4.3.1) : sur 15 CT réannotés, le Dice médian de la tumeur hépatique entre lecteurs est de 70,2 %. *Lacune :
   vérité terrain.* → P4, P5.
4. **La validation externe est rare.** Gao et al., 2025, revue sur les nodules pulmonaires (Eur. Radiol.) : 2
   études sur 9 (22 %) ont une validation externe. Bilic et al. : LiTS n'a pas testé de centre non vu. *Lacune :
   validation externe.* → P1, P2.
5. **Le Dice moyen par volume mesure mal les petites lésions.** Isensee et al., 2019, « nnU-Net » (arXiv:1904.08128)
   : la méthode a été conçue autour du Dice ; sur MSD Liver, la tumeur atteint un Dice de 0,637 en CV 5 plis
   (3d_fullres, Table F.6), loin du foie. Maier-Hein et al., 2022, « Metrics Reloaded » (arXiv:2206.01653) :
   le Dice seul ne convient pas aux petits objets. *Lacune : petites lésions et sensibilité par lésion.* → P1, P5.
6. **La calibration des segmentations 3D de tumeurs n'est presque jamais mesurée, mais des protocoles existent.**
   Ziaee et Ovens, 2026, revue : domaine « insufficiently standardized », surtout pour la calibration. Zenk et al.,
   2024 (arXiv:2406.03323) : un ensemble avec un score de confiance par Dice entre membres détecte le mieux les
   échecs. Sur BraTS 2019 décalé vers les LGG, l'AURC×100 vaut 10,5 contre 20,1 pour un réseau seul (5 plis). Kahl
   et al., 2024, « ValUES » (arXiv:2401.08501) : un protocole de validation de l'incertitude sous décalage. *Lacune
   : calibration.* → P2.
7. **Le transfert d'un encodeur 3D entre modalités n'est pas démontré.** Tang et al., 2021, préentraînement
   auto-supervisé de Swin UNETR (arXiv:2111.14791) : transférabilité insuffisante vers l'IRM. Zhou et al., 2019,
   « Models Genesis » (arXiv:1908.06912) : moins bon quand la distance entre domaines est grande. Wu et al., 2024,
   « VoCo » (arXiv:2410.09890) : préentraîné sur des CT, +4,42 % de DSC en moyenne sur 24 tâches d'organes et de
   tumeurs, sans détail par cancer. *Lacune :
   transfert entre cancers et modalités.* → P4, P6.
8. **Aucune étude du corpus ne prédit T, N, M et le stade ensemble à partir de volumes.** Le seul banc au niveau du
   patient est CAMELYON17 (Bandi et al., 2019) : pN seul, sur lames ; la meilleure équipe classe correctement 76
   patients sur 100. *Lacune : stadification TNM.* → pas de protocole avant l'audit des données cliniques (T40).
9. **Un score global cache des sous-groupes en échec.** Oakden-Rayner et al., 2019, « Hidden Stratification »
   (arXiv:1909.12475), montré sur des radiographies, pas sur des tumeurs. *Lacune : fiabilité.* → tous les
   protocoles rapportent par sous-groupe (centre, taille de tumeur, ET absent).
10. **Le coût de calcul n'est presque jamais rapporté.** nnU-Net vise 11 Go de mémoire GPU (Isensee et al., 2019) ;
    Isensee et al., 2018 (arXiv:1802.10508) : environ cinq jours d'entraînement par réseau. *Lacune : coût.* →
    chaque protocole consigne mémoire et temps.

## 2. Où en est le projet

**Fait et vérifié** (source : `docs/rapports/phase-1.md`, sauf mention) :

- Chaîne de données écrite et testée : environnement figé (torch 2.15.0, MONAI 1.6.2), téléchargements, conversion
  DICOM → NIfTI RAS, splits par patient, statistiques, archives Drive, gabarit Colab avec reprise. **53 tests
  passent** (relancé le 23/12, `.venv/bin/python -m pytest`).
- Données en local : **BraTS 1 251 cas** (copie BraTS 2023 GLI), **MSD Brain 484 cas annotés**, **MSD Liver 131**,
  MD5 vérifiés.
- Splits fixés (`data/splits/`) : msd_brain 339 / 73 / 72 ; msd_liver 92 / 20 / 19 ; lidc 708 / 151 / 151
  patients ; brats2021 608 / 131 / 130 patients et 382 cas (264 patients, centre 18) en `test_externe` (T19g, 23/12,
  `data/splits/brats2021.json`).
- Correspondance MSD Brain ↔ BraTS faite (T19g, [correspondance-msd-brats.md](correspondance-msd-brats.md)) :
  262 cas BraTS sont le même examen qu'un cas MSD, aucun au centre 18. MSD Brain compte plusieurs examens d'un même
  sujet, et 59 sujets sont répartis sur plusieurs ensembles de `msd_brain.csv` (fuite interne à MSD, laissée telle
  quelle par décision du 23/12 : MSD Brain ne sert seul à aucun protocole, voir décision 4).
- Essai réel du notebook (T19d) : MSD Brain, 4 cas par split, 1 epoch sur CPU en 87 s. Le Dice obtenu (0,011)
  ne mesure rien : seule la chaîne est vérifiée.
- Statistiques par jeu : `docs/stats/msd_brain.md`, `docs/stats/msd_liver.md`, `docs/stats/lidc.md`, et pour BraTS
  `data/stats/brats2021_cases.csv` (hors git) résumé par `scripts/dataset_figures.py`.

**Aucun résultat de modèle n'existe encore.** Aucun Dice du projet ne sert de référence.

**En cours ou à faire** :

- T19f, session Colab réelle : attend Léonard.
- Chargeur BraTS (L1), évaluation (L3), configuration et inférence (L4) faits le 23/12.
- Code de L7 et de L9 fait le 23/12, vérifié sur des cas synthétiques seulement :
  - L7 (nnU-Net, P3) : `onco.nnunet`, `scripts/nnunet_brats.py`, `notebooks/colab_nnunet.ipynb`. L'epoch sur Colab
    demandée par le critère de fin reste à faire.
  - L9 (FROC LIDC, P5) : `onco.froc`, `scripts/evaluate_lidc.py`. Aucune mesure réelle : les images LIDC manquent.

**Bloqué** :

- LIDC : 2 séries DICOM sur 1 018 ; le téléchargement (~128 Go) est à relancer par Léonard.
- Entraînements P1 à P3 : attendent une session Colab avec GPU. L'archive BraTS est sur le Drive depuis le 23/12.

## 3. Les données face aux questions

### Tableau

| Jeu | Usage prévu | État | Licence | Taille, classes, déséquilibre | Découpage, fuites | Écart avec la littérature |
|---|---|---|---|---|---|---|
| BraTS 2021 (copie BraTS 2023 GLI) | P1, P2, P3, P4 (source), P6 | en local et sur le Drive (23/12) | Synapse, CC BY-NC 4.0 : non commercial, remerciement et citations imposés | 1 251 cas, 4 séquences IRM, 240×240×155 à 1 mm, en **LPS** (MSD est en RAS). WT médiane 89,3 mL (1 voxel sur 100) ; TC absent dans 6 cas ; **ET absent dans 33 cas**, 1 voxel sur 496 (`chiffres.json` de `dataset_figures.py`) | split fixé 608/131/130 patients + 382 cas du centre 18 en `test_externe`, aligné sur MSD Brain pour 262 patients (T19g). **23 centres** : 511 cas au centre 1, 382 au centre 18, 4 au plus petit. **Le centre 18 n'a aucun cas dans une édition antérieure (2017-2020)**, donc aucun dans MSD Brain (`cas_anterieurs_par_site`) | littérature : CV 5 plis sur 1 251 cas, ou test caché du challenge ; ici, split fixe. Pas comparable au chiffre près |
| MSD Task01 BrainTumour | aucun usage seul, car c'est un sous-ensemble de BraTS | en local et sur le Drive | CC BY-SA 4.0 | 484 cas ; ET absent dans 12 ; labels **différents de BraTS** (1 œdème, 2 non rehaussé, 3 rehaussé) | split fixé 339/73/72. **Patients repris de BraTS 2016-2017** : fuite si l'on entraîne sur l'un et teste sur l'autre. **Plusieurs examens d'un même sujet**, 59 sujets sur plusieurs ensembles (T19g) | nnU-Net donne des Dice par label MSD (œdème, non rehaussé, rehaussé), pas par région WT/TC/ET |
| MSD Task03 Liver | P4 (cible), P6 | en local ; téléchargé directement sur Colab | CC BY-SA 4.0 | 131 cas CT, 74 à 987 coupes, coupe de 0,7 à 5 mm. **Tumeur absente dans 13 cas**, 1 voxel sur 4 345 en médiane (`docs/stats/msd_liver.md`) | split fixé 92/20/19. **Test de 19 patients** : intervalles larges. Ce sont les 131 cas d'entraînement de LiTS | nnU-Net : CV 5 plis sur 131 cas ; LiTS : test caché de 70 cas (les 70 cas MSD sans label) |
| LIDC-IDRI | P5 | **2 scanners sur 1 018** ; à télécharger par Léonard ; hors Colab (décision T19e) | CC BY 3.0 | 1 018 scans, 2 651 nodules ; diamètre médian 7,8 mm ; 135 scans sans nodule ; **29 % des nodules tracés par un seul lecteur** (`docs/stats/lidc.md`) | split fixé 708/151/151 patients ; **8 patients à deux scanners** gardés ensemble | les bancs dérivés (LUNA16, par exemple) filtrent nodules et lecteurs autrement : vérité terrain à fixer avant de comparer |
| CAMELYON16, CPTAC, Duke | phase 4 | rien de téléchargé | CC0 ; CC BY 4.0 ; CC BY-NC 4.0 | — | — | — |

### Ce que ces limites imposent

- **BraTS et MSD Brain ne se mélangent pas.** MSD Brain ne sert ni de test externe à un modèle BraTS ni l'inverse :
  la table de correspondance (T19g) aligne les splits, elle ne rend pas les jeux indépendants. Le centre 18, absent des éditions antérieures,
  peut tester l'un et l'autre sans fuite.
- **Le centre 18 peut servir de test externe réel.** C'est un seul centre avec une tumeur comparable aux autres
  (WT médiane 93,4 mL au centre 18, 76,3 mL au centre 1, 107,5 mL dans les 21 autres centres). Il ne contient que 4
  des 33 cas sans ET ; les petits centres en contiennent 28 sur 358. Un écart mesuré au centre 18 tiendra donc
  surtout au centre, moins au mélange des cas. Décidé le 23/12 : le centre 18 sert de test externe (décision 1).
- **Les cas sans tumeur (ET absent, tumeur hépatique absente) exigent une règle fixée d'avance** : si la vérité et
  la prédiction sont vides, Dice = 1 ; si une seule est vide, Dice = 0. Ces cas sont aussi rapportés à part.
- **Test MSD Liver de 19 patients** : aucune différence de moins de quelques points ne sera démontrable sur ce
  test. P4 compare donc ses variantes en CV par patient sur les 112 cas train+val, et garde les 19 cas pour une
  confirmation finale.
- **Orientation** : BraTS est en LPS et MSD en RAS. Toute comparaison de volumes (T19g) ou réutilisation d'encodeur
  réoriente d'abord en RAS (la boucle le fait déjà avec `Orientationd`).
- **CT** : les HU descendent jusqu'à −2 048 hors du champ de vue (`docs/stats/msd_liver.md`) : écrêtage obligatoire
  (fenêtre −100 à 250 HU pour le foie dans `configs/train_template.yaml`).
- **Préentraînement externe** : avant d'utiliser un encodeur public, lister les collections vues pendant son
  préentraînement. Ne pas l'utiliser si elles recouvrent LiTS ou BraTS.
- **Pas de TNM** : aucun jeu présent n'a de stade. La stadification attend l'audit T40.

## 4. Protocoles expérimentaux

Classés par rapport intérêt/coût, en tenant compte des dépendances. Règles communes :

- **découpage par patient**, test jamais vu avant la mesure finale. Les hyperparamètres se règlent sur la
  validation seule ;
- **intervalles de confiance à 95 %** par bootstrap apparié sur les cas (2 000 tirages). Une différence n'est
  « démontrée » que si son intervalle exclut 0 ;
- **régions BraTS** WT, TC, ET, ainsi que le Dice moyen des trois. HD95 en mm ;
- **sensibilité par lésion** : une lésion de la vérité est une composante connexe 3D (connexité 26) d'au moins
  10 voxels. Elle est détectée si la prédiction couvre au moins 10 % de son volume. Une composante prédite qui ne
  touche aucune lésion est un faux positif. Sensibilité rapportée par classe de volume (< 1 mL, 1-10 mL, > 10 mL) ;
- **coût** : mémoire GPU maximale, temps par epoch et temps total, consignés dans MLflow ;
- les critères ci-dessous sont **fixés avant la mesure** et ne se modifient pas après coup. Un changement se note
  comme un écart au protocole.

### P1 — Segmenteur BraTS de référence, testé en interne et sur un centre non vu

- **Question** : un 3D U-Net MONAI (gabarit du projet) entraîné sur BraTS perd-il en Dice et en sensibilité par
  lésion sur un centre jamais vu ?
- **Hypothèse** : la perte de Dice WT est inférieure à 0,03. La perte est plus forte sur ET et sur les lésions de
  moins de 1 mL.
- **Lacunes** : validation externe ; petites lésions ; comparaisons sans incertitude.
- **Jeux et découpage** : BraTS, centre 18 (382 cas) mis entièrement de côté comme `test_externe`. Les 869 autres
  cas sont découpés en 70/15/15 par patient (608 / 131 / 130, `data/splits/brats2021.csv`), alignés sur
  `data/splits/msd_brain.csv` pour les 262 patients communs (T19g), et vérifiés par `splits.check_disjoint`.
- **Références** : nnU-Net 91,24 % de Dice moyen, BraTS 2021, CV 5 plis (Isensee et al., 2024, Table 1). nnU-Net
  0,908 et Swin UNETR 0,913 (Hatamizadeh et al., 2022, Table 2). **Non comparables au chiffre près** : même
  cohorte, mais CV sur 1 251 cas contre un split fixe sans le centre 18. Elles servent seulement de garde-fou.
- **Métriques** : Dice et HD95 par région ; sensibilité par lésion et faux positifs par volume ; écart interne
  moins externe avec son intervalle. Résultats par sous-groupe : ET absent, tercile de volume WT.
- **Critère de succès** : la chaîne est validée si le Dice moyen interne atteint au moins 0,85. La question est
  tranchée si l'intervalle de l'écart entre interne et externe fait moins de 0,04 de large.
- **Critère d'arrêt** : si le Dice moyen interne est sous 0,80, arrêt de tous les protocoles qui suivent et
  recherche d'un défaut (labels, orientation, normalisation). Ce seuil est un garde-fou, pas un résultat attendu.
- **Graines** : 3 (0, 1, 2), même split. Les 3 modèles servent aussi d'ensemble pour P2.
- **Coût estimé et lieu** : Colab GPU. Estimation non mesurée : 10 à 20 h GPU par graine pour des patchs de 128³,
  à corriger après 2 epochs mesurés. L'inférence sur le centre 18 est comptée dans P1.
- **Risques et biais** : le centre 18 peut différer aussi par le protocole d'annotation (pré-segmentation corrigée,
  Baid et al., 2021) ; l'écart mesuré ne s'attribue donc pas au seul scanner. Le centre 1 domine l'entraînement
  (511 cas sur 869). L'arrêt d'entraînement se choisit sur la validation, jamais sur le test externe.

### P2 — Calibration et refus d'un segmenteur BraTS, en interne et sur le centre 18

- **Question** : un ensemble de 3 modèles est-il mieux calibré qu'un modèle seul, et un score de refus garde-t-il sa
  valeur sur un centre non vu ?
- **Hypothèse** : l'ensemble réduit l'ECE. Le score « Dice moyen entre membres » donne une AURC plus basse que
  l'entropie moyenne, comme chez Zenk et al. (2024).
- **Lacune** : calibration et incertitude des segmentations tumorales 3D.
- **Jeux et découpage** : les modèles de P1 et leurs splits. La température (temperature scaling) et le seuil de
  refus s'ajustent sur la validation, puis sont figés avant le test interne et externe.
- **Références** : AURC×100 de 10,5 (ensemble + Dice entre membres) contre 20,1 (réseau seul + entropie) sur BraTS
  2019 décalé vers les LGG (Zenk et al., 2024). **Non comparable** : autre édition, autre décalage, 5 membres.
  ValUES (Kahl et al., 2024) pour le protocole.
- **Métriques** : ECE à 15 classes et score de Brier, calculés sur les voxels de la boîte englobante (vérité ∪
  prédiction, dilatée de 10 voxels), pour que le fond ne domine pas ; AURC (risque = 1 − Dice WT) ; Dice moyen
  des cas acceptés pour une couverture de 90 %. Chaque mesure sur trois variantes : modèle seul, modèle seul avec
  température, ensemble.
- **Critère de succès** : l'ensemble baisse l'ECE en interne et au centre 18, avec un intervalle qui exclut 0. Le
  seuil de refus fixé sur la validation garde une couverture d'au moins 85 % au centre 18.
- **Critère d'arrêt** : si le Dice entre membres dépasse 0,98 pour 95 % des cas, l'ensemble est trop peu divers
  pour conclure. On le note, sans entraîner plus de membres dans ce protocole.
- **Graines** : les 3 de P1. Bootstrap sur les cas.
- **Coût** : faible. L'inférence des 3 modèles est déjà faite dans P1 si les histogrammes de calibration sont
  accumulés pendant l'inférence, sans stocker les probabilités. Les stocker occuperait environ 110 Go (estimation :
  environ 510 cas de test × 3 modèles × 4 classes × 240×240×155 voxels en float16). Analyse sur CPU.
- **Risques** : l'ECE dépend de la région de calcul ; elle est fixée ci-dessus. Le centre 18 n'est qu'un décalage
  parmi d'autres.

### P3 — 3D U-Net MONAI contre nnU-Net, à protocole égal (E1, E2)

- **Question** : quel écart entre le gabarit MONAI et nnU-Net sur le même split BraTS ? Lequel sert de base aux
  protocoles P4 à P6 ?
- **Hypothèse** : nnU-Net dépasse le U-Net MONAI d'au moins 0,01 de Dice moyen (Isensee et al., 2024, Table 1 : à
  protocole égal, Swin UNETR reste sous nnU-Net, 90,68 % contre 91,24 % sur BraTS 2021).
- **Lacune** : comparaisons de Dice non reproductibles.
- **Jeux et découpage** : split de P1, fourni à nnU-Net comme `splits_final.json` (un pli : train contre val). Test
  interne et centre 18 évalués par le même code d'évaluation que P1.
- **Références** : voir P1. **Partiellement comparable** : même cohorte, même famille de métriques, split
  différent.
- **Métriques** : celles de P1, avec la différence appariée par cas.
- **Critère de succès** : si nnU-Net gagne au moins 0,01 de Dice moyen avec un intervalle qui exclut 0, il devient
  la base. Sinon, le U-Net MONAI reste la base, car il est plus simple à adapter à l'encodeur partagé.
- **Critère d'arrêt** : nnU-Net interne sous 0,88 de Dice moyen = défaut de conversion des données. Arrêt et
  correction avant de conclure.
- **Graines** : 3 pour chacun, nnU-Net compris : Colab payant (décision 3).
- **Coût** : élevé. Estimation non mesurée : 1 à 3 jours GPU par entraînement nnU-Net complet, en sessions Colab
  reprises (nnU-Net sait reprendre un entraînement). Une variante courte de nnU-Net (moins d'epochs) est permise
  si elle est annoncée avant la mesure.
- **Risques** : versions de nnU-Net et de torch à figer ensemble (torch reste en 2.15 pour MONAI) ; la
  normalisation de nnU-Net diffère de celle du gabarit.

### P4 — Transfert d'un encodeur IRM (BraTS) vers le CT (MSD Liver), selon la quantité de données (E4)

- **Question** : initialiser l'encodeur avec celui de BraTS aide-t-il la segmentation de la tumeur hépatique,
  surtout avec peu de cas ?
- **Hypothèse** : avec 25 % des cas d'entraînement, l'initialisation BraTS gagne au moins 0,02 de Dice tumeur par
  rapport à l'entraînement de zéro. Avec 100 %, le gain est nul ou faible, comme le préentraînement décrit par Tang
  et al. (2021) et Wu et al. (2024).
- **Lacunes** : transfert entre cancers et modalités ; modèles de fondation 3D en retard.
- **Jeux et découpage** : MSD Liver, CV 5 plis par patient sur les 112 cas train+val, fractions de 25, 50 et 100 %
  du pli d'entraînement. Test de 19 cas réservé à la confirmation finale du meilleur réglage. Encodeur source :
  meilleur modèle P1, première convolution 4 canaux → 1 canal (moyenne des poids).
- **Références** : nnU-Net, tumeur MSD Liver 0,637 en CV 5 plis (Isensee et al., 2019, Table F.6), **non
  comparable** (plis différents, aucun transfert). Accord entre lecteurs sur la tumeur LiTS : Dice médian 70,2 %
  sur 15 CT (Bilic et al.). Un écart bien plus petit que la variabilité entre lecteurs n'a pas de sens clinique.
  VoCo : +4,42 % de DSC (Wu et al., 2024), **non comparable** (préentraînement CT, moyenne de 24 tâches).
- **Métriques** : Dice tumeur par cas, sensibilité par lésion (classes de volume de P1), Dice foie, courbe Dice en
  fonction de la fraction de données.
- **Critère de succès** : le gain à 25 % est d'au moins 0,02 avec un intervalle qui exclut 0 (bootstrap apparié
  sur les plis et les cas).
- **Critère d'arrêt** : sans gain à 25 % ni à 50 %, on abandonne le transfert IRM → CT direct. P6 passe alors à des
  adaptateurs par modalité.
- **Graines** : 3 par condition (2 initialisations × 3 fractions × 5 plis × 3 graines = 90 entraînements courts).
  Si le coût est trop élevé, on garde la fraction de 25 % avec 3 graines et 100 % avec 1 graine. Ce choix doit être
  annoncé avant la mesure.
- **Coût** : élevé, sur Colab ; volumes CT plus grands que BraTS (jusqu'à 987 coupes, `docs/stats/msd_liver.md`),
  rééchantillonnage à fixer.
- **Risques** : un écart de normalisation IRM/CT peut masquer le transfert ; 13 cas sans tumeur ; un encodeur
  public préentraîné sur LiTS fuirait (à exclure).

### P5 — LIDC : effet du seuil d'accord des lecteurs sur la sensibilité mesurée

- **Question** : de combien la sensibilité par nodule et la FROC d'une détection tirée du masque changent-elles
  selon la vérité choisie (nodules tracés par au moins 1, 2 ou 3 lecteurs) ?
- **Hypothèse** : la sensibilité mesurée augmente avec le seuil d'accord, si les nodules tracés par un seul lecteur
  (29 % des nodules) sont plus petits et plus ambigus. C'est une hypothèse, que P5 vérifie aussi.
- **Lacunes** : vérité terrain à un annotateur ; sensibilité par lésion.
- **Jeux et découpage** : LIDC, split fixé 708/151/151 patients. Le modèle est entraîné une fois, sur le consensus
  à 50 % (`lidc.excluded_cases` écarte les masques non placés). Le test se lit à chaque seuil d'accord.
- **Références** : Gao et al., 2025 (revue des détecteurs de nodules), sans chiffre repris ici : les protocoles des
  études diffèrent (filtre de taille, nombre de lecteurs). **Non comparable** tant que la vérité n'est pas la même.
  Kahl et al., 2024 : Dice de 0,81 sur les nodules LIDC solides et en partie solides, en interne, pour un autre découpage.
- **Métriques** : FROC (sensibilité à 0,5, 1, 2, 4 et 8 faux positifs par scan) ; sensibilité par classe de
  diamètre (< 6, 6-10, 10-20, > 20 mm) ; Dice des nodules détectés.
- **Critère de succès** : écart de sensibilité à 2 FP/scan entre les seuils 1 et 3 lecteurs, avec son intervalle,
  publié avec le choix de vérité retenu pour la suite.
- **Critère d'arrêt** : moins de 900 scans convertis sans défaut de géométrie : le test serait biaisé, on attend la
  fin de la conversion.
- **Graines** : 3.
- **Coût** : moyen, hors Colab (décision T19e : LIDC n'est pas sur le Drive) ; le lieu d'entraînement reste à fixer.
- **Risques et blocage** : **bloqué par le téléchargement DICOM** (Léonard). 14 groupes de pylidc fusionnent des
  nodules voisins.

### P6 — Encodeur partagé, une tête par cancer, contre modèles spécialisés (E5)

- **Question** : un encodeur partagé entre BraTS et MSD Liver (puis LIDC), avec une tête par cancer, fait-il au
  moins aussi bien que les modèles spécialisés à calcul égal ?
- **Hypothèse** : non-infériorité : aucune tâche ne perd plus de 0,01 de Dice moyen. Le gain viendrait surtout de
  MSD Liver, le plus petit jeu.
- **Lacune** : transfert entre cancers et modalités (aucun des articles du corpus ne mesure un encodeur partagé à
  protocole égal).
- **Jeux et découpage** : splits de P1 (BraTS) et de P4 (MSD Liver) ; lots alternés entre tâches ; même nombre de
  pas de gradient par tâche que les spécialistes ; adaptateur d'entrée par modalité si P4 conclut à l'absence de
  transfert direct.
- **Références** : aucune comparable dans le corpus. Les spécialistes de P1/P3 et P4 servent de référence.
- **Métriques** : celles de P1 et P4, par tâche ; écart apparié au spécialiste.
- **Critère de succès** : la borne basse de l'intervalle de l'écart reste au-dessus de −0,01 pour chaque tâche.
- **Critère d'arrêt** : une tâche perd plus de 0,03 avec un intervalle qui exclut 0 : on arrête et on teste des
  poids de perte par tâche avant de reprendre.
- **Graines** : 3.
- **Coût** : le plus élevé (entraînement joint sur Colab). Il n'est lancé qu'après P1, P3 et P4.
- **Risques** : le déséquilibre des tailles (869 cas BraTS hors centre 18 contre 112 MSD Liver) favorise BraTS ;
  l'échantillonnage par tâche est donc fixé d'avance (une tâche par lot, à tour de rôle).

**Hors protocole pour l'instant : TNM.** Aucun jeu présent n'a de stade. L'audit T40 (type de stade, version TNM,
données cliniques d'un même patient) vient avant tout protocole de stadification. Prédire une métastase
ganglionnaire ne sera pas présenté comme une prédiction de N.

## 5. Plan d'implémentation

Lots dans l'ordre. « Dépend de » renvoie aux lots précédents. Le lancement des entraînements Colab revient à
Léonard : aucun agent n'ouvre Colab.

| Lot | Contenu | Réutiliser d'abord | Créer | Tests | Critère de fin | Taille, qui | Dépend de |
|---|---|---|---|---|---|---|---|
| L1 | Config et chargeur BraTS | `scripts/brats_stats.py` (labels 2023, régions), `onco.training.loop.dataset_files`, motif de `onco.data.msd` | entrée `brats2021` de `configs/data.yaml` corrigée (labels 0-3, TC = 1+3) ; `kind: brats` dans `dataset_files` (4 fichiers par cas empilés en 4 canaux) | cas BraTS synthétique (4 séquences + segmentation, LPS) lu en RAS, 4 canaux, labels contigus | test vert ; essai local du notebook sur 4 cas BraTS | S, @ia | — |
| L2 | T19g : correspondance MSD Brain ↔ BraTS et split BraTS | `onco.data.splits` (`check_no_leak`, `check_disjoint`), `scripts/make_splits.py`, table de correspondance (285 cas avec identifiant 2017), `data/stats/*_cases.csv` (volumes par région) | appariement par volumes réorientés en RAS, puis split BraTS (centre 18 en `test_externe`, décision 1), écrit dans `data/splits/brats2021.csv` | test : aucun patient MSD dans deux splits BraTS ; centre 18 entier dans un seul ensemble ; empreinte du split | split fixé et versionné ; table de correspondance documentée | M, @ia | L1 |
| L3 | Évaluation | `monai.metrics` (Dice, HD95 au 95e centile), composantes connexes de `onco.data.stats` | `onco/eval.py` et `scripts/evaluate.py` : régions, règle des cas vides, sensibilité par lésion, faux positifs, bootstrap apparié, histogrammes de calibration accumulés, CSV par cas | masques synthétiques à réponse connue (lésion manquée, faux positif, cas vide, HD95) | tests verts ; un CSV par cas et un résumé avec intervalles | M, @ia | L1 |
| L4 | Config d'entraînement BraTS et inférence | gabarit `notebooks/colab_template.ipynb`, `configs/train_template.yaml`, `sliding_window_inference` | `configs/brats_unet.yaml` (patchs, graines 0-2, consignation mémoire et temps dans MLflow) ; inférence sur test et `test_externe` appelant L3 | essai local sur 4 cas, 1 epoch ; reprise | notebook exécuté en local sur un petit échantillon réel | S, @ia | L1, L3 |
| L5 | BraTS sur Colab et session réelle (T19f) | `tools/get_datasets.sh` (pack, push), `onco.drive_data` | archive Drive (décision 2), envoyée sur feu vert de Léonard | contrôle MD5 et nombre de cas sur Colab | une session Colab reprise après interruption | S, @toi | feu vert pour l'envoi |
| L6 | P1 puis P2 : 3 graines sur Colab, puis analyse | L3, L4 | rapport `docs/rapports/p1-p2.md` (tableaux avec intervalles, coût mesuré) | — | critères de P1 et P2 appliqués tels qu'écrits ici | lancement M @toi ; analyse M @ia | L2, L4, L5 |
| L7 | nnU-Net (P3) | split de L2, L3 | conversion au format nnU-Net, `splits_final.json`, notebook Colab nnU-Net ; versions figées | conversion d'un cas synthétique relue par nnU-Net (vérification du plan d'expérience) | nnU-Net s'entraîne 1 epoch sur Colab avec notre split | M, @ia (code) ; L, @toi (lancement) | L6 |
| L8 | Transfert P4 | modèles de L6, L3, fenêtrage CT existant | CV 5 plis sur train+val MSD Liver, fractions, initialisation depuis BraTS | chargement des poids, adaptation de la première convolution | critères de P4 appliqués | M @ia, L @toi | L6, (L7) |
| L9 | LIDC (P5) | `scripts/convert_lidc.py`, `lidc.excluded_cases`, L3 (FROC à ajouter) | FROC et vérité par seuil d'accord | FROC sur cas synthétiques | critères de P5 | M @ia | téléchargement LIDC (@toi), lieu de calcul |
| L10 | Encodeur partagé (P6) | L4, L8 | têtes par cancer, lots alternés | une passe sur deux jeux synthétiques | critères de P6 | L @ia, L @toi | L6, L7, L8 |

Avancement au 23/12 : les décisions de la section 6 sont prises ; L1, L3 et L4 sont faits, L2 aussi (split BraTS
fixé, empreinte `1b28ea7e29d5f8f6`). L'archive BraTS de L5 est sur le Drive depuis le 23/12 ; il reste la session
Colab. L6 et la suite attendent L5.

## 6. Décisions prises le 23/12

1. **Un centre de BraTS hors de l'entraînement comme test externe : oui.** Le centre 18 (382 cas sur 1 251) n'a
   aucun cas dans les éditions antérieures, donc aucun patient commun avec MSD Brain. Il reste entier en
   `test_externe` ; le reste de BraTS est découpé en 70/15/15 par patient. C'est la seule validation externe
   possible sans nouvelles données ; elle retire environ 31 % des cas de l'entraînement. Option écartée : tout BraTS
   en 70/15/15, sans test externe.
2. **BraTS arrive sur Colab par le Drive**, comme MSD Brain : aucun jeton sur Colab, et la licence reste respectée
   (dossier privé). L'archive (13,2 Go) tient dans la place libre sans rien effacer ; envoyée le 23/12 sur
   feu vert de Léonard. Option écartée : téléchargement Synapse à chaque session.
3. **GPU de la phase 2 : Colab payant d'emblée.** Tous les protocoles gardent 3 graines, nnU-Net compris. Les 2
   premiers epochs de P1 sont quand même mesurés (temps, mémoire), pour fixer la taille des patchs et corriger les
   coûts estimés ci-dessus. Option écartée : Colab gratuit d'abord. La tâche T04 est close.
4. **Fuite interne à MSD Brain : laissée telle quelle.** 59 sujets ont des cas dans plusieurs ensembles de
   `msd_brain.csv` ([correspondance-msd-brats.md](correspondance-msd-brats.md)). Le split n'est pas corrigé : aucun
   protocole n'utilise MSD Brain seul, et le split BraTS suit l'ensemble le plus fréquent de chaque sujet. En
   conséquence, aucun chiffre mesuré sur le split MSD Brain seul (essais T19d et T19f compris) ne sert de résultat ;
   ces essais vérifient seulement la chaîne. Option écartée : regrouper MSD Brain par sujet et recalculer le split BraTS.
