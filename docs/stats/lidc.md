# Statistiques : lidc

Produit par `scripts/dataset_stats.py lidc` le 2026-12-22. Valeurs : médiane [Q1 ; Q3] (min ; max). Détail par cas : `data/stats/lidc_cases.csv` (hors git).

Scans CT : 1018 ; patients : 1010 ; nodules annotés (≥ 3 mm, groupes d'annotations de lecteurs différents) : 2651.

## Scans (base d'annotations pylidc)

| Variable | tous (n=1018) | train (n=711) | val (n=155) | test (n=152) |
|---|---|---|---|---|
| épaisseur de coupe (mm) | 2 [1.25 ; 2.50] (0.6 ; 5) | 2 [1.25 ; 2.50] (0.6 ; 5) | 2 [1.25 ; 2.50] (0.75 ; 3) | 2 [1.25 ; 2.50] (0.75 ; 5) |
| pixel (mm) | 0.7 [0.62 ; 0.74] (0.46 ; 0.98) | 0.7 [0.62 ; 0.73] (0.49 ; 0.98) | 0.7 [0.63 ; 0.74] (0.46 ; 0.92) | 0.68 [0.62 ; 0.74] (0.52 ; 0.95) |
| écart entre coupes (mm) | 1.38 [1 ; 2.50] (0.45 ; 5) | 1.80 [1 ; 2.50] (0.45 ; 5) | 1.80 [1 ; 2.50] (0.5 ; 3) | 1.25 [1 ; 2.50] (0.45 ; 5) |
| coupes | 203.50 [133 ; 289.75] (65 ; 764) | 197 [132 ; 280] (65 ; 733) | 213 [129.50 ; 295] (95 ; 764) | 231 [140 ; 301.25] (90 ; 605) |
| nodules par scan | 2 [1 ; 3] (0 ; 23) | 2 [1 ; 3] (0 ; 23) | 2 [1 ; 4] (0 ; 12) | 2 [1 ; 4] (0 ; 10) |

Produit de contraste : non : 706 (69 %), oui : 312 (31 %).
Scans sans nodule annoté : 135.

## Nodules (médiane des lecteurs)

| Variable | tous (n=2651) | train (n=1835) | val (n=427) | test (n=389) |
|---|---|---|---|---|
| diamètre (mm) | 7.82 [6.09 ; 11.09] (2.59 ; 49.94) | 7.67 [6.01 ; 10.98] (2.59 ; 49.76) | 8.23 [6.48 ; 11.60] (3.71 ; 46.02) | 7.90 [6.26 ; 11.43] (3.49 ; 49.94) |
| volume (mm³) | 119.85 [63.03 ; 323.54] (8.54 ; 31 112) | 112.32 [60.80 ; 295.26] (8.54 ; 19 271) | 157.68 [79.15 ; 375.43] (18.00 ; 14 332) | 122.01 [63.03 ; 341.11] (13.32 ; 31 112) |
| malignité (1-5) | 3 [2 ; 3] (1 ; 5) | 3 [2 ; 3] (1 ; 5) | 3 [2 ; 3] (1 ; 5) | 3 [2 ; 3] (1 ; 5) |
| subtilité (1-5) | 4 [3 ; 4.50] (1 ; 5) | 4 [3 ; 4.50] (1 ; 5) | 4 [3 ; 4.50] (1 ; 5) | 4 [3 ; 5] (1 ; 5) |
| lecteurs ayant tracé le nodule | 3 [1 ; 4] (1 ; 8) | 3 [1 ; 4] (1 ; 8) | 3 [1.50 ; 4] (1 ; 6) | 3 [1 ; 4] (1 ; 7) |

Lecteurs par nodule : 4 : 897 (34 %), 1 : 771 (29 %), 2 : 488 (18 %), 3 : 481 (18 %), 5 : 8 (0 %), 7 : 3 (0 %), 6 : 2 (0 %), 8 : 1 (0 %).
Malignité médiane ≥ 4 (suspect) : 377 nodules ; ≤ 2 : 875 ; = 3 (indéterminé) : 956.
Groupes de plus de 4 annotations (LIDC : 4 lecteurs au plus, donc nodules voisins fusionnés par le regroupement de pylidc) : 14.

## Images converties (2 cas sur 1018)

### Géométrie (après lecture NIfTI)

| Variable | tous (n=2) | train (n=2) |
|---|---|---|
| voxels x | 512 [512 ; 512] (512 ; 512) | 512 [512 ; 512] (512 ; 512) |
| voxels y | 512 [512 ; 512] (512 ; 512) | 512 [512 ; 512] (512 ; 512) |
| voxels z | 197 [165 ; 229] (133 ; 261) | 197 [165 ; 229] (133 ; 261) |
| espacement x (mm) | 0.69 [0.69 ; 0.7] (0.68 ; 0.7) | 0.69 [0.69 ; 0.7] (0.68 ; 0.7) |
| espacement y (mm) | 0.69 [0.69 ; 0.7] (0.68 ; 0.7) | 0.69 [0.69 ; 0.7] (0.68 ; 0.7) |
| espacement z (mm) | 1.88 [1.56 ; 2.19] (1.25 ; 2.50) | 1.88 [1.56 ; 2.19] (1.25 ; 2.50) |
| étendue z (mm) | 329.38 [327.81 ; 330.94] (326.25 ; 332.50) | 329.38 [327.81 ; 330.94] (326.25 ; 332.50) |

Orientation : RAS : 2 (100 %).

### Intensités

Percentiles sur tout le volume, unités Hounsfield. Des valeurs sous -1024 sont le remplissage hors du champ de vue du scanner : à écrêter au prétraitement.

| Variable | tous (n=2) |
|---|---|
| CT (HU) p1 | -2 536 [-2 780 ; -2 292] (-3 024 ; -2 048) |
| CT (HU) médiane | -914.5 [-923.2 ; -905.8] (-932 ; -897) |
| CT (HU) p99 | 429 [424.5 ; 433.5] (420 ; 438) |

### Classes et lésions

| Variable | tous (n=2) | train (n=2) |
|---|---|---|
| voxels « fond » | 51 632 528 [43 246 126 ; 60 018 930] (34 859 724 ; 68 405 332) | 51 632 528 [43 246 126 ; 60 018 930] (34 859 724 ; 68 405 332) |
| voxels « nodule » | 9 840 [7 634 ; 12 046] (5 428 ; 14 252) | 9 840 [7 634 ; 12 046] (5 428 ; 14 252) |
| fraction de voxels non fond | 0.000182 [0.0001688 ; 0.0001951] (0.0001557 ; 0.0002083) | 0.000182 [0.0001688 ; 0.0001951] (0.0001557 ; 0.0002083) |
| nodule : volume (mL) | 7.4931 [7.1010 ; 7.8853] (6.7088 ; 8.2775) | 7.4931 [7.1010 ; 7.8853] (6.7088 ; 8.2775) |
| nodule : fraction du volume | 0.000182 [0.0001688 ; 0.0001951] (0.0001557 ; 0.0002083) | 0.000182 [0.0001688 ; 0.0001951] (0.0001557 ; 0.0002083) |
| nodule : lésions (composantes) | 1 [1 ; 1] (1 ; 1) | 1 [1 ; 1] (1 ; 1) |
| nodule : plus grande lésion (mL) | 7.4931 [7.1010 ; 7.8853] (6.7088 ; 8.2775) | 7.4931 [7.1010 ; 7.8853] (6.7088 ; 8.2775) |

- nodule absent dans 0 cas sur 2.
- Déséquilibre nodule : 1 voxel sur 5495 en médiane (1 sur 4925 à 1 sur 6213, déciles).

