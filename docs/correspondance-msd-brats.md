# Correspondance MSD Brain ↔ BraTS 2021 et split BraTS (T19g, lot L2)

MSD Task01 BrainTumour reprend des examens de BraTS 2016-2017 sous de nouveaux noms (`BRATS_001`…), sans table
publiée. Avant tout usage conjoint, il faut savoir quel cas MSD est quel patient BraTS, puis découper BraTS de façon
qu'un patient commun tombe dans le même ensemble des deux côtés. Fait le 23/12, tout en local.

Chiffres ci-dessous : ceux des fichiers générés, `data/splits/correspondance/msd_brain_brats2021.json` et
`data/splits/brats2021.json`. Le rapport LaTeX (`docs/rapports/donnees/`) les reprend par macros.

## Fichiers

| Fichier | Contenu | Produit par |
|---|---|---|
| `data/splits/correspondance/msd_brain_brats2021.csv` | une ligne par cas MSD annoté : split MSD, meilleur cas BraTS, corrélation `r`, second candidat (autre patient) et sa corrélation, Dice des masques, lien, sujet | `scripts/match_msd_brats.py` |
| `data/splits/correspondance/sujets.csv` | une ligne par sujet qui contient un cas MSD : cas MSD, patients BraTS, splits MSD rencontrés | idem |
| `data/splits/correspondance/msd_brain_brats2021.json` | seuils, calibrage, comptes par lien et par sujet, liste des sujets répartis sur plusieurs splits MSD | idem |
| `data/splits/brats2021.csv` (+ `.json`) | split BraTS par patient, `test_externe` = centre 18 | `scripts/make_splits.py brats2021` |

Les fichiers versionnés ne contiennent que des identifiants de cas publics (MSD, BraTS 2023) et des scores. Le
centre de chaque cas et les identifiants locaux de la table BraTS 2023 GLI restent dans `data/raw/` ; seul le
centre 18 se déduit du split (il forme `test_externe`, décision du 23/12).

## Méthode (`src/onco/data/correspondance.py`)

1. **Réorientation en RAS.** BraTS est en LPS, MSD en RAS : chaque volume passe par
   `nibabel.as_closest_canonical`. Les deux jeux sont recalés sur le même atlas (240 × 240 × 155 à 1 mm) : après
   réorientation, un même examen tombe voxel sur voxel (vérifié : Dice 1 et comptes de voxels identiques).
2. **Signature image.** FLAIR (premier canal MSD, `t2f` BraTS), un voxel sur 4 par axe, centrée réduite ;
   corrélation de Pearson entre tous les couples MSD × BraTS, MSD × MSD et BraTS × BraTS.
3. **Signature masque.** Tumeur entière (label > 0), un voxel sur 2 par axe ; Dice MSD × BraTS. Les comptes de
   voxels par label (`data/stats/*_cases.csv`) disent si le masque est le même au voxel près (labels MSD 1 œdème,
   2 non rehaussé, 3 rehaussé ↔ BraTS 2, 1, 3).
4. **Calibrage.** Entre deux patients BraTS différents (781 757 couples), la corrélation ne dépasse jamais 0,942.
   Le script refuse de continuer si un couple de patients différents dépasse le seuil `R_PATIENT` = 0,95.
5. **Liens** (meilleur cas BraTS de chaque cas MSD) :

   | Lien | Règle | Cas MSD |
   |---|---|---|
   | `identique` | r ≥ 0,999 et mêmes comptes par label | 211 |
   | `meme_examen` | r ≥ 0,999, masque différent (annotation reprise entre éditions) | 167 |
   | `meme_patient` | 0,95 ≤ r < 0,999 : autre examen du même patient | 9 |
   | `ambigu` | 0,93 ≤ r < 0,95 : zone où tombent aussi des patients différents ; pas de lien | 9 |
   | `absent` | r < 0,93 | 88 |

6. **Sujets.** Les liens retenus (r ≥ 0,95 entre MSD et BraTS et entre cas MSD) et les examens d'un même patient
   BraTS sont réunis en composantes connexes : un sujet = un patient. 306 sujets contiennent les 484 cas MSD :
   262 sont aussi dans BraTS, 44 seulement dans MSD. Aucun sujet ne contient deux patients BraTS (aucun patient
   BraTS caché sous deux noms).

## Ce que la table de BraTS 2023 GLI confirme

- Les 262 cas BraTS retrouvés comme même examen ont tous un identifiant BraTS 2017 ; 262 des 285 cas qui en ont
  un sont retrouvés dans les cas annotés de MSD. Les 23 autres peuvent être dans les 266 cas MSD sans label
  (`imagesTs`), non comparés ici car hors de tout split.
- Aucun patient lié à MSD n'est au centre 18 : le test externe ne contient aucun patient de MSD.

## Cas ambigus et sans correspondant

Les 9 cas ambigus (meilleure corrélation entre 0,93 et 0,95) :

| Cas MSD | Split MSD | Meilleur cas BraTS | r | Second (autre patient) | r second | Sujet |
|---|---|---|---|---|---|---|
| BRATS_072 | test | BraTS-GLI-01448-000 | 0,940 | BraTS-GLI-01031-000 | 0,905 | MSD seul (avec BRATS_068) |
| BRATS_088 | train | BraTS-GLI-00831-000 | 0,942 | BraTS-GLI-00142-000 | 0,912 | MSD seul |
| BRATS_140 | val | BraTS-GLI-01296-000 | 0,941 | BraTS-GLI-01139-000 | 0,876 | BraTS-GLI-01296, par d'autres cas MSD |
| BRATS_141 | train | BraTS-GLI-01296-000 | 0,948 | BraTS-GLI-01139-000 | 0,881 | BraTS-GLI-01296, par d'autres cas MSD |
| BRATS_149 | val | BraTS-GLI-01454-000 | 0,932 | BraTS-GLI-00500-001 | 0,882 | BraTS-GLI-01454, par d'autres cas MSD |
| BRATS_156 | train | BraTS-GLI-00142-000 | 0,941 | BraTS-GLI-01504-000 | 0,892 | MSD seul (avec BRATS_157) |
| BRATS_157 | train | BraTS-GLI-00142-000 | 0,939 | BraTS-GLI-00116-000 | 0,893 | MSD seul (avec BRATS_156) |
| BRATS_204 | train | BraTS-GLI-00150-000 | 0,936 | BraTS-GLI-01470-000 | 0,899 | BraTS-GLI-00150, par d'autres cas MSD |
| BRATS_205 | train | BraTS-GLI-00150-000 | 0,938 | BraTS-GLI-01009-000 | 0,900 | BraTS-GLI-00150, par d'autres cas MSD |

Cinq d'entre eux rejoignent quand même un patient BraTS par un autre examen MSD très ressemblant (r ≥ 0,95). Pour
les quatre autres (BRATS_072, BRATS_088, BRATS_156, BRATS_157), le lien reste possible mais non démontré ; ils ne
contraignent pas le split BraTS.

Les 88 cas sans correspondant ont une meilleure corrélation de 0,81 à 0,93 : dans la plage des patients différents.
3 d'entre eux rejoignent un patient BraTS par un autre cas MSD. Ce sont sans doute surtout des examens de BraTS
2015-2016 (plusieurs dates pour certains patients) absents de BraTS 2021, ou présents à une autre date.

**Limite.** Deux examens d'un même patient à des dates éloignées se ressemblent moins que deux patients différents :
les seconds examens BraTS (`-001`) ont r de 0,65 à 0,92 avec leur premier examen. La méthode ne retrouve donc que
les examens proches dans le temps ; un patient MSD scanné à une date éloignée de son examen BraTS peut rester
« absent ».

## Fuite interne à MSD Brain

MSD compte chaque cas comme un patient. Or 128 sujets ont plusieurs cas MSD (306 cas au total) : le même examen
avec deux annotations (BraTS 2016 et 2017), ou plusieurs dates du même patient. **59 de ces sujets ont des cas dans
deux ou trois ensembles de `data/splits/msd_brain.csv`** (22 train et test, 22 train et val, 9 val et test, 6 dans
les trois). La liste est dans `msd_brain_brats2021.json` (`sujets_msd_dans_plusieurs_splits_liste`).

`msd_brain.csv` n'a pas été modifié (décision du 23/12, décision 4 de
[protocoles-experimentaux.md](protocoles-experimentaux.md#6-décisions-prises-le-2312)) : aucun protocole de la phase 2 n'utilise MSD Brain seul, et ce split fixé a
servi à l'essai T19d. Pour ces 59 sujets, le patient BraTS prend l'ensemble le plus fréquent parmi ses cas MSD (à
égalité : train, puis val, puis test, `correspondance.resolve_split`).

Conséquence : un chiffre mesuré sur le split MSD Brain seul vérifie la chaîne, il ne sert pas de résultat.

## Split BraTS (`data/splits/brats2021.csv`)

- Patient = nom du cas sans le numéro d'examen : les 118 seconds examens (`-001`) restent avec le premier. Tous
  sont au centre 18.
- Centre 18 : 382 cas, 264 patients, tous en `test_externe`.
- Les 869 autres patients (un cas chacun) : 608 train, 131 val, 130 test (70/15/15 par plus forts restes).
  262 d'entre eux suivent l'ensemble de leurs cas MSD (206 train, 33 val, 23 test) ; les 607 autres comblent les
  effectifs, tirés avec la graine de `configs/data.yaml`.
- Strate (colonne `stratum`, description seulement) : `centre_18`, `msd_brain` (aligné sur MSD) ou `brats_seul`.
- Empreinte du split (`split_digest` du `.json`) : `1b28ea7e29d5f8f6`, figée dans `tests/test_correspondance.py`.

## Tests (`tests/test_correspondance.py`)

- méthode : signatures identiques pour un même volume écrit en LPS et en RAS ; Dice connu ; seuils ; second
  candidat pris chez un autre patient ; sujets transitifs ; règle de split d'un sujet ; `assign_with_fixed` et
  `build_split_external` (externe entier, seconds examens groupés, splits imposés tenus) ;
- fichiers fixés : empreinte du split ; effectifs 70/15/15 hors `test_externe` ; seconds examens avec le premier ;
  aucun sujet MSD dans deux ensembles BraTS ni en `test_externe` ; `check_disjoint` entre `msd_brain.csv` et
  `brats2021.csv` (sujets d'un seul split MSD) et règle tenue pour les 59 autres ; cohérence des tables ;
  centre 18 entier en `test_externe` (sauté sans la table BraTS 2023 GLI).

## Refaire

```bash
.venv/bin/python scripts/match_msd_brats.py --workers 4   # ~4 min, 4 processus ; signatures en cache dans data/stats/
.venv/bin/python scripts/make_splits.py brats2021          # refuse de réécrire un split fixé sans --force
.venv/bin/python scripts/dataset_figures.py                # chiffres et macros du rapport
```
