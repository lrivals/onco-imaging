# Jeux de données sur Google Drive

Les jeux ne passent pas par git. Pour les retrouver sur une autre machine ou sur Colab, chaque jeu prêt
est archivé en un tar et copié sur Google Drive, dans `MyDrive/OncoImaging/data/`. Les notebooks et
`onco.drive_data.prepare_data` vont l'y chercher. Le dossier reste **privé** : les licences de BraTS
(Synapse) et les règles de TCIA interdisent de redistribuer les données ; ne jamais le partager.

```
MyDrive/OncoImaging/
  README.txt            rappel : dossier privé, contenu
  data/   <jeu>.tar     une archive tar non compressée par jeu, liens suivis (arborescence de data/)
  runs/                 sorties des notebooks et checkpoints, même chemin relatif que dans le dépôt
```

## rclone (une fois par PC)

```bash
sudo apt install rclone
rclone config create gdrive drive scope=drive   # ouvre le navigateur : connexion Google
rclone lsd gdrive:                              # dossiers du Drive
rclone about gdrive:                            # place libre
```

Les archives vont dans `gdrive:OncoImaging/data`. Pour changer, fixer `DRIVE_REMOTE`
(`DRIVE_REMOTE=autre:Dossier/data`), lu par `tools/get_datasets.sh` et `drive_data.prepare_data`.

## Envoyer un jeu

Sur le PC qui a le jeu (témoin présent, `tools/get_datasets.sh check`) :

```bash
tools/get_datasets.sh push <jeu>
rclone ls gdrive:OncoImaging/data   # tailles sur le Drive
ls -l data_archives/                # doivent être identiques ; data_archives/ peut ensuite être vidé
```

`push` lance `pack` (`data/<racine>` → `data_archives/<jeu>.tar`, liens suivis, `*.zip`, `*.tar` et
`*.part` exclus), puis `rclone copy`. `data_archives/` est ignoré par git.

| Jeu | Taille | Témoin (`data/…`) | Sur le Drive | Remarque |
|---|---|---|---|---|
| msd_brain | 7,6 Go (tar MSD) | `raw/msd/Task01_BrainTumour/.complete` | 22/12/2026 à 23:08 | `msd_brain.tar` : 7 608 227 840 octets sur le Drive et dans `data_archives/` (vérifié le 23/12) |
| msd_liver | 28,9 Go (tar MSD) | `raw/msd/Task03_Liver/.complete` | jamais (décision T19e, 22/12/2026) | dépasse la place libre (23 Go) ; sur Colab, `prepare_data` le télécharge directement depuis le miroir AWS de MSD (`download`, MD5 vérifié) |
| lidc | ~50 Go estimés (NIfTI) | `processed/lidc/.complete` | non, pas d'archive (décision T19e, 22/12/2026) | LIDC reste hors Colab pour l'instant ; le lieu d'entraînement sera choisi en phase 2 |
| lidc_dicom | 128 Go (DICOM) | `raw/lidc/.complete` | jamais | reste sur le PC, source de `lidc` |
| brats2021 | 13,2 Go (zip BraTS 2023 GLI) | `raw/brats2021/.complete` | non | présent sur le PC depuis le 22/12 ; 14 Go libres sur le Drive au 23/12 : ne pas l'envoyer sans décision (place) |

Tailles par `du -shL data/<racine>` une fois les jeux là ; estimation LIDC extrapolée de 2 scanners
convertis. Après un envoi, noter la date dans « Sur le Drive ». Vérifier la place avec
`rclone about gdrive:` avant un gros envoi.

## Accès

**Un jeu présent est utilisé tel quel ; sinon il est pris sur le Drive** ; en dernier recours il est
téléchargé, mais seulement sur Colab (en local, un téléchargement de plusieurs Go reste une commande
explicite, mise en file de calcul).

| Où | Jeu absent |
|---|---|
| PC, ligne de commande | `tools/get_datasets.sh pull <jeu>` (ou `download <jeu>` par la file de calcul) |
| PC, notebook | la cellule de préparation lance `pull` (rclone) ; sinon elle s'arrête avec la commande |
| Colab | Drive monté + `unpack` ; sinon téléchargement direct, si le jeu en a un (MSD) |

```python
from onco import drive_data
drive_data.prepare_data("msd_brain")   # "ready" | "drive" | "rclone" | "download"
```

## Sorties des notebooks

Sur Colab, les cellules longues tournent dans `drive_data.PeriodicSync(...)` : le dossier de sortie
(`experiments/<run>`, checkpoints et base MLflow compris) est copié dans
`MyDrive/OncoImaging/runs/experiments/<run>` toutes les 10 min et à la fin. La cellule de préparation
appelle `restore_outputs` : un entraînement interrompu reprend au dernier checkpoint copié. Sur le PC :

```bash
make harvest       # json, csv, md, png, txt, yaml, mlflow.db (sans les poids)
make harvest-all   # tout, checkpoints compris
```

## Pièges

- Seule l'archive est lue sur le Drive, d'un bloc ; jamais les fichiers à travers le montage.
- `pack` écrit `<jeu>.tar.part`, puis le renomme : un `.tar` est complet. Un `.part` restant peut être
  supprimé.
- Gros envoi (> 10 Go) : le Drive met des minutes à finaliser ; rclone peut renvoyer tout le fichier
  sans le dire (le total de `--progress` grossit d'une archive). Ne pas relancer `push` (il refait
  l'archive) : renvoyer le tar existant, puis comparer les tailles :
  `rclone copy data_archives/<jeu>.tar gdrive:OncoImaging/data --progress --timeout 30m`.
- Un jeu modifié en local doit être renvoyé ; `pull` ne remplace jamais un jeu présent.
- Les secrets Colab ne répondent pas depuis un noyau Colab sous VS Code : mettre un éventuel jeton dans
  un fichier du Drive (`MyDrive/OncoImaging/`), jamais dans le dépôt.
