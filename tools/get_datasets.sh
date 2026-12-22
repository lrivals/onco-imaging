#!/usr/bin/env bash
# Jeux de données dans data/, archivés sur Google Drive (docs/data-drive.md).
#
#   tools/get_datasets.sh check                      état de chaque jeu (rien n'est téléchargé)
#   tools/get_datasets.sh ready <ds>…                code 0 si tous sont prêts
#   tools/get_datasets.sh download <ds>…             téléchargement direct (jeux qui en ont un)
#   tools/get_datasets.sh pack <ds>…                 data/<racine> → data_archives/<ds>.tar
#   tools/get_datasets.sh unpack <dir> <ds>…         <dir>/<ds>.tar → data/ (Colab : Drive monté)
#   tools/get_datasets.sh push <ds>…                 pack, puis rclone vers $DRIVE_REMOTE
#   tools/get_datasets.sh pull <ds>…                 si absent : rclone depuis $DRIVE_REMOTE, unpack
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT/data}"                 # remplacé par les tests
ARCHIVE_DIR="${ARCHIVE_DIR:-$ROOT/data_archives}"
DRIVE_REMOTE="${DRIVE_REMOTE:-gdrive:OncoImaging/data}"  # remote rclone des archives
PYTHON="${PYTHON:-$( [[ -x "$ROOT/.venv/bin/python" ]] && echo "$ROOT/.venv/bin/python" || echo python3 )}"

# Un fichier témoin par jeu, relatif à data/ : présent ⇔ le jeu est prêt (écrit en dernier,
# après vérification). Licences et accès : docs/donnees.md.
declare -A MARKER=(
  [msd_brain]="raw/msd/Task01_BrainTumour/.complete"
  [msd_liver]="raw/msd/Task03_Liver/.complete"
  [lidc_dicom]="raw/lidc/.complete"            # DICOM brut, ~128 Go : reste sur le PC
  [lidc]="processed/lidc/.complete"            # NIfTI + nodules (scripts/convert_lidc.py)
  [brats2021]="raw/brats2021/.complete"        # Synapse, accès dans docs/donnees.md (T11)
)
# Dossier racine sous data/ quand il diffère du nom du jeu.
declare -A DIR=(
  [msd_brain]="raw/msd/Task01_BrainTumour"
  [msd_liver]="raw/msd/Task03_Liver"
  [lidc_dicom]="raw/lidc"
  [lidc]="processed/lidc"
  [brats2021]="raw/brats2021"
)
# Medical Segmentation Decathlon (CC BY-SA 4.0), miroir AWS ouvert ; MD5 repris de MONAI.
declare -A MSD_TASK=([msd_brain]=Task01_BrainTumour [msd_liver]=Task03_Liver)
declare -A MSD_MD5=([msd_brain]=240a19d752f0d9e9101544901065d872 [msd_liver]=a90ec6c4aa7f6a3d087205e23d4e6397)
MSD_URL="${MSD_URL:-https://msd-for-monai.s3-us-west-2.amazonaws.com}"
# BraTS 2021 (segmentation) : la page du défi 2021 est archivée, la cohorte (1 251 cas) se
# télécharge dans BraTS 2023 GLI sur Synapse, avec la table de correspondance vers BraTS 2017.
# BRATS_ARCHIVE désigne une archive déjà obtenue (zip 2023 ou tar 2021 ; tests, copie locale) :
# Synapse n'est alors pas appelé.
BRATS_FILE="${BRATS_FILE:-ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip}"
BRATS_MAPPING="BraTS2023_2017_GLI_Mapping.xlsx"

known() {
  [[ -n "${MARKER[$1]:-}" ]] || { echo "jeu inconnu : $1 (connus : ${!MARKER[*]})" >&2; exit 1; }
}

check() {
  local ds=$1
  if [[ -e "$DATA_DIR/${MARKER[$ds]}" ]]; then
    echo "$ds: prêt (${MARKER[$ds]})"
  else
    echo "$ds: absent (${MARKER[$ds]})"
    return 1
  fi
}

# Une tâche MSD : tar téléchargé (reprise avec -c) dans data/downloads/, MD5 vérifié, extrait
# sans les fichiers AppleDouble (._*), nombre de cas contrôlé contre dataset.json.
# Chaque étape porte son `|| return 1` : appelées sous `cmd || status=1`, les fonctions
# tournent sans `set -e`, et un échec ignoré écrirait le témoin d'un jeu faux.
download_msd() {
  local ds=$1 task=${MSD_TASK[$1]}
  local tarball="$DATA_DIR/downloads/$task.tar" dest="$DATA_DIR/raw/msd"
  mkdir -p "$DATA_DIR/downloads" "$dest"
  wget -c --progress=dot:giga -O "$tarball" "$MSD_URL/$task.tar" || return 1
  echo "${MSD_MD5[$ds]}  $tarball" | md5sum -c - || {
    echo "$ds: MD5 faux pour $tarball ; le supprimer à la main avant de relancer" >&2
    return 1
  }
  tar -xf "$tarball" -C "$dest" --exclude='._*' || return 1
  "$PYTHON" - "$dest/$task" <<'EOF' || return 1
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
meta = json.loads((root / "dataset.json").read_text())
for key, entries in (("numTraining", meta["training"]), ("numTest", meta["test"])):
    assert meta[key] == len(entries), (key, meta[key], len(entries))
missing = [e[k] for e in meta["training"] for k in ("image", "label") if not (root / e[k]).is_file()]
missing += [t for t in meta["test"] if not (root / t).is_file()]
assert not missing, f"{len(missing)} fichiers manquants, ex. {missing[:3]}"
print(f"{root.name}: {meta['numTraining']} cas annotés, {meta['numTest']} cas de test sans label")
EOF
  touch "$DATA_DIR/${MARKER[$ds]}"
}

# BraTS 2021 : archive récupérée par scripts/download_brats.py (jeton dans ~/.synapseConfig,
# jamais dans le dépôt), extraite, puis chaque cas contrôlé (4 modalités et la segmentation, noms
# 2023 ou 2021) avant le témoin. Mêmes `|| return 1` que download_msd.
download_brats() {
  local archive=${BRATS_ARCHIVE:-$DATA_DIR/downloads/$BRATS_FILE} dest="$DATA_DIR/${DIR[brats2021]}"
  if [[ -z "${BRATS_ARCHIVE:-}" ]]; then
    mkdir -p "$DATA_DIR/downloads" || return 1
    "$PYTHON" "$ROOT/scripts/download_brats.py" --out "$DATA_DIR/downloads" \
      --name "$BRATS_FILE" "$BRATS_MAPPING" || return 1
  fi
  [[ -f "$archive" ]] || { echo "brats2021: pas de $archive" >&2; return 1; }
  mkdir -p "$dest" || return 1
  case "$archive" in
    *.zip) "$PYTHON" -m zipfile -e "$archive" "$dest" || return 1 ;;
    *) tar -xf "$archive" -C "$dest" --exclude='._*' || return 1 ;;
  esac
  if [[ -f "$DATA_DIR/downloads/$BRATS_MAPPING" ]]; then
    cp "$DATA_DIR/downloads/$BRATS_MAPPING" "$dest/" || return 1
  fi
  "$PYTHON" - "$dest" <<'EOF' || return 1
import sys
from pathlib import Path
root, expected = Path(sys.argv[1]), 1251
# 2023 : BraTS-GLI-00000-000-{t1n,t1c,t2w,t2f,seg} ; 2021 : BraTS2021_00000_{flair,t1,t1ce,t2,seg}
mods = {"-": ("t1n", "t1c", "t2w", "t2f", "seg"), "_": ("flair", "t1", "t1ce", "t2", "seg")}
cases = {p.name[: -len("seg.nii.gz")]: p.parent for p in root.rglob("*seg.nii.gz") if not p.name.startswith("._")}
incomplete = sorted(c for c, d in cases.items()
                    if not all((d / f"{c}{m}.nii.gz").is_file() for m in mods.get(c[-1:], ("?",))))
assert not incomplete, f"{len(incomplete)} cas incomplets, ex. {incomplete[:3]}"
assert len(cases) == expected, f"{len(cases)} cas avec segmentation, {expected} attendus"
print(f"brats2021: {len(cases)} cas, 4 modalités et la segmentation")
EOF
  touch "$DATA_DIR/${MARKER[brats2021]}"
}

# Téléchargement direct d'un jeu (idempotent : rien si le témoin est là).
download() {
  local ds=$1
  check "$ds" > /dev/null && { echo "$ds: déjà prêt"; return 0; }
  case "$ds" in
    msd_brain | msd_liver) download_msd "$ds" ;;
    lidc_dicom)
      # API publique TCIA (CC BY 3.0), une série par zip, reprise possible ; écrit le témoin.
      "$PYTHON" "$ROOT/scripts/download_lidc.py" --out "$DATA_DIR/raw/lidc" ;;
    brats2021) download_brats ;;
    *) echo "$ds: pas de téléchargement direct, utiliser : $0 pull $ds" >&2; return 1 ;;
  esac
  check "$ds"
}

# Archive d'un jeu prêt : un tar non compressé (les images le sont déjà), liens suivis (-h) ;
# archives téléchargées et fichiers partiels exclus. Écrit en .part puis renommé : un .tar
# est toujours complet.
pack() {
  local ds=$1 dir=${DIR[$1]:-$1}
  check "$ds" > /dev/null || { echo "$ds: absent, rien à archiver" >&2; return 1; }
  mkdir -p "$ARCHIVE_DIR"
  echo "archivage data/$dir → $ARCHIVE_DIR/$ds.tar"
  tar -chf "$ARCHIVE_DIR/$ds.tar.part" -C "$DATA_DIR" --exclude='*.zip' --exclude='*.part' \
    --exclude='*.tar' --exclude=__MACOSX "$dir" || return 1
  mv "$ARCHIVE_DIR/$ds.tar.part" "$ARCHIVE_DIR/$ds.tar" || return 1
}

# Extraction depuis un dossier d'archives (Drive monté sur Colab) : une lecture séquentielle
# du tar, puis les fichiers sont lus sur le disque local, jamais à travers le montage.
unpack() {
  local src=$1 ds=$2
  if check "$ds" > /dev/null; then
    echo "$ds: déjà prêt"
    return 0
  fi
  [[ -f "$src/$ds.tar" ]] || { echo "$ds: pas d'archive $src/$ds.tar" >&2; return 1; }
  mkdir -p "$DATA_DIR"
  echo "extraction de $src/$ds.tar"
  tar -xf "$src/$ds.tar" -C "$DATA_DIR" || return 1
  check "$ds"
}

need_rclone() {
  local remote=${DRIVE_REMOTE%%:*}
  command -v rclone > /dev/null || {
    echo "rclone absent : sudo apt install rclone, puis rclone config create $remote drive scope=drive" >&2
    return 1
  }
  rclone listremotes | grep -qx "$remote:" || {
    echo "remote $remote absent : rclone config create $remote drive scope=drive" >&2
    return 1
  }
}

# Place libre sur le Drive (octets), ou vide si rclone ne la donne pas.
drive_free() {
  rclone about "${DRIVE_REMOTE%%:*}:" --json 2> /dev/null | "$PYTHON" -c \
    'import json,sys; print(json.load(sys.stdin).get("free", ""))' 2> /dev/null || true
}

# Envoi d'un jeu prêt sur Google Drive (PC) ; l'archive reste dans data_archives/.
# Refusé si l'archive dépasse 90 % de la place libre.
push() {
  local ds=$1 size free
  need_rclone || return 1
  pack "$ds" || return 1
  size=$(stat -c %s "$ARCHIVE_DIR/$ds.tar") || return 1
  free=$(drive_free)
  if [[ -n "$free" ]] && (( size > free * 9 / 10 )); then
    echo "$ds: archive de $((size / 1000000000)) Go, place libre $((free / 1000000000)) Go : envoi refusé" >&2
    return 1
  fi
  echo "envoi de $ARCHIVE_DIR/$ds.tar → $DRIVE_REMOTE"
  rclone copy "$ARCHIVE_DIR/$ds.tar" "$DRIVE_REMOTE" --progress
}

# Jeu absent en local : son archive est récupérée sur Google Drive, puis extraite.
# Ne remplace jamais un jeu déjà présent.
pull() {
  local ds=$1
  if check "$ds" > /dev/null; then
    echo "$ds: déjà prêt"
    return 0
  fi
  need_rclone || return 1
  mkdir -p "$ARCHIVE_DIR"
  echo "récupération de $DRIVE_REMOTE/$ds.tar → $ARCHIVE_DIR"
  rclone copy "$DRIVE_REMOTE/$ds.tar" "$ARCHIVE_DIR" --progress || return 1
  unpack "$ARCHIVE_DIR" "$ds"
}

[[ $# -gt 0 ]] || { sed -n '2,10p' "$0"; exit 1; }
cmd=$1; shift
case "$cmd" in
check)
  for ds in "${!MARKER[@]}"; do check "$ds" || true; done
  ;;
ready)
  for ds in "$@"; do known "$ds"; check "$ds" || exit 1; done
  ;;
download | pack | push | pull)
  status=0
  for ds in "$@"; do known "$ds"; "$cmd" "$ds" || status=1; done
  exit $status
  ;;
unpack)
  [[ $# -ge 2 ]] || { echo "usage : $0 unpack <dir> <ds>…" >&2; exit 1; }
  src=$1; shift
  status=0
  for ds in "$@"; do known "$ds"; unpack "$src" "$ds" || status=1; done
  exit $status
  ;;
*)
  echo "commande inconnue : $cmd" >&2; sed -n '2,10p' "$0"; exit 1
  ;;
esac
