#!/usr/bin/env bash
# Chaîne de préparation d'un jeu, pensée pour la file de calcul : chaque étape est idempotente,
# relancer reprend où la chaîne s'était arrêtée.
#
#   scripts/prepare_dataset.sh msd_brain|msd_liver|lidc
#
#   msd_*  : téléchargement (MD5, nombre de cas) → contrôle du split fixé → statistiques
#            → envoi sur le Drive (msd_brain seulement : msd_liver dépasse la place libre)
#   lidc   : téléchargement DICOM (API TCIA) → conversion NIfTI + masques → statistiques
#
# WORKERS (défaut 1) : processus pour la conversion et les statistiques. PUSH=0 : pas d'envoi.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
WORKERS="${WORKERS:-1}"
ds=${1:?usage : $0 msd_brain|msd_liver|lidc}
log() { echo "[$(date '+%F %T')] $ds : $*"; }

case "$ds" in
msd_brain | msd_liver)
  log "téléchargement"
  tools/get_datasets.sh download "$ds"
  log "contrôle du split fixé (la liste des cas doit être celle de data/splits/$ds.csv)"
  "$PY" scripts/make_splits.py "$ds"
  log "statistiques"
  "$PY" scripts/dataset_stats.py "$ds" --workers "$WORKERS"
  if [[ "$ds" == msd_brain && "${PUSH:-1}" == 1 ]]; then
    log "envoi sur le Drive"
    tools/get_datasets.sh push "$ds"
    rclone ls "${DRIVE_REMOTE:-gdrive:OncoImaging/data}" | grep "$ds.tar"
    ls -l "$ROOT/data_archives/$ds.tar"
  fi
  ;;
lidc)
  log "téléchargement DICOM"
  tools/get_datasets.sh download lidc_dicom
  log "conversion"
  "$PY" scripts/convert_lidc.py --workers "$WORKERS"
  log "statistiques"
  "$PY" scripts/dataset_stats.py lidc --workers "$WORKERS"
  ;;
*)
  echo "jeu inconnu : $ds" >&2
  exit 1
  ;;
esac
log "terminé"
