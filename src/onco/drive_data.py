"""Jeux de données et sorties des notebooks sur Google Drive (docs/data-drive.md).

Les données ne sont pas dans git. `prepare_data` met un jeu dans data/ (sur Colab, le disque
local de la session) en essayant, dans l'ordre :

1. le témoin de `tools/get_datasets.sh` (jeu déjà prêt : utilisé tel quel) ;
2. l'archive `<drive_dir>/data/<jeu>.tar` sur le Drive monté (Colab), envoyée depuis le PC
   par `tools/get_datasets.sh push <jeu>` ;
3. la même archive par rclone (`get_datasets.sh pull <jeu>`) : un PC sans le jeu ;
4. le téléchargement direct (`get_datasets.sh download <jeu>`), si le jeu en a un.

On ne lit jamais les fichiers à travers le montage du Drive (lent pour des milliers de
petits fichiers) : seule l'archive y est lue, d'un bloc. Les sorties (checkpoints compris)
vont dans `<drive_dir>/runs/`, sous le même chemin relatif que dans le dépôt.

Aucune dépendance hors de la bibliothèque standard : ce module est importé par les notebooks.
"""

import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GET_DATASETS = ROOT / "tools" / "get_datasets.sh"
PROJECT = "OncoImaging"
DRIVE_MOUNT = "/content/drive"
DRIVE_DIR = f"{DRIVE_MOUNT}/MyDrive/{PROJECT}"  # data/*.tar, runs/
DRIVE_REMOTE = f"gdrive:{PROJECT}/data"     # the same data/ folder, seen by rclone
OUTPUTS = "experiments"                          # notebook outputs, relative to ROOT


def in_colab():
    return "google.colab" in sys.modules


def mount_drive():
    """Mounts Google Drive on /content/drive (asks for the authorisation in the notebook)."""
    if not Path(DRIVE_MOUNT, "MyDrive").exists():
        from google.colab import drive
        drive.mount(DRIVE_MOUNT)


def _env(data_dir=None, **extra):
    return dict(os.environ, **({"DATA_DIR": str(data_dir)} if data_dir else {}), **extra)


def _sh(cmd, data_dir=None, **extra):
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(["bash", *cmd], cwd=ROOT, env=_env(data_dir, **extra)).returncode


def ready(dataset, data_dir=None):
    """Marker of the dataset present (`get_datasets.sh ready`)?"""
    return subprocess.run(["bash", str(GET_DATASETS), "ready", dataset], cwd=ROOT,
                          env=_env(data_dir), capture_output=True).returncode == 0


def prepare_data(dataset, drive_dir=DRIVE_DIR, data_dir=None, download=True,
                 remote=DRIVE_REMOTE):
    """Puts `dataset` in data/ (or `data_dir`); returns the way taken: ready, drive, rclone,
    download. `drive_dir` (mounted Drive) or `remote` (rclone) set to None: way disabled.

    Raises RuntimeError with what to do if no way succeeds."""
    if ready(dataset, data_dir):
        print(f"{dataset}: ready")
        return "ready"
    archives = Path(drive_dir) / "data" if drive_dir else None
    if archives and (archives / f"{dataset}.tar").is_file():
        if _sh([str(GET_DATASETS), "unpack", str(archives), dataset], data_dir) == 0:
            return "drive"
    if remote and shutil.which("rclone"):
        if _sh([str(GET_DATASETS), "pull", dataset], data_dir, DRIVE_REMOTE=remote) == 0:
            return "rclone"
    if download:
        if _sh([str(GET_DATASETS), "download", dataset], data_dir) == 0 and ready(dataset, data_dir):
            return "download"
    raise RuntimeError(
        f"{dataset} not found. On the PC that has it: tools/get_datasets.sh push {dataset} "
        f"(pack, then rclone to {remote or DRIVE_REMOTE}); see docs/data-drive.md.")


def sync_outputs(src=OUTPUTS, drive_dir=DRIVE_DIR):
    """Copies the outputs (checkpoints included) into `<drive_dir>/runs/<src>`, to survive
    the end of the session; returns the destination folder."""
    dst = Path(drive_dir) / "runs" / src
    shutil.copytree(ROOT / src, dst, dirs_exist_ok=True)
    print(f"{src} → {dst}")
    return dst


def restore_outputs(src=OUTPUTS, drive_dir=DRIVE_DIR):
    """Inverse of `sync_outputs` at the start of a session: resume from the last checkpoint."""
    saved = Path(drive_dir) / "runs" / src
    if saved.is_dir():
        shutil.copytree(saved, ROOT / src, dirs_exist_ok=True)
        print(f"{saved} → {src}")
    return saved.is_dir()


class PeriodicSync:
    """`with PeriodicSync("outputs/run1"):` copies the folder to the Drive every `period` s
    and once more at the exit of the block (even on error or interruption). Nothing outside
    Colab or without a mounted Drive. A failed copy is printed, never raised."""

    def __init__(self, src=OUTPUTS, drive_dir=DRIVE_DIR, period=600):
        self.src, self.drive_dir, self.period = src, drive_dir, period
        self.active = in_colab() and bool(drive_dir) and Path(drive_dir).is_dir()
        self._stop = threading.Event()

    def _copy(self):
        try:
            if (ROOT / self.src).is_dir():
                sync_outputs(self.src, self.drive_dir)
        except Exception as e:  # noqa: BLE001  (best-effort copy)
            print(f"sync {self.src}: {e.__class__.__name__}: {e}")

    def _loop(self):
        while not self._stop.wait(self.period):
            self._copy()

    def __enter__(self):
        if self.active:
            threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.active:
            self._copy()
        return False
