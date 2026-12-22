"""Jeux archivés sur Google Drive : get_datasets.sh pack/unpack et drive_data.prepare_data.

Jeu factice rangé comme msd_brain (data/raw/msd/Task01_BrainTumour, témoin .complete) :
aucune donnée réelle, aucun accès réseau."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from onco import drive_data

SCRIPT = drive_data.GET_DATASETS
DS, ROOTDIR = "msd_brain", "raw/msd/Task01_BrainTumour"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("tar") is None,
                                reason="bash et tar requis")


def _sh(*args, data_dir, archive_dir=None):
    env = dict(os.environ, DATA_DIR=str(data_dir))
    if archive_dir:
        env["ARCHIVE_DIR"] = str(archive_dir)
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)


def _fake(data: Path):
    """Jeu factice avec son témoin, un dossier lié et des fichiers qui doivent rester dehors."""
    (data / "elsewhere").mkdir(parents=True)
    (data / "elsewhere" / "BRATS_001.nii.gz").write_bytes(b"nii")
    root = data / ROOTDIR
    root.mkdir(parents=True)
    (root / ".complete").write_text("")
    (root / "dataset.json").write_text("{}")
    (root / "imagesTr").symlink_to(data / "elsewhere")
    (root / "dl.zip").write_bytes(b"zip")
    (root / "dl.part").write_bytes(b"partial")


def test_check_lists_every_dataset(tmp_path):
    out = _sh("check", data_dir=tmp_path).stdout
    for ds in ("msd_brain", "msd_liver", "lidc", "lidc_dicom", "brats2021"):
        assert f"{ds}: absent" in out


def test_pack_unpack_roundtrip(tmp_path):
    src, arch, dst = tmp_path / "src", tmp_path / "arch", tmp_path / "dst"
    _fake(src)
    r = _sh("pack", DS, data_dir=src, archive_dir=arch)
    assert r.returncode == 0, r.stderr
    assert (arch / f"{DS}.tar").is_file() and not (arch / f"{DS}.tar.part").exists()
    names = subprocess.run(["tar", "-tf", arch / f"{DS}.tar"], capture_output=True, text=True).stdout.split()
    assert f"{ROOTDIR}/.complete" in names
    assert not any(n.endswith((".zip", ".part")) for n in names)

    assert _sh("ready", DS, data_dir=dst).returncode == 1
    assert _sh("unpack", str(arch), DS, data_dir=dst).returncode == 0
    assert _sh("ready", DS, data_dir=dst).returncode == 0
    # Liens suivis à l'archivage : vrais fichiers, plus de lien vers elsewhere/.
    img = dst / ROOTDIR / "imagesTr" / "BRATS_001.nii.gz"
    assert img.is_file() and not (dst / ROOTDIR / "imagesTr").is_symlink()


def test_pack_missing_and_unknown(tmp_path):
    assert _sh("pack", DS, data_dir=tmp_path).returncode != 0
    assert _sh("ready", "nope", data_dir=tmp_path).returncode != 0


def test_download_without_hook_refused(tmp_path):
    r = _sh("download", "brats2021", data_dir=tmp_path)
    assert r.returncode != 0 and "pas de téléchargement direct" in r.stderr


def test_prepare_data_ways(tmp_path):
    src, drive, dst = tmp_path / "src", tmp_path / "drive", tmp_path / "dst"
    _fake(src)
    assert _sh("pack", DS, data_dir=src, archive_dir=drive / "data").returncode == 0
    # Drive monté (Colab) : archive extraite, puis le jeu est prêt.
    assert drive_data.prepare_data(DS, drive_dir=drive, data_dir=dst, download=False, remote=None) == "drive"
    assert drive_data.prepare_data(DS, drive_dir=drive, data_dir=dst) == "ready"


def test_prepare_data_nothing(tmp_path):
    with pytest.raises(RuntimeError, match=f"push {DS}"):
        drive_data.prepare_data(DS, drive_dir=None, data_dir=tmp_path, download=False, remote=None)
