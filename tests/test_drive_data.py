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
    r = _sh("download", "lidc", data_dir=tmp_path)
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


@pytest.fixture
def fake_msd_server(tmp_path):
    """Serveur HTTP local qui sert un faux Task01_BrainTumour.tar (MD5 faux)."""
    import functools
    import http.server
    import tarfile
    import threading

    served = tmp_path / "served"
    task = served / "Task01_BrainTumour"
    task.mkdir(parents=True)
    (task / "dataset.json").write_text('{"numTraining": 0, "training": [], "numTest": 0, "test": []}')
    with tarfile.open(served / "Task01_BrainTumour.tar", "w") as tf:
        tf.add(task, arcname="Task01_BrainTumour")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(served))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.mark.skipif(shutil.which("wget") is None, reason="wget requis")
def test_download_bad_md5_writes_no_marker(tmp_path, fake_msd_server):
    """Un MD5 faux arrête le téléchargement : ni extraction ni témoin (le témoin dit « prêt »)."""
    data = tmp_path / "data"
    env = dict(os.environ, DATA_DIR=str(data), MSD_URL=fake_msd_server)
    r = subprocess.run(["bash", str(SCRIPT), "download", DS], env=env, capture_output=True, text=True)
    assert r.returncode != 0
    assert not (data / ROOTDIR / ".complete").exists(), r.stdout + r.stderr
    assert not (data / ROOTDIR).exists()


@pytest.mark.skipif(shutil.which("wget") is None, reason="wget requis")
def test_download_unreachable_writes_no_marker(tmp_path):
    data = tmp_path / "data"
    env = dict(os.environ, DATA_DIR=str(data), MSD_URL="http://127.0.0.1:9")
    r = subprocess.run(["bash", str(SCRIPT), "download", DS], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and not (data / ROOTDIR / ".complete").exists()


# BraTS : fausses archives rangées comme celles de Synapse (un dossier par cas, fichiers vides).
# 2023 GLI (zip, voie actuelle) : BraTS-GLI-00000-000-t1n.nii.gz ; 2021 (tar) : BraTS2021_00000_t1.nii.gz.
BRATS_LAYOUT = {
    "zip": (lambda i: f"BraTS-GLI-{i:05d}-000", "-", ("t1n", "t1c", "t2w", "t2f", "seg")),
    "tar": (lambda i: f"BraTS2021_{i:05d}", "_", ("flair", "t1", "t1ce", "t2", "seg")),
}


def _fake_brats(path: Path, kind="zip", n_cases=1251, drop=None):
    """`drop` : (cas, modalité) absent de l'archive."""
    import io
    import tarfile
    import zipfile

    case_name, sep, mods = BRATS_LAYOUT[kind]
    names = [f"{case_name(i)}/{case_name(i)}{sep}{m}.nii.gz"
             for i in range(n_cases) for m in mods if drop != (i, m)]
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as zf:
            for n in names:
                zf.writestr(f"ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/{n}", b"")
    else:
        with tarfile.open(path, "w") as tf:
            for n in names:
                tf.addfile(tarfile.TarInfo(n), io.BytesIO(b""))
    return path


def _brats(tmp_path, archive):
    data = tmp_path / "data"
    env = dict(os.environ, DATA_DIR=str(data), BRATS_ARCHIVE=str(archive))
    r = subprocess.run(["bash", str(SCRIPT), "download", "brats2021"], env=env, capture_output=True, text=True)
    return r, data / "raw/brats2021/.complete"


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_download_brats_checks_every_case(tmp_path, kind):
    r, marker = _brats(tmp_path, _fake_brats(tmp_path / f"b.{kind}", kind))
    assert r.returncode == 0 and marker.exists(), r.stdout + r.stderr
    assert "1251 cas" in r.stdout
    r, _ = _brats(tmp_path, tmp_path / "absent.zip")  # témoin présent : rien n'est relu
    assert r.returncode == 0 and "déjà prêt" in r.stdout


@pytest.mark.parametrize("kind, n_cases, drop", [("zip", 1250, None), ("zip", 1251, (7, "t1c")),
                                                 ("tar", 1251, (7, "t1ce"))])
def test_download_brats_incomplete_writes_no_marker(tmp_path, kind, n_cases, drop):
    r, marker = _brats(tmp_path, _fake_brats(tmp_path / f"b.{kind}", kind, n_cases, drop))
    assert r.returncode != 0 and not marker.exists(), r.stdout + r.stderr


def test_download_brats_find_file():
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_brats", drive_data.GET_DATASETS.parents[1]
                                                  / "scripts" / "download_brats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    entries = [("Training", "syn1", False), ("Training/BraTS2021_Training_Data.tar", "syn2", True),
               ("Validation/BraTS2021_ValidationData.tar", "syn3", True)]
    assert mod.find_file(entries, "BraTS2021_Training_Data.tar") == "syn2"
    with pytest.raises(LookupError, match="ValidationData"):
        mod.find_file(entries, "BraTS2021_Training_Data.zip")
    with pytest.raises(LookupError, match="2 fichier"):
        mod.find_file(entries + [("Copie/BraTS2021_Training_Data.tar", "syn4", True)],
                      "BraTS2021_Training_Data.tar")


def test_download_brats_trims_partial_at_first_hole(tmp_path):
    """Un fichier partiel du téléchargement en plusieurs flux a des trous : on garde ce qui précède
    le premier, la reprise en un flux repart de là."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_brats", drive_data.GET_DATASETS.parents[1]
                                                  / "scripts" / "download_brats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mib = 1 << 20
    part = tmp_path / "x.zip.synapse_download_1"
    with part.open("wb") as f:
        f.write(b"a" * mib)
        f.seek(3 * mib)  # morceau écrit plus loin, trou entre les deux
        f.write(b"b" * mib)
    whole = tmp_path / "y.zip.synapse_download_2"
    whole.write_bytes(b"c" * mib)
    mod.trim_partial(tmp_path)
    assert part.stat().st_size in (0, mib)  # 0 si le système de fichiers ne déclare pas les trous
    if part.stat().st_size:
        assert part.read_bytes() == b"a" * mib
    assert whole.stat().st_size == mib
