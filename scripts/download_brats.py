"""Téléchargement des données d'entraînement de BraTS 2021 depuis Synapse, par BraTS 2023 GLI.

La page du défi 2021 est archivée et ses données ne se téléchargent plus : la cohorte (1 251 cas
d'entraînement) est reprise dans BraTS 2023 – Adult Glioma (GLI), avec une table de correspondance
vers les sujets de BraTS 2017 (docs/brats2021-synapse.md).

Accès (docs/donnees.md) : accord du dossier de données BraTS 2023 accepté sur Synapse (CC BY-NC),
jeton personnel dans ~/.synapseConfig ou dans SYNAPSE_AUTH_TOKEN. Le jeton n'est ni affiché ni écrit
ailleurs.

Chaque fichier est cherché par son nom dans le dossier de données, téléchargé dans un dossier
temporaire (MD5 vérifié par synapseclient), puis renommé : un fichier présent est complet. Relancé,
le script ne retélécharge pas un fichier dont le MD5 correspond, et reprend un téléchargement
interrompu là où il s'était arrêté.

    python scripts/download_brats.py --out data/downloads [--name FICHIER ...]
    python scripts/download_brats.py --list          # contenu du dossier de données
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

DATA_FOLDER = "syn64952532"  # dossier « Data » du projet syn51156910 (BraTS 2023)
DEFAULT_NAMES = ["ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip", "BraTS2023_2017_GLI_Mapping.xlsx"]
NO_ACCESS = (
    "accès refusé aux données BraTS 2023 ({sid}) : accepter sur Synapse l'accord du dossier de "
    "données (docs/donnees.md)"
)


def walk(syn, parent: str, prefix: str = ""):
    """(chemin, id, est_un_fichier) pour tout le contenu de `parent`, dossiers compris."""
    for child in syn.getChildren(parent, includeTypes=["folder", "file"]):
        path = f"{prefix}{child['name']}"
        is_file = child["type"].endswith("FileEntity")
        yield path, child["id"], is_file
        if not is_file:
            yield from walk(syn, child["id"], path + "/")


def find_file(entries, name: str) -> str:
    """Id du seul fichier qui porte ce nom ; erreur avec la liste des fichiers sinon."""
    entries = list(entries)
    hits = [sid for path, sid, is_file in entries if is_file and path.rsplit("/", 1)[-1] == name]
    if len(hits) != 1:
        files = "\n  ".join(path for path, _, is_file in entries if is_file) or "(aucun)"
        raise LookupError(f"{len(hits)} fichier(s) nommé(s) {name} ; fichiers visibles :\n  {files}")
    return hits[0]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def login():
    import synapseclient

    syn = synapseclient.Synapse(silent=True, skip_checks=True)
    syn.login(silent=True)  # ~/.synapseConfig ou SYNAPSE_AUTH_TOKEN
    # Un seul flux : le téléchargement en plusieurs flux remet le fichier partiel à zéro, celui-ci
    # le reprend (en-tête Range). La ligne plafonne de toute façon le débit.
    syn.multi_threaded = False
    return syn


def trim_partial(tmp: Path) -> None:
    """Coupe chaque fichier partiel de synapseclient à son premier trou.

    Le téléchargement en plusieurs flux écrit des morceaux à leur place dans le fichier : interrompu,
    il laisse des trous (morceaux non écrits) avant la fin. Tout ce qui précède le premier trou est
    écrit ; la reprise en un flux repart de là. Le MD5 final vérifie le tout."""
    import os

    for part in tmp.glob("*.synapse_download_*"):
        fd = os.open(part, os.O_RDONLY)
        try:
            hole = os.lseek(fd, 0, os.SEEK_HOLE)  # = taille du fichier s'il n'a pas de trou
        except OSError:  # système de fichiers sans trous déclarés : on repart de zéro
            hole = 0
        finally:
            os.close(fd)
        if hole < part.stat().st_size:
            os.truncate(part, hole)
        print(f"{part.name}: reprise à {hole / 1e9:.2f} Go")


def listing(syn) -> list[tuple[str, str, bool]]:
    from synapseclient.core.exceptions import SynapseHTTPError

    try:
        return list(walk(syn, DATA_FOLDER))
    except SynapseHTTPError as e:
        if e.response is not None and e.response.status_code == 403:
            raise SystemExit(NO_ACCESS.format(sid=DATA_FOLDER)) from None
        raise


def download(syn, entries, name: str, out: Path) -> Path:
    from synapseclient.core.exceptions import SynapseHTTPError

    sid = find_file(entries, name)
    if not syn.restGET(f"/entity/{sid}/permissions").get("canDownload"):  # liste visible, pas le fichier
        raise SystemExit(NO_ACCESS.format(sid=DATA_FOLDER))
    try:
        entity = syn.get(sid, downloadFile=False)
    except SynapseHTTPError as e:
        if e.response is not None and e.response.status_code == 403:
            raise SystemExit(NO_ACCESS.format(sid=DATA_FOLDER)) from None
        raise
    expected = entity._file_handle.get("contentMd5")
    target = out / name
    if target.is_file() and expected and md5sum(target) == expected:
        print(f"{name}: déjà téléchargé, MD5 correct")
        return target
    tmp = out / f".{name}.download"  # gardé d'un lancement à l'autre : il porte le fichier partiel
    tmp.mkdir(parents=True, exist_ok=True)
    trim_partial(tmp)
    # MD5 faux à la fin : synapseclient supprime le fichier, la relance repart de zéro.
    got = syn.get(sid, downloadLocation=str(tmp), ifcollision="overwrite.local")
    path = Path(got.path)
    if expected and md5sum(path) != expected:  # synapseclient le vérifie déjà : double contrôle
        raise SystemExit(f"{name}: MD5 faux après téléchargement")
    path.replace(target)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{name}: {target.stat().st_size / 1e9:.1f} Go, MD5 {expected}")
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/downloads"))
    ap.add_argument("--name", nargs="+", default=DEFAULT_NAMES)
    ap.add_argument("--list", action="store_true", help="afficher le contenu du dossier de données")
    args = ap.parse_args(argv)

    syn = login()
    entries = listing(syn)
    if args.list:
        for path, sid, is_file in entries:
            print(f"{sid}  {path}{'' if is_file else '/'}")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        for name in args.name:
            download(syn, entries, name, args.out)
    except LookupError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
