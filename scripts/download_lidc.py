"""Téléchargement des scanners CT de LIDC-IDRI par l'API publique de TCIA (CC BY 3.0).

Une série = un zip (`getImage`), extrait dans <out>/<PatientID>/<SeriesInstanceUID>/ par un
dossier temporaire renommé à la fin : une série présente est complète (fichier `.done`
avec le nombre d'images attendu). Relancer le script reprend là où il s'était arrêté.
Le témoin <out>/.complete n'est écrit que lorsque toutes les séries sont là.

    python scripts/download_lidc.py --out data/raw/lidc [--workers 4] [--limit N] [--list-only]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "LIDC-IDRI"
META_FILES = {  # annotations XML d'origine et tableau des nodules, pages TCIA de la collection
    "LIDC-XML-only.zip": "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip",
    "lidc-idri-nodule-counts-6-23-2015.xlsx":
        "https://www.cancerimagingarchive.net/wp-content/uploads/lidc-idri-nodule-counts-6-23-2015.xlsx",
}


def list_series(session: requests.Session) -> list[dict]:
    r = session.get(f"{API}/getSeries", params={"Collection": COLLECTION, "Modality": "CT"}, timeout=120)
    r.raise_for_status()
    series = sorted(r.json(), key=lambda s: (s["PatientID"], s["SeriesInstanceUID"]))
    if not series:
        raise RuntimeError("aucune série renvoyée par TCIA")
    return series


def series_dir(out: Path, s: dict) -> Path:
    return out / s["PatientID"] / s["SeriesInstanceUID"]


def is_done(out: Path, s: dict) -> bool:
    return (series_dir(out, s) / ".done").is_file()


def fetch_series(session: requests.Session, out: Path, s: dict, retries: int = 5) -> str:
    final = series_dir(out, s)
    if is_done(out, s):
        return "présente"
    tmp_root = out / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    uid = s["SeriesInstanceUID"]
    zpath = tmp_root / f"{uid}.zip"
    for attempt in range(1, retries + 1):
        try:
            with session.get(f"{API}/getImage", params={"SeriesInstanceUID": uid}, stream=True,
                             timeout=(30, 600)) as r:
                r.raise_for_status()
                with open(zpath, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            work = tmp_root / uid
            shutil.rmtree(work, ignore_errors=True)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(work)
            n = sum(1 for _ in work.rglob("*.dcm"))
            if n != int(s["ImageCount"]):
                raise RuntimeError(f"{n} images au lieu de {s['ImageCount']}")
            (work / ".done").write_text(json.dumps({"images": n, "bytes": s.get("FileSize")}) + "\n")
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                shutil.rmtree(final)  # reste incomplet d'une tentative précédente (pas de .done)
            work.rename(final)
            zpath.unlink(missing_ok=True)
            return "téléchargée"
        except (requests.RequestException, zipfile.BadZipFile, RuntimeError, OSError) as e:
            if attempt == retries:
                return f"échec : {e.__class__.__name__}: {e}"
            time.sleep(min(60, 5 * 2 ** attempt))
    return "échec"


def fetch_meta(session: requests.Session, out: Path, retries: int = 3) -> None:
    """Fichiers annexes (les annotations utilisées viennent de pylidc) : un échec est signalé,
    il n'arrête pas le téléchargement des images."""
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    for name, url in META_FILES.items():
        dest = meta / name
        if dest.is_file():
            continue
        for attempt in range(1, retries + 1):
            try:
                r = session.get(url, timeout=300)
                r.raise_for_status()
                part = dest.with_name(dest.name + ".part")
                part.write_bytes(r.content)
                part.rename(dest)
                break
            except requests.RequestException as e:
                if attempt == retries:
                    print(f"{name} : non téléchargé ({e.__class__.__name__}), à reprendre", flush=True)
                else:
                    time.sleep(5 * attempt)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="n premières séries seulement (essai)")
    ap.add_argument("--list-only", action="store_true", help="écrit series.json et s'arrête")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) dataset-downloader"
    series = list_series(session)
    (args.out / "series.json").write_text(json.dumps(series, indent=1) + "\n")
    total_gb = sum(int(s.get("FileSize", 0)) for s in series) / 1e9
    print(f"{len(series)} séries CT, {len({s['PatientID'] for s in series})} patients, {total_gb:.1f} Go", flush=True)
    if args.list_only:
        return 0
    fetch_meta(session, args.out)
    todo = series[: args.limit] if args.limit else series
    pending = [s for s in todo if not is_done(args.out, s)]
    print(f"{len(todo) - len(pending)} déjà présentes, {len(pending)} à télécharger", flush=True)
    failures = 0
    t0 = time.time()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_series, session, args.out, s): s for s in pending}
        for i, fut in enumerate(as_completed(futures), 1):
            s = futures[fut]
            status = fut.result()
            failed = status.startswith("échec")
            failures += failed
            done_bytes += 0 if failed else int(s.get("FileSize", 0))
            rate = done_bytes / max(1.0, time.time() - t0) / 1e6
            print(f"[{i}/{len(pending)}] {s['PatientID']} {s['SeriesInstanceUID'][-12:]} : {status} "
                  f"({rate:.1f} Mo/s)", flush=True)
    missing = [s for s in series if not is_done(args.out, s)]
    if not missing:
        shutil.rmtree(args.out / ".tmp", ignore_errors=True)
        (args.out / ".complete").write_text(f"{len(series)} séries\n")
        print("LIDC-IDRI complet", flush=True)
    else:
        print(f"{len(missing)} séries manquantes ({failures} échecs) : relancer pour reprendre", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
