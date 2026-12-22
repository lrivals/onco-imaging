"""LIDC-IDRI : DICOM → NIfTI RAS (HU) + masques de consensus des nodules (T16).

    python scripts/convert_lidc.py [--workers 4] [--limit N]

Lit data/raw/lidc/<patient>/<série>/ (séries complètes, fichier .done) et écrit dans
data/processed/lidc/ :

    images/<case_id>.nii.gz      CT en unités Hounsfield, int16, orienté RAS
    labels/<case_id>.nii.gz      1 = nodule (consensus >= 50 % des lecteurs), uint8
    instances/<case_id>.nii.gz   0, puis 1..n un numéro par nodule (sensibilité par lésion)
    conversion.csv               géométrie, problèmes relevés, nodules placés, par cas
    nodules.csv                  un nodule par ligne (diamètre, volume, malignité, lecteurs)
    .complete                    écrit quand toutes les séries du jeu sont converties

Reprise : un cas dont les trois fichiers existent n'est pas refait. Un cas en erreur est
noté dans conversion.csv (colonne error) et n'empêche pas les autres.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from onco.data import dicom, lidc
from onco.paths import data_dir, load_config

_PL = None


def _pylidc():
    global _PL
    if _PL is None:
        _PL = lidc.load_pylidc()
    return _PL


def outputs(out: Path, cid: str) -> list[Path]:
    return [out / d / f"{cid}.nii.gz" for d in ("images", "labels", "instances")]


def convert_one(series_dir: str, out: str) -> dict:
    series_dir, out = Path(series_dir), Path(out)
    patient, uid = series_dir.parent.name, series_dir.name
    cid = lidc.case_id(patient, uid)
    t0 = time.time()
    try:
        groups = dicom.group_by_series(series_dir)
        if uid not in groups:
            raise ValueError(f"série {uid} absente du dossier ({len(groups)} série(s) lue(s))")
        pl = _pylidc()
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        if scan is None:  # scan sans annotation dans pylidc : masques vides
            scan_z, nods = None, []
        else:
            scan_z, nods = scan.slice_zvals, lidc.consensus_nodules(scan, pl)
        row = lidc.convert_series(groups[uid], out, cid, scan_z, nods)
        row.update(patient_id=patient, in_pylidc=scan is not None, error="")
    except Exception as e:  # noqa: BLE001  (un cas en erreur n'arrête pas le jeu)
        row = {"case_id": cid, "patient_id": patient, "series_uid": uid,
               "error": f"{e.__class__.__name__}: {e}"}
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    conf = load_config("data")["datasets"]["lidc"]
    raw, out = data_dir() / conf["dicom"], data_dir() / conf["root"]
    out.mkdir(parents=True, exist_ok=True)

    series = json.loads((raw / "series.json").read_text())
    dirs = [raw / s["PatientID"] / s["SeriesInstanceUID"] for s in series]
    ready = [d for d in dirs if (d / ".done").is_file()]
    todo = [d for d in ready if not all(p.is_file() for p in outputs(out, lidc.case_id(d.parent.name, d.name)))]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(series)} séries, {len(ready)} téléchargées, {len(todo)} à convertir", flush=True)

    report_path = out / "conversion.csv"
    old = pd.read_csv(report_path, dtype={"error": str}, keep_default_na=False) if report_path.is_file() else pd.DataFrame()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(convert_one, str(d), str(out)) for d in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            print(f"[{i}/{len(todo)}] {row['case_id']} {row.get('error') or row.get('issues') or 'ok'} "
                  f"({row['seconds']} s)", flush=True)
    if rows:
        new = pd.DataFrame(rows)
        if len(old):
            old = old[~old["case_id"].isin(new["case_id"])]
        report = pd.concat([old, new], ignore_index=True).sort_values("case_id")
        report.to_csv(report_path, index=False)
    else:
        report = old

    if not (out / "nodules.csv").is_file():
        lidc.nodule_table(_pylidc()).to_csv(out / "nodules.csv", index=False)

    errors = int((report.get("error", pd.Series(dtype=str)).fillna("") != "").sum()) if len(report) else 0
    converted = sum(all(p.is_file() for p in outputs(out, lidc.case_id(d.parent.name, d.name))) for d in dirs)
    excluded = lidc.excluded_cases(out)
    print(f"{converted}/{len(dirs)} cas convertis, {errors} en erreur, {len(excluded)} écartés de "
          "l'entraînement (masque non placé ou erreur, conversion.csv)", flush=True)
    if converted == len(dirs):
        (out / ".complete").write_text(f"{converted} cas\n")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
