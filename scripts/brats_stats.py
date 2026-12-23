"""Statistiques par cas de BraTS (format 2023 ou 2021) : data/stats/brats2021_cases.csv.

    python scripts/brats_stats.py [--workers 2]

dataset_stats.py lit les jeux au format MSD (dataset.json) ; BraTS n'en a pas. Ce script retrouve les cas par leur
segmentation, prend la séquence T1 avec injection comme image (géométrie et intensités) et calcule, avec la même
fonction que les autres jeux, les volumes des régions WT, TC et ET.
Labels : 2023 (noms BraTS-GLI-...) 1 nécrose, 2 œdème, 3 rehaussement ; 2021 (BraTS2021_...) : 4 au lieu de 3.
La colonne split vient de data/splits/brats2021.csv s'il existe (fait après la correspondance avec MSD, T19g).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from onco.data import stats
from onco.paths import SPLITS_DIR, data_dir

LABELS = {"2023": {0: "fond", 1: "necrose", 2: "oedeme", 3: "tumeur_rehaussee"},
          "2021": {0: "fond", 1: "necrose", 2: "oedeme", 4: "tumeur_rehaussee"}}
REGIONS = {"2023": {"WT": [1, 2, 3], "TC": [1, 3], "ET": [3]}, "2021": {"WT": [1, 2, 4], "TC": [1, 4], "ET": [4]}}


def _one(args):
    cid, image, label, version = args
    try:
        return {"case_id": cid, "version": version,
                **stats.case_stats(image, label, LABELS[version], REGIONS[version])}
    except Exception as e:  # noqa: BLE001
        return {"case_id": cid, "version": version, "issues": f"{e.__class__.__name__}: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    root = data_dir() / "raw" / "brats2021"
    if not (root / ".complete").is_file():
        raise SystemExit("brats2021 non téléchargé (pas de témoin .complete)")
    jobs = []
    for seg in sorted(root.rglob("*seg.nii.gz")):
        if seg.name.startswith("._"):
            continue
        cid = seg.name[: -len("seg.nii.gz")]
        version = "2023" if cid.endswith("-") else "2021"
        image = seg.parent / f"{cid}{'t1c' if version == '2023' else 't1ce'}.nii.gz"
        jobs.append((cid.rstrip("-_"), str(image), str(seg), version))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(list(pool.map(_one, jobs, chunksize=4)))
    split = SPLITS_DIR / "brats2021.csv"
    df["split"] = (df.merge(pd.read_csv(split)[["case_id", "split"]], on="case_id", how="left")["split"]
                   if split.is_file() else "non découpé")
    out = data_dir() / "stats"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "brats2021_cases.csv", index=False)
    print(f"brats2021 : {len(df)} cas, {int(df.get('issues', pd.Series(dtype=str)).notna().sum())} en erreur")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
