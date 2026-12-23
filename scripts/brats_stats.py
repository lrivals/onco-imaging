"""Statistiques par cas de BraTS (format 2023 ou 2021) : data/stats/brats2021_cases.csv.

    python scripts/brats_stats.py [--workers 2]

dataset_stats.py lit les jeux au format MSD (dataset.json) ; BraTS n'en a pas. Ce script retrouve les cas par leur
segmentation (`onco.data.brats.find_cases`), prend la séquence T1 avec injection comme image (géométrie et
intensités) et calcule, avec la même fonction que les autres jeux, les volumes des régions WT, TC et ET.
Labels bruts (`brats.RAW_LABELS`) : 2023 (BraTS-GLI-...) 1 nécrose, 2 œdème, 3 rehaussement ; 2021 (BraTS2021_...) :
4 au lieu de 3.
La colonne split vient de data/splits/brats2021.csv s'il existe (fait après la correspondance avec MSD, T19g).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from onco.data import brats, stats
from onco.paths import SPLITS_DIR, data_dir

LABELS, REGIONS = brats.RAW_LABELS, brats.RAW_REGIONS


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
    t1c = brats.CHANNELS.index("t1c")
    jobs = [(r.case_id, r.image[t1c], r.label, r.version) for r in brats.find_cases(root).itertuples()]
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
