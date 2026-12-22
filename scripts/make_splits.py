"""Splits 70/15/15 par patient, écrits dans data/splits/<jeu>.csv (+ .json).

    python scripts/make_splits.py msd_brain msd_liver lidc [--force]

- MSD : cas annotés de dataset.json (lu en local s'il est là, sinon en tête du tar MSD, en
  flux) ; un cas = un patient ; les cas imagesTs (sans label) restent hors split.
- LIDC-IDRI : scans de la base pylidc (1 018 séries CT, 1 010 patients) ; strate = le
  patient a au moins un nodule annoté ou non ; les patients à deux scanners restent groupés.

Un split existant n'est jamais réécrit sans --force : il doit rester fixe. Si la liste des
cas change, le script le dit (empreinte différente) et s'arrête.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from onco.data import lidc, msd
from onco.data.splits import build_split, load_split, patients_digest, save_split
from onco.paths import SPLITS_DIR, data_dir, load_config


def msd_cases(name: str, conf: dict) -> tuple[pd.DataFrame, str]:
    local = data_dir() / conf["root"] / "dataset.json"
    if local.is_file():
        meta, source = msd.read_index(local), "dataset.json local"
    else:
        meta, source = msd.fetch_dataset_json(conf["task"]), "dataset.json lu en tête du tar MSD"
    return msd.training_cases(meta)[["case_id", "patient_id"]], source


def lidc_cases() -> tuple[pd.DataFrame, str]:
    pl = lidc.load_pylidc()
    scans = lidc.scan_table(pl)
    annotated = scans.loc[scans["n_annotations"] > 0, "patient_id"]
    strata = {p: ("nodule" if p in set(annotated) else "sans_nodule") for p in scans["patient_id"]}
    cases = scans[["case_id", "patient_id"]].copy()
    cases["stratum"] = cases["patient_id"].map(strata)
    return cases, "base d'annotations pylidc (scans CT de LIDC-IDRI)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--force", action="store_true", help="réécrire un split existant")
    args = ap.parse_args(argv)
    config = load_config("data")
    seed, ratios = config["splits"]["seed"], config["splits"]["ratios"]
    status = 0
    for name in args.datasets:
        conf = config["datasets"][name]
        if conf["kind"] == "msd":
            cases, source = msd_cases(name, conf)
        elif conf["kind"] == "lidc":
            cases, source = lidc_cases()
        else:
            print(f"{name}: pas de liste de cas disponible (jeu absent)", file=sys.stderr)
            status = 1
            continue
        path = SPLITS_DIR / f"{name}.csv"
        if path.is_file() and not args.force:
            old = load_split(path)
            if patients_digest(old) == patients_digest(cases.assign(split="")):
                print(f"{name}: split déjà fixé, inchangé ({path.relative_to(SPLITS_DIR.parents[1])})")
            else:
                print(f"{name}: la liste des cas a changé depuis le split fixé ; relancer avec --force "
                      "seulement après avoir compris pourquoi", file=sys.stderr)
                status = 1
            continue
        df = build_split(cases, ratios, seed)
        summary = save_split(df, path, dataset=name, seed=seed, ratios=ratios, source=source,
                             unit="patient")
        print(f"{name}: {json.dumps(summary['per_split'], ensure_ascii=False)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
