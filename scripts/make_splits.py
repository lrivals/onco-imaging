"""Splits 70/15/15 par patient, écrits dans data/splits/<jeu>.csv (+ .json).

    python scripts/make_splits.py msd_brain msd_liver lidc [--force]

- MSD : cas annotés de dataset.json (lu en local s'il est là, sinon en tête du tar MSD, en
  flux) ; un cas = un patient ; les cas imagesTs (sans label) restent hors split.
- LIDC-IDRI : scans de la base pylidc (1 018 séries CT, 1 010 patients) ; strate = le
  patient a au moins un nodule annoté ou non ; les patients à deux scanners restent groupés.
- BraTS 2021 (T19g) : cas trouvés sous data/raw/brats2021 ; patient = nom du cas sans le numéro d'examen (les
  seconds examens `-001` restent avec le premier). Le centre 18 de la table BraTS 2023 GLI va entier en
  `test_externe` (décision du 23/12) ; un patient présent dans MSD Brain (sujet de
  data/splits/correspondance/sujets.csv, écrit par scripts/match_msd_brats.py) prend le split de ses cas MSD dans
  data/splits/msd_brain.csv ; les autres patients complètent le 70/15/15. Strate (description seulement) :
  `centre_18`, `msd_brain` (patient aligné sur MSD) ou `brats_seul`.

Un split existant n'est jamais réécrit sans --force : il doit rester fixe. Si la liste des
cas change, le script le dit (empreinte différente) et s'arrête.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from onco.data import brats, lidc, msd
from onco.data import correspondance as corr
from onco.data.splits import (build_split, build_split_external, check_disjoint, load_split, patients_digest,
                              save_split)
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


EXTERNAL_SITE = 18
CORRESPONDANCE = SPLITS_DIR / "correspondance" / "sujets.csv"


def brats_sites(conf: dict) -> pd.Series:
    """case_id → numéro de centre, d'après la table BraTS 2023 GLI (jamais écrit dans un fichier versionné)."""
    tables = sorted((data_dir() / conf["root"]).glob("*Mapping*.xlsx"))
    if not tables:
        raise FileNotFoundError(f"table de correspondance BraTS absente de {data_dir() / conf['root']}")
    t = pd.read_excel(tables[0])
    t = t[t["BraTS2023"].notna()]
    site = next(c for c in t.columns if c.startswith("Site No"))
    return t.set_index(t["BraTS2023"].astype(str))[site].astype(int)


def brats_cases(conf: dict) -> tuple[pd.DataFrame, str, set, dict]:
    """Cas BraTS, patients du centre externe, splits imposés par MSD Brain."""
    cases = brats.find_cases(data_dir() / conf["root"])[["case_id", "patient_id"]]
    sites = brats_sites(conf)
    missing = sorted(set(cases["case_id"]) - set(sites.index))
    if missing:
        raise ValueError(f"cas sans centre dans la table : {missing[:5]}")
    cases["site"] = cases["case_id"].map(sites)
    per_patient = cases.groupby("patient_id")["site"].nunique()
    if (per_patient > 1).any():
        raise ValueError(f"patients dans deux centres : {list(per_patient[per_patient > 1].index)[:5]}")
    external = set(cases.loc[cases["site"] == EXTERNAL_SITE, "patient_id"])
    msd_split = load_split(SPLITS_DIR / "msd_brain.csv").set_index("case_id")["split"].to_dict()
    subject = corr.subjects_from_table(corr.load_csv(CORRESPONDANCE))
    fixed = corr.forced_splits(subject, msd_split)
    clash = sorted(external & set(fixed))
    if clash:
        raise ValueError(f"patients du centre {EXTERNAL_SITE} liés à MSD Brain : {clash[:5]}")
    cases["stratum"] = cases["patient_id"].map(
        lambda p: f"centre_{EXTERNAL_SITE}" if p in external else ("msd_brain" if p in fixed else "brats_seul"))
    source = (f"cas de data/raw/brats2021 ; centre {EXTERNAL_SITE} de la table BraTS 2023 GLI en test_externe ; "
              "patients de MSD Brain alignés sur data/splits/msd_brain.csv (data/splits/correspondance/sujets.csv)")
    return cases[["case_id", "patient_id", "stratum"]], source, external, fixed


def check_brats_alignment(df: pd.DataFrame) -> None:
    """Contrôle croisé avec MSD Brain, hors sujets déjà répartis sur plusieurs splits MSD (fuite interne à MSD)."""
    subj = corr.load_csv(CORRESPONDANCE)
    clean = subj[subj["msd_splits"].str.split().map(len) <= 1]
    same = corr.same_patient_map(corr.subjects_from_table(clean))
    check_disjoint({"msd_brain": load_split(SPLITS_DIR / "msd_brain.csv"), "brats2021": df}, same)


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
        elif conf["kind"] == "brats":
            cases, source, external, fixed = brats_cases(conf)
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
        if conf["kind"] == "brats":
            df = build_split_external(cases, ratios, seed, external=external, fixed=fixed)
            check_brats_alignment(df)
            extra = {"test_externe": f"centre {EXTERNAL_SITE}", "patients_alignes_msd_brain": len(fixed)}
        else:
            df, extra = build_split(cases, ratios, seed), {}
        summary = save_split(df, path, dataset=name, seed=seed, ratios=ratios, source=source,
                             unit="patient", **extra)
        print(f"{name}: {json.dumps(summary['per_split'], ensure_ascii=False)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
