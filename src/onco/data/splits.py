"""Découpage entraînement / validation / test **par patient** (jamais par image ou par coupe).

Un split est un tableau d'une ligne par cas (`case_id`, `patient_id`, `split`, `stratum`) :
tous les cas d'un même patient (plusieurs scanners, plusieurs dates) tombent dans le même
split. `check_no_leak` refuse tout patient présent dans deux splits ; il tourne dans les
tests sur les fichiers de data/splits/.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
EXTERNAL = "test_externe"  # cas tenus hors du 70/15/15 (BraTS : centre 18, décision du 23/12)
KNOWN_SPLITS = (*SPLITS, EXTERNAL)
COLUMNS = ["case_id", "patient_id", "split", "stratum"]


class SplitLeakError(ValueError):
    """Un patient apparaît dans plusieurs splits."""


def split_counts(n: int, ratios: Mapping[str, float]) -> dict[str, int]:
    """Effectifs entiers par split, par plus forts restes (la somme vaut toujours n)."""
    total = sum(ratios[s] for s in SPLITS)
    exact = {s: n * ratios[s] / total for s in SPLITS}
    counts = {s: int(np.floor(exact[s])) for s in SPLITS}
    rest = n - sum(counts.values())
    for s in sorted(SPLITS, key=lambda s: (-(exact[s] - counts[s]), SPLITS.index(s)))[:rest]:
        counts[s] += 1
    return counts


def assign_patients(patients: Iterable[str], ratios: Mapping[str, float], seed: int,
                    strata: Mapping[str, str] | None = None) -> dict[str, str]:
    """Attribue chaque patient à un split, de façon déterministe (graine, liste triée).

    Avec `strata` (patient → strate), les proportions sont tenues dans chaque strate."""
    patients = sorted(set(patients))
    strata = strata or {}
    groups: dict[str, list[str]] = {}
    for p in patients:
        groups.setdefault(str(strata.get(p, "all")), []).append(p)
    out: dict[str, str] = {}
    for stratum in sorted(groups):
        members = groups[stratum]
        rng = np.random.default_rng([seed, zlib.crc32(stratum.encode())])
        order = [members[i] for i in rng.permutation(len(members))]
        counts = split_counts(len(order), ratios)
        start = 0
        for s in SPLITS:
            for p in order[start:start + counts[s]]:
                out[p] = s
            start += counts[s]
    return out


def build_split(cases: pd.DataFrame, ratios: Mapping[str, float], seed: int) -> pd.DataFrame:
    """`cases` : colonnes case_id, patient_id et, en option, stratum (au niveau patient)."""
    cases = cases.copy()
    if "stratum" not in cases:
        cases["stratum"] = "all"
    if cases["case_id"].duplicated().any():
        raise ValueError("case_id en double")
    per_patient = cases.groupby("patient_id")["stratum"].nunique()
    if (per_patient > 1).any():
        raise ValueError(f"strate différente selon le cas pour {list(per_patient[per_patient > 1].index)[:5]}")
    strata = cases.drop_duplicates("patient_id").set_index("patient_id")["stratum"].astype(str)
    assignment = assign_patients(cases["patient_id"], ratios, seed, strata.to_dict())
    cases["split"] = cases["patient_id"].map(assignment)
    order = {s: i for i, s in enumerate(SPLITS)}
    out = cases.assign(_o=cases["split"].map(order)).sort_values(["_o", "patient_id", "case_id"])
    out = out[COLUMNS].reset_index(drop=True)
    check_no_leak(out)
    return out


def assign_with_fixed(patients: Iterable[str], ratios: Mapping[str, float], seed: int,
                      fixed: Mapping[str, str]) -> dict[str, str]:
    """Comme `assign_patients`, sans strate, quand une partie des patients a déjà son split (`fixed`).

    Les effectifs visés portent sur tous les patients (`split_counts`) ; les patients libres comblent ce qui
    manque à chaque split après les patients imposés. Si un split est déjà trop plein, les libres se répartissent
    entre les autres au prorata de ce qui leur manque."""
    patients = sorted(set(patients))
    fixed = {p: s for p, s in fixed.items() if p in set(patients)}
    unknown = set(fixed.values()) - set(SPLITS)
    if unknown:
        raise ValueError(f"split imposé inconnu : {sorted(unknown)}")
    target = split_counts(len(patients), ratios)
    imposed = {s: sum(1 for v in fixed.values() if v == s) for s in SPLITS}
    free = [p for p in patients if p not in fixed]
    missing = {s: max(0, target[s] - imposed[s]) for s in SPLITS}
    if sum(missing.values()) != len(free):
        weights = missing if sum(missing.values()) > 0 else dict(ratios)
        missing = split_counts(len(free), weights)
    rng = np.random.default_rng([seed, zlib.crc32(b"fixed")])
    order = [free[i] for i in rng.permutation(len(free))]
    out = dict(fixed)
    start = 0
    for s in SPLITS:
        for p in order[start:start + missing[s]]:
            out[p] = s
        start += missing[s]
    return out


def build_split_external(cases: pd.DataFrame, ratios: Mapping[str, float], seed: int,
                         external: Iterable[str] = (), fixed: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Split avec un ensemble externe : les patients de `external` vont entiers en `test_externe`, les autres en
    train/val/test (`assign_with_fixed`, avec les splits imposés de `fixed`). La colonne `stratum` de `cases`
    est recopiée telle quelle (description, pas de stratification)."""
    cases = cases.copy()
    if "stratum" not in cases:
        cases["stratum"] = "all"
    if cases["case_id"].duplicated().any():
        raise ValueError("case_id en double")
    external = set(external)
    fixed = dict(fixed or {})
    clash = sorted(external & set(fixed))
    if clash:
        raise ValueError(f"patients à la fois externes et imposés : {clash[:5]}")
    inner = sorted(set(cases["patient_id"]) - external)
    assignment = assign_with_fixed(inner, ratios, seed, fixed)
    assignment.update({p: EXTERNAL for p in external})
    cases["split"] = cases["patient_id"].map(assignment)
    order = {s: i for i, s in enumerate(KNOWN_SPLITS)}
    out = cases.assign(_o=cases["split"].map(order)).sort_values(["_o", "patient_id", "case_id"])
    out = out[COLUMNS].reset_index(drop=True)
    check_no_leak(out)
    return out


def split_digest(df: pd.DataFrame) -> str:
    """Empreinte du split lui-même (cas, patient, ensemble) : change dès qu'un cas change d'ensemble."""
    text = "\n".join(sorted(f"{c}\t{p}\t{s}" for c, p, s in zip(df["case_id"], df["patient_id"], df["split"])))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_no_leak(df: pd.DataFrame) -> None:
    """Lève SplitLeakError si un patient a des cas dans plusieurs splits, si un split est
    inconnu, ou si un patient_id manque (NaN ou chaîne vide, selon la lecture du csv)."""
    unknown = set(df["split"].astype(str)) - set(KNOWN_SPLITS)
    if unknown:
        raise SplitLeakError(f"split inconnu : {sorted(unknown)}")
    if df["patient_id"].isna().any() or df["patient_id"].astype(str).str.strip().eq("").any():
        raise SplitLeakError("patient_id manquant")
    n = df.groupby("patient_id")["split"].nunique()
    leaked = sorted(n[n > 1].index)
    if leaked:
        raise SplitLeakError(f"{len(leaked)} patient(s) dans plusieurs splits : {leaked[:10]}")


def check_disjoint(splits: Mapping[str, pd.DataFrame],
                   same_patient: Mapping[tuple[str, str], str] | None = None) -> None:
    """Contrôle entre jeux qui partagent des patients (ex. MSD Brain et BraTS) : un même patient
    (clé commune `same_patient[(jeu, patient_id)]`) doit tomber dans le même split partout."""
    if not same_patient:
        return
    seen: dict[str, tuple[str, str]] = {}
    for name, df in splits.items():
        for pid, split in df.drop_duplicates("patient_id")[["patient_id", "split"]].itertuples(index=False):
            key = same_patient.get((name, pid))
            if key is None:
                continue
            if key in seen and seen[key][1] != split:
                raise SplitLeakError(f"patient {key} : {seen[key][0]}={seen[key][1]}, {name}={split}")
            seen.setdefault(key, (name, split))


def patients_digest(df: pd.DataFrame) -> str:
    """Empreinte de la liste des cas, pour savoir si le split correspond encore aux données."""
    text = "\n".join(sorted(f"{c}\t{p}" for c, p in zip(df["case_id"], df["patient_id"])))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def save_split(df: pd.DataFrame, path: Path, **meta) -> dict:
    """Écrit <path> (.csv) et, à côté, le même nom en .json (graine, proportions, effectifs,
    empreinte)."""
    check_no_leak(df)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    per_stratum = {}
    for k, g in df.drop_duplicates("patient_id").groupby("stratum"):
        per_stratum[str(k)] = {s: int((g["split"] == s).sum()) for s in KNOWN_SPLITS
                               if s in SPLITS or (g["split"] == s).any()}
    summary = {
        **meta,
        "cases": int(len(df)),
        "patients": int(df["patient_id"].nunique()),
        "per_split": {s: {"cases": int((df["split"] == s).sum()),
                          "patients": int(df.loc[df["split"] == s, "patient_id"].nunique())}
                      for s in KNOWN_SPLITS if s in SPLITS or (df["split"] == s).any()},
        "patients_per_stratum": per_stratum,
        "digest": patients_digest(df),
        "split_digest": split_digest(df),
    }
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    return summary


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    check_no_leak(df)
    return df


def cases_of(df: pd.DataFrame, split: str) -> list[str]:
    return df.loc[df["split"] == split, "case_id"].tolist()
