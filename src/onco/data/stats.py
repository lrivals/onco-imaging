"""Statistiques des jeux : géométrie, intensités, classes, déséquilibre, taille des lésions (T18).

`case_stats` lit un cas (image + label NIfTI) et rend une ligne ; `summary_markdown` agrège
un tableau de cas en tableaux lisibles (médiane [Q1-Q3], min-max), par split si la colonne
split est là. Les volumes sont en mL, les lésions sont les composantes connexes (26-voisins)
de chaque région.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

STRUCT26 = np.ones((3, 3, 3), bool)


def _q(values, qs=(1, 50, 99)) -> list[float]:
    return [float(v) for v in np.percentile(values, qs)] if len(values) else [np.nan] * len(qs)


def case_stats(image_path, label_path=None, labels: Mapping | None = None,
               regions: Mapping[str, Sequence[int]] | None = None) -> dict:
    img = nib.load(str(image_path))
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    voxel_ml = float(np.prod(zooms)) / 1000.0
    data = np.asanyarray(img.dataobj)
    channels = data.shape[3] if data.ndim == 4 else 1
    row = {
        "shape": "x".join(str(s) for s in data.shape[:3]),
        "nx": data.shape[0], "ny": data.shape[1], "nz": data.shape[2], "channels": channels,
        "sx": zooms[0], "sy": zooms[1], "sz": zooms[2],
        "axcodes": "".join(nib.aff2axcodes(img.affine)),
        "extent_z_mm": data.shape[2] * zooms[2],
    }
    for c in range(channels):
        ch = data[..., c] if data.ndim == 4 else data
        vals = ch[ch != 0] if ch.min() >= 0 else ch.ravel()  # IRM : hors fond nul ; CT : tout
        sample = vals[:: max(1, vals.size // 2_000_000)]
        p1, p50, p99 = _q(sample)
        row.update({f"c{c}_p1": p1, f"c{c}_p50": p50, f"c{c}_p99": p99})
    del data
    if label_path is None:
        return row
    lab = np.asanyarray(nib.load(str(label_path)).dataobj).astype(np.int16)
    if lab.shape[:3] != tuple(row[k] for k in ("nx", "ny", "nz")):
        row["issues"] = "label_de_forme_differente"
        return row
    total = lab.size
    present = np.unique(lab)
    for value in (labels or {int(v): str(v) for v in present}):
        n = int((lab == int(value)).sum())
        row[f"label{int(value)}_voxels"] = n
    row["foreground_fraction"] = float((lab > 0).sum()) / total
    row["unexpected_labels"] = ",".join(str(int(v)) for v in present if labels and int(v) not in {int(k) for k in labels})
    for name, values in (regions or {}).items():
        mask = np.isin(lab, list(values))
        n = int(mask.sum())
        row[f"{name}_ml"] = n * voxel_ml
        row[f"{name}_fraction"] = n / total
        if n:
            comps, k = ndimage.label(mask, structure=STRUCT26)
            sizes = np.bincount(comps.ravel())[1:] * voxel_ml
            row[f"{name}_lesions"] = int(k)
            row[f"{name}_largest_ml"] = float(sizes.max())
            row[f"{name}_smallest_ml"] = float(sizes.min())
        else:
            row[f"{name}_lesions"] = 0
            row[f"{name}_largest_ml"] = row[f"{name}_smallest_ml"] = 0.0
    return row


def fmt(v: float, digits: int = 2) -> str:
    """Entiers sans décimale, grands nombres sans décimale, petits en chiffres significatifs."""
    if pd.isna(v):
        return "—"
    if float(v).is_integer() or abs(v) >= 1000:
        return f"{v:,.0f}".replace(",", " ")
    if abs(v) >= 1:
        return f"{v:.{digits}f}"
    return f"{v:.{max(digits, 2)}g}"


def describe(series: pd.Series, digits: int = 2) -> str:
    """'médiane [Q1 ; Q3] (min ; max)' d'une colonne numérique."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if not len(s):
        return "—"
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    f = lambda v: fmt(v, digits)  # noqa: E731
    return f"{f(med)} [{f(q1)} ; {f(q3)}] ({f(s.min())} ; {f(s.max())})"


def table(df: pd.DataFrame, columns: Mapping[str, str], by: str | None = "split", digits: int = 2) -> str:
    """Tableau markdown : une ligne par variable, une colonne par groupe (+ « tous »)."""
    groups = [("tous", df)]
    if by and by in df:
        order = [g for g in ("train", "val", "test") if g in set(df[by])] or sorted(set(df[by]))
        groups += [(g, df[df[by] == g]) for g in order]
    head = "| Variable | " + " | ".join(f"{g} (n={len(d)})" for g, d in groups) + " |"
    sep = "|---|" + "---|" * len(groups)
    lines = [head, sep]
    for col, label in columns.items():
        if col not in df:
            continue
        lines.append(f"| {label} | " + " | ".join(describe(d[col], digits) for _, d in groups) + " |")
    return "\n".join(lines)


def counts(series: pd.Series) -> str:
    vc = series.value_counts(dropna=False)
    total = int(vc.sum())
    return ", ".join(f"{k} : {int(v)} ({100 * v / total:.0f} %)" for k, v in vc.items())
