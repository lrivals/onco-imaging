"""Jeu synthétique minuscule (sphères dans du bruit) : essais locaux du notebook et tests.

Aucune donnée réelle. Arborescence et split comme un vrai jeu : images/, labels/ et un split
par patient (deux cas pour certains patients, pour exercer le regroupement)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from onco.data.splits import build_split, save_split


def make_synthetic(root: Path, n_patients: int = 10, shape=(48, 48, 32), seed: int = 0) -> Path:
    """Écrit le jeu dans `root` s'il n'y est pas ; renvoie le chemin du split."""
    root = Path(root)
    split_path = root / "split.csv"
    if (root / ".complete").is_file():
        return split_path
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1)
    rows = []
    for p in range(n_patients):
        for s in range(2 if p % 4 == 0 else 1):
            cid = f"SYN{p:03d}_{s}"
            centre = rng.uniform(0.3, 0.7, 3) * np.array(shape)
            radius = rng.uniform(4, 9)
            lab = (np.linalg.norm(grid - centre, axis=-1) < radius).astype(np.uint8)
            img = rng.normal(0, 1, shape).astype(np.float32) + 3.0 * lab
            affine = np.diag([1.0, 1.0, 1.5, 1.0])
            nib.save(nib.Nifti1Image(img, affine), str(root / "images" / f"{cid}.nii.gz"))
            nib.save(nib.Nifti1Image(lab, affine), str(root / "labels" / f"{cid}.nii.gz"))
            rows.append({"case_id": cid, "patient_id": f"SYN{p:03d}"})
    df = build_split(pd.DataFrame(rows), {"train": 0.7, "val": 0.15, "test": 0.15}, seed)
    save_split(df, split_path, dataset="synthetic", seed=seed)
    (root / ".complete").write_text(f"{len(rows)} cas\n")
    return split_path
