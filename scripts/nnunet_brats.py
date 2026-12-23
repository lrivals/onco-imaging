"""BraTS pour nnU-Net v2 (lot L7, P3) : conversion du dossier brut, puis pli unique après le plan.

    python scripts/nnunet_brats.py convert [--split-file F] [--brats-root R] [--raw D] [--copy]
    nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres -np 4 --verify_dataset_integrity
    python scripts/nnunet_brats.py splits [--split-file F] [--preprocessed D]

`--raw` et `--preprocessed` valent par défaut $nnUNet_raw et $nnUNet_preprocessed. Détails : onco.nnunet.
"""

from __future__ import annotations

import argparse
import os

from onco import nnunet
from onco.paths import SPLITS_DIR, data_dir, load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert", help="écrire Dataset501_BraTS2021 dans nnUNet_raw")
    c.add_argument("--brats-root", help="défaut : <DATA_DIR>/<root de brats2021 dans configs/data.yaml>")
    c.add_argument("--raw", default=os.environ.get("nnUNet_raw"))
    c.add_argument("--copy", action="store_true", help="copier les images au lieu de liens symboliques")
    s = sub.add_parser("splits", help="poser splits_final.json dans nnUNet_preprocessed")
    s.add_argument("--preprocessed", default=os.environ.get("nnUNet_preprocessed"))
    for p in (c, s):
        p.add_argument("--split-file", default=str(SPLITS_DIR / "brats2021.csv"))
    args = ap.parse_args(argv)
    if args.command == "convert":
        if not args.raw:
            raise SystemExit("--raw ou $nnUNet_raw requis")
        root = args.brats_root or data_dir() / load_config("data")["datasets"]["brats2021"]["root"]
        nnunet.convert(args.split_file, root, args.raw, copy=args.copy)
    else:
        if not args.preprocessed:
            raise SystemExit("--preprocessed ou $nnUNet_preprocessed requis")
        print(nnunet.write_splits_final(args.split_file, args.preprocessed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
