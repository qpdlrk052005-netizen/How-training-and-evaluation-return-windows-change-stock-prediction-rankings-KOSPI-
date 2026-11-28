"""Find the deep-model cell-folds whose training kept epoch-1 weights (old rule), and move them aside for a rerun.

Rule change (2026-11-27, before the B freeze, decided on dev evidence; V2_DEV_RUN_KO.md): epoch-1 weights are never
kept and patience is counted from epoch 2 (bench_stage1.py --min-best-epoch 2). Under patience 2, a fit that stopped
at epoch 3 or earlier kept its epoch-1 weights. Every other fit is unchanged by the new rule, so only the cell-folds
that contain such a fit (learning-rate trials with seed 0, or seeds 1-2) are retrained: the whole fold (learning-rate
search + 3 seeds), since the chosen learning rate can change. Files written under the new rule carry
"min_best_epoch" and are never selected again.

  python rev4/code/rerun_epoch1.py            # list only
  python rev4/code/rerun_epoch1.py --move     # move the files to oof_v2_legacy_epoch1/<cell>/ and print the cells
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
OOF = HERE.parent / "results" / "bench" / "oof_v2"
LEGACY = HERE.parent / "results" / "bench" / "oof_v2_legacy_epoch1"
YEARS = (2016, 2017, 2018, 2019, 2020, 2021)
OLD_STOP = 3                                   # patience 2: stopping at epoch <= 3 means epoch-1 weights were kept


def fits(cell_dir, k):
    """(what, stop epoch, rule) for every fit of one cell-fold; rule None = written before the rule existed."""
    out = []
    lr_file = cell_dir / f"k{k}_lr.json"
    if lr_file.exists():
        d = json.loads(lr_file.read_text())
        out += [(f"lr {t['lr']:g} seed 0", t["epochs"], d.get("min_best_epoch")) for t in d["trials"]]
    for s in (1, 2):
        f = cell_dir / f"k{k}_s{s}.npz"
        if f.exists():
            info = json.loads(str(np.load(f, allow_pickle=False)["info"]))
            if "history" in info:
                out.append((f"seed {s}", len(info["history"]), info.get("min_best_epoch")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=str(OOF))
    ap.add_argument("--move", action="store_true")
    args = ap.parse_args()
    oof = Path(args.oof)
    hit = []
    for cell_dir in sorted(p for p in oof.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for k in YEARS:
            fs = fits(cell_dir, k)
            bad = [f for f in fs if (f[2] or 1) < 2 and f[1] <= OLD_STOP]
            if bad:
                hit.append((cell_dir.name, k, bad))
    print(f"cell-folds that kept epoch-1 weights: {len(hit)} ({sum(len(b) for _, _, b in hit)} fits)")
    for cell, k, bad in hit:
        print(f"  {cell} k{k}: " + ", ".join(f"{w} stopped at epoch {e}" for w, e, _ in bad))
    if args.move:
        for cell, k, _ in hit:
            dst = LEGACY / cell
            dst.mkdir(parents=True, exist_ok=True)
            for f in [oof / cell / f"k{k}_lr.json"] + [oof / cell / f"k{k}_s{s}.npz" for s in (0, 1, 2)]:
                if f.exists():
                    shutil.move(str(f), str(dst / f.name))
        print("moved to", LEGACY)
    print("CELLS " + ",".join(sorted({c for c, _, _ in hit})))


if __name__ == "__main__":
    main()
