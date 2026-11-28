"""Wait until one more v2 model has the chosen labels (default cc, oc, q) for 2016-2021 and seeds 0-2, print it, exit.
Also exits when the laptop runner has finished. Used to report each model as it completes.

  python rev4/code/wait_v2_model.py --known lgb,tcn [--labels cc,oc]
"""
import argparse
from pathlib import Path
import time

OOF = Path(__file__).resolve().parents[1] / "results" / "bench" / "oof_v2"
YEARS = range(2016, 2022)
MODELS = ["mlp", "lstm", "gru", "tcn", "transformer", "mamba", "master", "lgb"]
SUFFIX = {"cc": ("", ""), "oc": ("__oc", "_oc"), "q": ("__q", "_q")}       # (neural cells, LightGBM cells)
CELLS = {}


def complete(m):
    return all((OOF / c / f"k{y}_s{s}.npz").exists() for c in CELLS[m] for y in YEARS for s in (0, 1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", default="")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--labels", default="cc,oc,q")
    args = ap.parse_args()
    for m in MODELS:
        CELLS[m] = tuple(m + SUFFIX[lab][m == "lgb"] for lab in args.labels.split(",") if lab)
    known = {m for m in args.known.split(",") if m}
    log = OOF / "_runner_logs" / "laptop_runner.log"
    while True:
        new = [m for m in MODELS if m not in known and complete(m)]
        if new:
            print("NEW_MODELS " + ",".join(new) + " | complete " + ",".join(m for m in MODELS if complete(m)), flush=True)
            return
        if log.exists() and "[runner] finished" in log.read_text(encoding="utf-8", errors="ignore"):
            print("RUNNER_FINISHED | complete " + ",".join(m for m in MODELS if complete(m)), flush=True)
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
