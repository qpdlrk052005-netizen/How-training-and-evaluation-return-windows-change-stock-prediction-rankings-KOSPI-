"""Wait until one more v2 model has all three labels (cc, oc, q) for 2016-2021 and seeds 0-2, print it and exit.
Also exits when the laptop runner has finished. Used to report each model as it completes.

  python rev4/code/wait_v2_model.py --known lgb,tcn
"""
import argparse
from pathlib import Path
import time

OOF = Path(__file__).resolve().parents[1] / "results" / "bench" / "oof_v2"
YEARS = range(2016, 2022)
MODELS = ["mlp", "lstm", "gru", "tcn", "transformer", "mamba", "master", "lgb"]
CELLS = {m: (m, f"{m}__oc", f"{m}__q") for m in MODELS if m != "lgb"} | {"lgb": ("lgb", "lgb_oc", "lgb_q")}


def complete(m):
    return all((OOF / c / f"k{y}_s{s}.npz").exists() for c in CELLS[m] for y in YEARS for s in (0, 1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", default="")
    ap.add_argument("--poll", type=int, default=60)
    args = ap.parse_args()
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
