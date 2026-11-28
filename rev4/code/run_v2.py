"""Runner for the v2 development experiments (LOCK_V2_KO.md 8, stage 2-3; KOSPI 2016-2021 only).

Splits every training cell into (cell, fold-year) jobs and runs them in parallel: GPU jobs on every visible GPU
(workers per GPU configurable), LightGBM jobs on the CPU. Longest jobs first. Resumable: bench_stage1.py skips seeds
whose files exist and reuses a fold's saved learning rate. With --deadline-min the runner stops launching jobs that
cannot finish in time, kills what is still running at the hard deadline and packs the results, so a cloud machine
never runs past its budget; unfinished jobs are finished later on another machine with the same command.

  python -u rev4/code/run_v2.py --preset laptop
  python -u rev4/code/run_v2.py --preset aws --deadline-min 100 --workers-per-gpu 2
  python -u rev4/code/run_v2.py --preset all            # everything that is still missing (any machine)
  python -u rev4/code/run_v2.py --preset laptop --labels cc,oc   # without the Qlib labels (2026-11-26: Qlib later)
  python -u rev4/code/run_v2.py --preset all --cells gru,gru__oc --order given   # explicit GPU cells, no CPU jobs
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

HERE = Path(__file__).resolve().parent
REV4 = HERE.parent
OOF = REV4 / "results" / "bench" / "oof_v2"
YEARS = (2016, 2017, 2018, 2019, 2020, 2021)
TRAIN_DAYS = {2016: 247, 2017: 493, 2018: 736, 2019: 979, 2020: 1225, 2021: 1474}
LABELS = {"cc": "", "oc": "__oc", "q": "__q"}
# laptop RTX 3050 seconds per epoch on the 2021 fold (smoke test 2026-11-26); used only to order and budget jobs
EPOCH_2021 = {"mlp": 2, "gru": 21, "lstm": 19, "tcn": 50, "transformer": 38, "mamba": 216, "master": 37,
              "master_csz": 37}
EPOCHS_PER_FIT, FITS_PER_FOLD = 15, 5         # measured on TCN 2016-2018 (2026-11-26; first guess was 6)

LAPTOP_NN = ["mlp", "gru", "lstm", "tcn", "transformer", "master"]
AWS_NN = ["mamba"]                             # memory-bound: needs the 24GB A10G GPUs (2026-11-26 timing)
CPU_CELLS = ["lgb", "lgb_oc", "lgb_q", "lgbmix_000_real", "lgbmix_100_real", "lgb_colog"]
EXTRA_NN = ["master_csz__q5"]                  # MASTER's own label, report only (Qlib family: runs with q)


def nn_cells(models, labels):
    return [m + LABELS[lab] for m in models for lab in labels]


def est_seconds(cell, year):
    if year == "2016-2021":
        return sum(est_seconds(cell, y) for y in YEARS)
    base = cell.split("__")[0]
    if base not in EPOCH_2021:                 # LightGBM
        return 15 * TRAIN_DAYS[year] / 1474 * 3
    return EPOCH_2021[base] * TRAIN_DAYS[year] / 1474 * EPOCHS_PER_FIT * FITS_PER_FOLD


def done(oof, cell, year):
    return all((oof / cell / f"k{year}_s{s}.npz").exists() for s in (0, 1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=("laptop", "aws", "all"), required=True)
    ap.add_argument("--oof", default=str(OOF))
    ap.add_argument("--gpus", default="auto", help="comma list of GPU ids or 'auto'")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--cpu-workers", type=int, default=1)
    ap.add_argument("--deadline-min", type=float, default=0, help="hard stop after this many minutes (0 = none)")
    ap.add_argument("--speedup", type=float, default=1.0, help="GPU speed relative to the laptop (budgeting only)")
    ap.add_argument("--pack", default="", help="tar.gz to write at the end (results + logs)")
    ap.add_argument("--granularity", choices=("auto", "cell", "year"), default="auto",
                    help="cell = one process per cell (data loaded once; one-GPU machines), year = one per fold")
    ap.add_argument("--labels", default="cc,oc,q", help="labels to train; without q the Qlib cells are left out")
    ap.add_argument("--cells", default="", help="explicit GPU cells (replaces the preset's cells; no CPU jobs)")
    ap.add_argument("--order", choices=("longest", "given"), default="longest",
                    help="job order: longest first, or the order of --cells (years longest first within a cell)")
    ap.add_argument("--min-best-epoch", type=int, default=0,
                    help="passed to bench_stage1.py (2 = never keep epoch-1 weights, 2026-11-27); 0 = trainer default")
    ap.add_argument("--no-skip", action="store_true",
                    help="with --deadline-min: launch jobs even if the estimate says they will not finish "
                         "(finished seeds are saved, so a killed job still leaves its completed seeds)")
    args = ap.parse_args()
    labels = [lab for lab in args.labels.split(",") if lab]
    extra = EXTRA_NN if "q" in labels else []
    cpu_all = [c for c in CPU_CELLS if c != "lgb_q" or "q" in labels]
    oof = Path(args.oof)
    oof.mkdir(parents=True, exist_ok=True)
    logdir = oof / "_runner_logs"
    logdir.mkdir(exist_ok=True)

    if args.preset == "laptop":
        gpu_cells, cpu_cells = nn_cells(LAPTOP_NN, labels) + extra, cpu_all
    elif args.preset == "aws":
        gpu_cells, cpu_cells = nn_cells(AWS_NN, labels), []
    else:
        gpu_cells, cpu_cells = nn_cells(LAPTOP_NN + AWS_NN, labels) + extra, cpu_all
    if args.cells:
        gpu_cells, cpu_cells = [c for c in args.cells.split(",") if c], []
    gran = args.granularity if args.granularity != "auto" else ("year" if args.preset == "aws" else "cell")

    def jobs(cells):
        if gran == "year":
            js = [(c, y) for c in cells for y in YEARS if not done(oof, c, y)]
        else:
            js = [(c, "2016-2021") for c in cells if not all(done(oof, c, y) for y in YEARS)]
        if args.order == "given":
            return sorted(js, key=lambda j: (cells.index(j[0]), -est_seconds(*j)))
        return sorted(js, key=lambda j: -est_seconds(*j))

    gpu_jobs, cpu_jobs = jobs(gpu_cells), jobs(cpu_cells)

    if args.gpus == "auto":
        try:
            n = int(subprocess.run([sys.executable, "-c", "import torch;print(torch.cuda.device_count())"],
                                   capture_output=True, text=True).stdout.strip() or 0)
        except Exception:  # noqa: BLE001
            n = 0
        gpus = [str(i) for i in range(n)]
    else:
        gpus = [g for g in args.gpus.split(",") if g]
    slots = [("gpu", g) for g in gpus for _ in range(args.workers_per_gpu)] + [("cpu", None)] * args.cpu_workers
    total_gpu = sum(est_seconds(*j) for j in gpu_jobs) / max(args.speedup, 1e-9)
    print(f"[runner] preset {args.preset}: {len(gpu_jobs)} GPU jobs (~{total_gpu / 3600:.1f} GPU-hours at speedup "
          f"{args.speedup}), {len(cpu_jobs)} CPU jobs, GPUs {gpus}, slots {len(slots)}", flush=True)

    t0 = time.time()
    deadline = t0 + args.deadline_min * 60 if args.deadline_min else None
    running = {}                                                # slot index -> (proc, job, start, handle)
    status = {"finished": [], "killed": [], "skipped_for_deadline": [], "failed": []}
    env_base = os.environ.copy()
    env_base.setdefault("PYTHONIOENCODING", "utf-8")

    def launch(i, kind, dev, job):
        cell, year = job
        env = env_base.copy()
        env["CUDA_VISIBLE_DEVICES"] = dev if kind == "gpu" else ""
        cmd = [sys.executable, "-u", "-X", "utf8", str(HERE / "bench_stage1.py"), "--match-params", "--models", cell,
               "--years", str(year), "--seeds", "0,1,2", "--out", str(oof)]
        if args.min_best_epoch:
            cmd += ["--min-best-epoch", str(args.min_best_epoch)]
        if kind == "cpu":
            cmd += ["--device", "cpu"]
        h = open(logdir / f"{cell}_k{year}.log", "a", encoding="utf-8")
        running[i] = (subprocess.Popen(cmd, stdout=h, stderr=subprocess.STDOUT, env=env), job, time.time(), h)
        print(f"[runner] {time.strftime('%H:%M:%S')} start {cell} k{year} on {kind} {dev or ''}", flush=True)

    while True:
        now = time.time()
        for i, (p, job, st, h) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                h.close()
                ok = rc == 0 and all(done(oof, job[0], y) for y in (YEARS if job[1] == "2016-2021" else [job[1]]))
                status["finished" if ok else "failed"].append([*job, rc, round((now - st) / 60, 1)])
                print(f"[runner] {time.strftime('%H:%M:%S')} {'done' if ok else 'FAILED'} {job[0]} k{job[1]} "
                      f"rc {rc} ({(now - st) / 60:.1f} min)", flush=True)
                del running[i]
        if len(status["failed"]) >= 3 and not status["finished"]:           # broken setup: stop, keep the budget
            print("[runner] three jobs failed before any finished: stopping (see _runner_logs)", flush=True)
            for i, (p, job, st, h) in running.items():
                p.kill()
                h.close()
                status["killed"].append(list(job))
            running.clear()
            break
        if deadline and now >= deadline:
            for i, (p, job, st, h) in running.items():
                p.kill()
                h.close()
                status["killed"].append(list(job))
                print(f"[runner] deadline: killed {job[0]} k{job[1]}", flush=True)
            running.clear()
            break
        for i, (kind, dev) in enumerate(slots):
            if i in running:
                continue
            queue = gpu_jobs if kind == "gpu" else cpu_jobs
            while queue:
                job = queue.pop(0)
                need = est_seconds(*job) / (args.speedup if kind == "gpu" else 1.0)
                if deadline and not args.no_skip and now + need * 1.2 > deadline:   # would not finish: later
                    status["skipped_for_deadline"].append(list(job))
                    continue
                launch(i, kind, dev, job)
                break
        if not running and not gpu_jobs and not cpu_jobs:
            break
        time.sleep(10)

    status["minutes"] = round((time.time() - t0) / 60, 1)
    status["missing_after_run"] = [[c, y] for c in gpu_cells + cpu_cells for y in YEARS if not done(oof, c, y)]
    (logdir / f"status_{args.preset}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
        json.dumps(status, indent=1), encoding="utf-8")
    print(f"[runner] finished in {status['minutes']} min; still missing: {len(status['missing_after_run'])} jobs",
          flush=True)
    if args.pack:
        def rename_log(ti):                     # keep the other machine's bench_stage1.log when merging
            if ti.name == "oof_v2/bench_stage1.log":
                ti.name = f"oof_v2/bench_stage1_{args.preset}.log"
            return ti
        with tarfile.open(args.pack, "w:gz") as tar:
            tar.add(oof, arcname="oof_v2", filter=rename_log)
        print(f"[runner] packed {args.pack}", flush=True)


if __name__ == "__main__":
    main()
