"""Model search evaluator (rev4/poster/MODEL_SEARCH_PROTOCOL_KO.md, fixed 2026-11-23). Development years only.

For each candidate: open-entry (primary) and close-entry Rank IC, top-50 net, paired daily dRankIC vs the reference
champion with Newey-West t and one-sided p, on 2016-2019 (selection) and 2020-2021 (check). A candidate may cover only
some years (screening on 2016-2019 folds); each comparison uses the days both forecasts cover.
Adopt (protocol section 3): d(2016-2019) > 0, one-sided p < 0.05, and d(2020-2021) > 0 (pending if not yet trained).
Every evaluated candidate is appended to rev4/results/model_search/log.csv.

  python -u -X utf8 rev4/code/r4_model_search_eval.py --ref nn_full_rank --cands nn_r1_rank,nn_p0_rank --family ours
  names: ours (= oof/nn), nn_* (oof/<name>), lgb* (bench/oof/<name>), anomaly
"""
import argparse
import datetime as dt
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_common import RESULTS, load_data4  # noqa: E402
import bench_eval  # noqa: E402
from bench_eval import COST_BP, SIGNALS, anomaly_composite, daily_cs, nw_t  # noqa: E402
from r4_explore_bigmoves import LAST_DEV  # noqa: E402

OUT = RESULTS / "model_search"
YEARS = list(bench_eval.YEARS)
assert max(YEARS) <= 2021, "development years only"


def folder(name):
    if name == "ours":
        return RESULTS / "oof" / "nn"
    if name.startswith("nn_"):
        return RESULTS / "oof" / name
    return RESULTS / "bench" / "oof" / name


def load_partial(name, data, seeds=(0, 1, 2)):
    """Seed-mean forecasts for every year whose seeds are all on disk; NaN elsewhere."""
    Z = np.full(data.cap.shape, np.nan, np.float32)
    years = []
    for k in YEARS:
        files = [folder(name) / f"k{k}_s{s}.npz" for s in seeds]
        if not all(f.exists() for f in files):
            continue
        rs, days = [], None
        for f in files:
            z = np.load(f, allow_pickle=False)
            days, lengths = z["days"], z["lengths"]
            rs.append(z["r"])
        r = np.mean(rs, axis=0)
        off = np.r_[0, np.cumsum(lengths)]
        for i, d in enumerate(days):
            Z[d, data.members[d]] = r[off[i]:off[i + 1]]
        years.append(k)
    return Z, years


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--family", default="ours", choices=("ours", "baseline", "ensemble"))
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    pd.set_option("display.width", 250)
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data4()
    F = list(data.features)
    raw = {s: data.stock[:, :, F.index(s)].astype(np.float64) for s in set(SIGNALS + ["Change", "Gap"]) if s in F}
    days = np.concatenate([data.expanding(k)[1] for k in YEARS])
    assert data.next_dates[days].max() <= LAST_DEV, "development years only"
    yrs = data.years[days]
    R = {"cc": data.firm_y.astype(np.float64), "oc": np.full(data.cap.shape, np.nan)}
    for d in days:
        R["oc"][d] = 100 * ((1 + raw["Change"][d + 1]) / (1 + raw["Gap"][d + 1]) - 1)
    names = [args.ref] + [c for c in args.cands.split(",") if c and c != args.ref]
    Zs, cover = {}, {}
    for n in names:
        if n == "anomaly":
            bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
            Zs[n], cover[n] = anomaly_composite(data, raw)[0], YEARS
        else:
            Zs[n], cover[n] = load_partial(n, data)
        print(f"{n}: years {cover[n]}", flush=True)
    cs = {c: daily_cs(Zs, R[c], days, data) for c in ("oc", "cc")}
    sel = {"2016_2019": yrs <= 2019, "2020_2021": yrs >= 2020}
    rows = []
    for n in names:
        o = cs["oc"][n]
        net = o["topk"] - 2 * COST_BP / 100      # open entry: full round trip every day (corrected 2026-11-24)
        r = {"time": dt.datetime.now().strftime("%m-%d %H:%M"), "family": args.family, "model": n, "ref": args.ref,
             "years": ",".join(map(str, cover[n])), "note": args.note}
        for p, s in sel.items():
            r[f"oc_{p}"] = np.nanmean(o["rank_ic"][s])
            r[f"cc_{p}"] = np.nanmean(cs["cc"][n]["rank_ic"][s])
            r[f"top50net_{p}"] = 252 * np.nanmean(net[s])
            if n != args.ref:
                x = o["rank_ic"][s] - cs["oc"][args.ref]["rank_ic"][s]
                ok = np.isfinite(x)
                r[f"d_{p}"] = np.nanmean(x) if ok.any() else np.nan
                r[f"t_{p}"] = nw_t(x) if ok.sum() > 10 else np.nan
        if n != args.ref:
            p1 = 1 - stats.norm.cdf(r["t_2016_2019"]) if np.isfinite(r.get("t_2016_2019", np.nan)) else np.nan
            r["p_2016_2019"] = p1
            screen = bool(r["d_2016_2019"] > 0 and p1 < 0.05)
            if not screen:
                r["adopt"] = "no"
            elif not np.isfinite(r.get("d_2020_2021", np.nan)):
                r["adopt"] = "pending 2020-2021"
            else:
                r["adopt"] = "YES" if r["d_2020_2021"] > 0 else "no (2020-2021)"
        else:
            r["adopt"] = "reference"
        rows.append(r)
    res = pd.DataFrame(rows)
    log = OUT / "log.csv"
    res.to_csv(log, mode="a", header=not log.exists(), index=False)
    cols = ["model", "years", "oc_2016_2019", "oc_2020_2021", "d_2016_2019", "t_2016_2019", "p_2016_2019",
            "d_2020_2021", "t_2020_2021", "cc_2016_2019", "top50net_2016_2019", "top50net_2020_2021", "adopt"]
    print(res[[c for c in cols if c in res]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
