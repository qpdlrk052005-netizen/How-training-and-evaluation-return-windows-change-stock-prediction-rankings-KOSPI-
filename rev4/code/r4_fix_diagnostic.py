"""Leak check after the external review (2026-11-25). Development years only (KOSPI 2016-2021); test years stay locked.

Question: how much do the development-year LightGBM results move when the DART timing leak is fixed (amounts usable
only after the filing they come from; r4_ingest.py), and, as a robustness check, when the investor flows are also
lagged one session? Same settings as the paper, only the processed data differ.

Run once per data version (r4_common reads R4_PROCESSED at import):
  R4_PROCESSED=<dir> python -u -X utf8 rev4/code/r4_fix_diagnostic.py --tag <name> --oof <bench oof dir>
then
  python -u -X utf8 rev4/code/r4_fix_diagnostic.py --compare base,fix,fix_lag1
Cells: lgb (cc raw), lgb_rank (cc rank), lgb_oc (oc raw), lgb_ocrank (oc rank), lgbmix_100_{real,perm,match}; the
composite (16 signals, cc-IC weights) is rebuilt from the same data version. One common sample per version: firm-days
where every forecast and both r_oc and r_cc exist.
Output: rev4/results/fix_check/<tag>_daily.npz, <tag>_summary.csv, <tag>_meta.json; compare.csv
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_common import RESULTS  # noqa: E402
from bench_eval import nw_t  # noqa: E402

OUT = RESULTS / "fix_check"
MODELS = ["lgb", "lgb_rank", "lgb_oc", "lgb_ocrank", "lgbmix_100_real", "lgbmix_100_perm", "lgbmix_100_match"]
PERIODS = {"2016_2019": lambda y: y <= 2019, "2020_2021": lambda y: y >= 2020}


def load(folder, name, data, years, seeds=(0, 1, 2)):
    Z = np.full(data.cap.shape, np.nan, np.float32)
    for k in years:
        rs, days, lengths = [], None, None
        for s in seeds:
            z = np.load(folder / name / f"k{k}_s{s}.npz", allow_pickle=False)
            days, lengths = z["days"], z["lengths"]
            rs.append(z["r"])
        r = np.mean(rs, axis=0)
        off = np.r_[0, np.cumsum(lengths)]
        for i, d in enumerate(days):
            Z[d, data.members[d]] = r[off[i]:off[i + 1]]
    return Z


def run(tag, oof):
    from r4_common import PROCESSED, load_data4
    import bench_eval
    from bench_eval import SIGNALS, anomaly_composite
    from r4_explore_bigmoves import LAST_DEV
    from r4_model_search_eval import YEARS
    from r4_fin_eval import daily
    data, info = load_data4()
    F = list(data.features)
    raw = {s: data.stock[:, :, F.index(s)].astype(np.float64) for s in set(SIGNALS + ["Change", "Gap"]) if s in F}
    days = np.concatenate([data.expanding(k)[1] for k in YEARS])
    assert data.next_dates[days].max() <= LAST_DEV, "development years only"
    yrs = data.years[days]
    R_oc = np.full(data.cap.shape, np.nan)
    for d in days:
        R_oc[d] = 100 * ((1 + raw["Change"][d + 1]) / (1 + raw["Gap"][d + 1]) - 1)
    R_cc = np.full(data.cap.shape, np.nan)
    R_cc[days] = data.firm_y[days]
    bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
    comp, weights = anomaly_composite(data, raw)
    Zs = {"composite": comp} | {m: load(Path(oof), m, data, YEARS) for m in MODELS}
    ic_oc, _, used, uni = daily(Zs, R_oc, days, data, require=(R_cc,))
    ic_cc, _, _, _ = daily(Zs, R_cc, days, data, require=(R_oc,))
    Q = {f"IC_oc_{m}": ic_oc[m] for m in Zs}
    Q |= {"IC_cc_lgb": ic_cc["lgb"], "IC_cc_composite": ic_cc["composite"]}
    Q["S1_cc_lgb_minus_comp"] = ic_cc["lgb"] - ic_cc["composite"]
    Q["S1_oc_comp_minus_lgb"] = ic_oc["composite"] - ic_oc["lgb"]
    Q["S1_DiD"] = Q["S1_oc_comp_minus_lgb"] + Q["S1_cc_lgb_minus_comp"]
    Q["S2_G"] = ic_oc["lgb_ocrank"] - ic_oc["lgb"]
    Q["S2_clock"] = ic_oc["lgb_oc"] - ic_oc["lgb"]
    Q["S2_rank"] = ic_oc["lgb_rank"] - ic_oc["lgb"]
    Q["S2_clock_minus_rank"] = Q["S2_clock"] - Q["S2_rank"]
    Q["S3_perm_minus_real"] = ic_oc["lgbmix_100_perm"] - ic_oc["lgbmix_100_real"]
    Q["S3_match_minus_real"] = ic_oc["lgbmix_100_match"] - ic_oc["lgbmix_100_real"]
    Q["ocrank_minus_composite"] = ic_oc["lgb_ocrank"] - ic_oc["composite"]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{tag}_daily.npz", days=days, years=yrs, **Q)
    rows = []
    for q, x in Q.items():
        r = {"quantity": q}
        for p, f in PERIODS.items():
            s = f(yrs)
            r[f"mean_{p}"], r[f"t_{p}"] = float(np.nanmean(x[s])), float(nw_t(x[s]))
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / f"{tag}_summary.csv", index=False)
    meta = {"tag": tag, "processed": str(PROCESSED), "oof": str(oof), "data_files": info.get("inputs", {}).get("files"),
            "firms_per_day": {p: float(used[f(yrs)].mean()) for p, f in PERIODS.items()},
            "excluded_share": float(1 - used.sum() / uni.sum()),
            "composite_weight_LogBM": {str(k): w.get("LogBM") for k, w in weights.items()}}
    (OUT / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(meta, indent=2, default=str))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def compare(tags):
    base_tag, others = tags[0], tags[1:]
    base = np.load(OUT / f"{base_tag}_daily.npz")
    rows = []
    for tag in others:
        v = np.load(OUT / f"{tag}_daily.npz")
        assert np.array_equal(v["days"], base["days"]), "different forecast days"
        yrs = base["years"]
        for q in [k for k in base.files if k not in ("days", "years")]:
            r = {"version": tag, "quantity": q}
            for p, f in PERIODS.items():
                s = f(yrs)
                d = v[q][s] - base[q][s]
                r[f"{base_tag}_{p}"] = float(np.nanmean(base[q][s]))
                r[f"{tag}_{p}"] = float(np.nanmean(v[q][s]))
                r[f"diff_{p}"], r[f"t_diff_{p}"] = float(np.nanmean(d)), float(nw_t(d))
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "compare.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--oof", default=str(RESULTS / "bench" / "oof"))
    ap.add_argument("--compare", help="comma list, the first is the reference, e.g. base,fix,fix_lag1")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare.split(","))
    else:
        run(args.tag, args.oof)


if __name__ == "__main__":
    main()
