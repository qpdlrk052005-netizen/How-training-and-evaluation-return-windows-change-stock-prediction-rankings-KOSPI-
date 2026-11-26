"""Finance-version evaluation on the development years (PAPER_EXPERIMENTS_KO.md 7-2, fixed 2026-11-24 22:10).
Test years stay locked (assert below).

  T1  main table on ONE common sample: every firm-day where all main forecasts exist and both r_cc and r_oc exist;
      Rank IC on r_oc (primary) and r_cc, decile long-short on r_oc (%/day, equal weight)
  T2  2x2 decomposition per model (F1): G = oc rank - cc raw; clock = oc raw - cc raw; rank = cc rank - cc raw;
      window within rank = oc rank - cc rank (NW t, lag 5)
  T3  F2 paired tests (16 signals): lgb16 / ridge16 vs the composite with matched windows; lgb - lgb16 (information)
  F4a Experiment 1 on the two-model common sample (composite cc-weights and lgb, both returns): d_cc, d_oc, DiD
  F4b Experiment 3 on the common sample of the seven mixes and lgb_oc
  Sample sizes: firm-days used and excluded relative to the day's universe.

  python -u -X utf8 rev4/code/r4_fin_eval.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_common import RESULTS, load_data4  # noqa: E402
import bench_eval  # noqa: E402
from bench_eval import SIGNALS, anomaly_composite, nw_t, rank_pct  # noqa: E402
from r4_explore_bigmoves import LAST_DEV  # noqa: E402
from r4_explore_paper_dev import MIX, composite_on  # noqa: E402
from r4_model_search_eval import YEARS, load_partial  # noqa: E402

OUT = RESULTS / "fin_dev"
GRID = {"Ridge": ("ridge", "ridge__ccrank", "ridge__oc", "ridge__ocrank"),
        "LightGBM": ("lgb", "lgb_rank", "lgb_oc", "lgb_ocrank"),
        "Ridge16": ("ridge16", "ridge16__ccrank", "ridge16__oc", "ridge16__ocrank"),
        "LightGBM16": ("lgb16", "lgb16__ccrank", "lgb16__oc", "lgb16__ocrank")}
EXTRA = ["lgbx_ocrank_clock"]                       # input features added: reported separately
F2_PAIRS = [("lgb16", "anomaly_cc"), ("lgb16__ccrank", "anomaly_cc"), ("lgb16__oc", "anomaly_oc"),
            ("lgb16__ocrank", "anomaly_oc"), ("ridge16", "anomaly_cc"), ("ridge16__ccrank", "anomaly_cc"),
            ("ridge16__oc", "anomaly_oc"), ("ridge16__ocrank", "anomaly_oc"), ("lgb16__ocrank", "ridge16__ocrank"),
            ("lgb", "lgb16"), ("lgb_rank", "lgb16__ccrank"), ("lgb_oc", "lgb16__oc"), ("lgb_ocrank", "lgb16__ocrank"),
            ("ridge__ocrank", "ridge16__ocrank"), ("anomaly_oc", "anomaly_cc")]


def daily(Zs, R, days, data, require=()):
    """Common-sample daily Rank IC and decile spread. A firm-day enters if R and every forecast in Zs (and every
    array in `require`) is finite."""
    names = list(Zs)
    ric = {n: np.full(len(days), np.nan) for n in names}
    ls = {n: np.full(len(days), np.nan) for n in names}
    used = np.zeros(len(days))
    universe = np.zeros(len(days))
    for i, d in enumerate(days):
        ids = data.members[d]
        universe[i] = len(ids)
        ok = np.isfinite(R[d, ids])
        for a in require:
            ok &= np.isfinite(a[d, ids])
        for n in names:
            ok &= np.isfinite(Zs[n][d, ids])
        if ok.sum() < 100:
            continue
        used[i] = ok.sum()
        r = R[d, ids][ok]
        rk = rank_pct(r)
        q = max(1, len(r) // 10)
        for n in names:
            z = Zs[n][d, ids][ok]
            ric[n][i] = np.corrcoef(rank_pct(z), rk)[0, 1]
            o = np.argsort(z, kind="stable")
            ls[n][i] = r[o[-q:]].mean() - r[o[:q]].mean()
    return ric, ls, used, universe


def diff_row(a, b, ric, sel):
    r = {}
    for p, s in sel.items():
        x = ric[a][s] - ric[b][s]
        r[f"d_{p}"], r[f"t_{p}"] = float(np.nanmean(x)), float(nw_t(x))
    return r


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    pd.set_option("display.width", 250)
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data4()
    F = list(data.features)
    raw = {s: data.stock[:, :, F.index(s)].astype(np.float64) for s in set(SIGNALS + ["Change", "Gap"]) if s in F}
    days = np.concatenate([data.expanding(k)[1] for k in YEARS])
    assert data.next_dates[days].max() <= LAST_DEV, "development years only"
    yrs = data.years[days]
    sel = {"2016_2019": yrs <= 2019, "2020_2021": yrs >= 2020}
    R_oc = np.full(data.cap.shape, np.nan)
    for d in days:
        R_oc[d] = 100 * ((1 + raw["Change"][d + 1]) / (1 + raw["Gap"][d + 1]) - 1)
    R_cc = np.full(data.cap.shape, np.nan)
    R_cc[days] = data.firm_y[days]
    R_oc_all = np.full(data.cap.shape, np.nan)
    with np.errstate(all="ignore"):
        R_oc_all[:-1] = 100 * ((1 + raw["Change"][1:]) / (1 + raw["Gap"][1:]) - 1)
    R_oc_all[~np.isfinite(data.firm_y)] = np.nan
    bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
    comp = {"anomaly_cc": anomaly_composite(data, raw)[0], "anomaly_oc": composite_on(data, raw, R_oc_all)[0]}
    Zs, missing = dict(comp), []
    for n in [m for g in GRID.values() for m in g] + EXTRA:
        Z, cov = load_partial(n, data)
        if len(cov) == len(YEARS):
            Zs[n] = Z
        else:
            missing.append(n)
    print("missing (skipped):", missing, flush=True)
    # T1 (one common sample for both windows)
    ric_oc, ls_oc, used, uni = daily(Zs, R_oc, days, data, require=(R_cc,))
    ric_cc, _, _, _ = daily(Zs, R_cc, days, data, require=(R_oc,))
    t1 = pd.DataFrame([{"forecast": n,
                        **{f"RankIC_oc_{p}": np.nanmean(ric_oc[n][s]) for p, s in sel.items()},
                        **{f"t_oc_{p}": nw_t(ric_oc[n][s]) for p, s in sel.items()},
                        **{f"RankIC_cc_{p}": np.nanmean(ric_cc[n][s]) for p, s in sel.items()},
                        **{f"LS_oc_pct_day_{p}": np.nanmean(ls_oc[n][s]) for p, s in sel.items()}} for n in Zs])
    t1.to_csv(OUT / "T1_main_common_sample.csv", index=False)
    # T2
    rows = []
    for m, (cc_raw, cc_rank, oc_raw, oc_rank) in GRID.items():
        if not all(c in Zs for c in (cc_raw, cc_rank, oc_raw, oc_rank)):
            rows.append({"model": m, "status": "incomplete"})
            continue
        r = {"model": m}
        for lab, (a, b) in {"G": (oc_rank, cc_raw), "clock_raw": (oc_raw, cc_raw), "rank": (cc_rank, cc_raw),
                            "window_within_rank": (oc_rank, cc_rank)}.items():
            r |= {f"{lab}_{k}": v for k, v in diff_row(a, b, ric_oc, sel).items()}
        x = (ric_oc[oc_raw] - ric_oc[cc_raw]) - (ric_oc[cc_rank] - ric_oc[cc_raw])
        r["t_clock_minus_rank_2016_2019"] = float(nw_t(x[sel["2016_2019"]]))
        rows.append(r)
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "T2_decomposition.csv", index=False)
    # T3
    t3 = pd.DataFrame([{"a": a, "b": b, **diff_row(a, b, ric_oc, sel)} for a, b in F2_PAIRS if a in Zs and b in Zs])
    t3.to_csv(OUT / "T3_signals16_pairs.csv", index=False)
    # F4a: experiment 1 on the two-model, two-window common sample
    two = {n: Zs[n] for n in ("anomaly_cc", "lgb")}
    e1_oc, _, used1, uni1 = daily(two, R_oc, days, data, require=(R_cc,))
    e1_cc, _, _, _ = daily(two, R_cc, days, data, require=(R_oc,))
    f4a = {}
    for p, s in sel.items():
        d_cc = e1_cc["anomaly_cc"][s] - e1_cc["lgb"][s]
        d_oc = e1_oc["anomaly_cc"][s] - e1_oc["lgb"][s]
        f4a[p] = {"d_cc": float(np.nanmean(d_cc)), "t_cc": float(nw_t(d_cc)), "d_oc": float(np.nanmean(d_oc)),
                  "t_oc": float(nw_t(d_oc)), "DiD": float(np.nanmean(d_oc - d_cc)), "t_DiD": float(nw_t(d_oc - d_cc))}
    # F4b: experiment 3 on the common sample of the mixes and lgb_oc
    mixz = {n: load_partial(n, data)[0] for n in MIX + ["lgb_oc"]}
    e3, _, used3, uni3 = daily(mixz, R_oc, days, data)
    f4b = {"RankIC_oc": {n: {p: float(np.nanmean(e3[n][s])) for p, s in sel.items()} for n in mixz}}
    for a, b, lab in (("lgbmix_100_perm", "lgbmix_100_real", "H3 perm - real (w=1)"),
                      ("lgbmix_100_match", "lgbmix_100_real", "match - real (w=1)"),
                      ("lgbmix_100_perm", "lgbmix_100_match", "perm - match (w=1)")):
        f4b[lab] = diff_row(a, b, e3, sel)
    sizes = {name: {"firm_days_used": int(u.sum()), "firm_days_universe": int(n.sum()),
                    "excluded_share": float(1 - u.sum() / n.sum()), "days_used": int((u > 0).sum()),
                    "days_total": int(len(days))}
             for name, u, n in (("T1_main", used, uni), ("F4a_exp1", used1, uni1), ("F4b_exp3", used3, uni3))}
    verdict = {"missing": missing, "sample_sizes": sizes, "F4a_experiment1_common_sample": f4a,
               "F4b_experiment3_common_sample": f4b}
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8")
    print(t1.round(4).to_string(index=False))
    print(t2.round(4).to_string(index=False))
    print(t3.round(4).to_string(index=False))
    print(json.dumps(verdict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
