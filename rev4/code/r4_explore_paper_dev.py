"""Paper experiments on the development years (rev4/poster/PAPER_EXPERIMENTS_KO.md, fixed 2026-11-24 05:10).
Experiment 3 (masking): LightGBM trained on y_w = log oc + w * log co' (real / perm / match), evaluated on open-entry
Rank IC; primary test 3 = IC(w1, perm) - IC(w1, real) > 0 (t > 2 in 2016-2019, same sign 2020-2021); descriptive
rank slopes of lottery / volatility / reversal signals on each target.
Experiment 2 (part): anomaly composite re-weighted on r_oc (training-fold daily Spearman IC with r_oc).

  python -u -X utf8 rev4/code/r4_explore_paper_dev.py
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_common import RESULTS, load_data4  # noqa: E402
import bench_eval  # noqa: E402
from bench_eval import SIGNALS, anomaly_composite, daily_cs, nw_t, rank_pct  # noqa: E402
from bench_stage1 import mix_target  # noqa: E402
from r4_explore_bigmoves import LAST_DEV  # noqa: E402
from r4_model_search_eval import YEARS, load_partial  # noqa: E402

OUT = RESULTS / "paper_dev"
MIX = ["lgbmix_000_real", "lgbmix_050_real", "lgbmix_050_perm", "lgbmix_050_match", "lgbmix_100_real",
       "lgbmix_100_perm", "lgbmix_100_match"]
SLOPE_SIGNALS = ["MAX20", "Vol20", "Turnover", "Range", "Ret5", "ForeignNetBuy"]


def composite_on(data, raw, target):
    """IC-weighted composite like bench_eval.anomaly_composite, weights from the training days' rank IC with `target`."""
    Z = np.full(data.cap.shape, np.nan, np.float32)
    cache = {}
    for d in np.unique(np.concatenate([data.expanding(k)[0] for k in YEARS])):
        ids = data.members[d]
        y = target[d, ids]
        row = []
        for s in bench_eval.SIGNALS:
            x = raw[s][d, ids]
            ok = np.isfinite(x) & np.isfinite(y)
            row.append(stats.spearmanr(x[ok], y[ok])[0] if ok.sum() > 20 else np.nan)
        cache[d] = row
    weights = {}
    for k in YEARS:
        train, test = data.expanding(k)
        w = np.nan_to_num(np.nanmean(np.array([cache[d] for d in train], float), axis=0))
        weights[k] = dict(zip(bench_eval.SIGNALS, w.round(4).tolist()))
        for d in test:
            ids = data.members[d]
            acc = np.zeros(len(ids))
            for s, wj in zip(bench_eval.SIGNALS, w):
                x = raw[s][d, ids]
                rk = np.full(len(ids), 0.5)
                ok = np.isfinite(x)
                if ok.sum() > 1:
                    rk[ok] = rank_pct(x[ok])
                acc += wj * (rk - 0.5)
            Z[d, ids] = acc
    return Z, weights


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
    R_oc = np.full(data.cap.shape, np.nan)
    for d in days:
        R_oc[d] = 100 * ((1 + raw["Change"][d + 1]) / (1 + raw["Gap"][d + 1]) - 1)
    R_oc_all = np.full(data.cap.shape, np.nan)                     # labels for the composite weights (training days)
    with np.errstate(all="ignore"):
        R_oc_all[:-1] = 100 * ((1 + raw["Change"][1:]) / (1 + raw["Gap"][1:]) - 1)
    R_oc_all[~np.isfinite(data.firm_y)] = np.nan
    Zs = {m: load_partial(m, data)[0] for m in ["lgb", "lgb_oc"] + MIX}
    bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
    Zs["anomaly_cc"] = anomaly_composite(data, raw)[0]
    Zs["anomaly_oc"], w_oc = composite_on(data, raw, R_oc_all)
    cs = daily_cs(Zs, R_oc, days, data)
    ric = {m: cs[m]["rank_ic"] for m in Zs}
    sel = {"2016_2019": yrs <= 2019, "2020_2021": yrs >= 2020, "2016_2021": np.ones(len(days), bool)}
    summ = pd.DataFrame([{"model": m, **{f"RankIC_oc_{p}": np.nanmean(ric[m][s]) for p, s in sel.items()}}
                         for m in Zs])
    summ.to_csv(OUT / "summary_oc.csv", index=False)
    tests = []
    for a, b, label in (("lgbmix_100_perm", "lgbmix_100_real", "H3: perm - real (w=1)"),
                        ("lgbmix_100_match", "lgbmix_100_real", "match - real (w=1)"),
                        ("lgbmix_100_perm", "lgbmix_100_match", "perm - match (w=1)"),
                        ("lgbmix_050_perm", "lgbmix_050_real", "perm - real (w=0.5)"),
                        ("lgbmix_050_match", "lgbmix_050_real", "match - real (w=0.5)"),
                        ("lgbmix_000_real", "lgbmix_100_real", "w0 - w1 real"),
                        ("lgbmix_000_real", "lgbmix_100_perm", "w0 - w1 perm"),
                        ("anomaly_oc", "anomaly_cc", "composite oc-weights - cc-weights"),
                        ("lgb_oc", "anomaly_oc", "lgb_oc - composite oc-weights")):
        r = {"test": label}
        for p, s in sel.items():
            x = ric[a][s] - ric[b][s]
            r[f"d_{p}"], r[f"t_{p}"] = np.nanmean(x), nw_t(x)
        tests.append(r)
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "masking_tests.csv", index=False)
    h3 = tests.set_index("test").loc["H3: perm - real (w=1)"]
    verdict = {"H3_systematic_cancellation": bool(h3["d_2016_2019"] > 0 and h3["t_2016_2019"] > 2 and
                                                 h3["d_2020_2021"] > 0),
               "composite_oc_weights": w_oc}
    m = tests.set_index("test")
    verdict["level"] = {"real_vs_match_t_2016_2019": float(m.loc["match - real (w=1)", "t_2016_2019"]),
                        "perm_vs_match_t_2016_2019": float(m.loc["perm - match (w=1)", "t_2016_2019"])}
    # descriptive: rank slopes of signals on each target (development forecast days)
    rows = []
    for name in MIX:
        Y = mix_target(data, name)
        B = {s: [] for s in SLOPE_SIGNALS}
        for d in days:
            ids = data.members[d]
            y = Y[d, ids]
            ok = np.isfinite(y)
            if ok.sum() < 100:
                continue
            yr = rank_pct(y[ok]) - 0.5
            for s in SLOPE_SIGNALS:
                x = raw[s][d, ids][ok] if s in raw else data.stock[d, ids, F.index(s)][ok]
                xr = np.zeros(ok.sum())
                g = np.isfinite(x)
                if g.sum() > 20:
                    xr[g] = rank_pct(x[g]) - 0.5
                xr -= xr.mean()
                B[s].append((xr @ (yr - yr.mean())) / (xr @ xr))
        rows.append({"target": name, **{f"t_{s}": nw_t(np.array(v)) for s, v in B.items()}})
    slopes = pd.DataFrame(rows)
    slopes.to_csv(OUT / "masking_slopes.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(summ.round(4).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print(slopes.round(2).to_string(index=False))
    print(json.dumps({k: v for k, v in verdict.items() if k != "composite_oc_weights"}, indent=2))


if __name__ == "__main__":
    main()
