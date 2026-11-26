"""Which variables move most around large up / down moves, and are large moves easier to predict? (2026-11-23,
exploratory, development years only: index targets 2015-2021, firm targets 2016-2021. Confirmatory years for the
follow-up study (KOSPI 2022-2026, KOSDAQ) are refused.)

Hypothesis (user): small moves are hard to predict; on large moves other variables move a lot, so large moves
should be easier to predict.

Timing classes for a target return on day d+1 (close d -> close d+1)
  ex-ante    variables known at the close of d             (usable for a forecast made at the close of d)
  overnight  US session between the two Korean closes        (known at the open of d+1, already in the opening price)
  same-day   Korean variables of day d+1 itself              (move with the return; not usable for a forecast)
Buckets (outcome)  index: big down = bottom 10% of r, big up = top 10%, small = |r| below its median
                   firm:  per day on the market-adjusted return a = r - mean(r): bottom 5%, top 5%, small = the 40%
                          of firms with the smallest |a|
Movement   |z| (index: pooled z over 2015-2021; firm: daily cross-sectional z after 1%/99% winsorising)
Tests      Newey-West (lag 5) t of big-minus-small differences (index: on the day series; firm: on daily means)
Predictability
  outcome-conditioned  forecast tilt before big-down vs big-up targets, direction hit rates by bucket
  ex-ante-conditioned  sort by a pre-specified activity score S (mean |z| of fast-moving ex-ante variables) and
                       measure magnitude and predictability inside each quintile (index: NN-delta validation
                       forecasts 2018-2021; firm: our NN, anomaly composite, LightGBM; Rank IC per quintile)

  python -u -X utf8 rev4/code/r4_explore_bigmoves.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_common import RESULTS, ROOT, load_data4  # noqa: E402
import bench_eval  # noqa: E402
from bench_eval import SIGNALS, anomaly_composite, load_preds, nw_t  # noqa: E402

OUT = RESULTS / "explore_bigmoves"
LAST_DEV = np.datetime64("2021-12-31")
FIRM_YEARS = range(2016, 2022)
assert max(FIRM_YEARS) <= 2021 and max(bench_eval.YEARS) <= 2021, "development years only"

IDX_MOVE = ["IndexReturn", "dVKOSPI", "FXRet", "MktForeignNet", "MktInstNet", "MktIndivNet", "dBasis", "dOpenInterest",
            "dKTB3Y", "dKTB10Y", "Breadth", "SPXRet", "NASDAQRet", "SOXRet", "dVIX", "dUS10Y", "WTIRet", "DXYRet",
            "CopperRet", "GoldRet"]
IDX_STATE = ["IndexVol20", "IndexMom20", "IndexMom60", "AvgVar", "AvgCorr", "LogVKOSPI", "VRP", "FXVol20",
             "MktForeignNet20", "MktInstNet20", "MktIndivNet20", "Basis", "Term", "Credit", "LogVIX", "USTerm"]
IDX_OVERNIGHT = ["SPXRet", "NASDAQRet", "SOXRet", "dVIX", "dUS10Y", "WTIRet", "DXYRet", "CopperRet", "GoldRet"]
IDX_SAMEDAY = ["dVKOSPI", "FXRet", "MktForeignNet", "MktInstNet", "MktIndivNet", "dBasis", "dOpenInterest", "dKTB3Y",
               "dKTB10Y", "Breadth"]
IDX_ACTIVITY = [v for v in IDX_MOVE if v != "Breadth"]          # S for the index (Breadth kept as a reference only)

FIRM_EXANTE = ["Change", "Gap", "Range", "CloseLoc", "VolumeRatio", "Turnover", "Amihud", "Vol20", "LogIdioVol60",
               "MAX20", "Ret5", "Mom12_1", "Disp20", "Disp60", "RSI14", "LogMarcap", "High52", "Beta60", "Skew60",
               "ForeignNetBuy", "InstNetBuy", "IndivNetBuy", "ForeignNetBuy5", "InstNetBuy5", "IndivNetBuy5", "LogBM",
               "EP", "LimitHit", "FilingDay", "Issuance"]
FIRM_SAMEDAY = ["Gap", "Range", "CloseLoc", "VolumeRatio", "Turnover", "ForeignNetBuy", "InstNetBuy", "IndivNetBuy",
                "LimitHit", "FilingDay"]
FIRM_ACTIVITY = ["Change", "Gap", "Range", "VolumeRatio", "Ret5", "ForeignNetBuy", "InstNetBuy", "IndivNetBuy"]
DISCRETE = ("LimitHit", "FilingDay", "Issuance")   # LimitHit -1/0/+1; Issuance = share-count change, mostly 0
BUCKETS = ("small", "big_down", "big_up")


def nw_slope_t(y, dummy, lags=5):
    """OLS y = a + b*dummy on a time-ordered sample; Newey-West t of b."""
    X = np.column_stack([np.ones(len(y)), dummy.astype(float)])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    xu = X * u[:, None]
    S = xu.T @ xu
    for k in range(1, lags + 1):
        g = xu[k:].T @ xu[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ S @ XtXi
    return beta[1], beta[1] / np.sqrt(V[1, 1])


# ----------------------------------------------------------------------------------------------- index level
def index_level():
    mk = pd.read_parquet(ROOT / "daily_dataset" / "daily_market.parquet")
    ex = pd.read_parquet(ROOT / "rev4" / "data" / "processed" / "market_daily_extra.parquet")
    m = mk.merge(ex, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
    m["dVKOSPI"] = m.LogVKOSPI.diff()
    m["dBasis"] = m.Basis.diff()
    m["r"] = 100 * m.NextDayIndexReturn
    m["TargetDate"] = m.Date.shift(-1)
    nxt = m.shift(-1)
    keep = (m.Date >= "2015-01-02") & (m.TargetDate <= LAST_DEV) & m.r.notna()
    assert m.loc[keep, "TargetDate"].max() <= pd.Timestamp(LAST_DEV)
    s = m.loc[keep].reset_index(drop=True)
    n = nxt.loc[keep].reset_index(drop=True)
    r = s.r.to_numpy()
    q10, q90, med = np.quantile(r, 0.1), np.quantile(r, 0.9), np.median(np.abs(r))
    bucket = np.where(r <= q10, "big_down", np.where(r >= q90, "big_up", np.where(np.abs(r) <= med, "small", "mid")))

    def z(col):
        x = col.to_numpy(float)
        zz = (x - np.nanmean(x)) / np.nanstd(x)
        return np.clip(zz, -8, 8)

    panels = {"ex-ante": {v: z(s[v]) for v in IDX_MOVE + IDX_STATE if v in s},
              "overnight": {v: z(n[v]) for v in IDX_OVERNIGHT if v in n},
              "same-day": {v: z(n[v]) for v in IDX_SAMEDAY if v in n}}
    rows = []
    big = np.isin(bucket, ["big_down", "big_up"])
    sm = bucket == "small"
    for timing, vs in panels.items():
        for v, zz in vs.items():
            a = np.abs(zz)
            ok = np.isfinite(a)
            sel = (big | sm) & ok
            diff, t = nw_slope_t(a[sel], big[sel])
            ud = np.isin(bucket, ["big_down", "big_up"]) & np.isfinite(zz)
            dud, tud = nw_slope_t(zz[ud], bucket[ud] == "big_up")
            rows.append({"timing": timing, "variable": v,
                         "kind": "state" if v in IDX_STATE else "movement",
                         "absz_small": a[sm & ok].mean(), "absz_big_down": a[(bucket == "big_down") & ok].mean(),
                         "absz_big_up": a[(bucket == "big_up") & ok].mean(),
                         "ratio_big_small": a[big & ok].mean() / a[sm & ok].mean(), "t_big_vs_small": t,
                         "z_big_down": zz[(bucket == "big_down") & ok].mean(),
                         "z_big_up": zz[(bucket == "big_up") & ok].mean(), "t_up_vs_down": tud})
    var_tab = pd.DataFrame(rows)
    summ = (var_tab[var_tab.kind == "movement"].groupby("timing")
            .agg(variables=("variable", "size"), mean_ratio=("ratio_big_small", "mean"),
                 n_ratio_gt_1_2_and_t_gt_2=("ratio_big_small",
                                            lambda x: int(((x > 1.2) & (var_tab.loc[x.index, "t_big_vs_small"] > 2))
                                                          .sum())),
                 mean_abs_t_up_vs_down=("t_up_vs_down", lambda x: float(np.abs(x).mean())))
            .reindex(["ex-ante", "overnight", "same-day"]).reset_index())

    # predictability: NN-delta validation forecasts (forecast origin = date, actual = return to the next close)
    p = pd.read_csv(RESULTS / "stage2" / "validation" / "predictions.csv", parse_dates=["date"])
    p = p[p.date.dt.year <= 2021]
    s2 = s.assign(bucket=bucket).merge(p[["date", "actual_pct", "B0", "NN-delta", "NN-cap"]], left_on="Date",
                                        right_on="date", how="left")
    have = s2["NN-delta"].notna().to_numpy()
    assert np.allclose(s2.loc[have, "actual_pct"], s2.loc[have, "r"], atol=1e-6), "forecast/actual misaligned"
    tilt = (s2["NN-delta"] - s2.B0).to_numpy()
    dev = (s2.r - s2.B0).to_numpy()
    out_rows = []
    for b in ("big_down", "small", "mid", "big_up"):
        k = have & (bucket == b)
        out_rows.append({"bucket": b, "days": int(k.sum()), "mean_r": s2.r[k].mean(),
                         "mean_tilt_NNdelta_minus_B0": tilt[k].mean(),
                         "direction_hit": np.mean(np.sign(tilt[k]) == np.sign(dev[k])),
                         "share_of_B0_SSE": (dev[k] ** 2).sum() / (dev[have] ** 2).sum()})
    k = have & np.isin(bucket, ["big_down", "big_up"])
    d_ud, t_ud = nw_slope_t(tilt[k], bucket[k] == "big_up")
    outcome = pd.DataFrame(out_rows)
    outcome.attrs["tilt_up_minus_down"] = (d_ud, t_ud)

    # ex-ante activity score and quintiles
    S = np.nanmean(np.abs(np.column_stack([panels["ex-ante"][v] for v in IDX_ACTIVITY])), axis=1)
    qs = pd.qcut(S, 5, labels=False) + 1
    q_rows = []
    for q in range(1, 6):
        k = qs == q
        kk = k & have
        sse_m, sse_0 = ((s2.r - s2["NN-delta"])[kk] ** 2).sum(), (dev[kk] ** 2).sum()
        q_rows.append({"S_quintile": q, "days_2015_2021": int(k.sum()), "S_mean": S[k].mean(),
                       "mean_abs_r": np.abs(r[k]).mean(), "share_big_moves": np.isin(bucket[k], ["big_down", "big_up"])
                       .mean(), "days_with_forecast": int(kk.sum()), "R2_NNdelta_vs_B0_pct": 100 * (1 - sse_m / sse_0),
                       "direction_hit": np.mean(np.sign(tilt[kk]) == np.sign(dev[kk])),
                       "corr_tilt_dev": np.corrcoef(tilt[kk], dev[kk])[0, 1]})
    quint = pd.DataFrame(q_rows)
    rho = stats.spearmanr(S, np.abs(r))[0]
    info = {"days": len(r), "q10": q10, "q90": q90, "median_abs": med, "spearman_S_absr": rho,
            "first_target": str(s.TargetDate.min().date()), "last_target": str(s.TargetDate.max().date())}
    return var_tab, summ, outcome, quint, info


# ------------------------------------------------------------------------------------------------ firm level
def cs_z(X):
    """Daily cross-sectional z after 1%/99% winsorising, column-wise; (n, k) -> (n, k)."""
    with np.errstate(all="ignore"):
        lo, hi = np.nanquantile(X, [0.01, 0.99], axis=0)
        C = np.clip(X, lo, hi)
        sd = np.nanstd(C, axis=0)
        return (C - np.nanmean(C, axis=0)) / np.where(sd > 0, sd, np.nan)


def rank01(x):
    return (stats.rankdata(x) - 0.5) / len(x)


def spearman(x, y):
    if len(x) < 10:
        return np.nan
    return np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1]


def firm_level():
    data, _ = load_data4()
    F = list(data.features)
    ex_f = [f for f in FIRM_EXANTE if f in F]
    sd_f = [f for f in FIRM_SAMEDAY if f in F]
    act = [f for f in FIRM_ACTIVITY if f in F]
    days = np.concatenate([data.expanding(k)[1] for k in FIRM_YEARS])
    assert data.years[days].max() <= 2021 and data.next_dates[days].max() <= LAST_DEV, "development years only"
    stock = data.stock
    ix = {f: F.index(f) for f in F}
    binary = {f for f in DISCRETE if f in ix}          # event indicators: share of firms with the event (|x| > 0)
    raw = {sg: stock[:, :, ix[sg]].astype(np.float64) for sg in set(SIGNALS + ["Change", "Gap"]) if sg in ix}
    print("loading forecasts (development folds only) ...", flush=True)
    Zs = {"ours": load_preds(RESULTS / "oof" / "nn", data)[0],
          "lgb": load_preds(RESULTS / "bench" / "oof" / "lgb", data, seeds={0, 1, 2})[0]}
    bench_eval.SIGNALS[:] = [sg for sg in SIGNALS if sg in raw]
    Zs["anomaly"] = anomaly_composite(data, raw)[0]
    models = list(Zs)
    sorters = ("S", "absChange", "VolumeRatio")

    acc = {(t, b): [] for t in ("ex-ante", "same-day") for b in BUCKETS}     # per day (k,) mean |z| or rate
    accz = {(t, b): [] for t in ("ex-ante", "same-day") for b in BUCKETS}    # per day signed mean z or rate
    big_minus_small = {t: [] for t in ("ex-ante", "same-day")}
    oc = {(m, b): [] for m in models for b in BUCKETS}                       # mean forecast pct by bucket
    hit = {(m, b): [] for m in models for b in BUCKETS}
    qic = {(m, so, q, rn): [] for m in models for so in sorters for q in range(1, 6) for rn in ("cc", "oc")}
    qmag = {(so, q): [] for so in sorters for q in range(1, 6)}
    qbig = {(so, q): [] for so in sorters for q in range(1, 6)}
    ex_cols = [ix[f] for f in ex_f]
    sd_cols = [ix[f] for f in sd_f]
    bin_ex = np.array([f in binary for f in ex_f])
    bin_sd = np.array([f in binary for f in sd_f])
    for n_day, d in enumerate(days):
        ids = data.members[d]
        r = data.firm_y[d, ids].astype(np.float64)
        ok = np.isfinite(r)
        ids, r = ids[ok], r[ok]
        a = r - r.mean()
        pa = rank01(a)
        pabs = rank01(np.abs(a))
        b_lab = np.where(pa <= 0.05, 1, np.where(pa >= 0.95, 2, np.where(pabs <= 0.40, 0, -1)))
        Xe = stock[d][ids][:, ex_cols].astype(np.float64)
        Xs = stock[d + 1][ids][:, sd_cols].astype(np.float64)
        for t, X, isbin in (("ex-ante", Xe, bin_ex), ("same-day", Xs, bin_sd)):
            Zc = cs_z(X)
            event = np.where(np.isfinite(X), (np.abs(X) > 1e-6).astype(float), np.nan)
            A = np.where(isbin, event, np.abs(Zc))
            Zsg = np.where(isbin, X, Zc)
            with np.errstate(all="ignore"):
                for bi, b in enumerate(BUCKETS):
                    acc[(t, b)].append(np.nanmean(A[b_lab == bi], axis=0))
                    accz[(t, b)].append(np.nanmean(Zsg[b_lab == bi], axis=0))
                big_minus_small[t].append(np.nanmean(A[b_lab >= 1], axis=0) - np.nanmean(A[b_lab == 0], axis=0))
        Ze = cs_z(Xe)
        S = np.nanmean(np.abs(Ze[:, [ex_f.index(f) for f in act]]), axis=1)
        sort_vals = {"S": S, "absChange": np.abs(Xe[:, ex_f.index("Change")]),
                     "VolumeRatio": Xe[:, ex_f.index("VolumeRatio")]}
        chg1, gap1 = raw["Change"][d + 1, ids], raw["Gap"][d + 1, ids]
        r_oc = 100 * ((1 + chg1) / (1 + gap1) - 1)
        for m in models:
            f = Zs[m][d, ids].astype(np.float64)
            okf = np.isfinite(f)
            if okf.sum() < 50:
                for b in BUCKETS:
                    oc[(m, b)].append(np.nan)
                    hit[(m, b)].append(np.nan)
                continue
            fp = np.full(len(f), np.nan)
            fp[okf] = rank01(f[okf])
            for bi, b in enumerate(BUCKETS):
                k = (b_lab == bi) & okf
                oc[(m, b)].append(fp[k].mean() if k.any() else np.nan)
                if b == "big_up":
                    hit[(m, b)].append(np.mean(fp[k] > 0.5))
                elif b == "big_down":
                    hit[(m, b)].append(np.mean(fp[k] < 0.5))
                else:
                    hit[(m, b)].append(np.mean(np.sign(fp[k] - 0.5) == np.sign(a[k])))
            for so in sorters:
                sv = sort_vals[so]
                g = okf & np.isfinite(sv)
                qq = np.full(len(f), -1)
                qq[g] = np.minimum((rank01(sv[g]) * 5).astype(int), 4) + 1
                for q in range(1, 6):
                    k = qq == q
                    qic[(m, so, q, "cc")].append(spearman(f[k], r[k]))
                    ko = k & np.isfinite(r_oc)
                    qic[(m, so, q, "oc")].append(spearman(f[ko], r_oc[ko]))
                    if m == models[0]:
                        qmag[(so, q)].append(np.abs(a[k]).mean())
                        qbig[(so, q)].append(np.mean(b_lab[k] >= 1))
        if n_day % 250 == 0:
            print(f"  day {n_day}/{len(days)}", flush=True)

    rows = []
    for t, fl, isbin in (("ex-ante", ex_f, bin_ex), ("same-day", sd_f, bin_sd)):
        M = {b: np.array(acc[(t, b)]) for b in BUCKETS}
        Mz = {b: np.array(accz[(t, b)]) for b in BUCKETS}
        D = np.array(big_minus_small[t])
        for j, f in enumerate(fl):
            sm, dn, up = (np.nanmean(M[b][:, j]) for b in BUCKETS)
            big = (dn + up) / 2
            rows.append({"timing": "pre-open" if (t == "same-day" and f == "Gap") else t, "variable": f,
                         "measure": "rate" if isbin[j] else "mean |z|", "small": sm, "big_down": dn, "big_up": up,
                         "ratio_big_small": big / sm if sm > 0 else np.nan, "t_big_vs_small": nw_t(D[:, j]),
                         "signed_big_down": np.nanmean(Mz["big_down"][:, j]),
                         "signed_big_up": np.nanmean(Mz["big_up"][:, j]),
                         "t_up_vs_down": nw_t(Mz["big_up"][:, j] - Mz["big_down"][:, j])})
    var_tab = pd.DataFrame(rows)
    summ = (var_tab[var_tab.measure == "mean |z|"].groupby("timing")
            .agg(variables=("variable", "size"), mean_ratio=("ratio_big_small", "mean"),
                 max_ratio=("ratio_big_small", "max"))
            .reindex(["ex-ante", "pre-open", "same-day"]).reset_index())
    o_rows = []
    for m in models:
        for b in BUCKETS:
            o_rows.append({"model": m, "bucket": b, "mean_forecast_pct": np.nanmean(oc[(m, b)]),
                           "direction_hit": np.nanmean(hit[(m, b)])})
        dd = np.array(oc[(m, "big_up")]) - np.array(oc[(m, "big_down")])
        o_rows.append({"model": m, "bucket": "up_minus_down", "mean_forecast_pct": np.nanmean(dd),
                       "direction_hit": np.nan, "t": nw_t(dd)})
    outcome = pd.DataFrame(o_rows)
    q_rows = []
    for so in sorters:
        for q in range(1, 6):
            row = {"sorter": so, "quintile": q, "mean_abs_adj_ret": np.nanmean(qmag[(so, q)]),
                   "share_big_movers": np.nanmean(qbig[(so, q)])}
            for m in models:
                row[f"RankIC_cc_{m}"] = np.nanmean(qic[(m, so, q, "cc")])
                row[f"RankIC_oc_{m}"] = np.nanmean(qic[(m, so, q, "oc")])
            q_rows.append(row)
        for m in models:
            for rn in ("cc", "oc"):
                dd = np.array(qic[(m, so, 5, rn)]) - np.array(qic[(m, so, 1, rn)])
                q_rows.append({"sorter": so, "quintile": f"Q5-Q1 {m} {rn}", "RankIC_diff": np.nanmean(dd),
                               "t": nw_t(dd)})
    quint = pd.DataFrame(q_rows)
    info = {"days": len(days), "first": str(data.dates[days[0]]), "last_target": str(data.next_dates[days].max()),
            "binary": sorted(binary), "activity": act}
    return var_tab, summ, outcome, quint, info


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)       # empty buckets on thin days
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    v, s, o, q, info = index_level()
    for name, df in (("index_variables", v), ("index_timing_summary", s), ("index_outcome_forecast", o),
                     ("index_exante_quintiles", q)):
        df.to_csv(OUT / f"{name}.csv", index=False)
    print("=== INDEX", info)
    print(s.round(3).to_string(index=False))
    print(v.sort_values(["timing", "ratio_big_small"], ascending=[True, False]).round(3).to_string(index=False))
    print(o.round(4).to_string(index=False), "\ntilt up-minus-down (diff, NW t):", o.attrs["tilt_up_minus_down"])
    print(q.round(4).to_string(index=False), flush=True)
    v, s, o, q, info = firm_level()
    for name, df in (("firm_variables", v), ("firm_timing_summary", s), ("firm_outcome_forecast", o),
                     ("firm_exante_quintiles", q)):
        df.to_csv(OUT / f"{name}.csv", index=False)
    print("=== FIRM", info)
    print(s.round(3).to_string(index=False))
    print(v.sort_values(["timing", "ratio_big_small"], ascending=[True, False]).round(3).to_string(index=False))
    print(o.round(4).to_string(index=False))
    print(q.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
