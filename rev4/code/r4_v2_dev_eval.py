"""Development-period evaluation of the v2 benchmark (LOCK_V2_KO.md 4-6, final change 2026-11-26).

KOSPI 2016-2021 only (labels realised by 2021-12-31). Reads the oof_v2 forecasts, scores the conditions on ONE common
sample and computes H1-H5 with the lock's statistics:
  (1) L1 -> cc   (2) L1 -> oc   (3) L2 -> oc   (4) L1 -> q   (5) L3 -> q   (4') L2 -> cc (report only)
Development convention (LOCK_V2 4): decide on 2016-2019, check the sign on 2020-2021; 2016-2021 also reported.
This is a development check, NOT the confirmatory verdict.

  R4_PROCESSED=<processed> python -u -X utf8 rev4/code/r4_v2_dev_eval.py [--oof DIR] [--out DIR] [--allow-missing]
      [--no-qlib]   # without the Qlib label L3: condition 5, H4a and H4b left for later (decided 2026-11-26)
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_common import PROCESSED, RESULTS, load_data4  # noqa: E402
import bench_eval  # noqa: E402
from bench_eval import SIGNALS, anomaly_composite, nw_t  # noqa: E402
import bench_stage1  # noqa: E402
from r4_fix_diagnostic import load  # noqa: E402
from r4_fin_eval import daily  # noqa: E402
from r4_stage1 import TargetView  # noqa: E402

YEARS = (2016, 2017, 2018, 2019, 2020, 2021)
LAST_DEV = np.datetime64("2021-12-31")
MODELS = ["mlp", "lstm", "gru", "tcn", "transformer", "mamba", "master", "lgb"]     # H1, H4a (8)
STRATA = ["mlp", "lstm", "gru", "tcn", "transformer", "mamba"]                       # H2 deep pairs, H3
CELLS = {m: (m, f"{m}__oc", f"{m}__q") for m in MODELS if m != "lgb"} | {"lgb": ("lgb", "lgb_oc", "lgb_q")}
CONDS = {"1": (0, "cc"), "2": (0, "oc"), "3": (1, "oc"), "4": (0, "q"), "5": (2, "q"), "4p": (1, "cc")}
PAIRS = [("lgb", "comp")] + list(combinations(STRATA, 2))                            # H2 (16)
ALPHA = 0.05
# Korean securities transaction tax + rural special tax on KOSPI sales (sell side), by date (report only)
TAX = [(np.datetime64("2019-05-30"), 0.30), (np.datetime64("2021-01-01"), 0.25), (np.datetime64("2100-01-01"), 0.23)]


def holm(p):
    """Holm-adjusted p-values; a missing p stays missing (never significant) and is not counted."""
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    fin = np.flatnonzero(np.isfinite(p))
    order = fin[np.argsort(p[fin])]
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, (len(order) - i) * p[j])
        adj[j] = min(1.0, running)
    return adj


def one_sided(x, greater=True):
    t = nw_t(x)
    if not np.isfinite(t):
        return np.nan, np.nan, np.nan
    p = 1 - stats.norm.cdf(t) if greater else stats.norm.cdf(t)
    return float(np.nanmean(x)), float(t), float(p)


def two_sided(x):
    t = nw_t(x)
    if not np.isfinite(t):
        return np.nan, np.nan, np.nan
    return float(np.nanmean(x)), float(t), float(2 * (1 - stats.norm.cdf(abs(t))))


def md(df, index=True):
    """Markdown table without the tabulate package."""
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join(rows)


def returns(data):
    feats = list(data.features)
    chg = data.stock[:, :, feats.index("Change")].astype(np.float64)
    gap = data.stock[:, :, feats.index("Gap")].astype(np.float64)
    lab = np.isfinite(data.firm_y)
    oc, co = np.full(chg.shape, np.nan), np.full(chg.shape, np.nan)
    with np.errstate(all="ignore"):
        oc[:-1] = 100 * ((1 + chg[1:]) / (1 + gap[1:]) - 1)
        co[:-1] = 100 * gap[1:]
    bench_stage1.DEV_ONLY = True
    q = bench_stage1.window_target(data, "lgb_q").astype(np.float64)
    return {"cc": data.firm_y.astype(np.float64), "co": np.where(lab, co, np.nan), "oc": np.where(lab, oc, np.nan),
            "q": q}


def tiers_h1(df):
    """df: rows = models with p_adj (positive side), p_adj_neg, mean (2016-19). LOCK_V2 6-1."""
    pos = (df["mean"] > 0) & (df["p_holm"] < ALPHA)
    neg = df["p_holm_neg"] < ALPHA
    if pos.all():
        return "지지"
    if pos.sum() >= 5 and not neg.any():
        return "부분 지지"
    return "미지지"


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=str(RESULTS / "bench" / "oof_v2"))
    ap.add_argument("--out", default=str(RESULTS / "v2_dev"))
    ap.add_argument("--years", default="2016-2021")
    ap.add_argument("--allow-missing", action="store_true", help="preview with the cells that exist")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-qlib", action="store_true", help="skip the L3 cells (condition 5, H4a, H4b)")
    args = ap.parse_args()
    oof, out = Path(args.oof), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a, b = (int(v) for v in args.years.split("-"))
    labs = (0, 1) if args.no_qlib else (0, 1, 2)
    conds = {c: v for c, v in CONDS.items() if v[0] in labs}         # no-qlib: condition 5 dropped
    held = "보류 (Qlib 학습은 나중에)"
    years = [y for y in YEARS if a <= y <= b]

    data, _ = load_data4()
    nd = np.asarray(data.next_dates)
    days = np.concatenate([data.expanding(k)[1] for k in years])
    days = days[nd[days] <= LAST_DEV]
    yrs = data.years[days]
    R = returns(data)

    # ---------------------------------------------------------------- forecasts
    def have(cell):
        return all((oof / cell / f"k{k}_s{s}.npz").exists() for k in years for s in (0, 1, 2))

    missing = [CELLS[m][L] for m in MODELS for L in labs if not have(CELLS[m][L])]
    models = [m for m in MODELS if all(have(CELLS[m][L]) for L in labs)]
    if missing and not args.allow_missing:
        raise SystemExit(f"missing cells (use --allow-missing for a preview): {missing}")
    Z = {(m, L): load(oof, CELLS[m][L], data, years) for m in models for L in labs}
    raw = {s: data.stock[:, :, list(data.features).index(s)].astype(np.float64)
           for s in set(SIGNALS) if s in data.features}
    bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
    comp, w_cc = anomaly_composite(data, raw)                               # cc-IC weights: the baseline
    dev_mask = (nd <= LAST_DEV)[:, None]
    comp_lab = {}
    for lab_name in ("oc", "q"):                                            # label-matched weights: report only
        comp_lab[lab_name], _ = anomaly_composite(TargetView(data, np.where(dev_mask, R[lab_name], np.nan)), raw)

    names = models + ["comp"]
    common = tuple(Z.values()) + (comp,) + tuple(R.values())
    ic, ls = {}, {}
    for c, (L, w) in conds.items():
        Zs = {m: Z[(m, L)] for m in models} | {"comp": comp}
        ic[c], ls[c], used, uni = daily(Zs, R[w], days, data, require=common)
    ic_co, _, _, _ = daily({m: Z[(m, 0)] for m in models} | {"comp": comp}, R["co"], days, data, require=common)
    per = {"2016_2019": yrs <= 2019, "2020_2021": yrs >= 2020, "2016_2021": np.ones(len(yrs), bool)}
    if not per["2016_2019"].any():                    # preview on later years only (code tests): judge on all days
        per["2016_2019"] = per["2016_2021"]
    meta = {"models": models, "missing_cells": missing, "days": int(len(days)),
            "days_scored": int(np.isfinite(ic["1"][names[0]]).sum()), "firms_per_day": float(np.nanmean(used)),
            "excluded_share": float(1 - used.sum() / uni.sum()), "oof": str(oof), "processed": str(PROCESSED),
            "composite_weights_2016": w_cc.get(2016)}

    rows = []
    for c in list(conds) + ["co_L1"]:
        src = ic_co if c == "co_L1" else ic[c]
        for m in names:
            rows.append({"condition": c, "model": m} | {p: float(np.nanmean(src[m][s])) for p, s in per.items()})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "ic_by_condition.csv", index=False)
    wide = tab.pivot(index="model", columns="condition", values="2016_2021").reindex(names)

    def gap_series(cond, A, B):
        return ic[cond][A] - ic[cond][B]

    # ---------------------------------------------------------------- H1 and H4a
    def alignment(c_new, c_old, label):
        recs = []
        for m in models:
            g = ic[c_new][m] - ic[c_old][m]
            r = {"test": label, "model": m}
            for p, s in per.items():
                mu, t, pv = one_sided(g[s], True)
                r |= {f"mean_{p}": mu, f"t_{p}": t, f"p_{p}": pv}
            r["p_neg_2016_2019"] = one_sided(g[per["2016_2019"]], False)[2]
            recs.append(r)
        df = pd.DataFrame(recs)
        df["p_holm"] = holm(df["p_2016_2019"])
        df["p_holm_neg"] = holm(df["p_neg_2016_2019"])
        df["sign_2020_2021_ok"] = df["mean_2020_2021"] > 0
        tier = tiers_h1(df.rename(columns={"mean_2016_2019": "mean"})) if len(models) == len(MODELS) else "모델 부족"
        return df, tier

    h1, h1_tier = alignment("3", "2", "H1")
    h4a, h4a_tier = (pd.DataFrame(), held) if "5" not in conds else alignment("5", "4", "H4a")

    # ---------------------------------------------------------------- H2, reversals, H3, H4b
    pairs = [(A, B) for A, B in PAIRS if A in names and B in names]
    recs = []
    for A, B in pairs:
        r = {"A": A, "B": B}
        d = gap_series("3", A, B) - gap_series("2", A, B)
        s = per["2016_2019"]
        r["delta_2016_2019"], r["t_2016_2019"], r["p_2016_2019"] = \
            one_sided(d[s], True) if (A, B) == ("lgb", "comp") else two_sided(d[s])
        r["delta_2020_2021"] = float(np.nanmean(d[per["2020_2021"]]))
        r["delta_2016_2021"] = float(np.nanmean(d))
        for c in [c for c in ("1", "2", "3", "4", "5") if c in conds]:
            r[f"D{c}"] = float(np.nanmean(gap_series(c, A, B)[s]))
        recs.append(r)
    h2 = pd.DataFrame(recs)
    h2["p_holm"] = holm(h2["p_2016_2019"]) if len(h2) else []
    sig = h2["p_holm"] < ALPHA
    lgb_ok = bool(((h2.A == "lgb") & (h2.B == "comp") & sig & (h2.delta_2016_2019 > 0)).any())
    deep_ok = bool((h2.A.isin(STRATA) & sig).any())
    h2_tier = "지지" if lgb_ok and deep_ok else ("부분 지지" if lgb_ok or deep_ok else "미지지")

    def ahead(cond):
        """+1 A significantly ahead, -1 B significantly ahead, 0 neither (one-sided, Holm over the pairs, 2016-19)."""
        s = per["2016_2019"]
        pa = [one_sided(gap_series(cond, A, B)[s], True)[2] for A, B in pairs]
        pb = [one_sided(gap_series(cond, A, B)[s], False)[2] for A, B in pairs]
        ha, hb = holm(pa), holm(pb)
        return np.where(ha < ALPHA, 1, np.where(hb < ALPHA, -1, 0))

    sgn = {c: ahead(c) for c in ("1", "2", "3", "4", "5") if c in conds}
    rev = pd.DataFrame({"A": [p[0] for p in pairs], "B": [p[1] for p in pairs]}
                       | {f"ahead_{c}": sgn[c] for c in sgn})
    rev["reversal_1_2"] = rev.ahead_1 * rev.ahead_2 == -1
    rev["reversal_1_3"] = rev.ahead_1 * rev.ahead_3 == -1
    rev["reversal_2_3"] = rev.ahead_2 * rev.ahead_3 == -1
    deep = rev.A.isin(STRATA)
    h3a = bool(not rev.loc[deep, "reversal_1_2"].any())
    h3b = bool(rev.loc[deep, "reversal_1_3"].any())
    deep_delta_sig = bool((h2.A.isin(STRATA) & sig).any())
    if h3a and h3b:
        h3_tier = "지지"
    elif h3b or (h3a and deep_delta_sig):
        h3_tier = "부분 지지"
    else:
        h3_tier = "미지지"

    d4b = gap_series("5", "lgb", "comp") - gap_series("4", "lgb", "comp") if "lgb" in names and "5" in conds else None
    if d4b is not None:
        m4b, t4b, p4b = one_sided(d4b[per["2016_2019"]], True)
        h4b_tier = "지지" if m4b > 0 and p4b < ALPHA else ("부분 지지" if m4b > 0 else "미지지")
    else:
        m4b = t4b = p4b = np.nan
        h4b_tier = held if "5" not in conds else "모델 부족"

    # ---------------------------------------------------------------- Kendall tau with day-block bootstrap
    rng = np.random.default_rng(20261126)
    s_all = np.flatnonzero(per["2016_2019"])
    M = {c: np.vstack([ic[c][m] for m in names]) for c in ("1", "2", "3")}

    def tau(idx, c1, c2):
        return stats.kendalltau(np.nanmean(M[c1][:, idx], 1), np.nanmean(M[c2][:, idx], 1))[0]

    taus = {}
    blocks = [s_all[i:i + 20] for i in range(0, len(s_all), 20)]
    for c1, c2 in (("1", "2"), ("1", "3"), ("2", "3")):
        pt = tau(s_all, c1, c2)
        bs = [tau(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]), c1, c2)
              for _ in range(args.boot)]
        taus[f"{c1}_{c2}"] = {"tau": float(pt), "lo": float(np.nanquantile(bs, 0.025)),
                              "hi": float(np.nanquantile(bs, 0.975))}

    # ---------------------------------------------------------------- H5: decomposition and split-sum test
    h5 = {}
    if "lgb" in names:
        cells = {"oc_log": "lgbmix_000_real", "cc_log": "lgbmix_100_real", "co_log": "lgb_colog"}
        if all(have(c) for c in cells.values()):
            Zs5 = {k: load(oof, c, data, years) for k, c in cells.items()}
            Zs5["sum"] = Zs5["oc_log"] + Zs5["co_log"]
            ic5, _, _, _ = daily({k: Zs5[k] for k in ("sum", "cc_log", "oc_log")}, R["oc"], days, data,
                                 require=common + tuple(Zs5.values()))
            d = ic5["sum"] - ic5["cc_log"]
            s = per["2016_2019"]
            mu, t, _ = two_sided(d[s])
            h5 = {"ic_oc_sum": float(np.nanmean(ic5["sum"][s])), "ic_oc_cc_log": float(np.nanmean(ic5["cc_log"][s])),
                  "ic_oc_oc_log": float(np.nanmean(ic5["oc_log"][s])), "sum_minus_cc_log": mu, "t": t,
                  "sum_minus_cc_log_2020_2021": float(np.nanmean(d[per["2020_2021"]])),
                  "sentence": ("판정 불가 (t 계산 안 됨)" if not np.isfinite(t) else
                               "장중 성능 하락은 예측값 안에서 밤사이 성분이 더해진 효과로 설명된다." if t <= 2 else
                               "덧셈 효과에 더해, 한 정답으로 함께 학습할 때 장중 신호를 덜 배우는 효과도 있다.")}
        else:
            h5 = {"note": "split-sum cells missing"}

    # ---------------------------------------------------------------- robustness (report only) and costs
    feats = list(data.features)
    robust = []
    filters = {}
    chg = data.stock[:, :, feats.index("Change")].astype(np.float64)       # price limit +-30% (since 2015-06-15)
    hit = np.abs(np.nan_to_num(chg)) >= 0.295
    trn = np.nan_to_num(data.stock[:, :, feats.index("Turnover")].astype(np.float64), nan=1.0)
    okf = ~hit & (trn != 0)
    okf_next = np.zeros_like(okf)
    okf_next[:-1] = okf[1:]
    filters["no_limit_hit_or_zero_turnover"] = np.where(okf & okf_next, 1.0, np.nan)
    capr = np.full(data.cap.shape, np.nan)
    for d in days:
        ids = data.members[d]
        c = data.cap[d, ids].astype(np.float64)
        top = ids[np.argsort(-np.nan_to_num(c, nan=-1))[:200]]
        capr[d, top] = 1.0
    filters["top200_cap"] = capr
    for fname, fmask in filters.items():
        req = common + (fmask,)
        icf = {}
        for c in [c for c in ("2", "3", "4", "5") if c in conds]:
            L, w = CONDS[c]
            icf[c], _, _, _ = daily({m: Z[(m, L)] for m in models} | {"comp": comp}, R[w], days, data, require=req)
        s = per["2016_2019"]
        for m in names:
            r = {"filter": fname, "model": m} | {f"ic_{c}": float(np.nanmean(icf[c][m][s])) for c in icf}
            if m != "comp":
                r["G_h1"], r["t_h1"] = one_sided((icf["3"][m] - icf["2"][m])[s], True)[:2]
            robust.append(r)
        if "lgb" in names:
            dd = (icf["3"]["lgb"] - icf["3"]["comp"]) - (icf["2"]["lgb"] - icf["2"]["comp"])
            robust.append({"filter": fname, "model": "H2(lgb,comp)", "G_h1": float(np.nanmean(dd[s])),
                           "t_h1": float(nw_t(dd[s]))})
    pd.DataFrame(robust).to_csv(out / "robustness.csv", index=False)

    tax = np.array([next(v for until, v in TAX if dt < until) for dt in nd[days]])
    cost_rows = []
    for m in names:
        g = ls["3"][m]                                                      # decile long-short, open -> close, %/day
        for c_bp in (0, 10, 20):
            net = g - 2 * (tax + 2 * c_bp / 100)                            # both legs trade at the open and the close
            for p, s in per.items():
                cost_rows.append({"model": m, "one_way_bp": c_bp, "period": p, "gross_pct_day": float(np.nanmean(g[s])),
                                  "net_pct_day": float(np.nanmean(net[s])), "net_pct_year": float(250 * np.nanmean(net[s]))})
    pd.DataFrame(cost_rows).to_csv(out / "costs_condition3.csv", index=False)

    # ---------------------------------------------------------------- write
    h1.to_csv(out / "H1.csv", index=False)
    h4a.to_csv(out / "H4a.csv", index=False)
    h2.to_csv(out / "H2.csv", index=False)
    rev.to_csv(out / "reversals.csv", index=False)
    verdict = {"H1": h1_tier, "H2": h2_tier, "H3": h3_tier, "H3a_no_reversal_1_2": h3a, "H3b_reversal_1_3": h3b,
               "H4a": h4a_tier, "H4b": h4b_tier, "H4b_stats": {"delta": m4b, "t": t4b, "p": p4b},
               "tau_2016_2019": taus, "H5": h5}
    if h1_tier == "지지" and h2_tier == "지지" and h3_tier == "지지":
        overall = "완전 성공"
    elif h1_tier == "지지" and h2_tier == "지지":
        overall = "성공"
    elif (h1_tier in ("지지", "부분 지지") and h2_tier == "부분 지지") or (h1_tier == "부분 지지" and h2_tier == "지지"):
        overall = "부분 성공"
    else:
        overall = "실패"
    if len(models) < len(MODELS):                   # preview with missing models: no verdict
        overall = f"미리보기 (모델 {len(models)}/{len(MODELS)}개, 판정 안 함)"
    verdict["overall_dev"] = overall
    (out / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    lines = ["# v2 개발 구간 결과 (KOSPI 2016~2021, 확증 아님)", "",
             f"- 모델: {', '.join(models)} + 16개 신호 결합(cc 가중). 빠진 칸: {missing or '없음'}",
             f"- 공통 표본: {meta['days_scored']}일, 하루 평균 {meta['firms_per_day']:.0f}종목, 제외 {meta['excluded_share']:.2%}",
             "- 판정은 2016~2019년, 2020~2021년은 부호 확인 (`LOCK_V2_KO.md` §4)", "",
             "## 조건별 Rank IC (2016~2021)", "", md(wide), "",
             "조건: 1 = L1→cc, 2 = L1→oc, 3 = L2→oc, 4 = L1→q, 5 = L3→q, 4p = L2→cc, co_L1 = L1→밤사이", "",
             "## 판정 (개발 구간)", "",
             f"| 검정 | 결과 |", "|---|---|",
             f"| H1 장중 정렬 이득 | {h1_tier} |", f"| H2 격차 변화 | {h2_tier} |",
             f"| H3 STRATA 대조 | {h3_tier} (①→② 역전 없음 {h3a}, ①→③ 역전 있음 {h3b}) |",
             f"| H4a Qlib 정렬 이득 | {h4a_tier} |", f"| H4b Qlib (LightGBM, 결합) | {h4b_tier} |",
             f"| **종합 (개발 구간)** | **{overall}** |", "",
             "## H1 (③ − ②, 2016~2019)", "", md(h1[["model", "mean_2016_2019", "t_2016_2019", "p_holm", "mean_2020_2021"]], False), "",
             "## H2 (Δ = D③ − D②, 2016~2019)", "", md(h2[["A", "B", "D1", "D2", "D3", "delta_2016_2019", "t_2016_2019", "p_holm"]], False), "",
             "## 순위 역전 (2016~2019, +1 = A 우위, −1 = B 우위)", "",
             (md(rev[rev.reversal_1_2 | rev.reversal_1_3 | rev.reversal_2_3], False)
              if (rev.reversal_1_2 | rev.reversal_1_3 | rev.reversal_2_3).any() else "없음"), "",
             f"## Kendall τ (2016~2019, 블록 부트스트랩 95%)", "",
             "\n".join(f"- {k}: {v['tau']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in taus.items()), "",
             "## H5 분리 합산", "", json.dumps(h5, ensure_ascii=False, default=float), ""]
    (out / "report_ko.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
