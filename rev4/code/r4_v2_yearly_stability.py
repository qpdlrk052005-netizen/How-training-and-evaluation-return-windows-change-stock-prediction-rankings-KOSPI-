"""Year-by-year consistency of the dev-period effects (2016-2021 only; the confirmatory years are not touched).

Per year: H1 gain G = IC3 - IC2 per model (t), IC1 and IC3 ranks, Kendall tau between the IC1 and IC3 rankings,
and the sign of the gap in conditions 1 and 3 for the reversal pairs."""
import sys
import numpy as np
from scipy import stats
from r4_common import RESULTS, load_data4
import bench_eval
from bench_eval import SIGNALS, anomaly_composite, nw_t
from r4_fix_diagnostic import load
from r4_fin_eval import daily
from r4_v2_dev_eval import returns, YEARS, LAST_DEV, CELLS, CONDS

oof = RESULTS / "bench" / "oof_v2"
data, _ = load_data4()
nd = np.asarray(data.next_dates)
days = np.concatenate([data.expanding(k)[1] for k in YEARS]); days = days[nd[days] <= LAST_DEV]
yrs = data.years[days]
R = returns(data)
models = [m for m in ("mlp", "lstm", "gru", "tcn", "transformer", "mamba", "master", "lgb")
          if all((oof / CELLS[m][L] / f"k{k}_s{s}.npz").exists() for L in (0, 1) for k in YEARS for s in (0, 1, 2))]
Z = {(m, L): load(oof, CELLS[m][L], data, list(YEARS)) for m in models for L in (0, 1)}
raw = {k: data.stock[:, :, list(data.features).index(k)].astype(np.float64) for k in set(SIGNALS) if k in data.features}
bench_eval.SIGNALS[:] = [k for k in SIGNALS if k in raw]
comp, _ = anomaly_composite(data, raw)
common = tuple(Z.values()) + (comp,) + tuple(R.values())
ic = {c: daily({m: Z[(m, CONDS[c][0])] for m in models} | {"comp": comp}, R[CONDS[c][1]], days, data, require=common)[0]
      for c in ("1", "2", "3")}
ic["co"] = daily({m: Z[(m, 0)] for m in models} | {"comp": comp}, R["co"], days, data, require=common)[0]
Y = sorted(set(yrs))
names = models + ["comp"]
print("models:", models)
print("\nH1 gain G = IC3 - IC2 by year (t)")
for m in models:
    g = ic["3"][m] - ic["2"][m]
    print(f"{m:>12} " + " ".join(f"{np.nanmean(g[yrs == y]):+.3f} ({nw_t(g[(yrs == y) & np.isfinite(g)]):4.1f})" for y in Y))
for c in ("1", "3", "co"):
    print(f"\nrank in condition {c} by year (1 = best)")
    M = np.array([[np.nanmean(ic[c][m][yrs == y]) for y in Y] for m in names])
    rk = (-M).argsort(0).argsort(0) + 1
    for i, m in enumerate(names):
        print(f"{m:>12} " + " ".join(f"{r:>3d}" for r in rk[i]) + "   IC " + " ".join(f"{v:.3f}" for v in M[i]))
print("\nKendall tau between the condition-1 and condition-3 rankings, by year")
for y in Y:
    a = [np.nanmean(ic["1"][m][yrs == y]) for m in names]
    b = [np.nanmean(ic["3"][m][yrs == y]) for m in names]
    print(f"  {y}: all {stats.kendalltau(a, b)[0]:+.3f}   deep only {stats.kendalltau(a[:-2], b[:-2])[0]:+.3f}")
print("\nreversal pairs: gap A - B by year in conditions 1 and 3")
for A, B in (("mlp", "gru"), ("gru", "tcn"), ("gru", "transformer")):
    if A in models and B in models:
        for c in ("1", "3"):
            d = ic[c][A] - ic[c][B]
            print(f"{A + '-' + B:>16} cond {c}: " + " ".join(f"{np.nanmean(d[yrs == y]):+.4f}" for y in Y))
print("\nH2 delta = D3 - D2 by year, all STRATA pairs (+ = A gains relative to B after retraining)")
from itertools import combinations as _comb
_strata = [m for m in models if m not in ("master", "lgb")]
for A, B in _comb(_strata, 2):
    dl = (ic["3"][A] - ic["3"][B]) - (ic["2"][A] - ic["2"][B])
    v = [np.nanmean(dl[yrs == y]) for y in Y]
    print(f"{A + '-' + B:>18} " + " ".join(f"{x:+.4f}" for x in v)
          + f"   2016-19 {np.nanmean(dl[yrs <= 2019]):+.4f}  2020-21 {np.nanmean(dl[yrs >= 2020]):+.4f}"
          + f"  years with the 2016-19 sign: {sum(np.sign(x) == np.sign(np.nanmean(dl[yrs <= 2019])) for x in v)}/6")
