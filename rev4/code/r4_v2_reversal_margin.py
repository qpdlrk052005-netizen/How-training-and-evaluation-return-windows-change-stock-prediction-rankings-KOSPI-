"""How safe are the preview's rank reversals once all 16 H2 pairs enter the Holm step? (dev period only)

For each available STRATA pair and conditions 1, 2, 3: one-sided p (2016-2019) that A is ahead / B is ahead,
and the same p times 16 (Bonferroni, the worst case Holm can reach with 16 pairs)."""
import sys
from itertools import combinations
import numpy as np
from r4_common import RESULTS, load_data4
import bench_eval
from bench_eval import SIGNALS, anomaly_composite
from r4_fix_diagnostic import load
from r4_fin_eval import daily
from r4_v2_dev_eval import returns, YEARS, LAST_DEV, CELLS, CONDS, one_sided

oof = RESULTS / "bench" / "oof_v2"
data, _ = load_data4()
nd = np.asarray(data.next_dates)
days = np.concatenate([data.expanding(k)[1] for k in YEARS]); days = days[nd[days] <= LAST_DEV]
s = data.years[days] <= 2019
R = returns(data)
models = ["mlp", "lstm", "gru", "tcn", "transformer", "lgb"]
Z = {(m, L): load(oof, CELLS[m][L], data, list(YEARS)) for m in models for L in (0, 1)}
raw = {k: data.stock[:, :, list(data.features).index(k)].astype(np.float64) for k in set(SIGNALS) if k in data.features}
bench_eval.SIGNALS[:] = [k for k in SIGNALS if k in raw]
comp, _ = anomaly_composite(data, raw)
common = tuple(Z.values()) + (comp,) + tuple(R.values())
ic = {}
for c in ("1", "2", "3"):
    L, w = CONDS[c]
    ic[c] = daily({m: Z[(m, L)] for m in models} | {"comp": comp}, R[w], days, data, require=common)[0]
strata = ["mlp", "lstm", "gru", "tcn", "transformer"]
print(f"{'pair':>10} | " + " | ".join(f"cond {c}: mean, p(A>B), p(B>A), x16" for c in ("1", "2", "3")))
for A, B in combinations(strata, 2):
    out = []
    for c in ("1", "2", "3"):
        g = (ic[c][A] - ic[c][B])[s]
        mu, t, pa = one_sided(g, True)
        pb = one_sided(g, False)[2]
        p = min(pa, pb)
        out.append(f"{mu:+.4f} t{t:+5.1f} p {p:.1e} x16 {min(1, 16 * p):.3f}{' *' if 16 * p < 0.05 else ''}")
    print(f"{A + '-' + B:>10} | " + " | ".join(out))
