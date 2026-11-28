"""Sensitivity (report only, dev period): the 2016 fold has 247 training days and the cc-trained LSTM and GRU stopped
after their first epoch there. Recompute the pooled ranking statistics on 2017-2019 next to the locked 2016-2019."""
import sys
from itertools import combinations
import numpy as np
from scipy import stats
from r4_common import RESULTS, load_data4
import bench_eval
from bench_eval import SIGNALS, anomaly_composite
from r4_fix_diagnostic import load
from r4_fin_eval import daily
from r4_v2_dev_eval import returns, YEARS, LAST_DEV, CELLS, CONDS, one_sided, two_sided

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
names = models + ["comp"]
strata = [m for m in models if m not in ("master", "lgb")]
for label, s in (("2016-2019 (locked)", yrs <= 2019), ("2017-2019 (without the 2016 fold)", (yrs >= 2017) & (yrs <= 2019))):
    print(f"\n== {label}")
    mean = {c: [np.nanmean(ic[c][m][s]) for m in names] for c in ic}
    for c in ("1", "3"):
        order = [names[i] for i in np.argsort(mean[c])[::-1]]
        print(f"  order cond {c}: {' > '.join(order)}")
    print(f"  Kendall tau 1-2 {stats.kendalltau(mean['1'], mean['2'])[0]:+.3f}, 1-3 {stats.kendalltau(mean['1'], mean['3'])[0]:+.3f}")
    print("  STRATA pairs: one-sided p x16 (worst-case Holm) for A ahead / B ahead in cond 1, 2, 3; H2 delta two-sided p x16")
    for A, B in combinations(strata, 2):
        row = []
        for c in ("1", "2", "3"):
            g = (ic[c][A] - ic[c][B])[s]
            pa, pb = one_sided(g, True)[2], one_sided(g, False)[2]
            sig = "A" if 16 * pa < 0.05 else ("B" if 16 * pb < 0.05 else ".")
            row.append(f"{np.nanmean(g):+.4f}{sig}")
        dl = ((ic["3"][A] - ic["3"][B]) - (ic["2"][A] - ic["2"][B]))[s]
        pd_ = two_sided(dl)[2]
        rev13 = {row[0][-1], row[2][-1]} == {"A", "B"}
        rev12 = {row[0][-1], row[1][-1]} == {"A", "B"}
        print(f"  {A + '-' + B:>16}  1:{row[0]}  2:{row[1]}  3:{row[2]}  delta {np.nanmean(dl):+.4f} p16 {min(1, 16 * pd_):.3f}"
              f"{'  REV 1-2' if rev12 else ''}{'  REV 1-3' if rev13 else ''}")
