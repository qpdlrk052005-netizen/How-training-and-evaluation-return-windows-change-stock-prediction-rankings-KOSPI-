"""Partial preview: LSTM cc-trained cells (conditions 1, 2, 4, co_L1) next to the finished models, same day set and universe rule."""
import sys
import numpy as np
from r4_common import RESULTS, load_data4
import bench_eval
from bench_eval import SIGNALS, anomaly_composite, nw_t
from r4_fix_diagnostic import load
from r4_fin_eval import daily
from r4_v2_dev_eval import returns, YEARS, LAST_DEV, CELLS

oof = RESULTS / "bench" / "oof_v2"
data, _ = load_data4()
nd = np.asarray(data.next_dates)
days = np.concatenate([data.expanding(k)[1] for k in YEARS]); days = days[nd[days] <= LAST_DEV]
yrs = data.years[days]
R = returns(data)
full = ["lgb", "gru", "tcn"]
Z = {(m, L): load(oof, CELLS[m][L], data, list(YEARS)) for m in full for L in (0, 1)}
Z[("lstm", 0)] = load(oof, CELLS["lstm"][0], data, list(YEARS))
raw = {s: data.stock[:, :, list(data.features).index(s)].astype(np.float64) for s in set(SIGNALS) if s in data.features}
bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
comp, _ = anomaly_composite(data, raw)
common = tuple(Z.values()) + (comp,) + tuple(R.values())
names = ["lgb", "gru", "tcn", "lstm", "comp"]
Zs = {m: Z[(m, 0)] for m in names[:-1]} | {"comp": comp}
print(f"{'model':>6} {'①cc':>7} {'②oc':>7} {'④q':>7} {'co':>7}   G=①-② 16-19 (t)")
res = {w: daily(Zs, R[w], days, data, require=common)[0] for w in ("cc", "oc", "q", "co")}
for m in names:
    v = [np.nanmean(res[w][m]) for w in ("cc", "oc", "q", "co")]
    g = (res["cc"][m] - res["oc"][m])[yrs <= 2019]
    g2 = (res["cc"][m] - res["oc"][m])[yrs >= 2020]
    print(f"{m:>6} {v[0]:7.3f} {v[1]:7.3f} {v[2]:7.3f} {v[3]:7.3f}   {np.nanmean(g):+.4f} ({nw_t(g[np.isfinite(g)]):.1f})  20-21 {np.nanmean(g2):+.4f}")
