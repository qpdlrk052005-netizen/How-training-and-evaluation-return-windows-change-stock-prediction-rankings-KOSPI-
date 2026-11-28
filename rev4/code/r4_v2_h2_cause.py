"""Why did the H2 pairs change after the rule change? (dev, report only)
A: yearly IC (1, 2, 3) and G = IC3 - IC2 per model, old rule vs new rule (old = legacy files where moved).
B: training-seed noise of G and of the pair delta (jackknife over the 3 seeds, new rule)."""
import sys
from itertools import combinations
import numpy as np
from r4_common import RESULTS, load_data4
from r4_fin_eval import daily
from r4_v2_dev_eval import returns, YEARS, LAST_DEV, CELLS, CONDS

oof = RESULTS / "bench" / "oof_v2"
leg = RESULTS / "bench" / "oof_v2_legacy_epoch1"
data, _ = load_data4()
nd = np.asarray(data.next_dates)
days = np.concatenate([data.expanding(k)[1] for k in YEARS]); days = days[nd[days] <= LAST_DEV]
yrs = data.years[days]
R = returns(data)
models = ["mlp", "lstm", "gru", "tcn", "transformer", "master"]
strata = models[:5]


def loadsel(cell, seeds=(0, 1, 2), legacy=False):
    Z = np.full(data.cap.shape, np.nan, np.float32)
    for k in YEARS:
        folder = leg if legacy and (leg / cell / f"k{k}_s0.npz").exists() else oof
        rs = []
        for s in seeds:
            z = np.load(folder / cell / f"k{k}_s{s}.npz", allow_pickle=False)
            dk, lengths = z["days"], z["lengths"]
            rs.append(z["r"])
        r = np.mean(rs, axis=0)
        off = np.r_[0, np.cumsum(lengths)]
        for i, d in enumerate(dk):
            Z[d, data.members[d]] = r[off[i]:off[i + 1]]
    return Z


moved = {(c.name, int(f.name[1:5])) for c in leg.iterdir() if c.is_dir() for f in c.glob("k*_s0.npz")}
Z = {(m, L, v): loadsel(CELLS[m][L], legacy=(v == "old")) for m in models for L in (0, 1) for v in ("old", "new")}
common = tuple(Z.values()) + tuple(R.values())
ic = {}
for c in ("1", "2", "3"):
    L, lab = CONDS[c]
    out = daily({f"{m}|{v}": Z[(m, L, v)] for m in models for v in ("old", "new")}, R[lab], days, data, require=common)[0]
    for m in models:
        for v in ("old", "new"):
            ic[(c, m, v)] = out[f"{m}|{v}"]

periods = [(str(y), yrs == y) for y in YEARS] + [("16-19", yrs <= 2019), ("20-21", yrs >= 2020)]
print("A. new - old by model and year (x1000). cells retrained that year: c = cc-trained, o = oc-trained")
print(f"{'':12s}" + "".join(f"{p:>22s}" for p, _ in periods))
for m in models:
    for what in ("d1", "d2", "d3", "dG"):
        row = []
        for p, s in periods:
            f = lambda c, v: np.nanmean(ic[(c, m, v)][s])
            if what == "dG":
                x = (f("3", "new") - f("2", "new")) - (f("3", "old") - f("2", "old"))
            else:
                c = what[1]
                x = f(c, "new") - f(c, "old")
            tag = ""
            if what == "d1" and p.isdigit():
                tag = ("c" if (m, int(p)) in moved else "-") + ("o" if (m + "__oc", int(p)) in moved else "-")
            row.append(f"{1000 * x:+7.2f} {tag:>2s}")
        print(f"{m:>11s} {what}" + "".join(f"{r:>22s}" for r in row))
    print()

# B. seed noise (jackknife over seeds; the same seeds left out of the cc and the oc cell)
print("B. jackknife SE over the 3 training seeds (new rule), x1000")
loo = [(0, 1), (0, 2), (1, 2)]
G = {}
for m in models:
    Zl = {(L, j): loadsel(CELLS[m][L], seeds=loo[j]) for L in (0, 1) for j in range(3)}
    o2 = daily({j: Zl[(0, j)] for j in range(3)}, R["oc"], days, data, require=common)[0]
    o3 = daily({j: Zl[(1, j)] for j in range(3)}, R["oc"], days, data, require=common)[0]
    G[m] = {p: np.array([np.nanmean(o3[j][s]) - np.nanmean(o2[j][s]) for j in range(3)]) for p, s in periods}
    del Zl


def jse(x):
    return np.sqrt((len(x) - 1) / len(x) * np.sum((x - x.mean()) ** 2))


for m in models:
    print(f"{m:>11s} SE(G)  " + " ".join(f"{p}:{1000 * jse(G[m][p]):5.2f}" for p, _ in periods))
print()
print("pair delta = G_A - G_B: value (new rule, 3-seed ensemble) and jackknife SE over seeds, x1000")
for A, B in combinations(strata, 2):
    cells = []
    for p, s in periods:
        full = (np.nanmean(ic[("3", A, "new")][s]) - np.nanmean(ic[("2", A, "new")][s])) - \
               (np.nanmean(ic[("3", B, "new")][s]) - np.nanmean(ic[("2", B, "new")][s]))
        se = jse(G[A][p] - G[B][p])
        cells.append(f"{p}:{1000 * full:+6.2f}({1000 * se:4.2f})")
    print(f"{A + '-' + B:>17s} " + " ".join(cells))
