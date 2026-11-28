"""Does H2 get stronger with more training seeds? (dev 2016-2019, report only, 2026-11-28)
Rebuilds the H2 tests with 1, 2 and 3 seed ensembles (every subset of the 3 seeds; the same seeds for the cc and the
oc cell and for every model) and reports the pair delta, its Newey-West t and the Holm count per ensemble size."""
import sys
from itertools import combinations
import numpy as np
from r4_common import RESULTS, load_data4
import bench_eval
from bench_eval import SIGNALS, anomaly_composite
from r4_fix_diagnostic import load
from r4_fin_eval import daily
from r4_v2_dev_eval import returns, YEARS, LAST_DEV, CELLS, one_sided, two_sided, holm

oof = RESULTS / "bench" / "oof_v2"
data, _ = load_data4()
nd = np.asarray(data.next_dates)
days = np.concatenate([data.expanding(k)[1] for k in YEARS]); days = days[nd[days] <= LAST_DEV]
s1619 = data.years[days] <= 2019
R = returns(data)
raw = {k: data.stock[:, :, list(data.features).index(k)].astype(np.float64) for k in set(SIGNALS) if k in data.features}
bench_eval.SIGNALS[:] = [k for k in SIGNALS if k in raw]
comp, _ = anomaly_composite(data, raw)
strata = ["mlp", "lstm", "gru", "tcn", "transformer"]
models = strata + ["lgb"]
pairs = [("lgb", "comp")] + list(combinations(strata, 2))
subsets = {1: [(0,), (1,), (2,)], 2: [(0, 1), (0, 2), (1, 2)], 3: [(0, 1, 2)]}

res = {}                                   # (n, subset) -> {"G": {m: G}, "pairs": [(delta, t, p, sd)]}
for n, subs in subsets.items():
    for S in subs:
        Z = {(m, L): load(oof, CELLS[m][L], data, list(YEARS), seeds=S) for m in models for L in (0, 1)}
        req = tuple(Z.values()) + (comp,) + tuple(R.values())
        ic2 = daily({m: Z[(m, 0)] for m in models} | {"comp": comp}, R["oc"], days, data, require=req)[0]
        ic3 = daily({m: Z[(m, 1)] for m in models} | {"comp": comp}, R["oc"], days, data, require=req)[0]
        G = {m: float(np.nanmean((ic3[m] - ic2[m])[s1619])) for m in models}
        rows = []
        for A, B in pairs:
            d = ((ic3[A] - ic3[B]) - (ic2[A] - ic2[B]))[s1619]
            mean, t, p = one_sided(d, True) if (A, B) == ("lgb", "comp") else two_sided(d)
            rows.append((mean, t, p, float(np.nanstd(d))))
        res[(n, S)] = {"G": G, "pairs": rows}
        print(f"done seeds {S}", flush=True)
        del Z

print("\nH1 G 2016-19 by ensemble size (mean over subsets)")
for m in models:
    print(f"  {m:>11s} " + "  ".join(f"n={n}: {np.mean([res[(n, S)]['G'][m] for S in subsets[n]]):.4f}" for n in subsets))
print("\nH2 pairs 2016-19: delta x1000 / NW t / daily sd x1000 (mean over subsets); Holm-significant in how many subsets")
for i, (A, B) in enumerate(pairs):
    cells = []
    for n in subsets:
        rr = [res[(n, S)]["pairs"][i] for S in subsets[n]]
        sig = sum(holm([r[2] for r in res[(n, S)]["pairs"]])[i] < 0.05 for S in subsets[n])
        cells.append(f"n={n}: {1000 * np.mean([r[0] for r in rr]):+6.2f} t {np.mean([r[1] for r in rr]):+5.2f} "
                     f"sd {1000 * np.mean([r[3] for r in rr]):5.1f} sig {sig}/{len(subsets[n])}")
    print(f"  {A + '-' + B:>17s}  " + " | ".join(cells))
print("\nnumber of Holm-significant STRATA pairs per subset")
for n in subsets:
    print(f"  n={n}: " + ", ".join(f"{S}: {int(np.sum(holm([r[2] for r in res[(n, S)]['pairs']])[1:] < 0.05))}"
                                    for S in subsets[n]))
