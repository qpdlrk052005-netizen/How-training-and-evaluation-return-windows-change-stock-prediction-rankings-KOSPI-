"""Answer the external review's point 2: score saved forecasts on the Qlib-style window too.
Windows (forecast made after the close of day t):
  cc  = close t   -> close t+1   (the label used so far)
  co  = close t   -> open t+1    (overnight)
  oc  = open t+1  -> close t+1   (next-day intraday)
  lag = close t+1 -> close t+2   (Qlib default label Ref($close,-2)/Ref($close,-1)-1)
KOSPI 2016-2021 development days only; days whose t+2 falls after 2021-12-31 are dropped. Saved forecasts only.
Run with R4_PROCESSED=rev4/data/processed_legacy_firstfiling (the data the main tables used)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # rev4/
sys.path.insert(0, str(ROOT / "code"))
warnings.filterwarnings("ignore")
from r4_common import RESULTS, load_data4  # noqa: E402
from bench_eval import SIGNALS, anomaly_composite, nw_t  # noqa: E402
import bench_eval  # noqa: E402
from r4_fix_diagnostic import load  # noqa: E402
from r4_model_search_eval import YEARS  # noqa: E402
from r4_fin_eval import daily  # noqa: E402
from r4_explore_bigmoves import LAST_DEV  # noqa: E402

data, _ = load_data4()
F = list(data.features)
raw = {s: data.stock[:, :, F.index(s)].astype(np.float64) for s in set(SIGNALS + ["Change", "Gap"]) if s in F}
nd = np.asarray(data.next_dates)
days = np.concatenate([data.expanding(k)[1] for k in YEARS])
days = days[days + 1 < len(nd)]
days = days[nd[days + 1] <= LAST_DEV]                 # t+2 must stay inside the development period
assert nd[days + 1].max() <= LAST_DEV
yrs = data.years[days]

shape = data.cap.shape
oc_all = np.full(shape, np.nan)
with np.errstate(all="ignore"):
    oc_all[:-1] = 100 * ((1 + raw["Change"][1:]) / (1 + raw["Gap"][1:]) - 1)
    co_all = 100 * ((1 + data.firm_y / 100) / (1 + oc_all / 100) - 1)
lag_all = np.full(shape, np.nan)
lag_all[:-1] = data.firm_y[1:]
W = {}
for name, arr in (("cc", data.firm_y), ("co", co_all), ("oc", oc_all), ("lag", lag_all)):
    R = np.full(shape, np.nan)
    R[days] = np.where(np.isfinite(data.firm_y[days]), arr[days], np.nan)
    W[name] = R

bench_eval.SIGNALS[:] = [s for s in SIGNALS if s in raw]
comp_cc, _ = anomaly_composite(data, raw)

OUR, BEN = RESULTS / "oof", RESULTS / "bench" / "oof"
cc_cells = {"LightGBM": (BEN, "lgb"), "MLP": (OUR, "nn_mlp_mse"), "Full": (OUR, "nn"), "GRU": (BEN, "gru"),
            "Ridge(lin)": (BEN, "lin"), "Ridge": (BEN, "ridge"), "MASTER": (BEN, "master"), "DTML": (BEN, "dtml")}
oc_cells = {"LightGBM_oc": (BEN, "lgb_oc"), "Full_oc": (OUR, "nn_full_oc"), "GRU_oc": (BEN, "gru__oc"),
            "MLP_oc": (OUR, "nn_mlp_oc"), "MASTER_oc": (BEN, "master__oc"), "Ridge_oc": (BEN, "ridge__oc")}
Zs = {}
for k, (f, n) in {**cc_cells, **oc_cells}.items():
    try:
        Zs[k] = load(f, n, data, YEARS)
    except Exception as e:  # noqa: BLE001
        print("skip", k, e)
Zs["composite"] = comp_cc

req = tuple(W.values())
ic = {}
for w, R in W.items():
    ic[w], _, used, uni = daily(Zs, R, days, data, require=req)
rows = []
for m in Zs:
    r = {"model": m}
    for w in W:
        r[w] = np.nanmean(ic[w][m])
    r["lag_16_19"] = np.nanmean(ic["lag"][m][yrs <= 2019])
    r["lag_20_21"] = np.nanmean(ic["lag"][m][yrs >= 2020])
    rows.append(r)
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\ndays", len(days), "firms/day", round(used.mean(), 1))


def pair(a, b, w, sel=None):
    d = ic[w][a] - ic[w][b]
    if sel is not None:
        d = d[sel]
    return f"{np.nanmean(d):+.4f} (t {nw_t(d):.1f})"


for a, b in (("composite", "LightGBM"), ("LightGBM_oc", "LightGBM"), ("LightGBM_oc", "composite")):
    print(f"{a} - {b}: " + "  ".join(f"{w} {pair(a, b, w)}" for w in W)
          + f"  | lag 16-19 {pair(a, b, 'lag', yrs <= 2019)}  lag 20-21 {pair(a, b, 'lag', yrs >= 2020)}")
