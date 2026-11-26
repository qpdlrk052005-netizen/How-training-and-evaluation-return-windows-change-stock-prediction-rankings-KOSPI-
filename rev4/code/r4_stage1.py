"""Stage 1: firm forecasters F^(k) and their cross-fitted outputs (rev4 spec section 3).

NN (poster Figure 1): trading GRU (+ financial GRU when quarterly data exist) -> fuse -> GAT on the firm graph
-> firm vector h_i; market GRU -> m_t; shared head([h_i, m_t]) -> r_hat_i (next-day firm return, %).
Lin: pooled ridge on [x_i, CapPct_i] (lambda = 1000, intercept unpenalised).

F^(k) uses only labels realised before 1 Jan k; early stopping on the last 20% of those days; it predicts only the
days of year k. Output: rev4/results/oof/{nn|lin}/k{year}_s{seed}.npz

  python -X utf8 rev4/code/r4_stage1.py --model nn --years 2016-2021 --seeds 0,1,2,3,4
"""
import argparse
from copy import deepcopy
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from r4_common import (RESULTS, SECTOR_LEADERS, FinancialSequences, GraphProvider, NeuralBatches, TEST_YEARS,
                       load_data4, log_to, year_days)

HIDDEN, MARKET_HIDDEN, HEADS, DROPOUT = 32, 16, 4, 0.1
LR, WEIGHT_DECAY, BATCH_DAYS = 1e-3, 1e-4, 16
SUB_DAYS = 8          # memory only: gradient accumulation inside each 16-day batch (see accumulate)
ES_FRACTION, PATIENCE = 0.2, 2
RIDGE_LAMBDA = 1000.0
OOF = RESULTS / "oof"
# Architecture decision study (rev4/poster/ARCH_DECISION_PROTOCOL_KO.md, 2026-11-23). Defaults reproduce the study.
ARCH = "full"          # full | mlp | nograph | nofin | nomarket | p0 | r1
LOSS_MODE = "mse"      # mse: clipped return MSE | rank: MSE on the day's Gaussian-rank transformed return
ARCHES, LOSSES = ("full", "mlp", "nograph", "nofin", "nomarket", "p0", "r1", "tc", "tcr1", "tcc"), ("mse", "rank", "ocrank", "oc")
# oc (PAPER_EXPERIMENTS_KO.md 2): MSE on the raw next open -> next close return (%), clipped at the training 1%/99%
# tc / tcr1 (MODEL_SEARCH_PROTOCOL_KO.md 4-1, two-clock model): + daily overnight / intraday rank channels in the
# trading GRU; two heads (overnight rank, auxiliary; intraday rank, main, conditioned on the detached overnight
# forecast); loss = intraday + AUX_WEIGHT * overnight; tcr1 uses the R1 spillover graph. Requires --loss ocrank.
TWO_CLOCK, AUX_WEIGHT = ("tc", "tcr1", "tcc"), 0.5
# tcc (round C1, MODEL_SEARCH_PROTOCOL_KO.md 4-2): tc + the 9 CLOCK features of the LightGBM baseline at the fuse layer
# ocrank (MODEL_SEARCH_PROTOCOL_KO.md round B): MSE on the day's Gaussian rank of the next open -> next close return
# Relation-module candidates (ARCH_DECISION_PROTOCOL_KO.md 7-2 and 8-1, fixed 2026-11-23 before training)
#   p0  the step-1 MLP + 9 peer inputs: {sector leaders, sector, correlation neighbours} x {today's return,
#       foreign net buying, individual net buying}, daily cross-sectional ranks
#   r1  Full with a spillover graph: messages carry the neighbour's standardised today return and flows; sector edges
#       only leader -> member; correlation edges directed kNN (i receives from its own top-10); one attention per
#       relation type, outputs added
PEER_FIELDS = ("Change", "ForeignNetBuy", "IndivNetBuy")
SPILL_TODAY = ("Change", "ForeignNetBuy", "InstNetBuy", "IndivNetBuy")
KNN, CORR_WINDOW, CORR_MIN_OBS = 10, 60, 40


# ------------------------------------------------------------------ model
class GraphAttention(nn.Module):
    def __init__(self, hidden=HIDDEN, heads=HEADS):
        super().__init__()
        self.heads = heads
        self.project = nn.Linear(hidden, hidden, bias=False)
        self.out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.a_src = nn.Parameter(torch.empty(heads, hidden // heads))
        self.a_dst = nn.Parameter(torch.empty(heads, hidden // heads))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, edges):
        source, target = edges
        n = x.shape[0]
        z = self.project(F.dropout(x, DROPOUT, self.training)).reshape(n, self.heads, -1)
        logits = F.leaky_relu((z * self.a_src).sum(-1)[source] + (z * self.a_dst).sum(-1)[target], 0.2)
        idx = target[:, None].expand(-1, self.heads)
        with torch.no_grad():
            peak = logits.new_full((n, self.heads), -torch.inf).scatter_reduce_(0, idx, logits, "amax")
        num = (logits - peak[target]).exp()
        den = logits.new_zeros((n, self.heads)).index_add_(0, target, num)
        att = F.dropout(num / den[target], DROPOUT, self.training)
        agg = torch.zeros_like(z).index_add_(0, target, z[source] * att[..., None])
        return self.norm(x + self.out(F.elu(agg.reshape(n, -1))))


class RelationAttention(nn.Module):
    """One relation type of the R1 spillover graph: attention over incoming edges; the message of source j is
    W x_j + U u_j, where u_j are j's standardised features of today (return and flows)."""

    def __init__(self, extra, hidden=HIDDEN, heads=HEADS):
        super().__init__()
        self.heads = heads
        self.project = nn.Linear(hidden, hidden, bias=False)
        self.extra = nn.Linear(extra, hidden, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, hidden // heads))
        self.a_dst = nn.Parameter(torch.empty(heads, hidden // heads))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x, u, edges):
        source, target = edges
        n = x.shape[0]
        z = self.project(F.dropout(x, DROPOUT, self.training))
        msg = (z + self.extra(u)).reshape(n, self.heads, -1)
        z = z.reshape(n, self.heads, -1)
        logits = F.leaky_relu((msg * self.a_src).sum(-1)[source] + (z * self.a_dst).sum(-1)[target], 0.2)
        idx = target[:, None].expand(-1, self.heads)
        with torch.no_grad():
            peak = logits.new_full((n, self.heads), -torch.inf).scatter_reduce_(0, idx, logits, "amax")
        num = (logits - peak[target]).exp()
        den = logits.new_zeros((n, self.heads)).index_add_(0, target, num)
        att = F.dropout(num / den[target], DROPOUT, self.training)
        agg = torch.zeros_like(msg).index_add_(0, target, msg[source] * att[..., None])
        return agg.reshape(n, -1)


class SpilloverGraph(nn.Module):
    TYPES = ("ind", "corr")

    def __init__(self, extra):
        super().__init__()
        self.rel = nn.ModuleDict({t: RelationAttention(extra) for t in self.TYPES})
        self.out = nn.ModuleDict({t: nn.Linear(HIDDEN, HIDDEN) for t in self.TYPES})
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, x, u, edges):
        update = sum(self.out[t](F.elu(self.rel[t](x, u, edges[t]))) for t in self.TYPES)
        return self.norm(x + update)


class FirmForecaster(nn.Module):
    """arch='full' is the study model. Ablations: 'nograph', 'nofin', 'nomarket' drop one block; 'mlp' feeds the
    same day's information flat (firm features, latest financial row, the day's market row) to a 2-layer MLP."""

    def __init__(self, p, m, q=None, arch="full", today_idx=None, n_peer=0):
        super().__init__()
        self.arch = arch
        if arch == "nofin":
            q = None
        self.q = q
        if arch in ("mlp", "p0"):
            d_in = (p + 2) + ((q + 1) if q else 0) + m + (n_peer if arch == "p0" else 0)
            self.mlp = nn.Sequential(nn.Linear(d_in, 64), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(64, HIDDEN), nn.GELU())
            self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
                                      nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))
            return
        self.trade = nn.GRU(p + 2 + (2 if arch in TWO_CLOCK else 0), HIDDEN, batch_first=True)
        self.fin = nn.GRU(q + 1, HIDDEN, batch_first=True) if q else None
        self.n_static = n_peer if arch == "tcc" else 0
        self.fuse = nn.Sequential(nn.Linear(HIDDEN * (2 if q else 1) + self.n_static, HIDDEN), nn.GELU())
        if arch in ("r1", "tcr1"):
            self.register_buffer("today_idx", torch.as_tensor(today_idx, dtype=torch.long))
            self.graph = SpilloverGraph(len(today_idx))
        else:
            self.graph = GraphAttention() if arch != "nograph" else None
        self.market = nn.GRU(m, MARKET_HIDDEN, batch_first=True) if arch != "nomarket" else None
        width = HIDDEN + (MARKET_HIDDEN if self.market is not None else 0)
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(width + (1 if arch in TWO_CLOCK else 0), HIDDEN),
                                  nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))
        if arch in TWO_CLOCK:
            self.head_co = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(width, HIDDEN), nn.GELU(),
                                         nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1))

    def forward(self, b):
        n_days = b["market_history"].shape[0]
        if self.arch in ("mlp", "p0"):
            parts = [b["history"][:, -1]]
            if self.q:
                parts.append(b["fin_seq"][:, -1])
            parts.append(b["market_history"][:, -1][b["node_day"]])
            if self.arch == "p0":
                parts.append(b["peer"])
            h = self.mlp(torch.cat(parts, -1))
            return self.head(h).squeeze(-1), h, h.new_zeros(n_days, MARKET_HIDDEN)
        h = self.trade(b["history"])[1][-1]
        if self.fin is not None:
            h = torch.cat([h, self.fin(b["fin_seq"])[1][-1]], -1)
        if getattr(self, "n_static", 0):
            h = torch.cat([h, b["peer"]], -1)
        h = self.fuse(h)
        if self.arch in ("r1", "tcr1"):
            u = b["history"][:, -1][:, self.today_idx]
            h = self.graph(h, u, {"ind": b["edges_ind"], "corr": b["edges_corr"]})
        elif self.graph is not None:
            h = self.graph(h, b["edges"])
        if self.market is None:
            return self.head(h).squeeze(-1), h, h.new_zeros(n_days, MARKET_HIDDEN)
        m = self.market(b["market_history"])[1][-1]
        z = torch.cat([h, m[b["node_day"]]], -1)
        if self.arch in TWO_CLOCK:
            co = self.head_co(z).squeeze(-1)
            self.last_co = co
            z = torch.cat([z, co.detach()[:, None]], -1)
        r = self.head(z).squeeze(-1)
        return r, h, m


class TargetView:
    """The data object with firm_y replaced (training targets only; everything else is forwarded)."""

    def __init__(self, data, firm_y):
        self._data, self.firm_y = data, firm_y

    def __getattr__(self, name):
        return getattr(self._data, name)


_RANK_TARGETS = {}


def gauss_rank_targets(data, clock="cc"):
    """Per day, over the day's universe: Gaussian rank of the next-day return (average ranks for ties).
    clock='oc': of the next open -> next close return instead (realised at the same close as the cc label)."""
    key = (id(data), clock)
    if key not in _RANK_TARGETS:
        from scipy.special import ndtri
        from scipy.stats import rankdata
        base = data.firm_y
        if clock in ("oc", "co"):
            feats = list(data.features)
            chg, gap = data.stock[:, :, feats.index("Change")], data.stock[:, :, feats.index("Gap")]
            alt = np.full(data.firm_y.shape, np.nan)
            with np.errstate(all="ignore"):
                alt[:-1] = (1 + chg[1:]) / (1 + gap[1:]) - 1 if clock == "oc" else gap[1:]
            base = np.where(np.isfinite(data.firm_y), alt, np.nan)
        G = np.full(data.firm_y.shape, np.nan, np.float32)
        for d, ids in enumerate(data.members):
            y = base[d, ids]
            ok = np.isfinite(y)
            if ok.sum() > 1:
                G[d, ids[ok]] = ndtri((rankdata(y[ok]) - 0.5) / ok.sum())
        _RANK_TARGETS[key] = G
    return _RANK_TARGETS[key]


# ------------------------------------------------------------------ relation-module candidates (p0, r1)
def directed_knn(data, change, day, ids, k=KNN):
    """Each firm's k most correlated firms over the trailing 60 days up to `day` (pairwise-complete moments,
    at least 40 common valid days; same estimator as the rev2 graph cache but NOT symmetrised).
    Returns (n, k) neighbour positions and an (n, k) mask of admissible neighbours."""
    days = np.arange(day - CORR_WINDOW + 1, day + 1)
    x_raw = change[days[:, None], ids].T
    valid = data.valid[days[:, None], ids].T.astype(bool) & np.isfinite(x_raw)
    x = np.where(valid, x_raw, 0.0).astype(np.float64)
    v = valid.astype(np.float64)
    count = v @ v.T
    safe = np.maximum(1.0, count)
    first = x @ v.T
    second = (x * x) @ v.T
    num = x @ x.T - first * first.T / safe
    var = np.maximum(0.0, second - first * first / safe)
    den = np.sqrt(var * var.T)
    ok = (count >= CORR_MIN_OBS) & (den > 1e-18)
    corr = np.full(count.shape, -np.inf)
    np.divide(num, den, out=corr, where=ok)
    np.fill_diagonal(corr, -np.inf)
    k = min(k, max(1, len(ids) - 1))
    nb = np.argpartition(-corr, k - 1, axis=1)[:, :k]
    return nb, np.isfinite(np.take_along_axis(corr, nb, 1))


def _sector_groups(data, day, ids):
    sec = data.sector.sector[day, ids] if data.sector is not None else np.full(len(ids), -1)
    cap = np.nan_to_num(data.cap[day, ids].astype(np.float64), nan=-1.0)
    for s in np.unique(sec[sec >= 0]):
        mem = np.flatnonzero(sec == s)
        yield mem, mem[np.argsort(-cap[mem], kind="stable")[:SECTOR_LEADERS]]


def _centred_rank(x):
    from scipy.stats import rankdata
    out = np.zeros(len(x), np.float32)
    ok = np.isfinite(x)
    if ok.sum() > 1:
        out[ok] = (rankdata(x[ok]) - 0.5) / ok.sum() - 0.5
    return out


_PEER = {}


def peer_features(data):
    """(days, codes, 9) P0 inputs, as of the close of each day: mean of {today's return, foreign net buying,
    individual net buying} over {sector leaders (top-10 cap, self excluded), sector (self excluded), correlation
    neighbours (directed top-10)}, each turned into a daily cross-sectional rank in [-0.5, 0.5]; missing = 0."""
    key = id(data)
    if key in _PEER:
        return _PEER[key]
    names = list(data.features)
    vals = [data.stock[:, :, names.index(f)].astype(np.float64) for f in PEER_FIELDS]
    change = vals[0]
    out = np.zeros((*data.cap.shape, 3 * len(PEER_FIELDS)), np.float32)
    for day in range(CORR_WINDOW - 1, len(data.members)):
        ids = data.members[day]
        n = len(ids)
        if n < 20:
            continue
        today = [v[day, ids] for v in vals]
        lead = np.full((n, len(vals)), np.nan)
        sect = np.full((n, len(vals)), np.nan)
        for mem, lead_ids in _sector_groups(data, day, ids):
            if len(mem) < 3:
                continue
            for f, x in enumerate(today):
                xm, xl = x[mem], x[lead_ids]
                fin = np.isfinite(xm)
                with np.errstate(all="ignore"):
                    sect[mem, f] = np.where(fin.sum() - fin > 0,
                                            (np.nansum(xm) - np.where(fin, xm, 0)) / (fin.sum() - fin), np.nan)
                    own = np.isin(mem, lead_ids) & fin
                    cnt = np.isfinite(xl).sum() - own
                    lead[mem, f] = np.where(cnt > 0, (np.nansum(xl) - np.where(own, xm, 0)) / cnt, np.nan)
        nb, ok = directed_knn(data, change, day, ids)
        corr = np.full((n, len(vals)), np.nan)
        for f, x in enumerate(today):
            xn = np.where(ok, x[nb], np.nan)
            cnt = np.isfinite(xn).sum(1)
            corr[:, f] = np.where(cnt > 0, np.nansum(xn, 1) / np.maximum(cnt, 1), np.nan)
        cols = [lead[:, f] for f in range(len(vals))] + [sect[:, f] for f in range(len(vals))] + \
               [corr[:, f] for f in range(len(vals))]
        out[day, ids] = np.stack([_centred_rank(c) for c in cols], 1)
    _PEER[key] = out
    return out


_SPILL = {}


class SpilloverEdges:
    """R1 edges per day (positions within the day's universe), cached: 'ind' leader -> member (self excluded) plus
    self loops; 'corr' neighbour -> firm for each firm's own directed top-10 plus self loops."""
    kind = "r1: sector leader->member + directed correlation kNN, typed"

    def __init__(self, data):
        self.data = data
        self.change = data.stock[:, :, list(data.features).index("Change")].astype(np.float64)
        self.cache = _SPILL.setdefault(id(data), {})

    def __call__(self, day):
        if day in self.cache:
            return self.cache[day]
        ids = self.data.members[day]
        n = len(ids)
        loop = np.arange(n)
        src, dst = [loop], [loop]
        for mem, lead_ids in _sector_groups(self.data, day, ids):
            a, b = np.repeat(lead_ids, len(mem)), np.tile(mem, len(lead_ids))
            keep = a != b
            src.append(a[keep])
            dst.append(b[keep])
        ind = np.stack([np.concatenate(src), np.concatenate(dst)]).astype(np.int32)
        nb, ok = directed_knn(self.data, self.change, day, ids)
        rows = np.repeat(loop, nb.shape[1])
        m = ok.ravel()
        corr = np.stack([np.concatenate([loop, nb.ravel()[m]]), np.concatenate([loop, rows[m]])]).astype(np.int32)
        self.cache[day] = {"ind": ind, "corr": corr}
        return self.cache[day]


class Batches4(NeuralBatches):
    """rev2 batches + node->day index, flattened firm targets and (optional) financial sequences.
    p0: + peer inputs per node ('peer'); r1: typed edges 'edges_ind', 'edges_corr' instead of 'edges'."""

    def __init__(self, data, folded, device, graphs=None, peer=None, typed=None, clock=None, target2=None):
        super().__init__(data, folded, device, graphs)
        self.peer, self.typed, self.clock, self.target2 = peer, typed, clock, target2

    def __call__(self, days):
        graphs = self.graphs
        if self.typed is not None:
            self.graphs = None                     # the untyped union graph is not needed for r1
        try:
            b = super().__call__(days)
        finally:
            self.graphs = graphs
        lengths = torch.as_tensor(b["lengths"], device=self.device)
        b["node_day"] = torch.repeat_interleave(torch.arange(len(lengths), device=self.device), lengths)
        b["target"] = b["aux"][b["valid"]]
        b["target_ok"] = b["aux_valid"][b["valid"]]
        if getattr(self.folded, "fin", None) is not None:
            days = np.asarray(days)
            codes = np.concatenate([self.data.members[d] for d in days])
            node_days = np.repeat(days, [len(self.data.members[d]) for d in days])
            b["fin_seq"] = torch.as_tensor(FinancialSequences.gather(self.folded.fin, node_days, codes),
                                           device=self.device)
        if self.peer is not None:
            days = np.asarray(days)
            codes = np.concatenate([self.data.members[d] for d in days])
            node_days = np.repeat(days, [len(self.data.members[d]) for d in days])
            b["peer"] = torch.as_tensor(self.peer[node_days, codes], device=self.device)
        if self.typed is not None:
            offsets = np.r_[0, np.cumsum(b["lengths"])[:-1]]
            for t in SpilloverGraph.TYPES:
                e = np.concatenate([self.typed(int(d))[t].astype(np.int64) + o for d, o in zip(days, offsets)], 1)
                b[f"edges_{t}"] = torch.as_tensor(e, device=self.device)
        if self.clock is not None or self.target2 is not None:
            days = np.asarray(days)
            ids_list = [self.data.members[d] for d in days]
            if self.clock is not None:                       # daily overnight / intraday rank channels
                width = b["history"].shape[1]
                parts = []
                for d, ids in zip(days, ids_list):
                    window = np.arange(d - width + 1, d + 1)
                    x = self.clock[window][:, ids].transpose(1, 0, 2)
                    inside = self.data.universe[window[:, None], ids[None, :]].T
                    parts.append(np.where(inside[..., None], x, 0.0))
                extra = torch.as_tensor(np.concatenate(parts).astype(np.float32), device=self.device)
                b["history"] = torch.cat([b["history"], extra], -1)
            if self.target2 is not None:                     # auxiliary (overnight) target
                codes = np.concatenate(ids_list)
                node_days = np.repeat(days, [len(i) for i in ids_list])
                t2 = self.target2[node_days, codes]
                b["target2_ok"] = torch.as_tensor(np.isfinite(t2), device=self.device)
                b["target2"] = torch.as_tensor(np.nan_to_num(t2).astype(np.float32), device=self.device)
        return b


_OCRET = {}


def oc_return_targets(data):
    """Next open -> next close return in % for day d (realised at the close of d+1, like the cc label)."""
    key = id(data)
    if key not in _OCRET:
        feats = list(data.features)
        chg, gap = data.stock[:, :, feats.index("Change")], data.stock[:, :, feats.index("Gap")]
        oc = np.full(data.firm_y.shape, np.nan, np.float32)
        with np.errstate(all="ignore"):
            oc[:-1] = 100 * ((1 + chg[1:]) / (1 + gap[1:]) - 1)
        oc[~np.isfinite(data.firm_y)] = np.nan
        _OCRET[key] = oc
    return _OCRET[key]


_CLOCKD = {}


def clock_daily(data):
    """(days, codes, 2): each day's overnight log return (open / previous close) and intraday log return
    (close / open), as daily cross-sectional ranks in [-0.5, 0.5]; missing = 0."""
    key = id(data)
    if key not in _CLOCKD:
        feats = list(data.features)
        chg = data.stock[:, :, feats.index("Change")].astype(np.float64)
        gap = data.stock[:, :, feats.index("Gap")].astype(np.float64)
        ok = np.isfinite(chg) & np.isfinite(gap) & (chg > -1) & (gap > -1)
        with np.errstate(all="ignore"):
            on = np.where(ok, np.log1p(gap), np.nan)
            intra = np.where(ok, np.log1p(chg) - np.log1p(gap), np.nan)
        out = np.zeros((*data.cap.shape, 2), np.float32)
        for d, ids in enumerate(data.members):
            if len(ids) > 1:
                out[d, ids, 0] = _centred_rank(on[d, ids])
                out[d, ids, 1] = _centred_rank(intra[d, ids])
        _CLOCKD[key] = out
    return _CLOCKD[key]


def firm_loss(r, b, lo, hi):
    y = b["target"].clamp(lo, hi)
    ok = b["target_ok"].float()
    err = (r - y).square() * ok
    n_days = len(b["lengths"])
    s = err.new_zeros(n_days).index_add_(0, b["node_day"], err)
    n = err.new_zeros(n_days).index_add_(0, b["node_day"], ok)
    present = n > 0
    return (s[present] / n[present]).mean()


def batch_loss(model, b, lo, hi):
    """Main loss; two-clock models add AUX_WEIGHT x the overnight-head loss (same daily averaging)."""
    loss = firm_loss(model(b)[0], b, lo, hi)
    if getattr(model, "arch", None) in TWO_CLOCK and "target2" in b:
        aux = {"target": b["target2"], "target_ok": b["target2_ok"], "lengths": b["lengths"], "node_day": b["node_day"]}
        loss = loss + AUX_WEIGHT * firm_loss(model.last_co, aux, lo, hi)
    return loss


def accumulate(model, batches, chunk, lo, hi, opt, sub_days):
    """Gradient of the 16-day batch loss built from sub-batches. The loss is a mean over days and days do not interact
    (graph edges and the market GRU are per day), so weighting each sub-batch mean by its share of days gives exactly
    the full-batch gradient; only the memory peak changes (the 16-day backward needed 1.93 GB on 2026 days)."""
    opt.zero_grad(set_to_none=True)
    for j in range(0, len(chunk), sub_days):
        part = chunk[j:j + sub_days]
        b = batches(part)
        loss = batch_loss(model, b, lo, hi) * (len(part) / len(chunk))
        loss.backward()
        del b, loss


def es_loss(model, batches, es_days, lo, hi):
    """Early-stopping loss: mean over 16-day batches of the batch's daily-mean loss (unchanged definition).
    Memory only (2026-11-24, two-clock model hit CUDA OOM here): if a 16-day batch does not fit, it is evaluated in
    SUB_DAYS-day parts weighted by their number of days, which gives the same batch value."""
    vals = []
    for i in range(0, len(es_days), BATCH_DAYS):
        chunk = es_days[i:i + BATCH_DAYS]
        try:
            b = batches(chunk)
            vals.append(firm_loss(model(b)[0], b, lo, hi).item())
            del b
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            parts = []
            for j in range(0, len(chunk), SUB_DAYS):
                part = chunk[j:j + SUB_DAYS]
                b = batches(part)
                parts.append(firm_loss(model(b)[0], b, lo, hi).item() * len(part))
                del b
            vals.append(sum(parts) / len(chunk))
    return float(np.mean(vals))


def target_bounds(data, days):
    y = data.firm_y[days][data.universe[days]]
    return [float(v) for v in np.nanquantile(y[np.isfinite(y)], [0.01, 0.99])]


def train_nn(data, fold, train_days, seed, device, epochs, log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    order = np.sort(train_days)
    n_es = max(1, int(round(len(order) * ES_FRACTION)))
    fit_days, es_days = order[:-n_es], order[-n_es:]
    two = ARCH in TWO_CLOCK
    if two and LOSS_MODE != "ocrank":
        raise ValueError("two-clock models are trained with --loss ocrank (MODEL_SEARCH_PROTOCOL_KO.md 4-1)")
    if ARCH == "tcc":
        from bench_stage1 import clock_features          # the same CLOCK block as the LightGBM baseline
        peer = clock_features(data)
    else:
        peer = peer_features(data) if ARCH == "p0" else None
    typed = SpilloverEdges(data) if ARCH in ("r1", "tcr1") else None
    today_idx = [list(data.features).index(f) for f in SPILL_TODAY] if ARCH in ("r1", "tcr1") else None
    clock = clock_daily(data) if two else None
    target2 = gauss_rank_targets(data, "co") if two else None
    if LOSS_MODE in ("rank", "ocrank"):
        lo, hi = -10.0, 10.0                                   # Gaussian ranks are bounded; no clipping
        G = gauss_rank_targets(data, "oc" if LOSS_MODE == "ocrank" else "cc")
        batches = Batches4(TargetView(data, G), fold, device, GraphProvider(data), peer, typed, clock, target2)
    elif LOSS_MODE == "oc":
        view = TargetView(data, oc_return_targets(data))
        lo, hi = target_bounds(view, fit_days)
        batches = Batches4(view, fold, device, GraphProvider(data), peer, typed, clock, target2)
    else:
        lo, hi = target_bounds(data, fit_days)
        batches = Batches4(data, fold, device, GraphProvider(data), peer, typed, clock, target2)
    q = fold.fin["z"].shape[1] if fold.fin is not None else None
    model = FirmForecaster(fold.stock.shape[-1], fold.market.shape[-1], q, arch=ARCH, today_idx=today_idx,
                           n_peer=peer.shape[-1] if peer is not None else 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(seed)
    best, state, bad, history = np.inf, None, 0, []
    sub_days = SUB_DAYS
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(fit_days)
        for i in range(0, len(perm), BATCH_DAYS):
            chunk = perm[i:i + BATCH_DAYS]
            while True:
                try:
                    accumulate(model, batches, chunk, lo, hi, opt, sub_days)
                    break
                except torch.OutOfMemoryError:
                    if sub_days == 1:
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    sub_days //= 2
                    log(f"  CUDA memory: gradient accumulation over {sub_days}-day sub-batches from now on")
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            es = es_loss(model, batches, es_days, lo, hi)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if str(device).startswith("cuda") else 0.0
        history.append({"epoch": epoch, "es_loss": es, "seconds": round(time.time() - t0, 1), "peak_gb": round(peak, 2)})
        log(f"  seed {seed} epoch {epoch}: early-stop loss {es:.5f} ({history[-1]['seconds']} s, peak {peak:.2f} GB)")
        if es < best - 1e-7:
            best, state, bad = es, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    model.eval()
    return model, batches, {"best_es_loss": best, "history": history, "target_bounds": [lo, hi],
                            "fit_days": int(len(fit_days)), "es_days": int(len(es_days)),
                            "graph": typed.kind if typed is not None else batches.graphs.kind}


@torch.no_grad()
def predict_nn(model, batches, days):
    r_all, h_all, m_all, lengths = [], [], [], []

    def run(group):
        b = batches(group)
        r, h, m = model(b)
        out = (r.float().cpu().numpy(), h.half().cpu().numpy(), m.half().cpu().numpy(), list(b["lengths"]))
        del b, r, h, m
        return out

    for i in range(0, len(days), BATCH_DAYS):
        chunk = days[i:i + BATCH_DAYS]
        try:
            outs = [run(chunk)]
        except torch.OutOfMemoryError:                 # memory only: same forecasts from smaller day groups
            torch.cuda.empty_cache()
            outs = [run(chunk[j:j + SUB_DAYS]) for j in range(0, len(chunk), SUB_DAYS)]
        for r, h, m, lens in outs:
            r_all.append(r)
            h_all.append(h)
            m_all.append(m)
            lengths += lens
    return {"r": np.concatenate(r_all), "h": np.concatenate(h_all), "m": np.concatenate(m_all),
            "lengths": np.asarray(lengths)}


# ------------------------------------------------------------------ linear forecaster
def lin_rows(data, fold, day):
    ids = data.members[day]
    return ids, np.concatenate([np.ones((len(ids), 1)), fold.stock[day, ids], fold.cap_pct[day, ids, None]], axis=1)


def train_lin(data, fold, train_days):
    lo, hi = target_bounds(data, train_days)
    k = fold.stock.shape[-1] + 2
    a, c = np.zeros((k, k)), np.zeros(k)
    for day in train_days:
        ids, z = lin_rows(data, fold, day)
        y = data.firm_y[day, ids]
        ok = np.isfinite(y)
        a += z[ok].T @ z[ok]
        c += z[ok].T @ np.clip(y[ok], lo, hi)
    penalty = np.r_[0.0, np.full(k - 1, RIDGE_LAMBDA)]
    return np.linalg.solve(a + np.diag(penalty), c), {"target_bounds": [lo, hi]}


def predict_lin(data, fold, beta, days):
    r, x, lengths = [], [], []
    for day in days:
        ids, z = lin_rows(data, fold, day)
        r.append((z @ beta).astype(np.float32))
        x.append(fold.stock[day, ids].astype(np.float16))
        lengths.append(len(ids))
    return {"r": np.concatenate(r), "x": np.concatenate(x), "lengths": np.asarray(lengths)}


# ------------------------------------------------------------------ driver
def parse_years(text):
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(v) for v in text.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("nn", "lin"), required=True)
    ap.add_argument("--years", default="2016-2021")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-test-years", action="store_true",
                    help="needed for k >= 2022; run only after results/plan_locked.json exists")
    ap.add_argument("--precompute-test", action="store_true",
                    help="train test-year forecasters before the lock with the frozen stage-1 setting; only the "
                         "forecasts are stored, no test performance is computed (stage 2 --phase test still needs the lock)")
    ap.add_argument("--max-train-days", type=int, default=0, help="smoke test only: keep the latest N training days")
    ap.add_argument("--out", default=str(OOF))
    ap.add_argument("--arch", choices=ARCHES, default="full", help="architecture decision study only")
    ap.add_argument("--loss", choices=LOSSES, default="mse", help="architecture decision study only")
    ap.add_argument("--patience", type=int, default=2, help="model search round D only (default = PATIENCE)")
    ap.add_argument("--tag", default="", help="model search: suffix of the output folder")
    args = ap.parse_args()
    global ARCH, LOSS_MODE, PATIENCE
    ARCH, LOSS_MODE, PATIENCE = args.arch, args.loss, args.patience
    variant = (ARCH, LOSS_MODE) != ("full", "mse") or bool(args.tag) or args.epochs != 10 or args.patience != 2
    years, seeds = parse_years(args.years), [int(s) for s in args.seeds.split(",")]
    if variant and (args.model != "nn" or any(y >= 2022 for y in years)):
        raise SystemExit("Architecture/loss variants are for the development years 2016-2021 and --model nn only "
                         "(ARCH_DECISION_PROTOCOL_KO.md).")
    if any(y in TEST_YEARS for y in years) and not args.precompute_test:
        if not args.allow_test_years or not (RESULTS / "plan_locked.json").exists():
            raise SystemExit("Test-year forecasters need --allow-test-years and a locked plan (or --precompute-test).")
    from pathlib import Path
    out = Path(args.out) / ((f"nn_{ARCH}_{LOSS_MODE}" + (f"_{args.tag}" if args.tag else "")) if variant else args.model)
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "stage1.log")
    data, gate = load_data4()
    log(f"inputs: {json.dumps(gate['inputs'])}")
    torch.set_num_threads(4)
    if args.device.startswith("cuda"):
        # Windows driver 545 falls back to system RAM when the 4 GB card is full instead of failing, so the caching
        # allocator never frees its cache: the 2026-11-20 run reached 13.6 GB committed RAM, swapped, and slowed per
        # day (0.032 -> 0.043 s and rising). A cap makes PyTorch free cached blocks and retry inside VRAM.
        torch.cuda.set_per_process_memory_fraction(0.85)
    for seed in (seeds if args.model == "nn" else [0]):     # seed-major: a finished seed covers every year
        for k in years:
            path = out / f"k{k}_s{seed}.npz"
            if path.exists():
                continue
            train_days = data.expanding(k)[0]
            if args.max_train_days:
                train_days = np.sort(train_days)[-args.max_train_days:]
            days = year_days(data, k)
            t0 = time.time()
            fold = data.scale(train_days)
            log(f"{args.model} k={k} seed={seed}: {len(train_days)} training days, {len(days)} forecast days")
            if args.model == "nn":
                model, batches, info = train_nn(data, fold, train_days, seed, args.device, args.epochs, log)
                pred = predict_nn(model, batches, days)
                del model, batches
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
            else:
                beta, info = train_lin(data, fold, train_days)
                pred = predict_lin(data, fold, beta, days)
            info.update({"arch": ARCH, "loss": LOSS_MODE, "max_epochs": args.epochs, "patience": PATIENCE,
                         "k": k, "seed": seed, "train_days": int(len(train_days)), "seconds": round(time.time() - t0, 1),
                         "smoke_max_train_days": args.max_train_days, "inputs": gate["inputs"]})
            np.savez_compressed(path, days=days, info=json.dumps(info), **pred)
            log(f"saved {path.name} in {info['seconds']} s")
            del fold


if __name__ == "__main__":
    main()
