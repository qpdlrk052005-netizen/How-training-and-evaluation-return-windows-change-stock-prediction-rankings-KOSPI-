"""Competing firm forecasters for the firm-level superiority evaluation (2026-11-21, after the lock; exploratory).

Pre-test years only: forecasters F^(k), k = 2016..2021, trained on labels before 1 Jan k (same cross-fitting as
r4_stage1). Test years (2022+) are refused. Output: <out>/<model>/k{year}_s{seed}.npz (days, r, lengths), the same
node order as rev4/results/oof (data.members[day]).

Shared protocol (identical to our NN unless stated):
  information  daily firm features (41) + CapPct + universe indicator + latest quarterly ratios (15) + present flag
               at every step of the look-back window; market features (60) where the model has a market input
  target       next-day firm return (%), clipped at the training 1%/99% quantiles; loss = mean over days of the
               day's mean squared error (master_csz: MASTER's own label, daily z-score after dropping 2.5% each tail)
  optimiser    AdamW, weight decay 1e-4, 16-day batches, gradient clip 1.0, early stopping on the last 20% of the
               training days, patience 2, at most 20 epochs (ours: 10)
  learning rate  searched per fold over (1e-3, 3e-4, 1e-4) with seed 0 by the early-stopping loss (ours: fixed 1e-3,
               never tuned) -> the comparison favours the competitors
Models
  mlp     current-day features -> 64 -> 32 -> 1 (no history, no market)
  gru     GRU(32) over the 60-day window -> head (our trading branch alone: no graph, no financial GRU, no market)
  dtml    Yoo et al. (KDD 2021), re-implemented from the paper (no official code): attention LSTM per stock and for
          the market, multi-level context c_u + beta*c_mkt (beta 0.1), data-axis transformer across the day's stocks
          (4 heads), tanh(h + MLP(h)) -> linear; window 10, hidden 64
  master  Li et al. (AAAI 2024), official architecture (github SJTU-DMTai/MASTER): market-guided feature gate
          (softmax temperature beta 2, the CSI800 value), linear embedding + sinusoidal PE, intra-stock attention
          (4 heads, unscaled as in the code), inter-stock attention per step (2 heads), temporal attention, linear
          decoder; d_model 256, dropout 0.5, look-back 8; bf16 autocast (speed only)
  master_csz  MASTER with its own label normalisation (cross-sectional z-score, 2.5% tails dropped)
  lgb     LightGBM on the current-day features (pooled), early stopping on the same last-20% days
CS baseline set (PAPER_EXPERIMENTS_KO.md 7-1, fixed 2026-11-24 21:40 before training; cells <m> and <m>__ocrank)
  ridge   linear, the LightGBM inputs (missing -> 0), intercept, alpha from (1e0..1e5) by the early-stop MSE;
          deterministic, so the three seed files are identical
  lstm, alstm, tcn, transformer, gats, hist   Qlib Alpha360 benchmark architectures (microsoft/qlib main,
          qlib/contrib/model/pytorch_*.py), window 60; GATs and HIST without the pretrained-LSTM initialisation; HIST's
          predefined concepts = the industry classification (one-hot)
  stockmixer  Fan & Shen (AAAI 2024), official code (SJTU-DMTai/StockMixer src/model.py): window 16, market 20,
          stock mixing over fixed slots of all codes (absent firms = 0, as in the official zero-filled data), returns
          predicted directly, loss MSE + 0.1 * official pairwise ranking loss
  factorvae   Duan et al. (AAAI 2022); no official code, structure of the most-used port (x7jeon8gi/FactorVAE
          module.py): GRU(64) extractor, 128 portfolios, 96 factors, loss reconstruction MSE + KL (weight 1);
          forecast = decoder mean under the prior factors; window 20

  python -u -X utf8 rev4/code/bench_stage1.py --models mlp,gru,dtml,master,master_csz,lgb --years 2016-2021 --seeds 0,1,2
"""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from r4_common import RESULTS, TEST_YEARS, load_data4, log_to, year_days
from r4_stage1 import TargetView, gauss_rank_targets, parse_years, target_bounds

OUT = RESULTS / "bench" / "oof"
ES_FRACTION, PATIENCE, BATCH_DAYS, WD, MAX_EPOCHS = 0.2, 2, 16, 1e-4, 20
# Earliest epoch whose weights may be kept (patience is counted from it). 1 = rule of the first v2 dev run.
# 2 = epoch-1 weights are never kept (decided 2026-11-27 on dev evidence, before the B freeze: in the 2016 fold the
# cc-trained LSTM/GRU stopped after epoch 1 at lr 1e-4 and stayed untrained). Set with --min-best-epoch.
MIN_BEST_EPOCH = 1
LR_GRID = (1e-3, 3e-4, 1e-4)
LOOKBACK = {"mlp": 1, "gru": 60, "dtml": 10, "master": 8, "master_csz": 8,
            "lstm": 60, "alstm": 60, "tcn": 60, "transformer": 60, "gats": 60, "hist": 60, "stockmixer": 16,
            "factorvae": 20, "mamba": 60}
SUB_DAYS = {"mlp": 16, "gru": 8, "dtml": 8, "master": 8, "master_csz": 8,
            "lstm": 8, "alstm": 8, "tcn": 4, "transformer": 2, "gats": 8, "hist": 8, "stockmixer": 8, "factorvae": 8,
            "mamba": 2}


# ------------------------------------------------------------------ batches built on the GPU
class GPUBatcher:
    """Same content as rev2 NeuralBatches (scaled firm features zeroed outside the universe, CapPct, indicator) plus the
    latest quarterly ratios at every step; built by indexing tensors kept on the device."""

    def __init__(self, data, fold, device, T):
        self.T, self.dev = T, device
        self.stock = torch.as_tensor(fold.stock, device=device)
        self.univ = torch.as_tensor(data.universe, device=device)
        self.cap = torch.as_tensor(fold.cap_pct, device=device)
        self.market = torch.as_tensor(fold.market, device=device)
        self.y = torch.as_tensor(data.firm_y, device=device)
        width = max(len(m) for m in data.members)
        M = np.full((len(data.members), width), -1, np.int64)
        for d, m in enumerate(data.members):
            M[d, :len(m)] = m
        self.M = torch.as_tensor(M, device=device)
        self.fz = self.fl = None
        if fold.fin is not None:
            self.fz = torch.as_tensor(fold.fin["z"], device=device)
            self.fl = torch.as_tensor(fold.fin["latest"].astype(np.int64), device=device)
        self.n_features = fold.stock.shape[-1] + 2 + (self.fz.shape[1] + 1 if self.fz is not None else 0)
        self.n_market = fold.market.shape[-1]
        self.n_codes = self.stock.shape[1]
        sec = getattr(data, "sector", None)                      # HIST predefined concepts (industry, as of the day)
        self.sec = torch.as_tensor(sec.sector.astype(np.int64), device=device) if sec is not None else None
        self.n_sectors = len(sec.names) if sec is not None else 0

    def __call__(self, days):
        days = torch.as_tensor(np.asarray(days, np.int64), device=self.dev)
        M = self.M[days]
        valid = M >= 0
        width = int(valid.sum(1).max())
        M, valid = M[:, :width], valid[:, :width]
        node_day = torch.nonzero(valid)[:, 0]
        code = M[valid]
        steps = torch.arange(-self.T + 1, 1, device=self.dev)
        win = days[node_day, None] + steps
        c = code[:, None].expand(-1, self.T)
        inu = self.univ[win, c]
        parts = [self.stock[win, c], (self.cap[win, c] * inu)[..., None], inu[..., None].float()]
        if self.fz is not None:
            li = self.fl[win, c]
            ok = li >= 0
            parts += [self.fz[li.clamp(min=0)] * ok[..., None], ok[..., None].float()]
        y = self.y[days[node_day], code]
        ok = torch.isfinite(y)
        mwin = days[:, None] + steps
        out = {"hist": torch.cat(parts, -1), "node_day": node_day, "valid": valid, "n_days": len(days),
               "mhist": self.market[mwin], "mlast": self.market[days], "target": torch.nan_to_num(y),
               "target_ok": ok, "code": code}
        if self.sec is not None:
            out["sector"] = self.sec[days[node_day], code]
        return out


def pad(flat, valid):
    out = flat.new_zeros((*valid.shape, *flat.shape[1:]))
    out[valid] = flat
    return out


# ------------------------------------------------------------------ models
class MLP(nn.Module):
    def __init__(self, f, m, dropout=0.1, h1=64, h2=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, h1), nn.GELU(), nn.Dropout(dropout), nn.Linear(h1, h2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(h2, 1))

    def forward(self, b):
        return self.net(b["hist"][:, -1]).squeeze(-1)


class GRUOnly(nn.Module):
    def __init__(self, f, m, hidden=32, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(f, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, b):
        return self.head(self.gru(b["hist"])[1][-1]).squeeze(-1)


class AttnLSTM(nn.Module):
    """DTML attentive context: tanh feature transform -> LSTM -> attention with the last hidden state as query ->
    context normalisation (layer norm)."""

    def __init__(self, f, h):
        super().__init__()
        self.inp = nn.Linear(f, h)
        self.lstm = nn.LSTM(h, h, batch_first=True)
        self.norm = nn.LayerNorm(h)

    def forward(self, x):
        hs = self.lstm(torch.tanh(self.inp(x)))[0]
        a = torch.softmax((hs * hs[:, -1:]).sum(-1), dim=1)
        return self.norm((a[..., None] * hs).sum(1))


class DTML(nn.Module):
    def __init__(self, f, m, h=64, heads=4, beta=0.1, dropout=0.1):
        super().__init__()
        self.stock, self.mkt, self.beta = AttnLSTM(f, h), AttnLSTM(m, h), beta
        self.att = nn.MultiheadAttention(h, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(h)
        self.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * h, h))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(h, 1)

    def forward(self, b):
        ctx = self.stock(b["hist"]) + self.beta * self.mkt(b["mhist"])[b["node_day"]]
        P, valid = pad(ctx, b["valid"]), b["valid"]
        a = self.att(P, P, P, key_padding_mask=~valid, need_weights=False)[0]
        h = self.norm(P + self.drop(a))
        h = torch.tanh(h + self.mlp(h))
        return self.out(self.drop(h))[valid].squeeze(-1)


class MasterBlock(nn.Module):
    """TAttention / SAttention of the official MASTER code: norm1 -> per-head attention (Q, K, V without bias, no output
    projection, dropout on the attention matrix) -> residual on the normalised input -> norm2 -> + FFN."""

    def __init__(self, d, nhead, dropout, scaled):
        super().__init__()
        self.nhead, self.scaled = nhead, scaled
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att_drop = nn.ModuleList(nn.Dropout(dropout) for _ in range(nhead))
        self.ffn = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d), nn.Dropout(dropout))

    def forward(self, x, key_mask=None):          # x (B, L, d); key_mask (B, L) True = valid key
        x = self.norm1(x)
        B, L, d = x.shape
        dim = d // self.nhead                     # d_model 256 splits evenly, so contiguous slices = standard heads
        q, k, v = (t.reshape(B, L, self.nhead, dim).transpose(1, 2) for t in (self.q(x), self.k(x), self.v(x)))
        mask = key_mask[:, None, None, :] if key_mask is not None else None
        p = self.att_drop[0].p if self.training else 0.0
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p,
                                             scale=1 / math.sqrt(dim) if self.scaled else 1.0)
        xt = self.norm2(x + att.transpose(1, 2).reshape(B, L, d))
        return xt + self.ffn(xt)


class Master(nn.Module):
    def __init__(self, f, m, d=256, t_nhead=4, s_nhead=2, dropout=0.5, beta=2.0, max_len=100):
        super().__init__()
        self.gate, self.beta, self.f = nn.Linear(m, f), beta, f
        self.embed = nn.Linear(f, d)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.intra = MasterBlock(d, t_nhead, dropout, scaled=False)
        self.inter = MasterBlock(d, s_nhead, dropout, scaled=True)
        self.temporal = nn.Linear(d, d, bias=False)
        self.decoder = nn.Linear(d, 1)

    def forward(self, b):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b["hist"].is_cuda):   # speed only (1.6x)
            return self._forward(b).float()

    def _forward(self, b):
        x = b["hist"]
        g = self.f * torch.softmax(self.gate(b["mlast"]) / self.beta, -1)
        x = x * g[b["node_day"]][:, None, :]
        z = self.embed(x) + self.pe[:x.shape[1]]
        z = self.intra(z)                                         # (n, T, d)
        valid = b["valid"]
        P = pad(z, valid)                                         # (D, W, T, d)
        D, W, T, d = P.shape
        S = P.permute(0, 2, 1, 3).reshape(D * T, W, d)
        mask = valid[:, None, :].expand(D, T, W).reshape(D * T, W)
        S = self.inter(S, mask).reshape(D, T, W, d).permute(0, 2, 1, 3)
        z = S[valid]                                              # (n, T, d)
        h = self.temporal(z)
        lam = torch.softmax((h * h[:, -1:]).sum(-1), dim=1)
        return self.decoder((lam[..., None] * z).sum(1)).squeeze(-1)


# ------------------------------------------------------------------ CS baseline set (PAPER_EXPERIMENTS_KO.md 7-1)
# Qlib benchmark architectures (MIT, Microsoft): forward passes follow qlib/contrib/model/pytorch_*.py; the Qlib input
# reshape [N, F*T] -> [N, T, F] is not needed because the batch already holds (nodes, T, F).
class QlibLSTM(nn.Module):
    def __init__(self, f, m, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        self.rnn = nn.LSTM(f, hidden, layers, batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden, 1)

    def forward(self, b):
        return self.fc_out(self.rnn(b["hist"])[0][:, -1]).squeeze(-1)


class QlibALSTM(nn.Module):
    """Qlib ALSTM, Alpha360 config (rnn_type GRU): fc_in + tanh -> GRU -> attention over time -> [last, attended]."""

    def __init__(self, f, m, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, hidden), nn.Tanh())
        self.rnn = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.att_net = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Dropout(dropout), nn.Tanh(),
                                     nn.Linear(hidden // 2, 1, bias=False), nn.Softmax(dim=1))
        self.fc_out = nn.Linear(2 * hidden, 1)

    def forward(self, b):
        o = self.rnn(self.net(b["hist"]))[0]
        att = (o * self.att_net(o)).sum(1)
        return self.fc_out(torch.cat((o[:, -1], att), 1))[..., 0]


class _Chomp1d(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[:, :, :-self.n].contiguous()


class _TemporalBlock(nn.Module):
    """qlib/contrib/model/tcn.py (MIT, CMU Locus Lab 2018), including its weight initialisation."""

    def __init__(self, n_in, n_out, k, dilation, dropout):
        super().__init__()
        from torch.nn.utils import weight_norm
        pad = (k - 1) * dilation
        self.conv1 = weight_norm(nn.Conv1d(n_in, n_out, k, stride=1, padding=pad, dilation=dilation))
        self.conv2 = weight_norm(nn.Conv1d(n_out, n_out, k, stride=1, padding=pad, dilation=dilation))
        self.net = nn.Sequential(self.conv1, _Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout),
                                 self.conv2, _Chomp1d(pad), nn.ReLU(), nn.Dropout(dropout))
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu = nn.ReLU()
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(self.net(x) + res)


class QlibTCN(nn.Module):
    """Qlib TCN, Alpha360 config: 5 levels x 128 channels, kernel 3, dropout 0.5, dilations 1..16; last step -> linear."""

    def __init__(self, f, m, n_chans=128, layers=5, k=3, dropout=0.5):
        super().__init__()
        self.tcn = nn.Sequential(*[_TemporalBlock(f if i == 0 else n_chans, n_chans, k, 2 ** i, dropout)
                                   for i in range(layers)])
        self.linear = nn.Linear(n_chans, 1)

    def forward(self, b):
        return self.linear(self.tcn(b["hist"].transpose(1, 2))[:, :, -1]).squeeze(-1)


class QlibTransformer(nn.Module):
    """Qlib Transformer (class defaults used by the Alpha360 config): linear -> sinusoidal PE -> 2 encoder layers
    (d_model 64, 2 heads, PyTorch default feed-forward 2048, ReLU, post-norm, dropout 0) -> last step -> linear.
    bf16 autocast on the GPU (speed only, as for MASTER)."""

    def __init__(self, f, m, d=64, nhead=2, layers=2, dropout=0.0, max_len=1000, ff=2048):
        super().__init__()
        self.feature_layer = nn.Linear(f, d)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead, dim_feedforward=ff, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.decoder_layer = nn.Linear(d, 1)

    def forward(self, b):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b["hist"].is_cuda):
            x = b["hist"]
            z = self.encoder(self.feature_layer(x) + self.pe[:x.shape[1]])
            return self.decoder_layer(z[:, -1]).squeeze(-1).float()


class QlibGATs(nn.Module):
    """Qlib GATs, Alpha360 config (base LSTM, dropout 0.7 between LSTM layers): last hidden h; attention over all
    stocks of the day, e_ij = LeakyReLU(a^T [W h_j || W h_i]) (= a1.Wh_j + a2.Wh_i, computed without the N x N x 2h
    expansion), softmax over j; h' = att h + h -> fc -> LeakyReLU -> fc_out."""

    def __init__(self, f, m, hidden=64, layers=2, dropout=0.7):
        super().__init__()
        self.rnn = nn.LSTM(f, hidden, layers, batch_first=True, dropout=dropout)
        self.transformation = nn.Linear(hidden, hidden)
        self.a = nn.Parameter(torch.randn(hidden * 2, 1))
        self.fc = nn.Linear(hidden, hidden)
        self.fc_out = nn.Linear(hidden, 1)
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, b):
        valid = b["valid"]
        H = pad(self.rnn(b["hist"])[0][:, -1], valid)              # (D, W, h)
        X = self.transformation(H)
        h = X.shape[-1]
        e = self.leaky_relu((X @ self.a[:h]).transpose(1, 2) + X @ self.a[h:])   # [d, i, j] = a1.x_j + a2.x_i
        att = torch.softmax(e.masked_fill(~valid[:, None, :], float("-inf")), dim=2)
        H = att @ H + H
        return self.fc_out(self.leaky_relu(self.fc(H)))[valid].squeeze(-1)


class QlibHIST(nn.Module):
    """Qlib HIST, Alpha360 config (base LSTM, 2 layers, hidden 64), forward verbatim per day; predefined concept
    matrix = one-hot industry of the day's stocks (stocks without an industry have an all-zero row)."""

    def __init__(self, f, m, n_concepts, hidden=64, layers=2, dropout=0.0):
        super().__init__()
        self.n_concepts = n_concepts
        self.rnn = nn.LSTM(f, hidden, layers, batch_first=True, dropout=dropout)
        names = ("fc_es", "fc_is", "fc_es_middle", "fc_is_middle", "fc_es_fore", "fc_is_fore", "fc_indi_fore",
                 "fc_es_back", "fc_is_back", "fc_indi")
        for n in names:
            lin = nn.Linear(hidden, hidden)
            nn.init.xavier_uniform_(lin.weight)
            setattr(self, n, lin)
        self.leaky_relu = nn.LeakyReLU()
        self.fc_out = nn.Linear(hidden, 1)

    @staticmethod
    def cos(x, y):
        xy = x.mm(y.t())
        xn = torch.sqrt((x * x).sum(1)).reshape(-1, 1)
        yn = torch.sqrt((y * y).sum(1)).reshape(-1, 1)
        return xy / (xn.mm(yn.t()) + 1e-6)

    def day(self, xh, sec):
        dev, n = xh.device, len(xh)
        M = torch.zeros(n, self.n_concepts, device=dev)
        ok = sec >= 0
        M[torch.nonzero(ok)[:, 0], sec[ok]] = 1.0
        s2c_sum = M.sum(0).reshape(1, -1).repeat(n, 1).mul(M) + torch.ones(n, self.n_concepts, device=dev)
        hidden = (M / s2c_sum).t().mm(xh)
        hidden = hidden[hidden.sum(1) != 0]
        c2s = torch.softmax(self.cos(xh, hidden), dim=1)
        e_shared = self.fc_es(c2s.mm(hidden))
        e_back = self.fc_es_back(e_shared)
        out_es = self.leaky_relu(self.fc_es_fore(e_shared))
        i_shared = xh - e_back
        S = self.cos(i_shared, i_shared)
        diag = S.diagonal(0)
        S = S * (torch.ones(n, n, device=dev) - torch.eye(n, device=dev))
        row = torch.arange(n, device=dev)
        col, val = S.max(1)[1], S.max(1)[0]
        S[row, col] = 10
        S[S != 10] = 0
        S[row, col] = val
        S = S + torch.diag_embed((S.sum(0) != 0).float() * diag)
        hidden = i_shared.t().mm(S).t()
        hidden = hidden[hidden.sum(1) != 0]
        ic2s = torch.softmax(self.cos(i_shared, hidden), dim=1)
        i_shared = self.fc_is(ic2s.mm(hidden))
        i_back = self.fc_is_back(i_shared)
        out_is = self.leaky_relu(self.fc_is_fore(i_shared))
        out_indi = self.leaky_relu(self.fc_indi(xh - e_back - i_back))
        return self.fc_out(out_es + out_is + out_indi).squeeze(-1)

    def forward(self, b):
        xh = self.rnn(b["hist"])[0][:, -1]
        counts = b["valid"].sum(1).tolist()
        sec = b["sector"] if "sector" in b else torch.full((len(xh),), -1, device=xh.device, dtype=torch.long)
        return torch.cat([self.day(x, s) for x, s in zip(torch.split(xh, counts), torch.split(sec, counts))])


# StockMixer (official code, SJTU-DMTai/StockMixer src/model.py); classes on the live path only
class _SMMixerBlock(nn.Module):
    def __init__(self, mlp_dim, hidden_dim):
        super().__init__()
        self.dense_1, self.dense_2, self.act = nn.Linear(mlp_dim, hidden_dim), nn.Linear(hidden_dim, mlp_dim), nn.GELU()

    def forward(self, x):                                         # official dropout is 0.0 (no dropout)
        return self.dense_2(self.act(self.dense_1(x)))


class _SMTriU(nn.Module):
    def __init__(self, time_step):
        super().__init__()
        self.time_step = time_step
        self.triU = nn.ModuleList([nn.Linear(i + 1, 1) for i in range(time_step)])

    def forward(self, inputs):
        x = self.triU[0](inputs[:, :, 0].unsqueeze(-1))
        for i in range(1, self.time_step):
            x = torch.cat([x, self.triU[i](inputs[:, :, 0:i + 1])], dim=-1)
        return x


class _SMMixer2dTriU(nn.Module):
    def __init__(self, time_steps, channels):
        super().__init__()
        self.LN_1, self.LN_2 = nn.LayerNorm([time_steps, channels]), nn.LayerNorm([time_steps, channels])
        self.timeMixer = _SMTriU(time_steps)
        self.channelMixer = _SMMixerBlock(channels, channels)

    def forward(self, inputs):
        x = self.LN_1(inputs).permute(0, 2, 1)
        x = self.timeMixer(x).permute(0, 2, 1)
        x = self.LN_2(x + inputs)
        return x + self.channelMixer(x)


class _SMMultTime2dMixer(nn.Module):
    def __init__(self, time_step, channel, scale_dim=8):
        super().__init__()
        self.mix_layer = _SMMixer2dTriU(time_step, channel)
        self.scale_mix_layer = _SMMixer2dTriU(scale_dim, channel)

    def forward(self, inputs, y):
        return torch.cat([inputs, self.mix_layer(inputs), self.scale_mix_layer(y)], dim=1)


class _SMNoGraphMixer(nn.Module):
    def __init__(self, stocks, hidden_dim=20):
        super().__init__()
        self.dense1, self.dense2 = nn.Linear(stocks, hidden_dim), nn.Linear(hidden_dim, stocks)
        self.activation = nn.Hardswish()
        self.layer_norm_stock = nn.LayerNorm(stocks)

    def forward(self, inputs):                                    # (D, stocks, L): mixing over the stock axis
        x = self.layer_norm_stock(inputs.transpose(1, 2))
        return self.dense2(self.activation(self.dense1(x))).transpose(1, 2)


class StockMixer(nn.Module):
    RANK_ALPHA = 0.1

    def __init__(self, f, m, n_codes, time_steps=16, market=20):
        super().__init__()
        scale_dim = 8
        self.mixer = _SMMultTime2dMixer(time_steps, f, scale_dim=scale_dim)
        self.channel_fc = nn.Linear(f, 1)
        self.time_fc = nn.Linear(time_steps * 2 + scale_dim, 1)
        self.conv = nn.Conv1d(in_channels=f, out_channels=f, kernel_size=2, stride=2)
        self.stock_mixer = _SMNoGraphMixer(n_codes, market)
        self.time_fc_ = nn.Linear(time_steps * 2 + scale_dim, 1)
        self.n_codes, self.clip, self.extra = n_codes, (-10.0, 10.0), None

    def forward(self, b):
        x_in = b["hist"]                                          # (n, T, C) for the day's members
        x = self.conv(x_in.permute(0, 2, 1)).permute(0, 2, 1)
        y = self.channel_fc(self.mixer(x_in, x)).squeeze(-1)      # (n, 2T + 8)
        D = b["n_days"]
        G = y.new_zeros(D, self.n_codes, y.shape[-1])             # fixed slots, absent firms = 0
        G[b["node_day"], b["code"]] = y
        z = self.stock_mixer(G)[b["node_day"], b["code"]]
        out = (self.time_fc(y) + self.time_fc_(z)).squeeze(-1)
        self.extra = None
        if self.training:                                         # official pairwise ranking loss, mean over days
            g = b["target"].clamp(*self.clip)
            ok = b["target_ok"]
            terms = []
            for d in range(D):
                idx = torch.nonzero((b["node_day"] == d) & ok)[:, 0]
                if len(idx) < 2:
                    continue
                p, t = out[idx], g[idx]
                terms.append(F.relu((p[:, None] - p[None, :]) * (t[None, :] - t[:, None])).mean())
            if terms:
                self.extra = self.RANK_ALPHA * torch.stack(terms).mean()
        return out


class FactorVAE(nn.Module):
    """Duan et al. (AAAI 2022); structure of x7jeon8gi/FactorVAE module.py, batched over the days of a batch with
    masks. Training output = reconstruction sampled under the posterior factors (the day MSE is the reconstruction
    loss) and self.extra = KL(posterior || prior) summed over factors, mean over days (weight 1). Evaluation output =
    decoder mean under the prior factors."""

    def __init__(self, f, m, hidden=64, n_portfolio=128, n_factor=96):
        super().__init__()
        self.normalize, self.lin_in, self.leaky = nn.LayerNorm(f), nn.Linear(f, f), nn.LeakyReLU()
        self.gru = nn.GRU(f, hidden, 1, batch_first=True)
        self.portfolio = nn.Linear(hidden, n_portfolio)
        self.enc_mu, self.enc_sigma = nn.Linear(n_portfolio, n_factor), nn.Linear(n_portfolio, n_factor)
        self.alpha1, self.alpha_mu, self.alpha_sigma = nn.Linear(hidden, hidden), nn.Linear(hidden, 1), nn.Linear(hidden, 1)
        self.beta = nn.Linear(hidden, n_factor)
        self.query = nn.Parameter(torch.randn(n_factor, hidden))
        self.key_layer = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(n_factor))
        self.value_layer = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(n_factor))
        self.att_drop = nn.Dropout(0.1)
        self.pred_lin, self.pred_mu, self.pred_sigma = nn.Linear(hidden, hidden), nn.Linear(hidden, 1), nn.Linear(hidden, 1)
        self.softplus = nn.Softplus()
        self.clip, self.extra = (-10.0, 10.0), None

    def _prior(self, P, valid):                                   # P (D, W, h)
        D, W, h = P.shape
        K = self.query.shape[0]
        Wk = torch.stack([l.weight for l in self.key_layer])        # (K, h, h)
        bk = torch.stack([l.bias for l in self.key_layer])
        Wv = torch.stack([l.weight for l in self.value_layer])
        bv = torch.stack([l.bias for l in self.value_layer])
        q = self.query                                            # (K, h): q_k . (W_k p + b_k)
        qk = torch.einsum("kh,khj->kj", q, Wk)                    # (K, h)
        s = (torch.einsum("dwj,kj->dkw", P, qk) + (q * bk).sum(-1)[None, :, None]) / math.sqrt(h + 1e-6)
        s = F.relu(self.att_drop(s)).masked_fill(~valid[:, None, :], float("-inf"))
        a = torch.softmax(s, dim=2)                               # over the day's stocks
        ctx = torch.einsum("dkw,dwh->dkh", a, P)                  # sum_w a (W_v p + b_v) = W_v (sum a p) + b_v
        ctx = torch.einsum("dkh,kjh->dkj", ctx, Wv) + bv[None]
        z = self.leaky(self.pred_lin(ctx))
        return self.pred_mu(z).squeeze(-1), self.softplus(self.pred_sigma(z)).squeeze(-1)   # (D, K)

    def forward(self, b):
        lat = self.gru(self.leaky(self.lin_in(self.normalize(b["hist"]))))[0][:, -1]   # (n, h)
        valid, nd = b["valid"], b["node_day"]
        P = pad(lat, valid)
        a_mu = self.alpha_mu(self.leaky(self.alpha1(lat))).squeeze(-1)
        a_sig = self.softplus(self.alpha_sigma(self.leaky(self.alpha1(lat)))).squeeze(-1)
        beta = self.beta(lat)                                     # (n, K)
        p_mu, p_sig = self._prior(P, valid)
        self.extra = None
        if not self.training:
            return a_mu + (beta * p_mu[nd]).sum(-1)
        y, ok = b["target"].clamp(*self.clip), b["target_ok"]
        okp = pad(ok, valid)
        w = self.portfolio(P).masked_fill(~okp[..., None], float("-inf"))
        w = torch.nan_to_num(torch.softmax(w, dim=1))             # over stocks (official dim 0 per day)
        port = torch.einsum("dwm,dw->dm", w, pad(y * ok, valid))
        f_mu, f_sig = self.enc_mu(port), self.softplus(self.enc_sigma(port))
        f_sig = f_sig.clamp(min=1e-6)
        mu = a_mu + (beta * f_mu[nd]).sum(-1)
        sig = torch.sqrt(a_sig ** 2 + (beta ** 2 * f_sig[nd] ** 2).sum(-1) + 1e-6)
        p_sig = p_sig.clamp(min=1e-6)
        kl = (torch.log(p_sig / f_sig) + (f_sig ** 2 + (f_mu - p_mu) ** 2) / (2 * p_sig ** 2) - 0.5).sum(-1)
        self.extra = kl.mean()
        return mu + torch.randn_like(sig) * sig


# Optional fused CUDA kernel for the Mamba scan (mamba-ssm, Linux GPUs; 2026-11-26 for the AWS share): the same
# recurrence as the pure-PyTorch scan below, out = (scan + D*u) * SiLU(z), checked against it by
# rev4/aws/check_mamba_fused.py before use. Off unless R4_MAMBA_FUSED=1.
SELECTIVE_SCAN = None
if os.environ.get("R4_MAMBA_FUSED") == "1":
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as SELECTIVE_SCAN  # noqa: E402


class _MambaLayer(nn.Module):
    """One Mamba block (Gu & Dao 2023): pre-norm -> in_proj to (u, z) -> causal depthwise conv + SiLU on u ->
    input-dependent (selective) SSM with diagonal A, step dt = softplus(dt_proj(.)), B and C from u -> + D*u ->
    gate by SiLU(z) -> out_proj, residual. Pure-PyTorch sequential scan over the 60-day window (no CUDA kernel);
    initialisation as in the reference implementation (A = 1..N, dt in [1e-3, 1e-1])."""

    def __init__(self, d, d_state=16, expand=2, d_conv=4):
        super().__init__()
        di = expand * d
        self.dt_rank, self.d_state = math.ceil(d / 16), d_state
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di, bias=False)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float().repeat(di, 1)))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d, bias=False)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):                                         # (n, T, d)
        T = x.shape[1]
        u, z = self.in_proj(self.norm(x)).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, B, C = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], -1)
        dt = F.softplus(self.dt_proj(dt))                         # (n, T, di)
        A = -torch.exp(self.A_log)                                # (di, N)
        if SELECTIVE_SCAN is not None and x.is_cuda:              # fused kernel: (n, di, T) layout
            y = SELECTIVE_SCAN(u.transpose(1, 2).contiguous(), dt.transpose(1, 2).contiguous(), A.contiguous(),
                               B.transpose(1, 2).contiguous(), C.transpose(1, 2).contiguous(), self.D.float(),
                               z.transpose(1, 2).contiguous())
            return x + self.out_proj(y.transpose(1, 2))
        dA = torch.exp(dt[..., None] * A)                         # (n, T, di, N), computed once outside the scan
        dBu = (dt * u)[..., None] * B[:, :, None, :]
        h = u.new_zeros(u.shape[0], u.shape[2], self.d_state)
        ys = []
        # step-by-step scan; unbind (not dA[:, t]) so the backward stacks the step gradients once instead of building
        # one full-size buffer per step. (A chunked log-space scan gave identical values but was slower: the GPU is
        # memory-bound here, 2026-11-26.)
        for dA_t, dBu_t, C_t in zip(dA.unbind(1), dBu.unbind(1), C.unbind(1)):
            h = dA_t * h + dBu_t
            ys.append((h * C_t[:, None, :]).sum(-1))
        y = torch.stack(ys, 1) + u * self.D
        return x + self.out_proj(y * F.silu(z))


class Mamba(nn.Module):
    """STRATA's comparison set includes Mamba; same input window as the other sequence models: linear embedding ->
    Mamba blocks -> final norm -> last step -> linear."""

    def __init__(self, f, m, d=60, layers=2, d_state=16):
        super().__init__()
        self.inp = nn.Linear(f, d)
        self.blocks = nn.ModuleList(_MambaLayer(d, d_state) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 1)

    def forward(self, b):
        x = self.inp(b["hist"])
        for blk in self.blocks:
            x = blk(x)
        return self.out(self.norm(x[:, -1])).squeeze(-1)


MODELS = {"mlp": MLP, "gru": GRUOnly, "dtml": DTML, "master": Master, "master_csz": Master,
          "lstm": QlibLSTM, "alstm": QlibALSTM, "tcn": QlibTCN, "transformer": QlibTransformer, "gats": QlibGATs,
          "hist": QlibHIST, "stockmixer": StockMixer, "factorvae": FactorVAE, "mamba": Mamba}

# LOCK_V2_KO.md 3 (parameter matching, 2026-11-26): with --match-params every deep model of the benchmark is sized to
# about 60k parameters (+-15%; anchor = Qlib LSTM default). Off by default, so earlier cells keep their sizes.
MATCH_PARAMS = False
PARAM_KW = {"mlp": {"h1": 320, "h2": 128}, "gru": {"hidden": 102}, "lstm": {"hidden": 64}, "tcn": {"n_chans": 43},
            "transformer": {"d": 48, "nhead": 2, "ff": 192}, "mamba": {"d": 64, "d_state": 4}, "master": {"d": 72},
            "master_csz": {"d": 72}}


def build_model(base, batcher):
    kw = dict(PARAM_KW.get(base, {})) if MATCH_PARAMS else {}
    if base == "hist":
        kw["n_concepts"] = max(batcher.n_sectors, 1)
    if base == "stockmixer":
        kw["n_codes"] = batcher.n_codes
    return MODELS[base](batcher.n_features, batcher.n_market, **kw)


# ------------------------------------------------------------------ training
def day_loss(r, b, lo, hi, csz=False):
    y, ok = b["target"].clamp(lo, hi), b["target_ok"]
    nd = b["node_day"]
    if csz:                                                       # MASTER label: drop 2.5% tails, daily z-score
        keep = torch.zeros_like(ok)
        yz = torch.zeros_like(y)
        for d in range(b["n_days"]):
            idx = torch.nonzero((nd == d) & ok)[:, 0]
            if len(idx) < 10:
                continue
            k = int(0.025 * len(idx))
            order = idx[torch.argsort(y[idx])]
            mid = order[k:len(order) - k] if k > 0 else order
            v = y[mid]
            yz[mid] = (v - v.mean()) / (v.std() + 1e-8)
            keep[mid] = True
        y, ok = yz, keep
    err = (r - y).square() * ok.float()
    s = err.new_zeros(b["n_days"]).index_add_(0, nd, err)
    n = err.new_zeros(b["n_days"]).index_add_(0, nd, ok.float())
    present = n > 0
    return (s[present] / n[present]).mean()


def train_one(name, batcher, fit_days, es_days, lo, hi, lr, seed, device, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    base = name.split("__")[0]                    # <model>__<target>: same model, other training target
    model = build_model(base, batcher).to(device)
    if hasattr(model, "clip"):                    # StockMixer / FactorVAE use the clipped target inside the model
        model.clip = (lo, hi)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    csz = base == "master_csz"
    sub = SUB_DAYS[base]
    best, state, bad, hist = np.inf, None, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(fit_days)
        for i in range(0, len(perm), BATCH_DAYS):
            chunk = perm[i:i + BATCH_DAYS]
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    for j in range(0, len(chunk), sub):
                        part = chunk[j:j + sub]
                        b = batcher(part)
                        loss = day_loss(model(b), b, lo, hi, csz)
                        if getattr(model, "extra", None) is not None:      # model-specific term (ranking, KL)
                            loss = loss + model.extra
                        (loss * (len(part) / len(chunk))).backward()
                        if hasattr(model, "extra"):
                            model.extra = None
                        del b, loss
                    break
                except torch.OutOfMemoryError:
                    if sub == 1:
                        raise
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    sub //= 2
                    log(f"  CUDA memory: {sub}-day sub-batches from now on")
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            es = float(np.mean([day_loss(model(b), b, lo, hi, csz).item()
                                for b in (batcher(es_days[i:i + sub]) for i in range(0, len(es_days), sub))]))
        if not np.isfinite(es):
            log(f"  {name} lr {lr:g} seed {seed} epoch {epoch}: non-finite early-stop loss, stop")
            break
        hist.append({"epoch": epoch, "es_loss": es, "seconds": round(time.time() - t0, 1)})
        log(f"  {name} lr {lr:g} seed {seed} epoch {epoch}: early-stop loss {es:.5f} ({hist[-1]['seconds']} s)")
        if epoch < MIN_BEST_EPOCH:                # not eligible as the kept weights; patience starts later
            continue
        if es < best - 1e-7:
            best, state, bad = es, deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if state is None:
        return None, np.inf, hist
    model.load_state_dict(state)
    model.eval()
    return model, best, hist


@torch.no_grad()
def predict(model, batcher, days, sub):
    out, i = [], 0
    while i < len(days):
        try:
            out.append(model(batcher(days[i:i + sub])).float().cpu().numpy())
            i += sub
        except torch.OutOfMemoryError:            # same values, smaller pieces
            if sub == 1:
                raise
            torch.cuda.empty_cache()
            sub //= 2
    return np.concatenate(out)


# ------------------------------------------------------------------ LightGBM
ALT_TARGETS = ("lgb_rank", "lgb_ccz", "lgb_oc", "lgb_ocrank", "lgb_ccdm", "lgb_ocdm", "lgb_ocz",
               "lgb_q", "lgb_q5", "lgb_colog")
CLIPPED_TARGETS = ("lgb_oc", "lgb_ccdm", "lgb_ocdm", "lgb_q", "lgb_q5", "lgb_colog")   # clipped at the training 1%/99%
WINDOW_TARGETS = ("lgb_q", "lgb_q5", "lgb_colog")
DEV_ONLY = True                     # main() sets False only with --allow-test-years
_ALT = {}


def window_target(data, name):
    """LOCK_V2_KO.md 2 (2026-11-26):
      lgb_q      Qlib default label: close t+1 -> close t+2 (%), i.e. the next day's close->close label
      lgb_q5     MASTER's own label: close t+1 -> close t+5 (%) (report only, with the daily z-score of master_csz)
      lgb_colog  100*log(1 + overnight return t close -> t+1 open) (split-sum test, H5)
    lgb_q / lgb_q5 are kept only when they end in the same calendar year as the day's close->close label, so no
    training label of a fold reaches into its forecast year; in development runs also only up to 2021-12-31."""
    nd = np.asarray(data.next_dates)
    y = data.firm_y.astype(np.float64)
    lab = np.isfinite(y)
    if name == "lgb_colog":
        gap = data.stock[:, :, list(data.features).index("Gap")].astype(np.float64)
        v = np.full(y.shape, np.nan)
        with np.errstate(all="ignore"):
            v[:-1] = 100 * np.log1p(gap[1:])
        return np.where(lab, v, np.nan).astype(np.float32)
    h = {"lgb_q": 1, "lgb_q5": 4}[name]
    acc = np.ones(y.shape)
    for j in range(1, h + 1):
        sh = np.full(y.shape, np.nan)
        sh[:-j] = y[j:]
        acc = acc * (1 + sh / 100)
    end = np.full(len(nd), np.datetime64("NaT"), dtype=nd.dtype)
    end[:-h] = nd[h:]
    keep = end.astype("datetime64[Y]") == nd.astype("datetime64[Y]")
    if DEV_ONLY:
        keep &= end <= LAST_DEV_LABEL
    return np.where(lab & keep[:, None], 100 * (acc - 1), np.nan).astype(np.float32)


def alt_target(data, name):
    """Training targets for the LightGBM target study (dev years only; each value is realised at the close of d+1,
    the same day as the close->close label, so the fold's label cut-off is unchanged).
      lgb_rank    Gaussian rank of r_cc per day             lgb_ccz     r_cc winsorised per day at 1%/99%, z-scored
      lgb_oc      r_oc (next open -> next close, %)           lgb_ocrank  Gaussian rank of r_oc per day
    2x4 target ladder (REVIEW_FOLLOWUP_20261126_KO.md 1, fixed before training):
      lgb_ccdm / lgb_ocdm  r_cc / r_oc minus the day's cross-sectional mean     lgb_ocz  as lgb_ccz for r_oc"""
    if name == "lgb_rank":
        return gauss_rank_targets(data)
    key = (id(data), name)
    if key in _ALT:
        return _ALT[key]
    if name.startswith("lgbmix_"):
        _ALT[key] = mix_target(data, name)
        return _ALT[key]
    if name in WINDOW_TARGETS:
        _ALT[key] = window_target(data, name)
        return _ALT[key]
    from scipy.special import ndtri
    from scipy.stats import rankdata
    feats = list(data.features)
    chg, gap = data.stock[:, :, feats.index("Change")], data.stock[:, :, feats.index("Gap")]
    base = data.firm_y.astype(np.float64)
    if name in ("lgb_oc", "lgb_ocrank", "lgb_ocdm", "lgb_ocz"):
        oc = np.full(base.shape, np.nan)
        with np.errstate(all="ignore"):
            oc[:-1] = 100 * ((1 + chg[1:]) / (1 + gap[1:]) - 1)
        base = np.where(np.isfinite(base), oc, np.nan)
    Y = np.full(base.shape, np.nan, np.float32)
    for d, ids in enumerate(data.members):
        y = base[d, ids]
        ok = np.isfinite(y)
        if ok.sum() < 20:
            continue
        v = y[ok]
        if name in ("lgb_ccz", "lgb_ocz"):
            lo_, hi_ = np.quantile(v, [0.01, 0.99])
            v = np.clip(v, lo_, hi_)
            sd = v.std()
            v = (v - v.mean()) / sd if sd > 0 else v * 0
        elif name in ("lgb_ccdm", "lgb_ocdm"):
            v = v - v.mean()
        elif name == "lgb_ocrank":
            v = ndtri((rankdata(v) - 0.5) / len(v))
        Y[d, ids[ok]] = v
    _ALT[key] = Y
    return Y


_CLOCK = {}


def clock_features(data):
    """(days, codes, 9) CLOCK block (MODEL_SEARCH_PROTOCOL_KO.md 4), known at the close of each day: today's intraday
    log return; overnight and intraday log-return sums over 5/20/60 days; overnight and intraday sd over 20 days.
    Each turned into a daily cross-sectional rank in [-0.5, 0.5]; missing = 0."""
    key = id(data)
    if key in _CLOCK:
        return _CLOCK[key]
    from r4_stage1 import _centred_rank
    feats = list(data.features)
    chg = data.stock[:, :, feats.index("Change")].astype(np.float64)
    gap = data.stock[:, :, feats.index("Gap")].astype(np.float64)
    ok = data.valid.astype(bool) & np.isfinite(chg) & np.isfinite(gap) & (chg > -1) & (gap > -1)
    with np.errstate(all="ignore"):
        on = np.where(ok, np.log1p(gap), np.nan)
        intra = np.where(ok, np.log1p(chg) - np.log1p(gap), np.nan)

    def rolling(x, w, power=1):
        v = np.isfinite(x)
        z = np.where(v, x, 0.0) ** power
        cs, cv = np.cumsum(z, 0), np.cumsum(v, 0)
        pad = np.zeros((w, x.shape[1]))
        s = cs - np.vstack([pad, cs[:-w]])
        c = cv - np.vstack([pad, cv[:-w]])
        return s, c

    cols = [intra]
    for x in (on, intra):
        for w in (5, 20, 60):
            s, c = rolling(x, w)
            cols.append(np.where(c >= max(3, w // 2), s, np.nan))
    for x in (on, intra):
        s1, c = rolling(x, 20)
        s2, _ = rolling(x, 20, 2)
        with np.errstate(all="ignore"):
            var = s2 / c - (s1 / c) ** 2
        cols.append(np.where(c >= 10, np.sqrt(np.maximum(var, 0)), np.nan))
    out = np.zeros((*data.cap.shape, len(cols)), np.float32)
    for d, ids in enumerate(data.members):
        if len(ids) > 1:
            out[d, ids] = np.stack([_centred_rank(c[d, ids]) for c in cols], 1)
    _CLOCK[key] = out
    return out


LAST_DEV_LABEL = np.datetime64("2021-12-31")


def _tile(x, n):
    """Per-day n-tile index of x (0..n-1); -1 where x is missing."""
    grp = np.full(len(x), -1)
    fin = np.isfinite(x)
    if fin.sum() > n:
        grp[fin] = np.minimum((np.argsort(np.argsort(x[fin])) * n) // fin.sum(), n - 1)
    return grp


def predicted_overnight(data, co, lab, window=250, min_days=20):
    """pmatch (REVIEW_FOLLOWUP_20261126_KO.md 2): per day, OLS of the overnight log return (%) on the 16 composite
    signals' centred cross-sectional ranks (missing 0); the forecast for day d uses the mean slope of the previous
    `window` days (day d excluded, at least `min_days`), so day d's own overnight return never enters it. Only days
    whose label is realised by the end of the development years are used."""
    from bench_eval import SIGNALS
    from r4_stage1 import _centred_rank
    feats = list(data.features)
    sig = [s for s in SIGNALS if s in feats]
    cols = [feats.index(s) for s in sig]
    dev = np.asarray(data.next_dates) <= LAST_DEV_LABEL
    slopes = np.full((len(data.members), len(sig)), np.nan)
    ranks = {}
    for d, ids in enumerate(data.members):
        if not dev[d] or len(ids) < 50:
            continue
        X = np.stack([_centred_rank(data.stock[d, ids, c].astype(np.float64)) for c in cols], 1)
        ranks[d] = X
        y = co[d, ids]
        ok = lab[d, ids] & np.isfinite(y)
        if ok.sum() >= 50:
            slopes[d] = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), X[ok]]), y[ok], rcond=None)[0][1:]
    pred = np.full(co.shape, np.nan)
    for d, X in ranks.items():
        past = slopes[max(0, d - window):d]
        past = past[np.isfinite(past).all(1)]
        if len(past) >= min_days:
            pred[d, data.members[d]] = X @ past.mean(0)
    return pred, sig


def mix_target(data, name):
    """Experiment 3 (PAPER_EXPERIMENTS_KO.md 3): y = 100*[log(1+r_oc) + w*log(1+r_co')] for day d (realised at the
    close of d+1). name = lgbmix_<w*100>_<real|perm|match>; r_co' is the same stock's overnight return (real), a
    same-day permutation across all stocks (perm), or a same-day permutation within Vol20 deciles (match). The
    permutation seed is fixed per day; name suffix _s<k> (k = 1..5) re-draws the permutations with shuffle seed k.
    Conditional shuffles (REVIEW_FOLLOWUP_20261126_KO.md 2, fixed before training), same day, within:
      smatch  size x Vol20 x MAX20 terciles (27 cells)        imatch  industry (KRX sector)
      pmatch  deciles of the characteristic-predicted overnight return (predicted_overnight; Vol20 deciles on the
              early days without enough past slopes)"""
    parts = name.split("_")                     # lgbmix_<w>_<kind>[_s<k>]: k = shuffle seed (LOCK_DRAFT_KO.md 7)
    w, kind = parts[1], parts[2]
    shuffle = int(parts[3][1:]) if len(parts) > 3 else 0
    if shuffle and kind == "real":
        raise ValueError("a shuffle seed only applies to perm / match")
    w = int(w) / 100
    feats = list(data.features)
    chg = data.stock[:, :, feats.index("Change")].astype(np.float64)
    gap = data.stock[:, :, feats.index("Gap")].astype(np.float64)
    vol = data.stock[:, :, feats.index("Vol20")].astype(np.float64)
    oc, co = np.full(chg.shape, np.nan), np.full(chg.shape, np.nan)
    with np.errstate(all="ignore"):
        oc[:-1] = 100 * (np.log1p(chg[1:]) - np.log1p(gap[1:]))
        co[:-1] = 100 * np.log1p(gap[1:])
    lab = np.isfinite(data.firm_y)
    Y = np.full(chg.shape, np.nan, np.float32)
    if kind == "smatch":
        size = np.log(data.cap.astype(np.float64))
        mx = data.stock[:, :, feats.index("MAX20")].astype(np.float64)
    elif kind == "pmatch":
        pred, sig = predicted_overnight(data, co, lab)
    elif kind == "imatch":
        sector = data.sector.sector
    stats = {"days": 0, "fallback_days": 0, "cell_size_sum": 0.0, "own": 0, "n": 0}
    dev = np.asarray(data.next_dates) <= LAST_DEV_LABEL
    for d, ids in enumerate(data.members):
        a, b = oc[d, ids], co[d, ids]
        ok = lab[d, ids] & np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 20:
            continue
        a, b = a[ok], b[ok].copy()
        # shuffle seed 0 = the original per-day seed (unchanged); seeds 1-5 fixed 2026-11-24 22:20 before any run
        rng = np.random.default_rng(1_000_003 * d + 17 + 104_729 * shuffle)
        if kind == "perm":
            b = b[rng.permutation(len(b))]
        elif kind == "match":
            v = vol[d, ids][ok]
            grp = np.full(len(v), -1)
            fin = np.isfinite(v)
            if fin.sum() > 10:
                grp[fin] = np.minimum((np.argsort(np.argsort(v[fin])) * 10) // fin.sum(), 9)
            for g in np.unique(grp):
                m = np.flatnonzero(grp == g)
                b[m] = b[m[rng.permutation(len(m))]]
        elif kind in ("smatch", "pmatch", "imatch"):
            if kind == "smatch":
                t = [_tile(x[d, ids][ok], 3) for x in (size, vol, mx)]
                grp = np.where((t[0] < 0) | (t[1] < 0) | (t[2] < 0), -1, t[0] * 9 + t[1] * 3 + t[2])
            elif kind == "pmatch":
                p = pred[d, ids][ok]
                if np.isfinite(p).sum() > 10:
                    grp = _tile(p, 10)
                else:
                    grp = _tile(vol[d, ids][ok], 10)
                    stats["fallback_days"] += int(dev[d])
            else:
                grp = sector[d, ids][ok].astype(int)
            idx = np.arange(len(b))
            for g in np.unique(grp):
                m = np.flatnonzero(grp == g)
                idx[m] = m[rng.permutation(len(m))]
            b = b[idx]
            if dev[d]:
                sizes = np.bincount(np.unique(grp, return_inverse=True)[1])
                stats["days"] += 1
                stats["cell_size_sum"] += float((sizes ** 2).sum() / sizes.sum())   # firm-weighted mean cell size
                stats["own"] += int((idx == np.arange(len(b))).sum())
                stats["n"] += len(b)
        elif kind != "real":
            raise ValueError(name)
        Y[d, ids[ok]] = a + w * b
    if stats["days"]:
        print(f"[{name}] development days {stats['days']}, firm-weighted mean cell size "
              f"{stats['cell_size_sum'] / stats['days']:.1f}, share keeping its own overnight return "
              f"{stats['own'] / stats['n']:.4f}, fallback days {stats['fallback_days']}"
              + (f", signals {len(sig)}" if kind == "pmatch" else ""), flush=True)
    return Y


def lgb_rows(data, fold, days, extra=()):
    xs, ys, lens = [], [], []
    fin = fold.fin
    for d in days:
        ids = data.members[d]
        parts = [fold.stock[d, ids], fold.cap_pct[d, ids, None]]
        if fin is not None:
            li = fin["latest"][d, ids]
            ok = li >= 0
            parts += [fin["z"][np.maximum(li, 0)] * ok[:, None], ok[:, None].astype(np.float32)]
        parts += [e[d, ids] for e in extra]
        xs.append(np.concatenate(parts, 1).astype(np.float32))
        ys.append(data.firm_y[d, ids])
        lens.append(len(ids))
    return np.concatenate(xs), np.concatenate(ys), np.asarray(lens)


def run_lgb(data, fold, fit_days, es_days, days, lo, hi, seed, extra=()):
    import lightgbm as lgb
    xf, yf, _ = lgb_rows(data, fold, fit_days, extra)
    xe, ye, _ = lgb_rows(data, fold, es_days, extra)
    kf, ke = np.isfinite(yf), np.isfinite(ye)
    params = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 500,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "seed": seed, "verbose": -1, "num_threads": 6}
    booster = lgb.train(params, lgb.Dataset(xf[kf], np.clip(yf[kf], lo, hi)), num_boost_round=2000,
                        valid_sets=[lgb.Dataset(xe[ke], np.clip(ye[ke], lo, hi))],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
    xt, _, lens = lgb_rows(data, fold, days, extra)
    return booster.predict(xt, num_iteration=booster.best_iteration).astype(np.float32), lens, \
        {"best_iteration": int(booster.best_iteration), "es_l2": float(booster.best_score["valid_0"]["l2"])}


RIDGE_ALPHAS = (1e0, 1e1, 1e2, 1e3, 1e4, 1e5)


def run_ridge(data, fold, fit_days, es_days, days, lo, hi):
    """Ridge on the LightGBM inputs (missing -> 0) with an unpenalised intercept; alpha by the early-stop MSE of a fit
    on fit_days (the same split as LightGBM's early stopping)."""
    def rows(ds):
        x, y, lens = lgb_rows(data, fold, ds)
        return np.nan_to_num(x.astype(np.float64)), y.astype(np.float64), lens
    xf, yf, _ = rows(fit_days)
    xe, ye, _ = rows(es_days)
    kf, ke = np.isfinite(yf), np.isfinite(ye)
    xf, yf, xe, ye = xf[kf], np.clip(yf[kf], lo, hi), xe[ke], np.clip(ye[ke], lo, hi)
    mx, my = xf.mean(0), yf.mean()
    xc = xf - mx
    G, c = xc.T @ xc, xc.T @ (yf - my)
    trials = []
    for a in RIDGE_ALPHAS:
        w = np.linalg.solve(G + a * np.eye(len(G)), c)
        trials.append({"alpha": a, "es_mse": float(np.mean((ye - (my + (xe - mx) @ w)) ** 2))})
    a = min(trials, key=lambda t: t["es_mse"])["alpha"]
    w = np.linalg.solve(G + a * np.eye(len(G)), c)
    xt, _, lens = rows(days)
    return (my + (xt - mx) @ w).astype(np.float32), lens, {"alpha": a, "trials": trials}


# ------------------------------------------------------------------ driver
def main():
    global MAX_EPOCHS, LR_GRID, MATCH_PARAMS, DEV_ONLY, MIN_BEST_EPOCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-best-epoch", type=int, default=MIN_BEST_EPOCH,
                    help="earliest epoch whose weights may be kept (2 = never keep epoch-1 weights, 2026-11-27)")
    ap.add_argument("--match-params", action="store_true",
                    help="LOCK_V2_KO.md 3: size every deep model to about 60k parameters (PARAM_KW)")
    ap.add_argument("--models", default="mlp,gru,dtml,master,master_csz,lgb")
    ap.add_argument("--years", default="2016-2021")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--max-train-days", type=int, default=0, help="smoke test only")
    ap.add_argument("--smoke", action="store_true", help="smoke test only: one epoch, one learning rate")
    ap.add_argument("--allow-test-years", action="store_true",
                    help="extension to 2022-2026, decided 2026-11-21 13:45 after the pre-test evaluation; metrics and "
                         "decision rule unchanged (BENCH_PROTOCOL_KO.md 5-1)")
    args = ap.parse_args()
    MATCH_PARAMS, DEV_ONLY, MIN_BEST_EPOCH = args.match_params, not args.allow_test_years, args.min_best_epoch
    if args.smoke:
        MAX_EPOCHS, LR_GRID = 1, (1e-3,)
    years, seeds = parse_years(args.years), [int(s) for s in args.seeds.split(",")]
    if any(y in TEST_YEARS for y in years) and not args.allow_test_years:
        raise SystemExit("Pre-test years only (2016-2021) unless --allow-test-years is given.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "bench_stage1.log")
    data, _ = load_data4()
    torch.set_num_threads(4)
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.85)
    for name in args.models.split(","):
        (out / name).mkdir(exist_ok=True)
        for k in years:
            todo = [s for s in seeds if not (out / name / f"k{k}_s{s}.npz").exists()]
            if not todo:
                continue
            train_days = np.sort(data.expanding(k)[0])
            if args.max_train_days:
                train_days = train_days[-args.max_train_days:]
            days = year_days(data, k)
            n_es = max(1, int(round(len(train_days) * ES_FRACTION)))
            fit_days, es_days = train_days[:-n_es], train_days[-n_es:]
            lo, hi = target_bounds(data, fit_days)
            fold = data.scale(train_days)
            log(f"{name} k={k}: {len(train_days)} training days, {len(days)} forecast days, seeds {todo}")
            if name in ("lgb",) + tuple(ALT_TARGETS) or name.startswith(("lgbx_", "lgbmix_")):
                # target variants (2026-11-23, NOVELTY_KO.md 7, N2 and N7): same booster and inputs, only the target
                # lgbx_<ccrank|ocrank>[_peer][_clock]: model search round 1 (MODEL_SEARCH_PROTOCOL_KO.md 4)
                extra = []
                if name == "lgb":
                    src, blo, bhi = data, lo, hi
                elif name.startswith("lgbx_"):
                    parts = name.split("_")[1:]
                    src = TargetView(data, alt_target(data, {"ccrank": "lgb_rank", "ocrank": "lgb_ocrank"}[parts[0]]))
                    blo, bhi = -10.0, 10.0
                    if "peer" in parts:
                        from r4_stage1 import peer_features
                        extra.append(peer_features(data))
                    if "clock" in parts:
                        extra.append(clock_features(data))
                else:
                    src = TargetView(data, alt_target(data, name))
                    blo, bhi = target_bounds(src, fit_days) if name in CLIPPED_TARGETS or name.startswith("lgbmix_") \
                        else (-10.0, 10.0)
                for s in todo:
                    t0 = time.time()
                    r, lens, info = run_lgb(src, fold, fit_days, es_days, days, blo, bhi, s, extra)
                    info |= {"k": k, "seed": s, "seconds": round(time.time() - t0, 1)}
                    np.savez_compressed(out / name / f"k{k}_s{s}.npz", days=days, r=r, lengths=lens, info=json.dumps(info))
                    log(f"  saved {name} k{k}_s{s}: {info}")
                del fold
                continue
            # <model>__<ccrank|oc|ocrank> (PAPER_EXPERIMENTS_KO.md 7, 2026-11-24): the competitor's own procedure with
            # another training target; oc is clipped at the training 1%/99%, the Gaussian ranks are not clipped
            base, _, tgt = name.partition("__")
            src = data
            if tgt:
                src = TargetView(data, alt_target(data, {"ccrank": "lgb_rank", "oc": "lgb_oc", "ocrank": "lgb_ocrank",
                                                         "q": "lgb_q", "q5": "lgb_q5"}[tgt]))
                lo, hi = target_bounds(src, fit_days) if tgt in ("oc", "q", "q5") else (-10.0, 10.0)
            if base == "ridge":                                    # CPU, deterministic: one fit, three seed files
                t0 = time.time()
                r, lens, info = run_ridge(src, fold, fit_days, es_days, days, lo, hi)
                info |= {"k": k, "seconds": round(time.time() - t0, 1), "deterministic": True}
                for s in todo:
                    np.savez_compressed(out / name / f"k{k}_s{s}.npz", days=days, r=r, lengths=lens,
                                        info=json.dumps(info | {"seed": s}))
                log(f"  saved {name} k{k} seeds {todo}: alpha {info['alpha']:g} ({info['seconds']} s)")
                del fold
                continue
            batcher = GPUBatcher(src, fold, args.device, LOOKBACK[base])
            n_params = sum(p.numel() for p in build_model(base, batcher).parameters())
            log(f"  {name}: {n_params} parameters (match_params {MATCH_PARAMS})")
            lr_file = out / name / f"k{k}_lr.json"
            if lr_file.exists():
                lr = json.loads(lr_file.read_text())["lr"]
            else:                                                  # per-fold learning-rate search, seed 0
                trials = []
                for cand in LR_GRID:
                    t0 = time.time()
                    model, best, hist = train_one(name, batcher, fit_days, es_days, lo, hi, cand, 0, args.device, log)
                    trials.append({"lr": cand, "es_loss": best, "epochs": len(hist), "seconds": round(time.time() - t0, 1)})
                    if model is not None and best <= min(t["es_loss"] for t in trials):
                        best_model = model
                    del model
                lr = min(trials, key=lambda t: t["es_loss"])["lr"]
                lr_file.write_text(json.dumps({"lr": lr, "trials": trials, "min_best_epoch": MIN_BEST_EPOCH}, indent=1))
                log(f"  {name} k={k}: learning rate {lr:g} ({trials})")
                if 0 in todo:
                    r = predict(best_model, batcher, days, SUB_DAYS[base])
                    lens = np.array([len(data.members[d]) for d in days])
                    np.savez_compressed(out / name / f"k{k}_s0.npz", days=days, r=r, lengths=lens,
                                        info=json.dumps({"k": k, "seed": 0, "lr": lr, "trials": trials,
                                                         "min_best_epoch": MIN_BEST_EPOCH}))
                    todo = [s for s in todo if s != 0]
                del best_model
            for s in todo:
                t0 = time.time()
                model, best, hist = train_one(name, batcher, fit_days, es_days, lo, hi, lr, s, args.device, log)
                r = predict(model, batcher, days, SUB_DAYS[base])
                lens = np.array([len(data.members[d]) for d in days])
                np.savez_compressed(out / name / f"k{k}_s{s}.npz", days=days, r=r, lengths=lens,
                                    info=json.dumps({"k": k, "seed": s, "lr": lr, "es_loss": best, "history": hist,
                                                     "seconds": round(time.time() - t0, 1),
                                                     "min_best_epoch": MIN_BEST_EPOCH}))
                log(f"  saved {name} k{k}_s{s} ({round(time.time() - t0, 1)} s)")
                del model
            del batcher, fold
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
