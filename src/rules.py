"""Rule-based grids used by the final post-processing (all computed from competition data only).

Outputs in $CACHE_DIR:
  rule_grid.npy    int8 (S,H)  1 = zero-run rule flags the cell as anomalous, 0 = not, -1 = missing cell
  winter_grid.npy  bool (S,H)  chilled-water winter zero runs that the rule exempts (series not ~all-zero)
  evt_rm.npy       f32  (S,H)  same site+meter, other TRAIN buildings: share of NON-rule anomaly labels at that hour
  evt_full_rm.npy  f32  (S,H)  same site+meter, other TRAIN buildings: share of ALL anomaly labels at that hour
  zrl_rows.npy     i32  (N,)   length of the zero run (over present rows) that each row belongs to, 0 if not zero

Zero-run rule = the public "bad zeros" cleaning method shared in the ASHRAE GEPIII Kaggle competition (2019), as in
Robert Stockton's public notebook "ASHRAE: simple data cleanup" (method only, no data).  configs/rule_params.json holds
the values used: L, A, B are the only maximisers on the TRAIN labels (derive_rule.py); J, D cannot be identified from
TRAIN (any J in 250..1000 and D in 8150..8783 score the same), so the public method's J=500, D=8283 are kept.
Usage: python src/rules.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import C, log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(os.path.join(ROOT, "configs", "rule_params.json")))   # {"L":48,"A":3000,"B":7500,"J":500,"D":8283}


def rule(hrs, v, meter, L=48, A=3000, B=7500, J=500, D=8283, end=8783):
    """hrs: hours of the present rows of one series, v: readings.  Returns bool array (anomalous by the rule)."""
    z = v == 0
    n = len(v)
    if n == 0:
        return z
    trans = np.r_[True, z[1:] != z[:-1]]
    rr = np.cumsum(trans)              # run id over present rows (missing hours do not break a run)
    rl = np.bincount(rr)[rr]           # run length
    if meter == 0:                     # electricity: every zero is bad
        return z.copy()
    if meter in (2, 3):                # steam / hot water: long zero runs bad unless fully inside the summer window
        outside = (hrs < A) | (hrs > B)
        ids = np.unique(rr[z & outside])
        return z & np.isin(rr, ids) & (rl >= L)
    bad = z & (rl >= L)                # chilled water: long zero runs bad, except the Jan + Dec winter pair

    def at(hour):
        i = np.searchsorted(hrs, hour)
        if i < n and hrs[i] == hour and z[i]:
            return rr[i]
        return 0
    jan, dec = at(0), at(D)
    if jan and dec and jan == at(J) and dec == at(end):
        bad &= ~np.isin(rr, [jan, dec])
    return bad


g = np.load(f"{C}/grid.npz"); V, Y = g["V"], g["Y"]
ser = pd.read_pickle(f"{C}/series.pkl")
R = np.load(f"{C}/rows.npz"); s_row, h_row = R["s"], R["h"]
S, H = V.shape
ok = np.isfinite(V)
tr = ser.src.values == 0; site = ser.site_id.values; meter = ser.meter.values; bld = ser.building_id.values

# 1) zero-run rule grid
G8 = np.full(V.shape, -1, np.int8)
for _, r in ser.iterrows():
    s = int(r.s); hrs = np.where(ok[s])[0]
    if len(hrs) == 0:
        continue
    G8[s, hrs] = rule(hrs, V[s, hrs], int(r.meter), L=P["L"], A=P["A"], B=P["B"], J=P["J"], D=P["D"]).astype(np.int8)
np.save(f"{C}/rule_grid.npy", G8)
G = G8 == 1
log("rule flags: train", int(G[tr].sum()), "test", int(G[~tr].sum()))

# 2) chilled-water winter shutdown cells exempted by the rule (series with zero share <= 0.95)
W = np.zeros(V.shape, bool)
for _, r in ser[ser.meter == 1].iterrows():
    s = int(r.s); hrs = np.where(ok[s])[0]
    if len(hrs) == 0:
        continue
    z = V[s, hrs] == 0
    if z.mean() > 0.95:
        continue
    t = np.r_[True, z[1:] != z[:-1]]; rr = np.cumsum(t); rl = np.bincount(rr)[rr]
    W[s, hrs] = z & (rl >= 48) & (G8[s, hrs] == 0)
np.save(f"{C}/winter_grid.npy", W)
log("winter cells", int(W.sum()))


# 3) same site+meter label rates from OTHER train buildings (leave-one-building-out)
def lobo_rate(L):
    rate = np.full(V.shape, np.nan, np.float32)
    key = site * 10 + meter
    for k in np.unique(key):
        idx = np.flatnonzero(key == k); it = idx[tr[idx]]
        for i in idx:
            o = it[bld[it] != bld[i]]
            if len(o) == 0:
                continue
            c = ok[o].sum(0)
            rate[i] = np.where(c > 0, L[o].sum(0) / np.maximum(c, 1), np.nan)
    return rate


Yr = np.where(ok & tr[:, None], (Y == 1) & ~G, False)   # non-rule labels of train series
np.save(f"{C}/evt_rm.npy", lobo_rate(Yr))
Yf = np.where(ok & tr[:, None], Y == 1, False)          # all labels of train series
np.save(f"{C}/evt_full_rm.npy", lobo_rate(Yf))
log("label-rate grids saved")

# 4) zero-run length per row
ZRL = np.zeros(V.shape, np.int32)
for si in range(S):
    hrs = np.where(ok[si])[0]
    if len(hrs) == 0:
        continue
    zz = V[si, hrs] == 0; t = np.r_[True, zz[1:] != zz[:-1]]; rr = np.cumsum(t); rl = np.bincount(rr)[rr]
    ZRL[si, hrs] = np.where(zz, rl, 0)
np.save(f"{C}/zrl_rows.npy", ZRL[s_row, h_row])
log("done")
