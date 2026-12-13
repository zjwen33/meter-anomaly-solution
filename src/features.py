"""Fold-independent features on the dense (series x hour) grid -> column-major float32 memmap.

Rows = valid (non-missing) cells, flattened row-major; train series come first.
"""
import sys, time, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

C = sys.argv[1]
t0 = time.time()
def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

g = np.load(f"{C}/grid.npz")
V = g["V"]; Y = g["Y"]; RID = g["RID"]
ser = pd.read_pickle(f"{C}/series.pkl")
S, H = V.shape
valid = np.isfinite(V)
vflat = np.flatnonzero(valid.ravel())
N = vflat.size
n_tr_rows = int(valid[ser.src.values == 0].sum())
log("N", N, "train rows", n_tr_rows)

FEATS = []
MAXF = 140
F = np.lib.format.open_memmap(f"{C}/feat_tmp.npy", mode="w+", dtype=np.float32, shape=(N, MAXF), fortran_order=True)

def add(name, A):
    """A: (S,H) array, or (S,) series-level (broadcast), or (16? no) -> store valid cells."""
    A = np.asarray(A)
    if A.ndim == 1:
        A = np.broadcast_to(A[:, None], (S, H))
    j = len(FEATS)
    F[:, j] = A.reshape(-1)[vflat].astype(np.float32)
    FEATS.append(name)

hours = np.arange(H)
hod = hours % 24
dow = (hours // 24 + 4) % 7          # 2016-01-01 is Friday -> dow 4 (Mon=0)
doy = hours // 24
weekend = (dow >= 5).astype(int)
month = (np.datetime64("2016-01-01T00", "h") + hours).astype("datetime64[M]").astype(int) % 12

site = ser.site_id.values.astype(int)
meter = ser.meter.values.astype(int)
bid = ser.building_id.values.astype(int)
pu_codes = pd.Categorical(ser.primary_use).codes

Z = (V == 0)
L = np.log1p(V)                       # NaN where missing
Lnz = np.where(Z, np.nan, L)
Tair = g["wx_air_temperature"][site]  # (S,H)

# ---------------- series-level ----------------
add("meter", meter); add("site_id", site); add("primary_use", pu_codes)
add("log_sqft", np.log(ser.square_feet.values)); add("year_built", ser.year_built.values)
add("floor_count", ser.floor_count.values)
nmet = pd.Series(bid).map(pd.Series(bid).value_counts()).values
add("bld_n_meters", nmet)
cnt = valid.sum(1)
add("s_cnt", cnt)
s_zero_frac = Z.sum(1) / cnt
add("s_zero_frac", s_zero_frac)
import warnings; warnings.filterwarnings("ignore")
s_med = np.nanmedian(Lnz, axis=1)
s_med = np.where(np.isfinite(s_med), s_med, 0.0)
q10 = np.nanpercentile(Lnz, 10, axis=1); q90 = np.nanpercentile(Lnz, 90, axis=1)
add("s_med_nz", s_med); add("s_q10_nz", q10); add("s_q90_nz", q90); add("s_iqr_nz", q90 - q10)
add("s_nan_frac", 1 - cnt / H)

# ---------------- runs (constant value) ----------------
flat = V.reshape(-1)
n = flat.size
hh = np.tile(hours, S)
prev = np.r_[np.nan, flat[:-1]]
brk = (hh == 0) | ~(flat == prev)
rid = np.cumsum(brk) - 1
starts = np.flatnonzero(brk)
rlen = np.diff(np.r_[starts, n])
RL = rlen[rid]
POS = np.arange(n) - starts[rid]
run_val = flat[starts]; run_h = hh[starts]
prev_len = np.r_[np.nan, rlen[:-1]].astype(float); prev_val = np.r_[np.nan, run_val[:-1]]
fis = run_h == 0
prev_len[fis] = np.nan; prev_val[fis] = np.nan
next_len = np.r_[rlen[1:], np.nan].astype(float); next_val = np.r_[run_val[1:], np.nan]
nfirst = np.r_[run_h[1:] == 0, True]
next_len[nfirst] = np.nan; next_val[nfirst] = np.nan
RL2 = RL.reshape(S, H)
add("rl", RL2); add("pos", POS.reshape(S, H)); add("pos_end", (RL - POS - 1).reshape(S, H))
add("rl_frac", RL2 / cnt[:, None])
add("run_start_hod", (run_h % 24)[rid].reshape(S, H))
add("run_start_dow", ((run_h // 24 + 4) % 7)[rid].reshape(S, H))
add("run_start_doy", (run_h // 24)[rid].reshape(S, H))
add("prev_rl", prev_len[rid].reshape(S, H)); add("next_rl", next_len[rid].reshape(S, H))
smed_flat = np.repeat(s_med, H)
pv = np.log1p(prev_val)[rid]; nv = np.log1p(next_val)[rid]
add("prev_rel", (pv - smed_flat).reshape(S, H)); add("next_rel", (nv - smed_flat).reshape(S, H))
Lf = L.reshape(-1)
add("jump_in", (Lf - pv).reshape(S, H)); add("jump_out", (Lf - nv).reshape(S, H))
Tf = Tair.reshape(-1).astype(np.float64)
run_temp = np.bincount(rid, weights=Tf) / rlen
add("run_temp", run_temp[rid].reshape(S, H))
add("run_temp_rel", (run_temp[rid] - Tf).reshape(S, H))
# series-level run stats
lr_cell = (RL2 >= 24) & valid
add("s_frac_rl24", lr_cell.sum(1) / cnt)
daily = (RL2 == 24) & ((run_h % 24)[rid].reshape(S, H) == 0) & valid
add("s_frac_daily", daily.sum(1) / cnt)
nruns_valid = np.bincount(np.repeat(np.arange(S), H)[starts], weights=np.isfinite(run_val), minlength=S)
add("s_mean_rl", cnt / np.maximum(nruns_valid, 1))
uniq = np.array([np.unique(V[s][valid[s]]).size for s in range(S)])
add("s_uniq_frac", uniq / cnt)
log("runs done")

# constant-slope runs (linear interpolation signature)
d1 = flat - prev
d1p = np.r_[np.nan, d1[:-1]]
tol = 5e-4 + 1e-4 * np.abs(flat)
same = np.abs(d1 - d1p) <= tol
brk2 = (hh <= 1) | ~same
rid2 = np.cumsum(brk2) - 1
st2 = np.flatnonzero(brk2)
rl2 = np.diff(np.r_[st2, n])
SL = rl2[rid2].reshape(S, H)
add("slope_rl", SL)
add("slope_minus_rl", SL - RL2)
del d1p, same, brk2, rid2, st2, rl2
log("slope runs done")

# distances to nearest zero / missing / long-run cell (other run)
def dist_feats(mask, cap=2000):
    big = 10 ** 7
    idx = np.where(mask, hours[None, :], -big)
    last = np.maximum.accumulate(idx, axis=1)
    idx2 = np.where(mask, hours[None, :], big)
    nxt = np.minimum.accumulate(idx2[:, ::-1], axis=1)[:, ::-1]
    return np.minimum(hours[None, :] - last, cap), np.minimum(nxt - hours[None, :], cap)
a, b = dist_feats(Z); add("d_last0", a); add("d_next0", b)
a, b = dist_feats(~valid); add("d_lastnan", a); add("d_nextnan", b)
a, b = dist_feats(lr_cell & ~Z); add("d_last_lrnz", a); add("d_next_lrnz", b)
del a, b

# ---------------- value-level ----------------
add("L", L); add("is_zero", Z.astype(np.float32))
add("rel_med", L - s_med[:, None])
pr = np.full((S, H), np.nan, np.float32)
for s in range(S):
    ok = valid[s]
    pr[s, ok] = rankdata(V[s, ok]) / ok.sum()
add("pct_rank", pr); del pr
prof = np.full((S, 48), np.nan)
for hd in range(24):
    for we in range(2):
        cols = (hod == hd) & (weekend == we)
        prof[:, hd * 2 + we] = np.nanmedian(Lnz[:, cols], axis=1)
P = prof[:, hod * 2 + weekend]
add("rel_prof", L - P)
mmed = np.full((S, 12), np.nan); mzf = np.full((S, 12), np.nan)
for m in range(12):
    cols = month == m
    mmed[:, m] = np.nanmedian(Lnz[:, cols], axis=1)
    mzf[:, m] = Z[:, cols].sum(1) / np.maximum(valid[:, cols].sum(1), 1)
add("rel_month", L - mmed[:, month]); add("month_zero_frac", mzf[:, month])
add("month_med_rel", mmed[:, month] - s_med[:, None])
add("L_per_sqft", L - np.log(ser.square_feet.values)[:, None])
# temperature correlation per series (nonzero)
ct = np.full(S, np.nan)
for s in range(S):
    ok = np.isfinite(Lnz[s])
    if ok.sum() > 100 and np.std(Lnz[s, ok]) > 0:
        ct[s] = np.corrcoef(Lnz[s, ok], Tair[s, ok])[0, 1]
add("s_corr_temp", ct)
log("value feats done")

# ---------------- local window ----------------
def shift(A, k):
    out = np.full_like(A, np.nan)
    if k > 0: out[:, k:] = A[:, :-k]
    else: out[:, :k] = A[:, -k:]
    return out
Lp1, Ln1 = shift(L, 1), shift(L, -1)
add("d1p", L - Lp1); add("d1n", L - Ln1); add("spike", L - 0.5 * (Lp1 + Ln1))
add("abs_spike", np.abs(L - 0.5 * (Lp1 + Ln1)))
del Lp1, Ln1
for k in (24, 168):
    add(f"d{k}p", L - shift(L, k)); add(f"d{k}n", L - shift(L, -k))
LT = pd.DataFrame(L.T)
for w in (5, 25, 169):
    r = LT.rolling(w, center=True, min_periods=1)
    med = r.median().values.T; mean = r.mean().values.T; std = r.std().values.T
    add(f"rel_rmed{w}", L - med); add(f"rz{w}", (L - mean) / (std + 0.02)); add(f"rstd{w}", std)
    if w == 25:
        add("rel_rmax25", L - r.max().values.T); add("rel_rmin25", L - r.min().values.T)
    if w == 169:
        add("rmed169_rel", med - s_med[:, None])
    log("roll", w)
del LT
Zf = np.where(valid, Z, np.nan).astype(np.float32)
chg = np.where(valid & np.isfinite(shift(V, 1)), (V != shift(V, 1)).astype(np.float32), np.nan)
for w in (25, 169):
    add(f"zf{w}", pd.DataFrame(Zf.T).rolling(w, center=True, min_periods=1).mean().values.T)
    add(f"nchg{w}", pd.DataFrame(chg.T).rolling(w, center=True, min_periods=1).mean().values.T)
add("nanf169", pd.DataFrame((~valid).astype(np.float32).T).rolling(169, center=True, min_periods=1).mean().values.T)
log("local done")

# ---------------- cross-sectional (exclude self) ----------------
def other_mean(A, groups):
    out = np.full(A.shape, np.nan, np.float32)
    for gg in np.unique(groups):
        idx = np.flatnonzero(groups == gg)
        sub = A[idx]; ok = np.isfinite(sub)
        s0 = np.where(ok, sub, 0); ssum = s0.sum(0); scnt = ok.sum(0)
        oc = scnt[None] - ok
        out[idx] = np.where(oc > 0, (ssum[None] - s0) / np.maximum(oc, 1), np.nan)
    return out
LRf = np.where(valid, lr_cell, np.nan).astype(np.float32)
NANf = (~valid).astype(np.float32)
REL = (L - s_med[:, None]).astype(np.float32)
for nm, grp in (("bld", bid), ("sm", site * 10 + meter), ("sa", site)):
    add(f"{nm}_oz", other_mean(Zf, grp))
    add(f"{nm}_olr", other_mean(LRf, grp))
    add(f"{nm}_onan", other_mean(NANf, grp))
    orl = other_mean(REL, grp)
    add(f"{nm}_orel", orl); add(f"{nm}_rel_diff", REL - orl)
    if nm != "bld":
        add(f"{nm}_ochg", other_mean(chg, grp))
    log("xsec", nm)
# electricity of same building
ez = np.full((S, H), np.nan, np.float32)
el = {b: s for s, (b, m) in enumerate(zip(bid, meter)) if m == 0}
for s in range(S):
    if meter[s] != 0 and bid[s] in el:
        ez[s] = Zf[el[bid[s]]]
add("bld_elec_z", ez); del ez

# ---------------- weather & time ----------------
for c in ("air_temperature", "dew_temperature", "cloud_coverage", "precip_depth_1_hr", "sea_level_pressure", "wind_speed"):
    add(c, g["wx_" + c][site])
TT = pd.DataFrame(g["wx_air_temperature"].T)
t24 = TT.rolling(24, center=True, min_periods=1).mean().values.T
t168 = TT.rolling(168, center=True, min_periods=1).mean().values.T
add("temp_r24", t24[site]); add("temp_r168", t168[site]); add("temp_anom168", g["wx_air_temperature"][site] - t168[site])
add("hour", np.broadcast_to(hod, (S, H))); add("dow", np.broadcast_to(dow, (S, H))); add("doy", np.broadcast_to(doy, (S, H)))
log("weather/time done; n feats", len(FEATS))

F.flush()
# compact copy with exact number of columns (column-major)
nf = len(FEATS)
F2 = np.lib.format.open_memmap(f"{C}/feat.npy", mode="w+", dtype=np.float32, shape=(N, nf), fortran_order=True)
for j in range(nf):
    F2[:, j] = F[:, j]
F2.flush(); del F2, F
import os; os.remove(f"{C}/feat_tmp.npy")

# meta per row
sidx = vflat // H; hidx = vflat % H
np.savez(f"{C}/rows.npz", vflat=vflat, s=sidx.astype(np.int32), h=hidx.astype(np.int32),
         y=Y.reshape(-1)[vflat], rid=RID.reshape(-1)[vflat], run=rid[vflat].astype(np.int64),
         n_tr_rows=n_tr_rows)
json.dump(FEATS, open(f"{C}/feat_names.json", "w"))
log("saved")
