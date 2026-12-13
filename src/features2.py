"""Additional fold-independent features (v2) -> feat2.npy (column-major), names in feat2_names.json."""
import sys, time, json
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings("ignore")
C = sys.argv[1]
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

g = np.load(f"{C}/grid.npz")
V = g["V"]
ser = pd.read_pickle(f"{C}/series.pkl")
S, H = V.shape
valid = np.isfinite(V)
vflat = np.flatnonzero(valid.ravel())
N = vflat.size
FEATS = []
MAXF = 60
F = np.lib.format.open_memmap(f"{C}/feat2_tmp.npy", mode="w+", dtype=np.float32, shape=(N, MAXF), fortran_order=True)
def add(name, A):
    A = np.asarray(A)
    if A.ndim == 1: A = np.broadcast_to(A[:, None], (S, H))
    F[:, len(FEATS)] = A.reshape(-1)[vflat].astype(np.float32); FEATS.append(name)

hours = np.arange(H)
month = (np.datetime64("2016-01-01T00", "h") + hours).astype("datetime64[M]").astype(int) % 12
site = ser.site_id.values.astype(int); meter = ser.meter.values.astype(int)
Z = (V == 0); L = np.log1p(V); Lnz = np.where(Z, np.nan, L)
Tair = g["wx_air_temperature"][site]
T168 = pd.DataFrame(g["wx_air_temperature"].T).rolling(168, center=True, min_periods=1).mean().values.T[site]
cnt = valid.sum(1)
sgn = np.where(meter == 1, 1.0, np.where(meter == 0, 0.0, -1.0))
add("temp_signed", Tair * sgn[:, None]); add("temp168_signed", T168 * sgn[:, None])

# runs again
flat = V.reshape(-1); n = flat.size
hh = np.tile(hours, S)
prev = np.r_[np.nan, flat[:-1]]
brk = (hh == 0) | ~(flat == prev)
rid = np.cumsum(brk) - 1
starts = np.flatnonzero(brk); rlen = np.diff(np.r_[starts, n])
RL = rlen[rid].reshape(S, H)
run_val = flat[starts]
run_s = starts // H
run_tmp = np.bincount(rid, weights=T168.reshape(-1)) / rlen
add("run_temp168_signed", (run_tmp * sgn[run_s])[rid].reshape(S, H))

# seasonal zero stats per series
def frac(mask):
    return (Z & mask).sum(1) / np.maximum((valid & mask).sum(1), 1)
summer = np.isin(month, [5, 6, 7])[None, :]; winter = np.isin(month, [11, 0, 1])[None, :]
add("s_zero_summer", frac(np.broadcast_to(summer, (S, H)))); add("s_zero_winter", frac(np.broadcast_to(winter, (S, H))))
add("s_zero_warm", frac(T168 >= 18)); add("s_zero_cold", frac(T168 < 8))
zl = Z & (RL >= 24)
add("s_zero_long_frac", zl.sum(1) / cnt)
zr_mask = (run_val == 0) & (rlen >= 24)
nzr = np.bincount(run_s[zr_mask], minlength=S)
add("s_n_zero_runs24", nzr)
mx = np.zeros(S); np.maximum.at(mx, run_s[run_val == 0], rlen[run_val == 0])
add("s_max_zero_run", mx / cnt)
add("rl_over_maxzero", RL / np.maximum(mx[:, None], 1))
# value frequency within series
vf = np.full((S, H), np.nan, np.float32); nrun_same = np.full((S, H), np.nan, np.float32)
for s in range(S):
    ok = valid[s]
    u, inv, c = np.unique(V[s, ok], return_inverse=True, return_counts=True)
    vf[s, ok] = c[inv] / ok.sum()
    rs = np.flatnonzero(run_s == s)
    vals = run_val[rs]; okr = np.isfinite(vals)
    u2, inv2, c2 = np.unique(vals[okr], return_inverse=True, return_counts=True)
    nr = np.full(len(rs), np.nan); nr[okr] = c2[inv2]
    nrun_same[s] = nr[rid[s * H:(s + 1) * H] - rs[0]]
add("val_freq", vf); add("val_nruns", nrun_same)
log("basic v2 done")

# lagged zero indicators (daily / weekly recurrence)
def shift(A, k):
    out = np.full(A.shape, np.nan, np.float32)
    if k > 0: out[:, k:] = A[:, :-k]
    else: out[:, :k] = A[:, -k:]
    return out
Zf = np.where(valid, Z, np.nan).astype(np.float32)
for k in (24, -24, 168, -168):
    add(f"z_shift{k}", shift(Zf, k))
# daily recurrence of zero at same hour over +-7 days
zs = np.zeros((S, H), np.float32); zc = np.zeros((S, H), np.float32)
for k in (-168, -144, -120, -96, -72, -48, -24, 24, 48, 72, 96, 120, 144, 168):
    a = shift(Zf, k); ok = np.isfinite(a)
    zs += np.where(ok, a, 0); zc += ok
add("z_samehour_frac", zs / np.maximum(zc, 1))
del zs, zc

# local nonzero baselines
LnzT = pd.DataFrame(Lnz.T)
loc30 = LnzT.rolling(721, center=True, min_periods=24).median().values.T
add("rel_local30_nz", L - loc30)
add("zf721", pd.DataFrame(Zf.T).rolling(721, center=True, min_periods=1).mean().values.T)
pre = LnzT.rolling(720, min_periods=24).median().values.T          # trailing window ending at h
post = LnzT[::-1].rolling(720, min_periods=24).median()[::-1].values.T  # leading window starting at h
smed = np.nanmedian(Lnz, axis=1); smed = np.where(np.isfinite(smed), smed, 0)
pre_f = pre.reshape(-1); post_f = post.reshape(-1)
st_prev = starts - 1; en_next = starts + rlen
okp = (hh[starts] > 0); okn = (en_next < n) & (hh[np.minimum(en_next, n - 1)] > 0)
rp = np.full(len(starts), np.nan); rp[okp] = pre_f[st_prev[okp]]
rn = np.full(len(starts), np.nan); rn[okn] = post_f[en_next[okn]]
add("run_pre30_rel", (rp - smed[run_s])[rid].reshape(S, H))
add("run_post30_rel", (rn - smed[run_s])[rid].reshape(S, H))
# run touches first/last valid hour of the series
first_valid = np.argmax(valid, axis=1); last_valid = H - 1 - np.argmax(valid[:, ::-1], axis=1)
rs_h = starts % H; re_h = rs_h + rlen - 1
add("run_first", (rs_h <= first_valid[run_s])[rid].reshape(S, H).astype(np.float32))
add("run_last", (re_h >= last_valid[run_s])[rid].reshape(S, H).astype(np.float32))
log("local v2 done")

# run-level means of cross-sectional zero fractions (other series same site/meter, same building)
def other_mean(A, groups):
    out = np.full(A.shape, np.nan, np.float32)
    for gg in np.unique(groups):
        idx = np.flatnonzero(groups == gg)
        sub = A[idx]; ok = np.isfinite(sub)
        s0 = np.where(ok, sub, 0); ssum = s0.sum(0); scnt = ok.sum(0)
        oc = scnt[None] - ok
        out[idx] = np.where(oc > 0, (ssum[None] - s0) / np.maximum(oc, 1), np.nan)
    return out
def run_mean(A):
    a = A.reshape(-1).astype(np.float64); ok = np.isfinite(a)
    s_ = np.bincount(rid, weights=np.where(ok, a, 0)); c_ = np.bincount(rid, weights=ok)
    return np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)[rid].reshape(S, H)
bid = ser.building_id.values.astype(int)
smz = other_mean(Zf, site * 10 + meter); add("run_sm_oz", run_mean(smz))
bz = other_mean(Zf, bid); add("run_bld_oz", run_mean(bz))
LRf = np.where(valid, RL >= 24, np.nan).astype(np.float32)
add("run_sa_olr", run_mean(other_mean(LRf, site)))
log("xsec v2 done; n feats", len(FEATS))

F.flush()
nf = len(FEATS)
F2 = np.lib.format.open_memmap(f"{C}/feat2.npy", mode="w+", dtype=np.float32, shape=(N, nf), fortran_order=True)
for j in range(nf): F2[:, j] = F[:, j]
F2.flush(); del F2, F
import os; os.remove(f"{C}/feat2_tmp.npy")
np.save(f"{C}/rid_grid.npy", rid.reshape(S, H).astype(np.int64))
json.dump(FEATS, open(f"{C}/feat2_names.json", "w"))
log("saved")
