"""v3 features: seasonal/temperature-conditioned expectations computed outside the current run -> feat3.npy"""
import sys, time, json
import numpy as np, pandas as pd
import warnings; warnings.filterwarnings("ignore")
C = sys.argv[1]
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)
g = np.load(f"{C}/grid.npz"); V = g["V"]
ser = pd.read_pickle(f"{C}/series.pkl")
S, H = V.shape
valid = np.isfinite(V)
vflat = np.flatnonzero(valid.ravel()); N = vflat.size
rid = np.load(f"{C}/rid_grid.npy")
site = ser.site_id.values.astype(int)
Z = (V == 0); L = np.log1p(V)
T168 = pd.DataFrame(g["wx_air_temperature"].T).rolling(168, center=True, min_periods=1).mean().values.T[site]
hours = np.arange(H); hod = hours % 24
FEATS = []; OUT = []
def add(n, A): FEATS.append(n); OUT.append(np.asarray(A, np.float32).reshape(-1)[vflat])

def other_rate_by_bin(binidx, nb, num_mask, den_mask):
    """For each cell: rate num/den over cells of the same series in the same bin, excluding the cell's own run,
    averaged over the run's cells (run-level feature). Returns (rate, coverage)."""
    rate = np.full((S, H), np.nan, np.float32); cov = np.zeros((S, H), np.float32)
    for s in range(S):
        ok = den_mask[s]
        b = binidx[s]
        num_s = np.bincount(b[ok], weights=num_mask[s][ok], minlength=nb)
        den_s = np.bincount(b[ok], minlength=nb).astype(float)
        r = rid[s]; okr = ok
        ur, inv = np.unique(r, return_inverse=True)
        # per-run per-bin counts via sparse accumulation
        key = inv[okr] * nb + b[okr]
        nr = len(ur)
        num_r = np.bincount(key, weights=num_mask[s][okr], minlength=nr * nb).reshape(nr, nb)
        den_r = np.bincount(key, minlength=nr * nb).reshape(nr, nb).astype(float)
        oth_num = num_s[None, :] - num_r; oth_den = den_s[None, :] - den_r
        with np.errstate(all="ignore"):
            oth_rate = np.where(oth_den > 0, oth_num / oth_den, np.nan)
        w = den_r  # run's own distribution over bins
        has = (oth_den > 0) & (w > 0)
        rr = np.nansum(np.where(has, oth_rate * w, 0), axis=1) / np.maximum((w * has).sum(1), 1)
        cc = (w * has).sum(1) / np.maximum(w.sum(1), 1)
        rr = np.where((w * has).sum(1) > 0, rr, np.nan)
        rate[s] = rr[inv]; cov[s] = cc[inv]
    return rate, cov

tb = np.clip(np.round(T168 + 30).astype(int), 0, 79)
zr_t, cov_t = other_rate_by_bin(tb, 80, Z.astype(float), valid)
add("zr_temp_other", zr_t); add("zr_temp_cov", cov_t)
log("temp zero-rate done")
hb = np.broadcast_to(hod, (S, H)).astype(int)
zr_h, _ = other_rate_by_bin(hb, 24, Z.astype(float), valid)
add("zr_hod_other", zr_h)
log("hod zero-rate done")
# expected nonzero level by (series, 2C temp bin, hour-of-day block of 6h) -> residual
tb2 = np.clip(np.round((T168 + 30) / 2).astype(int), 0, 39)
blk = (hod // 6)[None, :] * 40 + tb2   # 4*40 bins
exp_lvl = np.full((S, H), np.nan, np.float32)
Lnz = np.where(Z, np.nan, L)
for s in range(S):
    ok = np.isfinite(Lnz[s])
    d = pd.DataFrame({"b": blk[s][ok], "v": Lnz[s][ok]})
    med = d.groupby("b").v.median()
    e = pd.Series(blk[s]).map(med).values
    exp_lvl[s] = e
smed = np.nanmedian(Lnz, axis=1)
add("resid_temp_hod", L - exp_lvl)
add("exp_lvl_rel", exp_lvl - smed[:, None])
log("expected level done")
# run-level mean of expected level relative (how much usage would be expected during this run)
a = (exp_lvl - smed[:, None]).reshape(-1).astype(np.float64); okm = np.isfinite(a)
r = rid.reshape(-1)
s_ = np.bincount(r, weights=np.where(okm, a, 0)); c_ = np.bincount(r, weights=okm)
add("run_exp_lvl_rel", np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)[r].reshape(S, H))
F = np.lib.format.open_memmap(f"{C}/feat3.npy", mode="w+", dtype=np.float32, shape=(N, len(FEATS)), fortran_order=True)
for j, col in enumerate(OUT): F[:, j] = col
F.flush()
json.dump(FEATS, open(f"{C}/feat3_names.json", "w"))
log("saved", FEATS)
