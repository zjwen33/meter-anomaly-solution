"""Test whether the train labels follow a known public meter-cleaning heuristic
(ASHRAE GEPIII public "bad zeros" rule).  Uses ONLY the competition train data.

Rule family (parametrised):
  meter 0 : every zero reading is bad
  meter 1 : zero runs (over present rows) with len >= L are bad, except the two
            runs covering [0..J] and [D..8783] when BOTH exist (winter shutdown)
  meter 2,3 : zero runs with len >= L are bad if any row of the run lies
            outside the window [A, B] (summer shutdown inside window is ok)
"""
import sys, json, os
import numpy as np, pandas as pd

C = os.environ.get("CACHE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache"))
g = np.load(f"{C}/grid.npz")
V, Y, RID = g["V"], g["Y"], g["RID"]
ser = pd.read_pickle(f"{C}/series.pkl")
tr = ser[ser.src == 0].reset_index(drop=True)


def series_rows(s):
    hrs = np.where(np.isfinite(V[s]))[0]
    return hrs, V[s, hrs], Y[s, hrs].astype(np.int8)


def rule(hrs, v, meter, L=48, A=3000, B=7500, J=500, D=8283, end=8783):
    z = v == 0
    n = len(v)
    if n == 0:
        return z
    trans = np.r_[True, z[1:] != z[:-1]]
    rr = np.cumsum(trans)
    cnt = np.bincount(rr)
    rl = cnt[rr]
    if meter == 0:
        return z.copy()
    if meter in (2, 3):
        outside = (hrs < A) | (hrs > B)
        ids = np.unique(rr[z & outside])
        return z & np.isin(rr, ids) & (rl >= L)
    # meter 1
    bad = z & (rl >= L)

    def at(hour):
        i = np.searchsorted(hrs, hour)
        if i < n and hrs[i] == hour and z[i]:
            return rr[i]
        return 0
    jan, dec = at(0), at(D)
    if jan and dec and jan == at(J) and dec == at(end):
        bad &= ~np.isin(rr, [jan, dec])
    return bad


def evaluate(params, verbose=False):
    tot = {}
    allp, ally, allm, allz = [], [], [], []
    for _, r in tr.iterrows():
        hrs, v, y = series_rows(int(r.s))
        p = rule(hrs, v, int(r.meter), **params)
        allp.append(p); ally.append(y); allm.append(np.full(len(y), int(r.meter), np.int8)); allz.append(v == 0)
    p = np.concatenate(allp); y = np.concatenate(ally); m = np.concatenate(allm); z = np.concatenate(allz)
    out = {}
    for name, mask in [("all", np.ones_like(y, bool)), ("zero", z), ("nonzero", ~z)] + [(f"m{k}", m == k) for k in range(4)] + [(f"m{k}_zero", (m == k) & z) for k in range(4)]:
        yy, pp = y[mask], p[mask]
        tp = int(((yy == 1) & pp).sum()); fp = int(((yy == 0) & pp).sum()); fn = int(((yy == 1) & ~pp).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        out[name] = dict(n=int(mask.sum()), pos=int(yy.sum()), tp=tp, fp=fp, fn=fn, f1=round(f1, 5))
    return out, (p, y, m, z)


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    out, _ = evaluate(params)
    for k, v in out.items():
        print(k, v)
