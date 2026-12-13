import json, time, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.environ.get("CACHE_DIR", os.path.join(ROOT, "cache"))
FOLDS_FILE = os.path.join(ROOT, "configs", "folds.json")
T0 = time.time()

def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

def load_meta():
    r = np.load(f"{C}/rows.npz")
    rows = {k: r[k] for k in r.files}
    ser = pd.read_pickle(f"{C}/series.pkl")
    names = json.load(open(f"{C}/feat_names.json"))
    return rows, ser, names

def other_mean(A, groups):
    out = np.full(A.shape, np.nan, np.float32)
    cnt_out = np.zeros(A.shape, np.float32)
    for gg in np.unique(groups):
        idx = np.flatnonzero(groups == gg)
        sub = A[idx]; ok = np.isfinite(sub)
        s0 = np.where(ok, sub, 0); ssum = s0.sum(0); scnt = ok.sum(0)
        oc = scnt[None] - ok
        out[idx] = np.where(oc > 0, (ssum[None] - s0) / np.maximum(oc, 1), np.nan)
        cnt_out[idx] = oc
    return out, cnt_out

LAB_NAMES = ["lab_sm", "lab_sm_n", "lab_sa", "lab_sm_r25", "lab_sa_r25", "lab_sm_r169"]
LAB_NAMES_RUN = ["lab_sm_run", "lab_sa_run"]

def label_feats(Ygrid, ser, train_series_mask, rid_grid=None):
    """Ygrid: (S,H) int8 with -1 for unknown. Only labels of series in train_series_mask are used.
    Returns list of (S,H) float32 features: other-train-series label means within site-meter / site."""
    Yl = Ygrid.astype(np.float32)
    Yl[Ygrid < 0] = np.nan
    Yl[~train_series_mask] = np.nan
    site = ser.site_id.values.astype(int); meter = ser.meter.values.astype(int)
    sm, smn = other_mean(Yl, site * 10 + meter)
    sa, _ = other_mean(Yl, site)
    def roll(A, w):
        return pd.DataFrame(A.T).rolling(w, center=True, min_periods=1).mean().values.T.astype(np.float32)
    out = [sm, smn, sa, roll(sm, 25), roll(sa, 25), roll(sm, 169)]
    if rid_grid is not None:
        rid = rid_grid.reshape(-1)
        for A in (sm, sa):
            a = A.reshape(-1).astype(np.float64); ok = np.isfinite(a)
            s_ = np.bincount(rid, weights=np.where(ok, a, 0)); c_ = np.bincount(rid, weights=ok)
            out.append(np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan)[rid].reshape(A.shape).astype(np.float32))
    return out

def make_folds(ser, Ygrid, k=5, seed=0):
    """Fold per series (-1 for test series).

    The building -> fold table used by every model is stored in configs/folds.json; it is the output of
    make_folds_greedy(k=5, seed=0) below.  It is read from the file instead of being recomputed because the greedy
    split orders buildings by anomaly count with pandas' default (unstable) quicksort, and numpy's sort uses a
    different SIMD implementation on each CPU family (x86 AVX-512 / AVX2, Apple Silicon NEON), so buildings with
    the same count come out in a different order: recomputing on another machine moves about a third of the
    buildings to other folds."""
    if k == 5 and seed == 0 and os.path.exists(FOLDS_FILE):
        fold_of = {int(b): int(f) for b, f in json.load(open(FOLDS_FILE)).items()}
        tr_b = set(int(b) for b in ser.building_id[ser.src == 0])
        assert tr_b == set(fold_of), "configs/folds.json does not match the training buildings"
    else:
        fold_of = make_folds_greedy(ser, Ygrid, k, seed)
    sf = np.full(len(ser), -1)
    m = ser.src.values == 0
    sf[m] = ser.building_id[m].astype(int).map(fold_of).values
    return sf


def make_folds_greedy(ser, Ygrid, k=5, seed=0):
    """Assign train buildings to k folds, balancing anomaly counts (greedy).  Returns {building_id: fold}.
    (Machine-dependent order for tied counts, see make_folds.)"""
    tr = ser[ser.src == 0].copy()
    pos = (Ygrid == 1).sum(1)
    tr["pos"] = pos[tr.s.values]
    b = tr.groupby("building_id").pos.sum().sort_values(ascending=False)
    rng = np.random.RandomState(seed)
    fold_of = {}
    load = np.zeros(k)
    # greedy for the heavy ones, random order for ties
    items = list(b.items())
    rng.shuffle(items)
    items.sort(key=lambda x: -x[1])
    for i, (bb, p) in enumerate(items):
        if p > 0:
            f = int(np.argmin(load)); load[f] += p
        else:
            f = i % k
        fold_of[int(bb)] = f
    return fold_of

def best_f1(y, p, grid=None):
    """Exact best F1 over thresholds (prediction = p >= thr); only cuts between distinct p values."""
    order = np.argsort(-p, kind="stable")
    ps = p[order]; ys = y[order].astype(np.int64)
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    P = ys.sum()
    f1 = 2 * tp / (k + P)
    valid = np.r_[ps[1:] != ps[:-1], True]
    f1v = np.where(valid, f1, -1.0)
    i = int(np.argmax(f1v))
    return f1[i], ps[i]

def f1_at(y, pred):
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    return 2 * tp / max(2 * tp + fp + fn, 1)
