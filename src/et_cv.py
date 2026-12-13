"""Diversity model: ExtraTrees / RandomForest on a run's feature set, same building folds and fold-consistent
label features.  Usage: et_cv.py '<json>'  keys: name, src (feature config run), model (et|rf), trees, mf, leaf, ms, test"""
import sys, json, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from common import *
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
a = dict(name="et1", src="v3", model="et", trees=150, mf=0.25, leaf=40, ms=0.15, test=False, seed=0, pseudo=None, pw=1.0, prate=0.25, cross=False, pseudo_fold=None, folds=None)
a.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
name = a["name"]; os.makedirs(f"{C}/runs/{name}", exist_ok=True); log("cfg", a)
summ = json.load(open(f"{C}/runs/{a['src']}/summary.json")); cfg = summ["cfg"]
rows, ser, names = load_meta(); ntr = int(rows["n_tr_rows"]); N = len(rows["s"])
Ygrid = np.load(f"{C}/grid.npz")["Y"]
blocks = [(f"{C}/feat.npy", names)]
if cfg.get("feat2"): blocks.append((f"{C}/feat2.npy", json.load(open(f"{C}/feat2_names.json"))))
if cfg.get("extra"):
    for fn, nmf in cfg["extra"]: blocks.append((f"{C}/{fn}", json.load(open(f"{C}/{nmf}"))))
cols = []
for fn, nm in blocks:
    Fm = np.load(fn, mmap_mode="r")
    for i, n in enumerate(nm):
        if n not in cfg["drop"] and (cfg.get("keep") is None or n in cfg["keep"]): cols.append((Fm, i))
allln = LAB_NAMES; lab_names = [n for n in allln if n not in cfg["drop"]]
nf = len(cols) + len(lab_names)
_F0 = np.load(f"{C}/feat.npy", mmap_mode="r")
y = rows["y"][:ntr].astype(np.int8); s_all = rows["s"]; h_all = rows["h"]
sf = make_folds(ser, Ygrid, k=5, seed=0); fold_row = sf[s_all[:ntr]]
iz = np.asarray(_F0[:ntr, names.index("is_zero")]); rl = np.asarray(_F0[:ntr, names.index("rl")])
easy = (iz == 0) & (rl == 1); tr = ser.src.values == 0
def build(idx, LF):          # idx: global row indices (train or test)
    X = np.empty((len(idx), nf), np.float32, order="F")
    for j, (Fm, i) in enumerate(cols): X[:, j] = Fm[:, i][idx]
    j = len(cols); ss, hh = s_all[idx], h_all[idx]
    for A, n in zip(LF, allln):
        if n in lab_names: X[:, j] = A[ss, hh]; j += 1
    return X
N_JOBS = int(os.environ.get("N_JOBS", "-1"))   # fitting threads (-1 = all cores); the fitted trees do not depend on it


def proba(m, X):
    """Forest probability = mean of the trees' probabilities, added up in tree order.  sklearn's parallel
    predict_proba adds the trees in whatever order the threads finish, which changes the last bits from run to
    run; here the trees are still evaluated in parallel threads, but summed in a fixed order, which gives exactly
    the n_jobs=1 result on every machine and for any number of threads."""
    X = m._validate_X_predict(X)
    trees = m.estimators_
    nj = max(1, effective_n_jobs(N_JOBS))
    acc = np.zeros(X.shape[0])
    with Parallel(n_jobs=nj, prefer="threads") as par:
        for b in range(0, len(trees), nj):
            for pr in par(delayed(t.predict_proba)(X, check_input=False) for t in trees[b:b + nj]):
                acc += pr[:, 1]
    return acc / len(trees)


def mk(seed):
    M = ExtraTreesClassifier if a["model"] == "et" else RandomForestClassifier
    return M(n_estimators=a["trees"], max_features=a["mf"], min_samples_leaf=a["leaf"], bootstrap=True,
             max_samples=a["ms"], n_jobs=N_JOBS, random_state=seed)
oof = np.full(ntr, np.nan, np.float32); tp = np.zeros(N - ntr)
if a["pseudo"]:
    import pandas as pd
    _sub = pd.read_csv(a["pseudo"]); yps = pd.Series(_sub.anomaly.values, index=_sub.row_id.values).reindex(rows["rid"][ntr:]).values.astype(np.int8)
    izt = np.asarray(_F0[ntr:, names.index("is_zero")]); rlt = np.asarray(_F0[ntr:, names.index("rl")]); easy_t = (izt == 0) & (rlt == 1)
    rt = np.random.RandomState(a["seed"] + 777).rand(N - ntr)
    ipt = np.flatnonzero(~easy_t | (yps == 1) | (rt < a["prate"]))
    wpt = np.where(easy_t[ipt] & (yps[ipt] == 0), 1.0 / a["prate"], 1.0) * a["pw"]
    log(f"pseudo rows {len(ipt)} (positives {int(yps[ipt].sum())})")
    tb = ser.building_id.values[s_all[ntr:]]; ub = np.unique(tb); perm = np.random.RandomState(123).permutation(len(ub))
    gmap = dict(zip(ub[perm], np.arange(len(ub)) % 5)); tgrp = np.array([gmap[b] for b in tb])
rng = np.random.RandomState(a["seed"])
for f in (a["folds"] if a["folds"] else range(5)):
    LF = label_feats(Ygrid, ser, tr & (sf != f))
    r = rng.rand(ntr)
    itr = np.flatnonzero((fold_row != f) & (~easy | (y == 1) | (r < 0.25)))
    w = np.where(easy[itr] & (y[itr] == 0), 4.0, 1.0)
    if a["pseudo"] and a.get("pseudo_fold"):
        yps = np.load(a["pseudo_fold"].format(f=f)).astype(np.int8)
        ipt = np.flatnonzero(~easy_t | (yps == 1) | (rt < a["prate"]))
        wpt = np.where(easy_t[ipt] & (yps[ipt] == 0), 1.0 / a["prate"], 1.0) * a["pw"]
    if a["pseudo"]:
        sel = ipt[tgrp[ipt] != f] if a["cross"] else ipt; wsel = wpt[tgrp[ipt] != f] if a["cross"] else wpt
        Xtr = np.vstack([build(itr, LF), build(ntr + sel, LF)]); ytr = np.r_[y[itr], yps[sel]]; wtr = np.r_[w, wsel]
    else:
        Xtr = build(itr, LF); ytr = y[itr]; wtr = w
    m = mk(a["seed"] + f); m.fit(Xtr, ytr, sample_weight=wtr); del Xtr
    iva = np.flatnonzero(fold_row == f)
    oof[iva] = proba(m, build(iva, LF))
    log(f"fold {f}: bestF1 {best_f1(y[iva], oof[iva])[0]:.4f}")
    if a["test"] and a.get("cross"):
        it_ = np.flatnonzero(tgrp == f)
        for b0 in range(0, len(it_), 500_000):
            jj = it_[b0:b0 + 500_000]; tp[jj] = proba(m, build(ntr + jj, LF))
    elif a["test"]:
        for b0 in range(ntr, N, 500_000):
            b1 = min(b0 + 500_000, N)
            tp[b0 - ntr:b1 - ntr] += proba(m, build(np.arange(b0, b1), LF)) / 5
    del m, LF
f1, thr = best_f1(y, oof)
log(f"OOF bestF1 {f1:.5f} thr {thr:.4f}")
np.save(f"{C}/runs/{name}/oof.npy", oof); np.save(f"{C}/runs/{name}/fold_row.npy", fold_row)
if a["test"]: np.save(f"{C}/runs/{name}/test_pred.npy", tp.astype(np.float32))
json.dump(dict(cfg=a, f1=float(f1), thr=float(thr)), open(f"{C}/runs/{name}/summary.json", "w"))
