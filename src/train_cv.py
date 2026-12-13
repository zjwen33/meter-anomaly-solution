"""Building-grouped CV for HistGradientBoosting (memory-lean). Usage: python train_cv.py '<json config>'"""
import sys, json, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

cfg = dict(name="base", k=5, seed=0, lr=0.1, iters=400, leaves=63, min_leaf=200, l2=1.0, max_bins=255,
           easy_rate=0.25, drop=[], use_lab=True, lab_run=False, feat2=False, eval_every=25, save_models=True,
           max_features=1.0, folds=None, extra=None, run_alpha=0.0, keep=None)
cfg.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
name = cfg["name"]
os.makedirs(f"{C}/runs/{name}", exist_ok=True)
log("config", cfg)

rows, ser, names = load_meta()
g = np.load(f"{C}/grid.npz")
Ygrid = g["Y"]
S, H = Ygrid.shape
ntr = int(rows["n_tr_rows"])
RESID = bool(cfg.get("resid", False))
if RESID:   # rule rows are fixed to 1; model learns only the residual anomalies
    Grule = np.load(f"{C}/rule_grid.npy")
    Ylab = Ygrid.copy(); Ylab[(Grule == 1) & (Ygrid >= 0)] = 0
    rule_row = Grule[rows["s"][:ntr], rows["h"][:ntr]] == 1
    log("resid mode: rule rows in train", int(rule_row.sum()))
else:
    Ylab = Ygrid
    rule_row = np.zeros(ntr, bool)
if RESID and bool(cfg.get("resid_lab_full", False)):   # drop rule rows from training but keep full label features
    Ylab = Ygrid
if bool(cfg.get("lab_resid", False)) and not RESID:   # label features from non-rule labels only
    _G = np.load(f"{C}/rule_grid.npy")
    Ylab = Ygrid.copy(); Ylab[(_G == 1) & (Ygrid >= 0)] = 0
    del _G
    log("lab_resid: label features use non-rule labels only")

blocks = [(f"{C}/feat.npy", names)]
if cfg["feat2"]:
    blocks.append((f"{C}/feat2.npy", json.load(open(f"{C}/feat2_names.json"))))
if cfg["extra"]:
    for fn, nmf in cfg["extra"]:
        blocks.append((f"{C}/{fn}", json.load(open(f"{C}/{nmf}"))))
rid_grid = np.load(f"{C}/rid_grid.npy") if cfg["lab_run"] else None
allln = LAB_NAMES + (LAB_NAMES_RUN if cfg["lab_run"] else [])
lab_names = [n for n in allln if n not in cfg["drop"]] if cfg["use_lab"] else []
cols = []  # (memmap, col index)
feat_names = []
for fn, nm in blocks:
    Fm = np.load(fn, mmap_mode="r")
    for i, n in enumerate(nm):
        if n not in cfg["drop"] and (cfg["keep"] is None or n in cfg["keep"]):
            cols.append((Fm, i)); feat_names.append(n)
all_names = feat_names + lab_names
cat = [all_names.index(c) for c in ("meter", "site_id", "primary_use") if c in all_names]
_F0 = np.load(f"{C}/feat.npy", mmap_mode="r")
def getcol(n):
    return np.asarray(_F0[:ntr, names.index(n)])
y = rows["y"][:ntr].astype(np.int8)
s_row = rows["s"][:ntr]; h_row = rows["h"][:ntr]
sf = make_folds(ser, Ygrid, k=cfg["k"], seed=cfg["seed"])
fold_row = sf[s_row]
iz = getcol("is_zero"); rl = getcol("rl"); mt = getcol("meter")
easy = (iz == 0) & (rl == 1)
log("n features", len(all_names))

def build(idx, LF, dtype):
    X = np.empty((len(idx), len(all_names)), dtype, order="F")
    for j, (Fm, i) in enumerate(cols):
        X[:, j] = Fm[:ntr, i][idx]
    j = len(cols)
    if LF is not None:
        ss, hh = s_row[idx], h_row[idx]
        for A, n in zip(LF, allln):
            if n in lab_names:
                X[:, j] = A[ss, hh]; j += 1
    return X

oof = {}
rng = np.random.RandomState(cfg["seed"])
hist = []
folds = cfg["folds"] if cfg["folds"] is not None else list(range(cfg["k"]))
for f in folds:
    trm = fold_row != f; vam = fold_row == f
    LF = label_feats(Ylab, ser, (ser.src.values == 0) & (sf != f), rid_grid) if cfg["use_lab"] else None
    r = rng.rand(ntr)
    sel = trm & ~rule_row & (~easy | (y == 1) | (r < cfg["easy_rate"]))
    itr = np.flatnonzero(sel); iva = np.flatnonzero(vam & ~rule_row)
    w = np.where(easy[itr] & (y[itr] == 0), 1.0 / cfg["easy_rate"], 1.0)
    if cfg["run_alpha"] > 0:   # down-weight rows of long runs so each run counts more equally (w ~ rl^-alpha for rl>=24)
        rr = np.maximum(rl[itr], 1.0)
        w = w * np.where(rr >= 24, (rr / 24.0) ** (-cfg["run_alpha"]), 1.0)
    Xt = build(itr, LF, np.float64)
    log(f"fold {f}: train {len(itr)} (pos {y[itr].sum()}), val {len(iva)} (pos {y[iva].sum()}), nfeat {Xt.shape[1]}")
    m = HistGradientBoostingClassifier(max_iter=cfg["iters"], learning_rate=cfg["lr"], max_leaf_nodes=cfg["leaves"],
                                       min_samples_leaf=cfg["min_leaf"], l2_regularization=cfg["l2"],
                                       max_bins=cfg["max_bins"], categorical_features=cat, early_stopping=False,
                                       max_features=cfg["max_features"], random_state=cfg["seed"] + f)
    m.fit(Xt, y[itr], sample_weight=w)
    del Xt
    log(f"fold {f} fitted")
    Xv = build(iva, LF, np.float64); del LF
    yv = y[iva]
    for it, p in enumerate(m.staged_predict_proba(Xv), 1):
        if it % cfg["eval_every"] == 0 or it == cfg["iters"]:
            f1, thr = best_f1(yv, p[:, 1])
            hist.append((f, it, f1, thr))
            oof.setdefault(it, np.full(ntr, np.nan, np.float32))[iva] = p[:, 1]
    log(f"fold {f} staged: " + " ".join(f"{it}:{f1:.4f}" for ff, it, f1, thr in hist if ff == f and it % 100 == 0))
    if cfg["save_models"]:
        pickle.dump(m, open(f"{C}/runs/{name}/model_f{f}.pkl", "wb"))
    del Xv, m

ev = np.isin(fold_row, folds)
if RESID:
    for _it in oof:
        oof[_it][rule_row] = 1.0
res = {}
for it, o in sorted(oof.items()):
    res[it] = best_f1(y[ev], o[ev])
best_it = max(res, key=lambda k: res[k][0])
log("OOF F1 by iters:", " ".join(f"{it}:{res[it][0]:.4f}" for it in sorted(res) if it % 100 == 0 or it == best_it))
f1, thr = res[best_it]
o = oof[best_it].copy()
auc = roc_auc_score(y[ev], o[ev])
pf = [f1_at(y[fold_row == f], (o[fold_row == f] >= thr).astype(int)) for f in folds]
log(f"BEST iters={best_it} OOF F1={f1:.5f} thr={thr:.4f} AUC={auc:.5f} per-fold F1 at global thr: {np.round(pf, 4)}")
o2 = o.copy(); o2[(mt == 0) & (iz == 1)] = 1.0
f1r, thrr = best_f1(y[ev], o2[ev])
log(f"with elec-zero rule: F1={f1r:.5f} thr={thrr:.4f}")
np.save(f"{C}/runs/{name}/oof.npy", o)
np.save(f"{C}/runs/{name}/oof_last.npy", oof[max(oof)])
json.dump(dict(cfg=cfg, best_it=int(best_it), f1=float(f1), thr=float(thr), auc=float(auc), per_fold=[float(x) for x in pf],
               f1_rule=float(f1r), feat_names=all_names), open(f"{C}/runs/{name}/summary.json", "w"), indent=1)
np.save(f"{C}/runs/{name}/fold_row.npy", fold_row)
