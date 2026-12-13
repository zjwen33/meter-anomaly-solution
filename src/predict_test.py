"""Predict test rows with fold models of a run (fold-consistent label features), chunked to save memory.
Usage: predict_test.py run_name [iters]"""
import sys, json, pickle, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import *

name = sys.argv[1]
summ = json.load(open(f"{C}/runs/{name}/summary.json"))
cfg = summ["cfg"]
it = int(sys.argv[2]) if len(sys.argv) > 2 else summ["best_it"]
rows, ser, names = load_meta()
g = np.load(f"{C}/grid.npz"); Ygrid = g["Y"]
ntr = int(rows["n_tr_rows"]); N = len(rows["s"]); nte = N - ntr
RESID = bool(cfg.get("resid", False))
if RESID:
    Grule = np.load(f"{C}/rule_grid.npy")
    Ylab = Ygrid.copy(); Ylab[(Grule == 1) & (Ygrid >= 0)] = 0
    rule_te = Grule[rows["s"][ntr:], rows["h"][ntr:]] == 1
else:
    Ylab = Ygrid
if RESID and bool(cfg.get("resid_lab_full", False)):   # drop rule rows from training but keep full label features
    Ylab = Ygrid
if bool(cfg.get("lab_resid", False)) and not RESID:   # label features from non-rule labels only
    _G = np.load(f"{C}/rule_grid.npy")
    Ylab = Ygrid.copy(); Ylab[(_G == 1) & (Ygrid >= 0)] = 0
    del _G
blocks = [(f"{C}/feat.npy", names)]
if cfg.get("feat2"):
    blocks.append((f"{C}/feat2.npy", json.load(open(f"{C}/feat2_names.json"))))
if cfg.get("extra"):
    for fn, nmf in cfg["extra"]:
        blocks.append((f"{C}/{fn}", json.load(open(f"{C}/{nmf}"))))
cols = []
for fn, nm in blocks:
    Fm = np.load(fn, mmap_mode="r")
    for i, n in enumerate(nm):
        if n not in cfg["drop"] and (cfg.get("keep") is None or n in cfg["keep"]):
            cols.append((Fm, i))
rid_grid = np.load(f"{C}/rid_grid.npy") if cfg.get("lab_run") else None
allln = LAB_NAMES + (LAB_NAMES_RUN if cfg.get("lab_run") else [])
lab_names = [n for n in allln if n not in cfg["drop"]] if cfg["use_lab"] else []
s_row = rows["s"][ntr:]; h_row = rows["h"][ntr:]
sf = make_folds(ser, Ygrid, k=cfg["k"], seed=cfg["seed"])
nfeat = len(cols) + len(lab_names)
assert nfeat == len(summ["feat_names"]), (nfeat, len(summ["feat_names"]))
log("test rows", nte, "nfeat", nfeat, "iters", it)
pred = np.zeros(nte, np.float64)
folds = cfg["folds"] if cfg["folds"] is not None else list(range(cfg["k"]))
CH = int(os.environ.get("PRED_CHUNK", "400000"))
for f in folds:
    m = pickle.load(open(f"{C}/runs/{name}/model_f{f}.pkl", "rb"))
    m._predictors = m._predictors[:it]
    LF = label_feats(Ylab, ser, (ser.src.values == 0) & (sf != f), rid_grid) if cfg["use_lab"] else None
    for a in range(0, nte, CH):
        b = min(a + CH, nte)
        X = np.empty((b - a, nfeat), np.float64, order="F")
        for j, (Fm, i) in enumerate(cols):
            X[:, j] = Fm[ntr + a:ntr + b, i]
        j = len(cols)
        if LF is not None:
            for A, n in zip(LF, allln):
                if n in lab_names:
                    X[:, j] = A[s_row[a:b], h_row[a:b]]; j += 1
        pred[a:b] += m.predict_proba(X)[:, 1] / len(folds)
    log(f"fold {f} done")
    del m, LF
if RESID:
    np.save(f"{C}/runs/{name}/test_pred_raw.npy", pred.astype(np.float32))
    pred[rule_te] = 1.0
    log("resid mode: rule rows in test set to 1:", int(rule_te.sum()))
np.save(f"{C}/runs/{name}/test_pred.npy", pred.astype(np.float32))
log("saved test preds; mean", pred.mean(), " frac>=thr", (pred >= summ["thr"]).mean())
