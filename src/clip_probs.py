"""Copy a run with its probabilities clipped to [lo, 1-lo] (ExtraTrees can output exact 0/1, which would dominate a
logit blend).  Usage: python src/clip_probs.py et1 et1c 0.002"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import C

src, dst, lo = sys.argv[1], sys.argv[2], float(sys.argv[3])
os.makedirs(f"{C}/runs/{dst}", exist_ok=True)
for fn in ["oof.npy", "test_pred.npy", "fold_row.npy"]:
    a = np.load(f"{C}/runs/{src}/{fn}")
    if fn != "fold_row.npy":
        a = np.clip(a, lo, 1 - lo).astype(np.float32)
    np.save(f"{C}/runs/{dst}/{fn}", a)
print("wrote", f"{C}/runs/{dst}")
