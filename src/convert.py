"""Convert raw CSVs to compact pickles (float32 / small ints) for fast reloads."""
import sys, time
import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
t0 = time.time()

def load_meter(path, has_label):
    dt = {"building_id": "int16", "meter": "int8", "meter_reading": "float64"}
    if has_label:
        dt["anomaly"] = "int8"
    else:
        dt["row_id"] = "int32"
    df = pd.read_csv(path, dtype=dt)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S")
    return df

tr = load_meter(f"{DATA}/training_set.csv", True)
print("train", tr.shape, time.time() - t0, flush=True)
te = load_meter(f"{DATA}/test_set.csv", False)
print("test", te.shape, time.time() - t0, flush=True)
bd = pd.read_csv(f"{DATA}/building_data.csv")
wx = pd.read_csv(f"{DATA}/site_data.csv")
wx["timestamp"] = pd.to_datetime(wx["timestamp"], format="%Y-%m-%d %H:%M:%S")

tr.to_pickle(f"{OUT}/train.pkl")
te.to_pickle(f"{OUT}/test.pkl")
bd.to_pickle(f"{OUT}/building.pkl")
wx.to_pickle(f"{OUT}/weather.pkl")
print("done", time.time() - t0)
