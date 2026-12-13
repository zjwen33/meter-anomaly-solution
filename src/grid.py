"""Build dense (series x hour) grids. Series ordered train-first so flattened valid cells put train rows first."""
import sys, time
import numpy as np
import pandas as pd

C = sys.argv[1]
t0 = time.time()
tr = pd.read_pickle(f"{C}/train.pkl")
te = pd.read_pickle(f"{C}/test.pkl")
bd = pd.read_pickle(f"{C}/building.pkl")
wx = pd.read_pickle(f"{C}/weather.pkl")
H = 8784
T0 = np.datetime64("2016-01-01T00", "h")
tr["src"] = 0; tr["row_id"] = -1
te["src"] = 1; te["anomaly"] = -1
df = pd.concat([tr, te], ignore_index=True)
df["h"] = (df.timestamp.values.astype("datetime64[h]") - T0).astype(np.int64)
assert df.h.min() == 0 and df.h.max() == H - 1

ser = (df[["building_id", "meter", "src"]].drop_duplicates()
       .sort_values(["src", "building_id", "meter"]).reset_index(drop=True))
assert not ser.duplicated(["building_id", "meter"]).any()
ser = ser.merge(bd, on="building_id", how="left")
ser["s"] = np.arange(len(ser))
key = df.building_id.values.astype(np.int64) * 10 + df.meter.values
skey = ser.building_id.values.astype(np.int64) * 10 + ser.meter.values
smap = pd.Series(ser.s.values, index=skey)
df["s"] = smap.loc[key].values
S = len(ser)
V = np.full((S, H), np.nan)
V[df.s.values, df.h.values] = df.meter_reading.values
Y = np.full((S, H), -1, np.int8)
Y[df.s.values, df.h.values] = df.anomaly.values
RID = np.full((S, H), -1, np.int32)
RID[df.s.values, df.h.values] = df.row_id.values
print("series", S, "train series", (ser.src == 0).sum(), "valid cells", np.isfinite(V).sum(), "rows", len(df))

# weather grid (site x hour), linearly interpolated in time
wx["h"] = (wx.timestamp.values.astype("datetime64[h]") - T0).astype(np.int64)
wcols = ["air_temperature", "dew_temperature", "cloud_coverage", "precip_depth_1_hr",
         "sea_level_pressure", "wind_speed", "wind_direction"]
WX = {}
for c in wcols:
    A = np.full((16, H), np.nan)
    A[wx.site_id.values, wx.h.values] = wx[c].values
    A = pd.DataFrame(A.T).interpolate(limit_direction="both").values.T
    WX[c] = A.astype(np.float32)

np.savez(f"{C}/grid.npz", V=V, Y=Y, RID=RID, **{"wx_" + k: v for k, v in WX.items()})
ser.to_pickle(f"{C}/series.pkl")
print("done", time.time() - t0)
