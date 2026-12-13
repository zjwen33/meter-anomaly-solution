"""Compare a reproduced submission with a submitted one (csv or zip), row by row.
Usage: python src/compare_submissions.py reproduced.csv submitted.zip [--json out.json]"""
import hashlib, json, sys, zipfile
import pandas as pd


def csv_bytes(path):
    """Raw CSV bytes of a .csv file or of the single .csv inside a .zip."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".csv")]
            assert len(names) == 1, f"{path}: expected one csv inside"
            return z.read(names[0])
    with open(path, "rb") as f:
        return f.read()


def compare(a_path, b_path):
    a, b = pd.read_csv(a_path), pd.read_csv(b_path)
    assert list(a.columns) == list(b.columns) == ["row_id", "anomaly"]
    assert len(a) == len(b) and set(a.row_id) == set(b.row_id), "different row sets"
    same_order = bool((a.row_id.values == b.row_id.values).all())
    bb = b.set_index("row_id").loc[a.row_id.values, "anomaly"].values
    d = a.anomaly.values != bb
    ha, hb = (hashlib.sha256(csv_bytes(p)).hexdigest() for p in (a_path, b_path))
    return {"reproduced": a_path, "submitted": b_path, "rows": int(len(a)), "same_row_order": same_order,
            "positives_reproduced": int(a.anomaly.sum()), "positives_submitted": int(b.anomaly.sum()),
            "rows_differ": int(d.sum()), "differ_0_to_1": int((d & (a.anomaly.values == 1)).sum()),
            "differ_1_to_0": int((d & (a.anomaly.values == 0)).sum()),
            "sha256_reproduced": ha, "sha256_submitted": hb, "byte_identical": ha == hb}


if __name__ == "__main__":
    r = compare(sys.argv[1], sys.argv[2])
    print(f"rows {r['rows']}  same row order {r['same_row_order']}  positives {r['positives_reproduced']} vs "
          f"{r['positives_submitted']}  rows that differ {r['rows_differ']}  csv byte-identical {r['byte_identical']}")
    print("IDENTICAL" if r["rows_differ"] == 0 else "DIFFERENT")
    if "--json" in sys.argv:
        json.dump(r, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
