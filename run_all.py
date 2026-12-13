#!/usr/bin/env python3
"""Reproduce the final submission (v12) from the five competition files with one command.

    uv sync                               # Python 3.13 + the exact package versions -> .venv/ and uv.lock
    uv run python run_all.py --check      # ~1 min: Python / package versions, data checksums, disk, RAM
    uv run python run_all.py              # full run; running it again resumes after the last finished step

Options
    --list               list the steps and show which ones are finished
    --from STEP          re-run STEP and every step after it
    --only STEP [...]    run only these steps
    --force              ignore the finished-step markers and run everything again
    --threads N          threads for HGB (OpenMP) and ExtraTrees fitting; default = all cores
                         (the trained models do not depend on the number of threads)
    --no-strict          continue even if Python / package versions or data checksums differ
    --no-caffeinate      macOS: do not keep the Mac awake while running
Environment variables: DATA_DIR (default dataset/), CACHE_DIR (default cache/), OUT_DIR (default submissions/reproduced/)

Outputs
    submissions/reproduced/submission_v12_et_blend.csv/.zip, submission_v12_et_blend_hedge842normal.csv/.zip
    logs/run.log, environment.json, verification.json, timings.csv, run_report.md
The notebooks in notebooks/ read cache/ and can be opened in Jupyter after the run.
"""
import argparse, datetime, hashlib, json, os, platform, re, shutil, subprocess, sys, time, zipfile
from importlib import metadata

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import run_report  # noqa: E402  (standard library only)

DATA = os.path.abspath(os.environ.get("DATA_DIR", os.path.join(ROOT, "dataset")))
CACHE = os.path.abspath(os.environ.get("CACHE_DIR", os.path.join(ROOT, "cache")))
OUT = os.path.abspath(os.environ.get("OUT_DIR", os.path.join(ROOT, "submissions", "reproduced")))
LOGS = os.path.join(ROOT, "logs")
DONE = os.path.join(CACHE, ".done")
FINAL = os.path.join(OUT, "submission_v12_et_blend.csv")
HEDGE = os.path.join(OUT, "submission_v12_et_blend_hedge842normal.csv")
FILES = ["training_set.csv", "test_set.csv", "building_data.csv", "site_data.csv", "sample_submission.csv"]
SHA256 = {"training_set.csv": "e4931148cdba8da0c955fb38b05253c35c272f3f346d7cc1d4fd5be5b627d329",   # the competition files
          "test_set.csv": "8a5daeb157e870f566ce369695a79d2cc8bc595958e776a84d54f56c3b04ae43",
          "building_data.csv": "d2f33f71ab09a4ac8ca0cb6e10bf8d9d3be46dae21ea4c223ef7e9e1dfb1ccf2",
          "site_data.csv": "81022191f16dacc21494c15dac7975611cb39922fc7332e419a857cbb00cc125",
          "sample_submission.csv": "68ee4d334bac9f8e508d6013535335a61262be43d4c5ba51ae29299a1ec09706"}
BLEND = "base:1,v2:1,v2b:0.5,v3:0.5,et1c:1"


def cfg(name):
    with open(os.path.join(ROOT, "configs", name + ".json")) as f:
        return json.dumps(json.load(f))          # one compact JSON argument


STEPS = [("convert", "CSV → pickle", ["convert.py", DATA, CACHE]),
         ("grid", "series × hour grids, weather grid", ["grid.py", CACHE]),
         ("features", "feature set 1 (106)", ["features.py", CACHE]),
         ("features2", "feature set 2 (27)", ["features2.py", CACHE]),
         ("features3", "feature set 3 (6)", ["features3.py", CACHE]),
         ("rules", "zero-run rule + post-processing grids", ["rules.py"])]
for _m in ["base", "v2", "v2b", "v3"]:
    STEPS += [(f"{_m}_cv", f"HGB {_m}: building-grouped 5-fold CV", ["train_cv.py", cfg(_m)]),
              (f"{_m}_test", f"HGB {_m}: test prediction (mean of the 5 fold models)", ["predict_test.py", _m])]
STEPS += [("et1", "ExtraTrees: 5-fold CV + test prediction", ["et_cv.py", cfg("et1")]),
          ("et1c", "clip ExtraTrees probabilities to [0.002, 0.998]", ["clip_probs.py", "et1", "et1c", "0.002"]),
          ("final", "logit blend + post-processing -> submission", ["make_final.py", FINAL, "--blend", BLEND, "--logit", "--contam", "--thr", "0.5"]),
          ("hedge", "hedge file (series 842 -> 0)", ["make_hedge.py", FINAL, HEDGE]),
          ("verify", "compare with the submitted files in submissions/", None),
          ("report", "logs/run_report.md: environment, step times, comparison with submissions/", None)]
NAMES = [s[0] for s in STEPS]
ALWAYS = {"verify", "report"}                    # cheap: re-run every time they are reached


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def raw(self, text):
        sys.stdout.write(text); sys.stdout.flush()
        self.f.write(text); self.f.flush()

    def say(self, msg):
        self.raw(f"[{datetime.datetime.now():%H:%M:%S}] {msg}\n")


def rel(p):
    p = os.path.abspath(p)
    return os.path.relpath(p, ROOT) if p.startswith(ROOT + os.sep) else p


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def marker(name):
    p = os.path.join(DONE, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def mark(name, sec, peak, extra=None):
    os.makedirs(DONE, exist_ok=True)
    d = {"step": name, "seconds": round(sec, 1), "peak_rss_gb": round(peak, 2) if peak else None, "finished": now_iso()}
    d.update(extra or {})
    with open(os.path.join(DONE, name + ".json"), "w") as f:
        json.dump(d, f, indent=1)


def unmark(names):
    for n in names:
        p = os.path.join(DONE, n + ".json")
        if os.path.exists(p):
            os.remove(p)


# ----------------------------------------------------------------------------------------------------- check
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def extract_data_zip(log):
    """If the CSVs are missing but the Kaggle download (a .zip) is in dataset/, extract the five files from it."""
    missing = [f for f in FILES if not os.path.exists(os.path.join(DATA, f))]
    if not missing or not os.path.isdir(DATA):
        return
    for zp in sorted(os.listdir(DATA)):
        if not zp.endswith(".zip"):
            continue
        with zipfile.ZipFile(os.path.join(DATA, zp)) as z:
            for m in z.infolist():
                b = os.path.basename(m.filename)
                if b in missing:
                    with z.open(m) as src, open(os.path.join(DATA, b), "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 22)
                    missing.remove(b)
                    log.say(f"extracted {b} from {zp}")


def tiny_fit():
    """Make sure the compiled parts of scikit-learn (OpenMP) work on this machine."""
    import numpy as np
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    r = np.random.RandomState(0); X = r.rand(3000, 8); y = (X[:, 0] + 0.3 * r.rand(3000) > 0.6).astype(int)
    a = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y).score(X, y)
    b = ExtraTreesClassifier(n_estimators=20, n_jobs=-1, random_state=0).fit(X, y).score(X, y)
    assert a > 0.8 and b > 0.8


CHECK = {"strict_ok": None}


def check(args, log):
    hard, soft, warn = [], [], []
    env = run_report.collect_env()
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=1)
    hw, o = env.get("hardware", {}), env.get("os", {})
    log.say(f"machine: {hw.get('model_name') or ''} {hw.get('chip') or ''} | RAM {hw.get('memory') or hw.get('memory_gb')} GB"
            f" | {o.get('name', '')} {o.get('version', '')} {env['arch']} | Python {env['python']}"
            f" | OpenMP threads {env.get('openmp_threads', '?')}")
    if sys.version_info[:2] != (3, 13):
        soft.append(f"Python {platform.python_version()} (needs 3.13): run `uv sync`, then use `uv run python run_all.py`")
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    for d in deps:
        n, v = d.split("==")
        try:
            have = metadata.version(n)
        except metadata.PackageNotFoundError:
            have = None
        if have != v:
            (hard if have is None else soft).append(f"{n} {have or 'not installed'} (needs {v}): run `uv sync`, then use `uv run python run_all.py`")
    extract_data_zip(log)
    for fn in FILES:
        p = os.path.join(DATA, fn)
        if not os.path.exists(p):
            hard.append(f"missing {rel(p)}: put the five Competition Data files (or the Kaggle zip) in {rel(DATA)}/")
        elif sha256(p) != SHA256[fn]:
            soft.append(f"{fn}: sha256 differs from the competition file (a different version of the data?)")
    base = CACHE
    while not os.path.exists(base):
        base = os.path.dirname(base)
    free = shutil.disk_usage(base).free / 2 ** 30
    fresh = not os.path.exists(os.path.join(CACHE, "feat.npy"))
    if free < (6.5 if fresh else 1.5):     # a full cache is about 5.5 GB
        hard.append(f"only {free:.1f} GB free disk space at {rel(base)} (the cache needs about 6 GB): free some space "
                    "or point CACHE_DIR to another disk")
    elif fresh and free < 8:
        warn.append(f"{free:.1f} GB free disk space; the cache needs about 6 GB")
    if hw.get("memory_gb") and hw["memory_gb"] < 8:
        warn.append(f"{hw['memory_gb']} GB RAM: one HGB step peaks at about 5 GB; close other apps")
    if not hard:
        try:
            tiny_fit()
        except Exception as e:
            hard.append(f"scikit-learn cannot run: {e!r}")
    for w in warn:
        log.say("WARNING " + w)
    for p in hard + soft:
        log.say("PROBLEM " + p)
    if hard or (soft and not args.no_strict):
        log.say("check failed: fix the problems above and run the same command again "
                "(`--no-strict` continues despite version / checksum differences).")
        sys.exit(2)
    log.say("check OK" + (" (with --no-strict)" if soft else ""))
    CHECK["strict_ok"] = not soft
    return env


# ------------------------------------------------------------------------------------------------- steps
def reap(p):
    """Wait for the child and return (exit code, its own peak RSS in GB)."""
    if hasattr(os, "wait4"):
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        return p.returncode, ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 2 ** 30
    return p.wait(), None


def run_cmd(cmd, shown, env_vars, log):
    log.raw(f"$ {shown}\n")
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, env=env_vars, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    lines = []
    for line in p.stdout:
        log.raw(line); lines.append(line)
    p.stdout.close()
    rc, peak = reap(p)
    return rc, time.time() - t0, peak, "".join(lines)


def run_script(argv, env_vars, log):
    cmd = [sys.executable, "-I", "-u", os.path.join(ROOT, "src", argv[0])] + argv[1:]
    shown = " ".join(["python", "src/" + argv[0]] + [rel(a) if os.path.isabs(a) else (a if len(a) < 70 else a[:50] + " …}")
                                                      for a in argv[1:]])
    return run_cmd(cmd, shown, env_vars, log)


def do_verify(log):
    from compare_submissions import compare
    res = {"date": datetime.date.today().isoformat()}
    for key, path in [("final", FINAL), ("hedge", HEDGE)]:
        ref = os.path.join(ROOT, "submissions", os.path.basename(path).replace(".csv", ".zip"))
        if os.path.exists(path) and os.path.exists(ref):
            r = compare(path, ref)
            r["reproduced"], r["submitted"] = rel(path), rel(ref)
            score = FINAL.replace(".csv", "_score.npy")
            if r["rows_differ"] and os.path.exists(score):   # how close to the 0.5 threshold are the rows that differ?
                import numpy as np, pandas as pd
                a, b = pd.read_csv(path), pd.read_csv(ref)
                fa = pd.read_csv(FINAL)
                assert (fa.row_id.values == a.row_id.values).all()
                d = a.anomaly.values != b.set_index("row_id").loc[a.row_id.values, "anomaly"].values
                r["max_abs_score_minus_thr_on_differing_rows"] = float(np.abs(np.load(score)[d] - 0.5).max())
            res[key] = r
            log.say(f"{os.path.basename(path)} vs submitted: {r['rows_differ']} of {r['rows']} rows differ, positives "
                    f"{r['positives_reproduced']} / {r['positives_submitted']}, csv byte-identical {r['byte_identical']}")
    mf = marker("final") or {}
    res["oof_f1"] = mf.get("oof_f1")
    res["check_strict_ok"] = CHECK["strict_ok"]
    with open(os.path.join(LOGS, "verification.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", choices=NAMES)
    ap.add_argument("--only", nargs="+", choices=NAMES)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--no-caffeinate", action="store_true")
    args = ap.parse_args()

    if args.list:
        for i, (n, d, _) in enumerate(STEPS, 1):
            m = marker(n)
            print(f"{i:2d}. {n:10s} {d:70s} {'done %.1f min' % (m['seconds'] / 60) if m else ''}")
        return
    os.makedirs(LOGS, exist_ok=True); os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    log = Log(os.path.join(LOGS, "run.log"))
    log.say("=" * 30 + f" run_all.py {' '.join(sys.argv[1:])}  ({now_iso()})")
    log.say(f"data {rel(DATA)} | cache {rel(CACHE)} | output {rel(OUT)}")
    env = check(args, log)
    if args.check:
        return

    if args.force:
        unmark(NAMES)
    if args.only:
        todo = [n for n in NAMES if n in args.only]
    else:
        todo = NAMES[NAMES.index(args.start):] if args.start else list(NAMES)
        if args.start:
            unmark(todo)

    if sys.platform == "darwin" and not args.no_caffeinate and shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log.say("caffeinate on: the Mac will not idle-sleep while this runs (keep it plugged in and the lid open)")

    ev = dict(os.environ, CACHE_DIR=CACHE, DATA_DIR=DATA, MPLBACKEND="Agg")
    if args.threads:
        ev["OMP_NUM_THREADS"] = ev["N_JOBS"] = str(args.threads)
    t_run = time.time()
    verify = None
    for i, (name, desc, argv) in enumerate(STEPS, 1):
        if name not in todo:
            continue
        m = marker(name)
        if m and name not in ALWAYS and not args.only:
            log.say(f"[{i}/{len(STEPS)}] {name}: already done ({m['seconds'] / 60:.1f} min, {m['finished']}) - skipped")
            continue
        log.say(f"[{i}/{len(STEPS)}] {name}: {desc}")
        extra = {}
        if name == "verify":
            t0 = time.time(); verify = do_verify(log); mark(name, time.time() - t0, None)
            continue
        if name == "report":
            env = run_report.collect_env()
            with open(os.path.join(LOGS, "environment.json"), "w", encoding="utf-8") as f:
                json.dump(env, f, ensure_ascii=False, indent=1)
            if verify is None and os.path.exists(os.path.join(LOGS, "verification.json")):
                verify = json.load(open(os.path.join(LOGS, "verification.json")))
            run_report.write_all(env, run_report.load_steps(CACHE), verify)
            log.say("wrote logs/run_report.md, logs/timings.csv")
            continue
        rc, sec, peak, out = run_script(argv, ev, log)
        if rc != 0:
            log.say(f"step {name} FAILED (exit code {rc}).  Fix the problem and run the same command again: finished "
                    f"steps are skipped." + ("  Exit -9 usually means out of memory: close other apps." if rc == -9 else ""))
            sys.exit(1)
        if name == "final":
            f1 = re.search(r"OOF F1=([0-9.]+)", out); pos = re.search(r"test positives (\d+)", out)
            extra = {"oof_f1": f1.group(1) if f1 else None, "test_positives": int(pos.group(1)) if pos else None}
        mark(name, sec, peak, extra)
        log.say(f"[{i}/{len(STEPS)}] {name}: done in {sec / 60:.1f} min" + (f", peak memory {peak:.1f} GB" if peak else ""))
    steps = run_report.load_steps(CACHE)
    tot = sum(d["seconds"] for d in steps.values())
    log.say(f"finished: this session {(time.time() - t_run) / 60:.1f} min | all steps {tot / 3600:.2f} h | outputs in {rel(OUT)}/ ; "
            "report in logs/run_report.md")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted - run the same command again to continue from the unfinished step")
        sys.exit(130)
