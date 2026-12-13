"""Environment description and timing / verification tables for logs/run_report.md.
Standard library only, so `run_all.py --check` works even before the packages are installed.

    collect_env()               machine, OS, Python and package versions.  macOS: system_profiler / sysctl / sw_vers.
                                Only model name, chip, core counts and memory are read; serial numbers and hardware
                                UUIDs never enter the report.
    render(env, steps, verify)  {"HW": md, "SW": md, "TIME": md, "VERIFY": md}

Re-render the report from logs/ and cache/.done/ after a run:  python src/run_report.py
"""
import datetime, glob, json, os, platform, re, subprocess, sys
from importlib import metadata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "logs")
PENDING = "（尚未執行）"
PKGS = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
        "matplotlib", "jupyterlab", "notebook", "nbconvert", "nbclient", "ipykernel"]


# ----------------------------------------------------------------------------------------------- environment
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def _int(x):
    try:
        return int(x)
    except Exception:
        return None


def collect_env():
    env = {"collected_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "platform": sys.platform, "arch": platform.machine(),
           "python": platform.python_version(), "in_venv": sys.prefix != sys.base_prefix,
           "uv": _run(["uv", "--version"]) or _run([os.environ.get("UV", "uv"), "--version"]) or None}
    hw, osd = {}, {}
    if sys.platform == "darwin":
        try:
            d = json.loads(_run(["system_profiler", "SPHardwareDataType", "-json"]))["SPHardwareDataType"][0]
            hw.update(model_name=d.get("machine_name"), model_id=d.get("machine_model"),
                      chip=d.get("chip_type") or d.get("cpu_type"), memory=d.get("physical_memory"))
        except Exception:
            pass
        hw["cpu_brand"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        hw["chip"] = hw.get("chip") or hw["cpu_brand"]
        hw["model_id"] = hw.get("model_id") or _run(["sysctl", "-n", "hw.model"])
        hw["logical_cpus"] = _int(_run(["sysctl", "-n", "hw.ncpu"]))
        hw["perf_cores"] = _int(_run(["sysctl", "-n", "hw.perflevel0.physicalcpu"]))
        hw["eff_cores"] = _int(_run(["sysctl", "-n", "hw.perflevel1.physicalcpu"]))
        mem = _int(_run(["sysctl", "-n", "hw.memsize"]))
        hw["memory_gb"] = round(mem / 2 ** 30) if mem else None
        osd = {"name": _run(["sw_vers", "-productName"]) or "macOS", "version": _run(["sw_vers", "-productVersion"]),
               "build": _run(["sw_vers", "-buildVersion"]), "kernel": platform.release()}
    elif sys.platform.startswith("linux"):
        try:
            cpuinfo = open("/proc/cpuinfo").read()
            m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
            hw["chip"] = m.group(1).strip() if m else platform.processor()
            m = re.search(r"MemTotal:\s*(\d+)", open("/proc/meminfo").read())
            hw["memory_gb"] = round(int(m.group(1)) / 2 ** 20) if m else None
        except Exception:
            pass
        hw["logical_cpus"] = os.cpu_count()
        pretty = ""
        try:
            pretty = re.search(r'PRETTY_NAME="([^"]+)"', open("/etc/os-release").read()).group(1)
        except Exception:
            pass
        osd = {"name": pretty or "Linux", "version": "", "build": "", "kernel": platform.release()}
    else:
        hw["chip"] = platform.processor()
        hw["logical_cpus"] = os.cpu_count()
        osd = {"name": platform.system(), "version": platform.version(), "build": "", "kernel": platform.release()}
    env["hardware"], env["os"] = hw, osd
    pk = {}
    for p in PKGS:
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    env["packages"] = pk
    try:   # which OpenMP / BLAS the compiled packages load, and how many threads they use
        import numpy, sklearn  # noqa: F401
        from threadpoolctl import threadpool_info
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
        env["threadpools"] = [{k: d.get(k) for k in ("user_api", "internal_api", "prefix", "version", "num_threads")}
                              for d in threadpool_info()]
        env["openmp_threads"] = int(_openmp_effective_n_threads())
        try:
            env["numpy_blas"] = numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
        except Exception:
            pass
    except Exception as e:
        env["threadpools_error"] = repr(e)
    return env


# ------------------------------------------------------------------------------------------------- rendering
def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def hw_rows(env):
    hw = env.get("hardware", {}) if env else {}
    if not hw:
        return [("機型", PENDING), ("晶片／CPU", PENDING), ("RAM", PENDING), ("GPU", "未使用（純 CPU）")]
    model = hw.get("model_name") or ("Mac" if env["platform"] == "darwin" else "—")
    if hw.get("model_id"):
        model += f"（{hw['model_id']}）"
    cores = ""
    if hw.get("perf_cores") and hw.get("eff_cores"):
        cores = f"，{hw['perf_cores'] + hw['eff_cores']} 核心 CPU（{hw['perf_cores']} 效能 + {hw['eff_cores']} 節能）"
    elif hw.get("logical_cpus"):
        cores = f"，{hw['logical_cpus']} 核心"
    mem = hw.get("memory") or (f"{hw['memory_gb']} GB" if hw.get("memory_gb") else "—")
    gpu = (f"{hw.get('chip', '')} 內建 GPU；本方法未使用 GPU（純 CPU）" if env["platform"] == "darwin"
           else "未使用（純 CPU）")
    return [("機型", model), ("晶片／CPU", f"{hw.get('chip', '—')}（{env.get('arch', '')}）{cores}"),
            ("RAM", mem), ("GPU", gpu)]


def sw_rows(env):
    pin = {"numpy": "2.5.3", "pandas": "3.0.5", "scipy": "1.18.1", "scikit-learn": "1.9.1",
           "joblib": "1.6.0", "threadpoolctl": "3.7.0"}
    if not env:
        return ([("OS", PENDING), ("Python", "3.13（uv 管理的虛擬環境）")] +
                [(k, v) for k, v in pin.items() if k not in ("joblib", "threadpoolctl")] +
                [("joblib／threadpoolctl", "1.6.0／3.7.0"), ("OpenMP／BLAS", PENDING)])
    o = env.get("os", {})
    osv = " ".join(x for x in [o.get("name", ""), o.get("version", "")] if x)
    if o.get("build"):
        osv += f"（{o['build']}）"
    osv += f"，{env.get('arch', '')}"
    pk = env.get("packages", {})
    py = env["python"]
    if env.get("in_venv"):
        py += "（" + " ".join(env["uv"].split()[:2]) + " 建立的虛擬環境）" if env.get("uv") else "（虛擬環境）"
    rows = [("OS", osv), ("Python", py)]
    for k in ["numpy", "pandas", "scipy"]:
        rows.append((k, pk.get(k, "—")))
    rows.append(("scikit-learn", pk.get("scikit-learn", "—") + "（HistGradientBoostingClassifier、ExtraTreesClassifier）"))
    rows.append(("joblib／threadpoolctl", f"{pk.get('joblib', '—')}／{pk.get('threadpoolctl', '—')}"))
    omp = [t for t in env.get("threadpools", []) if t.get("user_api") == "openmp"]
    omp_s = (f"{omp[0].get('prefix')} {omp[0].get('version') or ''}".strip() + "（scikit-learn 內附）") if omp else "—"
    if env.get("openmp_threads"):
        omp_s += f"，{env['openmp_threads']} 執行緒"
    rows.append(("OpenMP／BLAS", f"{omp_s}／{env.get('numpy_blas', '—')}"))
    nb = [f"{k} {pk[k]}" for k in ["matplotlib", "nbconvert", "nbclient", "ipykernel", "jupyterlab"] if k in pk]
    if nb:
        rows.append(("notebooks／繪圖", "、".join(nb)))
    return rows


GROUPS = [("前處理", "convert → grid → features ×3 → rules", ["convert", "grid", "features", "features2", "features3", "rules"]),
          ("HGB base", "5 折 CV ＋ 測試集預測", ["base_cv", "base_test"]),
          ("HGB v2", "5 折 CV ＋ 測試集預測", ["v2_cv", "v2_test"]),
          ("HGB v2b", "5 折 CV ＋ 測試集預測", ["v2b_cv", "v2b_test"]),
          ("HGB v3", "5 折 CV ＋ 測試集預測", ["v3_cv", "v3_test"]),
          ("ExtraTrees", "5 折 CV ＋ 測試集預測、機率裁切", ["et1", "et1c"]),
          ("最終組裝", "融合＋後處理 → 對沖檔 → 與上傳檔比對", ["final", "hedge", "verify"])]


def _fmt_min(sec):
    return f"{sec / 60:.1f} 分"


def _fmt_total(sec):
    h, m = divmod(int(round(sec / 60)), 60)
    return f"{h} 小時 {m} 分" if h else f"{m} 分"


def time_rows(steps):
    if not steps:
        return [(g, d, PENDING, "") for g, d, _ in GROUPS] + [("合計", "", PENDING, "")]
    rows, total = [], 0.0
    for g, d, names in GROUPS:
        got = [steps[n] for n in names if n in steps]
        if not got:
            continue
        sec = sum(x["seconds"] for x in got); total += sec
        t = (" ＋ ".join(_fmt_min(x["seconds"]) for x in got[:2]) if g.startswith("HGB") and len(got) == 2
             else _fmt_min(sec))
        pk = max((x.get("peak_rss_gb") or 0) for x in got)
        rows.append((g, d, t, f"{pk:.1f} GB" if pk else "—"))
    rows.append(("合計", "", _fmt_total(total), ""))
    return rows


def verify_rows(v, env):
    if not v:
        return [("重現的 `submission_v12_et_blend.csv` 與上傳檔逐列比對", PENDING),
                ("重現的 `submission_v12_et_blend_hedge842normal.csv` 與上傳檔逐列比對", PENDING),
                ("OOF F1（依建築分組 5 折、門檻 0.5）", PENDING), ("執行日期與機器", PENDING)]
    rows = []
    for key, label in [("final", "submission_v12_et_blend.csv"), ("hedge", "submission_v12_et_blend_hedge842normal.csv")]:
        r = v.get(key)
        if not r:
            rows.append((f"重現的 `{label}` 與上傳檔逐列比對", "（沒有產生）"))
            continue
        res = f"{r['rows']:,} 列中 {r['rows_differ']:,} 列不同；陽性 {r['positives_reproduced']:,}／{r['positives_submitted']:,}"
        if r.get("byte_identical"):
            res += "；CSV 內容逐位元組相同"
        rows.append((f"重現的 `{label}` 與上傳檔逐列比對", res))
    if v.get("oof_f1"):
        rows.append(("OOF F1（依建築分組 5 折、門檻 0.5，`make_final.py` 輸出）", f"{v['oof_f1']}（提交時為 0.96624）"))
    hw = (env or {}).get("hardware", {})
    mach = hw.get("model_name") or "—"
    det = "，".join(x for x in [hw.get("chip"), hw.get("memory") or (f"{hw['memory_gb']} GB" if hw.get("memory_gb") else None)] if x)
    o = (env or {}).get("os", {})
    rows.append(("執行日期與機器", f"{v.get('date', '')}，{mach}" + (f"（{det}）" if det else "") +
                 (f"，{o.get('name', '')} {o.get('version', '')}".rstrip() if o else "")))
    return rows


def verify_note(v, env=None):
    if not v or not v.get("final"):
        return ""
    d, n = v["final"]["rows_differ"], v["final"]["rows"]
    if d == 0:
        return "兩個提交檔都與上傳到 Kaggle 的檔案完全相同。"
    mx = v["final"].get("max_abs_score_minus_thr_on_differing_rows")
    head = f"有 {d:,} 列不同（占 {d / n:.4%}）。"
    if v.get("check_strict_ok") is False:
        return head + "這次是用 `--no-strict` 執行（`--check` 發現套件版本或資料檔不同），差異可能來自這些不同。"
    if mx is not None and mx < 1e-4:
        return (head + f"這些列後處理後的機率與門檻 0.5 最多只差 {mx:.1e}，是數學函式庫最後幾位的捨入造成的邊界差異；"
                "資料、方法與設定完全相同。")
    if (env or {}).get("arch") in ("arm64", "aarch64"):
        return (head + "資料檔與套件版本已由 `--check` 確認相同；差異來自 CPU 的數學函式庫：numpy 的 `log1p` 在這台機器和產生上傳檔的"
                " x86-64（AVX-512）機器上最後一位偶有不同，讓 HGB 訓練出品質相同、預測略有不同的模型（說明見「確定性」）。")
    return head + "資料檔與套件版本已由 `--check` 確認相同；差異可能來自 CPU 的數學函式庫（說明見「確定性」）。"


def render(env=None, steps=None, verify=None):
    note = verify_note(verify, env)
    return {"HW": _table(["項目", "規格"], hw_rows(env)),
            "SW": _table(["項目", "版本"], sw_rows(env)),
            "TIME": _table(["步驟", "內容", "時間", "記憶體峰值"], time_rows(steps)),
            "VERIFY": _table(["檢查", "結果"], verify_rows(verify, env)) + (f"\n\n{note}" if note else "")}


# ---------------------------------------------------------------------------------------------- from logs/
def load_steps(cache):
    steps = {}
    for p in glob.glob(os.path.join(cache, ".done", "*.json")):
        d = json.load(open(p))
        steps[d["step"]] = d
    return steps


def write_all(env, steps, verify):
    """logs/run_report.md + logs/timings.csv."""
    os.makedirs(LOGS, exist_ok=True)
    b = render(env, steps, verify)
    with open(os.path.join(LOGS, "run_report.md"), "w", encoding="utf-8") as f:
        f.write("# 執行報告（run_all.py 自動產生）\n\n## 硬體規格\n" + b["HW"] + "\n\n## 軟體規格\n" + b["SW"] +
                "\n\n## 各步驟時間\n" + b["TIME"] + "\n\n## 重現驗證\n" + b["VERIFY"] + "\n")
    if steps:
        with open(os.path.join(LOGS, "timings.csv"), "w", encoding="utf-8") as f:
            f.write("step,seconds,peak_rss_gb,finished\n")
            for n, d in steps.items():
                f.write(f"{n},{d['seconds']:.1f},{d.get('peak_rss_gb') or ''},{d.get('finished', '')}\n")
    return b


if __name__ == "__main__":
    cache = os.path.abspath(os.environ.get("CACHE_DIR", os.path.join(ROOT, "cache")))
    lj = lambda n: json.load(open(os.path.join(LOGS, n))) if os.path.exists(os.path.join(LOGS, n)) else None
    write_all(lj("environment.json") or collect_env(), load_steps(cache), lj("verification.json"))
    print("wrote logs/run_report.md")
