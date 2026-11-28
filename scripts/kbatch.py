"""Run a list of kpg runs with bounded concurrency; skip runs whose output already finished.
Usage: kbatch.py SPEC.json OUTDIR [--workers N] [--protocol kpg|kpg2|kpg3|kpg4]
SPEC.json: list of {"target": id, "context": id|null, "seed": int}
"""
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, os, sys, threading, traceback
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ROOT + "/scripts")
import kpg, kpg2, kpg3, kpg4  # noqa: E402

spec, outdir = sys.argv[1], sys.argv[2]
proto = sys.argv[sys.argv.index("--protocol") + 1] if "--protocol" in sys.argv else "kpg"
RUN = {"kpg": kpg.run, "kpg2": kpg2.run, "kpg3": kpg3.run, "kpg4": kpg4.run}[proto]
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
os.makedirs(outdir, exist_ok=True)
jobs = json.load(open(spec))
lock = threading.Lock()


def path(j):
    return f"{outdir}/{j['target']}__{j['context'] or 'none'}__s{j['seed']}.json"


def one(j):
    p = path(j)
    if os.path.exists(p) and json.load(open(p)).get("status") in ("passed", "failed"):
        return
    try:
        r = RUN(j["target"], j["context"], j["seed"], p)
        with lock:
            print(json.dumps({k: r[k] for k in ("target", "context", "seed", "status", "K")}), r["stats"], flush=True)
    except Exception:  # noqa: BLE001
        with lock:
            print("ERROR", j, traceback.format_exc()[-800:], flush=True)


with ThreadPoolExecutor(workers) as ex:
    list(ex.map(one, jobs))
print("ALL DONE", flush=True)
