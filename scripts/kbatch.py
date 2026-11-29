"""Run a list of kpg runs with bounded concurrency; skip runs whose output already finished.
Usage: kbatch.py SPEC.json OUTDIR [--workers N] [--protocol kpg|kpg2|kpg3|kpg4] [--max-turns N] [--resume]
--resume: continue every game that was cut at a lower turn cap (status failed) or stopped mid-game (status running, its
process killed; the record holds whole turns only) up to --max-turns, in place, and start every game with no record; the
old record is kept beside it as <file>.t<turns> (not *.json, so the comparison scripts skip it).
SPEC.json: list of {"target": id, "context": id|null, "seed": int}
"""
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json, os, shutil, sys, threading, traceback
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ROOT + "/scripts")
import kpg, kpg2, kpg3, kpg4, guide_batch  # noqa: E402

spec, outdir = sys.argv[1], sys.argv[2]
proto = sys.argv[sys.argv.index("--protocol") + 1] if "--protocol" in sys.argv else "kpg"
RUN = {"kpg": kpg.run, "kpg2": kpg2.run, "kpg3": kpg3.run, "kpg4": kpg4.run}[proto]
max_turns = int(sys.argv[sys.argv.index("--max-turns") + 1]) if "--max-turns" in sys.argv else 25
resume = "--resume" in sys.argv
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
os.makedirs(outdir, exist_ok=True)
jobs = json.load(open(spec))
lock = threading.Lock()


def path(j):
    return f"{outdir}/{j['target']}__{j['context'] or 'none'}__s{j['seed']}.json"


def one(j):
    p = path(j)
    old = json.load(open(p)) if os.path.exists(p) else None
    st = (old or {}).get("status")
    if resume and old is not None:
        if os.path.islink(p) or st not in ("failed", "running") or len(old["turns"]) >= max_turns:
            return
        shutil.copy(p, f"{p[:-5]}.t{len(old['turns'])}")
    elif st in ("passed", "failed"):
        return
    guide_batch.enter(j["target"])
    try:
        r = RUN(j["target"], j["context"], j["seed"], p, max_turns, resume=old) if resume and old is not None else RUN(j["target"], j["context"], j["seed"], p, max_turns)
        with lock:
            print(json.dumps({k: r[k] for k in ("target", "context", "seed", "status", "K")}), r["stats"], flush=True)
    except Exception:  # noqa: BLE001
        with lock:
            print("ERROR", j, traceback.format_exc()[-800:], flush=True)
    finally:
        guide_batch.leave(j["target"])


with ThreadPoolExecutor(workers) as ex:
    list(ex.map(one, jobs))
print("ALL DONE", flush=True)
