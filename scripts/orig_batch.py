"""Run the original Priced Guidance scaffold on Carbon over a whole target pack.
Usage: orig_batch.py PACK SEED WORKERS [--wait LOG ...] [--essence] [--restart-failed [EPOCH]] [--targets ID,ID]

For each target of PACK: start a directional run (scripts/orig_carbon.sh), resume it from its checkpoint when it
stops with a resumable error (up to 3 times), and record the outcome in runs/orig_carbon/index_<PACK>_s<SEED>.jsonl.
With --essence, a second pass promotes every directional pass to the Essence judge (idea-arena resume
--promote-judge essence), as the paper does. --wait LOG... waits until each log contains "ALL DONE" first.
To add workers without breaking games: stop only the orig_batch process (its scaffold children finish their games)
and start a new one; it waits for any live run instead of resuming it.
--restart-failed ignores runs that did not complete before this start (an error, or a refused resume left "running"), so their targets start fresh (a resume is
refused once the scaffold source changes; 2026-11-29: the JSON-mode fix for MALFORMED_FUNCTION_CALL).
Run state is read from each run directory's manifest (target_id, seed, active_stage) and status.json."""
import glob, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = f'{ROOT}/runs/orig_carbon'
sys.path.insert(0, f'{ROOT}/scripts')
import papers  # noqa: E402

pack, seed, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
waits = sys.argv[sys.argv.index('--wait') + 1:] if '--wait' in sys.argv else []
waits = [w for w in waits if not w.startswith('--')]  # --wait goes last
essence = '--essence' in sys.argv
RESTART = None
if '--restart-failed' in sys.argv:  # optional epoch after the flag: keep that earlier restart's cut, so its in-flight runs resume
    nxt = sys.argv[sys.argv.index('--restart-failed') + 1:][:1]
    RESTART = float(nxt[0]) if nxt and nxt[0].replace('.', '').isdigit() else time.time()
INDEX = f'{RUNS}/index_{pack}_s{seed}.jsonl'
lock = threading.Lock()


def log(rec):
    rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%S'), **rec}
    with lock:
        open(INDEX, 'a').write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)


def runs_of(target, stage):
    out = []
    for m in glob.glob(f'{RUNS}/*/manifest.json'):
        try:
            man = json.load(open(m)); st = json.load(open(m.replace('manifest.json', 'status.json')))
        except Exception:  # noqa: BLE001 - a run directory being written
            continue
        if RESTART and st.get('status') != 'completed' and st.get('updated_at', 0) < RESTART:
            continue
        if man.get('target_id') == target and man.get('seed') == seed and man.get('active_stage') == stage:
            out.append((st.get('updated_at', 0), os.path.dirname(m), st))
    return sorted(out)


def score(d):
    try:
        return json.load(open(f'{d}/score.json'))
    except Exception:  # noqa: BLE001
        return {}


def sh(args, tag):
    with open(f'{ROOT}/logs/orig_{pack}_{tag}.log', 'a') as f:
        subprocess.run(['nice', '-n', '19', 'bash', f'{ROOT}/scripts/orig_carbon.sh', *args], stdout=f, stderr=subprocess.STDOUT)


def live(target, stage):
    """The latest run is still being written by another process (an earlier orig_batch left running on restart)."""
    rs = runs_of(target, stage)
    return bool(rs) and rs[-1][2].get('status') != 'completed' and time.time() - rs[-1][2].get('updated_at', 0) < 600


def one(target, stage='directional'):
    while live(target, stage):  # never resume a run another process is still playing; wait for it to end
        time.sleep(60)
    for attempt in range(4):
        rs = runs_of(target, stage)
        if rs and rs[-1][2].get('status') == 'completed':
            d = rs[-1][1]; s = score(d)
            log({'target': target, 'stage': stage, 'status': s.get('status'), 'K': s.get('K'), 'run': os.path.basename(d),
                 'questions': s.get('questions'), 'attempts': attempt})
            return
        if rs and rs[-1][2].get('resumable'):
            sh(['resume', rs[-1][1]], target)
        elif stage == 'directional' and not rs:
            sh([pack, target, str(seed)], target)
        else:
            break
    rs = runs_of(target, stage)
    log({'target': target, 'stage': stage, 'status': 'gave_up', 'run': os.path.basename(rs[-1][1]) if rs else None,
         'last_error': rs[-1][2].get('error_code') if rs else None})


def promote(target):
    if runs_of(target, 'essence'):
        return one(target, 'essence')
    rs = [r for r in runs_of(target, 'directional') if r[2].get('status') == 'completed' and score(r[1]).get('status') == 'pass']
    if not rs:
        return
    sh(['promote', rs[-1][1]], target)
    one(target, 'essence')


while waits and not all('ALL DONE' in open(w).read() for w in waits):
    time.sleep(300)
targets = [p['id'] for p in papers.load() if p['pack'] == pack]
if '--targets' in sys.argv:  # only these ids (comma-separated), e.g. games whose checkpoint broke
    only = sys.argv[sys.argv.index('--targets') + 1].split(','); targets = [t for t in targets if t in only]
busy = [t for t in targets if live(t, 'directional')]
targets = [t for t in targets if t not in busy] + busy   # games still played by an earlier process go last
print(f'{len(targets)} targets in {pack}, seed {seed}, {workers} workers, {len(busy)} live elsewhere', flush=True)
with ThreadPoolExecutor(workers) as ex:
    list(ex.map(one, targets))
if essence:
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(promote, targets))
print('ORIG BATCH DONE', flush=True)
