"""Q8: does sharing guide calls across same-target games change K? Batched games (runs/bench_kpg3_gb, seeds 13-14)
against unbatched games of the same 16 bench tuples (runs/bench_kpg3, seeds 3-12). Per tuple: ln(mean K batched /
mean K unbatched); the estimate is the mean over tuples, with a bootstrap over tuples and seeds. Writes data/batch_equiv.json."""
import glob, json, math, os, random, statistics as st, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import kcalib  # noqa: E402
MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
SPEC = {(j['target'], j['context']) for j in json.load(open(f'{ROOT}/specs/bench.json'))}


def load(d, seeds):
    o = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] == 'running' or (x['target'], x['context']) not in SPEC or x['seed'] not in seeds: continue
        o.setdefault((x['target'], x['context']), []).append(x)
    return o


B, U = load('bench_kpg3_gb', {13, 14}), load('bench_kpg3', set(range(3, 13)))
keys = sorted((k for k in B if k in U), key=str)
out = {'tuples': len(keys), 'games_batched': sum(len(B[k]) for k in keys), 'games_unbatched': sum(len(U[k]) for k in keys)}
rng = random.Random(0)
for nm, m in (('stated', kcalib.ID), ('mapped', MAP)):
    K = lambda xs: [kcalib.rescore(x, m) for x in xs]  # noqa: E731
    d = [math.log(st.mean(K(B[k])) / st.mean(K(U[k]))) for k in keys]
    bs = []
    for _ in range(2000):
        ks = [rng.choice(keys) for _ in keys]
        bs.append(st.mean(math.log(st.mean(rng.choices(K(B[k]), k=len(B[k]))) / st.mean(rng.choices(K(U[k]), k=len(U[k])))) for k in ks))
    bs.sort()
    out[nm] = {'ratio': round(math.exp(st.mean(d)), 3), 'lo': round(math.exp(bs[50]), 3), 'hi': round(math.exp(bs[1949]), 3)}
for nm, xs in (('batched', [x for k in keys for x in B[k]]), ('unbatched', [x for k in keys for x in U[k]])):
    out[nm] = {'pass': round(st.mean(x['status'] == 'passed' for x in xs), 3), 'calls': round(st.mean(x['stats'].get('calls', 0) for x in xs), 1),
               'turns': round(st.mean(len(x.get('turns') or x.get('history') or []) for x in xs), 1)}
json.dump(out, open(f'{ROOT}/data/batch_equiv.json', 'w'), indent=1)
print(json.dumps(out))
