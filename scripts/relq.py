"""Q12, relation-only screen.

For every paper B of the 127 and each earlier paper A among its 10 nearest by Qwen3-Embedding-8B cosine, plus every
earlier in-corpus paper B cites (Semantic Scholar, data/s2_refs.json), the guide answers only the kpg3 turn-1 relation
question: which of the five fixed categories (kpg3.REL) is true of B's central contribution relative to A. No game is
played and no generator is involved: the guide sees B's gold summary and A's summary, and nothing else.

Usage: relq.py build                 -> specs/relq.json (pairs with cosine, cosine rank and cited flag)
       relq.py run [--workers N] [--seeds 1,2]  -> runs/relq/<B>__<A>__s<seed>.json (skips finished files)
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
SPEC, OUT = f'{ROOT}/specs/relq.json', f'{ROOT}/runs/relq'
K_NEAR = 10

SYS = """You know the TARGET paper B; its gold summary is below. You will see a second paper, A. Decide which ONE of \
five fixed categories is true of the target's CENTRAL contribution relative to A. Be strict: a category holds only if \
the whole statement is true. Most papers are unrelated to any given paper, so do not assume a link.

TARGET GOLD SUMMARY:
{gold}"""


def build():
    import numpy as np
    import papers
    Z = np.load(f'{ROOT}/data/emb_qwen3_8b.npz'); ids = [str(i) for i in Z['ids']]
    E = Z['emb'] / np.linalg.norm(Z['emb'], axis=1, keepdims=True)
    have = {p['id'] for p in papers.load()}
    R = json.load(open(f'{ROOT}/data/s2_refs.json'))
    cites = {}
    for r in R:
        b = (r.get('externalIds') or {}).get('ArXiv')
        cites[b] = {(x.get('externalIds') or {}).get('ArXiv') for x in (r.get('references') or []) if x}
    spec = []
    for b in ids:
        if b not in have: continue
        prior = [a for a in ids if a < b and a in have]
        if not prior: continue
        cos = {a: float(E[ids.index(a)] @ E[ids.index(b)]) for a in prior}
        order = sorted(prior, key=cos.get, reverse=True)
        rank = {a: i + 1 for i, a in enumerate(order)}
        pick = set(order[:K_NEAR]) | {a for a in prior if a in cites.get(b, set())}
        for a in sorted(pick, key=rank.get):
            spec.append({'B': b, 'A': a, 'cos': round(cos[a], 4), 'cos_rank': rank[a], 'n_prior': len(prior),
                         'cited': a in cites.get(b, set())})
    json.dump(spec, open(SPEC, 'w'), indent=1)
    print(len(spec), 'pairs,', sum(p['cited'] for p in spec), 'cited,', len({p['B'] for p in spec}), 'targets')


def run(workers, seeds):
    import papers
    from kpg import carbon, GUIDE_EFFORT
    from kpg3 import REL
    P = {p['id']: p for p in papers.load()}
    schema = {'type': 'object', 'additionalProperties': False,
              'properties': {'reason': {'type': 'string', 'description': 'One or two sentences.'},
                             'category': {'type': 'integer', 'description': 'The true category, 1-5.'}},
              'required': ['reason', 'category']}
    rel = '\n'.join(f'  {i+1}. {r}' for i, r in enumerate(REL))
    os.makedirs(OUT, exist_ok=True)
    lock = threading.Lock(); done = [0]
    jobs = [(p, s) for s in seeds for p in json.load(open(SPEC))]

    def one(job):
        p, s = job
        f = f"{OUT}/{p['B']}__{p['A']}__s{s}.json"
        if os.path.exists(f): return
        stats = {}
        user = (f"[seed {s}] PAPER A:\n{papers.flat(P[p['A']]['summary'])}\n\nHow does the target paper B relate to "
                f"paper A? Categories:\n{rel}\n\nPick the category that is true of the target's central contribution.")
        t0 = time.time()
        try:
            o = carbon(SYS.format(gold=papers.flat(P[p['B']]['summary'])), user, schema, 'relation', effort=GUIDE_EFFORT,
                       stats=stats, check=lambda o: 1 <= int(o.get('category', 0)) <= len(REL))
        except Exception as e:  # noqa: BLE001
            with lock: print('ERROR', p['B'], p['A'], s, repr(e)[:300], flush=True)
            return
        rec = {**p, 'seed': s, 'category': int(o['category']), 'reason': o['reason'], 'effort': GUIDE_EFFORT,
               'latency_s': round(time.time() - t0, 1), 'stats': stats}
        tmp = f + '.tmp'; json.dump(rec, open(tmp, 'w'), indent=1); os.replace(tmp, f)
        with lock:
            done[0] += 1
            if done[0] % 50 == 0: print(time.strftime('%H:%M'), done[0], 'of', len(jobs), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build()
    else:
        w = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 30
        sd = [int(x) for x in sys.argv[sys.argv.index('--seeds') + 1].split(',')] if '--seeds' in sys.argv else [1, 2]
        run(w, sd)
