"""Q11: does the embedding predict the conditional cost? For every (B, A) pair measured under kpg3 with B also played
alone, compare ln(mean K(B|A) / mean K(B)) (price map) with cosine(A, B) under Qwen3-Embedding-8B.
Noise floor: each pair's ln ratio has sampling variance ~ s^2 (1/n_A + 1/n_B), s = per-game sd of ln K (price map),
estimated here from the same games; the part of the spread above that floor is what any predictor could explain.
Writes data/emb_vs_k.json."""
import glob, json, math, os, statistics as st, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import kcalib  # noqa: E402

MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
Z = np.load(f'{ROOT}/data/emb_qwen3_8b.npz'); IX = {i: k for k, i in enumerate(Z['ids'])}
E = Z['emb'] / np.linalg.norm(Z['emb'], axis=1, keepdims=True)


def cells(d):
    o = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] == 'running': continue
        o.setdefault((x['target'], x['context']), []).append(math.log(kcalib.rescore(x, MAP)))
    return o


pairs, resid = [], []
for d in ('novelty', 'bench_kpg3', 'heldout_kpg3'):
    C = cells(d)
    for v in C.values():
        if len(v) > 1: m = st.mean(v); resid += [(x - m) ** 2 * len(v) / (len(v) - 1) for x in v]
    for (b, a), v in C.items():
        if a is None or (b, None) not in C or b not in IX or a not in IX: continue
        u = C[(b, None)]
        lr = math.log(st.mean(map(math.exp, v)) / st.mean(map(math.exp, u)))
        pairs.append({'set': d, 'B': b, 'A': a, 'ln_ratio': round(lr, 4), 'cos': round(float(E[IX[a]] @ E[IX[b]]), 4), 'nA': len(v), 'nB': len(u)})
s2 = st.mean(resid)
y = np.array([p['ln_ratio'] for p in pairs]); x = np.array([p['cos'] for p in pairs])
floor = float(np.mean([s2 * (1 / p['nA'] + 1 / p['nB']) for p in pairs]))
rank = lambda a: np.argsort(np.argsort(a))  # noqa: E731
out = {'pairs': len(pairs), 'per_game_sd': round(math.sqrt(s2), 3), 'var_ln_ratio': round(float(y.var(ddof=1)), 4),
       'noise_floor_var': round(floor, 4), 'pearson': round(float(np.corrcoef(x, y)[0, 1]), 3),
       'spearman': round(float(np.corrcoef(rank(x), rank(y))[0, 1]), 3),
       'slope_per_0.1cos': round(float(np.polyfit(x, y, 1)[0] * 0.1), 3), 'rows': pairs}
# bootstrap over pairs for the correlation
rng = np.random.default_rng(0); bs = []
for _ in range(2000):
    i = rng.integers(0, len(pairs), len(pairs)); bs.append(np.corrcoef(x[i], y[i])[0, 1])
out['pearson_lo'], out['pearson_hi'] = [round(float(q), 3) for q in np.percentile(bs, [2.5, 97.5])]
# share of the spread above the noise floor that cosine explains
r2 = out['pearson'] ** 2 * out['var_ln_ratio']
out['explainable_var'] = round(max(out['var_ln_ratio'] - floor, 0), 4); out['cos_explained_var'] = round(r2, 4)
json.dump(out, open(f'{ROOT}/data/emb_vs_k.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
for d in ('novelty', 'bench_kpg3', 'heldout_kpg3'):
    r = [p for p in pairs if p['set'] == d]
    if len(r) > 2: print(d, len(r), round(float(np.corrcoef([p['cos'] for p in r], [p['ln_ratio'] for p in r])[0, 1]), 3))
