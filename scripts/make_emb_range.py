"""Q11b spec: 8 targets B, each with 5 earlier papers A spread over the embedding range (cosine ranks 1, 3, 10, 30 and
one from the farthest 10%), plus B alone; seeds 1-3. Held-out papers are excluded as B and as A; B also excludes the bench
and novelty targets. Writes specs/emb_range.json and specs/emb_range_cells.json (cosines)."""
import json, os, random
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = lambda f: json.load(open(f'{ROOT}/specs/{f}'))  # noqa: E731
held = {j['target'] for j in S('heldout.json')} | {j['context'] for j in S('heldout.json') if j['context']}
used = {j['target'] for j in S('bench.json')} | set(S('novelty_groups.json'))
Z = np.load(f'{ROOT}/data/emb_qwen3_8b.npz'); ids = [str(i) for i in Z['ids']]
E = Z['emb'] / np.linalg.norm(Z['emb'], axis=1, keepdims=True)
rng = random.Random(0)
late = [b for b in ids[len(ids) * 2 // 3:] if b not in held | used]
spec, cells = [], {}
for b in sorted(rng.sample(late, 8)):
    prior = [a for a in ids if a < b and a not in held]
    cos = {a: float(E[ids.index(a)] @ E[ids.index(b)]) for a in prior}
    order = sorted(prior, key=cos.get, reverse=True)
    far = order[-max(1, len(order) // 10):]
    pick = [order[0], order[2], order[9], order[29], rng.choice(far)]
    cells[b] = {a: round(cos[a], 3) for a in pick}
    for s in (1, 2, 3):
        spec.append({'target': b, 'context': None, 'seed': s})
        spec += [{'target': b, 'context': a, 'seed': s} for a in pick]
json.dump(spec, open(f'{ROOT}/specs/emb_range.json', 'w'), indent=1)
json.dump(cells, open(f'{ROOT}/specs/emb_range_cells.json', 'w'), indent=1)
print(len(spec)); [print(b, c) for b, c in cells.items()]
