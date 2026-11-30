"""Q9 novelty test: does min_A K(B|A)/K(B) separate follow-up papers from control papers, and does it pick the cited paper?

Follow-ups cite and build on one earlier paper; controls (group "novel") have no such paper among their candidates.
Each B has 3-4 candidates A (its nearest papers by embedding, plus the cited one for follow-ups).
Novelty(B) = min over A of mean K(B|A) / mean K(B), price map. The embedding baseline is 1 - max cos(A, B).
AUC = P(novelty of a control > novelty of a follow-up); 2,000 bootstrap draws over seeds within each (B, A) cell.
Also the guide's turn-1 relation category (kpg3) as a novelty score: min over candidates of the mean category.
Writes data/novelty.json.
"""
import glob, json, os, random, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import kcalib  # noqa: E402

MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
GRP = json.load(open(f'{ROOT}/specs/novelty_groups.json'))


def load(d):  # same rule as site_data._load: every finished record
    o = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] != 'running': o.setdefault((x['target'], x['context']), {})[x['seed']] = x
    return o


NV = load('novelty')
KV = {c: [kcalib.rescore(x, MAP) for x in v.values()] for c, v in NV.items()}  # price each game once


def auc(ctrl, fol):
    return st.mean(1.0 if c > f else 0.5 if c == f else 0.0 for c in ctrl for f in fol)


def table(pick):
    """pick(cell seeds dict) -> list of K values used for that cell."""
    rows = {}
    for b, g in GRP.items():
        kb = pick(KV.get((b, None), []))
        if not kb: continue
        rs = {a: st.mean(pick(KV[(b, a)])) / st.mean(kb) for a in g['candidates'] if KV.get((b, a))}
        if len(rs) < len(g['candidates']): continue
        rows[b] = rs
    return rows


rows = table(lambda v: v)
out = {'papers': {}}
for b, rs in rows.items():
    g = GRP[b]; a_min = min(rs, key=rs.get); a_cos = max(g['cos'], key=g['cos'].get)
    out['papers'][b] = {'group': g['group'], 'cited': g['cited'], 'ratios': {a: round(r, 3) for a, r in rs.items()},
                        'novelty': round(rs[a_min], 3), 'argmin': a_min, 'emb_novelty': round(1 - g['cos'][a_cos], 3), 'emb_argmax': a_cos,
                        'seeds_alone': len(NV[(b, None)]), 'seeds_ctx': {a: len(NV[(b, a)]) for a in rs}}
P = out['papers']
fol = [b for b in P if P[b]['group'] == 'followup']; ctl = [b for b in P if P[b]['group'] != 'followup']
for key in ('novelty', 'emb_novelty'):
    out[key] = {'followup': [P[b][key] for b in fol], 'control': [P[b][key] for b in ctl],
                'auc': round(auc([P[b][key] for b in ctl], [P[b][key] for b in fol]), 3)}
out['cited_is_argmin'] = sum(P[b]['argmin'] == P[b]['cited'] for b in fol)
out['cited_is_emb_argmax'] = sum(P[b]['emb_argmax'] == P[b]['cited'] for b in fol)
out['followups'] = len(fol); out['controls'] = len(ctl)
# bootstrap seeds within cells for the K-based AUC
rng = random.Random(0); draws = []
for _ in range(2000):
    r = table(lambda v: [rng.choice(v) for _ in v])
    nov = {b: min(rs.values()) for b, rs in r.items()}
    draws.append(auc([nov[b] for b in ctl if b in nov], [nov[b] for b in fol if b in nov]))
draws.sort()
out['novelty']['auc_lo'], out['novelty']['auc_hi'] = round(draws[50], 3), round(draws[1949], 3)
# the guide's turn-1 relation answer (kpg3: 1 = A itself ... 5 = unrelated; at 4-5 A is dropped from the prompt)
REL = {c: [x['relation'] for x in v.values() if x.get('relation')] for c, v in NV.items() if c[1] is not None}
out['context_dropped'] = [sum(x.get('context_dropped', False) for c, v in NV.items() if c[1] is not None for x in v.values()),
                          sum(1 for c, v in NV.items() if c[1] is not None for x in v.values())]
for b in P:
    r = {a: st.mean(REL[(b, a)]) for a in P[b]['ratios'] if REL.get((b, a))}
    P[b]['relation'] = {a: round(v, 2) for a, v in r.items()}; P[b]['rel_novelty'] = round(min(r.values()), 2)
out['rel_novelty'] = {'followup': [P[b]['rel_novelty'] for b in fol], 'control': [P[b]['rel_novelty'] for b in ctl],
                      'auc': round(auc([P[b]['rel_novelty'] for b in ctl], [P[b]['rel_novelty'] for b in fol]), 3)}
out['cited_is_rel_argmin'] = sum(min(P[b]['relation'].values()) == P[b]['relation'].get(P[b]['cited']) and
                                 sum(v == min(P[b]['relation'].values()) for v in P[b]['relation'].values()) == 1 for b in fol)
json.dump(out, open(f'{ROOT}/data/novelty.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'papers'}, indent=1))
for b in P: print(b, P[b]['group'][:3], P[b]['novelty'], P[b]['argmin'] == P[b]['cited'], P[b]['emb_novelty'], P[b]['ratios'], P[b]['seeds_alone'], P[b]['seeds_ctx'])
