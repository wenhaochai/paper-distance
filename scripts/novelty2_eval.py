"""Q9b analysis: novelty with fresh seeds (specs/novelty2.json, seeds 3-6), pre-registered in docs/PLAN.md (2026-11-30 08:5x).

Cells: per follow-up B, alone + cited + best other candidate; per control B, alone + best candidate (picked from Q9 seeds 1-2).
K is the price-map rescore of each finished game (kcalib.rescore, MAP as in novelty_eval.py). A failed game (no accept
within 40 turns) counts with its partial K over the 40 turns, the same rule as novelty_eval.py (a lower bound on its cost).
Readouts:
 1. Primary: AUC on seeds 3-6 only of novelty(B) = min over Q9b context cells of mean K(B|A) / mean K(B);
    rule: >= 0.8 hypothesis holds (Q9 null was noise), < 0.7 falsified, between inconclusive. 2,000-draw bootstrap over
    seeds within cells.
 2. Per cell ratio, seeds 1-2 vs 3-6.
 3. Per follow-up, cited vs best other at seeds 1-6: ln mean K(cited) - ln mean K(other) with a bootstrap CI.
 4. Relation: per B, min over candidates of the mean turn-1 relation category (seeds 1-6 pooled); AUC; context_dropped share.
 5. Split-half: ln ratio per cell from seeds 3-4 vs 5-6 (each with its own alone games); Pearson over cells.
Writes data/novelty2.json.
"""
import glob, json, math, os, random, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import kcalib  # noqa: E402

# same as novelty_eval.py (copied: importing it would rewrite data/novelty.json with seeds 3-6 included)
MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
GRP = json.load(open(f'{ROOT}/specs/novelty_groups.json'))


def load(d):  # same rule as site_data._load: every finished record
    o = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] != 'running': o.setdefault((x['target'], x['context']), {})[x['seed']] = x
    return o


def auc(ctrl, fol):
    return st.mean(1.0 if c > f else 0.5 if c == f else 0.0 for c in ctrl for f in fol)


NV = load('novelty')

S12, S36 = (1, 2), (3, 4, 5, 6)
SPEC = json.load(open(f'{ROOT}/specs/novelty2.json'))
CELLS = sorted({(j['target'], j['context']) for j in SPEC if j['context']})
TARGETS = sorted({b for b, _ in CELLS})
KS = {c: {s: kcalib.rescore(x, MAP) for s, x in v.items()} for c, v in NV.items()}  # cell -> seed -> K
FAIL = {c: {s: x['status'] != 'passed' for s, x in v.items()} for c, v in NV.items()}


def kind(b, a):
    g = GRP[b]
    return 'control_best' if g['group'] != 'followup' else 'cited' if a == g['cited'] else 'best_other'


def ks(c, seeds, drop_failed=False):
    return [k for s, k in KS.get(c, {}).items() if s in seeds and not (drop_failed and FAIL[c][s])]


def ratio(b, a, seeds, **kw):
    num, den = ks((b, a), seeds, **kw), ks((b, None), seeds, **kw)
    return st.mean(num) / st.mean(den) if num and den else None


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    sxy = sum((u - mx) * (v - my) for u, v in zip(x, y))
    return sxy / math.sqrt(sum((u - mx) ** 2 for u in x) * sum((v - my) ** 2 for v in y))


fol = [b for b in TARGETS if GRP[b]['group'] == 'followup']; ctl = [b for b in TARGETS if b not in fol]
for b, a in CELLS + [(b, None) for b in TARGETS]:
    assert sorted(s for s in KS[(b, a)] if s >= 3) == list(S36), (b, a, sorted(KS[(b, a)]))
out = {'map': MAP, 'failed_rule': 'failed games (no accept in 40 turns) count with their partial K over 40 turns, as in novelty_eval.py',
       'games_s36': len(CELLS + TARGETS) * 4,
       'failed_s36': sum(FAIL[c][s] for c in CELLS + [(b, None) for b in TARGETS] for s in S36)}

# picks check: the Q9b cells are the Q9 argmin (controls) and the non-cited argmin (follow-ups) at seeds 1-2
Q9 = json.load(open(f'{ROOT}/data/novelty.json'))['papers']
for b in TARGETS:
    r = {a: v for a, v in Q9[b]['ratios'].items() if a != GRP[b]['cited']}
    assert min(r, key=r.get) in {a for bb, a in CELLS if bb == b}, b

# 1. primary: fresh seeds only
def novelty(seeds, pick=None, **kw):
    nov = {}
    for b in TARGETS:
        rs = {a: ratio(b, a, seeds, **kw) if pick is None else pick(b, a) for bb, a in CELLS if bb == b}
        rs = [r for r in rs.values() if r is not None]  # None: a cell with no game left (drop_failed only)
        if rs: nov[b] = min(rs)
    return nov


def primary(nov):
    return auc([nov[b] for b in ctl if b in nov], [nov[b] for b in fol if b in nov])


nov36 = novelty(S36)
rng = random.Random(0); draws = []
for _ in range(2000):
    smp = {c: [rng.choice(ks(c, S36)) for _ in S36] for c in CELLS + [(b, None) for b in TARGETS]}
    draws.append(primary(novelty(S36, pick=lambda b, a: st.mean(smp[(b, a)]) / st.mean(smp[(b, None)]))))
draws.sort()
a36 = primary(nov36)
out['primary'] = {'auc': round(a36, 3), 'auc_lo': round(draws[50], 3), 'auc_hi': round(draws[1949], 3),
                  'p_boot_ge_0.8': round(sum(d >= 0.8 for d in draws) / 2000, 3), 'p_boot_lt_0.7': round(sum(d < 0.7 for d in draws) / 2000, 3),
                  'verdict': 'holds' if a36 >= 0.8 else 'falsified' if a36 < 0.7 else 'inconclusive',
                  'followup': {b: round(nov36[b], 3) for b in fol}, 'control': {b: round(nov36[b], 3) for b in ctl},
                  'auc_drop_failed': round(primary(novelty(S36, drop_failed=True)), 3),
                  'drop_failed_papers_left': len(novelty(S36, drop_failed=True)),
                  'auc_s12_same_cells': round(primary(novelty(S12)), 3),
                  'auc_s16_same_cells': round(primary(novelty(S12 + S36)), 3)}

# structure check: a follow-up takes the min of 2 cells, a control has 1, so exchangeable noise alone gives AUC 2/3.
# (a) one cell per side: cited only, best other only; (b) null: every cell's ln ratio drawn from the 18 observed ones
one = lambda k: auc([nov36[b] for b in ctl], [ratio(b, a, S36) for b, a in CELLS if b in fol and kind(b, a) == k])
out['primary']['auc_cited_only'] = round(one('cited'), 3); out['primary']['auc_other_only'] = round(one('best_other'), 3)
pool = [math.log(ratio(b, a, S36)) for b, a in CELLS]; nul = []
for _ in range(20000):
    nul.append(auc([rng.choice(pool) for _ in ctl], [min(rng.choice(pool), rng.choice(pool)) for _ in fol]))
out['primary']['null_auc_mean'] = round(st.mean(nul), 3)
out['primary']['null_p_ge_obs'] = round(sum(v >= a36 - 1e-9 for v in nul) / len(nul), 3)

# 2 and 3. per cell, per seed set; cited vs best other at 6 seeds
S16 = S12 + S36
cells = {}
for b, a in CELLS:
    cells[f'{b}|{a}'] = {'target': b, 'context': a, 'kind': kind(b, a),
                         **{f'ratio_{n}': round(ratio(b, a, s), 3) for n, s in (('s12', S12), ('s36', S36), ('s16', S16))},
                         'rel_s16': round(st.mean(x['relation'] for x in NV[(b, a)].values()), 2),
                         'dropped_s16': [sum(bool(x.get('context_dropped')) for x in NV[(b, a)].values()), len(NV[(b, a)])],
                         'failed_ctx': [sum(FAIL[(b, a)].get(s, False) for s in S12), sum(FAIL[(b, a)].get(s, False) for s in S36)],
                         'failed_alone': [sum(FAIL[(b, None)].get(s, False) for s in S12), sum(FAIL[(b, None)].get(s, False) for s in S36)]}
out['cells'] = cells
lr = lambda c, n: [math.log(cells[k][f'ratio_{n}']) for k in cells if cells[k]['kind'] == c]
out['readout2'] = {c: {'mean_ln_s12': round(st.mean(lr(c, 's12')), 3), 'mean_ln_s36': round(st.mean(lr(c, 's36')), 3),
                       'n_moved_toward_1': sum(abs(math.log(cells[k]['ratio_s36'])) < abs(math.log(cells[k]['ratio_s12']))
                                               for k in cells if cells[k]['kind'] == c),
                       'n': sum(cells[k]['kind'] == c for k in cells)} for c in ('cited', 'best_other', 'control_best')}
r3 = {}
for b in fol:
    ac = GRP[b]['cited']; ao = next(a for bb, a in CELLS if bb == b and a != ac)
    kc, ko = ks((b, ac), S16), ks((b, ao), S16)
    d = math.log(st.mean(kc)) - math.log(st.mean(ko))
    bs = sorted(math.log(st.mean(rng.choices(kc, k=len(kc)))) - math.log(st.mean(rng.choices(ko, k=len(ko)))) for _ in range(2000))
    r3[b] = {'cited': ac, 'other': ao, 'ratio_cited': round(ratio(b, ac, S16), 3), 'ratio_other': round(ratio(b, ao, S16), 3),
             'dln': round(d, 3), 'lo': round(bs[50], 3), 'hi': round(bs[1949], 3), 'n': [len(kc), len(ko)]}
out['readout3'] = r3

# 4. relation (1 = A itself ... 5 = unrelated; kpg3 drops A from the prompt at 4-5)
REL = {c: [x['relation'] for x in v.values() if x.get('relation')] for c, v in NV.items() if c[1] is not None}
rel = {}
for b in TARGETS:
    r = {a: st.mean(REL[(b, a)]) for a in GRP[b]['candidates'] if REL.get((b, a))}
    rel[b] = {'per_candidate': {a: round(v, 2) for a, v in r.items()}, 'n': {a: len(REL[(b, a)]) for a in r}, 'min': round(min(r.values()), 2)}
out['readout4'] = {'papers': rel, 'followup': [rel[b]['min'] for b in fol], 'control': [rel[b]['min'] for b in ctl],
                   'auc': round(auc([rel[b]['min'] for b in ctl], [rel[b]['min'] for b in fol]), 3)}
# relation novelty on seeds 3-6 only (Q9b cells only): fresh, but over the picked cells
r36 = {b: min(st.mean(x['relation'] for s, x in NV[(b, a)].items() if s in S36) for bb, a in CELLS if bb == b) for b in TARGETS}
out['readout4']['auc_s36_cells'] = round(auc([r36[b] for b in ctl], [r36[b] for b in fol]), 3)
groups = {}
for (b, a), v in NV.items():
    if a is None or b not in GRP: continue
    k = kind(b, a) if (b, a) in CELLS else 'not_picked'
    for s, x in v.items():
        for key in (('group', GRP[b]['group']), ('kind', k), ('kind_seeds', f"{k}_{'s12' if s <= 2 else 's36'}")):
            groups.setdefault(key[0], {}).setdefault(key[1], [0, 0])
            groups[key[0]][key[1]][0] += bool(x.get('context_dropped')); groups[key[0]][key[1]][1] += 1
out['readout4']['dropped'] = groups
for b in TARGETS:
    v = [x for (bb, a), c in NV.items() if bb == b and a is not None for x in c.values()]
    rel[b]['dropped'] = [sum(bool(x.get('context_dropped')) for x in v), len(v)]
# relation category vs dropped, as a check of the cause in PLAN
cd = {}
for (b, a), v in NV.items():
    if a is None: continue
    for x in v.values(): cd.setdefault(str(x.get('relation')), [0, 0]); cd[str(x.get('relation'))][0] += bool(x.get('context_dropped')); cd[str(x.get('relation'))][1] += 1
out['readout4']['dropped_by_relation'] = cd

# 5. split-half on the Q9b cells
h1 = [math.log(ratio(b, a, (3, 4))) for b, a in CELLS]; h2 = [math.log(ratio(b, a, (5, 6))) for b, a in CELLS]
bs = []
for _ in range(2000):
    i = [rng.randrange(len(CELLS)) for _ in CELLS]
    x, y = [h1[j] for j in i], [h2[j] for j in i]
    if len(set(x)) > 1: bs.append(pearson(x, y))
bs.sort()
# alone-cancelled variant: within B, the difference between its two context cells (follow-ups only) needs no alone game
out['readout5'] = {'pearson': round(pearson(h1, h2), 3), 'lo': round(bs[int(0.025 * len(bs))], 3), 'hi': round(bs[int(0.975 * len(bs))], 3),
                   'n_cells': len(CELLS), 'q9_seed1_vs_seed2': 0.15,
                   'h1': [round(v, 3) for v in h1], 'h2': [round(v, 3) for v in h2],
                   'pearson_ln_alone_34_vs_56': round(pearson([math.log(st.mean(ks((b, None), (3, 4)))) for b in TARGETS],
                                                               [math.log(st.mean(ks((b, None), (5, 6)))) for b in TARGETS]), 3),
                   'pearson_ln_ctx_34_vs_56': round(pearson([math.log(st.mean(ks(c, (3, 4)))) for c in CELLS],
                                                             [math.log(st.mean(ks(c, (5, 6)))) for c in CELLS]), 3)}

# per-paper table
out['papers'] = {}
for b in TARGETS:
    g = GRP[b]; cs = [a for bb, a in CELLS if bb == b]
    ac = g['cited']; ao = next(a for a in cs if a != ac)
    out['papers'][b] = {'group': g['group'], 'cited': ac, 'other': ao,
                        'cited_s12': cells[f'{b}|{ac}']['ratio_s12'] if ac else None, 'cited_s36': cells[f'{b}|{ac}']['ratio_s36'] if ac else None,
                        'other_s12': cells[f'{b}|{ao}']['ratio_s12'], 'other_s36': cells[f'{b}|{ao}']['ratio_s36'],
                        'alone_s12': round(st.mean(ks((b, None), S12)), 1), 'alone_s36': round(st.mean(ks((b, None), S36)), 1),
                        'alone_failed_s36': sum(FAIL[(b, None)].get(s, False) for s in S36),
                        'rel_min': rel[b]['min'], 'dropped': rel[b]['dropped'], 'novelty_s36': round(nov36[b], 3)}
json.dump(out, open(f'{ROOT}/data/novelty2.json', 'w'), indent=1)
for k in ('games_s36', 'failed_s36', 'primary', 'readout2', 'readout3'):
    print(k, json.dumps(out[k]))
print('readout4', json.dumps({k: v for k, v in out['readout4'].items() if k != 'papers'}))
print('readout5', json.dumps({k: v for k, v in out['readout5'].items() if k not in ('h1', 'h2')}))
for b, p in out['papers'].items(): print(b, json.dumps(p))
for k, c in cells.items(): print(k, json.dumps(c))
