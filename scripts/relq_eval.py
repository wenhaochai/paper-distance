"""Q12 readouts: the guide's relation answer alone (runs/relq, seeds 1-2) against cosine, citations and in-game answers.

Readouts as registered in docs/PLAN.md (2026-11-30 19:1x ET):
  1. within-B AUC of cited vs non-cited pairs, by mean relation category (lower = closer) and by cosine; bootstrap over B;
     the cited pairs beyond cosine rank 10 against B's 10 nearest; conditional logit (B strata) cited ~ cos (+ category).
  2. seed agreement (exact category; kept 1-3 vs dropped 4-5) with Cohen's kappa.
  3. share of pairs in categories 1-3 by cosine rank bin.
  4. mean category by cosine bin; Spearman over all pairs.
  5. screen category vs the in-game turn-1 category (kpg3 games) for the same (B, A).
  6. cited pairs, and non-cited pairs rated 1 or 2 by both seeds.
Writes data/relq.json.
"""
import collections, glob, json, math, os, sys
import numpy as np
from scipy import optimize, stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import papers  # noqa: E402

rng = np.random.default_rng(0)
NBOOT = 2000
TITLE = {p['id']: p['title'] for p in papers.load()}
SPEC = json.load(open(f'{ROOT}/specs/relq.json'))
R = {}
for f in glob.glob(f'{ROOT}/runs/relq/*.json'):
    r = json.load(open(f))
    R[(r['B'], r['A'], r['seed'])] = r
pairs = []
for p in SPEC:
    c = [R[(p['B'], p['A'], s)]['category'] for s in (1, 2)]
    pairs.append({**p, 'c1': c[0], 'c2': c[1], 'cat': (c[0] + c[1]) / 2,
                  'reasons': [R[(p['B'], p['A'], s)]['reason'] for s in (1, 2)]})
assert len(pairs) == 1226 and len(R) == 2452
kept = lambda c: c <= 3  # noqa: E731  kpg3 keeps A at categories 1-3
out = {'n_pairs': len(pairs), 'n_targets': len({p['B'] for p in pairs}), 'n_cited': sum(p['cited'] for p in pairs)}


# ---------- 1. finding the predecessor ----------
def wins(pos, neg, key, sign):
    """Pooled within-B comparison counts: sum over (pos, neg) of 1 if pos closer, 0.5 on a tie."""
    w = 0.0
    for a in pos:
        for b in neg:
            d = sign * (key(a) - key(b))
            w += 1.0 if d > 0 else 0.5 if d == 0 else 0.0
    return w, len(pos) * len(neg)


byB = collections.defaultdict(list)
for p in pairs: byB[p['B']].append(p)
scores = {'relation': (lambda p: p['cat'], -1), 'cosine': (lambda p: p['cos'], 1)}


def auc_table(sel):
    """sel(B pairs) -> (pos, neg) or None; per-B win counts for both scores."""
    rows = []
    for b, ps in byB.items():
        s = sel(ps)
        if s is None or not s[0] or not s[1]: continue
        rows.append({k: wins(*s, *v) for k, v in scores.items()})
    return rows


def summarise(rows):
    W = {k: np.array([r[k][0] for r in rows]) for k in scores}
    N = np.array([r['relation'][1] for r in rows])
    auc = {k: float(W[k].sum() / N.sum()) for k in scores}
    idx = rng.integers(0, len(rows), size=(NBOOT, len(rows)))
    bs = {k: W[k][idx].sum(1) / N[idx].sum(1) for k in scores}
    diff = bs['relation'] - bs['cosine']
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    return {'n_targets': len(rows), 'n_comparisons': int(N.sum()),
            'auc_relation': auc['relation'], 'auc_relation_ci': ci(bs['relation']),
            'auc_cosine': auc['cosine'], 'auc_cosine_ci': ci(bs['cosine']),
            'diff': auc['relation'] - auc['cosine'], 'diff_ci': ci(diff),
            'p_diff_le_0.1': float((diff < 0.1).mean())}


r1 = {'all_cited': summarise(auc_table(lambda ps: ([p for p in ps if p['cited']], [p for p in ps if not p['cited']]))),
      'beyond10': summarise(auc_table(lambda ps: ([p for p in ps if p['cited'] and p['cos_rank'] > 10],
                                                  [p for p in ps if not p['cited'] and p['cos_rank'] <= 10]))),
      # the fair head-to-head: cited pairs inside the 10 nearest; every negative is also there
      'within10': summarise(auc_table(lambda ps: ([p for p in ps if p['cited'] and p['cos_rank'] <= 10],
                                                  [p for p in ps if not p['cited'] and p['cos_rank'] <= 10])))}
r1['within10']['n_pairs'] = sum(p['cited'] and p['cos_rank'] <= 10 for p in pairs)
# cosine AUC over ALL of B's earlier papers (not only the screened set): non-cited earlier papers ranked below the cited one
full = []
for b, ps in byB.items():
    cr = sorted(p['cos_rank'] for p in ps if p['cited'])
    if not cr: continue
    n = ps[0]['n_prior']
    for r in cr:
        below_cited = sum(x > r for x in cr)
        full.append(((n - r - below_cited), n - len(cr)))
r1['cosine_auc_all_prior'] = float(sum(w for w, _ in full) / sum(m for _, m in full))
# cited pairs beyond rank 10 against chance: how many of the 10 nearest (non-cited) does each beat by relation?
r1['beyond10']['n_pairs'] = sum(p['cited'] and p['cos_rank'] > 10 for p in pairs)


# conditional logit, one stratum per B with >= 1 cited pair; likelihood via elementary symmetric sums (k cited of n)
def clogit_ll(beta, strata):
    ll = 0.0
    for X, y in strata:
        u = np.exp(X @ beta)
        k = int(y.sum())
        e = np.zeros(k + 1); e[0] = 1.0  # e[j] = elementary symmetric polynomial of degree j over u
        for ui in u:
            e[1:] = e[1:] + ui * e[:-1]
        ll += (X[y == 1] @ beta).sum() - math.log(e[k])
    return ll


def fit(cols, maxrank=10 ** 6):
    zs = {c: (np.mean([p[c] for p in pairs]), np.std([p[c] for p in pairs])) for c in cols}
    strata = []
    for b, ps in byB.items():
        ps = [p for p in ps if p['cos_rank'] <= maxrank]
        y = np.array([p['cited'] for p in ps], float)
        if y.sum() == 0: continue
        strata.append((np.array([[(p[c] - zs[c][0]) / zs[c][1] for c in cols] for p in ps]), y))
    res = optimize.minimize(lambda bt: -clogit_ll(bt, strata), np.zeros(len(cols)), method='BFGS')
    se = np.sqrt(np.diag(res.hess_inv))
    return {'cols': cols, 'beta_per_sd': res.x.tolist(), 'se': se.tolist(), 'll': float(-res.fun), 'n_strata': len(strata)}


m0, m1, mr = fit(['cos']), fit(['cos', 'cat']), fit(['cat'])
lr = 2 * (m1['ll'] - m0['ll'])
lr_cos = 2 * (m1['ll'] - mr['ll'])
r1['clogit'] = {'cos_only': m0, 'cat_only': mr, 'cos_cat': m1, 'lr_cat_given_cos': lr,
                'p_cat_given_cos': float(stats.chi2.sf(lr, 1)), 'lr_cos_given_cat': lr_cos,
                'p_cos_given_cat': float(stats.chi2.sf(lr_cos, 1)),
                'note': 'features standardised over all pairs; beta < 0 for cat means a closer category raises P(cited). '
                        'All pairs: a pair beyond rank 10 is in the set only because it is cited, so low cosine predicts '
                        'cited by construction; the top-10 fit removes that selection.'}
t0, t1, tr = fit(['cos'], 10), fit(['cos', 'cat'], 10), fit(['cat'], 10)
r1['clogit_top10'] = {'cos_only': t0, 'cat_only': tr, 'cos_cat': t1, 'lr_cat_given_cos': 2 * (t1['ll'] - t0['ll']),
                      'p_cat_given_cos': float(stats.chi2.sf(2 * (t1['ll'] - t0['ll']), 1)),
                      'lr_cos_given_cat': 2 * (t1['ll'] - tr['ll']),
                      'p_cos_given_cat': float(stats.chi2.sf(2 * (t1['ll'] - tr['ll']), 1))}
# per cited pair: is it B's closest by relation / by cosine (ties shared)?
top = []
for b, ps in byB.items():
    for c in [p for p in ps if p['cited']]:
        top.append({'rel_rank': 1 + sum(q['cat'] < c['cat'] for q in ps) + 0.5 * (sum(q['cat'] == c['cat'] for q in ps) - 1),
                    'cos_rank_in_set': 1 + sum(q['cos'] > c['cos'] for q in ps), 'set_size': len(ps)})
r1['cited_rank_median'] = {'relation': float(np.median([t['rel_rank'] for t in top])),
                           'cosine': float(np.median([t['cos_rank_in_set'] for t in top]))}
out['readout1'] = r1


# ---------- 2. seed agreement ----------
def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    labs = np.union1d(a, b)
    pe = sum((a == l).mean() * (b == l).mean() for l in labs)
    return float(po), float((po - pe) / (1 - pe))


c1, c2 = [p['c1'] for p in pairs], [p['c2'] for p in pairs]
ex, kex = kappa(c1, c2)
kd, kkd = kappa([kept(x) for x in c1], [kept(x) for x in c2])
conf = np.zeros((5, 5), int)
for a, b in zip(c1, c2): conf[a - 1, b - 1] += 1
out['readout2'] = {'exact': ex, 'kappa_exact': kex, 'kept_dropped': kd, 'kappa_kept_dropped': kkd,
                   'within_one': float(np.mean([abs(a - b) <= 1 for a, b in zip(c1, c2)])),
                   'confusion_s1_rows_s2_cols': conf.tolist(),
                   'marginal_s1': np.bincount(c1, minlength=6)[1:].tolist(),
                   'marginal_s2': np.bincount(c2, minlength=6)[1:].tolist()}

# ---------- 3. share in categories 1-3 by cosine rank ----------
BINS = [('1', 1, 1), ('2-3', 2, 3), ('4-10', 4, 10), ('>10', 11, 10 ** 6)]
r3 = {}
for name, lo, hi in BINS + [('1-10', 1, 10), ('all', 1, 10 ** 6)]:
    ps = [p for p in pairs if lo <= p['cos_rank'] <= hi]
    r3[name] = {'n': len(ps), 'kept_mean': float(np.mean([p['cat'] <= 3 for p in ps])),
                'kept_either': float(np.mean([min(p['c1'], p['c2']) <= 3 for p in ps])),
                'kept_both': float(np.mean([max(p['c1'], p['c2']) <= 3 for p in ps])),
                'share_by_cat': [float(np.mean([(p['c1'] == k) + (p['c2'] == k) for p in ps]) / 2) for k in range(1, 6)],
                'n_cited': sum(p['cited'] for p in ps)}
for flag in (True, False):
    ps = [p for p in pairs if p['cited'] == flag]
    r3['cited' if flag else 'not_cited'] = {'n': len(ps), 'kept_mean': float(np.mean([p['cat'] <= 3 for p in ps])),
                                            'kept_either': float(np.mean([min(p['c1'], p['c2']) <= 3 for p in ps])),
                                            'share_by_cat': [float(np.mean([(p['c1'] == k) + (p['c2'] == k) for p in ps]) / 2)
                                                             for k in range(1, 6)]}
out['readout3'] = r3

# ---------- 4. relation vs cosine over all pairs ----------
cos = np.array([p['cos'] for p in pairs]); cat = np.array([p['cat'] for p in pairs])
edges = [0.3, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0]
r4 = {'spearman': float(stats.spearmanr(cat, cos)[0]), 'bins': []}
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (cos >= lo) & (cos < hi)
    if m.sum(): r4['bins'].append({'lo': lo, 'hi': hi, 'n': int(m.sum()), 'mean_cat': float(cat[m].mean()),
                                   'kept_mean': float((cat[m] <= 3).mean())})
# within-B: Spearman of category with cosine inside each B, averaged (removes per-B level differences)
rs = [stats.spearmanr([p['cat'] for p in ps], [p['cos'] for p in ps])[0] for ps in byB.values()]
rs = [r for r in rs if not np.isnan(r)]
r4['within_B_spearman_mean'] = float(np.mean(rs)); r4['within_B_n'] = len(rs)
out['readout4'] = r4

# ---------- 5. screen vs in-game turn-1 category ----------
P = {(p['B'], p['A']): p for p in pairs}
games = []
for d in ('novelty', 'bench_kpg3', 'heldout_kpg3', 'emb_range'):
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        g = json.load(open(f))
        if g.get('relation') is None or not g.get('context') or not str(g.get('protocol', '')).startswith('kpg3'): continue
        if (g['target'], g['context']) in P:
            games.append({'set': d, 'B': g['target'], 'A': g['context'], 'seed': g['seed'], 'rel': g['relation']})
gp = collections.defaultdict(list)
for g in games: gp[(g['B'], g['A'])].append(g['rel'])
ex_g = [(s == g) for (b, a), gs in gp.items() for g in gs for s in (P[(b, a)]['c1'], P[(b, a)]['c2'])]
kd_g = [(kept(s) == kept(g)) for (b, a), gs in gp.items() for g in gs for s in (P[(b, a)]['c1'], P[(b, a)]['c2'])]
gg_ex = [(x == y) for gs in gp.values() for i, x in enumerate(gs) for y in gs[i + 1:]]
gg_kd = [(kept(x) == kept(y)) for gs in gp.values() for i, x in enumerate(gs) for y in gs[i + 1:]]
ss = [P[k] for k in gp]
sg = np.array([[np.mean(gs), P[k]['cat']] for k, gs in gp.items()])
out['readout5'] = {'n_pairs': len(gp), 'n_games': len(games),
                   'by_set': dict(collections.Counter(g['set'] for g in games)),
                   'screen_vs_game_exact': float(np.mean(ex_g)), 'screen_vs_game_kept': float(np.mean(kd_g)),
                   'game_vs_game_exact': float(np.mean(gg_ex)) if gg_ex else None,
                   'game_vs_game_kept': float(np.mean(gg_kd)) if gg_kd else None, 'n_game_pairs': len(gg_ex),
                   'screen_vs_screen_exact_same_pairs': float(np.mean([p['c1'] == p['c2'] for p in ss])),
                   'screen_vs_screen_kept_same_pairs': float(np.mean([kept(p['c1']) == kept(p['c2']) for p in ss])),
                   'mean_cat_screen': float(sg[:, 1].mean()), 'mean_cat_game': float(sg[:, 0].mean()),
                   'kept_share_screen': float(np.mean([kept(s) for p in ss for s in (p['c1'], p['c2'])])),
                   'kept_share_game': float(np.mean([kept(g) for gs in gp.values() for g in gs])),
                   'kept_share_screen_game_weighted': float(np.mean([kept(s) for k, gs in gp.items() for g in gs
                                                                     for s in (P[k]['c1'], P[k]['c2'])])),
                   # (screen kept?, game kept?) counts over (game, screen seed) comparisons
                   'kept_table': {f'screen_{"kept" if a else "drop"}_game_{"kept" if b else "drop"}':
                                  sum(kept(s) == a and kept(g) == b for k, gs in gp.items() for g in gs
                                      for s in (P[k]['c1'], P[k]['c2'])) for a in (True, False) for b in (True, False)},
                   'spearman_pair_means': float(stats.spearmanr(sg[:, 0], sg[:, 1])[0]),
                   'pairs': [{'B': b, 'A': a, 'cos_rank': P[(b, a)]['cos_rank'], 'cited': P[(b, a)]['cited'],
                              'screen': [P[(b, a)]['c1'], P[(b, a)]['c2']], 'game': gs} for (b, a), gs in sorted(gp.items())]}


# ---------- 6. lists ----------
def row(p):
    return {'B': p['B'], 'A': p['A'], 'title_B': TITLE[p['B']], 'title_A': TITLE[p['A']], 'cos': p['cos'],
            'cos_rank': p['cos_rank'], 'n_prior': p['n_prior'], 'cats': [p['c1'], p['c2']], 'reasons': p['reasons']}


out['readout6'] = {'cited': [row(p) for p in sorted(pairs, key=lambda p: (p['cat'], p['cos_rank'])) if p['cited']],
                   'close_not_cited': [row(p) for p in sorted(pairs, key=lambda p: (p['cat'], p['cos_rank']))
                                       if not p['cited'] and max(p['c1'], p['c2']) <= 2]}
json.dump(out, open(f'{ROOT}/data/relq.json', 'w'), indent=1)

# console summary
for k in ('all_cited', 'within10', 'beyond10'):
    s = r1[k]
    print(f"R1 {k}: n_B {s['n_targets']} comps {s['n_comparisons']} AUC rel {s['auc_relation']:.3f} {s['auc_relation_ci']} "
          f"cos {s['auc_cosine']:.3f} {s['auc_cosine_ci']} diff {s['diff']:.3f} {s['diff_ci']}")
c = r1['clogit']
print(f"R1 clogit: cos+cat beta {c['cos_cat']['beta_per_sd']} se {c['cos_cat']['se']} LR(cat|cos) {c['lr_cat_given_cos']:.2f} "
      f"p {c['p_cat_given_cos']:.2g}; LR(cos|cat) {c['lr_cos_given_cat']:.2f} p {c['p_cos_given_cat']:.2g}; median rank {r1['cited_rank_median']}")
c = r1['clogit_top10']
print(f"R1 clogit top10: cos+cat beta {c['cos_cat']['beta_per_sd']} se {c['cos_cat']['se']} LR(cat|cos) {c['lr_cat_given_cos']:.2f} "
      f"p {c['p_cat_given_cos']:.2g}; LR(cos|cat) {c['lr_cos_given_cat']:.2f} p {c['p_cos_given_cat']:.2g}; cos AUC all prior {r1['cosine_auc_all_prior']:.3f}")
print('R2', {k: v for k, v in out['readout2'].items() if not isinstance(v, list)})
print('R3', {k: (v['n'], round(v['kept_mean'], 3), round(v.get('kept_either', 0), 3)) for k, v in r3.items()})
print('R4', r4['spearman'], r4['within_B_spearman_mean'], [(b['lo'], b['n'], round(b['mean_cat'], 2)) for b in r4['bins']])
print('R5', {k: v for k, v in out['readout5'].items() if k != 'pairs'})
print('R6 cited', len(out['readout6']['cited']), 'close not cited', len(out['readout6']['close_not_cited']))
