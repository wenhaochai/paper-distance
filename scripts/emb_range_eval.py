"""Q11b: does the conditional cost track embedding relatedness over the full cosine range?

Games: runs/emb_range/<B>__<A or none>__s<seed>.json (spec specs/emb_range.json; 8 targets B, each with 5 earlier
papers A at cosine ranks 1, 3, 10, 30 and one from the farthest 10%, plus B alone; seeds 1-3; kpg3, 40 turns).
Cosines: specs/emb_range_cells.json (Qwen3-Embedding-8B; dict order = rank slots 1, 3, 10, 30, far).
Cost of a game: kcalib.rescore(record, MAP), MAP = (0.7, 0.5, 0.0, -1.0, 1.0), the price map of Q9/Q11.
A failed game (no SUBMIT in 40 turns) has K = inf in the record; rescore sums its 40 turns, a partial K (a lower bound).
Pair statistic: ln ratio = ln(mean_seeds K(B|A) / mean_seeds K(B)).

P1: OLS slope of ln ratio on cosine, pooled and with a per-target intercept (per 0.1 cos). 95% CI: cluster bootstrap,
    resample targets, then seeds within each (B, A) and (B, alone) cell.
P2: ln ratio of the farthest paper (mean over targets, same bootstrap) against the seed noise: per-game sd s of ln K
    (pooled within-cell sd) gives sd(ln ratio of one pair) ~ s * sqrt(1/nA + 1/nB).
P3: split-half reliability. Primary: seed-paired halves, half 1 = seed s (its own alone game), half 2 = seed t; Pearson
    over pairs of the one-seed ln ratios, mean over the 3 seed pairs; Spearman-Brown to 3 seeds: 3r / (1 + 2r).
    Also 1-vs-2-seed splits (raw r), and within-target versions (each half demeaned within B). CI: resample targets.
R4: turn-1 relation category vs cosine and rank slot; agreement with the Q12 screen (runs/relq) for shared pairs.
R5: ln ratio for kept games (category 1-3, A stays in the prompt) vs dropped (4-5).
R6: P1-P3 with failed games included (a), excluded (b), and without the three targets with failures (c); and the
    Q11 pooled correlation (emb_vs_k.py logic over runs/novelty, bench_kpg3, heldout_kpg3) with Q11b added.
Writes data/emb_range_eval.json.
"""
import glob, json, math, os, statistics as st, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import kcalib  # noqa: E402

MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
SLOTS = ['1', '3', '10', '30', 'far']
CELLS = json.load(open(f'{ROOT}/specs/emb_range_cells.json'))
COS = {(b, a): c for b, v in CELLS.items() for a, c in v.items()}
SLOT = {(b, a): SLOTS[i] for b, v in CELLS.items() for i, a in enumerate(v)}
TARGETS = list(CELLS)
NB = 5000
rng = np.random.default_rng(0)


def load():
    G = {}
    for f in glob.glob(f'{ROOT}/runs/emb_range/*.json'):
        x = json.load(open(f))
        if x['status'] == 'running': continue
        G.setdefault((x['target'], x['context']), {})[x['seed']] = {
            'K': kcalib.rescore(x, MAP), 'passed': x['status'] == 'passed', 'rel': x.get('relation'),
            'dropped': x.get('context_dropped'), 'K_rec': x['K']}
    return G


G = load()
FAILED = {b: sum(not g['passed'] for (bb, _), v in G.items() if bb == b for g in v.values()) for b in TARGETS}


def view(include_failed, targets):
    """(B, A or None) -> {seed: K} for the chosen games."""
    return {c: {s: g['K'] for s, g in v.items() if include_failed or g['passed']}
            for c, v in G.items() if c[0] in targets}


def pairs_of(V):
    out = []
    for b in TARGETS:
        u = list(V.get((b, None), {}).values())
        if not u: continue
        for a in CELLS[b]:
            v = list(V.get((b, a), {}).values())
            if v: out.append((b, a, math.log(st.mean(v) / st.mean(u)), len(v), len(u)))
    return out


def slopes(rows):
    """rows: (group, cos, y). Pooled OLS slope and per-group-intercept slope, both per 0.1 cos."""
    g = np.array([r[0] for r in rows]); x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    pooled = np.polyfit(x, y, 1)[0] * 0.1
    xd, yd = x.copy(), y.copy()
    for k in set(g.tolist()):
        m = g == k; xd[m] -= x[m].mean(); yd[m] -= y[m].mean()
    fe = (xd @ yd) / (xd @ xd) * 0.1
    return float(pooled), float(fe)


def per_game_sd(V):
    res = []
    for v in V.values():
        z = [math.log(k) for k in v.values()]
        if len(z) > 1: m = st.mean(z); res += [(q - m) ** 2 * len(z) / (len(z) - 1) for q in z]
    return math.sqrt(st.mean(res))


def ci(a):
    return [round(float(q), 4) for q in np.percentile(a, [2.5, 97.5])]


def boot_p12(V, targets):
    """Cluster bootstrap: targets with replacement, seeds with replacement within each cell."""
    pl, fe, far, slot = [], [], [], {s: [] for s in SLOTS}
    tl = [b for b in targets if V.get((b, None))]
    for _ in range(NB):
        rows, fz, sz = [], [], {s: [] for s in SLOTS}
        for j, b in enumerate(rng.choice(tl, len(tl))):
            u = list(V[(b, None)].values()); mu = np.mean(rng.choice(u, len(u)))
            for a in CELLS[b]:
                v = list(V.get((b, a), {}).values())
                if not v: continue
                lr = math.log(np.mean(rng.choice(v, len(v))) / mu)
                rows.append((j, COS[(b, a)], lr)); sz[SLOT[(b, a)]].append(lr)
        p, f = slopes(rows); pl.append(p); fe.append(f)
        for s in SLOTS:
            if sz[s]: slot[s].append(np.mean(sz[s]))
    return pl, fe, slot


def reliability(V, targets):
    """Seed-paired one-seed ln ratios and 1-vs-2 splits; returns per-pair half values and correlations."""
    tl = [b for b in targets if V.get((b, None))]
    seeds = (1, 2, 3)
    one = {}  # (b, a) -> {seed: one-seed ln ratio}
    for b in tl:
        for a in CELLS[b]:
            for s in seeds:
                if s in V[(b, None)] and s in V.get((b, a), {}):
                    one.setdefault((b, a), {})[s] = math.log(V[(b, a)][s] / V[(b, None)][s])

    def corr(h1, h2, within):
        keys = [k for k in h1 if k in h2]
        x = np.array([h1[k] for k in keys]); y = np.array([h2[k] for k in keys])
        if within:
            for b in {k[0] for k in keys}:
                m = np.array([k[0] == b for k in keys]); x[m] -= x[m].mean(); y[m] -= y[m].mean()
        return float(np.corrcoef(x, y)[0, 1]), len(keys)

    def split12(s):
        h1, h2 = {}, {}
        for (b, a), v in one.items():
            if s in v: h1[(b, a)] = v[s]
            o = [t for t in seeds if t != s and t in V[(b, None)] and t in V[(b, a)]]
            if o: h2[(b, a)] = math.log(np.mean([V[(b, a)][t] for t in o]) / np.mean([V[(b, None)][t] for t in o]))
        return h1, h2

    sp = [(s, t) for i, s in enumerate(seeds) for t in seeds[i + 1:]]
    halves = {f'{s}v{t}': ({k: v[s] for k, v in one.items() if s in v}, {k: v[t] for k, v in one.items() if t in v}) for s, t in sp}
    out = {}
    for within in (False, True):
        tag = 'within_target' if within else 'pooled'
        rp = {k: corr(*h, within) for k, h in halves.items()}
        r1 = st.mean(r for r, _ in rp.values())
        r12 = {f'{s}v_rest': corr(*split12(s), within) for s in seeds}
        out[tag] = {'seed_pairs': {k: {'r': round(r, 3), 'n': n} for k, (r, n) in rp.items()},
                    'one_seed_r': round(r1, 3), 'spearman_brown_3': round(3 * r1 / (1 + 2 * r1), 3),
                    'one_vs_two': {k: {'r': round(r, 3), 'n': n} for k, (r, n) in r12.items()},
                    'one_vs_two_mean_r': round(st.mean(r for r, _ in r12.values()), 3)}
    # CI by resampling targets (seeds kept)
    for within in (False, True):
        tag = 'within_target' if within else 'pooled'
        bs = []
        for _ in range(2000):
            draw = rng.choice(tl, len(tl)); rr = []
            for s, t in sp:
                x, y, g = [], [], []
                for j, b in enumerate(draw):
                    for a in CELLS[b]:
                        v = one.get((b, a), {})
                        if s in v and t in v: x.append(v[s]); y.append(v[t]); g.append(j)
                x, y, g = np.array(x), np.array(y), np.array(g)
                if within:
                    for j in set(g.tolist()):
                        m = g == j; x[m] -= x[m].mean(); y[m] -= y[m].mean()
                if len(x) > 2 and x.std() > 0 and y.std() > 0: rr.append(np.corrcoef(x, y)[0, 1])
            if rr: bs.append(np.mean(rr))
        out[tag]['one_seed_r_ci'] = ci(bs)
    return out, halves


def analyse(include_failed, targets):
    V = view(include_failed, targets)
    P = pairs_of(V)
    rows = [(b, COS[(b, a)], lr) for b, a, lr, _, _ in P]
    pooled, fe = slopes(rows)
    pl, feb, slot = boot_p12(V, targets)
    s = per_game_sd(V)
    x = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    floor = float(np.mean([s * s * (1 / nA + 1 / nB) for *_, nA, nB in P]))
    r = float(np.corrcoef(x, y)[0, 1])
    far = [lr for b, a, lr, _, _ in P if SLOT[(b, a)] == 'far']
    nfar = [(nA, nB) for b, a, _, nA, nB in P if SLOT[(b, a)] == 'far']
    sd_pair = float(np.mean([s * math.sqrt(1 / nA + 1 / nB) for nA, nB in nfar]))
    rel, halves = reliability(V, targets)
    games = sum(len(v) for v in V.values())
    out = {
        'targets': len({b for b, *_ in P}), 'pairs': len(P), 'games': games,
        'P1': {'slope_pooled_per_0.1cos': round(pooled, 4), 'ci_pooled': ci(pl),
               'slope_fe_per_0.1cos': round(fe, 4), 'ci_fe': ci(feb),
               'pearson': round(r, 3), 'spearman': round(float(stats.spearmanr(x, y)[0]), 3),
               'holds_pooled': bool(pooled <= -0.1), 'holds_fe': bool(fe <= -0.1)},
        'slot_mean_ln_ratio': {k: {'mean': round(float(np.mean([lr for b, a, lr, *_ in P if SLOT[(b, a)] == k])), 4),
                                   'ci': ci(slot[k])} for k in SLOTS},
        'noise': {'per_game_sd_lnK': round(s, 4), 'sd_ln_ratio_one_pair': round(sd_pair, 4),
                  'se_mean_far': round(sd_pair / math.sqrt(len(far)), 4)},
        'P2': {'far_mean_ln_ratio': round(float(np.mean(far)), 4), 'far_ratio': round(math.exp(np.mean(far)), 3),
               'ci_ln': ci(slot['far']), 'far_pairs_beyond_2sd': int(sum(abs(v) > 2 * sd_pair for v in far)), 'n_far': len(far),
               'within_noise': bool(abs(np.mean(far)) <= 2 * sd_pair / math.sqrt(len(far)))},
        'P3': rel,
        'variance': {'var_ln_ratio': round(float(y.var(ddof=1)), 4), 'noise_floor_var': round(floor, 4),
                     'explainable_var': round(max(float(y.var(ddof=1)) - floor, 0), 4),
                     'cos_explained_var': round(r * r * float(y.var(ddof=1)), 4)},
    }
    out['P3']['holds'] = bool(rel['pooled']['one_seed_r'] >= 0.5)
    return out, P, halves


# ---------- main analysis and sensitivity (R6) ----------
OUT = {'map': MAP, 'failed_by_target': FAILED,
       'failed_rescore': 'K in the record is inf for failed games; kcalib.rescore sums all 40 turns (no SUBMIT), '
                         'equal to the record K_partial under the identity map: a partial cost, a lower bound.'}
fail_t = [b for b in TARGETS if FAILED[b]]
main, P_main, H_main = analyse(True, TARGETS)
OUT['main'] = main
OUT['R6'] = {'a_failed_included': {k: main[k] for k in ('targets', 'pairs', 'games', 'P1', 'P2', 'P3', 'variance')}}
for tag, inc, tl in (('b_failed_excluded', False, TARGETS), ('c_no_failure_targets', True, [b for b in TARGETS if b not in fail_t])):
    o, _, _ = analyse(inc, tl)
    OUT['R6'][tag] = {k: o[k] for k in ('targets', 'pairs', 'games', 'P1', 'P2', 'P3', 'variance', 'slot_mean_ln_ratio')}
OUT['R6']['failure_targets'] = fail_t
# failed share by kept/dropped and by slot
OUT['failed_by_slot'] = {k: sum(not g['passed'] for (b, a), v in G.items() if a and SLOT[(b, a)] == k for g in v.values()) for k in SLOTS}
OUT['failed_alone'] = sum(not g['passed'] for (b, a), v in G.items() if a is None for g in v.values())

# ---------- R4: relation category ----------
ctx = [(b, a, s, g) for (b, a), v in G.items() if a for s, g in v.items()]
OUT['R4'] = {'games': len(ctx), 'missing_relation': sum(g['rel'] is None for *_, g in ctx),
             'dropped_matches_category': sum(bool(g['dropped']) == (g['rel'] in (4, 5)) for *_, g in ctx)}
OUT['R4']['by_slot'] = {}
for k in SLOTS:
    c = [g['rel'] for b, a, s, g in ctx if SLOT[(b, a)] == k]
    OUT['R4']['by_slot'][k] = {'mean_category': round(st.mean(c), 2), 'kept_share': round(sum(v <= 3 for v in c) / len(c), 3),
                               'counts': {str(i): c.count(i) for i in range(1, 6)}, 'n': len(c),
                               'mean_cos': round(st.mean(COS[(b, a)] for b, a, s, g in ctx if SLOT[(b, a)] == k), 3)}
cg = np.array([COS[(b, a)] for b, a, s, g in ctx]); rg = np.array([g['rel'] for *_, g in ctx])
rk = np.array([SLOTS.index(SLOT[(b, a)]) for b, a, s, g in ctx])
OUT['R4']['spearman_category_cos_games'] = round(float(stats.spearmanr(cg, rg)[0]), 3)
OUT['R4']['spearman_category_rankslot_games'] = round(float(stats.spearmanr(rk, rg)[0]), 3)
kept_cos = sorted(COS[(b, a)] for b, a, s, g in ctx if g['rel'] <= 3)
OUT['R4']['kept_games'] = len(kept_cos); OUT['R4']['kept_cos'] = kept_cos
OUT['R4']['min_cos_kept'] = min(kept_cos) if kept_cos else None
OUT['R4']['kept_by_cos_bin'] = {}
for lo, hi in ((0.0, 0.55), (0.55, 0.65), (0.65, 0.72), (0.72, 1.0)):
    m = (cg >= lo) & (cg < hi)
    OUT['R4']['kept_by_cos_bin'][f'{lo}-{hi}'] = {'games': int(m.sum()), 'kept': int((rg[m] <= 3).sum())}
# seed agreement of the in-game category
agree, agree_k, npair = 0, 0, 0
for (b, a), v in G.items():
    if not a: continue
    c = [g['rel'] for g in v.values()]
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            npair += 1; agree += c[i] == c[j]; agree_k += (c[i] <= 3) == (c[j] <= 3)
OUT['R4']['seed_agreement_exact'] = round(agree / npair, 3); OUT['R4']['seed_agreement_kept'] = round(agree_k / npair, 3)
# Q12 screen
SCR = {}
for f in glob.glob(f'{ROOT}/runs/relq/*.json'):
    x = json.load(open(f))
    if (x['B'], x['A']) in COS: SCR.setdefault((x['B'], x['A']), []).append(x['category'])
cmp = [(g['rel'], c) for b, a, s, g in ctx if (b, a) in SCR for c in [st.mode(SCR[(b, a)])]]
OUT['R4']['screen'] = {
    'shared_pairs': len(SCR), 'shared_games': len(cmp),
    'screen_seed_agreement': round(st.mean(len(set(v)) == 1 for v in SCR.values()), 3),
    'exact': round(st.mean(g == c for g, c in cmp), 3), 'kept_dropped': round(st.mean((g <= 3) == (c <= 3) for g, c in cmp), 3),
    'game_closer': sum(g < c for g, c in cmp), 'game_farther': sum(g > c for g, c in cmp),
    'screen_kept_pairs': sum(st.mode(v) <= 3 for v in SCR.values()),
    'note': 'Q12 ranks earlier papers among all corpus papers (held-out included); Q11b ranks exclude held-out papers, so '
            'the shared pairs are the rank-1, 3 and 10 slots, give or take a place.'}

# ---------- R5: kept vs dropped ----------
mu_alone = {b: st.mean(g['K'] for g in G[(b, None)].values()) for b in TARGETS}
gl = [{'B': b, 'A': a, 'seed': s, 'cos': COS[(b, a)], 'rel': g['rel'], 'kept': g['rel'] <= 3, 'passed': g['passed'],
       'ln_ratio_game': math.log(g['K'] / mu_alone[b])} for b, a, s, g in ctx]
kg = [r['ln_ratio_game'] for r in gl if r['kept']]; dg = [r['ln_ratio_game'] for r in gl if not r['kept']]
pair_kept = {(b, a): sum(g['rel'] <= 3 for g in v.values()) * 2 > len(v) for (b, a), v in G.items() if a}
pr = {(b, a): lr for b, a, lr, *_ in P_main}
kp = [(COS[k], pr[k]) for k in pr if pair_kept[k]]; dp = [pr[k] for k in pr if not pair_kept[k]]
OUT['R5'] = {
    'kept_games': len(kg), 'dropped_games': len(dg),
    'kept_games_failed': sum(not r['passed'] for r in gl if r['kept']), 'dropped_games_failed': sum(not r['passed'] for r in gl if not r['kept']),
    'kept_game_mean_ln_ratio': round(st.mean(kg), 4), 'kept_game_sd': round(st.stdev(kg), 4) if len(kg) > 1 else None,
    'dropped_game_mean_ln_ratio': round(st.mean(dg), 4), 'dropped_game_sd': round(st.stdev(dg), 4),
    'mannwhitney_p_games': round(float(stats.mannwhitneyu(kg, dg).pvalue), 4) if kg else None,
    'kept_pairs': len(kp), 'dropped_pairs': len(dp),
    'kept_pair_mean_ln_ratio': round(st.mean(v for _, v in kp), 4) if kp else None,
    'dropped_pair_mean_ln_ratio': round(st.mean(dp), 4),
    'kept_pairs_rows': [{'B': k[0], 'A': k[1], 'cos': COS[k], 'ln_ratio': round(pr[k], 4),
                         'categories': [G[k][s]['rel'] for s in sorted(G[k])]} for k in pr if pair_kept[k]],
    'kept_pairs_spearman_cos': round(float(stats.spearmanr(*zip(*kp))[0]), 3) if len(kp) > 2 else None,
}
# within target: kept pair minus mean of the same target's dropped pairs
diffs = []
for b in TARGETS:
    kk = [pr[(b, a)] for a in CELLS[b] if (b, a) in pr and pair_kept[(b, a)]]
    dd = [pr[(b, a)] for a in CELLS[b] if (b, a) in pr and not pair_kept[(b, a)]]
    if kk and dd: diffs.append(round(st.mean(kk) - st.mean(dd), 4))
OUT['R5']['within_target_kept_minus_dropped'] = diffs
# dropped pairs only: slope of ln ratio on cosine (A is out of the prompt after turn 1)
drows = [(b, COS[(b, a)], pr[(b, a)]) for b, a in pr if not pair_kept[(b, a)]]
OUT['R5']['dropped_pairs_slope_pooled_fe'] = [round(v, 4) for v in slopes(drows)]

# ---------- R6: pooled with the Q11 pairs (emb_vs_k.py logic) ----------
Z = np.load(f'{ROOT}/data/emb_qwen3_8b.npz'); IX = {i: k for k, i in enumerate(Z['ids'])}
E = Z['emb'] / np.linalg.norm(Z['emb'], axis=1, keepdims=True)


def cells(d):
    o = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] == 'running': continue
        o.setdefault((x['target'], x['context']), []).append(math.log(kcalib.rescore(x, MAP)))
    return o


def pool(dirs):
    pairs, resid = [], []
    for d in dirs:
        C = cells(d)
        for v in C.values():
            if len(v) > 1: m = st.mean(v); resid += [(x - m) ** 2 * len(v) / (len(v) - 1) for x in v]
        for (b, a), v in C.items():
            if a is None or (b, None) not in C or b not in IX or a not in IX: continue
            u = C[(b, None)]
            lr = math.log(st.mean(map(math.exp, v)) / st.mean(map(math.exp, u)))
            pairs.append({'set': d, 'cos': float(E[IX[a]] @ E[IX[b]]), 'ln_ratio': lr, 'nA': len(v), 'nB': len(u)})
    s2 = st.mean(resid)
    x = np.array([p['cos'] for p in pairs]); y = np.array([p['ln_ratio'] for p in pairs])
    floor = float(np.mean([s2 * (1 / p['nA'] + 1 / p['nB']) for p in pairs]))
    r = float(np.corrcoef(x, y)[0, 1]); bs = []
    for _ in range(2000):
        i = rng.integers(0, len(pairs), len(pairs)); bs.append(np.corrcoef(x[i], y[i])[0, 1])
    v = float(y.var(ddof=1))
    return {'pairs': len(pairs), 'cos_range': [round(float(x.min()), 3), round(float(x.max()), 3)],
            'per_game_sd': round(math.sqrt(s2), 4), 'pearson': round(r, 3), 'pearson_ci': ci(bs),
            'spearman': round(float(stats.spearmanr(x, y)[0]), 3), 'slope_per_0.1cos': round(float(np.polyfit(x, y, 1)[0] * 0.1), 4),
            'var_ln_ratio': round(v, 4), 'noise_floor_var': round(floor, 4), 'explainable_var': round(max(v - floor, 0), 4),
            'cos_explained_var': round(r * r * v, 4)}


OLD = ('novelty', 'bench_kpg3', 'heldout_kpg3')
OUT['R6']['q11_only_now'] = pool(OLD)
OUT['R6']['q11_plus_q11b'] = pool(OLD + ('emb_range',))
OUT['R6']['q11b_only_poolfn'] = pool(('emb_range',))


def kept_split(dirs):
    """Kept (median turn-1 category <= 3) vs dropped pairs in each kpg3 set: ln ratio over all seeds, and the
    seed-1 vs seed-2 one-seed ln ratio correlation (Q11's split-half)."""
    out = {}
    for d in dirs + ('all',):
        rows = {'kept': [], 'dropped': []}
        for dd in (dirs if d == 'all' else (d,)):
            R = {}
            for f in glob.glob(f'{ROOT}/runs/{dd}/*.json'):
                x = json.load(open(f))
                if x['status'] != 'running':
                    R.setdefault((x['target'], x['context']), {})[x['seed']] = (kcalib.rescore(x, MAP), x.get('relation'))
            for (b, a), v in R.items():
                if a is None or (b, None) not in R or b not in IX or a not in IX: continue
                u = R[(b, None)]; cs = [g[1] for g in v.values() if g[1] is not None]
                if not cs: continue
                lr = math.log(st.mean(g[0] for g in v.values()) / st.mean(g[0] for g in u.values()))
                h = [math.log(v[s][0] / u[s][0]) for s in (1, 2)] if all(s in v and s in u for s in (1, 2)) else None
                rows['kept' if st.median(cs) <= 3 else 'dropped'].append((float(E[IX[a]] @ E[IX[b]]), lr, h))
        o = {}
        for k, r in rows.items():
            if not r: continue
            c, y = [q[0] for q in r], [q[1] for q in r]; hh = [q[2] for q in r if q[2]]
            o[k] = {'pairs': len(r), 'mean_ln_ratio': round(st.mean(y), 4), 'cos_range': [round(min(c), 3), round(max(c), 3)],
                    'spearman_cos': round(float(stats.spearmanr(c, y)[0]), 3) if len(r) > 2 else None,
                    'split_half_s1_s2': round(float(np.corrcoef(*zip(*hh))[0, 1]), 3) if len(hh) > 2 else None,
                    'split_half_n': len(hh)}
        out[d] = o
    return out


OUT['R5']['by_set'] = kept_split(('emb_range', 'bench_kpg3', 'heldout_kpg3', 'novelty'))

# ---------- rows for the figure ----------
OUT['pairs'] = [{'B': b, 'A': a, 'slot': SLOT[(b, a)], 'cos': COS[(b, a)], 'ln_ratio': round(lr, 4), 'nA': nA, 'nB': nB,
                 'kept': pair_kept[(b, a)], 'categories': [G[(b, a)][s]['rel'] for s in sorted(G[(b, a)])],
                 'failed': sum(not g['passed'] for g in G[(b, a)].values()),
                 'halves': {k: [round(h[0][(b, a)], 4), round(h[1][(b, a)], 4)] for k, h in H_main.items()}}
                for b, a, lr, nA, nB in P_main]
OUT['alone'] = {b: {'mean_K': round(mu_alone[b], 1), 'K_by_seed': {s: round(g['K'], 1) for s, g in G[(b, None)].items()},
                    'failed': sum(not g['passed'] for g in G[(b, None)].values())} for b in TARGETS}
json.dump(OUT, open(f'{ROOT}/data/emb_range_eval.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in OUT.items() if k not in ('pairs',)}, indent=1))
