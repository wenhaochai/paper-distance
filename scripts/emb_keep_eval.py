"""Q13: is Q11b's flat conditional-cost ratio caused by the turn-1 drop rule?

Games: runs/emb_keep/<B>__<A>__s<seed>.json (spec specs/emb_keep.json; same 8 targets B and 40 (B, A) pairs as Q11b,
seeds 1-3, protocol kpg3-keepA: turn-1 relation question asked and priced as in kpg3, A never removed from the prompt,
40 turns, guide batched). Alone games K(B): runs/emb_range/<B>__none__s<seed>.json (same seeds 1-3, guide batched).
Q11b context games: runs/emb_range/<B>__<A>__s<seed>.json. Cosines: specs/emb_range_cells.json.
Cost of a game: kcalib.rescore(record, MAP), MAP = (0.7, 0.5, 0.0, -1.0, 1.0); failed games at 40-turn partial cost.

Readouts (pre-registered in docs/PLAN.md):
  P1. OLS slope of ln(mean K(B|A) / mean K(B)) on cosine (pooled and per-target intercept, per 0.1 cos), 95% cluster
      bootstrap over targets (NB = 5000, as Q11b). Verdict: holds if slope <= -0.1 AND split-half >= 0.5; falsified if
      slope > -0.05 OR split-half < 0.3; otherwise inconclusive.
  P2. Split-half reliability as Q11b (seed-paired halves 1v2, 1v3, 2v3, mean over the 3 seed pairs; within-target too).
  S1. Keep-A minus kpg3 per pair: ln K(B|A, keepA) - ln K(B|A, kpg3), paired by pair and seed; mean per cosine slot
      with 95% cluster bootstrap CI; far-slot ratio under keep-A vs seed noise.
  S2. Turn-1 relation answer agreement between Q13 and Q11b for the same pair and seed; every pair whose answer moved.
  S3. Split-half within the rank-1 slot; ratio by relation category (1-3 vs 4-5) under keep-A.
  S4. Noise floor vs observed variance of ln ratio; sensitivity with failed games excluded and failing targets excluded.
  S5. Turn counts per game: keep-A vs kpg3 vs alone, overall and per cosine slot.
Writes data/emb_keep_eval.json.
"""
import glob, json, math, os, statistics as st, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/scripts')
import kcalib  # noqa: E402

MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
SLOTS = ['1', '3', '10', '30', 'far']
SEEDS = (1, 2, 3)
CELLS = json.load(open(f'{ROOT}/specs/emb_range_cells.json'))
COS = {(b, a): c for b, v in CELLS.items() for a, c in v.items()}
SLOT = {(b, a): SLOTS[i] for b, v in CELLS.items() for i, a in enumerate(v)}
TARGETS = list(CELLS)
NB = 5000
rng = np.random.default_rng(0)


def load_runs(sub, keep_alone=True, keep_ctx=True):
    G = {}
    for f in sorted(glob.glob(f'{ROOT}/runs/{sub}/*.json')):
        x = json.load(open(f))
        if x['status'] == 'running':
            continue
        if x['context'] is None and not keep_alone:
            continue
        if x['context'] is not None and not keep_ctx:
            continue
        G.setdefault((x['target'], x['context']), {})[x['seed']] = {
            'K': kcalib.rescore(x, MAP),
            'passed': x['status'] == 'passed',
            'rel': x.get('relation'),
            'dropped': x.get('context_dropped'),
            'turns': len(x['turns']),
            'protocol': x['protocol'],
            'K_rec': x['K'],
        }
    return G


G11 = load_runs('emb_range', keep_alone=True, keep_ctx=True)
G_CTX = load_runs('emb_keep', keep_alone=False, keep_ctx=True)
G = dict(G_CTX)
for b in TARGETS:
    G[(b, None)] = G11[(b, None)]

assert sum(len(v) for v in G_CTX.values()) == 120
assert sum(len(v) for (b, a), v in G.items() if a is None) == 24
assert all(not g['dropped'] and g['protocol'] == 'kpg3-keepA' for v in G_CTX.values() for g in v.values())

FAILED_CTX = {b: sum(not g['passed'] for (bb, a), v in G_CTX.items() if bb == b for g in v.values()) for b in TARGETS}
FAILED_ALONE = {b: sum(not g['passed'] for g in G[(b, None)].values()) for b in TARGETS}
FAILED_TOTAL = {b: FAILED_CTX[b] + FAILED_ALONE[b] for b in TARGETS}


def view(Gset, include_failed, targets):
    """(B, A or None) -> {seed: K} for the chosen games."""
    return {c: {s: g['K'] for s, g in v.items() if include_failed or g['passed']}
            for c, v in Gset.items() if c[0] in targets}


def pairs_of(V):
    out = []
    for b in TARGETS:
        u = list(V.get((b, None), {}).values())
        if not u:
            continue
        for a in CELLS[b]:
            v = list(V.get((b, a), {}).values())
            if v:
                out.append((b, a, math.log(st.mean(v) / st.mean(u)), len(v), len(u)))
    return out


def slopes(rows):
    """rows: (group, cos, y). Pooled OLS slope and per-group-intercept slope, both per 0.1 cos."""
    g = np.array([r[0] for r in rows])
    x = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    pooled = np.polyfit(x, y, 1)[0] * 0.1
    xd, yd = x.copy(), y.copy()
    for k in set(g.tolist()):
        m = g == k
        xd[m] -= x[m].mean()
        yd[m] -= y[m].mean()
    fe = (xd @ yd) / (xd @ xd) * 0.1
    return float(pooled), float(fe)


def per_game_sd(V):
    res = []
    for v in V.values():
        z = [math.log(k) for k in v.values()]
        if len(z) > 1:
            m = st.mean(z)
            res += [(q - m) ** 2 * len(z) / (len(z) - 1) for q in z]
    return math.sqrt(st.mean(res))


def ci(a):
    return [round(float(q), 4) for q in np.percentile(a, [2.5, 97.5])]


def verdict_rule(slope_val, r_val):
    if slope_val <= -0.1 and r_val >= 0.5:
        return 'holds'
    if slope_val > -0.05 or r_val < 0.3:
        return 'falsified'
    return 'inconclusive'


def boot_p12(V, targets):
    """Cluster bootstrap: targets with replacement, seeds with replacement within each cell."""
    pl, fe, slot = [], [], {s: [] for s in SLOTS}
    tl = [b for b in targets if V.get((b, None))]
    for _ in range(NB):
        rows, sz = [], {s: [] for s in SLOTS}
        for j, b in enumerate(rng.choice(tl, len(tl))):
            u = list(V[(b, None)].values())
            mu = np.mean(rng.choice(u, len(u)))
            for a in CELLS[b]:
                v = list(V.get((b, a), {}).values())
                if not v:
                    continue
                lr = math.log(np.mean(rng.choice(v, len(v))) / mu)
                rows.append((j, COS[(b, a)], lr))
                sz[SLOT[(b, a)]].append(lr)
        p, f = slopes(rows)
        pl.append(p)
        fe.append(f)
        for s in SLOTS:
            if sz[s]:
                slot[s].append(np.mean(sz[s]))
    return pl, fe, slot


def reliability(V, targets, slot_filter=None):
    """Seed-paired one-seed ln ratios and 1-vs-2 splits; returns correlations and per-pair half values."""
    tl = [b for b in targets if V.get((b, None))]
    one = {}
    for b in tl:
        for a in CELLS[b]:
            if slot_filter is not None and SLOT[(b, a)] != slot_filter:
                continue
            for s in SEEDS:
                if s in V[(b, None)] and s in V.get((b, a), {}):
                    one.setdefault((b, a), {})[s] = math.log(V[(b, a)][s] / V[(b, None)][s])

    def corr(h1, h2, within):
        keys = [k for k in h1 if k in h2]
        x = np.array([h1[k] for k in keys])
        y = np.array([h2[k] for k in keys])
        if within:
            for b in {k[0] for k in keys}:
                m = np.array([k[0] == b for k in keys])
                x[m] -= x[m].mean()
                y[m] -= y[m].mean()
        return float(np.corrcoef(x, y)[0, 1]), len(keys)

    def split12(s):
        h1, h2 = {}, {}
        for (b, a), v in one.items():
            if s in v:
                h1[(b, a)] = v[s]
            o = [t for t in SEEDS if t != s and t in V[(b, None)] and t in V[(b, a)]]
            if o:
                h2[(b, a)] = math.log(np.mean([V[(b, a)][t] for t in o]) / np.mean([V[(b, None)][t] for t in o]))
        return h1, h2

    sp = [(s, t) for i, s in enumerate(SEEDS) for t in SEEDS[i + 1:]]
    halves = {f'{s}v{t}': ({k: v[s] for k, v in one.items() if s in v},
                           {k: v[t] for k, v in one.items() if t in v}) for s, t in sp}
    modes = (False,) if slot_filter is not None else (False, True)
    out = {}
    for within in modes:
        tag = 'within_target' if within else 'pooled'
        rp = {k: corr(*h, within) for k, h in halves.items()}
        r1 = st.mean(r for r, _ in rp.values())
        r12 = {f'{s}v_rest': corr(*split12(s), within) for s in SEEDS}
        out[tag] = {
            'seed_pairs': {k: {'r': round(r, 3), 'n': n} for k, (r, n) in rp.items()},
            'one_seed_r': round(r1, 3),
            'spearman_brown_3': round(3 * r1 / (1 + 2 * r1), 3) if (1 + 2 * r1) != 0 else None,
            'one_vs_two': {k: {'r': round(r, 3), 'n': n} for k, (r, n) in r12.items()},
            'one_vs_two_mean_r': round(st.mean(r for r, _ in r12.values()), 3),
        }
    for within in modes:
        tag = 'within_target' if within else 'pooled'
        bs = []
        for _ in range(2000):
            draw = rng.choice(tl, len(tl))
            rr = []
            for s, t in sp:
                x, y, g = [], [], []
                for j, b in enumerate(draw):
                    for a in CELLS[b]:
                        if slot_filter is not None and SLOT[(b, a)] != slot_filter:
                            continue
                        v = one.get((b, a), {})
                        if s in v and t in v:
                            x.append(v[s])
                            y.append(v[t])
                            g.append(j)
                x, y, g = np.array(x), np.array(y), np.array(g)
                if within:
                    for j in set(g.tolist()):
                        m = g == j
                        x[m] -= x[m].mean()
                        y[m] -= y[m].mean()
                if len(x) > 2 and x.std() > 0 and y.std() > 0:
                    rr.append(np.corrcoef(x, y)[0, 1])
            if rr:
                bs.append(np.mean(rr))
        out[tag]['one_seed_r_ci'] = ci(bs)
    return out, halves


def analyse(Gset, include_failed, targets):
    V = view(Gset, include_failed, targets)
    P = pairs_of(V)
    rows = [(b, COS[(b, a)], lr) for b, a, lr, _, _ in P]
    pooled, fe = slopes(rows)
    pl, feb, slot = boot_p12(V, targets)
    s = per_game_sd(V)
    x = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    floor = float(np.mean([s * s * (1 / nA + 1 / nB) for *_, nA, nB in P]))
    r = float(np.corrcoef(x, y)[0, 1])
    far = [lr for b, a, lr, _, _ in P if SLOT[(b, a)] == 'far']
    nfar = [(nA, nB) for b, a, _, nA, nB in P if SLOT[(b, a)] == 'far']
    sd_pair = float(np.mean([s * math.sqrt(1 / nA + 1 / nB) for nA, nB in nfar]))
    rel, halves = reliability(V, targets)
    r_split = rel['pooled']['one_seed_r']
    games = sum(len(v) for v in V.values())
    out = {
        'targets': len({b for b, *_ in P}),
        'pairs': len(P),
        'games': games,
        'P1': {
            'slope_pooled_per_0.1cos': round(pooled, 4),
            'ci_pooled': ci(pl),
            'slope_fe_per_0.1cos': round(fe, 4),
            'ci_fe': ci(feb),
            'pearson': round(r, 3),
            'spearman': round(float(stats.spearmanr(x, y)[0]), 3),
            'slope_holds_pooled': bool(pooled <= -0.1),
            'slope_holds_fe': bool(fe <= -0.1),
            'slope_falsified_pooled': bool(pooled > -0.05),
            'slope_falsified_fe': bool(fe > -0.05),
        },
        'P2': {
            **rel,
            'holds': bool(r_split >= 0.5),
            'falsified': bool(r_split < 0.3),
        },
        'verdict_pooled': verdict_rule(pooled, rel['pooled']['one_seed_r']),
        'verdict_fe': verdict_rule(fe, rel['pooled']['one_seed_r']),
        'slot_mean_ln_ratio': {
            k: {
                'mean_ln': round(float(np.mean([lr for b, a, lr, *_ in P if SLOT[(b, a)] == k])), 4),
                'ratio': round(math.exp(float(np.mean([lr for b, a, lr, *_ in P if SLOT[(b, a)] == k]))), 3),
                'ci_ln': ci(slot[k]),
            } for k in SLOTS
        },
        'far_slot': {
            'far_mean_ln_ratio': round(float(np.mean(far)), 4),
            'far_ratio': round(math.exp(float(np.mean(far))), 3),
            'ci_ln': ci(slot['far']),
            'far_pairs_beyond_2sd': int(sum(abs(v) > 2 * sd_pair for v in far)),
            'n_far': len(far),
            'within_noise': bool(abs(np.mean(far)) <= 2 * sd_pair / math.sqrt(len(far))),
        },
        'noise': {
            'per_game_sd_lnK': round(s, 4),
            'sd_ln_ratio_one_pair': round(sd_pair, 4),
            'se_mean_far': round(sd_pair / math.sqrt(len(far)), 4),
        },
        'variance': {
            'var_ln_ratio': round(float(y.var(ddof=1)), 4),
            'noise_floor_var': round(floor, 4),
            'explainable_var': round(max(float(y.var(ddof=1)) - floor, 0), 4),
            'cos_explained_var': round(r * r * float(y.var(ddof=1)), 4),
        },
    }
    return out, P, halves


# ---------- P1, P2, S4: main analysis and sensitivity ----------
OUT = {
    'map': MAP,
    'failed_context_by_target': FAILED_CTX,
    'failed_context_total': sum(FAILED_CTX.values()),
    'failed_alone_by_target': FAILED_ALONE,
    'failed_alone_total': sum(FAILED_ALONE.values()),
    'failed_total_by_target': FAILED_TOTAL,
    'failed_by_slot': {
        k: sum(not g['passed'] for (b, a), v in G_CTX.items() if SLOT[(b, a)] == k for g in v.values())
        for k in SLOTS
    },
    'failed_rescore': 'K in the record is inf for failed games; kcalib.rescore sums all 40 turns (no SUBMIT), '
                      'equal to the record K_partial under the identity map: a partial cost, a lower bound.',
}

main, P_main, H_main = analyse(G, True, TARGETS)
OUT['main'] = main

# Q11b reference on the identical pipeline (same alone games, for exact comparison and figure)
V11 = view(G11, True, TARGETS)
P_q11b = pairs_of(V11)
pr_q13 = {(b, a): lr for b, a, lr, *_ in P_main}
pr_q11b = {(b, a): lr for b, a, lr, *_ in P_q11b}
q11b_pooled, q11b_fe = slopes([(b, COS[(b, a)], lr) for b, a, lr, *_ in P_q11b])
OUT['q11b_ref'] = {
    'slope_pooled_per_0.1cos': round(q11b_pooled, 4),
    'slope_fe_per_0.1cos': round(q11b_fe, 4),
    'slot_mean_ln_ratio': {
        k: round(float(np.mean([lr for b, a, lr, *_ in P_q11b if SLOT[(b, a)] == k])), 4) for k in SLOTS
    },
}

# S4: noise floor vs observed variance and sensitivity
fail_any = [b for b in TARGETS if FAILED_TOTAL[b] > 0]
fail_q11b_three = [b for b in TARGETS if FAILED_CTX[b] > 1]
OUT['S4'] = {
    'a_failed_included': {
        k: main[k] for k in ('targets', 'pairs', 'games', 'P1', 'P2', 'verdict_pooled', 'verdict_fe',
                             'far_slot', 'noise', 'variance', 'slot_mean_ln_ratio')
    },
    'failure_targets_any': fail_any,
    'failure_targets_gt1': fail_q11b_three,
}
for tag, inc, tl in (
    ('b_failed_excluded', False, TARGETS),
    ('c_no_any_failure_targets', True, [b for b in TARGETS if b not in fail_any]),
    ('d_no_three_heavy_failure_targets', True, [b for b in TARGETS if b not in fail_q11b_three]),
):
    o, _, _ = analyse(G, inc, tl)
    OUT['S4'][tag] = {
        k: o[k] for k in ('targets', 'pairs', 'games', 'P1', 'P2', 'verdict_pooled', 'verdict_fe',
                          'far_slot', 'noise', 'variance', 'slot_mean_ln_ratio')
    }


# ---------- S1: keep-A minus kpg3 (paired by pair and seed) ----------
pair_diff_paired = {}   # (b, a) -> mean_s [ln K_keepA(s) - ln K_kpg3(s)]
pair_diff_lnmean = {}   # (b, a) -> ln(mean_s K_keepA(s) / mean_s K_kpg3(s)) == ln_ratio_keepA - ln_ratio_kpg3
game_diffs = []
for b in TARGETS:
    for a in CELLS[b]:
        ds = [math.log(G[(b, a)][s]['K']) - math.log(G11[(b, a)][s]['K']) for s in SEEDS]
        pair_diff_paired[(b, a)] = st.mean(ds)
        pair_diff_lnmean[(b, a)] = pr_q13[(b, a)] - pr_q11b[(b, a)]
        for s, d in zip(SEEDS, ds):
            game_diffs.append((b, a, s, SLOT[(b, a)], d))

pair_kept_q11b = {(b, a): sum(g['rel'] <= 3 for g in G11[(b, a)].values()) * 2 > len(G11[(b, a)])
                  for b in TARGETS for a in CELLS[b]}
pair_kept_q13 = {(b, a): sum(g['rel'] <= 3 for g in G[(b, a)].values()) * 2 > len(G[(b, a)])
                 for b in TARGETS for a in CELLS[b]}

# Cluster bootstrap for S1: resample targets B with replacement, and within each (B, A) resample seeds s with
# replacement jointly (paired on the same seed s for keepA and kpg3).
bs_s1_paired = {k: [] for k in SLOTS + ['all', 'dropped_q11b']}
bs_s1_lnmean = {k: [] for k in SLOTS + ['all', 'dropped_q11b']}
for _ in range(NB):
    draw_t = rng.choice(TARGETS, len(TARGETS))
    acc_p = {k: [] for k in bs_s1_paired}
    acc_m = {k: [] for k in bs_s1_lnmean}
    for b in draw_t:
        for a in CELLS[b]:
            ss = rng.choice(SEEDS, len(SEEDS))
            dp = float(np.mean([math.log(G[(b, a)][int(s)]['K']) - math.log(G11[(b, a)][int(s)]['K']) for s in ss]))
            dm = math.log(
                float(np.mean([G[(b, a)][int(s)]['K'] for s in ss]))
                / float(np.mean([G11[(b, a)][int(s)]['K'] for s in ss]))
            )
            sl = SLOT[(b, a)]
            acc_p[sl].append(dp)
            acc_m[sl].append(dm)
            acc_p['all'].append(dp)
            acc_m['all'].append(dm)
            if not pair_kept_q11b[(b, a)]:
                acc_p['dropped_q11b'].append(dp)
                acc_m['dropped_q11b'].append(dm)
    for k in bs_s1_paired:
        if acc_p[k]:
            bs_s1_paired[k].append(float(np.mean(acc_p[k])))
            bs_s1_lnmean[k].append(float(np.mean(acc_m[k])))


def s1_summary(keys, tag):
    vp = [pair_diff_paired[k] for k in keys]
    vm = [pair_diff_lnmean[k] for k in keys]
    vg = [d for b, a, _, _, d in game_diffs if (b, a) in set(keys)]
    mp = st.mean(vp)
    mm = st.mean(vm)
    return {
        'pairs': len(vp),
        'games': len(vg),
        'mean_ln_diff_paired': round(mp, 4),
        'ratio_paired': round(math.exp(mp), 3),
        'ci_ln_paired': ci(bs_s1_paired[tag]),
        'mean_ln_diff_of_means': round(mm, 4),
        'ratio_of_means': round(math.exp(mm), 3),
        'ci_ln_of_means': ci(bs_s1_lnmean[tag]),
        'ttest_p_pairs': round(float(stats.ttest_1samp(vp, 0.0).pvalue), 4),
        'wilcoxon_p_pairs': round(float(stats.wilcoxon(vp).pvalue), 4),
    }


OUT['S1'] = {
    'by_slot': {
        sl: {
            **s1_summary([(b, a) for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl], sl),
            'mean_cos': round(st.mean(COS[(b, a)] for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl), 3),
            'keepA_ln_ratio': main['slot_mean_ln_ratio'][sl]['mean_ln'],
            'keepA_ratio': main['slot_mean_ln_ratio'][sl]['ratio'],
            'keepA_ci_ln': main['slot_mean_ln_ratio'][sl]['ci_ln'],
            'kpg3_ln_ratio': round(OUT['q11b_ref']['slot_mean_ln_ratio'][sl], 4),
            'kpg3_ratio': round(math.exp(OUT['q11b_ref']['slot_mean_ln_ratio'][sl]), 3),
        } for sl in SLOTS
    },
    'all_40_pairs': s1_summary([(b, a) for b in TARGETS for a in CELLS[b]], 'all'),
    'dropped_in_q11b_36_pairs': s1_summary(
        [(b, a) for b in TARGETS for a in CELLS[b] if not pair_kept_q11b[(b, a)]], 'dropped_q11b'
    ),
    'far_slot_keepA': main['far_slot'],
    'max_pair_ratio_keepA': round(math.exp(max(pr_q13.values())), 3),
    'pairs_gt_1.5x_keepA': int(sum(math.exp(v) > 1.5 for v in pr_q13.values())),
    'pairs_gt_2.0x_keepA': int(sum(math.exp(v) > 2.0 for v in pr_q13.values())),
}


# ---------- S2: relation answers Q13 vs Q11b ----------
SCR = {}
for f in glob.glob(f'{ROOT}/runs/relq/*.json'):
    x = json.load(open(f))
    if (x['B'], x['A']) in COS:
        SCR.setdefault((x['B'], x['A']), {})[x['seed']] = x['category']

exact_games, cat13_games = 0, 0
moved_pairs = []
for b in TARGETS:
    for a in CELLS[b]:
        c11 = [G11[(b, a)][s]['rel'] for s in SEEDS]
        c13 = [G[(b, a)][s]['rel'] for s in SEEDS]
        for r11, r13 in zip(c11, c13):
            exact_games += int(r11 == r13)
            cat13_games += int((r11 <= 3) == (r13 <= 3))
        if c11 != c13:
            moved_pairs.append({
                'B': b,
                'A': a,
                'slot': SLOT[(b, a)],
                'cos': COS[(b, a)],
                'q11b_categories': c11,
                'q13_categories': c13,
                'majority_moved': bool((sum(v <= 3 for v in c11) >= 2) != (sum(v <= 3 for v in c13) >= 2)),
                'q12_screen': [SCR[(b, a)][s] for s in sorted(SCR[(b, a)])] if (b, a) in SCR else None,
            })

# Within-Q13 relation statistics
ctx13 = [(b, a, s, G[(b, a)][s]) for b in TARGETS for a in CELLS[b] for s in SEEDS]
ag13_exact, ag13_13, n_sp = 0, 0, 0
for b in TARGETS:
    for a in CELLS[b]:
        cs = [G[(b, a)][s]['rel'] for s in SEEDS]
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                n_sp += 1
                ag13_exact += int(cs[i] == cs[j])
                ag13_13 += int((cs[i] <= 3) == (cs[j] <= 3))

OUT['S2'] = {
    'paired_games': 120,
    'exact_agreement_games': exact_games,
    'exact_agreement_rate': round(exact_games / 120, 4),
    'cat13_vs_45_agreement_games': cat13_games,
    'cat13_vs_45_agreement_rate': round(cat13_games / 120, 4),
    'pair_majority_13_agreement': sum(pair_kept_q11b[k] == pair_kept_q13[k] for k in pair_kept_q11b),
    'pairs_with_any_seed_move': len(moved_pairs),
    'moved_pairs': moved_pairs,
    'q13_cat13_games': sum(g['rel'] <= 3 for *_, g in ctx13),
    'q11b_cat13_games': sum(G11[(b, a)][s]['rel'] <= 3 for b in TARGETS for a in CELLS[b] for s in SEEDS),
    'q13_within_seed_agreement_exact': round(ag13_exact / n_sp, 4),
    'q13_within_seed_agreement_cat13': round(ag13_13 / n_sp, 4),
    'q13_spearman_category_cos': round(
        float(stats.spearmanr([COS[(b, a)] for b, a, *_ in ctx13], [g['rel'] for *_, g in ctx13])[0]), 3
    ),
    'q13_by_slot': {
        sl: {
            'mean_category': round(st.mean(g['rel'] for b, a, _, g in ctx13 if SLOT[(b, a)] == sl), 2),
            'cat13_games': sum(g['rel'] <= 3 for b, a, _, g in ctx13 if SLOT[(b, a)] == sl),
            'counts': {str(i): sum(g['rel'] == i for b, a, _, g in ctx13 if SLOT[(b, a)] == sl) for i in range(1, 6)},
        } for sl in SLOTS
    },
}


# ---------- S3: rank-1 split-half and ratio by relation category (1-3 vs 4-5) under keep-A ----------
rel_r1_q13, _ = reliability(view(G, True, TARGETS), TARGETS, slot_filter='1')
rel_r1_q11b, _ = reliability(V11, TARGETS, slot_filter='1')

mu_alone = {b: st.mean(g['K'] for g in G[(b, None)].values()) for b in TARGETS}
g_cat13 = [math.log(g['K'] / mu_alone[b]) for b, a, s, g in ctx13 if g['rel'] <= 3]
g_cat45 = [math.log(g['K'] / mu_alone[b]) for b, a, s, g in ctx13 if g['rel'] >= 4]
p_cat13_q13 = [pr_q13[k] for k in pr_q13 if pair_kept_q13[k]]
p_cat45_q13 = [pr_q13[k] for k in pr_q13 if not pair_kept_q13[k]]
p_cat13_q11b = [pr_q13[k] for k in pr_q13 if pair_kept_q11b[k]]
p_cat45_q11b = [pr_q13[k] for k in pr_q13 if not pair_kept_q11b[k]]

within_cat_diffs = []
for b in TARGETS:
    kk = [pr_q13[(b, a)] for a in CELLS[b] if pair_kept_q13[(b, a)]]
    dd = [pr_q13[(b, a)] for a in CELLS[b] if not pair_kept_q13[(b, a)]]
    if kk and dd:
        within_cat_diffs.append({'B': b, 'diff_ln': round(st.mean(kk) - st.mean(dd), 4)})

OUT['S3'] = {
    'rank1_split_half_keepA': rel_r1_q13['pooled'],
    'rank1_split_half_kpg3': rel_r1_q11b['pooled'],
    'by_q13_category_games': {
        'cat13_games': len(g_cat13),
        'cat45_games': len(g_cat45),
        'cat13_mean_ln_ratio': round(st.mean(g_cat13), 4),
        'cat13_ratio': round(math.exp(st.mean(g_cat13)), 3),
        'cat13_sd': round(st.stdev(g_cat13), 4),
        'cat45_mean_ln_ratio': round(st.mean(g_cat45), 4),
        'cat45_ratio': round(math.exp(st.mean(g_cat45)), 3),
        'cat45_sd': round(st.stdev(g_cat45), 4),
        'mannwhitney_p_games': round(float(stats.mannwhitneyu(g_cat13, g_cat45).pvalue), 4),
    },
    'by_q13_majority_pairs': {
        'cat13_pairs': len(p_cat13_q13),
        'cat45_pairs': len(p_cat45_q13),
        'cat13_mean_ln_ratio': round(st.mean(p_cat13_q13), 4),
        'cat13_ratio': round(math.exp(st.mean(p_cat13_q13)), 3),
        'cat45_mean_ln_ratio': round(st.mean(p_cat45_q13), 4),
        'cat45_ratio': round(math.exp(st.mean(p_cat45_q13)), 3),
        'cat13_rows': [
            {
                'B': k[0], 'A': k[1], 'cos': COS[k],
                'keepA_ln_ratio': round(pr_q13[k], 4), 'keepA_ratio': round(math.exp(pr_q13[k]), 3),
                'kpg3_ln_ratio': round(pr_q11b[k], 4), 'kpg3_ratio': round(math.exp(pr_q11b[k]), 3),
                'q13_categories': [G[k][s]['rel'] for s in SEEDS],
            } for k in pr_q13 if pair_kept_q13[k]
        ],
        'within_target_cat13_minus_cat45': within_cat_diffs,
    },
    'by_q11b_majority_pairs_under_keepA': {
        'cat13_pairs': len(p_cat13_q11b),
        'cat45_pairs': len(p_cat45_q11b),
        'cat13_mean_ln_ratio': round(st.mean(p_cat13_q11b), 4),
        'cat13_ratio': round(math.exp(st.mean(p_cat13_q11b)), 3),
        'cat45_mean_ln_ratio': round(st.mean(p_cat45_q11b), 4),
        'cat45_ratio': round(math.exp(st.mean(p_cat45_q11b)), 3),
        'cat45_36pairs_slope_pooled_fe': [
            round(v, 4) for v in slopes([(k[0], COS[k], pr_q13[k]) for k in pr_q13 if not pair_kept_q11b[k]])
        ],
    },
}


# ---------- S5: turn counts ----------
alone_turns = [G[(b, None)][s]['turns'] for b in TARGETS for s in SEEDS]
bs_turns_diff = {k: [] for k in SLOTS + ['all']}
bs_alone_turns = []
for _ in range(NB):
    draw_t = rng.choice(TARGETS, len(TARGETS))
    acc = {k: [] for k in bs_turns_diff}
    at = []
    for b in draw_t:
        ss_u = rng.choice(SEEDS, len(SEEDS))
        at += [G[(b, None)][int(s)]['turns'] for s in ss_u]
        for a in CELLS[b]:
            ss = rng.choice(SEEDS, len(SEEDS))
            dt = float(np.mean([G[(b, a)][int(s)]['turns'] - G11[(b, a)][int(s)]['turns'] for s in ss]))
            acc[SLOT[(b, a)]].append(dt)
            acc['all'].append(dt)
    bs_alone_turns.append(float(np.mean(at)))
    for k in bs_turns_diff:
        bs_turns_diff[k].append(float(np.mean(acc[k])))

OUT['S5'] = {
    'alone_mean_turns': round(st.mean(alone_turns), 2),
    'alone_sd_turns': round(st.stdev(alone_turns), 2),
    'alone_ci_turns': [round(float(q), 2) for q in np.percentile(bs_alone_turns, [2.5, 97.5])],
    'alone_games': len(alone_turns),
    'all_context': {
        'keepA_mean_turns': round(st.mean(G[(b, a)][s]['turns'] for b in TARGETS for a in CELLS[b] for s in SEEDS), 2),
        'kpg3_mean_turns': round(st.mean(G11[(b, a)][s]['turns'] for b in TARGETS for a in CELLS[b] for s in SEEDS), 2),
        'diff_keepA_minus_kpg3': round(
            st.mean(G[(b, a)][s]['turns'] - G11[(b, a)][s]['turns'] for b in TARGETS for a in CELLS[b] for s in SEEDS), 2
        ),
        'diff_ci': [round(float(q), 2) for q in np.percentile(bs_turns_diff['all'], [2.5, 97.5])],
        'games': 120,
    },
    'by_slot': {},
    'both_passed_by_slot': {},
}
for sl in SLOTS:
    t13 = [G[(b, a)][s]['turns'] for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl for s in SEEDS]
    t11 = [G11[(b, a)][s]['turns'] for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl for s in SEEDS]
    OUT['S5']['by_slot'][sl] = {
        'keepA_mean_turns': round(st.mean(t13), 2),
        'kpg3_mean_turns': round(st.mean(t11), 2),
        'diff_keepA_minus_kpg3': round(st.mean(a - b for a, b in zip(t13, t11)), 2),
        'diff_ci': [round(float(q), 2) for q in np.percentile(bs_turns_diff[sl], [2.5, 97.5])],
        'keepA_failed': sum(not G[(b, a)][s]['passed'] for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl for s in SEEDS),
        'kpg3_failed': sum(not G11[(b, a)][s]['passed'] for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl for s in SEEDS),
        'games': len(t13),
    }
    both_ok = [(G[(b, a)][s]['turns'], G11[(b, a)][s]['turns'])
               for b in TARGETS for a in CELLS[b] if SLOT[(b, a)] == sl for s in SEEDS
               if G[(b, a)][s]['passed'] and G11[(b, a)][s]['passed']]
    OUT['S5']['both_passed_by_slot'][sl] = {
        'paired_games': len(both_ok),
        'keepA_mean_turns': round(st.mean(x for x, _ in both_ok), 2),
        'kpg3_mean_turns': round(st.mean(y for _, y in both_ok), 2),
        'diff_keepA_minus_kpg3': round(st.mean(x - y for x, y in both_ok), 2),
    }


# ---------- Rows for fig_emb_keep.py ----------
OUT['pairs'] = [
    {
        'B': b,
        'A': a,
        'slot': SLOT[(b, a)],
        'cos': COS[(b, a)],
        'ln_ratio': round(lr, 4),
        'ln_ratio_kpg3': round(pr_q11b[(b, a)], 4),
        'diff_ln_paired': round(pair_diff_paired[(b, a)], 4),
        'diff_ln_mean': round(pair_diff_lnmean[(b, a)], 4),
        'nA': nA,
        'nB': nB,
        'kept_q13': pair_kept_q13[(b, a)],
        'kept_q11b': pair_kept_q11b[(b, a)],
        'categories_q13': [G[(b, a)][s]['rel'] for s in SEEDS],
        'categories_q11b': [G11[(b, a)][s]['rel'] for s in SEEDS],
        'failed_q13': sum(not G[(b, a)][s]['passed'] for s in SEEDS),
        'failed_q11b': sum(not G11[(b, a)][s]['passed'] for s in SEEDS),
        'halves': {k: [round(h[0][(b, a)], 4), round(h[1][(b, a)], 4)] for k, h in H_main.items()},
    }
    for b, a, lr, nA, nB in P_main
]
OUT['alone'] = {
    b: {
        'mean_K': round(mu_alone[b], 1),
        'K_by_seed': {s: round(G[(b, None)][s]['K'], 1) for s in SEEDS},
        'failed': FAILED_ALONE[b],
    }
    for b in TARGETS
}


# ---------- Independent second recomputation of headline slope and split-half ----------
def _verify_independent(out_dict):
    cells_raw = json.load(open(f'{ROOT}/specs/emb_range_cells.json'))

    def cost_from_scratch(path):
        rec = json.load(open(path))
        total_bits = 0.0
        for turn in rec['turns']:
            p_raw = min(0.999, max(0.001, float(turn['p_submit'])))
            logit_p = math.log(p_raw / (1.0 - p_raw))
            p_mapped = 1.0 / (1.0 + math.exp(-(-1.0 + 1.0 * logit_p)))
            if turn.get('outcome') == 'SUBMIT':
                return total_bits - math.log2(p_mapped)
            total_bits += -math.log2(1.0 - p_mapped)
            for q, ans in zip(turn['questions'], turn.get('answers') or []):
                opts = q['options']
                if q.get('fixed'):
                    probs = [float(o['p']) for o in opts]
                else:
                    unnorm = [max(1e-4, float(o['p'])) ** (1.0 / 0.7) for o in opts]
                    s_u = sum(unnorm)
                    probs = [u / s_u for u in unnorm]
                    if 'none of the above' in opts[-1]['text'].lower() and probs[-1] < 0.5:
                        rem = sum(probs[:-1])
                        probs = [u * 0.5 / rem for u in probs[:-1]] + [0.5]
                total_bits += -math.log2(probs[int(ans) - 1])
        return total_bits

    cos_list, y_list, grp_list = [], [], []
    one_s = {1: [], 2: [], 3: []}
    t_ids = list(cells_raw.keys())
    for ti, b in enumerate(t_ids):
        k_alone = {s: cost_from_scratch(f'{ROOT}/runs/emb_range/{b}__none__s{s}.json') for s in (1, 2, 3)}
        mean_alone = (k_alone[1] + k_alone[2] + k_alone[3]) / 3.0
        for a, cval in cells_raw[b].items():
            k_ctx = {s: cost_from_scratch(f'{ROOT}/runs/emb_keep/{b}__{a}__s{s}.json') for s in (1, 2, 3)}
            mean_ctx = (k_ctx[1] + k_ctx[2] + k_ctx[3]) / 3.0
            cos_list.append(float(cval))
            y_list.append(math.log(mean_ctx / mean_alone))
            grp_list.append(ti)
            for s in (1, 2, 3):
                one_s[s].append(math.log(k_ctx[s] / k_alone[s]))

    cx = np.array(cos_list, dtype=float)
    cy = np.array(y_list, dtype=float)
    mx, my = cx.mean(), cy.mean()
    slope_pooled_ind = float(((cx - mx) * (cy - my)).sum() / ((cx - mx) ** 2).sum() * 0.1)

    # Fixed-effects OLS via explicit dummy design matrix [cos, I(target=0), ..., I(target=7)]
    X_fe = np.zeros((len(cx), 1 + len(t_ids)), dtype=float)
    X_fe[:, 0] = cx
    for row_i, ti in enumerate(grp_list):
        X_fe[row_i, 1 + ti] = 1.0
    beta_fe, *_ = np.linalg.lstsq(X_fe, cy, rcond=None)
    slope_fe_ind = float(beta_fe[0] * 0.1)

    # Split-half pooled and within-target via explicit scipy.stats.pearsonr
    rs_pooled, rs_within = [], []
    grp_arr = np.array(grp_list)
    for s, t in ((1, 2), (1, 3), (2, 3)):
        u = np.array(one_s[s], dtype=float)
        v = np.array(one_s[t], dtype=float)
        rs_pooled.append(float(stats.pearsonr(u, v).statistic))
        ud = np.array([u[i] - u[grp_arr == grp_arr[i]].mean() for i in range(len(u))])
        vd = np.array([v[i] - v[grp_arr == grp_arr[i]].mean() for i in range(len(v))])
        rs_within.append(float(stats.pearsonr(ud, vd).statistic))
    split_pooled_ind = sum(rs_pooled) / 3.0
    split_within_ind = sum(rs_within) / 3.0

    # Assert exact match with main pipeline values (both unrounded via recomputing and rounded in OUT)
    p_main_rows = [(b, COS[(b, a)], lr) for b, a, lr, *_ in P_main]
    p_pooled, p_fe = slopes(p_main_rows)
    assert math.isclose(slope_pooled_ind, p_pooled, abs_tol=1e-12), (slope_pooled_ind, p_pooled)
    assert math.isclose(slope_fe_ind, p_fe, abs_tol=1e-12), (slope_fe_ind, p_fe)
    assert round(slope_pooled_ind, 4) == out_dict['main']['P1']['slope_pooled_per_0.1cos']
    assert round(slope_fe_ind, 4) == out_dict['main']['P1']['slope_fe_per_0.1cos']
    assert round(split_pooled_ind, 3) == out_dict['main']['P2']['pooled']['one_seed_r']
    assert round(split_within_ind, 3) == out_dict['main']['P2']['within_target']['one_seed_r']
    return {
        'verified': True,
        'slope_pooled_per_0.1cos': round(slope_pooled_ind, 6),
        'slope_fe_per_0.1cos': round(slope_fe_ind, 6),
        'split_half_pooled_r': round(split_pooled_ind, 6),
        'split_half_within_r': round(split_within_ind, 6),
    }


OUT['independent_check'] = _verify_independent(OUT)

json.dump(OUT, open(f'{ROOT}/data/emb_keep_eval.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in OUT.items() if k not in ('pairs',)}, indent=1))
