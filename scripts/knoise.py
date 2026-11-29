"""Seed noise of the game cost and how it shrinks with the number of seeds.
Usage: knoise.py   (reads every finished pair of seeds in runs/*; prints per-group noise, a resampling estimate of the
K(B|A)/K(B) interval for n seeds, and calls per game)

Model: ln K = mu(condition) + e, e iid across seeds. With 2 seeds, d = ln K1 - ln K2 has var 2 s^2, so s^2 = mean(d^2)/2.
The direction ratio R = mean(K(B|A) seeds) / mean(K(B) seeds); its spread for n seeds each is found by resampling the
pooled residuals (e = +-d/2 * sqrt(2), which has variance s^2) under R = 1."""
import glob, json, math, os, random, statistics as st, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {'val2': ('kpg2', 'bench'), 'val3': ('kpg3', 'bench'), 'bench_kpg4': ('kpg4', 'bench'),
        'heldout_kpg2': ('kpg2', 'heldout'), 'heldout_kpg3': ('kpg3', 'heldout')}
# bench_kpg3 only adds 6 own games to val2 (unconditional) and val3; val3 holds the other kpg3 conditions
SETS['bench_kpg3'] = ('kpg3', 'bench')


def kv(x):
    return x['K'] if x['status'] == 'passed' else x.get('K_partial', 0.0)


pairs = []   # (protocol, set, kind, k1, k2, both_passed, calls1, calls2)
seen = set()
for d, (proto, sset) in SETS.items():
    by = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        real = os.path.realpath(f)
        x = json.load(open(f))
        if x['status'] == 'running':
            continue
        by.setdefault((x['target'], x['context']), {})[x['seed']] = (x, real)
    for (t, c), v in by.items():
        if len(v) < 2:
            continue
        (x1, r1), (x2, r2) = v[1], v[2]
        if (r1, r2) in seen:
            continue
        seen.add((r1, r2))
        kind = 'none' if c is None else 'self' if c == t else 'ctx'
        if kind == 'self':
            continue
        drop = bool(x1.get('context_dropped')) and bool(x2.get('context_dropped'))
        pairs.append(dict(proto=proto, set=sset, kind='drop' if drop else kind, k1=kv(x1), k2=kv(x2),
                          passed=x1['status'] == x2['status'] == 'passed', calls=(x1['stats'].get('calls', 0), x2['stats'].get('calls', 0)), t=t, c=c))


def s_of(ps):
    ds = [math.log(p['k1'] / p['k2']) for p in ps]
    return math.sqrt(st.mean(d * d for d in ds) / 2), ds


print(f'{len(pairs)} pairs of seeds')
for key in ('proto', 'set', 'kind'):
    for g in sorted({p[key] for p in pairs}):
        ps = [p for p in pairs if p[key] == g]
        s, ds = s_of(ps)
        print(f'  {key}={g:8s} n={len(ps):3d}  s={s:.3f}  median seed ratio x{math.exp(st.median(abs(d) for d in ds)):.2f}')
for g in [('kpg3', 'bench'), ('kpg3', 'heldout'), ('kpg2', 'bench'), ('kpg2', 'heldout')]:
    ps = [p for p in pairs if (p['proto'], p['set']) == g]
    s, ds = s_of(ps); sp, _ = s_of([p for p in ps if p['passed']])
    print(f'  {g}: n={len(ps)} s={s:.3f} (both passed only: s={sp:.3f}, n={sum(p["passed"] for p in ps)})')
# does the noise grow with K?
ps = sorted(pairs, key=lambda p: math.log(p['k1'] * p['k2']))
h = len(ps) // 2
print('  low-K half s=%.3f, high-K half s=%.3f' % (s_of(ps[:h])[0], s_of(ps[h:])[0]))
# shape: kurtosis of d and the largest seed ratios
_, ds = s_of(pairs)
m2 = st.mean(d * d for d in ds); m4 = st.mean(d ** 4 for d in ds)
print('  kurtosis of d: %.2f (normal 3)' % (m4 / m2 ** 2), ' largest seed ratios:', sorted(round(math.exp(abs(d)), 2) for d in ds)[-5:])

# resampling: 95% interval of R under R = 1, n seeds per side, per set (kpg3)
random.seed(0)
out = {}
for g in ('bench', 'heldout'):
    ps = [p for p in pairs if p['proto'] == 'kpg3' and p['set'] == g]
    _, ds = s_of(ps)
    res = [sgn * d / 2 * math.sqrt(2) for d in ds for sgn in (1, -1)]
    for n in (1, 2, 3, 4, 6, 8, 12, 16):
        rs = []
        for _ in range(20000):
            a = st.mean(math.exp(random.choice(res)) for _ in range(n))
            b = st.mean(math.exp(random.choice(res)) for _ in range(n))
            rs.append(math.log(a / b))
        rs.sort()
        lo, hi = math.exp(rs[int(0.025 * len(rs))]), math.exp(rs[int(0.975 * len(rs))])
        out.setdefault(g, []).append((n, lo, hi))
        print(f'  kpg3 {g:8s} n={n:2d}: R=1 reads as {lo:.2f} to {hi:.2f} (95%); sd of ln R {st.pstdev(rs):.3f}')
calls = {}
for g in ('bench', 'heldout'):
    cs = [c for p in pairs if p['proto'] == 'kpg3' and p['set'] == g for c in p['calls']]
    calls[g] = st.mean(cs)
    print(f'  kpg3 {g}: {st.mean(cs):.0f} calls per game (median {st.median(cs):.0f})')
json.dump({'interval': out, 'calls': calls, 'pairs': pairs}, open(f'{ROOT}/data/noise.json', 'w'))
