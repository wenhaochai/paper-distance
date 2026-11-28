"""Offline re-pricing: a fixed map from the generator's stated probabilities to the prices actually charged.

A fixed map is a valid code (both sides know it), so the re-priced K is a true code length. The game path does not
change (the generator never sees prices; the guide sees them but answers the truth), so recorded runs can be
re-scored without new Carbon calls.

Map (per question; fixed relation questions are left as recorded):
  1. Temperature T on all options: q_i ∝ p_i^(1/T).
  2. None-of-the-above floor r: q_none = max(r, q_none), concrete options rescaled to the rest.
  3. Uniform mix eps: q = (1-eps) q + eps / k.
  submit: logit(ps') = a + b logit(ps), each turn's continue cost -log2(1-ps') and the final submit cost -log2(ps').

Usage: kcalib.py fit SPEC DIR [DIR...]           grid-search the map on SPEC tuples of DIR runs
       kcalib.py eval SPEC 'T,r,eps,a,b' DIR...   total bits of SPEC tuples under one map, vs. the recorded prices
"""
import glob, itertools, json, math, statistics as st, sys


def lg(p):
    return math.log(p / (1 - p))


def sig(z):
    return 1 / (1 + math.exp(-z))


def remap(opts, T, r, eps):
    ps = [max(1e-4, o['p']) ** (1 / T) for o in opts]
    z = sum(ps); ps = [p / z for p in ps]
    if 'none of the above' in opts[-1]['text'].lower() and ps[-1] < r:
        zc = sum(ps[:-1]); ps = [p * (1 - r) / zc for p in ps[:-1]] + [r]
    k = len(ps)
    return [(1 - eps) * p + eps / k for p in ps]


def rescore(x, m):
    T, r, eps, a, b = m
    K = 0.0
    for t in x['turns']:
        ps = min(0.999, max(0.001, t['p_submit']))
        ps = sig(a + b * lg(ps))
        if t.get('outcome') == 'SUBMIT':
            return K - math.log2(ps)
        K += -math.log2(1 - ps)
        for q, ans in zip(t['questions'], t.get('answers') or []):
            pr = [o['p'] for o in q['options']] if q.get('fixed') else remap(q['options'], T, r, eps)
            K += -math.log2(pr[ans - 1])
    return K  # failed: partial K


def load(spec, dirs):
    tuples = {(j['target'], j['context']) for j in json.load(open(spec))}
    R = {}
    for d in dirs:
        for f in glob.glob(f'{d}/*.json'):
            x = json.load(open(f))
            if (x['target'], x['context']) in tuples and x['status'] != 'running':
                R.setdefault((x['target'], x['context']), []).append(x)
    return R


def total(R, m):
    return sum(st.mean(rescore(x, m) for x in v) for v in R.values())


def noise(R, m):
    v = [abs(math.log2(rescore(a, m) / rescore(b, m))) for a, b in (sorted(v, key=lambda x: x['seed'])[:2] for v in R.values() if len(v) >= 2)]
    return 2 ** st.median(v) if v else float('nan')


ID = (1.0, 0.0, 0.0, 0.0, 1.0)
if __name__ == '__main__':
    mode, spec = sys.argv[1], sys.argv[2]
    if mode == 'fit':
        R = load(spec, sys.argv[3:])
        print(f'{len(R)} tuples, recorded prices {total(R, ID):.0f} bits, noise x{noise(R, ID):.2f}')
        best = []
        for T, r, eps, a, b in itertools.product([0.4, 0.5, 0.6, 0.7, 0.8, 1], [0, 0.4, 0.5, 0.6, 0.7], [0, 0.02],
                                                 [-2.5, -2, -1.5, -1, -0.5, 0], [0.5, 0.75, 1, 1.25]):
            m = (T, r, eps, a, b)
            best.append((total(R, m), m))
        best.sort()
        for k, m in best[:8]:
            print(f'{k:7.0f}  T={m[0]} r={m[1]} eps={m[2]} a={m[3]} b={m[4]}  noise x{noise(R, m):.2f}')
    else:
        m = tuple(float(v) for v in sys.argv[3].split(','))
        for d in sys.argv[4:]:
            R = load(spec, [d])
            print(f'{d:22s} {len(R)} tuples | recorded {total(R, ID):6.0f} bits noise x{noise(R, ID):.2f} | '
                  f'mapped {total(R, m):6.0f} bits noise x{noise(R, m):.2f}')
