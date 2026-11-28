"""Compare protocols on the iteration bench. Usage: kcompare.py SPEC.json NAME=DIR [NAME=DIR ...]
Per protocol: runs found, pass rate, total bits (sum over bench tuples of the seed mean; a failed run counts its K when
cut), None-of-the-above rate vs its mean stated p, share of bits on None answers, seed noise (median |log2 K1/K2|),
K(B|A)/K(B) for close and far contexts, calls per run.
"""
import glob, json, math, os, statistics as st, sys

CLOSE = {frozenset(p) for p in [("2606.11324", "2607.17977"), ("2605.03042", "2608.11924"), ("2603.24414", "2605.29801"), ("2607.19191", "2608.13546"),
                                ('2603.04448', '2609.02749'), ('2607.05394', '2608.31046'), ('2604.20796', '2605.12500'),
                                ('2607.02512', '2609.04199')]}
spec = json.load(open(sys.argv[1]))
tuples = sorted({(j['target'], j['context']) for j in spec}, key=str)


def kval(d):
    return d['K'] if d['status'] == 'passed' else d.get('K_partial', 0.0)


for arg in sys.argv[2:]:
    name, d = arg.split('=', 1)
    R, runs = {}, []
    for f in glob.glob(f'{d}/*.json'):
        x = json.load(open(f))
        if (x['target'], x['context']) in tuples and x['status'] != 'running':
            R.setdefault((x['target'], x['context']), {})[x['seed']] = x
            runs.append(x)
    if not runs:
        print(name, 'no runs'); continue
    nq = nn = 0; pn = 0.0; bits = bnone = 0.0
    for x in runs:
        for t in x['turns']:
            for q, a in zip(t['questions'], t.get('answers') or []):
                o = q['options']
                b = -math.log2(o[a - 1]['p']); bits += b
                if q.get('fixed') or 'none of the above' not in o[-1]['text'].lower():
                    continue
                nq += 1; pn += o[-1]['p']
                if a == len(o):
                    nn += 1; bnone += b
    mean = {k: st.mean(kval(x) for x in v.values()) for k, v in R.items()}
    noise = [abs(math.log2(kval(v[1]) / kval(v[2]))) for v in R.values() if 1 in v and 2 in v]
    ratio = {'close': [], 'far': []}
    for (t, c), m in mean.items():
        if c and (t, None) in mean:
            ratio['close' if frozenset((t, c)) in CLOSE else 'far'].append(m / mean[(t, None)])
    passed = sum(x['status'] == 'passed' for x in runs)
    calls = st.mean(x['stats'].get('calls', 0) for x in runs)
    print(f"{name:10s} runs {len(runs):2d}/{len(tuples)*2} pass {passed/len(runs):.0%} | total {sum(mean.values()):6.0f} bits over "
          f"{len(mean)} tuples | None {nn}/{nq}={nn/max(nq,1):.0%} at mean p {pn/max(nq,1):.2f}, {bnone/max(bits,1):.0%} of answer bits | "
          f"seed noise x{2**st.median(noise) if noise else float('nan'):.2f} | K(B|A)/K(B) close "
          + ' '.join(f'{r:.2f}' for r in sorted(ratio['close'])) + ' far ' + ' '.join(f'{r:.2f}' for r in sorted(ratio['far']))
          + f" | calls/run {calls:.0f}")
    if '-v' in sys.argv[2:] or os.environ.get('KV'):
        for k in tuples:
            if k in mean:
                print('   ', k, ' '.join(f"s{s}={kval(v):.0f}{'' if v['status']=='passed' else '*'}" for s, v in sorted(R[k].items())))
