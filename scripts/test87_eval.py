"""Gemini 4 Carbon on test87 (original Priced Guidance scaffold) vs the paper's published models.

Carbon costs are put on the paper's accounting (paper/README.md, tools/rebuild_paper_results.py):
  directional = score.json K (occurrence-prior-v2) + mixture-judge-v1 correction of the terminal submission;
  essence     = the same for the promoted run + promotion-cost-v1 bits (tools/promotion_cost.py).
A failed target costs infinity; the paper's median is the 44th of 87 ordered costs (failures included).
Writes data/test87_eval.json. Offline: reads run files only.
"""
import csv, json, math, os, sys
import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PG = f'{ROOT}/third_party/priced-guidance'
sys.path[:0] = [f'{PG}/tools', f'{PG}/src/tech_tree_arena/replay']
from promotion_cost import promotion_bits          # noqa: E402  (stdlib only)
from mixture_correction import terminal_correction, corrected_k  # noqa: E402

RES = f'{PG}/paper/results/test87'
PACK = f'{PG}/src/tech_tree_arena/data/target_packs/test87'
MODELS = ['opus', 'fable', 'astra', 'glm', 'sol']
NAMES = {'carbon': 'Gemini 4 Carbon', 'opus': 'Opus 5', 'fable': 'Fable 5.1', 'astra': 'Astra', 'glm': 'GLM 5.3',
         'sol': 'Sol', 'ensemble': 'Ensemble (Fable, Opus, Astra)'}
INF = math.inf


def index():
    """Latest record per (stage, target): first-pass index, then the rerun index (later lines win)."""
    last = {'directional': {}, 'essence': {}}
    for f in ('index_test87_s1.pass1.jsonl', 'index_test87_s1.jsonl'):
        for l in open(f'{ROOT}/runs/orig_carbon/{f}'):
            r = json.loads(l)
            last[r['stage']][r['target']] = r
    return last


def events(run):
    return [json.loads(l) for l in open(f'{ROOT}/runs/orig_carbon/{run}/events.private.jsonl') if l.strip()]


def carbon_costs():
    last, broken = index(), set(os.listdir(f'{ROOT}/runs/orig_carbon_broken'))
    out = {'directional': {}, 'essence': {}}
    audit = []
    for stage in ('directional', 'essence'):
        for t, r in last[stage].items():
            assert r['run'] not in broken, r
            if r['status'] != 'pass':
                out[stage][t] = INF
                audit.append(dict(stage=stage, target=t, status=r['status'], error=r.get('last_error')))
                continue
            d = f"{ROOT}/runs/orig_carbon/{r['run']}"
            m, s = json.load(open(f'{d}/manifest.json')), json.load(open(f'{d}/score.json'))
            assert m['target_id'] == t and m['target_pack'] == 'test87' and m['seed'] == 1 and s['status'] == 'pass'
            assert abs(s['K'] - r['K']) < 1e-6, (t, s['K'], r['K'])
            ev = events(r['run'])
            corr = terminal_correction(ev)
            k = corrected_k(s['K'], corr)
            promo = promotion_bits(ev) if stage == 'essence' else None
            if promo is not None:
                assert promo['case'] not in ('not_promoted', 'no_essence_pass'), (t, promo['case'])
                k += promo['bits']
            out[stage][t] = k
            audit.append(dict(stage=stage, target=t, status='pass', recorded_K=s['K'],
                              mixture_delta=corr['delta_bits'] if corr else 0.0,
                              promotion_bits=promo['bits'] if promo else None,
                              promotion_case=promo['case'] if promo else None, K=k, questions=s['questions'],
                              accounting=s.get('accounting_version')))
    return out, audit


def paper_costs():
    out = {'directional': {}, 'essence': {}}
    for r in csv.DictReader(open(f'{RES}/compression.csv')):
        out[r['criterion']].setdefault(r['model'], {})[r['paper']] = float(r['compression_bits'])
    return out


def stats(costs, ids):
    v = np.array([costs.get(t, INF) for t in ids])
    fin = v[np.isfinite(v)]
    srt = np.sort(v)
    f = lambda x: float(x) if np.isfinite(x) else None
    return dict(passes=int(len(fin)), median_all87=f(srt[43]), p80_all87=f(srt[69]),
                median_pass=float(np.median(fin)), q25_pass=float(np.percentile(fin, 25)),
                q75_pass=float(np.percentile(fin, 75)), min=float(fin.min()), max=float(fin.max()))


def sp(x, y):
    r = spearmanr(x, y)
    return dict(rho=float(r.statistic), p=float(r.pvalue), n=len(x))


def main():
    car, audit = carbon_costs()
    pap = paper_costs()
    ids = sorted(pap['directional']['opus'])
    assert len(ids) == 87 and set(car['directional']) == set(ids), set(car['directional']) ^ set(ids)
    title = {t: json.load(open(f'{PACK}/secret/gold/{t}.json'))['summary']['title'] for t in ids}

    # Check: the paper's summary.json is reproduced by compression.csv with the 44th-ordered rule.
    summ = json.load(open(f'{RES}/summary.json'))['series']
    for stage in ('directional', 'essence'):
        for m in MODELS + ['ensemble']:
            st, ref = stats(pap[stage][m], ids), summ[stage][m]
            assert st['passes'] == ref['passes'] and abs(st['median_all87'] - ref['median_cost_bits']) < 1e-9, (stage, m)

    table = {}
    for m in ['carbon'] + MODELS + ['ensemble']:
        src = car if m == 'carbon' else {s: pap[s][m] for s in pap}
        table[m] = dict(name=NAMES[m], directional=stats(src['directional'], ids),
                        essence=stats({t: src['essence'].get(t, INF) for t in ids}, ids))

    # Per-target comparison (directional), targets where both passed.
    cd = car['directional']
    corr = {}
    for m in MODELS:
        both = [t for t in ids if np.isfinite(cd[t]) and np.isfinite(pap['directional'][m][t])]
        corr[m] = sp([cd[t] for t in both], [pap['directional'][m][t] for t in both])
    allp = [t for t in ids if np.isfinite(cd[t]) and all(np.isfinite(pap['directional'][m][t]) for m in MODELS)]
    corr['mean'] = sp([cd[t] for t in allp], [np.mean([pap['directional'][m][t] for m in MODELS]) for t in allp])
    # Paper models among themselves, for scale: mean pairwise Spearman over jointly passed targets.
    pair = []
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            both = [t for t in ids if np.isfinite(pap['directional'][a][t]) and np.isfinite(pap['directional'][b][t])]
            pair.append(dict(a=a, b=b, **sp([pap['directional'][a][t] for t in both], [pap['directional'][b][t] for t in both])))
    # Each paper model vs the mean of the other four, same rule as Carbon vs the mean of five.
    loo = {}
    for m in MODELS:
        rest = [o for o in MODELS if o != m]
        ok = [t for t in ids if all(np.isfinite(pap['directional'][o][t]) for o in MODELS)]
        loo[m] = sp([pap['directional'][m][t] for t in ok], [np.mean([pap['directional'][o][t] for o in rest]) for t in ok])

    # Log ratio of Carbon to the paper-model median (failures as infinity; median finite when >= 3 of 5 passed).
    rows = []
    for t in ids:
        pm = float(np.median([pap['directional'][m][t] for m in MODELS]))
        rows.append(dict(target=t, title=title[t], carbon=cd[t] if np.isfinite(cd[t]) else None,
                         paper_median=pm if np.isfinite(pm) else None,
                         paper={m: (pap['directional'][m][t] if np.isfinite(pap['directional'][m][t]) else None) for m in MODELS},
                         paper_passes=int(sum(np.isfinite(pap['directional'][m][t]) for m in MODELS)),
                         log2_ratio=float(np.log2(cd[t] / pm)) if np.isfinite(cd[t]) and np.isfinite(pm) else None))
    ranked = sorted([r for r in rows if r['log2_ratio'] is not None], key=lambda r: r['log2_ratio'])
    lr = np.array([r['log2_ratio'] for r in ranked])

    # Publication date (YYMM of the arXiv id) vs cost: a memorization check.
    yymm = lambda t: int(t[:2]) * 12 + int(t[2:4])
    cpass = [t for t in ids if np.isfinite(cd[t])]
    date = dict(carbon=sp([yymm(t) for t in cpass], [cd[t] for t in cpass]),
                carbon_ratio=sp([yymm(r['target']) for r in ranked], lr.tolist()))
    for m in MODELS:
        ok = [t for t in ids if np.isfinite(pap['directional'][m][t])]
        date[m] = sp([yymm(t) for t in ok], [pap['directional'][m][t] for t in ok])
    months = {}
    for t in ids:
        months.setdefault(t[:4], []).append(t)

    out = dict(
        note='Costs in bits. directional = arena K (occurrence-prior-v2) + mixture-judge-v1; essence adds promotion-cost-v1. '
             'Failures cost infinity. median_all87 = 44th of 87 ordered costs (paper rule); median_pass and IQR over passes only.',
        table=table,
        spearman_vs_paper=corr, spearman_paper_pairs=pair, spearman_paper_loo_mean=loo,
        log2_ratio_to_paper_median=dict(n=len(lr), median=float(np.median(lr)), q25=float(np.percentile(lr, 25)),
                                       q75=float(np.percentile(lr, 75)),
                                       cheaper=ranked[:5], dearer=ranked[::-1][:5]),
        date=date, months={k: len(v) for k, v in sorted(months.items())},
        carbon_failures=[a for a in audit if a['status'] != 'pass'],
        carbon_accounting=dict(mixture_nonzero=sum(1 for a in audit if a['status'] == 'pass' and abs(a['mixture_delta']) > 1e-9),
                               mixture_delta_max=max(abs(a['mixture_delta']) for a in audit if a['status'] == 'pass'),
                               promotion_bits_median=float(np.median([a['promotion_bits'] for a in audit if a.get('promotion_bits') is not None])),
                               promotion_cases={c: sum(a.get('promotion_case') == c for a in audit) for c in
                                                {a.get('promotion_case') for a in audit if a.get('promotion_case')}}),
        per_target=rows,
    )
    os.makedirs(f'{ROOT}/data', exist_ok=True)
    json.dump(out, open(f'{ROOT}/data/test87_eval.json', 'w'), indent=1)
    for m, r in table.items():
        d, e = r['directional'], r['essence']
        print(f"{r['name']:32s} dir {d['passes']:2d}/87 med87 {d['median_all87']:.1f} medpass {d['median_pass']:.1f} "
              f"IQR {d['q25_pass']:.1f}-{d['q75_pass']:.1f} | ess {e['passes']:2d} med87 {e['median_all87'] or float('nan'):.1f} medpass {e['median_pass']:.1f}")
    print(json.dumps(dict(corr=corr, loo=loo, date=date, acc=out['carbon_accounting'],
                          lr={k: v for k, v in out['log2_ratio_to_paper_median'].items() if k in ('n', 'median', 'q25', 'q75')}), indent=1))
    for k in ('cheaper', 'dearer'):
        print(k)
        for r in out['log2_ratio_to_paper_median'][k]:
            print(f"  {r['target']} {r['log2_ratio']:+.2f} carbon {r['carbon']:.1f} paper {r['paper_median']:.1f} {r['title'][:60]}")
    print('pairs', [(p['a'], p['b'], round(p['rho'], 2)) for p in pair])


if __name__ == '__main__':
    main()
