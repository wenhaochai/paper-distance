"""Figure data and record for the experiment page exps/paper-distance.html on wenhaochai.com.
Usage: site_data.py SITE_DIR   writes SITE_DIR/assets/data/kyd-figs.js (window.KYD_FIGS) and kyd-record.js (window.KYD_RECORD).
Reads runs/*, data/memo/scores.csv. Regenerate rather than hand-edit the outputs."""
import csv, glob, json, math, os, statistics as st, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kcalib  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = sys.argv[1]
BLUE, RED, YEL, GRN, GREY, INK = '#1A73E8', '#D93025', '#F9AB00', '#1E8E3E', '#9AA0A6', '#202124'
N = {'2603.04448': 'SkillNet', '2609.02749': 'Repo-To-Skill', '2607.05394': 'W2S OPD', '2608.31046': 'Does OPD',
     '2604.20796': 'LLaDA2.0-Uni', '2605.12500': 'SenseNova-U1', '2607.02512': 'PAW', '2609.04199': 'CbT'}
CLOSE = [('2603.04448', '2609.02749'), ('2607.05394', '2608.31046'), ('2604.20796', '2605.12500'), ('2607.02512', '2609.04199')]
FAR = [('2603.04448', '2607.05394'), ('2609.02749', '2605.12500'), ('2608.31046', '2607.02512'), ('2604.20796', '2609.04199')]
MAP = (0.7, 0.5, 0.0, -1.0, 1.0)
T = lambda en, zh: {'en': en, 'zh': zh}  # noqa: E731


def runs(d):
    out = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] != 'running':
            out.setdefault((x['target'], x['context']), {})[x['seed']] = x
    return out


def kv(x):
    return x['K'] if x['status'] == 'passed' else x.get('K_partial', 0.0)


def ticks(vs, fmt='{:g}'):
    return [[v, fmt.format(v)] for v in vs]


V2, V3 = runs('val2'), runs('val3')
F = {}

# 1. title recall audit
sc = [int(r['score']) for r in csv.DictReader(open(f'{ROOT}/data/memo/scores.csv'))]
cnt = [sum(10 * i <= s < 10 * i + 10 or (i == 9 and s == 100) for s in sc) for i in range(10)]
F['fig-memo'] = {
    'title': T('Title recall scores of the 127 papers', '127 篇论文的标题回忆分数'),
    'quantity': T('Papers', '论文数'), 'xlabel': T('Recall score (0 to 100)', '回忆分数（0 到 100）'), 'height': 200,
    'legend': [[T('Below 80: kept', '低于 80：保留'), BLUE, 'box'], [T('80 or more: excluded', '80 及以上：排除'), RED, 'box']],
    'panels': [{'xlim': [-0.6, 9.6], 'ylim': [0, max(cnt) * 1.15], 'yticks': ticks(range(0, max(cnt) + 1, 10)),
                'cats': [f'{10*i}-{10*i+9 if i < 9 else 100}' for i in range(10)],
                'marks': [{'type': 'bars', 'vals': cnt, 'color': BLUE, 'colors': [RED if i >= 8 else BLUE for i in range(10)],
                           'name': T('Papers', '论文数'), 'w': 0.7}]}]}

# 2. cumulative cost per turn, val2
KIND = {'self': (GRN, T('Self (A = B)', '自身（A = B）')), 'close': (BLUE, T('Close paper', '相近论文')),
        'far': (YEL, T('Far paper', '较远论文')), 'none': (GREY, T('No context', '无上下文'))}


def kind(t, c):
    if c is None: return 'none'
    if c == t: return 'self'
    return 'close' if (t, c) in CLOSE or (c, t) in CLOSE else 'far'


YC = 100 * math.ceil(max(u['K'] for v in V2.values() for x in v.values() for u in x['turns']) / 100)
order = ['2603.04448', '2609.02749', '2607.05394', '2608.31046', '2604.20796', '2605.12500', '2607.02512', '2609.04199']
panels = []
for t in order:
    marks = []
    for (tt, c), v in sorted(V2.items(), key=lambda kv_: ['none', 'far', 'close', 'self'].index(kind(*kv_[0]))):
        if tt != t: continue
        k = kind(tt, c)
        for x in v.values():
            pts = [[0, 0]] + [[u['t'], round(u['K'], 1)] for u in x['turns']]
            marks.append({'type': 'line', 'color': KIND[k][0], 'width': 1.6, 'alpha': 1.0, 'pts': pts})
            if x['status'] == 'passed':
                marks.append({'type': 'dots', 'color': KIND[k][0], 'r': 3, 'pts': [pts[-1]]})
    panels.append({'xlim': [0, 40], 'ylim': [0, YC], 'xticks': ticks([0, 10, 20, 30, 40]), 'yticks': ticks(range(0, YC, 100)),
                   'label': T(N[t], N[t]), 'marks': marks})
F['fig-curves'] = {'title': T('Cost of describing each paper, turn by turn', '描述每篇论文的累计代价'),
                   'quantity': T('Bits so far', '累计 bits'), 'xlabel': T('Turn', '轮次'), 'cols': 4, 'height': 150,
                   'legend': [[KIND[k][1], KIND[k][0], 'line'] for k in ('self', 'close', 'far', 'none')], 'panels': panels}

# 3. symmetry
def m2(t, c, R=V2):
    return st.mean(kv(x) for x in R[(t, c)].values())


LBL = {('raw', '2603.04448', '2609.02749'): (0, -10, 'middle'), ('raw', '2604.20796', '2605.12500'): (0, 17, 'middle'),
       ('raw', '2609.02749', '2605.12500'): (0, -10, 'middle'), ('raw', '2608.31046', '2607.02512'): (-7, 15, 'end'),
       ('raw', '2604.20796', '2609.04199'): (0, -10, 'middle'), ('sum', '2603.04448', '2609.02749'): (-7, 4, 'end'),
       ('sum', '2607.02512', '2609.04199'): (7, 13, 'start')}
sym = []
for mode in ('raw', 'sum'):
    marks = [{'type': 'line', 'color': GREY, 'width': 1.2, 'alpha': 1.0, 'pts': [[4, 4], [400, 400]]}]
    for kname, ps, col in (('close', CLOSE, BLUE), ('far', FAR, YEL)):
        pts, labels = [], []
        for a, b in ps:
            if mode == 'raw':
                x, y = m2(b, a), m2(a, b)
            else:
                x, y = m2(a, None) + m2(b, a), m2(b, None) + m2(a, b)
            pts.append([round(x, 1), round(y, 1)]); dx, dy, an = LBL.get((mode, a, b), (None, None, None)); labels.append([f'{N[a]} / {N[b]}', dx, dy, an])
        marks.append({'type': 'dots', 'color': col, 'r': 4.5, 'pts': pts, 'labels': labels})
    lim = [5, 400] if mode == 'raw' else [40, 500]
    tk = [10, 30, 100, 300] if mode == 'raw' else [50, 100, 200, 400]
    sym.append({'xlim': lim, 'ylim': lim, 'xlog': True, 'ylog': True, 'xticks': ticks(tk), 'yticks': ticks(tk),
                'label': T('Distance', '距离') if mode == 'raw' else T('Paper plus distance', '论文加距离'), 'marks': marks})
F['fig-sym'] = {'title': T('Distance in both directions', '两个方向的距离'),
                'quantity': [T('B to A (bits)', 'B 到 A（bits）'), T('K(B) + d(B to A) (bits)', 'K(B) + d(B 到 A)（bits）')],
                'xlabel': T('A to B, left; K(A) + d(A to B), right (bits)', '左：A 到 B；右：K(A) + d(A 到 B)（bits）'),
                'cols': 2, 'height': 240,
                'legend': [[T('Close pair', '相近的一对'), BLUE, 'dot'], [T('Far pair', '较远的一对'), YEL, 'dot'],
                           [T('Equal', '相等'), GREY, 'line']], 'panels': sym}

# 4. K(B|A)/K(B) before and after the relation question, val3 directions
dirs = sorted({k for k in V3}, key=lambda k: m2(*k) / m2(k[0], None))
cats, r2, r3 = [], [], []
for t, c in dirs:
    kb = m2(t, None)
    cats.append(T(f'{N[c]} → {N[t]}', f'{N[c]} → {N[t]}'))
    r2.append([len(cats) - 1, round(m2(t, c) / kb, 3)]); r3.append([len(cats) - 1, round(m2(t, c, V3) / kb, 3)])
F['fig-ratio'] = {'title': T('Cost with a context paper over cost without', '有上下文与无上下文的代价之比'),
                  'quantity': T('K(B | A) / K(B)', 'K(B | A) / K(B)'), 'height': 230,
                  'legend': [[T('Generator writes its own relation options', '生成器自己写关系选项'), GREY, 'dot'],
                             [T('Fixed relation question', '固定的关系问题'), BLUE, 'dot'], [T('No gain, no loss', '不增不减'), INK, 'line']],
                  'panels': [{'xlim': [-0.6, len(cats) - 0.4], 'ylim': [0.06, 3], 'ylog': True, 'yticks': ticks([0.1, 0.25, 0.5, 1, 2]),
                              'cats': cats, 'marks': [
                                  {'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 1.0, 'pts': [[-0.6, 1], [len(cats) - 0.4, 1]]},
                                  {'type': 'dots', 'color': GREY, 'r': 4.5, 'pts': r2, 'dx': -0.12},
                                  {'type': 'dots', 'color': BLUE, 'r': 4.5, 'pts': r3, 'dx': 0.12}]}]}

# 5. calibration, val2
EDGES = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001]
acc = {'c': [[0, 0, 0] for _ in EDGES[:-1]], 'n': [[0, 0, 0] for _ in EDGES[:-1]]}
nb = {'c': 0.0, 'n': 0.0}
for v in V2.values():
    for x in v.values():
        for u in x['turns']:
            for q, a in zip(u['questions'], u.get('answers') or []):
                o = q['options']
                if q.get('fixed'): continue
                isn = 'none of the above' in o[-1]['text'].lower()
                for i, op in enumerate(o):
                    key = 'n' if isn and i == len(o) - 1 else 'c'
                    b = next(j for j in range(len(EDGES) - 1) if EDGES[j] <= op['p'] < EDGES[j + 1])
                    acc[key][b][0] += 1; acc[key][b][1] += op['p']; acc[key][b][2] += (i == a - 1)
                    if i == a - 1: nb[key] += -math.log2(op['p'])
cal = []
for key, col in (('c', BLUE), ('n', RED)):
    cal.append({'type': 'dots', 'color': col, 'r': 4.5,
                'pts': [[round(s / n, 3), round(h / n, 3)] for n, s, h in acc[key] if n >= 20]})
share_none = nb['n'] / (nb['n'] + nb['c'])
F['fig-calib'] = {'title': T('Stated probability and how often the option was right', '给出的概率与选项实际为真的频率'),
                  'quantity': T('Share of options that were the answer', '选项为答案的比例'),
                  'xlabel': T('Probability the generator stated', '生成器给出的概率'), 'height': 240,
                  'legend': [[T('Listed option', '列出的选项'), BLUE, 'dot'], [T('None of the above', '以上都不是'), RED, 'dot'],
                             [T('Calibrated', '校准'), GREY, 'line']],
                  'panels': [{'xlim': [0, 0.8], 'ylim': [0, 0.8], 'xticks': ticks([0, 0.2, 0.4, 0.6, 0.8]),
                              'yticks': ticks([0, 0.2, 0.4, 0.6, 0.8]),
                              'marks': [{'type': 'line', 'color': GREY, 'width': 1.2, 'alpha': 1.0, 'pts': [[0, 0], [0.8, 0.8]]}] + cal}]}

# 6. total bits per protocol, stated prices and the fixed price map
spec = f'{ROOT}/specs/val3.json'
vals = []
for d in ('val2', 'val3'):
    R = kcalib.load(spec, [f'{ROOT}/runs/{d}'])
    vals.append((kcalib.total(R, kcalib.ID), kcalib.total(R, MAP)))
F['fig-bits'] = {'title': T('Total bits for nine directions', '九个方向的总 bits'), 'quantity': T('Bits', 'bits'), 'height': 220,
                 'legend': [[T('Stated probabilities', '按给出的概率计价'), BLUE, 'box'], [T('Fixed price map', '固定价格映射'), RED, 'box']],
                 'panels': [{'xlim': [-0.6, 1.6], 'ylim': [0, 1400], 'yticks': ticks([0, 400, 800, 1200]),
                             'cats': [T('Generator writes relation options', '生成器自己写关系选项'), T('Fixed relation question', '固定的关系问题')],
                             'marks': [{'type': 'bars', 'vals': [round(v[0]) for v in vals], 'color': BLUE, 'dx': -0.18, 'w': 0.34,
                                        'labels': [f'{v[0]:,.0f}' for v in vals], 'name': T('Stated', '原价')},
                                       {'type': 'bars', 'vals': [round(v[1]) for v in vals], 'color': RED, 'dx': 0.18, 'w': 0.34,
                                        'labels': [f'{v[1]:,.0f}' for v in vals], 'name': T('Mapped', '映射后')}]}]}

# 7. the two changes on the bench and on the held-out set
fin = []
for lab, sp, sets in ((T('Bench, 16 directions', '基准集，16 个方向'), 'bench', ['val2', 'bench_kpg3', 'bench_kpg4']),
                      (T('Held-out, 16 directions', '留出集，16 个方向'), 'heldout', ['heldout_kpg2', 'heldout_kpg3'])):
    vals = []
    for d in sets:
        R = kcalib.load(f'{ROOT}/specs/{sp}.json', [f'{ROOT}/runs/{d}'])
        vals.append((kcalib.total(R, kcalib.ID), kcalib.total(R, MAP)))
    cats = [T('Generator writes relation options', '生成器自己写关系选项'), T('Fixed relation question', '固定的关系问题'),
            T('Plus calibration hints', '再加校准提示')][:len(sets)]
    fin.append({'xlim': [-0.6, 2.6], 'ylim': [0, 4500], 'yticks': ticks([0, 1000, 2000, 3000, 4000]), 'label': lab, 'cats': cats,
                'marks': [{'type': 'bars', 'vals': [round(v[0]) for v in vals], 'color': BLUE, 'dx': -0.18, 'w': 0.34,
                           'labels': [f'{v[0]:,.0f}' for v in vals], 'name': T('Stated', '原价')},
                          {'type': 'bars', 'vals': [round(v[1]) for v in vals], 'color': RED, 'dx': 0.18, 'w': 0.34,
                           'labels': [f'{v[1]:,.0f}' for v in vals], 'name': T('Mapped', '映射后')}]})
    print(sp, [(d, round(a), round(b)) for d, (a, b) in zip(sets, vals)])
F['fig-final'] = {'title': T('Total bits on the bench and on the held-out papers', '基准集与留出集上的总 bits'), 'quantity': T('Bits', 'bits'),
                  'cols': 2, 'height': 230,
                  'legend': [[T('Stated probabilities', '按给出的概率计价'), BLUE, 'box'], [T('Fixed price map', '固定价格映射'), RED, 'box']],
                  'panels': fin}

# 8. seed noise: per-game spread from bench seeds 1-12, and the K(B|A)/K(B) range for directions where A was dropped
def _load(d, spec=None):
    o = {}
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        x = json.load(open(f))
        if x['status'] == 'running' or (spec and (x['target'], x['context']) not in spec): continue
        o.setdefault((x['target'], x['context']), {})[x['seed']] = x
    return o


BSPEC = {(j['target'], j['context']) for j in json.load(open(f'{ROOT}/specs/bench.json'))}
BN = _load('bench_kpg3', BSPEC)
spread = {}
for nm, m in (('stated', kcalib.ID), ('mapped', MAP)):
    num = den = 0
    for v in BN.values():
        l = [math.log(kcalib.rescore(x, m)) for x in v.values()]
        if len(l) > 1: num += st.variance(l) * (len(l) - 1); den += len(l) - 1
    spread[nm] = math.sqrt(num / den)
rng = __import__('random').Random(0)
drop = [k for k, v in BN.items() if k[1] and all(x.get('context_dropped') for x in v.values())]
emp = {}
for nm, m in (('stated', kcalib.ID), ('mapped', MAP)):
    for n in (1, 2, 3, 4, 6):
        r = []
        for k in drop:
            a = [kcalib.rescore(x, m) for x in BN[k].values()]; b = [kcalib.rescore(x, m) for x in BN[(k[0], None)].values()]
            if min(len(a), len(b)) >= n:
                r += [math.log(st.mean(rng.sample(a, n)) / st.mean(rng.sample(b, n))) for _ in range(400)]
        r.sort(); emp.setdefault(nm, []).append([n, round(math.exp(r[int(0.975 * len(r))]), 3)])
theory = lambda s_, n: math.exp(1.96 * s_ * math.sqrt(2 / n))  # noqa: E731
F['fig-noise'] = {'title': T('Ratio still read as noise against seeds per side', '仍会被当作噪声的比值与每边种子数'),
                  'quantity': T('Upper end of the 95% range of K(B | A) / K(B)', 'K(B | A) / K(B) 的 95% 范围上端'),
                  'xlabel': T('Seeds per side', '每边种子数'), 'height': 230,
                  'legend': [[T('Stated probabilities', '按给出的概率计价'), BLUE, 'line'], [T('Fixed price map', '固定价格映射'), RED, 'line'],
                             [T('Measured on dropped-A directions', '在删掉 A 的方向上实测'), GREY, 'dot']],
                  'panels': [{'xlim': [0.5, 12.5], 'ylim': [1, 3.2], 'xticks': ticks([1, 2, 4, 6, 8, 10, 12]), 'yticks': ticks([1, 1.5, 2, 2.5, 3]),
                              'marks': [{'type': 'line', 'color': BLUE, 'width': 1.6, 'alpha': 1.0, 'pts': [[n, round(theory(spread['stated'], n), 3)] for n in range(1, 13)]},
                                        {'type': 'line', 'color': RED, 'width': 1.6, 'alpha': 1.0, 'pts': [[n, round(theory(spread['mapped'], n), 3)] for n in range(1, 13)]},
                                        {'type': 'dots', 'color': BLUE, 'r': 4, 'pts': emp['stated']},
                                        {'type': 'dots', 'color': RED, 'r': 4, 'pts': emp['mapped']}]}]}
print('noise', {k: round(v, 3) for k, v in spread.items()}, emp)

# 9. guide calls batched across games with the same target
G = _load('bench_kpg3_gb')
cg = st.mean(x['stats'].get('calls', 0) for v in G.values() for x in v.values())
cu = st.mean(x['stats'].get('calls', 0) for v in BN.values() for sd, x in v.items() if sd >= 3)
F['fig-batch'] = {'title': T('Carbon calls per game', '每局的 Carbon 调用次数'), 'quantity': T('Calls per game', '每局调用次数'), 'height': 200,
                  'panels': [{'xlim': [-0.6, 1.6], 'ylim': [0, 35], 'yticks': ticks([0, 10, 20, 30]),
                              'cats': [T('One guide call per game', '每局一次 guide 调用'), T('Guide calls shared by same-target games', '同目标的几局共用 guide 调用')],
                              'marks': [{'type': 'bars', 'vals': [round(cu, 1), round(cg, 1)], 'color': BLUE, 'w': 0.5,
                                         'labels': [f'{cu:.1f}', f'{cg:.1f}'], 'name': T('Calls per game', '每局调用次数')}]}]}
print('batch', round(cu, 1), round(cg, 1), len(G))

# 10. novelty: K(B|A)/K(B) for each candidate A of the papers that have results
NV = _load('novelty'); GRP = json.load(open(f'{ROOT}/specs/novelty_groups.json'))
TT = {p['id']: p['title'] for p in __import__('papers').load()}
short = lambda t: t.split(':')[0][:22]  # noqa: E731
cats, other, cited = [], [], []
for b, g in GRP.items():
    kb = [kcalib.rescore(x, MAP) for x in NV.get((b, None), {}).values()]
    rs = {a: st.mean(kcalib.rescore(x, MAP) for x in NV[(b, a)].values()) / st.mean(kb) for a in g['candidates'] if (b, a) in NV and kb}
    if len(rs) < len(g['candidates']): continue
    j = len(cats); cats.append(T(short(TT[b]), short(TT[b])))
    for a, r in rs.items():
        (cited if a == g['cited'] else other).append([j, round(r, 3)])
F['fig-novelty'] = {'title': T('Cost of each follow-up paper given each candidate earlier paper', '每篇后续论文在各候选旧论文下的代价'),
                    'quantity': T('K(B | A) / K(B), price map', 'K(B | A) / K(B)，价格映射'), 'height': 220,
                    'legend': [[T('Paper B cites and builds on', 'B 引用并沿用的论文'), BLUE, 'dot'], [T('Other nearest papers by embedding', 'embedding 下的其他近邻'), GREY, 'dot'],
                               [T('No gain, no loss', '不增不减'), INK, 'line']],
                    'panels': [{'xlim': [-0.6, len(cats) - 0.4], 'ylim': [0.5, 2.5], 'ylog': True, 'yticks': ticks([0.5, 0.75, 1, 1.5, 2]), 'cats': cats,
                                'marks': [{'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 1.0, 'pts': [[-0.6, 1], [len(cats) - 0.4, 1]]},
                                          {'type': 'dots', 'color': GREY, 'r': 4.5, 'pts': other},
                                          {'type': 'dots', 'color': BLUE, 'r': 4.5, 'pts': cited}]}]}
print('novelty', cats, cited)

# 10b. Q9b: fresh seeds 3-6 for the picked cells (data/novelty2.json, scripts/novelty2_eval.py)
NV2 = json.load(open(f'{ROOT}/data/novelty2.json'))
REL2 = {b: v['min'] for b, v in NV2['readout4']['papers'].items()}
def grp_dots(vals):
    out = []
    for x, (key, col) in enumerate((('followup', BLUE), ('control', RED))):
        v = sorted(vals[key]); out.append({'type': 'dots', 'color': col, 'r': 4.5,
                                           'pts': [[round(x + (i - (len(v) - 1) / 2) * 0.07, 3), round(k, 3)] for i, k in enumerate(v)]})
    return out
P2 = NV2['primary']; FOL = list(P2['followup']); CTL = list(P2['control'])
F['fig-novelty2'] = {'title': T('Novelty with fresh seeds', '新种子下的 novelty'),
                     'quantity': [T('Cheapest context, K(B | A) / K(B)', '最便宜的上下文，K(B | A) / K(B)'), T('Closest relation category', '最近的关系类别')],
                     'cols': 2, 'height': 220,
                     'panels': [{'xlim': [-0.6, 1.6], 'ylim': [0.5, 1.25], 'yticks': ticks([0.5, 0.75, 1, 1.25]),
                                 'cats': [T('Follow-up', '后续论文'), T('Control', '对照论文')],
                                 'label': T(f"Seeds 3 to 6, AUC {P2['auc']:.2f}", f"种子 3 到 6，AUC {P2['auc']:.2f}"),
                                 'marks': grp_dots({'followup': list(P2['followup'].values()), 'control': list(P2['control'].values())})},
                                {'xlim': [-0.6, 1.6], 'ylim': [1.5, 5], 'yticks': ticks([2, 3, 4, 5]),
                                 'cats': [T('Follow-up', '后续论文'), T('Control', '对照论文')],
                                 'label': T(f"Seeds 1 to 6, AUC {NV2['readout4'].get('auc', 0.83):.2f}", f"种子 1 到 6，AUC {NV2['readout4'].get('auc', 0.83):.2f}"),
                                 'marks': grp_dots({'followup': [REL2[b] for b in FOL], 'control': [REL2[b] for b in CTL]})}]}
print('novelty2', P2['auc'], [REL2[b] for b in FOL], [REL2[b] for b in CTL])

# 10c. Q12: relation-only screen of 1,226 pairs (data/relq.json, scripts/relq_eval.py)
RQ = json.load(open(f'{ROOT}/data/relq.json'))
bins = ['1', '2-3', '4-10']
kept = [round(100 * RQ['readout3'][b]['kept_mean'], 1) for b in bins]
r1 = RQ['readout1']; grp = ['all_cited', 'within10', 'beyond10']
am = []
for key, col, dx in (('relation', BLUE, -0.12), ('cosine', GREY, 0.12)):
    am.append({'type': 'dots', 'color': col, 'r': 4.5, 'pts': [[i + dx, round(r1[g][f'auc_{key}'], 3)] for i, g in enumerate(grp)]})
    am += [{'type': 'line', 'color': col, 'width': 1.5, 'alpha': 1.0, 'pts': [[i + dx, round(r1[g][f'auc_{key}_ci'][0], 3)], [i + dx, round(r1[g][f'auc_{key}_ci'][1], 3)]]}
           for i, g in enumerate(grp)]
F['fig-relq'] = {'title': T('Relation answers for 1,226 paper pairs', '1,226 对论文的关系回答'),
                 'quantity': [T('Pairs where A stays in the prompt (%)', 'A 留在提示中的论文对（%）'), T('Within-paper AUC for the cited paper', '找被引用论文的 AUC（同一篇 B 内）')],
                 'cols': 2, 'height': 220,
                 'legend': [[T('Relation answer', '关系回答'), BLUE, 'dot'], [T('Cosine', '余弦相似度'), GREY, 'dot']],
                 'panels': [{'xlim': [-0.6, 2.6], 'ylim': [0, 20], 'yticks': ticks([0, 5, 10, 15, 20]),
                             'cats': [T('Nearest', '最近'), T('Rank 2 to 3', '第 2 到 3'), T('Rank 4 to 10', '第 4 到 10')],
                             'label': T('Cosine rank of A', 'A 的余弦排名'),
                             'marks': [{'type': 'bars', 'vals': kept, 'color': BLUE, 'name': T('Kept', '保留'), 'w': 0.6}]},
                            {'xlim': [-0.6, 2.6], 'ylim': [0, 1], 'yticks': ticks([0, 0.25, 0.5, 0.75, 1]),
                             'cats': [T('All 27 cited', '全部 27 对'), T('Cited, rank 1 to 10', '被引用，第 1 到 10'), T('Cited, rank above 10', '被引用，10 名以外')],
                             'marks': [{'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 0.5, 'pts': [[-0.6, 0.5], [2.6, 0.5]]}] + am}]}
print('relq', kept, [round(r1[g]['auc_relation'], 2) for g in grp], [round(r1[g]['auc_cosine'], 2) for g in grp])

# 10d. Q11b: conditional cost over the full cosine range (data/emb_range_eval.json, scripts/emb_range_eval.py)
ER = json.load(open(f'{ROOT}/data/emb_range_eval.json'))
PR = ER['pairs']; m1 = ER['main']['P1']
def er_pts(kept):
    return [[r['cos'], round(math.exp(r['ln_ratio']), 3)] for r in PR if r['kept'] == kept]
sp = [[round(math.exp(r['halves'][k][0]), 3), round(math.exp(r['halves'][k][1]), 3), r['kept']] for r in PR for k in ('1v2', '1v3', '2v3')]
xs = [r['cos'] for r in PR]; ys = [r['ln_ratio'] for r in PR]; n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); b0 = my - b1 * mx
fit = [[x, round(math.exp(b0 + b1 * x), 3)] for x in (0.3, 0.8)]
r_sh = ER['main']['P3']['pooled']['one_seed_r']
F['fig-embrange'] = {'title': T('Conditional cost over the cosine range', '整个余弦范围上的条件代价'),
    'quantity': [T('K(B | A) / K(B)', 'K(B | A) / K(B)'), T('Ratio in seed t', '种子 t 的比值')],
    'xlabel': T('Left: cosine(A, B); right: ratio in seed s', '左：余弦相似度(A, B)；右：种子 s 的比值'), 'cols': 2, 'height': 240,
    'legend': [[T('A kept', '保留 A'), BLUE, 'dot'], [T('A dropped', '删除 A'), GREY, 'dot']],
    'panels': [{'xlim': [0.25, 0.85], 'ylim': [0.55, 1.8], 'ylog': True, 'yticks': ticks([0.6, 0.8, 1, 1.25, 1.6]), 'xticks': ticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
                'label': T(f"Slope {m1['slope_pooled_per_0.1cos']:+.2f} per 0.1 cosine", f"斜率每 0.1 余弦 {m1['slope_pooled_per_0.1cos']:+.2f}"),
                'marks': [{'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 0.5, 'pts': [[0.25, 1], [0.85, 1]]},
                          {'type': 'line', 'color': INK, 'width': 1.5, 'alpha': 1.0, 'pts': fit},
                          {'type': 'dots', 'color': GREY, 'r': 4.5, 'pts': er_pts(False)},
                          {'type': 'dots', 'color': BLUE, 'r': 4.5, 'pts': er_pts(True)}]},
               {'xlim': [0.25, 4], 'ylim': [0.25, 4], 'xlog': True, 'ylog': True, 'yticks': ticks([0.25, 0.5, 1, 2, 4]), 'xticks': ticks([0.25, 0.5, 1, 2, 4]),
                'label': T(f"Split-half r {r_sh:+.2f}", f"两半相关 r {r_sh:+.2f}"),
                'marks': [{'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 0.5, 'pts': [[0.25, 0.25], [4, 4]]},
                          {'type': 'dots', 'color': GREY, 'r': 3, 'pts': [[a, b] for a, b, k in sp if not k]},
                          {'type': 'dots', 'color': BLUE, 'r': 3, 'pts': [[a, b] for a, b, k in sp if k]}]}]}
print('embrange', m1['slope_pooled_per_0.1cos'], r_sh, min(min(a, b) for a, b, _ in sp), max(max(a, b) for a, b, _ in sp))

# 10e. Q13: keep-A control on the Q11b pairs (data/emb_keep_eval.json, scripts/emb_keep_eval.py)
EK = json.load(open(f'{ROOT}/data/emb_keep_eval.json'))
def ols_line(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); b0 = my - b1 * mx
    return [[x, round(math.exp(b0 + b1 * x), 3)] for x in (0.3, 0.8)]
kx = [r['cos'] for r in EK['pairs']]
SL = ['1', '3', '10', '30', 'far']; S1 = EK['S1']['by_slot']
dm = [{'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 0.5, 'pts': [[-0.6, 0], [4.6, 0]]},
      {'type': 'dots', 'color': BLUE, 'r': 4.5, 'pts': [[i, round(S1[k]['mean_ln_diff_paired'], 3)] for i, k in enumerate(SL)]}]
dm += [{'type': 'line', 'color': BLUE, 'width': 1.5, 'alpha': 1.0, 'pts': [[i, round(S1[k]['ci_ln_paired'][0], 3)], [i, round(S1[k]['ci_ln_paired'][1], 3)]]}
       for i, k in enumerate(SL)]
F['fig-embkeep'] = {'title': T('Conditional cost with paper A always kept', '一直保留论文 A 时的条件代价'),
    'quantity': [T('K(B | A) / K(B)', 'K(B | A) / K(B)'), T('ln K(B | A), A kept, minus ln K(B | A), drop rule', 'ln K(B | A)：保留 A 减去删除规则')],
    'xlabel': T('Left: cosine(A, B); right: cosine rank of A among B\'s earlier papers', '左：余弦相似度(A, B)；右：A 在 B 的旧论文中的余弦排名'), 'cols': 2, 'height': 240,
    'legend': [[T('A always kept', '一直保留 A'), BLUE, 'dot'], [T('Drop rule', '删除规则'), GREY, 'dot']],
    'panels': [{'xlim': [0.25, 0.85], 'ylim': [0.55, 2.0], 'ylog': True, 'yticks': ticks([0.6, 0.8, 1, 1.25, 1.6, 2]), 'xticks': ticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
                'label': T(f"A kept: slope {EK['main']['P1']['slope_pooled_per_0.1cos']:+.2f} per 0.1 cosine, split-half r {EK['main']['P2']['pooled']['one_seed_r']:+.2f}",
                           f"保留 A：斜率每 0.1 余弦 {EK['main']['P1']['slope_pooled_per_0.1cos']:+.2f}，两半相关 r {EK['main']['P2']['pooled']['one_seed_r']:+.2f}"),
                'marks': [{'type': 'line', 'color': INK, 'width': 1.0, 'alpha': 0.5, 'pts': [[0.25, 1], [0.85, 1]]},
                          {'type': 'line', 'color': GREY, 'width': 1.5, 'alpha': 1.0, 'pts': ols_line(kx, [r['ln_ratio_kpg3'] for r in EK['pairs']])},
                          {'type': 'line', 'color': BLUE, 'width': 1.5, 'alpha': 1.0, 'pts': ols_line(kx, [r['ln_ratio'] for r in EK['pairs']])},
                          {'type': 'dots', 'color': GREY, 'r': 4, 'pts': [[r['cos'], round(math.exp(r['ln_ratio_kpg3']), 3)] for r in EK['pairs']]},
                          {'type': 'dots', 'color': BLUE, 'r': 4, 'pts': [[r['cos'], round(math.exp(r['ln_ratio']), 3)] for r in EK['pairs']]}]},
               {'xlim': [-0.6, 4.6], 'ylim': [-0.3, 0.45], 'yticks': ticks([-0.3, -0.15, 0, 0.15, 0.3, 0.45]),
                'cats': [T('Rank 1', '第 1'), T('Rank 3', '第 3'), T('Rank 10', '第 10'), T('Rank 30', '第 30'), T('Farthest 10%', '最远 10%')],
                'marks': dm}]}
print('embkeep', EK['main']['P1']['slope_pooled_per_0.1cos'], EK['main']['P2']['pooled']['one_seed_r'], [S1[k]['mean_ln_diff_paired'] for k in SL])

# 11. the original Priced Guidance scaffold on Carbon (all roles), test87, against the paper's five models (data/test87_eval.json)
T87 = json.load(open(f'{ROOT}/data/test87_eval.json'))
MODELS = [('carbon', 'Carbon'), ('opus', 'Opus 5'), ('fable', 'Fable 5.1'), ('astra', 'Astra'), ('glm', 'GLM 5.3'), ('sol', 'Sol')]
marks = []
for i, (m, _) in enumerate(MODELS):
    v = [r['carbon'] if m == 'carbon' else r['paper'].get(m) for r in T87['per_target']]
    v = sorted(k for k in v if k is not None and k != float('inf'))   # passes only
    pts = [[round(i + ((j * 0.618) % 1 - 0.5) * 0.5, 3), round(k, 1)] for j, k in enumerate(v)]
    med = T87['table'][m]['directional']['median_all87']   # the paper's statistic: failures count as infinite
    marks += [{'type': 'dots', 'color': BLUE if m == 'carbon' else GREY, 'r': 3, 'pts': pts},
              {'type': 'line', 'color': INK, 'width': 2.0, 'alpha': 1.0, 'pts': [[i - 0.3, round(med, 1)], [i + 0.3, round(med, 1)]]}]
F['fig-orig'] = {'title': T('Directional cost per paper on test87, original scaffold', 'test87 上每篇论文的 directional 代价（原文脚手架）'),
                 'quantity': T('Bits', 'bits'), 'height': 240,
                 'panels': [{'xlim': [-0.6, len(MODELS) - 0.4], 'ylim': [0, 180], 'yticks': ticks([0, 60, 120, 180]),
                             'cats': [T(n, n) for _, n in MODELS], 'marks': marks}]}
print('orig', {m: round(T87['table'][m]['directional']['median_all87'], 1) for m, _ in MODELS})

# record
def rowset(d, spec=None, seeds=None):
    xs = []
    for f in glob.glob(f'{ROOT}/runs/{d}/*.json'):
        if os.path.islink(f): continue
        x = json.load(open(f))
        if spec and (x['target'], x['context']) not in spec: continue
        if seeds and x['seed'] not in seeds: continue
        xs.append(x)
    return xs


def iso(t):
    return time.strftime('%Y-%m-%dT%H:%M', time.localtime(t))


def summ(xs, planned):
    done = [x for x in xs if x['status'] != 'running']
    t0 = min(x['started'] for x in xs); t1 = max([x.get('finished') or x['started'] for x in done] or [time.time()])
    return {'games': f'{len(done)} of {planned}', 'passed': sum(x['status'] == 'passed' for x in done),
            'calls': round(sum(x['stats'].get('calls', 0) for x in xs)), 'start': iso(t0), 'end': iso(t1) if len(done) >= planned else None, 'last': iso(t1)}


def orig_row(pack='test87', planned=87):
    """test87 under the original scaffold: the latest directional record per target in orig_batch.py's index
    (first pass, kept aside when the rerun started, then the rerun)."""
    last = {}
    for f in (f'{ROOT}/runs/orig_carbon/index_{pack}_s1.pass1.jsonl', f'{ROOT}/runs/orig_carbon/index_{pack}_s1.jsonl'):
        for l in open(f) if os.path.exists(f) else []:
            r = json.loads(l)
            if r['stage'] == 'directional': last[r['target']] = r
    done = [r for r in last.values() if r['status'] in ('pass', 'fail')]
    return {'games': f'{len(done)} of {planned}', 'passed': sum(r['status'] == 'pass' for r in done), 'calls': '',
            'start': '2026-11-29T15:13', 'end': None}


extra = {(j['target'], j['context']) for j in json.load(open(f'{ROOT}/specs/bench_kpg3_extra.json'))}
REC = [
    dict(name=T('Title recall audit, 127 papers', '127 篇论文的标题回忆检查'), proto=T('Recall from title, then judge', '只给标题回忆，再评分'),
         games='127', passed='', calls=7, start='2026-11-28T00:58', end='2026-11-28T01:42', figs=['fig-memo'], state='Done'),
    dict(name=T('Validation, one question per turn', '验证，每轮一个问题'), proto=T('One question per turn', '每轮一个问题'),
         **{**summ(rowset('val1'), 56), 'end': summ(rowset('val1'), 56)['last']}, figs=[], state='Stopped'),
    dict(name=T('Validation, batched questions', '验证，每轮多个问题'), proto=T('Up to 4 questions per turn', '每轮最多 4 个问题'),
         **summ(rowset('val2'), 56), figs=['fig-curves', 'fig-sym', 'fig-ratio', 'fig-calib', 'fig-bits'], state='Done'),
    dict(name=T('Fixed relation question, 9 directions', '固定关系问题，9 个方向'), proto=T('Fixed relation question', '固定的关系问题'),
         **summ(rowset('val3'), 18), figs=['fig-ratio', 'fig-bits'], state='Done'),
    dict(name=T('Fixed relation question, 3 more bench directions', '固定关系问题，补 3 个基准方向'), proto=T('Fixed relation question', '固定的关系问题'),
         **summ(rowset('bench_kpg3', extra, {1, 2}), 6), figs=['fig-ratio', 'fig-final'], state='Running'),
    dict(name=T('Calibration hints in the prompt, bench', '提示中加入校准信息，基准集'), proto=T('Relation question, calibration hints, None priced at least 0.2', '关系问题、校准提示、"以上都不是"至少 0.2'),
         **summ(rowset('bench_kpg4'), 32), figs=['fig-final'], state='Running'),
    dict(name=T('Baseline on the held-out set', '留出集上的基线'), proto=T('Up to 4 questions per turn', '每轮最多 4 个问题'),
         **summ(rowset('heldout_kpg2'), 32), figs=['fig-final'], state='Running'),
    dict(name=T('Final protocol on the held-out set', '留出集上的最终协议'), proto=T('Fixed relation question, then the fixed price map', '固定的关系问题，再用固定价格映射'),
         **summ(rowset('heldout_kpg3'), 32), figs=['fig-final'], state='Running'),
    dict(name=T('Seed-noise test, bench seeds 3 to 12', '种子噪声检验，基准集种子 3 到 12'), proto=T('Fixed relation question', '固定的关系问题'),
         **{**summ(rowset('bench_kpg3', BSPEC, set(range(3, 13))), 160), 'end': summ(rowset('bench_kpg3', BSPEC, set(range(3, 13))), 160)['last']},
         figs=['fig-noise'], state='Stopped'),
    dict(name=T('Guide calls shared across games', '多局共用 guide 调用'), proto=T('Fixed relation question, batched guide', '固定的关系问题，合并 guide 调用'),
         **{**summ(rowset('bench_kpg3_gb'), 32), 'end': summ(rowset('bench_kpg3_gb'), 32)['last'],
            'calls': round(sum(x['stats'].get('calls', 0) for x in rowset('bench_kpg3_gb')))}, figs=['fig-batch'], state='Done'),
    dict(name=T('Novelty test, 12 papers, seeds 1 to 6', 'novelty 检验，12 篇论文，种子 1 到 6'), proto=T('Fixed relation question, price map', '固定的关系问题，价格映射'),
         **{**summ(rowset('novelty'), 220), 'end': summ(rowset('novelty'), 220)['last']}, figs=['fig-novelty', 'fig-novelty2'], state='Done'),
    dict(name=T('Original scaffold on Carbon, 1 paper', '原文脚手架上的 Carbon，1 篇论文'), proto=T('Original reference pair, all roles Carbon', '原文参考组合，所有角色都是 Carbon'),
         games='1 of 1', passed=1, calls=79, start='2026-11-28T21:15', end='2026-11-28T23:28', figs=['fig-orig'], state='Done'),
    dict(name=T('Original scaffold on Carbon, test87', '原文脚手架上的 Carbon，test87'), proto=T('Original reference pair, all roles Carbon, medium effort', '原文参考组合，所有角色都是 Carbon，medium 推理强度'),
         **{**orig_row(), 'end': '2026-11-30T12:25'}, figs=['fig-orig'], state='Done'),
    dict(name=T('Relation-only screen, 1,226 pairs', '只问关系的筛查，1,226 对论文'), proto=T('Guide answers the fixed relation question only', 'guide 只回答固定的关系问题'),
         games='2452 of 2452', passed='', calls=2452, start='2026-11-30T19:15', end='2026-11-30T20:20', figs=['fig-relq'], state='Done'),
    dict(name=T('Cost over the full cosine range, 8 papers', '整个余弦范围上的代价，8 篇论文'), proto=T('Fixed relation question, batched guide', '固定的关系问题，合并 guide 调用'),
         **summ(rowset('emb_range'), 144), figs=['fig-embrange'], state='Done'),
    dict(name=T('A always kept, the same 40 pairs', '一直保留 A，同样的 40 对'), proto=T('Fixed relation question, A never removed, batched guide', '固定的关系问题，从不删除 A，合并 guide 调用'),
         **summ(rowset('emb_keep'), 120), figs=['fig-embkeep'], state='Done'),
]
EXPORT = 'https://github.com/wenhaochai/paper-distance/{}/8371159/{}'   # the public export commit (scripts/export_public.py)
CODE = [('scripts/memo_batch.py', 'data/memo/scores.csv'), ('scripts/kpg.py', 'runs/val1'), ('scripts/kpg2.py', 'runs/val2'),
        ('scripts/kpg3.py', 'runs/val3'), ('scripts/kpg3.py', 'runs/bench_kpg3'), ('scripts/kpg4.py', 'runs/bench_kpg4'),
        ('scripts/kpg2.py', 'runs/heldout_kpg2'), ('scripts/kpg3.py', 'runs/heldout_kpg3'), ('scripts/knoise.py', 'runs/bench_kpg3'),
        ('scripts/guide_batch.py', 'runs/bench_kpg3_gb'), ('scripts/kpg3.py', 'runs/novelty'),
        ('scripts/priced_guidance_carbon.patch', None), ('scripts/orig_batch.py', 'data/test87_eval.json'),
        ('scripts/relq.py', 'runs/relq'), ('scripts/emb_range_eval.py', 'runs/emb_range'), ('scripts/emb_keep_eval.py', 'runs/emb_keep')]
for r, (code, data) in zip(REC, CODE if os.environ.get('KYD_CODE_LINKS') else []):   # set once the repo is public
    r['code'] = ([[T('Code', '代码'), EXPORT.format('blob', code)],
                  *([[T('Data', '数据'), EXPORT.format('blob' if '.' in data.split('/')[-1] else 'tree', data)]] if data else [])] if code else
                 [[T('Code', '代码'), 'https://github.com/WhenWen/priced-guidance']])
for r in REC:
    r['wandb'] = 'none'   # API games, no W&B run; exp-org.js and the release checker read 'none' as no link
    if r['state'] == 'Running' and r.get('end'):
        r['state'] = 'Done'
os.makedirs(f'{SITE}/assets/data', exist_ok=True)
hdr = '/* Generated by kyd scripts/site_data.py; regenerate rather than hand-edit. */\n'
open(f'{SITE}/assets/data/kyd-figs.js', 'w').write(hdr + 'window.KYD_FIGS = ' + json.dumps(F, ensure_ascii=False, separators=(',', ':')) + ';\n')
open(f'{SITE}/assets/data/kyd-record.js', 'w').write(hdr + 'window.KYD_RECORD = ' + json.dumps({'rows': REC}, ensure_ascii=False, separators=(',', ':')) + ';\n')
print('figs', list(F), 'none share of answer bits %.2f' % share_none)
for r in REC:
    print(r['name']['en'], r['games'], r['passed'], r['calls'], r['start'], r['end'], r['state'])
