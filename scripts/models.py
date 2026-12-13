"""Models of the eleven encounters compared by likelihood (Section 6.1, Table 9).

Each relation (the law of Eq. 12 and the Anderson relation converted to perigee) is fitted to the eleven encounters
(Galileo II excluded) by maximum likelihood with a fractional intrinsic scatter f:
  alone     every encounter shows the relation (k = 2)
  mixture   each encounter shows it with probability w or shows no anomaly (k = 3)
  rule      the relation acts only inside the class of a selection rule of the second paper (k = 3, the rule
            counting as one parameter)
together with the power law of Eq. (17) (power_law.py, k = 4).  AICc = 2k - 2 ln L + 2k(k+1)/(n-k-1), n = 11.
Also: membership probabilities and the 68% profile interval of w under each mixture, and the margin of the Anderson
mixture over the law mixture with each anomalous encounter removed, with kappa fixed at kappa_A and with Galileo II
(at its drag-corrected residual of the second paper) and the revised Cassini value added."""
import astg
import likelihood as lk

GALILEO_II_RESIDUAL = (1.7628, 2.33)     # mm/s, second paper, Section 2.4
CASSINI_REVISED = (-0.42, 0.42)          # mm/s, Jouannic et al. (2015)


def table9(rec=None, with_power=True):
    rec = rec or lk.Record()
    rows = []
    for rel in ('anderson', 'law'):
        rows.append(lk.fit(rec, rel, 'alone'))
        rows.append(lk.fit(rec, rel, 'mixture'))
        for r in lk.RULES:
            rows.append(lk.fit(rec, rel, 'rule', r))
    if with_power:
        p = lk.fit_power(rec)
        p.update(relation='power', model='alone', rule=None, coef=p['alpha'], w=None)
        rows.append(p)
    best = min(r['aicc'] for r in rows)
    for r in rows:
        r['daicc'] = r['aicc'] - best
    return sorted(rows, key=lambda r: r['aicc'])


def label(r):
    if r['relation'] == 'power':
        return 'Power law, Eq. (17)'
    name = 'Anderson' if r['relation'] == 'anderson' else 'Law'
    if r['model'] == 'alone':
        return f'{name} alone'
    if r['model'] == 'mixture':
        return f'{name}, mixture'
    return f"{name}, {lk.RULE_LABELS[r['rule']]}"


def mixtures(rec=None):
    rec = rec or lk.Record()
    out = {}
    for rel in ('law', 'anderson'):
        m = lk.fit(rec, rel, 'mixture')
        m['membership'] = dict(zip(rec.names, lk.membership(rec, m['pred'], m['f'], m['w'])))
        m['w_ci68'] = lk.interval(lambda w: lk.fit(rec, rel, 'mixture', w=w), m['w'], m['lnl'], 0.02, 0.98, 1.0)
        out[rel] = m
    return out


def margin(rec):
    return lk.fit(rec, 'law', 'mixture')['aicc'] - lk.fit(rec, 'anderson', 'mixture')['aicc']


def robustness(fl=None):
    fl = fl or astg.load_flybys()
    rec = lk.Record(fl)
    out = {'base': margin(rec)}
    out['without'] = {k: margin(rec.subset([n for n in rec.names if n != k])) for k in astg.ANOMALOUS}
    out['kappa_A'] = lk.fit(rec, 'law', 'mixture')['aicc'] - lk.fit(rec, 'anderson', 'mixture', coef=astg.KAPPA_A)['aicc']
    r12 = lk.Record(fl, lk.RECORD + ['Galileo II'], override={'Galileo II': GALILEO_II_RESIDUAL, 'Cassini': CASSINI_REVISED})
    out['with_corrected'] = margin(r12)
    return out


if __name__ == '__main__':
    fl = astg.load_flybys(); rec = lk.Record(fl)
    rows = table9(rec)
    print('Table 9. Models of the eleven encounters')
    for r in rows:
        coef = f"alpha = {r['coef']:.1f}" if r['relation'] == 'power' else (
            f"kappa = {r['coef'] * 1e6:.2f}e-6" if r['relation'] == 'anderson' else f"L = {r['coef']:.1f} m")
        w = f"  w = {r['w']:.2f}" if r['w'] is not None else ''
        print(f"  {label(r):38s} k = {r['k']}  dAICc = {r['daicc']:5.1f}  {coef:18s} f = {r['f']:.3f}{w}")
    by = {label(r): r for r in rows}
    print(f"\n  Anderson mixture over law mixture: {by['Law, mixture']['aicc'] - by['Anderson, mixture']['aicc']:.1f}; "
          f"date rule: {by['Law, date before mid-2005']['aicc'] - by['Anderson, date before mid-2005']['aicc']:.1f}; "
          f"law alone over Anderson alone: {by['Anderson alone']['aicc'] - by['Law alone']['aicc']:.1f}; "
          f"power law over law with the date rule: {by['Power law, Eq. (17)']['aicc'] - by['Law, date before mid-2005']['aicc']:.1f}")
    rb = robustness(fl)
    print('  Anderson mixture over law mixture with one anomalous encounter removed: ' +
          ', '.join(f"{k} {v:.1f}" for k, v in rb['without'].items()))
    print(f"  kappa fixed at kappa_A: {rb['kappa_A']:.1f}; with Galileo II and the revised Cassini value: {rb['with_corrected']:.1f}")
    mx = mixtures(rec)
    for rel, m in mx.items():
        print(f"\n{rel} mixture: w = {m['w']:.2f} (68% {m['w_ci68'][0]:.2f} to {m['w_ci68'][1]:.2f}), f = {m['f']:.3f}")
        print('  ' + ', '.join(f"{k} {v:.2f}" for k, v in m['membership'].items()))
