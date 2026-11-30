"""Determination of the length of the phenomenological law (Sections 5.1, 5.2, 5.4 to 5.6).

  Sec. 5.1  ratio of the law to the Anderson relation across the record
  Table 5   length implied by each encounter on its own, L_i = (dVp/Vp) p_s / dcos, sigma propagated from sigma(dVp)
  Eq. (15)  no-intercept least-squares fit to the four anomalous encounters, R^2 about the origin, t, p
  Table 6   predictions at L = 17.3 m; the uncertainty combines the 15% uncertainty of L with the intrinsic scatter f
            of Section 5.3 (scatter.py); deviations add the measurement error
  Table 7   leverage, standardised residual, Cook's distance and leave-one-out refits; PRESS and the residual sum of
            squares, both in (mm/s)^2
  Eq. (16)  control fit with Galileo II at the drag-corrected value of Anderson et al. (2008)."""
import numpy as np
from scipy import stats
import astg
import likelihood as lk

ANOM = astg.ANOMALOUS
TABLE5 = ['Galileo I', 'NEAR', 'Cassini', 'Rosetta I', 'Galileo II', 'MESSENGER']


def to_m(lam):
    return lam * astg.GM_C2


def single_encounter_lengths(fl):
    rows = []
    for k in TABLE5:
        r = fl[k]; d = astg.derived(r)
        rows.append(dict(spacecraft=k, L=to_m(r['dVp_mm_s'] * 1e-3 / d['vp'] / d['X']),
                         sigma=to_m(r['sigma_dVp_mm_s'] * 1e-3 / d['vp'] / abs(d['X']))))
    return rows


def main_fit(fl, names=ANOM, override=None):
    f = astg.anomalous_fit(fl, dvp_override=override, names=names)
    f['L'] = to_m(f['lam']); f['sigma_L'] = to_m(f['se']); f['u'] = f['se'] / f['lam']
    return f


def law_anderson_ratio(fl, L):
    out = {}
    for k in astg.ANOMALOUS + astg.NULLS + ['Galileo II']:
        out[k] = astg.law_dvp(fl[k], L) / astg.anderson_dvp(fl[k])
    return out


def predictions(fl, fit, f):
    rows = []
    for k in ANOM + ['Galileo II']:
        r = fl[k]; P = astg.law_dvp(fl[k], fit['L'])
        sp = abs(P) * np.hypot(fit['u'], f)
        dev = (P - r['dVp_mm_s']) / np.hypot(r['sigma_dVp_mm_s'], sp)
        rows.append(dict(spacecraft=k, observed=r['dVp_mm_s'], sigma=r['sigma_dVp_mm_s'], pred=P, sigma_pred=sp, deviation=dev))
    return rows


def leave_one_out(fl, fit):
    d = [astg.derived(fl[k]) for k in ANOM]
    x = np.array([q['X'] for q in d]); vp = np.array([q['vp'] for q in d])
    y = np.array([fl[k]['dVp_mm_s'] * 1e-3 for k in ANOM]) / vp
    h = fit['leverage']; s2 = fit['s2']; res = fit['res']
    sres = res / np.sqrt(s2 * (1 - h))
    cook = sres**2 * h / (1 - h)
    rows = []
    for i, k in enumerate(ANOM):
        m = np.arange(len(ANOM)) != i
        sub = astg.fit_through_origin(x[m], y[m])
        rows.append(dict(encounter=k, leverage=h[i], std_residual=sres[i], cooks_d=cook[i], L_loo=to_m(sub['lam']),
                         sigma_loo=to_m(sub['se']), p_loo=sub['p']))
    press = np.sum((res / (1 - h) * vp * 1e3)**2)
    rss = np.sum((res * vp * 1e3)**2)
    return rows, press, rss


if __name__ == '__main__':
    from scatter import scatter_at_fit
    fl = astg.load_flybys()
    fit = main_fit(fl)
    ratio = law_anderson_ratio(fl, fit['L'])
    lo, hi = min(ratio, key=ratio.get), max(ratio, key=ratio.get)
    print(f"Section 5.1: law / Anderson ranges from {ratio[lo]:.2f} at {lo} to {ratio[hi]:.1f} at {hi}")
    print('\nTable 5. Length implied by each encounter')
    t5 = single_encounter_lengths(fl)
    for r in t5:
        print(f"  {r['spacecraft']:11s} L_i = {r['L']:7.2f} m   sigma = {r['sigma']:7.3f} m")
    four = [r['L'] for r in t5 if r['spacecraft'] in ANOM]
    no_cas = [r['L'] for r in t5 if r['spacecraft'] in ('Galileo I', 'NEAR', 'Rosetta I')]
    cas = t5[2]
    print(f"  spread {max(four) / min(four):.0f} ({max(no_cas) / min(no_cas):.1f} without Cassini); Cassini "
          f"{(cas['L'] - fit['L']) / cas['sigma']:.1f} sigma from the global fit")
    print(f"\nEq. (15): L = {fit['L']:.2f} +- {fit['sigma_L']:.2f} m ({fit['u'] * 100:.1f}%), R^2 = {fit['r2_origin']:.3f} about the origin, "
          f"t = {fit['t']:.2f}, p = {fit['p']:.4f}; lambda1 = ({fit['lam'] / 1e3:.3f} +- {fit['se'] / 1e3:.3f}) e3")
    f = scatter_at_fit(fl)['f']
    print(f"\nTable 6. Predictions at L = {fit['L']:.2f} m with f = {f:.3f}, mm/s")
    rows = predictions(fl, fit, f)
    for r in rows:
        print(f"  {r['spacecraft']:11s} observed {r['observed']:+.3f} +- {r['sigma']:.3f}  predicted {r['pred']:+.2f} +- {r['sigma_pred']:.2f}"
              f"  deviation {r['deviation']:+.1f}")
    print(f"  Galileo I under-predicted by {rows[0]['observed'] / rows[0]['pred']:.1f}, Rosetta I over-predicted by {rows[3]['pred'] / rows[3]['observed']:.1f}")
    loo, press, rss = leave_one_out(fl, fit)
    print('\nTable 7. Leave-one-out sensitivity')
    for r in loo:
        print(f"  {r['encounter']:10s} h = {r['leverage']:.4f}  std. residual {r['std_residual']:+.2f}  Cook's D {r['cooks_d']:.3f}"
              f"  L(-i) = {r['L_loo']:.1f} +- {r['sigma_loo']:.1f} m (p = {r['p_loo']:.3f})")
    print(f"  all within a factor {max(max(r['L_loo'] / fit['L'], fit['L'] / r['L_loo']) for r in loo):.2f} of the full sample")
    print(f"  PRESS = {press:.1f} (mm/s)^2, RSS = {rss:.1f} (mm/s)^2, {(press / rss - 1) * 100:.0f}% above")
    c = main_fit(fl, names=ANOM + ['Galileo II'])
    print(f"\nEq. (16), Galileo II added: L = {c['L']:.2f} +- {c['sigma_L']:.2f} m, t = {c['t']:.2f}, p = {c['p']:.4f}")
