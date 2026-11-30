"""Recompute the numbers of the paper and compare each with the printed value at the printed precision.

Prints one PASS or FAIL line per number and a summary; exits with status 1 if any check fails.  Two kinds of line are
not counted as checks: NOTE marks a printed value that the code reproduces only to a stated tolerance, with the reason,
and SKIP marks the parametric bootstrap of Section 6.2, which runs only with --bootstrap (about ten minutes).

    python check_against_paper.py [--bootstrap]
"""
import argparse
import sys
import numpy as np
from scipy import stats
import astg
import likelihood as lk
from table1_exchange_budget import table1
from table4_derived_quantities import table4
from static_terms import summary as static_summary
from fit_length import single_encounter_lengths, main_fit, predictions, leave_one_out, law_anderson_ratio
from scatter import scatter_at_fit, joint, anderson, chi2_tracking
from null_encounters import table8
from models import table9, label, mixtures, robustness
import power_law

results = []


def check(name, value, printed, decimals):
    ok = abs(value - printed) <= 0.5 * 10**(-decimals) + 1e-9
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:62s} computed {value:+.{decimals + 3}f}  printed {printed:+.{decimals}f}")


def check_sci(name, value, printed, digits):
    """Compare in scientific notation at `digits` significant figures."""
    ok = float(f"{value:.{digits - 1}e}") == float(f"{printed:.{digits - 1}e}")
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:62s} computed {value:.{digits + 2}e}  printed {printed:.{digits - 1}e}")


def check_true(name, condition, detail=''):
    results.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}  {name:62s} {detail}")


def note(name, value, printed, tol, reason):
    print(f"NOTE  {name:62s} computed {value:+.3f}  printed {printed:+.1f}  (within {tol}: {reason})")
    results.append(abs(value - printed) <= tol)


ap = argparse.ArgumentParser(); ap.add_argument('--bootstrap', action='store_true'); args = ap.parse_args()
fl = astg.load_flybys()

# Section 2 and Appendix C
s = static_summary(); nu = s['nutation']; sc = s['scaling']; mo = s['moon']
check_sci('Eq. (3) Rg (m)', s['Rg'], 8.870e-3, 4)
check('Eq. (5) GM/c0^2 per unit lambda1 (mm)', s['per_lambda_mm'], 4.435, 3)
check_sci('Sec. 2.1 l = 2 suppression GM/(c0^2 rp)', s['l2_suppression'], 6e-10, 1)
check_sci('App. C solar force on the Earth (N)', nu['F_sun'], 3.54e22, 3)
check('App. C annual motion, major semi-axis (arcsec per m)', nu['semi'][0], 6.3, 1)
check('App. C annual motion, minor semi-axis (arcsec per m)', nu['semi'][1], 5.8, 1)
check('App. C numerical integration, major (arcsec per m)', nu['numerical'][0], 6.3, 1)
check('App. C numerical integration, minor (arcsec per m)', nu['numerical'][1], 5.8, 1)
check('Sec. 2.3 VLBI bound on d, major axis (um)', nu['bound_m'][0] * 1e6, 32, 0)
check('Sec. 2.3 VLBI bound on d, minor axis (um)', nu['bound_m'][1] * 1e6, 35, 0)
check_sci('Eq. (6) bound on |lambda1|', nu['lam_bound'], 8e-3, 1)
check_sci('Sec. 2.3 ASTG scaling lambda_11', sc['lam11'], 7.5e-4, 2)
check('Sec. 2.3 displacement for lambda_11 (um)', sc['d_m'] * 1e6, 3, 0)
check_sci('Sec. 7.2 fitted coupling over lambda_11 ("five million")', sc['ratio'], 5e6, 1)
check('App. C motion for d = 17.3 m (arcsec)', nu['at_fit'], 109, 0)
check('App. C monthly term of the Moon for d = 17.3 m (mas)', nu['moon_mas'], 45, 0)
check_sci('App. C Earth-Moon acceleration, low (m/s^2)', mo['acc'][0], 1.34e-12, 3)
check_sci('App. C Earth-Moon acceleration, high (m/s^2)', mo['acc'][1], 1.42e-12, 3)
check_sci('Sec. 2.3 Earth-Moon acceleration, "about" (m/s^2)', mo['acc'][1], 1.4e-12, 2)
check_sci('App. C part in the ecliptic, low (m/s^2)', mo['ecliptic'][0], 1.0e-13, 2)
check_sci('App. C part in the ecliptic, high (m/s^2)', mo['ecliptic'][1], 4.7e-13, 2)
check_sci('App. C eccentricity rate, up to (per year)', mo['edot_max'], 7e-10, 1)
check('App. C perihelion advance, low (arcsec per century)', mo['perihelion'][0], 0.2, 1)
check('App. C perihelion advance, high (arcsec per century)', mo['perihelion'][1], 0.9, 1)
check('Sec. 7.3 drag over a passage, Galileo I (mm/s)', s['drag']['Galileo I'], 0.04, 2)
check('Sec. 7.3 drag over a passage, NEAR (mm/s)', s['drag']['NEAR'], 0.25, 2)

# Table 1
T1 = {'Galileo I': (35.1, 4.81, 0.37, 4.8), 'NEAR': (92.2, 12.65, 0.01, 14.4), 'Cassini': (-32.0, -4.39, 2.20, -3.1),
      'Rosetta I': (6.95, 0.95, 0.02, 1.1), 'Galileo II': (-40.8, -5.60, 1.22, -6.0), 'MESSENGER': (0.08, 0.011, 0.006, 0.012)}
DEC1 = {'Galileo I': (1, 2, 2, 1), 'NEAR': (1, 2, 2, 1), 'Cassini': (1, 2, 2, 1), 'Rosetta I': (2, 2, 2, 1),
        'Galileo II': (1, 2, 2, 1), 'MESSENGER': (2, 3, 3, 3)}
for r in table1(fl):
    k = r['spacecraft']
    for lab, key, i in (('dE', 'dE', 0), ('dLz', 'dLz_1e5', 1), ('sigma', 'sigma_1e5', 2), ('dLz/J', 'dLz_over_J_1e6', 3)):
        check(f"Table 1 {k} {lab}", r[key], T1[k][i], DEC1[k][i])
check_sci('Sec. 3.2 NEAR exchange (m^2/s)', table1(fl)[1]['dLz_1e5'] * 1e5, 1.26e6, 3)

# Table 4
T4 = {'Galileo I': (7.331, 13.741, 2.473, 0.1486), 'NEAR': (6.910, 12.740, 1.814, 0.6254), 'Cassini': (7.546, 19.025, 5.852, -0.0215),
      'Rosetta I': (8.327, 10.519, 1.312, 0.1726), 'MESSENGER': (8.718, 10.387, 1.360, 0.0044), 'Rosetta II': (11.678, 12.487, 3.568, 0.0344),
      'EPOXI I': (21.945, 6.944, 1.655, 0.0391), 'EPOXI II': (49.828, 5.289, 2.497, 0.5197), 'Rosetta III': (8.859, 13.340, 2.955, 0.0375),
      'EPOXI III': (36.859, 5.727, 2.033, -0.5499), 'Juno': (6.933, 14.931, 2.877, 0.1977), 'Galileo II': (6.674, 14.080, 2.319, -0.1699)}
for r in table4(fl):
    k = r['spacecraft']
    for lab, key, i, dec in (('rp', 'rp_Mm', 0, 3), ('Vp', 'Vp_km_s', 1, 3), ('eps', 'eps', 2, 3), ('dcos', 'dcos', 3, 4)):
        check(f"Table 4 {k} {lab}", r[key], T4[k][i], dec)

# Section 5.1 and 5.2
fit = main_fit(fl)
ratio = law_anderson_ratio(fl, fit['L'])
check('Sec. 5.1 law / Anderson at EPOXI II (smallest)', ratio['EPOXI II'], 0.07, 2)
check('Sec. 5.1 law / Anderson at Rosetta I (largest)', ratio['Rosetta I'], 2.2, 1)
check_true('Sec. 5.1 EPOXI II and Rosetta I are the extremes',
           min(ratio, key=ratio.get) == 'EPOXI II' and max(ratio, key=ratio.get) == 'Rosetta I')
T5 = {'Galileo I': (31.9, 1, 2.4, 1), 'NEAR': (17.6, 1, 0.01, 2), 'Cassini': (212, 0, 106, 0), 'Rosetta I': (7.0, 1, 0.12, 2),
      'Galileo II': (26.9, 1, 6.5, 1), 'MESSENGER': (3.2, 1, 1.8, 1)}
t5 = {r['spacecraft']: r for r in single_encounter_lengths(fl)}
for k, (L, dl, sg, ds) in T5.items():
    check(f"Table 5 {k} L_i (m)", t5[k]['L'], L, dl)
    check(f"Table 5 {k} sigma (m)", t5[k]['sigma'], sg, ds)
four = [t5[k]['L'] for k in astg.ANOMALOUS]
check('Sec. 5.2 spread of single-encounter lengths ("about 30")', max(four) / min(four), 30, 0)
check('Sec. 5.2 spread without Cassini', t5['Galileo I']['L'] / t5['Rosetta I']['L'], 4.6, 1)
check('Sec. 5.2 Cassini from the global fit (sigma)', (t5['Cassini']['L'] - fit['L']) / t5['Cassini']['sigma'], 1.8, 1)
check('Eq. (15) L (m)', fit['L'], 17.3, 1)
check('Eq. (15) sigma L (m)', fit['sigma_L'], 2.6, 1)
check('Eq. (15) R^2 about the origin', fit['r2_origin'], 0.939, 3)
check('Eq. (15) t', fit['t'], 6.77, 2)
check('Eq. (15) p', fit['p'], 0.0066, 4)
check('Eq. (15) lambda1 (1e3)', fit['lam'] / 1e3, 3.902, 3)
check('Eq. (15) sigma lambda1 (1e3)', fit['se'] / 1e3, 0.576, 3)
check('Table 6 caption: relative uncertainty of L (%)', fit['u'] * 100, 15, 0)

# Section 5.3
c2, z = chi2_tracking(fl)
check('Sec. 5.3 chi^2 against tracking errors', c2, 8239, 0)
check('Sec. 5.3 Rosetta I standard deviations', abs(z['Rosetta I']), 88, 0)
sa = scatter_at_fit(fl); f = sa['f']
check('Sec. 5.3 f', f, 0.58, 2)
check('Sec. 5.3 f 68% low', sa['ci68'][0], 0.40, 2)
check('Sec. 5.3 f 68% high', sa['ci68'][1], 0.95, 2)
check('Sec. 5.3 f 95% low', sa['ci95'][0], 0.29, 2)
check('Sec. 5.3 f 95% high', sa['ci95'][1], 1.80, 2)
j = joint(fl)
check('Sec. 5.3 joint L (m)', j['coef'], 19.2, 1)
check('Sec. 5.3 joint L 68% low (m)', j['ci68'][0], 13.0, 1)
check('Sec. 5.3 joint L 68% high (m)', j['ci68'][1], 25.9, 1)
check('Sec. 5.3 joint f', j['f'], 0.52, 2)
a = anderson(fl)
check('Sec. 5.3 Anderson kappa (1e-6)', a['lam'] * 1e6, 3.12, 2)
check('Sec. 5.3 Anderson sigma kappa (1e-6)', a['se'] * 1e6, 0.13, 2)
check_true('Sec. 5.3 kappa within 1% of kappa_A', abs(a['lam'] / astg.KAPPA_A - 1) < 0.01, f"{(a['lam'] / astg.KAPPA_A - 1) * 100:+.2f}%")
check('Sec. 5.3 Anderson R^2 about the origin', a['r2_origin'], 0.995, 3)
check('Sec. 5.3 Anderson t', a['t'], 24, 0)
check('Sec. 5.3 Anderson f at kappa_A', a['f_at_kappa_A'], 0.081, 3)

# Table 6
T6 = {'Galileo I': (1.39, 0.83, -1.4), 'NEAR': (7.09, 4.26, 0.0), 'Cassini': (-0.14, 0.08, 1.8), 'Rosetta I': (1.63, 0.98, 1.0),
      'Galileo II': (-1.87, 1.12, 0.8)}
t6 = {r['spacecraft']: r for r in predictions(fl, fit, f)}
for k, (p, sp, dv) in T6.items():
    check(f"Table 6 {k} predicted (mm/s)", t6[k]['pred'], p, 2)
    check(f"Table 6 {k} uncertainty (mm/s)", t6[k]['sigma_pred'], sp, 2)
    check(f"Table 6 {k} deviation (sigma)", t6[k]['deviation'], dv, 1)
check('Sec. 5.4 Galileo I under-predicted by', t6['Galileo I']['observed'] / t6['Galileo I']['pred'], 1.8, 1)
check('Sec. 5.4 Rosetta I over-predicted by', t6['Rosetta I']['pred'] / t6['Rosetta I']['observed'], 2.5, 1)

# Table 7 and Section 5.5
T7 = {'Galileo I': (0.030, 1.00, 0.03, 16.9), 'NEAR': (0.900, 0.34, 1.03, 14.7), 'Cassini': (0.0002, -0.94, 0.0, 17.3), 'Rosetta I': (0.070, -1.11, 0.09, 18.1)}
loo, press, rss = leave_one_out(fl, fit)
for r in loo:
    k = r['encounter']; h, sr, cd, Ll = T7[k]
    check(f"Table 7 {k} leverage", r['leverage'], h, 4 if k == 'Cassini' else 3)
    check(f"Table 7 {k} standardised residual", r['std_residual'], sr, 2)
    if k == 'Cassini':
        check_true('Table 7 Cassini Cook\'s D < 0.01', r['cooks_d'] < 0.01, f"computed {r['cooks_d']:.5f}")
    else:
        check(f"Table 7 {k} Cook's D", r['cooks_d'], cd, 2)
    check(f"Table 7 {k} L(-i) (m)", r['L_loo'], Ll, 1)
lo = {r['encounter']: r for r in loo}
check('Sec. 5.5 NEAR share of sum X^2 (%)', lo['NEAR']['leverage'] * 100, 90, 0)
check('Sec. 5.5 without NEAR sigma L (m)', lo['NEAR']['sigma_loo'], 9.7, 1)
check('Sec. 5.5 without NEAR p', lo['NEAR']['p_loo'], 0.27, 2)
check('Sec. 5.5 without Rosetta I sigma L (m)', lo['Rosetta I']['sigma_loo'], 2.5, 1)
check('Sec. 5.5 without Rosetta I p', lo['Rosetta I']['p_loo'], 0.019, 3)
check('Sec. 5.5 largest leave-one-out factor', max(max(r['L_loo'] / fit['L'], fit['L'] / r['L_loo']) for r in loo), 1.2, 1)
check('Sec. 5.5 PRESS (mm/s)^2', press, 6.3, 1)
check('Sec. 5.5 RSS (mm/s)^2', rss, 4.7, 1)
check('Sec. 5.5 PRESS above RSS (%)', (press / rss - 1) * 100, 34, 0)
c5 = main_fit(fl, names=astg.ANOMALOUS + ['Galileo II'])
check('Eq. (16) L (m)', c5['L'], 17.8, 1)
check('Eq. (16) sigma L (m)', c5['sigma_L'], 2.4, 1)
check('Eq. (16) t', c5['t'], 7.44, 2)
check('Eq. (16) p', c5['p'], 0.0017, 4)

# Table 8 and Section 6.1
T8 = {'MESSENGER': (0.038, 0.022, 4.5, 1.3, 3.6, 1.1), 'Rosetta II': (0.139, 0.749, 1.4, 1.1, 7.5, 1.7),
      'Rosetta III': (0.247, 0.766, 2.3, 1.4, 7.7, 1.7), 'Juno': (1.901, 4.430, 5.5, 1.6, 22.1, 1.7),
      'EPOXI I': (0.081, 0.207, 0.8, 0.7, 2.1, 1.3), 'EPOXI II': (0.273, 3.647, 2.5, 1.4, 36.5, 1.7),
      'EPOXI III': (-0.488, -3.326, 4.0, 1.6, 33.3, 1.7)}
t8 = table8(fl, f)
for r in t8['rows']:
    k = r['spacecraft']; P, A, l0, lf, a0, af = T8[k]
    check(f"Table 8 {k} law (mm/s)", r['law'], P, 3)
    check(f"Table 8 {k} Anderson (mm/s)", r['anderson'], A, 3)
    check(f"Table 8 {k} law deviation without scatter", abs(r['law0']), l0, 1)
    check(f"Table 8 {k} law deviation with scatter", abs(r['law_f']), lf, 1)
    check(f"Table 8 {k} Anderson deviation without scatter", abs(r['and0']), a0, 1)
    check(f"Table 8 {k} Anderson deviation with scatter", abs(r['and_f']), af, 1)
c = t8['chi2']
check('Table 8 chi^2 law without scatter', c['law0'], 81, 0)
check('Table 8 chi^2 law with scatter', c['law_f'], 12.6, 1)
check('Table 8 chi^2 Anderson without scatter', c['and0'], 3059, 0)
check('Table 8 chi^2 Anderson with scatter', c['and_f'], 17.4, 1)
check('Sec. 6.1 p of the law with scatter', stats.chi2.sf(c['law_f'], 7), 0.08, 2)
check('Sec. 6.1 p of the Anderson relation with scatter', stats.chi2.sf(c['and_f'], 7), 0.015, 3)
check('Sec. 6.1 relative uncertainty of L, u', t8['u'], 0.15, 2)
check('Sec. 6.1 ceiling of the law', t8['ceiling_law'], 1.67, 2)
check('Sec. 6.1 ceiling of the Anderson relation', t8['ceiling_and'], 1.72, 2)
check('Sec. 6.1 chi^2 ceiling of seven nulls against the law', t8['chi2_ceiling'], 19.4, 1)
for fq, (cl, pl, ca) in ((0.40, (21.2, 0.004, 34.7)), (0.95, (5.8, None, 6.9))):
    cc = table8(fl, fq)['chi2']
    check(f'Sec. 6.1 chi^2 law at f = {fq:.2f}', cc['law_f'], cl, 1)
    if pl is not None:
        check(f'Sec. 6.1 p of the law at f = {fq:.2f}', stats.chi2.sf(cc['law_f'], 7), pl, 3)
    check(f'Sec. 6.1 chi^2 Anderson at f = {fq:.2f}', cc['and_f'], ca, 1)

# Table 9
T9 = {'Anderson, date before mid-2005': (3, 0.0, 2.93, 0.066, None), 'Anderson, mixture': (3, 13.5, 2.93, 0.067, 0.34),
      'Law, date before mid-2005': (3, 15.6, 19.2, 0.52, None), 'Anderson, perigee below 2000 km': (3, 16.8, 2.34, 0.55, None),
      'Anderson, S < 0': (3, 17.0, 2.11, 0.59, None), 'Anderson, both declinations negative': (3, 17.6, 2.34, 0.55, None),
      'Law, both declinations negative': (3, 20.1, 14.8, 0.78, None), 'Law, perigee below 2000 km': (3, 21.5, 14.6, 0.81, None),
      'Law, S < 0': (3, 21.5, 12.5, 0.90, None), 'Power law, Eq. (17)': (4, 23.8, 7.2, 0.63, None),
      'Law, mixture': (3, 26.2, 14.9, 0.73, 0.45), 'Law alone': (2, 27.0, 7.7, 1.33, None), 'Anderson alone': (2, 34.4, 1.14, 1.17, None)}
rows = table9(); by = {label(r): r for r in rows}
check_true('Table 9 order of the models', [label(r) for r in rows] == list(T9), ' > '.join(label(r).split(',')[0] for r in rows[:3]) + ' ...')
for name, (k, d, coef, ff, w) in T9.items():
    r = by[name]
    check_true(f"Table 9 {name}: k", r['k'] == k, f"computed {r['k']}  printed {k}")
    check(f"Table 9 {name}: dAICc", r['daicc'], d, 1)
    if r['relation'] == 'anderson':
        check(f"Table 9 {name}: kappa (1e-6)", r['coef'] * 1e6, coef, 2)
    else:
        check(f"Table 9 {name}: {'alpha' if r['relation'] == 'power' else 'L (m)'}", r['coef'], coef, 1)
    check(f"Table 9 {name}: f", r['f'], ff, 3 if name.startswith('Anderson, date') or name == 'Anderson, mixture' else 2)
    if w is not None:
        check(f"Table 9 {name}: w", r['w'], w, 2)
check('Sec. 6.1 mixture margin for the Anderson relation', by['Law, mixture']['aicc'] - by['Anderson, mixture']['aicc'], 12.7, 1)
check('Sec. 6.1 date-rule margin for the Anderson relation',
      by['Law, date before mid-2005']['aicc'] - by['Anderson, date before mid-2005']['aicc'], 15.6, 1)
check('Sec. 6.1 law alone over Anderson alone', by['Anderson alone']['aicc'] - by['Law alone']['aicc'], 7.5, 1)
check('Sec. 6.1 Anderson scatter "7%"', by['Anderson, date before mid-2005']['f'] * 100, 7, 0)
check('Sec. 6.1 law scatter low end "52%"', min(by[n]['f'] for n in ('Law, date before mid-2005', 'Law, mixture')) * 100, 52, 0)
check('Sec. 6.1 law scatter high end "73%"', by['Law, mixture']['f'] * 100, 73, 0)
rb = robustness(fl)
check('Sec. 6.1 margin with one anomalous encounter removed, low', min(rb['without'].values()), 6.4, 1)
check('Sec. 6.1 margin with one anomalous encounter removed, high', max(rb['without'].values()), 16.6, 1)
check('Sec. 6.1 margin with kappa fixed at kappa_A', rb['kappa_A'], 15.1, 1)
check('Sec. 6.1 margin with Galileo II and revised Cassini', rb['with_corrected'], 11.1, 1)
mx = mixtures()
for k in ('Galileo I', 'NEAR', 'Rosetta I'):
    check(f'Sec. 6.1 Anderson mixture membership {k}', mx['anderson']['membership'][k], 1.00, 2)
check('Sec. 6.1 Anderson mixture membership Cassini', mx['anderson']['membership']['Cassini'], 0.70, 2)
check_true('Sec. 6.1 every null below 0.08 under the Anderson mixture', max(mx['anderson']['membership'][k] for k in astg.NULLS) < 0.08,
           f"largest {max(mx['anderson']['membership'][k] for k in astg.NULLS):.3f}")
check('Sec. 6.1 Anderson w', mx['anderson']['w'], 0.34, 2)
check('Sec. 6.1 Anderson w 68% low', mx['anderson']['w_ci68'][0], 0.21, 2)
check('Sec. 6.1 Anderson w 68% high', mx['anderson']['w_ci68'][1], 0.50, 2)
check('Sec. 6.1 law w', mx['law']['w'], 0.45, 2)
check('Sec. 6.1 law w 68% low', mx['law']['w_ci68'][0], 0.25, 2)
check('Sec. 6.1 law w 68% high', mx['law']['w_ci68'][1], 0.70, 2)
check('Sec. 6.1 Juno membership under the law mixture', mx['law']['membership']['Juno'], 0.05, 2)

# Section 6.2 and Table 10
rec = lk.Record(fl); b = power_law.best(rec); pr = power_law.profiles(rec, b)
check('Sec. 6.2 alpha', b['alpha'], 7.2, 1)
check('Table 10 caption alpha', b['alpha'], 7.24, 2)
check('Table 10 caption beta', b['beta'], 0.88, 2)
check('Table 10 caption f', b['f'], 0.63, 2)
check('Sec. 6.2 beta', b['beta'], 0.9, 1)
note('Sec. 6.2 alpha 68% low', pr['alpha_ci68'][0], 3.9, 0.1, 'paper quotes the outermost 0.1-grid point inside the interval')
note('Sec. 6.2 alpha 68% high', pr['alpha_ci68'][1], 12.1, 0.15, 'profile at 12.2 sits 0.003 below the threshold')
check('Sec. 6.2 alpha lower 95% limit', pr['alpha_low95'], 2.1, 1)
check('Sec. 6.2 alpha = 0: change of 2 ln L', pr['alpha0'], 18.9, 1)
check_sci('Sec. 6.2 alpha = 0: asymptotic chi^2_1 p', pr['alpha0_asymptotic_p'], 1.4e-5, 2)
check('Sec. 6.2 alpha = 2: change of 2 ln L', pr['alpha2'], 4.2, 1)
note('Sec. 6.2 beta 68% low', pr['beta_ci68'][0], 0.0, 0.1, 'paper quotes the outermost 0.1-grid point inside the interval')
note('Sec. 6.2 beta 68% high', pr['beta_ci68'][1], 1.6, 0.1, 'paper quotes the outermost 0.1-grid point inside the interval')
check('Sec. 6.2 beta = 0 cost', pr['beta0'], 0.9, 1)
check('Sec. 6.2 beta = 2 cost', pr['beta2'], 2.0, 1)
if args.bootstrap:
    bs0 = power_law.bootstrap(rec, pr['alpha0_fit'], 0.0, pr['alpha0'], b)
    check_true('Sec. 6.2 bootstrap at alpha = 0: none of 400 reach 18.9 (p < 0.003)', bs0['exceed'] == 0, f"{bs0['exceed']} of {bs0['n']}")
    bs2 = power_law.bootstrap(rec, pr['alpha2_fit'], 2.0, pr['alpha2'], b)
    ok = abs(bs2['p'] - 0.13) <= 2 * np.sqrt(0.13 * 0.87 / bs2['n'])
    check_true('Sec. 6.2 bootstrap at alpha = 2: p = 0.13 within two Monte Carlo errors', ok, f"p = {bs2['p']:.3f} ({bs2['exceed']} of {bs2['n']})")
else:
    print('SKIP  Sec. 6.2 parametric bootstrap (run with --bootstrap)')
T10 = {'Galileo I': (26.94, -6.51, 0.00), 'NEAR': (12.35, 0.16, 0.63), 'Cassini': (8.10, 0.63, 0.66), 'Rosetta I': (6.91, 2.16, 0.68),
       'MESSENGER': (6.46, 0.86, 0.67), 'Rosetta II': (7.01, 0.92, 0.63), 'Rosetta III': (4.69, 1.47, 0.58), 'Juno': (6.87, 1.02, 0.27),
       'EPOXI I': (7.24, 0.88, 0.63), 'EPOXI II': (7.24, 0.88, 0.63), 'EPOXI III': (7.24, 0.88, 0.63)}
t10 = power_law.table10(rec)
for k, (al, be, ff) in T10.items():
    check(f"Table 10 without {k}: alpha", t10[k]['alpha'], al, 2)
    check(f"Table 10 without {k}: beta", t10[k]['beta'], be, 2)
    check(f"Table 10 without {k}: f", t10[k]['f'], ff, 2)
check('Sec. 6.2 power law over the law with the date rule (dAICc)', b['aicc'] - by['Law, date before mid-2005']['aicc'], 8.3, 1)

n_fail = results.count(False)
print(f"\n{len(results) - n_fail} of {len(results)} checks pass" + (f", {n_fail} FAIL" if n_fail else ''))
sys.exit(1 if n_fail else 0)
