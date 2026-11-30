"""Intrinsic scatter of the law and the Anderson relation on the four anomalous encounters (Section 5.3).

  chi^2 of the law against the tracking errors alone, and the deviation of Rosetta I
  f by maximum likelihood at the least-squares length of Eq. (15), with 68% and 95% profile-likelihood intervals
  L and f fitted together by maximum likelihood, with the 68% profile interval of L
  the Anderson relation fitted in perigee form by least squares through the origin, Y = kappa dcos Vinf^2 / Vp^2,
  and its intrinsic scatter at kappa_A.
The likelihood is Gaussian in the perigee anomaly with variance sigma_i^2 + (f P_i)^2 (likelihood.py)."""
import numpy as np
import astg
import likelihood as lk
from fit_length import main_fit


def scatter_at_fit(fl=None):
    fl = fl or astg.load_flybys()
    an = lk.Record(fl, astg.ANOMALOUS); L = main_fit(fl)['L']
    best = lk.fit(an, 'law', 'alone', coef=L)
    stat = lambda f: lk.fit(an, 'law', 'alone', coef=L, f=f)
    best['ci68'] = lk.interval(stat, best['f'], best['lnl'], 0.05, 5.0, 1.0)
    best['ci95'] = lk.interval(stat, best['f'], best['lnl'], 0.05, 5.0, 3.841)
    best['L'] = L
    return best


def joint(fl=None):
    fl = fl or astg.load_flybys()
    an = lk.Record(fl, astg.ANOMALOUS)
    j = lk.fit(an, 'law', 'alone')
    j['ci68'] = lk.interval(lambda c: lk.fit(an, 'law', 'alone', coef=c), j['coef'], j['lnl'], 1.0, 60.0, 1.0)
    return j


def anderson(fl=None):
    fl = fl or astg.load_flybys()
    an = lk.Record(fl, astg.ANOMALOUS)
    x = an.dcos * an.vinf**2 / an.vp**2; y = an.y * 1e-3 / an.vp
    ols = astg.fit_through_origin(x, y)
    ols['f_at_kappa_A'] = lk.fit(an, 'anderson', 'alone', coef=astg.KAPPA_A)['f']
    return ols


def chi2_tracking(fl=None):
    fl = fl or astg.load_flybys()
    an = lk.Record(fl, astg.ANOMALOUS); L = main_fit(fl)['L']
    z = (an.y - L * an.xlaw) / an.s
    return float(np.sum(z**2)), dict(zip(an.names, z))


if __name__ == '__main__':
    fl = astg.load_flybys()
    c2, z = chi2_tracking(fl)
    print(f"chi^2 against tracking errors alone: {c2:.0f} on 3 dof; Rosetta I {abs(z['Rosetta I']):.0f} standard deviations")
    s = scatter_at_fit(fl)
    print(f"f at L = {s['L']:.2f} m: {s['f']:.4f}; 68% {s['ci68'][0]:.2f} to {s['ci68'][1]:.2f}; 95% {s['ci95'][0]:.2f} to {s['ci95'][1]:.2f}")
    j = joint(fl)
    print(f"joint: L = {j['coef']:.2f} m (68% {j['ci68'][0]:.1f} to {j['ci68'][1]:.1f}), f = {j['f']:.3f}")
    a = anderson(fl)
    print(f"Anderson, perigee form: kappa = ({a['lam'] * 1e6:.3f} +- {a['se'] * 1e6:.3f}) e-6 ({(a['lam'] / astg.KAPPA_A - 1) * 100:+.1f}% from kappa_A), "
          f"R^2 = {a['r2_origin']:.3f} about the origin, t = {a['t']:.1f}; f at kappa_A = {a['f_at_kappa_A']:.3f}")
