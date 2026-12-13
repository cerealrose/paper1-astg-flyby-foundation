"""The radial dependence tested directly (Section 6.2, Table 10, Eq. 17).

  Eq. (17)  dE = K dcos (Vinf / 8 km/s)^beta (rp / 7000 km)^(-alpha), fitted to the eleven encounters with fractional
            scatter by maximum likelihood; the law is (alpha, beta) = (2, 0) and the Anderson relation (0, 2)
  profiles  68% profile-likelihood intervals of alpha and beta, the lower 95% limit of alpha, and the change of
            2 ln L at alpha = 0, alpha = 2, beta = 0 and beta = 2
  bootstrap the change of 2 ln L at alpha = 0 and at alpha = 2 calibrated with a parametric bootstrap: data sets are
            simulated from the best fit with alpha fixed, each encounter drawn from a Gaussian of variance
            sigma_i^2 + (f P_i)^2, and refitted with alpha free and fixed (400 sets each, seed 2026)
  Table 10  refits with each encounter removed

The paper quotes the 68% intervals as the outermost points of a 0.1 grid inside the interval (alpha 3.9 to 12.1,
beta 0.0 to 1.6); the converged profile gives the ends printed below."""
import argparse
import numpy as np
from scipy import stats
import likelihood as lk

SEED = 2026


def best(rec=None):
    return lk.fit_power(rec or lk.Record())


def profiles(rec=None, b=None):
    rec = rec or lk.Record(); b = b or best(rec)
    pa = lambda a: lk.fit_power(rec, alpha=a)
    pb = lambda x: lk.fit_power(rec, beta=x)
    out = dict(alpha_ci68=lk.interval(pa, b['alpha'], b['lnl'], 0.0, 40.0, 1.0),
               alpha_low95=lk.interval(pa, b['alpha'], b['lnl'], -5.0, 40.0, 3.841)[0],
               beta_ci68=lk.interval(pb, b['beta'], b['lnl'], -5.0, 10.0, 1.0))
    for key, st in (('alpha0', pa(0.0)), ('alpha2', pa(2.0)), ('beta0', pb(0.0)), ('beta2', pb(2.0))):
        out[key] = 2 * (b['lnl'] - st['lnl'])
        out[key + '_fit'] = st
    out['alpha0_asymptotic_p'] = stats.chi2.sf(out['alpha0'], 1)
    return out


def bootstrap(rec, null_fit, alpha, observed, b, n=400, seed=SEED):
    """Fraction of data sets simulated from null_fit (alpha fixed) whose change of 2 ln L reaches `observed`."""
    rng = np.random.default_rng(seed)
    mu = null_fit['pred']; sd = np.sqrt(rec.s**2 + (null_fit['f'] * mu)**2)
    st0 = [(null_fit['K'], null_fit['f'], alpha, null_fit['beta'])]
    st1 = st0 + [(b['K'], b['f'], b['alpha'], b['beta']), (null_fit['K'], null_fit['f'], 7.0, 1.0)]
    stat = []
    for _ in range(n):
        sim = rec.subset(rec.names); sim.y = rng.normal(mu, sd)
        f0 = lk.fit_power(sim, alpha=alpha, starts=st0)
        f1 = lk.fit_power(sim, starts=st1 + [(f0['K'], f0['f'], alpha + 0.5, f0['beta'])])
        stat.append(2 * (f1['lnl'] - f0['lnl']))
    stat = np.array(stat)
    k = int(np.sum(stat >= observed))
    return dict(n=n, exceed=k, p=k / n, mc_se=np.sqrt(max(k, 1) / n * (1 - k / n) / n), stats=stat)


def table10(rec=None):
    rec = rec or lk.Record()
    return {k: lk.fit_power(rec.subset([n for n in rec.names if n != k])) for k in rec.names}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--bootstrap', type=int, default=400, help='data sets per test (0 to skip)')
    args = ap.parse_args()
    rec = lk.Record(); b = best(rec)
    print(f"Eq. (17): alpha = {b['alpha']:.2f}, beta = {b['beta']:.2f}, f = {b['f']:.2f}, K = {b['K']:.1f} J/kg")
    pr = profiles(rec, b)
    print(f"  alpha 68%: {pr['alpha_ci68'][0]:.2f} to {pr['alpha_ci68'][1]:.2f}; lower 95% limit {pr['alpha_low95']:.1f}")
    print(f"  alpha = 0 worsens 2 ln L by {pr['alpha0']:.1f} (asymptotic chi^2_1 p = {pr['alpha0_asymptotic_p']:.1e}); alpha = 2 by {pr['alpha2']:.1f}")
    print(f"  beta 68%: {pr['beta_ci68'][0]:.2f} to {pr['beta_ci68'][1]:.2f}; beta = 0 costs {pr['beta0']:.1f}, beta = 2 costs {pr['beta2']:.1f}")
    if args.bootstrap:
        for a, key in ((0.0, 'alpha0'), (2.0, 'alpha2')):
            bs = bootstrap(rec, pr[key + '_fit'], a, pr[key], b, n=args.bootstrap)
            print(f"  bootstrap at alpha = {a:.0f}: {bs['exceed']} of {bs['n']} reach {pr[key]:.1f}, p = {bs['p']:.3f}"
                  + (f" (< {1 / bs['n']:.4f})" if bs['exceed'] == 0 else f" +- {bs['mc_se']:.3f} (Monte Carlo)"))
    print('\nTable 10. Refits with each encounter removed')
    for k, r in table10(rec).items():
        print(f"  {k:12s} alpha = {r['alpha']:6.2f}  beta = {r['beta']:6.2f}  f = {r['f']:.2f}")
