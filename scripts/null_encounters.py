"""The null encounters against the law and the Anderson relation (Section 6.1, Table 8).

Each deviation is (P - observed) / sqrt(sigma^2 + (f^2 + u^2) P^2), with u = 0.148 the relative uncertainty of L
for the law (zero for the Anderson relation) and f the intrinsic scatter of Section 5.3 (zero in the first column).
As sigma/P -> 0 the deviation tends to 1/sqrt(f^2 + u^2), which caps the chi^2 of seven nulls."""
import numpy as np
from scipy import stats
import astg
import likelihood as lk
from fit_length import main_fit
from scatter import scatter_at_fit


def table8(fl=None, f=None):
    fl = fl or astg.load_flybys()
    fit = main_fit(fl); L, u = fit['L'], fit['u']
    f = f if f is not None else scatter_at_fit(fl)['f']
    rec = lk.Record(fl, astg.NULLS)
    law = L * rec.xlaw; an = astg.KAPPA_A * rec.xand
    rows = []
    for i, k in enumerate(rec.names):
        rows.append(dict(spacecraft=k, observed=rec.y[i], sigma=rec.s[i], law=law[i], anderson=an[i],
                         law0=lk.deviation(rec.y[i], rec.s[i], law[i], 0.0, u), law_f=lk.deviation(rec.y[i], rec.s[i], law[i], f, u),
                         and0=lk.deviation(rec.y[i], rec.s[i], an[i], 0.0), and_f=lk.deviation(rec.y[i], rec.s[i], an[i], f),
                         ratio=rec.s[i] / abs(law[i]), ratio_and=rec.s[i] / abs(an[i])))
    chi = {key: float(sum(r[key]**2 for r in rows)) for key in ('law0', 'law_f', 'and0', 'and_f')}
    return dict(rows=rows, chi2=chi, f=f, u=u, L=L,
                ceiling_law=1 / np.sqrt(f**2 + u**2), ceiling_and=1 / f, chi2_ceiling=len(rows) / (f**2 + u**2))


if __name__ == '__main__':
    fl = astg.load_flybys()
    t = table8(fl)
    print(f"Table 8 (L = {t['L']:.2f} m, u = {t['u']:.3f}, f = {t['f']:.4f}); velocities in mm/s")
    for r in t['rows']:
        print(f"  {r['spacecraft']:11s} {r['observed']:+.4f} +- {r['sigma']:.3f}  law {r['law']:+.3f}  Anderson {r['anderson']:+.3f}   "
              f"law {abs(r['law0']):.1f} / {abs(r['law_f']):.1f}   Anderson {abs(r['and0']):.1f} / {abs(r['and_f']):.1f}")
    c = t['chi2']
    print(f"  chi^2: law {c['law0']:.0f} / {c['law_f']:.1f} (p = {stats.chi2.sf(c['law_f'], 7):.3f}), "
          f"Anderson {c['and0']:.0f} / {c['and_f']:.1f} (p = {stats.chi2.sf(c['and_f'], 7):.3f})")
    print(f"  ceilings: law {t['ceiling_law']:.2f}, Anderson {t['ceiling_and']:.2f}; seven nulls cannot exceed chi^2 = {t['chi2_ceiling']:.1f} against the law")
    s = scatter_at_fit(fl)
    for f in (round(s['ci68'][0], 2), round(s['ci68'][1], 2)):      # the interval ends as quoted, 0.40 and 0.95
        c = table8(fl, f)['chi2']
        print(f"  at f = {f:.2f}: law {c['law_f']:.1f} (p = {stats.chi2.sf(c['law_f'], 7):.3f}), Anderson {c['and_f']:.1f}")
