"""Figures 1 and 2 of the paper, written to ../figures/fig1.png and ../figures/fig2_nulls.png.
Figure 1: diagnostics of the fit of the length L of the phenomenological law, Eq. (14), in metres (regression through
the origin in the variables of Eq. (13), predicted against observed, standardised residuals, leave-one-out refits).
Figure 2: (a) deviation of the seven null encounters from the law and the Anderson relation at the common intrinsic
scatter, against the ratio of the measurement error to the prediction; (b) membership probabilities under the selection
mixtures of Table 9.

Both figures are drawn at the width at which the manuscript prints them (Figure 1 at 0.8 of the 468 pt text width,
Figure 2 at the full width), so that the smallest text is 7 pt in print."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import astg
import likelihood as lk
from null_encounters import table8
from models import mixtures

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'figures')
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
                     'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'axes.titlelocation': 'left',
                     'axes.titleweight': 'normal', 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'xtick.direction': 'out',
                     'ytick.direction': 'out', 'legend.frameon': False, 'savefig.dpi': 400})
BLUE, RED = '#1f4e79', '#b22222'
LAB = {'Galileo I': 'Gal I', 'NEAR': 'NEAR', 'Cassini': 'Cas', 'Rosetta I': 'Ros I'}
BELOW_RIGHT, ABOVE_LEFT, RIGHT = ((5, -9), 'left', 'center'), ((-5, 5), 'right', 'bottom'), ((6, 0), 'left', 'center')
ABOVE_RIGHT = ((5, 5), 'left', 'bottom')
# Label placement in Figure 1, per panel, chosen so that no label lies on a line, a spine or another label.
FIG1_POS = {'a': {'Galileo I': ABOVE_LEFT, 'NEAR': ABOVE_LEFT, 'Cassini': RIGHT, 'Rosetta I': BELOW_RIGHT},
            'b': {'Galileo I': BELOW_RIGHT, 'NEAR': BELOW_RIGHT, 'Cassini': ABOVE_RIGHT, 'Rosetta I': ABOVE_LEFT},
            'c': {'Galileo I': BELOW_RIGHT, 'NEAR': ABOVE_LEFT, 'Cassini': BELOW_RIGHT, 'Rosetta I': BELOW_RIGHT}}


def _label(a, name, xy, pos):
    off, ha, va = pos
    a.annotate(LAB[name], xy, xytext=off, textcoords='offset points', fontsize=8, ha=ha, va=va)
TEXT_W = 468 / 72.27                       # manuscript text width, inches


def figure1(fl):
    """Diagnostics of Eq. (14) in metres; returns the figure."""
    an = astg.ANOMALOUS
    d = [astg.derived(fl[k]) for k in an]
    X = np.array([q['dcos'] / q['semilatus'] for q in d])          # Eq. (13), m^-1
    Vp = np.array([q['vp'] for q in d])
    Y = np.array([fl[k]['dVp_mm_s'] * 1e-3 for k in an]) / Vp
    fit = astg.fit_through_origin(X, Y); L, se, s2 = fit['lam'], fit['se'], fit['s2']
    h = fit['leverage']; sres = fit['res'] / np.sqrt(s2 * (1 - h))
    fig, ax = plt.subplots(2, 2, figsize=(0.8 * TEXT_W, 4.3))
    a = ax[0, 0]; a.axhline(0, color='0.8', lw=0.8); a.axvline(0, color='0.8', lw=0.8)
    xx = np.linspace(0, 3.5e-8, 50); a.plot(xx * 1e8, L * xx * 1e7, 'k-', lw=1.3, label=r'$\hat L = %.1f$ m' % L)
    a.scatter(X * 1e8, Y * 1e7, color=BLUE, s=22, zorder=3)
    for k, x, y in zip(an, X, Y):
        _label(a, k, (x * 1e8, y * 1e7), FIG1_POS['a'][k])
    a.set_xlabel(r'$X_i=\Delta\!\cos\delta_i/p_{s,i}$  ($10^{-8}$ m$^{-1}$)')
    a.set_ylabel(r'$Y_i=\Delta V_p/V_p$  ($10^{-7}$)'); a.set_title('(a) Slope set mainly by NEAR')
    a.legend(loc='lower right'); a.margins(0.06)
    a = ax[0, 1]; pr = L * X * Vp * 1e3; ob = Y * Vp * 1e3
    a.plot([-3, 9], [-3, 9], 'k--', lw=0.9, label='1:1'); a.scatter(ob, pr, color=BLUE, s=22, zorder=3)
    for k, x, y in zip(an, ob, pr):
        _label(a, k, (x, y), FIG1_POS['b'][k])
    a.set_xlim(-3, 9); a.set_ylim(-3, 9); a.set_xlabel(r'observed $\Delta V_p$ (mm$\,$s$^{-1}$)'); a.set_ylabel(r'predicted $\Delta V_p$ (mm$\,$s$^{-1}$)')
    a.set_title('(b) Only NEAR on the 1:1 line'); a.legend(loc='upper left')
    a = ax[1, 0]; fitted = L * X
    a.axhline(0, color='k', lw=0.9)
    for yv in (2, -2):
        a.axhline(yv, color='0.6', ls=':', lw=0.9)
    a.scatter(fitted * 1e7, sres, color=BLUE, s=22, zorder=3)
    for k, x, y in zip(an, fitted, sres):
        _label(a, k, (x * 1e7, y), FIG1_POS['c'][k])
    a.set_ylim(-2.6, 2.6); a.set_xlabel(r'fitted value ($10^{-7}$)'); a.set_ylabel('standardised residual')
    a.set_title(r'(c) All residuals within 2$\sigma$'); a.margins(x=0.08)
    a = ax[1, 1]
    loo = [X[np.arange(4) != i] @ Y[np.arange(4) != i] / (X[np.arange(4) != i] @ X[np.arange(4) != i]) for i in range(4)]
    a.axhspan(L - se, L + se, color=RED, alpha=0.12, lw=0); a.axhline(L, color=RED, lw=1.1, label=r'full sample $\hat L = %.1f$ m' % L)
    a.bar([LAB[k] for k in an], loo, color='0.7', edgecolor='0.3', width=0.6)
    a.set_ylabel(r'$\hat L^{(-i)}$ (m)'); a.set_ylim(0, 25); a.set_title(r'(d) Refits within 1.2$\times$ of $\hat L$'); a.legend(loc='upper left')
    fig.tight_layout()
    return fig


# Offsets (points) and alignment of the labels of the law's points in Figure 2a, chosen so that no label overlaps
# a marker, a curve or another label.
LABEL_POS = {'Juno': ((-5, -8), 'right', 'top', None), 'EPOXI III': ((0.30, 1.85), 'left', 'center', 'data'),
             'EPOXI II': ((5, 6), 'left', 'bottom', None), 'Rosetta III': ((0.03, 1.12), 'right', 'center', 'data'),
             'MESSENGER': ((-5, 0), 'right', 'center', None), 'Rosetta II': ((6, 0), 'left', 'center', None),
             'EPOXI I': ((6, 0), 'left', 'center', None)}


def figure2(fl):
    """(a) Deviation of the null encounters at the common scatter against sigma / prediction, with the curves for a
    null of any size and the ceiling of the law; (b) membership probabilities under the two selection mixtures.
    Returns the figure."""
    t = table8(fl); f, u = t['f'], t['u']
    mx = mixtures(lk.Record(fl))
    fig, ax = plt.subplots(1, 2, figsize=(TEXT_W - 0.18, 2.9))   # the saved tight box adds about 0.18 in
    a = ax[0]
    r = np.logspace(np.log10(6e-4), np.log10(15), 400)
    a.plot(r, 1 / np.sqrt(r**2 + f**2 + u**2), color=BLUE, lw=1.3)
    a.plot(r, 1 / np.sqrt(r**2 + f**2), color='0.4', ls='--', lw=1.1)
    a.axhline(1 / np.sqrt(f**2 + u**2), color=BLUE, ls=':', lw=0.8)
    for row in t['rows']:
        a.plot(row['ratio_and'], abs(row['and_f']), 'o', mfc='white', mec='0.3', ms=5, zorder=3)
        a.plot(row['ratio'], abs(row['law_f']), 'o', color=BLUE, ms=5, zorder=4)
        off, ha, va, coords = LABEL_POS[row['spacecraft']]
        kw = dict(textcoords='offset points') if coords is None else dict(
            textcoords='data', arrowprops=dict(arrowstyle='-', lw=0.5, color=BLUE, shrinkA=1, shrinkB=3))
        a.annotate(row['spacecraft'], (row['ratio'], abs(row['law_f'])), xytext=off, fontsize=7, color=BLUE,
                   ha=ha, va=va, **kw)
    a.set_xscale('log'); a.set_xlim(6e-4, 15); a.set_ylim(0, 2.0)
    a.set_xticks([1e-3, 1e-2, 1e-1, 1, 10]); a.set_xticklabels(['0.001', '0.01', '0.1', '1', '10'])
    a.set_xlabel('measurement error / prediction'); a.set_ylabel(f'|deviation| at f = {f:.2f} ($\\sigma$)')
    a.set_title('(a) No null can pass the ceiling')
    handles = [Line2D([], [], color=BLUE, lw=1.3, marker='o', ms=5, label='law'),
               Line2D([], [], color='0.4', ls='--', lw=1.1, marker='o', ms=5, mfc='white', mec='0.3', label='Anderson relation')]
    a.legend(handles=handles, loc='lower left')
    a = ax[1]
    names = lk.RECORD; y = np.arange(len(names))[::-1]
    a.barh(y + 0.17, [mx['law']['membership'][k] for k in names], height=0.34, color=BLUE, label='law')
    a.barh(y - 0.17, [mx['anderson']['membership'][k] for k in names], height=0.34, color='0.78', edgecolor='0.3', label='Anderson relation')
    a.axhline(y[len(astg.ANOMALOUS) - 1] - 0.5, color='0.6', ls=':', lw=0.8)
    a.set_yticks(y); a.set_yticklabels(names); a.tick_params(axis='y', length=0); a.set_xlim(0, 1)
    a.set_xlabel('probability that the encounter shows the relation'); a.set_title('(b) Anderson mixture separates the nulls')
    a.legend(loc='lower right')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fl = astg.load_flybys()
    for fig, name in ((figure1(fl), 'fig1.png'), (figure2(fl), 'fig2_nulls.png')):
        fig.savefig(os.path.join(OUT, name), dpi=400, bbox_inches='tight'); plt.close(fig)
    print('wrote', os.path.normpath(os.path.join(OUT, 'fig1.png')), 'and fig2_nulls.png')
