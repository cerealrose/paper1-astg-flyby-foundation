# Application of the ASTG-Model to Earth Flyby Encounters: Plausible Origins and Velocity Anomalies

P. A. Nesvinga<sup>1,2</sup>, B. C. Jones<sup>3</sup> and G. G. Nyambuya<sup>1,2</sup>

<sup>1</sup> Fundamental Theoretical Physics Group, National University of Science and Technology, Bulawayo, Zimbabwe<br>
<sup>2</sup> Department of Applied Physics, National University of Science and Technology, Bulawayo, Zimbabwe<br>
<sup>3</sup> Department of Applied Mathematics, National University of Science and Technology, Bulawayo, Zimbabwe

Data and code for the first paper of the series. Preprint: [doi:10.5281/zenodo.24694754](https://doi.org/10.5281/zenodo.24694754)
(Zenodo, 30 November 2026), to be submitted to *Advances in Space Research*.
Code archived with the release [`v2.0`](https://github.com/cerealrose/paper1-astg-flyby-foundation/releases/tag/v2.0) (commit `25d8019`):
[doi:10.5281/zenodo.24698495](https://doi.org/10.5281/zenodo.24698495) (Zenodo, 30 November 2026).

The paper shows that the leading static term of the Azimuthally Symmetric Theory of Gravitation (ASTG) is a
displacement of the centre of attraction, which VLBI nutation data limit to |λ<sub>1</sub>| ≲ 8 × 10<sup>−3</sup>, and
writes the energy exchanged with the Earth's rotation as ΔE = ω<sub>⊕</sub>ΔL<sub>z</sub>. It then fits the phenomenological
law

ΔV<sub>p</sub>/V<sub>p</sub> = (L/p<sub>s</sub>) Δcos δ, with p<sub>s</sub> = r<sub>p</sub>(1 + ε),

to the four anomalous Earth flybys, L = 17.3 ± 2.6 m with an intrinsic scatter of 58%, and compares it with the
Anderson relation on all eleven encounters, with the null encounters entering through selection mixtures and selection
rules, and with a power law in perigee distance.

## What the paper says is here

Appendix D of the paper reads:

> The flyby dataset of Tables 2 and 3, the derived quantities and fits of Tables 4–8, the exchange budget of Table 1, the scatter, selection-mixture and model-comparison analysis of Sections 5.3 and 6, the torque calculation of Appendix C and the code producing Figures 1 and 2 are available at https://github.com/cerealrose/paper1-astg-flyby-foundation.

| Item in the paper | Where it is |
|---|---|
| Flyby dataset, Tables 2 and 3 | `data/earth_flybys.csv` |
| Static terms of the ASTG, Section 2; nutation bound and the Earth–Moon force, Appendix C; drag bounds, Section 7.3 | `scripts/static_terms.py` |
| Exchange budget, Table 1 | `scripts/table1_exchange_budget.py` |
| Derived orbital quantities, Table 4 | `scripts/table4_derived_quantities.py` |
| Geometry of the six later encounters from JPL Horizons, Section 4.4 | `scripts/horizons_check.py` (needs network access) |
| Form of the law, Section 5.1; single-encounter lengths, Table 5; Eq. (15); predictions, Table 6; leave-one-out sensitivity, Table 7; control fit, Eq. (16) | `scripts/fit_length.py` |
| Intrinsic scatter and the Anderson relation, Section 5.3 | `scripts/scatter.py` |
| Null encounters, Table 8 and Section 6.1 | `scripts/null_encounters.py` |
| Selection mixtures and model comparison, Table 9 and Section 6.1 | `scripts/models.py`, with the likelihood models in `scripts/likelihood.py` |
| Radial dependence, Eq. (17), Section 6.2 and Table 10, with the parametric bootstrap | `scripts/power_law.py` |
| Figures 1 and 2 | `scripts/figures.py`, written to `figures/` |
| Every number against the printed value | `scripts/check_against_paper.py` |

## Running it

Python 3.9 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
cd scripts
python check_against_paper.py              # about a minute
python check_against_paper.py --bootstrap  # adds the parametric bootstrap of Section 6.2, about ten minutes
```

`check_against_paper.py` recomputes the numbers of Sections 2 to 7, Tables 1 and 4 to 10, Eqs. (15) and (16) and
Appendix C, compares each with the value printed in the paper at the printed precision and prints one PASS or FAIL line
per number (371 in all). Four NOTE lines concern the 68% profile intervals of the power law in Section 6.2: the paper
quotes the outermost points of a 0.1 grid inside each interval (α 3.9 to 12.1, β 0.0 to 1.6), while the converged
profile gives 3.85 to 12.21 and −0.08 to 1.69; at α = 12.2 the profile sits 0.003 below the threshold. The bootstrap is
seeded (2026) and reproduces the statements of the paper: none of 400 data sets simulated at α = 0 reaches the observed
change of 2 ln L (p < 0.003), and at α = 2 the fraction is 0.11 ± 0.02 against the 0.13 printed, which is within the
Monte Carlo error of 400 sets.

Each of the other scripts prints its own section; `python figures.py` redraws both figures. Everything runs offline
except `horizons_check.py`, which queries the JPL Horizons API and also runs in Google Colab.

The likelihood models follow Appendix B of the second paper: the intrinsic scatter adds (f P<sub>i</sub>)<sup>2</sup> to the
variance of encounter i, with P<sub>i</sub> the prediction, and the likelihood is Gaussian with that variance. In a
mixture an encounter shows the relation with probability w or shows no anomaly with its measurement error alone; a rule
multiplies the prediction by one inside its class and by zero outside, and counts as one parameter in
AICc = 2k − 2 ln 𝓛 + 2k(k + 1)/(n − k − 1).

## Data

`data/earth_flybys.csv` has one row per documented Earth flyby, twelve in all.

| Column | Meaning |
|---|---|
| `spacecraft`, `date` | Encounter and date of closest approach |
| `class` | `anomalous` (the four encounters that fix the coupling), `null`, or `control` (Galileo II) |
| `dVp_mm_s`, `sigma_dVp_mm_s` | Perigee velocity anomaly and its uncertainty, mm/s (Table 2) |
| `anomaly_source` | Source of the anomaly: Jouannic et al. (2015), or Anderson et al. (2008) scaled to perigee by V<sub>∞</sub>/V<sub>p</sub> |
| `dVinf_mm_s`, `sigma_dVinf_mm_s` | Change of hyperbolic excess speed of Anderson et al. (2008), used for Table 1 |
| `hp_km` | Perigee altitude above the 6371 km mean radius (Table 3) |
| `Vinf_km_s` | Hyperbolic excess speed (Table 3) |
| `delta_in_deg`, `delta_out_deg` | Declinations of the incoming and outgoing asymptotic velocity vectors (Table 3) |
| `geometry_source` | Anderson et al. (2008), or the JPL Horizons osculating state at perigee |

Constants (in `scripts/astg.py`): GM<sub>⊕</sub> = 3.986004418 × 10<sup>14</sup> m<sup>3</sup> s<sup>−2</sup> (IERS Conventions 2010), R<sub>⊕</sub> = 6371 km,
ω<sub>⊕</sub> = 7.292115 × 10<sup>−5</sup> rad s<sup>−1</sup>, c<sub>0</sub> = 299 792 458 m s<sup>−1</sup>, so that R<sub>g</sub> = 8.870 × 10<sup>−3</sup> m and the Anderson
constant κ<sub>A</sub> = 2ω<sub>⊕</sub>R<sub>⊕</sub>/c<sub>0</sub> = 3.099 × 10<sup>−6</sup>.

## Companion papers

| Paper | Preprint | Code | Repository |
|---|---|---|---|
| A Drag Model for the Low-Perigee Galileo II Encounter and the Manoeuvre-Affected and Null Earth Gravity Assists | [10.5281/zenodo.24695225](https://doi.org/10.5281/zenodo.24695225) | [10.5281/zenodo.24698542](https://doi.org/10.5281/zenodo.24698542) | [paper2-astg-flyby-anomalies](https://github.com/cerealrose/paper2-astg-flyby-anomalies) |
| Application of the ASTG-Model to Earth Flyby Encounters: On a Pre-Flyby Predictive Test of the ASTG | [10.5281/zenodo.24695460](https://doi.org/10.5281/zenodo.24695460) | [10.5281/zenodo.24698003](https://doi.org/10.5281/zenodo.24698003) | [paper3-astg-flyby-prediction](https://github.com/cerealrose/paper3-astg-flyby-prediction) |

The three repositories share `data/earth_flybys.csv`, `scripts/astg.py` and `scripts/likelihood.py`.

## Earlier versions

The code of the October 2026 draft, which fitted the ASTG coupling λ<sub>1</sub> without the intrinsic scatter, is at
commit [`cb53b2c`](https://github.com/cerealrose/paper1-astg-flyby-foundation/tree/cb53b2c); the derivation checks
that accompanied an earlier version of the manuscript are at commit
[`1d174c5`](https://github.com/cerealrose/paper1-astg-flyby-foundation/tree/1d174c5).

## Licence and citation

Code is under the MIT licence and the dataset and figures under CC BY 4.0; see `LICENSE`. Citation details are in `CITATION.cff`.

Contact: P. A. Nesvinga, praise.nesvinga@nust.ac.zw
