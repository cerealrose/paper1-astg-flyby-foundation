"""The static terms of the ASTG (Section 2, Appendices A and C) and the drag bounds of Section 7.3.

  Eq. (3)   Schwarzschild radius Rg = 2 GM / c0^2
  Eq. (5)   the l = 1 term is a displacement d = lambda1 GM / c0^2 of the centre of attraction (4.435 mm per unit)
  Sec. 2.1  the l = 2 term is smaller by GM / (c0^2 r) at flyby altitudes
  App. C    torque of the Sun on a displaced centre of attraction: annual motion of the spin axis of angular
            semi-axes d F / (H n) x (1, cos obliquity), checked by integrating d z/dt = N / H over a year with
            circular orbits; the VLBI bound on d and lambda1 from 200 micro-arcsec rms (Lambert 2014); the same for
            d = 17.3 m, with the monthly term of the Moon
  Sec. 2.3  the ASTG's own scaling lambda_11 = S / (G_11 M R)^(1/2), G_11 = 678 G (Nyambuya 2015), with the Earth's
            specific spin 0.3307 R^2 omega
  App. C    if action and reaction fail: the net Earth-Moon force for d = 17.3 m averaged over the lunar orbit,
            its part in the ecliptic as the lunar node circulates, the rate of change of the eccentricity of the
            Earth's orbit and the advance of the perihelion
  Sec. 7.3  drag accelerations of the navigation models (Antreasian and Guinn 1998) over a 1000 s perigee passage"""
import numpy as np
from scipy.integrate import solve_ivp
import astg

ARCSEC = np.pi / 180 / 3600
YEAR = 365.25 * 86400
G = 6.6743e-11
GM_SUN = 1.32712440018e20          # m^3 s^-2
AU = 1.495978707e11                # m
GM_MOON = 4.9028e12                # m^3 s^-2
A_MOON = 3.844e8                   # m, mean Earth-Moon distance
SIDEREAL_YEAR = 365.25636 * 86400
SIDEREAL_MONTH = 27.321661 * 86400
OBLIQUITY = np.radians(23.44)
I_MOON = np.radians(5.145)         # inclination of the lunar orbit to the ecliptic
E_EARTH = 0.0167                   # eccentricity of the Earth's orbit
PERIHELION_LONGITUDE = np.radians(102.94)   # longitude of the Earth's perihelion
MOI = 0.3307                       # C / (M R^2)
VLBI_RMS = 200e-6 * ARCSEC         # rad, celestial-pole offsets against IAU 2000A (Lambert 2014)
G11_OVER_G = 678.0                 # Nyambuya (2015)
L_FIT = 17.3                       # m, Eq. (15)
DRAG_ACC = {'Galileo I': 3.9e-8, 'NEAR': 2.5e-7}   # m/s^2, maximum drag in the navigation models
PASSAGE = 1.0e3                    # s


def earth():
    M = astg.GM / G
    C = MOI * M * astg.R_EARTH**2
    return dict(M=M, C=C, H=C * astg.OMEGA, spin=MOI * astg.R_EARTH**2 * astg.OMEGA)


def nutation():
    """Annual motion of the spin axis per metre of displacement, analytic and integrated."""
    e = earth()
    F = GM_SUN * e['M'] / AU**2
    n = 2 * np.pi / SIDEREAL_YEAR
    amp = F / (e['H'] * n)                                   # rad per metre of d
    semi = np.array([amp, amp * np.cos(OBLIQUITY)]) / ARCSEC  # arcsec per metre
    # numerical check: d z/dt = (d F / H) z x s(t), Sun on a circular orbit in the ecliptic, d = 1 m
    z0 = np.array([0.0, -np.sin(OBLIQUITY), np.cos(OBLIQUITY)])
    k = F / e['H']
    sol = solve_ivp(lambda t, z: k * np.cross(z, [np.cos(n * t), np.sin(n * t), 0.0]), (0, SIDEREAL_YEAR), z0,
                    rtol=1e-12, atol=1e-16, dense_output=True)
    t = np.linspace(0, SIDEREAL_YEAR, 4001); z = sol.sol(t).T
    dz = z - z.mean(axis=0)
    u1 = np.cross(z0, [0, 0, 1.0]); u1 /= np.linalg.norm(u1); u2 = np.cross(z0, u1)
    num = np.array([np.ptp(dz @ u1), np.ptp(dz @ u2)]) / 2 / ARCSEC
    num = np.sort(num)[::-1]
    bound = VLBI_RMS / (semi * ARCSEC)                       # m, from the major and the minor axis
    lam_bound = bound.max() / astg.GM_C2
    moon_F = GM_MOON * e['M'] / A_MOON**2
    moon = L_FIT * moon_F / (e['H'] * 2 * np.pi / SIDEREAL_MONTH) / ARCSEC * 1e3   # mas
    return dict(F_sun=F, H=e['H'], semi=semi, numerical=num, bound_m=bound, lam_bound=lam_bound,
                at_fit=semi[0] * L_FIT, moon_mas=moon)


def astg_scaling():
    e = earth()
    lam11 = e['spin'] / np.sqrt(G11_OVER_G * astg.GM * astg.R_EARTH)
    return dict(spin=e['spin'], lam11=lam11, d_m=lam11 * astg.GM_C2, lam_fit=L_FIT / astg.GM_C2,
                ratio=(L_FIT / astg.GM_C2) / lam11)


def earth_moon_force(n_node=3601):
    """Net force on the Earth-Moon system if the Earth's own field is centred at d z while it feels external fields
    at its centre of mass, averaged over the lunar orbit, for d = 17.3 m, as the lunar node circulates."""
    e = earth()
    M_moon = GM_MOON / G
    scale = G * e['M'] * M_moon * L_FIT / A_MOON**3 / (e['M'] + M_moon)      # m/s^2
    z = np.array([0.0, -np.sin(OBLIQUITY), np.cos(OBLIQUITY)])                # spin axis, ecliptic frame
    node = np.linspace(0, 2 * np.pi, n_node)
    nrm = np.column_stack([np.sin(I_MOON) * np.sin(node), -np.sin(I_MOON) * np.cos(node), np.full_like(node, np.cos(I_MOON))])
    vec = -0.5 * z + 1.5 * (nrm @ z)[:, None] * nrm
    acc = scale * np.linalg.norm(vec, axis=1)
    ecl = scale * np.hypot(vec[:, 0], vec[:, 1])
    along = scale * np.abs(vec @ z)
    n = 2 * np.pi / SIDEREAL_YEAR
    edot = 1.5 * ecl / (n * AU) * YEAR                       # per year, circular-orbit average of Gauss's equations
    peri = edot / E_EARTH / ARCSEC * 100                     # arcsec per century, force normal to the perihelion
    # The node circulates in 18.6 years, so over a century the part in the ecliptic acts at its node average.  With
    # Gauss's equations averaged over a near-circular orbit, de/dt = (3 / 2na) z_ecl x F, so the perihelion advances at
    # (3 / 2nae) F . e_hat, with e_hat towards the Earth's perihelion.
    mean_ecl = scale * vec[:, :2].mean(axis=0)
    e_hat = np.array([np.cos(PERIHELION_LONGITUDE), np.sin(PERIHELION_LONGITUDE)])
    peri_secular = abs(1.5 * (mean_ecl @ e_hat) / (n * AU) / E_EARTH) * YEAR * 100 / ARCSEC
    return dict(acc=(acc.min(), acc.max()), ecliptic=(ecl.min(), ecl.max()), along_fraction=(along / acc).min(),
                edot_max=edot.max(), perihelion=(peri.min(), peri.max()),
                ecliptic_mean=float(np.hypot(*mean_ecl)), perihelion_secular=float(peri_secular))


def drag_bounds():
    return {k: a * PASSAGE * 1e3 for k, a in DRAG_ACC.items()}   # mm/s


def summary():
    rp_typ = 7.0e6
    return dict(Rg=astg.RG, per_lambda_mm=astg.GM_C2 * 1e3, l2_suppression=astg.GM_C2 / rp_typ,
                nutation=nutation(), scaling=astg_scaling(), moon=earth_moon_force(), drag=drag_bounds())


if __name__ == '__main__':
    s = summary(); nu = s['nutation']; sc = s['scaling']; mo = s['moon']
    print(f"Eq. (3): Rg = {s['Rg']:.4e} m;  Eq. (5): GM/c0^2 = {s['per_lambda_mm']:.3f} mm per unit lambda1;  "
          f"l = 2 suppression GM/(c0^2 rp) = {s['l2_suppression']:.1e} at rp = 7000 km")
    print(f"\nAppendix C: F_sun = {nu['F_sun']:.3e} N, H = {nu['H']:.3e} kg m^2/s")
    print(f"  semi-axes {nu['semi'][0]:.2f} and {nu['semi'][1]:.2f} arcsec per metre of d (integration: "
          f"{nu['numerical'][0]:.2f} and {nu['numerical'][1]:.2f})")
    print(f"  VLBI 200 micro-arcsec: d < {nu['bound_m'][0] * 1e6:.1f} um (major axis), {nu['bound_m'][1] * 1e6:.1f} um (minor); "
          f"|lambda1| < {nu['lam_bound']:.2e}")
    print(f"  d = {L_FIT} m: {nu['at_fit']:.0f} arcsec; monthly term of the Moon {nu['moon_mas']:.0f} mas")
    print(f"\nSection 2.3: Earth's specific spin {sc['spin']:.3e} m^2/s, lambda_11 = {sc['lam11']:.2e}, d = {sc['d_m'] * 1e6:.1f} um; "
          f"the fitted length corresponds to lambda1 = {sc['lam_fit']:.0f}, {sc['ratio']:.1e} times lambda_11")
    print(f"\nAction and reaction failing, d = {L_FIT} m: acceleration of the Earth-Moon system {mo['acc'][0]:.3e} to {mo['acc'][1]:.3e} m/s^2"
          f" (at least {mo['along_fraction'] * 100:.0f}% along the spin axis); in the ecliptic {mo['ecliptic'][0]:.2e} to {mo['ecliptic'][1]:.2e}")
    print(f"  de/dt up to {mo['edot_max']:.1e} per year; perihelion advance up to {mo['perihelion'][0]:.1f} to {mo['perihelion'][1]:.1f} arcsec per century")
    print('\nSection 7.3: drag over 1000 s: ' + ', '.join(f"{k} {v:.2f} mm/s" for k, v in s['drag'].items()))
