"""
microlensing.py
===============

Einstein radius and brightness-temperature SIZE BOUNDS of the polarized region (revision 3).

STATUS (revision 3). The amplitude prescription below, delta_mu = 2 kappa_star (R_E/R)^2 with a
13-deg lever, is SUPERSEDED: it is the mean excess magnification near one point lens, not a
fluctuation amplitude. The microlensing nuisance is now computed by inverse ray shooting in
microlensing_rayshoot.py and reported as a RANGE (figure 8). This module remains the source of
R_E and of the four size bounds; regime_table() still lists the superseded delta_mu and bias
columns for the record only.

USAGE
    from microlensing import regime_table, fiducial, einstein_radius_pc, source_size_bound_pc
    python microlensing.py            prints the three regimes

REQUIREMENTS
    numpy, astropy (Planck18 cosmology)

OPTIONS
    All inputs live in b1152_data.MICROLENSING; every function accepts overrides.

THE ARGUMENT
------------
1. EINSTEIN RADIUS, SOURCE PLANE. Finite-source suppression compares the size of the source
   with the Einstein radius projected onto the SOURCE plane,

       R_E,src = D_S theta_E,   theta_E = sqrt( 4 G M / c^2 * D_LS / (D_L D_S) ).

   For M = 0.3 M_sun and B1152+199 this is 0.00827 pc (theta_E = 1.0 micro-arcsec).

2. SOURCE SIZE FROM THE BRIGHTNESS TEMPERATURE. For a uniform disc in the Rayleigh-Jeans
   regime, S = 2 k T_obs nu^2 Omega / c^2 with Omega = pi (R / D_A)^2. The rest-frame
   brightness temperature is T_rest = (1+z) T_obs / delta for Doppler factor delta, so a
   ceiling T_rest <= T_max gives a LOWER bound on the size,

       R_src >= sqrt( S c^2 D_A^2 (1+z) / (2 pi k nu^2 delta T_max) ).

   Inputs are MEASURED: the polarized flux of image A, 1.24 mJy at nu_eff = 4.11 GHz, from
   Deshmukh et al. (2026) Table 4, averaged over five epochs.

3. FINITE-SOURCE SUPPRESSION.  delta_mu ~ 2 kappa_star (R_E,src / R_src)^2, capped at
   2 kappa_star when the source is smaller than R_E,src.

4. ANGLE BIAS. Microlensing does not rotate polarization; it reweights unresolved
   substructure. With Stokes Q,U fitting per Faraday component, only PA structure INSIDE a
   fitted component matters: bias = delta_mu x L_int, L_int = 13 deg (ASSUMED). If a single
   net angle is fitted per image, the two Mao et al. components are the lever:
   L_net = 41.9 deg (image A) and 22.3 deg (image B) for equal amplitudes.

THE REGIMES (L_int = 13 deg); superseded by the four-row table in regime_table()
    equipartition   T_max = 5e10 K, delta = 1:   R >= 36.1 R_E   delta_mu 4.6e-4   0.006 deg
    IC limit        T_max = 1e12 K, delta = 1:   R >=  8.1 R_E   delta_mu 9.2e-3   0.119 deg
    boosted         T_max = 1e12 K, delta = 10:  R >=  2.6 R_E   delta_mu 9.2e-2   1.19  deg

Only the inverse-Compton (IC) limit is a BOUND; equipartition is a typical value for
unboosted sources, and the flat spectrum measured by Deshmukh et al. (alpha = +0.13) is
characteristic of compact, possibly boosted cores. The fiducial is the IC limit, unboosted:
0.119 deg = 0.57 quanta. That is NOT negligible.

ERROR AUDIT
-----------
Previous revision (claimed delta_mu = 1.3e-5, 0.0002 deg, "7732x overestimate"):
    (a) polarized flux entered as 12.6 mJy instead of ~1.26 mJy       delta_mu x 10 too small
    (b) (1+z)^(3/2) instead of (1+z)^(1/2) in the size bound         x 4.1 too small
    (c) lens-plane instead of source-plane Einstein radius           x 2.0 too small
    (d) assumed flux at 1.4 GHz instead of measured flux at 4.1 GHz  x 8.6 too small
All four pointed the same way; delta_mu was too small by ~700. The superseded module is not
shipped.

Earlier session (claimed 4.7e-4, 0.006 deg, "213x overestimate"): reproduced EXACTLY by the
equipartition regime. The argument it cited was the IC bound, which gives 20x more.
"""

from typing import Dict, List, Optional
import numpy as np

from b1152_data import GEOMETRY, CHI_QUANTUM_DEG, MICROLENSING

import _unified_path                                    # noqa: F401
import unified_constants as UC
from unified_constants import (PC_M as PC_IN_M)

# Macro magnification of the image whose polarized flux enters the size bound (image A, SIS:
# kappa = gamma = 0.337, mu = 1/(1 - 2 kappa) = 3.07). Version 1.0: the observed flux
# of an image is divided by |mu| before the brightness-temperature bound is applied in the
# SOURCE plane, as in the B1608+656 analysis (changed from an earlier version).
KAPPA_IMAGE_A = 0.337
MU_IMAGE_A = 1.0 / (1.0 - 2.0 * KAPPA_IMAGE_A)


def _distances_mpc():
    """Angular-diameter distances (Mpc) in the unified cosmology (unified_constants)."""
    d_l = UC.angular_diameter_distance_pc(GEOMETRY.z_gal) / 1.0e6
    d_s = UC.angular_diameter_distance_pc(GEOMETRY.z_qso) / 1.0e6
    d_ls = UC.angular_diameter_distance_between_pc(GEOMETRY.z_gal, GEOMETRY.z_qso) / 1.0e6
    return d_l, d_s, d_ls


def einstein_radius_pc(mass_msun: Optional[float] = None, plane: str = "source") -> float:
    """Einstein radius of a stellar deflector in pc, projected on the SOURCE plane by default."""
    m = MICROLENSING["m_star_msun"] if mass_msun is None else mass_msun
    f = (UC.einstein_radius_source_plane_pc if plane == "source"
         else UC.einstein_radius_lens_plane_pc)
    return f(m, GEOMETRY.z_gal, GEOMETRY.z_qso)


def source_size_bound_pc(t_max_k: float, doppler: float = 1.0,
                         s_mjy: Optional[float] = None, nu_ghz: Optional[float] = None,
                         magnification: Optional[float] = None) -> float:
    """Lower bound on the radius of the polarized region, source plane, pc.
    magnification: |mu| of the image whose flux is used (default image A, 3.07);
    magnification=1.0 reproduces the pre-unification (image-plane) value."""
    s = MICROLENSING["s_pol_mjy"] if s_mjy is None else s_mjy
    nu = MICROLENSING["nu_eff_ghz"] if nu_ghz is None else nu_ghz
    mu = MU_IMAGE_A if magnification is None else magnification
    return UC.brightness_temperature_radius_pc(s, nu, GEOMETRY.z_qso, T_b_K=t_max_k,
                                               doppler=doppler, magnification=mu)


def delta_mu_finite_source(r_src_pc: float, r_e_pc: float,
                           kappa_star: Optional[float] = None) -> float:
    k = MICROLENSING["kappa_star"] if kappa_star is None else kappa_star
    return float(min(2.0 * k, 2.0 * k * (r_e_pc / r_src_pc) ** 2))


def two_component_lever_deg(chi_1_deg: float, chi_2_deg: float) -> float:
    """Net-angle lever for two equal-amplitude components: dchi/ddelta = p / (2|P|) rad."""
    p = abs(np.exp(2j * np.radians(chi_1_deg)) + np.exp(2j * np.radians(chi_2_deg)))
    return float(np.degrees(0.5 / p))


def regime_table(lever_deg: Optional[float] = None) -> List[Dict]:
    """
    Four regimes, all from measured flux and frequency (final revision).

    The size bound depends on the INTRINSIC brightness temperature T_int and the Doppler
    factor delta through T_obs = delta T_int / (1+z). Two choices of T_int:
      MOJAVE  T_int = 4.1e10 K, the MEASURED median intrinsic core brightness temperature of
              AGN jets (MOJAVE XIX, Homan et al. 2021): a population value, not a bound.
      IC      T_int = 1e12 K, the inverse-Compton ceiling: a hard bound, rarely realised.
    Each with delta = 1 and delta = 10. The fiducial is MOJAVE with delta = 10: the measured
    intrinsic temperature, with a boost appropriate to a flat-spectrum core, since B1152+199's
    Doppler factor is unmeasured. B1152+199 is not in MOJAVE or the VLBA 2 cm survey
    (flux-limited near 1 Jy; its core is 34 mJy), and no VLBI core SIZE is published for it.
    """
    lev = MICROLENSING["pa_lever_internal_deg"] if lever_deg is None else lever_deg
    r_e = einstein_radius_pc()
    rows = []
    for name, t_max, dop in [("MOJAVE, delta=1", MICROLENSING["t_b_int_mojave_k"], 1.0),
                             ("MOJAVE, delta=10", MICROLENSING["t_b_int_mojave_k"],
                              MICROLENSING["doppler_boosted"]),
                             ("IC limit, delta=1", MICROLENSING["t_b_ic_limit_k"], 1.0),
                             ("IC limit, delta=10", MICROLENSING["t_b_ic_limit_k"],
                              MICROLENSING["doppler_boosted"])]:
        r = source_size_bound_pc(t_max, dop)
        d_mu = delta_mu_finite_source(r, r_e)
        rows.append({"regime": name, "t_max_k": t_max, "doppler": dop,
                     "r_src_min_pc": r, "r_over_r_e": r / r_e, "delta_mu": d_mu,
                     "bias_deg": d_mu * lev, "bias_quanta": d_mu * lev / CHI_QUANTUM_DEG,
                     "legacy_ratio": 0.10 / d_mu,
                     "variability_time_yr": r * PC_IN_M / (MICROLENSING["v_transverse_km_s"]
                                                           * 1e3) / 3.15576e7})
    return rows


def fiducial() -> Dict:
    return [r for r in regime_table() if r["regime"] == "MOJAVE, delta=10"][0]


def vlbi_beam_bounds() -> Dict:
    """Beam-limited bounds from Zhang+22 (core size not tabulated): T_b lower, size upper."""
    bmaj, bmin = MICROLENSING["vlbi_beam_mas"]
    t_b_min = 1.222e12 * MICROLENSING["vlbi_core_flux_mjy_8p4"] * 1e-3 * (1 + GEOMETRY.z_qso) \
        / (8.4 ** 2 * bmaj * bmin)
    return {"t_b_lower_k": t_b_min,
            "note": "unresolved-core bound: T_b >= 8e8 K and size <= beam; neither direction "
                    "caps microlensing, which needs a LOWER bound on size"}


def scan_source_size(kappa_grid=(0.10, 0.30, 0.60), r_grid=None) -> List[Dict]:
    r_e = einstein_radius_pc()
    if r_grid is None:
        r_grid = np.logspace(np.log10(r_e / 3.0), np.log10(3.0), 120)
    return [{"kappa_star": k, "r_src_pc": float(r), "r_over_r_e": float(r / r_e),
             "delta_mu": delta_mu_finite_source(float(r), r_e, k)}
            for k in kappa_grid for r in r_grid]


if __name__ == "__main__":
    print("MICROLENSING, FINAL REVISION (measured inputs)")
    print("=" * 96)
    print(f"   R_E source plane = {einstein_radius_pc():.5f} pc   "
          f"(lens plane {einstein_radius_pc(plane='lens'):.5f} pc)")
    print(f"   polarized flux of A = {MICROLENSING['s_pol_mjy']} mJy at "
          f"{MICROLENSING['nu_eff_ghz']} GHz (Deshmukh+26 Table 4)")
    for r in regime_table():
        print(f"   {r['regime']:14s} R_min {r['r_src_min_pc']:.4f} pc = {r['r_over_r_e']:6.2f} R_E  "
              f"delta_mu {r['delta_mu']:.3e}  bias {r['bias_deg']:.4f} deg = "
              f"{r['bias_quanta']:.3f} quanta   legacy/this = {r['legacy_ratio']:.1f}   "
              f"varies over {r['variability_time_yr']:.0f} yr")
    print(f"\n   net-angle levers: A {two_component_lever_deg(32, -38):.1f} deg, "
          f"B {two_component_lever_deg(30, -20):.1f} deg "
          f"(internal lever used: {MICROLENSING['pa_lever_internal_deg']} deg)")
