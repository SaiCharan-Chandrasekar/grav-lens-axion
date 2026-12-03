"""
microlensing.py
===============

First-principles budget for the C2 nuisance, differential microlensing of the
polarized source components, in the CLASS B1608+656 quad geometry.

Why this module exists
----------------------
The first version of the quad analysis set the C2 amplitude by pointing at the
measured extrinsic variability of radio quads, 0.5 to 0.9 per cent rms, and
rounding up to 2 per cent. That is the same error the doubly imaged analysis had
already found and corrected: it conflates two different physical terms.

  * Refractive interstellar scintillation in the Milky Way modulates the flux of
    compact components at the per-cent level. It is strongly frequency
    dependent, with the modulation index falling steeply above the transition
    frequency and decorrelating across a wide band, so it carries a chromatic
    signature and is absorbed by the per-image coefficients kappa_{i,1} and
    kappa_{i,2} of the joint model. It is not C2.

  * Microlensing by stars in the lens galaxy is achromatic and therefore
    genuinely dangerous, but its amplitude is set by the ratio of the stellar
    Einstein radius to the size of the emitting region. For a parsec-scale
    polarized radio component that ratio is small, and the induced magnification
    difference is orders of magnitude below the per-cent level.

Version 6 correction
--------------------
Versions 2 to 5 used delta_mu ~ 2 kappa_star (R_E / R_src)^2 as the amplitude of
the magnification fluctuation of a source of radius R_src. Direct ray-shooting
(validation stage of an earlier version; not shipped) shows that this is
wrong in scaling and normalisation: for R_src >~ 2 R_E the rms fluctuation agrees,
within the Monte Carlo error, with the first-order (weak-deflection) result

    delta_mu_rms = sqrt(kappa_star G) R_E / sigma_src,                     (1)

which falls as 1/R_src, scales as sqrt(kappa_star), and carries an exact macro
factor G (computed by FFT for each image; G = 1 with no macro lens). At
sigma_src = 4 R_E the old prescription was low by a factor of about 9, at 8 R_E by
16. For R_src <~ R_E the fluctuation saturates at 0.2 to 0.5.

The position-angle jitter is set not by the source size but by the scale of its
angle structure l_perp (microlens_rayshoot.py, Eq. 3):

    delta_Theta_rms = (1/2) sqrt(kappa_star G) R_E / l_perp,               (2)

with a ray-shooting calibration below 2 R_E. A source with a uniform angle has
no first-order jitter; a source whose net polarization is a small residual of
cancelling parts (a low net fractional polarization, as in B1608+656) has
l_perp ~ sqrt(2) sigma p_obs / p_local, much smaller than its size. The scenario
grid (caches/B1608+656/micro_scenarios.json, earlier version) tabulates the per-image static
offsets for four structure families; ``static_offsets`` below reads it.

The functions delta_mu and induced_pa_bias_deg and the class C2Budget are kept
only to reproduce earlier versions; they are not used by the forecast.

Legacy text of versions 2-5 follows.

Mapping delta_mu onto a position-angle bias
-------------------------------------------
Microlensing does not rotate the polarization directly. It rotates it by
reweighting source components that have different intrinsic position angles. For
two components with polarized fluxes P_core and P_knot at intrinsic angles
differing by d_chi, perturbing the knot weight by a fraction delta_mu rotates the
vector sum by

    d_chi_induced  =  (1/2) delta_mu * f_knot * sin(2 d_chi),               (2)

in radians, where f_knot = P_knot / (P_core + P_knot). Equation (2) is the
bridge between the magnification budget and the nuisance ladder, and it is the
quantity to compare against alpha_EM/2 = 0.2091 degrees.

Cosmology is flat LCDM with H0 = 70 km/s/Mpc and Omega_m = 0.3, implemented
directly so that the module has no dependency beyond numpy and scipy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# constants, SI unless stated
# ---------------------------------------------------------------------------

import _unified_path                                    # noqa: F401
import unified_constants as UC
from paths import CACHE_B1608
from unified_constants import (DEG, einstein_radius_source_plane_pc)
# Version 1.0: constants, cosmology (now Planck 2018: H0 = 67.4, Omega_m = 0.315;
# previously 70, 0.3), the Einstein radius and the brightness-temperature radius are defined
# once, in unified_constants.


def brightness_temperature_radius_pc(flux_mJy: float, nu_GHz: float, z_source: float,
                                     T_b_K: float = 1.0e12,
                                     magnification: float = 1.0) -> float:
    """Minimum source-plane radius of a region emitting the observed `flux_mJy` without
    exceeding T_b (unified_constants.brightness_temperature_radius_pc; a Doppler factor is
    passed by the callers as T_b_K = delta * T_b,intrinsic)."""
    return UC.brightness_temperature_radius_pc(flux_mJy, nu_GHz, z_source, T_b_K=T_b_K,
                                               magnification=magnification)


def delta_mu(kappa_star: float, R_E_pc: float, R_src_pc: float) -> float:
    """Fractional magnification difference, Equation (1), capped at unity."""
    return float(min(2.0 * kappa_star * (R_E_pc / R_src_pc) ** 2, 1.0))


def induced_pa_bias_deg(delta_mu_value: float, f_knot: float,
                        delta_chi_components_deg: float) -> float:
    """Position-angle bias from Equation (2), in degrees."""
    return float(0.5 * delta_mu_value * f_knot
                 * abs(np.sin(2.0 * delta_chi_components_deg / DEG)) * DEG)


# ---------------------------------------------------------------------------
# the B1608+656 budget
# ---------------------------------------------------------------------------


@dataclass
class C2Budget:
    """Everything needed to justify, or refuse, a C2 amplitude."""

    z_lens: float = 0.6304
    z_source: float = 1.394

    # total 8.46 GHz flux summed over the four images, and the total
    # magnification, so that the unlensed flux can be formed
    # sum of the season-3 mean fluxes of Fassnacht et al. 2002 Table 2
    # (22.8 + 11.6 + 11.6 + 3.7); the earlier 72.0 was an unsourced round number
    flux_total_mJy: float = 49.7
    nu_GHz: float = 8.46
    magnification_total: float = 20.0      # ASSUMED, not from a publication; it
                                           # only moves the dismissed T_b-floor corner

    # microlens mass function: mean and a pessimistic upper end
    mass_nominal_msun: float = 0.3
    mass_pessimistic_msun: float = 1.0

    # stellar convergence at the image radii. The B1608+656 deflector is a
    # merging pair of dust-rich spirals and the images lie at 0.7 to 2.1 arcsec,
    # where the stellar surface density is a modest fraction of the total.
    kappa_star_nominal: float = 0.10
    kappa_star_pessimistic: float = 0.60

    # polarized component radius. The operative scale is the VLBI-resolved
    # polarized jet structure, of order a parsec at this redshift, not the
    # brightness-temperature floor.
    # Spingola & Barnacka (2020, section 7.1): the lensed images are unresolved at
    # 1.7 GHz with a 5.3 x 4.8 mas VLBA beam, which with the lens model gives "an
    # upper limit on the size of the radio emission, which is <= 0.08 pc in CLASS
    # B1608+656". Read as a diameter, the radius is <= 0.04 pc. Earlier versions
    # used 1 pc, which this upper limit excludes.
    R_src_nominal_pc: float = 0.04
    R_src_pessimistic_pc: float = 0.04

    # source polarization geometry, matching the mock in quad_mock.MockConfig
    f_knot: float = 0.217
    delta_chi_components_deg: float = 21.0

    def summary(self) -> Dict[str, float]:
        R_E_nom = einstein_radius_source_plane_pc(
            self.mass_nominal_msun, self.z_lens, self.z_source)
        R_E_pes = einstein_radius_source_plane_pc(
            self.mass_pessimistic_msun, self.z_lens, self.z_source)
        R_tb = brightness_temperature_radius_pc(
            self.flux_total_mJy, self.nu_GHz, self.z_source,
            magnification=self.magnification_total)

        dmu_nom = delta_mu(self.kappa_star_nominal, R_E_nom, self.R_src_nominal_pc)
        dmu_pes = delta_mu(self.kappa_star_pessimistic, R_E_pes, self.R_src_pessimistic_pc)
        dmu_floor = delta_mu(self.kappa_star_pessimistic, R_E_pes, R_tb)

        return {
            "R_E_nominal_pc": R_E_nom,
            "R_E_pessimistic_pc": R_E_pes,
            "R_src_Tb_floor_pc": R_tb,
            "delta_mu_nominal": dmu_nom,
            "delta_mu_pessimistic": dmu_pes,
            "delta_mu_at_Tb_floor": dmu_floor,
            "bias_nominal_deg": induced_pa_bias_deg(
                dmu_nom, self.f_knot, self.delta_chi_components_deg),
            "bias_pessimistic_deg": induced_pa_bias_deg(
                dmu_pes, self.f_knot, self.delta_chi_components_deg),
            "bias_at_Tb_floor_deg": induced_pa_bias_deg(
                dmu_floor, self.f_knot, self.delta_chi_components_deg),
        }

    def adopted_delta_mu(self) -> float:
        """The nominal first-principles value at the Spingola & Barnacka size."""
        return float(self.summary()["delta_mu_nominal"])

    # Fassnacht et al. (2002, section 6.1): mu_AB and mu_DB fell by 2 per cent or
    # more between seasons. With a <= 0.04 pc source this is consistent with
    # microlensing; it is carried as the upper scenario.
    observed_delta_mu: float = 0.02

    def crossing_time_yr(self, v_perp_km_s: float = 600.0) -> float:
        """Time for the source to cross its own radius, in years: the timescale on
        which the microlensing magnification decorrelates. Much longer than any
        campaign, so C2 is a static per-image offset."""
        return float(self.R_src_nominal_pc * 3.0856775814913673e13 / v_perp_km_s
                     / 3.15576e7)


# The legacy assumption that this module replaces.
DELTA_MU_LEGACY = 2.0e-2


def scan_curves(budget: Optional[C2Budget] = None,
                kappa_values: Sequence[float] = (0.10, 0.30, 0.60),
                R_src_pc: Optional[np.ndarray] = None):
    """Curves for the C2 justification figure."""
    b = budget or C2Budget()
    if R_src_pc is None:
        R_src_pc = np.logspace(-2.6, 1.2, 240)
    R_E = einstein_radius_source_plane_pc(b.mass_nominal_msun, b.z_lens, b.z_source)
    curves = {k: np.minimum(2.0 * k * (R_E / R_src_pc) ** 2, 1.0) for k in kappa_values}
    return R_src_pc, curves, R_E


if __name__ == "__main__":
    b = C2Budget()
    s = b.summary()
    print("CLASS B1608+656, C2 microlensing budget")
    print(f"  Einstein radius, 0.3 Msun     : {s['R_E_nominal_pc']*1e3:8.3f} mpc")
    print(f"  Einstein radius, 1.0 Msun     : {s['R_E_pessimistic_pc']*1e3:8.3f} mpc")
    print(f"  T_b = 1e12 K size floor       : {s['R_src_Tb_floor_pc']:8.4f} pc")
    print(f"  delta_mu nominal              : {s['delta_mu_nominal']:.3e}"
          f"  -> bias {s['bias_nominal_deg']:.3e} deg")
    print(f"  delta_mu pessimistic          : {s['delta_mu_pessimistic']:.3e}"
          f"  -> bias {s['bias_pessimistic_deg']:.3e} deg")
    print(f"  delta_mu at the T_b floor     : {s['delta_mu_at_Tb_floor']:.3e}"
          f"  -> bias {s['bias_at_Tb_floor_deg']:.3e} deg")
    print(f"  adopted delta_mu              : {b.adopted_delta_mu():.3e}")
    print(f"  legacy assumption             : {DELTA_MU_LEGACY:.3e}"
          f"   overestimate x{DELTA_MU_LEGACY / s['delta_mu_nominal']:.0f} (nominal)")



# ----------------------------------------------------------------------------
# Version 6: validated scenario interface
# ----------------------------------------------------------------------------


def load_scenarios(cache: str = CACHE_B1608) -> Dict:
    import json, os
    return json.load(open(os.path.join(cache, "micro_scenarios.json")))


def static_offsets(family: str, sigma_pc: float, alpha: float = 0.2, mass: float = 0.3,
                   v_kms: float = 600.0, cache: str = CACHE_B1608, which: str = "static_deg",
                   table: Optional[Dict] = None) -> np.ndarray:
    """Per-image microlensing position-angle offset (degrees) for a polarized
    emitting region of rms radius sigma_pc with structure ``family``
    (ordered_two, ordered_gradient, tangled_thick, tangled_thin), stellar
    fraction alpha = kappa_star / kappa, mean microlens mass ``mass`` (Msun) and
    effective transverse velocity v_kms. which = "static_deg" gives the part that
    survives averaging over the campaign (the static floor), "inst_deg" the
    instantaneous rms. Log-interpolated in sigma on the cached grid."""
    t = table if table is not None else load_scenarios(cache)
    key = f"{family}|{alpha}|{mass}|{v_kms}"
    per = t["grid"][key]
    x = np.log(np.asarray(t["sigma_pc"], float))
    return np.array([np.exp(np.interp(np.log(sigma_pc), x, np.log(np.asarray(p[which], float))))
                     for p in per])
