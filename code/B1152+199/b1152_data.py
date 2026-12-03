"""
b1152_data.py
=============

Every published input used anywhere in this pipeline, in one place, each tagged

    MEASURED  a number that appears in a refereed paper as a measurement
    MODEL     a number derived from a model or a cosmology
    ASSUMED   a number this pipeline chose, with the choice justified in the docstring

Nothing in this module computes physics. It exists so that a reader can audit provenance
without reading the fitting code. Two entries are LOOKUPS, not constants (unified budget, Dec 2026):
the C2 range is read from the Stokes-map table (C2_RANGE), and the N4 amplitude is taken from the
adopted Faraday fit by nuisances_anc.n4_adopted_deg (its entry here is None).

USAGE      import b1152_data;  python b1152_data.py  prints the provenance table
REQUIREMENTS numpy; reads caches/B1152+199/stokes_table_double.json and caches/common/size_bounds.json at import
RUNTIME    < 0.1 s on one core of a laptop; memory negligible

SYSTEM: CLASS B1152+199, a doubly imaged radio-loud quasar.

SOURCES
    Mao, Carilli, Gaensler et al. (2017), Nature Astronomy 1, 621 -- per-image RM and angles
    Rusin et al. (2002), MNRAS 330, 205           -- radio spectral index, image positions
    Basu, Goswami, Schwarz & Urakawa (2021), PRL 126, 191102, and its
        Erratum PRL 136, 119901 (2026)            -- the birefringence analysis reproduced here
    Deshmukh, Basu, Schwarz, Urakawa & Mao (2026), arXiv:2602.12863v1 -- see deshmukh_data.py

NOTATION CONVENTION USED THROUGHOUT THE CODEBASE
    RM       uppercase, it is a physics acronym (rotation measure, rad m^-2)
    chi      polarization position angle, radians internally, degrees at interfaces
    lambda_sq   wavelength squared, m^2
    all Python identifiers are snake_case; the single exception is the RM_* family, where
    the acronym is kept uppercase for readability, e.g. RM_a, RM_b.
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

# ---------------------------------------------------------------------------------------
# Fundamental constants
# ---------------------------------------------------------------------------------------
import _unified_path                                    # noqa: F401
from unified_constants import (ALPHA_EM, C_M_S as C_LIGHT, CHI_QUANTUM_DEG,
                               LITTLE_H)

# The topological quantum. Delta_chi_topo = n (alpha_EM/2) (E/N), so the natural unit in
# which any achromatic residual should be quoted is alpha_EM/2 itself.
# CHI_QUANTUM_RAD, CHI_QUANTUM_DEG = alpha_EM/2 = 0.2090538 deg: imported from unified_constants.


# ---------------------------------------------------------------------------------------
# Geometry and cosmology
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    name: str = "CLASS B1152+199"
    z_qso: float = 1.019                 # [MEASURED] Rusin+02
    z_gal: float = 0.439                 # [MEASURED] Rusin+02
    separation_arcsec: float = 1.56      # [MEASURED] A-B image separation, Rusin+02
    flux_ratio: float = 2.88             # [MEASURED] A/B magnification ratio, Deshmukh+26
                                         #   Table 3, 2-8 GHz, <mu> = 2.88 +/- 0.03
                                         #   (replaces an unverified 3.15 from an earlier revision)
    spectral_index: float = 0.13         # [MEASURED] S ~ nu^alpha, Deshmukh+26 Table 3,
                                         #   <alpha> = 0.13 +/- 0.03 (flat: a compact core)
                                         #   (replaces an unverified -0.07)
    # TIME DELAY (resolved in this revision). Primary source: Rusin et al. (2002), MNRAS 330,
    # 205: isothermal-ellipsoid model, Dt = 35.9 +/- 2.0 h^-1 days in a flat Lambda = 0.7
    # cosmology; a second deflector (galaxy X) shortens it by 15-25%. With h = 0.674:
    #     observed  53.3 +/- 3.0 d,     emission (source) frame 53.3/(1+z_qso) = 26.4 +/- 1.5 d.
    # Basu+21 quote 27.8 d observed / 13.3 d emission, from "39.7 d at H0 = 100" rescaled by
    # multiplying by h; a delay scales as 1/H0, so that rescaling is inverted, and 39.7 d does
    # not appear in Rusin's abstract (35.9 h^-1 d does). Rumbaugh+15 make the same inversion
    # (25.1 d "for H0 = 70" = 35.9 x 0.70). The pipeline now uses the Rusin value.
    rusin_delay_h_inv_days: float = 35.9 # [MODEL]    Rusin+02, isothermal
    rusin_delay_err_h_inv_days: float = 2.0
    h_planck: float = LITTLE_H              # [MEASURED] Planck 2018
    delay_obs_days: float = 35.9 / LITTLE_H             # [MODEL] 53.3 d
    delay_emit_days: float = 35.9 / LITTLE_H / 2.019    # [MODEL] 26.4 d, source frame
    delay_emit_err_days: float = 0.20 * 35.9 / LITTLE_H / 2.019   # [ASSUMED] 20%: stat 5.6% +
                                                     #   second-deflector systematic 15-25%
    basu_delay_obs_days: float = 27.8    # [MEASURED-QUOTE] Basu+21, kept for reference only
    basu_delay_emit_days: float = 13.3   # [MEASURED-QUOTE] Basu+21, kept for reference only

    @property
    def delay_h0_rescaling(self) -> Dict[str, float]:
        """
        FLAG (final revision). Basu+21 footnote 29: Rusin+02 computed 39.7 d for H0 = 100 and
        Basu+21 "corrected" it to 27.8 d for H0 = 67.4. A lens time delay scales as 1/H0, so
        the corrected value should be 39.7 x 100/67.4 = 58.9 d observed, 29.2 d emission
        frame. The published 27.8 d is 0.70 x 39.7, i.e. the rescaling appears inverted. The
        pipeline keeps the published 13.3 d as fiducial, since both published analyses use
        it, and carries 29.2 d as a sensitivity case.
        """
        return {"rusin_h_inv": self.rusin_delay_h_inv_days,
                "rescaled_obs": self.delay_obs_days, "rescaled_emit": self.delay_emit_days,
                "basu_footnote_emit": 39.7 / 0.674 / (1.0 + self.z_qso),
                "published_obs": self.basu_delay_obs_days,
                "published_emit": self.basu_delay_emit_days}

    @property
    def delay_emit_consistency(self) -> Dict[str, float]:
        """
        FLAG. The published pair is internally inconsistent at the 3.5% level:
        27.8 / (1 + z_gal) = 19.32 d if the delay is redshifted by the LENS, and
        27.8 / (1 + z_qso) = 13.77 d if by the SOURCE, neither of which is 13.3 d.
        The source-frame reading is evidently intended; the residual 3.5% is unexplained.
        It is immaterial for the achromatic residual but is recorded here because it
        propagates into any source-variability nuisance evaluated at the intrinsic epoch.
        """
        return {
            "basu_obs_over_1pz_qso": self.basu_delay_obs_days / (1.0 + self.z_qso),
            "basu_published_emit": self.basu_delay_emit_days,
        }


GEOMETRY = Geometry()


# ---------------------------------------------------------------------------------------
# Faraday and polarization measurements, Mao et al. (2017) Table 1
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FaradayData:
    RM_a: float = 9.7                    # [MEASURED] rad m^-2
    RM_a_err: float = 0.5
    RM_b: float = 517.0                  # [MEASURED] rad m^-2
    RM_b_err: float = 3.0

    # Faraday-corrected intrinsic angles, two spectral components per image, degrees.
    chi_a1_deg: float = 32.0             # [MEASURED]
    chi_a1_err: float = 1.0
    chi_a2_deg: float = -38.0            # [MEASURED]
    chi_a2_err: float = 4.0
    chi_b1_deg: float = 30.0             # [MEASURED]
    chi_b1_err: float = 10.0
    chi_b2_deg: float = -20.0            # [MEASURED]
    chi_b2_err: float = 20.0

    # Fractional polarization at ~4.1 GHz, from Deshmukh+26 Tables 3 and 4 (five-epoch mean).
    # [MEASURED] Used only to set realistic Q,U noise in the closure test.
    # (Replaces unverified 0.021 / 0.035 from an earlier revision.)
    p_frac_a: float = 0.0285
    p_frac_b: float = 0.0137

    def angle_pairs(self) -> List[Dict]:
        """The four published angles, in the order Basu et al. use them."""
        return [
            {"label": "A1", "image": "A", "component": 1,
             "chi_deg": self.chi_a1_deg, "sigma_deg": self.chi_a1_err},
            {"label": "A2", "image": "A", "component": 2,
             "chi_deg": self.chi_a2_deg, "sigma_deg": self.chi_a2_err},
            {"label": "B1", "image": "B", "component": 1,
             "chi_deg": self.chi_b1_deg, "sigma_deg": self.chi_b1_err},
            {"label": "B2", "image": "B", "component": 2,
             "chi_deg": self.chi_b2_deg, "sigma_deg": self.chi_b2_err},
        ]


FARADAY = FaradayData()


# ---------------------------------------------------------------------------------------
# Observing band, used for the forward-modelled Q,U closure test
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Band:
    """
    VLA L+S coverage of the Mao+17 observation. [MEASURED span, ASSUMED channelization]

    The channel count is a pipeline choice: the published data are not public at channel
    level, so figures 1, 2 and 5 are a CLOSURE TEST of the fitters against a forward model built
    from the published parameters, not a re-reduction. That is stated on the figures.
    """
    nu_min_ghz: float = 1.0
    nu_max_ghz: float = 2.0
    n_chan: int = 128

    def nu_ghz(self) -> np.ndarray:
        return np.linspace(self.nu_min_ghz, self.nu_max_ghz, self.n_chan)

    def lambda_sq(self) -> np.ndarray:
        lam = C_LIGHT / (self.nu_ghz() * 1e9)
        return lam ** 2


BAND = Band()


# ---------------------------------------------------------------------------------------
# The Basu et al. (2021) published result
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Basu21:
    """
    Published differential birefringence angle for B1152+199, degrees.

    FINDING 1 (error characterization). The 68% and 95% intervals are strongly asymmetric,
    +3.90/-1.80 and +7.67/-5.59, although the text describes a normal distribution. A
    modified von Mises combination is symmetric by construction, so the published
    asymmetry cannot come from the stated method. Reproduced faithfully here, and flagged.

    FINDING 2 (upper limits). Their quoted "upper limits" 4.94 and 8.71 are the UPPER EDGES
    of the intervals, 1.04 + 3.90 and 1.04 + 7.67, i.e. the 84th and 97.5th percentiles of
    the signed distribution -- NOT percentiles of |Delta_theta|. The published PRL states
    |Delta_theta| <= 8.71 explicitly, confirming this reading.

    NOTE ON THE 2026 ERRATUM. The erratum corrects the conversion to g_a_gamma. It does not
    touch the angle result, which is what this pipeline uses.
    """
    median: float = 1.04
    hi_68: float = 3.90
    lo_68: float = 1.80
    hi_95: float = 7.67
    lo_95: float = 5.59
    upper_limit_68: float = 4.94
    upper_limit_95: float = 8.71
    n_mc: int = 50000                    # [MODEL] their stated Monte-Carlo size


BASU21 = Basu21()


# ---------------------------------------------------------------------------------------
# Microlensing inputs (final revision). See microlensing.py for the derivation.
# ---------------------------------------------------------------------------------------
MICROLENSING: Dict[str, float] = {
    "s_pol_mjy": 1.241,             # [MEASURED] polarized flux of image A, D+26 T4 mean
    "nu_eff_ghz": 4.107,            # [MEASURED] mean nu_eff of those measurements, D+26 T4
    "m_star_msun": 0.3,             # [ASSUMED]  typical stellar deflector mass
    "kappa_star": 0.30,             # [ASSUMED]  stellar convergence at the images
    "t_b_ic_limit_k": 1.0e12,       # [MODEL]    inverse-Compton ceiling (a bound)
    "t_b_equipartition_k": 5.0e10,  # [MODEL]    equipartition value (typical, not a bound)
    "doppler_boosted": 10.0,        # [ASSUMED]  Doppler factor for a boosted flat-spectrum core
    "t_b_int_mojave_k": 4.1e10,     # [MEASURED] median INTRINSIC core T_b of AGN jets, MOJAVE XIX
                                    #   (Homan et al. 2021, ApJ 923, 67): 10^(10.609 +/- 0.067) K
    "vlbi_core_flux_mjy_8p4": 33.95, # [MEASURED] image A core, 8.4 GHz, Zhang+22 Table 3
    "vlbi_beam_mas": (2.1, 0.7),    # [MEASURED] restoring beam, Zhang+22; no core size tabulated
    "pa_lever_internal_deg": 13.0,  # [ASSUMED]  PA spread inside one fitted Faraday component
    "v_transverse_km_s": 600.0,     # [ASSUMED]  effective transverse velocity
}

# Ornstein-Uhlenbeck model of intrinsic source position-angle variability (A1, A2).
# Final revision: sigma_inf is FIXED so that the OU model reproduces the A1 budget entry at the
# published delay, 0.50 deg at 13.3 d. An earlier revision used sigma_inf = 3 deg in the
# delay-regime panel (A1 = 1.37 deg) while the budget carried 0.50 deg: internally
# inconsistent. Both are ASSUMED; the budget value is retained.
OU_TAU_DAYS = 120.0                                   # [ASSUMED]
OU_SIGMA_INF_DEG = 1.0915                             # [ASSUMED] source PA variability scale;
# fixed in the previous revision so that A1 = 0.50 deg at 13.3 d. Retained as the SOURCE model;
# with the corrected 26.4-d delay it gives A1 = 0.686 deg (computed below, not tuned).


def _ou(t):
    return OU_SIGMA_INF_DEG * float(np.sqrt(2.0 * (1.0 - np.exp(-t / OU_TAU_DAYS))))


A1_DEG = _ou(GEOMETRY.delay_emit_days)                                        # 0.685
# Version 1.2: A1 for both source benchmarks of unified_nuisances.py (rough OU 1.09 deg,
# 120 d; smooth SE 6.0 deg, 50.1 d), evaluated at the source-frame delay.
import unified_nuisances as _UN                                                  # noqa: E402
A1_HIGH_DEG = float(_UN.a1_rms_deg(GEOMETRY.delay_obs_days, GEOMETRY.z_qso, _UN.SOURCE_HIGH))   # 3.04
# A2 (delay error) is defined only for delay-aligned joint models (unified_nuisances.py). The
# double's contrasts are formed at one epoch and do not use the delay, so A2 is not a term of
# this budget; the previous static entry 0.062 deg (the change of the predicted A1 when the
# delay moves by its error) is withdrawn (changed from an earlier version).
A2_DEG = 0.0

# ---------------------------------------------------------------------------------------
# Nuisance amplitudes used by the ladder. All ASSUMED unless noted.
# ---------------------------------------------------------------------------------------
NUISANCE_AMPLITUDES: Dict[str, Dict] = {
    # achromatic family
    "A1": {"name": "intrinsic source PA variability over the delay", "family": "A",
           "amplitude_deg": round(A1_DEG, 4), "stochastic": True,
           "note": "OU process, decorrelation ~ months; the only term that averages down"},
    "A2": {"name": "time-delay uncertainty", "family": "A",
           "amplitude_deg": 0.0, "stochastic": False, "applies": False,
           "note": "not a term of a same-epoch contrast (defined for delay-aligned models only)"},
    "A3": {"name": "absolute polarization-angle calibration", "family": "A",
           "amplitude_deg": 0.00, "stochastic": False,
           "note": "common to both images in one observation, cancels identically"},
    "A4": {"name": "gravitational (Skrotskii) rotation", "family": "A",
           "amplitude_deg": 1.0e-7, "stochastic": False,
           "note": "the one genuinely achromatic astrophysical contaminant; negligible here"},
    # chromatic family
    "N1": {"name": "Faraday rotation, lambda^2", "family": "N",
           "amplitude_deg": 0.00, "stochastic": False,
           "note": "fitted, not a residual; amplitude entry is the post-fit leakage"},
    "N2": {"name": "non-RM plasma dispersion", "family": "N",
           "amplitude_deg": 0.02, "stochastic": False, "note": ""},
    "N4": {"name": "unmodelled part of the time-variable Faraday screen", "family": "N",
           "amplitude_deg": None, "stochastic": True,
           "note": "not hard-coded: the per-epoch added error (lambda_eff^4 s^2 + w^2)^(1/2), posterior "
                   "median under the adopted flat prior on the revision-3 grid "
                   "(faraday_joint.joint_posterior_c; nuisances_anc.n4_adopted_deg), 8.19 deg; over the seven "
                   "priors of faraday_joint.PRIORS 3.5-8.2 deg (metadata only). The real screen change (tau) "
                   "is absorbed by each epoch's own RM fit and is not propagated. Superseded: 8.07 deg, the "
                   "mean of the revision-3 per-epoch inflations"},
    "N3": {"name": "Serkowski dust birefringence", "family": "N",
           "amplitude_deg": 0.01, "stochastic": False,
           "note": "wavelength dependent; NOT geometric parallel transport, which is A4"},
    # complex family
    "C1": {"name": "Faraday complexity / multiple screens", "family": "C",
           "amplitude_deg": 1.20, "stochastic": False, "line_fit_only": True,
           "note": "bias of a chi(lambda^2) LINE fit; the Q,U fit models the second component and removes "
                   "it, so C1 enters no Q,U-fit total (unified budget, Dec 2026)"},
    "C2": {"name": "microlensing of unresolved polarized structure", "family": "C",
           "amplitude_deg": None, "stochastic": False,
           "note": "LOWER END of the Stokes-map range, read from caches/B1152+199/stokes_table_double.json (C2_RANGE): "
                   "two components at the loosest total-intensity size bound (sigma = 0.341 pc, "
                   "caches/common/size_bounds.json), minimum over f_star 0.1-0.3 and M 0.1-1 Msun. Upper end "
                   "C2_UPPER_DEG at the tightest polarized-flux bound. Static within a campaign"},
    "C3": {"name": "bandwidth and beam depolarization", "family": "C",
           "amplitude_deg": 0.08, "stochastic": False, "note": ""},
}

# C2 range from the Stokes-map table (Dec 2026); nothing hard-coded.
#   lower    ordered two-component source at the LOOSEST total-intensity size bound (sigma = 0.341 pc),
#            minimum over f_star 0.1-0.3 and M 0.1-1 Msun                                   0.046 deg
#   upper    largest value over the five structure families at the TIGHTEST polarized-flux bound
#            (sigma = 0.0085 pc), maximum over f_star 0.1-0.3 and M 0.1-1 Msun               32.7 deg
#   central  the same two points at f_star = 0.2, M = 0.3 Msun                           0.11, 29.6 deg
# Interpolation in log sigma and log Delta Theta between the 41 sizes of the table. No value inside the
# range is adopted as a fiducial.
def _c2_range_from_stokes_table() -> Dict:
    import os, json
    from paths import CACHE_B1152, CACHE_COMMON
    tab = json.load(open(os.path.join(CACHE_B1152, "stokes_table_double.json")))
    sb = json.load(open(os.path.join(CACHE_COMMON, "size_bounds.json")))["B1152+199"]
    sig, grid = np.log(np.array(tab["sigma_pc"])), tab["grid"]
    at = lambda y, s: float(np.exp(np.interp(np.log(s), sig, np.log(np.asarray(y, float)))))
    s_lo = max(e["sigma_min_pc"] for e in sb["total"])         # loosest total-intensity bound
    s_hi = min(e["sigma_min_pc"] for e in sb["pol"])           # tightest polarized-flux bound
    fs, ms = (0.1, 0.2, 0.3), (0.1, 0.3, 1.0)
    low = min((at(grid[f"ordered_two|{f:g}|{m:g}"]["diff_deg"], s_lo), f, m) for f in fs for m in ms)
    up = max((at(grid[f"{fam}|{f:g}|{m:g}"]["diff_deg"], s_hi), fam, f, m)
             for fam in tab["families"] for f in fs for m in ms)
    cen_up = max((at(grid[f"{fam}|0.2|0.3"]["diff_deg"], s_hi), fam) for fam in tab["families"])
    return {"lower_deg": low[0], "lower_at": {"family": "ordered_two", "sigma_pc": s_lo, "f_star": low[1], "M_msun": low[2]},
            "upper_deg": up[0], "upper_at": {"family": up[1], "sigma_pc": s_hi, "f_star": up[2], "M_msun": up[3]},
            "central_lower_deg": at(grid["ordered_two|0.2|0.3"]["diff_deg"], s_lo),
            "central_upper_deg": cen_up[0], "central_upper_family": cen_up[1],
            "source": "caches/B1152+199/stokes_table_double.json, caches/common/size_bounds.json"}


C2_RANGE = _c2_range_from_stokes_table()
C2_LOWER_DEG = C2_RANGE["lower_deg"]                       # 0.046
C2_UPPER_DEG = C2_RANGE["upper_deg"]                       # 32.7
NUISANCE_AMPLITUDES["C2"]["amplitude_deg"] = C2_LOWER_DEG


def provenance_table() -> List[Dict]:
    rows = [
        {"quantity": "alpha_EM", "value": ALPHA_EM, "tag": "MEASURED", "source": "CODATA 2018"},
        {"quantity": "alpha_EM/2 [deg]", "value": CHI_QUANTUM_DEG, "tag": "MODEL",
         "source": "definition of the quantum"},
        {"quantity": "z_qso", "value": GEOMETRY.z_qso, "tag": "MEASURED", "source": "Rusin+02"},
        {"quantity": "z_gal", "value": GEOMETRY.z_gal, "tag": "MEASURED", "source": "Rusin+02"},
        {"quantity": "separation [arcsec]", "value": GEOMETRY.separation_arcsec,
         "tag": "MEASURED", "source": "Rusin+02"},
        {"quantity": "spectral index", "value": GEOMETRY.spectral_index, "tag": "MEASURED",
         "source": "Rusin+02, 1.4-15 GHz"},
        {"quantity": "delay_obs [d]", "value": GEOMETRY.delay_obs_days, "tag": "MODEL",
         "source": "Basu+21"},
        {"quantity": "delay_emit [d]", "value": GEOMETRY.delay_emit_days, "tag": "MODEL",
         "source": "Basu+21 (3.5% internally inconsistent)"},
        {"quantity": "RM_a [rad m^-2]", "value": FARADAY.RM_a, "tag": "MEASURED",
         "source": "Mao+17 T1"},
        {"quantity": "RM_b [rad m^-2]", "value": FARADAY.RM_b, "tag": "MEASURED",
         "source": "Mao+17 T1"},
        {"quantity": "Basu+21 median [deg]", "value": BASU21.median, "tag": "MEASURED",
         "source": "PRL 126, 191102"},
        {"quantity": "Basu+21 UL95 [deg]", "value": BASU21.upper_limit_95, "tag": "MEASURED",
         "source": "PRL 126, 191102"},
        {"quantity": "n_chan", "value": BAND.n_chan, "tag": "ASSUMED",
         "source": "this pipeline, closure test only"},
    ]
    for k, v in NUISANCE_AMPLITUDES.items():
        rows.append({"quantity": f"{k} amplitude [deg]", "value": v["amplitude_deg"],
                     "tag": "ASSUMED", "source": v["note"] or v["name"]})
    return rows


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 200)
    print("CLASS B1152+199 -- PROVENANCE TABLE")
    print("=" * 110)
    print(pd.DataFrame(provenance_table()).to_string(index=False))
    print("\nDELAY CONSISTENCY CHECK")
    for k, v in GEOMETRY.delay_emit_consistency.items():
        print(f"   {k:26s} {v:.4f}")
    print(f"\nalpha_EM/2 = {CHI_QUANTUM_DEG:.6f} deg is the quantum every residual is "
          f"measured against.")
