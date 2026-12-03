"""
nuisances_anc.py
================

The nuisance ladder. Every systematic that can produce a spurious differential position
angle is sorted into exactly one of three families, according to its FREQUENCY dependence,
because that is the only property the observable can discriminate on.

    A  ACHROMATIC   no frequency dependence at all. These are the dangerous ones: they are
                    functionally identical to the topological signal within one band, and
                    no amount of spectral coverage separates them.
    N  CHROMATIC    a known, smooth frequency dependence (lambda^2 for Faraday, other
                    powers for plasma and dust). Broadband coverage fits these out.
    C  COMPLEX      no single closed-form frequency dependence, because the observed
                    polarization is a vector sum over unresolved structure. These do not
                    fit out; they BIAS a chi(lambda^2) line fit. QU-fitting is the defense.

THE ONE-LINE SUMMARY OF THE WHOLE ANALYSIS
    N is solved by bandwidth. C is solved by fitting in Q,U instead of in chi.
    A is solved by nothing, and must be bounded term by term.

FAMILY A, TERM BY TERM
    A1  intrinsic source position-angle variability over the time delay.
        The two images show the source at intrinsic epochs separated by Delta_t, so any
        real PA change in the source appears as a differential angle. STOCHASTIC, but
        correlated between epochs closer than the source correlation time: the epoch mean
        is averaged with the full OU covariance of the contrast (a1_epoch_mean_deg), not
        divided by sqrt(N_epoch).
    A2  time-delay uncertainty. Defined only for delay-aligned joint models (unified_nuisances.py,
        B1608+656). The contrasts of this double are formed at one epoch and do not use the
        delay, so A2 is not a term of this budget (zero; no rung in the ladder). The earlier
        static entry 0.062 deg is withdrawn (changed from an earlier version).
    A3  absolute polarization-angle calibration. Common to both images within a single
        observation, so it cancels IDENTICALLY in the difference. Amplitude entered as 0.
    A4  gravitational rotation (Skrotskii/Rytov effect) from the lens galaxy's angular
        momentum. This is the one genuinely achromatic ASTROPHYSICAL contaminant and the
        only one that is not an instrumental or source artefact. For a galaxy-scale lens it
        is ~1e-7 deg, i.e. six orders below the quantum. It is included because for a
        cluster lens or a spinning black hole it would not be negligible, and the ladder
        should show why it is safe HERE rather than assume it.

    NOT in family A, despite an earlier misnomer in this project: "gravitational Serkowski"
    is not a thing. Geometric parallel transport of the polarization vector along the two
    ray paths is a separate, purely geometric effect, and it cancels between images to the
    order that matters. Serkowski is dust, and dust is chromatic; it is N3.

FAMILY N
    N1  Faraday rotation, chi = RM lambda^2. Fitted, not subtracted; the entry below is the
        post-fit leakage, not the amplitude.
    N2  non-RM plasma dispersion (higher-order in lambda).
    N3  Serkowski-law dust birefringence.
    N4  the part of the time-variable Faraday screen that a per-epoch RM fit does not absorb.
        Its amplitude is NOT hard-coded: n4_adopted_deg() takes the per-epoch added error
        (lambda_eff^4 s^2 + w^2)^(1/2) from the adopted fit (flat prior, revision-3 grid, of
        faraday_joint.py), 8.19 deg; the range over the seven priors (3.5-8.2 deg) is metadata.

FAMILY C
    C1  Faraday complexity: two or more emitting components at different Faraday depths in
        the beam. It biases a chi(lambda^2) LINE fit (1.20 deg); the Q,U fit models the
        components and removes it, so C1 is shown in the budget but counted in no total.
    C2  microlensing of unresolved polarized structure, the only static term. Range from the
        Stokes-map table (b1152_data.C2_RANGE): 0.046 deg (two components at the loosest
        total-intensity bound, sigma = 0.341 pc) to 32.7 deg (tightest polarized-flux bound,
        sigma = 0.0085 pc). No fiducial value.

UNIFIED Q,U-FIT BUDGET (budget_unified)
    total(N) = sqrt( (N4^2 + C3^2 + N2^2 + N3^2)/N + A1_mean(N)^2 + C2^2 + A4^2 ),
    with N4, C3, N2, N3 independent between epochs, A1_mean(N) the OU epoch average at the
    observed spacing (20 d by default) and C2 static. A3 = 0 (cancels), A2 = 0 (not a term),
    C1 excluded (line fit only).
    C3  bandwidth and beam depolarization.

TIME-DELAY PROPAGATION
    A1 is modelled as an Ornstein-Uhlenbeck process in the intrinsic source PA, which is
    the minimal stationary, mean-reverting, continuous model with a finite correlation time.
    Its structure function is

        D(Delta_t) = 2 sigma_inf^2 [1 - exp(-Delta_t / tau)]

    with two limits worth naming: for Delta_t << tau the induced differential angle grows
    as sqrt(Delta_t/tau) (the "short-delay regime", where a longer delay is genuinely worse),
    and for Delta_t >> tau it saturates at sqrt(2) sigma_inf (the "saturated regime", where
    the delay length no longer matters). B1152's 13.3 d delay against a plausible tau of
    months sits in the short-delay regime, so the delay length is still a lever.
    (Delays: Rusin+02 model, 35.9/h d observed = 53.1 d, 26.3 d in the source frame.)

USAGE
    from nuisances_anc import budget_unified, a1_epoch_mean_deg, n4_adopted_deg
    python nuisances_anc.py          prints the ladder, the unified budget and its epoch scaling
OPTIONS     budget_unified(n_epoch, use_upper_c2=False, spacing_obs_days=20.0)
REQUIREMENTS numpy, scipy; b1152_data.py, faraday_joint.py (N4), ../unified_nuisances.py (A1 sources)
RUNTIME     about 3 s on one laptop core (the N4 posterior on the 41^3 grid; cached after the first
            call); memory < 100 MB
"""

from functools import lru_cache
from typing import Dict, List, Optional, Sequence
import numpy as np

from b1152_data import (NUISANCE_AMPLITUDES, CHI_QUANTUM_DEG, GEOMETRY, C2_UPPER_DEG, C2_RANGE,
                        OU_SIGMA_INF_DEG, OU_TAU_DAYS, A1_HIGH_DEG)

FAMILY_NAMES = {"A": "achromatic", "N": "chromatic", "C": "complex"}
FAMILY_COLORS = {"A": "#D55E00", "N": "#0072B2", "C": "#009E73"}

# Ladder order: the sequence in which terms are switched on in the closure test (Fig. S3a).
# A2 is not a term of a same-epoch contrast and has no rung (its amplitude is zero, so removing
# it changes no random draw of the ladder).
LADDER_ORDER: List[str] = ["N1", "N2", "N3", "N4", "A3", "A4", "A1", "C3", "C1", "C2"]
ADOPTED_N4_PRIOR = "flat (rev. 3 grid)"
# Input of the N4 rung of the closure test only (run_b1152.py, section 3): an RM shift of 0.5 x 8.07 rad m^-2,
# kept at its revision-4 value so that the published panel (a) is reproduced. With 8.19 the line-fit offsets
# become +4.31 (C1 rung) and +4.47 deg (last rung) instead of +4.26 and +4.42; the Q,U fit is unaffected.
LADDER_N4_CLOSURE_DEG = 8.07
EPOCH_SPACING_OBS_DAYS = 20.0           # observed spacing of the epochs in the averaged budget


@lru_cache(maxsize=None)
def n4_by_prior() -> Dict[str, float]:
    """Per-epoch added error (lambda_eff^4 s^2 + w^2)^(1/2), posterior median, for every prior."""
    import faraday_joint as FJ
    return {pr: float(FJ.joint_posterior_c(pr, "diff", 41)["inflation_median_deg"]) for pr in FJ.PRIORS}


def n4_adopted_deg() -> float:
    """N4 of the budget: the adopted (flat-prior) fit, 8.19 deg."""
    return n4_by_prior()[ADOPTED_N4_PRIOR]


def family_of(key: str) -> str:
    return NUISANCE_AMPLITUDES[key]["family"]


def amplitude_of(key: str, use_upper_c2: bool = False) -> float:
    if key == "C2" and use_upper_c2:
        return C2_UPPER_DEG
    if key == "N4":
        return n4_adopted_deg()
    return NUISANCE_AMPLITUDES[key]["amplitude_deg"]


def a1_epoch_mean_deg(n_epoch: int, spacing_obs_days: float = EPOCH_SPACING_OBS_DAYS,
                      sigma_inf_deg: float = OU_SIGMA_INF_DEG, tau_src_days: float = OU_TAU_DAYS) -> float:
    """Rms of the mean of A1 over n_epoch epochs at a fixed observed spacing, with the full OU covariance
    of the contrast x_e = Theta(t_e - dt_A) - Theta(t_e - dt_B):
        K(u) = sigma_inf^2 exp(-|u|/tau_c),  Cov(x_e, x_e') = 2K(u) - K(u + D) - K(u - D),
    u = (t_e - t_e')/(1 + z_s) and D the delay in the source frame. 0.685, 0.436, 0.045 deg for N = 1, 5, 100."""
    z = GEOMETRY.z_qso
    d = GEOMETRY.delay_obs_days / (1.0 + z)
    t = np.arange(int(n_epoch)) * spacing_obs_days / (1.0 + z)
    u = t[:, None] - t[None, :]
    k = lambda x: sigma_inf_deg ** 2 * np.exp(-np.abs(x) / tau_src_days)
    return float(np.sqrt(np.sum(2.0 * k(u) - k(u + d) - k(u - d))) / n_epoch)


# ---------------------------------------------------------------------------------------
# Error budget
# ---------------------------------------------------------------------------------------

def error_budget(use_upper_c2: bool = False,
                 n_epoch: int = 1) -> List[Dict]:
    """
    Per-term contribution to the differential angle, in degrees and in quanta.

    Unified Q,U-fit budget (Dec 2026): N4, C3, N2, N3 are independent between epochs (divided
    by sqrt(n_epoch)); A1 is averaged with the OU covariance (a1_epoch_mean_deg); C2, A4 are
    static; A3 = 0; C1 is listed but not counted ("in_total": False, line fit only).
    """
    rows = []
    for key in LADDER_ORDER:
        spec = NUISANCE_AMPLITUDES[key]
        amp = amplitude_of(key, use_upper_c2)
        if key == "A1":
            eff = a1_epoch_mean_deg(n_epoch)
        elif key in ("N4", "C3", "N2", "N3"):
            eff = amp / np.sqrt(n_epoch)
        else:
            eff = amp
        in_total = not spec.get("line_fit_only", False)
        rows.append({
            "term": key, "family": spec["family"], "name": spec["name"],
            "stochastic": key in ("A1", "N4", "C3", "N2", "N3"),
            "amplitude_deg": float(amp), "effective_deg": float(eff),
            "in_quanta": float(eff / CHI_QUANTUM_DEG),
            "averages_down": key in ("A1", "N4", "C3", "N2", "N3"),
            "in_total": in_total,
        })
    return rows


def total_budget(use_upper_c2: bool = False, n_epoch: int = 1) -> Dict:
    rows = [r for r in error_budget(use_upper_c2, n_epoch) if r["in_total"]]
    per_family = {}
    for f in "ANC":
        vals = [r["effective_deg"] for r in rows if r["family"] == f]
        per_family[f] = float(np.sqrt(np.sum(np.square(vals))))
    total = float(np.sqrt(np.sum(np.square([r["effective_deg"] for r in rows]))))
    achromatic_only = per_family["A"]
    return {"total_deg": total, "per_family_deg": per_family,
            "achromatic_floor_deg": achromatic_only,
            "total_in_quanta": total / CHI_QUANTUM_DEG,
            "n_epoch": n_epoch, "use_upper_c2": use_upper_c2}


def budget_unified(n_epochs: Sequence[int] = (1, 5, 100)) -> Dict:
    """Every amplitude of the Q,U-fit budget with its source, A1_mean(N), and the totals at both ends of C2."""
    pri = n4_by_prior()
    amps = {
        "N4": {"deg": n4_adopted_deg(), "role": "per epoch, independent",
               "source": f"faraday_joint.joint_posterior_c('{ADOPTED_N4_PRIOR}', 'diff', 41)['inflation_median_deg']",
               "range_over_priors_deg": [min(pri.values()), max(pri.values())], "by_prior_deg": pri},
        "A1": {"deg": a1_epoch_mean_deg(1), "high_deg": float(A1_HIGH_DEG), "role": "per epoch, OU-correlated",
               "source": "rough source: OU, sigma_inf 1.0915 deg, tau_c 120 d source frame (b1152_data); whisker: "
                         "smooth source SE 6.0 deg, 50.1 d (unified_nuisances.SOURCE_HIGH); delay 35.9/h d, z_s 1.019",
               "epoch_spacing_obs_days": EPOCH_SPACING_OBS_DAYS},
        "C2": {"deg": C2_RANGE["lower_deg"], "upper_deg": C2_RANGE["upper_deg"],
               "central_lower_deg": C2_RANGE["central_lower_deg"], "central_upper_deg": C2_RANGE["central_upper_deg"],
               "role": "static", "source": C2_RANGE["source"], "lower_at": C2_RANGE["lower_at"],
               "upper_at": C2_RANGE["upper_at"]},
        "C1": {"deg": amplitude_of("C1"), "role": "line fit only, in no total", "source": "b1152_data (closure test)"},
        "A2": {"deg": 0.0, "role": "not a term of a same-epoch contrast", "source": "unified_nuisances (M2/U9)"},
    }
    for k in ("C3", "N2", "N3", "A3", "A4", "N1"):
        amps[k] = {"deg": float(amplitude_of(k)), "source": "b1152_data.NUISANCE_AMPLITUDES",
                   "role": "per epoch, independent" if k in ("C3", "N2", "N3") else "static"}
    out = {"amplitudes": amps,
           "A1_mean_deg": {str(n): a1_epoch_mean_deg(n) for n in n_epochs},
           "totals_deg": {"c2_lower": {str(n): total_budget(False, n)["total_deg"] for n in n_epochs},
                          "c2_upper": {str(n): total_budget(True, n)["total_deg"] for n in n_epochs}},
           "rows_one_epoch": error_budget(False, 1),
           "formula": "total(N) = sqrt((N4^2 + C3^2 + N2^2 + N3^2)/N + A1_mean(N)^2 + C2^2 + A4^2); C1 excluded"}
    return out


# ---------------------------------------------------------------------------------------
# Ornstein-Uhlenbeck time-delay propagation (A1 and A2)
# ---------------------------------------------------------------------------------------

def ou_structure_function(delta_t_days: np.ndarray, tau_days: float,
                          sigma_inf_deg: float) -> np.ndarray:
    """RMS differential angle induced by an OU source-PA process over a delay Delta_t."""
    delta_t_days = np.asarray(delta_t_days, dtype=float)
    return sigma_inf_deg * np.sqrt(2.0 * (1.0 - np.exp(-delta_t_days / tau_days)))


def delay_error_term(delta_t_days: float, delta_t_err_days: float,
                     tau_days: float, sigma_inf_deg: float) -> float:
    """
    A2: the extra differential angle from not knowing Delta_t exactly.

    Propagated exactly, not linearized: the induced angle is the difference of the
    structure function evaluated at the delay's plus and minus error bounds, halved.
    """
    hi = ou_structure_function(delta_t_days + delta_t_err_days, tau_days, sigma_inf_deg)
    lo = ou_structure_function(max(delta_t_days - delta_t_err_days, 0.0),
                               tau_days, sigma_inf_deg)
    return float(0.5 * abs(hi - lo))


def delay_regime(tau_days: float = OU_TAU_DAYS, sigma_inf_deg: float = OU_SIGMA_INF_DEG,
                 delta_t_days: Optional[float] = None) -> Dict:
    """Where B1152's delay sits on the structure function."""
    dt = GEOMETRY.delay_emit_days if delta_t_days is None else delta_t_days
    val = float(ou_structure_function(dt, tau_days, sigma_inf_deg))
    saturated = float(np.sqrt(2.0) * sigma_inf_deg)
    return {"delta_t_days": dt, "tau_days": tau_days,
            "sigma_inf_deg": sigma_inf_deg,
            "induced_deg": val, "saturated_deg": saturated,
            "fraction_of_saturation": val / saturated,
            "regime": "short-delay (grows as sqrt(dt))" if val < 0.7 * saturated
                      else "saturated (delay length no longer matters)"}


# ---------------------------------------------------------------------------------------
# Cumulative ladder injection, used by figure 5
# ---------------------------------------------------------------------------------------

def cumulative_ladder(use_upper_c2: bool = False) -> List[Dict]:
    """
    Switch the terms on one at a time in LADDER_ORDER and record the cumulative injected
    achromatic-equivalent offset. Chromatic terms are recorded but contribute to the
    achromatic-equivalent bias only through the fitter, which is the point of figure 5.
    """
    rows, running = [], 0.0
    for key in LADDER_ORDER:
        spec = NUISANCE_AMPLITUDES[key]
        amp = amplitude_of(key, use_upper_c2)
        running = float(np.hypot(running, amp))
        rows.append({"term": key, "family": spec["family"],
                     "amplitude_deg": amp, "cumulative_deg": running,
                     "cumulative_in_quanta": running / CHI_QUANTUM_DEG})
    return rows


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 220)
    print("A / N / C NUISANCE LADDER")
    print("=" * 108)
    print(pd.DataFrame(error_budget()).to_string(index=False,
                                                 float_format=lambda v: f"{v:.4g}"))
    tb = total_budget()
    print(f"\n   total = {tb['total_deg']:.3f} deg = {tb['total_in_quanta']:.2f} quanta")
    print("   per family: " + ", ".join(f"{k} {v:.3f}" for k, v in
                                         tb["per_family_deg"].items()))
    print(f"   achromatic floor = {tb['achromatic_floor_deg']:.3f} deg "
          f"({tb['achromatic_floor_deg']/CHI_QUANTUM_DEG:.2f} quanta)")

    print("\nDELAY REGIME")
    for k, v in delay_regime().items():
        print(f"   {k:24s} {v}")

    print("\nEPOCH SCALING (the separability result)")
    for n in [1, 5, 10, 50, 100]:
        t = total_budget(n_epoch=n)
        print(f"   N = {n:4d}   total = {t['total_deg']:.4f} deg   "
              f"achromatic floor = {t['achromatic_floor_deg']:.4f} deg")
    print("   The floor stops falling because C2 is static; A1 averages with its OU covariance.")
