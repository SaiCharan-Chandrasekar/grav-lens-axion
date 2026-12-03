"""
unified_nuisances.py  (gravlensax)
==============================================

One nuisance taxonomy and one set of formulae for both lenses. The observable is always a
CONTRAST of position angles between images of one source,

    Delta Theta_ij = Theta_0,i - Theta_0,j = (n_i - n_j) N_DW (alpha_EM/2)(E/N) + b_ij + noise,

and every nuisance is classified by its frequency dependence, the only property the data can
discriminate on:

    A  achromatic   A1 source-angle variability over the time delay (images not delay-aligned)
                    A2 residual of A1 after delay alignment, from the delay error
                    A3 absolute angle calibration (cancels in any contrast)
                    A4 gravitational (Skrotskii) rotation
    N  chromatic    N1 Faraday rotation RM lambda^2 (fitted)       N2 plasma dispersion
                    N3 dust                                        N4 Faraday variability that a
                       per-epoch RM does not absorb (within-epoch structure, estimation error)
    C  complex      C1 Faraday complexity (several Faraday depths in the beam)
                    C2 microlensing of unresolved polarized structure
                    C3 bandwidth and beam depolarization

FORWARD MODEL (identical in B1152+199/qu_fit.py and B1608+656/quad_model.py; checked numerically
against each other):

    P_i(lambda^2, t) = mu_i sum_k w_ik S_k p_k exp{2i[Theta_k + Theta_src(t - t_i)]}
                       * exp{2i[RM_i(t) lambda^2 + n_i Delta Theta_topo + b_i]} * exp(-2 sigma_RM,i^2 lambda^4)

SOURCE VARIABILITY (A1, A2), one definition for both lenses.
    The source angle Theta_src(tau) is a stationary Gaussian process in SOURCE-FRAME time tau,
    with structure function D(d) = <[Theta_src(tau + d) - Theta_src(tau)]^2>:
        kernel "ou": D = 2 sigma_inf^2 [1 - exp(-d/tau_c)]            (rough; no rms rate)
        kernel "se": D = 2 sigma_inf^2 [1 - exp(-d^2 / 2 tau_c^2)]     (smooth; rms rate sigma_inf/tau_c)
    A1 (same-epoch contrast, as in the published B1152+199 analyses):
        rms = sqrt(D(Delta t_obs / (1 + z_s)))           per epoch, averages over epochs.
    A2 (delay-aligned joint model, as in the B1608+656 forecast):
        rms = sqrt(D(delta t_obs / (1 + z_s)))            per epoch, with delta t the delay ERROR;
        the delay error is fixed but the drift changes sign, so it averages as 1/sqrt(N_eff).
    A2 is NOT an additional static offset of a same-epoch contrast: there the delay is not used
    by the estimator, and its error only changes the predicted size of A1 (v1.1; the double
    carried that change, 0.062 deg, as a static achromatic floor -- changed from an earlier version).

    Two ASSUMED benchmarks are carried, because no measurement of the polarization-angle
    variability of either source over its delay exists:
        SOURCE_LOW   ou, sigma_inf = 1.0915 deg, tau_c = 120 d (source frame)   [double]
        SOURCE_HIGH  se, sigma_inf = 6.0 deg (0.05 deg/d x 120 d), tau_c = 120 d in the observer
                     frame of B1608+656 = 50.1 d in the source frame            [quad]

USAGE
    from unified_nuisances import a1_rms_deg, a2_rms_deg, SOURCE_LOW, SOURCE_HIGH, budget_table
    python unified_nuisances.py        prints the A-family cross-evaluation for both lenses (< 1 s)
REQUIREMENTS
    numpy; unified_constants.py. Runtime negligible.
"""
import numpy as np

import unified_constants as UC

SOURCE_LOW = {"label": "OU, 1.09 deg, 120 d (source frame)", "kernel": "ou",
              "sigma_inf_deg": 1.0915, "tau_src_days": 120.0}
SOURCE_HIGH = {"label": "SE, 6.0 deg, 50.1 d (source frame)", "kernel": "se",
               "sigma_inf_deg": 6.0, "tau_src_days": 120.0 / (1.0 + 1.394)}

SYSTEMS = {
    "B1152+199": {"z_l": 0.439, "z_s": 1.019, "delays_obs_days": [35.9 / UC.LITTLE_H],
                  "delay_err_obs_days": 2.0 / UC.LITTLE_H, "delay_aligned": False,
                  "n_epoch": 5, "span_days": 80.0},
    "B1608+656": {"z_l": 0.6304, "z_s": 1.394, "delays_obs_days": [31.5, 36.0, 77.0],
                  "delay_err_obs_days": 1.5, "delay_aligned": True,
                  "n_epoch": 16, "span_days": 16 * 45.0},
}


def structure_rms_deg(lag_src_days, source):
    """sqrt(D(lag)) for the source model `source` (lag in source-frame days)."""
    d = np.asarray(lag_src_days, float)
    s, t = source["sigma_inf_deg"], source["tau_src_days"]
    if source["kernel"] == "ou":
        return s * np.sqrt(2.0 * (1.0 - np.exp(-d / t)))
    return s * np.sqrt(2.0 * (1.0 - np.exp(-0.5 * (d / t) ** 2)))


def a1_rms_deg(delay_obs_days, z_s, source):
    """A1 per epoch for a same-epoch contrast of two images with observed delay `delay_obs_days`."""
    return structure_rms_deg(np.asarray(delay_obs_days, float) / (1.0 + z_s), source)


def a2_rms_deg(delay_err_obs_days, z_s, source):
    """A2 per epoch for delay-aligned images, from the delay error."""
    return structure_rms_deg(np.asarray(delay_err_obs_days, float) / (1.0 + z_s), source)


def n_eff_epochs(n_epoch, span_days, z_s, source):
    """Number of independent epochs of the source process over the campaign (at most n_epoch)."""
    return float(min(n_epoch, max(1.0, span_days / (1.0 + z_s) / source["tau_src_days"] + 1.0)))


def a_family(system_name):
    S = SYSTEMS[system_name]
    out = {}
    for key, src in (("low", SOURCE_LOW), ("high", SOURCE_HIGH)):
        a1 = a1_rms_deg(max(S["delays_obs_days"]), S["z_s"], src)
        a2 = a2_rms_deg(S["delay_err_obs_days"], S["z_s"], src)
        out[key] = {"source": src["label"], "A1_per_epoch_deg": float(a1), "A2_per_epoch_deg": float(a2),
                    "applies": "A2" if S["delay_aligned"] else "A1",
                    "A2_campaign_floor_deg": float(a2 / np.sqrt(S["n_epoch"])),
                    "A3_deg": 0.0, "A4_deg": 1.0e-7}
    return out


if __name__ == "__main__":
    for nm in SYSTEMS:
        print(nm, "(delay-aligned joint model)" if SYSTEMS[nm]["delay_aligned"] else "(same-epoch contrast)")
        for k, v in a_family(nm).items():
            print(f"   {v['source']:38s} A1 {v['A1_per_epoch_deg']:.3f} deg/epoch   A2 {v['A2_per_epoch_deg']:.3f} deg/epoch"
                  f"   A2/sqrt(N_epoch) {v['A2_campaign_floor_deg']:.4f} deg   -> applies: {v['applies']}")
