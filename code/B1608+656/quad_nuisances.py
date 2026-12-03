"""
quad_nuisances.py
=================

Nuisance propagation for the joint four-image fit.

The main item is the time-delay uncertainty. It is handled as a
Monte Carlo over the published delay errors:

    Delta t_ij  ->  Delta t_ij + delta t_ij,      delta t_ij ~ N(0, sigma_dt_ij)

where sigma_dt_ij is taken from the published measurement (for CLASS B1608+656,
1.5 d on each of the three independent delays). The mock is generated with the
TRUE delays, the fitter is handed the PERTURBED delays, and the whole Q,U fit is
re-run. Nothing is linearised.

The mechanism by which this contaminates the measurement is worth stating
because it sets the mitigation strategy. The source position angle is a function
of intrinsic emission time, chi_src(tau). Aligning image i with the wrong delay
evaluates the source model at tau + delta t_i instead of tau, so image i picks up

    delta chi_i  =  (d chi_src / d tau) * delta t_i  +  O(delta t^2),

which is achromatic and constant in frequency: degenerate with the topological
term at a single epoch. Two things break the degeneracy:

 1. delta t_i is fixed but d chi_src / d tau is not. Over many epochs the drift
    rate changes sign, so the induced offset averages down as 1/sqrt(N_epoch)
    while the topological offset does not.
 2. The topological offsets are quantised, take only two values across the four
    images, and must follow a linearly separable pattern. A delay-induced offset
    has none of these properties.

Also provided: the microlensing ladder (N2) and the requirement scan over
per-channel polarimetric precision and number of epochs.
"""

from __future__ import annotations

import _unified_path  # noqa: F401
from paths import CACHE_B1608

from dataclasses import replace
from typing import Dict, List, Sequence

import numpy as np

from quad_fit import delta_chi2_significance, fit_joint, rm_synthesis
from quad_mock import MockConfig, generate
from quad_model import CHI_QUANTUM_DEG


# ----------------------------------------------------------------------------
# N3: time-delay uncertainty
# ----------------------------------------------------------------------------


def delay_nuisance_trials(cfg: MockConfig,
                          n_trial: int = 100,
                          delay_error_scale: float = 1.0,
                          seed0: int = 900000) -> Dict[str, np.ndarray]:
    """Monte Carlo over delta t drawn from the published delay uncertainties.

    Returns arrays of the recovered amplitude q, its formal error, the Wilks
    significance of M1 over M0, and the realised delay shifts.
    """
    q_hat = np.empty(n_trial)
    q_err = np.empty(n_trial)
    sig = np.empty(n_trial)
    shifts = np.empty((n_trial, len(cfg.system.images)))

    for k in range(n_trial):
        c = replace(cfg, seed=seed0 + k,
                    use_delay_error=(delay_error_scale > 0),
                    delay_error_scale=max(delay_error_scale, 1e-12))
        data = generate(c)
        _, _, RM_init, _ = rm_synthesis(data)
        f0 = fit_joint(data, "M0", RM_init=RM_init)
        f1 = fit_joint(data, "M1", winding=data.truth["winding"], RM_init=RM_init)
        q_hat[k] = f1.dchi_topo_deg
        q_err[k] = f1.dchi_topo_err_deg
        sig[k] = delta_chi2_significance(f0.chi2, f1.chi2, 1)
        shifts[k] = data.truth["delay_shift_days"]

    return {"dchi_topo_hat_deg": q_hat, "dchi_topo_err_deg": q_err, "significance": sig,
            "delay_shift_days": shifts,
            "dchi_topo_true_deg": cfg.anomaly_coefficient * CHI_QUANTUM_DEG}


def delay_error_scan(cfg: MockConfig,
                     scales: Sequence[float],
                     n_trial: int = 60,
                     seed0: int = 500000) -> Dict[str, np.ndarray]:
    """Bias and scatter of q_hat as a function of the delay-error scale.

    `scales` multiplies the published sigma_dt, so scale = 1 is the archival
    B1608+656 value of 1.5 d and scale = 0 is a perfectly known delay.
    """
    bias, scatter, sig_med, far = [], [], [], []
    for j, sc in enumerate(scales):
        # signal-injected run: bias and scatter of the recovered amplitude
        r1 = delay_nuisance_trials(cfg, n_trial=n_trial, delay_error_scale=sc,
                                   seed0=seed0 + 1000 * j)
        bias.append(np.mean(r1["dchi_topo_hat_deg"]) - r1["dchi_topo_true_deg"])
        scatter.append(np.std(r1["dchi_topo_hat_deg"], ddof=1))
        sig_med.append(np.median(r1["significance"]))
        # null run: how often does the delay error alone fake a 3 sigma detection
        cfg0 = replace(cfg, anomaly_coefficient=0.0)
        r0 = delay_nuisance_trials(cfg0, n_trial=n_trial, delay_error_scale=sc,
                                   seed0=seed0 + 1000 * j + 500)
        far.append(float(np.mean(r0["significance"] > 3.0)))
    return {"scales": np.asarray(scales),
            "sigma_dt_days": np.asarray(scales) * cfg.system.worst_delay_err_days(),
            "bias_deg": np.asarray(bias),
            "scatter_deg": np.asarray(scatter),
            "median_significance": np.asarray(sig_med),
            "false_alarm_rate_3sigma": np.asarray(far)}


# ----------------------------------------------------------------------------
# The nuisance ladder
# ----------------------------------------------------------------------------


# Nuisance families follow the doubly imaged analysis exactly:
#   A  achromatic   -- constant in frequency, therefore degenerate with the signal
#   N  chromatic    -- carries a lambda^2 or ln(nu) signature, therefore fittable
#   C  complex      -- structural, breaks the functional form of the model itself
#
# Term keys and ladder order are carried over unchanged from the double-lens
# ladder, so that the two analyses can be read side by side:
#
#   N1  Faraday rotation, lambda^2              fitted per image, not a residual
#   N2  non-RM plasma dispersion                below the quantum, not modelled here
#   N3  Serkowski dust birefringence            below the quantum, not modelled here
#   A3  absolute polarization-angle calibration common to all images, cancels
#   A4  gravitational (Skrotskii) rotation      ~1e-7 deg, six orders below the quantum
#   A2  time-delay uncertainty                  the term this extension propagates in full
#   A1  intrinsic source PA variability         absorbed by chi_src(tau) if the cadence allows
#   C3  bandwidth and beam depolarization       enters as the envelope, not the phase
#   C1  Faraday complexity / multiple screens   external dispersion sigma_RM_i, fitted
#   C2  microlensing                            static per-image angle offsets of the
#                                               version-6.2 Stokes-map table (ordered
#                                               two-component source, sigma = 1 pc);
#                                               C2t the same for a tangled source with
#                                               p_obs/p_loc = 0.2, sigma = 1 pc.
#                                               Versions 5-6.1 used the withdrawn
#                                               reweighting amplitude 6.9e-3 here.
#
# The quad ladder switches on the terms this pipeline actually models, in the
# canonical order. N2, N3, A3 and A4 are listed for completeness and carry no
# configuration change: A3 cancels identically between images and A4 is negligible.

FAMILY_NAMES = {"A": "achromatic", "N": "chromatic", "C": "complex"}
FAMILY_COLORS = {"A": "#D55E00", "N": "#0072B2", "C": "#009E73"}

LADDER_ORDER = ["N1", "N2", "N3", "A3", "A4", "A2", "A1", "C3", "C1", "C2", "C2t"]


def _micro_static(family, sigma_pc=1.0, cache=CACHE_B1608):
    """Per-image static microlensing offsets (deg) at f_star = 0.2, 0.3 Msun,
    600 km/s from the version-6.2 Stokes-map table (micro_scenarios_v62.json);
    None if the table has not been built."""
    import json, os
    p = os.path.join(cache, "micro_scenarios_v62.json")
    if not os.path.exists(p):
        return None
    t = json.load(open(p))
    x = np.log(np.asarray(t["sigma_pc"], float))
    per = t["grid"][f"{family}|0.2|0.3|600.0"]
    return [float(np.exp(np.interp(np.log(sigma_pc), x, np.log(np.asarray(q["static_deg"], float)))))
            for q in per]


def _c2(family):
    s = _micro_static(family)
    if s is None:
        raise RuntimeError("run python run_stokes.py --stage table first (micro_scenarios_v62.json)")
    # static offsets: decorrelation time >> campaign; the legacy reweighting stays off
    return dict(use_microlensing=False, micro_pa_sigma_deg=s, micro_pa_tdec_days=1.0e9)

LADDER_TERMS = {
    "N1": ("Faraday rotation", dict()),
    "N2": ("plasma dispersion", dict()),
    "N3": ("dust birefringence", dict()),
    "A3": ("PA calibration", dict()),
    "A4": ("gravitational rotation", dict()),
    "A2": ("time-delay uncertainty", dict(use_delay_error=True)),
    "A1": ("source PA variability", dict(pa_drift_rate_deg_per_day=0.05)),
    "C3": ("bandwidth depolarization", dict(bandwidth_depol_frac=0.05)),
    "C1": ("Faraday complexity", dict(sigma_RM_image_rad_m2={"A": 7.0, "B": 3.0,
                                                             "C": 11.0, "D": 5.0})),
    "C2": ("microlensing, ordered 1 pc", "ordered_two"),
    "C2t": ("microlensing, tangled 1 pc", "tangled_thick"),
}


def ladder_configs():
    """Cumulative (label, family, overrides) triples in the canonical order."""
    over, out = {}, []
    for key in LADDER_ORDER:
        name, delta = LADDER_TERMS[key]
        if isinstance(delta, str):            # microlensing rungs: read the v6.2 table now
            delta = _c2(delta)
        over = dict(over, **delta)
        out.append((key, name, key[0], dict(over)))
    return out


def run_ladder(cfg: MockConfig, n_trial: int = 24, seed0: int = 310000) -> List[Dict]:
    """Switch the nuisances on cumulatively, in the canonical order, and record
    the damage to the recovered achromatic amplitude."""
    rows = []
    for j, (key, name, family, overrides) in enumerate(ladder_configs()):
        q, s = [], []
        for k in range(n_trial):
            c = replace(cfg, seed=seed0 + 1000 * j + k, **overrides)
            data = generate(c)
            _, _, RM_init, _ = rm_synthesis(data)
            f0 = fit_joint(data, "M0", RM_init=RM_init)
            f1 = fit_joint(data, "M1", winding=data.truth["winding"], RM_init=RM_init)
            q.append(f1.dchi_topo_deg)
            s.append(delta_chi2_significance(f0.chi2, f1.chi2, 1))
        q = np.asarray(q); s = np.asarray(s)
        rows.append({"key": key, "name": name, "family": family,
                     "label": f"{key}  {name}",
                     "dchi_topo_mean_deg": float(q.mean()),
                     "dchi_topo_std_deg": float(q.std(ddof=1)),
                     "bias_deg": float(q.mean() - cfg.anomaly_coefficient * CHI_QUANTUM_DEG),
                     "significance_median": float(np.median(s)),
                     "dchi_topo_samples": q})
    return rows


# ----------------------------------------------------------------------------
# Requirement scan
# ----------------------------------------------------------------------------


def requirement_scan(cfg: MockConfig,
                     sigma_pol_values: Sequence[float],
                     n_epoch_values: Sequence[int],
                     n_trial: int = 8,
                     seed0: int = 770000,
                     **nuisance_overrides) -> Dict[str, np.ndarray]:
    """Median detection significance over a (sigma_p, N_epoch) grid.

    sigma_pol_values are per-channel 1-sigma errors on the fractional
    polarisation p_L. The corresponding position-angle error is
    sigma_chi = 0.5 * sigma_p / p_L.
    """
    grid = np.zeros((len(sigma_pol_values), len(n_epoch_values)))
    for a, sp in enumerate(sigma_pol_values):
        for b, ne in enumerate(n_epoch_values):
            sig = []
            for k in range(n_trial):
                c = replace(cfg, sigma_pol_frac=sp, n_epochs=int(ne),
                            seed=seed0 + 10000 * a + 100 * b + k, **nuisance_overrides)
                data = generate(c)
                _, _, RM_init, _ = rm_synthesis(data)
                f0 = fit_joint(data, "M0", RM_init=RM_init)
                f1 = fit_joint(data, "M1", winding=data.truth["winding"], RM_init=RM_init)
                sig.append(delta_chi2_significance(f0.chi2, f1.chi2, 1))
            grid[a, b] = float(np.median(sig))
    return {"sigma_pol_frac": np.asarray(sigma_pol_values),
            "n_epochs": np.asarray(n_epoch_values),
            "significance": grid}


# ----------------------------------------------------------------------------
# What the published RM information is actually worth
# ----------------------------------------------------------------------------


def rm_knowledge_scan(cfg: MockConfig,
                      prior_widths: Sequence[float],
                      n_trial: int = 30,
                      seed0: int = 610000) -> Dict[str, np.ndarray]:
    """Cost of not having per-image RM measurements.

    `prior_widths` are Gaussian prior widths on RM_i in rad/m^2, centred on the
    true values. np.inf means the RM is a completely free parameter; a very small
    width is equivalent to fixing it at a perfectly measured value. The published
    B1608+656 information -- individual intrinsic RMs consistent with zero at
    +/-50 rad/m^2 (Browne, Patnaik et al. 2003) -- corresponds to a width of 50.

    The point of the scan is that broadband QU-fitting determines RM_i internally
    to a fraction of a rad/m^2, so a 50 rad/m^2 external prior is far weaker than
    the data and contributes essentially nothing. If the curve is flat, the
    missing measurement is not a blocker.
    """
    q_mean, q_std, sig_med, RM_err = [], [], [], []
    for j, w in enumerate(prior_widths):
        qs, ss, es = [], [], []
        for k in range(n_trial):
            c = replace(cfg, seed=seed0 + 1000 * j + k)
            data = generate(c)
            mu = data.truth["RM_rad_m2"]
            sd = None if not np.isfinite(w) else np.full(len(mu), max(w, 1e-6))
            _, _, RM_init, _ = rm_synthesis(data)
            f0 = fit_joint(data, "M0", RM_init=RM_init,
                           RM_prior_mu=mu if sd is not None else None, RM_prior_sigma=sd)
            f1 = fit_joint(data, "M1", winding=data.truth["winding"], RM_init=RM_init,
                           RM_prior_mu=mu if sd is not None else None, RM_prior_sigma=sd)
            qs.append(f1.dchi_topo_deg)
            ss.append(delta_chi2_significance(f0.chi2, f1.chi2, 1))
            es.append(np.mean(f1.get_err("RM")))
        q_mean.append(np.mean(qs)); q_std.append(np.std(qs, ddof=1))
        sig_med.append(np.median(ss)); RM_err.append(np.mean(es))
    return {"prior_width": np.asarray(prior_widths, dtype=float),
            "dchi_topo_mean_deg": np.asarray(q_mean),
            "dchi_topo_std_deg": np.asarray(q_std),
            "median_significance": np.asarray(sig_med),
            "RM_posterior_err": np.asarray(RM_err),
            "dchi_topo_true_deg": cfg.anomaly_coefficient * CHI_QUANTUM_DEG}


def delta_RM_scan(cfg: MockConfig,
                  scales: Sequence[float],
                  n_trial: int = 20,
                  bands_alt=None,
                  seed0: int = 640000) -> Dict[str, np.ndarray]:
    """Recovery of q as the differential Faraday screen is scaled up.

    scale = 1 corresponds to the RM draw allowed by the published bound. Larger
    scales test the regime where a strong lens-galaxy screen would be present.
    If `bands_alt` is given, the same scan is repeated on that band set, which is
    how the archival two-by-fifty-MHz VLA sampling is compared with modern
    wideband coverage: coarse lambda^2 sampling is where n*pi aliasing lives.
    """
    out = {}
    band_sets = {"wideband": cfg.bands}
    if bands_alt is not None:
        band_sets["archival"] = bands_alt
    for tag, bands in band_sets.items():
        q_mean, q_std, dRM = [], [], []
        for j, sc in enumerate(scales):
            RM_scaled = {k: sc * v for k, v in cfg.RM_image_rad_m2.items()}
            qs = []
            for k in range(n_trial):
                c = replace(cfg, bands=bands, RM_image_rad_m2=RM_scaled,
                            seed=seed0 + 1000 * j + k)
                data = generate(c)
                _, _, RM_init, _ = rm_synthesis(data)
                f1 = fit_joint(data, "M1", winding=data.truth["winding"], RM_init=RM_init)
                qs.append(f1.dchi_topo_deg)
            q_mean.append(np.mean(qs)); q_std.append(np.std(qs, ddof=1))
            vals = np.array(list(RM_scaled.values()))
            dRM.append(float(np.max(vals) - np.min(vals)))
        out[tag] = {"scales": np.asarray(scales),
                    "delta_RM_max": np.asarray(dRM),
                    "dchi_topo_mean_deg": np.asarray(q_mean),
                    "dchi_topo_std_deg": np.asarray(q_std)}
    out["dchi_topo_true_deg"] = cfg.anomaly_coefficient * CHI_QUANTUM_DEG
    return out
