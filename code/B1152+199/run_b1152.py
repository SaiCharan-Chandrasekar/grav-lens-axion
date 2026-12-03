"""
run_b1152.py
============

MASTER SCRIPT, stage 1 of the double-lens codebase (CLASS B1152+199).

USAGE
    python run_b1152.py              compute and plot (about 2 min on 2 cores)
    python run_b1152.py --plot-only  redraw the figures from caches/B1152+199/run_b1152_plot_cache.pkl

    The script has no __main__ guard: importing it reruns stage 1 and rewrites its outputs.

FIGURES (plots/supplemental_figures/B1152+199/, each as .png, 600 dpi, and .pdf; make_figures.figpath)
    B1152_fig05_estimator_validation  VALIDATION: kappa conversion, injected rotation, E6 definitions
    B1152_fig07_faraday_joint         built-in RM-angle correlation, joint-covariance posterior,
                                      scale-prior scan (section 5d)
    B1152_fig11_nuisance_ladder       A/N/C ladder (no A2 rung), unified Q,U-fit budget (C1 open, line
                                      fit only; C2 as a range), A1 against the delay. Panel (b) is drawn
                                      by make_figures.py from caches/B1152+199/budget_unified.json
                                      (run_budget.py)
OUTPUTS
    caches/B1152+199/run_b1152_plot_cache.pkl (inputs of the three figures),
    reports/B1152+199/results_b1152.json, and caches/common/inputs/b1152_six_epoch_inputs.npz (the
    fiducial six-epoch inputs read by the quantization test, code/common/run_degeneracy.py).

REPRODUCTION VERSUS VALIDATION
    Sections 4-5 reproduce the published numbers WITH the published conventions (modified von
    Mises kappa = 1/sigma^2, Theta_12 in the archival estimator, 1/68%-width weights). They are
    not used for inference. Section 5b tests the estimator by injecting a common rotation into
    the component angles and into the Stokes parameters before the contrasts are formed, and
    defines the signal estimator (matched kappa, Theta_1 and Theta_2 only, inverse-variance
    weights). Section 5c propagates only the unmodelled part of the Faraday variability. The
    fiducial six-epoch result of section 5c feeds every later stage.

REQUIREMENTS
    numpy, scipy, pandas, matplotlib, astropy; the modules of this folder and code/common.
RUNTIME / HARDWARE
    about 2 min on 2 cores of any laptop, < 3 GB memory.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from b1152_data import (BAND, FARADAY, BASU21, CHI_QUANTUM_DEG,
                        NUISANCE_AMPLITUDES)
from qu_fit import (FaradayComponent, synth_observation, fit_chi_line, fit_qu,
                    differential_angle_deg)
from nuisances_anc import (total_budget, LADDER_ORDER,
                           delay_regime, amplitude_of, budget_unified,
                           LADDER_N4_CLOSURE_DEG)
from basu_repro import (reproduce, comparison_rows, modified_von_mises,
                        wrap_orientation_deg)
from deshmukh_data import DESHMUKH_EPOCHS, PUBLISHED_COMBINED
from make_figures import (PUB_RC, figpath, fig_nuisance_ladder, fig_estimator_validation,
                          fig_faraday_joint)
from paths import CACHE_B1152, INPUTS, REPORTS_B1152

plt.rcParams.update(PUB_RC)


# ---------------------------------------------------------------------------------------
# Plot cache. Every figure call is recorded with its inputs and pickled at the end of the
# run, so that `python run_b1152.py --plot-only` redraws the figures without recomputing anything.
# ---------------------------------------------------------------------------------------
import pickle
PLOT_CACHE = os.path.join(CACHE_B1152, "run_b1152_plot_cache.pkl")
os.makedirs(os.path.dirname(PLOT_CACHE), exist_ok=True)
_PLOT_CALLS = []


def _plot(fn, *args, **kw):
    # output paths are recorded by file name only; make_figures.py writes them into the plots folder
    rec = tuple(os.path.basename(a) if isinstance(a, str) and a.endswith((".png", ".pdf")) else a for a in args)
    _PLOT_CALLS.append((fn.__name__, rec, kw))
    fn(*args, **kw)


if "--plot-only" in sys.argv:
    import make_figures as _pm
    _pm.main([5, 7, 11])
    print("[plot-only] figures redrawn from", PLOT_CACHE)
    sys.exit(0)
pd.set_option("display.width", 240)

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi
N_MC = 50000
log = {}


def sec(t):
    print("\n" + "=" * 100)
    print(t)
    print("=" * 100)


# =======================================================================================
sec("1.  FORWARD MODEL AND THE chi(lambda^2) LINE FIT   [figure 1]")
# =======================================================================================
lambda_sq = BAND.lambda_sq()
rng = np.random.default_rng(1)

comps_a = [FaradayComponent(FARADAY.p_frac_a, FARADAY.chi_a1_deg, FARADAY.RM_a, 1.5)]
comps_b = [FaradayComponent(FARADAY.p_frac_b, FARADAY.chi_b1_deg, FARADAY.RM_b, 3.0)]
sigma_qu_a = 0.06 * FARADAY.p_frac_a
sigma_qu_b = 0.06 * FARADAY.p_frac_b

obs_a = synth_observation(lambda_sq, comps_a, sigma_qu_a, rng)
obs_b = synth_observation(lambda_sq, comps_b, sigma_qu_b, rng)

fit_a = fit_chi_line(lambda_sq, obs_a["chi_deg"], obs_a["sigma_chi_deg"])
fit_b = fit_chi_line(lambda_sq, obs_b["chi_deg"], obs_b["sigma_chi_deg"])

rows = [
    {"image": "A", "RM_fit": fit_a.RM, "RM_err": fit_a.RM_err,
     "RM_published": FARADAY.RM_a, "chi_0_fit": fit_a.chi_0_deg,
     "chi_0_true": FARADAY.chi_a1_deg, "chi2_per_dof": fit_a.chi2 / fit_a.dof},
    {"image": "B", "RM_fit": fit_b.RM, "RM_err": fit_b.RM_err,
     "RM_published": FARADAY.RM_b, "chi_0_fit": fit_b.chi_0_deg,
     "chi_0_true": FARADAY.chi_b1_deg, "chi2_per_dof": fit_b.chi2 / fit_b.dof},
]
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print("\n   The wrap-aware grid-then-polish fitter recovers both published rotation")
print("   measures. Image B (RM = 517) winds through many aliases across L band, so the")
print("   grid stage is not optional -- a single-start gradient fit lands in the wrong one.")
log["line_fit"] = rows



# =======================================================================================
sec("2.  Q,U FITTING   [figure 2]")
# =======================================================================================
qu_a = fit_qu(lambda_sq, obs_a["q"], obs_a["u"], obs_a["sigma_qu"], n_components=1)
qu_b = fit_qu(lambda_sq, obs_b["q"], obs_b["u"], obs_b["sigma_qu"], n_components=1)
rows = [
    {"image": "A", "RM_qu": qu_a.RM_dominant, "RM_err": qu_a.RM_dominant_err,
     "chi_0_qu": qu_a.chi_0_deg, "chi2_per_dof": qu_a.chi2 / qu_a.dof},
    {"image": "B", "RM_qu": qu_b.RM_dominant, "RM_err": qu_b.RM_dominant_err,
     "chi_0_qu": qu_b.chi_0_deg, "chi2_per_dof": qu_b.chi2 / qu_b.dof},
]
print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print(f"\n   differential angle from the QU fit: "
      f"{differential_angle_deg(qu_a.chi_0_deg, qu_b.chi_0_deg):+.3f} deg")
print("   On a single-screen sightline the two fitters agree. Section 3 is where they do not.")
log["qu_fit"] = rows



# =======================================================================================
sec("3.  THE A/N/C NUISANCE LADDER   [figure 7]")
# =======================================================================================
CHI_TOPO_INJECTED = CHI_QUANTUM_DEG * 8.0 / 3.0      # a DFSZ-standard-sized signal

ladder_rows = []
running_components = list(comps_a)
running_achromatic = CHI_TOPO_INJECTED
rng_l = np.random.default_rng(4)

for key in LADDER_ORDER:
    spec = NUISANCE_AMPLITUDES[key]
    # the closure test keeps its revision-4 inputs (N4 rung: 8.07 deg -> RM shift 4.035 rad m^-2), so that
    # panel (a) of Fig. S3 and the C1 offset of Sec. II C (4.26 deg) are unchanged; the budget uses 8.19 deg
    amp = LADDER_N4_CLOSURE_DEG if key == "N4" else amplitude_of(key)
    if spec["family"] == "A":
        running_achromatic += amp * rng_l.normal() if amp > 0 else 0.0
    elif spec["family"] == "N":
        # chromatic terms perturb the RM slightly; the line fit absorbs them by design
        if amp > 0:
            running_components = [FaradayComponent(
                c.p_frac, c.chi_0_deg, c.RM + amp * 0.5, c.sigma_RM)
                for c in running_components]
    else:
        if key == "C1" and amp > 0:
            # a genuine second Faraday component: this is what breaks the line fit
            running_components = running_components + [FaradayComponent(
                0.45 * FARADAY.p_frac_a, FARADAY.chi_a2_deg, FARADAY.RM_a + 95.0, 6.0)]
        elif amp > 0:
            running_components = [FaradayComponent(
                c.p_frac * (1.0 + 0.05), c.chi_0_deg, c.RM, c.sigma_RM + 0.5)
                for c in running_components]

    # A FIXED noise realization at every rung. Redrawing the noise each time would add
    # ~0.4 deg of scatter to the curve, which would swamp the systematic departure the
    # figure exists to show. Holding the noise fixed isolates the BIAS, which is the
    # quantity under test; the noise level itself is in the error budget panel.
    # A FIXED noise realization at every rung, and a deliberately HIGH signal-to-noise
    # one. Redrawing the noise each rung would add ~0.4 deg of scatter and a fixed noisy
    # realization would add a constant ~0.8 deg offset, either of which would swamp the
    # systematic departure this figure exists to show. Suppressing the noise isolates the
    # BIAS, which is the quantity under test. The realistic noise level appears in the
    # error budget panel below, where it belongs.
    obs = synth_observation(lambda_sq, running_components, sigma_qu_a / 30.0,
                            np.random.default_rng(404),
                            chi_achromatic_deg=running_achromatic)
    lf = fit_chi_line(lambda_sq, obs["chi_deg"], obs["sigma_chi_deg"])
    qf = fit_qu(lambda_sq, obs["q"], obs["u"], obs["sigma_qu"],
                n_components=len(running_components))

    # Recovered achromatic offset = fitted intrinsic angle minus the true intrinsic angle.
    #
    # For the QU fit the reference component is identified by ROTATION MEASURE, not by
    # amplitude. With two components of comparable brightness, ordering by amplitude is
    # unstable -- a small noise fluctuation swaps which one is called "dominant" and the
    # reported angle jumps by the intrinsic angle difference, tens of degrees. RM is
    # measured to a fraction of a rad m^-2 here, so it identifies the component
    # unambiguously. This is the same argument that makes RM synthesis a component finder.
    rec_line = float(wrap_orientation_deg(lf.chi_0_deg - FARADAY.chi_a1_deg))
    ref = min(qf.components, key=lambda c: abs(c.RM - running_components[0].RM))
    rec_qu = float(wrap_orientation_deg(ref.chi_0_deg - FARADAY.chi_a1_deg))
    ladder_rows.append({"term": key, "family": spec["family"],
                        "injected_topo_deg": running_achromatic,
                        "recovered_line_deg": rec_line,
                        "recovered_qu_deg": rec_qu,
                        "line_error_deg": rec_line - running_achromatic,
                        "qu_error_deg": rec_qu - running_achromatic})

df_ladder = pd.DataFrame(ladder_rows)
print(df_ladder.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
print(f"\n   injected topological term = {CHI_TOPO_INJECTED:.4f} deg "
      f"(E/N = 8/3, the DFSZ standard value)")
print("   The line fit tracks the injection through the N and A families and departs when")
print("   C1 switches on, because a second Faraday component makes chi(lambda^2) nonlinear.")
print("   The QU fit is unbiased throughout. That is the methodological result of the")
print("   whole project: fit in Q,U, never in chi.")
log["ladder"] = ladder_rows

# Unified Q,U-fit budget (Dec 2026): C1 in no total, A1 averaged with its OU covariance, N4 from the
# adopted Faraday fit, C2 from the Stokes-map table. run_budget.py writes the same budget, verified, to
# caches/B1152+199/budget_unified.json, which make_figures.py uses for panel (b).
budget_u = budget_unified()
budget_rows = budget_u["rows_one_epoch"]
tb = total_budget()
print(f"\n   total budget (Q,U fit, one epoch) = {tb['total_deg']:.3f} deg = {tb['total_in_quanta']:.2f} quanta")
print(f"   achromatic floor = {tb['achromatic_floor_deg']:.3f} deg")
log["budget"] = {"rows": budget_rows, "total": tb, "totals_deg": budget_u["totals_deg"],
                 "A1_mean_deg": budget_u["A1_mean_deg"]}

regime_rows = []
for dt in np.logspace(-0.5, 3.5, 120):
    r = delay_regime(delta_t_days=float(dt))
    regime_rows.append(r)
print(f"\n   delay regime at B1152: {delay_regime()['regime']}")
log["delay_regime"] = delay_regime()

_plot(fig_nuisance_ladder, ladder_rows, budget_u, regime_rows,
                    figpath("ladder"))
print("\n[fig] B1152_fig11_nuisance_ladder (.png/.pdf)")


# =======================================================================================
sec("4.  REPRODUCTION OF BASU ET AL. (2021)   [figure 3]")
# =======================================================================================
repro = reproduce(n_mc=N_MC)
print(pd.DataFrame(comparison_rows(repro)).to_string(
    index=False, float_format=lambda v: f"{v:+.3f}"))
print(f"\n   median reproduces to {abs(repro['delta_median']):.3f} deg = "
      f"{abs(repro['delta_median'])/CHI_QUANTUM_DEG:.2f} quanta.")
print(f"   68% interval here +{repro['hi_68']:.2f}/-{repro['lo_68']:.2f}, published "
      f"+{BASU21.hi_68:.2f}/-{BASU21.lo_68:.2f}: the published asymmetry cannot come from")
print("   the stated modified von Mises method, which is symmetric by construction.")
log["basu_repro"] = {k: v for k, v in repro.items() if k not in ("samples", "parts")}



# =======================================================================================
sec("5.  REPRODUCTION OF DESHMUKH ET AL. (2026) fig. 4   [figure 4]")
# =======================================================================================
# Their appendix C, verbatim:
#     <Delta_theta> = arctan[ sum_n w_n sin(Delta_theta^(n)) / sum_n w_n cos(Delta_theta^(n)) ]
#     w_n = inverse of the 68% WIDTH of the PDF of Delta_theta^(n)
#     50,000 Monte-Carlo samples per epoch from a modified von Mises on [-pi/2, +pi/2].
# Note the PLAIN sin/cos, not the doubled-angle form used elsewhere in this package.

def weighted_directional_mean(draws, weights):
    a = np.asarray(draws) * DEG2RAD
    w = np.asarray(weights)[:, None]
    s = np.sum(w * np.sin(a), axis=0)
    c = np.sum(w * np.cos(a), axis=0)
    return RAD2DEG * np.arctan2(s, c)


def combine_epochs_mc(epochs, n_mc=N_MC, seed=5, e6_samples=None):
    """
    Deshmukh+26 Appendix C, one-shot joint combination over all epochs.

    CORRECTED (this revision): epoch 6 is the Basu et al. (2021) measurement, and Deshmukh
    et al. use its actual Monte-Carlo posterior -- their figure 4 shows it as the grey
    histogram -- not a von Mises rebuilt from its summary. When `e6_samples` is supplied
    it is used directly for epoch 6, weighted by the inverse of the PUBLISHED 68% width
    (3.90 + 1.80 = 5.70 deg), which is what Table 5 and section 4 quote. This input choice
    moves the 6-Epoch upper limit from 4.26 to 5.14 deg against a published 5.16.
    """
    rng_d = np.random.default_rng(seed)
    draws, w = [], []
    for e in epochs:
        if e.n == 6 and e6_samples is not None:
            draws.append(rng_d.permutation(e6_samples)[:n_mc])
        else:
            draws.append(modified_von_mises(e.delta_theta_deg, e.sigma_sym, n_mc, rng_d))
        w.append(1.0 / (abs(e.delta_theta_hi) + abs(e.delta_theta_lo)))
    draws = np.vstack(draws)
    return weighted_directional_mean(draws, np.array(w)), draws


E6_SAMPLES = repro["samples"]          # the corrected Basu posterior from section 4

results = {}
rows = []
for label, eps in [("5-Epochs", DESHMUKH_EPOCHS[:5]), ("6-Epochs", DESHMUKH_EPOCHS)]:
    comb, draws = combine_epochs_mc(eps, e6_samples=E6_SAMPLES)
    q = np.percentile(comb, [2.5, 16, 50, 84, 97.5])
    pub = PUBLISHED_COMBINED[label]
    results[label] = {"samples": comb, "median": q[2], "ul95": q[4], "lo95": q[0],
                      "hi_95": q[4] - q[2], "lo_95": q[2] - q[0]}
    rows.append({"dataset": label,
                 "median_repro": q[2], "median_pub": pub["median"],
                 "d_median": q[2] - pub["median"],
                 "UL95_repro": q[4], "UL95_pub": pub["upper_limit_95"],
                 "d_UL95": q[4] - pub["upper_limit_95"]})

print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
print("\n   With epoch 6 entered as the corrected Basu posterior, BOTH published upper")
print("   limits reproduce to a few hundredths of a degree. The residual is confined to the")
print("   LOWER side of the 6-Epochs interval (published -1.46, reconstructed ~-2.9), the")
print("   same lower-tail narrowing found in Basu+21. It matters for one claim: the")
print("   published 6-Epochs 95% interval excludes zero; the reconstructed one does not.")
log["deshmukh_reproduction"] = rows



# =======================================================================================
sec("5b. REPRODUCTION VERSUS VALIDATION OF THE SIGNAL ESTIMATOR   [figure 5]")
# =======================================================================================
# Sections 4 and 5 REPRODUCE the published numbers with the published conventions. They are
# not inference. This section tests the estimator itself by injecting a common rotation of
# image A into the component angles (and, separately, into the Stokes vector) BEFORE the
# contrasts are formed, and checks the conversion of quoted errors into von Mises kappa.
from estimator_validation import (conversion_table, component_injection, stokes_injection,
                                  epoch6_estimates, combine_validated, combination_response,
                                  half_width_68)
conv_rows = conversion_table()
print(pd.DataFrame(conv_rows)[["sigma_quoted", "width_published", "width_matched",
                               "ratio_published", "ratio_matched"]].to_string(
    index=False, float_format=lambda v: f"{v:.3f}"))
inj = component_injection()
for cv in ("published", "matched"):
    print(f"   component-level injection, {cv} kappa: slopes "
          + ", ".join(f"{k} {v:.3f}" for k, v in inj[cv]["slopes"].items()))
st_inj = stokes_injection()
print("   Stokes-level injection (two-component Q,U fits): slopes "
      + ", ".join(f"{k} {v:.3f}" for k, v in st_inj["slopes"].items())
      + f"; refits {st_inj.get('retries', 0)}")
e6v = epoch6_estimates()
for k in ("reproduction", "conversion", "validated"):
    sm = e6v[k]["summary"]
    print(f"   E6 {k:12s} median {sm['median']:+.2f}  68% half-width {sm['half68']:.2f}  "
          f"95% [{sm['lo95']:+.2f}, {sm['ul95']:+.2f}]")
t12 = e6v["theta_12_diagnostic"]
print(f"   Theta_12 diagnostic {t12['median']:+.2f} +/- {t12['half68']:.2f} deg "
      f"(z = {e6v['theta_12_z']:.2f}): consistent with zero, as a common rotation requires")
E6_VALID = e6v["validated"]["samples"]

vals5 = [e.delta_theta_deg for e in DESHMUKH_EPOCHS[:5]]
sigs5 = [e.sigma_sym for e in DESHMUKH_EPOCHS[:5]]
w_pub = [1.0 / (abs(e.delta_theta_hi) + abs(e.delta_theta_lo)) for e in DESHMUKH_EPOCHS]
resp_pub = combination_response(inj["published"]["slopes"]["published"], w_pub)
print(f"\n   response of the published 6-epoch combination to a common rotation: {resp_pub:.3f}"
      " (validated: 1 by construction)")
valid = {}
for label, e6s in (("5-Epochs", None), ("6-Epochs", E6_VALID)):
    c = combine_validated(vals5, sigs5, e6s)
    q = np.percentile(c, [2.5, 50, 97.5])
    valid[label] = {"samples": c, "median": float(q[1]), "lo95": float(q[0]), "ul95": float(q[2])}
    print(f"   validated, published errors  {label:9s} median {q[1]:+.2f}  95% [{q[0]:+.2f}, {q[2]:+.2f}]")
log["estimator_validation"] = {
    "conversion": conv_rows, "component_injection": inj,
    "stokes_injection": {k: v for k, v in st_inj.items()},
    "e6": {k: e6v[k]["summary"] for k in ("reproduction", "conversion", "validated")},
    "theta_12": t12, "theta_12_z": e6v["theta_12_z"],
    "response_published_6ep": resp_pub,
    "validated_no_faraday": {k: {a: b for a, b in v.items() if a != "samples"}
                             for k, v in valid.items()}}
_plot(fig_estimator_validation, conv_rows, inj, st_inj,
      {k: e6v[k]["samples"] for k in ("reproduction", "conversion", "validated")},
      e6v["theta_12_diagnostic"], figpath("estimator"))
print("\n[fig] B1152_fig05_estimator_validation (.png/.pdf)")


# =======================================================================================
sec("5c. TIME-VARIABLE FARADAY SCREEN: ABSORBED VERSUS UNMODELLED   [figure 6]")
# =======================================================================================
# Each epoch's RM synthesis fits that epoch's RM, so a REAL screen change is absorbed and
# adds nothing to the derotated angle. Only the unmodelled part (RM mis-estimation beyond the
# quoted error, s; excess angle scatter, w) leaks. faraday_screen.py separates them through
# the RM-angle covariance, per image (identification) and for the differential pair
# (Delta RM, Theta), which is what enters Theta.
from faraday_screen import (derotated_table, decompose, posterior_draws,
                            inflation_differential, inflation_from_draw, qu_demo)
from deshmukh_data import rm_variability
rmv = rm_variability()
ftab = derotated_table()
fdec = decompose()
for key in ("a", "b", "diff"):
    sm = fdec[key]["summary"]
    print(f"   {key:4s} tau {sm['tau']['median']:6.1f} [{sm['tau']['q16']:.1f},{sm['tau']['q84']:.1f}]"
          f"  s {sm['s']['median']:6.1f} [{sm['s']['q16']:.1f},{sm['s']['q84']:.1f}] rad/m^2"
          f"  w {sm['w']['median']:5.2f} deg   MLE {sm['mle']}   corr(angle,RM) {sm['corr_angle_RM']:+.3f}"
          f"  chi2_const angle {sm['chi2_const_angle']:.1f}/4, RM {sm['chi2_const_RM']:.1f}/4")
print(f"   corr(chi0_A, chi0_B) = {fdec['corr_chi0A_chi0B']:+.3f}: a common-mode component that"
      " cancels in Theta")
fdemo = qu_demo()
print(f"   RM-synthesis demonstration: real RM change -> angle slope {fdemo['real_change']['slope']:+.3f};"
      f" unmodelled second component -> slope {fdemo['unmodelled']['slope']:+.3f}"
      f" (pure RM-error leak {fdemo['leak_slope_expected']:+.3f}); injection slope "
      f"{fdemo['injection_slope']:.4f}")

N_POST, N_PER = 400, 1000
fdraw = posterior_draws(fdec, n=N_POST)
pools, infl_store = {"fiducial": [], "independent": []}, {"fiducial": [], "independent": []}
for k in range(N_POST):
    inf_d = inflation_differential(fdraw["s_diff"][k], fdraw["w_diff"][k])
    inf_i = inflation_from_draw(fdraw["s_a"][k], fdraw["w_a"][k], fdraw["s_b"][k], fdraw["w_b"][k])
    for name, inf in (("fiducial", inf_d), ("independent", inf_i)):
        pools[name].append(combine_validated(vals5, sigs5, E6_VALID, n=N_PER, seed=1000 + k,
                                             inflation_deg=inf))
        infl_store[name].append(inf)
mle = fdec["diff"]["summary"]["mle"]
inf_mle = inflation_differential(mle["s"], mle["w"])
rows_var, results_var = [], {}
for variant, inf_arr in (("validated, published errors", None),
                         ("fiducial", "fiducial"), ("MLE plug-in", "mle"),
                         ("independent images", "independent")):
    for label, use6 in (("5-Epochs", False), ("6-Epochs", True), ("6-Epochs-minus-E1", True)):
        vv, ss = (vals5[1:], sigs5[1:]) if label.endswith("E1") else (vals5, sigs5)
        e6s = E6_VALID if use6 else None
        if inf_arr in ("fiducial", "independent"):
            sl = slice(1, None) if label.endswith("E1") else slice(None)
            c = np.concatenate([combine_validated(vv, ss, e6s, n=N_PER, seed=1000 + k,
                                                  inflation_deg=infl_store[inf_arr][k][sl])
                                for k in range(N_POST)]) if (label != "6-Epochs") else \
                np.concatenate(pools[inf_arr])
        elif inf_arr == "mle":
            sl = slice(1, None) if label.endswith("E1") else slice(None)
            c = combine_validated(vv, ss, e6s, inflation_deg=inf_mle[sl])
        else:
            c = combine_validated(vv, ss, e6s)
        q = np.percentile(c, [2.5, 50, 97.5])
        rows_var.append({"variant": variant, "dataset": label, "median": float(q[1]),
                         "lo95_edge": float(q[0]), "UL95": float(q[2]),
                         "half68": half_width_68(c)})
        if variant == "fiducial":
            results_var[label] = {"samples": c, "median": q[1], "ul95": q[2], "lo95": q[0]}
        print(f"   {variant:28s} {label:18s} median {q[1]:+.2f}  95% [{q[0]:+.2f}, {q[2]:+.2f}]")
infl_fid = np.array(infl_store["fiducial"])
print(f"\n   fiducial per-epoch Theta inflation (posterior median): "
      f"{np.round(np.median(infl_fid, 0), 2)} deg; MLE {np.round(inf_mle, 2)} deg")
print("   Epoch 6 (2012, Mao+17 two-component Q,U fit) is not inflated: its RM-angle covariance"
      " is not published.")
log["faraday_variability"] = {
    "rm": rmv, "rows": rows_var,
    "decomposition": {k: {"summary": fdec[k]["summary"], "marginals": fdec[k]["marginals"],
                          "data": fdec[k]["data"]} for k in ("a", "b", "diff")},
    "corr_chi0A_chi0B": fdec["corr_chi0A_chi0B"], "corr_RMA_RMB": fdec["corr_RMA_RMB"],
    "inflation_fiducial_median": np.median(infl_fid, 0).tolist(),
    "inflation_fiducial_q16": np.percentile(infl_fid, 16, 0).tolist(),
    "inflation_fiducial_q84": np.percentile(infl_fid, 84, 0).tolist(),
    "inflation_mle": inf_mle.tolist(),
    "inflation_independent_median": np.median(np.array(infl_store["independent"]), 0).tolist(),
    "qu_demo": {k: ({a: b for a, b in v.items()} if isinstance(v, dict) else v)
                for k, v in fdemo.items()}}
FIDUCIAL = results_var["6-Epochs"]





# =======================================================================================
sec("5d. REVISION 4: CONVENTIONS, JOINT FARADAY COVARIANCE, MAGNITUDE LIMITS   [figures 13, 14]")
# =======================================================================================
# (i) The published error and concentration conventions are evaluated under every reading the
#     source text allows (convention_check.py) before any discrepancy is attributed.
# (ii) The RM-angle anticorrelation is compared with what the derotation of the quoted errors
#     alone produces; the published Delta Theta_n errors are checked to contain the derotation
#     term (no double counting); the common angle of the 2022 epochs is estimated from the joint
#     (Delta RM, Delta Theta) covariance and the result is repeated under seven priors on the
#     scales (faraday_joint.py).
# (iii) Upper limits are the 95th percentile of |Delta Theta| (upper_limits.py); the anomaly-ratio
#     bound is stated with the static achromatic nuisance b_max explicit.
from convention_check import check_basu, check_deshmukh
from faraday_joint import (check_quoted_errors, builtin_correlation, prior_scan,
                           joint_posterior_c, mixture_draws, combine_with_e6, PRIORS)
from upper_limits import magnitude_limit, en_bound

conv_basu, conv_desh = check_basu(), check_deshmukh()
for r in conv_basu:
    print(f"   Basu  kappa {r['kappa']:9s} w {r['weights']:15s} median {r['median']:+.2f}"
          f"  68% [{r['q16']:+.2f}, {r['q84']:+.2f}]  95% [{r['q2.5']:+.2f}, {r['q97.5']:+.2f}]  |.|95 {r['abs95']:.2f}")
for r in conv_desh:
    print(f"   Desh  {r['reading']:15s} {r['dataset']:18s} median {r['median']:+.2f} (pub {r['pub_median']:+.2f})"
          f"  97.5% {r['q97.5']:.2f} (pub UL {r['pub_UL95']:.2f})  |.|95 {r['abs95']:.2f}")

qerr = check_quoted_errors()
bcorr = builtin_correlation()
print(f"\n   published Delta Theta_n half-widths vs angle (+) derotation: max |diff| "
      f"{qerr['max_abs_diff_with_derotation']:.2f} deg (angle only: {qerr['max_abs_diff_angle_only']:.2f})")
for key in ("a", "b", "diff"):
    b0 = bcorr[key]["tau=0"]
    print(f"   corr(RM, Theta_0) {key:4s}: observed {bcorr[key]['observed']:+.3f}; quoted errors alone "
          f"expect {b0['expected_population']:+.3f} (5-epoch 90% [{b0['q05']:+.2f}, {b0['q95']:+.2f}], "
          f"P(<= obs) = {b0['p_le_observed']:.2f})")
pscan = prior_scan(E6_VALID)
for pr in PRIORS:
    r = pscan[pr]
    print(f"   {pr:28s} s {r['s']['median']:5.1f}  w {r['w']['median']:4.1f}  inflation {r['inflation_median_deg']:4.1f}"
          f"  six (joint) {r['six_joint']['median']:+.2f} [{r['six_joint']['lo95']:+.2f}, {r['six_joint']['UL95_signed']:+.2f}]"
          f"  |.|95 {r['six_joint']['abs95']:.2f}")
# likelihood ratio for s = 0 (all excess RM scatter a real, absorbed change)
_p = joint_posterior_c(PRIORS[0], "diff", 41)
_P = _p["_P"]
p_s0 = float(_P[:, 0, :].sum() / _P.sum())

# revision-4 fiducial: joint covariance, flat prior on the revision-3 grid (the widest)
post4 = joint_posterior_c(PRIORS[0], "diff", 41)
c4, v4 = mixture_draws(post4, "joint", n=200000, seed=3)
six4 = combine_with_e6(c4, v4, E6_VALID)
FIDUCIAL4 = {"samples": six4, **magnitude_limit(six4)}
print(f"\n   REVISION-4 FIDUCIAL (joint covariance, flat prior): six-epoch median {FIDUCIAL4['median']:+.2f},"
      f" 95% [{FIDUCIAL4['lo95']:+.2f}, {FIDUCIAL4['UL95_signed']:+.2f}], |Delta Theta| < {FIDUCIAL4['abs_UL']:.2f} (95%)")

# magnitude limits for every distribution in this analysis
desh_pub = {r["dataset"]: r for r in conv_desh if r["reading"] == "1/h^2 (rev. 3)"}
lim_sets = {"Basu+21 reproduction (published conventions)": repro["samples"],
            "Deshmukh+26 5-Epochs reproduction": results["5-Epochs"]["samples"],
            "Deshmukh+26 6-Epochs reproduction": results["6-Epochs"]["samples"],
            "E6 validated": E6_VALID,
            "six epochs, validated, quoted errors": valid["6-Epochs"]["samples"],
            "six epochs, revision-3 fiducial": FIDUCIAL["samples"],
            "six epochs, revision-4 fiducial": six4}
lim_rows = []
for name, x in lim_sets.items():
    m = magnitude_limit(x)
    lim_rows.append({"dataset": name, **m})
    print(f"   {name:46s} median {m['median']:+6.2f}  signed 97.5% {m['UL95_signed']:6.2f}"
          f"  |.| 95% {m['abs_UL']:6.2f}  coverage of the signed edge {m['coverage_of_signed_edge']:.3f}")
B_FLOORS = {"none (revisions 1-3)": 0.0, "A2 delay error": 0.0617}
en_rows = [{"b_max": k, "b_max_deg": b, "EN_bound": en_bound(FIDUCIAL4["abs_UL"], b)} for k, b in B_FLOORS.items()]
log["revision4"] = {
    "conventions": {"basu": conv_basu, "deshmukh": conv_desh},
    "quoted_errors": qerr, "builtin_correlation": bcorr, "posterior_mass_s_zero_cell": p_s0,
    "prior_scan": pscan, "fiducial4": {k: v for k, v in FIDUCIAL4.items() if k != "samples"},
    "c2022_joint_flat": magnitude_limit(c4), "limits": lim_rows, "en_rows": en_rows}
_plot(fig_faraday_joint, ftab, bcorr, pscan, PRIORS, figpath("faraday_joint"))
print("\n[fig] B1152_fig07_faraday_joint (.png/.pdf)")


# =======================================================================================
sec("6.  EXPORT FOR THE QUANTIZATION CODEBASE")
# =======================================================================================
# The degeneracy test (figure 13 of the quantization report) injects an achromatic offset
# into the fiducial six-epoch combination. It is computed in the separate quantization
# codebase from the inputs written here; nothing in this codebase depends on it.
INFL_MED = np.median(infl_fid, 0)
EXPORT_PATH = os.path.join(INPUTS, "b1152_six_epoch_inputs.npz")
os.makedirs(os.path.dirname(EXPORT_PATH), exist_ok=True)
np.savez_compressed(EXPORT_PATH,
                    values_2022_deg=np.array(vals5, float),
                    sigmas_2022_deg=np.array(sigs5, float),
                    e6_validated_samples_deg=np.asarray(E6_VALID, float),
                    inflation_fiducial_median_deg=np.asarray(INFL_MED, float),
                    fiducial_half68_deg=half_width_68(FIDUCIAL["samples"]),
                    fiducial_median_deg=float(FIDUCIAL["median"]),
                    fiducial_rev4_median_deg=float(FIDUCIAL4["median"]),
                    fiducial_rev4_abs95_deg=float(FIDUCIAL4["abs_UL"]),
                    fiducial_rev4_half68_deg=float(FIDUCIAL4["half68"]))
log["export_quantization"] = {"path": "caches/common/inputs/b1152_six_epoch_inputs.npz",
                              "fiducial_median_deg": float(FIDUCIAL["median"]),
                              "fiducial_half68_deg": half_width_68(FIDUCIAL["samples"])}
print("   wrote caches/common/inputs/b1152_six_epoch_inputs.npz")
print(f"   fiducial six-epoch median {float(FIDUCIAL['median']):+.3f} deg, "
      f"68% half-width {half_width_68(FIDUCIAL['samples']):.3f} deg")


# =======================================================================================
with open(PLOT_CACHE, "wb") as _fh:
    pickle.dump(_PLOT_CALLS, _fh)
os.makedirs(REPORTS_B1152, exist_ok=True)
with open(os.path.join(REPORTS_B1152, "results_b1152.json"), "w") as fh:
    json.dump(log, fh, indent=2, default=str)

sec("DONE -- figures B1152_fig05, fig07, fig11 (.png and .pdf); reports/B1152+199/results_b1152.json; "
    "caches/common/inputs/b1152_six_epoch_inputs.npz")
