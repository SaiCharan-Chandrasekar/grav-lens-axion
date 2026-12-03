"""
estimator_validation.py
=======================

Separates REPRODUCTION of the published estimator from VALIDATION of a signal estimator
for the topological rotation, for the archival epoch of CLASS B1152+199 (Mao et al. 2017
component angles, analysed by Basu et al. 2021).

USAGE
    from estimator_validation import (kappa_published, kappa_matched, conversion_table,
                                      component_injection, stokes_injection, epoch6_estimates)
    python estimator_validation.py          prints every table below (about 2 min)

REQUIREMENTS
    numpy, scipy; b1152_data.py, basu_repro.py, qu_fit.py (Stokes-level test only).

RUNTIME
    component-level tests and conversion table: ~20 s on one core.
    Stokes-level injection (two-component Q,U fits, 7 rotations x 4 noise draws x 2 images):
    ~1-2 min on one core.

THE TWO ISSUES
--------------
1. Theta_12 = (chi_A1 - chi_A2) - (chi_B1 - chi_B2) = Theta_1 - Theta_2 CANCELS any rotation
   common to both components of an image. A topological rotation is exactly such a rotation
   (every photon from image A crosses the same loop), so Theta_12 has zero response to the
   signal. Basu et al. average {Theta_1, Theta_2, Theta_12} with weights 1/dispersion, so their
   estimator responds to a true rotation with slope w(1,2)/w(1,2,12) < 1. Theta_12 is retained
   here only as a CONSISTENCY DIAGNOSTIC (it should be consistent with zero under any common
   rotation); the signal estimator combines Theta_1 and Theta_2 only, with inverse-variance
   weights.

2. The modified von Mises PDF used by Basu et al. (arXiv:2007.01440 Eq. 6) is
   p(theta) ~ exp[kappa cos 2(theta - mu)], with "the concentration parameter given by the
   inverse square of the respective error ... expressed in radians", kappa = 1/sigma^2.
   For small deviations cos 2x ~ 1 - 2x^2, so p ~ exp(-2 kappa x^2): the draws have standard
   deviation 1/(2 sqrt(kappa)) = sigma/2. Every input is therefore drawn with HALF its quoted
   error. Deshmukh et al. (2026, App. C) follow the same prescription. The matched
   concentration solves P(|theta - mu| < sigma) = 0.6827 exactly (kappa ~ 1/(4 sigma^2) for
   small sigma). The published convention is kept ONLY to reproduce the published numbers.

OUTPUT DEFINITIONS
    'reproduction'  published convention (kappa = 1/sigma^2) + published estimator
    'conversion'    matched kappa + published estimator (isolates issue 2)
    'validated'     matched kappa + signal estimator Theta_1, Theta_2 (fiducial for this work)

MULTI-EPOCH
    combine_validated() combines the 2022 Theta_n (matched kappa, optional Faraday inflation)
    with the validated epoch-6 samples using inverse-variance weights; this is the fiducial
    six-epoch result. The published Deshmukh+26 combination (kappa = 1/sigma^2, weights
    1/68%-width, Basu epoch-6 posterior) is reproduced in run_b1152.py and is not used for
    inference.
"""

from typing import Dict, Sequence
import numpy as np
from scipy import stats, optimize, special

from b1152_data import FARADAY
from basu_repro import weighted_directional_mean_deg

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi
ONE_SIGMA = float(special.erf(1.0 / np.sqrt(2.0)))          # 0.682689


# ---------------------------------------------------------------------------------------
# Concentration parameter: published convention vs matched
# ---------------------------------------------------------------------------------------

def kappa_published(sigma_deg: float) -> float:
    """Basu+21 / Deshmukh+26: kappa = 1/sigma^2 (sigma in radians). Draw width = sigma/2."""
    return 1.0 / (sigma_deg * DEG2RAD) ** 2


def kappa_matched(sigma_deg: float) -> float:
    """Exact: the orientation theta = psi/2 has 68.27% of its mass within +-sigma."""
    s2 = 2.0 * sigma_deg * DEG2RAD                      # half-width in the doubled angle

    def f(log_k):
        k = np.exp(log_k)
        return stats.vonmises.cdf(s2, k) - stats.vonmises.cdf(-s2, k) - ONE_SIGMA
    return float(np.exp(optimize.brentq(f, -12.0, 25.0)))


def draw_orientation(mu_deg: float, sigma_deg: float, n: int, rng: np.random.Generator,
                     convention: str = "matched") -> np.ndarray:
    """Modified von Mises draw on [-90, 90) about mu, with the chosen kappa convention."""
    k = kappa_published(sigma_deg) if convention == "published" else kappa_matched(sigma_deg)
    return 0.5 * rng.vonmises(2.0 * mu_deg * DEG2RAD, k, n) * RAD2DEG


def half_width_68(x: np.ndarray) -> float:
    return float(0.5 * np.subtract(*np.percentile(x, [84.134, 15.866])))


def conversion_table(sigmas: Sequence[float] = (1.0, 4.0, 10.0, 20.0, 3.58, 9.76, 4.68,
                                                9.79, 6.82), n: int = 200000,
                     seed: int = 21) -> list:
    """Realized 68% half-width of the draws against the quoted sigma, both conventions."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in sigmas:
        rp = half_width_68(draw_orientation(0.0, s, n, rng, "published"))
        rm = half_width_68(draw_orientation(0.0, s, n, rng, "matched"))
        rows.append({"sigma_quoted": s, "kappa_published": kappa_published(s),
                     "kappa_matched": kappa_matched(s), "width_published": rp,
                     "width_matched": rm, "ratio_published": rp / s, "ratio_matched": rm / s})
    return rows


# ---------------------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------------------

def component_draws(n: int, rng: np.random.Generator, convention: str,
                    delta_deg: float = 0.0) -> Dict[str, np.ndarray]:
    """Mao+17 component angles; a common differential rotation delta is added to image A."""
    f = FARADAY
    return {"A1": draw_orientation(f.chi_a1_deg + delta_deg, f.chi_a1_err, n, rng, convention),
            "A2": draw_orientation(f.chi_a2_deg + delta_deg, f.chi_a2_err, n, rng, convention),
            "B1": draw_orientation(f.chi_b1_deg, f.chi_b1_err, n, rng, convention),
            "B2": draw_orientation(f.chi_b2_deg, f.chi_b2_err, n, rng, convention)}


def contrasts(d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    t1 = d["A1"] - d["B1"]
    t2 = d["A2"] - d["B2"]
    return {"theta_1": t1, "theta_2": t2, "theta_12": t1 - t2}


def estimator_published(c: Dict[str, np.ndarray]) -> np.ndarray:
    """Basu+21: directional mean of {Theta_1, Theta_2, Theta_12}, weights 1/dispersion."""
    vals = [c["theta_1"], c["theta_2"], c["theta_12"]]
    w = np.array([1.0 / half_width_68(v) for v in vals])
    return weighted_directional_mean_deg(np.vstack(vals), w)


def estimator_signal(c: Dict[str, np.ndarray]) -> np.ndarray:
    """This work: directional mean of {Theta_1, Theta_2}, inverse-variance weights."""
    vals = [c["theta_1"], c["theta_2"]]
    w = np.array([1.0 / half_width_68(v) ** 2 for v in vals])
    return weighted_directional_mean_deg(np.vstack(vals), w)


def summarize(x: np.ndarray) -> Dict[str, float]:
    q = np.percentile(x, [2.5, 15.866, 50.0, 84.134, 97.5])
    return {"median": float(q[2]), "lo68": float(q[1]), "hi68": float(q[3]),
            "lo95": float(q[0]), "ul95": float(q[4]), "half68": float(0.5 * (q[3] - q[1]))}


# ---------------------------------------------------------------------------------------
# Injection at the component-angle level
# ---------------------------------------------------------------------------------------

def component_injection(deltas: Sequence[float] = (-15, -10, -5, 0, 5, 10, 15),
                        n: int = 100000, seed: int = 31) -> Dict:
    """
    Add a common rotation delta to both image-A components BEFORE forming the contrasts.
    Common random numbers (same seed for every delta) isolate the response.
    Returns, per convention, the median of each quantity against delta and the fitted slope.
    """
    out = {"deltas": list(map(float, deltas))}
    for conv in ("published", "matched"):
        rows = {k: [] for k in ("theta_1", "theta_2", "theta_12", "published", "signal")}
        for dl in deltas:
            rng = np.random.default_rng(seed)
            c = contrasts(component_draws(n, rng, conv, dl))
            for k in ("theta_1", "theta_2", "theta_12"):
                rows[k].append(float(np.median(c[k])))
            rows["published"].append(float(np.median(estimator_published(c))))
            rows["signal"].append(float(np.median(estimator_signal(c))))
        slopes = {k: float(np.polyfit(deltas, v, 1)[0]) for k, v in rows.items()}
        out[conv] = {"medians": rows, "slopes": slopes}
    return out


# ---------------------------------------------------------------------------------------
# Injection at the Stokes level (forward model + two-component Q,U fit per image)
# ---------------------------------------------------------------------------------------

# Component rotation measures are not tabulated in the material available here; the values
# below are ASSUMED, separated by more than the RM resolution of the 1-8 GHz band
# (2 sqrt(3)/Delta lambda^2 ~ 40 rad m^-2), so that the two components are separable.
STOKES_COMPONENTS = {
    "A": [(FARADAY.chi_a1_deg, 9.7), (FARADAY.chi_a2_deg, 75.0)],
    "B": [(FARADAY.chi_b1_deg, 517.0), (FARADAY.chi_b2_deg, 440.0)],
}


def stokes_injection(deltas: Sequence[float] = (-15, -10, -5, 0, 5, 10, 15),
                     n_real: int = 4, snr: float = 40.0, seed: int = 41) -> Dict:
    """
    Rotate the Stokes vector of image A by 2 delta (model_qu's achromatic term), fit each
    image with two Faraday components, identify components by RM, form the contrasts.
    """
    from qu_fit import FaradayComponent, synth_observation, fit_qu
    from b1152_data import BAND
    lam2 = BAND.lambda_sq()
    rng = np.random.default_rng(seed)
    res = {k: [] for k in ("delta", "theta_1", "theta_2", "theta_12")}
    for dl in deltas:
        for _ in range(n_real):
            angles = {}
            for img in ("A", "B"):
                comps = [FaradayComponent(0.5, chi, rm, 0.0) for chi, rm in STOKES_COMPONENTS[img]]
                inj = dl if img == "A" else 0.0
                obs = synth_observation(lam2, comps, 1.0 / snr, rng, chi_achromatic_deg=inj)
                seeds_rm = [rm for _, rm in STOKES_COMPONENTS[img]]
                # A fit is accepted when each seed RM has a fitted component within
                # 15 rad m^-2 and chi2/dof < 1.5; otherwise it is retried with new
                # restart seeds (up to 4 attempts). Retries are counted and reported.
                for attempt in range(4):
                    fit = fit_qu(lam2, obs["q"], obs["u"], obs["sigma_qu"], n_components=2,
                                 RM_seeds=seeds_rm, n_restarts=8, seed=11 + 97 * attempt)
                    ok = (fit.chi2 / fit.dof < 1.5 and
                          all(min(abs(c.RM - r) for c in fit.components) < 15.0
                              for r in seeds_rm) and
                          abs(fit.components[0].RM - fit.components[1].RM) > 15.0)
                    if ok:
                        break
                    res.setdefault("retries", 0)
                    res["retries"] += 1
                for j, (_, rm_true) in enumerate(STOKES_COMPONENTS[img]):
                    best = min(fit.components, key=lambda c: abs(c.RM - rm_true))
                    angles[f"{img}{j + 1}"] = best.chi_0_deg
            wrap = lambda x: (x + 90.0) % 180.0 - 90.0
            t1 = wrap(angles["A1"] - angles["B1"]); t2 = wrap(angles["A2"] - angles["B2"])
            res["delta"].append(float(dl)); res["theta_1"].append(float(t1))
            res["theta_2"].append(float(t2)); res["theta_12"].append(float(wrap(t1 - t2)))
    d = np.array(res["delta"])
    res["slopes"] = {k: float(np.polyfit(d, np.array(res[k]), 1)[0])
                     for k in ("theta_1", "theta_2", "theta_12")}
    return res


# ---------------------------------------------------------------------------------------
# Epoch 6 under the three definitions
# ---------------------------------------------------------------------------------------

def epoch6_estimates(n: int = 200000, seed: int = 3) -> Dict:
    out = {}
    for label, conv, est in (("reproduction", "published", estimator_published),
                             ("conversion", "matched", estimator_published),
                             ("validated", "matched", estimator_signal)):
        rng = np.random.default_rng(seed)
        c = contrasts(component_draws(n, rng, conv))
        s = est(c)
        out[label] = {"summary": summarize(s), "samples": s}
        if label == "validated":
            out["theta_12_diagnostic"] = summarize(c["theta_12"])
            out["theta_1"] = summarize(c["theta_1"])
            out["theta_2"] = summarize(c["theta_2"])
    t12 = out["theta_12_diagnostic"]
    out["theta_12_z"] = t12["median"] / t12["half68"]
    return out


# ---------------------------------------------------------------------------------------
# Multi-epoch combination: published (reproduction) vs validated (signal estimator)
# ---------------------------------------------------------------------------------------

def orientation_mean_deg(draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted circular mean of orientations (doubled angle), rows = epochs."""
    a = 2.0 * np.asarray(draws) * DEG2RAD
    w = np.asarray(weights, dtype=float)[:, None]
    return 0.5 * RAD2DEG * np.arctan2(np.sum(w * np.sin(a), 0), np.sum(w * np.cos(a), 0))


def combine_validated(values_deg: Sequence[float], sigmas_deg: Sequence[float],
                      e6_samples: np.ndarray = None, n: int = 50000, seed: int = 5,
                      inflation_deg: Sequence[float] = None) -> np.ndarray:
    """
    Signal-estimator combination of per-epoch Theta_n.

    Each 2022 epoch is drawn from a modified von Mises with the MATCHED concentration (68.27%
    of draws within +-sigma_n, sigma_n optionally inflated in quadrature); epoch 6, when given,
    enters as its validated posterior samples. Weights are inverse variance, 1/sigma_n^2, with
    sigma_6 = 68% half-width of the epoch-6 samples. Every input responds to a common rotation
    with unit slope and the weights are normalized, so the combination does too.
    """
    rng = np.random.default_rng(seed)
    sig = np.asarray(sigmas_deg, float)
    if inflation_deg is not None:
        sig = np.hypot(sig, np.asarray(inflation_deg, float))
    draws = [draw_orientation(v, s, n, rng, "matched") for v, s in zip(values_deg, sig)]
    w = list(1.0 / sig ** 2)
    if e6_samples is not None:
        draws.append(rng.permutation(np.asarray(e6_samples))[:n])
        w.append(1.0 / half_width_68(np.asarray(e6_samples)) ** 2)
    return orientation_mean_deg(np.vstack(draws), np.array(w))


def combination_response(e6_slope: float, weights: Sequence[float]) -> float:
    """Slope of a normalized weighted combination when epoch 6 (last) responds with e6_slope."""
    w = np.asarray(weights, float)
    return float((w[:-1].sum() + e6_slope * w[-1]) / w.sum())


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 200)
    print("CONVERSION: quoted sigma vs realized 68% half-width of the draws")
    print(pd.DataFrame(conversion_table()).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    inj = component_injection()
    for conv in ("published", "matched"):
        print(f"\nCOMPONENT INJECTION, {conv} kappa: slopes", {k: round(v, 3) for k, v in inj[conv]["slopes"].items()})
    e6 = epoch6_estimates()
    for k in ("reproduction", "conversion", "validated"):
        print(k, {a: round(b, 2) for a, b in e6[k]["summary"].items()})
    print("Theta_12 diagnostic", {a: round(b, 2) for a, b in e6["theta_12_diagnostic"].items()},
          "z =", round(e6["theta_12_z"], 2))
    st = stokes_injection()
    print("STOKES INJECTION slopes", {k: round(v, 3) for k, v in st["slopes"].items()})
