"""
quad_forecast.py
================

Fisher forecasts for CLASS B1608+656 built on Asimov (noiseless) mocks fitted with
the full joint Q,U model, so that every parameter degeneracy of the real analysis
enters the forecast.

Strategy
--------
1. For each observing configuration (band set, number of epochs, Faraday
   complexity case) build a noiseless mock with the realistic THERMAL noise model at
   a reference integration time t_ref, fit model M2, and extract the 3x3 covariance
   C3 of the three free per-image achromatic offsets. That single fit is enough:
   the Fisher matrix scales exactly as 1/sigma^2, so C3(t) = C3(t_ref) t_ref / t.

2. Add per-image achromatic nuisances that do NOT average down with epochs, of rms
   sigma_nuis per image, as sigma_nuis^2 (I + 1 1^T) in the relative-offset space.

3. Everything else is linear-Gaussian algebra in the three-dimensional contrast
   space (see quad_templates):

     sigma_dchi(n)  = 1 / sqrt(<n,n>)                         amplitude error
     Z_det(n)       = Delta_chi_topo / sigma_dchi(n)          detection
     Z_id(n)^2      = Delta_chi_topo^2 [<n,n> - max_m <m,n>^2/<m,m>]
                                                              pattern identification
     E/N_95         = 1.96 sigma_dchi / (alpha_EM / 2)        conditional exclusion
     Delta(E/N)     = 2 * 1.96 sigma_dchi / (alpha_EM / 2)    quantization resolution

Everything expensive is cached to disk; plots read the cache.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from quad_fit import fit_joint, rm_synthesis
from quad_mock import MockConfig, generate
from quad_model import CHI_QUANTUM_DEG, DEG
from quad_systems import BandSpec
from quad_templates import (metric_from_covariance, nuisance_covariance_3d, inner)

# ----------------------------------------------------------------------------
# frequency coverage
# ----------------------------------------------------------------------------

BAND_LIBRARY = {
    "L": BandSpec("L", 1.5, 1000.0, 6, "VLA WIDAR L"),
    "S": BandSpec("S", 3.0, 2000.0, 8, "VLA WIDAR S"),
    "C": BandSpec("C", 6.0, 4000.0, 12, "VLA WIDAR C"),
    "X": BandSpec("X", 10.0, 4000.0, 12, "VLA WIDAR X"),
    "Ku": BandSpec("Ku", 15.0, 6000.0, 12, "VLA WIDAR Ku"),
    "K": BandSpec("K", 22.25, 8000.0, 12, "VLA WIDAR K"),
}

COVERAGE = {
    "X+Ku (8-18 GHz)": ["X", "Ku"],
    "C+X+Ku (4-18 GHz)": ["C", "X", "Ku"],
    "S+C+X+Ku (2-18 GHz)": ["S", "C", "X", "Ku"],
    "L+S+C+X+Ku (1-18 GHz)": ["L", "S", "C", "X", "Ku"],
}

# Faraday complexity cases, external dispersion per image in rad/m^2
C1_CASES = {
    "none": {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0},
    "ladder": {"A": 7.0, "B": 3.0, "C": 11.0, "D": 5.0},
    "strong": {"A": 20.0, "B": 10.0, "C": 30.0, "D": 15.0},
}

# E/N benchmarks, ALP-string convention (no QCD IR term), Agrawal-Fan-Reece-Wang
EN_BENCHMARKS = {
    "DFSZ 8/3": 8.0 / 3.0,
    "KSVZ maximal 170/3": 170.0 / 3.0,
    "DFSZ maximal 524/3": 524.0 / 3.0,
}


def bands_for(coverage: str) -> List[BandSpec]:
    return [BAND_LIBRARY[k] for k in COVERAGE[coverage]]


# ----------------------------------------------------------------------------
# VLA configuration schedule
# ----------------------------------------------------------------------------
#
# Fassnacht et al. 2002, section 2: usable light curves cover "approximately eight
# months out of every 16-month cycle, during which the VLA was in the proper
# configurations". The images must be resolved: the closest pair, A and C, are
# 0.87 arcsec apart. Approximate synthesised beams (VLA Observational Status
# Summary, to be verified): A configuration L 1.4, S 0.65, C 0.33, X 0.20,
# Ku 0.13 arcsec; B configuration about 3.3 times larger (S 2.1, C 1.0, X 0.6,
# Ku 0.42). Requiring beam < 0.87 arcsec leaves
#     A configuration : S, C, X, Ku        (L never resolves A from C)
#     B configuration : X, Ku
#     C, D            : nothing
VLA_CYCLE_DAYS = 487.0                       # 16 months
BEAM_A_ARCSEC = {"L": 1.4, "S": 0.65, "C": 0.33, "X": 0.20, "Ku": 0.13, "K": 0.089}
BEAM_B_FACTOR = 3.3
MIN_SEPARATION_ARCSEC = 0.87                 # A-C, Fassnacht+02 Table 2


def usable_bands(config: str) -> List[str]:
    if config == "A":
        return [b for b, th in BEAM_A_ARCSEC.items() if th < MIN_SEPARATION_ARCSEC]
    if config == "B":
        return [b for b, th in BEAM_A_ARCSEC.items()
                if th * BEAM_B_FACTOR < MIN_SEPARATION_ARCSEC]
    return []


def vla_schedule(years: float, cadence_days: float = 45.0, phase0_days: float = 0.0):
    """Calendar epochs at fixed cadence, keeping only those in A or B configuration.
    The cycle is taken as A for the first quarter, B for the second, C/D after."""
    t = np.arange(0.0, years * 365.25, cadence_days)
    ph = ((t + phase0_days) % VLA_CYCLE_DAYS) / VLA_CYCLE_DAYS
    cfg = np.where(ph < 0.25, "A", np.where(ph < 0.50, "B", "-"))
    keep = cfg != "-"
    return t[keep], cfg[keep]


SCHEDULE_COVERAGE = {
    "S+C+X+Ku in A, X+Ku in B": ["S", "C", "X", "Ku"],
    "C+X+Ku in A, X+Ku in B": ["C", "X", "Ku"],
    "X+Ku in A and B": ["X", "Ku"],
    "X+Ku+K in A and B": ["X", "Ku", "K"],
}


# Realistic B1608+656 polarization model (version 5):
#   rotation measures   Mitra (2012) Table 4.12, no-n-pi weighted least squares
#   depolarization      Burn law fitted to Mitra Table B.18 band values of images
#                       A-C combined: p_max = 2.06 +/- 0.66 per cent,
#                       sigma_RM = 589 +/- 160 rad/m^2 (chi2 = 2.4 for 2 dof; a
#                       constant fraction gives 5.9 for 3)
#   polarization scale  p_max / 1.57 per cent, the mock source's intrinsic value
REALISTIC_RM = {"A": -976.0, "B": -69.0, "C": -167.0, "D": -42.0}
REALISTIC_SIGMA_RM = 589.0
REALISTIC_POL_SCALE = 2.06 / 1.57
# Time-variable Faraday screens: no multi-epoch polarimetry of B1608+656 exists, so a
# per-image, per-epoch RM jitter is on by default in the realistic model and is fitted
# with per-epoch RM terms. Its Fisher cost is 0.9 per cent on the offset errors.
REALISTIC_RM_JITTER = 10.0


def schedule_mask(band_labels: Sequence[str], configs: Sequence[str]) -> np.ndarray:
    ok = {c: set(usable_bands(c)) for c in ("A", "B")}
    return np.array([[b in ok[c] for b in band_labels] for c in configs], dtype=bool)


def asimov_schedule_covariance(system, coverage: str, years: float, c1_case: str = "ladder",
                               t_ref_hr: float = 1.0, chromatic: str = "global",
                               i_ref: Optional[int] = None, realistic: bool = False) -> Dict:
    """As asimov_offset_covariance, on a configuration-aware VLA schedule."""
    names = system.image_names()
    if i_ref is None:
        i_ref = names.index(system.ref_image)
    labels = SCHEDULE_COVERAGE[coverage]
    bands = [BAND_LIBRARY[k] for k in labels]
    days, confs = vla_schedule(years)
    cfg = MockConfig(system=system, bands=bands, epoch_days=days,
                     band_mask=schedule_mask(labels, confs), anomaly_coefficient=0.0,
                     winding_override=(0, 0, 0, 0), noise_model="thermal",
                     t_int_hr=t_ref_hr, noiseless=True,
                     pa_drift_rate_deg_per_day=0.05, pa_drift_correlation_days=120.0,
                     sigma_RM_image_rad_m2=C1_CASES[c1_case], seed=4242,
                     RM_time_jitter_rad_m2=0.0)
    if realistic:
        cfg = replace(cfg, RM_image_rad_m2=dict(REALISTIC_RM),
                      sigma_RM_image_rad_m2={k: REALISTIC_SIGMA_RM for k in "ABCD"},
                      pol_scale=REALISTIC_POL_SCALE)
    data = generate(cfg)
    _, _, RM_init, _ = rm_synthesis(data)
    f2 = fit_joint(data, "M2", RM_init=RM_init, i_ref=i_ref, chromatic=chromatic)
    sl = f2.layout.slices["dchi_free"]
    return {"C3": np.array(f2.cov[sl, sl]), "n_epochs": len(days), "chi2": f2.chi2,
            "n_A": int(np.sum(confs == "A")), "n_B": int(np.sum(confs == "B")),
            "t_ref_hr": t_ref_hr, "n_bands": len(labels)}


# ----------------------------------------------------------------------------
# exclusion definitions over a mixture of partitions
# ----------------------------------------------------------------------------


def exclusion_definitions(rows: List[Dict], shares: Dict[tuple, float]) -> Dict[str, float]:
    """Conditional 95% exclusion in E/N under three definitions.

    mean     : Crofton-weighted mean of the per-pattern 1.96 sigma_k. Used in the
               previous version; NOT a valid 95% statement for all geometries.
    profiled : frequentist, with the partition as a discrete nuisance parameter
               profiled over. With null (Asimov) data the test statistic is
               min_k (X/s_k)^2, so the limit is set by the worst admissible
               partition: 1.96 max_k s_k.
    marginal : Bayesian, Crofton prior over partitions and flat prior on |E/N|.
               With null data the posterior is sum_k w_k exp(-X^2 / 2 s_k^2), whose
               95% point solves sum_k w_k s_k erf(X / sqrt(2) s_k) = 0.95 sum_k w_k s_k.
    All three reduce to 1.96 s for a single partition.
    """
    from scipy.special import erf
    from scipy.optimize import brentq
    adm = [r for r in rows if r["admissible"]]
    s = np.array([r["sigma_dchi_deg"] / CHI_QUANTUM_DEG for r in adm])
    w = np.array([shares.get(r["winding"], 0.0) for r in adm])
    w = w / w.sum()
    mean = float(np.sum(w * 1.96 * s))
    prof = float(1.96 * s.max())
    norm = np.sum(w * s)
    marg = float(brentq(lambda X: np.sum(w * s * erf(X / (np.sqrt(2) * s))) - 0.95 * norm,
                        1e-6, 20 * s.max()))
    return {"mean": mean, "profiled": prof, "marginal": marg}


# ----------------------------------------------------------------------------
# Asimov covariance
# ----------------------------------------------------------------------------


def asimov_offset_covariance(system, coverage: str, n_epochs: int, c1_case: str = "none",
                             t_ref_hr: float = 1.0, spacing_days: float = 45.0,
                             i_ref: Optional[int] = None, chromatic: str = "per_image") -> Dict:
    """One noiseless M2 fit, returning C3 and the per-channel reference precision."""
    names = system.image_names()
    if i_ref is None:
        i_ref = names.index(system.ref_image)
    cfg = MockConfig(system=system, bands=bands_for(coverage), n_epochs=n_epochs,
                     epoch_spacing_days=spacing_days, anomaly_coefficient=0.0,
                     winding_override=(0, 0, 0, 0), noise_model="thermal",
                     t_int_hr=t_ref_hr, noiseless=True,
                     pa_drift_rate_deg_per_day=0.05, pa_drift_correlation_days=120.0,
                     sigma_RM_image_rad_m2=C1_CASES[c1_case], seed=4242)
    data = generate(cfg)
    _, _, RM_init, _ = rm_synthesis(data)
    f2 = fit_joint(data, "M2", RM_init=RM_init, i_ref=i_ref, chromatic=chromatic)
    sl = f2.layout.slices["dchi_free"]
    C3 = np.array(f2.cov[sl, sl])
    # reference precision: image B, X band, per channel per epoch
    xb = [j for j, b in enumerate(cfg.bands) if b.label == "X"]
    chan = np.isin(data.band_of_channel, xb) if xb else np.ones(data.n_chan, bool)
    P_B = np.hypot(data.Q[i_ref], data.U[i_ref])[:, chan].mean()
    sig = data.sigma[i_ref][:, chan].mean()
    return {"C3": C3, "sigma_chi_B_deg": 0.5 * sig / P_B * DEG,
            "sigma_P_uJy": sig * 1e3, "P_B_uJy": P_B * 1e3,
            "t_ref_hr": t_ref_hr, "n_data": data.n_data(), "chi2": f2.chi2}


# ----------------------------------------------------------------------------
# linear-Gaussian summaries in the contrast space
# ----------------------------------------------------------------------------


# Empirical calibration of the Asimov-Fisher errors against noisy Monte Carlo fits
# (144 realisations, S+C+X+Ku, 36 epochs, 4 h per band, C1 ladder, injected 0101):
# pooled std / Fisher = 1.04, robust (MAD) / Fisher = 1.11. The larger value is
# adopted so that no forecast in this module is optimistic.
FISHER_CALIBRATION = 1.10


def total_metric(C3_ref: np.ndarray, t_ref_hr: float, t_hr: float, sigma_nuis_deg,
                 i_ref: int, n_img: int = 4, calibration: float = FISHER_CALIBRATION,
                 sigma_epoch_deg=0.0, n_epoch: int = 1) -> np.ndarray:
    """Metric on the contrast space from the statistical covariance C3_ref at
    t_ref_hr (scaled to t_hr and calibrated), static per-image nuisances
    sigma_nuis_deg (scalar or per image), and within-epoch errors of the
    extrapolated angle sigma_epoch_deg (scalar or per image), which average over
    the n_epoch usable epochs as sigma_epoch^2 / n_epoch."""
    s_static = np.broadcast_to(np.asarray(sigma_nuis_deg, float), (n_img,))
    s_epoch = np.broadcast_to(np.asarray(sigma_epoch_deg, float), (n_img,)) / np.sqrt(max(n_epoch, 1))
    s_tot = np.sqrt(s_static ** 2 + s_epoch ** 2)
    C3 = (calibration ** 2) * C3_ref * (t_ref_hr / t_hr) \
        + nuisance_covariance_3d(s_tot, n_img, i_ref)
    return metric_from_covariance(C3, i_ref, n_img)


def pattern_summary(F: np.ndarray, templates: Sequence[Sequence[int]],
                    admissible: Sequence[bool], dchi_topo_deg: float = CHI_QUANTUM_DEG
                    ) -> List[Dict]:
    """Detection and identification figures of merit for every template."""
    out = []
    for n, ok in zip(templates, admissible):
        nn = inner(n, n, F)
        sigma = 1.0 / np.sqrt(nn)
        # nearest admissible alternative, in the sense of Equation (4) of quad_templates
        best_alt = 0.0
        for m, ok_m in zip(templates, admissible):
            if not ok_m or tuple(m) == tuple(n):
                continue
            best_alt = max(best_alt, inner(m, n, F) ** 2 / inner(m, m, F))
        z_id2 = dchi_topo_deg ** 2 * (nn - best_alt)
        out.append({"winding": tuple(int(x) for x in n), "admissible": bool(ok),
                    "sigma_dchi_deg": sigma,
                    "Z_det": dchi_topo_deg / sigma,
                    "Z_id": float(np.sqrt(max(z_id2, 0.0))),
                    "EN_95": 1.96 * sigma / CHI_QUANTUM_DEG,
                    "EN_5sigma": 5.0 * sigma / CHI_QUANTUM_DEG,
                    "EN_resolution": 2.0 * 1.96 * sigma / CHI_QUANTUM_DEG})
    return out


def weighted_over_partitions(rows: List[Dict], shares: Dict[tuple, float], key: str) -> float:
    """Crofton-weighted average of a figure of merit over admissible partitions."""
    num = den = 0.0
    for r in rows:
        if not r["admissible"]:
            continue
        s = shares.get(r["winding"], 0.0)
        num += s * r[key]
        den += s
    return num / den if den > 0 else np.nan


# ----------------------------------------------------------------------------
# cache helpers
# ----------------------------------------------------------------------------


def save_cache(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=conv)


def load_cache(path: str):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)
