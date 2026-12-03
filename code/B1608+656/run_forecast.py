#!/usr/bin/env python3
"""
run_forecast.py
===============

Answers four questions about CLASS B1608+656 by computation, caching every
expensive result under caches/B1608+656/ so that figures are rebuilt from the caches.

    python run_forecast.py --stage q1        template overlap and Fisher correlations
    python run_forecast.py --stage q2scan    delay-error scan for figure 8
    python run_forecast.py --stage q2far     false-alarm rate at the published errors
    python run_forecast.py --stage q2lee     look-elsewhere version of the same
    python run_forecast.py --stage q3        Asimov covariance grid for the forecast
    python run_forecast.py --stage q4        E/N reach, conditional and unconditional

Further stages: q3s, q3r, q4r, q2pool (see the argument parser).
Requirements: numpy, scipy; the modules of this folder and code/common.
Options: --cache DIR (default "cache", i.e. caches/B1608+656).
Runtime / hardware: seconds (q1, q3, q4) to about an hour (q2far, q2pool) on one core of a laptop.
"""

from __future__ import annotations

import _unified_path  # noqa: F401
from paths import b1608_cache

import argparse
import os
import time
from dataclasses import replace

import numpy as np
from scipy.stats import beta as beta_dist

from quad_fit import delta_chi2_significance, fit_joint, rm_synthesis
from quad_forecast import (C1_CASES, COVERAGE, EN_BENCHMARKS,
                                        SCHEDULE_COVERAGE, asimov_offset_covariance,
                                        asimov_schedule_covariance, exclusion_definitions, load_cache,
                                        pattern_summary, save_cache, total_metric,
                                        weighted_over_partitions)
from quad_mock import MockConfig, generate
from quad_model import CHI_QUANTUM_DEG, partition_catalogue
from quad_nuisances import delay_error_scan
from quad_systems import BandSpec, TARGET, get_system
from quad_templates import (correlation_matrix, crofton_measures,
                                         hadamard_contrasts,
                                         hadamard_coordinates, hull_perimeter,
                                         leakage_matrix, metric_from_covariance,
                                         metric_from_weights, quad_crossing_probability,
                                         pair_crossing_probability)

SYS = get_system(TARGET)
NAMES = SYS.image_names()
I_REF = NAMES.index(SYS.ref_image)
POS = SYS.positions()
CATALOGUE = [r for r in partition_catalogue(POS, NAMES) if any(r["winding"])]
TEMPLATES = [r["winding"] for r in CATALOGUE]
ADMISSIBLE = [r["admissible"] for r in CATALOGUE]
BITS = [r["bits"] for r in CATALOGUE]
INJECTED = (0, 1, 0, 1)                    # {AC}|{BD}, canonical form of (1,0,1,0)

BANDS_MC = [BandSpec("S", 3.0, 2000.0, 4), BandSpec("C", 6.0, 4000.0, 6),
            BandSpec("X", 10.0, 4000.0, 6), BandSpec("Ku", 15.0, 6000.0, 6)]

# per-image achromatic nuisance budgets, deg
SIGMA_NUIS_REALISTIC = 0.005     # A2 at published delays + derived C2 + residual A terms
SIGMA_NUIS_C2_EMPIRICAL = 0.083  # the Fassnacht+02 2% relative-magnification drift placed
                                 # entirely on the polarized knot of the mock source


def cfg_delay():
    """Configuration of the delay-error Monte Carlo, identical to figure 8."""
    return MockConfig(system=SYS, bands=BANDS_MC, n_epochs=16, epoch_spacing_days=45.0,
                      anomaly_coefficient=1.0, winding_override=(1, 0, 1, 0),
                      sigma_pol_frac=1.5e-4, pa_drift_rate_deg_per_day=0.05,
                      pa_drift_correlation_days=120.0, seed=20260821)


# ============================================================================
# Q1
# ============================================================================


def stage_q1(cache):
    print("=" * 76)
    print("Q1  template overlap: Fisher metric, correlations, empirical response")
    print("=" * 76)
    out = {"bits": BITS, "types": [r["type"] for r in CATALOGUE],
           "labels": [r["label"] for r in CATALOGUE], "admissible": ADMISSIBLE}

    # --- analytic, equal weights ------------------------------------------
    F_eq = metric_from_weights([1, 1, 1, 1])
    out["equal"] = {"rho": correlation_matrix(TEMPLATES, F_eq),
                    "K": leakage_matrix(TEMPLATES, F_eq),
                    "hadamard": hadamard_coordinates(TEMPLATES, F_eq, hadamard_contrasts())}

    # --- analytic, realistic thermal weights from the full fit ------------
    r = asimov_offset_covariance(SYS, "S+C+X+Ku (2-18 GHz)", 36, "ladder")
    F_th = metric_from_covariance(np.array(r["C3"]), I_REF)
    out["thermal"] = {"rho": correlation_matrix(TEMPLATES, F_th),
                      "K": leakage_matrix(TEMPLATES, F_th),
                      "hadamard": hadamard_coordinates(TEMPLATES, F_th, hadamard_contrasts()),
                      "C3": r["C3"]}

    # --- empirical response from actual fits ------------------------------
    # Inject each admissible pattern into a noiseless mock, fit M0 and every
    # template, and normalise the Delta chi^2 by that of the injected template.
    for tag, noise, t_int in (("equal", "fractional", 1.0), ("thermal", "thermal", 16.0)):
        adm = [t for t, ok in zip(TEMPLATES, ADMISSIBLE) if ok]
        resp = np.zeros((len(TEMPLATES), len(adm)))
        for j, inj in enumerate(adm):
            cfg = MockConfig(system=SYS, bands=BANDS_MC, n_epochs=16,
                             epoch_spacing_days=45.0, anomaly_coefficient=1.0,
                             winding_override=inj, noise_model=noise, t_int_hr=t_int,
                             sigma_pol_frac=1.5e-4, noiseless=True,
                             pa_drift_rate_deg_per_day=0.05,
                             pa_drift_correlation_days=120.0, seed=777)
            d = generate(cfg)
            _, _, RMi, _ = rm_synthesis(d)
            f0 = fit_joint(d, "M0", RM_init=RMi, i_ref=I_REF)
            for i, m in enumerate(TEMPLATES):
                f1 = fit_joint(d, "M1", winding=m, RM_init=RMi, i_ref=I_REF)
                resp[i, j] = f0.chi2 - f1.chi2
            resp[:, j] /= resp[TEMPLATES.index(tuple(inj)), j]
        # predicted counterpart
        F = F_eq if tag == "equal" else F_th
        R = correlation_matrix(TEMPLATES, F) ** 2
        cols = [TEMPLATES.index(tuple(t)) for t in adm]
        out[tag]["empirical_response"] = resp
        out[tag]["predicted_response"] = R[:, cols]
        out[tag]["injected_bits"] = ["".join(map(str, t)) for t in adm]
        err = np.abs(resp - R[:, cols])
        print(f"  {tag:8s}: max |empirical - predicted rho^2| = {err.max():.3f}, "
              f"median {np.median(err):.3f}")

    # --- geometry ----------------------------------------------------------
    cm = crofton_measures(POS)
    per = hull_perimeter(POS)
    out["crofton_share"] = {b: cm.get(tuple(t), 0.0) / per for b, t in zip(BITS, TEMPLATES)}
    out["hull_perimeter_arcsec"] = per

    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print("\n  rho, equal weights (rows/cols:", BITS, ")")
    print(np.array(out["equal"]["rho"]))
    print("\n  rho, realistic thermal weights from the joint fit")
    print(np.array(out["thermal"]["rho"]))
    print("\n  Crofton share of string crossings:",
          {b: round(v, 3) for b, v in out["crofton_share"].items()})
    save_cache(os.path.join(cache, "q1_templates.json"), out)


# ============================================================================
# Q2
# ============================================================================


def stage_q2scan(cache, n_trial):
    print("=" * 76)
    print("Q2a  delay-error scan (figure 8)")
    print("=" * 76)
    cfg = cfg_delay()
    from quad_nuisances import delay_nuisance_trials
    by_scale = {}
    for sc in (0.0, 1.0, 3.0):
        r = delay_nuisance_trials(cfg, n_trial=n_trial, delay_error_scale=sc,
                                  seed0=800000 + int(1000 * sc))
        by_scale[str(sc)] = {"dchi_topo_hat_deg": r["dchi_topo_hat_deg"]}
    scan = delay_error_scan(cfg, scales=(0.0, 0.5, 1.0, 2.0, 4.0, 8.0),
                            n_trial=max(n_trial // 3, 20))
    save_cache(os.path.join(cache, "q2_scan.json"),
               {"by_scale": by_scale, "scan": scan,
                "dchi_topo_true_deg": CHI_QUANTUM_DEG})
    print("  cached")


def far_trials(n_trial, asymmetric, scale, seed0, lee=False):
    """Null trials (Delta_chi_topo = 0) with delays drawn from the published errors."""
    cfg = replace(cfg_delay(), anomaly_coefficient=0.0, use_delay_error=scale > 0,
                  delay_error_scale=max(scale, 1e-12),
                  delay_error_asymmetric=asymmetric)
    adm = [t for t, ok in zip(TEMPLATES, ADMISSIBLE) if ok]
    z_local, z_global, shifts = [], [], []
    for k in range(n_trial):
        d = generate(replace(cfg, seed=seed0 + k))
        _, _, RMi, _ = rm_synthesis(d)
        f0 = fit_joint(d, "M0", RM_init=RMi, i_ref=I_REF)
        f1 = fit_joint(d, "M1", winding=(1, 0, 1, 0), RM_init=RMi, i_ref=I_REF)
        z_local.append(delta_chi2_significance(f0.chi2, f1.chi2, 1))
        if lee:
            best = max(f0.chi2 - fit_joint(d, "M1", winding=m, RM_init=RMi,
                                           i_ref=I_REF).chi2 for m in adm)
            z_global.append(delta_chi2_significance(f0.chi2, f0.chi2 - best, 1))
        shifts.append(d.truth["delay_shift_days"].tolist())
    return np.array(z_local), np.array(z_global), np.array(shifts)


def clopper_pearson(k, n, cl=0.95):
    lo = 0.0 if k == 0 else beta_dist.ppf((1 - cl) / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - (1 - cl) / 2, k + 1, n - k)
    up = beta_dist.ppf(cl, k + 1, n - k)       # one-sided upper limit
    return lo, hi, up


def stage_q2far(cache, n_trial):
    print("=" * 76)
    print("Q2b  3-sigma false-alarm rate at the PUBLISHED delay errors")
    print("=" * 76)
    out = {}
    for tag, asym, sc in (("published_asymmetric", True, 1.0),
                          ("symmetrised_1p5d", False, 1.0),
                          ("no_delay_error", True, 0.0)):
        t0 = time.time()
        zl, _, sh = far_trials(n_trial, asym, sc, seed0=950000 + 7919 * len(out))
        k = int(np.sum(zl >= 3.0))
        lo, hi, up = clopper_pearson(k, len(zl))
        out[tag] = {"z_local": zl, "k": k, "n": len(zl), "rate": k / len(zl),
                    "cp95_lo": lo, "cp95_hi": hi, "upper95_one_sided": up,
                    "shift_rms_days": np.sqrt(np.mean(sh ** 2, axis=0))}
        print(f"  {tag:22s}: {k}/{len(zl)} null trials >= 3 sigma  ->  "
              f"{100*k/len(zl):.2f}%  (95% CL upper limit {100*up:.2f}%)   "
              f"[{time.time()-t0:.0f}s]")
    out["gaussian_expectation_3sigma"] = 0.0027
    save_cache(os.path.join(cache, "q2_far.json"), out)


def stage_q2pool(cache, n_trial, block):
    """Additional independent seed blocks of the published-error null trials,
    pooled with q2_far.json into q2_far_pooled.json."""
    zl, _, _ = far_trials(n_trial, True, 1.0, seed0=4_000_000 + 3_300_000 * block)
    path = os.path.join(cache, "q2_far_pooled.json")
    base = load_cache(os.path.join(cache, "q2_far.json"))["published_asymmetric"]["z_local"]
    prev = load_cache(path)
    blocks = (prev or {}).get("blocks", {"0": base})
    blocks[str(block)] = zl.tolist()
    z = np.concatenate([np.array(v) for v in blocks.values()])
    k = int(np.sum(z >= 3)); n = len(z); lo, hi, up = clopper_pearson(k, n)
    k2 = [int(np.sum(np.array(v) >= 2)) for v in blocks.values()]
    k3 = [int(np.sum(np.array(v) >= 3)) for v in blocks.values()]
    nn = [len(v) for v in blocks.values()]
    save_cache(path, {"k": k, "n": n, "rate": k / n, "cp95_lo": lo, "cp95_hi": hi,
                      "upper95": up, "k_2sigma": int(np.sum(z >= 2)), "blocks": blocks,
                      "per_block_k3": k3, "per_block_k2": k2, "per_block_n": nn})
    print(f"  pooled: {k}/{n} = {100*k/n:.2f}%  95% CI [{100*lo:.2f}, {100*hi:.2f}]%  "
          f"blocks k3={k3} k2={k2} n={nn}")


def stage_q2lee(cache, n_trial):
    print("=" * 76)
    print("Q2c  look-elsewhere: best of the six admissible templates, null trials")
    print("=" * 76)
    zl, zg, _ = far_trials(n_trial, True, 1.0, seed0=990000, lee=True)
    kl, kg = int(np.sum(zl >= 3)), int(np.sum(zg >= 3))
    out = {"z_local": zl, "z_global": zg, "n": n_trial, "k_local": kl, "k_global": kg,
           "upper95_local": clopper_pearson(kl, n_trial)[2],
           "upper95_global": clopper_pearson(kg, n_trial)[2]}
    print(f"  local : {kl}/{n_trial}   global: {kg}/{n_trial}")
    save_cache(os.path.join(cache, "q2_lee.json"), out)


# ============================================================================
# Q3
# ============================================================================


def stage_q3(cache):
    print("=" * 76)
    print("Q3  Asimov covariance grid: coverage x epochs x Faraday complexity")
    print("=" * 76)
    epochs = [4, 8, 12, 16, 24, 36]
    grid = {}
    for chrom in ("global", "per_image"):
        for cov in COVERAGE:
            for c1 in C1_CASES:
                for ne in epochs:
                    r = asimov_offset_covariance(SYS, cov, ne, c1, chromatic=chrom)
                    grid[f"{cov}|{c1}|{ne}|{chrom}"] = {
                        "C3": r["C3"], "sigma_chi_B_deg": r["sigma_chi_B_deg"],
                        "sigma_P_uJy": r["sigma_P_uJy"], "P_B_uJy": r["P_B_uJy"]}
            print(f"  {chrom:9s} {cov:24s} done")
    save_cache(os.path.join(cache, "q3_grid.json"),
               {"epochs": epochs, "coverages": list(COVERAGE), "c1_cases": list(C1_CASES),
                "t_ref_hr": 1.0, "grid": grid})


def stage_q3r(cache):
    """Realistic B1608+656 grid: Mitra (2012) rotation measures, Burn depolarization
    fitted to Mitra's band values, the source-size-limited C2 term, and the VLA
    configuration schedule."""
    print("=" * 76)
    print("Q3r  realistic polarization model on the VLA schedule")
    print("=" * 76)
    years = [2, 3, 4.4, 6, 8]
    covs = ["S+C+X+Ku in A, X+Ku in B", "X+Ku in A and B", "X+Ku+K in A and B"]
    grid = {}
    for cov in covs:
        for chrom in ("global", "per_image"):
            for y in years:
                r = asimov_schedule_covariance(SYS, cov, y, "ladder", chromatic=chrom,
                                               realistic=True)
                grid[f"{cov}|{y:g}|{chrom}"] = {"C3": r["C3"], "n_A": r["n_A"], "n_B": r["n_B"]}
        print(f"  {cov} done")
    save_cache(os.path.join(cache, "q3r_realistic.json"),
               {"years": years, "coverages": covs, "grid": grid})


def stage_q4r(cache):
    """E/N reach for the realistic model, three C2 scenarios, both valid definitions."""
    from microlensing import C2Budget, induced_pa_bias_deg
    from quad_forecast import exclusion_definitions
    g = load_cache(os.path.join(cache, "q3r_realistic.json"))
    q1 = load_cache(os.path.join(cache, "q1_templates.json"))
    shares = {tuple(int(c) for c in b): v for b, v in q1["crofton_share"].items()}
    b = C2Budget()
    c2_nom = b.summary()["bias_nominal_deg"]
    c2_obs = induced_pa_bias_deg(b.observed_delta_mu, b.f_knot, b.delta_chi_components_deg)
    scen = {"C2 nominal": np.hypot(0.005, c2_nom), "C2 observed drift": np.hypot(0.005, c2_obs),
            "C2 negligible": 0.005}
    out = {"years": g["years"], "coverages": g["coverages"], "scenarios": scen, "curves": {}}
    for cov in g["coverages"]:
        for t in (1.0, 4.0, 16.0, 64.0):
            for tag, sn in scen.items():
                rec = {k: [] for k in ("mean", "marginal", "profiled", "Z_w", "Z_min")}
                for y in g["years"]:
                    F = total_metric(np.array(g["grid"][f"{cov}|{y:g}|global"]["C3"]), 1.0, t, sn, I_REF)
                    rows = pattern_summary(F, TEMPLATES, ADMISSIBLE)
                    ex = exclusion_definitions(rows, shares)
                    for k in ("mean", "marginal", "profiled"):
                        rec[k].append(ex[k])
                    rec["Z_w"].append(weighted_over_partitions(rows, shares, "Z_det"))
                    rec["Z_min"].append(min(r["Z_det"] for r in rows if r["admissible"]))
                out["curves"][f"{cov}|{t:g}h|{tag}"] = rec
    i = g["years"].index(4.4)
    for cov in g["coverages"]:
        for tag in scen:
            for t in (4.0, 16.0, 64.0):
                c = out["curves"][f"{cov}|{t:g}h|{tag}"]
                print(f"  {cov:26s} {tag:18s} {t:4g} h: E/N95 Bayes {c['marginal'][i]:.2f} "
                      f"freq {c['profiled'][i]:.2f}  Z_w {c['Z_w'][i]:.2f} Z_min {c['Z_min'][i]:.2f}")
    save_cache(os.path.join(cache, "q4r_realistic.json"), out)


def stage_q3s(cache):
    print("=" * 76)
    print("Q3s  configuration-aware VLA schedule grid")
    print("=" * 76)
    years = [1, 2, 3, 4, 4.4, 5, 6, 8]
    grid = {}
    for chrom in ("global", "per_image"):
        for cov in SCHEDULE_COVERAGE:
            for c1 in ("ladder", "strong"):
                for y in years:
                    r = asimov_schedule_covariance(SYS, cov, y, c1, chromatic=chrom)
                    grid[f"{cov}|{c1}|{y:g}|{chrom}"] = {"C3": r["C3"], "n_A": r["n_A"],
                                                         "n_B": r["n_B"]}
            print(f"  {chrom:9s} {cov:28s} done")
    save_cache(os.path.join(cache, "q3s_schedule.json"),
               {"years": years, "coverages": list(SCHEDULE_COVERAGE), "grid": grid})


# ============================================================================
# Q4
# ============================================================================


def summarise(C3, t_hr, sigma_nuis, shares):
    F = total_metric(np.array(C3), 1.0, t_hr, sigma_nuis, I_REF)
    rows = pattern_summary(F, TEMPLATES, ADMISSIBLE)
    return {k: weighted_over_partitions(rows, shares, k)
            for k in ("sigma_dchi_deg", "Z_det", "Z_id", "EN_95", "EN_5sigma",
                      "EN_resolution")}, rows


def stage_q4(cache):
    print("=" * 76)
    print("Q4  E/N reach, conditional and unconditional")
    print("=" * 76)
    g = load_cache(os.path.join(cache, "q3_grid.json"))
    q1 = load_cache(os.path.join(cache, "q1_templates.json"))
    shares = {tuple(int(c) for c in b): v for b, v in q1["crofton_share"].items()}
    epochs = g["epochs"]
    out = {"epochs": epochs, "curves": {}, "benchmarks": EN_BENCHMARKS}
    # scenarios: (chromatic model, nuisance budget)
    #   baseline     global chromatic term, realistic per-image budget  [C2 as derived]
    #   conservative per-image chromatic term, realistic budget
    #   pessimistic  per-image chromatic term, C2 at the empirical ceiling
    scen = {"baseline": ("global", SIGMA_NUIS_REALISTIC),
            "conservative": ("per_image", SIGMA_NUIS_REALISTIC),
            "pessimistic": ("per_image", SIGMA_NUIS_C2_EMPIRICAL)}
    out["scenarios"] = {k: {"chromatic": v[0], "sigma_nuis_deg": v[1]} for k, v in scen.items()}
    for cov in COVERAGE:
        for t_hr in (1.0, 4.0, 16.0):
            for tag, (chrom, s_n) in scen.items():
                key = f"{cov}|{t_hr:g}h|{tag}"
                vals = [summarise(g["grid"][f"{cov}|ladder|{ne}|{chrom}"]["C3"], t_hr, s_n,
                                  shares)[0] for ne in epochs]
                out["curves"][key] = {k: [v[k] for v in vals] for k in vals[0]}
    out["headline"] = {}
    for tag, (chrom, s_n) in scen.items():
        h = summarise(g["grid"][f"S+C+X+Ku (2-18 GHz)|ladder|36|{chrom}"]["C3"], 4.0, s_n, shares)
        out["headline"][tag] = {"config": "S+C+X+Ku, 36 epochs x 45 d, 4 h/band/epoch, C1 ladder",
                                "weighted": h[0], "per_pattern": h[1]}
        print(f"  headline [{tag:12s}] sigma {h[0]['sigma_dchi_deg']:.4f}  Z {h[0]['Z_det']:.2f}  "
              f"Z_id {h[0]['Z_id']:.2f}  E/N_95 {h[0]['EN_95']:.3f}  "
              f"E/N_5sig {h[0]['EN_5sigma']:.3f}  res {h[0]['EN_resolution']:.3f}")

    # --- schedule-aware reach, three exclusion definitions -------------------
    gs = load_cache(os.path.join(cache, "q3s_schedule.json"))
    if gs:
        scen = {"baseline": ("global", SIGMA_NUIS_REALISTIC),
                "conservative": ("per_image", SIGMA_NUIS_REALISTIC),
                "pessimistic": ("per_image", SIGMA_NUIS_C2_EMPIRICAL)}
        out["schedule"] = {"years": gs["years"], "curves": {}}
        for cov in gs["coverages"]:
            for t_hr in (1.0, 4.0, 16.0):
                for tag, (chrom, s_n) in scen.items():
                    rec = {"mean": [], "profiled": [], "marginal": [], "Z_det": [],
                           "Z_min": [], "n_A": [], "n_B": []}
                    for y in gs["years"]:
                        g_ = gs["grid"][f"{cov}|ladder|{y:g}|{chrom}"]
                        F = total_metric(np.array(g_["C3"]), 1.0, t_hr, s_n, I_REF)
                        rows = pattern_summary(F, TEMPLATES, ADMISSIBLE)
                        ex = exclusion_definitions(rows, shares)
                        for k in ("mean", "profiled", "marginal"):
                            rec[k].append(ex[k])
                        rec["Z_det"].append(weighted_over_partitions(rows, shares, "Z_det"))
                        rec["Z_min"].append(min(r["Z_det"] for r in rows if r["admissible"]))
                        rec["n_A"].append(g_["n_A"]); rec["n_B"].append(g_["n_B"])
                    out["schedule"]["curves"][f"{cov}|{t_hr:g}h|{tag}"] = rec
        h = out["schedule"]["curves"]["S+C+X+Ku in A, X+Ku in B|4h|baseline"]
        i44 = gs["years"].index(4.4)
        print(f"  schedule, 4.4 yr, 4 h, baseline: E/N_95 mean {h['mean'][i44]:.3f}  "
              f"marginal {h['marginal'][i44]:.3f}  profiled {h['profiled'][i44]:.3f}  "
              f"epochs {h['n_A'][i44]} A + {h['n_B'][i44]} B")
        # the same three definitions on the idealised all-year grid, for comparison
        ideal = {}
        for tag, (chrom, s_n) in scen.items():
            F = total_metric(np.array(g["grid"][f"S+C+X+Ku (2-18 GHz)|ladder|36|{chrom}"]["C3"]),
                             1.0, 4.0, s_n, I_REF)
            ideal[tag] = exclusion_definitions(pattern_summary(F, TEMPLATES, ADMISSIBLE), shares)
        out["ideal_36ep_4h"] = ideal
        print(f"  idealised 36 epochs, 4 h, baseline: {ideal['baseline']}")

    # unconditional
    p1 = quad_crossing_probability(POS, 1.0)
    out["p_quad_xi1"] = p1
    out["p_pair_B1152_xi1"] = pair_crossing_probability(1.56, 1.0)
    out["beta_eff_arcsec"] = 0.5 * hull_perimeter(POS)
    out["N_for_3_expected"] = {str(x): 3.0 / (p1 * x) for x in (1, 10, 100, 1000)}
    print(f"\n  p_quad = {p1:.3e} (xi/1); beta_eff = {out['beta_eff_arcsec']:.3f} arcsec")
    for x, n in out["N_for_3_expected"].items():
        print(f"  xi = {x:>5s}: N quads for 3 expected crossings = {n:,.0f}")
    save_cache(os.path.join(cache, "q4_reach.json"), out)


# ============================================================================
# plots, from cache only
# ============================================================================


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--block", type=int, default=1)
    a = ap.parse_args()
    a.cache = b1608_cache(a.cache)               # "cache" -> caches/B1608+656, "cache_2def" -> its sub-folder
    t0 = time.time()
    {"q1": lambda: stage_q1(a.cache),
     "q2scan": lambda: stage_q2scan(a.cache, a.n or 120),
     "q2far": lambda: stage_q2far(a.cache, a.n or 400),
     "q2lee": lambda: stage_q2lee(a.cache, a.n or 150),
     "q3": lambda: stage_q3(a.cache),
     "q4": lambda: stage_q4(a.cache),
     "q3s": lambda: stage_q3s(a.cache),
     "q3r": lambda: stage_q3r(a.cache),
     "q4r": lambda: stage_q4r(a.cache),
     "q2pool": lambda: stage_q2pool(a.cache, a.n or 500, a.block)}[a.stage]()
    print(f"[{a.stage}] {time.time()-t0:.0f} s")
