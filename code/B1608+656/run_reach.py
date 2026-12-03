#!/usr/bin/env python3
"""
run_reach.py
============

Propagation of the version-6 microlensing and Faraday-variability results into
the conditional reach in E/N, the per-quad floor, and the unconditional reach of
future quad surveys.

Inputs (caches/B1608+656/)
    q3r_realistic.json      statistical contrast covariance C3 at 1 h per band per
                            epoch, realistic B1608+656 polarization, VLA schedule
                            (run_forecast.py --stage q3r)
    q1_templates.json       Crofton shares of the partitions (run_forecast.py --stage q1)
    q4_reach.json           crossing probability per unit xi (run_forecast.py --stage q4)
    micro_scenarios_v62.json  per-image static microlensing offsets from the
                            Stokes-map calculation (run_stokes.py --stage table);
                            micro_scenarios.json (version 6) is used only if absent
    reach_basefloor.json    static base floor (A2 term) from the basefloor stage

Error model for each scenario
    C3_total = (1.10)^2 C3(1 h) / t                 statistical, calibrated
             + N(sigma_stat,i)                      static floor per image,
               sigma_stat,i^2 = SIGMA_BASE_DEG^2 + sigma_micro,i^2
               (SIGMA_BASE_DEG: the A2 term, time-delay error at the published
               delays acting on the assumed source-angle drift, derived by the
               basefloor stage; version 5 carried 0.005 deg)
             + N(tau_i / sqrt(N_epoch))             within-epoch Faraday structure
with N(s_i) = diag(s_i^2, i != B) + s_B^2 1 1^T. Between-epoch RM variability
that each epoch's broadband data fit is absorbed by per-epoch RM terms at no
cost (run_rmvar.py) and adds nothing here.

Stages
    conditional  E/N_95 (frequentist over the worst partition, and Bayesian with
                 the Crofton prior) and the crossing-weighted significance for
                 E/N = 1, against the rms radius of the polarized emitting region,
                 for each structure family, stellar fraction, microlens mass,
                 integration time and within-epoch error tau.
                 caches/B1608+656/reach_conditional.json                              (~20 s)
    floorcheck   validation of the static-floor treatment: per-image static
                 offsets of known rms are injected into mock data and fitted with
                 M1; the scatter of Delta Theta_topo is compared with the
                 statistical scatter plus the linear response of the estimator
                 to each image's offset.        caches/B1608+656/reach_floorcheck.json (~2 min)
    survey       unconditional reach: for N quads observed to the depth of a
                 given per-quad scenario, the expected number of crossings
                 detected at >= z_thr sigma is mu = N p_1 xi eps(E/N), with the
                 detection efficiency eps(E/N) = sum_k w_k Phi(E/N / s_k - z_thr);
                 a null result excludes mu >= 3 at 95 per cent. Also the per-quad
                 floor (t -> infinity).
                 caches/B1608+656/reach_survey.json                                    (<5 s)
    campaign     E/N_95 against campaign length (the years of q3r) at 4, 16 and
                 64 h per band per epoch, for the named scenarios, tau = 0; input to
                 the conditional-reach figure with the resolvable Delta(E/N)
                 (fig15_en_conditional).    caches/B1608+656/reach_campaign.json       (<10 s)

Usage
    python run_reach.py --stage conditional
    python run_reach.py --stage survey [--zthr 3] [--beta 3.034]
    python run_reach.py --stage floorcheck [--n 80]
    python run_reach.py --stage campaign
    python run_reach.py --stage basefloor [--n 120]                     (~10 min)
    python run_reach.py --stage coverages                               (<5 s)

Options: --coverage (default "X+Ku+K in A and B"), --years (default 4.4),
--zthr detection threshold for the survey stage (default 3), --beta effective
half-perimeter of a survey quad in arcsec (default 3.034, B1608+656), --cache.

Requirements: numpy, scipy.
"""

from __future__ import annotations

import _unified_path  # noqa: F401
from paths import CACHE_B1608, b1608_cache

import argparse
import json
import os
import time

import numpy as np
from scipy.stats import norm

from microlensing import static_offsets
from quad_forecast import exclusion_definitions, pattern_summary, total_metric, weighted_over_partitions
from quad_model import CHI_QUANTUM_DEG, partition_catalogue
from quad_systems import TARGET, get_system

SYS = get_system(TARGET)
NAMES = SYS.image_names()
I_REF = NAMES.index(SYS.ref_image)
CAT = partition_catalogue(SYS.positions(), NAMES)
TEMPLATES = [r["winding"] for r in CAT if any(r["winding"])]
ADMISSIBLE = [r["admissible"] for r in CAT if any(r["winding"])]

FAMILIES = ["ordered_two", "ordered_gradient", "tangled_thick", "tangled_thin"]
TAUS = [0.0, 0.25, 0.7]                 # deg: none, intra-epoch-like, complexity-like
T_HR = [4.0, 16.0, 64.0, 1.0e6]         # 1e6 h stands for t -> infinity (floor)


def _sigma_base(cache=CACHE_B1608):
    """Static floor without microlensing: the A2 term derived by the basefloor
    stage (version 6.2); 0.005 deg (the version-5 value) only if that stage has
    not been run."""
    p = os.path.join(cache, "reach_basefloor.json")
    return float(json.load(open(p))["sigma_base_deg"]) if os.path.exists(p) else 0.005


def _micro_table(cache=CACHE_B1608):
    """Version-6.2 Stokes-map scenario table if present, else the version-6 one."""
    p = os.path.join(cache, "micro_scenarios_v62.json")
    return "micro_scenarios_v62.json" if os.path.exists(p) else "micro_scenarios.json"


SIGMA_BASE_DEG = _sigma_base()
MICRO_TABLE = _micro_table()


def with_base(s_micro):
    """Per-image static floor: the base floor and the microlensing offset in quadrature."""
    return np.sqrt(SIGMA_BASE_DEG ** 2 + np.square(np.broadcast_to(np.asarray(s_micro, float), (4,))))


# named per-quad scenarios for the survey stage
SURVEY_SCEN = {
    "no microlensing": {"family": None},
    "ordered, sigma = 1 pc": {"family": "ordered_two", "sigma": 1.0},
    "ordered, sigma = 0.1 pc": {"family": "ordered_two", "sigma": 0.1},
    "tangled thick, sigma = 1 pc": {"family": "tangled_thick", "sigma": 1.0},
    "tangled thin, sigma = 1 pc": {"family": "tangled_thin", "sigma": 1.0},
}



def load(cache, name):
    with open(os.path.join(cache, name)) as fh:
        return json.load(fh)


def shares(cache):
    q1 = load(cache, "q1_templates.json")
    return {tuple(int(c) for c in b): v for b, v in q1["crofton_share"].items()}


def evaluate(C3, t_hr, s_micro, tau, n_ep, sh):
    """s_micro: per-image static microlensing offsets (deg); the base floor is added here."""
    F = total_metric(np.asarray(C3), 1.0, t_hr, with_base(s_micro), I_REF, sigma_epoch_deg=tau, n_epoch=n_ep)
    rows = pattern_summary(F, TEMPLATES, ADMISSIBLE)
    ex = exclusion_definitions(rows, sh)
    return rows, ex, weighted_over_partitions(rows, sh, "Z_det"), min(r["Z_det"] for r in rows if r["admissible"])


def stage_conditional(cache, coverage, years):
    t0 = time.time()
    q3r = load(cache, "q3r_realistic.json"); ms = load(cache, MICRO_TABLE); sh = shares(cache)
    g = q3r["grid"][f"{coverage}|{years:g}|global"]
    C3, n_ep = g["C3"], g["n_A"] + g["n_B"]
    sig = np.array(ms["sigma_pc"])
    out = {"coverage": coverage, "years": years, "n_epoch": n_ep, "sigma_pc": sig.tolist(),
           "families": FAMILIES, "taus_deg": TAUS, "t_hr": T_HR, "alphas": ms["alphas"],
           "masses": ms["masses"], "curves": {}}
    for fam in FAMILIES:
        for a in ms["alphas"]:
            for M in ms["masses"]:
                offs = np.array([static_offsets(fam, s_, a, M, 600.0, table=ms) for s_ in sig])  # (n_sig, 4)
                for t in T_HR:
                    for tau in TAUS:
                        rec = {"freq": [], "bayes": [], "Zw": [], "Zmin": []}
                        for k in range(len(sig)):
                            _, ex, zw, zm = evaluate(C3, t, offs[k], tau, n_ep, sh)
                            rec["freq"].append(ex["profiled"]); rec["bayes"].append(ex["marginal"])
                            rec["Zw"].append(zw); rec["Zmin"].append(zm)
                        out["curves"][f"{fam}|{a}|{M}|{t:g}|{tau}"] = rec
    # reference without microlensing, for each t and tau
    for t in T_HR:
        for tau in TAUS:
            _, ex, zw, zm = evaluate(C3, t, 0.0, tau, n_ep, sh)
            out["curves"][f"none|{t:g}|{tau}"] = {"freq": ex["profiled"], "bayes": ex["marginal"],
                                                  "Zw": zw, "Zmin": zm}
    # E/N_95 against integration time for the named scenarios and each tau
    t_grid = np.logspace(0, np.log10(256.0), 25)
    out["vs_t"] = {"t_hr": t_grid.tolist(), "curves": {}}
    for name, sc in SURVEY_SCEN.items():
        so = 0.0 if sc["family"] is None else static_offsets(sc["family"], sc["sigma"], 0.2, 0.3, 600.0, table=ms)
        for tau in TAUS:
            rec = {"freq": [], "bayes": [], "Zw": []}
            for t in t_grid:
                _, ex, zw, _ = evaluate(C3, t, so, tau, n_ep, sh)
                rec["freq"].append(ex["profiled"]); rec["bayes"].append(ex["marginal"]); rec["Zw"].append(zw)
            out["vs_t"]["curves"][f"{name}|{tau}"] = rec
    with open(os.path.join(cache, "reach_conditional.json"), "w") as fh:
        json.dump(out, fh)
    print(f"  coverage {coverage}, {years} yr, {n_ep} usable epochs")
    for t in (16.0, 64.0):
        r0 = out["curves"][f"none|{t:g}|0.0"]
        print(f"  {t:4g} h, no microlensing, tau 0: E/N95 freq {r0['freq']:.2f} Bayes {r0['bayes']:.2f}  Zw {r0['Zw']:.2f}")
        for fam in FAMILIES:
            c = out["curves"][f"{fam}|0.2|0.3|{t:g}|0.0"]
            row = []
            for sg in (0.03, 0.1, 0.3, 1.0):
                i = int(np.argmin(abs(sig - sg)))
                row.append(f"sigma {sg:g}: {c['freq'][i]:.2f}")
            print(f"     {fam:17s} E/N95 freq  " + ";  ".join(row))
    print(f"[conditional] {time.time()-t0:.0f} s")


def efficiency(EN, s_k, w_k, zthr):
    """Crofton-weighted probability that a crossing with anomaly E/N is detected
    at >= zthr sigma; s_k are the per-partition errors in units of E/N."""
    EN = np.atleast_1d(EN)[:, None]
    return np.sum(w_k[None, :] * norm.cdf(EN / s_k[None, :] - zthr), axis=1)


def stage_survey(cache, coverage, years, zthr, beta):
    t0 = time.time()
    q3r = load(cache, "q3r_realistic.json"); ms = load(cache, MICRO_TABLE); sh = shares(cache)
    q4 = load(cache, "q4_reach.json")
    g = q3r["grid"][f"{coverage}|{years:g}|global"]
    C3, n_ep = g["C3"], g["n_A"] + g["n_B"]
    p1 = q4["p_quad_xi1"] * beta / q4["beta_eff_arcsec"]
    EN = np.logspace(-1, np.log10(600.0), 300)
    xi = np.logspace(-1, 5, 300)
    out = {"coverage": coverage, "years": years, "zthr": zthr, "beta_eff_arcsec": beta,
           "p1": p1, "EN": EN.tolist(), "N_quads": [10, 100, 1000, 10000, 100000],
           "scenarios": {}}
    for name, sc in SURVEY_SCEN.items():
        so = 0.0 if sc["family"] is None else static_offsets(sc["family"], sc["sigma"], 0.2, 0.3, 600.0, table=ms)
        per_t = {}
        for t in (16.0, 64.0, 1.0e6):
            rows, ex, zw, zm = evaluate(C3, t, so, 0.0, n_ep, sh)
            adm = [r for r in rows if r["admissible"]]
            s_k = np.array([r["sigma_dchi_deg"] / CHI_QUANTUM_DEG for r in adm])
            w_k = np.array([sh.get(tuple(r["winding"]), 0.0) for r in adm]); w_k = w_k / w_k.sum()
            eps = efficiency(EN, s_k, w_k, zthr)
            bound = {}
            for N in out["N_quads"]:
                with np.errstate(divide="ignore"):
                    xmin = np.where(eps > 0, 3.0 / (N * p1 * eps), np.inf)
                bound[str(N)] = xmin.tolist()
            per_t[f"{t:g}"] = {"eps": eps.tolist(), "xi_min": bound, "EN95_freq": ex["profiled"],
                               "EN95_bayes": ex["marginal"], "Zw": zw}
        out["scenarios"][name] = per_t
        f = per_t["1e+06"]
        print(f"  {name:28s}: per-quad floor E/N95 (t->inf) freq {f['EN95_freq']:.3f} Bayes {f['EN95_bayes']:.3f};"
              f" 16 h: freq {per_t['16']['EN95_freq']:.2f}")
    with open(os.path.join(cache, "reach_survey.json"), "w") as fh:
        json.dump(out, fh)
    print(f"[survey] {time.time()-t0:.0f} s")


def stage_campaign(cache, coverage):
    """E/N_95 against campaign length, tau = 0, named scenarios, 4/16/64 h."""
    t0 = time.time()
    q3r = load(cache, "q3r_realistic.json"); ms = load(cache, MICRO_TABLE); sh = shares(cache)
    years = q3r["years"]
    out = {"coverage": coverage, "years": years, "t_hr": [4.0, 16.0, 64.0], "curves": {}}
    for name, sc in SURVEY_SCEN.items():
        so = 0.0 if sc["family"] is None else static_offsets(sc["family"], sc["sigma"], 0.2, 0.3, 600.0, table=ms)
        for t in out["t_hr"]:
            rec = {"freq": [], "bayes": [], "Zw": []}
            for y in years:
                g = q3r["grid"][f"{coverage}|{y:g}|global"]
                _, ex, zw, _ = evaluate(g["C3"], t, so, 0.0, g["n_A"] + g["n_B"], sh)
                rec["freq"].append(ex["profiled"]); rec["bayes"].append(ex["marginal"]); rec["Zw"].append(zw)
            out["curves"][f"{name}|{t:g}"] = rec
    i = years.index(4.4)
    for name in SURVEY_SCEN:
        print(f"  {name:28s} 4.4 yr freq E/N95 at 4/16/64 h: "
              + " ".join(f"{out['curves'][f'{name}|{t:g}']['freq'][i]:.2f}" for t in out["t_hr"]))
    with open(os.path.join(cache, "reach_campaign.json"), "w") as fh:
        json.dump(out, fh)
    print(f"[campaign] {time.time()-t0:.0f} s")


def stage_floorcheck(cache, n):
    """Inject static microlensing offsets and compare the fitted scatter with the
    prediction sigma_stat^2 + sum_i r_i^2 sigma_i^2, r_i the response of the M1
    estimator to a unit offset in image i (measured on noiseless data)."""
    from quad_fit import fit_joint, rm_synthesis
    from quad_mock import MockConfig, generate
    from quad_systems import BandSpec
    t0 = time.time()
    bands = [BandSpec("S", 3.0, 2000.0, 4), BandSpec("C", 6.0, 4000.0, 6),
             BandSpec("X", 10.0, 4000.0, 6), BandSpec("Ku", 15.0, 6000.0, 6)]
    base = dict(system=SYS, bands=bands, n_epochs=12, epoch_spacing_days=45.0,
                anomaly_coefficient=1.0, winding_override=(1, 0, 1, 0), sigma_pol_frac=1.5e-4)

    def fitq(cfg, with_truth=False):
        d = generate(cfg)
        _, _, R, _ = rm_synthesis(d)
        q = fit_joint(d, "M1", winding=d.truth["winding"], RM_init=R, i_ref=I_REF).dchi_topo_deg
        return (q, d.truth["micro_pa_deg"]) if with_truth else q
    q0 = fitq(MockConfig(**base, noiseless=True, seed=1))
    # response of the estimator to a static offset in image i alone: the mock draws
    # the offset as sigma * N(0,1), so divide by the realised (static) offset
    resp = []
    for i in range(4):
        v = np.zeros(4); v[i] = 0.1
        q, mp = fitq(MockConfig(**base, noiseless=True, seed=1, micro_pa_sigma_deg=v,
                                micro_pa_tdec_days=1e9), with_truth=True)
        resp.append((q - q0) / mp[i, 0])
    resp = np.array(resp)
    out = {"response": resp.tolist(), "cases": []}
    for sig in ([0.0] * 4, [0.1] * 4, [0.05, 0.1, 0.15, 0.2]):
        sig = np.array(sig, float)
        q = np.array([fitq(MockConfig(**base, seed=720000 + k, micro_pa_sigma_deg=sig,
                                      micro_pa_tdec_days=1e9)) for k in range(n)])
        out["cases"].append({"sigma_deg": sig.tolist(), "scatter": float(q.std(ddof=1)),
                             "scatter_err": float(q.std(ddof=1) / np.sqrt(2 * (n - 1))),
                             "mean": float(q.mean())})
    s0 = out["cases"][0]["scatter"]
    for c in out["cases"]:
        pred = float(np.sqrt(s0 ** 2 + np.sum(resp ** 2 * np.array(c["sigma_deg"]) ** 2)))
        c["predicted"] = pred
        print(f"  injected sigma_i {c['sigma_deg']}: scatter {c['scatter']:.4f} +/- {c['scatter_err']:.4f}"
              f"  predicted {pred:.4f}  mean {c['mean']:.4f}")
    print(f"  responses r_i (A, B, C, D): {np.round(resp, 3)}")
    with open(os.path.join(cache, "reach_floorcheck.json"), "w") as fh:
        json.dump(out, fh)
    print(f"[floorcheck] {time.time()-t0:.0f} s")


def stage_coverages(cache):
    """Frequentist E/N_95 at 4.4 yr for every frequency coverage of q3r, at 4, 16
    and 64 h per band per epoch, with the current base floor and the version-6.2
    static offsets (no microlensing; ordered two-component source of 1 pc), tau = 0.
    Replaces the table of version 6.1 that used the withdrawn version-5 static
    offset 0.029 deg (q4r)."""
    q3r = load(cache, "q3r_realistic.json"); ms = load(cache, MICRO_TABLE); sh = shares(cache)
    out = {"years": 4.4, "sigma_base_deg": SIGMA_BASE_DEG, "micro_table": MICRO_TABLE, "rows": {}}
    so = static_offsets("ordered_two", 1.0, 0.2, 0.3, 600.0, table=ms)
    for cov in q3r["coverages"]:
        g = q3r["grid"][f"{cov}|4.4|global"]
        n_ep = g["n_A"] + g["n_B"]
        for tag, s_m in (("none", 0.0), ("ordered 1 pc", so)):
            vals = [evaluate(g["C3"], t, s_m, 0.0, n_ep, sh)[1]["profiled"] for t in (4.0, 16.0, 64.0)]
            out["rows"][f"{cov}|{tag}"] = vals
            print(f"  {cov:28s} {tag:13s} E/N95 freq at 4/16/64 h: " + " / ".join(f"{v:.2f}" for v in vals))
    json.dump(out, open(os.path.join(cache, "reach_coverages.json"), "w"), indent=1)


def stage_basefloor(cache, n):
    """Derive the static base floor from the current pipeline instead of carrying
    the version-5 value 0.005 deg. The base floor is the A2 term (time-delay
    error at the published, asymmetric 68 per cent intervals, acting on the
    intrinsic source-angle drift); A3 cancels between images and A4 is ~1e-7 deg.
    Paired mock data sets (same seed, delays drawn from the published errors or
    scaled to 1e-12 so that the random stream is identical) in the configuration of
    the delay Monte Carlo, E/N = 1 injected on {AC}|{BD}, fitted with M1;
    the rms of the paired difference of Delta Theta_topo is the delay-induced
    scatter. With the estimator response (+0.5, -0.5, +0.5, -0.5) a per-image
    static offset s gives an amplitude scatter s, so sigma_base = rms(difference).
    The drift rate 0.05 deg/d with a 120 d correlation time is the pipeline's
    ASSUMED value (no multi-epoch polarimetry of B1608+656 exists)."""
    from dataclasses import replace as _rep
    from quad_fit import fit_joint, rm_synthesis
    from run_forecast import cfg_delay
    from quad_mock import generate
    t0 = time.time()
    # The configuration of the delay Monte Carlo of run_forecast (16 epochs at 45 d,
    # S to Ku with 22 channels, fractional noise 1.5e-4), where noisy M1 fits are
    # stable (scatter ~0.02 deg). On the irregular 4.4 yr schedule, with S and C
    # missing from the B-configuration epochs, noisy fits are not stable (scatter
    # ~0.5 deg with or without delay errors), so that schedule is not used here.
    # The shorter campaign averages the drift over fewer correlation times, so the
    # floor derived here is conservative for 4.4 yr.
    base = _rep(cfg_delay(), use_delay_error=True, delay_error_asymmetric=True)
    days = np.arange(base.n_epochs) * base.epoch_spacing_days
    on, off = [], []
    for k in range(n):
        res = []
        for sc in (1.0, 1e-12):
            d = generate(_rep(base, seed=880000 + k, delay_error_scale=sc))
            _, _, R, _ = rm_synthesis(d)
            res.append(fit_joint(d, "M1", winding=d.truth["winding"], RM_init=R, i_ref=I_REF).dchi_topo_deg)
        on.append(res[0]); off.append(res[1])
    on, off = np.array(on), np.array(off)
    diff = on - off
    s = float(np.sqrt(np.mean(diff ** 2)))
    out = {"n": n, "n_epoch": len(days), "drift_deg_per_day": 0.05, "drift_corr_days": 120.0,
           "rms_paired_difference_deg": s, "rms_err_deg": s / np.sqrt(2 * n),
           "scatter_on_deg": float(on.std(ddof=1)), "scatter_off_deg": float(off.std(ddof=1)),
           "mean_on_deg": float(on.mean()), "mean_off_deg": float(off.mean()),
           "sigma_base_deg": s, "previous_value_deg": 0.005}
    json.dump(out, open(os.path.join(cache, "reach_basefloor.json"), "w"), indent=1)
    print(f"  paired rms difference {s:.4f} +/- {s/np.sqrt(2*n):.4f} deg (n = {n}, {len(days)} epochs); "
          f"scatter with/without delay errors {on.std(ddof=1):.4f} / {off.std(ddof=1):.4f} deg")
    print(f"[basefloor] {time.time()-t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["conditional", "survey", "floorcheck", "campaign",
                                                       "basefloor", "coverages"])
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--coverage", default="X+Ku+K in A and B")
    ap.add_argument("--years", type=float, default=4.4)
    ap.add_argument("--zthr", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=1.697)
    ap.add_argument("--cache", default="cache")
    a = ap.parse_args()
    a.cache = b1608_cache(a.cache)               # "cache" -> caches/B1608+656, "cache_2def" -> its sub-folder
    if a.stage == "conditional":
        stage_conditional(a.cache, a.coverage, a.years)
    elif a.stage == "survey":
        stage_survey(a.cache, a.coverage, a.years, a.zthr, a.beta)
    elif a.stage == "campaign":
        stage_campaign(a.cache, a.coverage)
    elif a.stage == "basefloor":
        stage_basefloor(a.cache, a.n)
    elif a.stage == "coverages":
        stage_coverages(a.cache)
    else:
        stage_floorcheck(a.cache, a.n)
