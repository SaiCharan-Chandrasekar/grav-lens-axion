"""
run_survey.py  (quantization-test codebase)
===========================================

SURVEY CALCULATION: expected sensitivity of future quad surveys to the anomaly coefficient E/N
of a single axion-string species. Block S feeds the single-system forecast
(main_figures/fig2_single_quad, figS_quad_floor); blocks P and V are the population maps and
validation of revision 4 of the quantization test.

FRAMEWORK
    One population likelihood, used for detection, exclusion, false candidates and selection:
        L(q, xi) = prod_j [ (1 - p_j(xi)) f_0j(D_j | eta) + p_j(xi) f_1j(D_j | q, eta) ],
        ln L(q, xi) - ln L(q, 0) = sum_j ln[1 + p_j(xi) (r_j(q) - 1)],   r_j = f_1j / f_0j,
    with p_j(xi) = p_1 xi from AHH Eq. (6.2) for a quad of effective size beta_eff = 1.697''
    (half the hull perimeter of a 1.2'' cross quad), one common quantum q = (alpha_EM/2) E/N
    (N_DW = 1, one species), and the per-target model of survey_model.py (error model of
    CLASS B1608+656, exported by export_target_inputs.py). Every target is observed and enters
    the likelihood, so there is no selection normalization; "candidates" (max_q r_j >= 100) are
    reported only as a diagnostic (selection efficiency, expected false candidates).
      Nuisance     eta = (sigma_a, f_out) profiled over the three populations of POPS (composite
                   null: threshold = largest of the three calibrated thresholds). A continuous
                   profile of sigma_a is required for a calibrated test when the true population
                   lies between the alternatives (block V).
      Discovery    T_0 = 2 max_{q, xi, eta} [ln L(q, xi, eta) - max_eta ln L(., 0, eta)], threshold at the survey-wide
                   false-alarm probability 1.35e-3 (one-sided 3 sigma, labelled "global 3 sigma"),
                   calibrated on string-free surveys; the look-elsewhere effect over q and xi is
                   included because T_0 maximizes over the whole grid. A 5 sigma statement
                   (2.87e-7) is NOT computed: it needs a separate tail calculation.
      Exclusion    Feldman-Cousins (unified) construction on the same likelihood: (q, xi) is
                   excluded at 95% when t(q, xi) = 2[max ln L - ln L(q, xi)] exceeds its 95%
                   quantile under (q, xi); the expected exclusion uses the median of t over
                   string-free surveys. Without false candidates and with full efficiency it
                   reduces to N p eps = 3.09 (the Feldman-Cousins value for n = 0, b = 0), the
                   zero-background limit of the quad codebase's N p eps = 3 (block V checks it).

BLOCKS
    S  single target: detection efficiency at false-alarm probability 1.35e-3 per
       target after profiling over the admissible patterns, winding sense and q; pattern-
       identification probability; conditional 95% upper limit with the pattern profiled; for
       the five source-structure scenarios and two within-epoch Faraday widths, against E/N and
       total on-source time.                                        2.2 min measured, 1 core
    P  population maps: discovery power and expected exclusion in the (E/N, xi)
       plane for N = 150, 1500, 15000 targets at a fixed total budget of 1500 x 1008 h, for three
       nuisance populations; selection efficiency; expected false candidates; Monte Carlo
       uncertainty (binomial and threshold); budget curves (power against xi for E/N = 1 and
       8/3 at N = 150 ... 15000, fixed budget).                    64 min measured, 2 cores
    V  validation: binned against exact likelihood; fresh simulation of the false-alarm
       probability; a population outside the profiled family; eta fixed while the data come
       from another population; zero-background limit.             31 min measured, 1 core

USAGE
    python run_survey.py                 compute blocks missing from the cache, write the results
    python run_survey.py --blocks S P    compute (or recompute) the named blocks
    python run_survey.py --plot-only     write results_survey.json from the cache only
    python run_survey.py --workers 2     processes for blocks P and B (default: 2)

OUTPUTS
    caches/common/survey_cache.json, reports/common/results_survey.json

REQUIREMENTS
    numpy, scipy; survey_model.py, unified_constants.py, paths.py,
    caches/common/inputs/survey_target_inputs.npz. Peak memory ~1 GB per worker. All Monte Carlo is seeded.
    Runtimes measured in a 2-core x86-64 cloud container; one core roughly doubles P.
"""

import os, json, time, argparse
import numpy as np
from multiprocessing import Pool

from unified_constants import (CHI_QUANTUM_DEG, string_crossing_probability, SURVEY_BETA_EFF_ARCSEC)
from survey_model import Target, SCEN_NAMES, BAND_EPOCHS, K, SHARES, TEMPL

from paths import CACHE_COMMON, REPORTS_COMMON

CACHE = os.path.join(CACHE_COMMON, "survey_cache.json")

FAP_TARGET = 1.35e-3                     # per-target false-alarm probability (figure 19)
FAP_SURVEY = 1.35e-3                     # survey-wide, global 3 sigma (figure 20)
CAND_LOG_R = np.log(100.0)               # candidate: max_q r_j >= 100 (diagnostic only)
T_NOMINAL = 16.0                         # h per band per epoch: 63 x 16 = 1008 h on source
BUDGET_HR = 1500 * BAND_EPOCHS * T_NOMINAL      # 1.512e6 h
P1 = string_crossing_probability(SURVEY_BETA_EFF_ARCSEC, 1.0)   # p per unit xi

# single target
S_CASES = [("no microlensing", 0, 0.0), ("ordered, 1 pc", 1, 0.0), ("ordered, 0.1 pc", 2, 0.0),
           ("tangled thick, 1 pc", 3, 0.0), ("tangled thin, 1 pc", 4, 0.0),
           ("ordered, 1 pc, tau = 0.25 deg", 1, 0.25), ("ordered, 1 pc, tau = 0.7 deg", 1, 0.7)]
S_T = 2.0 ** np.linspace(0.0, 8.0, 33)            # h per band per epoch (1 ... 256)
S_EN = np.logspace(-1.0, np.log10(30.0), 49)

# population
POPS = {"clean": {"sigma_a": 0.0, "f_out": 1e-3},
        "moderate": {"sigma_a": 0.05, "f_out": 1e-2},
        "adverse": {"sigma_a": 0.10, "f_out": 5e-2}}
REF_SCEN = 1                                         # ordered source, 1 pc, tau = 0
N_MAP = [150, 1500, 15000]
N_BUDGET = [150, 500, 1500, 5000, 15000]
EN_AN = np.logspace(np.log10(0.05), np.log10(30.0), 37)       # analysis grid of E/N
XI_AN = np.logspace(0.0, 4.5, 28)                             # analysis grid of xi (plus xi = 0)
I_EN_TRUE = np.arange(0, 37, 2)                               # true grid: every other point
I_XI_TRUE = np.arange(1, 28, 2)
EN_BUDGET = [1.0, 8.0 / 3.0]
LO, HI, DX = -20.0, 10.0, 0.01                                # log r binning
NB = int(round((HI - LO) / DX))
M_NULL, NB_KEEP, M_THR = 1_200_000, 600_000, 20_000      # stratum A_lo; threaded pools
M_NULL_HI, NB_KEEP_HI = 300_000, 300_000                 # stratum A_hi (rare Gaussian fluctuations)
M_NULL_B, NB_KEEP_B = 300_000, 200_000                   # stratum B (one anomalous image)
N_FRESH = 10_000                                         # fresh surveys in block V
N_NULL_SURVEYS, N_KEEP_NULL, N_SIM = 40_000, 2_000, 200


def t_of_n(n):
    """Hours per band per epoch when the budget is shared by n targets."""
    return BUDGET_HR / (BAND_EPOCHS * n)


# =======================================================================================
# BLOCK S: single target
# =======================================================================================
def block_s():
    rng = np.random.default_rng(1901)
    nC, nT, nE = len(S_CASES), len(S_T), len(S_EN)
    eff = np.zeros((nC, nT, nE)); idj = np.zeros((nC, nT, nE))
    lam_c = np.zeros((nC, nT)); ul = np.zeros((nC, nT)); sig_k = np.zeros((nC, nT, K))
    for ic, (lab, sc, tau) in enumerate(S_CASES):
        tg = Target(scen=sc, tau_deg=tau)
        for it, t in enumerate(S_T):
            tg.set_time(t)
            lam0, _ = tg.lam(tg.simulate(2_000_000, rng))
            lam_c[ic, it] = np.quantile(lam0, 1.0 - FAP_TARGET)
            ul[ic, it] = tg.ul95_profiled(); sig_k[ic, it] = tg.sigma_k
            n = 20000
            noise = tg.simulate(n, rng)
            k = rng.choice(K, n, p=SHARES)
            s = rng.choice([-1.0, 1.0], n)
            for ie, en in enumerate(S_EN):
                d = noise + (s * en * CHI_QUANTUM_DEG)[:, None] * TEMPL[k]
                lam, kh = tg.lam(d)
                det = lam >= lam_c[ic, it]
                eff[ic, it, ie] = det.mean(); idj[ic, it, ie] = (det & (kh == k)).mean()
        i16 = int(np.argmin(abs(S_T - T_NOMINAL)))
        e50 = np.interp(0.5, eff[ic, i16], S_EN)
        print(f"   {lab:32s} lambda_c(16 h) {lam_c[ic, i16]:.2f}  eff=0.5 at E/N {e50:.2f}  "
              f"E/N95 (conditional) {ul[ic, i16]:.2f}")
    return {"cases": [c[0] for c in S_CASES], "t_hr": S_T.tolist(), "T_hr": (BAND_EPOCHS * S_T).tolist(),
            "EN": S_EN.tolist(), "eff": eff.tolist(), "id_joint": idj.tolist(), "lam_c": lam_c.tolist(),
            "ul95": ul.tolist(), "sigma_k_deg": sig_k.tolist(), "fap": FAP_TARGET, "n_mc": 20000}


# =======================================================================================
# Population machinery
# =======================================================================================
# eta (the nuisance population) is profiled over the three alternatives of POPS: every
# target carries, for each analysis population m, its log r_m(q) on the analysis grid and
# ln f_0(D | eta_m). Then
#   ln L(q, xi, m) = F_m + L_m(q, xi),  F_m = sum_j ln f_0(D_j | eta_m),
#   L_m(q, xi) = sum_j ln[1 + p(xi)(r_jm(q) - 1)],
#   T_0 = 2 [max_{q, xi, m} ln L - max_m F_m]                       (discovery)
#   t(q, xi) = 2 [max_{q', xi', m} ln L - max_m ln L(q, xi, m)]     (Feldman-Cousins)
# The null is composite (eta unknown): the discovery threshold for N targets is the largest
# of the three thresholds calibrated under each population, so the false-alarm probability is
# at most 1.35e-3 for every population of the family.
# Pools are STRATIFIED by whether a target carries an anomalous image, because in the clean
# population the tail of T_0 comes from the rare anomalous images that mimic a single-image
# winding pattern: stratum A (no anomalous image, weight 1 - f_out) and stratum B (one
# anomalous image, weight f_out) are simulated separately and mixed with their weights.
POP_LIST = list(POPS)
NM, NQ = len(POP_LIST), None


def _bins(lr):
    return np.clip(((lr - LO) / DX).astype(np.int64), 0, NB - 1).astype(np.int16)


def _ftab():
    """f(bin, xi) = ln[1 + p(xi)(r - 1)] at the bin centres, (NB, n_xi)."""
    x = LO + DX * (np.arange(NB) + 0.5)
    p = P1 * XI_AN
    return np.logaddexp(np.log1p(-p)[None, :], np.log(p)[None, :] + x[:, None])


FTAB = _ftab()
LP, L1P = np.log(P1 * XI_AN), np.log1p(-P1 * XI_AN)
QAN = EN_AN * CHI_QUANTUM_DEG
NQ = EN_AN.size
OFFS = (np.arange(NM * NQ) * NB).astype(np.int64).reshape(NM, NQ)


def _analysis(t, pops=None):
    return [_make_target(p, t) for p in (pops or POP_LIST)]


def _rows(d, an):
    """Per target: log r for every analysis population (n, NM, NQ) and ln f_0 (n, NM)."""
    lr = np.stack([a.log_r(d, QAN) for a in an], 1)
    lf = np.stack([a.log_f0(d) for a in an], 1)
    return lr, lf


def _tail_L(lr):
    """Exact contribution of tail targets: (NM, NQ, n_xi)."""
    if lr.shape[0] == 0:
        return 0.0
    return np.logaddexp(L1P[None, None, None, :], LP[None, None, None, :] + lr[..., None].astype(float)).sum(0)


def _stratum(tg, an, rng, m, q_deg, outlier, keep, i_true, r2_range=None, chunk=100_000):
    bulk_b, bulk_f, tail_r, tail_f, ncand, nb = [], [], [], [], 0, 0
    for s in range(0, m, chunk):
        n = min(chunk, m - s)
        lr, lf = _rows(tg.simulate(n, rng, q_deg=q_deg, outlier=outlier, r2_range=r2_range), an)
        ncand += int((lr[:, i_true].max(1) >= CAND_LOG_R).sum())
        tl = lr.max(axis=(1, 2)) > HI
        tail_r.append(lr[tl].astype(np.float32)); tail_f.append(lf[tl])
        if nb < keep:
            b = _bins(lr[~tl])[: keep - nb]; bulk_b.append(b); bulk_f.append(lf[~tl][: keep - nb]); nb += b.shape[0]
    cat = lambda x, shp: np.concatenate(x) if x else np.zeros(shp)
    return {"bulk": cat(bulk_b, (0, NM, NQ)).astype(np.int16), "bulk_f": cat(bulk_f, (0, NM)),
            "tail": cat(tail_r, (0, NM, NQ)).astype(np.float32), "tail_f": cat(tail_f, (0, NM)),
            "f_tail": sum(x.shape[0] for x in tail_r) / m, "f_cand": ncand / m}


R2_SPLIT = 20.0         # whitened |d|^2 splitting the no-anomaly targets (P(chi2_3 > 20) = 1.7e-4)


def _pool(tg, an, rng, i_true, q_deg=0.0, threaded=False):
    """Pool of targets from the data-generating model tg, analysed with the populations an.
    Null pools have three strata with weights: A_lo (no anomalous image, |d|^2 <= 20),
    A_hi (no anomalous image, |d|^2 > 20) and B (one anomalous image). Threaded pools are
    simulated directly (their tails are common)."""
    from scipy.stats import chi2
    if threaded:
        S = _stratum(tg, an, rng, M_THR, q_deg, None, M_THR, i_true)
        return {"strata": [S], "w": np.array([1.0]), "f_cand": S["f_cand"]}
    p_hi = float(chi2.sf(R2_SPLIT, 3)); f = tg.f
    strata = [_stratum(tg, an, rng, M_NULL, 0.0, False, NB_KEEP, i_true, r2_range=(0.0, R2_SPLIT)),
              _stratum(tg, an, rng, M_NULL_HI, 0.0, False, NB_KEEP_HI, i_true, r2_range=(R2_SPLIT, np.inf))]
    w = [(1 - f) * (1 - p_hi), (1 - f) * p_hi]
    if f > 0:
        strata.append(_stratum(tg, an, rng, M_NULL_B, 0.0, True, NB_KEEP_B, i_true)); w.append(f)
    w = np.array(w)
    return {"strata": strata, "w": w, "f_cand": float(sum(wi * s_["f_cand"] for wi, s_ in zip(w, strata)))}


def _draw(rng, st, n, rows_b, rows_f, tails_r, tails_f):
    if n <= 0:
        return
    nt = rng.binomial(n, st["f_tail"]) if st["tail"].shape[0] else 0
    if n - nt:
        i = rng.integers(0, st["bulk"].shape[0], n - nt); rows_b.append(st["bulk"][i]); rows_f.append(st["bulk_f"][i])
    if nt:
        i = rng.integers(0, st["tail"].shape[0], nt); tails_r.append(st["tail"][i]); tails_f.append(st["tail_f"][i])


def _survey(rng, N, null, thr=None, n_thr=0):
    """Returns (F (NM,), L (NM, NQ, n_xi)) for one simulated survey."""
    rows_b, rows_f, tails_r, tails_f = [], [], [], []
    for pool, n in ((null, N - n_thr), (thr, n_thr)):
        if pool is None or n <= 0:
            continue
        cnt = rng.multinomial(n, pool["w"]) if len(pool["w"]) > 1 else [n]
        for st, k in zip(pool["strata"], cnt):
            _draw(rng, st, int(k), rows_b, rows_f, tails_r, tails_f)
    b = np.concatenate(rows_b).astype(np.int64) + OFFS[None, :, :]
    cnt = np.bincount(b.ravel(), minlength=NM * NQ * NB).reshape(NM * NQ, NB)
    L = (cnt @ FTAB).reshape(NM, NQ, -1)
    F = np.concatenate(rows_f).sum(0)
    if tails_r:
        L = L + _tail_L(np.concatenate(tails_r)); F = F + np.concatenate(tails_f).sum(0)
    return F, L


def _stats(F, L, cells=None):
    """T_0 and, optionally, the Feldman-Cousins t at the given (iq, ix) cells."""
    tot = F[:, None, None] + L
    best = max(float(tot.max()), float(F.max()))
    t0 = 2.0 * (best - float(F.max()))
    if cells is None:
        return t0, None
    return t0, 2.0 * (best - tot.max(0))


def _make_target(pop, t):
    P = POPS[pop]
    return Target(scen=REF_SCEN, sigma_a_deg=P["sigma_a"], f_out=P["f_out"]).set_time(t)


def _null_stage(args):
    """Stage 1: string-free calibration of one (population, N)."""
    pop, N, seed = args
    t0_ = time.time(); rng = np.random.default_rng(seed)
    t = t_of_n(N); an = _analysis(t); tg = _make_target(pop, t); it = POP_LIST.index(pop)
    null = _pool(tg, an, rng, it)
    T0 = np.empty(N_NULL_SURVEYS); tfc = []
    for i in range(N_NULL_SURVEYS):
        F, L = _survey(rng, N, null)
        t0, tf = _stats(F, L, cells=(i < N_KEEP_NULL))
        T0[i] = t0
        if i < N_KEEP_NULL:
            tfc.append(tf)
    c = float(np.quantile(T0, 1.0 - FAP_SURVEY))
    boot = [np.quantile(rng.choice(T0, T0.size), 1.0 - FAP_SURVEY) for _ in range(200)]
    print(f"   null [{pop:8s} N={N:6d}] false cand {N * null['f_cand']:.2f}, c {c:.2f}+-{np.std(boot):.2f}, "
          f"{time.time() - t0_:.0f} s", flush=True)
    return {"pop": pop, "N": N, "c": c, "c_err": float(np.std(boot)), "false_cand": N * null["f_cand"],
            "f_tail_strata": [st["f_tail"] for st in null["strata"]], "w_strata": null["w"].tolist(),
            "med_tfc": np.median(np.array(tfc), 0).tolist(), "T0_q99": float(np.quantile(T0, 0.99))}


def _power_stage(args):
    """Stage 2: power maps, expected exclusion, selection efficiency and budget curves."""
    pop, N, do_map, seed, c_disc, c_err, med_tfc = args
    t0_ = time.time(); rng = np.random.default_rng(seed)
    t = t_of_n(N); an = _analysis(t); tg = _make_target(pop, t); it = POP_LIST.index(pop)
    null = _pool(tg, an, rng, it)
    med_tfc = np.array(med_tfc)
    en_list = (list(EN_AN[I_EN_TRUE]) if do_map else []) + EN_BUDGET
    thr_pools = {round(en, 8): _pool(tg, an, rng, it, q_deg=en * CHI_QUANTUM_DEG, threaded=True) for en in en_list}
    out = {"pop": pop, "N": N, "t_hr": t, "T_target_hr": BAND_EPOCHS * t, "c_disc": c_disc, "c_disc_err": c_err,
           "sel_eff": {"EN": en_list, "eps": [thr_pools[round(e, 8)]["f_cand"] for e in en_list]}}
    if do_map:
        nE, nX = I_EN_TRUE.size, I_XI_TRUE.size
        power = np.zeros((nE, nX)); pw_lo = np.zeros_like(power); pw_hi = np.zeros_like(power)
        c95 = np.zeros((nE, nX)); excl = np.zeros((nE, nX), bool)
        for a, ie in enumerate(I_EN_TRUE):
            thr = thr_pools[round(EN_AN[ie], 8)]
            for b_, ix in enumerate(I_XI_TRUE):
                T0 = np.empty(N_SIM); tf = np.empty(N_SIM)
                for s in range(N_SIM):
                    F, L = _survey(rng, N, null, thr, rng.binomial(N, P1 * XI_AN[ix]))
                    T0[s], tfa = _stats(F, L, cells=True); tf[s] = tfa[ie, ix]
                power[a, b_] = np.mean(T0 >= c_disc)
                pw_lo[a, b_] = np.mean(T0 >= c_disc + c_err); pw_hi[a, b_] = np.mean(T0 >= c_disc - c_err)
                c95[a, b_] = np.quantile(tf, 0.95); excl[a, b_] = med_tfc[ie, ix] > c95[a, b_]
        out.update({"power": power.tolist(), "power_lo": pw_lo.tolist(), "power_hi": pw_hi.tolist(),
                    "c95": c95.tolist(), "excluded": excl.tolist()})
    out["budget"] = {}
    for en in EN_BUDGET:
        thr = thr_pools[round(en, 8)]
        out["budget"][f"{en:.4f}"] = [float(np.mean([_stats(*_survey(rng, N, null, thr, rng.binomial(N, P1 * xi)))[0]
                                                     >= c_disc for _ in range(N_SIM)])) for xi in XI_AN]
    out["runtime_s"] = time.time() - t0_
    print(f"   power [{pop:8s} N={N:6d}] {out['runtime_s']:.0f} s", flush=True)
    return out


def block_p(workers):
    seeds = {(pop, N): 2000 + 10 * i + j for i, pop in enumerate(POP_LIST) for j, N in enumerate(N_BUDGET)}
    jobs = sorted([(pop, N, seeds[(pop, N)]) for pop in POP_LIST for N in N_BUDGET], key=lambda j: -j[1])
    with Pool(workers) as pool:
        nulls = {(r["pop"], r["N"]): r for r in pool.map(_null_stage, jobs, chunksize=1)}
    c_n = {N: max(nulls[(p, N)]["c"] for p in POP_LIST) for N in N_BUDGET}
    ce_n = {N: max(nulls[(p, N)]["c_err"] for p in POP_LIST) for N in N_BUDGET}
    jobs2 = sorted([(pop, N, N in N_MAP, seeds[(pop, N)] + 5000, c_n[N], ce_n[N], nulls[(pop, N)]["med_tfc"])
                    for pop in POP_LIST for N in N_BUDGET], key=lambda j: -j[1])
    with Pool(workers) as pool:
        res = pool.map(_power_stage, jobs2, chunksize=1)
    configs = {}
    for r in res:
        k = (r["pop"], r["N"]); n0 = nulls[k]
        r.update({"false_cand": n0["false_cand"], "c_pop": n0["c"], "c_pop_err": n0["c_err"],
                  "f_tail_strata": n0["f_tail_strata"], "w_strata": n0["w_strata"], "T0_q99_null": n0["T0_q99"]})
        configs[f"{r['pop']}|{r['N']}"] = r
    return {"pops": POPS, "ref_scen": SCEN_NAMES[REF_SCEN], "N_map": N_MAP, "N_budget": N_BUDGET,
            "budget_hr": BUDGET_HR, "p1": P1, "beta_eff_arcsec": SURVEY_BETA_EFF_ARCSEC,
            "EN_an": EN_AN.tolist(), "xi_an": XI_AN.tolist(), "i_en_true": I_EN_TRUE.tolist(),
            "i_xi_true": I_XI_TRUE.tolist(), "EN_budget": EN_BUDGET, "fap": FAP_SURVEY, "n_sim": N_SIM,
            "n_null": N_NULL_SURVEYS, "cand_r": 100.0, "eta": "profiled over the three populations",
            "c_N": {str(N): c_n[N] for N in N_BUDGET}, "configs": configs}


# =======================================================================================
# BLOCK V: validation
# =======================================================================================
def _fresh_T0(rng, N, tg, an):
    lr, lf = _rows(tg.simulate(N, rng), an)
    L = np.logaddexp(L1P[None, None, None, :], LP[None, None, None, :] + lr[..., None]).sum(0)
    return _stats(lf.sum(0), L)[0], lr, lf


def block_v(P):
    rng = np.random.default_rng(4242)
    out = {}
    N = 1500; t = t_of_n(N); an = _analysis(t); c_N = P["c_N"][str(N)]
    tg = _make_target("clean", t)
    # (1) binned against exact likelihood on identical simulated surveys
    diffs = []
    for s in range(200):
        nthr = rng.binomial(N, P1 * 3000.0) if s % 2 else 0
        d = tg.simulate(N - nthr, rng)
        if nthr:
            d = np.vstack([d, tg.simulate(nthr, rng, q_deg=1.0 * CHI_QUANTUM_DEG)])
        lr, lf = _rows(d, an)
        exact = _stats(lf.sum(0), np.logaddexp(L1P[None, None, None, :], LP[None, None, None, :] + lr[..., None]).sum(0))[0]
        tl = lr.max(axis=(1, 2)) > HI
        b = _bins(lr[~tl]).astype(np.int64) + OFFS[None, :, :]
        cnt = np.bincount(b.ravel(), minlength=NM * NQ * NB).reshape(NM * NQ, NB)
        L = (cnt @ FTAB).reshape(NM, NQ, -1) + (_tail_L(lr[tl]) if tl.any() else 0.0)
        diffs.append(abs(exact - _stats(lf.sum(0), L)[0]))
    out["binning_max_abs_dT0"] = float(np.max(diffs)); out["binning_median_abs_dT0"] = float(np.median(diffs))
    # (2) false-alarm probability of the pooled threshold, by fresh simulation (clean population)
    n_fresh = N_FRESH
    t0f = np.array([_fresh_T0(rng, N, tg, an)[0] for _ in range(n_fresh)])
    c_clean = P["configs"][f"clean|{N}"]["c_pop"]
    out.update({"fresh_n": n_fresh, "fresh_fap_at_c_clean": float(np.mean(t0f >= c_clean)),
                "fresh_fap_at_c_N": float(np.mean(t0f >= c_N)), "fresh_q99": float(np.quantile(t0f, 0.99)),
                "pooled_q99": P["configs"][f"clean|{N}"]["T0_q99_null"], "c_clean": c_clean, "c_N": c_N})
    # (3) a population outside the profiled family (between clean and moderate)
    mid = Target(scen=REF_SCEN, sigma_a_deg=0.025, f_out=5e-3).set_time(t)
    n_mid = N_FRESH // 2
    t0m = np.array([_fresh_T0(rng, N, mid, an)[0] for _ in range(n_mid)])
    out["outside_family_fap_at_c_N"] = float(np.mean(t0m >= c_N)); out["outside_family_n"] = n_mid
    # (4) eta fixed at clean while the data are moderate (the revision-4 preliminary failure)
    anC = _analysis(t, ["clean"]); tgM = _make_target("moderate", t)
    t0x = np.array([_fresh_T0(rng, N, tgM, anC)[0] for _ in range(300)])
    out["fixed_eta_fap_at_c_N"] = float(np.mean(t0x >= c_N))
    # (5) zero-background limit: N p1 xi eps at the edge of the expected exclusion, largest E/N
    cfg = P["configs"][f"clean|{N}"]; ex = np.array(cfg["excluded"]); xi_t = XI_AN[I_XI_TRUE]
    br = []
    for a, ie in enumerate(I_EN_TRUE):
        if EN_AN[ie] < 5.0 or not ex[a].any():
            continue
        j = int(np.argmax(ex[a])); eps = cfg["sel_eff"]["eps"][a]
        br.append([float(EN_AN[ie]), float(N * P1 * xi_t[max(j - 1, 0)] * eps), float(N * P1 * xi_t[j] * eps)])
    out["zero_background_bracket"] = br
    print("   binning |dT0| max {binning_max_abs_dT0:.3g}, median {binning_median_abs_dT0:.3g}".format(**out))
    print(f"   fresh FAP (n={n_fresh}) at c_clean {c_clean:.2f}: {out['fresh_fap_at_c_clean']:.2e}; at c_N {c_N:.2f}: "
          f"{out['fresh_fap_at_c_N']:.2e}; 0.99 quantile fresh {out['fresh_q99']:.2f} pooled {out['pooled_q99']:.2f}")
    print(f"   outside the family (sigma_a 0.025, f 5e-3): FAP {out['outside_family_fap_at_c_N']:.2e} (n={n_mid})")
    print(f"   eta fixed at clean, moderate data: FAP {out['fixed_eta_fap_at_c_N']:.3f}")
    print(f"   zero-background bracket (E/N, N p eps below, at the edge): {np.round(br, 2).tolist()}")
    return out


# =======================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="*", default=None)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    want = set(a.blocks) if a.blocks is not None else {b for b in "SPV" if b not in cache}
    if a.plot_only:
        want = set()
    if "S" in want:
        print("BLOCK S: single target"); t0 = time.time(); cache["S"] = block_s()
        cache["S"]["runtime_s"] = time.time() - t0; json.dump(cache, open(CACHE, "w"))
    if "P" in want:
        print("BLOCK P/B: population maps and budget curves"); t0 = time.time()
        cache["P"] = block_p(a.workers); cache["P"]["runtime_s"] = time.time() - t0
        json.dump(cache, open(CACHE, "w"))
    if "V" in want:
        print("BLOCK V: validation"); t0 = time.time(); cache["V"] = block_v(cache["P"])
        cache["V"]["runtime_s"] = time.time() - t0; json.dump(cache, open(CACHE, "w"))
    json.dump(cache, open(os.path.join(REPORTS_COMMON, "results_survey.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
