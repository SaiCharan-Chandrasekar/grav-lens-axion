"""
run_quantization.py  (quantization-test codebase)
=================================================

MASTER SCRIPT of the quantization test for multiply imaged quasars: figures 14-17. Figure 13
(the degeneracy on the real B1152+199 data) is produced by run_degeneracy.py.

USAGE
    python run_quantization.py              compute any block missing from the cache, then plot
    python run_quantization.py --recompute  discard the cache
    python run_quantization.py --plot-only  plot from the cache only

REQUIREMENTS
    numpy, scipy, matplotlib; quantization_test.py, quant_geometry.py, unified_constants.py,
    make_figures_quantization.py, paths.py.

OUTPUTS
    plots/supplemental_figures/common/QT_fig14 ... QT_fig17  (.png and .pdf)
    caches/common/quantization_cache_v2.json, reports/common/results_quantization.json

WHAT CHANGED
    1. Straight-string prior: winding patterns are the linearly separable bipartitions of the
       image positions (Cover's function-counting theorem: N(N-1)/2 of them), weighted by the
       Crofton measure of lines producing each cut (quant_geometry.py). Non-separable patterns
       are vetoed in the test statistic.
    2. Tail requirement: per-system false-positive rates are computed directly from the tails
       of the test statistic, for both nuisance classes, against the survey requirement.
    3. Ambient axion radiation (AHH Eqs. 4.5 and 4.21): (E/N)_max = 113 xi^(-1/2) caps the
       quantum q = (alpha_EM/2)(E/N) at a given string density, so the survey statement is
       solved self-consistently in xi (revision 4; revision 3.2 used 94 xi^(-1/2), read from
       AHH Fig. 10, 17% low).

BLOCKS
    A  legacy ceiling diagnosis (kept in the cache for the record; not plotted)
    G  geometry table: Cover counts, Crofton weights, ceilings
    B  single system vs continuous scatter, geometric veto, several configurations (figure 15)
    C  outlier ceiling vs n, Crofton prior, analytic and Monte Carlo (figure 16a)
    D  CONDITIONAL common-quantum stacking vs outliers, cross quad (figure 16b)
    E  CONDITIONAL false-positive tails at fixed string efficiency (figure 17a)
    F  CONDITIONAL survey requirement with the ambient bound (figure 17b)
    H  SUPERSEDED in revision 4 (kept in the cache for the record, not recomputed or plotted):
       the step-coincidence population test of revision 3. The population analysis is now the
       mixture likelihood of run_survey.py (figures 19 and 20).

RUNTIME
    blocks A-E: ~15 min on one core (cached); block F: < 1 s.

CONDITIONAL VERSUS UNCONDITIONAL
    Blocks B-F assume the threaded systems are already identified: their AUCs and tail rates
    are conditional results. Block H does not: a survey's quads are selected on the data, the
    non-threaded population supplies false candidates, and discovery requires a common
    quantum among the selected candidates beyond what the no-string survey produces.
"""

import os, sys, json, argparse
import numpy as np

from unified_constants import CHI_QUANTUM_DEG
from unified_constants import string_crossing_probability, en_max_ambient, SURVEY_BETA_EFF_ARCSEC
from quantization_test import (Q_TRUE_DEG, auc, single_system_stat, simulate_string,
                               simulate_continuous, simulate_outlier, stat_geo,
                               simulate_string_geo, stacked_geo)
from quant_geometry import CONFIGS, pattern_table, outlier_ceiling_geo

from paths import CACHE_COMMON, REPORTS_COMMON

CACHE_DIR = CACHE_COMMON
CACHE_PATH = os.path.join(CACHE_DIR, "quantization_cache_v2.json")
LEGACY_CACHE = os.path.join(CACHE_DIR, "quantization_cache.json")     # revision 3; only if block A is missing
OUTDIR = REPORTS_COMMON
os.makedirs(CACHE_DIR, exist_ok=True)

LEGACY_SIGMA_A = 3.0
SURVEY = {"n_lens": 1.0e5, "f_pol": 0.05, "f_quad": 0.30, "beta_arcsec": SURVEY_BETA_EFF_ARCSEC}
# beta_arcsec: effective size of a survey quad = half its hull perimeter, sqrt(2) x 1.2'' (rev. 4;
# revision 3.2 used the 1.2'' separation itself, which understates p by sqrt(2) for a cross quad)
N_QUAD = SURVEY["n_lens"] * SURVEY["f_pol"] * SURVEY["f_quad"]
GEO_CONFIGS = ["cross", "fold", "cusp", "ring4+center", "ring6", "ring8"]
QS_GRID = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.35]
N_GRID = [1, 2, 3, 5, 8, 12, 20, 30]
TPR_OP = 0.30


def sec(t):
    print("\n" + "=" * 96 + "\n" + t + "\n" + "=" * 96)


def block_a():
    q = Q_TRUE_DEG

    def lattice_residual(v, sig, qg=np.linspace(0.3, 12.0, 400), nmax=2):
        n = np.clip(np.round(v[:, None] / qg[None, :]), -nmax, nmax)
        return float(np.sqrt(np.mean(((v[:, None] - n * qg[None, :]) / sig) ** 2, 0)).min())

    def legacy_run(sig_pair, prior, n_trial=600, seed=5):
        rng = np.random.default_rng(seed)
        s_stat, n_stat = [], []
        for _ in range(n_trial):
            if prior == "legacy":
                w = rng.integers(-2, 3, 4)
            else:
                w = rng.integers(0, 2, 4)
                while w.min() == w.max():
                    w = rng.integers(0, 2, 4)
            pt = np.array([w[0] - w[j] for j in (1, 2, 3)], float) * q
            s_stat.append(lattice_residual(pt + rng.normal(0, sig_pair, 3), sig_pair))
            a = rng.normal(0, LEGACY_SIGMA_A, 4)
            pn = np.array([a[0] - a[j] for j in (1, 2, 3)])
            n_stat.append(lattice_residual(pn + rng.normal(0, sig_pair, 3), sig_pair))
        return auc(np.array(s_stat), np.array(n_stat))

    sig_pair = [2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02]
    out = {"sigma_pair": sig_pair, "legacy_prior": [], "binary_prior": [], "exact": []}
    rng = np.random.default_rng(9)
    for sp in sig_pair:
        out["legacy_prior"].append(legacy_run(sp, "legacy"))
        out["binary_prior"].append(legacy_run(sp, "binary"))
        si = sp / np.sqrt(2.0)                    # per-image noise from per-pair noise
        s = single_system_stat(simulate_string(20000, 4, si, rng, prior="bernoulli"), si)
        c = single_system_stat(simulate_continuous(20000, 4, si, LEGACY_SIGMA_A, rng), si)
        out["exact"].append(auc(s, c))
        print(f"   sigma_pair={sp:5.2f}  legacy {out['legacy_prior'][-1]:.3f}  "
              f"binary prior {out['binary_prior'][-1]:.3f}  exact {out['exact'][-1]:.3f}")

    w = np.random.default_rng(0).integers(-2, 3, (200000, 4))
    d = np.abs(w[:, [0]] - w[:, 1:])
    out["frac_beyond_clip"] = float(np.mean((d > 2).any(1)))
    vals, cnt = np.unique(d.ravel(), return_counts=True)
    out["pair_diff_hist"] = {"values": vals.tolist(), "fraction": (cnt / cnt.sum()).tolist()}
    out["params"] = {"q": q, "sigma_a_legacy": LEGACY_SIGMA_A}
    return out




def _tab(name):
    return pattern_table(CONFIGS[name], n_phi=3600)


def block_g():
    out = {}
    for name in list(CONFIGS):
        t = _tab(name)
        out[name] = {"n": t["n"], "n_admissible": t["n_admissible"], "n_all": t["n_all"],
                     "f1": t["f1"], "h": t["h"], "ceiling": outlier_ceiling_geo(t),
                     "crofton_over_perimeter": t["total_measure"] / t["perimeter"]}
        print(f"   {name:14s} n={t['n']:2d} admissible {t['n_admissible']:3d}/{t['n_all']:4d} "
              f"f1={t['f1']:.3f} h={t['h']:.2f} ceiling={outlier_ceiling_geo(t):.3f}")
    return out


def block_b():
    ratio = np.logspace(-2.3, 0.3, 14)
    rng = np.random.default_rng(121)
    q = Q_TRUE_DEG
    out = {"ratio": ratio.tolist(), "configs": GEO_CONFIGS, "auc": {}, "auc_contiguous_cross": []}
    for name in GEO_CONFIGS:
        t = _tab(name); row = []
        for r in ratio:
            sig = r * q
            s = stat_geo(simulate_string_geo(30000, t, sig, rng), sig, t)
            c = stat_geo(simulate_continuous(30000, t["n"], sig, q, rng), sig, t)
            row.append(auc(s, c))
        out["auc"][name] = row
        print(f"   {name:13s} AUC at sigma/sigma_a=0.1: {np.interp(0.1, ratio, row):.4f}")
    t = _tab("cross")
    for r in ratio:
        sig = r * q
        s = single_system_stat(simulate_string_geo(30000, t, sig, rng), sig)
        c = single_system_stat(simulate_continuous(30000, 4, sig, q, rng), sig)
        out["auc_contiguous_cross"].append(auc(s, c))
    print(f"   cross, no veto     AUC at 0.1: {np.interp(0.1, ratio, out['auc_contiguous_cross']):.4f}")
    return out


def block_c():
    rng = np.random.default_rng(131)
    rows = []
    for n in range(3, 13):
        t = _tab(f"ring{n}")
        rows.append({"config": f"ring{n}", "n": n, "analytic": outlier_ceiling_geo(t),
                     "uniform_cut_reference": 1.0 - 1.0 / (n - 1)})
    for n in range(5, 12, 2):
        t = _tab(f"ring{n-1}+center")
        rows.append({"config": f"ring{n-1}+center", "n": n, "analytic": outlier_ceiling_geo(t),
                     "uniform_cut_reference": 1.0 - 1.0 / (n - 1)})
    for name in ["cross", "fold", "cusp"]:
        t = _tab(name)
        rows.append({"config": name, "n": 4, "analytic": outlier_ceiling_geo(t),
                     "uniform_cut_reference": 2.0 / 3.0})
    for r in rows:
        if r["n"] <= 8:
            t = _tab(r["config"])
            su = stat_geo(simulate_string_geo(40000, t, 0.01, rng), 0.01, t)
            ou = stat_geo(simulate_outlier(40000, t["n"], 0.01, rng), 0.01, t)
            best = auc(su, ou)
            if t["n"] >= 4:                  # a balanced split needs >= 2 images per side
                s = stat_geo(simulate_string_geo(40000, t, 0.01, rng), 0.01, t, balanced=True)
                o = stat_geo(simulate_outlier(40000, t["n"], 0.01, rng), 0.01, t, balanced=True)
                best = max(best, auc(s, o))
            r["mc"] = best
        print(f"   {r['config']:14s} analytic {r['analytic']:.3f}  MC {r.get('mc', float('nan')):.3f}  "
              f"(uniform-cut {r['uniform_cut_reference']:.3f})")
    return {"rows": rows}


def block_d():
    """Common-quantum stacking for a cross quad, grid in q/sigma (sigma = 1, q varies)."""
    rng = np.random.default_rng(141)
    t = _tab("cross")
    T = 1200
    rows = []
    for qs in QS_GRID:
        q = qs
        qg = np.linspace(0.02, 5.0, 250) * q
        for N in N_GRID:
            cs = np.stack([simulate_string_geo(T, t, 1.0, rng, q_deg=q) for _ in range(N)], 1)
            co = np.stack([simulate_outlier(T, 4, 1.0, rng, q_deg=q) for _ in range(N)], 1)
            cc = np.stack([simulate_continuous(T, 4, 1.0, q, rng) for _ in range(N)], 1)
            ts = stacked_geo(cs, 1.0, t, "common", qg)
            rows.append({"q_over_sigma": qs, "N": N,
                         "auc_out": auc(ts, stacked_geo(co, 1.0, t, "common", qg)),
                         "auc_cont": auc(ts, stacked_geo(cc, 1.0, t, "common", qg))})
        r = [x for x in rows if x["q_over_sigma"] == qs]
        print(f"   q/sigma={qs:5.2f}: outliers " + " ".join(f"{x['auc_out']:.2f}" for x in r))
    return {"rows": rows, "N_grid": N_GRID, "qs_grid": QS_GRID}


def block_e():
    """
    False-positive tails at 30% string efficiency, cross quad, balanced and unrestricted.
    30% is below 1 - f1 = 0.41, the largest efficiency the balanced statistic can reach (it
    rejects strings that isolate one image); a 50% operating point would put the threshold in
    the misfit tail and is not meaningful for that statistic.
    """
    rng = np.random.default_rng(151)
    t = _tab("cross")
    T = 200000
    ratios = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
    rows = []
    for r in ratios:
        sig = r                              # q = sigma_a = 1
        row = {"sigma_over_q": r}
        for mode, bal in [("balanced", True), ("unrestricted", False)]:
            s = stat_geo(simulate_string_geo(T, t, sig, rng, q_deg=1.0), sig, t, balanced=bal)
            thr = np.quantile(s, TPR_OP)
            c = stat_geo(simulate_continuous(T, 4, sig, 1.0, rng), sig, t, balanced=bal)
            o = stat_geo(simulate_outlier(T, 4, sig, rng, q_deg=1.0), sig, t, balanced=bal)
            row[f"fpr_cont_{mode}"] = max(float(np.mean(c <= thr)), 1.0 / T)
            row[f"fpr_out_{mode}"] = max(float(np.mean(o <= thr)), 1.0 / T)
        rows.append(row)
        print(f"   sigma/q={r:4.2f}: balanced FPR cont {row['fpr_cont_balanced']:.2e} out "
              f"{row['fpr_out_balanced']:.2e} | unrestricted cont {row['fpr_cont_unrestricted']:.2e} "
              f"out {row['fpr_out_unrestricted']:.2e}")
    return {"rows": rows, "T": T, "n_quad": N_QUAD, "tpr": TPR_OP}


def _n_required(D, qs, target=0.9):
    """N needed for AUC >= target vs outliers at given q/sigma (interpolated, log N)."""
    grid = np.array(D["qs_grid"], float)
    if qs < grid.min():
        return np.inf
    per_q = []
    for g in grid:
        rows = sorted([r for r in D["rows"] if r["q_over_sigma"] == g], key=lambda r: r["N"])
        N = np.array([r["N"] for r in rows], float); a = np.array([r["auc_out"] for r in rows])
        if a.max() < target:
            per_q.append(np.inf); continue
        i = int(np.argmax(a >= target))
        if i == 0:
            per_q.append(N[0]); continue
        f = (target - a[i - 1]) / (a[i] - a[i - 1])
        per_q.append(float(np.exp(np.log(N[i - 1]) + f * (np.log(N[i]) - np.log(N[i - 1])))))
    per_q = np.array(per_q)
    qs_c = min(qs, grid.max())
    fin = np.isfinite(per_q)
    if not fin.any():
        return np.inf
    j = np.searchsorted(grid, qs_c)
    if j == 0:
        return float(per_q[0])
    lo, hi = per_q[j - 1], per_q[min(j, len(grid) - 1)]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.inf
    f = (qs_c - grid[j - 1]) / (grid[min(j, len(grid) - 1)] - grid[j - 1])
    return float(np.exp(np.log(lo) + f * (np.log(hi) - np.log(lo))))


def block_f(D):
    xi = np.logspace(0, 5, 201)
    mu = N_QUAD * np.array([string_crossing_probability(SURVEY["beta_arcsec"], x) for x in xi])
    qmax = CHI_QUANTUM_DEG * en_max_ambient(xi)
    out = {"xi": xi.tolist(), "mu": mu.tolist(), "q_max": qmax.tolist(), "sigmas": {}, "revision": 4,
           "beta_eff_arcsec": SURVEY["beta_arcsec"]}
    for sig in [0.05, 0.1, 0.2, 0.5]:
        n_amb = np.array([_n_required(D, q / sig) for q in qmax])
        n_fix = _n_required(D, Q_TRUE_DEG / sig)
        ok = np.where(mu >= n_amb)[0]
        xi_amb = float(xi[ok[0]]) if len(ok) else None
        xi_fix = float(n_fix / (mu[0] / xi[0])) if np.isfinite(n_fix) else None
        out["sigmas"][str(sig)] = {"n_req_ambient": [None if not np.isfinite(v) else float(v) for v in n_amb],
                                   "n_req_fixed_q": n_fix if np.isfinite(n_fix) else None,
                                   "xi_min_ambient": xi_amb, "xi_min_fixed_q": xi_fix,
                                   "q_max_at_xi_min": float(CHI_QUANTUM_DEG * en_max_ambient(xi_amb)) if xi_amb else None}
        print(f"   sigma={sig:4.2f}: E/N=8 fixed q -> N_req={n_fix:.2f}, xi>={xi_fix}; "
              f"ambient-consistent -> xi_min={xi_amb}")
    return out


# =======================================================================================
# BLOCK H: UNCONDITIONAL POPULATION ANALYSIS (this revision)
# =======================================================================================
# Blocks B-F are CONDITIONAL: they assume the threaded systems are already identified. A
# survey does not know which systems are threaded. Block H combines, for a survey of N_QUAD
# polarized cross quads:
#   (1) crossing probability   mu(xi) = N_QUAD p(xi)                       (AHH Eq. 6.2)
#   (2) selection efficiency   eps: a threaded quad passes stage 1 if it shows a significant
#                              step, LR = S_null - S >= t1, and is consistent with two groups
#                              on an admissible cut, S <= t2
#   (3) false candidates       non-threaded quads passing the same cuts (measurement noise,
#                              continuous achromatic residual, single anomalous images)
#   (4) common-quantum test    stage 2 finds the set of candidates whose fitted steps |Delta|
#                              agree within 2.5 sigma and compares its size with the false-
#                              candidate density at that step (_scan_pvalue); the threshold on
#                              the minimum p-value is calibrated on surveys with no strings
#                              (false-alarm probability 1.35e-3, one-sided 3 sigma), which
#                              includes the look-elsewhere effect
# and returns the discovery probability P(p_min <= p_crit) and the survey-level AUC against
# the no-string survey, as functions of xi, with q = q_max(xi) (ambient cap) and with E/N = 8.
# Nuisance population (ASSUMED; no empirical population exists): per-image continuous
# achromatic residual sigma_a and a fraction f_out of quads with one anomalous image, amplitude
# log-uniform in [0.03, 10] deg (not tuned to q).
NUIS_SCEN = {"clean": {"sigma_a_rel": 0.0, "f_out": 1e-3},
             "moderate": {"sigma_a_rel": 1.0, "f_out": 1e-2},
             "adverse": {"sigma_a_rel": 2.0, "f_out": 5e-2}}
SIGMAS_H = [0.05, 0.1, 0.2]
FAP_SYS = 1e-4          # stage-1 per-system false-alarm rate for pure measurement noise
T2_S = 9.21             # chi^2(2 dof) 99%: consistency with two groups on an admissible cut
FAP_SURVEY = 1.35e-3
WIN = 2.5


def _best_split(chi, sig, tab):
    M = tab["masks"].astype(float)
    n = chi.shape[1]; n1 = M.sum(1)[None, :]
    A1 = chi @ M.T; Q1 = (chi ** 2) @ M.T
    S = chi.sum(1)[:, None]; S2 = (chi ** 2).sum(1)[:, None]
    ss = (Q1 - A1 ** 2 / n1) + ((S2 - Q1) - (S - A1) ** 2 / (n - n1))
    k = ss.argmin(1); r = np.arange(chi.shape[0])
    n1k = n1[0, k]
    d = A1[r, k] / n1k - (S[:, 0] - A1[r, k]) / (n - n1k)
    e = sig * np.sqrt(1.0 / n1k + 1.0 / (n - n1k))
    s_min = ss[r, k] / sig ** 2
    s_null = (S2[:, 0] - S[:, 0] ** 2 / n) / sig ** 2
    return s_min, s_null - s_min, np.abs(d), e


def _nuisance(T, n, sig, scen, rng):
    sc = NUIS_SCEN[scen]
    chi = rng.normal(0, sig * np.hypot(1.0, sc["sigma_a_rel"]), (T, n))
    out = rng.uniform(size=T) < sc["f_out"]
    k = rng.integers(0, n, T)
    b = rng.choice([-1.0, 1.0], T) * np.exp(rng.uniform(np.log(0.03), np.log(10.0), T))
    chi[np.arange(T)[out], k[out]] += b[out]
    return chi


def _scan_pvalue(d, e, bg_sorted, bg_rate, e_bg):
    """
    Common-quantum coincidence statistic. For each candidate j, count the candidates whose
    step agrees with d_j within WIN sqrt(e_i^2 + e_j^2); the expected number of OTHER
    candidates in that window under the background is B_j = (n_candidates - 1) x (fraction of
    the false-candidate pool within WIN sqrt(e_bg^2 + e_j^2) of d_j). p_j = P(Poisson(B_j) >= count_j - 1). Returns
    (min_j p_j, count at the minimum); candidates with count_j < 2 are ignored (one system has
    no excess constraint on the quantum). The look-elsewhere effect is handled by calibrating
    the threshold on min p over surveys without strings.
    """
    from scipy.stats import poisson
    if d.size < 2:
        return 1.0, int(d.size)
    w = WIN * np.sqrt(e[:, None] ** 2 + e[None, :] ** 2)
    cnt = (np.abs(d[:, None] - d[None, :]) <= w).sum(1)
    wb = WIN * np.sqrt(e_bg ** 2 + e ** 2)
    frac = (np.searchsorted(bg_sorted, d + wb) - np.searchsorted(bg_sorted, d - wb)) / max(bg_sorted.size, 1)
    # SHAPE test: the expected number of other candidates in the window is set by the observed
    # number of candidates times the background step distribution, not by an assumed absolute
    # false-candidate rate. An excess of nuisance-like candidates (an error in the assumed rate)
    # therefore does not count as a common quantum; only clustering in the step does.
    B = (d.size - 1) * frac
    pj = np.where(cnt >= 2, poisson.sf(cnt - 2, B), 1.0)
    j = int(np.argmin(pj))
    return float(pj[j]), int(cnt[j])


def block_h():
    rng = np.random.default_rng(171)
    t = _tab("cross"); n = t["n"]
    # stage-1 threshold from pure noise
    z = rng.normal(0, 1.0, (2_000_000, n))
    _, lr0, _, _ = _best_split(z, 1.0, t)
    t1 = float(np.quantile(lr0, 1 - FAP_SYS))
    print(f"   stage 1: LR >= {t1:.2f} (pure-noise rate {FAP_SYS:g}), S <= {T2_S}")
    xi = np.logspace(1, 5, 33)
    mu = N_QUAD * np.array([string_crossing_probability(SURVEY["beta_arcsec"], x) for x in xi])
    qmax = CHI_QUANTUM_DEG * en_max_ambient(xi)
    qs_grid = np.logspace(-0.5, 2.0, 26)                         # q / sigma
    out = {"xi": xi.tolist(), "mu": mu.tolist(), "q_max": qmax.tolist(), "t1": t1, "t2": T2_S,
           "qs_grid": qs_grid.tolist(), "scen": NUIS_SCEN, "n_quad": N_QUAD, "res": {}}
    n_null, n_sim = 100000, 2000
    for scen in NUIS_SCEN:
        for sig in SIGMAS_H:
            key = f"{scen}_{sig}"
            # false candidates
            T = 2_000_000
            chi = _nuisance(T, n, sig, scen, rng)
            sm, lr, d, e = _best_split(chi, sig, t)
            sel = (lr >= t1) & (sm <= T2_S)
            f_fc = max(float(sel.mean()), 1.0 / T)
            pool_d, pool_e = d[sel], e[sel]
            # selection efficiency of threaded quads on a q/sigma grid
            eps, pools = [], []
            for qs in qs_grid:
                # threaded quad = exact step pattern + the same noise and nuisance population
                ct = simulate_string_geo(40000, t, 0.0, rng, q_deg=qs * sig) \
                    + _nuisance(40000, n, sig, scen, rng)
                sm_t, lr_t, d_t, e_t = _best_split(ct, sig, t)
                st = (lr_t >= t1) & (sm_t <= T2_S)
                eps.append(float(st.mean())); pools.append((d_t[st], e_t[st]))
            eps = np.array(eps)

            def draw_true(k, q):
                j = int(np.argmin(np.abs(np.log(qs_grid) - np.log(q / sig))))
                dd, ee = pools[j]
                if k == 0 or dd.size == 0:
                    return np.empty(0), np.empty(0)
                i = rng.integers(0, dd.size, k)
                return dd[i] * q / (qs_grid[j] * sig), ee[i]

            def draw_false(k):
                if k == 0 or pool_d.size == 0:
                    return np.empty(0), np.empty(0)
                i = rng.integers(0, pool_d.size, k)
                return pool_d[i], pool_e[i]

            bg_sorted = np.sort(pool_d); e_bg = float(np.median(pool_e)) if pool_e.size else sig
            bg_rate = N_QUAD * f_fc

            def survey_p(dd, ee):
                return _scan_pvalue(dd, ee, bg_sorted, bg_rate, e_bg)[0]

            p0 = np.array([survey_p(*draw_false(rng.poisson(bg_rate))) for _ in range(n_null)])
            p_crit = float(np.quantile(p0, FAP_SURVEY))
            if p_crit >= 1.0:                     # null rarely produces any coincidence
                p_crit = float(np.nextafter(1.0, 0.0))
            res = {"f_fc": f_fc, "n_false_expected": bg_rate, "eps": eps.tolist(),
                   "p_crit": p_crit, "p_null_crit": float(np.mean(p0 <= p_crit)),
                   "null_frac_coincidence": float(np.mean(p0 < 1.0))}
            for qlab, qarr in (("ambient", qmax), ("en8", np.full_like(xi, Q_TRUE_DEG))):
                pd_, auc_, kexp = [], [], []
                for m_, q in zip(mu, qarr):
                    e_q = float(np.interp(np.log(q / sig), np.log(qs_grid), eps,
                                          left=0.0, right=eps[-1]))
                    pv = []
                    for _ in range(n_sim):
                        dt, et = draw_true(rng.poisson(m_ * e_q), q)
                        df, ef = draw_false(rng.poisson(bg_rate))
                        pv.append(survey_p(np.r_[dt, df], np.r_[et, ef]))
                    pv = np.array(pv)
                    pd_.append(float(np.mean(pv <= p_crit)))
                    auc_.append(auc(pv, p0[:20000]))
                    kexp.append(m_ * e_q)
                res[qlab] = {"p_disc": pd_, "auc": auc_, "n_true_selected": kexp}
                i50 = [i for i, v in enumerate(pd_) if v >= 0.5]
                res[qlab]["xi_50"] = float(xi[i50[0]]) if i50 else None
            out["res"][key] = res
            print(f"   {scen:9s} sigma={sig:4.2f}: f_fc={f_fc:.2e} (N_false={N_QUAD*f_fc:.2f}), "
                  f"p_crit={p_crit:.2e}, eps(q/s=5,10,30)="
                  f"{np.interp(np.log([5,10,30]), np.log(qs_grid), eps).round(3)}, "
                  f"xi_50 ambient {res['ambient']['xi_50']}, E/N=8 {res['en8']['xi_50']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    cache = {} if (args.recompute or not os.path.exists(CACHE_PATH)) else json.load(open(CACHE_PATH))
    if "A" not in cache and os.path.exists(LEGACY_CACHE):
        cache["A"] = json.load(open(LEGACY_CACHE)).get("A")
    for key, title, fn in [("A", "LEGACY CEILING DIAGNOSIS", block_a), ("G", "GEOMETRY TABLE", block_g),
                           ("B", "SINGLE SYSTEM, GEOMETRIC VETO", block_b), ("C", "OUTLIER CEILING", block_c),
                           ("D", "COMMON-QUANTUM STACKING", block_d), ("E", "FALSE-POSITIVE TAILS", block_e)]:
        if cache.get(key):
            print(f"[cache] block {key}"); continue
        if args.plot_only:
            sys.exit(f"cache missing block {key}")
        sec(f"BLOCK {key}: {title}"); cache[key] = fn(); json.dump(cache, open(CACHE_PATH, "w"), indent=1)
    if not cache.get("F") or cache["F"].get("revision") != 4:
        if args.plot_only:
            sys.exit("cache missing block F (revision 4)")
        sec("BLOCK F: SURVEY WITH THE AMBIENT BOUND"); cache["F"] = block_f(cache["D"])
        json.dump(cache, open(CACHE_PATH, "w"), indent=1)

    from make_figures_quantization import (figpath, fig_geometry, fig_single_system,
                              fig_common_quantum, fig_conditional_reach)
    fig_geometry(figpath("winding"))
    fig_single_system(cache["B"], cache["C"], figpath("single_system"))
    fig_common_quantum(cache["D"], figpath("common_quantum"),
                       ceiling=[r["analytic"] for r in cache["C"]["rows"] if r["config"] == "cross"][0])
    fig_conditional_reach(cache["E"], cache["F"], figpath("conditional"))
    json.dump({k: cache[k] for k in ["G", "C", "F"]},
              open(os.path.join(OUTDIR, "results_quantization.json"), "w"), indent=1)
    sec("DONE -- figures QT_fig14 to QT_fig17 in plots/supplemental_figures/common")


if __name__ == "__main__":
    main()
