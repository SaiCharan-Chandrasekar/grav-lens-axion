"""
quantization_test.py
====================

The quantization test that breaks the achromatic/topological degeneracy, generalised from
a single quad to n-image systems and to N stacked systems.

USAGE
    from quantization_test import (single_system_stat, stacked_stat, simulate_string,
                                   simulate_continuous, simulate_outlier, auc,
                                   outlier_ceiling, excess_constraints)
    Driven by run_quantization.py, which caches every Monte Carlo result.

REQUIREMENTS
    numpy only.

OPTIONS (module-level defaults, all overridable per call)
    Q_TRUE_DEG      the topological quantum used in simulation, (alpha_EM/2)(E/N), E/N = 8
    PATTERN_PRIOR   "line_cut" (default, physical) or "bernoulli" (reference)

THE PHYSICAL MODEL
------------------
A single straight string threading the lens plane splits the n images into two groups, one
on each side of the string. Every image acquires the same achromatic rotation within its
group, and the two groups differ by exactly one quantum:

    chi_i = c + w_i s q + eps_i,       w_i in {0, 1},   s = +/-1,   eps_i ~ N(0, sigma^2)

where c is the unknown common intrinsic angle (it cancels), q = (alpha_EM/2)(E/N) is the
quantum, and s is the sense of the winding. Two strings piercing the same system would need
probability p^2 ~ 1e-6 and are neglected; that is WHY the labels are binary.

The legacy quad test drew integer windings w_i in {-2..2} and then fitted pair differences
restricted to |n| <= 2. Half of those draws had |w_0 - w_j| = 3 or 4, which the fit could
never reach, so half of all true signals failed regardless of precision. That is the entire
origin of the legacy AUC ceiling of 0.74. It was an artefact, not a limit.

THE EXACT STATISTIC
-------------------
Under the string model the maximum-likelihood fit, profiled over c, q and the pattern w, has
residual equal to the WITHIN-GROUP sum of squares of the best bipartition:

    S = min_{bipartition G0|G1}  [ sum_{G0} (chi - mean_G0)^2 + sum_{G1} (chi - mean_G1)^2 ] / sigma^2

In one dimension the optimal bipartition is always contiguous in sorted order, so only n-1
candidate splits exist and S is exact, with no grid. Under the string hypothesis with
q >> sigma, S ~ chi^2 with n-2 degrees of freedom: n data, minus c, minus q.

    n = 2 (double): 0 dof. S = 0 identically. The model is saturated. No test.
    n = 4 (quad):   2 dof. The "two excess constraints" of the earlier analysis.
    n images:       n - 2 excess constraints.

STACKING N SYSTEMS
------------------
    independent q   each system fits its own quantum:   T = sum_j S_j,   D = N (n - 2)
    common q        E/N is a property of the particle, so every pierced system must show
                    the SAME |q|:                       T = min_q sum_j S_j(q),
                                                        D = N (n - 1) - 1

D is the total number of excess constraints. For a continuous nuisance of scale sigma_a the
asymptotic scaling is

    1 - AUC  ~  C_D (sigma / sigma_a)^D

because the nuisance statistic has density ~ y^(D/2 - 1) near zero, so the probability that
it falls below a chi^2_D draw scales as (sigma/sigma_a)^D.

TWO NUISANCE CLASSES
--------------------
    continuous   every image gets an independent achromatic offset a_i ~ N(0, sigma_a^2).
                 Source position-angle drift over different delays, residual Faraday
                 complexity per sight line. The within-system test beats this with NO ceiling.

    outlier      ONE image gets an offset b, the rest are clean. Amplitudes are drawn
                 log-symmetric about q (signal-mimicking, the worst case; see
                 simulate_outlier). A single
                 Faraday-complex or microlensed image. This is EXACTLY a 1-vs-(n-1) string
                 pattern with q = b, so within one system it is indistinguishable from a
                 string that isolates one image. It produces a GENUINE ceiling:

                     AUC_max = 1 - f_1 / 2

                 with f_1 the prior probability that a string isolates a single image, when
                 the statistic is restricted to balanced splits (both groups >= 2 images).
                 Only a COMMON q across systems breaks it.

PATTERN PRIORS
--------------
    line_cut    a straight string is a line in the lens plane; for images in convex position
                the admissible splits are the C(n, 2) arcs, uniform. f_1 = 2 / (n - 1).
    bernoulli   independent fair labels, conditioned on a nontrivial split.
                f_1 = 2n / (2^n - 2). Shown for reference only; it overstates balanced splits.

The realistic geometric weighting of cuts (a string passing near the lens centre splits
evenly, one near the edge isolates an image) belongs to the per-system quad analysis.
"""

from typing import Dict, Optional
import numpy as np

from unified_constants import CHI_QUANTUM_DEG

Q_TRUE_DEG = 8.0 * CHI_QUANTUM_DEG          # E/N = 8, the benchmark used throughout
PATTERN_PRIOR = "line_cut"


# =======================================================================================
# Pattern priors and the analytic ceiling
# =======================================================================================

def single_image_fraction(n_img: int, prior: str = PATTERN_PRIOR) -> float:
    """f_1: probability that a string isolates exactly one image."""
    if n_img < 3:
        return 1.0
    if prior == "line_cut":
        return 2.0 / (n_img - 1.0)
    if prior == "bernoulli":
        return 2.0 * n_img / (2.0 ** n_img - 2.0)
    raise ValueError(prior)


def outlier_ceiling(n_img: int, prior: str = PATTERN_PRIOR) -> float:
    """AUC ceiling of the balanced-split statistic against single-image outliers."""
    return 1.0 - 0.5 * single_image_fraction(n_img, prior)


def excess_constraints(n_img: int, n_sys: int, mode: str) -> int:
    """D, the number of excess constraints: n data per system minus fitted parameters."""
    if mode == "independent":
        return n_sys * (n_img - 2)
    if mode == "common":
        return n_sys * (n_img - 1) - 1
    raise ValueError(mode)


def draw_patterns(n_trial: int, n_img: int, rng: np.random.Generator,
                  prior: str = PATTERN_PRIOR) -> np.ndarray:
    """Binary labels w, shape (n_trial, n_img), never all equal."""
    if prior == "bernoulli":
        w = rng.integers(0, 2, (n_trial, n_img))
        bad = w.min(1) == w.max(1)
        while bad.any():
            w[bad] = rng.integers(0, 2, (int(bad.sum()), n_img))
            bad = w.min(1) == w.max(1)
        return w
    # line cut: choose two distinct gaps on the convex polygon; the arc between is group 1
    g = np.sort(np.stack([rng.permutation(n_img)[:2] for _ in range(n_trial)]), axis=1)
    idx = np.arange(n_img)[None, :]
    return ((idx > g[:, [0]]) & (idx <= g[:, [1]])).astype(int)


# =======================================================================================
# Simulation of the three hypotheses
# =======================================================================================

def simulate_string(n_trial: int, n_img: int, sigma: float, rng: np.random.Generator,
                    q_deg: float = Q_TRUE_DEG, prior: str = PATTERN_PRIOR) -> np.ndarray:
    w = draw_patterns(n_trial, n_img, rng, prior)
    s = rng.choice([-1.0, 1.0], size=(n_trial, 1))
    return w * s * q_deg + rng.normal(0.0, sigma, (n_trial, n_img))


def simulate_continuous(n_trial: int, n_img: int, sigma: float, sigma_a: float,
                        rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0.0, sigma_a, (n_trial, n_img)) + rng.normal(0.0, sigma, (n_trial, n_img))


def simulate_outlier(n_trial: int, n_img: int, sigma: float, rng: np.random.Generator,
                     q_deg: float = Q_TRUE_DEG, log_spread: float = 0.5) -> np.ndarray:
    """
    One image per system displaced by b = s q exp(u), u ~ N(0, log_spread^2).

    SIGNAL-MIMICKING by construction: |b| is log-symmetric about the true quantum, so
    P(|b| > q) = 1/2 exactly. This is the worst case for the within-system test and is the
    case in which the ceiling takes its analytic value 1 - f_1/2. A Gaussian amplitude
    centred on zero would put most outliers well below q, where they are EASIER to reject;
    choosing the mimicking case keeps every statement below conservative.
    """
    chi = rng.normal(0.0, sigma, (n_trial, n_img))
    k = rng.integers(0, n_img, n_trial)
    b = rng.choice([-1.0, 1.0], n_trial) * q_deg * np.exp(rng.normal(0.0, log_spread, n_trial))
    chi[np.arange(n_trial), k] += b
    return chi


# =======================================================================================
# Statistics
# =======================================================================================

def _split_sums(chi: np.ndarray):
    x = np.sort(chi, axis=1)
    n = x.shape[1]
    s1 = np.cumsum(x, axis=1)
    s2 = np.cumsum(x ** 2, axis=1)
    return x, n, s1, s2


def single_system_stat(chi: np.ndarray, sigma: float, min_group: int = 1) -> np.ndarray:
    """
    Exact within-group statistic S for each row of chi, shape (n_trial, n_img).

    min_group = 1  the unrestricted statistic (every nontrivial split allowed).
    min_group = 2  the balanced statistic, immune to single-image outliers but blind to
                   strings that isolate one image.
    """
    x, n, s1, s2 = _split_sums(chi)
    S1, S2 = s1[:, -1:], s2[:, -1:]
    best = np.full(x.shape[0], np.inf)
    for k in range(min_group, n - min_group + 1):
        if k < 1 or k > n - 1:
            continue
        lo = s2[:, k - 1] - s1[:, k - 1] ** 2 / k
        hi = (S2[:, 0] - s2[:, k - 1]) - (S1[:, 0] - s1[:, k - 1]) ** 2 / (n - k)
        best = np.minimum(best, lo + hi)
    return best / sigma ** 2


def fixed_q_ss(chi: np.ndarray, q_grid: np.ndarray, sigma: float) -> np.ndarray:
    """
    SS(q) for each row and each trial quantum, min over contiguous splits with the upper
    group displaced by exactly +q. Shape (n_trial, n_q). The sign of the winding is free
    because the upper group is chosen by the data.
    """
    x, n, s1, s2 = _split_sums(chi)
    S1, S2 = s1[:, -1:], s2[:, -1:]
    q = q_grid[None, :]
    best = np.full((x.shape[0], len(q_grid)), np.inf)
    for k in range(1, n):
        m = n - k                                      # size of the upper group
        up1 = S1 - s1[:, k - 1:k]                      # sum of the upper group
        sy = S1 - q * m
        syy = S2 - 2.0 * q * up1 + q ** 2 * m
        best = np.minimum(best, syy - sy ** 2 / n)
    return best / sigma ** 2


def stacked_stat(chi_sys: np.ndarray, sigma: float, mode: str,
                 q_grid: Optional[np.ndarray] = None) -> np.ndarray:
    """
    chi_sys shape (n_trial, n_sys, n_img). Returns the stacked statistic per trial.
    """
    n_trial, n_sys, n_img = chi_sys.shape
    flat = chi_sys.reshape(n_trial * n_sys, n_img)
    if mode == "independent":
        return single_system_stat(flat, sigma).reshape(n_trial, n_sys).sum(1)
    if q_grid is None:
        q_grid = np.linspace(0.02, 5.0 * Q_TRUE_DEG, 500)
    ss = fixed_q_ss(flat, q_grid, sigma).reshape(n_trial, n_sys, len(q_grid))
    return ss.sum(1).min(1)


def auc(stat_string: np.ndarray, stat_nuisance: np.ndarray) -> float:
    """
    Area Under the receiver-operating-characteristic Curve. Low statistic = string-like,
    so AUC = P(stat_nuisance > stat_string), ties counted one half. Exact, via ranks.
    """
    s = np.sort(stat_string)
    lo = np.searchsorted(s, stat_nuisance, side="left")
    hi = np.searchsorted(s, stat_nuisance, side="right")
    return float(np.mean((lo + 0.5 * (hi - lo)) / len(s)))


def false_positive_rate(stat_string: np.ndarray, stat_nuisance: np.ndarray,
                        tpr: float = 0.5) -> float:
    """Fraction of nuisance systems accepted at the threshold that keeps `tpr` of strings."""
    thr = np.quantile(stat_string, tpr)
    return float(np.mean(stat_nuisance <= thr))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("QUANTIZATION TEST, SELF-CHECKS")
    print("=" * 80)
    for n in [3, 4, 6]:
        s = single_system_stat(simulate_string(40000, n, 0.05, rng), 0.05)
        print(f"  n={n}: string statistic mean {s.mean():.3f}   (chi^2 with n-2 = {n-2} dof)")
    for n in [4, 5, 6, 8]:
        print(f"  n={n}: f_1 line_cut {single_image_fraction(n):.3f}   "
              f"ceiling {outlier_ceiling(n):.3f}   | bernoulli f_1 "
              f"{single_image_fraction(n,'bernoulli'):.3f}  ceiling "
              f"{outlier_ceiling(n,'bernoulli'):.3f}")


# =======================================================================================
# GEOMETRY-AWARE TEST (this revision): Cover veto + Crofton prior, quant_geometry.py
# =======================================================================================

def simulate_string_geo(n_trial: int, tab: Dict, sigma: float, rng: np.random.Generator,
                        q_deg: float = Q_TRUE_DEG) -> np.ndarray:
    """Labels from a Crofton-weighted random line through the image configuration."""
    k = rng.choice(len(tab["weights"]), size=n_trial, p=tab["weights"])
    w = tab["masks"][k].astype(float)
    s = rng.choice([-1.0, 1.0], size=(n_trial, 1))
    return w * s * q_deg + rng.normal(0.0, sigma, (n_trial, tab["n"]))


def _mask_set(tab: Dict, balanced: bool):
    M = tab["masks"].astype(float)
    if balanced:
        n1 = M.sum(1)
        keep = (n1 >= 2) & (n1 <= tab["n"] - 2)
        M = M[keep]
    return M


def stat_geo(chi: np.ndarray, sigma: float, tab: Dict, balanced: bool = False) -> np.ndarray:
    """
    Within-group statistic restricted to ADMISSIBLE (linearly separable) bipartitions.
    balanced=True also drops single-image cuts, which makes the statistic blind to strings
    that isolate one image but immune to single-image outliers on the hull.
    """
    M = _mask_set(tab, balanced)
    n = chi.shape[1]
    n1 = M.sum(1)[None, :]
    A1 = chi @ M.T
    Q1 = (chi ** 2) @ M.T
    S = chi.sum(1)[:, None]
    S2 = (chi ** 2).sum(1)[:, None]
    ss = (Q1 - A1 ** 2 / n1) + ((S2 - Q1) - (S - A1) ** 2 / (n - n1))
    return ss.min(1) / sigma ** 2


def fixed_q_geo(chi: np.ndarray, q_grid: np.ndarray, sigma: float, tab: Dict) -> np.ndarray:
    """SS at fixed |q|, minimised over admissible cuts and both winding senses. (T, Q)."""
    M = _mask_set(tab, False)
    n = chi.shape[1]
    A1 = chi @ M.T
    S = chi.sum(1)[:, None]
    S2 = (chi ** 2).sum(1)[:, None]
    q = q_grid[None, :]
    best = np.full((chi.shape[0], len(q_grid)), np.inf)
    for k in range(M.shape[0]):
        n1 = M[k].sum()
        a = A1[:, k:k + 1]
        for s in (1.0, -1.0):
            ss = S2 - 2 * s * q * a + q ** 2 * n1 - (S - s * q * n1) ** 2 / n
            best = np.minimum(best, ss)
    return best / sigma ** 2


def stacked_geo(chi_sys: np.ndarray, sigma: float, tab: Dict, mode: str,
                q_grid: Optional[np.ndarray] = None) -> np.ndarray:
    n_trial, n_sys, n_img = chi_sys.shape
    flat = chi_sys.reshape(n_trial * n_sys, n_img)
    if mode == "independent":
        return stat_geo(flat, sigma, tab).reshape(n_trial, n_sys).sum(1)
    ss = fixed_q_geo(flat, q_grid, sigma, tab).reshape(n_trial, n_sys, len(q_grid))
    return ss.sum(1).min(1)
