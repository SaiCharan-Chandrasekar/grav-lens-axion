"""
faraday_joint.py  (double-lens codebase, revision 4)
====================================================

Revision-4 treatment of the epoch-to-epoch rotation-measure (RM) variability of CLASS
B1152+199. It reuses the likelihood of faraday_screen.py (revision 3, kept unchanged) and adds
three checks added in revision 4:

1. BUILT-IN ANTICORRELATION. The derotated angle is Theta_0 = Theta(nu_eff) - RM lambda_eff^2.
   Deshmukh et al. (2026) define nu_eff as the channel-noise-weighted mean of the lambda^2
   coverage, at which the fitted angle and RM are uncorrelated; any RM error therefore enters
   Theta_0 with coefficient -lambda_eff^2 by construction, and the quoted errors alone produce
   an anticorrelation between RM and Theta_0 across epochs. builtin_correlation() gives the
   expected correlation and its Monte-Carlo distribution for five epochs under null models
   (quoted errors only; quoted errors plus a real screen change), so the observed correlation
   is compared with what the derotation alone produces.

2. JOINT COVARIANCE. Revision 3 estimated the unmodelled scales (s, w), inflated each epoch's
   Delta Theta error and combined the epochs as if independent. Here the target, the common
   differential angle c, is estimated from the joint likelihood of (Delta RM_n, Delta Theta_n):
   for each (tau, s, w) the generalized-least-squares intercept and its variance follow from the
   full 2x2 covariance per epoch (the RM residuals carry information on the angle errors), and
   the posterior of c is the mixture over the (tau, s, w) posterior. joint_posterior_c().

3. NO DOUBLE COUNTING; PRIOR SENSITIVITY. The published Delta Theta_n errors already contain the
   derotation term lambda^2 sigma_RM (check_quoted_errors()); the likelihood uses the angle
   error at nu_eff and the RM error separately, so the quoted RM error enters exactly once.
   prior_scan() repeats the analysis with flat priors on the revision-3 grid, the grid halved
   and doubled, log-uniform priors, and half-normal and half-Cauchy priors whose scale is the
   median quoted error, because five epochs constrain three scales weakly.

USAGE
    from faraday_joint import (check_quoted_errors, builtin_correlation, joint_posterior_c,
                               prior_scan, PRIORS)
    python faraday_joint.py            prints all three checks (~3 min on one core)

REQUIREMENTS
    numpy; faraday_screen.py, deshmukh_data.py.

RUNTIME
    builtin_correlation: ~10 s; joint_posterior_c on a 41^3 grid: ~20 s per prior;
    prior_scan (7 priors): ~2.5 min, one core.
"""

from typing import Dict
import numpy as np

from deshmukh_data import DESHMUKH_EPOCHS, LAMBDA2_EFF
from faraday_screen import _datasets, GRID_RANGES

R2D = 180.0 / np.pi
K_LEAK = -LAMBDA2_EFF * R2D                 # deg per rad m^-2, per epoch


# ---------------------------------------------------------------------------------------
# 3a. what the quoted Delta Theta errors contain
# ---------------------------------------------------------------------------------------
def check_quoted_errors() -> Dict:
    """Published 68% half-width of Delta Theta_n against the angle errors alone and against
    the angle errors combined with the derotation term lambda^2 sigma_RM (both images)."""
    rows = []
    for e, l2 in zip(DESHMUKH_EPOCHS[:5], LAMBDA2_EFF):
        ang = float(np.hypot(e.theta_a_err, e.theta_b_err))
        rm = float(l2 * R2D * np.hypot(e.RM_a_err, e.RM_b_err))
        rows.append({"epoch": e.n, "published_half68": e.sigma_sym, "angle_only": ang,
                     "angle_plus_derotation": float(np.hypot(ang, rm)),
                     "derotation_share_of_variance": rm ** 2 / (ang ** 2 + rm ** 2)})
    return {"rows": rows,
            "max_abs_diff_with_derotation": max(abs(r["published_half68"] - r["angle_plus_derotation"]) for r in rows),
            "max_abs_diff_angle_only": max(abs(r["published_half68"] - r["angle_only"]) for r in rows)}


# ---------------------------------------------------------------------------------------
# 1. built-in anticorrelation
# ---------------------------------------------------------------------------------------
def _expected_corr(sx, sy, k, tau=0.0, s=0.0, w=0.0):
    """Population correlation of (RM, Theta_0) for per-epoch variances averaged over epochs."""
    vx = np.mean(tau ** 2 + sx ** 2 + s ** 2)
    vy = np.mean(k ** 2 * (sx ** 2 + s ** 2) + sy ** 2 + w ** 2)
    cxy = np.mean(k * (sx ** 2 + s ** 2))
    return float(cxy / np.sqrt(vx * vy))


def builtin_correlation(n_mc: int = 200000, seed: int = 11) -> Dict:
    """Observed sample correlation of (RM, Theta_0) across the five epochs against its
    distribution under null models in which the anticorrelation comes only from the
    derotation of quoted errors, with and without a real screen change tau (absorbed)."""
    tab, ds = _datasets()
    rng = np.random.default_rng(seed)
    out = {}
    for key, (x, y, sx, sy, _) in ds.items():
        obs = float(np.corrcoef(x, y)[0, 1])
        res = {"observed": obs}
        tmax = {"a": (0.0, 5.0), "b": (0.0, 25.0), "diff": (0.0, 25.0)}[key]
        for tau in tmax:
            e = rng.normal(0, 1, (n_mc, 5)) * sx
            g = rng.normal(0, 1, (n_mc, 5)) * sy
            v = rng.normal(0, 1, (n_mc, 5)) * tau
            xs = v + e
            ys = K_LEAK * e + g
            xc = xs - xs.mean(1, keepdims=True); yc = ys - ys.mean(1, keepdims=True)
            r = (xc * yc).sum(1) / np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1))
            res[f"tau={tau:g}"] = {"expected_population": _expected_corr(sx, sy, K_LEAK, tau=tau),
                                   "median_sample": float(np.median(r)),
                                   "q05": float(np.percentile(r, 5)), "q95": float(np.percentile(r, 95)),
                                   "p_le_observed": float(np.mean(r <= obs))}
        out[key] = res
    return out


# ---------------------------------------------------------------------------------------
# priors on the scales
# ---------------------------------------------------------------------------------------
def _quoted_scales(key):
    _, ds = _datasets()
    x, y, sx, sy, _ = ds[key]
    return float(np.median(sx)), float(np.median(sy))


PRIORS = ["flat (rev. 3 grid)", "flat, grid x0.5", "flat, grid x2", "log-uniform",
          "half-normal (quoted scale)", "half-Cauchy (quoted scale)", "half-normal (3x quoted)"]


def _prior_weight(name, key, tau, s, w):
    """Prior density on the (tau, s, w) grid (unnormalized)."""
    srm, sang = _quoted_scales(key)
    T, S, Wg = np.meshgrid(tau, s, w, indexing="ij")
    if name.startswith("flat"):
        return np.ones_like(T)
    if name == "log-uniform":
        # 1/x with floors at a tenth of the quoted scale (log-uniform needs a lower cut-off)
        return 1.0 / (np.maximum(T, 0.1 * srm) * np.maximum(S, 0.1 * srm) * np.maximum(Wg, 0.1 * sang))
    f = 3.0 if "3x" in name else 1.0
    if name.startswith("half-normal"):
        return np.exp(-0.5 * ((T / (f * srm)) ** 2 + (S / (f * srm)) ** 2 + (Wg / (f * sang)) ** 2))
    if name.startswith("half-Cauchy"):
        return 1.0 / ((1 + (T / srm) ** 2) * (1 + (S / srm) ** 2) * (1 + (Wg / sang) ** 2))
    raise ValueError(name)


def _grid(name, key, n):
    tmax, smax, wmax = GRID_RANGES[key]
    fac = 0.5 if "x0.5" in name else (2.0 if "x2" in name else 1.0)
    return (np.linspace(0, fac * tmax, n), np.linspace(0, fac * smax, n), np.linspace(0, fac * wmax, n))


# ---------------------------------------------------------------------------------------
# 2. joint covariance: GLS intercept per grid point, mixture posterior of c
# ---------------------------------------------------------------------------------------
def _gls_point(x, y, sx, sy, k, tau, s, w):
    """Log marginal likelihood (means profiled with the REML determinant), the GLS intercept
    of the angle, its variance, and the inflate-and-combine estimate for comparison."""
    vx = tau ** 2 + sx ** 2 + s ** 2
    vy = k ** 2 * (sx ** 2 + s ** 2) + sy ** 2 + w ** 2
    cxy = k * (sx ** 2 + s ** 2)
    det = vx * vy - cxy ** 2
    ixx, iyy, ixy = vy / det, vx / det, -cxy / det
    A = np.array([[np.sum(ixx), np.sum(ixy)], [np.sum(ixy), np.sum(iyy)]])
    b = np.array([np.sum(ixx * x + ixy * y), np.sum(ixy * x + iyy * y)])
    Ainv = np.linalg.inv(A)
    mx, my = Ainv @ b
    rx, ry = x - mx, y - my
    q = np.sum(ixx * rx ** 2 + 2 * ixy * rx * ry + iyy * ry ** 2)
    ll = -0.5 * (q + np.sum(np.log(det)) + np.log(np.linalg.det(A)))
    # revision-3 style: each epoch's angle with its own marginal variance vy, independent
    wi = 1.0 / vy
    m_ind = np.sum(wi * y) / np.sum(wi)
    return ll, float(my), float(Ainv[1, 1]), float(m_ind), float(1.0 / np.sum(wi))


def joint_posterior_c(prior: str = "flat (rev. 3 grid)", key: str = "diff", n: int = 41) -> Dict:
    """Posterior of the common angle c of the 2022 epochs for one prior: mixture over the
    (tau, s, w) grid of N(GLS intercept, GLS variance) (joint covariance), and, for
    comparison, of N(independent mean, independent variance) (revision-3 inflation)."""
    _, ds = _datasets()
    x, y, sx, sy, _ = ds[key]
    tau, s, w = _grid(prior, key, n)
    L = np.empty((n, n, n)); MJ = np.empty_like(L); VJ = np.empty_like(L)
    MI = np.empty_like(L); VI = np.empty_like(L)
    for i, ti in enumerate(tau):
        for j, sj in enumerate(s):
            for kk, wk in enumerate(w):
                L[i, j, kk], MJ[i, j, kk], VJ[i, j, kk], MI[i, j, kk], VI[i, j, kk] = \
                    _gls_point(x, y, sx, sy, K_LEAK, ti, sj, wk)
    P = np.exp(L - L.max()) * _prior_weight(prior, key, tau, s, w)
    P /= P.sum()

    def marg(g, axis):
        p = P.sum(axis=axis)
        c = np.cumsum(p) / p.sum()
        return {"median": float(np.interp(0.5, c, g)), "q16": float(np.interp(0.16, c, g)),
                "q84": float(np.interp(0.84, c, g)), "q95": float(np.interp(0.95, c, g))}
    infl = np.sqrt((np.mean(LAMBDA2_EFF) * R2D) ** 2 * (s[None, :, None] ** 2) + w[None, None, :] ** 2) * np.ones_like(P)
    ci = np.cumsum(P.ravel()[np.argsort(infl.ravel())]); iv = np.sort(infl.ravel())
    return {"prior": prior, "key": key, "tau": marg(tau, (1, 2)), "s": marg(s, (0, 2)), "w": marg(w, (0, 1)),
            "inflation_median_deg": float(np.interp(0.5, ci, iv)),
            "inflation_q84_deg": float(np.interp(0.84, ci, iv)),
            "_P": P, "_MJ": MJ, "_VJ": VJ, "_MI": MI, "_VI": VI,
            "joint_plugin_at_mode": {"c": float(MJ.ravel()[np.argmax(P)]), "sd": float(np.sqrt(VJ.ravel()[np.argmax(P)]))}}


def mixture_draws(post: Dict, which: str = "joint", n: int = 200000, seed: int = 3) -> np.ndarray:
    """Draws of c from the mixture posterior ('joint' or 'independent')."""
    rng = np.random.default_rng(seed)
    P = post["_P"].ravel()
    idx = rng.choice(P.size, size=n, p=P / P.sum())
    M = (post["_MJ"] if which == "joint" else post["_MI"]).ravel()[idx]
    V = (post["_VJ"] if which == "joint" else post["_VI"]).ravel()[idx]
    return M + rng.normal(0, 1, n) * np.sqrt(V), V


def combine_with_e6(c2022: np.ndarray, var2022: np.ndarray, e6_samples: np.ndarray,
                    seed: int = 4) -> np.ndarray:
    """Six-epoch value: inverse-variance mean of a 2022 draw (with that draw's variance) and an
    E6 draw (weight 1/half_width_68(E6)^2), per draw."""
    rng = np.random.default_rng(seed)
    e6 = rng.permutation(np.asarray(e6_samples))
    e6 = np.resize(e6, c2022.size)
    h6 = 0.5 * np.subtract(*np.percentile(e6_samples, [84.134, 15.866]))
    w1, w2 = 1.0 / var2022, 1.0 / h6 ** 2
    return (w1 * c2022 + w2 * e6) / (w1 + w2)


def summarize(x: np.ndarray) -> Dict:
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    return {"median": float(q[2]), "lo95": float(q[0]), "UL95_signed": float(q[4]),
            "half68": float(0.5 * (q[3] - q[1])),
            "abs95": float(np.percentile(np.abs(x), 95.0))}


def prior_scan(e6_samples: np.ndarray = None, n: int = 41) -> Dict:
    """Every prior: scales, inflation, 2022 estimate (joint and independent) and, with E6,
    the six-epoch result."""
    out = {}
    for pr in PRIORS:
        post = joint_posterior_c(pr, "diff", n)
        row = {k: post[k] for k in ("tau", "s", "w", "inflation_median_deg", "inflation_q84_deg",
                                    "joint_plugin_at_mode")}
        for which in ("joint", "independent"):
            c, v = mixture_draws(post, which)
            row[f"c2022_{which}"] = summarize(c)
            if e6_samples is not None:
                row[f"six_{which}"] = summarize(combine_with_e6(c, v, e6_samples))
        out[pr] = row
    return out


if __name__ == "__main__":
    import json
    q = check_quoted_errors()
    print("Published Delta Theta_n half-widths vs angle errors and derotation term:")
    for r in q["rows"]:
        print("  E%d  published %.2f  angle-only %.2f  angle+derotation %.2f  derotation share %.2f"
              % (r["epoch"], r["published_half68"], r["angle_only"], r["angle_plus_derotation"],
                 r["derotation_share_of_variance"]))
    bc = builtin_correlation()
    print("\nBuilt-in anticorrelation (five epochs):")
    print(json.dumps(bc, indent=1))
    for pr in PRIORS[:2]:
        p = joint_posterior_c(pr)
        print(pr, {k: p[k] for k in ("s", "w", "inflation_median_deg", "joint_plugin_at_mode")})
