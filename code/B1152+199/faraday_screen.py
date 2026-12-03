"""
faraday_screen.py
=================

Which part of the epoch-to-epoch rotation-measure (RM) variability of CLASS B1152+199 is a
real change of the Faraday screen (absorbed by each epoch's own fit, adding NO uncertainty to
the derotated angle) and which part is unmodelled structure within an observation (which
leaks into the derotated angle and must be propagated)?

USAGE
    from faraday_screen import (derotated_table, decompose, posterior_draws,
                                inflation_differential, inflation_from_draw, qu_demo)
    python faraday_screen.py           prints the decomposition (about 1 min)

REQUIREMENTS
    numpy, scipy; deshmukh_data.py (Table 5 values).

RUNTIME
    likelihood grids: ~10 s; RM-synthesis demonstration (2 x 400 simulated epochs): ~30 s,
    one core.

METHOD
------
For each image and epoch n, Deshmukh et al. (Table 5) give the RM-synthesis peak RM_n and the
angle theta_n at the effective frequency. Their derotated angle is
    chi0_n = theta_n - RM_n lambda_eff,n^2,
and their Delta_theta = chi0_A - chi0_B reproduces their published column.

Model (per image; epochs independent):
    RM_n   = RMbar + v_n + e_n + d_n            v ~ N(0, tau^2)   real screen change
                                                e ~ N(0, sigma_RM,n^2)  quoted error
                                                d ~ N(0, s^2)     unmodelled structure
    chi0_n = c - lambda_n^2 (e_n + d_n) + g_n + w_n
                                                g ~ N(0, sigma_theta,n^2)  quoted angle error
                                                w ~ N(0, w^2)     other excess angle scatter
A real screen change (v) moves RM_n and theta_n together, so chi0_n is unchanged: it is
absorbed by the epoch's own fit. A mis-estimated RM (e, d) leaks into chi0 with coefficient
-lambda_eff^2: this is the covariance a single-RM fit (RM synthesis or Q,U) carries between
its intrinsic angle and its RM. The quoted errors include e; d and w are the unmodelled parts.
The per-epoch bivariate likelihood of (RM_n, chi0_n) separates tau from s through the
covariance; the means are profiled by generalized least squares and (tau, s, w) are
marginalized on grids with flat priors. The model is fitted to image A, to image B
(identification of the unmodelled part on each sightline) and to the DIFFERENTIAL pair
(RM_A - RM_B, Theta), which is the observable: a common-mode error (same epoch, both images)
cancels in Theta and must not be propagated. chi0_A and chi0_B are strongly correlated across
epochs (r = +0.82), so the independent-image propagation would overstate the Theta inflation.

Propagation into the joint epoch combination (fiducial, differential model):
    sigma_Theta,n^2 -> sigma_Theta,n^2 + lambda_n^4 s_diff^2 + w_diff^2,
marginalized over the joint posterior of (s_diff, w_diff): posterior_draws() supplies the
draws, inflation_differential() the per-epoch inflation, and run_b1152.py pools the resulting
combinations. The independent-image variant (lambda_n^4 (s_A^2 + s_B^2) + w_A^2 + w_B^2,
inflation_from_draw()) is reported as an upper bracket. The quantity that propagates is the total unmodelled variance of chi0; the split
between s and w depends on the assumed coupling -lambda^2, which qu_demo() shows is exact for
RM-estimation error but not for an unmodelled second component (its angle error also has a
direct part), so only the total is used.

qu_demo() checks the leakage coefficient end to end with the RM-synthesis pipeline on
simulated 2-8 GHz data: (a) a real RM change is absorbed; (b) an unmodelled second Faraday
component produces correlated RM and chi0 errors.
"""

from typing import Dict
import numpy as np

from deshmukh_data import DESHMUKH_EPOCHS, LAMBDA2_EFF

R2D = 180.0 / np.pi


def derotated_table() -> Dict[str, Dict[str, np.ndarray]]:
    """chi0 per image and epoch (deg), with the quoted RM and angle errors."""
    out = {}
    eps = DESHMUKH_EPOCHS[:5]
    for img in ("a", "b"):
        th = np.array([getattr(e, f"theta_{img}_deg") for e in eps])
        sth = np.array([getattr(e, f"theta_{img}_err") for e in eps])
        rm = np.array([getattr(e, f"RM_{img}") for e in eps])
        srm = np.array([getattr(e, f"RM_{img}_err") for e in eps])
        chi0 = (th - rm * LAMBDA2_EFF * R2D + 90.0) % 180.0 - 90.0
        chi0 = np.where(chi0 < np.median(chi0) - 90.0, chi0 + 180.0, chi0)
        chi0 = np.where(chi0 > np.median(chi0) + 90.0, chi0 - 180.0, chi0)
        out[img] = {"theta": th, "sigma_theta": sth, "RM": rm, "sigma_RM": srm, "chi0": chi0,
                    "sigma_chi0": np.hypot(sth, LAMBDA2_EFF * srm * R2D)}
    a, b = out["a"]["chi0"], out["b"]["chi0"]
    out["Theta"] = (a - b + 90.0) % 180.0 - 90.0
    out["Theta_published"] = np.array([e.delta_theta_deg for e in eps])
    return out


def _loglike(x, y, sx, sy, lam2, tau, s, w):
    """Profiled (GLS) log-likelihood of (RM, chi0) pairs; y in degrees."""
    k = -lam2 * R2D
    vx = tau ** 2 + sx ** 2 + s ** 2
    vy = k ** 2 * (sx ** 2 + s ** 2) + sy ** 2 + w ** 2
    cxy = k * (sx ** 2 + s ** 2)
    det = vx * vy - cxy ** 2
    ixx, iyy, ixy = vy / det, vx / det, -cxy / det
    # GLS means: minimize sum r^T C^-1 r over (mx, my)
    A = np.array([[np.sum(ixx), np.sum(ixy)], [np.sum(ixy), np.sum(iyy)]])
    bvec = np.array([np.sum(ixx * x + ixy * y), np.sum(ixy * x + iyy * y)])
    mx, my = np.linalg.solve(A, bvec)
    rx, ry = x - mx, y - my
    q = np.sum(ixx * rx ** 2 + 2 * ixy * rx * ry + iyy * ry ** 2)
    return -0.5 * (q + np.sum(np.log(det)) + np.log(np.linalg.det(A)))


def _datasets():
    tab = derotated_table()
    ds = {}
    for img in ("a", "b"):
        d = tab[img]
        ds[img] = (d["RM"], d["chi0"], d["sigma_RM"], d["sigma_theta"], d["sigma_chi0"])
    # DIFFERENTIAL observable: what enters Theta. A common-mode error (same epoch, same
    # lambda_eff, both images; e.g. an angle-calibration or common RM offset) cancels here.
    xa, xb = tab["a"], tab["b"]
    ds["diff"] = (xa["RM"] - xb["RM"], tab["Theta"], np.hypot(xa["sigma_RM"], xb["sigma_RM"]),
                  np.hypot(xa["sigma_theta"], xb["sigma_theta"]),
                  np.hypot(xa["sigma_chi0"], xb["sigma_chi0"]))
    return tab, ds


GRID_RANGES = {"a": (40.0, 40.0, 10.0), "b": (150.0, 150.0, 20.0), "diff": (150.0, 150.0, 20.0)}


def decompose(n_grid: int = 61) -> Dict:
    """
    Posterior over (tau, s, w) for image A, image B (identification) and the differential
    pair (Delta RM = RM_A - RM_B, Theta) (propagation). Flat priors on the grid ranges.
    """
    tab, ds = _datasets()
    out = {}
    for key, (x, y, sx, sy, sy_tot) in ds.items():
        tmax, smax, wmax = GRID_RANGES[key]
        tau = np.linspace(0, tmax, n_grid); s = np.linspace(0, smax, n_grid)
        w = np.linspace(0, wmax, n_grid)
        L = np.empty((n_grid, n_grid, n_grid))
        for i, ti in enumerate(tau):
            for j, sj in enumerate(s):
                for k, wk in enumerate(w):
                    L[i, j, k] = _loglike(x, y, sx, sy, LAMBDA2_EFF, ti, sj, wk)
        P = np.exp(L - L.max())
        P /= P.sum()
        marg = {"tau": (tau, P.sum((1, 2))), "s": (s, P.sum((0, 2))), "w": (w, P.sum((0, 1)))}
        summ = {}
        for name, (g, p) in marg.items():
            c = np.cumsum(p) / p.sum()
            summ[name] = {"median": float(np.interp(0.5, c, g)), "q16": float(np.interp(0.16, c, g)),
                          "q84": float(np.interp(0.84, c, g)), "q95": float(np.interp(0.95, c, g)),
                          "mode": float(g[np.argmax(p)])}
        imax = np.unravel_index(np.argmax(L), L.shape)
        summ["mle"] = {"tau": float(tau[imax[0]]), "s": float(s[imax[1]]), "w": float(w[imax[2]])}
        wt = 1 / sy_tot ** 2
        m = np.sum(wt * y) / np.sum(wt)
        summ["chi2_const_angle"] = float(np.sum(wt * (y - m) ** 2))
        wr = 1 / sx ** 2
        mr = np.sum(wr * x) / np.sum(wr)
        summ["chi2_const_RM"] = float(np.sum(wr * (x - mr) ** 2))
        summ["corr_angle_RM"] = float(np.corrcoef(y, x)[0, 1])
        summ["slope_angle_RM"] = float(np.polyfit(x, y, 1, w=1 / sy_tot)[0])
        summ["leak_slope"] = float(-np.mean(LAMBDA2_EFF) * R2D)
        summ["edge_mass"] = {name: float(p[-3:].sum()) for name, (g, p) in marg.items()}
        out[key] = {"summary": summ, "marginals": {k: (v[0].tolist(), v[1].tolist())
                                                   for k, v in marg.items()},
                    "data": {"x": x.tolist(), "y": y.tolist(), "sx": sx.tolist(),
                             "sy_tot": sy_tot.tolist()},
                    "_grid": (tau, s, w), "_post": P}
    out["corr_chi0A_chi0B"] = float(np.corrcoef(tab["a"]["chi0"], tab["b"]["chi0"])[0, 1])
    out["corr_RMA_RMB"] = float(np.corrcoef(tab["a"]["RM"], tab["b"]["RM"])[0, 1])
    return out


def posterior_draws(dec: Dict, n: int = 400, seed: int = 21, keys=("a", "b", "diff")
                    ) -> Dict[str, np.ndarray]:
    """Joint posterior draws of (s, w) from each grid posterior (cell-jittered)."""
    rng = np.random.default_rng(seed)
    out = {}
    for key in keys:
        tau, s, w = dec[key]["_grid"]
        P = dec[key]["_post"].ravel()
        idx = rng.choice(P.size, size=n, p=P / P.sum())
        i, j, k = np.unravel_index(idx, dec[key]["_post"].shape)
        ds, dw = s[1] - s[0], w[1] - w[0]
        out[f"s_{key}"] = np.clip(s[j] + rng.uniform(-0.5, 0.5, n) * ds, 0, None)
        out[f"w_{key}"] = np.clip(w[k] + rng.uniform(-0.5, 0.5, n) * dw, 0, None)
    return out


def inflation_differential(s_d, w_d) -> np.ndarray:
    """Per-epoch Theta inflation (deg) from the differential unmodelled parts."""
    return np.sqrt((LAMBDA2_EFF * R2D * s_d) ** 2 + w_d ** 2)


def inflation_from_draw(sA, wA, sB, wB) -> np.ndarray:
    """Per-epoch Theta inflation (deg) for one posterior draw, independent images."""
    return np.sqrt((LAMBDA2_EFF * R2D) ** 2 * (sA ** 2 + sB ** 2) + wA ** 2 + wB ** 2)


# ---------------------------------------------------------------------------------------
# RM-synthesis demonstration (Deshmukh+26 band and method)
# ---------------------------------------------------------------------------------------

def _rm_synthesis_derotate(lam2, q, u, phi_grid):
    lam0 = lam2.mean()
    P = q + 1j * u
    F = np.array([np.mean(P * np.exp(-2j * ph * (lam2 - lam0))) for ph in phi_grid])
    i = int(np.argmax(np.abs(F)))
    if 0 < i < len(phi_grid) - 1:                      # parabolic refinement of the peak
        y0, y1, y2 = np.abs(F[i - 1:i + 2])
        dph = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (phi_grid[1] - phi_grid[0])
    else:
        dph = 0.0
    ph = phi_grid[i] + dph
    Fp = np.mean(P * np.exp(-2j * ph * (lam2 - lam0)))
    chi_lam0 = 0.5 * np.angle(Fp) * R2D
    return ph, ((chi_lam0 - ph * lam0 * R2D) + 90) % 180 - 90, lam0


def qu_demo(n_epoch: int = 400, seed: int = 7) -> Dict:
    """(a) real screen change absorbed; (b) unmodelled second component leaks."""
    rng = np.random.default_rng(seed)
    nu = np.linspace(2.01e9, 7.99e9, 300)
    lam2 = (2.99792458e8 / nu) ** 2
    phi = np.arange(-60.0, 120.0, 0.5)
    chi_true, rm0, p, snr = 20.0, 22.0, 0.0285, 60.0       # image-A-like
    out = {}
    for case in ("real_change", "unmodelled"):
        rms, chis = [], []
        for _ in range(n_epoch):
            if case == "real_change":
                rm = rm0 + rng.normal(0, 5.0)
                P = p * np.exp(2j * (np.radians(chi_true) + rm * lam2))
            else:
                a = rng.uniform(0.1, 0.4); drm = rng.uniform(-40, 40)
                chi2 = rng.uniform(-90, 90)
                P = p * (np.exp(2j * (np.radians(chi_true) + rm0 * lam2)) +
                         a * np.exp(2j * (np.radians(chi2) + (rm0 + drm) * lam2)))
            noise = p / snr
            q = P.real + rng.normal(0, noise, lam2.size); u = P.imag + rng.normal(0, noise, lam2.size)
            rm_hat, chi0_hat, lam0 = _rm_synthesis_derotate(lam2, q, u, phi)
            rms.append(rm_hat); chis.append(chi0_hat)
        rms = np.array(rms); chis = np.array(chis)
        err = (chis - chi_true + 90) % 180 - 90
        out[case] = {"rm": rms.tolist(), "chi0_err": err.tolist(),
                     "slope": float(np.polyfit(rms, err, 1)[0]),
                     "corr": float(np.corrcoef(rms, err)[0, 1]),
                     "rms_rm": float(np.std(rms)), "rms_chi0": float(np.std(err))}
    out["leak_slope_expected"] = float(-lam2.mean() * R2D)
    # injection: a common achromatic rotation of image A must be recovered with unit slope
    deltas = np.array([-10.0, -5.0, 0.0, 5.0, 10.0]); rec = []
    for dl in deltas:
        vals = []
        for _ in range(40):
            P = p * np.exp(2j * (np.radians(chi_true + dl) + rm0 * lam2))
            noise = p / snr
            q = P.real + rng.normal(0, noise, lam2.size); u = P.imag + rng.normal(0, noise, lam2.size)
            vals.append(_rm_synthesis_derotate(lam2, q, u, phi)[1])
        rec.append(np.mean(vals))
    out["injection_slope"] = float(np.polyfit(deltas, np.array(rec), 1)[0])
    return out


if __name__ == "__main__":
    tab = derotated_table()
    print("chi0_A", np.round(tab["a"]["chi0"], 2), "\nchi0_B", np.round(tab["b"]["chi0"], 2))
    print("Theta recomputed", np.round(tab["Theta"], 2), " published", tab["Theta_published"])
    dec = decompose()
    for key in ("a", "b", "diff"):
        sm = dec[key]["summary"]
        print(key, {k: (round(v, 3) if isinstance(v, float) else
                        {a: round(b, 3) for a, b in v.items()}) for k, v in sm.items()})
    print("corr chi0A-chi0B", round(dec["corr_chi0A_chi0B"], 3), " corr RMA-RMB", round(dec["corr_RMA_RMB"], 3))
    d = posterior_draws(dec)
    inf_d = np.array([inflation_differential(a, b) for a, b in zip(d["s_diff"], d["w_diff"])])
    inf_i = np.array([inflation_from_draw(*z) for z in zip(d["s_a"], d["w_a"], d["s_b"], d["w_b"])])
    print("differential inflation 16/50/84:", np.round(np.percentile(inf_d, [16, 50, 84], 0), 2))
    print("independent-image inflation 16/50/84:", np.round(np.percentile(inf_i, [16, 50, 84], 0), 2))
    demo = qu_demo()
    for c in ("real_change", "unmodelled"):
        print(c, {k: round(v, 3) for k, v in demo[c].items() if not isinstance(v, list)})
    print("expected leak slope", round(demo["leak_slope_expected"], 3),
          " injection slope", round(demo["injection_slope"], 4))
