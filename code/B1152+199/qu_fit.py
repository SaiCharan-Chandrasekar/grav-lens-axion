"""
qu_fit.py
=========

The Q,U forward model for a lensed image, and the two fitters compared throughout:

  1. `fit_chi_line`   the conventional wrap-aware straight-line fit to chi(lambda^2).
                      Fast, standard, and WRONG whenever the Faraday structure is complex.

  2. `fit_qu`         a multi-start, multi-component fit in Stokes Q and U directly.
                      This is the methodological choice the whole project rests on.

WHY QU-FITTING RATHER THAN FITTING THE ANGLE
--------------------------------------------
For a single Faraday screen, chi(lambda^2) = chi_0 + RM lambda^2 exactly, and the line fit
is optimal. Real sightlines are not single screens. With two or more emitting components
at different Faraday depths inside the beam, the observed polarization is the VECTOR SUM

    P(lambda^2) = sum_k p_k exp[2 i (chi_k + RM_k lambda^2)] exp[-2 sigma_k^2 lambda^4]

and chi = (1/2) arg P is a nonlinear, non-monotonic function of lambda^2. Fitting a line
to it does not estimate any physical angle; it estimates a beat pattern. The resulting bias
in the inferred achromatic offset is O(1 deg), which is several times the alpha_EM/2
quantum, so it is not a small correction -- it is the difference between a measurement and
an artefact.

Q and U, by contrast, are LINEAR in the component amplitudes and have Gaussian, uncorrelated
noise. Fitting there is well posed regardless of how complex the Faraday structure is, and
the achromatic offset comes out as a genuine parameter with a genuine covariance.

The external depolarization term exp[-2 sigma_k^2 lambda^4] is Burn (1966); the
multi-component treatment follows O'Sullivan et al. (2012) and the RM-Tools QU-fitting
methodology.

CONVENTION
    chi is measured in RADIANS internally and degrees at every interface.
    P = Q + iU = p exp(2 i chi), so chi = 0.5 arctan2(U, Q).
    RM is uppercase throughout, as a physics acronym; every other identifier is snake_case.

Packages: numpy, scipy.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import least_squares

RAD2DEG = 180.0 / np.pi
DEG2RAD = np.pi / 180.0


# ---------------------------------------------------------------------------------------
# Forward model
# ---------------------------------------------------------------------------------------

@dataclass
class FaradayComponent:
    """One Faraday-thin emitting component inside the beam."""
    p_frac: float           # fractional polarized amplitude
    chi_0_deg: float        # intrinsic angle at lambda^2 = 0
    RM: float               # rad m^-2
    sigma_RM: float = 0.0   # external depolarization dispersion, rad m^-2


def model_qu(lambda_sq: np.ndarray, components: Sequence[FaradayComponent],
             chi_achromatic_deg: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stokes Q, U for a sum of Faraday components plus an ACHROMATIC rotation applied to the
    whole sightline (the topological term, plus any other achromatic contaminant -- they
    are indistinguishable within one image, which is the entire point of the degeneracy).
    """
    lambda_sq = np.asarray(lambda_sq, dtype=float)
    p_complex = np.zeros_like(lambda_sq, dtype=complex)
    for c in components:
        phase = 2.0 * ((c.chi_0_deg + chi_achromatic_deg) * DEG2RAD + c.RM * lambda_sq)
        depol = np.exp(-2.0 * c.sigma_RM ** 2 * lambda_sq ** 2)
        p_complex = p_complex + c.p_frac * depol * np.exp(1j * phase)
    return p_complex.real, p_complex.imag


def chi_from_qu(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Position angle in degrees, folded to [-90, +90)."""
    return 0.5 * RAD2DEG * np.arctan2(u, q)


def synth_observation(lambda_sq: np.ndarray, components: Sequence[FaradayComponent],
                      sigma_qu: float, rng: np.random.Generator,
                      chi_achromatic_deg: float = 0.0) -> Dict[str, np.ndarray]:
    """Forward model plus per-channel Gaussian noise in Q and U (equal, uncorrelated)."""
    q, u = model_qu(lambda_sq, components, chi_achromatic_deg)
    q = q + rng.normal(0.0, sigma_qu, q.shape)
    u = u + rng.normal(0.0, sigma_qu, u.shape)
    p = np.hypot(q, u)
    chi_deg = chi_from_qu(q, u)
    # error propagation: sigma_chi = sigma_qu / (2 p), radians
    sigma_chi_deg = RAD2DEG * sigma_qu / (2.0 * np.maximum(p, 1e-12))
    return {"lambda_sq": lambda_sq, "q": q, "u": u, "p": p,
            "chi_deg": chi_deg, "sigma_chi_deg": sigma_chi_deg,
            "sigma_qu": np.full_like(q, sigma_qu)}


# ---------------------------------------------------------------------------------------
# Fitter 1: wrap-aware chi(lambda^2) line fit
# ---------------------------------------------------------------------------------------

@dataclass
class LineFitResult:
    chi_0_deg: float
    chi_0_err: float
    RM: float
    RM_err: float
    chi2: float
    dof: int
    residual_deg: np.ndarray = field(repr=False, default=None)


def _wrap_deg(x):
    return (np.asarray(x) + 90.0) % 180.0 - 90.0


def fit_chi_line(lambda_sq: np.ndarray, chi_deg: np.ndarray, sigma_chi_deg: np.ndarray,
                 RM_search: Tuple[float, float] = (-1200.0, 1200.0),
                 n_grid: int = 24001) -> LineFitResult:
    """
    Grid-then-polish fit of chi = chi_0 + RM lambda^2, wrap-aware.

    The grid stage is not optional. chi is only defined modulo 180 deg, so the chi^2
    surface in RM is multi-modal with a spacing set by the band's lambda^2 coverage; a
    gradient fit from a single start lands in whichever alias it happens to be nearest.
    A dense grid over the physical RM range, followed by a local polish, is the only
    reliable way to pick the right one. For B1152 image B (RM = 517) the aliases are
    ~330 rad m^-2 apart across an L-band lambda^2 span, so this matters.
    """
    lambda_sq = np.asarray(lambda_sq, float)
    chi_deg = np.asarray(chi_deg, float)
    sigma = np.asarray(sigma_chi_deg, float)

    RM_grid = np.linspace(RM_search[0], RM_search[1], n_grid)
    best_chi2, best_RM, best_chi_0 = np.inf, 0.0, 0.0
    w = 1.0 / sigma ** 2
    for RM in RM_grid:
        resid = _wrap_deg(chi_deg - RM * lambda_sq * RAD2DEG)
        # weighted circular mean of the residual, in the doubled angle
        s = np.sum(w * np.sin(2.0 * resid * DEG2RAD))
        c = np.sum(w * np.cos(2.0 * resid * DEG2RAD))
        chi_0 = 0.5 * RAD2DEG * np.arctan2(s, c)
        chi2 = float(np.sum(w * _wrap_deg(resid - chi_0) ** 2))
        if chi2 < best_chi2:
            best_chi2, best_RM, best_chi_0 = chi2, RM, chi_0

    def residuals(theta):
        chi_0, RM = theta
        return _wrap_deg(chi_deg - chi_0 - RM * lambda_sq * RAD2DEG) / sigma

    sol = least_squares(residuals, x0=[best_chi_0, best_RM], method="lm", xtol=1e-14)
    chi_0, RM = sol.x
    resid = residuals(sol.x)
    chi2 = float(np.sum(resid ** 2))
    dof = max(len(lambda_sq) - 2, 1)

    # covariance from the Jacobian
    jac = sol.jac
    try:
        cov = np.linalg.inv(jac.T @ jac)
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.array([np.nan, np.nan])

    return LineFitResult(chi_0_deg=float(chi_0), chi_0_err=float(err[0]),
                         RM=float(RM), RM_err=float(err[1]),
                         chi2=chi2, dof=dof,
                         residual_deg=_wrap_deg(chi_deg - chi_0 - RM * lambda_sq * RAD2DEG))


# ---------------------------------------------------------------------------------------
# Fitter 2: multi-component Q,U fit
# ---------------------------------------------------------------------------------------

@dataclass
class QUFitResult:
    components: List[FaradayComponent]
    chi_0_deg: float          # angle of the dominant component at lambda^2 = 0
    chi_0_err: float
    RM_dominant: float
    RM_dominant_err: float
    chi2: float
    dof: int
    n_components: int
    success: bool


def _pack(components: Sequence[FaradayComponent]) -> np.ndarray:
    out = []
    for c in components:
        out += [c.p_frac, c.chi_0_deg, c.RM, c.sigma_RM]
    return np.array(out, float)


def _unpack(theta: np.ndarray) -> List[FaradayComponent]:
    """
    Rebuild components, canonicalizing the amplitude sign.

    A negative p_frac is exactly equivalent to a positive one with chi_0 shifted by 90 deg,
    because the model carries exp(2 i chi). The optimizer is free to wander into the
    negative branch, and if it does, the reported chi_0 comes out 90 deg away from the
    physical angle -- which then contaminates the differential angle by exactly 90 deg.
    Folding the sign here removes that failure mode at the source rather than trying to
    detect it downstream.
    """
    comps = []
    for i in range(0, len(theta), 4):
        p_frac, chi_0 = theta[i], theta[i + 1]
        if p_frac < 0:
            p_frac, chi_0 = -p_frac, chi_0 + 90.0
        comps.append(FaradayComponent(p_frac, float(_wrap_deg(chi_0)),
                                      theta[i + 2], abs(theta[i + 3])))
    return comps


def fit_qu(lambda_sq: np.ndarray, q_obs: np.ndarray, u_obs: np.ndarray,
           sigma_qu: np.ndarray, n_components: int = 2,
           RM_seeds: Optional[Sequence[float]] = None,
           n_restarts: int = 12, seed: int = 11) -> QUFitResult:
    """
    Multi-start least squares on Q and U jointly.

    Residuals are stacked [ (Q_model - Q_obs)/sigma , (U_model - U_obs)/sigma ], which is
    the correct likelihood: Q and U noise is Gaussian and independent, whereas chi noise is
    neither (it is heteroscedastic and, at low signal-to-noise, non-Gaussian and bounded).

    Multi-start is required for the same aliasing reason as the line fit, and additionally
    because a multi-component model has a genuinely multi-modal likelihood: swapping which
    component is called "dominant" is an exact relabelling symmetry.
    """
    lambda_sq = np.asarray(lambda_sq, float)
    q_obs, u_obs = np.asarray(q_obs, float), np.asarray(u_obs, float)
    sigma = np.asarray(sigma_qu, float)
    rng = np.random.default_rng(seed)

    if RM_seeds is None:
        # Seeds from the n_components strongest peaks of the Faraday dispersion function.
        #
        # One seed is not enough for a multi-component fit. If the components sit tens of
        # rad m^-2 apart, random perturbations around a single peak never reach the second
        # one, and the fit converges to a single-component solution wearing two labels --
        # which then reports a badly biased intrinsic angle. Taking the top peaks of the
        # FDF is the standard RM-synthesis way to locate components before fitting them.
        RM_trial = np.linspace(-1200.0, 1200.0, 4801)
        p_complex = q_obs + 1j * u_obs
        fdf = np.array([np.abs(np.mean(p_complex * np.exp(-2j * RM * lambda_sq)))
                        for RM in RM_trial])
        peaks, taken = [], np.zeros_like(fdf, dtype=bool)
        for _ in range(max(n_components, 1)):
            masked = np.where(taken, -np.inf, fdf)
            i_pk = int(np.argmax(masked))
            peaks.append(float(RM_trial[i_pk]))
            lo = max(i_pk - 60, 0)
            hi = min(i_pk + 61, len(fdf))
            taken[lo:hi] = True
        RM_seeds = peaks

    p_scale = float(np.mean(np.hypot(q_obs, u_obs)))

    def residuals(theta):
        comps = _unpack(theta)
        q_m, u_m = model_qu(lambda_sq, comps)
        return np.concatenate([(q_m - q_obs) / sigma, (u_m - u_obs) / sigma])

    best, best_chi2 = None, np.inf
    for i in range(n_restarts):
        comps = []
        for k in range(n_components):
            RM_start = RM_seeds[min(k, len(RM_seeds) - 1)] + rng.normal(0, 15.0 * (i > 0))
            comps.append(FaradayComponent(
                p_frac=p_scale / n_components * (1.0 + 0.2 * rng.normal() * (i > 0)),
                chi_0_deg=rng.uniform(-90, 90) if i > 0 else 0.0,
                RM=RM_start,
                sigma_RM=abs(rng.normal(0, 3.0)) if i > 0 else 1.0))
        try:
            sol = least_squares(residuals, x0=_pack(comps), method="lm",
                                xtol=1e-12, ftol=1e-12, max_nfev=20000)
        except Exception:
            continue
        chi2 = float(np.sum(sol.fun ** 2))
        if chi2 < best_chi2:
            best_chi2, best = chi2, sol

    if best is None:
        return QUFitResult([], np.nan, np.nan, np.nan, np.nan, np.inf, 1,
                           n_components, False)

    comps = _unpack(best.x)
    order = np.argsort([-abs(c.p_frac) for c in comps])
    comps = [comps[i] for i in order]
    dom = comps[0]

    # pinv rather than inv: with sigma_RM pinned near zero the Jacobian is rank
    # deficient in that direction, which is a real degeneracy, not a failure.
    cov = np.linalg.pinv(best.jac.T @ best.jac)
    err = np.sqrt(np.abs(np.diag(cov)))
    i_dom = int(order[0]) * 4

    return QUFitResult(
        components=comps,
        chi_0_deg=float(_wrap_deg(dom.chi_0_deg)),
        chi_0_err=float(err[i_dom + 1]),
        RM_dominant=float(dom.RM), RM_dominant_err=float(err[i_dom + 2]),
        chi2=best_chi2, dof=max(2 * len(lambda_sq) - len(best.x), 1),
        n_components=n_components, success=True)


# ---------------------------------------------------------------------------------------
# Differential quantity and nested model comparison
# ---------------------------------------------------------------------------------------

def differential_angle_deg(chi_a_deg: float, chi_b_deg: float) -> float:
    """The observable. Folded to [-90, +90) because these are orientations."""
    return float(_wrap_deg(chi_a_deg - chi_b_deg))


def compare_models(chi2_null: float, chi2_topo: float, delta_dof: int = 1) -> Dict:
    """
    Nested likelihood-ratio test. M0 is M1 with chi_topo fixed to zero, so under M0
    Delta_chi2 follows a chi^2 distribution with delta_dof degrees of freedom (Wilks), and
    the detection significance of the achromatic term is sqrt(Delta_chi2) for delta_dof = 1.
    """
    d = float(chi2_null - chi2_topo)
    return {"delta_chi2": d, "delta_dof": delta_dof,
            "significance_sigma": float(np.sqrt(max(d, 0.0))) if delta_dof == 1 else np.nan}


if __name__ == "__main__":
    from b1152_data import BAND, FARADAY
    lam2 = BAND.lambda_sq()
    rng = np.random.default_rng(0)
    comps = [FaradayComponent(FARADAY.p_frac_a, FARADAY.chi_a1_deg, FARADAY.RM_a, 1.0)]
    obs = synth_observation(lam2, comps, 0.10 * FARADAY.p_frac_a, rng)
    lf = fit_chi_line(lam2, obs["chi_deg"], obs["sigma_chi_deg"])
    qf = fit_qu(lam2, obs["q"], obs["u"], obs["sigma_qu"], n_components=1)
    print("SELF-TEST, single Faraday screen (image A parameters)")
    print(f"   truth      RM = {FARADAY.RM_a:+8.3f}   chi_0 = {FARADAY.chi_a1_deg:+7.3f}")
    print(f"   line fit   RM = {lf.RM:+8.3f} +/- {lf.RM_err:.3f}   "
          f"chi_0 = {lf.chi_0_deg:+7.3f} +/- {lf.chi_0_err:.3f}")
    print(f"   QU fit     RM = {qf.RM_dominant:+8.3f} +/- {qf.RM_dominant_err:.3f}   "
          f"chi_0 = {qf.chi_0_deg:+7.3f} +/- {qf.chi_0_err:.3f}")
    print("   Both agree when the sightline really is a single screen. They diverge")
    print("   as soon as it is not; that divergence is figure 5.")
