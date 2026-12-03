"""
quad_fit.py
===========

Joint fit of all four images simultaneously in Stokes Q and U.

Why Q and U and not the pairwise position-angle difference
----------------------------------------------------------
chi = 0.5 * atan2(U, Q) is a non-linear function of the data. When the source is
a superposition of components with different intrinsic angles -- which it always
is, and which microlensing reweights differently in each macro-image -- the arg()
of the vector sum is biased in a way that has no clean lambda^2 signature and
therefore mimics an achromatic offset. Fitting Q and U removes this by
construction. It also handles the n*pi ambiguity of the position angle without
any unwrapping step, and it degrades gracefully at low signal-to-noise where the
position angle error is non-Gaussian.

Models
------
    M0  null      : shared source position angle chi_src(tau), per-image RM_i and
                    Faraday dispersion sigma_RM_i. No achromatic per-image offset.
    M1  topological: M0 + a single achromatic amplitude q multiplying a FIXED
                    geometric winding pattern n_i in {0,1}. One extra parameter.
    M2  free      : M0 + three free per-image achromatic offsets (the reference
                    image is fixed at zero). Three extra parameters.

M1 is M2 restricted to a one-dimensional, geometrically admissible direction.
Comparing the three is the whole inference:

    chi2(M0) - chi2(M1)   -> is there an achromatic residual at all?
    chi2(M1) - chi2(M2)   -> is its pattern across the four images consistent
                             with a straight string projected on the lens plane?

Parameterisation
----------------
The complex model for image i, epoch e, channel c is

    P = a_{i,e} * I_obs * (nu/nu_ref)^beta_p * exp(-2 sigma_RM_i^2 lam^4)
        * exp{ 2i [ chi_src(tau_{i,e}) + kappa ln(nu/nu_ref)
                    + RM_i lam^2 + dchi_i ] }

chi_src is a piecewise-linear function of INTRINSIC time tau = t_obs - t_delay,
with free values at fixed knots. Because the fitter evaluates it at the ASSUMED
delay, an error dt_i in the delay feeds straight through as an achromatic offset
of size (d chi_src / d tau) * dt_i. That is nuisance N3, propagated exactly.

The real amplitudes a_{i,e} enter linearly and are profiled out analytically at
every likelihood call, so the non-linear parameter vector is only

    [chi_src knots | kappa | beta_p | RM_i | sigma_RM_i | (q or dchi_i)]

which is 22 parameters for M0 on a four-image system with 14 knots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from quad_mock import QuadDataset
from quad_model import DEG, CHI_QUANTUM_DEG

# ----------------------------------------------------------------------------
# Parameter bookkeeping
# ----------------------------------------------------------------------------


@dataclass
class ParamLayout:
    n_img: int
    n_knot: int
    model: str                      # 'M0' | 'M1' | 'M2'
    tau_knots: np.ndarray
    winding: Optional[np.ndarray] = None
    i_ref: int = 0
    # 'per_image': kappa_{i,1}, kappa_{i,2} free for every image (absorbs chromatic
    #              source structure that differs between images, e.g. microlensing
    #              reweighting components; costly, needs wide frequency leverage)
    # 'global'   : one pair shared by all images (sufficient when C2 is negligible)
    chromatic: str = "per_image"
    # Time-variable Faraday screens: if set, every image gets a free RM offset at
    # every epoch, regularised by a Gaussian prior of this width (rad/m^2). This is
    # how RM time variability enters as an intrinsic error of the Faraday measures.
    rm_jitter_sigma: Optional[float] = None
    # Within-epoch structure (version 6): an achromatic offset per image and epoch,
    # regularised by a Gaussian prior of this width (degrees, scalar or per image).
    # It carries the error that one RM per epoch cannot absorb into the
    # extrapolated intrinsic angle of that epoch.
    theta_jitter_sigma: Optional[float] = None
    n_epoch: int = 0
    # Version 6.3, explicit within-epoch Faraday terms, both per selected image-epoch:
    #  * session screens: session_mask (n_chan bool) marks the channels observed in
    #    the second session of an epoch; session_sel (n_img x n_epoch bool) marks the
    #    image-epochs that get a free RM offset dRMs on those channels (weak Gaussian
    #    prior of width session_prior, rad/m^2, for numerical stability only);
    #  * a second Faraday component of the partial-coverage form
    #        P -> P [1 + f exp(2i dRMcx lambda^2)],   f >= 0,
    #    i.e. part of the emission seen through an extra screen with the same
    #    intrinsic angle, so a common (topological) rotation multiplies both; cx_sel
    #    (n_img x n_epoch bool) marks the image-epochs that carry (f, dRMcx).
    session_mask: Optional[np.ndarray] = None
    session_sel: Optional[np.ndarray] = None
    session_prior: float = 1.0e3
    cx_sel: Optional[np.ndarray] = None
    #  * per image-epoch chromatic terms dk1_ie ln(nu/nu_ref) + dk2_ie ln^2(nu/nu_ref)
    #    with Gaussian prior widths dk_sigma = (s1, s2) (radians... in degrees of
    #    angle per unit ln nu, like kappa): they absorb weak Faraday structure that is
    #    smooth in frequency within one epoch and differs between epochs, which the
    #    epoch-shared kappa_{i,1}, kappa_{i,2} cannot absorb.
    dk_sigma: Optional[Tuple[float, float]] = None
    #  * fixed local terms (block-coordinate descent, rm_epochs.fit_bcd): arrays of
    #    shape (n_img, n_epoch) applied as constants when the corresponding free
    #    slices are absent: fixed_dRM, fixed_dRMs (on session_mask channels),
    #    fixed_cx_f, fixed_cx_dRM.
    fixed_dRM: Optional[np.ndarray] = None
    fixed_dRMs: Optional[np.ndarray] = None
    fixed_cx_f: Optional[np.ndarray] = None
    fixed_cx_dRM: Optional[np.ndarray] = None

    def __post_init__(self):
        self.slices: Dict[str, slice] = {}
        j = 0
        self.slices["chi_knot"] = slice(j, j + self.n_knot); j += self.n_knot
        nk = 2 * self.n_img if self.chromatic == "per_image" else 2
        self.slices["kappa"] = slice(j, j + nk); j += nk
        self.slices["beta_p"] = slice(j, j + self.n_img); j += self.n_img
        self.slices["RM"] = slice(j, j + self.n_img); j += self.n_img
        self.slices["sigma_RM"] = slice(j, j + self.n_img); j += self.n_img
        if self.rm_jitter_sigma is not None:
            k = self.n_img * self.n_epoch
            self.slices["dRM"] = slice(j, j + k); j += k
        if self.theta_jitter_sigma is not None:
            k = self.n_img * self.n_epoch
            self.slices["dTh"] = slice(j, j + k); j += k
        if self.session_sel is not None and np.any(self.session_sel):
            k = int(np.sum(self.session_sel))
            self.slices["dRMs"] = slice(j, j + k); j += k
        if self.cx_sel is not None and np.any(self.cx_sel):
            k = int(np.sum(self.cx_sel))
            self.slices["cx_f"] = slice(j, j + k); j += k
            self.slices["cx_dRM"] = slice(j, j + k); j += k
        if self.dk_sigma is not None:
            k = self.n_img * self.n_epoch
            self.slices["dk1"] = slice(j, j + k); j += k
            self.slices["dk2"] = slice(j, j + k); j += k
        if self.model == "M1":
            self.slices["dchi_topo"] = slice(j, j + 1); j += 1
        elif self.model == "M2":
            self.slices["dchi_free"] = slice(j, j + self.n_img - 1); j += self.n_img - 1
        self.n_param = j

    def names(self) -> List[str]:
        out = [f"chi_knot_{k}" for k in range(self.n_knot)]
        if self.chromatic == "per_image":
            out += [f"kappa{k}_{i}" for i in range(self.n_img) for k in (1, 2)]
        else:
            out += ["kappa1", "kappa2"]
        out += [f"beta_p_{i}" for i in range(self.n_img)]
        out += [f"RM_{i}" for i in range(self.n_img)]
        out += [f"sigma_RM_{i}" for i in range(self.n_img)]
        if "dRM" in self.slices:
            out += [f"dRM_{i}_{e}" for i in range(self.n_img) for e in range(self.n_epoch)]
        if "dTh" in self.slices:
            out += [f"dTheta_{i}_{e}" for i in range(self.n_img) for e in range(self.n_epoch)]
        if "dRMs" in self.slices:
            out += [f"dRMs_{i}_{e}" for i, e in zip(*np.nonzero(self.session_sel))]
        if "cx_f" in self.slices:
            ie = list(zip(*np.nonzero(self.cx_sel)))
            out += [f"cx_f_{i}_{e}" for i, e in ie] + [f"cx_dRM_{i}_{e}" for i, e in ie]
        if self.model == "M1":
            out += ["dchi_topo"]
        elif self.model == "M2":
            out += [f"dchi_{i}" for i in range(self.n_img) if i != self.i_ref]
        return out

    def achromatic_offsets(self, theta: np.ndarray) -> np.ndarray:
        """dchi_i in degrees, for every image."""
        d = np.zeros(self.n_img)
        if self.model == "M1":
            q = theta[self.slices["dchi_topo"]][0]
            d = q * np.asarray(self.winding, dtype=float)
        elif self.model == "M2":
            free = theta[self.slices["dchi_free"]]
            k = 0
            for i in range(self.n_img):
                if i == self.i_ref:
                    continue
                d[i] = free[k]; k += 1
        return d


# ----------------------------------------------------------------------------
# Forward model and residuals
# ----------------------------------------------------------------------------


def _cx_factor(theta: np.ndarray, lay: ParamLayout, lam2: np.ndarray):
    """Complex factor 1 + f exp(2i dRMcx lambda^2) of the selected image-epochs,
    shape (n_img, n_epoch, n_chan); None if no second component is fitted."""
    if "cx_f" not in lay.slices:
        if lay.fixed_cx_f is None:
            return None
        return 1.0 + lay.fixed_cx_f[:, :, None] * np.exp(2j * lay.fixed_cx_dRM[:, :, None] * lam2[None, None, :])
    F = np.ones((lay.n_img, lay.n_epoch, len(lam2)), dtype=complex)
    f = theta[lay.slices["cx_f"]]; d = theta[lay.slices["cx_dRM"]]
    ii, ee = np.nonzero(lay.cx_sel)
    F[ii, ee, :] = 1.0 + f[:, None] * np.exp(2j * d[:, None] * lam2[None, :])
    return F


def _model_phase(theta: np.ndarray, lay: ParamLayout, data: QuadDataset,
                 tau: np.ndarray, ln_nu_ratio: np.ndarray,
                 lam2: np.ndarray) -> np.ndarray:
    """2*chi_model in radians, shape (n_img, n_epoch, n_chan)."""
    chi_knot = theta[lay.slices["chi_knot"]]
    kappa = theta[lay.slices["kappa"]]
    kappa = (kappa.reshape(lay.n_img, 2) if lay.chromatic == "per_image"
             else np.tile(kappa, (lay.n_img, 1)))
    RM = theta[lay.slices["RM"]]
    dchi = lay.achromatic_offsets(theta)

    # source term: piecewise linear in intrinsic time
    chi_src = np.interp(tau, lay.tau_knots, chi_knot)          # (n_img, n_epoch)

    if "dRM" in lay.slices:
        dRM = theta[lay.slices["dRM"]].reshape(lay.n_img, lay.n_epoch)
        rm_term = (RM[:, None] + dRM)[:, :, None] * lam2[None, None, :] * DEG
    elif lay.fixed_dRM is not None:
        rm_term = (RM[:, None] + lay.fixed_dRM)[:, :, None] * lam2[None, None, :] * DEG
    else:
        rm_term = RM[:, None, None] * lam2[None, None, :] * DEG
    chi = (chi_src[:, :, None]
           + (kappa[:, 0:1] * ln_nu_ratio[None, :]
              + kappa[:, 1:2] * ln_nu_ratio[None, :] ** 2)[:, None, :]
           + rm_term
           + dchi[:, None, None])
    if "dTh" in lay.slices:
        chi = chi + theta[lay.slices["dTh"]].reshape(lay.n_img, lay.n_epoch)[:, :, None]
    if "dk1" in lay.slices:
        k1 = theta[lay.slices["dk1"]].reshape(lay.n_img, lay.n_epoch)
        k2 = theta[lay.slices["dk2"]].reshape(lay.n_img, lay.n_epoch)
        chi = chi + k1[:, :, None] * ln_nu_ratio[None, None, :] + k2[:, :, None] * ln_nu_ratio[None, None, :] ** 2
    if "dRMs" in lay.slices:
        ds = np.zeros((lay.n_img, lay.n_epoch))
        ds[np.nonzero(lay.session_sel)] = theta[lay.slices["dRMs"]]
        chi = chi + ds[:, :, None] * (lam2 * lay.session_mask)[None, None, :] * DEG
    elif lay.fixed_dRMs is not None and lay.session_mask is not None:
        chi = chi + lay.fixed_dRMs[:, :, None] * (lam2 * lay.session_mask)[None, None, :] * DEG
    phase = 2.0 * chi / DEG
    F = _cx_factor(theta, lay, lam2)
    if F is not None:
        phase = phase + np.angle(F)
    return phase


def _model_envelope(theta: np.ndarray, lay: ParamLayout, data: QuadDataset,
                    nu_ratio: np.ndarray, lam2: np.ndarray) -> np.ndarray:
    """Real, positive amplitude envelope (before the profiled a_{i,e})."""
    beta_p = theta[lay.slices["beta_p"]]
    sigma_RM = theta[lay.slices["sigma_RM"]]
    depol = np.exp(-2.0 * (sigma_RM[:, None] ** 2) * (lam2[None, :] ** 2))   # (n_img, n_chan)
    depol = np.broadcast_to(depol[:, None, :], (lay.n_img, data.n_epoch, len(lam2)))
    if getattr(data, "dlam2_m2", None) is not None:
        # intra-channel depolarization with the rotation measure of each epoch
        # (version 6.3; earlier versions used RM_i for every epoch, an amplitude
        # mismatch that raised chi^2/dof to ~1.17 with between-epoch RM variability)
        RM = theta[lay.slices["RM"]]
        if "dRM" in lay.slices:
            RMe = RM[:, None] + theta[lay.slices["dRM"]].reshape(lay.n_img, data.n_epoch)
        elif lay.fixed_dRM is not None:
            RMe = RM[:, None] + lay.fixed_dRM
        else:
            RMe = np.broadcast_to(RM[:, None], (lay.n_img, data.n_epoch))
        depol = depol * np.abs(np.sinc(RMe[:, :, None] * data.dlam2_m2[None, None, :] / np.pi))
    spec = nu_ratio[None, :] ** beta_p[:, None]                              # (n_img, n_chan)
    env = data.I_model * spec[:, None, :] * depol
    F = _cx_factor(theta, lay, lam2)
    if F is not None:
        env = env * np.abs(F)
    return env


def _profile_amplitudes(Q, U, sigma, env, phase):
    """Analytic least-squares solution for a_{i,e} given the phases.

    With P_model = a * env * exp(i*phase), the chi^2 is quadratic in a:
        a_hat = sum_c w (Q cos + U sin) env / sum_c w env^2,    w = 1/sigma^2
    """
    w = 1.0 / sigma ** 2
    cos_p, sin_p = np.cos(phase), np.sin(phase)
    num = np.sum(w * env * (Q * cos_p + U * sin_p), axis=2)
    den = np.sum(w * env ** 2, axis=2)
    a = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
    return a


def build_residual_fn(data: QuadDataset, lay: ParamLayout, nu_ref_GHz: float = 8.46,
                      RM_prior_mu: Optional[np.ndarray] = None,
                      RM_prior_sigma: Optional[np.ndarray] = None):
    """Return f(theta) -> flat residual vector, and a helper returning a_hat."""
    nu_ratio = data.nu_GHz / nu_ref_GHz
    ln_nu_ratio = np.log(nu_ratio)
    lam2 = data.lam2_m2
    # intrinsic epoch grid using the ASSUMED delays -- this is where N3 enters
    tau = data.epochs_days[None, :] - data.delay_assumed_days[:, None]   # (n_img, n_epoch)

    Q, U, sig = data.Q, data.U, data.sigma

    use_prior = (RM_prior_mu is not None and RM_prior_sigma is not None
                 and np.all(np.isfinite(RM_prior_sigma)))

    def residual(theta):
        phase = _model_phase(theta, lay, data, tau, ln_nu_ratio, lam2)
        env = _model_envelope(theta, lay, data, nu_ratio, lam2)
        a = _profile_amplitudes(Q, U, sig, env, phase)
        amp = a[:, :, None] * env
        rQ = (amp * np.cos(phase) - Q) / sig
        rU = (amp * np.sin(phase) - U) / sig
        parts = [rQ.ravel(), rU.ravel()]
        if "dRM" in lay.slices:
            # per-image prior widths (scalar or array of length n_img)
            sig_t = np.repeat(np.broadcast_to(np.asarray(lay.rm_jitter_sigma, float),
                                              (lay.n_img,)), lay.n_epoch)
            parts.append(theta[lay.slices["dRM"]] / sig_t)
        if "dTh" in lay.slices:
            tau_th = np.repeat(np.broadcast_to(np.asarray(lay.theta_jitter_sigma, float),
                                               (lay.n_img,)), lay.n_epoch)
            parts.append(theta[lay.slices["dTh"]] / tau_th)
        if "dRMs" in lay.slices:
            parts.append(theta[lay.slices["dRMs"]] / lay.session_prior)
        if "dk1" in lay.slices:
            parts.append(theta[lay.slices["dk1"]] / lay.dk_sigma[0])
            parts.append(theta[lay.slices["dk2"]] / lay.dk_sigma[1])
        if use_prior:
            # A published non-detection enters as a prior, not as data. Both M0 and
            # M1 carry the same prior, so Delta chi^2 is unaffected by it.
            parts.append((theta[lay.slices["RM"]] - RM_prior_mu) / RM_prior_sigma)
        return np.concatenate(parts)

    def amplitudes(theta):
        phase = _model_phase(theta, lay, data, tau, ln_nu_ratio, lam2)
        env = _model_envelope(theta, lay, data, nu_ratio, lam2)
        return _profile_amplitudes(Q, U, sig, env, phase)

    return residual, amplitudes


# ----------------------------------------------------------------------------
# RM synthesis, used to initialise RM_i and to break lambda^2 aliasing
# ----------------------------------------------------------------------------


def rm_synthesis(data: QuadDataset, phi_max: float = 3000.0, d_phi: float = 0.5,
                 coarse_step: float = 4.0, fine_halfwidth: float = 30.0):
    """Incoherently epoch-averaged Faraday dispersion function per image.

        F_i(phi) = sum_c w_c p_c exp[-2i phi (lam_c^2 - lam_0^2)] / sum_c w_c

    The search covers +/-phi_max, which must include every physically allowed
    rotation measure: +/-3000 rad/m^2 covers the B1608+656 values of Mitra (2012),
    up to about 1000 rad/m^2 in magnitude, with margin. An earlier default of
    +/-400 silently truncated larger rotation measures. To keep the cost low the
    search is done on a coarse grid (coarse_step) and refined on a fine grid
    (d_phi) within +/-fine_halfwidth of each image's coarse peak; the returned
    spectrum is the fine-grid one around the peaks plus the coarse one elsewhere,
    on the coarse abscissa. Averaging |F| over epochs, rather than F, avoids being
    wrecked by intrinsic source position-angle drift between epochs.
    """
    lam2 = data.lam2_m2
    lam2_0 = lam2.mean()
    w = 1.0 / data.sigma ** 2
    p = (data.Q + 1j * data.U) / np.maximum(data.I_model, 1e-12)
    wsum = np.sum(w, axis=2)[:, :, None]

    def spectrum(phi):
        kern = np.exp(-2j * np.outer(phi, lam2 - lam2_0))
        return np.abs(np.einsum("iec,pc->iep", w * p, kern) / wsum).mean(axis=1)

    phi = np.arange(-phi_max, phi_max + coarse_step, coarse_step)
    F_abs = spectrum(phi)
    RM_peak = np.empty(data.n_img)
    for i in range(data.n_img):
        c = phi[np.argmax(F_abs[i])]
        fine = np.arange(c - fine_halfwidth, c + fine_halfwidth + d_phi, d_phi)
        Ff = spectrum(fine)[i]
        RM_peak[i] = fine[np.argmax(Ff)]
    kern = np.exp(-2j * np.outer(phi, lam2 - lam2_0))
    rmsf = np.abs(np.einsum("c,pc->p", np.ones_like(lam2), kern)) / len(lam2)
    return phi, F_abs, RM_peak, rmsf


# ----------------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------------


@dataclass
class FitResult:
    model: str
    theta: np.ndarray
    theta_err: np.ndarray
    layout: ParamLayout
    chi2: float
    n_data: int
    n_param: int
    winding: Optional[np.ndarray]
    amplitudes: np.ndarray
    success: bool
    message: str = ""
    cov: Optional[np.ndarray] = None       # full Gauss-Newton covariance
    jac: Optional[np.ndarray] = None       # Jacobian of the residual vector at theta (v6.3)
    resid: Optional[np.ndarray] = None     # residual vector at theta (v6.3)

    @property
    def dof(self) -> int:
        return self.n_data - self.n_param

    @property
    def chi2_red(self) -> float:
        return self.chi2 / max(self.dof, 1)

    @property
    def aic(self) -> float:
        return self.chi2 + 2 * self.n_param

    @property
    def bic(self) -> float:
        return self.chi2 + self.n_param * np.log(self.n_data)

    def get(self, key: str) -> np.ndarray:
        return self.theta[self.layout.slices[key]]

    def get_err(self, key: str) -> np.ndarray:
        return self.theta_err[self.layout.slices[key]]

    @property
    def dchi_topo_deg(self) -> Optional[float]:
        return float(self.get("dchi_topo")[0]) if self.model == "M1" else None

    @property
    def dchi_topo_err_deg(self) -> Optional[float]:
        return float(self.get_err("dchi_topo")[0]) if self.model == "M1" else None

    @property
    def dchi_topo_err_scaled_deg(self) -> Optional[float]:
        """Formal error inflated by sqrt(chi2/dof).

        Standard practice when the model is known to be an incomplete description
        of the source: it converts an over-optimistic formal error into something
        that at least tracks the size of the unmodelled structure."""
        if self.model != "M1":
            return None
        return self.dchi_topo_err_deg * np.sqrt(max(self.chi2_red, 1.0))


def _initial_guess(data: QuadDataset, lay: ParamLayout, RM_init: np.ndarray) -> np.ndarray:
    theta = np.zeros(lay.n_param)
    # source position angle knots: a coarse estimate from the reference image
    P_ref = (data.Q[lay.i_ref] + 1j * data.U[lay.i_ref]).mean(axis=1)
    chi_ref = 0.5 * np.angle(P_ref) * DEG
    tau_ref = data.epochs_days - data.delay_assumed_days[lay.i_ref]
    theta[lay.slices["chi_knot"]] = np.interp(lay.tau_knots, tau_ref, chi_ref)
    theta[lay.slices["kappa"]] = 0.0
    theta[lay.slices["beta_p"]] = 0.0
    theta[lay.slices["RM"]] = RM_init
    theta[lay.slices["sigma_RM"]] = 1.0
    return theta


def _jac_sparsity(lay: ParamLayout, data: QuadDataset, use_RM_prior: bool):
    """Boolean Jacobian sparsity pattern (rows = residuals, cols = parameters)."""
    from scipy.sparse import lil_matrix
    n_i, n_e, n_c = data.n_img, data.n_epoch, len(data.nu_GHz)
    n_dat = n_i * n_e * n_c
    blocks = []                                     # (slice name, selection mask or None)
    for key, mask in (("dRM", None), ("dTh", None), ("dRMs", lay.session_sel),
                      ("cx_f", lay.cx_sel), ("cx_dRM", lay.cx_sel), ("dk1", None), ("dk2", None)):
        if key in lay.slices:
            blocks.append((key, mask))
    PRIOR_KEYS = ("dRM", "dTh", "dRMs", "dk1", "dk2")
    n_prior = sum(lay.slices[k].stop - lay.slices[k].start for k in PRIOR_KEYS if k in lay.slices)
    n_rows = 2 * n_dat + n_prior + (n_i if use_RM_prior else 0)
    S = lil_matrix((n_rows, lay.n_param), dtype=bool)
    local = set()
    prior_row = 2 * n_dat
    for key, mask in blocks:
        sl = lay.slices[key]
        ie = (list(zip(*np.nonzero(mask))) if mask is not None
              else [(i, e) for i in range(n_i) for e in range(n_e)])
        for col, (i, e) in zip(range(sl.start, sl.stop), ie):
            r0 = (i * n_e + e) * n_c
            S[r0:r0 + n_c, col] = True
            S[n_dat + r0:n_dat + r0 + n_c, col] = True
            local.add(col)
        if key in PRIOR_KEYS:
            for col in range(sl.start, sl.stop):
                S[prior_row, col] = True; prior_row += 1
    for col in range(lay.n_param):
        if col not in local:
            S[:2 * n_dat, col] = True
    if use_RM_prior:
        r = 2 * n_dat + n_prior
        for k, col in enumerate(range(lay.slices["RM"].start, lay.slices["RM"].stop)):
            S[r + k, col] = True
    return S.tocsr()


def fit_joint(data: QuadDataset,
              model: str = "M0",
              winding: Optional[Sequence[int]] = None,
              n_knot: Optional[int] = None,
              RM_init: Optional[np.ndarray] = None,
              i_ref: int = 0,
              nu_ref_GHz: float = 8.46,
              RM_prior_mu: Optional[np.ndarray] = None,
              RM_prior_sigma: Optional[np.ndarray] = None,
              chromatic: str = "per_image",
              rm_jitter_sigma: Optional[float] = None,
              theta_jitter_sigma: Optional[float] = None,
              session_mask: Optional[np.ndarray] = None,
              session_sel: Optional[np.ndarray] = None,
              session_init: Optional[np.ndarray] = None,
              session_prior: float = 1.0e3,
              cx_sel: Optional[np.ndarray] = None,
              cx_init: Optional[Tuple[np.ndarray, np.ndarray]] = None,
              dRM_init: Optional[np.ndarray] = None,
              dk_sigma: Optional[Tuple[float, float]] = None,
              fixed_local: Optional[Dict[str, np.ndarray]] = None,
              theta_start: Optional[np.ndarray] = None,
              covariance_only: bool = False,
              max_nfev: Optional[int] = None,
              verbose: bool = False) -> FitResult:
    """Fit one model to the joint four-image dataset."""
    n_img = data.n_img
    if n_knot is None:
        n_knot = data.n_epoch + 2
    tau_all = data.epochs_days[None, :] - data.delay_assumed_days[:, None]
    tau_knots = np.linspace(tau_all.min() - 1.0, tau_all.max() + 1.0, n_knot)

    lay = ParamLayout(n_img=n_img, n_knot=n_knot, model=model,
                      tau_knots=tau_knots,
                      winding=None if winding is None else np.asarray(winding, dtype=int),
                      i_ref=i_ref, chromatic=chromatic,
                      rm_jitter_sigma=rm_jitter_sigma, theta_jitter_sigma=theta_jitter_sigma,
                      n_epoch=data.n_epoch, session_mask=session_mask, session_sel=session_sel,
                      session_prior=session_prior, cx_sel=cx_sel, dk_sigma=dk_sigma,
                      **({} if fixed_local is None else {k: v for k, v in fixed_local.items()}))

    if RM_init is None:
        _, _, RM_init, _ = rm_synthesis(data)

    theta0 = _initial_guess(data, lay, RM_init)

    lo = np.full(lay.n_param, -np.inf)
    hi = np.full(lay.n_param, np.inf)
    lo[lay.slices["sigma_RM"]] = 0.0
    hi[lay.slices["sigma_RM"]] = 2000.0
    if "dRM" in lay.slices and dRM_init is not None:
        theta0[lay.slices["dRM"]] = np.asarray(dRM_init, float).ravel()
    if "dRMs" in lay.slices and session_init is not None:
        theta0[lay.slices["dRMs"]] = session_init
    if "cx_f" in lay.slices:
        lo[lay.slices["cx_f"]] = 0.0; hi[lay.slices["cx_f"]] = 1.0   # see rm_epochs.F_MAX
        lo[lay.slices["cx_dRM"]] = -3000.0; hi[lay.slices["cx_dRM"]] = 3000.0
        if cx_init is not None:
            theta0[lay.slices["cx_f"]] = cx_init[0]
            theta0[lay.slices["cx_dRM"]] = cx_init[1]
        else:
            theta0[lay.slices["cx_f"]] = 0.1
    if theta_start is not None:
        theta0 = np.asarray(theta_start, float).copy()
    theta0 = np.clip(theta0, lo + 1e-9, hi - 1e-9)

    residual, amplitudes = build_residual_fn(data, lay, nu_ref_GHz=nu_ref_GHz,
                                             RM_prior_mu=RM_prior_mu,
                                             RM_prior_sigma=RM_prior_sigma)

    sparsity = None
    if "dRMs" in lay.slices or "cx_f" in lay.slices or "dk1" in lay.slices:
        # Version 6.3: per image-epoch parameters touch only that image-epoch's
        # residuals (and their own prior row); finite differences then share one
        # residual evaluation among all columns with disjoint rows.
        sparsity = _jac_sparsity(lay, data, use_RM_prior=(RM_prior_mu is not None and RM_prior_sigma is not None
                                                          and np.all(np.isfinite(RM_prior_sigma))))
    if covariance_only:
        # no optimisation: Gauss-Newton covariance at theta_start (used after the
        # block-coordinate descent of rm_epochs.fit_bcd has converged)
        from types import SimpleNamespace
        from scipy.optimize._numdiff import approx_derivative, group_columns
        r0 = residual(theta0)
        if sparsity is not None:
            J = approx_derivative(residual, theta0, method="2-point",
                                  sparsity=(sparsity, group_columns(sparsity)), bounds=(lo, hi), f0=r0)
            J = J.toarray() if hasattr(J, "toarray") else J
        else:
            J = approx_derivative(residual, theta0, method="2-point", bounds=(lo, hi), f0=r0)
        sol = SimpleNamespace(x=theta0, cost=0.5 * float(np.sum(r0 ** 2)), jac=J, success=True,
                              message="covariance at the supplied parameters")
    elif sparsity is None:
        sol = least_squares(residual, theta0, bounds=(lo, hi),
                            method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12,
                            max_nfev=400 * lay.n_param,
                            verbose=2 if verbose else 0)
    else:
        sol = least_squares(residual, theta0, bounds=(lo, hi), jac_sparsity=sparsity,
                            method="trf", tr_solver="lsmr", xtol=1e-10, ftol=1e-10, gtol=1e-10,
                            max_nfev=max_nfev or 400 * lay.n_param,
                            verbose=2 if verbose else 0)
        sol.jac = sol.jac.toarray() if hasattr(sol.jac, "toarray") else sol.jac

    chi2 = float(2.0 * sol.cost)
    # Gauss-Newton covariance from the Jacobian at the solution
    J = sol.jac
    cov = None
    try:
        JTJ = J.T @ J
        cov = np.linalg.pinv(JTJ)
        err = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        err = np.full(lay.n_param, np.nan)

    n_data = data.n_data()
    n_param = lay.n_param + n_img * data.n_epoch      # profiled amplitudes count too

    return FitResult(model=model, theta=sol.x, theta_err=err, layout=lay,
                     chi2=chi2, n_data=n_data, n_param=n_param,
                     winding=lay.winding, amplitudes=amplitudes(sol.x),
                     success=bool(sol.success), message=str(sol.message), cov=cov,
                     jac=J, resid=residual(sol.x))


# ----------------------------------------------------------------------------
# Model comparison
# ----------------------------------------------------------------------------


def delta_chi2_significance(chi2_null: float, chi2_alt: float, d_dof: int = 1) -> float:
    """Wilks significance in sigma for nested models."""
    from scipy.stats import chi2 as chi2_dist
    d = max(chi2_null - chi2_alt, 0.0)
    p = chi2_dist.sf(d, d_dof)
    from scipy.stats import norm
    if p <= 0.0:
        # beyond double-precision reach; use the chi^2 tail asymptotic instead
        return float(np.sqrt(max(d - (d_dof - 1) * np.log(max(d, 1.0)), 0.0)))
    return float(norm.isf(p / 2.0)) if p < 1 else 0.0


def scan_partitions(data: QuadDataset,
                    partitions: Sequence[Sequence[int]],
                    RM_init: Optional[np.ndarray] = None,
                    i_ref: int = 0) -> List[Dict]:
    """Fit M1 once per candidate winding pattern and rank by chi^2."""
    if RM_init is None:
        _, _, RM_init, _ = rm_synthesis(data)
    fit_M0 = fit_joint(data, "M0", RM_init=RM_init, i_ref=i_ref)
    out = []
    for lab in partitions:
        fit = fit_joint(data, "M1", winding=lab, RM_init=RM_init, i_ref=i_ref)
        out.append({
            "winding": tuple(int(x) for x in lab),
            "chi2": fit.chi2,
            "delta_chi2": fit_M0.chi2 - fit.chi2,
            "dchi_topo_deg": fit.dchi_topo_deg,
            "dchi_topo_err_deg": fit.dchi_topo_err_deg,
            "A_hat": fit.dchi_topo_deg / CHI_QUANTUM_DEG if fit.dchi_topo_deg is not None else None,
            "significance": delta_chi2_significance(fit_M0.chi2, fit.chi2, 1),
            "fit": fit,
        })
    out.sort(key=lambda r: -r["delta_chi2"])
    return out, fit_M0


# ----------------------------------------------------------------------------
# Post-fit products
# ----------------------------------------------------------------------------


def model_QU(data: QuadDataset, fit: FitResult, nu_ref_GHz: float = 8.46):
    """Best-fit Stokes Q and U, same shape as the data."""
    lay = fit.layout
    nu_ratio = data.nu_GHz / nu_ref_GHz
    ln_nu_ratio = np.log(nu_ratio)
    tau = data.epochs_days[None, :] - data.delay_assumed_days[:, None]
    phase = _model_phase(fit.theta, lay, data, tau, ln_nu_ratio, data.lam2_m2)
    env = _model_envelope(fit.theta, lay, data, nu_ratio, data.lam2_m2)
    amp = fit.amplitudes[:, :, None] * env
    return amp * np.cos(phase), amp * np.sin(phase)


def residual_pa_deg(data: QuadDataset, fit: FitResult, subtract_achromatic: bool = False,
                    nu_ref_GHz: float = 8.46) -> np.ndarray:
    """chi_obs - chi_model, in degrees, wrapped to (-90, 90].

    With `subtract_achromatic=False` on an M0 fit this is the quantity in which a
    topological offset appears as a flat, image-dependent pedestal.
    """
    lay = fit.layout
    nu_ratio = data.nu_GHz / nu_ref_GHz
    ln_nu_ratio = np.log(nu_ratio)
    tau = data.epochs_days[None, :] - data.delay_assumed_days[:, None]
    phase = _model_phase(fit.theta, lay, data, tau, ln_nu_ratio, data.lam2_m2)
    chi_model = 0.5 * phase * DEG
    if subtract_achromatic:
        chi_model = chi_model - lay.achromatic_offsets(fit.theta)[:, None, None]
    chi_obs = 0.5 * np.arctan2(data.U, data.Q) * DEG
    return (chi_obs - chi_model + 90.0) % 180.0 - 90.0


def run_mcmc(data: QuadDataset, fit: FitResult, n_walkers: Optional[int] = None,
             n_steps: int = 3000, n_burn: int = 1000, seed: int = 42,
             nu_ref_GHz: float = 8.46, progress: bool = False):
    """emcee sampling of the M1 posterior, initialised at the least-squares solution.

    Flat priors, except sigma_RM_i >= 0. The likelihood is the same Gaussian
    chi^2 the least-squares fit minimises, with the linear amplitudes profiled
    out at every call.
    """
    import emcee

    lay = fit.layout
    # emcee's stretch move needs more walkers than twice the dimension
    n_walkers = max(2 * lay.n_param + 4, 64) if n_walkers is None else n_walkers
    residual, _ = build_residual_fn(data, lay, nu_ref_GHz=nu_ref_GHz)
    i_sig = lay.slices["sigma_RM"]

    def log_prob(theta):
        if np.any(theta[i_sig] < 0.0) or np.any(theta[i_sig] > 2000.0):
            return -np.inf
        r = residual(theta)
        if not np.all(np.isfinite(r)):
            return -np.inf
        return -0.5 * float(r @ r)

    rng = np.random.default_rng(seed)
    # Initialise from the full Gauss-Newton covariance. An earlier version used a
    # ball of 0.3 x the marginal errors, which in ~100 correlated dimensions never
    # relaxed to the true width within a few thousand steps and returned posteriors
    # several times too narrow.
    cov = fit.cov if fit.cov is not None else np.diag(np.where(fit.theta_err > 0, fit.theta_err, 1e-3) ** 2)
    cov = 0.5 * (cov + cov.T) + 1e-12 * np.eye(lay.n_param)
    p0 = rng.multivariate_normal(fit.theta, cov, size=n_walkers, method="eigh")
    p0[:, i_sig] = np.clip(np.abs(p0[:, i_sig]), 0.0, 1999.0)

    sampler = emcee.EnsembleSampler(n_walkers, lay.n_param, log_prob)
    # emcee keeps its own RandomState, seeded from OS entropy unless set here; the
    # earlier version seeded only the walker start, so the chain was not reproducible
    sampler._random = np.random.mtrand.RandomState(seed)
    sampler.run_mcmc(p0, n_steps, progress=progress)
    chain = sampler.get_chain(discard=n_burn, thin=8, flat=True)
    try:
        sampler.tau = sampler.get_autocorr_time(discard=n_burn, quiet=True)
    except Exception:
        sampler.tau = np.full(lay.n_param, np.nan)
    return chain, sampler
