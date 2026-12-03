"""
rm_epochs.py
============

Epoch-by-epoch Faraday analysis and its propagation into the joint fit.

The question this module answers
--------------------------------
If every epoch's broadband data determine that epoch's rotation measure, then a
Faraday screen that changes between epochs introduces no additional unmodelled
bias in the intrinsic (lambda -> 0) angle when it is fitted correctly: the joint
fit carries one RM offset per image and epoch, fitted jointly with the angle, so
the RM-angle covariance and the statistical cost of the extra parameters remain
in the reported error. What must be identified and propagated is the part of the RM
behaviour that one RM per epoch cannot describe:

  (a) between-epoch variability, sigma_t: the spread of the per-epoch RMs beyond
      their statistical errors. It is absorbed by per-epoch RM terms; its value
      sets the width of the hierarchical prior that links epochs.
  (b) within-epoch structure: departures from a single lambda^2 law inside one
      epoch, from Faraday complexity (several Faraday depths) or from a screen
      that changes between the sessions in which the bands of one epoch are
      observed. One RM per epoch cannot absorb it; it shows as excess chi^2 in
      the per-epoch fit and must be modelled (step 5), or it biases the intrinsic
      angle with understated errors.

Procedure
---------
1. ``fit_epoch``: for each image i and epoch e, fit
       P = a I (nu/nu0)^beta exp(-2 s^2 lambda^4) D(RM)
           x exp{2i[Theta0 + RM lambda^2 + k1 ln(nu/nu0) + k2 ln^2(nu/nu0)]}
   to that epoch's channels alone, with a profiled analytically and D the
   intra-channel depolarization. The smooth chromatic run k1, k2 of the source
   angle is the same term the joint model carries; without it, intrinsic source
   chromaticity would be misread as Faraday structure. Returns RM_ie, Theta0_ie,
   errors and chi^2.
2. ``decompose``: per image, (a) the random-effects maximum-likelihood estimate of
   sigma_t from {RM_ie, s_ie}, with a likelihood-ratio interval and Cochran's Q
   test; (b) the Birge ratio R_ie = sqrt(chi^2_ie / dof_ie) of each epoch fit,
   flagged when the chi^2 probability is below p_flag (default 0.01). The per-epoch
   RM errors entering (a) are inflated by max(1, R_ie) first.
3. ``propagate``: prepares the joint fit for one of four treatments:
       static        one RM per image (no variability allowed)
       free          independent RM per image and epoch (prior 1e4 rad/m^2)
       hier          per-epoch RMs with Gaussian prior of width sigma_t,i (step 2a)
       hier+inflate  as hier, with the channel errors of flagged image-epochs
                     multiplied by R_ie (step 2b)
4. ``fit_with_epoch_offsets`` (treatment "hier+epoch"): the consistent
   propagation of within-epoch structure. Structure that one RM per epoch cannot
   describe corrupts that epoch's extrapolation to lambda = 0, i.e. it acts as an
   achromatic error on each image-epoch's intrinsic angle. The joint fit is given
   one achromatic offset per image and epoch with a Gaussian prior of width tau_i.
   Pass 1 is the "hier" fit; the residual achromatic rotation of every
   image-epoch about it (epoch_offset_estimates) and the random-effects estimator
   give tau_i; pass 2 refits with tau_i (floor 1e-3 deg). With no within-epoch
   structure tau_i -> 0 and the treatment reduces to "hier".
   Monte Carlo calibration (run_rmvar.py, version 6.2): calibrated for
   between-epoch variability (rms pull 1.00); for a session-to-session RM change
   it reduces the rms pull from 3.4 (hier) to 1.7; for Faraday complexity (a
   chromatic effect) from 19 to 3.4, because an achromatic offset cannot absorb a
   second Faraday component.
5. ``fit_bcd`` (version 6.3, treatments "hier+model" and "hier+session"): explicit
   within-epoch terms in the joint model, per image-epoch,
       session screen     P -> P exp(2i dRMs lam^2) on the second-session channels,
       second component   P -> P [1 + f exp(2i dRMcx lam^2)],  0 <= f <= F_MAX = 1,
   selected conditionally on the joint model (shared parameters at their joint
   values, local refits of each image-epoch) against thresholds calibrated on
   null mocks (conditional_null_statistics, run_rmvar.py --calibrate). The fit
   alternates shared and local steps (block-coordinate descent), reselects after
   every convergence until the selection is stable, and returns the Gauss-Newton
   covariance over the full parameter vector, so the covariance of every local term
   with the angle and the amplitude, and the cost of the extra parameters, enter
   the error. With session_all=True the session screen is fitted in every
   image-epoch without a selected second component, under a hierarchical prior of
   fitted width sigma_s. cluster_robust_error gives the sandwich error with
   image-epoch clusters, as a diagnostic.

Usage
-----
    from rm_epochs import epoch_fits, decompose, propagate
    ep = epoch_fits(data)                  # list over images of per-epoch results
    dec = decompose(ep)
    data2, prior = propagate(data, dec, "hier+inflate")
    fit = fit_joint(data2, "M1", winding=..., RM_init=..., i_ref=1, rm_jitter_sigma=prior)

    f, sel, info = fit_bcd(data, dec, data.nu_GHz < 7.0, thr_session, thr_cx, "M1",
                           winding=..., RM_init=..., i_ref=1)          # version 6.3

Requirements: numpy, scipy. Runtime: about 5 ms per image-epoch fit; fit_bcd 15 s
(no within-epoch structure) to 60 s (about 45 selected second components) on one
core for 4 images x 12 epochs x 22 channels, under 1 GB of memory.
"""

from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

DEG = 180.0 / np.pi


def _peak_rm(lam2, p, w, phi_max=3000.0):
    l0 = lam2.mean()
    phi = np.arange(-phi_max, phi_max + 4.0, 4.0)
    F = np.abs((np.exp(-2j * np.outer(phi, lam2 - l0)) * (w * p)[None, :]).sum(axis=1))
    c = phi[np.argmax(F)]
    fine = np.arange(c - 8.0, c + 8.25, 0.25)
    Ff = np.abs((np.exp(-2j * np.outer(fine, lam2 - l0)) * (w * p)[None, :]).sum(axis=1))
    return fine[np.argmax(Ff)]


def fit_epoch(Q, U, sig, I, nu, lam2, dlam2=None, nu0=8.46) -> Dict:
    """Single image, single epoch fit over channels; returns RM, Theta0 (deg),
    their errors, chi^2 and dof."""
    p = (Q + 1j * U) / np.maximum(I, 1e-12)
    w = (I / sig) ** 2
    rm0 = _peak_rm(lam2, p, w)
    th0 = 0.5 * np.angle(np.sum(w * p * np.exp(-2j * rm0 * lam2)))
    lnu = np.log(nu / nu0)

    def model_phase(t):
        return 2.0 * (t[0] + t[1] * lam2 + t[4] * lnu + t[5] * lnu ** 2)

    def env(t):
        e = I * np.exp(t[2] * lnu) * np.exp(-2.0 * t[3] ** 2 * lam2 ** 2)
        if dlam2 is not None:
            e = e * np.abs(np.sinc(t[1] * dlam2 / np.pi))
        return e

    def resid(t):
        ph = model_phase(t); e = env(t)
        c, s = np.cos(ph), np.sin(ph)
        ww = 1.0 / sig ** 2
        a = np.sum(ww * (Q * c + U * s) * e) / max(np.sum(ww * e * e), 1e-300)
        return np.concatenate([(Q - a * e * c) / sig, (U - a * e * s) / sig])

    r = least_squares(resid, [th0, rm0, 0.0, 1.0, 0.0, 0.0],
                      bounds=([-np.inf, -np.inf, -5, 0, -np.inf, -np.inf], [np.inf, np.inf, 5, 3000, np.inf, np.inf]),
                      x_scale=[0.1, 10.0, 0.1, 10.0, 0.05, 0.05])
    J = r.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    chi2 = float(np.sum(r.fun ** 2)); dof = 2 * len(nu) - 7
    th = (r.x[0] * DEG + 90.0) % 180.0 - 90.0
    return {"RM": float(r.x[1]), "RM_err": float(np.sqrt(max(cov[1, 1], 0))),
            "Theta0_deg": float(th), "Theta0_err_deg": float(np.sqrt(max(cov[0, 0], 0)) * DEG),
            "chi2": chi2, "dof": dof}


def epoch_fits(data) -> List[List[Dict]]:
    """Per-epoch fits for every image; result[i][e]."""
    out = []
    dl = getattr(data, "dlam2_m2", None)
    for i in range(data.n_img):
        out.append([fit_epoch(data.Q[i, e], data.U[i, e], data.sigma[i, e], data.I_model[i, e],
                              data.nu_GHz, data.lam2_m2, dl) for e in range(data.n_epoch)])
    return out


def random_effects_sigma(x, s, grid=None):
    """ML estimate of the extra scatter sigma_t of values x with errors s, the
    weighted mean profiled; returns (sigma_t_hat, lower95, upper95, Cochran p)."""
    x = np.asarray(x, float); s = np.asarray(s, float)
    if grid is None:
        grid = np.concatenate([[0.0], np.logspace(-1, 3.5, 400)])

    def m2l(st):
        v = s ** 2 + st ** 2; w = 1.0 / v
        mu = np.sum(w * x) / np.sum(w)
        return np.sum(np.log(v) + (x - mu) ** 2 / v)
    L = np.array([m2l(g) for g in grid])
    k = int(np.argmin(L)); ok = grid[L <= L[k] + 3.84]
    w = 1.0 / s ** 2; mu = np.sum(w * x) / np.sum(w)
    Qc = float(np.sum(w * (x - mu) ** 2))
    return float(grid[k]), float(ok.min()), float(ok.max()), float(chi2_dist.sf(Qc, len(x) - 1))


def decompose(ep: List[List[Dict]], p_flag: float = 0.01) -> Dict:
    """Split the RM behaviour of each image into between-epoch variability and
    within-epoch structure."""
    res = {"images": []}
    for i, rows in enumerate(ep):
        chi = np.array([r["chi2"] for r in rows]); dof = np.array([r["dof"] for r in rows])
        R = np.sqrt(chi / dof)
        flag = chi2_dist.sf(chi, dof) < p_flag
        infl = np.where(flag, np.maximum(R, 1.0), 1.0)
        rm = np.array([r["RM"] for r in rows]); se = np.array([r["RM_err"] for r in rows]) * infl
        st, lo, hi, pq = random_effects_sigma(rm, se)
        res["images"].append({"sigma_t": st, "sigma_t_lo95": lo, "sigma_t_hi95": hi,
                              "cochran_p": pq, "birge": R.tolist(), "flagged": flag.tolist(),
                              "inflation": infl.tolist(), "RM": rm.tolist(), "RM_err": se.tolist(),
                              "frac_flagged": float(flag.mean())})
    return res


def propagate(data, dec: Dict, mode: str, sigma_floor: float = 1.0):
    """Return (data for the joint fit, rm_jitter_sigma argument)."""
    if mode == "static":
        return data, None
    if mode == "free":
        return data, 1.0e4
    prior = np.array([max(d["sigma_t"], sigma_floor) for d in dec["images"]])
    if mode == "hier":
        return data, prior
    if mode == "hier+inflate":
        d2 = copy.copy(data)
        infl = np.array([d["inflation"] for d in dec["images"]])        # (n_img, n_epoch)
        d2.sigma = data.sigma * infl[:, :, None]
        return d2, prior
    raise ValueError(mode)


def epoch_offset_estimates(data, fit):
    """Residual achromatic rotation of every image-epoch about a joint fit, with
    every other parameter held at its best-fit value: for image i, epoch e,

        delta_ie = (1/2) arg sum_c w_c P_obs,c conj(P_model,c),
        err_ie   = 1 / (2 sqrt(sum_c w_c |P_model,c|^2))          (radians),

    returned in degrees, arrays of shape (n_img, n_epoch)."""
    from quad_fit import model_QU
    Qm, Um = model_QU(data, fit)
    Pm = Qm + 1j * Um; Pd = data.Q + 1j * data.U; w = 1.0 / data.sigma ** 2
    z = np.sum(w * Pd * np.conj(Pm), axis=2)
    dlt = 0.5 * np.angle(z) * DEG
    err = DEG / (2.0 * np.sqrt(np.sum(w * np.abs(Pm) ** 2, axis=2)))
    return dlt, err


def fit_with_epoch_offsets(data, dec: Dict, model: str = "M1", winding=None, RM_init=None,
                           i_ref: int = 1, tau_floor_deg: float = 1e-3, return_tau: bool = False):
    """Two-pass joint fit with per image-epoch achromatic offsets (treatment
    "hier+epoch"). Pass 1: the "hier" fit. The residual achromatic rotation of
    every image-epoch about it (epoch_offset_estimates) gives, by the
    random-effects estimator, the per-image width tau_i of the within-epoch
    error. Pass 2 refits with one achromatic offset per image and epoch under a
    Gaussian prior of width tau_i. With no within-epoch structure tau_i -> 0 and
    the result equals "hier". Returns the pass-2 FitResult (and tau_i, degrees)."""
    from quad_fit import fit_joint
    prior = np.array([max(d["sigma_t"], 1.0) for d in dec["images"]])
    kw = dict(winding=winding, RM_init=RM_init, i_ref=i_ref, rm_jitter_sigma=prior)
    f1 = fit_joint(data, model, **kw)
    dlt, err = epoch_offset_estimates(data, f1)
    grid = np.concatenate([[0.0], np.logspace(-4, 1.5, 300)])
    tau = np.array([max(random_effects_sigma(dlt[i], err[i], grid=grid)[0], tau_floor_deg)
                    for i in range(data.n_img)])
    f2 = fit_joint(data, model, theta_jitter_sigma=tau, **kw)
    return (f2, tau) if return_tau else f2


# ----------------------------------------------------------------------------
# Version 6.3: explicit within-epoch Faraday terms and their selection
# ----------------------------------------------------------------------------
#
# Each image-epoch is fitted alone with three nested models,
#     base     the fit_epoch model (Theta0, RM, beta, s, k1, k2),
#     session  base + an RM offset dRMs on the channels of the second session,
#     cx       base + a second Faraday component, P -> P [1 + f exp(2i dRMcx lam^2)],
# and the extra term is selected when its chi^2 improvement exceeds a threshold
# calibrated on mocks without within-epoch structure (run_rmvar.py --calibrate),
# so that the false-selection rate per image-epoch is fixed (default 1 per cent).
# For the second component the null hypothesis lies on the boundary f = 0 with
# dRMcx undefined, so Wilks' theorem does not apply and the threshold must be
# calibrated rather than taken from a chi^2 table. The selected terms are then
# fitted jointly (fit_with_selected_models), where their covariance with the
# rotation measures, the source angle and the topological amplitude enters the
# Gauss-Newton error of the amplitude.

# Upper bound on the relative weight f of the second Faraday component. The model
# P [1 + f exp(2i dRMcx lam^2)] is invariant under f -> 1/f, dRMcx -> -dRMcx with the
# common factor f exp(2i dRMcx lam^2) absorbed by the profiled amplitude and the
# per-epoch RM, so f > 1 only duplicates f < 1 (roles of the two components
# swapped). Version 6.3 first used f <= 3; fits then settled on the bound with the
# wrong sign of dRMcx, a compromise between the mirror solution and the RM prior,
# and biased the amplitude (error found in v6.3).
F_MAX = 1.0

CX_STARTS = (-450.0, -300.0, -150.0, -75.0, 75.0, 150.0, 300.0, 450.0)


def fit_epoch_general(Q, U, sig, I, nu, lam2, dlam2=None, nu0=8.46, session_mask=None,
                      with_session=False, with_cx=False, start=None):
    """Single image-epoch fit with optional session RM offset and second Faraday
    component. Returns dict with chi2, dof, parameters (x) and names."""
    lnu = np.log(nu / nu0)
    names = ["Theta0", "RM", "beta", "s", "k1", "k2"]
    if with_session:
        names.append("dRMs")
    if with_cx:
        names += ["f", "dRMcx"]
    js = names.index("dRMs") if with_session else None
    jf = names.index("f") if with_cx else None
    sm = np.zeros_like(lam2) if session_mask is None else session_mask.astype(float)
    w = 1.0 / sig ** 2

    def model(t):
        ph = 2.0 * (t[0] + t[1] * lam2 + t[4] * lnu + t[5] * lnu ** 2)
        if js is not None:
            ph = ph + 2.0 * t[js] * lam2 * sm
        e = I * np.exp(t[2] * lnu) * np.exp(-2.0 * t[3] ** 2 * lam2 ** 2)
        if dlam2 is not None:
            e = e * np.abs(np.sinc(t[1] * dlam2 / np.pi))
        z = e * np.exp(1j * ph)
        if jf is not None:
            z = z * (1.0 + t[jf] * np.exp(2j * t[jf + 1] * lam2))
        return z

    def resid(t):
        z = model(t)
        a = np.sum(w * (Q * z.real + U * z.imag)) / max(np.sum(w * np.abs(z) ** 2), 1e-300)
        return np.concatenate([(Q - a * z.real) / sig, (U - a * z.imag) / sig])

    base = fit_epoch(Q, U, sig, I, nu, lam2, dlam2, nu0) if start is None else start
    x0 = [base["Theta0_deg"] / DEG, base["RM"], 0.0, 1.0, 0.0, 0.0] if start is None else list(start["x"][:6])
    lo = [-np.inf, -np.inf, -5, 0, -np.inf, -np.inf]; hi = [np.inf, np.inf, 5, 3000, np.inf, np.inf]
    xs = [0.1, 10.0, 0.1, 10.0, 0.05, 0.05]
    if with_session:
        x0.append(0.0); lo.append(-3000.0); hi.append(3000.0); xs.append(10.0)
    starts = [None]
    if with_cx:
        lo += [0.0, -3000.0]; hi += [F_MAX, 3000.0]; xs += [0.05, 30.0]
        starts = CX_STARTS
    best = None
    for c in starts:
        xx = list(x0) + ([0.15, c] if with_cx else [])
        xx = np.clip(xx, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        r = least_squares(resid, xx, bounds=(lo, hi), x_scale=xs)
        if best is None or r.cost < best.cost:
            best = r
    chi2 = float(2.0 * best.cost)
    dof = 2 * len(nu) - (len(names) + 1)
    return {"chi2": chi2, "dof": dof, "x": best.x.tolist(), "names": names}


def select_models(data, session_mask, thr_session, thr_cx):
    """Per image-epoch model selection. Returns a dict with boolean arrays
    session_sel, cx_sel (n_img, n_epoch), the chi^2 improvements and the initial
    values of the selected terms."""
    n_i, n_e = data.n_img, data.n_epoch
    dl = getattr(data, "dlam2_m2", None)
    d_s = np.zeros((n_i, n_e)); d_c = np.zeros((n_i, n_e))
    init_s = np.zeros((n_i, n_e)); init_f = np.zeros((n_i, n_e)); init_d = np.zeros((n_i, n_e))
    k_base = np.zeros((2, n_i, n_e))
    for i in range(n_i):
        for e in range(n_e):
            args = (data.Q[i, e], data.U[i, e], data.sigma[i, e], data.I_model[i, e],
                    data.nu_GHz, data.lam2_m2, dl)
            b = fit_epoch_general(*args, session_mask=session_mask)
            s = fit_epoch_general(*args, session_mask=session_mask, with_session=True, start=b)
            c = fit_epoch_general(*args, session_mask=session_mask, with_cx=True, start=b)
            d_s[i, e] = b["chi2"] - s["chi2"]; d_c[i, e] = b["chi2"] - c["chi2"]
            k_base[:, i, e] = np.array(b["x"][4:6]) * DEG
            init_s[i, e] = s["x"][6]; init_f[i, e] = c["x"][6]; init_d[i, e] = c["x"][7]
    ex_s = d_s - thr_session; ex_c = d_c - thr_cx
    session_sel = (ex_s > 0) & (ex_s >= ex_c)
    cx_sel = (ex_c > 0) & (ex_c > ex_s)
    # widths of the per image-epoch chromatic terms: scatter of the per-epoch
    # chromatic coefficients about each image's mean (degrees per unit ln nu),
    # pooled over images; it includes the statistical scatter, so it is conservative
    dk = k_base - k_base.mean(axis=2, keepdims=True)
    dk_sigma = (float(max(np.sqrt(np.mean(dk[0] ** 2)), 1e-3)), float(max(np.sqrt(np.mean(dk[1] ** 2)), 1e-3)))
    return {"session_sel": session_sel, "cx_sel": cx_sel, "dchi2_session": d_s, "dchi2_cx": d_c,
            "init_session": init_s, "init_f": init_f, "init_dRMcx": init_d,
            "k_base_deg": k_base, "dk_sigma": dk_sigma}


def fit_with_selected_models(data, dec: Dict, sel: Dict, session_mask, model: str = "M1",
                             winding=None, RM_init=None, i_ref: int = 1, epoch_offsets: bool = False,
                             tau_floor_deg: float = 1e-3, return_tau: bool = False):
    """Joint fit with per-epoch RMs (hierarchical prior of width sigma_t,i) plus
    the selected session screens and second Faraday components. With
    epoch_offsets=True a second pass adds the per image-epoch achromatic offsets
    of fit_with_epoch_offsets, with tau_i estimated about the first pass."""
    from quad_fit import fit_joint
    prior = np.array([max(d["sigma_t"], 1.0) for d in dec["images"]])
    ss, cs = sel["session_sel"], sel["cx_sel"]
    kw = dict(winding=winding, RM_init=RM_init, i_ref=i_ref, rm_jitter_sigma=prior,
              session_mask=session_mask if ss.any() else None, session_sel=ss if ss.any() else None,
              session_init=sel["init_session"][ss] if ss.any() else None,
              cx_sel=cs if cs.any() else None,
              cx_init=(sel["init_f"][cs], sel["init_dRMcx"][cs]) if cs.any() else None)
    f1 = fit_joint(data, model, **kw)
    if not epoch_offsets:
        return (f1, np.zeros(data.n_img)) if return_tau else f1
    dlt, err = epoch_offset_estimates(data, f1)
    grid = np.concatenate([[0.0], np.logspace(-4, 1.5, 300)])
    tau = np.array([max(random_effects_sigma(dlt[i], err[i], grid=grid)[0], tau_floor_deg)
                    for i in range(data.n_img)])
    f2 = fit_joint(data, model, theta_jitter_sigma=tau, **kw)
    return (f2, tau) if return_tau else f2


# ----------------------------------------------------------------------------
# Version 6.3, selection in the context of the joint model
# ----------------------------------------------------------------------------
#
# The per-epoch fits above free the polarized spectral index, the Burn
# depolarization and the chromatic source terms in every epoch. A weak second
# Faraday component (|dRMcx| <~ 100 rad/m^2) is then absorbed: its amplitude
# modulation |1 + f exp(2i dRMcx lam^2)| is even in lam^2 and looks like
# depolarization, and its phase is odd (an RM shift plus a lam^6 term). The joint
# model shares those terms across epochs, so the same component leaves a large,
# coherent residual there and biases the amplitude. Selection is therefore made
# conditionally on a joint fit: the epoch-shared parameters are held at their
# joint values, and each image-epoch is refitted with its local terms only,
#     local     dRM (with the hierarchical prior) and the profiled amplitude,
#     +session  + dRMs on the second-session channels,
#     +cx       + (f, dRMcx), multi-start,
# compared by the chi^2 improvement against thresholds calibrated on mocks without
# within-epoch structure (run_rmvar.py --calibrate).

CX_STARTS_COND = (-400.0, -250.0, -150.0, -90.0, -50.0, -25.0, 25.0, 50.0, 90.0, 150.0, 250.0, 400.0)


def _base_phase_env(data, fit):
    """Model phase and envelope of a joint fit with every local Faraday term of
    every image-epoch removed (dRM, dRMs, cx, dTh set to zero)."""
    from quad_fit import _model_phase, _model_envelope
    lay = fit.layout
    th = fit.theta.copy()
    for k in ("dRM", "dRMs", "dTh"):
        if k in lay.slices:
            th[lay.slices[k]] = 0.0
    if "cx_f" in lay.slices:
        th[lay.slices["cx_f"]] = 0.0
    nu_ratio = data.nu_GHz / 8.46
    tau = data.epochs_days[None, :] - data.delay_assumed_days[:, None]
    ph = _model_phase(th, lay, data, tau, np.log(nu_ratio), data.lam2_m2)
    env = _model_envelope(th, lay, data, nu_ratio, data.lam2_m2)
    return ph, env


def _local_fit(Q, U, sig, ph0, env0, lam2, sm, sig_rm, dRM0, with_session=False, with_cx=False,
               starts=None, f0=0.15, s0=0.0, sig_s=None, return_err=False):
    """Local refit of one image-epoch about the shared-parameter model (ph0, env0):
    dRM with prior width sig_rm, optionally the session offset dRMs (with prior width
    sig_s if given) and a second Faraday component (f, dRMcx), multi-start in dRMcx.
    Returns (chi^2 including priors, x) or, with return_err, (chi^2, x, errors)."""
    w = 1.0 / sig ** 2

    def model(t):
        ph = ph0 + 2.0 * t[0] * lam2
        k = 1
        if with_session:
            ph = ph + 2.0 * t[k] * lam2 * sm; k += 1
        z = env0 * np.exp(1j * ph)
        if with_cx:
            z = z * (1.0 + t[k] * np.exp(2j * t[k + 1] * lam2))
        return z

    def resid(t):
        z = model(t)
        a = np.sum(w * (Q * z.real + U * z.imag)) / max(np.sum(w * np.abs(z) ** 2), 1e-300)
        pri = [t[0] / sig_rm] + ([t[1] / sig_s] if (with_session and sig_s is not None) else [])
        return np.concatenate([(Q - a * z.real) / sig, (U - a * z.imag) / sig, pri])

    x0 = [dRM0]; lo = [-3000.0]; hi = [3000.0]
    if with_session:
        x0.append(s0); lo.append(-3000.0); hi.append(3000.0)
    best = None
    for c in (starts if with_cx else [None]):
        xx = list(x0) + ([max(f0, 1e-3), c] if with_cx else [])
        l2 = lo + ([0.0, -3000.0] if with_cx else []); h2 = hi + ([F_MAX, 3000.0] if with_cx else [])
        r = least_squares(resid, np.clip(xx, np.array(l2) + 1e-9, np.array(h2) - 1e-9), bounds=(l2, h2))
        if best is None or r.cost < best.cost:
            best = r
    if return_err:
        try:
            err = np.sqrt(np.diag(np.linalg.inv(best.jac.T @ best.jac)))
        except np.linalg.LinAlgError:
            err = np.full(len(best.x), np.inf)
        return float(2.0 * best.cost), best.x, err
    return float(2.0 * best.cost), best.x


def select_conditional(data, fit, dec: Dict, session_mask, thr_session, thr_cx, starts=CX_STARTS_COND):
    """Per image-epoch selection conditional on the joint fit ``fit``."""
    ph0, env0 = _base_phase_env(data, fit)
    lay = fit.layout
    dRM_fit = (fit.theta[lay.slices["dRM"]].reshape(data.n_img, data.n_epoch)
               if "dRM" in lay.slices else np.zeros((data.n_img, data.n_epoch)))
    sig_rm = np.array([max(d["sigma_t"], 1.0) for d in dec["images"]])
    sm = session_mask.astype(float)
    n_i, n_e = data.n_img, data.n_epoch
    d_s = np.zeros((n_i, n_e)); d_c = np.zeros((n_i, n_e))
    init_s = np.zeros((n_i, n_e)); init_f = np.zeros((n_i, n_e)); init_d = np.zeros((n_i, n_e))
    init_rm = np.zeros((n_i, n_e))
    for i in range(n_i):
        for e in range(n_e):
            a = (data.Q[i, e], data.U[i, e], data.sigma[i, e], ph0[i, e], env0[i, e], data.lam2_m2, sm,
                 sig_rm[i], dRM_fit[i, e])
            cb, xb = _local_fit(*a)
            cs_, xs_ = _local_fit(*a, with_session=True)
            cc, xc = _local_fit(*a, with_cx=True, starts=starts)
            d_s[i, e] = cb - cs_; d_c[i, e] = cb - cc
            init_s[i, e] = xs_[1]; init_f[i, e] = xc[1]; init_d[i, e] = xc[2]
            init_rm[i, e] = xc[0] if (cb - cc - thr_cx) > (cb - cs_ - thr_session) else xb[0]
    ex_s = d_s - thr_session; ex_c = d_c - thr_cx
    session_sel = (ex_s > 0) & (ex_s >= ex_c)
    cx_sel = (ex_c > 0) & (ex_c > ex_s)
    return {"session_sel": session_sel, "cx_sel": cx_sel, "dchi2_session": d_s, "dchi2_cx": d_c,
            "init_session": init_s, "init_f": init_f, "init_dRMcx": init_d, "init_dRM": init_rm}


def fit_selected_iterative(data, dec: Dict, session_mask, thr_session, thr_cx, model: str = "M1",
                           winding=None, RM_init=None, i_ref: int = 1, n_iter: int = 2,
                           epoch_offsets: bool = False, tau_floor_deg: float = 1e-3):
    """Joint fit with within-epoch Faraday terms selected conditionally on the
    joint model, iterated n_iter times (joint fit -> conditional selection ->
    joint fit with the selected terms). Returns (fit, selection, tau)."""
    from quad_fit import fit_joint
    prior = np.array([max(d["sigma_t"], 1.0) for d in dec["images"]])
    dRM0 = np.array([d["RM"] for d in dec["images"]]) - np.asarray(RM_init)[:, None]
    base = dict(winding=winding, RM_init=RM_init, i_ref=i_ref, rm_jitter_sigma=prior)
    f = fit_joint(data, model, dRM_init=dRM0, **base)
    sel = None
    for _ in range(n_iter):
        sel = select_conditional(data, f, dec, session_mask, thr_session, thr_cx)
        ss, cs = sel["session_sel"], sel["cx_sel"]
        kw = dict(base, dRM_init=sel["init_dRM"],
                  session_mask=session_mask if ss.any() else None, session_sel=ss if ss.any() else None,
                  session_init=sel["init_session"][ss] if ss.any() else None,
                  cx_sel=cs if cs.any() else None,
                  cx_init=(sel["init_f"][cs], sel["init_dRMcx"][cs]) if cs.any() else None)
        f = fit_joint(data, model, **kw)
    tau = np.zeros(data.n_img)
    if epoch_offsets:
        dlt, err = epoch_offset_estimates(data, f)
        grid = np.concatenate([[0.0], np.logspace(-4, 1.5, 300)])
        tau = np.array([max(random_effects_sigma(dlt[i], err[i], grid=grid)[0], tau_floor_deg)
                        for i in range(data.n_img)])
        f = fit_joint(data, model, theta_jitter_sigma=tau, **kw)
    return f, sel, tau


# ----------------------------------------------------------------------------
# Version 6.3, block-coordinate descent for the selected within-epoch terms
# ----------------------------------------------------------------------------
#
# Optimising every nonlinear local term jointly with the shared parameters is
# slow and fragile (tens of minutes for ~40 selected terms). The joint optimum is
# reached instead by alternating
#   (a) the shared parameters (source angle, chromatic terms, spectral indices,
#       RM_i, Burn widths, topological amplitude), local terms held fixed, and
#   (b) the local terms of every image-epoch given the shared parameters
#       (independent small fits),
# with the selection (select_conditional) redone in the first n_select cycles.
# At convergence the Gauss-Newton covariance is evaluated once for the full
# parameter vector (shared and local together, with the hierarchical prior on the
# per-epoch RMs), so the reported amplitude error carries the RM-angle covariance
# and the statistical cost of every fitted local term.


def _base_from(data, fit_g, dRM=None):
    """Phase and envelope of a shared-parameter fit with all local terms zero.

    The phase excludes every local term. The envelope excludes the second Faraday
    component but evaluates the intra-channel depolarization |sinc((RM_i + dRM_ie)
    dlam2)| at the current per-epoch rotation measure dRM (n_img, n_epoch), as the
    joint model does; with dRM=None it would use RM_i alone, which at the lowest
    channel (2.2 GHz) and |dRM| ~ 70 rad/m^2 misstates the amplitude by ~15 per cent
    and produces spurious second-component selections (error found in v6.3)."""
    from quad_fit import _model_phase, _model_envelope
    import copy as _copy
    lay = _copy.copy(fit_g.layout)
    lay.fixed_dRM = None; lay.fixed_dRMs = None; lay.fixed_cx_f = None; lay.fixed_cx_dRM = None
    th = fit_g.theta.copy()
    for k in ("dRM", "dRMs", "dTh"):
        if k in lay.slices:
            th[lay.slices[k]] = 0.0
    if "cx_f" in lay.slices:
        th[lay.slices["cx_f"]] = 0.0
    nu_ratio = data.nu_GHz / 8.46
    tau = data.epochs_days[None, :] - data.delay_assumed_days[:, None]
    ph = _model_phase(th, lay, data, tau, np.log(nu_ratio), data.lam2_m2)
    lay_e = _copy.copy(lay)
    if dRM is not None:
        lay_e.fixed_dRM = np.asarray(dRM, float)
    return ph, _model_envelope(th, lay_e, data, nu_ratio, data.lam2_m2)


class _FitView:
    """Minimal stand-in for a FitResult, for select_conditional."""
    def __init__(self, fit_g, dRM):
        import copy as _copy
        self.layout = _copy.copy(fit_g.layout)
        self.layout.fixed_dRM = None; self.layout.fixed_dRMs = None
        self.layout.fixed_cx_f = None; self.layout.fixed_cx_dRM = None
        self.theta = fit_g.theta
        self._dRM = dRM


def fit_bcd(data, dec: Dict, session_mask, thr_session, thr_cx, model: str = "M1", winding=None,
            RM_init=None, i_ref: int = 1, n_select: int = 2, max_cycles: int = 60, tol_deg: float = 1e-4,
            starts=CX_STARTS_COND, polish_nfev: int = 0, epoch_offsets: bool = False,
            epoch_nfev: int = 30, tau_floor_deg: float = 1e-3, session_all: bool = False,
            sigma_s_floor: float = 0.1, max_reselect: int = 3, session_with_cx: bool = False):
    """Selected within-epoch Faraday terms by block-coordinate descent; returns
    (FitResult with the full Gauss-Newton covariance, selection, info).

    Selection is made in the first n_select cycles and repeated after every
    convergence of the descent (at most max_reselect times) until it no longer
    changes, so that a term chosen while the shared parameters were still off (for
    example a session screen where a second component at |dRMcx| ~ 40 rad/m^2 fits
    better) is revised.

    With session_all=True (treatment "hier+session") the session screen is not
    selected but fitted in every image-epoch, under a hierarchical Gaussian prior
    of width sigma_s (one value for the data set): sigma_s is the random-effects
    width (random_effects_sigma) of the local session offsets and their errors at
    the first selection step, floored at sigma_s_floor; with no session change
    sigma_s -> floor and the offsets are pinned at zero. Second components are
    still selected (only where they beat the session screen), and an image-epoch
    with a selected second component carries no session offset. info["sigma_s"]
    holds sigma_s.

    With session_with_cx=True (requires session_all; v2.1 treatment "hier+session+cx") the
    session screen is kept in EVERY image-epoch, including those with a selected second
    component, and the second component is selected against the session-screen model
    (_select_cx_given_session). The hierarchical prior of width sigma_s regularises the near
    degeneracy of the two terms that made v6.3 drop the screen there.

    With epoch_offsets=True (treatment "hier+model+epoch") the residual achromatic
    rotation of every image-epoch about the descent point gives tau_i
    (epoch_offset_estimates, random-effects estimator), and the full joint model,
    now including one achromatic offset per image-epoch with prior width tau_i, is
    re-optimised from the descent point for at most epoch_nfev iterations; the
    amplitude error is the Gauss-Newton error of that fit. info["tau_deg"] holds tau_i."""
    from quad_fit import fit_joint
    n_i, n_e = data.n_img, data.n_epoch
    sig_rm = np.array([max(d["sigma_t"], 1.0) for d in dec["images"]])
    sm = session_mask.astype(float)
    base_kw = dict(winding=winding, i_ref=i_ref)
    # start: hierarchical fit with free per-epoch RMs
    dRM0 = np.array([d["RM"] for d in dec["images"]]) - np.asarray(RM_init)[:, None]
    f0 = fit_joint(data, model, RM_init=RM_init, rm_jitter_sigma=sig_rm, dRM_init=dRM0, **base_kw)
    loc = {"dRM": f0.get("dRM").reshape(n_i, n_e).copy(), "dRMs": np.zeros((n_i, n_e)),
           "f": np.zeros((n_i, n_e)), "dc": np.zeros((n_i, n_e))}
    ss = np.zeros((n_i, n_e), bool); cs = np.zeros((n_i, n_e), bool)
    RM_cur = f0.get("RM").copy()
    q_old = np.inf; sel = None; cycles = 0
    sig_s = None
    reselect = False; n_resel = 0; fresh = True

    def global_fit(RMc):
        fl = {"fixed_dRM": loc["dRM"], "fixed_dRMs": np.where(ss, loc["dRMs"], 0.0),
              "fixed_cx_f": np.where(cs, loc["f"], 0.0), "fixed_cx_dRM": np.where(cs, loc["dc"], 0.0)}
        return fit_joint(data, model, RM_init=RMc, session_mask=session_mask, fixed_local=fl, **base_kw)

    fg = global_fit(RM_cur)
    for c in range(max_cycles):
        cycles = c + 1
        ph0, env0 = _base_from(data, fg, loc["dRM"])
        if c < n_select or reselect:
            fresh = True
            # selection, conditional on the current shared parameters (first
            # n_select cycles, and again after each convergence until it is stable)
            ss_prev, cs_prev = ss.copy(), cs.copy()
            loc_prev = {k: v.copy() for k, v in loc.items()}
            sel = _select_from_base(data, ph0, env0, loc["dRM"], sig_rm, sm, thr_session, thr_cx, starts,
                                    cx_given_session=(session_all and session_with_cx))
            ss, cs = sel["session_sel"], sel["cx_sel"]
            loc["dRM"] = sel["init_dRM"].copy()
            loc["f"] = np.where(cs, sel["init_f"], 0.0); loc["dc"] = np.where(cs, sel["init_dRMcx"], 0.0)
            if session_all:
                if c == 0:
                    xs = np.zeros((n_i, n_e)); es = np.zeros((n_i, n_e))
                    for i in range(n_i):
                        for e in range(n_e):
                            _, x, er = _local_fit(data.Q[i, e], data.U[i, e], data.sigma[i, e], ph0[i, e],
                                                  env0[i, e], data.lam2_m2, sm, sig_rm[i], loc["dRM"][i, e],
                                                  with_session=True, return_err=True)
                            xs[i, e], es[i, e] = x[1], er[1]
                    grid = np.concatenate([[0.0], np.logspace(-2, 3, 400)])
                    sig_s = max(random_effects_sigma(xs.ravel(), es.ravel(), grid=grid)[0], sigma_s_floor)
                # session offsets everywhere except where a second component is
                # selected: there the two terms are nearly degenerate at this precision
                # (both shift the phase of the low bands) and fitting both stalls the
                # descent
                if session_with_cx:
                    ss = np.ones_like(cs)
                    loc["dRMs"] = sel["init_session"].copy()
                else:
                    ss = ~cs
                    loc["dRMs"] = np.where(cs, 0.0, sel["init_session"])
            else:
                loc["dRMs"] = np.where(ss, sel["init_session"], 0.0)
        else:
            for i in range(n_i):
                for e in range(n_e):
                    a = (data.Q[i, e], data.U[i, e], data.sigma[i, e], ph0[i, e], env0[i, e], data.lam2_m2, sm,
                         sig_rm[i], loc["dRM"][i, e])
                    if cs[i, e] and ss[i, e]:
                        # v2.1: session screen and second component together
                        kx = dict(with_cx=True, with_session=True, s0=loc["dRMs"][i, e], sig_s=sig_s)
                        c1, x1 = _local_fit(*a, starts=[loc["dc"][i, e]], f0=loc["f"][i, e], **kx)
                        if fresh:
                            c2, x2 = _local_fit(*a, starts=starts, **kx)
                            x = x1 if c1 <= c2 else x2
                        else:
                            x = x1
                        loc["dRM"][i, e], loc["dRMs"][i, e], loc["f"][i, e], loc["dc"][i, e] = x
                    elif cs[i, e]:
                        # multi-start in the first refit after every selection: the
                        # second-component likelihood is multimodal in dRMcx, and a single
                        # start from the selection value can stay in a wrong mode found
                        # while the shared parameters were off
                        kx = dict(with_cx=True)
                        c1, x1 = _local_fit(*a, starts=[loc["dc"][i, e]], f0=loc["f"][i, e], **kx)
                        if fresh:
                            c2, x2 = _local_fit(*a, starts=starts, **kx)
                            x = x1 if c1 <= c2 else x2
                        else:
                            x = x1
                        loc["dRM"][i, e], loc["f"][i, e], loc["dc"][i, e] = x
                    elif ss[i, e]:
                        _, x = _local_fit(*a, with_session=True, s0=loc["dRMs"][i, e], sig_s=sig_s)
                        loc["dRM"][i, e], loc["dRMs"][i, e] = x
                    else:
                        _, x = _local_fit(*a)
                        loc["dRM"][i, e] = x[0]
            fresh = False
        if reselect:
            n_resel += 1
            stable = bool(np.array_equal(ss, ss_prev) and np.array_equal(cs, cs_prev))
            reselect = False
            if stable:
                loc = loc_prev          # keep the converged local values
                break
        fg = global_fit(fg.get("RM"))
        q = fg.dchi_topo_deg if model == "M1" else 0.0
        if c >= n_select and abs(q - q_old) < tol_deg:
            if n_resel >= max_reselect:
                break
            reselect = True
        q_old = q
    # full parameter vector and covariance (no further optimisation)
    kw = dict(base_kw, RM_init=fg.get("RM"), rm_jitter_sigma=sig_rm,
              session_mask=session_mask if ss.any() else None, session_sel=ss if ss.any() else None,
              cx_sel=cs if cs.any() else None)
    if sig_s is not None:
        kw["session_prior"] = sig_s
    probe = fit_joint(data, model, covariance_only=True, **kw)        # layout only
    lay = probe.layout
    th = np.zeros(lay.n_param)
    for k in ("chi_knot", "kappa", "beta_p", "RM", "sigma_RM", "dchi_topo", "dchi_free"):
        if k in lay.slices:
            th[lay.slices[k]] = fg.theta[fg.layout.slices[k]]
    th[lay.slices["dRM"]] = loc["dRM"].ravel()
    if "dRMs" in lay.slices:
        th[lay.slices["dRMs"]] = loc["dRMs"][ss]
    if "cx_f" in lay.slices:
        th[lay.slices["cx_f"]] = loc["f"][cs]; th[lay.slices["cx_dRM"]] = loc["dc"][cs]
    if polish_nfev > 0:
        # short full joint optimisation from the descent point: removes the slow
        # creep of block-coordinate descent along the strongly coupled RM_i / dRM_ie
        # direction; the covariance comes from its final Jacobian
        full = fit_joint(data, model, theta_start=th, max_nfev=polish_nfev, **kw)
    else:
        full = fit_joint(data, model, covariance_only=True, theta_start=th, **kw)
    info = {"cycles": cycles, "chi2_shared_fit": fg.chi2, "chi2_full": full.chi2,
            "q_bcd": fg.dchi_topo_deg if model == "M1" else None, "tau_deg": None,
            "fit_model": full, "sigma_s": sig_s, "n_reselect": n_resel}
    if epoch_offsets:
        dlt, err = epoch_offset_estimates(data, full)
        grid = np.concatenate([[0.0], np.logspace(-4, 1.5, 300)])
        tau = np.array([max(random_effects_sigma(dlt[i], err[i], grid=grid)[0], tau_floor_deg)
                        for i in range(n_i)])
        kw_t = dict(kw, theta_jitter_sigma=tau)
        lay_t = fit_joint(data, model, covariance_only=True, **kw_t).layout
        th_t = np.zeros(lay_t.n_param)
        for k, sl in full.layout.slices.items():
            th_t[lay_t.slices[k]] = full.theta[sl]
        full = fit_joint(data, model, theta_start=th_t, max_nfev=epoch_nfev, **kw_t)
        info["tau_deg"] = tau
        info["chi2_full"] = full.chi2
    return full, sel, info


def conditional_null_statistics(data, dec: Dict, session_mask, model: str = "M1", winding=None,
                                RM_init=None, i_ref: int = 1, starts=CX_STARTS_COND):
    """The selection statistics of fit_bcd at its first selection step (shared
    parameters from the joint fit without within-epoch terms), for threshold
    calibration on mocks without within-epoch structure. Returns (dchi2_session,
    dchi2_cx), arrays (n_img, n_epoch)."""
    from quad_fit import fit_joint
    n_i, n_e = data.n_img, data.n_epoch
    sig_rm = np.array([max(d["sigma_t"], 1.0) for d in dec["images"]])
    dRM0 = np.array([d["RM"] for d in dec["images"]]) - np.asarray(RM_init)[:, None]
    f0 = fit_joint(data, model, winding=winding, i_ref=i_ref, RM_init=RM_init,
                   rm_jitter_sigma=sig_rm, dRM_init=dRM0)
    dRM = f0.get("dRM").reshape(n_i, n_e).copy()
    fg = fit_joint(data, model, winding=winding, i_ref=i_ref, RM_init=f0.get("RM"),
                   session_mask=session_mask, fixed_local={"fixed_dRM": dRM})
    ph0, env0 = _base_from(data, fg, dRM)
    sel = _select_from_base(data, ph0, env0, dRM, sig_rm, session_mask.astype(float),
                            np.inf, np.inf, starts)
    return sel["dchi2_session"], sel["dchi2_cx"]


def _select_from_base(data, ph0, env0, dRM_cur, sig_rm, sm, thr_session, thr_cx, starts, cx_given_session=False):
    """Local model selection per image-epoch. With cx_given_session=True (v2.1, treatment
    "hier+session+cx") the session screen is part of every local model and a second component
    is selected when it improves on the session screen by more than thr_cx."""
    if cx_given_session:
        return _select_cx_given_session(data, ph0, env0, dRM_cur, sig_rm, sm, thr_cx, starts)
    n_i, n_e = data.n_img, data.n_epoch
    d_s = np.zeros((n_i, n_e)); d_c = np.zeros((n_i, n_e))
    init_s = np.zeros((n_i, n_e)); init_f = np.zeros((n_i, n_e)); init_d = np.zeros((n_i, n_e))
    init_rm = np.zeros((n_i, n_e))
    for i in range(n_i):
        for e in range(n_e):
            a = (data.Q[i, e], data.U[i, e], data.sigma[i, e], ph0[i, e], env0[i, e], data.lam2_m2, sm,
                 sig_rm[i], dRM_cur[i, e])
            cb, xb = _local_fit(*a)
            cs_, xs_ = _local_fit(*a, with_session=True)
            cc, xc = _local_fit(*a, with_cx=True, starts=starts)
            d_s[i, e] = cb - cs_; d_c[i, e] = cb - cc
            init_s[i, e] = xs_[1]; init_f[i, e] = xc[1]; init_d[i, e] = xc[2]
            es, ec = d_s[i, e] - thr_session, d_c[i, e] - thr_cx
            init_rm[i, e] = xc[0] if (ec > 0 and ec > es) else (xs_[0] if (es > 0 and es >= ec) else xb[0])
    ex_s = d_s - thr_session; ex_c = d_c - thr_cx
    return {"session_sel": (ex_s > 0) & (ex_s >= ex_c), "cx_sel": (ex_c > 0) & (ex_c > ex_s),
            "dchi2_session": d_s, "dchi2_cx": d_c, "init_session": init_s, "init_f": init_f,
            "init_dRMcx": init_d, "init_dRM": init_rm}


def _select_cx_given_session(data, ph0, env0, dRM_cur, sig_rm, sm, thr_cx, starts):
    n_i, n_e = data.n_img, data.n_epoch
    d_s = np.zeros((n_i, n_e)); d_c = np.zeros((n_i, n_e))
    init_s = np.zeros((n_i, n_e)); init_f = np.zeros((n_i, n_e)); init_d = np.zeros((n_i, n_e))
    init_rm = np.zeros((n_i, n_e))
    for i in range(n_i):
        for e in range(n_e):
            a = (data.Q[i, e], data.U[i, e], data.sigma[i, e], ph0[i, e], env0[i, e], data.lam2_m2, sm,
                 sig_rm[i], dRM_cur[i, e])
            cb, xb = _local_fit(*a)
            cs_, xs_ = _local_fit(*a, with_session=True)
            csc, xsc = _local_fit(*a, with_session=True, with_cx=True, starts=starts, s0=xs_[1])
            d_s[i, e] = cb - cs_; d_c[i, e] = cs_ - csc
            sel_c = d_c[i, e] > thr_cx
            init_s[i, e] = xsc[1] if sel_c else xs_[1]
            init_f[i, e] = xsc[2]; init_d[i, e] = xsc[3]
            init_rm[i, e] = xsc[0] if sel_c else xs_[0]
    return {"session_sel": np.ones((n_i, n_e), bool), "cx_sel": d_c > thr_cx,
            "dchi2_session": d_s, "dchi2_cx": d_c, "init_session": init_s, "init_f": init_f,
            "init_dRMcx": init_d, "init_dRM": init_rm}


# ----------------------------------------------------------------------------
# Version 6.3, cluster-robust (sandwich) error of the amplitude
# ----------------------------------------------------------------------------
#
# The Gauss-Newton error assumes that the selected model is complete. Structure
# below the selection thresholds, or a term selected in the wrong form, leaves
# residuals that are correlated across the channels of one image-epoch. The
# cluster-robust covariance (White 1980; Liang & Zeger 1986), with every
# image-epoch a cluster,
#     V = A^-1 B A^-1,   A = J^T J,   B = G/(G-1) sum_c (J_c^T r_c)(J_c^T r_c)^T,
# replaces the assumed noise covariance by the empirical scatter of the cluster
# scores; J_c and r_c are the rows of the Jacobian and residual vector belonging to
# cluster c (its Q and U channels and the prior rows of its local terms) and G the
# number of clusters. It equals the Gauss-Newton covariance on average when the
# model is complete.


def cluster_robust_error(data, fit, key: str = "dchi_topo") -> float:
    """Cluster-robust error of the first parameter of slice `key` (image-epoch
    clusters); requires fit.jac and fit.resid."""
    lay = fit.layout
    n_i, n_e, n_c = data.n_img, data.n_epoch, data.n_chan if hasattr(data, "n_chan") else len(data.nu_GHz)
    J, r = np.asarray(fit.jac), np.asarray(fit.resid)
    nd = n_i * n_e * n_c
    lab = np.full(r.size, -1, int)
    ie = np.repeat(np.arange(n_i * n_e), n_c)
    lab[:nd] = ie; lab[nd:2 * nd] = ie
    j = 2 * nd
    order = [k for k in ("dRM", "dTh") if k in lay.slices]
    for k in order:
        lab[j:j + n_i * n_e] = np.arange(n_i * n_e); j += n_i * n_e
    if "dRMs" in lay.slices:
        sel = np.asarray(lay.session_sel, bool).ravel()
        n_s = int(sel.sum())
        lab[j:j + n_s] = np.flatnonzero(sel); j += n_s
    # remaining rows (global priors) form their own clusters
    extra = np.flatnonzero(lab < 0)
    lab[extra] = n_i * n_e + np.arange(extra.size)
    G = n_i * n_e
    A = J.T @ J
    Ainv = np.linalg.pinv(A)
    S = np.zeros((lab.max() + 1, J.shape[1]))
    np.add.at(S, lab, J * r[:, None])
    B = (G / (G - 1.0)) * (S.T @ S)
    V = Ainv @ B @ Ainv
    i = lay.slices[key].start
    return float(np.sqrt(max(V[i, i], 0.0)))
