"""
quad_mock.py
============

Generation of synthetic multi-epoch, multi-channel Stokes Q and U data for all
four images of a quad lens.

The dataset produced here is what the joint fitter in `quad_fit.py` consumes:

    data.Q[i, e, c],  data.U[i, e, c],  data.sigma[i, e, c]

indexed by image i, epoch e and spectral channel c. Errors are per-channel
Gaussian and equal in Q and U, which is the correct limit for interferometric
polarimetry away from the low-signal-to-noise Ricean regime.

Nuisances implemented, in the order they are switched on:

    N1  Faraday rotation        -- per-image RM_i, fitted rather than residual
    A2  time-delay uncertainty  -- dt_i drawn from the published sigma_dt, so the
                                   fitter aligns the light curves incorrectly
    A1  source PA variability   -- intrinsic EVPA drift in intrinsic time
    C3  bandwidth depolarization-- fractional loss of polarized flux with lambda^2
    C1  Faraday complexity      -- external dispersion sigma_RM_i (Burn 1966)
    C2  microlensing            -- per-image, per-epoch weights mu_{i,k} on the
                                   source components (dominant residual systematic)

A3 (absolute position-angle calibration) cancels identically between images in a
single observation and is not injected. A4 (gravitational Skrotskii rotation),
N2 (non-RM plasma dispersion) and N3 (Serkowski dust birefringence) sit at or
below 1e-2 to 1e-7 deg and are omitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from quad_model import (
    ImageState,
    SourceComponent,
    complex_polarisation,
    lambda_squared_m2,
    winding_labels,
    CHI_QUANTUM_DEG,
    DEG,
)
from quad_systems import BandSpec, QuadSystem


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------


@dataclass
class MockConfig:
    """Everything that defines one synthetic dataset."""

    system: QuadSystem
    bands: List[BandSpec]

    # --- signal ---------------------------------------------------------------
    anomaly_coefficient: float = 1.0        # A; signal is q = A * alpha_EM / 2
    phi_str_deg: float = 35.0               # orientation of the string line on the sky
    b_str_arcsec: float = -0.55             # offset of the string line from image B
    winding_override: Optional[Sequence[int]] = None   # bypass geometry, set n_i by hand

    # --- source ---------------------------------------------------------------
    components: List[SourceComponent] = field(default_factory=lambda: [
        SourceComponent("core", flux_frac=0.85, spectral_index=-0.3,
                        pol_fraction=0.014, chi_0_deg=32.0,
                        RM_intrinsic_rad_m2=0.0, opacity_slope_deg=0.8),
        SourceComponent("knot", flux_frac=0.15, spectral_index=-0.8,
                        pol_fraction=0.022, chi_0_deg=11.0,
                        RM_intrinsic_rad_m2=0.0, opacity_slope_deg=-0.4),
    ])
    S_ref_mJy: float = 32.0                 # Stokes I of the reference image at nu_ref
    nu_ref_GHz: float = 8.46
    pa_drift_rate_deg_per_day: float = 0.0  # rms drift rate of the intrinsic EVPA (N1)
    pa_drift_correlation_days: float = 60.0  # correlation time of that drift

    # --- lens-ISM Faraday screen ---------------------------------------------
    # Per-image INTRINSIC + lens-galaxy rotation measures. The defaults are a draw
    # consistent with the published bound for B1608+656, RM = 0 +/- 50 rad/m^2 per
    # image (Browne, Patnaik et al. 2003), which caps |Delta RM_ij| at ~70.
    RM_image_rad_m2: Dict[str, float] = field(default_factory=lambda: {
        "A": -41.0, "B": 18.0, "C": 33.0, "D": -7.0})
    # Diffuse Galactic Faraday screen, +15 to +30 rad/m^2 towards B1608+656
    # (Taylor, Stil & Sunstrum 2009). Added identically to every image: the
    # Galactic screen varies on degree scales and the images are 2 arcsec apart,
    # so the differential contribution is many orders of magnitude smaller than
    # the measurement precision and is set to zero here.
    RM_galactic_rad_m2: float = 22.5
    RM_galactic_differential_rad_m2: float = 0.0
    sigma_RM_image_rad_m2: Dict[str, float] = field(default_factory=lambda: {
        "B": 0.0, "A": 0.0, "C": 0.0, "D": 0.0})

    # --- nuisance switches ----------------------------------------------------
    use_microlensing: bool = False          # N2
    # Fractional rms on mu_{i,k}. Derived in microlensing from
    # delta_mu ~ 2 kappa_star (R_E / R_src)^2 for this lens and source redshift:
    # the nominal value is 1.1e-5 and 3.5e-4 is the pessimistic corner, one solar
    # mass microlenses at kappa_star = 0.6 against a 0.8 pc polarized component.
    # The earlier 2e-2, taken from the measured extrinsic variability of radio
    # quads, overestimated this by a factor 1814 because that variability is
    # refractive interstellar scintillation, which is chromatic and belongs to a
    # different ladder term.
    # Version 5: the radio-emitting region of B1608+656 is <= 0.08 pc (Spingola &
    # Barnacka 2020), radius <= 0.04 pc, which gives delta_mu = 6.9e-3 for
    # kappa_star = 0.1 and 0.3 Msun lenses (microlensing). The source
    # crosses its own radius in about 65 yr, so the weights are effectively static
    # over a campaign: micro_decorrelation_days is set to that crossing time.
    micro_sigma: float = 6.9e-3
    micro_decorrelation_days: float = 23800.0
    use_delay_error: bool = False           # A2
    delay_error_scale: float = 1.0          # multiplies the published sigma_dt
    # C3: bandwidth and beam depolarization. Enters the envelope, not the phase:
    # a fractional loss of polarized flux growing towards long wavelengths.
    bandwidth_depol_frac: float = 0.0

    # --- observing ------------------------------------------------------------
    n_epochs: int = 12
    epoch_spacing_days: float = 30.0
    sigma_pol_frac: float = 3.0e-4          # per-channel sigma on p_L (fractional)
    seed: int = 20260821

    # --- noise model ---------------------------------------------------------
    # 'fractional': sigma_QU = sigma_pol_frac * I, the same fractional precision for
    #               every image. Convenient, but not how an interferometer works.
    # 'thermal'   : sigma_QU per channel set by the radiometer equation and the same
    #               in mJy for every image in the field, so bright images carry more
    #               weight. This is the realistic model and the one the forecasts use.
    noise_model: str = "fractional"
    sigma_I_1h_uJy: Dict[str, float] = field(default_factory=lambda: {
        "L": 6.0, "S": 3.5, "C": 3.0, "X": 3.0, "Ku": 3.0, "K": 5.0})
    t_int_hr: float = 1.0                   # on-source time per band per epoch
    noiseless: bool = False                 # Asimov data set for Fisher forecasts
    # Explicit epoch times (days) and a per-epoch band mask (n_epoch x n_band, True =
    # usable). Used for configuration-aware schedules: masked channels get their
    # noise multiplied by 1e6, i.e. zero weight, without changing array shapes.
    epoch_days: Optional[Sequence[float]] = None
    band_mask: Optional[np.ndarray] = None
    # Physical effects added in version 5:
    #  * intra-channel (bandwidth) depolarization |sin(RM dl2)/(RM dl2)|, with dl2 the
    #    lambda^2 width of each channel; at |RM| ~ 1e3 rad/m^2 a 250 MHz channel at
    #    3 GHz rotates by ~1.6 rad, so this cannot be neglected;
    #  * time variability of each image's Faraday screen: an independent Gaussian
    #    RM offset of rms RM_time_jitter per image per epoch. No multi-epoch
    #    polarimetry of B1608+656 exists (Mitra 2012 is a single epoch), so a
    #    time-variable screen cannot be excluded and is on by default;
    #  * a global scale on the source polarized fractions.
    channel_depolarization: bool = True
    # Zero here so that no configuration acquires an unmodelled jitter by accident;
    # every realistic configuration sets it explicitly (quad_forecast.REALISTIC_RM_JITTER)
    # and fits it with per-epoch RM terms (fit_joint(rm_jitter_sigma=...)), without
    # which Wilks' theorem fails by an order of magnitude.
    RM_time_jitter_rad_m2: float = 0.0
    # Version 6, structure within an epoch that one RM per epoch cannot absorb:
    #  * intra-epoch variability: the bands below intra_split_GHz are observed in a
    #    separate session whose RM differs by N(0, RM_intra_jitter) per image-epoch;
    #  * Faraday complexity: a second Faraday-depth component of relative weight
    #    faraday_complex_frac at an RM offset N(0, faraday_complex_sigma) that is
    #    redrawn every epoch.
    RM_intra_jitter_rad_m2: float = 0.0
    intra_split_GHz: float = 7.0
    faraday_complex_frac: float = 0.0
    faraday_complex_sigma_rad_m2: float = 0.0
    # Microlensing position-angle offsets (version 6, validated model of
    # microlensing.py): per-image rms in degrees and decorrelation time in days.
    # The offsets follow an exponentially correlated process over the epochs; for
    # a decorrelation time much longer than the campaign they are static.
    micro_pa_sigma_deg: Optional[Sequence[float]] = None
    micro_pa_tdec_days: float = 1.0e6
    pol_scale: float = 1.0
    delay_error_asymmetric: bool = True     # split-normal draws from +/- 68% widths


@dataclass
class QuadDataset:
    """Synthetic (or real) joint dataset, plus the truth used to generate it."""

    image_names: List[str]
    nu_GHz: np.ndarray                      # (n_chan,)
    lam2_m2: np.ndarray                     # (n_chan,)
    band_of_channel: np.ndarray             # (n_chan,) index into `bands`
    epochs_days: np.ndarray                 # (n_epoch,)
    Q: np.ndarray                           # (n_img, n_epoch, n_chan) mJy
    U: np.ndarray
    sigma: np.ndarray
    I_model: np.ndarray                     # (n_img, n_epoch, n_chan) mJy, assumed known
    delay_true_days: np.ndarray             # (n_img,)
    delay_assumed_days: np.ndarray          # (n_img,)  what the fitter is told
    delay_err_days: np.ndarray              # (n_img,)
    truth: Dict = field(default_factory=dict)
    dlam2_m2: Optional[np.ndarray] = None   # (n_chan,) lambda^2 width per channel

    @property
    def n_img(self) -> int:
        return len(self.image_names)

    @property
    def n_epoch(self) -> int:
        return len(self.epochs_days)

    @property
    def n_chan(self) -> int:
        return len(self.nu_GHz)

    def n_data(self) -> int:
        return 2 * self.Q.size


# ----------------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------------


def _channel_grid(bands: Sequence[BandSpec]):
    nu, band_id = [], []
    for j, b in enumerate(bands):
        f = b.channel_frequencies_GHz()
        nu.append(f)
        band_id.append(np.full(len(f), j))
    nu = np.concatenate(nu)
    band_id = np.concatenate(band_id)
    order = np.argsort(nu)
    return nu[order], band_id[order]


def _microlensing_weights(rng, n_img, n_epoch, n_comp, cfg: MockConfig, epochs):
    """mu_{i,k}(t): per-image, per-component magnification weights.

    Modelled as a smooth Gaussian process in time with correlation length
    `micro_decorrelation_days`, independent between images and components, with
    unit mean. This reproduces the essential feature: microlensing reweights the
    source components differently in different macro-images, so the vector sum
    Q + iU rotates achromatically, and it decorrelates on a months-to-years
    timescale so that repeated epochs average it down.
    """
    if not cfg.use_microlensing:
        return np.ones((n_img, n_epoch, n_comp))
    t = np.asarray(epochs, dtype=float)
    dt = t[:, None] - t[None, :]
    K = np.exp(-0.5 * (dt / cfg.micro_decorrelation_days) ** 2) + 1e-8 * np.eye(len(t))
    L = np.linalg.cholesky(K)
    mu = np.empty((n_img, n_epoch, n_comp))
    for i in range(n_img):
        for k in range(n_comp):
            g = L @ rng.standard_normal(len(t))
            mu[i, :, k] = 1.0 + cfg.micro_sigma * g
    return np.clip(mu, 0.05, None)


def generate(cfg: MockConfig) -> QuadDataset:
    rng = np.random.default_rng(cfg.seed)
    sysq = cfg.system
    names = sysq.image_names()
    n_img = len(names)
    positions = sysq.positions()

    nu_GHz, band_id = _channel_grid(cfg.bands)
    lam2 = lambda_squared_m2(nu_GHz)
    # lambda^2 width of each channel: d(lambda^2) = 2 c^2 d(nu) / nu^3
    width_GHz = np.array([cfg.bands[j].channel_width_MHz * 1e-3 for j in band_id])
    dlam2 = 2.0 * (0.299792458 ** 2) * width_GHz / nu_GHz ** 3
    if cfg.epoch_days is not None:
        epochs = np.asarray(cfg.epoch_days, dtype=float)
        cfg = replace(cfg, n_epochs=len(epochs))
    else:
        epochs = np.arange(cfg.n_epochs) * cfg.epoch_spacing_days

    # --- topological winding labels -----------------------------------------
    if cfg.winding_override is not None:
        winding = np.asarray(cfg.winding_override, dtype=int)
    else:
        winding = winding_labels(positions, np.deg2rad(cfg.phi_str_deg), cfg.b_str_arcsec)
    # canonicalise so that the reference image carries n = 0
    i_ref = names.index(sysq.ref_image)
    if winding[i_ref] == 1:
        winding = 1 - winding
    dchi_topo_deg = cfg.anomaly_coefficient * CHI_QUANTUM_DEG

    # --- delays --------------------------------------------------------------
    delay_true = np.array([sysq.image(n).delay_days for n in names])
    delay_err = np.array([sysq.image(n).delay_err_days for n in names]) * cfg.delay_error_scale
    err_plus = np.array([sysq.image(n).delay_err_plus for n in names]) * cfg.delay_error_scale
    err_minus = np.array([sysq.image(n).delay_err_minus for n in names]) * cfg.delay_error_scale
    if cfg.use_delay_error:
        z = rng.standard_normal(n_img)
        if cfg.delay_error_asymmetric:
            # Split normal. The published 68% interval constrains the TRUE delay:
            # (true - published) lies in [-err_minus, +err_plus] with 68% probability.
            # The fitter is handed the published value, so the error it inherits is
            # dt = published - true = -(true - published).
            dt = -np.where(z >= 0, err_plus * z, err_minus * z)
        else:
            dt = delay_err * z
        dt[i_ref] = 0.0                       # the reference image defines the clock
        delay_assumed = delay_true + dt
    else:
        delay_assumed = delay_true.copy()

    # --- intrinsic source position-angle drift, as a function of INTRINSIC time
    # A smooth zero-mean Gaussian process in tau with the requested rms drift
    # rate. Evaluated at tau = t_obs - t_delay, so an error in the assumed delay
    # translates into an achromatic per-image position-angle offset.
    tau_min = float(epochs.min() - delay_true.max()) - 5.0
    tau_max = float(epochs.max() - delay_true.min()) + 5.0
    tau_grid = np.linspace(tau_min, tau_max, 400)
    if cfg.pa_drift_rate_deg_per_day > 0:
        dtau = tau_grid[:, None] - tau_grid[None, :]
        K = (np.exp(-0.5 * (dtau / cfg.pa_drift_correlation_days) ** 2)
             + 1e-8 * np.eye(len(tau_grid)))
        L = np.linalg.cholesky(K)
        amp = cfg.pa_drift_rate_deg_per_day * cfg.pa_drift_correlation_days
        chi_drift_grid = amp * (L @ rng.standard_normal(len(tau_grid)))
        chi_drift_grid -= chi_drift_grid.mean()
    else:
        chi_drift_grid = np.zeros_like(tau_grid)

    def chi_drift(tau):
        return float(np.interp(tau, tau_grid, chi_drift_grid))

    # --- microlensing weights -------------------------------------------------
    n_comp = len(cfg.components)
    mu_weights = _microlensing_weights(rng, n_img, cfg.n_epochs, n_comp, cfg, epochs)

    # --- build ----------------------------------------------------------------
    Q = np.zeros((n_img, cfg.n_epochs, len(nu_GHz)))
    U = np.zeros_like(Q)
    I_model = np.zeros_like(Q)

    # version 6.3: injected within-epoch terms recorded in the truth (no effect on data)
    truth_intra = np.zeros((n_img, cfg.n_epochs))
    truth_cx = np.zeros((n_img, cfg.n_epochs))
    for i, nm in enumerate(names):
        spec = sysq.image(nm)
        for e in range(cfg.n_epochs):
            img = ImageState(
                name=nm,
                position_arcsec=positions[i],
                delay_days=delay_true[i],
                delay_err_days=delay_err[i],
                magnification=spec.flux_ratio * (sysq.flux_ref_mJy
                                                 if (cfg.noise_model == "thermal"
                                                     and sysq.flux_ref_mJy) else cfg.S_ref_mJy),
                RM_rad_m2=(cfg.RM_image_rad_m2[nm] + cfg.RM_galactic_rad_m2
                           + cfg.RM_galactic_differential_rad_m2 * (i - 0.5 * (n_img - 1))),
                sigma_RM_rad_m2=cfg.sigma_RM_image_rad_m2[nm],
                micro_weights=mu_weights[i, e],
                winding=int(winding[i]),
            )
            rm_jit = cfg.RM_time_jitter_rad_m2 * rng.standard_normal() \
                if cfg.RM_time_jitter_rad_m2 > 0 else 0.0
            img.RM_rad_m2 = img.RM_rad_m2 + rm_jit
            P = complex_polarisation(
                nu_GHz, img, cfg.components,
                dchi_topo_deg=dchi_topo_deg,
                chi_drift_deg=chi_drift(epochs[e] - delay_true[i]),
                nu_ref_GHz=cfg.nu_ref_GHz,
            )
            if cfg.RM_intra_jitter_rad_m2 > 0:
                d_intra = cfg.RM_intra_jitter_rad_m2 * rng.standard_normal()
                truth_intra[i, e] = d_intra
                low = nu_GHz < cfg.intra_split_GHz
                P = np.where(low, P * np.exp(2j * d_intra * lam2), P)
            if cfg.faraday_complex_frac > 0:
                d_cx = cfg.faraday_complex_sigma_rad_m2 * rng.standard_normal()
                truth_cx[i, e] = d_cx
                P = P * (1.0 + cfg.faraday_complex_frac * np.exp(2j * d_cx * lam2))
            P = P * cfg.pol_scale
            if cfg.channel_depolarization:
                P = P * np.abs(np.sinc(img.RM_rad_m2 * dlam2 / np.pi))
            Q[i, e] = P.real
            U[i, e] = P.imag
            # Stokes I: the same component sum without the polarisation factors.
            I_model[i, e] = img.magnification * np.sum(
                [mu_weights[i, e, k] * c.flux_frac * (nu_GHz / cfg.nu_ref_GHz) ** c.spectral_index
                 for k, c in enumerate(cfg.components)], axis=0)

    if cfg.bandwidth_depol_frac > 0:
        lam2_ref = lambda_squared_m2(np.array([cfg.nu_ref_GHz]))[0]
        depol_bw = 1.0 - cfg.bandwidth_depol_frac * (lam2 / lam2_ref)
        Q = Q * depol_bw[None, None, :]
        U = U * depol_bw[None, None, :]

    if cfg.noise_model == "thermal":
        # per-channel rms in mJy: sigma_band(1 h, full band) * sqrt(n_chan) / sqrt(t)
        sig_chan = np.empty(len(nu_GHz))
        for j, b in enumerate(cfg.bands):
            s1 = cfg.sigma_I_1h_uJy.get(b.label, 3.0) * 1.0e-3
            sig_chan[band_id == j] = s1 * np.sqrt(b.n_channels) / np.sqrt(cfg.t_int_hr)
        sigma = np.broadcast_to(sig_chan[None, None, :], Q.shape).copy()
    else:
        sigma = cfg.sigma_pol_frac * I_model
    if cfg.micro_pa_sigma_deg is not None:
        sig_m = np.broadcast_to(np.asarray(cfg.micro_pa_sigma_deg, float), (n_img,))
        rho = np.exp(-np.diff(epochs) / cfg.micro_pa_tdec_days)
        micro_pa = np.zeros((n_img, len(epochs)))
        micro_pa[:, 0] = sig_m * rng.standard_normal(n_img)
        for e in range(1, len(epochs)):
            micro_pa[:, e] = (rho[e - 1] * micro_pa[:, e - 1]
                              + sig_m * np.sqrt(1 - rho[e - 1] ** 2) * rng.standard_normal(n_img))
        Q, U = (Q * np.cos(2 * np.deg2rad(micro_pa))[:, :, None] - U * np.sin(2 * np.deg2rad(micro_pa))[:, :, None],
                Q * np.sin(2 * np.deg2rad(micro_pa))[:, :, None] + U * np.cos(2 * np.deg2rad(micro_pa))[:, :, None])
        truth_micro_pa = micro_pa
    else:
        truth_micro_pa = None
    if cfg.band_mask is not None:
        mask = np.asarray(cfg.band_mask, dtype=bool)          # (n_epoch, n_band)
        chan_ok = mask[:, band_id]                             # (n_epoch, n_chan)
        sigma = np.where(chan_ok[None, :, :], sigma, sigma * 1.0e6)
    if not cfg.noiseless:
        Q = Q + rng.normal(0.0, sigma)
        U = U + rng.normal(0.0, sigma)

    return QuadDataset(
        image_names=names,
        nu_GHz=nu_GHz,
        lam2_m2=lam2,
        band_of_channel=band_id,
        epochs_days=epochs,
        Q=Q, U=U, sigma=sigma, I_model=I_model, dlam2_m2=dlam2,
        delay_true_days=delay_true,
        delay_assumed_days=delay_assumed,
        delay_err_days=delay_err,
        truth={
            "winding": winding,
            "dchi_topo_deg": dchi_topo_deg,
            "micro_pa_deg": truth_micro_pa,
            "intra_dRM": truth_intra, "cx_dRM": truth_cx,
            "anomaly_coefficient": cfg.anomaly_coefficient,
            "RM_rad_m2": np.array([cfg.RM_image_rad_m2[n] + cfg.RM_galactic_rad_m2
                                   for n in names]),
            "RM_intrinsic_rad_m2": np.array([cfg.RM_image_rad_m2[n] for n in names]),
            "RM_galactic_rad_m2": cfg.RM_galactic_rad_m2,
            "sigma_RM_rad_m2": np.array([cfg.sigma_RM_image_rad_m2[n] for n in names]),
            "tau_grid_days": tau_grid,
            "chi_drift_grid_deg": chi_drift_grid,
            "delay_shift_days": delay_assumed - delay_true,
            "mu_weights": mu_weights,
            "phi_str_deg": cfg.phi_str_deg,
            "b_str_arcsec": cfg.b_str_arcsec,
            "config": cfg,
        },
    )


def observed_pa_deg(data: QuadDataset) -> np.ndarray:
    """chi_i(nu, t) in degrees, (n_img, n_epoch, n_chan)."""
    return 0.5 * np.arctan2(data.U, data.Q) * DEG


def pa_error_deg(data: QuadDataset) -> np.ndarray:
    """sigma_chi = 0.5 * sigma_P / |P|, in degrees."""
    P = np.hypot(data.Q, data.U)
    return 0.5 * data.sigma / np.maximum(P, 1e-12) * DEG
