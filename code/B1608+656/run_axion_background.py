"""
run_axion_background.py  (gravlensax)
=================================================================

COHERENT AXION BACKGROUND: an ultralight axion-like field that is the dark matter oscillates as
a(x, t) = a_0(x) cos(m_a t + phi(x)). In the geometric-optics limit the rotation of an image is
(g/2)[a(absorption) - a(emission)], independent of the field along the path (endpoint form; Fedderke
et al. 2019, Agrawal et al. 2020): a smooth field in the lens halo gives no differential rotation, the
observer term cancels in every contrast, and the contrast of images i, j comes from the source field at
emission times separated by the delay,
    DTheta_ij(t) = K [cos(2 pi (t - tau_i) / P + phi) - cos(2 pi (t - tau_j) / P + phi)]
                 = 2 K sin(pi Dt_ij / P) sin(2 pi (t - taubar_ij) / P + phi),   Dt_ij = tau_i - tau_j,
taubar_ij = (tau_i + tau_j) / 2, delays tau = 31.5, 0, 36, 77 d (A, B, C, D): one amplitude K and one source
phase phi; each contrast is shifted in phase by the midpoint of its two delays. It is achromatic (indistinguishable from the topological
rotation within one epoch) but not static.

SIMULATED BACKGROUND (more general than the endpoint form, which it contains as a special case): every
image receives a sinusoid of Rayleigh-distributed amplitude (rms A per image) and an independent uniform
phase; the false-alarm probabilities and efficiencies below are computed for this general model. The endpoint
form itself is simulated in axion_endpoint_check.py with the thresholds of this script: its static
false-alarm probability is at most that of the general model in every cell (caches/B1608+656/axion_endpoint_check.json).

MODEL (per-epoch contrasts; the reduction of the channel-level joint fit)
    y_e = s q T_k + osc_e + (static per-image offsets) + noise_e,  e = 1..21 epochs of the realistic
    schedule (X, Ku, K in the A and B configurations over 4.4 yr), noise covariance
    N_ep C3(1 h)/t per epoch with t = 16 h per band per epoch (T = 1008 h), static offsets of the
    scenario 'ordered, 1 pc' (base floor and microlensing) as a random effect common to all
    epochs. The oscillation: the general model above; the contrast sinusoids follow.

STATISTICS
    naive      the static analysis of the forecast: lambda = max_k (t_k . y)^2 / (t_k . t_k) in
               whitened coordinates, threshold for 1.35e-3 per target after the pattern search.
    profiled   two stages. (1) omega_hat: the trial frequency (periods 20 d to 0.8 T_campaign, step
               1/(16 T_campaign), 1230 frequencies) that best fits the epoch-to-epoch variation with a
               FREE MEAN per contrast plus a cosine and a sine per contrast, so a static signal cannot
               select it; (2) the pattern statistic lambda after projecting out the sinusoids at
               omega_hat. Threshold from string-free simulations, checked under the worst-case
               oscillation. (A one-step likelihood ratio with omega profiled in both hypotheses was
               tried first and rejected: a sinusoid at some trial frequency partly mimics a static
               offset, and its power was 0.09 against 0.84 for the static analysis.)
    inflation  sigma_q(omega)/sigma_q: error of the static amplitude with the sinusoid at omega
               profiled, relative to the static analysis, per pattern (no simulation needed).

STAGES / USAGE
    python run_axion_background.py                 all stages, default n_null = 20000 (~10 min, 1 core)
    python run_axion_background.py --n-null 100000 --n-cell 20000      (final run; ~1 h, 1 core)
OUTPUT
    caches/B1608+656/axion_background.json (thresholds; FPR of both statistics against period and amplitude;
    power at A_E = 2.49 and 1.46 with and without an oscillation; error inflation against period)
REQUIREMENTS
    numpy, scipy; inputs/survey_target_inputs.npz (parent folder), quad_forecast.vla_schedule.
RUNTIME / HARDWARE
    vectorized over simulations; about 2 ms per simulated target for the profiled statistic with
    the 1230-frequency grid. < 1 GB RAM.
REGIMES (the 495-d alias and the quasi-static regime are stated as open in the Supplemental Material)
    P <= 0.8 T   separable: the sinusoid is fitted and removed (error inflation <= 1.25, 1.5 at the
                 495-d cycle of the A/B configurations).
    P >  0.8 T   quasi-static: over the campaign the oscillation is a per-image offset with a slow
                 drift; it is not separable in one system and enters the static per-image residual
                 (sigma_a of the population likelihood; the quantization test across systems).
"""
import argparse, json, os, time
import numpy as np

import _unified_path                                    # noqa: F401  (code/common on the path)
import survey_model as SM
import quad_forecast as qf
from unified_constants import QUANTUM_DEG
from paths import CACHE_B1608

HBAR_EV_S = 6.582119569e-16
DAY = 86400.0


def setup(t_hr=16.0, scen=1, schedule="vla"):
    """schedule 'vla': the 21 usable epochs of the A and B configurations (clustered, 495-d cycle);
    'uniform': 21 epochs at uniform cadence over the same span (a design comparison)."""
    days, _ = qf.vla_schedule(4.4)
    days = np.asarray(days, float); ne = len(days)
    if schedule == "uniform":
        days = np.linspace(days.min(), days.max(), ne)
    Sig_e = SM.C3_1H * SM.N_EPOCH / t_hr                       # per-epoch contrast covariance
    Ns = SM.nuis_cov(SM.S_STATIC[scen])                        # static per-image offsets (contrasts)
    C = np.kron(np.eye(ne), Sig_e) + np.kron(np.ones((ne, ne)), Ns)
    L = np.linalg.cholesky(C); Li = np.linalg.inv(L)
    TT = np.array([np.tile(SM.TEMPL[k], ne) for k in range(SM.K)])          # (K, 3 ne)
    TW = TT @ Li.T                                                          # whitened templates
    return {"schedule": schedule, "days": days, "ne": ne, "Sig_e": Sig_e, "Ns": Ns, "L": L, "Li": Li, "TW": TW, "t_hr": t_hr, "scen": scen}


P_CUT_FACTOR = 0.8          # searched periods: 20 d <= P <= 0.8 T_campaign (separable regime)
OVERSAMPLE = 16             # frequency step 1/(16 T): phase error < 0.2 rad over the campaign


def freq_grid(days, p_min=20.0, p_max_factor=P_CUT_FACTOR, oversample=OVERSAMPLE):
    T = days.max() - days.min()
    f = np.arange(1.0 / (p_max_factor * T), 1.0 / p_min, 1.0 / (oversample * T))
    return f                                                                # cycles per day


def osc_basis(S, f):
    """Whitened orthonormal basis of the 6 sinusoid columns at frequency f (cycles/d)."""
    ne = S["ne"]; w = 2 * np.pi * f * S["days"]
    X = np.zeros((3 * ne, 6))
    for c in range(3):
        X[c::3, 2 * c] = np.cos(w); X[c::3, 2 * c + 1] = np.sin(w)
    Q, _ = np.linalg.qr(S["Li"] @ X)
    return Q


def simulate(S, n, rng, q=0.0, amp=0.0, period_d=None):
    ne = S["ne"]
    y = (rng.standard_normal((n, 3 * ne)) @ S["L"].T)
    if q > 0:
        k = rng.choice(SM.K, n, p=SM.SHARES); s = rng.choice([-1.0, 1.0], n)
        y += (s * q)[:, None] * np.tile(SM.TEMPL[k], (1, ne))                   # same pattern every epoch
    if amp > 0:
        w = 2 * np.pi * S["days"] / period_d
        A = amp * np.sqrt(rng.exponential(1.0, (n, 4)))          # Rayleigh, <A^2> = amp^2
        ph = rng.uniform(0, 2 * np.pi, (n, 4))
        osc_img = A[:, :, None] * np.cos(w[None, None, :] + ph[:, :, None])  # (n, 4, ne)
        osc_con = np.einsum("ij,nie->nej", SM.E_IMG, osc_img)               # (n, ne, 3)
        y += osc_con.reshape(n, 3 * ne)
    return y @ S["Li"].T                                                     # whitened


def naive_stat(S, Y):
    TW = S["TW"]
    return ((Y @ TW.T) ** 2 / np.sum(TW ** 2, 1)[None, :]).max(1)


def const_basis(S):
    """Whitened columns of a free mean per contrast (3 columns)."""
    ne = S["ne"]; X = np.zeros((3 * ne, 3))
    for c in range(3):
        X[c::3, c] = 1.0
    return S["Li"] @ X


def make_bases(S, fg):
    """For every trial frequency: orthonormal basis of the sinusoids (6) and of means + sinusoids (9)."""
    C = const_basis(S); Qs, Qf = [], []
    for f in fg:
        Q = osc_basis(S, f); Qs.append(Q)
        Qf.append(np.linalg.qr(np.hstack([C, Q]))[0])
    return Qs, Qf


def profiled_stat(S, Y, bases):
    """Two-stage statistic. (1) omega_hat minimizes the residual of a fit with a FREE MEAN per contrast
    plus the sinusoids, so a static signal of any pattern cannot select the frequency. (2) The pattern
    statistic lambda = max_k (r . t_k_perp)^2 / |t_k_perp|^2 is evaluated after projecting out the
    sinusoids at omega_hat (not the means)."""
    Qs, Qf = bases
    TW = S["TW"]
    yy = np.sum(Y ** 2, 1)
    best = np.full(Y.shape[0], np.inf); idx = np.zeros(Y.shape[0], int)
    for j, Q in enumerate(Qf):
        rss = yy - np.sum((Y @ Q) ** 2, 1)
        m = rss < best; best[m] = rss[m]; idx[m] = j
    lam = np.empty(Y.shape[0])
    for j in np.unique(idx):
        sel = idx == j; Q = Qs[j]
        R = Y[sel] - (Y[sel] @ Q) @ Q.T
        Tp = TW - (TW @ Q) @ Q.T
        lam[sel] = ((R @ Tp.T) ** 2 / np.sum(Tp ** 2, 1)[None, :]).max(1)
    return lam


def inflation(S, fgrid):
    TW = S["TW"]; base = np.sum(TW ** 2, 1)
    out = []
    for f in fgrid:
        Q = osc_basis(S, f); Tp = TW - (TW @ Q) @ Q.T
        out.append(np.sqrt(base / np.sum(Tp ** 2, 1)))
    return np.array(out)                                                      # (nf, K)


def threshold(x, p=1.35e-3):
    return float(np.quantile(x, 1 - p))


def spectral_window(days, periods):
    """|(1/N) sum_e exp(2 pi i t_e / P)|^2: leakage of a unit sinusoid into the epoch mean."""
    w = 2 * np.pi / np.asarray(periods)[:, None] * days[None, :]
    return np.abs(np.exp(1j * w).mean(1)) ** 2


PERIODS = [30.0, 100.0, 365.25, 495.0, 1000.0, 3652.5, 10957.5]
AMP_WC = 0.2        # worst-case calibration over amplitudes up to about one quantum (0.209 deg)
AMPS = [0.05, 0.1, 0.2, 0.5, 1.0]


def run_schedule(schedule, n_null, n_cell, rng, t0):
    S = setup(schedule=schedule)
    fg = freq_grid(S["days"]); bases = make_bases(S, fg)
    T_camp = S["days"].max() - S["days"].min()
    out = {"schedule": schedule, "days": S["days"].tolist(), "n_freq": len(fg), "campaign_days": float(T_camp),
           "period_search_d": [float(1 / fg[-1]), float(1 / fg[0])]}
    prof = lambda Y: np.concatenate([profiled_stat(S, Y[i:i + 2500], bases) for i in range(0, len(Y), 2500)])
    Y = np.vstack([simulate(S, 5000, rng) for _ in range(max(n_null // 5000, 1))])
    out["threshold_naive"] = threshold(naive_stat(S, Y)); out["threshold_profiled_no_osc"] = threshold(prof(Y))
    out["n_null"] = int(len(Y))
    pg = np.exp(np.linspace(np.log(20.0), np.log(20 * T_camp), 220))
    out["inflation"] = {"period_d": pg.tolist(), "per_pattern": inflation(S, 1.0 / pg).tolist(),
                        "window": spectral_window(S["days"], pg).tolist(), "shares": SM.SHARES.tolist()}
    # string-free with an oscillation: naive and profiled statistics per (P, A)
    tn, tp = {}, {}
    for P in PERIODS:
        for a in AMPS:
            Y = simulate(S, n_cell, rng, amp=a, period_d=P)
            tn[(P, a)] = naive_stat(S, Y); tp[(P, a)] = prof(Y)
        print(f"  [{schedule}] P = {P:7.0f} d done ({time.time() - t0:.0f} s)", flush=True)
    sep = [k for k in tp if k[0] <= P_CUT_FACTOR * T_camp and k[1] <= AMP_WC]
    thr_wc = max([out["threshold_profiled_no_osc"]] + [threshold(tp[k]) for k in sep])
    out["threshold_profiled_worst_case"] = thr_wc
    out["fpr"] = {"period_d": PERIODS, "amp_deg": AMPS,
                  "naive": [[float(np.mean(tn[(P, a)] >= out["threshold_naive"])) for a in AMPS] for P in PERIODS],
                  "profiled_no_osc_threshold": [[float(np.mean(tp[(P, a)] >= out["threshold_profiled_no_osc"])) for a in AMPS] for P in PERIODS],
                  "profiled_worst_case_threshold": [[float(np.mean(tp[(P, a)] >= thr_wc)) for a in AMPS] for P in PERIODS]}
    out["power"] = []
    for ae in (2.49, 1.46):
        for a, P in ((0.0, None), (0.2, 365.25), (0.5, 365.25), (0.2, 3652.5)):
            Y = simulate(S, n_cell // 2, rng, q=ae * QUANTUM_DEG, amp=a, period_d=P)
            ln_, lp_ = naive_stat(S, Y), prof(Y)
            out["power"].append({"A_E": ae, "amp_deg": a, "period_d": P,
                                 "eff_naive": float(np.mean(ln_ >= out["threshold_naive"])),
                                 "eff_profiled": float(np.mean(lp_ >= out["threshold_profiled_no_osc"])),
                                 "eff_profiled_worst_case": float(np.mean(lp_ >= thr_wc))})
    return out


def main(n_null, n_cell):
    t0 = time.time()
    rng = np.random.default_rng(424242)
    out = {"t_hr_per_band_epoch": 16.0, "hours_on_source": 63 * 16.0, "scenario": SM.SCEN_NAMES[1],
           "quantum_deg": QUANTUM_DEG, "p_cut_factor": P_CUT_FACTOR, "oversample": OVERSAMPLE,
           "m_a_eV_for_period": {f"{P:.0f} d": 2 * np.pi * HBAR_EV_S / (P * DAY) for P in PERIODS}}
    for sch in ("vla", "uniform"):
        out[sch] = run_schedule(sch, n_null, n_cell, rng, t0)
        r = out[sch]
        print(f"[{sch}] thresholds naive {r['threshold_naive']:.2f}, profiled {r['threshold_profiled_no_osc']:.2f} -> worst case {r['threshold_profiled_worst_case']:.2f}")
        for P, rn, rp in zip(PERIODS, r["fpr"]["naive"], r["fpr"]["profiled_no_osc_threshold"]):
            print(f"   P {P:7.0f} d  FPR naive {np.round(rn, 4)}   profiled {np.round(rp, 4)}")
        for x in r["power"]:
            print(f"   A_E {x['A_E']}: amp {x['amp_deg']} P {x['period_d']}: eff naive {x['eff_naive']:.3f} two-stage {x['eff_profiled']:.3f} (worst-case thr {x['eff_profiled_worst_case']:.3f})")
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(os.path.join(CACHE_B1608, "axion_background.json"), "w"), indent=1)
    print(f"done in {out['runtime_s'] / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n-null", type=int, default=20000); ap.add_argument("--n-cell", type=int, default=4000)
    a = ap.parse_args(); main(a.n_null, a.n_cell)
