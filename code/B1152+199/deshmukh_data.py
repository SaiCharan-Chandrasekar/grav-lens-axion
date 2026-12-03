"""
deshmukh_data.py
================

REAL measured values from Deshmukh, Basu, Schwarz, Urakawa & Mao (2026),
arXiv:2602.12863v1, transcribed from the published PDF.

This replaces the forward-modelled epoch structure used in the earlier stage of this
pipeline, where their Table 5 was not available. The epoch timings and per-epoch
differential birefringence angles below are the published measurements.

TABLE 1 -- epochs (MJD)
TABLE 5 -- per-epoch RM_A, RM_B, theta_A, theta_B at nu_eff, and Delta_theta_a_lens

WHAT THE EARLIER PIPELINE GOT RIGHT AND WRONG ABOUT THE EPOCH STRUCTURE
    right: 5 new epochs, ~20 d cadence, 3 months (March-May 2022), plus the 2012
           archival epoch, total baseline 9.5 yr.
    wrong: the assumed epoch MJDs were offset by ~1 month (immaterial), and the
           per-epoch angles were forward-modelled rather than measured. Those are now
           replaced by the published values.

NOTABLE: their measured RM_A is 18.7-32.6 rad m^-2 across the five 2022 epochs, whereas
Mao et al. (2017) reported RM_A = 9.7 +/- 0.5 rad m^-2 in 2012. RM_B is broadly consistent
(517-592 vs 517 +/- 3). The apparent factor ~2-3 change in RM_A over a decade is worth
flagging: if real, it indicates a time-variable Faraday screen on the image-A sightline,
which would be a genuine (and previously unmodelled) systematic for any analysis that
assumes a static RM. It may equally reflect a difference between RM synthesis (their
method) and broadband Q,U fitting (Mao's).
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass(frozen=True)
class DeshmukhEpoch:
    n: int
    date: str
    mjd: float
    RM_a: float
    RM_a_err: float
    RM_b: float
    RM_b_err: float
    theta_a_deg: float
    theta_a_err: float
    theta_b_deg: float
    theta_b_err: float
    delta_theta_deg: float          # median, their Table 5 last column
    delta_theta_hi: float           # +68% interval
    delta_theta_lo: float           # -68% interval
    reference: str

    @property
    def sigma_sym(self) -> float:
        """Symmetrized 1-sigma, for weighted combination."""
        return 0.5 * (abs(self.delta_theta_hi) + abs(self.delta_theta_lo))


# Table 1 (MJD) + Table 5 (RM, angles, Delta_theta), arXiv:2602.12863v1
DESHMUKH_EPOCHS: List[DeshmukhEpoch] = [
    DeshmukhEpoch(1, "08 March 2022", 59646.247384,
                  21.3, 1.8, 575.0, 9.4, 23.9, 0.4, -13.3, 2.4,
                  8.44, 3.58, 3.59, "Deshmukh+26 T1,T5"),
    DeshmukhEpoch(2, "28 March 2022", 59666.179931,
                  22.7, 2.0, 517.5, 24.3, 26.7, 0.5, 21.4, 4.9,
                  -3.20, 9.68, 9.84, "Deshmukh+26 T1,T5"),
    DeshmukhEpoch(3, "17 April 2022", 59686.137292,
                  18.7, 1.3, 533.7, 14.2, 27.3, 0.4, -0.3, 2.1,
                  -1.61, 4.75, 4.61, "Deshmukh+26 T1,T5"),
    DeshmukhEpoch(4, "07 May 2022", 59706.088194,
                  23.3, 1.7, 539.1, 28.4, 26.8, 0.5, 12.0, 4.0,
                  -0.63, 9.64, 9.93, "Deshmukh+26 T1,T5"),
    DeshmukhEpoch(5, "27 May 2022", 59726.072546,
                  32.6, 1.9, 591.9, 19.1, 24.4, 0.4, 8.0, 3.8,
                  4.88, 6.60, 7.05, "Deshmukh+26 T1,T5"),
    # Epoch 6 is the archival 2012 observation analysed by Basu+21; its Delta_theta is
    # their published value. RM/theta entries are Mao+17's and are not repeated here.
    DeshmukhEpoch(6, "13 November 2012", 56244.544825,
                  9.7, 0.5, 517.0, 3.0, np.nan, np.nan, np.nan, np.nan,
                  1.04, 3.90, 1.80, "Basu+21 / Mao+17"),
]


# Published combined results (their section 4.2, directional-statistics weighted mean)
PUBLISHED_COMBINED: Dict[str, Dict[str, float]] = {
    "5-Epochs": {"median": 2.73, "hi_95": 2.83, "lo_95": 2.65,
                 "upper_limit_95": 5.39,
                 "m_a_min_ev": 1.2e-21, "m_a_max_ev": 3.8e-18},
    "6-Epochs": {"median": 2.21, "hi_95": 2.95, "lo_95": 1.46,
                 "upper_limit_95": 5.16,
                 "m_a_min_ev": 2.8e-23, "m_a_max_ev": 3.8e-18},
    # Their own robustness check: epoch 1 is a strong outlier and drives the offset.
    "6-Epochs-minus-E1": {"median": 0.42, "hi_95": 3.67, "lo_95": 2.90,
                          "upper_limit_95": 4.10,
                          "m_a_min_ev": 2.8e-23, "m_a_max_ev": 3.8e-18},
}

BASU21_SINGLE = {"median": 1.04, "hi_95": 7.67, "lo_95": 5.59, "upper_limit_95": 8.71}

# Monitoring spans in the quasar frame (their section 3)
DELTA_T_MON_5EPOCH_DAYS = 39.54
DELTA_T_MON_6EPOCH_DAYS = 1724.65
DELTA_T_DELAY_DAYS = 13.3          # lensing delay in the emission frame


def epochs_array(include_archival: bool = True):
    eps = DESHMUKH_EPOCHS if include_archival else DESHMUKH_EPOCHS[:5]
    mjd = np.array([e.mjd for e in eps])
    val = np.array([e.delta_theta_deg for e in eps])
    sig = np.array([e.sigma_sym for e in eps])
    return mjd, val, sig, eps


def weighted_mean(include_archival: bool = True, drop_epoch_1: bool = False):
    """Inverse-variance weighted mean of the published per-epoch values."""
    mjd, val, sig, eps = epochs_array(include_archival)
    if drop_epoch_1:
        keep = np.array([e.n != 1 for e in eps])
        mjd, val, sig = mjd[keep], val[keep], sig[keep]
    w = 1.0 / sig ** 2
    m = float(np.sum(w * val) / np.sum(w))
    e = float(1.0 / np.sqrt(np.sum(w)))
    chi2 = float(np.sum(w * (val - m) ** 2))
    return {"mean": m, "error": e, "chi2_const": chi2, "dof": len(val) - 1,
            "n": len(val), "scatter": float(np.std(val, ddof=1))}


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 220)
    rows = [{"n": e.n, "date": e.date, "MJD": e.mjd, "RM_A": e.RM_a, "RM_B": e.RM_b,
             "theta_A": e.theta_a_deg, "theta_B": e.theta_b_deg,
             "delta_theta": e.delta_theta_deg,
             "sigma": round(e.sigma_sym, 2)} for e in DESHMUKH_EPOCHS]
    print("DESHMUKH ET AL. (2026) MEASURED VALUES")
    print("=" * 100)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nbaseline = "
          f"{(max(e.mjd for e in DESHMUKH_EPOCHS)-min(e.mjd for e in DESHMUKH_EPOCHS))/365.25:.2f} yr")
    print("\nInverse-variance weighted means computed here:")
    for lab, kw in [("5 epochs", dict(include_archival=False)),
                    ("6 epochs", dict(include_archival=True)),
                    ("6 epochs minus E1", dict(include_archival=True, drop_epoch_1=True))]:
        r = weighted_mean(**kw)
        print(f"   {lab:20s} {r['mean']:+.3f} +/- {r['error']:.3f} deg   "
              f"chi2/dof = {r['chi2_const']:.2f}/{r['dof']}   scatter = {r['scatter']:.2f}")
    print("\nPublished (directional statistics, 95% CI):")
    for k, v in PUBLISHED_COMBINED.items():
        print(f"   {k:20s} {v['median']:+.2f} (+{v['hi_95']:.2f}/-{v['lo_95']:.2f})   "
              f"UL95 = {v['upper_limit_95']:.2f} deg")


# =======================================================================================
# TIME-VARIABLE FARADAY SCREEN: constancy test (current) and full-variability inflation
# (SUPERSEDED in revision 3 by faraday_screen.py, which separates the real screen change,
# absorbed by each epoch's RM fit, from unmodelled fit error; faraday_inflation_deg() and
# epochs_inflated() are kept for the record and are not used by any driver)
# =======================================================================================
# No published study tests B1152+199's rotation measures for variability. Deshmukh+26 Table 5
# is itself a five-epoch RM series, and it rejects a constant RM:
#     RM_A: chi2 = 37.3 / 4 dof, p = 1.5e-7  (5.3 sigma);  RM_B: chi2 = 12.3 / 4, p = 0.015.
# Both also differ from Mao+17 (2012): RM_A 9.7 -> 22.8, RM_B 517 -> 561 rad m^-2 (2022 means).
# The screen is therefore treated as TIME-VARIABLE. Its excess scatter (the sigma_var that
# brings chi2/dof to 1) is propagated into each epoch's Faraday correction through the
# lever arm lambda_eff^2: delta Theta_n = lambda_eff,n^2 sqrt(sigma_var,A^2 + sigma_var,B^2).
# Rationale: a screen varying on weeks is likely structured below the beam, so a single
# RM-synthesis peak underestimates the angle uncertainty. Epoch 6 (2012, Mao+17 Q,U fit) is
# not inflated: its effective lever arm is not published (a stated caveat).

C_LIGHT_M_S = 2.99792458e8
NU_EFF_GHZ = np.array([4.343, 3.854, 4.193, 4.016, 4.131])     # Deshmukh+26 Table 4
LAMBDA2_EFF = (C_LIGHT_M_S / (NU_EFF_GHZ * 1e9)) ** 2          # m^2


def rm_variability():
    """Constancy test and excess scatter of RM_A, RM_B over the 2022 epochs."""
    from scipy import stats
    from scipy.optimize import brentq
    out = {}
    for img in ("a", "b"):
        v = np.array([getattr(e, f"RM_{img}") for e in DESHMUKH_EPOCHS[:5]])
        s = np.array([getattr(e, f"RM_{img}_err") for e in DESHMUKH_EPOCHS[:5]])
        w = 1 / s ** 2
        m = float(np.sum(w * v) / np.sum(w))
        chi2 = float(np.sum(w * (v - m) ** 2))
        def f(sv):
            ww = 1 / (s ** 2 + sv ** 2)
            mm = np.sum(ww * v) / np.sum(ww)
            return np.sum(ww * (v - mm) ** 2) - 4
        sv = float(brentq(f, 0, 500)) if chi2 > 4 else 0.0
        out[img] = {"mean": m, "chi2": chi2, "dof": 4, "p": float(stats.chi2.sf(chi2, 4)),
                    "sigma_var": sv}
    out["mao_2012"] = {"a": 9.7, "b": 517.0}
    return out


def faraday_inflation_deg(include_b: bool = True) -> np.ndarray:
    """Per-epoch Theta uncertainty from the time-variable screen, epochs 1-5, degrees."""
    r = rm_variability()
    sv = np.hypot(r["a"]["sigma_var"], r["b"]["sigma_var"] if include_b else 0.0)
    return np.degrees(LAMBDA2_EFF * sv)


def epochs_inflated(include_b: bool = True):
    """Copies of the epochs with the screen variability added in quadrature (epochs 1-5)."""
    from dataclasses import replace
    infl = faraday_inflation_deg(include_b)
    out = []
    for i, e in enumerate(DESHMUKH_EPOCHS):
        if i < 5:
            out.append(replace(e, delta_theta_hi=float(np.hypot(e.delta_theta_hi, infl[i])),
                               delta_theta_lo=float(np.hypot(e.delta_theta_lo, infl[i]))))
        else:
            out.append(e)
    return out
