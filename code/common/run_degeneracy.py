"""
run_degeneracy.py  (quantization-test codebase)
===============================================

Figure 13: why a doubly imaged system cannot test quantization, shown on the real data of
CLASS B1152+199, and what one quad gains.

    (a) An achromatic offset b, with NO string, is added to every epoch of the fiducial
        six-epoch combination of the double-lens analysis (validated signal estimator,
        matched concentration, unmodelled Faraday part propagated as a per-epoch inflation).
        The combination recovers b with unit slope: any achromatic nuisance reads as a
        topological rotation.
    (b) AUC of the quantization test for one cross quad (Crofton prior, geometric veto)
        against per-image scatter of 3 deg, as a function of the per-pair precision.

INPUT (the only link to the double-lens codebase; data, not code)
    caches/common/inputs/b1152_six_epoch_inputs.npz, written by code/B1152+199/run_b1152.py. Keys:
        values_2022_deg, sigmas_2022_deg      Delta Theta and quoted sigma of the five 2022 epochs
        e6_validated_samples_deg              validated posterior samples of the 2012 epoch
        inflation_fiducial_median_deg         posterior-median Faraday inflation per 2022 epoch
        fiducial_median_deg, fiducial_half68_deg   the fiducial six-epoch result
    To refresh it after a change in the double-lens analysis, rerun code/B1152+199/run_b1152.py.

USAGE
    python run_degeneracy.py               compute, write the cache and draw figure 13
    python run_degeneracy.py --plot-only   redraw figure 13 from caches/common/degeneracy_cache.pkl

OUTPUTS
    plots/supplemental_figures/common/QT_fig13_degeneracy_real.png/.pdf,
    caches/common/degeneracy_cache.pkl, reports/common/results_degeneracy.json

REQUIREMENTS
    numpy, scipy, pandas, matplotlib; unified_constants.py, quant_geometry.py,
    quantization_test.py, make_figures_quantization.py, paths.py.

RUNTIME
    about 5 s on one core (25 combinations of 8000 draws; 8 AUC points of 2 x 20000 quads).

ESTIMATOR FUNCTIONS
    kappa_matched, draw_orientation, half_width_68, orientation_mean_deg and combine_validated
    are copied verbatim from estimator_validation.py of the double-lens codebase (revision 3.1),
    restricted to the matched convention, so this codebase shares no code with it. The check
    in an independent audit recomputed the slope with an independent sampler.
"""

import os
import sys
import json
import pickle
import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats, optimize, special

warnings.filterwarnings("ignore")

from paths import CACHE_COMMON, INPUTS, REPORTS_COMMON
# Version 1.0: read the export of the double analysis in place (no copy in inputs/).
INPUT_PATH = os.path.join(INPUTS, "b1152_six_epoch_inputs.npz")      # written by code/B1152+199/run_b1152.py
CACHE_PATH = os.path.join(CACHE_COMMON, "degeneracy_cache.pkl")
RESULTS_PATH = os.path.join(REPORTS_COMMON, "results_degeneracy.json")

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi
ONE_SIGMA = float(special.erf(1.0 / np.sqrt(2.0)))          # 0.682689


# ---------------------------------------------------------------------------------------
# Signal-estimator combination (copied from the double-lens estimator_validation.py)
# ---------------------------------------------------------------------------------------
def kappa_matched(sigma_deg: float) -> float:
    """Exact: the orientation theta = psi/2 has 68.27% of its mass within +-sigma."""
    s2 = 2.0 * sigma_deg * DEG2RAD                      # half-width in the doubled angle

    def f(log_k):
        k = np.exp(log_k)
        return stats.vonmises.cdf(s2, k) - stats.vonmises.cdf(-s2, k) - ONE_SIGMA
    return float(np.exp(optimize.brentq(f, -12.0, 25.0)))


def draw_orientation(mu_deg: float, sigma_deg: float, n: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Modified von Mises draw on [-90, 90) about mu with the matched concentration."""
    return 0.5 * rng.vonmises(2.0 * mu_deg * DEG2RAD, kappa_matched(sigma_deg), n) * RAD2DEG


def half_width_68(x: np.ndarray) -> float:
    return float(0.5 * np.subtract(*np.percentile(x, [84.134, 15.866])))


def orientation_mean_deg(draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted circular mean of orientations (doubled angle), rows = epochs."""
    a = 2.0 * np.asarray(draws) * DEG2RAD
    w = np.asarray(weights, dtype=float)[:, None]
    return 0.5 * RAD2DEG * np.arctan2(np.sum(w * np.sin(a), 0), np.sum(w * np.cos(a), 0))


def combine_validated(values_deg: Sequence[float], sigmas_deg: Sequence[float],
                      e6_samples: np.ndarray = None, n: int = 50000, seed: int = 5,
                      inflation_deg: Sequence[float] = None) -> np.ndarray:
    """Inverse-variance combination of the 2022 epochs (matched kappa, optional inflation in
    quadrature) with the validated epoch-6 samples (weight 1/half_width_68^2)."""
    rng = np.random.default_rng(seed)
    sig = np.asarray(sigmas_deg, float)
    if inflation_deg is not None:
        sig = np.hypot(sig, np.asarray(inflation_deg, float))
    draws = [draw_orientation(v, s, n, rng) for v, s in zip(values_deg, sig)]
    w = list(1.0 / sig ** 2)
    if e6_samples is not None:
        draws.append(rng.permutation(np.asarray(e6_samples))[:n])
        w.append(1.0 / half_width_68(np.asarray(e6_samples)) ** 2)
    return orientation_mean_deg(np.vstack(draws), np.array(w))


def main():
    from make_figures_quantization import figpath, fig_degeneracy_real
    if "--plot-only" in sys.argv:
        with open(CACHE_PATH, "rb") as fh:
            args, kw = pickle.load(fh)
        fig_degeneracy_real(*args, path=figpath("degeneracy"), **kw)
        print("[plot-only] figure 13 redrawn from", CACHE_PATH)
        return

    from unified_constants import CHI_QUANTUM_DEG
    from quantization_test import (stat_geo, simulate_string_geo, simulate_continuous,
                                   auc as auc_exact)
    from quant_geometry import CONFIGS, pattern_table, outlier_ceiling_geo

    # ---- (a) degeneracy on the exported six-epoch inputs
    X = np.load(INPUT_PATH)
    vals5 = list(X["values_2022_deg"]); sigs5 = list(X["sigmas_2022_deg"])
    e6 = np.asarray(X["e6_validated_samples_deg"]); infl = np.asarray(X["inflation_fiducial_median_deg"])
    sigma_6ep = float(X["fiducial_rev4_half68_deg"] if "fiducial_rev4_half68_deg" in X.files
                      else X["fiducial_half68_deg"])            # adopted (joint-covariance) 68% half-width
    measured_median = float(X["fiducial_rev4_median_deg"] if "fiducial_rev4_median_deg" in X.files
                            else X["fiducial_median_deg"])   # final (joint-covariance) fiducial
    print(f"Fiducial six-epoch combination: median {measured_median:+.3f} deg, "
          f"68% half-width {sigma_6ep:.3f} deg\n")
    rows = []
    for nu in np.linspace(-6.0, 6.0, 25):
        # purely achromatic contaminant, NO string: every epoch displaced by the same amount
        comb = combine_validated([v + nu for v in vals5], sigs5, e6 + nu, n=8000,
                                 seed=int(1000 + 100 * (nu + 7)), inflation_deg=infl)
        rows.append({"nuisance_deg": float(nu), "recovered": float(np.median(comb))})
    df_deg = pd.DataFrame(rows)
    slope = float(np.polyfit(df_deg.nuisance_deg, df_deg.recovered, 1)[0])
    print(df_deg.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(f"\n   slope of recovered Delta Theta against injected achromatic offset = {slope:.4f}")
    print(f"   measured value {measured_median:+.2f} deg = "
          f"{measured_median / CHI_QUANTUM_DEG:.1f} quanta (E/N = 1, N_DW = 1)")

    # ---- (b) one cross quad: AUC against per-image scatter of 3 deg
    tab = pattern_table(CONFIGS["cross"], n_phi=3600)
    ceiling = outlier_ceiling_geo(tab)
    sigma_a = 3.0
    rng = np.random.default_rng(5)
    auc_rows = []
    for sg in [2.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05]:          # per-PAIR precision
        si = sg / np.sqrt(2.0)
        ss = stat_geo(simulate_string_geo(20000, tab, si, rng), si, tab)
        ns = stat_geo(simulate_continuous(20000, 4, si, sigma_a, rng), si, tab)
        auc_rows.append({"sigma_pair_deg": sg, "AUC": auc_exact(ss, ns)})
    df_auc = pd.DataFrame(auc_rows)
    print("\n" + df_auc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    si_ref = 0.2 / np.sqrt(2.0)
    string_stat = stat_geo(simulate_string_geo(20000, tab, si_ref, rng), si_ref, tab)
    nuis_stat = stat_geo(simulate_continuous(20000, 4, si_ref, sigma_a, rng), si_ref, tab)
    auc_ref = auc_exact(string_stat, nuis_stat)
    print(f"\n   cross quad: AUC = {auc_ref:.3f} at 0.2 deg per pair; "
          f"single-quad ceiling against one anomalous image = {ceiling:.3f}")

    args = (df_deg, slope, sigma_6ep, measured_median, df_auc, string_stat, nuis_stat)
    kw = {"ceiling": ceiling}
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as fh:
        pickle.dump((args, kw), fh)
    json.dump({"slope": slope, "sigma_6ep": sigma_6ep, "measured_median": measured_median,
               "quanta": measured_median / CHI_QUANTUM_DEG, "rows": rows,
               "auc_scan": auc_rows, "auc_at_0p2deg": auc_ref, "ceiling_cross": ceiling},
              open(RESULTS_PATH, "w"), indent=2)
    fig_degeneracy_real(*args, path=figpath("degeneracy"), **kw)
    print("\n[fig] fig13_degeneracy_real (.png/.pdf); caches/common/degeneracy_cache.pkl; results_degeneracy.json")


if __name__ == "__main__":
    main()
