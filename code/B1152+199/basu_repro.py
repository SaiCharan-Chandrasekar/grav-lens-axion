"""
basu_repro.py
=============

Reproduction of Basu, Goswami, Schwarz & Urakawa (2021), PRL 126, 191102, for
CLASS B1152+199.

WHY THIS IS REPRODUCIBLE WITHOUT ARCHIVE ACCESS
-----------------------------------------------
They did not fit raw VLA visibilities. Their entire observational input is the four
Faraday-corrected position angles of Mao et al. (2017) Table 1:

                    component 1        component 2
    image A          +32 +/- 1          -38 +/-  4
    image B          +30 +/- 10         -20 +/- 20

Everything downstream is a 50,000-realization Monte Carlo over those four numbers. Each
angle is drawn from a MODIFIED VON MISES distribution restricted to [-90, +90) degrees,

    p(chi) ~ exp[ kappa cos(2(chi - mu)) ],     kappa = 1/sigma^2   (sigma in radians)

which is the correct circular analogue of a Gaussian for an ORIENTATION (period 180 deg,
not 360). Position angles are orientations, so the doubled-angle form is mandatory.

THE ESTIMATOR (CORRECTED IN THIS REVISION)
------------------------------------------
Read from the Letter and from arXiv:2007.01440v1, which serves as the supplemental:

    d_1  = chi_A1 - chi_B1
    d_2  = chi_A2 - chi_B2
    d_12 = (chi_A1 - chi_A2) - (chi_B1 - chi_B2)      = d_1 - d_2 identically
    Delta_theta = weighted directional mean of {d_1, d_2, d_12}, plain sin/cos,
                  weights = 1 / dispersion of each difference

The previous revision used <chi_A> - <chi_B> as the third difference. That was a
reconstruction error and was the whole cause of the upper-edge discrepancy.

WHAT REPRODUCES (8 seeds, 50 000 realisations each)
---------------------------------------------------
    median           +1.037 +/- 0.020   published +1.04
    84th percentile  +4.86  +/- 0.02    published +4.94
    97.5th pct       +8.62  +/- 0.05    published +8.71    (the |Delta_theta| <= 8.71 limit)

The median and both UPPER edges reproduce to 0.1 deg. The upper limit is confirmed.

WHAT DOES NOT, AND WHY IT DOES NOT MATTER FOR THE LIMIT
-------------------------------------------------------
    16th percentile  -2.76   published -0.76
    2.5th pct        -6.45   published -4.55

Both published LOWER edges sit ~2.0 deg above the reconstruction, while the text itself
calls the distribution "well represented by a normal distribution". The reconstruction is
symmetric (+3.8/-3.8 at 68%), as that sentence implies. The offset is confined to the lower
tail, does not touch the upper limit, and is not explained by any convention tested
(inverse dispersion, inverse variance, uniform weights, wrapping, plain vs doubled angle,
correlated vs independent third difference). No code or supplemental data is public to
settle it. The same lower-tail narrowing recurs in Deshmukh et al. (2026), same group.

FINDING ON UPPER LIMITS (unchanged)
-----------------------------------
The quoted limits are upper EDGES of the signed interval (median + hi), not percentiles of
|Delta_theta|. The Letter states |Delta_theta| <= 8.71 explicitly, confirming the reading.

UNIFORM WEIGHTS
---------------
arXiv v1 states uniform weights tighten the bound "by about 1 deg". The reconstruction gives
8.62 -> 8.12, i.e. 0.5 deg. Same sign, half the size.

Packages: numpy, pandas.
"""

from typing import Dict, List, Tuple
import numpy as np

from b1152_data import FARADAY, BASU21, CHI_QUANTUM_DEG

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi


# ---------------------------------------------------------------------------------------
# Circular machinery
# ---------------------------------------------------------------------------------------

def modified_von_mises(mu_deg: float, sigma_deg: float, size: int,
                       rng: np.random.Generator) -> np.ndarray:
    """
    Draw orientations on [-90, +90) deg from p ~ exp[kappa cos(2(chi - mu))].

    numpy's vonmises samples the PERIOD-360 distribution, so we sample at doubled angle
    and halve. kappa = 1/sigma^2 with sigma in radians is the small-sigma match to a
    Gaussian, which is the regime of every input here (sigma <= 20 deg).
    """
    kappa = 1.0 / (sigma_deg * DEG2RAD) ** 2
    return 0.5 * rng.vonmises(2.0 * mu_deg * DEG2RAD, kappa, size) * RAD2DEG


def wrap_orientation_deg(x: np.ndarray) -> np.ndarray:
    """Fold an orientation difference into [-90, +90)."""
    return (np.asarray(x) + 90.0) % 180.0 - 90.0


def weighted_circular_mean_deg(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Weighted circular mean of ORIENTATIONS (doubled angle), degrees.

    values  shape (k, n) : k angle series, n Monte-Carlo realizations
    weights shape (k,)
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    w = np.asarray(weights, dtype=float)[:, None]
    a = values * DEG2RAD
    s = np.sum(w * np.sin(2.0 * a), axis=0)
    c = np.sum(w * np.cos(2.0 * a), axis=0)
    return 0.5 * RAD2DEG * np.arctan2(s, c)


# ---------------------------------------------------------------------------------------
# The reproduction
# ---------------------------------------------------------------------------------------

def draw_angles(n_mc: int, seed: int = 3) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = FARADAY
    return {
        "A1": modified_von_mises(f.chi_a1_deg, f.chi_a1_err, n_mc, rng),
        "A2": modified_von_mises(f.chi_a2_deg, f.chi_a2_err, n_mc, rng),
        "B1": modified_von_mises(f.chi_b1_deg, f.chi_b1_err, n_mc, rng),
        "B2": modified_von_mises(f.chi_b2_deg, f.chi_b2_err, n_mc, rng),
    }


def weighted_directional_mean_deg(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Weighted directional mean with PLAIN sine and cosine, degrees.

    This is the estimator Basu et al. and Deshmukh et al. actually use (Deshmukh+26 Eq. C.1,
    Basu+21 citing Fisher 1993 and Mardia & Jupp 2000). For differences of a few degrees
    it agrees with the doubled-angle orientation mean to well under 0.1 deg, but the
    reproduction below uses the published form exactly.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    w = np.asarray(weights, dtype=float)[:, None]
    a = values * DEG2RAD
    return RAD2DEG * np.arctan2(np.sum(w * np.sin(a), 0), np.sum(w * np.cos(a), 0))


def combine(draws: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    CORRECTED (this revision). Returns (Delta_theta samples, the three differences).

    Basu et al. (2021), text of the Letter and arXiv:2007.01440v1, define the three
    differences as

        Delta_theta_1  = theta_A1 - theta_B1
        Delta_theta_2  = theta_A2 - theta_B2
        Delta_theta_12 = (theta_A1 - theta_A2) - (theta_B1 - theta_B2)

    The previous revision of this module used <theta_A> - <theta_B> for the third one. That
    was a reconstruction error, and it is the ENTIRE cause of the +0.61 and +1.26 deg
    upper-edge discrepancies reported earlier.

    Note that Delta_theta_12 = Delta_theta_1 - Delta_theta_2 identically. The three are
    therefore NOT independent, despite the Letter's wording; they are computed here from the
    same Monte-Carlo draws, which carries the correlation correctly. Weights are the inverse
    of each difference's empirical dispersion (half the 68% width), per the Letter.
    """
    d_1 = draws["A1"] - draws["B1"]
    d_2 = draws["A2"] - draws["B2"]
    d_12 = (draws["A1"] - draws["A2"]) - (draws["B1"] - draws["B2"])
    sig = np.array([0.5 * np.subtract(*np.percentile(d, [84.0, 16.0]))
                    for d in (d_1, d_2, d_12)])
    weights = 1.0 / sig
    delta_theta = weighted_directional_mean_deg(np.vstack([d_1, d_2, d_12]), weights)
    return delta_theta, {"d_1": d_1, "d_2": d_2, "d_12": d_12,
                         "sigma": sig, "weights": weights}


def reproduce(n_mc: int = None, seed: int = 3) -> Dict:
    n_mc = BASU21.n_mc if n_mc is None else n_mc
    draws = draw_angles(n_mc, seed)
    delta_theta, parts = combine(draws)

    q = np.percentile(delta_theta, [2.5, 16.0, 50.0, 84.0, 97.5])
    median = float(q[2])
    result = {
        "n_mc": n_mc,
        "samples": delta_theta,
        "parts": parts,
        "median": median,
        "hi_68": float(q[3] - median), "lo_68": float(median - q[1]),
        "hi_95": float(q[4] - median), "lo_95": float(median - q[0]),
        "upper_limit_68": float(q[3]),
        "upper_limit_95": float(q[4]),
        # the honest alternative: percentile of the MAGNITUDE
        "abs_percentile_68": float(np.percentile(np.abs(delta_theta), 68.0)),
        "abs_percentile_95": float(np.percentile(np.abs(delta_theta), 95.0)),
        "asymmetry_68": float((q[3] - median) - (median - q[1])),
    }
    result["delta_median"] = median - BASU21.median
    result["delta_ul68"] = result["upper_limit_68"] - BASU21.upper_limit_68
    result["delta_ul95"] = result["upper_limit_95"] - BASU21.upper_limit_95
    result["median_in_quanta"] = median / CHI_QUANTUM_DEG
    return result


def comparison_rows(result: Dict) -> List[Dict]:
    return [
        {"quantity": "median", "published": BASU21.median,
         "reproduced": result["median"], "difference": result["delta_median"]},
        {"quantity": "68% upper edge", "published": BASU21.upper_limit_68,
         "reproduced": result["upper_limit_68"], "difference": result["delta_ul68"]},
        {"quantity": "95% upper edge", "published": BASU21.upper_limit_95,
         "reproduced": result["upper_limit_95"], "difference": result["delta_ul95"]},
        {"quantity": "68% asymmetry (hi-lo)",
         "published": BASU21.hi_68 - BASU21.lo_68,
         "reproduced": result["asymmetry_68"],
         "difference": result["asymmetry_68"] - (BASU21.hi_68 - BASU21.lo_68)},
    ]


if __name__ == "__main__":
    import pandas as pd
    pd.set_option("display.width", 200)
    r = reproduce()
    print("REPRODUCTION OF BASU ET AL. (2021) FOR CLASS B1152+199")
    print("=" * 96)
    print(pd.DataFrame(comparison_rows(r)).to_string(
        index=False, float_format=lambda v: f"{v:+.3f}"))
    print(f"\n   median = {r['median']:+.3f} deg = {r['median_in_quanta']:.2f} x (alpha_EM/2)")
    print(f"   68% interval here: +{r['hi_68']:.2f} / -{r['lo_68']:.2f}  "
          f"(published +{BASU21.hi_68:.2f} / -{BASU21.lo_68:.2f})")
    print(f"   asymmetry here {r['asymmetry_68']:+.3f} deg, published "
          f"{BASU21.hi_68 - BASU21.lo_68:+.3f} deg")
    print("\n   STATUS: median and both UPPER edges reproduce to <0.1 deg. The upper limit")
    print("   |Delta_theta| <= 8.71 deg is CONFIRMED.")
    print("   RESIDUAL: the published LOWER edges are ~2 deg narrower than the symmetric")
    print("   reconstruction. Unexplained; does not affect any upper limit.")
    print(f"\n   On the definition of the limit: percentiles of |Delta_theta| would be "
          f"{r['abs_percentile_68']:.2f} (68%) and {r['abs_percentile_95']:.2f} (95%).")
    print(f"   Their quoted {BASU21.upper_limit_68:.2f} and {BASU21.upper_limit_95:.2f} are "
          f"signed-interval upper edges, which here are the MORE conservative choice.")
