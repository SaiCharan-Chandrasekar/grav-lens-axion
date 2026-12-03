"""
upper_limits.py  (double-lens codebase, revision 4)
===================================================

Upper limits on the MAGNITUDE of the differential rotation and their conversion into a
conditional anomaly-ratio bound with the assumptions kept explicit.

DEFINITION. A 95% upper limit on |Delta Theta| is the 95th percentile of the distribution of
|Delta Theta| itself, U_95 with P(|Delta Theta| <= U_95) = 0.95. The 97.5th percentile of the
signed distribution (the upper edge of a central 95% interval), used by Basu et al. (2021) and
Deshmukh et al. (2026) and in revisions 1-3 of this analysis, is not in general a 95% bound on
the magnitude: for a distribution centred near zero the two coincide, for a positive median the
signed edge is larger (conservative), and for a negative median it is smaller and the "bound"
covers less than 95% of the magnitude (e.g. the validated 2012 epoch).

CONVERSION. Delta Theta = n N_DW (alpha_EM/2)(E/N) + b + noise, with b the static achromatic
nuisances (A2 delay error, C2 microlensing, any other A-family term) that the estimator cannot
separate from the topological term (the degeneracy, slope 1.003). The bound
    |E/N| <= (U_95 + b_max) / (|n| N_DW alpha_EM/2)
holds only (i) if a string threads the loop (conditional), (ii) for |n| = 1, N_DW = 1, and (iii)
with b_max an upper bound on |b|. Revisions 1-3 quoted it with b_max = 0. Here every bound is
given for b_max = 0 and for the static floors, so the assumption is visible; for b_max of the
order of U_95 or larger the data give no anomaly-ratio bound.

USAGE
    from upper_limits import magnitude_limit, limit_table, en_bound
    magnitude_limit(samples)          -> dict with signed 97.5th percentile and |.| 95th
    en_bound(U95, b_max)              -> |E/N| bound (N_DW = 1, |n| = 1)

REQUIREMENTS
    numpy; b1152_data.py (CHI_QUANTUM_DEG). Runtime: negligible.
"""

from typing import Dict, Iterable
import numpy as np

from b1152_data import CHI_QUANTUM_DEG


def magnitude_limit(samples: np.ndarray, cl: float = 0.95) -> Dict[str, float]:
    x = np.asarray(samples, float)
    q = np.percentile(x, [2.5, 16.0, 50.0, 84.0, 97.5])
    return {"median": float(q[2]), "lo95": float(q[0]), "UL95_signed": float(q[4]),
            "half68": float(0.5 * (q[3] - q[1])),
            "abs_UL": float(np.percentile(np.abs(x), 100 * cl)),
            "coverage_of_signed_edge": float(np.mean(np.abs(x) <= q[4]))}


def en_bound(u95_deg: float, b_max_deg: float = 0.0, n_dw: int = 1, winding: int = 1) -> float:
    return float((u95_deg + b_max_deg) / (abs(winding) * n_dw * CHI_QUANTUM_DEG))


def limit_table(sets: Dict[str, np.ndarray], b_max_list: Iterable[float] = (0.0,)) -> list:
    rows = []
    for name, x in sets.items():
        m = magnitude_limit(x)
        r = {"dataset": name, **m}
        for b in b_max_list:
            r[f"EN_bound_b{b:g}"] = en_bound(m["abs_UL"], b)
        rows.append(r)
    return rows
