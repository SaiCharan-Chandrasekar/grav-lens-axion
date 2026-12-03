"""
quant_geometry.py
=================

Winding-pattern classification and geometric veto for an n-image lens, for the quantization
test of the second analysis (figures 11-15).

USAGE
    from quant_geometry import CONFIGS, pattern_table
    tab = pattern_table(CONFIGS["cross"])
    tab["masks"]    (K, n) bool   admissible bipartitions (side "1" of each cut)
    tab["weights"]  (K,)          Crofton probability of each cut, given the string crosses
    tab["f1"]                     probability that the string isolates a single image
    tab["hull"]                   which images are on the convex hull

REQUIREMENTS
    numpy only.

PHYSICS
-------
A single straight string crossing the lens plane is a line. It assigns each image a binary
winding label, w_i = 0 or 1, according to the side its light path passes. Two consequences:

1. GEOMETRIC VETO (Cover's function-counting theorem). Only LINEARLY SEPARABLE bipartitions
   of the image positions can be produced by one line. For N points in general position in
   the plane, the number of linearly separable dichotomies is C(N, 3) = N^2 - N + 2 (Cover
   1965), i.e. N(N-1)/2 nontrivial unordered bipartitions out of 2^(N-1) - 1. A quad has 6 of
   7: the two "diagonal" pairs of a convex quad cannot be separated by one line. An image
   strictly inside the convex hull (for example a central fifth image) can never be isolated.

2. CROFTON WEIGHTS. A string through the loop is a random line; the probability of each cut is
   the measure of lines producing it. In (angle phi, offset p) coordinates the measure is
   dphi dp, and for each phi the lines with p between consecutive image projections produce
   the same cut. Summing the gaps over phi gives each cut's weight; the total equals the
   perimeter of the convex hull (Cauchy-Crofton), which this module checks.

Validated in __main__: the number of cuts with nonzero weight equals N(N-1)/2 for every
configuration, and the total Crofton measure equals the hull perimeter to < 1e-3.
"""

from typing import Dict
import numpy as np


def _ring(n, r=1.0, phase=0.0):
    a = np.radians(phase) + 2 * np.pi * np.arange(n) / n
    return np.c_[r * np.cos(a), r * np.sin(a)]


def _polar(angles_deg, radii):
    a = np.radians(np.asarray(angles_deg, float))
    r = np.asarray(radii, float)
    return np.c_[r * np.cos(a), r * np.sin(a)]


# Representative image configurations (units of the Einstein radius). The three quad types are
# the standard caustic classes: cross (source near the centre), fold (two images merging at a
# fold), cusp (three images near a cusp). Rings and ring-plus-centre are idealised n-image
# systems; odd image counts arise physically with a demagnified central image.
CONFIGS: Dict[str, np.ndarray] = {
    "cross": _polar([0, 90, 180, 270], [1.05, 0.95, 1.05, 0.95]),
    "fold": _polar([0, 105, 140, 255], [1.10, 1.00, 1.00, 0.85]),
    "cusp": _polar([75, 95, 115, 270], [1.00, 1.05, 1.00, 0.70]),
    "double_center": np.r_[_polar([0, 180], [1.2, 0.8]), [[0.02, 0.01]]],
}
for _n in range(3, 13):
    CONFIGS[f"ring{_n}"] = _ring(_n, phase=7.0)
for _n in range(3, 13, 2):
    CONFIGS[f"ring{_n - 1}+center"] = np.r_[_ring(_n - 1, phase=7.0), [[0.03, 0.02]]]


def _hull_mask(pts):
    """Images on the convex hull (monotone chain)."""
    idx = np.lexsort((pts[:, 1], pts[:, 0]))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for i in idx:
        while len(lower) >= 2 and cross(pts[lower[-2]], pts[lower[-1]], pts[i]) <= 0:
            lower.pop()
        lower.append(i)
    for i in idx[::-1]:
        while len(upper) >= 2 and cross(pts[upper[-2]], pts[upper[-1]], pts[i]) <= 0:
            upper.pop()
        upper.append(i)
    hull = np.zeros(len(pts), bool)
    hull[lower[:-1] + upper[:-1]] = True
    order = lower[:-1] + upper[:-1]
    per = sum(np.linalg.norm(pts[order[k]] - pts[order[(k + 1) % len(order)]])
              for k in range(len(order)))
    return hull, per


def pattern_table(pts: np.ndarray, n_phi: int = 7200) -> Dict:
    pts = np.asarray(pts, float)
    n = len(pts)
    phis = (np.arange(n_phi) + 0.5) * np.pi / n_phi
    dphi = np.pi / n_phi
    acc: Dict[tuple, float] = {}
    for phi in phis:
        t = pts @ np.array([np.cos(phi), np.sin(phi)])
        order = np.argsort(t)
        ts = t[order]
        for k in range(1, n):
            gap = ts[k] - ts[k - 1]
            if gap <= 0:
                continue
            m = np.zeros(n, bool)
            m[order[:k]] = True
            if m[0]:                       # canonical form: image 0 on side "0"
                m = ~m
            key = tuple(m)
            acc[key] = acc.get(key, 0.0) + gap * dphi
    keys = list(acc)
    masks = np.array(keys, bool)
    w = np.array([acc[k] for k in keys])
    total = w.sum()
    hull, perimeter = _hull_mask(pts)
    sizes = masks.sum(1)
    single = (sizes == 1) | (sizes == n - 1)
    return {"n": n, "masks": masks, "weights": w / total, "total_measure": total,
            "perimeter": perimeter, "n_admissible": len(keys),
            "n_cover": n * (n - 1) // 2, "n_all": 2 ** (n - 1) - 1,
            "single": single, "f1": float((w[single]).sum() / total),
            "hull": hull, "h": float(hull.mean())}


def outlier_ceiling_geo(tab: Dict) -> float:
    """
    Best single-system AUC against signal-mimicking single-image outliers, for the better of
    the two geometry-aware statistics:

      balanced (single-image cuts dropped): strings with balanced cuts fit, while strings that
        isolate one image and ALL outliers (hull or interior) cost ~x^2/2 and tie:
            AUC = 1 - f1/2
      unrestricted (all admissible cuts): every string and every HULL outlier fits perfectly;
        an INTERIOR outlier cannot be isolated by a line and is rejected:
            AUC = 1 - h/2

    so AUC_max = max(1 - f1/2, 1 - h/2), with f1 the Crofton weight of single-image cuts and h
    the fraction of images on the hull. (An earlier draft of this function used 1 - h f1/2,
    which overstates the gain from an interior image; caught by Monte Carlo.)
    """
    return max(1.0 - 0.5 * tab["f1"], 1.0 - 0.5 * tab["h"])


if __name__ == "__main__":
    print("COVER COUNT AND CROFTON CHECK")
    print(f"{'config':16s} {'n':>3s} {'admissible':>10s} {'N(N-1)/2':>9s} {'all':>5s} "
          f"{'measure/perimeter':>18s} {'f1':>6s} {'h':>5s} {'ceiling':>8s}")
    for name, pts in CONFIGS.items():
        t = pattern_table(pts, n_phi=3600)
        print(f"{name:16s} {t['n']:3d} {t['n_admissible']:10d} {t['n_cover']:9d} {t['n_all']:5d} "
              f"{t['total_measure']/t['perimeter']:18.5f} {t['f1']:6.3f} {t['h']:5.2f} "
              f"{outlier_ceiling_geo(t):8.3f}")
