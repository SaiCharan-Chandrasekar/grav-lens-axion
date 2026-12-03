"""
quad_templates.py
=================

The geometry of the winding templates of a four-image lens, in the metric the
joint fit actually uses.

The achromatic contrast space
-----------------------------
Each image carries one achromatic offset x_i. A common offset added to all four
images is absorbed by the intrinsic source position angle, so only the three
contrasts orthogonal to the all-ones vector are observable. In that space the fit
defines a metric: for per-image Fisher weights W = diag(w_i),

    F = W - W 1 1^T W / (1^T W 1),                                          (1)

which is the Fisher matrix with the common mode profiled out. With the full fit
the per-image weights are replaced by the inverse of the covariance of the three
free offsets of model M2, lifted back to four dimensions,

    F = E^T C_3^{-1} E,      E x = (x_i - x_ref)_{i != ref},                (2)

which carries every degeneracy with rotation measure, Faraday dispersion,
chromatic source terms and the source position-angle knots. Equations (1) and (2)
agree when those degeneracies are negligible.

A winding template m is a 0/1 vector. With truth Delta_chi_topo * n, fitting a
single template m returns

    amplitude     Delta_chi_hat(m) = Delta_chi_topo * <m,n> / <m,m>,        (3)
    significance  Delta chi^2(m)   = Delta_chi_topo^2 * <m,n>^2 / <m,m>,     (4)

with <a,b> = a^T F b. The fraction of the injected Delta chi^2 that a wrong
template recovers is therefore exactly the squared correlation

    rho^2(m,n) = <m,n>^2 / (<m,m><n,n>).                                   (5)

Equal weights: a Hadamard structure
-----------------------------------
For equal weights the three Type 2 contrasts are the rows of a 4x4 Hadamard
matrix with the constant row removed. They are mutually orthogonal and span the
whole contrast space. The four Type 1 contrasts are the four body diagonals of the
cube those axes define, (+/-1, +/-1, +/-1)/2 in the Hadamard basis. Hence

    Type 2 vs Type 2 : rho = 0
    Type 1 vs Type 2 : |rho| = 1/sqrt(3), rho^2 = 1/3
    Type 1 vs Type 1 : rho = -1/3,        rho^2 = 1/9

and the amplitude leakages of Equation (3) are 2/3 (Type 2 truth into a Type 1
template), 1/2 (Type 1 truth into a Type 2 template) and -1/3 (Type 1 into Type 1).
Seven directions cannot be mutually orthogonal in three dimensions; the largest
orthogonal set of partitions is the Type 2 triple, and for any convex quad one
member of that triple is the geometrically vetoed partition.

Crofton measures
----------------
The probability that a randomly placed and oriented straight string separates the
images in a given way is proportional to the measure of lines realising that
partition. By Crofton's formula the measure of all lines meeting a convex set is
its perimeter, so the probability that a string produces any signal at all scales
with the perimeter of the convex hull of the image positions, and each partition
takes the share of that perimeter computed by `crofton_measures`.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from quad_model import canonical_partition


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------


def metric_from_weights(w: Sequence[float]) -> np.ndarray:
    """Equation (1): per-image Fisher weights with the common mode profiled out."""
    w = np.asarray(w, dtype=float)
    W = np.diag(w)
    one = np.ones(len(w))
    return W - np.outer(W @ one, W @ one) / (one @ W @ one)


def lift_matrix(n_img: int, i_ref: int) -> np.ndarray:
    """E of Equation (2): 4-vector of offsets -> offsets relative to the reference."""
    rows = []
    for i in range(n_img):
        if i == i_ref:
            continue
        r = np.zeros(n_img)
        r[i] = 1.0
        r[i_ref] = -1.0
        rows.append(r)
    return np.array(rows)


def metric_from_covariance(C3: np.ndarray, i_ref: int, n_img: int = 4) -> np.ndarray:
    """Equation (2): lift the M2 free-offset covariance to the 4-image metric."""
    E = lift_matrix(n_img, i_ref)
    return E.T @ np.linalg.inv(C3) @ E


def nuisance_covariance_3d(sigma_nuis_deg, n_img: int = 4, i_ref: int = 1) -> np.ndarray:
    """Covariance of independent per-image offsets, expressed as offsets relative
    to the reference image i_ref. sigma_nuis_deg is a scalar (equal rms in every
    image, giving sigma^2 (I + 1 1^T)) or an array of n_img per-image rms values,
    giving diag(sigma_i^2, i != ref) + sigma_ref^2 1 1^T."""
    k = n_img - 1
    s = np.broadcast_to(np.asarray(sigma_nuis_deg, float), (n_img,))
    others = np.array([s[i] for i in range(n_img) if i != i_ref])
    return np.diag(others ** 2) + s[i_ref] ** 2 * np.ones((k, k))


# ----------------------------------------------------------------------------
# template algebra, Equations (3) to (5)
# ----------------------------------------------------------------------------


def inner(a, b, F) -> float:
    return float(np.asarray(a, float) @ F @ np.asarray(b, float))


def correlation_matrix(templates: Sequence[Sequence[int]], F: np.ndarray) -> np.ndarray:
    T = np.asarray(templates, dtype=float)
    G = T @ F @ T.T
    d = np.sqrt(np.clip(np.diag(G), 1e-300, None))
    return G / np.outer(d, d)


def leakage_matrix(templates: Sequence[Sequence[int]], F: np.ndarray) -> np.ndarray:
    """K[m, n]: amplitude returned by template m when the truth is template n with
    unit amplitude (Equation 3). Rows are fitted templates, columns injected."""
    T = np.asarray(templates, dtype=float)
    G = T @ F @ T.T
    return G / np.diag(G)[:, None]


def dchi2_response(templates: Sequence[Sequence[int]], F: np.ndarray,
                   amplitude: float = 1.0) -> np.ndarray:
    """R[m, n]: Delta chi^2 of template m when the truth is template n (Equation 4)."""
    T = np.asarray(templates, dtype=float)
    G = T @ F @ T.T
    return amplitude ** 2 * G ** 2 / np.diag(G)[:, None]


def hadamard_contrasts(n_img: int = 4) -> np.ndarray:
    """The three non-constant rows of the 4x4 Sylvester-Hadamard matrix, in the
    image order (A, B, C, D). Row k is the contrast of Type 2 partition k."""
    H = np.array([[1, 1, 1, 1],
                  [1, -1, 1, -1],
                  [1, 1, -1, -1],
                  [1, -1, -1, 1]], dtype=float)
    return H[1:] / 2.0


def hadamard_coordinates(templates: Sequence[Sequence[int]], F: np.ndarray,
                         basis: np.ndarray) -> np.ndarray:
    """Coordinates of each centred template in an F-orthonormalised version of
    `basis` (Gram-Schmidt in the F metric)."""
    B = []
    for b in basis:
        v = np.asarray(b, float)
        for u in B:
            v = v - inner(v, u, F) * u
        nrm = np.sqrt(inner(v, v, F))
        B.append(v / nrm)
    B = np.array(B)
    T = np.asarray(templates, dtype=float)
    return np.array([[inner(t, u, F) for u in B] for t in T])


# ----------------------------------------------------------------------------
# Crofton measure of the lines realising each partition
# ----------------------------------------------------------------------------


def crofton_measures(positions: np.ndarray, n_theta: int = 20000) -> Dict[Tuple[int, ...], float]:
    """Measure of straight lines producing each canonical partition, arcsec.

    Lines are parametrised by the direction theta of their normal and the offset p
    along it; the invariant measure is dp dtheta with theta in [0, pi). For each
    theta the projections of the images onto the normal are sorted, and every gap
    between consecutive projections is a range of offsets producing one partition.
    The total over all non-trivial partitions equals the perimeter of the convex
    hull, which is Crofton's formula and is checked by `hull_perimeter`.
    """
    pos = np.asarray(positions, float)
    n = len(pos)
    theta = (np.arange(n_theta) + 0.5) * np.pi / n_theta
    dtheta = np.pi / n_theta
    out: Dict[Tuple[int, ...], float] = {}
    for th in theta:
        nh = np.array([np.cos(th), np.sin(th)])
        proj = pos @ nh
        order = np.argsort(proj)
        for k in range(1, n):
            gap = proj[order[k]] - proj[order[k - 1]]
            lab = np.zeros(n, dtype=int)
            lab[order[k:]] = 1
            can = canonical_partition(lab)
            out[can] = out.get(can, 0.0) + gap * dtheta
    return out


def hull_perimeter(positions: np.ndarray) -> float:
    pos = np.asarray(positions, float)
    c = pos.mean(axis=0)
    order = np.argsort(np.arctan2(pos[:, 1] - c[1], pos[:, 0] - c[0]))
    P = pos[order]
    return float(np.sum(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1)))


# ----------------------------------------------------------------------------
# string-crossing probability, Agrawal, Hook & Huang Eq. (6.2) generalised
# ----------------------------------------------------------------------------


import _unified_path                                    # noqa: F401,E402
from unified_constants import pair_crossing_probability        # noqa: E402  AHH Eq. (6.2)


def quad_crossing_probability(positions: np.ndarray, xi: float) -> float:
    """Generalisation to four images.

    For two images the lines that separate them are the lines meeting the segment
    between them, of Crofton measure 2 * beta. For four images in convex position
    every line meeting the hull separates them, of measure equal to the hull
    perimeter. So the quad behaves as a pair of effective separation

        beta_eff = perimeter / 2,

    and p_quad = p_pair(beta_eff).
    """
    return pair_crossing_probability(0.5 * hull_perimeter(positions), xi)
