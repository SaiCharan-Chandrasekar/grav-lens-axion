"""
quad_model.py
=============

Forward model for the joint four-image Stokes-QU fit, and the geometric
topological template.

Physical model
--------------
For image i, epoch e, channel c the observed complex linear polarisation is

    P_i(nu, t) = sum_k  mu_{i,k}(t) * S_k(nu) * p_k
                        * exp[ 2i ( chi_k(nu) + r_src * (t - t_i - t_ref) ) ]
                 * exp[ 2i ( RM_i * lam^2 + dchi_topo_i ) ]
                 * exp[ -2 * sigma_RM_i^2 * lam^4 ]

with Q_i = Re P_i and U_i = Im P_i.

Term by term:

* the sum over k is the multi-component synchrotron source (core + knot). Each
  component has its own intrinsic position angle chi_k and its own spectrum.
  Microlensing enters as the per-image, time-dependent weights mu_{i,k}: this is
  nuisance N2, and it is the reason the fit must be done in Q,U rather than in
  the position angle -- the arg() of a sum of components is not the sum of the
  args, and the resulting bias looks achromatic.
* r_src is the intrinsic source position-angle drift rate. t_i is the arrival
  delay of image i. An error dt_i in the assumed delay therefore produces an
  achromatic per-image offset ~ r_src * dt_i: this is nuisance N3, and it is
  exactly degenerate with the topological term at a single epoch.
* RM_i * lam^2 is the differential Faraday screen of the lens-galaxy ISM
  (contaminant C4), and sigma_RM_i is external Faraday dispersion (Burn 1966),
  which depolarises as exp(-2 sigma_RM^2 lam^4) and is the leading form of
  Faraday complexity.
* dchi_topo_i is the achromatic topological term.

Topological template
--------------------
The string is a one-dimensional object; its projection on the sky through the
lens plane is a line. The axion field winds by 2 pi around it, so two photon
paths that pass on opposite sides of that line differ in winding number by one.
Writing the line as

    x * cos(phi_str) + y * sin(phi_str) = b_str,

the winding label of image i is the Heaviside step

    n_i = Theta( x_i cos phi_str + y_i sin phi_str - b_str )   in {0, 1},

and

    dchi_topo_i = q * n_i,        q = A * alpha_EM / 2,

with A the 't Hooft electromagnetic anomaly coefficient. The amplitude q is a
rational multiple of alpha_EM and is frequency-independent; the pattern {n_i} is
fixed by geometry.

This is the whole point of using a quad. A straight line cannot realise every
partition of four points: for four points in general position, 14 of the 16
sign assignments are linearly separable and 2 are not. Modulo the overall label
flip n -> 1 - n (which is absorbed into the intrinsic source angle), that leaves
6 distinguishable non-trivial patterns out of 7 conceivable ones. A per-image
achromatic nuisance has no such restriction, so the recovered pattern is itself
a discriminant.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

import _unified_path                                    # noqa: F401
from unified_constants import C_M_S, DEG, CHI_QUANTUM_DEG   # quantum = 0.2090538 deg


def lambda_squared_m2(nu_GHz: np.ndarray) -> np.ndarray:
    """lambda^2 in m^2 for frequencies given in GHz."""
    return (C_M_S / (np.asarray(nu_GHz, dtype=float) * 1.0e9)) ** 2


# ----------------------------------------------------------------------------
# Geometric template
# ----------------------------------------------------------------------------


def winding_labels(positions: np.ndarray, phi_str_rad: float, b_str_arcsec: float) -> np.ndarray:
    """n_i in {0, 1} for a string line with normal angle phi_str and offset b_str."""
    n_hat = np.array([np.cos(phi_str_rad), np.sin(phi_str_rad)])
    return (positions @ n_hat - b_str_arcsec > 0).astype(int)


def is_linearly_separable(positions: np.ndarray, labels: Sequence[int]) -> bool:
    """Can a straight line put the labelled points on opposite sides?

    Solved as a feasibility LP with a unit margin:
        s_i * (w . x_i - b) >= 1,   s_i = +/-1.
    Feasibility is scale-invariant, so the unit margin costs no generality.
    """
    lab = np.asarray(labels)
    if len(set(lab.tolist())) == 1:
        return True                       # trivial partition, always realisable
    s = np.where(lab > 0, 1.0, -1.0)
    # variables: w_x, w_y, b   ->  -s_i * (w . x_i - b) <= -1
    A_ub = np.column_stack([-s[:, None] * positions, s])
    b_ub = -np.ones(len(lab))
    res = linprog(c=np.zeros(3), A_ub=A_ub, b_ub=b_ub,
                  bounds=[(None, None)] * 3, method="highs")
    return bool(res.status == 0)


def enumerate_partitions(positions: np.ndarray) -> List[Tuple[Tuple[int, ...], bool]]:
    """All 2^n label vectors with a flag for linear separability.

    Canonicalised by forcing n_0 = 0, because n -> 1 - n is absorbed into the
    intrinsic source position angle and is not observable.
    """
    n_img = len(positions)
    out = []
    for lab in product([0, 1], repeat=n_img):
        if lab[0] != 0:
            continue
        out.append((lab, is_linearly_separable(positions, lab)))
    return out


def separable_partitions(positions: np.ndarray, include_null: bool = False):
    """Canonical, linearly separable label vectors (optionally including the
    trivial all-zero one, which is the null hypothesis)."""
    labs = [lab for lab, ok in enumerate_partitions(positions) if ok]
    if not include_null:
        labs = [lab for lab in labs if any(lab)]
    return labs


def string_line_for_partition(positions: np.ndarray, labels: Sequence[int],
                              n_theta: int = 7200) -> Optional[Tuple[float, float]]:
    """(phi_str_rad, b_str_arcsec) of the Euclidean maximum-margin separating line,
    or None if the partition is not realisable. Used only for plotting.

    Exact for a handful of points: scan the normal direction, and for each direction
    the margin is the gap between the two groups' projections; take the direction
    with the largest gap and put the line at its midpoint."""
    lab = np.asarray(labels)
    if len(set(lab.tolist())) == 1 or not is_linearly_separable(positions, lab):
        return None
    best = (-np.inf, None, None)
    for th in np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False):
        nh = np.array([np.cos(th), np.sin(th)])
        pr = positions @ nh
        gap = pr[lab == 1].min() - pr[lab == 0].max()
        if gap > best[0]:
            best = (gap, th, 0.5 * (pr[lab == 1].min() + pr[lab == 0].max()))
    return float(best[1]), float(best[2])


# ----------------------------------------------------------------------------
# Source and per-image models
# ----------------------------------------------------------------------------


@dataclass
class SourceComponent:
    """One synchrotron component of the background quasar."""

    label: str
    flux_frac: float                 # fraction of Stokes I at nu_ref
    spectral_index: float            # S ~ nu^alpha
    pol_fraction: float              # p_k, fractional linear polarisation
    chi_0_deg: float                 # intrinsic position angle at nu_ref, t_ref
    RM_intrinsic_rad_m2: float = 0.0  # source-frame Faraday screen, common to all images
    opacity_slope_deg: float = 0.0   # d chi_k / d ln(nu), opacity-driven PA run


@dataclass
class ImageState:
    """Everything the forward model needs about one lensed image."""

    name: str
    position_arcsec: np.ndarray
    delay_days: float                # true arrival delay relative to reference
    delay_err_days: float
    magnification: float             # macro magnification of Stokes I
    RM_rad_m2: float                 # differential lens-ISM screen
    sigma_RM_rad_m2: float           # external Faraday dispersion (Burn)
    micro_weights: np.ndarray        # mu_{i,k}, one per source component
    winding: int = 0                 # n_i


def complex_polarisation(nu_GHz: np.ndarray,
                         img: ImageState,
                         components: Sequence[SourceComponent],
                         dchi_topo_deg: float,
                         chi_drift_deg: float = 0.0,
                         nu_ref_GHz: float = 8.46) -> np.ndarray:
    """Complex polarised flux density P = Q + iU of one image, in mJy.

    `chi_drift_deg` is the intrinsic source position-angle drift already
    evaluated at the intrinsic emission epoch tau = t_obs - t_delay. Keeping the
    drift outside this function is what lets the caller inject nuisance N3: the
    truth is evaluated at the true tau, while the fitter evaluates its source
    model at the assumed tau.
    """
    nu = np.asarray(nu_GHz, dtype=float)
    lam2 = lambda_squared_m2(nu)

    P = np.zeros_like(nu, dtype=complex)
    for k, comp in enumerate(components):
        S_k = comp.flux_frac * (nu / nu_ref_GHz) ** comp.spectral_index
        mu_k = img.micro_weights[k]
        chi_k = (comp.chi_0_deg
                 + chi_drift_deg
                 + comp.opacity_slope_deg * np.log(nu / nu_ref_GHz)
                 + comp.RM_intrinsic_rad_m2 * lam2 * DEG)
        P += mu_k * S_k * comp.pol_fraction * np.exp(2j * chi_k / DEG)

    # image-specific propagation: lens-ISM Faraday screen + depolarisation
    P *= np.exp(2j * (img.RM_rad_m2 * lam2 + dchi_topo_deg * img.winding / DEG))
    P *= np.exp(-2.0 * img.sigma_RM_rad_m2 ** 2 * lam2 ** 2)

    return img.magnification * P


def position_angle_deg(P: np.ndarray) -> np.ndarray:
    """chi = 0.5 * atan2(U, Q), in degrees, wrapped to (-90, 90]."""
    return 0.5 * np.arctan2(P.imag, P.real) * DEG


def wrap_pa_deg(x: np.ndarray) -> np.ndarray:
    """Wrap a position-angle difference into (-90, 90]."""
    return (np.asarray(x) + 90.0) % 180.0 - 90.0


if __name__ == "__main__":
    from quad_systems import get_system, TARGET

    sysq = get_system(TARGET)
    pos = sysq.positions()
    parts = enumerate_partitions(pos)
    n_sep = sum(ok for _, ok in parts)
    print(f"{sysq.name}: {n_sep}/{len(parts)} canonical partitions are linearly separable")
    for lab, ok in parts:
        tag = "separable" if ok else "FORBIDDEN"
        print("  ", dict(zip(sysq.image_names(), lab)), tag)
    print(f"\nsignal quantum q = A*alpha_EM/2 = {CHI_QUANTUM_DEG:.4f} deg per unit A")


# ----------------------------------------------------------------------------
# Classification of the admissible winding patterns
# ----------------------------------------------------------------------------
#
# A winding pattern is a partition of the images into two groups, not a labelled
# assignment: n -> 1 - n is absorbed into the intrinsic source position angle and
# simultaneously flips the sign of Delta chi_topo, so the two complements are the
# same hypothesis. Patterns are therefore reported through the representative with
# the fewer ones, ties broken by requiring n_A = 0.
#
# For four images the partitions fall into three types:
#
#   Type 0   no string crosses the configuration                       1 partition
#   Type 1   the string separates one image from the other three       4 partitions
#   Type 2   the string separates two images from the other two        3 partitions
#
# Cover's function-counting theorem gives 2 * sum_{k=0}^{2} C(3,k) = 14 linearly
# separable dichotomies out of 16 for four points in general position, that is
# exactly 7 admissible partitions out of 8. Precisely one partition is vetoed.
# Which one depends on the configuration:
#
#   four points in convex position  ->  the vetoed partition is the Type 2 split
#                                       that pairs the two diagonals of the hull
#   one point inside the hull of the other three -> the vetoed partition is the
#                                       Type 1 split that isolates the interior point
#
# It is not possible for two Type 2 partitions to be vetoed at once. Any taxonomy
# that vetoes more than one partition is over-counting.

TYPE_NAMES = {0: "Type 0: no string crossing",
              1: "Type 1: one image separated from three",
              2: "Type 2: two images separated from two"}


def canonical_partition(labels: Sequence[int]) -> Tuple[int, ...]:
    """Representative of the partition: fewer ones, ties broken by n_0 = 0."""
    lab = tuple(int(x) for x in labels)
    comp = tuple(1 - x for x in lab)
    if sum(comp) < sum(lab):
        return comp
    if sum(comp) == sum(lab) and lab[0] == 1:
        return comp
    return lab


def partition_type(labels: Sequence[int]) -> int:
    """0, 1 or 2 according to the size of the smaller group."""
    return int(min(sum(labels), len(labels) - sum(labels)))


def partition_catalogue(positions: np.ndarray, image_names: Sequence[str]) -> List[dict]:
    """Every distinct partition of the images, with its type and admissibility."""
    seen, out = set(), []
    for lab in product([0, 1], repeat=len(positions)):
        can = canonical_partition(lab)
        if can in seen:
            continue
        seen.add(can)
        g0 = "".join(image_names[i] for i in range(len(can)) if can[i] == 0)
        g1 = "".join(image_names[i] for i in range(len(can)) if can[i] == 1)
        out.append({"winding": can,
                    "bits": "".join(str(x) for x in can),
                    "type": partition_type(can),
                    "groups": (g0, g1),
                    "label": f"{{{g0 or '-'}}}|{{{g1 or '-'}}}",
                    "admissible": is_linearly_separable(positions, can)})
    out.sort(key=lambda r: (r["type"], not r["admissible"], r["bits"]))
    return out
