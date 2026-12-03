"""
microlensing_rayshoot.py
========================

Inverse ray-shooting magnification maps for the two images of CLASS B1152+199, used to
(1) validate the magnification-fluctuation scaling with source size, and (2) compute the
polarization-angle fluctuation produced by microlensing for a range of polarized-source
sizes and internal structures. No single microlensing value is adopted: the output is a
range.

USAGE
    from microlensing_rayshoot import build_maps, analyse, IMAGES
    python microlensing_rayshoot.py              build/load maps (caches/B1152+199/) and print tables
    python microlensing_rayshoot.py --recompute  rebuild the maps

REQUIREMENTS
    numpy, scipy, numba (parallel); b1152_data.py, microlensing.py (Einstein radius, sizes).

RUNTIME AND HARDWARE
    36 maps (2 images x [2 stellar fractions x 4 star-field realizations + no-star control]
    x fine/coarse), 640 x 640 pixels each, 3e7-1.3e8 rays per map: about 10 min in total on
    2 cores (numba parallel), ~1.5 GB RAM. Maps are cached (caches/B1152+199/microlensing_maps.npz,
    15 MB compressed); the analysis from the cache takes ~10 min on 2 cores.

METHOD
------
Lens equation in units of the stellar Einstein radius theta_E (M = 0.3 M_sun), with
convergence kappa = kappa_star + kappa_s and external shear gamma along x1:
    y1 = (1 - kappa_s - gamma) x1 - alpha1,     y2 = (1 - kappa_s + gamma) x2 - alpha2,
    alpha = conj( sum_i 1 / (z - z_i) ),        z = x1 + i x2,
with N_star = kappa_star R_star^2 point masses uniformly inside a circle of radius R_star that
contains the shooting region plus a margin (Kayser, Refsdal & Stabell 1986; Wambsganss 1990).
Macro-model at the images (singular isothermal sphere, kappa = gamma): image A
kappa = gamma = 0.337 (mu = 3.07), image B kappa = gamma = 0.97 (mu = -1.06); stellar
fractions f_star = kappa_star / kappa = 0.3 and 1.
Rays: a regular sub-grid in cells of side 2 theta_E. Deflection = exact sum over stars within
3 cells, plus a 10th-order Taylor expansion of the far-field sum about the cell centre (the
complex-analytic form makes this exact to (|w| / d)^11 <= 3e-6). Rays are deposited on a
source-plane pixel grid; the map is normalized to its macro-model mean, so <M> = 1.

Fine maps: pixel 0.05 R_E, 32 R_E wide (sources R <= 4 R_E).
Coarse maps: pixel 0.25 R_E, 160 R_E wide (sources R >= 2 R_E; overlap checks consistency).
R_E here is the source-plane Einstein radius (0.00828 pc).

Source models (uniform disc of radius R; polarized intensity P = p exp 2i chi):
    uniform   constant chi                              -> magnification fluctuation only
    gradient  chi linear across the disc, 13 deg end to end (ASSUMED internal lever)
    two-zone  core (r < R/sqrt2) and ring with equal polarized flux, chi differing by the
              Mao+17 component difference of the image (70 deg A, 50 deg B): a blended
              two-Faraday-component source, relevant only to a single net-angle fit
    cellular  N_cell cells with independent random chi and p_cell = 0.7, N_cell =
              (0.7 / p_obs)^2 (~600 for A, ~2600 for B), so that the observed fractional
              polarization is reproduced (tangled field; e.g. Burn 1966, Gabuzda+ 2004)
For each model the observed angle at source position y is
    chi_obs(y) = (1/2) arg[ (M * K_Q)(y) + i (M * K_U)(y) ]
and the nuisance is the circular scatter of chi_obs - chi_intrinsic over positions.
"""

import os
import sys
import time
from typing import Dict
import numpy as np
from numba import njit, prange

import _unified_path                                             # noqa: F401
from paths import CACHE_B1152

CACHE = os.path.join(CACHE_B1152, "microlensing_maps.npz")         # not shipped; rebuilt on first use
CACHE_STATS = os.path.join(CACHE_B1152, "microlensing_stats.json")

IMAGES = {"A": {"kappa": 0.337, "gamma": 0.337}, "B": {"kappa": 0.97, "gamma": 0.97}}
F_STAR = (0.3, 1.0)
F_STAR_ALL = (0.0, 0.3, 1.0)        # 0.0: no-star control (ray-sampling floor)
N_REAL = 4                          # independent star fields per (image, f_star, map)
SHIFTS_RE = (0.05, 0.25, 0.74)      # source displacements [R_E]: 80 d bound (0.016 R_E is
                                    # below one fine pixel), and 10 yr at 600 km/s (0.74 R_E)
MAPS = {"fine": {"pix": 0.05, "npix": 640, "rays_per_pix": 120.0},
        "coarse": {"pix": 0.25, "npix": 640, "rays_per_pix": 60.0}}
CELL = 2.0          # theta_E
NEAR = 3            # cells
KORD = 10           # Taylor order of the far field
MARGIN = 10.0       # theta_E, shooting margin around the macro-inverse of the map


# ---------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------
@njit(cache=True)
def _bin_stars(sx, sy, x0, y0, nbx, nby):
    """Linked list of stars per bin (bins of side CELL from (x0, y0))."""
    head = -np.ones(nbx * nby, np.int64)
    nxt = -np.ones(sx.size, np.int64)
    for i in range(sx.size):
        bx = int((sx[i] - x0) // CELL); by = int((sy[i] - y0) // CELL)
        if 0 <= bx < nbx and 0 <= by < nby:
            b = bx * nby + by
            nxt[i] = head[b]; head[b] = i
    return head, nxt


@njit(parallel=True, cache=True)
def _far_coeffs(sx, sy, x0, y0, nbx, nby, c0x, c0y, ncx, ncy):
    """Taylor coefficients a_k of S(c + w) = sum_i 1/(c + w - z_i), far stars only."""
    a = np.zeros((ncx * ncy, KORD + 1), np.complex128)
    for cidx in prange(ncx * ncy):
        cx = cidx // ncy; cy = cidx % ncy
        c = complex(x0 + (c0x + cx + 0.5) * CELL, y0 + (c0y + cy + 0.5) * CELL)
        bcx = c0x + cx; bcy = c0y + cy
        for i in range(sx.size):
            bx = int((sx[i] - x0) // CELL); by = int((sy[i] - y0) // CELL)
            if abs(bx - bcx) <= NEAR and abs(by - bcy) <= NEAR:
                continue
            d = 1.0 / (c - complex(sx[i], sy[i]))
            t = d
            for k in range(KORD + 1):
                a[cidx, k] += t
                t = -t * d
    return a


@njit(parallel=True, cache=True)
def _shoot(sx, sy, head, nxt, x0, y0, nbx, nby, c0x, c0y, ncx, ncy, a, nsub, off1, off2,
           k_s, gam, ymin1, ymin2, pix, npx, npy):
    counts = np.zeros((ncx, npx, npy), np.float32)        # per-row buffers (thread-safe)
    h = CELL / nsub
    m1 = 1.0 - k_s - gam; m2 = 1.0 - k_s + gam
    for cx in prange(ncx):
        for cy in range(ncy):
            cidx = cx * ncy + cy
            bcx = c0x + cx; bcy = c0y + cy
            cxr = x0 + (bcx + 0.5) * CELL; cyr = y0 + (bcy + 0.5) * CELL
            for i in range(nsub):
                for j in range(nsub):
                    x1 = x0 + bcx * CELL + (i + off1) * h
                    x2 = y0 + bcy * CELL + (j + off2) * h
                    w = complex(x1 - cxr, x2 - cyr)
                    s = a[cidx, KORD]
                    for k in range(KORD - 1, -1, -1):
                        s = s * w + a[cidx, k]
                    for bx in range(max(bcx - NEAR, 0), min(bcx + NEAR + 1, nbx)):
                        for by in range(max(bcy - NEAR, 0), min(bcy + NEAR + 1, nby)):
                            st = head[bx * nby + by]
                            while st >= 0:
                                dx = x1 - sx[st]; dy = x2 - sy[st]
                                r2 = dx * dx + dy * dy
                                s += complex(dx, -dy) / r2      # 1/(z - z_i)
                                st = nxt[st]
                    y1 = m1 * x1 - s.real
                    y2 = m2 * x2 + s.imag                       # alpha = conj(S)
                    p1 = int(np.floor((y1 - ymin1) / pix)); p2 = int(np.floor((y2 - ymin2) / pix))
                    if 0 <= p1 < npx and 0 <= p2 < npy:
                        counts[cx, p1, p2] += 1.0
    out = np.zeros((npx, npy), np.float64)
    for cx in range(ncx):
        out += counts[cx]
    return out


def build_map(image: str, f_star: float, kind: str, seed: int = 0) -> np.ndarray:
    """Normalized magnification map (mean 1 for the macro model); source plane, R_E units."""
    kap, gam = IMAGES[image]["kappa"], IMAGES[image]["gamma"]
    k_star = f_star * kap; k_s = kap - k_star
    det = (1 - kap) ** 2 - gam ** 2
    lam1, lam2 = abs(1 - kap - gam), abs(1 - kap + gam)
    mp = MAPS[kind]; pix, npx = mp["pix"], mp["npix"]
    half = 0.5 * pix * npx
    # shooting box: macro-inverse of the map plus margin, in cells
    bx1 = half / lam1 + MARGIN; bx2 = half / lam2 + MARGIN
    ncx = int(np.ceil(2 * bx1 / CELL)); ncy = int(np.ceil(2 * bx2 / CELL))
    r_star = 0.5 * np.hypot(ncx * CELL, ncy * CELL) + 3 * NEAR * CELL
    rng = np.random.default_rng(seed)
    n_star = rng.poisson(k_star * r_star ** 2)
    r = r_star * np.sqrt(rng.uniform(size=n_star)); ph = rng.uniform(0, 2 * np.pi, n_star)
    sx, sy = r * np.cos(ph), r * np.sin(ph)
    x0 = y0 = -r_star - CELL
    nbx = nby = int(np.ceil(2 * (r_star + CELL) / CELL)) + 1
    head, nxt = _bin_stars(sx, sy, x0, y0, nbx, nby)
    c0x = int((-ncx * CELL / 2 - x0) // CELL); c0y = int((-ncy * CELL / 2 - y0) // CELL)
    rho = mp["rays_per_pix"] * abs(det) / pix ** 2               # rays per theta_E^2
    nsub = int(np.ceil(np.sqrt(rho) * CELL))
    t0 = time.time()
    a = _far_coeffs(sx, sy, x0, y0, nbx, nby, c0x, c0y, ncx, ncy)
    t1 = time.time()
    cnt = _shoot(sx, sy, head, nxt, x0, y0, nbx, nby, c0x, c0y, ncx, ncy, a, nsub,
                 float(rng.uniform()), float(rng.uniform()), k_s, gam, -half, -half, pix, npx, npx)
    t2 = time.time()
    rho_eff = (nsub / CELL) ** 2
    m = cnt * abs(det) / (rho_eff * pix ** 2)
    print(f"   map {image} f*={f_star} {kind}: N_star {n_star}, cells {ncx}x{ncy}, nsub {nsub}, "
          f"rays {ncx * ncy * nsub ** 2:.2e}, far {t1 - t0:.0f} s, shoot {t2 - t1:.0f} s, "
          f"interior mean {m[npx // 8:-npx // 8, npx // 8:-npx // 8].mean():.3f}")
    return m.astype(np.float32)


def build_maps(recompute: bool = False) -> Dict[str, np.ndarray]:
    if os.path.exists(CACHE) and not recompute:
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    maps = {}
    for img in IMAGES:
        for fs in F_STAR_ALL:
            for kind in MAPS:
                for r in range(1 if fs == 0.0 else N_REAL):
                    maps[f"{img}_{fs}_{kind}_{r}"] = build_map(
                        img, fs, kind, seed=1000 * (ord(img) - 64) + int(10 * fs)
                        + (0 if kind == "fine" else 7) + 101 * r)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **maps)
    return maps


# ---------------------------------------------------------------------------------------
# Source models and analysis
# ---------------------------------------------------------------------------------------
P_OBS = {"A": 0.0285, "B": 0.0137}            # Mao+17 fractional polarization (b1152_data)
DCHI_TWO = {"A": 70.0, "B": 50.0}             # Mao+17 component PA differences
GRAD_DEG = 13.0                               # ASSUMED internal lever, end to end


def kernels(r_src: float, pix: float, model: str, image: str, rng) -> Dict[str, np.ndarray]:
    n = int(np.ceil(r_src / pix)) + 1
    g = (np.arange(-n, n + 1)) * pix
    y1, y2 = np.meshgrid(g, g, indexing="ij")
    rr = np.hypot(y1, y2)
    disc = (rr <= r_src).astype(float)
    if model == "uniform":
        chi = np.zeros_like(rr); p = disc
    elif model == "gradient":
        chi = np.radians(0.5 * GRAD_DEG) * y1 / r_src; p = disc
    elif model == "two-zone":
        chi = np.where(rr < r_src / np.sqrt(2), 0.0, np.radians(DCHI_TWO[image])); p = disc
    elif model == "cellular":
        n_cell = (0.7 / P_OBS[image]) ** 2
        ell = r_src * np.sqrt(np.pi / n_cell)
        ci = np.floor((y1 + r_src) / ell).astype(int); cj = np.floor((y2 + r_src) / ell).astype(int)
        m = int(ci.max()) + 2
        phases = rng.uniform(0, np.pi, (m, m))
        chi = phases[ci, cj]; p = 0.7 * disc
    else:
        raise ValueError(model)
    return {"I": disc, "Q": p * np.cos(2 * chi), "U": p * np.sin(2 * chi)}


def _fftconv(m, k):
    from scipy.signal import fftconvolve
    return fftconvolve(m, k, mode="same")


MODELS = ("uniform", "gradient", "two-zone", "cellular")


def analyse_map(m: np.ndarray, pix: float, r_src: float, image: str, model: str,
                shifts_re=SHIFTS_RE, n_struct: int = 2, seed: int = 5) -> Dict:
    """sigma_mu/mu, circular scatter of delta chi, and its correlation after a shift."""
    rng = np.random.default_rng(seed)
    npx = m.shape[0]
    edge = int(np.ceil((r_src + 2.0) / pix)) + 2
    sl = slice(edge, npx - edge)
    out = {"r_src": r_src, "model": model}
    I = _fftconv(m, kernels(r_src, pix, "uniform", image, rng)["I"])
    Ii = I[sl, sl]
    out["sigma_mu"] = float(np.std(Ii) / np.mean(Ii))
    out["n_indep"] = float(((npx - 2 * edge) * pix / (2 * r_src)) ** 2)
    if model == "uniform":
        return out
    dchis, corr = [], {s: [] for s in shifts_re}
    for _ in range(n_struct if model == "cellular" else 1):
        K = kernels(r_src, pix, model, image, rng)
        Q = _fftconv(m, K["Q"]); U = _fftconv(m, K["U"])
        chi0 = 0.5 * np.arctan2(K["U"].sum(), K["Q"].sum())
        d = 0.5 * np.angle(np.exp(2j * (0.5 * np.arctan2(U, Q) - chi0)))
        d = np.degrees(d)
        di = d[sl, sl]
        dchis.append(np.sqrt(np.mean(di ** 2)))
        for s in shifts_re:
            k = int(round(s / pix))
            if k == 0:
                corr[s].append(np.nan); continue
            a = d[edge:npx - edge - k, sl].ravel(); b = d[edge + k:npx - edge, sl].ravel()
            corr[s].append(float(np.corrcoef(a, b)[0, 1]))
    out["dchi_rms_deg"] = float(np.mean(dchis))
    out["dchi_rms_spread"] = float(np.std(dchis))
    out["corr"] = {str(s): (None if np.isnan(np.mean(v)) else float(np.mean(v)))
                   for s, v in corr.items()}
    return out


R_FINE = (0.25, 0.5, 1.0, 2.0, 2.6, 4.0)
R_COARSE = (2.0, 2.6, 4.0, 8.1, 12.6, 20.0, 39.9)


def analyse(maps: Dict[str, np.ndarray]) -> Dict:
    """Statistics per (image, f_star, map, R, model), aggregated over star-field realizations:
    variances are averaged (sigma = sqrt of the mean variance), the spread is the standard
    deviation of the per-realization values."""
    rows = []
    for img in IMAGES:
        for fs in F_STAR_ALL:
            for kind, rgrid in (("fine", R_FINE), ("coarse", R_COARSE)):
                pix = MAPS[kind]["pix"]
                reals = [maps[k] for k in sorted(maps) if k.startswith(f"{img}_{fs}_{kind}_")]
                for r in rgrid:
                    for model in MODELS:
                        if model == "cellular":
                            n_cell = (0.7 / P_OBS[img]) ** 2
                            if r * np.sqrt(np.pi / n_cell) < 2 * pix:   # cells must be resolved
                                continue
                        per = [analyse_map(m, pix, r, img, model, seed=5 + 13 * i)
                               for i, m in enumerate(reals)]
                        res = {"r_src": r, "model": model, "image": img, "f_star": fs,
                               "map": kind, "n_real": len(per),
                               "n_indep": float(sum(x["n_indep"] for x in per)),
                               "sigma_mu": float(np.sqrt(np.mean([x["sigma_mu"] ** 2 for x in per]))),
                               "sigma_mu_spread": float(np.std([x["sigma_mu"] for x in per]))}
                        if model != "uniform":
                            res["dchi_rms_deg"] = float(np.sqrt(np.mean([x["dchi_rms_deg"] ** 2
                                                                         for x in per])))
                            res["dchi_rms_spread"] = float(np.std([x["dchi_rms_deg"] for x in per]))
                            res["corr"] = {}
                            for sh in map(str, SHIFTS_RE):
                                v = [x["corr"][sh] for x in per if x["corr"][sh] is not None]
                                res["corr"][sh] = float(np.mean(v)) if v else None
                        rows.append(res)
    return {"rows": rows}


def fit_scaling(rows, image, f_star, r_min=1.0, r_max=20.0):
    """Power-law fit of sigma_mu(R), uniform model: fine maps for R <= 1, coarse for R >= 2."""
    sel = [r for r in rows if r["image"] == image and r["f_star"] == f_star and
           r["model"] == "uniform" and r_min <= r["r_src"] <= r_max and
           ((r["map"] == "fine" and r["r_src"] <= 1.0) or (r["map"] == "coarse" and r["r_src"] >= 2.0))]
    R = np.array([r["r_src"] for r in sel]); s = np.array([r["sigma_mu"] for r in sel])
    b, la = np.polyfit(np.log(R), np.log(s), 1)
    return {"slope": float(b), "amp": float(np.exp(la)), "R": R.tolist(), "sigma": s.tolist()}


def white_noise_amplitude(image: str, f_star: float) -> float:
    """Poisson (white-noise) expectation for a uniform disc: sigma_mu/mu = 2 sqrt(kappa_star)
    (R_E/R) up to an order-unity factor; returned as the coefficient c in c (R_E/R)."""
    return 2.0 * np.sqrt(f_star * IMAGES[image]["kappa"])


def old_prescription(image: str, f_star: float, r: np.ndarray) -> np.ndarray:
    """The superseded single-lens mean-excess form 2 kappa_star (R_E/R)^2, capped at 2 kappa_star."""
    k = f_star * IMAGES[image]["kappa"]
    return np.minimum(2 * k, 2 * k / np.asarray(r, float) ** 2)


if __name__ == "__main__":
    import json
    maps = build_maps("--recompute" in sys.argv)
    st = analyse(maps)
    fits = {f"{i}_{f}": fit_scaling(st["rows"], i, f) for i in IMAGES for f in F_STAR}
    st["fits"] = fits
    with open(CACHE_STATS, "w") as fh:
        json.dump(st, fh, indent=1)
    for k, v in fits.items():
        print(k, "slope", round(v["slope"], 3), "amp", round(v["amp"], 3))
    for r in st["rows"]:
        if r["model"] != "uniform":
            print(r["image"], r["f_star"], r["map"], r["r_src"], r["model"],
                  round(r["sigma_mu"], 4), round(r["dchi_rms_deg"], 4), r["corr"])
