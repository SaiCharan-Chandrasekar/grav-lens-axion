"""
microlens_stokes.py
===================

Stokes-map microlensing engine (version 6.2): magnification maps of each lensed
image by inverse ray-shooting, convolved with the SAME intrinsic Stokes I, Q, U
source for every image, and the net polarization angle formed from the full
complex sum. Replaces, for the C2 nuisance, the scalar prescription
delta_Theta = (1/2) sqrt(kappa_star G) R_E / l_perp with a ray-shooting calibration
C(s/R_E) obtained from tangled fields (versions 6.0-6.1).

What is computed
----------------
1. ``magnification_map`` : the magnification pattern m(y) of one image, in the
   source plane, normalised to the macro magnification (mean 1), for a macro
   Jacobian A = diag(a1, a2), a1 = 1 - kappa - gamma, a2 = 1 - kappa + gamma, and a
   Poisson field of point masses with convergence kappa_star (units: lengths in
   R_E in the source plane, theta_E in the image plane). The map axes are the
   shear eigen-axes of that image: y1 along the eigenvector of a1.
2. ``stokes_convolve`` : for an intrinsic source with complex polarized surface
   brightness P = Q + iU (and I), the lensed P_i(s) = sum_y m_i(y) P(y - s) at every
   source position s, by FFT; the angle offset is
       delta Theta_i(s) = (1/2) arg[ P_i(s) / P_0 ],   P_0 = sum_y P(y),
   evaluated without any small-angle or first-order expansion. A source of
   uniform polarization angle gives P = p e^{2i Theta_0} I, hence
   P_i(s) = p e^{2i Theta_0} I_i(s) and delta Theta_i = 0 exactly: the zero-rotation
   control.
3. ``first_order_rms`` : the exact first-order (Campbell) variance for any
   complex source, orientation and macro Jacobian, evaluated in Fourier space
   (Parseval), where the macro kernel depends only on direction. It is used only
   where the maps show the first-order result to hold (structure scale >~ 2 R_E)
   and the angle is small, i.e. beyond the largest map, where the offsets scale
   exactly as R_E / (structure scale).
4. ``scalar_prescription`` : the version-6 scalar formula (isotropic-source G_eff
   and l_perp), kept only to quantify how wrong it is for ordered, oriented
   structure.

Source families (all in the same frame; orientation phi measured from the a1
eigen-axis of the image, so the same intrinsic source has phi_i = phi_src -
phi_shear,i in image i):

    uniform      Gaussian I and P with one angle                 (control)
    two          two Gaussian components, separation d along phi, polarized
                 fluxes 1 and q, angles 0 and dtheta, optional unpolarized halo
    gradient     Gaussian with an angle gradient beta (rad per sigma) along phi
    tangled      Gaussian envelope sigma times a random polarization field of
                 coherence (correlation) length ell_c and local fraction p_loc;
                 the realised p_obs/p_loc is returned
    diluted      any of the above plus an unpolarized Gaussian halo of radius
                 sigma_I (changes I and p_obs, never the angle)
    faraday      ordered P0 with a Faraday screen RM(y) = RM_0 + g . y + random
                 cells; P(y, lambda) = P0(y) exp(2i RM(y) lambda^2)

Usage
-----
    import numpy as np
    from microlens_stokes import magnification_map, Source, stokes_convolve
    mmap = magnification_map(0.47, 0.44, 0.094, W=64.0, N=512,
                             rng=np.random.default_rng(1))
    src = Source.two(sigma=2.0, d=6.0, q=1.0, dtheta_deg=30.0, phi_deg=45.0)
    dth = stokes_convolve(mmap, src)          # (n, n) map of delta Theta, rad, NaN outside
    print(np.nanstd(dth))

Requirements: numpy, scipy. Runtime: one map of 512^2 pixels over 64 R_E takes
5-25 s on one 3 GHz core, depending on the image (the strongly stretched images
A and C need the most rays); a 1024^2 map over 256 R_E about 1-3 min. Memory
< 1 GB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence

import numpy as np

DEG = 180.0 / np.pi


# ----------------------------------------------------------------------------
# analytic deflection of a uniform rectangular sheet (negative-mass compensation)
# ----------------------------------------------------------------------------


def _F(u, v):
    """Antiderivative with d^2 F / du dv = u / (u^2 + v^2)."""
    r2 = u * u + v * v
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(u != 0.0, u * np.arctan(v / np.where(u != 0.0, u, 1.0)), 0.0)
        lg = np.where(r2 > 0.0, 0.5 * v * np.log(np.where(r2 > 0.0, r2, 1.0)), 0.0)
    return lg - v + t


def sheet_deflection(x1, x2, box, density):
    """Deflection at (x1, x2) of a uniform sheet of surface density ``density``
    (point masses per unit area, each of unit Einstein radius) filling the
    rectangle box = (b1lo, b1hi, b2lo, b2hi):
        alpha(x) = density * int_box (x - x') / |x - x'|^2 d^2x'."""
    b1lo, b1hi, b2lo, b2hi = box
    ua, ub = x1 - b1hi, x1 - b1lo           # u = x1 - x1' runs from x1-b1hi to x1-b1lo
    va, vb = x2 - b2hi, x2 - b2lo
    a1 = _F(ub, vb) - _F(ua, vb) - _F(ub, va) + _F(ua, va)
    a2 = _F(vb, ub) - _F(va, ub) - _F(vb, ua) + _F(va, ua)
    return density * a1, density * a2


def _deflect(x1, x2, s1, s2, chunk=2048, w=None):
    """Point-mass deflection at points (x1, x2) from stars (s1, s2); theta_E = 1 for unit mass,
    optional masses w in units of the mean mass (v2.0; None = all equal)."""
    a1 = np.zeros_like(x1); a2 = np.zeros_like(x2)
    # v2.0: rays are also processed in blocks, so that the (rays x stars) temporaries stay below ~100 MB
    rblock = max(1024, int(2_000_000 // max(1, min(chunk, s1.size))))
    for j in range(0, x1.size, rblock):
        xa, xb = x1[j:j + rblock], x2[j:j + rblock]
        for i in range(0, s1.size, chunk):
            d1 = xa[:, None] - s1[None, i:i + chunk]
            d2 = xb[:, None] - s2[None, i:i + chunk]
            r2 = d1 * d1 + d2 * d2
            np.maximum(r2, 1e-10, out=r2)
            if w is None:
                a1[j:j + rblock] += np.sum(d1 / r2, axis=1)
                a2[j:j + rblock] += np.sum(d2 / r2, axis=1)
            else:
                ww = w[None, i:i + chunk]
                a1[j:j + rblock] += np.sum(ww * d1 / r2, axis=1)
                a2[j:j + rblock] += np.sum(ww * d2 / r2, axis=1)
    return a1, a2


# ----------------------------------------------------------------------------
# 1. magnification maps
# ----------------------------------------------------------------------------


@dataclass
class MagMap:
    """Magnification map of one image in the source plane (lengths in R_E)."""
    m: np.ndarray                 # (N, N), mean ~ 1 (units of the macro magnification)
    W: float                      # full width of the map, R_E
    kappa: float
    gamma: float
    kappa_star: float
    n_rays_per_pixel: float
    n_stars: int
    meta: Dict = field(default_factory=dict)

    @property
    def N(self) -> int:
        return self.m.shape[0]

    @property
    def pix(self) -> float:
        return self.W / self.N


def magnification_map(kappa: float, gamma: float, kappa_star: float, W: float, N: int,
                      rng, rays_per_pixel: float = 30.0, max_ray_step: float = 0.2,
                      src_margin: float = 4.0, star_margin: float = 30.0,
                      star_margin2: Optional[float] = None,
                      tile: float = 16.0, near: float = 16.0, node_step: float = 2.0,
                      progress: bool = False, mass_sampler: Optional[Callable] = None) -> MagMap:
    """Inverse ray-shooting magnification map.

    kappa, gamma   macro convergence (total, including stars) and shear magnitude
    kappa_star     convergence in point masses (unit Einstein radius)
    W, N           map width (R_E) and number of pixels per side
    rays_per_pixel target mean number of rays per map pixel under the macro mapping
    max_ray_step   upper limit on the image-plane ray spacing, theta_E
    src_margin     source-plane margin (R_E) shot around the map so that rays
                   deflected into the map from outside are included
    star_margin    image-plane margin (theta_E) of the star rectangle around the
                   shooting box; the mean stellar deflection inside the rectangle is
                   removed exactly by a uniform negative sheet of the same density
    star_margin2   margin along x2 if different (default star_margin); stars far
                   along x2 change the magnification of the whole stretched image
                   coherently, which matters for the flux but cancels in the angle
    tile, near     rays are processed in square tiles of side ``tile``; stars within
                   ``near`` of a tile are summed exactly, all others through their
                   deflection on a node grid of spacing ``node_step`` (bilinear)
    """
    a1, a2 = 1.0 - kappa - gamma, 1.0 - kappa + gamma
    det = a1 * a2
    pix = W / N
    # image-plane ray spacing: equal number of rays per pixel along both axes as far
    # as possible, never coarser than max_ray_step
    n_lin = np.sqrt(rays_per_pixel)
    dx1 = min(pix / (abs(a1) * n_lin), max_ray_step)
    dx2 = min(pix / (abs(a2) * n_lin), max_ray_step)
    L1 = (0.5 * W + src_margin) / abs(a1)
    L2 = (0.5 * W + src_margin) / abs(a2)
    m2 = star_margin if star_margin2 is None else star_margin2
    box_s = (-L1 - star_margin, L1 + star_margin, -L2 - m2, L2 + m2)
    area = (box_s[1] - box_s[0]) * (box_s[3] - box_s[2])
    density = kappa_star / np.pi
    # fixed number of stars: a Poisson number would shift the mean convergence of
    # the whole map by its count fluctuation (a 1-2 per cent shift of the mean
    # magnification for a few hundred stars), which is not a microlensing effect
    n_star = int(round(density * area))
    s1 = rng.uniform(box_s[0], box_s[1], n_star)
    s2 = rng.uniform(box_s[2], box_s[3], n_star)
    wst = None
    if mass_sampler is not None:
        wst = np.asarray(mass_sampler(rng, n_star), float); wst = wst / wst.mean()
    # sort stars into tiles for the near/far split
    counts = np.zeros(N * N, dtype=np.float64)
    x1_all = np.arange(-L1, L1, dx1) + 0.5 * dx1
    x2_all = np.arange(-L2, L2, dx2) + 0.5 * dx2
    t1 = np.arange(-L1, L1, tile)
    t2 = np.arange(-L2, L2, tile)
    n_rays = 0
    for i0, lo1 in enumerate(t1):
        hi1 = min(lo1 + tile, L1)
        xr1 = x1_all[(x1_all >= lo1) & (x1_all < hi1)]
        if xr1.size == 0:
            continue
        sel1 = (s1 > lo1 - near) & (s1 < hi1 + near)
        for lo2 in t2:
            hi2 = min(lo2 + tile, L2)
            xr2 = x2_all[(x2_all >= lo2) & (x2_all < hi2)]
            if xr2.size == 0:
                continue
            near_m = sel1 & (s2 > lo2 - near) & (s2 < hi2 + near)
            # far field on nodes, bilinear inside the tile
            g1 = np.arange(lo1, hi1 + node_step, node_step)
            g2 = np.arange(lo2, hi2 + node_step, node_step)
            G1, G2 = np.meshgrid(g1, g2, indexing="ij")
            fa1, fa2 = _deflect(G1.ravel(), G2.ravel(), s1[~near_m], s2[~near_m],
                                w=None if wst is None else wst[~near_m])
            fa1 = fa1.reshape(G1.shape); fa2 = fa2.reshape(G1.shape)
            X1, X2 = np.meshgrid(xr1, xr2, indexing="ij")
            u = (X1 - lo1) / node_step; v = (X2 - lo2) / node_step
            iu = np.clip(np.floor(u).astype(int), 0, len(g1) - 2)
            iv = np.clip(np.floor(v).astype(int), 0, len(g2) - 2)
            fu = u - iu; fv = v - iv
            far1 = ((1 - fu) * (1 - fv) * fa1[iu, iv] + fu * (1 - fv) * fa1[iu + 1, iv]
                    + (1 - fu) * fv * fa1[iu, iv + 1] + fu * fv * fa1[iu + 1, iv + 1])
            far2 = ((1 - fu) * (1 - fv) * fa2[iu, iv] + fu * (1 - fv) * fa2[iu + 1, iv]
                    + (1 - fu) * fv * fa2[iu, iv + 1] + fu * fv * fa2[iu + 1, iv + 1])
            x1f, x2f = X1.ravel(), X2.ravel()
            na1, na2 = _deflect(x1f, x2f, s1[near_m], s2[near_m], w=None if wst is None else wst[near_m])
            sh1, sh2 = sheet_deflection(x1f, x2f, box_s, density)
            y1 = a1 * x1f - (na1 + far1.ravel() - sh1)
            y2 = a2 * x2f - (na2 + far2.ravel() - sh2)
            j1 = np.floor((y1 + 0.5 * W) / pix).astype(np.int64)
            j2 = np.floor((y2 + 0.5 * W) / pix).astype(np.int64)
            ok = (j1 >= 0) & (j1 < N) & (j2 >= 0) & (j2 < N)
            counts += np.bincount(j1[ok] * N + j2[ok], minlength=N * N)
            n_rays += x1f.size
        if progress and i0 % max(1, len(t1) // 10) == 0:
            print(f"    tile column {i0}/{len(t1)}", flush=True)
    expected = pix * pix / (dx1 * dx2 * abs(det))
    m = counts.reshape(N, N) / expected
    return MagMap(m=m, W=W, kappa=kappa, gamma=gamma, kappa_star=kappa_star,
                  n_rays_per_pixel=float(expected), n_stars=int(n_star),
                  meta={"dx1": dx1, "dx2": dx2, "n_rays": n_rays, "L1": L1, "L2": L2})


# ----------------------------------------------------------------------------
# source models on a grid
# ----------------------------------------------------------------------------


def _rot(y1, y2, phi_rad):
    """Coordinates along (u) and across (w) the direction phi."""
    c, s = np.cos(phi_rad), np.sin(phi_rad)
    return c * y1 + s * y2, -s * y1 + c * y2


@dataclass
class Source:
    """Intrinsic source: callables I(y1, y2) and P(y1, y2) (complex), plus the
    half-width of its support (R_E) and a description."""
    I: Callable
    P: Callable
    extent: float
    desc: Dict

    # ---- factories ----------------------------------------------------------

    @staticmethod
    def _gauss(sigma, y0=(0.0, 0.0)):
        n = 1.0 / (2.0 * np.pi * sigma ** 2)
        return lambda y1, y2: n * np.exp(-((y1 - y0[0]) ** 2 + (y2 - y0[1]) ** 2) / (2 * sigma ** 2))

    @classmethod
    def uniform(cls, sigma, p=0.02, theta0_deg=17.0):
        g = cls._gauss(sigma)
        ph = p * np.exp(2j * np.deg2rad(theta0_deg))
        return cls(I=g, P=lambda y1, y2: ph * g(y1, y2), extent=4.5 * sigma,
                   desc={"kind": "uniform", "sigma": sigma, "p": p})

    @classmethod
    def two(cls, sigma, d, q=1.0, dtheta_deg=30.0, phi_deg=0.0, p=0.1,
            sigma_halo=None, halo_frac=0.0):
        """Two Gaussian components of rms radius sigma, separated by d along the
        direction phi; polarized fluxes p and p q at angles 0 and dtheta. An
        optional unpolarized halo (fraction halo_frac of I, radius sigma_halo)
        dilutes p_obs without changing P."""
        ph = np.deg2rad(phi_deg)
        c, s = np.cos(ph), np.sin(ph)
        ga = cls._gauss(sigma, (-0.5 * d * c, -0.5 * d * s))
        gb = cls._gauss(sigma, (0.5 * d * c, 0.5 * d * s))
        rot = np.exp(2j * np.deg2rad(dtheta_deg))
        P = lambda y1, y2: p * (ga(y1, y2) + q * rot * gb(y1, y2)) / (1 + q)
        Ic = lambda y1, y2: (ga(y1, y2) + q * gb(y1, y2)) / (1 + q)
        ext = 0.5 * d + 4.5 * sigma
        if halo_frac > 0:
            gh = cls._gauss(sigma_halo)
            I = lambda y1, y2: (1 - halo_frac) * Ic(y1, y2) + halo_frac * gh(y1, y2)
            P0 = P
            P = lambda y1, y2: (1 - halo_frac) * P0(y1, y2)
            ext = max(ext, 4.5 * sigma_halo)
        else:
            I = Ic
        return cls(I=I, P=P, extent=ext,
                   desc={"kind": "two", "sigma": sigma, "d": d, "q": q, "dtheta_deg": dtheta_deg,
                         "phi_deg": phi_deg, "halo_frac": halo_frac, "sigma_halo": sigma_halo})

    @classmethod
    def gradient(cls, sigma, beta, phi_deg=0.0, p=0.1):
        """Gaussian of rms radius sigma whose angle changes by beta radians per
        sigma along the direction phi."""
        g = cls._gauss(sigma); ph = np.deg2rad(phi_deg)

        def P(y1, y2):
            u, _ = _rot(y1, y2, ph)
            return p * g(y1, y2) * np.exp(2j * beta * u / sigma)
        return cls(I=g, P=P, extent=4.5 * sigma,
                   desc={"kind": "gradient", "sigma": sigma, "beta": beta, "phi_deg": phi_deg})

    @classmethod
    def tangled(cls, sigma, ell_c, rng, p_loc=0.1, half=None, n=None):
        """Gaussian envelope sigma times a complex Gaussian random polarization
        field with Gaussian correlation function exp(-r^2 / ell_c^2) (coherence
        length ell_c) and unit rms; the local fraction is p_loc. The field is
        tabulated on a grid and interpolated bilinearly."""
        half = half if half is not None else 4.5 * sigma
        if n is None:
            n = int(min(2048, max(256, 2 ** np.ceil(np.log2(8 * half / ell_c)))))
        g = np.linspace(-half, half, n); d = g[1] - g[0]
        w = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        k = 2 * np.pi * np.fft.fftfreq(n, d)
        kk = k[:, None] ** 2 + k[None, :] ** 2
        # correlation exp(-r^2/ell_c^2)  <->  filter exp(-k^2 ell_c^2 / 8)
        fld = np.fft.ifft2(np.fft.fft2(w) * np.exp(-kk * ell_c ** 2 / 8.0))
        fld /= np.sqrt(np.mean(np.abs(fld) ** 2))
        fld = fld / np.maximum(np.abs(fld), 1e-12)          # unit local fraction (angle field)
        env = cls._gauss(sigma)
        Y1, Y2 = np.meshgrid(g, g, indexing="ij")
        tabP = p_loc * fld * env(Y1, Y2)

        def interp(tab, y1, y2):
            u = (y1 + half) / d; v = (y2 + half) / d
            i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
            ok = (i0 >= 0) & (j0 >= 0) & (i0 < n - 1) & (j0 < n - 1)
            i0c = np.clip(i0, 0, n - 2); j0c = np.clip(j0, 0, n - 2)
            fu = u - i0c; fv = v - j0c
            val = (tab[i0c, j0c] * (1 - fu) * (1 - fv) + tab[i0c + 1, j0c] * fu * (1 - fv)
                   + tab[i0c, j0c + 1] * (1 - fu) * fv + tab[i0c + 1, j0c + 1] * fu * fv)
            return np.where(ok, val, 0.0)
        P = lambda y1, y2: interp(tabP, y1, y2)
        p_obs = float(np.abs(tabP.sum()) / env(Y1, Y2).sum())
        return cls(I=env, P=P, extent=half,
                   desc={"kind": "tangled", "sigma": sigma, "ell_c": ell_c, "p_loc": p_loc,
                         "p_obs": p_obs, "p_ratio": p_obs / p_loc})

    @classmethod
    def faraday(cls, base: "Source", RM0=0.0, grad_RM=0.0, grad_phi_deg=0.0,
                sigma_RM=0.0, ell_RM=1.0, rng=None):
        """Wrap an ordered source with a Faraday screen RM(y), in rad m^-2 at the
        observer: RM0 + grad_RM * u (u in units of the source sigma along
        grad_phi) + a Gaussian random component of rms sigma_RM and coherence
        ell_RM (R_E). Returns a Source whose P is a function P(y1, y2, lam2)."""
        sig = base.desc.get("sigma", 1.0)
        ph = np.deg2rad(grad_phi_deg)
        half = base.extent
        rand = None
        if sigma_RM > 0:
            n = int(min(2048, max(256, 2 ** np.ceil(np.log2(8 * half / ell_RM)))))
            g = np.linspace(-half, half, n); d = g[1] - g[0]
            w = rng.standard_normal((n, n))
            k = 2 * np.pi * np.fft.fftfreq(n, d)
            kk = k[:, None] ** 2 + k[None, :] ** 2
            f = np.real(np.fft.ifft2(np.fft.fft2(w) * np.exp(-kk * ell_RM ** 2 / 8.0)))
            f *= sigma_RM / f.std()
            rand = (g, d, n, f)

        def RM(y1, y2):
            u, _ = _rot(y1, y2, ph)
            out = RM0 + grad_RM * u / sig
            if rand is not None:
                g, d, n, f = rand
                iu = np.clip(((y1 + half) / d).astype(int), 0, n - 1)
                iv = np.clip(((y2 + half) / d).astype(int), 0, n - 1)
                out = out + f[iu, iv]
            return out
        P = lambda y1, y2, lam2=0.0: base.P(y1, y2) * np.exp(2j * RM(y1, y2) * lam2)
        desc = dict(base.desc, faraday={"RM0": RM0, "grad_RM": grad_RM, "sigma_RM": sigma_RM,
                                        "ell_RM": ell_RM, "grad_phi_deg": grad_phi_deg})
        return cls(I=base.I, P=P, extent=half, desc=desc)


def source_grid(src: Source, pix: float, lam2: Optional[float] = None):
    """Tabulate I and P on a square grid of spacing pix covering the support;
    returns (I, P, y) with y the 1-D coordinate."""
    n = int(2 * np.ceil(src.extent / pix)) + 1
    y = (np.arange(n) - n // 2) * pix
    Y1, Y2 = np.meshgrid(y, y, indexing="ij")
    I = src.I(Y1, Y2)
    P = src.P(Y1, Y2) if lam2 is None else src.P(Y1, Y2, lam2)
    return I, P, y


# ----------------------------------------------------------------------------
# 2. Stokes convolution
# ----------------------------------------------------------------------------


def _fftconv_valid(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """sum_y m(y) k(y - s) for every s, by FFT, on the 'valid' region where the
    kernel k (odd size, centred) lies entirely inside m. Returns an array of
    shape (N - nk + 1, N - nk + 1)."""
    N = m.shape[0]; nk = k.shape[0]
    L = int(2 ** np.ceil(np.log2(N + nk)))
    kf = k[::-1, ::-1]                                     # correlation as convolution
    out = np.fft.ifft2(np.fft.fft2(m, (L, L)) * np.fft.fft2(kf, (L, L)))
    return out[nk - 1:N, nk - 1:N]


def stokes_convolve(mm: MagMap, src: Source, lam2: Optional[Sequence[float]] = None,
                    return_P: bool = False):
    """Net polarization-angle offset of the lensed image at every valid source
    position (radians, NaN outside the valid region is not returned: the array
    covers only positions where the source lies inside the map).

    With lam2 = None the intrinsic (lambda -> 0) source is used. With a sequence
    of lambda^2 values (m^2) and a Faraday source, returns the lensed and the
    unlensed complex P at each lambda^2 for every valid position."""
    pix = mm.pix
    if lam2 is None:
        I, P, _ = source_grid(src, pix)
        P0 = P.sum()
        Pl = _fftconv_valid(mm.m, P)
        dth = 0.5 * np.angle(Pl / P0)
        if return_P:
            Il = _fftconv_valid(mm.m, I).real
            return dth, Pl, Il, P0, I.sum()
        return dth
    out_l, out_0 = [], []
    for l2 in lam2:
        _, P, _ = source_grid(src, pix, lam2=l2)
        out_0.append(P.sum()); out_l.append(_fftconv_valid(mm.m, P))
    return np.array(out_l), np.array(out_0)


def track_average(field_: np.ndarray, length_pix: float, rng, n_tracks: int = 4000) -> np.ndarray:
    """Average of a map along straight tracks of length length_pix (pixels) in
    random directions from random starting points; returns the track means.
    Implements the campaign average of a static-plus-moving offset exactly."""
    n = field_.shape[0]
    nstep = max(2, int(np.ceil(length_pix)) + 1)
    L = length_pix
    pad = int(np.ceil(L)) + 1
    if n <= 2 * pad + 2:
        return np.array([])
    x0 = rng.uniform(pad, n - 1 - pad, n_tracks)
    y0 = rng.uniform(pad, n - 1 - pad, n_tracks)
    th = rng.uniform(0, 2 * np.pi, n_tracks)
    t = np.linspace(-0.5, 0.5, nstep)
    xs = x0[:, None] + L * t[None, :] * np.cos(th)[:, None]
    ys = y0[:, None] + L * t[None, :] * np.sin(th)[:, None]
    i0 = np.floor(xs).astype(int); j0 = np.floor(ys).astype(int)
    fx = xs - i0; fy = ys - j0
    v = ((1 - fx) * (1 - fy) * field_[i0, j0] + fx * (1 - fy) * field_[i0 + 1, j0]
         + (1 - fx) * fy * field_[i0, j0 + 1] + fx * fy * field_[i0 + 1, j0 + 1])
    return v.mean(axis=1)


# ----------------------------------------------------------------------------
# 3-4. first-order theory: Campbell variance and complex Monte Carlo
# ----------------------------------------------------------------------------


def _power_polar(field_: np.ndarray, pix: float, theta: np.ndarray, n_q: int = 400,
                 pad: int = 4):
    """Psi(theta) = int_0^inf |F(q n_theta)|^2 q dq for the continuous Fourier
    transform F of a field tabulated on a square grid of spacing pix; |F|^2 is
    obtained by a zero-padded FFT and interpolated bilinearly on a polar grid."""
    n0 = field_.shape[0]
    n = int(min(2048, 2 ** np.ceil(np.log2(pad * n0))))
    n = max(n, int(2 ** np.ceil(np.log2(n0))))
    Fk = np.fft.fftshift(np.fft.fft2(field_, (n, n))) * pix * pix
    pw = np.abs(Fk) ** 2
    dq = 2 * np.pi / (n * pix)
    q_max = 0.5 * n * dq * 0.98
    q = np.linspace(0.0, q_max, n_q)
    Q, T = np.meshgrid(q, theta, indexing="ij")
    u = Q * np.cos(T) / dq + n / 2; v = Q * np.sin(T) / dq + n / 2
    i0 = np.clip(np.floor(u).astype(int), 0, n - 2); j0 = np.clip(np.floor(v).astype(int), 0, n - 2)
    fu = u - i0; fv = v - j0
    val = ((1 - fu) * (1 - fv) * pw[i0, j0] + fu * (1 - fv) * pw[i0 + 1, j0]
           + (1 - fu) * fv * pw[i0, j0 + 1] + fu * fv * pw[i0 + 1, j0 + 1])
    return np.trapezoid(val * Q, q, axis=0)


def first_order_rms(kappa, gamma, kappa_star, src: Source, per_scale: float = 10.0,
                    n_theta: int = 20000, lam2=None) -> Dict[str, float]:
    """Exact first-order (Campbell) rms of the parallel (flux-like) and
    perpendicular (angle) responses of a complex source, angle in radians.

    By Parseval and the change of variable k = A q, the variance of the response
    to Poisson stars of density n = kappa_star / pi is
        Var = n |det A| / ((2 pi)^2 F^2) int dtheta H(theta) Psi(theta),
        H(theta) = |h^(A n_theta)|^2,  h^(k) = 2 pi k^T A^-1 k / k^2,
    with Psi(theta) the radial integral of the source power spectrum of the
    parallel or perpendicular part of P (relative to the net angle). H depends
    only on direction, so the narrow wedge of strong response along the
    compressed axis is resolved by the theta sampling, not by a large grid."""
    a1, a2 = 1.0 - kappa - gamma, 1.0 - kappa + gamma
    det = a1 * a2
    scale = src.desc.get("ell_c", src.desc.get("sigma", 1.0))
    # resolve the structure scale, but keep the tabulated grid below ~900 pixels
    per_scale = min(per_scale, 900.0 / (2.0 * src.extent / scale))
    pix = scale / per_scale
    _, P, _ = source_grid(src, pix) if lam2 is None else source_grid(src, pix, lam2=lam2)
    F = P.sum() * pix * pix
    rot = np.exp(-1j * np.angle(F))
    theta = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    c, s = np.cos(theta), np.sin(theta)
    H = (2 * np.pi * (a1 * c ** 2 + a2 * s ** 2) / (a1 ** 2 * c ** 2 + a2 ** 2 * s ** 2)) ** 2
    out = {}
    nst = kappa_star / np.pi
    for name, part in (("par", (P * rot).real), ("perp", (P * rot).imag)):
        psi = _power_polar(part, pix, theta)
        var = nst * abs(det) / (2 * np.pi) ** 2 * np.sum(H * psi) * (2 * np.pi / n_theta) / abs(F) ** 2
        out[name] = float(np.sqrt(max(var, 0.0)))
    return {"dP_par_rms": out["par"], "dTheta_rms_rad": 0.5 * out["perp"]}


def scalar_prescription(kappa, gamma, kappa_star, src: Source, G_eff: float,
                        pix: Optional[float] = None) -> float:
    """Version-6 scalar formula delta Theta = (1/2) sqrt(kappa_star G_eff) / l_perp,
    1/l_perp^2 = 4 pi int P_perp^2 / |int P|^2 (radians)."""
    if pix is None:
        pix = src.desc.get("ell_c", src.desc.get("sigma", 1.0)) / 8.0
    _, P, _ = source_grid(src, pix)
    Pt = P.sum() * pix * pix
    perp = (P * np.exp(-1j * np.angle(Pt))).imag
    inv_l2 = 4 * np.pi * np.sum(perp ** 2) * pix * pix / abs(Pt) ** 2
    return float(0.5 * np.sqrt(kappa_star * G_eff * inv_l2))


def g_eff(kappa, gamma) -> float:
    """Exact first-order macro factor G for an isotropic Gaussian (sigma = 1):
    (delta F / F)_rms = sqrt(kappa_star G) R_E / sigma."""
    s = Source.uniform(1.0, p=1.0, theta0_deg=0.0)
    return float(first_order_rms(kappa, gamma, 1.0, s)["dP_par_rms"] ** 2)
