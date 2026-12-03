"""
unified_constants.py  (gravlensax)
==============================================

Single source of the constants, scales and formulae shared by the three analyses:

    code/common/      quantization test, survey reach, population analysis (this folder)
    code/B1152+199/   doubly imaged analysis (CLASS B1152+199)
    code/B1608+656/   quadruply imaged analysis (CLASS B1608+656)

No analysis module defines any of the quantities below itself. Modules in the two sub-folders
reach this file through their local `_unified_path.py` (it puts this folder on sys.path).

USAGE
    from unified_constants import QUANTUM_DEG, topological_rotation_deg, en_max_ambient, ...
    python unified_constants.py          prints every constant and the internal checks (< 1 s)

CONTENTS
    1. Physical constants (CODATA 2018, SI).
    2. Topological rotation
         Delta Theta_topo = n N_DW (alpha_EM / 2) (E/N),   QUANTUM_DEG = alpha_EM/2 = 0.2090538 deg
         A_AHH = (N_DW / 2) E/N   (Agrawal, Hook & Huang, arXiv:1912.02823, Eqs. 2.1-2.2;
                                   Agrawal, Fan, Reece & Wang, arXiv:1709.06085, Eqs. 1.1-1.5)
         N_DW = 1 is assumed throughout; every E/N statement reads N_DW E/N in general.
         CHI_QUANTUM_DEG is an alias of QUANTUM_DEG.
    3. Benchmarks E/N: DFSZ 8/3, maximal KSVZ 170/3, maximal DFSZ 524/3 (arXiv:1709.06085).
    4. Cosmology: astropy.cosmology.Planck18 (H0 = 67.66 km/s/Mpc, Omega_m = 0.30966, flat),
         for every distance and for the h-scaling of published time delays. Distances between
         two redshifts use angular_diameter_distance_z1z2 (available in every astropy >= 4).
    5. Microlensing scales
         einstein_radius_source_plane_pc(M, z_l, z_s) = sqrt(4GM/c^2 D_s D_ls / D_l)
         brightness_temperature_radius_pc(S, nu, z_s, T_b, doppler, magnification)
              radius of a uniform disc of flux S that does not exceed the intrinsic T_b:
              theta^2 = (1+z) S lambda^2 / (2 pi k_B delta T_b mu),  R = theta D_A(z_s).
              `magnification` is REQUIRED (no default): surface brightness is conserved by
              lensing, so the observed flux of one image must be divided by |mu| of that image
              to bound the SOURCE-plane size.
         Population priors common to both lenses: F_STAR_GRID = (0.1, 0.2, 0.3) with fiducial
         0.2 (Jimenez-Vicente et al. 2015, ApJ 806, 251: 0.20 +- 0.05), M_STAR_GRID =
         (0.1, 0.3, 1.0) Msun with fiducial 0.3, V_T_GRID = (300, 600, 1000) km/s, fiducial 600.
    6. Threading probability (AHH Eq. 6.2):  p = 1e-3 (xi/100) (beta/10 arcsec).
         beta = image separation for a double; for n >= 3 images in convex position
         beta_eff = half the perimeter of the convex hull (Cauchy-Crofton).
         p_direct = xi A_enc H0^2 with A_enc = D_L D_S beta / 2 (AHH Eq. 6.1) and p_hz_integral
         (xi int H(z)^2 dA over the proper area between the rays) are system-specific cross-checks.
    7. Ambient axion radiation (AHH Eqs. 4.5 + 4.21, ln(m_r/H) = 129): xi A^2 <= 3.2e3,
         (E/N)_max = 113.1 xi^(-1/2).  Estimated CMB sensitivity (AHH Eq. 4.16, Sec. 5.1):
         xi A^2 = 1, E/N = 2 xi^(-1/2) (an estimate, not a bound).
    8. Limit definitions
         u95(samples)        magnitude limit: P(|DTheta| <= U95) = 0.95  (adopted everywhere)
         ul95_signed(samples) 97.5th percentile of the signed distribution (published analyses)
         en_conditional_bound(u95_deg, b_max_deg, n, n_dw) = (U95 + b_max)/(|n| N_DW alpha/2)
         en_from_sigma(sigma_deg, z) = z sigma / (alpha/2): E/N resolved at z standard errors of
              the topological amplitude (the quad's E/N_95 uses z = 1.96... see Z_95).

REQUIREMENTS
    numpy, scipy, astropy. Runtime of the self-test: < 1 s on any hardware.
"""

from typing import Sequence

import numpy as np

UNIFIED_VERSION = "1.1"

# ---------------------------------------------------------------------------------------
# 1. Physical constants (SI)
# ---------------------------------------------------------------------------------------
ALPHA_EM = 7.2973525693e-3            # CODATA 2018
C_M_S = 299792458.0                   # exact
G_SI = 6.67430e-11                    # CODATA 2018
K_B = 1.380649e-23                    # exact
M_SUN_KG = 1.98892e30
PC_M = 3.0856775814913673e16
MPC_PC = 1.0e6
MPC_M = PC_M * MPC_PC
DEG = 180.0 / np.pi
ARCSEC_TO_RAD = np.pi / 180.0 / 3600.0

# ---------------------------------------------------------------------------------------
# 2. Topological rotation
# ---------------------------------------------------------------------------------------
N_DW_DEFAULT = 1
QUANTUM_RAD = ALPHA_EM / 2.0
QUANTUM_DEG = float(np.degrees(QUANTUM_RAD))       # 0.2090538 deg
CHI_QUANTUM_RAD = QUANTUM_RAD                      # aliases
CHI_QUANTUM_DEG = QUANTUM_DEG
A_TO_EN = 2.0 / N_DW_DEFAULT                       # E/N = (2/N_DW) A_AHH


def topological_rotation_deg(en, n=1, n_dw=N_DW_DEFAULT):
    """Delta Theta_topo = n N_DW (alpha_EM/2)(E/N), in degrees."""
    return n * n_dw * QUANTUM_DEG * np.asarray(en, float)


def a_ahh(en, n_dw=N_DW_DEFAULT):
    """AHH coupling normalization A = (N_DW/2) E/N."""
    return 0.5 * n_dw * np.asarray(en, float)


# ---------------------------------------------------------------------------------------
# 3. Benchmarks
# ---------------------------------------------------------------------------------------
EN_DFSZ = 8.0 / 3.0
EN_KSVZ_MAX = 170.0 / 3.0
EN_DFSZ_MAX = 524.0 / 3.0
EN_BENCHMARKS = {"DFSZ 8/3": EN_DFSZ, "maximal KSVZ 170/3": EN_KSVZ_MAX,
                 "maximal DFSZ 524/3": EN_DFSZ_MAX}

# ---------------------------------------------------------------------------------------
# 4. Cosmology: astropy Planck18 (Planck 2018 VI, Table 2, TT,TE,EE+lowE+lensing+BAO)
# ---------------------------------------------------------------------------------------
from astropy.cosmology import Planck18 as COSMOLOGY     # H0 = 67.66, Omega_m = 0.30966, flat

H0_KM_S_MPC = float(COSMOLOGY.H0.value)                 # 67.66
LITTLE_H = H0_KM_S_MPC / 100.0                          # 0.6766
OMEGA_M = float(COSMOLOGY.Om0)                          # 0.30966
OMEGA_L = float(COSMOLOGY.Ode0)
HUBBLE_DISTANCE_MPC = C_M_S / 1.0e3 / H0_KM_S_MPC


def hubble_ratio(z):
    """E(z) = H(z)/H0."""
    return COSMOLOGY.efunc(z)


def comoving_distance_pc(z: float) -> float:
    return float(COSMOLOGY.comoving_distance(z).value) * MPC_PC


def angular_diameter_distance_pc(z: float) -> float:
    return float(COSMOLOGY.angular_diameter_distance(z).value) * MPC_PC


def angular_diameter_distance_between_pc(z1: float, z2: float) -> float:
    return float(COSMOLOGY.angular_diameter_distance_z1z2(z1, z2).value) * MPC_PC


# ---------------------------------------------------------------------------------------
# 5. Microlensing scales
# ---------------------------------------------------------------------------------------
F_STAR_GRID = (0.1, 0.2, 0.3)
F_STAR_FIDUCIAL = 0.2
M_STAR_GRID_MSUN = (0.1, 0.3, 1.0)
M_STAR_FIDUCIAL_MSUN = 0.3
V_T_GRID_KMS = (300.0, 600.0, 1000.0)
V_T_FIDUCIAL_KMS = 600.0
T_B_INTRINSIC_MOJAVE_K = 4.1e10        # Homan et al. 2021, ApJ 923, 67 (median intrinsic core)
T_B_INVERSE_COMPTON_K = 1.0e12         # Kellermann & Pauliny-Toth 1969 (a ceiling)
DOPPLER_GRID = (1.0, 10.0)

SCHW_4GM_C2_PC = 4.0 * G_SI * M_SUN_KG / C_M_S ** 2 / PC_M


def einstein_radius_source_plane_pc(mass_msun: float, z_lens: float, z_source: float) -> float:
    """R_E = sqrt(4 G M / c^2 * D_s D_ls / D_l), projected on the source plane, in pc."""
    D_l = angular_diameter_distance_pc(z_lens)
    D_s = angular_diameter_distance_pc(z_source)
    D_ls = angular_diameter_distance_between_pc(z_lens, z_source)
    return float(np.sqrt(SCHW_4GM_C2_PC * mass_msun * D_s * D_ls / D_l))


def einstein_radius_lens_plane_pc(mass_msun: float, z_lens: float, z_source: float) -> float:
    D_l = angular_diameter_distance_pc(z_lens)
    D_s = angular_diameter_distance_pc(z_source)
    return einstein_radius_source_plane_pc(mass_msun, z_lens, z_source) * D_l / D_s


def brightness_temperature_radius_pc(flux_mJy: float, nu_GHz: float, z_source: float, *,
                                     T_b_K: float, magnification: float,
                                     doppler: float = 1.0) -> float:
    """Minimum source-plane radius of a uniform disc of OBSERVED flux `flux_mJy` (one image, or
    a sum of images with the summed |mu|) whose intrinsic brightness temperature does not exceed
    T_b_K, for Doppler factor `doppler`:  T_b,obs = delta T_b / (1+z)."""
    S_SI = flux_mJy * 1.0e-29 / abs(magnification)
    lam2 = (C_M_S / (nu_GHz * 1.0e9)) ** 2
    theta = np.sqrt((1.0 + z_source) * S_SI * lam2 / (2.0 * np.pi * K_B * doppler * T_b_K))
    return float(theta * angular_diameter_distance_pc(z_source))


# ---------------------------------------------------------------------------------------
# 6. Threading probability
# ---------------------------------------------------------------------------------------
BETA_NORM_ARCSEC = 10.0
P_NORM = 1.0e-3
XI_NORM = 100.0


def string_crossing_probability(beta_arcsec: float, xi: float = 100.0) -> float:
    """AHH Eq. (6.2): p = 1e-3 (xi/100)(beta/10 arcsec); xi = long strings per Hubble volume.
    beta is the pair separation, or beta_eff for n >= 3 images."""
    return P_NORM * (xi / XI_NORM) * (beta_arcsec / BETA_NORM_ARCSEC)


pair_crossing_probability = string_crossing_probability      # name used by the quad modules


def hull_perimeter(positions: Sequence) -> float:
    """Perimeter of the convex hull of 2-D positions (any units)."""
    P = np.asarray(positions, float)
    if len(P) == 2:
        return 2.0 * float(np.hypot(*(P[1] - P[0])))
    from scipy.spatial import ConvexHull
    h = ConvexHull(P)
    v = P[h.vertices]
    return float(np.sum(np.hypot(*(np.roll(v, -1, axis=0) - v).T)))


def beta_eff_arcsec(positions_arcsec: Sequence) -> float:
    """Effective crossing size: half the hull perimeter. Equals the separation for a pair."""
    return 0.5 * hull_perimeter(positions_arcsec)


def quad_beta_eff_arcsec(max_sep_arcsec: float) -> float:
    """Symmetric cross quad of largest separation max_sep: sqrt(2) max_sep."""
    return float(np.sqrt(2.0) * max_sep_arcsec)


SURVEY_MAX_SEP_ARCSEC = 1.2                                   # ASSUMED survey-quad separation
SURVEY_BETA_EFF_ARCSEC = quad_beta_eff_arcsec(SURVEY_MAX_SEP_ARCSEC)     # 1.697 arcsec


def enclosed_area_mpc2(beta_arcsec: float, z_lens: float, z_source: float) -> float:
    """AHH Eq. (6.1): A_enc = D_L D_S beta / 2."""
    return (angular_diameter_distance_pc(z_lens) * angular_diameter_distance_pc(z_source)
            / MPC_PC ** 2 * beta_arcsec * ARCSEC_TO_RAD / 2.0)


def p_direct(beta_arcsec: float, z_lens: float, z_source: float, xi: float = 100.0) -> float:
    """First equality of AHH Eq. (6.2), xi A_enc H0^2, with the system's own distances."""
    return xi * enclosed_area_mpc2(beta_arcsec, z_lens, z_source) / HUBBLE_DISTANCE_MPC ** 2


def p_hz_integral(beta_arcsec: float, z_lens: float, z_source: float, xi: float = 100.0) -> float:
    """System-specific threading estimate: xi * integral of H(z)^2/c^2 over the PROPER area between
    the two light paths (string length per proper volume xi H^2 at every epoch):
        p = xi * int_0^{z_s} [H(z)/c]^2 w(z) dl,   dl = c dz / [(1+z) H(z)],
        w(z) = beta chi(z)/(1+z)                               (z <= z_l)
             = beta chi_l (chi_s - chi)/(chi_s - chi_l)/(1+z)  (z_l < z <= z_s).
    Reproduces Eq. (6.2) to 1% at the redshifts of B1608+656 and gives 0.59 of it for
    B1152+199."""
    from scipy.integrate import quad as _q
    b = beta_arcsec * ARCSEC_TO_RAD
    chi = lambda z: comoving_distance_pc(z) / MPC_PC
    cl, cs = chi(z_lens), chi(z_source)

    def f(z):
        E = float(hubble_ratio(z)); x = chi(z)
        wc = b * x if z <= z_lens else b * cl * (cs - x) / (cs - cl)
        return (E / HUBBLE_DISTANCE_MPC) ** 2 * wc / (1.0 + z) * HUBBLE_DISTANCE_MPC / ((1.0 + z) * E)
    return xi * (_q(f, 0.0, z_lens)[0] + _q(f, z_lens, z_source)[0])


# ---------------------------------------------------------------------------------------
# 7. Ambient axion radiation and the CMB estimate
# ---------------------------------------------------------------------------------------
LN_MR_OVER_H = 129.0
XI_A2_RADIATION = 3.2e3
XI_A2_CMB = 1.0


def a_max_derived(xi, ln_mr_over_h=LN_MR_OVER_H):
    """A_max from AHH Eqs. (4.21) and (4.5), unrounded: 56.85 xi^(-1/2)."""
    return 0.15 * np.pi / ALPHA_EM / np.sqrt(np.asarray(xi, float) * ln_mr_over_h / 100.0)


def a_max_ambient(xi):
    return np.sqrt(XI_A2_RADIATION / np.asarray(xi, float))


def en_max_ambient(xi, n_dw=N_DW_DEFAULT):
    """(E/N)_max = (2/N_DW) A_max = 113.1 xi^(-1/2) for N_DW = 1."""
    return 2.0 / n_dw * a_max_ambient(xi)


def en_cmb_estimate(xi, n_dw=N_DW_DEFAULT):
    return 2.0 / n_dw * np.sqrt(XI_A2_CMB / np.asarray(xi, float))


def en_from_xiA2(c, xi, n_dw=N_DW_DEFAULT):
    return 2.0 / n_dw * np.sqrt(c / np.asarray(xi, float))


# Model-dependent overlays of the survey figure. Each is a 95% bound A^2 xi < K in the normalization of
# Agrawal, Hook & Huang (AHH, arXiv:1912.02823), rotation per winding A alpha_EM; with A = N_DW A_E / 2 and
# N_DW = 1, A_E = 2 A, so the curve is A_E,max(xi) = C / sqrt(xi), C = 2 sqrt(K), and A_E > A_E,max is
# disfavoured. They apply to a stable string network (m_a < 3 H_0, any N_DW) and enter no likelihood,
# threshold or power calculation.
OVERLAY_POLARBEAR_K = 81.0          # Jain, Hagimoto, Long & Amin, JCAP 10 (2022) 090, arXiv:2208.08391,
                                    # Table 3, stable strings, uniform-loop model, POLARBEAR data, 95%
OVERLAY_POLARBEAR_C = 18.0          # = 2*sqrt(81)
OVERLAY_PLANCK_WASHOUT_K = 3.2e3    # AHH Eqs. (4.5)+(4.21) with the Planck washout limit of Fedderke, Graham &
                                    # Rajendran (arXiv:1903.02666), ln(m_r/H_0) = 129; = Supplement Eq. (S8)
OVERLAY_PLANCK_WASHOUT_C = 113.0    # = 2*sqrt(3.2e3) = 113.1 (113.7 unrounded; kept at 113 to match Eq. S8)
for _K, _C in ((OVERLAY_POLARBEAR_K, OVERLAY_POLARBEAR_C), (OVERLAY_PLANCK_WASHOUT_K, OVERLAY_PLANCK_WASHOUT_C)):
    assert abs(_C - 2.0 * np.sqrt(_K)) / _C < 0.01, (_K, _C)
assert abs(OVERLAY_PLANCK_WASHOUT_K - XI_A2_RADIATION) < 1e-9     # same curve as en_max_ambient()


def en_overlay(xi, c):
    """A_E,max(xi) = C / sqrt(xi) of a model-dependent overlay (N_DW = 1)."""
    return c / np.sqrt(np.asarray(xi, float))


# ---------------------------------------------------------------------------------------
# 8. Limit definitions
# ---------------------------------------------------------------------------------------
Z_95_TWO_SIDED = 1.959963984540054


def u95(samples_deg) -> float:
    """Magnitude limit: the 95th percentile of |Delta Theta|."""
    return float(np.percentile(np.abs(np.asarray(samples_deg, float)), 95.0))


def ul95_signed(samples_deg) -> float:
    """97.5th percentile of the signed distribution (the 'UL95' of the published analyses)."""
    return float(np.percentile(np.asarray(samples_deg, float), 97.5))


def en_conditional_bound(u95_deg: float, b_max_deg: float = 0.0, n: int = 1,
                         n_dw: int = N_DW_DEFAULT) -> float:
    """|E/N| <= (U95 + b_max) / (|n| N_DW alpha_EM/2). Valid only if a string threads the loop."""
    return (u95_deg + b_max_deg) / (abs(n) * n_dw * QUANTUM_DEG)


def en_from_sigma(sigma_deg, z: float = Z_95_TWO_SIDED, n_dw: int = N_DW_DEFAULT):
    """E/N resolved at z standard errors of the fitted topological amplitude."""
    return z * np.asarray(sigma_deg, float) / (n_dw * QUANTUM_DEG)


if __name__ == "__main__":
    print(f"unified_constants v{UNIFIED_VERSION}")
    print(f"alpha_EM/2 = {QUANTUM_DEG:.7f} deg")
    for k, v in EN_BENCHMARKS.items():
        print(f"  {k:20s} E/N = {v:8.3f}  -> {float(topological_rotation_deg(v)):7.3f} deg")
    print(f"cosmology: H0 = {H0_KM_S_MPC}, Omega_m = {OMEGA_M}")
    for nm, zl, zs in (("B1152+199", 0.439, 1.019), ("B1608+656", 0.6304, 1.394)):
        print(f"  {nm}: R_E(0.3 Msun, source plane) = "
              f"{einstein_radius_source_plane_pc(0.3, zl, zs):.5f} pc")
    print(f"radiation: A_max derived {float(a_max_derived(1.0)):.2f}, adopted "
          f"{float(a_max_ambient(1.0)):.2f};  (E/N)_max = {float(en_max_ambient(1.0)):.1f} xi^-1/2")
    print(f"threading: p(1.56'', xi=100) = {string_crossing_probability(1.56):.3e};  "
          f"survey quad beta_eff = {SURVEY_BETA_EFF_ARCSEC:.3f}''")
    assert abs(hull_perimeter([[0, 0], [1, 0]]) - 2.0) < 1e-12
    assert abs(beta_eff_arcsec([[0, 0], [1, 0], [1, 1], [0, 1]]) - 2.0) < 1e-12
    print("self-test passed")


# ---------------------------------------------------------------------------------------
# Size bounds with an explicit profile convention
# ---------------------------------------------------------------------------------------
# Convention. The microlensing engine describes a component by a circular Gaussian of per-axis
# width sigma (surface brightness proportional to exp(-r^2 / 2 sigma^2)); its half-light radius is
# R_1/2 = sqrt(2 ln 2) sigma = 1.177 sigma and its FWHM is 2 sqrt(2 ln 2) sigma = 2.355 sigma. A
# brightness-temperature ceiling limits the PEAK surface brightness, S / (2 pi sigma^2) for the
# Gaussian and S / (pi R^2) for a uniform disc of radius R, so the ceiling gives
#        sigma_min = R_min / sqrt(2),
# with R_min from brightness_temperature_radius_pc. (Matching second moments instead would give
# sigma = R/2; it is not the relevant condition for a brightness ceiling.)
SQRT_2LN2 = float(np.sqrt(2.0 * np.log(2.0)))


def sigma_min_tb_pc(flux_mJy: float, nu_GHz: float, z_source: float, *, T_b_K: float,
                    magnification: float, doppler: float = 1.0) -> float:
    """Smallest per-axis Gaussian width (source plane, pc) of a component of observed flux
    `flux_mJy` at `nu_GHz` whose intrinsic peak brightness temperature does not exceed T_b_K.
    Use the TOTAL flux of the component for the emitting region; the polarized flux alone gives
    only the weaker bound on a compact polarized sub-component (polarized brightness <= total)."""
    return brightness_temperature_radius_pc(flux_mJy, nu_GHz, z_source, T_b_K=T_b_K,
                                            magnification=magnification, doppler=doppler) / np.sqrt(2.0)


def sigma_max_unresolved_pc(theta_fwhm_mas: float, eigen_abs: float, z_source: float) -> float:
    """Largest per-axis Gaussian width (source plane, pc) along one eigen-direction of an image
    whose deconvolved FWHM along that direction is below theta_fwhm_mas; eigen_abs = |1 - kappa
    -/+ gamma| is the inverse stretch along that direction."""
    pc_per_mas = angular_diameter_distance_pc(z_source) * np.pi / 180.0 / 3600.0 / 1e3
    return float(theta_fwhm_mas * eigen_abs * pc_per_mas / (2.0 * SQRT_2LN2))
