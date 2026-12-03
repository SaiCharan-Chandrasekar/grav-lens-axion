"""
quad_systems.py
===============

Curated database of quadruply-imaged quasar candidates, plus the five-criterion
target-selection filter used to rank them for the topological-birefringence
search.

The criteria are the quad generalisation of the filter applied to the doubly
imaged sample (which selected CLASS B1152+199):

    C1  image positions          -- astrometry good enough to tie the achromatic
                                    template to the image geometry
    C2  time delays              -- ALL independent delays measured, with small
                                    uncertainties (this uncertainty is nuisance N3)
    C3  redshifts / separation   -- z_lens, z_source, max angular separation
    C4  multi-frequency polarimetry -- >= 3 bands, with channelisation known
    C5  Faraday rotation measure -- RM measured for EVERY image, not just the
                                    bright ones

Nothing is computed here.  This module is a referenced table: the physics lives
in *which* fields are decision criteria and *what* values were entered.

Values flagged `provisional=True` are order-of-magnitude entries entered from
secondary sources and MUST be replaced with the published tables before any of
this appears in a paper.

Conventions
-----------
* Angular offsets d_ra_arcsec, d_dec_arcsec are measured from the reference
  image of each system; d_ra increases East.
* delay_days is the arrival time of the image relative to the reference image.
  Positive means the image arrives LATER (lags the reference).
* RM_rad_m2 is uppercase everywhere, per project notation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Dict

import numpy as np

# ----------------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------------


@dataclass
class ImageSpec:
    """One lensed image of a quad."""

    name: str
    d_ra_arcsec: float
    d_dec_arcsec: float
    delay_days: float
    delay_err_days: float
    delay_measured: bool
    flux_ratio: float                      # total intensity, relative to reference image
    pol_fraction_pct: Optional[float]
    RM_rad_m2: Optional[float]
    RM_err_rad_m2: Optional[float]
    RM_measured: bool = False
    notes: str = ""
    RM_constrained: bool = False    # a published bound exists, but not a detection
    # Asymmetric 68% confidence half-widths on the delay, when published as such.
    # None means symmetric, equal to delay_err_days.
    delay_err_plus_days: Optional[float] = None
    delay_err_minus_days: Optional[float] = None

    @property
    def delay_err_plus(self) -> float:
        return self.delay_err_days if self.delay_err_plus_days is None else self.delay_err_plus_days

    @property
    def delay_err_minus(self) -> float:
        return self.delay_err_days if self.delay_err_minus_days is None else self.delay_err_minus_days

    @property
    def position(self) -> np.ndarray:
        return np.array([self.d_ra_arcsec, self.d_dec_arcsec])


@dataclass
class BandSpec:
    """One observing band, with the channelisation that sets the lambda^2 sampling."""

    label: str
    nu_centre_GHz: float
    bandwidth_MHz: float
    n_channels: int
    facility: str = ""

    def channel_frequencies_GHz(self) -> np.ndarray:
        """Centre frequency of each spectral channel."""
        half = 0.5 * self.bandwidth_MHz * 1.0e-3
        edges = np.linspace(
            self.nu_centre_GHz - half, self.nu_centre_GHz + half, self.n_channels + 1
        )
        return 0.5 * (edges[:-1] + edges[1:])

    @property
    def channel_width_MHz(self) -> float:
        return self.bandwidth_MHz / self.n_channels


@dataclass
class QuadSystem:
    """A quadruply imaged quasar candidate."""

    name: str
    z_lens: float
    z_source: float
    ref_image: str
    images: List[ImageSpec]
    bands: List[BandSpec]
    radio_loud: bool
    pa_variability_flag: bool               # does the intrinsic EVPA drift on the delay timescale?
    pa_variability_deg_per_day: Optional[float]
    extrinsic_variability_flag: bool
    lens_model_quality: str                 # 'excellent' | 'good' | 'poor' | 'none'
    provisional: bool = False
    # Diffuse Galactic Faraday screen towards the system: (centre, half-range) in
    # rad/m^2. This is COMMON MODE across the images -- see the note in
    # quad_mock.generate -- and cancels in the image difference.
    RM_galactic_rad_m2: Optional[tuple] = None
    flux_ref_mJy: Optional[float] = None       # Stokes I of the reference image
    references: Dict[str, str] = field(default_factory=dict)
    notes: str = ""

    # -- convenience ---------------------------------------------------------

    def image(self, name: str) -> ImageSpec:
        for im in self.images:
            if im.name == name:
                return im
        raise KeyError(f"{self.name}: no image named {name!r}")

    def positions(self) -> np.ndarray:
        """(n_image, 2) array of sky offsets in arcsec."""
        return np.array([im.position for im in self.images])

    def image_names(self) -> List[str]:
        return [im.name for im in self.images]

    def max_separation_arcsec(self) -> float:
        pos = self.positions()
        d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
        return float(d.max())

    def n_bands(self) -> int:
        return len(self.bands)

    def lambda2_lever_arm_m2(self) -> float:
        """max(lambda^2) - min(lambda^2) over all channels, in m^2."""
        if not self.bands:
            return 0.0
        c_m_s = 299792458.0
        nus = np.concatenate([b.channel_frequencies_GHz() for b in self.bands]) * 1.0e9
        lam2 = (c_m_s / nus) ** 2
        return float(lam2.max() - lam2.min())

    def all_delays_measured(self) -> bool:
        return all(im.delay_measured for im in self.images if im.name != self.ref_image)

    def worst_delay_err_days(self) -> float:
        errs = [im.delay_err_days for im in self.images if im.name != self.ref_image]
        return float(max(errs)) if errs else np.inf

    def all_RM_measured(self) -> bool:
        return all(im.RM_measured for im in self.images)

    def n_RM_measured(self) -> int:
        return sum(int(im.RM_measured) for im in self.images)

    def n_RM_constrained(self) -> int:
        return sum(int(im.RM_measured or im.RM_constrained) for im in self.images)

    def RM_prior(self):
        """(mu, sigma) arrays for the per-image intrinsic RM, from the literature.

        A published non-detection such as 0 +/- 50 rad/m^2 enters here as a prior
        of width 50, NOT as a measurement. The Galactic foreground is deliberately
        excluded: it is common mode and unconstrained in the differential fit."""
        mu = np.array([im.RM_rad_m2 if im.RM_rad_m2 is not None else 0.0
                       for im in self.images])
        sig = np.array([im.RM_err_rad_m2 if im.RM_err_rad_m2 is not None else np.inf
                        for im in self.images])
        return mu, sig

    def min_pol_fraction_pct(self) -> Optional[float]:
        vals = [im.pol_fraction_pct for im in self.images if im.pol_fraction_pct is not None]
        return min(vals) if vals else None


# ----------------------------------------------------------------------------
# Band definitions
# ----------------------------------------------------------------------------

# Legacy VLA continuum mode: two 50 MHz IFs per band.  This is what the archival
# monitoring data actually are, and it is the reason the archival lambda^2
# sampling is so coarse.
VLA_LEGACY = [
    BandSpec("L", 1.4, 100.0, 2, "VLA (legacy, 2x50 MHz IF)"),
    BandSpec("C", 5.0, 100.0, 2, "VLA (legacy, 2x50 MHz IF)"),
    BandSpec("X", 8.46, 100.0, 2, "VLA (legacy, 2x50 MHz IF)"),
    BandSpec("Ku", 15.0, 100.0, 2, "VLA (legacy, 2x50 MHz IF)"),
]

# JVAS B1422+231 archival: 8.4 / 15 GHz monitoring plus a single 22 GHz scan.
VLA_B1422_ARCHIVAL = [
    BandSpec("X", 8.4, 100.0, 2, "VLA (legacy)"),
    BandSpec("Ku", 15.0, 100.0, 2, "VLA (legacy)"),
    BandSpec("K", 22.0, 50.0, 2, "VLA (legacy, single scan)"),
]

# What the measurement actually requires: modern wideband receivers with fine
# channelisation, so that RM synthesis is well conditioned and bandwidth
# depolarisation is negligible.
VLA_WIDEBAND = [
    BandSpec("S", 3.0, 2000.0, 128, "VLA WIDAR S-band"),
    BandSpec("C", 6.0, 4000.0, 256, "VLA WIDAR C-band"),
    BandSpec("X", 10.0, 4000.0, 256, "VLA WIDAR X-band"),
    BandSpec("Ku", 15.0, 6000.0, 256, "VLA WIDAR Ku-band"),
]


# ----------------------------------------------------------------------------
# The candidate table
# ----------------------------------------------------------------------------


def _b1608() -> QuadSystem:
    """CLASS B1608+656.

    The only radio-loud quad with a complete set of independently measured time
    delays.  Positions and delays follow Fassnacht et al. (1999, 2002); the
    reference image is B.  Polarisation is weak (~1-2 per cent) and no per-image
    rotation measure has been published, which is the single criterion this
    system fails.
    """
    return QuadSystem(
        name="CLASS B1608+656",
        z_lens=0.6304,
        z_source=1.394,
        ref_image="B",
        images=[
            # Positions: Fassnacht et al. 2002, Table 2, published in Cartesian
            # coordinates relative to A (x increases to the west). Converted here to
            # astronomical offsets relative to B: d_ra = -(x - x_B), d_dec = y - y_B.
            # Delays: Table 4 central values; errors from Table 5, 68% confidence
            # intervals, which are asymmetric (30.5-33.5, 34.5-37.5, 76.0-79.0 d).
            # The paper symmetrises these to "1.5 d errors (68% CL)" in section 6.2.
            # Flux ratios: Table 4, season 3 relative magnifications.
            # Polarized fractions: Mitra (2012) Table B.18, inverse-variance combined over
            # C, X, U, K bands per image (A 0.61+/-0.30, B 0.82+/-0.43, C 1.13+/-0.52 per
            # cent; D unconstrained, 4.9+/-16.7). Rotation measures: Mitra (2012) Table
            # 4.12, weighted least squares at frequencies with no n-pi ambiguity
            # (A -976+/-274 with reduced chi2 3.93, B -69+/-248, C -167+/-180,
            # D -42+/-147 rad/m^2). Mitra reports no detected RM components, so these
            # are bounds, not detections.
            ImageSpec("A", -0.738, 1.962, 31.5, 1.5, True, 2.006, 0.61, -976.0, 274.0, False, "",
                      RM_constrained=True,
                      delay_err_plus_days=2.0, delay_err_minus_days=1.0),
            ImageSpec("B", 0.000, 0.000, 0.0, 0.0, True, 1.000, 0.82, -69.0, 248.0, False,
                      "reference image",
                      RM_constrained=True),
            ImageSpec("C", 0.007, 1.509, 36.0, 1.5, True, 1.028, 1.13, -167.0, 180.0, False, "",
                      RM_constrained=True,
                      delay_err_plus_days=1.5, delay_err_minus_days=1.5),
            ImageSpec("D", -1.868, 0.705, 77.0, 1.5, True, 0.342, None, -42.0, 147.0, False, "",
                      RM_constrained=True,
                      delay_err_plus_days=2.0, delay_err_minus_days=1.0),
        ],
        bands=VLA_LEGACY,
        radio_loud=True,
        pa_variability_flag=False,          # not detected; also not well constrained
        pa_variability_deg_per_day=None,
        extrinsic_variability_flag=True,    # long-term extrinsic variations seen (Fassnacht+02)
        lens_model_quality="excellent",     # H0LiCOW / TDCOSMO system
        provisional=False,
        RM_galactic_rad_m2=(22.5, 7.5),     # +15 to +30 rad/m^2, Taylor et al. 2009
        flux_ref_mJy=11.6,                  # image B, 8.5 GHz, Fassnacht+02 Table 2, season 3
        references={
            "positions+delays": ("Fassnacht et al. 2002 ApJ 581, 823 (astro-ph/0208420): "
                                 "Table 2 positions, Table 4 delays and magnifications, "
                                 "Table 5 confidence intervals; section 6.2 quotes "
                                 "'1.5 d errors (68% CL)'"),
            "redshifts": "Myers et al. 1995; Fassnacht et al. 1996 ApJ 460, L103",
            "lens model": "Koopmans et al. 2003; Suyu et al. 2010; TDCOSMO 2025",
            "per-image RM and polarized fraction": ("Mitra 2012, PhD thesis, UIUC: Table 4.12 "
                                                    "(RM), Table B.18 (fractions)"),
            "Galactic foreground": ("Taylor, Stil & Sunstrum 2009 ApJ 702, 1230: diffuse "
                                    "Galactic Faraday screen +15 to +30 rad/m^2 towards "
                                    "this line of sight"),
        },
        notes=(
            "Lensed core of a radio source (Fassnacht et al. 1996); weakly polarized at cm "
            "wavelengths. Per-image rotation measures are fits without n-pi ambiguity "
            "(Mitra 2012, Table 4.12) with errors of 147-274 rad/m^2 and no detected RM "
            "component, so they enter as bounds (priors), not detections. The diffuse "
            "Galactic foreground (+15 to +30 rad/m^2, unverified) is common mode."
        ),
    )


def _b1422() -> QuadSystem:
    """JVAS B1422+231.

    The best-characterised quad in polarisation: all four images detected, three
    independent RMs measured, EVPA_0 consistent between them.  Fails hard on time
    delays (predicted <~1 d between the bright triple, and no reliable
    measurement exists) and on intrinsic EVPA variability.

    Image positions are provisional and must be replaced with the published
    astrometry before use.
    """
    return QuadSystem(
        name="JVAS B1422+231",
        z_lens=0.336,                       # lens galaxy (JBO archive); 0.338 is the group
        z_source=3.62,
        ref_image="A",
        images=[
            ImageSpec("A", 0.000, 0.000, 0.0, 0.0, False, 1.00, 1.5, -418.0, 20.0, True, ""),
            ImageSpec("B", 0.389, 0.318, 0.0, 6.5, False, 1.07, 1.5, -371.0, 70.0, True, ""),
            ImageSpec("C", -0.335, -0.750, -11.0, 4.3, False, 0.55, 1.5, -352.0, 72.0, True,
                      "delay inconsistent with lens model (<1 d predicted)"),
            ImageSpec("D", -0.951, 0.802, 7.0, 99.0, False, 0.03, 1.7, None, None, False,
                      "polarisation detected once (stacked); dRM >~ +200 rad/m^2 inferred "
                      "from dEVPA ~ 15 deg at 8.4 GHz, npi ambiguous"),
        ],
        bands=VLA_B1422_ARCHIVAL,
        radio_loud=True,
        pa_variability_flag=True,           # EVPA rotates ~60 deg over 6.5 months
        pa_variability_deg_per_day=0.30,
        extrinsic_variability_flag=True,    # image-dependent, attributed to microlensing
        lens_model_quality="good",
        provisional=True,
        references={
            "RM, polarimetry, delays": "Biggs 2023 MNRAS 522, 426 (arXiv:2303.11987)",
            "VLBI polarimetry": "Patnaik et al. 1999 MNRAS 307, L1",
            "discovery": "Patnaik et al. 1992 MNRAS 259, 1P",
        },
        notes=(
            "RM_A = -418+/-20, RM_B = -371+/-70, RM_C = -352+/-72 rad/m^2, mutually "
            "consistent at 1 sigma with a common EVPA_0 ~ -36 deg, i.e. the RM is "
            "essentially all intrinsic to the source and the lens contributes no "
            "differential screen between A, B, C. Image D is the exception."
        ),
    )


def _mg0414() -> QuadSystem:
    """MG J0414+0534.  Radio-loud quad, GHz-peaked spectrum source, fractional
    polarisation below 1 per cent, no measured time delay."""
    return QuadSystem(
        name="MG J0414+0534",
        z_lens=0.9584,
        z_source=2.639,
        ref_image="A1",
        images=[
            ImageSpec("A1", 0.000, 0.000, 0.0, 0.0, False, 1.00, 0.5, None, None, False, ""),
            ImageSpec("A2", 0.400, -0.083, 0.0, 99.0, False, 0.90, 0.5, None, None, False, ""),
            ImageSpec("B", 1.342, 1.648, 0.0, 99.0, False, 0.35, None, None, None, False, ""),
            ImageSpec("C", -1.362, 0.607, 0.0, 99.0, False, 0.15, None, None, None, False, ""),
        ],
        bands=[BandSpec("L", 1.4, 100.0, 2), BandSpec("C", 5.0, 100.0, 2),
               BandSpec("X", 8.0, 100.0, 2), BandSpec("Ku", 15.0, 100.0, 2),
               BandSpec("K", 22.0, 100.0, 2)],
        radio_loud=True,
        pa_variability_flag=False,
        pa_variability_deg_per_day=None,
        extrinsic_variability_flag=False,
        lens_model_quality="good",
        provisional=True,
        references={
            "multifrequency radio + polarisation":
                "Katz, Moore & Hewitt 1997 ApJ 475, 512 (arXiv:astro-ph/9609104)",
            "15 GHz monitoring (no delay)": "Moore & Hewitt 1997 ApJ 491, 451",
            "redshifts": "Lawrence et al. 1995; Tonry & Kochanek 1999",
        },
        notes="p_L < 1 per cent at all bands; GPS source. Dead on criteria 2, 4 and 5.",
    )


def _radio_quiet_quad(name, z_lens, z_source, sep, ref_delay_err, lens_quality,
                      refs, note) -> QuadSystem:
    """Skeleton entry for an optically selected quad with excellent delays but no
    detectable radio polarisation.  Positions are not needed: these fail C4/C5."""
    return QuadSystem(
        name=name,
        z_lens=z_lens,
        z_source=z_source,
        ref_image="A",
        images=[
            ImageSpec("A", 0.0, 0.0, 0.0, 0.0, True, 1.0, None, None, None, False, ""),
            ImageSpec("B", sep * 0.5, 0.0, 10.0, ref_delay_err, True, 0.8, None, None, None, False, ""),
            ImageSpec("C", 0.0, sep * 0.5, 20.0, ref_delay_err, True, 0.6, None, None, None, False, ""),
            ImageSpec("D", -sep * 0.4, -sep * 0.4, 40.0, ref_delay_err, True, 0.3, None, None, None, False, ""),
        ],
        bands=[],
        radio_loud=False,
        pa_variability_flag=False,
        pa_variability_deg_per_day=None,
        extrinsic_variability_flag=True,     # optical microlensing is ubiquitous in these
        lens_model_quality=lens_quality,
        provisional=True,
        references=refs,
        notes=note,
    )


def _radio_quad_no_delay(name, z_lens, z_source, sep, pol_pct, refs, note) -> QuadSystem:
    """Skeleton entry for a radio quad with polarimetry but no measured delays."""
    return QuadSystem(
        name=name,
        z_lens=z_lens,
        z_source=z_source,
        ref_image="A",
        images=[
            ImageSpec("A", 0.0, 0.0, 0.0, 0.0, False, 1.0, pol_pct, None, None, False, ""),
            ImageSpec("B", sep * 0.5, 0.0, 0.0, 99.0, False, 0.8, pol_pct, None, None, False, ""),
            ImageSpec("C", 0.0, sep * 0.5, 0.0, 99.0, False, 0.5, pol_pct, None, None, False, ""),
            ImageSpec("D", -sep * 0.4, -sep * 0.4, 0.0, 99.0, False, 0.2, None, None, None, False, ""),
        ],
        bands=[BandSpec("C", 5.0, 100.0, 2), BandSpec("X", 8.4, 100.0, 2)],
        radio_loud=True,
        pa_variability_flag=False,
        pa_variability_deg_per_day=None,
        extrinsic_variability_flag=True,
        lens_model_quality="good",
        provisional=True,
        references=refs,
        notes=note,
    )


def build_catalogue() -> List[QuadSystem]:
    """Full candidate list considered for the quad search."""
    cat: List[QuadSystem] = [_b1608(), _b1422(), _mg0414()]

    # --- optically selected quads with excellent delays, no radio polarimetry ---
    tdcosmo = [
        ("RX J1131-1231", 0.295, 0.658, 3.20, 1.5, "excellent",
         {"delays": "Tewes et al. 2013 A&A 556, A22", "model": "Suyu et al. 2014; Chen et al. 2019"}),
        ("WFI 2033-4723", 0.6575, 1.662, 2.53, 0.9, "excellent",
         {"delays": "Bonvin et al. 2019 A&A 629, A97", "model": "Rusu et al. 2020; TDCOSMO XX 2025"}),
        ("HE 0435-1223", 0.4546, 1.693, 2.50, 0.8, "excellent",
         {"delays": "Bonvin et al. 2017", "model": "Wong et al. 2017"}),
        ("PG 1115+080", 0.311, 1.722, 2.30, 1.5, "excellent",
         {"delays": "Bonvin et al. 2018", "model": "Chen et al. 2019"}),
        ("DES J0408-5354", 0.597, 2.375, 5.00, 0.5, "excellent",
         {"delays": "Courbin et al. 2018 A&A 609, A71", "model": "Shajib et al. 2020"}),
        ("WGD 2038-4008", 0.230, 0.777, 2.40, 2.0, "good",
         {"delays": "Millon et al. 2020 (TDCOSMO II)", "model": "Wong et al. 2024"}),
        ("SDSS J1433+6007", 0.407, 2.737, 4.10, 2.0, "good",
         {"delays": "TDCOSMO XXV", "model": "TDCOSMO XXV"}),
    ]
    for nm, zl, zs, sep, derr, lq, refs in tdcosmo:
        cat.append(_radio_quiet_quad(
            nm, zl, zs, sep, derr, lq, refs,
            "Optically selected: delays are the best available, but the source is "
            "radio-quiet, so there is no polarimetry and no RM. Fails C4 and C5.",
        ))
    # TDCOSMO XVII adds ~19 further quads with new optical delays; all are
    # radio-quiet and fail C4/C5 identically, so they are folded into this class
    # rather than enumerated.

    # --- radio quads with polarimetry but no measured delays -------------------
    radio_nodelay = [
        ("CLASS B2045+265", 0.867, 1.28, 1.90, 1.0,
         {"discovery": "Fassnacht et al. 1999 AJ 117, 658",
          "extrinsic variability": "Koopmans et al. 2003 ApJ 595, 712"},
         "Cusp quad; strong extrinsic variability, no reliable delay."),
        ("CLASS B1933+503", 0.755, 2.62, 1.20, 1.0,
         {"discovery": "Sykes et al. 1998 MNRAS 301, 310"},
         "Ten-image system (three source components); no delay."),
        ("CLASS B0128+437", 1.145, 3.12, 0.55, 0.5,
         {"discovery": "Phillips et al. 2000 MNRAS 319, L7"},
         "Scatter-broadened, small separation; no delay."),
        ("CLASS B1555+375", None, None, 0.43, 0.5,
         {"discovery": "Marlow et al. 1999 AJ 118, 654"},
         "No redshifts, no delay, sub-arcsecond separation."),
        ("CLASS B0712+472", 0.406, 1.34, 1.27, 1.0,
         {"discovery": "Jackson et al. 1998 MNRAS 296, 483"},
         "No delay measured."),
        ("MG J0751+2716", 0.350, 3.20, 0.70, 1.0,
         {"discovery": "Lehar et al. 1997 AJ 114, 48"},
         "Ring-dominated; no delay."),
        ("HS 0810+2554", 0.89, 1.51, 1.00, 0.5,
         {"radio": "Hartley et al. 2019 MNRAS 485, 3009"},
         "Radio-quiet quasar detected at microJy level; polarimetry not feasible."),
    ]
    for nm, zl, zs, sep, pol, refs, note in radio_nodelay:
        cat.append(_radio_quad_no_delay(
            nm, zl if zl is not None else np.nan, zs if zs is not None else np.nan,
            sep, pol, refs, note))

    return cat


# ----------------------------------------------------------------------------
# The five-criterion filter
# ----------------------------------------------------------------------------

CRITERION_LABELS = {
    "C1": "Image positions",
    "C2": "Time delays + sigma",
    "C3": "Redshifts / separation",
    "C4": "Multi-frequency polarimetry",
    "C5": "RM for every image",
}

# Thresholds, derived in the double-lens analysis and carried over unchanged.
DELAY_ERR_MAX_DAYS = 2.0        # so that r_src * sigma_dt stays below the quantum
N_BANDS_MIN = 3
POL_FRACTION_MIN_PCT = 1.0
SEPARATION_MIN_ARCSEC = 0.5     # below this, VLBI is mandatory


def evaluate_criteria(sys: QuadSystem) -> Dict[str, Dict]:
    """Apply the five criteria to one system.

    Returns a dict keyed by criterion with 'pass' (bool) and 'note' (str).
    """
    out: Dict[str, Dict] = {}

    # C1 -- image positions
    ok = not np.any(np.isnan(sys.positions()))
    note = "published astrometry" if not sys.provisional else "provisional astrometry"
    out["C1"] = {"pass": bool(ok), "note": note}

    # C2 -- time delays and their uncertainties
    if not sys.all_delays_measured():
        out["C2"] = {"pass": False, "note": "not all delays measured"}
    elif sys.worst_delay_err_days() > DELAY_ERR_MAX_DAYS:
        out["C2"] = {"pass": False,
                     "note": f"worst sigma_dt = {sys.worst_delay_err_days():.1f} d"}
    else:
        out["C2"] = {"pass": True,
                     "note": f"all measured, worst sigma_dt = {sys.worst_delay_err_days():.1f} d"}

    # C3 -- redshifts and separation
    have_z = np.isfinite(sys.z_lens) and np.isfinite(sys.z_source)
    sep = sys.max_separation_arcsec()
    ok = bool(have_z and sep > SEPARATION_MIN_ARCSEC)
    out["C3"] = {"pass": ok,
                 "note": f"z_l={sys.z_lens}, z_s={sys.z_source}, max sep={sep:.2f} arcsec"
                 if have_z else "redshift(s) missing"}

    # C4 -- multi-frequency polarimetry
    p_min = sys.min_pol_fraction_pct()
    if sys.n_bands() < N_BANDS_MIN:
        out["C4"] = {"pass": False, "note": f"only {sys.n_bands()} band(s) with polarimetry"}
    elif p_min is None:
        out["C4"] = {"pass": False, "note": "no polarisation detected in all images"}
    elif p_min < POL_FRACTION_MIN_PCT:
        out["C4"] = {"pass": False, "note": f"min p_L = {p_min:.1f} per cent"}
    else:
        out["C4"] = {"pass": True,
                     "note": f"{sys.n_bands()} bands, min p_L = {p_min:.1f} per cent"}

    # C5 -- rotation measure for every image.
    # Three states, because a published non-detection is genuinely different from
    # both a measurement and from no information at all:
    #   pass    -- every image has a measured RM
    #   partial -- every image has a published bound (a prior, not a detection)
    #   fail    -- neither
    n_rm = sys.n_RM_measured()
    n_con = sys.n_RM_constrained()
    n_img = len(sys.images)
    if n_rm == n_img:
        out["C5"] = {"pass": True, "partial": False,
                     "note": f"{n_rm}/{n_img} images with measured RM"}
    elif n_con == n_img:
        mu, sig = sys.RM_prior()
        out["C5"] = {"pass": False, "partial": True,
                     "note": f"bounds only: RM fitted for all {n_img} images, errors "
                             f"{np.min(sig):.0f}-{np.max(sig):.0f} rad/m^2, no detection"}
    else:
        out["C5"] = {"pass": False, "partial": False,
                     "note": f"{n_rm}/{n_img} measured, {n_con}/{n_img} bounded"}

    for k in out:
        out[k].setdefault("partial", False)
    return out


def score(sys: QuadSystem) -> float:
    """Number of criteria passed, a partial state counting a half.  A hard filter, reported as a score for
    ranking convenience only -- a system must pass ALL five to be usable."""
    return sum(1.0 if v["pass"] else (0.5 if v.get("partial") else 0.0)
               for v in evaluate_criteria(sys).values())


def rank_catalogue(cat: Optional[List[QuadSystem]] = None):
    """Return the catalogue sorted by score, with the criterion breakdown."""
    if cat is None:
        cat = build_catalogue()
    rows = []
    for s in cat:
        crit = evaluate_criteria(s)
        rows.append({
            "name": s.name,
            "score": score(s),
            "radio_loud": s.radio_loud,
            "pa_variable": s.pa_variability_flag,
            "criteria": crit,
            "system": s,
        })
    rows.sort(key=lambda r: (-r["score"], not r["radio_loud"], r["pa_variable"]))
    return rows


def print_ranking(rows=None) -> None:
    if rows is None:
        rows = rank_catalogue()
    header = f"{'#':>2}  {'System':<20}{'score':>6}  " + "  ".join(
        f"{k:>4}" for k in CRITERION_LABELS)
    print(header)
    print("-" * len(header))
    for i, r in enumerate(rows, 1):
        marks = "  ".join(
            f"{('PASS' if r['criteria'][k]['pass'] else ('bnd ' if r['criteria'][k].get('partial') else 'fail')):>4}"
            for k in CRITERION_LABELS)
        print(f"{i:>2}  {r['name']:<20}{r['score']:>6.1f}  {marks}")


# Convenience accessors used by the rest of the package -----------------------

def get_system(name: str) -> QuadSystem:
    for s in build_catalogue():
        if s.name == name:
            return s
    raise KeyError(name)


TARGET = "CLASS B1608+656"


if __name__ == "__main__":
    print_ranking()
    print()
    tgt = get_system(TARGET)
    print(f"Target: {tgt.name}")
    for k, v in evaluate_criteria(tgt).items():
        state = "PASS" if v["pass"] else ("BOUND" if v.get("partial") else "fail")
        print(f"  {k} {CRITERION_LABELS[k]:<30} {state:<5}  {v['note']}")
    if tgt.RM_galactic_rad_m2 is not None:
        c, h = tgt.RM_galactic_rad_m2
        print(f"\n  Galactic foreground RM = {c - h:+.0f} to {c + h:+.0f} rad/m^2 "
              f"(common mode; cancels in the image difference)")
