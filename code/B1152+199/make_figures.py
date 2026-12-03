"""
make_figures.py  (double-lens codebase, CLASS B1152+199)
=======================================================

THE single plotting file of the B1152+199 analysis (figures 5, 7, 9, 11), publication style, and the
redraw-from-cache entry point. Every figure is written as .png (600 dpi) and .pdf (vector,
Type-42 fonts). No figure carries a title, a figure number or explanatory prose: panels are
labelled (a), (b), ... and the captions in the Supplemental Material carry the explanation.

USAGE
    python make_figures.py              redraw figures 5, 7, 9, 11 from the caches (~20 s)
    python make_figures.py 9 11         redraw selected figures

    The driver run_b1152.py calls the functions defined here and writes the caches this file reads:
        caches/B1152+199/run_b1152_plot_cache.pkl         figures 5, 7, 11 (panels a, c)
        caches/B1152+199/budget_unified.json              figure 11 panel b (run_budget.py, unified Q,U-fit budget)
        caches/B1152+199/stokes_*_double.json             figure 9 (run_stokes_double.py)
        caches/B1608+656/micro_scenarios_v62.json         figure 9 (comparison with B1608+656)

OUTPUT FOLDER
    plots/supplemental_figures/B1152+199/   B1152_fig*.{pdf,png}. File names are set in FIGNAMES;
    figpath(key) returns the path.

NOTATION (in every figure label)
    Theta         polarization position angle of one image; Theta_0 at lambda^2 = 0;
                  Theta_{0,A}, Theta_{0,B} per image; Theta_{A1} ... per Faraday component
    Delta Theta   differential angle, Delta Theta = Theta_{0,A} - Theta_{0,B}; Delta Theta_1,
                  Delta Theta_2, Delta Theta_12 the 2012 component contrasts; Delta Theta_topo
                  the topological rotation
    chi           reserved for the chi^2 statistic; never an angle
    (Python identifiers such as chi_0_deg keep their historical names.)

REQUIREMENTS
    numpy, matplotlib, pandas; the codebase data modules. Runtime about 15 s on one core.
"""

import os, sys, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from b1152_data import CHI_QUANTUM_DEG
from nuisances_anc import FAMILY_COLORS, FAMILY_NAMES

from paths import CACHE_B1152, CACHE_B1608, CACHE_B1608_2DEF, CACHE_COMMON, SUPP_B1152

FIG_DOUBLE = SUPP_B1152                        # plots/supplemental_figures/B1152+199
FIG_PREFIX = "B1152_"

# Publication style
# ---------------------------------------------------------------------------------------
DOUBLE_COL = 7.0      # inches, full width

PUB_RC = {
    "figure.dpi": 160,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,          # TrueType: editable/subsettable by publishers
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "axes.spines.top": True,
    "axes.spines.right": True,
}
plt.rcParams.update(PUB_RC)

# Okabe-Ito colour-blind-safe palette
COL_A = "#0072B2"    # image A / blue
COL_B = "#D55E00"    # image B / vermillion
COL_FIT = "#009E73"  # bluish green
COL_REF = "#CC79A7"  # reddish purple
COL_GREY = "#555555"


def _minor(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def _panel_letters(fig):
    """Panel letters (a), (b), ... above the top-left corner of every main axis."""
    k = 0
    for ax in fig.axes:
        if getattr(ax, "_no_letter", False):
            continue
        ax.text(0.0, 1.02, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="bottom", ha="left")
        k += 1


def _save(fig, path):
    """Write both the raster and the vector version. Never call fig.savefig directly."""
    _panel_letters(fig)
    png = path if path.endswith(".png") else path + ".png"
    fig.savefig(png)
    fig.savefig(png[:-4] + ".pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Figure numbering in reading order (this revision). Every driver builds its output path
# with figpath(key); renumbering is done here and nowhere else.
# ---------------------------------------------------------------------------------------
FIGNAMES = {
    "estimator": "fig05_estimator_validation", "faraday_joint": "fig07_faraday_joint",
    "stokes_micro": "fig09_stokes_microlensing", "ladder": "fig11_nuisance_ladder",
}


def figpath(key: str) -> str:
    os.makedirs(FIG_DOUBLE, exist_ok=True)
    return os.path.join(FIG_DOUBLE, FIG_PREFIX + FIGNAMES[key] + ".png")


# =======================================================================================
# (5) A/N/C nuisance ladder
# =======================================================================================
def fig_nuisance_ladder(ladder_rows, budget, regime_rows, path):
    """Fig. S3. (a) closure test, cumulative injection against both fitters (no A2 rung: A2 is not a term of
    a same-epoch contrast); (b) unified Q,U-fit budget of one epoch from caches/B1152+199/budget_unified.json (run_budget.py):
    C1 drawn open and hatched, because the Q,U fit removes it and it enters no total; whiskers to the smooth
    source (A1) and to the upper end of the microlensing range (C2); (c) A1 against the delay."""
    ladder_rows = [r for r in ladder_rows if r["term"] != "A2"]
    budget_rows = budget["rows_one_epoch"]
    fig = plt.figure(figsize=(DOUBLE_COL, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.30)

    # --- top: cumulative injection vs what each fitter recovers -------------------------
    ax = fig.add_subplot(gs[0, :])
    terms = [r["term"] for r in ladder_rows]
    xx = np.arange(len(terms))
    truth = np.array([r["injected_topo_deg"] for r in ladder_rows])
    line = np.array([r["recovered_line_deg"] for r in ladder_rows])
    qu = np.array([r["recovered_qu_deg"] for r in ladder_rows])

    for i, r in enumerate(ladder_rows):
        ax.axvspan(i - 0.5, i + 0.5, color=FAMILY_COLORS[r["family"]], alpha=0.10, lw=0)
    ax.plot(xx, truth, "-", color=COL_GREY, lw=1.6, label="injected topological term")
    ax.plot(xx, line, "o-", ms=4.0, color=COL_B, lw=1.3, label=r"recovered, $\Theta(\lambda^2)$ line fit")
    ax.plot(xx, qu, "s-", ms=3.6, color=COL_FIT, lw=1.3, label="recovered, $Q,U$ fit")
    ax.axhspan(truth[0] - CHI_QUANTUM_DEG, truth[0] + CHI_QUANTUM_DEG,
               color=COL_A, alpha=0.16, zorder=0)
    ax.set_xticks(xx)
    ax.set_xticklabels(terms)
    ax.set_ylabel(r"recovered $\Delta\Theta$  [deg]")
    ax.set_xlim(-0.5, len(terms) - 0.5)
    handles = [plt.Line2D([], [], color=FAMILY_COLORS[f], lw=6, alpha=0.35,
                          label=f"{f} ({FAMILY_NAMES[f]})") for f in "ANC"]
    leg1 = ax.legend(loc="upper left", fontsize=6.8)
    ax.add_artist(leg1)
    ax.legend(handles=handles, loc="center", bbox_to_anchor=(0.47, 0.70), fontsize=6.5, ncol=3)
    _minor(ax)

    # --- bottom left: unified Q,U-fit budget of one epoch ---------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    keys = [r["term"] for r in budget_rows]
    vals = [max(r["effective_deg"], 1e-8) for r in budget_rows]
    yy = np.arange(len(keys))
    for y, r, v in zip(yy, budget_rows, vals):
        col = FAMILY_COLORS[r["family"]]
        if r["in_total"]:
            ax2.barh(y, v, color=col, alpha=0.9, height=0.68)
        else:                               # line-fit bias only, removed by the Q,U fit
            ax2.barh(y, v, facecolor="none", edgecolor=col, hatch="////", lw=0.9, height=0.68)
    amps = budget["amplitudes"]
    for key, hi in (("A1", amps["A1"]["high_deg"]), ("C2", amps["C2"]["upper_deg"])):
        i = keys.index(key)
        col = FAMILY_COLORS[budget_rows[i]["family"]]
        ax2.plot([vals[i], hi], [i, i], "-", color=col, lw=1.2)
        ax2.plot([hi], [i], "|", color=col, ms=7, mew=1.2)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(keys, fontsize=7)
    for y, r, v in zip(yy, budget_rows, vals):
        if not r["in_total"]:
            ax2.text(3e-8, y, "line fit only", fontsize=6.4, va="center", ha="left",
                     color=FAMILY_COLORS[r["family"]],
                     bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlim(1e-8, 1e2)
    ax2.axvline(CHI_QUANTUM_DEG, color=COL_REF, lw=1.3)
    ax2.text(CHI_QUANTUM_DEG * 1.3, 0.1, r"$\alpha_{\rm EM}/2$",
             fontsize=6.6, color=COL_REF, va="center")
    ax2.set_xlabel("contribution to $\\Delta\\Theta$, one epoch  [deg]")

    # --- bottom right: A1 against the delay, both source benchmarks -----------------------
    ax3 = fig.add_subplot(gs[1, 1])
    import unified_nuisances as UN
    from b1152_data import GEOMETRY
    dt = np.exp(np.linspace(np.log(1.0), np.log(400.0), 300))                # observed delay, d
    for src, ls, lab in ((UN.SOURCE_LOW, "-", r"rough source, $\sigma_\infty=1.09^\circ$"),
                         (UN.SOURCE_HIGH, "--", r"smooth source, $\sigma_\infty=6.0^\circ$")):
        ax3.loglog(dt, UN.a1_rms_deg(dt, GEOMETRY.z_qso, src), ls, color=COL_A, lw=1.4, label=lab)
    dt_f = GEOMETRY.delay_obs_days
    err = GEOMETRY.delay_emit_err_days * (1.0 + GEOMETRY.z_qso)          # 20% model range, observed frame
    ax3.axvspan(dt_f - err, dt_f + err, color=COL_B, alpha=0.18, lw=0)
    ax3.axvline(dt_f, color=COL_B, lw=1.2, label=rf"model delay, $\Delta t={dt_f:.1f}$ d")
    ax3.axhline(CHI_QUANTUM_DEG, color=COL_REF, lw=1.1, label=r"$\alpha_{\rm EM}/2$")
    ax3.set_xlabel(r"observed time delay $\Delta t$  [d]")
    ax3.set_ylabel(r"A1 per epoch  [deg]")
    ax3.set_xlim(1.0, 400.0); ax3.set_ylim(0.03, 30.0)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, fontsize=5.8, columnspacing=0.8)

    _save(fig, path)


# =======================================================================================
# (5) reproduction versus validation of the signal estimator
# =======================================================================================
def fig_estimator_validation(conv_rows, inj, st_inj, e6, t12, path):
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 2.55),
                             gridspec_kw={"wspace": 0.36, "width_ratios": [0.8, 1.1, 1.25]})
    # (a) conversion between quoted error and von Mises concentration
    ax = axes[0]
    sq = np.array([r["sigma_quoted"] for r in conv_rows]); o = np.argsort(sq)
    rp = np.array([r["ratio_published"] for r in conv_rows])[o]
    rm = np.array([r["ratio_matched"] for r in conv_rows])[o]
    ax.plot(sq[o], rp, "s-", color=COL_B, ms=3.2, lw=1.0, label=r"$\kappa=\sigma^{-2}$")
    ax.plot(sq[o], rm, "o-", color=COL_A, ms=3.2, lw=1.0, label=r"matched $\kappa$")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log"); ax.set_ylim(0, 1.45)
    ax.set_xlabel(r"quoted $\sigma$  [deg]")
    ax.set_ylabel(r"realized 68% half-width $/\,\sigma$")
    ax.legend(loc="upper left", fontsize=6.3)
    # (b) injection of a common rotation of image A
    ax = axes[1]
    d = np.array(inj["deltas"]); m = inj["matched"]["medians"]
    sty = [("theta_1", r"$\Delta\Theta_1$", COL_A, "-"), ("theta_2", r"$\Delta\Theta_2$", COL_FIT, "--"),
           ("theta_12", r"$\Delta\Theta_{12}$", COL_GREY, "-"),
           ("published", "published estimator", COL_B, "-."),
           ("signal", "signal estimator", "k", ":")]
    for k, lab, c, ls in sty:
        y = np.array(m[k]); y = y - y[np.argmin(abs(d))]
        ax.plot(d, y, ls, color=c, lw=1.1, label=lab)
    ds = np.array(st_inj["delta"])
    for k, c, mk in (("theta_1", COL_A, "o"), ("theta_2", COL_FIT, "^"), ("theta_12", COL_GREY, "s")):
        y = np.array(st_inj[k]); ref = np.mean(y[ds == 0]) if np.any(ds == 0) else 0.0
        ax.plot(ds, y - ref, mk, color=c, ms=2.6, mfc="none", mew=0.7)
    ax.plot([], [], "o", color=COL_GREY, ms=2.6, mfc="none", mew=0.7, label="Stokes-level fits")
    ax.set_xlabel(r"injected common rotation $\delta$  [deg]")
    ax.set_ylabel(r"recovered shift  [deg]")
    ax.set_xlim(-16, 16); ax.set_ylim(-19, 19)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=2.2)
    _minor(ax)
    # (c) archival epoch under the three definitions
    ax = axes[2]
    for k, lab, c, a in (("reproduction", r"published $\kappa$, published estimator", COL_B, 0.35),
                         ("conversion", r"matched $\kappa$, published estimator", COL_GREY, 0.25),
                         ("validated", r"matched $\kappa$, signal estimator", COL_A, 0.35)):
        ax.hist(e6[k], bins=160, range=(-45, 45), density=True, histtype="stepfilled",
                color=c, alpha=a, edgecolor=c, lw=0.7, label=lab)
    ax.errorbar([t12["median"]], [0.165], xerr=[[t12["median"] - t12["lo68"]],
                [t12["hi68"] - t12["median"]]], fmt="D", color=COL_REF, ms=3, lw=0.9,
                capsize=2, label=r"$\Delta\Theta_{12}$, 68%")
    ax.axvline(0, color="k", lw=0.6, alpha=0.5)
    ax.set_xlim(-45, 45); ax.set_ylim(0, 0.30)
    ax.set_xlabel(r"$\Delta\Theta$ (2012 epoch)  [deg]")
    ax.set_ylabel("probability density")
    ax.legend(loc="upper left", fontsize=5.5)
    _minor(ax)
    _save(fig, path)


# =======================================================================================
# (13) revision 4: built-in anticorrelation, prior sensitivity
# =======================================================================================
PRIOR_SHORT = {"flat (rev. 3 grid)": "flat", "flat, grid x0.5": "flat, range ×0.5",
               "flat, grid x2": "flat, range ×2", "log-uniform": "log-uniform",
               "half-normal (quoted scale)": "half-normal", "half-Cauchy (quoted scale)": "half-Cauchy",
               "half-normal (3x quoted)": "half-normal ×3"}


def fig_faraday_joint(ftab, bcorr, pscan, priors, path):
    fig = plt.figure(figsize=(DOUBLE_COL, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.95)
    # (a) observed correlation against the null distribution of the derotation alone
    ax = fig.add_subplot(gs[0])
    labs = {"a": "image A", "b": "image B", "diff": "A − B"}
    for i, key in enumerate(("a", "b", "diff")):
        y = 2 - i
        r0 = bcorr[key]["tau=0"]
        rt = [v for k, v in bcorr[key].items() if k.startswith("tau=") and k != "tau=0"][0]
        ax.plot([r0["q05"], r0["q95"]], [y + 0.12, y + 0.12], "-", color=COL_GREY, lw=3.0, alpha=0.55,
                solid_capstyle="butt", label="quoted errors only" if i == 0 else None)
        ax.plot([rt["q05"], rt["q95"]], [y - 0.12, y - 0.12], "-", color=COL_FIT, lw=3.0, alpha=0.55,
                solid_capstyle="butt", label="with absorbed change" if i == 0 else None)
        ax.plot(r0["median_sample"], y + 0.12, "|", color="k", ms=8)
        ax.plot(rt["median_sample"], y - 0.12, "|", color="k", ms=8)
        ax.plot(bcorr[key]["observed"], y, "D", color=COL_B, ms=5, zorder=5,
                label="observed" if i == 0 else None)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([labs[k] for k in ("a", "b", "diff")])
    ax.set_xlim(-1.02, 0.75); ax.set_ylim(-0.6, 3.45)
    ax.set_xlabel(r"corr$(\mathrm{RM},\ \Theta_0)$, five epochs")
    ax.legend(loc="upper left", fontsize=5.4, ncol=1, handlelength=1.0, borderaxespad=0.15, labelspacing=0.25)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    # (b) scales and inflation under each prior
    ax = fig.add_subplot(gs[1])
    yy = np.arange(len(priors))[::-1]
    for y, pr in zip(yy, priors):
        r = pscan[pr]
        ax.errorbar(r["s"]["median"], y + 0.15, xerr=[[r["s"]["median"] - r["s"]["q16"]], [r["s"]["q84"] - r["s"]["median"]]],
                    fmt="o", ms=3.5, color=COL_A, elinewidth=0.9, capsize=0, label=r"$s$ [rad m$^{-2}$]" if y == yy[0] else None)
        ax.plot(r["inflation_median_deg"], y - 0.15, "s", ms=4, color=COL_B,
                label="inflation [deg]" if y == yy[0] else None)
    ax.set_yticks(yy); ax.set_yticklabels([PRIOR_SHORT[p] for p in priors], fontsize=6.5)
    ax.set_xlabel("posterior median (16–84%)")
    ax.set_ylim(-0.7, len(priors) + 0.9); ax.set_xlim(0, 50)
    ax.legend(loc="upper right", fontsize=5.6, handlelength=1.0, borderaxespad=0.2)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    # (c) six-epoch result under each prior, joint covariance and independent inflation
    ax = fig.add_subplot(gs[2])
    for y, pr in zip(yy, priors):
        for dy, which, col in ((0.15, "joint", COL_A), (-0.15, "independent", COL_GREY)):
            r = pscan[pr][f"six_{which}"]
            ax.plot([r["lo95"], r["UL95_signed"]], [y + dy, y + dy], "-", color=col, lw=1.2)
            ax.plot(r["median"], y + dy, "o", color=col, ms=3.2)
            ax.plot(r["abs95"], y + dy, "v", color=COL_B if which == "joint" else COL_GREY, ms=4.2, zorder=5, mfc=COL_B if which == "joint" else "none")
    ax.plot([0, 0], [-0.7, len(priors) - 0.5], color=COL_GREY, lw=0.6, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels([])
    ax.set_ylim(-0.7, len(priors) + 1.6); ax.set_xlim(-11, 13.5)
    ax.set_xlabel(r"six-epoch $\Delta\Theta$  [deg]")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL_A, marker="o", ms=3, lw=1.2, label="joint, central 95%"),
         Line2D([], [], color=COL_GREY, marker="o", ms=3, lw=1.2, label="independent, central 95%"),
         Line2D([], [], color=COL_B, marker="v", ls="none", ms=4, label=r"$|\Delta\Theta|$ 95th pct., joint"),
         Line2D([], [], color=COL_GREY, marker="v", ls="none", ms=4, mfc="none", label=r"$|\Delta\Theta|$ 95th pct., indep.")]
    ax.legend(handles=h, loc="upper center", fontsize=5.4, ncol=1, handlelength=1.4, borderaxespad=0.2)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    _save(fig, path)


# =======================================================================================
# (15) revision 4: Stokes-map microlensing of B1152+199, cross-checked with B1608+656 (v6.2)
# =======================================================================================
FAM_STYLE = {"ordered_two": (COL_A, "-", "two components, $d = 5\\sigma$, $\\Delta\\Theta_{\\mathrm{c}} = 30^{\\circ}$"),
             "ordered_gradient": (COL_FIT, "-", r"gradient, $\beta = 0.35$"),
             "ordered_gradient_1": (COL_FIT, "--", r"gradient, $\beta = 1$"),
             "tangled_thick": (COL_B, "-", r"tangled, $\sigma/\ell_{\mathrm{c}} = 2.5$"),
             "tangled_thin": (COL_REF, "-", r"tangled, $\sigma/\ell_{\mathrm{c}} = 16$")}
# Quad v6.2 per-family calibration (maps at the B1608+656 macro models, pooled), at s/R_E = 0.25,
# 0.5, 1, 2 (two components, gradient, tangled thick) and 0.25, 1 (tangled thin)
def _quad_cf():
    """v2.0: map-to-first-order calibration of B1608+656 per family, pooled over images, read from the quad's
    current Stokes table (two-deflector macro-model), so that panel (b) never carries stale constants."""
    import json as _j
    t = _j.load(open(os.path.join(CACHE_B1608, "micro_scenarios_v62.json")))
    return {fam: ([c["s_RE"] for c in t["calibration"][fam]], [c["C"] for c in t["calibration"][fam]])
            for fam in ("ordered_two", "ordered_gradient", "tangled_thick", "tangled_thin")}


QUAD_CF = _quad_cf()
# Same engine, B1608+656 image A macro model (kappa, gamma) = (0.4855, 0.4598): exact first order over
# scalar prescription at phi = 0, 45, 90, 135 deg (computed in this codebase, stage crosscheck)
def _tb_bounds_sigma():
    """v2.0: lower bounds on the per-axis Gaussian width sigma (pc) of the emitting region of image A,
    from caches/common/size_bounds.json (run_size_bounds.py): 'total' uses the total flux of the VLBI core
    (the emitting component), 'pol' the polarized flux alone (weaker, conditional on a compact
    polarized sub-component). Order: (T_b, delta) = (4.1e10, 1), (4.1e10, 10), (1e12, 1), (1e12, 10)."""
    import json as _j
    b = _j.load(open(os.path.join(CACHE_COMMON, "size_bounds.json")))["B1152+199"]
    return [e["sigma_min_pc"] for e in b["total"]], [e["sigma_min_pc"] for e in b["pol"]]


TB_SIGMA_TOTAL, TB_SIGMA_POL = _tb_bounds_sigma()


def fig_stokes_microlensing(table, fo, cross, path):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(DOUBLE_COL, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.0, 1.0], wspace=0.36, bottom=0.265, top=0.95)
    # (a) differential offset against the rms radius of the polarized structure
    ax = fig.add_subplot(gs[0])
    sig = np.array(table["sigma_pc"])
    for fam, (col, ls, lab) in FAM_STYLE.items():
        if fam == "ordered_gradient_1":
            continue
        g = table["grid"]
        band = np.array([g[f"{fam}|{fs:g}|{m:g}"]["diff_deg"] for fs in (0.1, 0.2, 0.3) for m in (0.1, 0.3, 1.0)])
        ax.fill_between(sig, band.min(0), band.max(0), color=col, alpha=0.13, lw=0)
        ax.loglog(sig, g[f"{fam}|0.2|0.3"]["diff_deg"], ls, color=col, lw=1.2, label=lab)
    # size lower bounds, each labelled by its (T_b, delta); neighbouring labels alternate between two rows
    tbl = [r"$10^{12}$ K, $\delta$=10", r"$10^{12}$ K, $\delta$=1", r"$4.1{\times}10^{10}$ K, $\delta$=10",
           r"$4.1{\times}10^{10}$ K, $\delta$=1"]
    key = {(4.1e10, 1): 3, (4.1e10, 10): 2, (1e12, 1): 1, (1e12, 10): 0}
    bounds = [(r, "-", 0.9, "0.15", key[o]) for r, o in zip(TB_SIGMA_TOTAL, ((4.1e10, 1), (4.1e10, 10), (1e12, 1), (1e12, 10)))]
    bounds += [(r, ":", 0.8, "0.4", key[o]) for r, o in zip(TB_SIGMA_POL, ((4.1e10, 1), (4.1e10, 10), (1e12, 1), (1e12, 10)))]
    for k, (r, ls_, lw_, tc, j) in enumerate(sorted(bounds)):
        y0, y1 = (45, 2.0e3) if k % 2 == 0 else (2.6e3, 2.5e5)
        ax.plot([r] * 2, [1e-3, y1], color=COL_GREY, lw=lw_, ls=ls_)
        ax.text(r * 1.05, y0, tbl[j], rotation=90, fontsize=5.2, ha="left", va="bottom", color=tc)
    ax.axhline(CHI_QUANTUM_DEG, color="k", lw=0.8, ls="-.")
    ax.set_xlim(1e-3, 10); ax.set_ylim(1e-3, 3e5)
    ax.set_xlabel(r"width $\sigma$ of the polarized region  [pc]", fontsize=8)
    ax.set_ylabel(r"rms of $\delta\Theta_{A} - \delta\Theta_{B}$  [deg]")
    ax.text(1.3e-3, CHI_QUANTUM_DEG * 1.25, r"$\alpha_{\mathrm{EM}}/2$", fontsize=6.5, ha="left", va="bottom")
    # (b) calibration map / first order per family, B1152+199 images, with B1608+656
    ax = fig.add_subplot(gs[1])
    for fam in ("ordered_two", "ordered_gradient", "tangled_thick", "tangled_thin"):
        col = FAM_STYLE[fam][0]
        for img, mk in (("A", "o"), ("B", "s")):
            c = table["calibration"][f"{fam}|{img}|0.2"]
            ss = np.array(sorted(float(k) for k in c)); cc = np.array([c[f"{x:g}"]["C"] for x in ss])
            ax.semilogx(ss, cc, mk + "-", color=col, ms=3, lw=0.9, mfc="none" if img == "B" else col)
        qs, qc = QUAD_CF[fam]
        ax.semilogx(qs, qc, "x", color=col, ms=5, mew=1.2)
    ax.axhline(1.0, color=COL_GREY, lw=0.6, ls=":")
    ax.set_xlabel(r"structure scale $s/R_{\mathrm{E}}$")
    ax.set_ylabel(r"$C_{F}$ = map rms / first order")
    ax.set_ylim(0, 1.45); ax.set_xlim(0.18, 11)

    # (c) exact first order over the scalar prescription against orientation
    ax = fig.add_subplot(gs[2])
    phis = [0, 45, 90, 135]
    for img, mk in (("A", "o"), ("B", "s")):
        for kind, col in (("two|5|1|30", COL_A), ("grad|0.35", COL_FIT)):
            r = fo["summary"][f"{img}|{kind}"]["ratio_fo_scalar"]
            ax.plot(phis, r, mk + "-", color=col, ms=3.5, lw=0.9, mfc="none" if img == "B" else col)
    # v2.0: B1608+656 image A of the two-deflector macro-model (computed here, a few seconds)
    import json as _j
    from microlens_stokes import Source as _S, first_order_rms as _fo, scalar_prescription as _sp, g_eff as _ge
    _lm = {d["image"]: d for d in _j.load(open(os.path.join(CACHE_B1608_2DEF, "micro_lensmodel.json")))["images"]}
    _k, _g = _lm["A"]["kappa"], _lm["A"]["gamma"]; _G = _ge(_k, _g); qa = {}
    for p_ in phis:
        for nm_, src_ in (("two", _S.two(1.0, 5.0, 1.0, 30.0, p_, p=1.0)), ("grad", _S.gradient(1.0, 0.35, p_, p=1.0))):
            qa[f"A_{nm_}_phi{p_}"] = _fo(_k, _g, 1.0, src_, n_theta=8000)["dTheta_rms_rad"] / _sp(_k, _g, 1.0, src_, _G)
    ax.plot(phis, [qa[f"A_two_phi{p}"] for p in phis], "x--", color=COL_A, ms=5, lw=0.7)
    ax.plot(phis, [qa[f"A_grad_phi{p}"] for p in phis], "x--", color=COL_FIT, ms=5, lw=0.7)
    ax.axhline(1.0, color=COL_GREY, lw=0.6, ls=":")
    ax.set_xticks(phis); ax.set_xlabel(r"orientation $\phi$  [deg]")
    ax.set_ylabel("exact first order / scalar")
    ax.set_ylim(0, 2.6)
    # one key for all three panels, below them: structure families (colour) and images (marker)
    h = [Line2D([], [], color=c, ls=l, lw=1.2, label=t) for f, (c, l, t) in FAM_STYLE.items() if f != "ordered_gradient_1"]
    h += [Line2D([], [], color="k", marker="o", ms=3, lw=0.9, label="B1152+199, image A (b, c)"),
          Line2D([], [], color="k", marker="s", ms=3, lw=0.9, mfc="none", label="B1152+199, image B (b, c)"),
          Line2D([], [], color="k", marker="x", ls="--", ms=5, lw=0.7, label="B1608+656: pooled (b), image A (c)"),
          Line2D([], [], color=COL_GREY, lw=0.9, label=r"lower bound on $\sigma$, total flux (a)"),
          Line2D([], [], color=COL_GREY, lw=0.8, ls=":", label=r"lower bound on $\sigma$, polarized flux (a)"),
          Line2D([], [], color="k", lw=0.8, ls="-.", label=r"$\alpha_{\mathrm{EM}}/2$ (a)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.5, frameon=False,
               handlelength=2.0, columnspacing=1.4, labelspacing=0.35)
    _save(fig, path)


# =======================================================================================
# Redraw from caches
# =======================================================================================
_STAGE1 = {"fig_estimator_validation": 5, "fig_nuisance_ladder": 11, "fig_faraday_joint": 7}
_STAGE1_KEY = {"fig_estimator_validation": "estimator", "fig_nuisance_ladder": "ladder",
               "fig_faraday_joint": "faraday_joint"}
FINAL = (5, 7, 9, 11)          # the figures of the Supplemental Material drawn by this file


def _replay(pkl, table, wanted):
    with open(os.path.join(CACHE_B1152, pkl), "rb") as fh:
        for name, args, kw in pickle.load(fh):
            if table.get(name) in wanted:
                # the cached output path is replaced by the path of the figure in the plots folder
                args = tuple(figpath(_STAGE1_KEY[name]) if isinstance(a, str) and a.endswith((".png", ".pdf"))
                             else a for a in args)
                if name == "fig_nuisance_ladder":            # budget panel from run_budget.py, not the pickle
                    with open(os.path.join(CACHE_B1152, "budget_unified.json")) as fh:
                        args = (args[0], json.load(fh)) + tuple(args[2:])
                globals()[name](*args, **kw)


def main(wanted=None):
    wanted = set(FINAL) if not wanted else set(wanted) & set(FINAL)
    os.makedirs(FIG_DOUBLE, exist_ok=True)
    if wanted & set(_STAGE1.values()):
        _replay("run_b1152_plot_cache.pkl", _STAGE1, wanted)
    if 9 in wanted:
        cj = lambda n: json.load(open(os.path.join(CACHE_B1152, n)))
        fig_stokes_microlensing(cj("stokes_table_double.json"), cj("stokes_fo_double.json"),
                                cj("stokes_crosscheck_double.json"), figpath("stokes_micro"))
    print("figures redrawn:", sorted(wanted))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
