"""
make_figures_quantization.py  (quantization test)  version 4.1
===============================================================

The plotting file of the quantization test: Figs. QT_fig13 to QT_fig17 of the Supplemental
Material, publication style, and the redraw-from-cache entry point. Every figure is written as
.png (600 dpi) and .pdf (vector, Type-42 fonts). No figure carries a title, a figure number or
explanatory prose: panels are labelled (a), (b), ... only when a figure has more than one panel,
and the captions carry the explanation.

USAGE
    python make_figures_quantization.py           redraw figures 13-17 from the caches (~15 s)
    python make_figures_quantization.py 13 16     redraw selected figures

    The computation drivers call the functions defined here and write the caches this file reads:
        caches/common/degeneracy_cache.pkl          figure 13     (run_degeneracy.py)
        (pure geometry)                             figure 14
        caches/common/quantization_cache_v2.json    figures 15-17 (run_quantization.py; blocks B-F)
    No Monte Carlo is run here. Figures 14-16 also print their check tables to stdout
    (figure 14: image coordinates and f1 from the code and from the hull formula; figure 15:
    low-sigma slopes of log10(1 - AUC); figure 16: N_t at which each curve reaches AUC = 0.9).

OPTIONS
    Figure numbers on the command line (13 14 15 16 17); none means all of them.

OUTPUT FOLDER
    plots/supplemental_figures/common/, file names QT_ + FIGNAMES[key]; figpath(key) returns the path.

HARDWARE / RUNTIME
    Any laptop; one core, < 1 GB memory, about 15 s for all figures.

CHANGES
    4.1 (2 Dec 2026)  Figures 13-16 restructured:
        13  fig13_degeneracy_real: one panel; the single-quad AUC panel is dropped.
        14  fig14_winding_patterns: f1 with three decimals; panel (c) in n_img and
            "number of partitions"; coordinates and f1 check printed.
        15  fig15_single_system: (a) AUC against sigma/sigma_a, (b) AUC_max against n_img;
            one legend below both panels. The low-sigma slopes are printed.
        16  fig16_common_quantum: q/sigma = 2, 3, 4, 8.35 and the single-system ceiling of
            the cross quad.
        All figure text: "threaded" replaces "pierced"; axis symbols as in the paper.
    4.0  revision 4 of the quantization test.

NOTATION (in every figure label)
    Theta         polarization position angle of one image
    Delta Theta   difference of two position angles; Delta Theta_topo the topological rotation
    chi           reserved for the chi^2 statistic; never an angle
    (Python identifiers such as CHI_QUANTUM_DEG keep their historical names.)

REQUIREMENTS
    numpy, matplotlib; unified_constants.py, quant_geometry.py, paths.py.
"""

import os, sys, json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from unified_constants import CHI_QUANTUM_DEG, string_crossing_probability

from paths import CACHE_COMMON, SUPP_COMMON

FIG_QUANT = SUPP_COMMON                      # plots/supplemental_figures/common
FIG_PREFIX = "QT_"                           # quantization-test figures of the Supplemental Material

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
    """Panel letters (a), (b), ... above the top-left corner of every main axis; none when
    the figure has a single main axis."""
    main = [ax for ax in fig.axes if not getattr(ax, "_no_letter", False)]
    if len(main) < 2:
        return
    for k, ax in enumerate(main):
        ax.text(0.0, 1.02, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="bottom", ha="left")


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
    "degeneracy": "fig13_degeneracy_real", "winding": "fig14_winding_patterns",
    "single_system": "fig15_single_system",
    "common_quantum": "fig16_common_quantum",
    "conditional": "fig17_conditional_reach",
}


def figpath(key: str) -> str:
    os.makedirs(FIG_QUANT, exist_ok=True)
    return os.path.join(FIG_QUANT, FIG_PREFIX + FIGNAMES[key] + ".png")


# =======================================================================================
# Figure 13: degeneracy on the real six-epoch data (one panel)
# =======================================================================================
def fig_degeneracy_real(df_deg, slope, sigma_6ep, measured_median,
                        df_auc=None, string_stat=None, nuis_stat=None, path=None, legacy=None,
                        ceiling=0.706):
    """One panel: recovered Delta Theta against the injected achromatic offset. The arguments
    df_auc, string_stat, nuis_stat, legacy and ceiling belonged to the single-quad AUC panel
    (dropped in version 4.1); they are accepted so that cached argument lists still replay."""
    fig, ax = plt.subplots(1, 1, figsize=(0.55 * DOUBLE_COL, 0.55 * DOUBLE_COL / 1.2))

    x = df_deg["nuisance_deg"].values
    y = df_deg["recovered"].values
    ax.plot(x, x + measured_median, "-", color=COL_GREY, lw=1.1, zorder=2,
            label="unit slope")
    ax.axhline(measured_median, color=COL_REF, ls=":", lw=1.0, zorder=2)
    ax.plot([0], [measured_median], "*", ms=12, color=COL_REF, zorder=6,
            label="measured")
    ax.errorbar(x, y, yerr=sigma_6ep, fmt="o", ms=3.4, color=COL_B, elinewidth=0.7,
                capsize=0, zorder=4, label="injected")
    ax.axhspan(-CHI_QUANTUM_DEG * 8 / 3, CHI_QUANTUM_DEG * 8 / 3,
               color=COL_FIT, alpha=0.22, zorder=0)
    ax.axhline(CHI_QUANTUM_DEG * 8 / 3, color=COL_FIT, ls="--", lw=1.0)
    ax.axhline(-CHI_QUANTUM_DEG * 8 / 3, color=COL_FIT, ls="--", lw=1.0)
    # below the band, right of the last error bar that reaches it (clear of every bar)
    ax.text(3.15, -CHI_QUANTUM_DEG * 8 / 3 - 0.95, r"$\mathcal{A}_E=\pm 8/3$", fontsize=7.5, color=COL_FIT,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=7)
    ax.set_xlabel("injected achromatic nuisance  [deg]")
    ax.set_ylabel(r"recovered $\Delta\Theta$  [deg]")
    ax.legend(loc="upper left", fontsize=7.5, borderaxespad=0.8)
    _minor(ax)
    _save(fig, path)


# =======================================================================================
# Figures 15-18: single system, ceiling and stacking, conditional and unconditional reach
# =======================================================================================
CFG_STYLE = {"cross": (COL_A, "-"), "fold": (COL_FIT, "-"), "cusp": (COL_B, "-"),
             "ring4+center": (COL_REF, "--"), "ring6": ("#E69F00", "-."), "ring8": ("#555555", ":")}
CFG_LABEL = {"cross": "cross quad", "fold": "fold quad", "cusp": "cusp quad",
             "ring4+center": "quad + central image", "ring6": r"ring, $n_{\mathrm{img}}=6$",
             "ring8": r"ring, $n_{\mathrm{img}}=8$"}
QUAD_DX = {"cross": -0.15, "fold": 0.0, "cusp": 0.15}     # horizontal offsets of the n_img = 4 markers


def single_system_slopes(B, floor=1e-4):
    """Slope of log10(1 - AUC) against log10(sigma/sigma_a) over the lowest decade of
    sigma/sigma_a in which 1 - AUC > floor, for every configuration of cache block B.
    Returns {config: (slope, ratio_lo, ratio_hi, n_points)}."""
    r = np.array(B["ratio"]); out = {}
    for name in B["configs"]:
        a = 1.0 - np.array(B["auc"][name])
        ok = a > floor
        lo = r[np.argmax(ok)]
        sel = ok & (r <= lo * 10.0 * (1 + 1e-9))
        s = np.polyfit(np.log10(r[sel]), np.log10(a[sel]), 1)[0]
        out[name] = (float(s), float(r[sel][0]), float(r[sel][-1]), int(sel.sum()))
    return out


def fig_single_system(B, C, path):
    """Figure 15: one system. (a) AUC against per-image scatter sigma/sigma_a (cache block B);
    (b) AUC_max against one anomalous image as a function of n_img (cache block C).
    One legend below both panels. Prints the low-sigma slopes of log10(1 - AUC)."""
    from matplotlib.legend_handler import HandlerTuple
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.0), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    r = np.array(B["ratio"]); h_line = {}
    for name in B["configs"]:
        cc, ls = CFG_STYLE[name]; a = np.array(B["auc"][name])
        h_line[name], = ax.semilogx(r, a, ls, color=cc, lw=1.5)
    ax.axhline(0.5, color=COL_GREY, ls="--", lw=0.8)
    ax.text(0.0065, 0.505, "no separation", color=COL_GREY, fontsize=7, ha="left", va="bottom")
    ax.set_ylim(0.45, 1.01)
    ax.set_xlabel(r"$\sigma/\sigma_a$")
    ax.set_ylabel(r"$\mathrm{AUC}$")
    _minor(ax); ax.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs="auto"))

    ax2 = axes[1]
    rows = C["rows"]
    rings = sorted([x for x in rows if x["config"].startswith("ring") and "+" not in x["config"]],
                   key=lambda x: x["n"])
    cent = sorted([x for x in rows if "+center" in x["config"]], key=lambda x: x["n"])
    h_ring, = ax2.plot([x["n"] for x in rings], [x["analytic"] for x in rings], "-", color="k", lw=1.5)
    h_cent, = ax2.plot([x["n"] for x in cent], [x["analytic"] for x in cent], "s--", color=COL_REF,
                       lw=1.2, ms=3.5)
    mc = [x for x in rows if "mc" in x]
    h_mc, = ax2.plot([x["n"] for x in mc], [x["mc"] for x in mc], "o", color=COL_GREY, ms=5.5,
                     mfc="none", mew=0.9, zorder=5)
    h_quad = {}
    for name, dx in QUAD_DX.items():
        cc = CFG_STYLE[name][0]
        x = [v for v in rows if v["config"] == name][0]
        h_quad[name], = ax2.plot([4 + dx], [x["analytic"]], "D", color=cc, ms=5, zorder=6)
    ax2.set_xlabel(r"$n_{\mathrm{img}}$")
    ax2.set_ylabel(r"$\mathrm{AUC}_{\max}$")
    ax2.set_xticks(range(3, 13))
    ax2.set_ylim(0.45, 1.01)
    ax2.yaxis.set_minor_locator(AutoMinorLocator())

    handles = [(h_line[n], h_quad[n]) for n in QUAD_DX] + [h_line[n] for n in ("ring4+center", "ring6", "ring8")]
    labels = [CFG_LABEL[n] for n in QUAD_DX] + [CFG_LABEL[n] for n in ("ring4+center", "ring6", "ring8")]
    handles += [h_ring, h_cent, h_mc]
    labels += [r"ring, $1-f_1/2$", "ring + central image", "simulated systems"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               fontsize=7, frameon=False, handlelength=2.6, columnspacing=1.6,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})

    print("figure 15: slope of log10(1 - AUC) vs log10(sigma/sigma_a), lowest decade with 1 - AUC > 1e-4")
    print(f"   {'configuration':15s} {'n_img':>5s} {'expected':>8s} {'slope':>7s}   fit range sigma/sigma_a")
    n_img = {"cross": 4, "fold": 4, "cusp": 4, "ring4+center": 5, "ring6": 6, "ring8": 8}
    for name, (s, lo, hi, k) in single_system_slopes(B).items():
        print(f"   {name:15s} {n_img[name]:5d} {n_img[name] - 2:8d} {s:7.3f}   {lo:.4f}-{hi:.4f} ({k} points)")
    _save(fig, path)


def fig_common_quantum(D, path, ceiling=None):
    """Figure 16: AUC against one anomalous image per system for N_t threaded cross quads
    combined with a common quantum (cache block D), with the single-system ceiling of the
    cross quad (cache block C, passed as ceiling). Prints the N_t at which AUC reaches 0.9."""
    fig, ax = plt.subplots(1, 1, figsize=(0.55 * DOUBLE_COL, 0.55 * DOUBLE_COL / 1.2))
    print("figure 16: N_t at which AUC first reaches 0.9 (log-linear interpolation; first grid point)")
    for qs, cc, mk in [(8.35, COL_A, "o"), (4.0, "#E69F00", "^"), (3.0, COL_FIT, "s"), (2.0, COL_B, "v")]:
        rr = sorted([x for x in D["rows"] if x["q_over_sigma"] == qs], key=lambda x: x["N"])
        if not rr:
            raise SystemExit(f"cache block D has no row with q/sigma = {qs}")
        N = [x["N"] for x in rr]; A = [x["auc_out"] for x in rr]
        ax.semilogx(N, A, "-", color=cc, lw=1.4, marker=mk, ms=3.5, label=rf"$q/\sigma={qs:g}$")
        first = next((n for n, a in zip(N, A) if a >= 0.9), None)
        print(f"   q/sigma = {qs:5.2f}:  N_t = {_crossing(N, A, 0.9):6.2f}  (first grid point {first})")
    ax.axhline(0.9, color=COL_GREY, ls="--", lw=0.9, label=r"$\mathrm{AUC}=0.9$")
    if ceiling is not None:
        ax.axhline(ceiling, color=COL_REF, ls=":", lw=1.2, label="single-system ceiling, cross quad")
    ax.set_xticks([1, 2, 3, 5, 8, 12, 20, 30]); ax.set_xticklabels(["1", "2", "3", "5", "8", "12", "20", "30"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$N_t$")
    ax.set_ylabel(r"$\mathrm{AUC}$")
    ax.set_ylim(0.4, 1.01)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7, frameon=False)
    _save(fig, path)


def fig_conditional_reach(E, F, path):
    """Figure 17: CONDITIONAL results (threaded systems assumed identified)."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.9), gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    rr = E["rows"]; x = np.array([r["sigma_over_q"] for r in rr])
    floor = 1.0 / E["T"]
    for key, cc, lab in [("cont", COL_A, "per-image scatter"), ("out", COL_B, "one anomalous image")]:
        ax.loglog(x, [r[f"fpr_{key}_balanced"] for r in rr], "o-", color=cc, lw=1.5, ms=3.5,
                  label=f"{lab}, balanced")
        ax.loglog(x, [r[f"fpr_{key}_unrestricted"] for r in rr], "s--", color=cc, lw=1.1, ms=3,
                  mfc="none", label=f"{lab}, unrestricted")
    ax.axhline(1.0 / E["n_quad"], color=COL_FIT, lw=1.3,
               label=rf"1 false candidate in {E['n_quad']:.0f} quads")
    ax.axhline(floor, color=COL_GREY, ls=":", lw=0.8)
    ax.set_xticks([0.03, 0.05, 0.1, 0.2, 0.5, 0.8])
    ax.set_xticklabels(["0.03", "0.05", "0.1", "0.2", "0.5", "0.8"])
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$\sigma/q$")
    ax.set_ylabel("false-positive rate per system")
    ax.set_ylim(floor / 2, 1.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=5.6)

    ax2 = axes[1]
    xi = np.array(F["xi"]); mu = np.array(F["mu"])
    ax2.loglog(xi, mu, "-", color="k", lw=1.8, label="expected threaded quads, SKA1-MID")
    for sig, cc in [("0.05", COL_FIT), ("0.1", COL_A), ("0.2", COL_B), ("0.5", COL_REF)]:
        S = F["sigmas"][sig]
        n = np.array([np.nan if v is None else v for v in S["n_req_ambient"]], float)
        ax2.loglog(xi, n, "-", color=cc, lw=1.3, label=rf"$N$ needed, $\sigma={sig}^\circ$")
        if S["xi_min_ambient"]:
            ax2.plot([S["xi_min_ambient"]], [np.interp(S["xi_min_ambient"], xi, mu)], "o",
                     color=cc, ms=5, zorder=5)
    mu205 = 205 * np.array([string_crossing_probability(1.2, x) for x in xi])
    ax2.loglog(xi, mu205, "--", color=COL_GREY, lw=1.3, label="205 known lensed QSOs")
    ax2.set_xlabel(r"string-network density  $\xi$")
    ax2.set_ylabel(r"threaded quads")
    ax2.set_ylim(1e-3, 1e2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=5.6)
    _save(fig, path)


def _crossing(x, y, level):
    """First x at which y reaches level (log-linear interpolation), nan if never."""
    y = np.asarray(y, float); x = np.asarray(x, float)
    i = np.where(y >= level)[0]
    if i.size == 0:
        return np.nan
    i = i[0]
    if i == 0:
        return x[0]
    f = (level - y[i - 1]) / (y[i] - y[i - 1])
    return float(np.exp(np.log(x[i - 1]) + f * (np.log(x[i]) - np.log(x[i - 1]))))


def _cut_lines(pts, masks, n_phi=1440):
    """For each admissible bipartition, the separating line of widest margin: (phi, c)."""
    best = [(-1.0, 0.0, 0.0)] * len(masks)
    for phi in (np.arange(n_phi) + 0.5) * np.pi / n_phi:
        nrm = np.array([np.cos(phi), np.sin(phi)])
        t = pts @ nrm
        order = np.argsort(t)
        for k in range(1, len(pts)):
            m = np.zeros(len(pts), bool); m[order[:k]] = True
            if m[0]:
                m = ~m
            gap = t[order[k]] - t[order[k - 1]]
            for j, mk in enumerate(masks):
                if np.array_equal(mk, m) and gap > best[j][0]:
                    best[j] = (gap, phi, 0.5 * (t[order[k]] + t[order[k - 1]]))
    return best


def f1_hull_formula(pts):
    """f1 = 2 - (sum_i d_i)/P for images that are all on the convex hull: d_i is the distance
    between the two hull neighbours of vertex i and P the hull perimeter (Cauchy-Crofton)."""
    c = pts.mean(0)
    q = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    n = len(q)
    P = sum(np.linalg.norm(q[i] - q[(i + 1) % n]) for i in range(n))
    d = sum(np.linalg.norm(q[(i - 1) % n] - q[(i + 1) % n]) for i in range(n))
    return 2.0 - d / P


def print_quad_geometry():
    """Image coordinates (Einstein radii) of the three quad configurations, with f1 from
    quant_geometry.pattern_table and from the hull formula."""
    from quant_geometry import CONFIGS, pattern_table
    print("figure 14: quad image coordinates [theta_E] and f1 (code | hull formula)")
    for name in ("cross", "fold", "cusp"):
        pts = CONFIGS[name]
        xy = ", ".join(f"({x:+.4f}, {y:+.4f})" for x, y in pts)
        f1c = pattern_table(pts, n_phi=7200)["f1"]
        print(f"   {name:5s} {xy}   f1 = {f1c:.5f} | {f1_hull_formula(pts):.5f}")


def fig_geometry(path):
    from quant_geometry import CONFIGS, pattern_table
    print_quad_geometry()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL, 2.7),
                             gridspec_kw={"wspace": 0.34, "width_ratios": [1, 1, 1.15]})
    for ax, name in [(axes[0], "cross"), (axes[1], "cusp")]:
        pts = CONFIGS[name]
        tab = pattern_table(pts, n_phi=2400)
        lines = _cut_lines(pts, tab["masks"])
        wmax = tab["weights"].max()
        for (gap, phi, c), w, single in zip(lines, tab["weights"], tab["single"]):
            nrm = np.array([np.cos(phi), np.sin(phi)]); tng = np.array([-nrm[1], nrm[0]])
            p0 = c * nrm
            seg = np.array([p0 - 1.6 * tng, p0 + 1.6 * tng])
            ax.plot(seg[:, 0], seg[:, 1], "-", color=COL_B if single else COL_A,
                    lw=0.6 + 2.6 * w / wmax, alpha=0.8)
        ax.plot(pts[:, 0], pts[:, 1], "o", color="k", ms=5, zorder=5)
        ax.plot([0], [0], "+", color=COL_GREY, ms=6)
        ax.set_aspect("equal"); ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.5, -0.04, f"{name}: $f_1={tab['f1']:.3f}$", transform=ax.transAxes,
                fontsize=7.5, va="top", ha="center")
    ax = axes[2]
    n = np.arange(3, 13)
    ax.semilogy(n, 2.0 ** (n - 1) - 1, "s--", color=COL_GREY, ms=3.5, lw=1.1,
                label=r"all partitions, $2^{n_{\mathrm{img}}-1}-1$")
    ax.semilogy(n, n * (n - 1) / 2, "o-", color=COL_A, ms=3.5, lw=1.5,
                label=r"admissible, $K(n_{\mathrm{img}})=n_{\mathrm{img}}(n_{\mathrm{img}}-1)/2$")
    ax.set_xlabel(r"$n_{\mathrm{img}}$")
    ax.set_xticks(range(3, 13, 1))
    ax.set_ylabel("number of partitions")
    # below the axes: inside, the labels would cross the 2^(n-1) - 1 curve
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.19), fontsize=6.3, frameon=False)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    _save(fig, path)


# =======================================================================================
# Redraw from caches
# =======================================================================================
def main(wanted=None):
    wanted = set(range(13, 18)) if not wanted else set(wanted)
    os.makedirs(FIG_QUANT, exist_ok=True)
    if 13 in wanted:
        with open(os.path.join(CACHE_COMMON, "degeneracy_cache.pkl"), "rb") as fh:
            args, kw = pickle.load(fh)
        fig_degeneracy_real(*args, path=figpath("degeneracy"), **kw)
    if 14 in wanted:
        fig_geometry(figpath("winding"))
    if wanted & {15, 16, 17}:
        c = json.load(open(os.path.join(CACHE_COMMON, "quantization_cache_v2.json")))
        if 15 in wanted:
            fig_single_system(c["B"], c["C"], figpath("single_system"))
        if 16 in wanted:
            cross_ceiling = [r["analytic"] for r in c["C"]["rows"] if r["config"] == "cross"][0]
            fig_common_quantum(c["D"], figpath("common_quantum"), ceiling=cross_ceiling)
        if 17 in wanted:
            fig_conditional_reach(c["E"], c["F"], figpath("conditional"))
    print("figures redrawn:", sorted(wanted))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
