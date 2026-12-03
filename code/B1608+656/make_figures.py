#!/usr/bin/env python3
"""
make_figures.py  (gravlensax)
=====================================

The single script that draws the figures of the quad analysis (CLASS B1608+656), as vector PDF and
600 dpi PNG, from cached results only. Nothing is computed here except plotting.

    python make_figures.py                 # writes plots/supplemental_figures/B1608+656/B1608_fig*

Inputs (all under caches/B1608+656/):
    plotargs/*.pkl          figure inputs recorded by run_quad.py
    q1_templates.json       template overlap (run_forecast.py --stage q1)
    q2_*.json               delay nuisance and false-alarm rates (q2scan, q2far, q2pool, q2lee)
    q3r_realistic.json      realistic forecast grid (q3r)
    q4_reach.json           crossing probabilities (q4)
    micro_scenarios_v62.json, stokes_fo.json, stokes_figcache.npz
                            version-6.2 Stokes-map microlensing (run_stokes.py)
    reach_*.json            reach, base floor and coverage stages (run_reach.py)
    stats_*.{json,pkl}      Wilks calibration and posteriors (run_stats.py)

Requirements: numpy, scipy, matplotlib >= 3.9. Runtime: about 1 min.
Hardware: any laptop, one core, < 2 GB memory.

Version history
    v2.3 (2 Dec 2026)  fig02b_winding_patterns (Fig. S9): panel labels "w = 0101" (winding labels
                       w_i, order ABCD) instead of "n =", "vetoed" and "validation pattern" instead of
                       "veto" and "injected". fig07_nuisance_ladder is superseded by
                       fig07_nuisance_budget (make_fig_nuisance_unified.py, Fig. S10).
Style: Okabe-Ito palette, serif text, widths of 3.35 in (single) and 7.0 in
(double column); no figure carries a header; panel letters and captions in the
text carry the description.
"""

import os
from typing import List

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from quad_model import (canonical_partition,
                                     string_line_for_partition)
from quad_forecast import (EN_BENCHMARKS)
import _unified_path  # noqa: F401
from paths import CACHE_B1608, SUPP_B1608

FIG_PREFIX = "B1608_"            # file names of the Supplemental Material


# Okabe-Ito
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
             "#E69F00", "#56B4E9", "#F0E442", "#000000"]
COL_DOUBLE = 7.0


def set_style() -> None:
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.dpi": 140,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
        "lines.linewidth": 1.1,
        "lines.markersize": 3.2,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.frameon": False,
        "errorbar.capsize": 0.0,
        "figure.constrained_layout.use": False,
    })


def save(fig, path_stem: str, formats=("pdf", "png")) -> List[str]:
    os.makedirs(os.path.dirname(path_stem), exist_ok=True)
    out = []
    for fmt in formats:
        p = f"{path_stem}.{fmt}"
        fig.savefig(p, format=fmt)
        out.append(p)
    plt.close(fig)
    return out


# ============================================================================
# Version 5 figures
# ============================================================================


def fig_image_configuration(sysq, path_stem):
    """Image positions and arrival delays of the target, nothing else."""
    pos = sysq.positions(); names = sysq.image_names()
    delays = np.array([sysq.image(n).delay_days for n in names])
    fig = plt.figure(figsize=(COL_DOUBLE * 0.82, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.85], wspace=0.45, left=0.10,
                          right=0.99, top=0.97, bottom=0.15)
    ax = fig.add_subplot(gs[0, 0])
    sc = ax.scatter(pos[:, 0], pos[:, 1], s=40 + 130 * np.array([sysq.image(n).flux_ratio for n in names]),
                    c=delays, cmap="viridis", edgecolor="k", linewidth=0.6, zorder=3)
    cen = pos.mean(axis=0)
    for k, nm in enumerate(names):
        d = np.array([-(pos[k, 0] - cen[0]), pos[k, 1] - cen[1]]); d = d / max(np.linalg.norm(d), 1e-9)
        ax.annotate(nm, (pos[k, 0], pos[k, 1]), textcoords="offset points", xytext=(13 * d[0], 13 * d[1]),
                    fontsize=8.0, fontweight="bold", ha="left" if d[0] >= 0 else "right", va="center")
    pad = 0.55
    ax.set_xlim(pos[:, 0].max() + pad, pos[:, 0].min() - pad)
    ax.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\Delta\alpha$ (arcsec)"); ax.set_ylabel(r"$\Delta\delta$ (arcsec)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05); cb.set_label("arrival delay (d)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    lax = fig.add_subplot(gs[0, 1]); lax.axis("off")
    norm = mpl.colors.Normalize(delays.min(), delays.max()); cm = mpl.colormaps["viridis"]
    h = []
    for nm in names:
        sp = sysq.image(nm)
        lab = (rf"{nm}: reference, $f_I = {sp.flux_ratio:.2f}$" if nm == sysq.ref_image else
               rf"{nm}: $\Delta t = {sp.delay_days:.1f}^{{+{sp.delay_err_plus:.1f}}}_{{-{sp.delay_err_minus:.1f}}}$ d, $f_I = {sp.flux_ratio:.2f}$")
        h.append(Line2D([], [], marker="o", ls="none", markerfacecolor=cm(norm(sp.delay_days)),
                        markeredgecolor="k", markeredgewidth=0.5, ms=5, label=lab))
    lax.legend(handles=h, loc="center left", fontsize=7.4, labelspacing=1.0, frameon=False,
               title="delay relative to B (68% CL)", title_fontsize=7.4)
    return save(fig, path_stem)


def fig_winding_patterns(sysq, catalogue, path_stem, truth_winding=None):
    """Every partition of the four images, one row per type, the veto framed."""
    pos = sysq.positions(); names = sysq.image_names()
    by_type = {t: [r for r in catalogue if r["type"] == t] for t in (0, 1, 2)}
    fig = plt.figure(figsize=(COL_DOUBLE, 5.2))
    gs = fig.add_gridspec(3, 5, width_ratios=[0.22, 1, 1, 1, 1], hspace=0.45, wspace=0.25,
                          left=0.02, right=0.99, top=0.95, bottom=0.02)
    cen = pos.mean(axis=0)
    for t in (0, 1, 2):
        axl = fig.add_subplot(gs[t, 0]); axl.axis("off")
        axl.text(0.5, 0.5, f"Type {t}", rotation=90, ha="center", va="center", fontsize=8)
        for k, rec in enumerate(by_type[t]):
            ax = fig.add_subplot(gs[t, k + 1]); lab = np.asarray(rec["winding"])
            for side, colour, marker in ((0, "#BBBBBB", "o"), (1, OKABE_ITO[1], "s")):
                m = lab == side
                ax.scatter(pos[m, 0], pos[m, 1], s=30, c=colour, marker=marker, edgecolor="k",
                           linewidth=0.4, zorder=3)
            line = string_line_for_partition(pos, lab) if rec["admissible"] else None
            if line is not None:
                phi, bb = line; nh = np.array([np.cos(phi), np.sin(phi)]); th = np.array([-np.sin(phi), np.cos(phi)])
                u = np.linspace(-4, 4, 2); pts = bb * nh[None, :] + u[:, None] * th[None, :]
                ax.plot(pts[:, 0], pts[:, 1], color=OKABE_ITO[0], lw=1.0, zorder=2)
            for j, nm in enumerate(names):
                d = np.array([-(pos[j, 0] - cen[0]), pos[j, 1] - cen[1]]); d = d / max(np.linalg.norm(d), 1e-9)
                ax.annotate(nm, (pos[j, 0], pos[j, 1]), textcoords="offset points",
                            xytext=(9 * d[0], 9 * d[1]), ha="center", va="center", fontsize=6.2)
            ax.set_xlim(pos[:, 0].max() + 0.85, pos[:, 0].min() - 0.85)
            ax.set_ylim(pos[:, 1].min() - 0.85, pos[:, 1].max() + 0.85)
            ax.set_aspect("equal", adjustable="box"); ax.set_xticks([]); ax.set_yticks([])
            ax.tick_params(which="both", length=0)
            title = rf"$w = {rec['bits']}$"; colour = "k"          # winding labels w_i, order ABCD
            if not rec["admissible"]:
                title += ", vetoed"; colour = OKABE_ITO[1]
                for s_ in ax.spines.values():
                    s_.set_visible(True); s_.set_color(OKABE_ITO[1]); s_.set_linewidth(1.1)
            elif truth_winding is not None and tuple(lab) == canonical_partition(truth_winding):
                title += r", validation pattern"; colour = OKABE_ITO[2]
            ax.set_title(title, fontsize=6.9, color=colour, pad=3)
    return save(fig, path_stem)


# Agrawal, Hook & Huang (2019, arXiv:1912.02823), evaluated from their equations
# (version 6.1; the version-5/6 values were read from their Fig. 10 and plotted with
# A taken equal to E/N, which is wrong by the factor below):
#   * axion radiation: Eq. (4.21) A alpha_em <a>/(pi f) <= 0.15 with Eq. (4.5)
#     <a^2/f^2> = xi ln(m_r/H)/100, ln(m_r/H) = 129 (f = 1e14 GeV, H = H_0):
#     A_max = 56.9 xi^(-1/2), i.e. xi A^2 <= 3.2e3;
#   * CMB sensitivity: Eq. (4.16) <Phi^2> = xi (A alpha_em)^2 ln(eta_0/eta_rec),
#     ln(eta_0/eta_rec) = 3.92, with the stated Planck sensitivity of 0.5 deg (1 sigma)
#     gives xi A^2 = 0.36 (1.46 at 1 deg); AHH Sec. 5.1 state that xi = A = 1 is of the
#     order of the current sensitivity. The line is drawn at xi A^2 = 1.
#   * A = (N_DW / 2) E/N (Agrawal, Fan, Reece & Wang 2017, Eqs. 1.1-1.5); this
#     analysis uses N_DW = 1, the convention of Delta Theta_topo = n (E/N) alpha_em/2.
from unified_constants import (XI_A2_RADIATION as AHH_RADIATION_XI_A2,     # noqa: E402
                               XI_A2_CMB as AHH_PLANCK_XI_A2, en_from_xiA2)


AHH_EQ421_EN = float(en_from_xiA2(AHH_RADIATION_XI_A2, 1.0))   # radiation bound at xi = 1: E/N = 113


# ============================================================================
# Version 6 figures: validated microlensing, Faraday variability, reach
# ============================================================================


FAM_STYLE = {"ordered_two": (OKABE_ITO[0], "ordered, two components"),
             "ordered_gradient": (OKABE_ITO[2], "ordered, angle gradient"),
             "tangled_thick": (OKABE_ITO[4], r"tangled, $p_{\rm obs}/p_{\rm loc} = 0.2$"),
             "tangled_thin": (OKABE_ITO[1], r"tangled, $p_{\rm obs}/p_{\rm loc} = 0.03$")}


def _bounds_spans(ax, ms):
    b = ms["bounds"]
    ax.axvspan(min(b["Tb_sigma_pc"]), max(b["Tb_sigma_pc"]), color="#bbbbbb", alpha=0.35, lw=0)
    ax.axvspan(min(b["vlba_sigma_strong_pc"]), max(b["vlba_sigma_strong_pc"]), color=OKABE_ITO[5], alpha=0.18, lw=0)
    ax.axvspan(min(b["vlba_sigma_weak_pc"]), max(b["vlba_sigma_weak_pc"]), color=OKABE_ITO[3], alpha=0.15, lw=0)


def _bounds_handles():
    return [Patch(facecolor="#bbbbbb", alpha=0.5, label=r"$T_b$ bound on the polarized region"),
            Patch(facecolor=OKABE_ITO[5], alpha=0.3, label="VLBA 1.7 GHz limit, strongly stretched axis"),
            Patch(facecolor=OKABE_ITO[3], alpha=0.25, label="VLBA 1.7 GHz limit, weakly stretched axis")]


# ----------------------------------------------------------------------------
# version 6.2: Stokes-map microlensing
# ----------------------------------------------------------------------------


def fig_stokes_maps(fc, path_stem):
    """Magnification maps of images A and D (f_star = 0.2) and the angle offset
    of the same two-component and tangled sources convolved with each."""
    fig, axs = plt.subplots(2, 3, figsize=(COL_DOUBLE, 4.75))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.97, bottom=0.09, wspace=0.55, hspace=0.22)
    ims = []
    for r, img in enumerate(("A", "D")):
        pix = float(fc[f"{img}_pix"])
        for c, (key, cmap, lab) in enumerate((("logm", "cividis", r"$\log_{10}\mu/\mu_{\rm macro}$"),
                                             ("two_deg", "RdBu_r", r"$\delta\Theta$ (deg)"),
                                             ("tangled_deg", "RdBu_r", r"$\delta\Theta$ (deg)"))):
            a = fc[f"{img}_{key}"]
            ext = 0.5 * a.shape[0] * pix
            if key == "logm":
                im = axs[r, c].imshow(a.T, origin="lower", cmap=cmap, extent=[-ext, ext, -ext, ext], vmin=-0.6, vmax=0.8)
            else:
                v = float(np.percentile(np.abs(a), 99))
                im = axs[r, c].imshow(a.T, origin="lower", cmap=cmap, extent=[-ext, ext, -ext, ext], vmin=-v, vmax=v)
            axs[r, c].set_xlabel(r"$y_1$ ($R_{\rm E}$)", labelpad=1)
            if c == 0:
                axs[r, c].set_ylabel(r"$y_2$ ($R_{\rm E}$)", labelpad=1)
            else:
                axs[r, c].set_yticklabels([])
            axs[r, c].minorticks_off()
            cb = fig.colorbar(im, ax=axs[r, c], fraction=0.046, pad=0.03)
            cb.set_label(lab, fontsize=7); cb.ax.tick_params(labelsize=6.5)
            axs[r, c].text(0.03, 0.96, f"({'abcdef'[3 * r + c]}) image {img}", transform=axs[r, c].transAxes,
                           ha="left", va="top", fontsize=7, color="black",
                           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    return save(fig, path_stem)


def fig_rm_variability_v63(cases, path_stem):
    """Version 6.3 calibration of the Faraday treatments on independent mocks.
    (a) rms pull of Delta Theta_topo with its Monte Carlo error; (b) 68 and 95 per
    cent coverage of the reported error, binomial errors, nominal values dotted;
    (c) Monte Carlo scatter against the mean reported error; (d) selection rate of
    the explicit within-epoch terms against the injected offset (session screen in
    the session-change case, second component in the complexity case)."""
    treat = ["hier", "hier+epoch", "hier+model", "hier+session"]
    tlab = ["hierarchical RM", "hier. + epoch offsets", "hier. + selected terms",
            "hier. + session screens + selected components"]
    tcol = [OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[4], OKABE_ITO[5]]
    tmk = ["s", "D", "o", "^"]
    clab = {"none": "no\nvariability", "epoch": "between\nepochs", "intra": "+ session\nchange",
            "complexity": "+ Faraday\ncomplexity"}
    fig = plt.figure(figsize=(COL_DOUBLE, 5.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.16], wspace=0.30, hspace=0.62,
                          left=0.085, right=0.985, top=0.965, bottom=0.01)
    x = np.arange(len(cases)); off = (np.arange(len(treat)) - 1.5) * 0.15
    # (a) rms pull
    ax = fig.add_subplot(gs[0, 0])
    for j, t in enumerate(treat):
        y = [c["treatments"][t]["pull_rms"] for c in cases]; e = [c["treatments"][t]["pull_rms_err"] for c in cases]
        ax.errorbar(x + off[j], y, yerr=e, ls="none", marker=tmk[j], ms=3.8, color=tcol[j], elinewidth=0.8, capsize=1.5)
    ax.axhline(1.0, color="k", lw=0.7, ls=":")
    ax.set_yscale("log"); ax.set_ylim(0.6, 40)
    ax.set_xticks(x); ax.set_xticklabels([clab[c["case"]] for c in cases], fontsize=6.3)
    ax.set_ylabel(r"rms pull of $\widehat{\Delta\Theta}_{\rm topo}$")
    ax.set_title("(a)", fontsize=8, loc="left", pad=3)
    # (b) coverage
    ax = fig.add_subplot(gs[0, 1])
    for j, t in enumerate(treat):
        for key, fill in (("coverage68", True), ("coverage95", False)):
            y = [c["treatments"][t][key] for c in cases]; e = [c["treatments"][t][key + "_err"] for c in cases]
            ax.errorbar(x + off[j], y, yerr=e, ls="none", marker=tmk[j], ms=3.8, color=tcol[j],
                        mfc=tcol[j] if fill else "white", elinewidth=0.8, capsize=1.5)
    ax.axhline(0.6827, color="k", lw=0.7, ls=":"); ax.axhline(0.9545, color="k", lw=0.7, ls=":")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x); ax.set_xticklabels([clab[c["case"]] for c in cases], fontsize=6.3)
    ax.set_ylabel("coverage of the reported error")
    ax.set_title("(b)", fontsize=8, loc="left", pad=3)
    # (c) scatter against reported error
    ax = fig.add_subplot(gs[1, 0])
    cmk = ["o", "s", "^", "D"]
    for j, t in enumerate(treat):
        ax.plot([c["treatments"][t]["err_mean"] for c in cases], [c["treatments"][t]["scatter"] for c in cases],
                ls="-", lw=0.6, color=tcol[j], zorder=1)
        for k, c in enumerate(cases):
            ax.plot(c["treatments"][t]["err_mean"], c["treatments"][t]["scatter"], marker=tmk[j], ms=3.8,
                    color=tcol[j], ls="none", zorder=2)
    lim = [0.02, 1.0]
    ax.plot(lim, lim, color="k", lw=0.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("mean reported error (deg)"); ax.set_ylabel("Monte Carlo scatter (deg)")
    ax.set_title("(c)", fontsize=8, loc="left", pad=3)
    # (d) selection rate against injected offset
    ax = fig.add_subplot(gs[1, 1])
    bins = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 30, 50, 100, 200, 300, 600])
    for key_sel, key_tr, c, col, lab_ in (("session_sel", "truth_intra_dRM", cases[2], OKABE_ITO[1], "session screen"),
                                          ("cx_sel", "truth_cx_dRM", cases[3], OKABE_ITO[3], "second component")):
        tr = np.abs(np.ravel(c[key_tr])); sel = np.ravel(c[key_sel]).astype(float)
        idx = np.digitize(tr, bins) - 1
        xc, yc, ec = [], [], []
        for b in range(len(bins) - 1):
            m = idx == b
            if m.sum() >= 10:
                p = sel[m].mean(); xc.append(np.sqrt(max(bins[b], 1.0) * bins[b + 1])); yc.append(p)
                ec.append(np.sqrt(max(p * (1 - p), 1.0 / m.sum()) / m.sum()))
        ax.errorbar(xc, yc, yerr=ec, color=col, marker="o", ms=3.2, lw=0.9, capsize=1.5, label=lab_)
    ax.set_xscale("log"); ax.set_xlim(1, 600); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r"injected $|\Delta{\rm RM}|$ (rad m$^{-2}$)"); ax.set_ylabel("selection rate")
    ax.legend(loc="center right", fontsize=6.3, frameon=False)
    ax.set_title("(d)", fontsize=8, loc="left", pad=3)
    lax = fig.add_subplot(gs[2, :]); lax.axis("off")
    hh = [Line2D([], [], color=tcol[j], marker=tmk[j], ms=3.8, ls="none", label=tlab[j]) for j in range(4)]
    hh += [Line2D([], [], color="k", lw=0.7, ls=":", label="nominal value")]
    lax.legend(handles=hh, loc="center", ncol=3, fontsize=6.3, frameon=False)
    return save(fig, path_stem)


def _ahh_band(ax, horizontal=True):
    ax.axhspan(AHH_EQ421_EN, 1e3, facecolor="none", edgecolor="#b0b0b0", hatch="////", lw=0, zorder=0)


def fig_reach_vs_size(rc, ms, path_stem):
    """Conditional E/N_95 (frequentist) against the rms radius of the polarized
    emitting region, X+Ku+K over 4.4 yr: (a) 16 h per band per epoch,
    (b) the per-quad floor (t -> infinity). Bands: stellar fraction 0.1 to 0.3."""
    sig = np.array(rc["sigma_pc"])
    fig = plt.figure(figsize=(COL_DOUBLE, 3.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.27], wspace=0.62, hspace=0.30,
                          left=0.08, right=0.90, top=0.95, bottom=0.02)
    for pan, t in enumerate(("16", "1e+06")):
        ax = fig.add_subplot(gs[0, pan])
        _bounds_spans(ax, ms); _ahh_band(ax)
        for fam, (c, lab) in FAM_STYLE.items():
            lo = np.array(rc["curves"][f"{fam}|0.1|0.3|{t}|0.0"]["freq"])
            mid = np.array(rc["curves"][f"{fam}|0.2|0.3|{t}|0.0"]["freq"])
            hi = np.array(rc["curves"][f"{fam}|0.3|0.3|{t}|0.0"]["freq"])
            ax.fill_between(sig, lo, hi, color=c, alpha=0.25, lw=0)
            ax.plot(sig, mid, color=c, lw=1.4)
        base = rc["curves"][f"none|{t}|0.0"]["freq"]
        ax.axhline(base, color="k", lw=0.9, ls="-.")
        for v in EN_BENCHMARKS.values():
            ax.axhline(v, color="#999999", lw=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(sig.min(), sig.max())
        ax.set_ylim(0.5, 300) if pan == 0 else ax.set_ylim(3e-3, 300)
        ax.set_xlabel(r"$\sigma_{\rm src}$ (pc)")
        ax.set_ylabel(r"excluded $|\mathcal{A}_E| >$ (95% CL)" if pan == 0 else r"per-quad floor $\mathcal{A}_{E,95}$")
        ax.set_title("(a)" if pan == 0 else "(b)", fontsize=8, loc="left", pad=3)
        axr = ax.twinx(); axr.set_yscale("log"); axr.set_ylim(ax.get_ylim())
        axr.set_yticks(list(EN_BENCHMARKS.values()))
        axr.set_yticklabels(["DFSZ 8/3", "KSVZ max\n170/3", "DFSZ max\n524/3"], fontsize=6.0); axr.minorticks_off()
    lax = fig.add_subplot(gs[1, :]); lax.axis("off")
    h = [Line2D([], [], color=c, lw=1.4, label=lab) for c, lab in FAM_STYLE.values()]
    h += [Line2D([], [], color="k", lw=0.9, ls="-.", label="no microlensing"),
          Patch(facecolor="none", edgecolor="#b0b0b0", hatch="////", label=r"excluded by axion radiation ($\xi = 1$)")]
    lax.legend(handles=h + _bounds_handles(), loc="center", ncol=3, fontsize=6.0, frameon=False)
    return save(fig, path_stem)


SCEN_STYLE = {"no microlensing": (OKABE_ITO[7], "-."), "ordered, sigma = 1 pc": (OKABE_ITO[0], "-"),
              "ordered, sigma = 0.1 pc": (OKABE_ITO[5], "-"), "tangled thick, sigma = 1 pc": (OKABE_ITO[4], "-"),
              "tangled thin, sigma = 1 pc": (OKABE_ITO[1], "-")}
SCEN_LABEL = {"no microlensing": "no microlensing", "ordered, sigma = 1 pc": r"ordered, $\sigma_{\rm src} = 1$ pc",
              "ordered, sigma = 0.1 pc": r"ordered, $\sigma_{\rm src} = 0.1$ pc",
              "tangled thick, sigma = 1 pc": r"tangled ($p_{\rm obs}/p_{\rm loc}=0.2$), $\sigma_{\rm src} = 1$ pc",
              "tangled thin, sigma = 1 pc": r"tangled ($p_{\rm obs}/p_{\rm loc}=0.03$), $\sigma_{\rm src} = 1$ pc"}


def fig_en_conditional_v6(rc, path_stem):
    """Conditional E/N_95 against integration time for the named scenarios:
    (a) no within-epoch Faraday structure, (b) tau = 0.25 deg, (c) tau = 0.7 deg."""
    vt = rc["vs_t"]; t = np.array(vt["t_hr"])
    fig = plt.figure(figsize=(COL_DOUBLE, 3.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.30], wspace=0.12, hspace=0.42,
                          left=0.08, right=0.90, top=0.95, bottom=0.02)
    axes = []
    for pan, tau in enumerate(rc["taus_deg"]):
        ax = fig.add_subplot(gs[0, pan], sharey=axes[0] if axes else None); axes.append(ax)
        ax.axhspan(AHH_EQ421_EN, 1e3, color="#c8c8c8", alpha=0.6, lw=0, zorder=0)
        for name, (c, ls) in SCEN_STYLE.items():
            cc = vt["curves"][f"{name}|{tau}"]
            ax.plot(t, cc["freq"], color=c, ls=ls, lw=1.3)
            ax.plot(t, cc["bayes"], color=c, ls=":", lw=0.9)
        for v in EN_BENCHMARKS.values():
            ax.axhline(v, color="#999999", lw=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.15, 300)
        ax.set_xlabel("h per band per epoch")
        if pan == 0:
            ax.set_ylabel(r"excluded $|\mathcal{A}_E| >$ (95% CL)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(f"({'abc'[pan]})  " + r"$\tau$ = " + f"{tau:g} deg", fontsize=8, loc="left", pad=3)
    axr = axes[-1].twinx(); axr.set_yscale("log"); axr.set_ylim(axes[-1].get_ylim())
    axr.set_yticks(list(EN_BENCHMARKS.values()))
    axr.set_yticklabels(["DFSZ 8/3", "KSVZ max\n170/3", "DFSZ max\n524/3"], fontsize=6.0); axr.minorticks_off()
    lax = fig.add_subplot(gs[1, :]); lax.axis("off")
    h = [Line2D([], [], color=c, ls=ls, lw=1.3, label=SCEN_LABEL[n]) for n, (c, ls) in SCEN_STYLE.items()]
    h += [Line2D([], [], color="k", ls=":", lw=0.9, label="Bayesian, Crofton prior (dotted)"),
          Patch(facecolor="#c8c8c8", alpha=0.6, label=r"excluded by axion radiation ($\xi = 1$)")]
    lax.legend(handles=h, loc="center", ncol=3, fontsize=6.0, frameon=False)
    return save(fig, path_stem)


def fig_survey_reach(rs, path_stem):
    """Unconditional reach of quad surveys. (a), (b): for N quads observed at 16 h
    per band per epoch, a null result excludes the region of (xi, E/N) to the right
    of each curve; (c) per-quad detection efficiency at >= z_thr sigma."""
    EN = np.array(rs["EN"]); Ns = rs["N_quads"]
    fig = plt.figure(figsize=(COL_DOUBLE, 3.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.36], wspace=0.30, hspace=0.42,
                          left=0.07, right=0.985, top=0.94, bottom=0.02)
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(Ns)))
    xi = np.logspace(-1, 6, 300)
    for pan, name in enumerate(("ordered, sigma = 1 pc", "tangled thick, sigma = 1 pc")):
        ax = fig.add_subplot(gs[0, pan])
        ax.fill_between(xi, en_from_xiA2(AHH_RADIATION_XI_A2, xi), 1e3, color="#c8c8c8", alpha=0.7, lw=0, zorder=0)
        ax.plot(xi, en_from_xiA2(AHH_PLANCK_XI_A2, xi), color="k", lw=0.9, ls="--")
        sc = rs["scenarios"][name]["16"]
        for N, c in zip(Ns, cols):
            xmin = np.array(sc["xi_min"][str(N)])
            ok = np.isfinite(xmin)
            ax.plot(xmin[ok], EN[ok], color=c, lw=1.4)
        for v in EN_BENCHMARKS.values():
            ax.axhline(v, color="#999999", lw=0.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 1e6); ax.set_ylim(0.1, 600)
        ax.set_xlabel(r"network density $\xi$")
        if pan == 0:
            ax.set_ylabel(r"$\mathcal{A}_E$")
        ax.set_title(f"({'ab'[pan]})  " + SCEN_LABEL[name], fontsize=6.6, loc="left", pad=3)
    ax = fig.add_subplot(gs[0, 2])
    for name, (c, ls) in SCEN_STYLE.items():
        ax.plot(EN, rs["scenarios"][name]["16"]["eps"], color=c, ls=ls, lw=1.3)
    for v in EN_BENCHMARKS.values():
        ax.axvline(v, color="#999999", lw=0.6)
    ax.set_xscale("log"); ax.set_ylim(0, 1.05); ax.set_xlim(0.1, 600)
    ax.set_xlabel(r"$\mathcal{A}_E$"); ax.set_ylabel(r"detection efficiency, $\geq$" + f"{rs['zthr']:g}" + r"$\sigma$")
    ax.set_title("(c)", fontsize=8, loc="left", pad=3)
    lax = fig.add_subplot(gs[1, :]); lax.axis("off")
    h = [Line2D([], [], color=c, lw=1.4, label=rf"$N_{{\rm quad}} = 10^{{{int(np.log10(N))}}}$") for N, c in zip(Ns, cols)]
    h += [Patch(facecolor="#c8c8c8", alpha=0.7, label="excluded by axion radiation"),
          Line2D([], [], color="k", lw=0.9, ls="--", label="estimated current CMB sensitivity")]
    h += [Line2D([], [], color=c, ls=ls, lw=1.3, label=SCEN_LABEL[n]) for n, (c, ls) in SCEN_STYLE.items()]
    lax.legend(handles=h, loc="center", ncol=4, fontsize=6.0, frameon=False)
    return save(fig, path_stem)


# ============================================================================
# driver
# ============================================================================


class _FlatUnpickler(__import__("pickle").Unpickler):
    """Load caches written when the modules lived in a package called polmock_quad:
    class paths such as polmock_quad.quad_systems.QuadSystem map to quad_systems."""
    def find_class(self, module, name):
        if module.startswith("polmock_quad."):
            module = module.split(".", 1)[1]
        return super().find_class(module, name)


def load_pickle(path):
    with open(path, "rb") as fh:
        return _FlatUnpickler(fh).load()


def main(outdir=SUPP_B1608, cache=CACHE_B1608):
    """Draw the CLASS B1608+656 figures of the Supplemental Material from the caches."""
    import json
    from quad_systems import get_system, TARGET
    from quad_model import partition_catalogue
    os.makedirs(outdir, exist_ok=True); set_style()
    sysq = get_system(TARGET)
    cat = [r for r in partition_catalogue(sysq.positions(), sysq.image_names())]
    J = lambda n: json.load(open(os.path.join(cache, n)))
    out = lambda stem: os.path.join(outdir, FIG_PREFIX + stem)
    made = []
    # geometry (Fig. S9): image configuration and admissible winding patterns
    geo = load_pickle(os.path.join(cache, "plotargs", "fig02_geometry_partitions.pkl"))
    fig_image_configuration(sysq, out("fig02a_image_configuration"))
    fig_winding_patterns(sysq, cat, out("fig02b_winding_patterns"),
                         truth_winding=geo["kwargs"].get("truth_winding"))
    made += ["fig02a", "fig02b"]
    # the closure-test ladder is panel (a) of B1608_fig07_nuisance_budget (make_fig_nuisance_unified.py)
    # Faraday variability: calibration of the treatments with explicit within-epoch terms (version 6.3)
    fig_rm_variability_v63([J(f"rmvar63_case{k}.json") for k in range(4)], out("fig21_rm_variability")); made.append("fig21")
    # reach, with the two-deflector Stokes-map microlensing table
    ms, rc, rs = J("micro_scenarios_v62.json"), J("reach_conditional.json"), J("reach_survey.json")
    fig_reach_vs_size(rc, ms, out("fig22_reach_vs_size")); made.append("fig22")
    fig_en_conditional_v6(rc, out("fig23_en_conditional_tau")); made.append("fig23")
    fig_survey_reach(rs, out("fig24_survey_reach")); made.append("fig24")
    fig_stokes_maps(np.load(os.path.join(cache, "stokes_figcache.npz")), out("fig25_stokes_maps")); made.append("fig25")
    print(f"{len(made)} figure sets written to plots/supplemental_figures/B1608+656/ as PDF and PNG")


if __name__ == "__main__":
    main()
