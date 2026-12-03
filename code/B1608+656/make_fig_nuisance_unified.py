#!/usr/bin/env python3
"""
make_fig_nuisance_unified.py  (gravlensax)
=====================================================================================

Fig. S10 of the Supplemental Material: the nuisance budget of CLASS B1608+656 drawn in the
form of Fig. S3 of CLASS B1152+199 (code/B1152+199/make_figures.py, fig_nuisance_ladder), so that
the two figures read as one family.

PANELS
    (a) closure test: violins of the recovered amplitude Delta Theta_topo over the 96 mock
        data sets of every rung of the cumulative ladder (caches/B1608+656/ladder/*.json, run_ladder.py;
        24 epochs at 45 d, 22 channels from 2 to 18 GHz, fractional precision 1.5e-4,
        A_E = 1 injected on {AC}|{BD}), Q, U fit only. Dashed line: the injected value
        alpha_EM/2 = 0.2091 deg; band: injected value +- alpha_EM/2, as in Fig. S3a.
    (b) budget of the least precise admissible pattern ({ABC}|{D}) at 1008 h on source
        (16 h per band per epoch, 21 epochs, X, Ku and K in the A and B configurations over
        4.4 yr), with Sigma(t) = (1.10)^2 C_3(1 h)/t + N(sigma_b) of Eq. (S37). Every bar is the
        error of that pattern with ONE term alone (the statistical term alone; each static or
        within-epoch term alone through N(sigma_b)); "total" uses all terms with tau_F = 0.
        Whiskers: N4 to tau_F = 0.7 deg; A2 to the rough benchmark (analytic campaign floor,
        no paired Monte Carlo exists for it); C2 to the tangled source with
        p_obs/p_loc = 0.03; total to the adopted Faraday treatment. Top axis
        A_E,95 = 1.96 sigma / (alpha_EM/2).
    (c) A2 per epoch against the delay error, closed form sqrt(D(dt/(1 + z_s))) for the two
        source benchmarks of unified_nuisances.py, with the band of the published delay errors
        and the campaign floors sigma_base.

INPUTS (caches/B1608+656/, nothing is simulated here)
    ladder/*.json               closure-test samples (run_ladder.py)
    q3r_realistic.json          C_3 at 1 h per band per epoch (run_forecast.py --stage q3r)
    q1_templates.json           Crofton shares (run_forecast.py --stage q1)
    micro_scenarios_v62.json    per-image static microlensing offsets (run_stokes.py --stage table)
    reach_basefloor.json        sigma_base of the smooth benchmark, paired Monte Carlo (run_reach.py)
    faraday_forecast_cost.json  baseline and adopted Faraday treatment (run_faraday_forecast.py)
OUTPUTS
    caches/B1608+656/budget_quad_unified.json     every number of panels (b) and (c)
    plots/supplemental_figures/B1608+656/B1608_fig07_nuisance_budget.{pdf,png}   PDF and 600 dpi PNG

USAGE
    python make_fig_nuisance_unified.py            compute the budget, write the cache, draw
OPTIONS
    none
REQUIREMENTS
    numpy, scipy, matplotlib; run_reach.py, quad_forecast.py, microlensing.py of this folder;
    unified_nuisances.py of code/common.
RUNTIME / HARDWARE
    about 5 s on one core of any laptop; < 0.5 GB memory.

VERSION HISTORY
    v2.3 (2 Dec 2026)  first version: Fig. S10 in the form of Fig. S3 (closure test, unified
                       budget of the least precise pattern, A2 against the delay error).
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

import _unified_path                             # noqa: F401  (code/common on the path)
from paths import CACHE_B1608, SUPP_B1608
import unified_nuisances as UN
import run_reach as rr
from microlensing import static_offsets
from quad_forecast import total_metric, pattern_summary
from quad_model import CHI_QUANTUM_DEG as QUANTUM

VERSION = "v2.3"
CACHE = CACHE_B1608
FIG = os.path.join(SUPP_B1608, "B1608_fig07_nuisance_budget")

# Style of Fig. S3 (B1152+199/make_figures.py PUB_RC; family colours of nuisances_anc.py)
plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Nimbus Roman"], "mathtext.fontset": "dejavuserif",
    "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.linewidth": 0.8, "lines.linewidth": 1.3,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.spines.top": True, "axes.spines.right": True})
FAMILY_NAMES = {"A": "achromatic", "N": "chromatic", "C": "complex"}
FAMILY_COLORS = {"A": "#D55E00", "N": "#0072B2", "C": "#009E73"}
COL_A, COL_B, COL_REF, COL_GREY = "#0072B2", "#D55E00", "#CC79A7", "#555555"

T_PER_BAND_H = 16.0          # h per band per epoch, 1008 h on source
TAU_F = (0.25, 0.70)         # deg, within-epoch Faraday width: central, whisker
F_STAR, MASS, V_KMS, SIGMA_PC = 0.2, 0.3, 600.0, 1.0
DT_PUBLISHED = (1.0, 2.0)    # d, range of the published delay errors of A, C, D relative to B


# =========================================================================================
# budget, panel (b), and closed form, panel (c)
# =========================================================================================
def compute_budget():
    q3r = rr.load(CACHE, "q3r_realistic.json"); ms = rr.load(CACHE, rr.MICRO_TABLE); sh = rr.shares(CACHE)
    g = q3r["grid"]["X+Ku+K in A and B|4.4|global"]
    C3 = np.array(g["C3"]); n_ep = g["n_A"] + g["n_B"]
    Z = np.zeros_like(C3)
    s_ord = static_offsets("ordered_two", SIGMA_PC, F_STAR, MASS, V_KMS, table=ms)
    s_thin = static_offsets("tangled_thin", SIGMA_PC, F_STAR, MASS, V_KMS, table=ms)
    sb_smooth = rr.SIGMA_BASE_DEG
    sb_rough = float(UN.a2_rms_deg(1.5, 1.394, UN.SOURCE_LOW)) / np.sqrt(16.0)   # analytic, Table S1

    def sig(C3r, static, tau):
        F = total_metric(C3r, 1.0, T_PER_BAND_H, static, rr.I_REF, sigma_epoch_deg=tau, n_epoch=n_ep)
        rows = pattern_summary(F, rr.TEMPLATES, rr.ADMISSIBLE)
        return {"".join(map(str, r["winding"])): float(r["sigma_dchi_deg"]) for r in rows if r["admissible"]}

    total_all = sig(C3, np.sqrt(sb_smooth ** 2 + s_ord ** 2), 0.0)
    worst = max(total_all, key=total_all.get)
    one = lambda C3r, st, tau: sig(C3r, st, tau)[worst]
    cost = json.load(open(os.path.join(CACHE, "faraday_forecast_cost.json")))
    rows_c = {r["variant"]: r for r in cost["rows"]}
    s_base = rows_c["base"]["sigma_k_16h_no_floor_deg"][worst]
    s_adopt = rows_c["+session X (10) + 2nd component in 25%"]["sigma_k_16h_no_floor_deg"][worst]
    treat = float(np.sqrt(s_adopt ** 2 - s_base ** 2))
    stat = one(C3, 0.0, 0.0)
    tot = total_all[worst]
    bars = [
        {"term": "statistical", "family": None, "deg": stat, "whisker_deg": None, "assumed": False,
         "note": "includes N1 (per-epoch RM) and C3 (depolarization) in the model"},
        {"term": "N4", "family": "N", "deg": one(Z, 0.0, TAU_F[0]), "whisker_deg": one(Z, 0.0, TAU_F[1]),
         "assumed": True, "note": "unmodelled within-epoch width, tau_F / sqrt(N_ep) per image; "
                                  "tau_F = 0.25 deg, whisker 0.7 deg"},
        {"term": "N4 treatment cost", "family": "N", "deg": treat, "whisker_deg": None, "assumed": False,
         "note": "adopted Faraday treatment (session screen 10 rad m^-2 + second component in 25% "
                 "of image-epochs) against the baseline per-epoch RM fit, in quadrature; "
                 "not in Table S4"},
        {"term": "A2", "family": "A", "deg": one(Z, sb_smooth, 0.0), "whisker_deg": one(Z, sb_rough, 0.0),
         "assumed": False, "note": "sigma_base: smooth benchmark, paired Monte Carlo; whisker rough "
                                   "benchmark, analytic campaign floor"},
        {"term": "C2", "family": "C", "deg": one(Z, s_ord, 0.0), "whisker_deg": one(Z, s_thin, 0.0),
         "assumed": False, "note": "two components, 1 pc; whisker tangled, p_obs/p_loc = 0.03, 1 pc"},
        {"term": "total", "family": None, "deg": tot, "whisker_deg": float(np.hypot(tot, treat)),
         "assumed": False, "note": "all terms, tau_F = 0, baseline Faraday treatment (Table S4); "
                                   "whisker: with the adopted treatment"},
    ]
    for b in bars:
        b["A_E95"] = 1.96 * b["deg"] / QUANTUM
        b["A_E95_whisker"] = None if b["whisker_deg"] is None else 1.96 * b["whisker_deg"] / QUANTUM
    dts = np.array([1.0, 1.5, 2.0])
    out = {
        "version": VERSION, "system": "CLASS B1608+656", "quantum_deg": QUANTUM,
        "pattern": worst, "pattern_crofton_share": sh.get(tuple(int(c) for c in worst)),
        "setup": {"t_per_band_epoch_h": T_PER_BAND_H, "hours_on_source": T_PER_BAND_H * 3 * n_ep,
                  "n_epoch": n_ep, "coverage": "X+Ku+K in A and B", "years": 4.4,
                  "fisher_calibration": 1.10, "f_star": F_STAR, "mass_msun": MASS, "v_kms": V_KMS,
                  "sigma_pc": SIGMA_PC},
        "inputs": {"sigma_base_smooth_deg_paired_mc": sb_smooth,
                   "sigma_base_rough_deg_analytic": sb_rough,
                   "static_offsets_ordered_1pc_deg": s_ord.tolist(),
                   "static_offsets_tangled_thin_1pc_deg": s_thin.tolist(),
                   "C3_1h_diag_deg2": np.diag(C3).tolist(),
                   "sigma_pattern_base_no_floor_deg": s_base, "sigma_pattern_adopted_no_floor_deg": s_adopt},
        "bars": bars,
        "all_patterns_total_deg": total_all,
        "negligible": {"A1": "absorbed by the delay alignment", "A3": "cancels in every contrast",
                       "A4": "~1e-7 deg", "N2, N3": "< 1e-3 deg",
                       "C1": "absorbed by the second Faraday component"},
        "panel_c": {"z_s": 1.394, "dt_days": dts.tolist(),
                    "rough_deg": UN.a2_rms_deg(dts, 1.394, UN.SOURCE_LOW).tolist(),
                    "smooth_deg": UN.a2_rms_deg(dts, 1.394, UN.SOURCE_HIGH).tolist(),
                    "rough_source": UN.SOURCE_LOW, "smooth_source": UN.SOURCE_HIGH,
                    "published_delay_error_band_days": list(DT_PUBLISHED)},
    }
    json.dump(out, open(os.path.join(CACHE, "budget_quad_unified.json"), "w"), indent=1)
    return out


# =========================================================================================
# figure
# =========================================================================================
def _panel_letters(fig, axes, y=(1.02, 1.22, 1.22)):
    """Letters above the top-left corner; the bottom row sits above the top axis of panel (b)."""
    for k, (ax, yk) in enumerate(zip(axes, y)):
        ax.text(0.0, yk, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="bottom", ha="left")


def draw(budget):
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(CACHE, "ladder", "*.json")))]
    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.50, wspace=0.34)

    # (a) closure test ---------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    terms = [r["key"] for r in rows]; xx = np.arange(len(terms))
    for i, r in enumerate(rows):
        ax.axvspan(i - 0.5, i + 0.5, color=FAMILY_COLORS[r["family"]], alpha=0.10, lw=0)
    ax.axhspan(0.0, 2 * QUANTUM, color=COL_A, alpha=0.16, zorder=0)
    ax.axhline(QUANTUM, color=COL_GREY, ls="--", lw=1.2, zorder=1)
    # violins as in the former fig07_nuisance_ladder (make_figures.py, fig_nuisance_ladder)
    parts = ax.violinplot([r["dchi_topo_samples"] for r in rows], positions=xx, widths=0.75,
                          showextrema=False, showmedians=True)
    for body, r in zip(parts["bodies"], rows):
        body.set_facecolor(FAMILY_COLORS[r["family"]]); body.set_alpha(0.55)
        body.set_edgecolor("k"); body.set_linewidth(0.5); body.set_zorder(3)
    parts["cmedians"].set_color("k"); parts["cmedians"].set_linewidth(0.9); parts["cmedians"].set_zorder(4)
    ax.set_xticks(xx); ax.set_xticklabels(terms)
    ax.set_xlim(-0.5, len(terms) - 0.5); ax.set_ylim(-0.5, 0.78)
    ax.set_ylabel(r"recovered $\Delta\Theta_{\rm topo}$  [deg]")
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    h_fam = [plt.Line2D([], [], color=FAMILY_COLORS[f], lw=6, alpha=0.35, label=f"{f} ({FAMILY_NAMES[f]})")
             for f in "NAC"]
    h_inj = [plt.Line2D([], [], color=COL_GREY, ls="--", lw=1.2, label=r"injected, $\alpha_{\rm EM}/2$"),
             plt.Line2D([], [], color=COL_A, lw=6, alpha=0.3, label=r"injected $\pm\,\alpha_{\rm EM}/2$"),
             plt.Rectangle((0, 0), 1, 1, fc="0.6", ec="k", lw=0.5, alpha=0.55,
                           label=r"recovered, $Q,U$ fit (96 mock data sets; bar: median)")]
    leg = ax.legend(handles=h_inj, loc="lower left", fontsize=6.6, borderaxespad=0.5)
    ax.add_artist(leg)
    ax.legend(handles=h_fam, loc="upper left", fontsize=6.6, ncol=3, borderaxespad=0.5)

    # (b) budget of the least precise pattern ------------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    bars = budget["bars"]; yy = np.arange(len(bars))
    label = {"statistical": "statistical", "N4": "N4", "N4 treatment cost": "N4 treatment",
             "A2": "A2", "C2": "C2", "total": "total"}
    for y, b in zip(yy, bars):
        col = {"statistical": "#999999", "total": "k"}.get(b["term"]) or FAMILY_COLORS[b["family"]]
        if b["assumed"]:
            ax2.barh(y, b["deg"], facecolor="none", edgecolor=col, hatch="////", lw=0.9, height=0.62)
        else:
            ax2.barh(y, b["deg"], color=col, alpha=0.85, height=0.62)
        if b["whisker_deg"] is not None:
            ax2.plot([b["deg"], b["whisker_deg"]], [y, y], "-", color=col, lw=1.2)
            ax2.plot([b["whisker_deg"]], [y], "|", color=col, ms=7, mew=1.2)
    ax2.set_yticks(yy); ax2.set_yticklabels([label[b["term"]] for b in bars], fontsize=7)
    ax2.set_xscale("log"); ax2.set_xlim(5e-3, 5.0)
    ax2.set_ylim(len(bars) - 0.45, -1.05)                     # inverted; one empty row on top for the label
    ax2.axvline(QUANTUM, color=COL_REF, lw=1.3)
    ax2.text(QUANTUM * 1.12, -0.72, r"$\alpha_{\rm EM}/2$", fontsize=6.6, color=COL_REF, va="center")
    ax2.set_xlabel(r"$\sigma$ of $\{ABC\}|\{D\}$, 1008 h  [deg]")
    top = ax2.secondary_xaxis("top", functions=(lambda s: 1.96 * s / QUANTUM, lambda a: a * QUANTUM / 1.96))
    top.set_xlabel(r"$\mathcal{A}_{E,95}$", fontsize=8, labelpad=2)
    top.tick_params(labelsize=7)
    # negligible terms, below the axis (to the right they would run into panel c)
    neg = ("negligible: A1 (absorbed by the delay alignment),\n"
           "A3 (cancels), A4 ($\\sim10^{-7}$ deg), N2 and N3 ($<10^{-3}$ deg),\n"
           "C1 (absorbed by the second Faraday component)")
    ax2.text(0.42, -0.30, neg, transform=ax2.transAxes, fontsize=5.8, va="top", ha="center", color=COL_GREY,
             linespacing=1.3)

    # (c) A2 per epoch against the delay error -----------------------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    pc = budget["panel_c"]
    dt = np.exp(np.linspace(np.log(0.1), np.log(10.0), 300))
    ax3.axvspan(*DT_PUBLISHED, color=COL_B, alpha=0.18, lw=0)
    for src, ls, lab in ((UN.SOURCE_LOW, "-", r"rough, $\sigma_\infty=1.09^\circ$, $\tau_c=120$ d"),
                         (UN.SOURCE_HIGH, "--", r"smooth, $\sigma_\infty=6.0^\circ$, $\tau_c=50$ d")):
        ax3.loglog(dt, UN.a2_rms_deg(dt, pc["z_s"], src), ls, color=COL_A, lw=1.4, label=lab)
    sb = budget["inputs"]
    ax3.axhline(sb["sigma_base_rough_deg_analytic"], color=COL_GREY, ls="-", lw=0.9,
                label=r"campaign floor, rough (analytic)")
    ax3.axhline(sb["sigma_base_smooth_deg_paired_mc"], color=COL_GREY, ls="--", lw=0.9,
                label=r"campaign floor, smooth (paired MC)")
    ax3.axhline(QUANTUM, color=COL_REF, lw=1.1, label=r"$\alpha_{\rm EM}/2$")
    h_band = plt.Line2D([], [], color=COL_B, lw=6, alpha=0.3, label="published delay errors")
    ax3.set_xlim(0.1, 10.0); ax3.set_ylim(3e-3, 1.0)
    ax3.set_xlabel(r"delay error $\delta t$  [d]")
    ax3.set_ylabel("A2 per epoch  [deg]")
    h, l = ax3.get_legend_handles_labels()
    ax3.legend(h + [h_band], l + [h_band.get_label()], loc="upper center", bbox_to_anchor=(0.42, -0.24),
               ncol=2, fontsize=5.8, columnspacing=0.8)

    _panel_letters(fig, [ax, ax2, ax3])
    fig.savefig(FIG + ".png"); fig.savefig(FIG + ".pdf"); plt.close(fig)


def report(b):
    print(f"Fig. S10 budget, pattern {b['pattern']} (Crofton share {b['pattern_crofton_share']:.3f}), "
          f"{b['setup']['hours_on_source']:.0f} h on source, {b['setup']['n_epoch']} epochs")
    print(f"   {'bar':18s} {'central':>9s} {'whisker':>9s} {'A_E95':>7s} {'A_E95 whisker':>14s}")
    for r in b["bars"]:
        w = "--" if r["whisker_deg"] is None else f"{r['whisker_deg']:.4f}"
        aw = "--" if r["A_E95_whisker"] is None else f"{r['A_E95_whisker']:.3f}"
        print(f"   {r['term']:18s} {r['deg']:9.4f} {w:>9s} {r['A_E95']:7.3f} {aw:>14s}")
    pc = b["panel_c"]
    print("   panel (c): dt [d] / rough / smooth [deg]")
    for d, r, s in zip(pc["dt_days"], pc["rough_deg"], pc["smooth_deg"]):
        print(f"      {d:4.1f}  {r:.4f}  {s:.4f}")
    print(f"   sigma_base smooth (paired MC) {b['inputs']['sigma_base_smooth_deg_paired_mc']:.4f}, "
          f"rough (analytic) {b['inputs']['sigma_base_rough_deg_analytic']:.4f} deg")


if __name__ == "__main__":
    argparse.ArgumentParser(description="Fig. B1608_fig07_nuisance_budget (no options)").parse_args()
    os.makedirs(SUPP_B1608, exist_ok=True)
    b = compute_budget(); report(b); draw(b)
    print("wrote plots/supplemental_figures/B1608+656/B1608_fig07_nuisance_budget.{pdf,png}")
