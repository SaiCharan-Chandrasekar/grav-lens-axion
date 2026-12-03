"""
make_figures_unified.py  (gravlensax v1.0; figure code v2.3)
====================================================================

Figures that combine the sub-analyses, drawn from caches only (nothing is recomputed), as PDF (TrueType
fonts) and 600 dpi PNG:

    plots/main_figures/
        fig2_single_quad       single-system forecast of CLASS B1608+656 (detection efficiency in the (A_E, T)
                               plane; detection and correct-partition probability for five scenarios).
        fig3_survey_power      quad surveys: P_det = 0.5 contours in the (xi, A_E) plane.
    plots/supplemental_figures/common/
        figS_axion_background  (a) leakage |Lambda(P)| of an oscillation into the epoch mean and error inflation
                               I(P) of the static amplitude against period (VLA A/B schedule and uniform cadence);
                               (b), (c) false-alarm probability without a string for oscillation amplitudes 0.2 and
                               0.5 deg per image: static analysis against two-stage removal, for the general model
                               (VLA A/B schedule and uniform cadence) and the physical endpoint model (VLA A/B only;
                               code/B1608+656/axion_endpoint_check.py).
        figS_faraday           (a) rms pull and (b) coverage of the topological amplitude for the validation
                               ensembles and the paired robustness cases (session screen dropped / cluster-robust
                               error / adopted session + second component with the goodness-of-fit rule);
                               (c) covariance cost of the Faraday terms on the realistic B1608+656 schedule.
        figS_quad_floor        per-system floor of CLASS B1608+656 against the width of the polarized region,
                               with the brightness-temperature size bounds.
        figS_population_validation   realised false-alarm probability of the frozen threshold, detection power
                               with bootstrap bands, selection efficiency and false candidates.

USAGE
    python make_figures_unified.py                       all six figures
    python make_figures_unified.py single population     a subset (axion | faraday | single | population)
    POP_CACHE=<folder> python make_figures_unified.py population    a separate population run (its own
                                                         results_population.json in <folder>)
INPUTS
    caches/B1608+656/{axion_background, axion_endpoint_check, faraday_v21, faraday_forecast_cost,
    rmvar63_case0-3, reach_conditional}.json, caches/common/size_bounds.json,
    reports/common/results_survey.json (block S), reports/common/results_population.json
    (run_population.py --summary; the population figures are skipped with a message if it is absent)
REQUIREMENTS
    numpy, matplotlib (astropy through unified_constants); paths.py, run_population.py.
RUNTIME / HARDWARE
    about 30 s on one core of any laptop, < 1 GB memory.

VERSION HISTORY
    v2.3 (2 Dec 2026)  figS_axion_background: legend entries "leakage |Lambda(P)|" and "inflation I(P)"
                       (|Lambda(P)| is the square root of the cached spectral window), y label "leakage,
                       inflation"; panels (b), (c) titled by letter only (the amplitude, 0.2 and 0.5 deg per
                       image, goes in the caption); the physical endpoint model added to (b), (c).
    v2.1               figures of the Supplemental Material and of the Letter.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import CACHE_B1608, CACHE_COMMON, REPORTS_COMMON, MAIN_FIGURES, SUPP_COMMON

OUT = SUPP_COMMON
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "font.family": "serif",
                     "mathtext.fontset": "cm", "axes.linewidth": 0.8})


def _save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig); print("wrote", name)


def fig_axion():
    r = json.load(open(os.path.join(CACHE_B1608, "axion_background.json")))
    HBAR, DAY = 6.582119569e-16, 86400.0
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 4.6))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.36, wspace=0.34)
    cols = {"vla": "C0", "uniform": "C1"}
    names = {"vla": "VLA A/B schedule", "uniform": "uniform cadence"}
    for sch in ("vla", "uniform"):
        x = r[sch]; P = np.array(x["inflation"]["period_d"])
        I = np.array(x["inflation"]["per_pattern"]); w = np.array(x["inflation"]["shares"])
        ax[0].loglog(P, np.sum(w * I, 1), "-", color=cols[sch], lw=1.4, label=rf"inflation $I(P)$, {names[sch]}")
        # the cache stores |(1/N) sum_e exp(2 pi i t_e / P)|^2; its square root is the modulus |Lambda(P)|
        ax[0].loglog(P, np.sqrt(np.array(x["inflation"]["window"])), ":", color=cols[sch], lw=1.2,
                     label=rf"leakage $|\Lambda(P)|$, {names[sch]}")
    T = r["vla"]["campaign_days"]
    ax[0].axvspan(0.8 * T, 4e4, color="0.9", lw=0, zorder=0)
    ax[0].text(1.05 * T, 4e-3, "quasi-static", fontsize=7.5, color="0.35")
    ax[0].set_xlim(20, 3e4); ax[0].set_ylim(2e-3, 200)
    ax[0].set_xlabel("oscillation period $P$ [d]"); ax[0].set_ylabel("leakage, inflation")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7.0, ncol=1)
    top = ax[0].secondary_xaxis("top", functions=(lambda p: 2 * np.pi * HBAR / (np.maximum(p, 1e-9) * DAY) / 1e-22,
                                                  lambda m: 2 * np.pi * HBAR / (np.maximum(m, 1e-9) * 1e-22) / DAY))
    top.set_xlabel(r"$m_a$ [$10^{-22}$ eV]", fontsize=8)
    ax[0].set_title("(a)", loc="left", fontsize=9, pad=18)
    # physical (endpoint) model: one amplitude and one source phase, VLA A/B schedule only
    # (code/B1608+656/axion_endpoint_check.py, 4000 simulations per cell, thresholds of axion_background.json)
    ep_path = os.path.join(CACHE_B1608, "axion_endpoint_check.json")
    ep = json.load(open(ep_path)) if os.path.exists(ep_path) else None
    for k, (axx, ia) in enumerate(((ax[1], 2), (ax[2], 3))):
        for sch in ("vla", "uniform"):
            f = r[sch]["fpr"]; P = np.array(f["period_d"]); a = f["amp_deg"][ia]
            tag = "general model" if sch == "vla" else names[sch]
            axx.loglog(P, np.maximum(np.array(f["naive"])[:, ia], 3e-5), "o--", color=cols[sch], ms=4, mfc="none", lw=1.0,
                       label=f"{tag}, static" if sch == "vla" else f"static analysis, {tag}")
            axx.loglog(P, np.maximum(np.array(f["profiled_no_osc_threshold"])[:, ia], 3e-5), "s-", color=cols[sch], ms=4, lw=1.2,
                       label=f"{tag}, two-stage removal" if sch == "vla" else f"two-stage removal, {tag}")
        if ep is not None:
            assert ep["amp_deg"][ia] == a and np.allclose(ep["period_d"], P)
            e = ep["endpoint"]
            axx.loglog(P, np.maximum(np.array(e["naive"])[:, ia], 3e-5), "^:", color="C2", ms=4.5, mfc="none", lw=1.0,
                       label="physical model, static")
            axx.loglog(P, np.maximum(np.array(e["profiled_no_osc_threshold"])[:, ia], 3e-5), "v-.", color="C2", ms=4.5,
                       lw=1.1, label="physical model, two-stage removal")
        axx.axhline(1.35e-3, color="k", lw=0.8, ls=":")
        axx.axvspan(0.8 * T, 4e4, color="0.9", lw=0, zorder=0)
        axx.set_xlim(20, 3e4); axx.set_ylim(3e-4, 1.5)
        axx.set_xlabel("oscillation period $P$ [d]"); axx.set_ylabel("false-alarm probability per target")
        axx.set_title(f"({'bc'[k]})", loc="left", fontsize=9)
    h, l = ax[2].get_legend_handles_labels()
    order = [l.index(s) for s in ("general model, static", "general model, two-stage removal",
                                  "physical model, static", "physical model, two-stage removal",
                                  "static analysis, uniform cadence", "two-stage removal, uniform cadence") if s in l]
    ax[1].legend([h[i] for i in order], [l[i] for i in order], loc="upper center", bbox_to_anchor=(1.18, -0.2),
                 frameon=False, fontsize=7.0, ncol=3)
    _save(fig, "figS_axion_background")


def fig_faraday_v2():
    """(a) rms pull and (b) 68%/95% coverage with binomial errors of the topological amplitude for every
    injected Faraday structure and three treatments (validation ensembles) and for the structures outside
    the validated models (adopted treatment); (c) covariance cost on the realistic B1608+656 schedule."""
    Q = CACHE_B1608
    cases = [json.load(open(os.path.join(Q, f"rmvar63_case{c}.json"))) for c in range(4)]
    vnames = ["constant screens", "between epochs", "session change", "second component"]
    treat = [("hier", "per-epoch RM", "o", "0.55"), ("hier+epoch", "per-epoch offsets", "s", "C1"),
             ("hier+session", "session screen, dropped where a component is selected", "D", "C0")]
    v21 = json.load(open(os.path.join(Q, "faraday_v21.json")))
    rnames = {"V2": "session change", "V3": "second component", "R2": "near-degenerate component",
              "R0": "both together", "R1": "session boundary at 5 GHz", "R3": "large session and component"}
    # paired treatments on the same mocks: (key in faraday_v21.json, label, marker, colour)
    rtreat = [("S", "GN", "screen dropped where a component is selected", "D", "C0"),
              ("S", "CR", "same, cluster-robust error", "^", "C3"),
              ("U", "GN_accepted", "adopted, accepted fits", "s", "C2")]
    rrows = []
    for key in ("V2", "V3", "R2", "R0", "R1", "R3"):
        c = next((v for k, v in v21["cases"].items() if k.startswith(key)), None)
        if c is None:
            continue
        rrows.append((f"{rnames[key]}" + "\n" + f"(acc. {c['U']['acceptance']:.2f})", c))
    cost = json.load(open(os.path.join(Q, "faraday_forecast_cost.json")))
    rc = plt.rc_context({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    rc.__enter__()
    fig = plt.figure(figsize=(7.2, 4.4))
    # (a) and (b) share the rows, the y labels and the legend, so they sit side by side; (c) is separate
    ax0 = fig.add_axes([0.19, 0.27, 0.25, 0.67]); ax1 = fig.add_axes([0.458, 0.27, 0.25, 0.67])
    ax2 = fig.add_axes([0.838, 0.27, 0.152, 0.67])
    labels = vnames + [r[0] for r in rrows]
    y = np.arange(len(labels))[::-1]
    for j, (key, lab, mk, col) in enumerate(treat):
        off = (j - 1) * 0.22
        pv = [c["treatments"][key]["pull_rms"] for c in cases]; pe = [c["treatments"][key]["pull_rms_err"] for c in cases]
        ax0.errorbar(pv, y[:4] + off, xerr=pe, fmt=mk, color=col, ms=4, lw=0.9, capsize=1.5, label=lab)
        for k, (cv, ce, ls) in enumerate((("coverage68", "coverage68_err", "none"), ("coverage95", "coverage95_err", col))):
            ax1.errorbar([c["treatments"][key][cv] for c in cases], y[:4] + off + (0.06 if k else -0.06),
                         xerr=[c["treatments"][key][ce] for c in cases], fmt=mk, color=col, mfc=ls, ms=4, lw=0.9, capsize=1.5)
    yr = y[4:]
    for j, (t, kk, lab, mk, col) in enumerate(rtreat):
        off = (j - 1) * 0.22
        for yy_, (nm, c) in zip(yr, rrows):
            v = c[t][kk]
            if not v.get("n"):
                continue
            n = v["n"]; pr = v["rms_pull"]
            ax0.errorbar([pr], [yy_ + off], xerr=[pr / np.sqrt(2 * n)], fmt=mk, color=col, ms=4, lw=0.9, capsize=1.5)
            for k, (cv, mf) in enumerate((("cov68", "none"), ("cov95", col))):
                cvv = v[cv]
                ax1.errorbar([cvv], [yy_ + off + (0.06 if k else -0.06)], xerr=[np.sqrt(max(cvv * (1 - cvv), 1 / n) / n)],
                             fmt=mk, color=col, mfc=mf, ms=4, lw=0.9, capsize=1.5)
    for ax in (ax0, ax1):
        ax.axhline(y[3] - 0.5, color="0.5", lw=0.6)
        ax.set_yticks(y); ax.set_yticklabels(labels if ax is ax0 else [""] * len(labels), fontsize=7.0, linespacing=0.95)
        ax.set_ylim(-0.6, len(labels) - 0.4)
    ax0.axvline(1.0, color="0.4", ls=":", lw=0.8)
    ax0.set_xscale("log"); ax0.set_xlim(0.45, 30); ax0.set_xlabel("rms pull of the\ntopological amplitude")
    ax0.text(0.97, (y[3] - 0.5 + len(labels) - 0.4) / 2 / (len(labels)) + 0.02, "", transform=ax0.transAxes)
    ax1.axvline(0.6827, color="0.4", ls=":", lw=0.8); ax1.axvline(0.95, color="0.4", ls="--", lw=0.8)
    ax1.set_xlim(0.0, 1.05); ax1.set_xlabel("coverage of the\nreported interval"); ax1.set_xticks([0.25, 0.5, 0.75, 1.0])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, ls="none", ms=4, label=l) for k, l, m, c in treat]
    h += [Line2D([], [], color=c, marker=m, ls="none", ms=4, label=l) for t, kk, l, m, c in rtreat[1:]]
    h += [Line2D([], [], color="0.3", marker="o", mfc="none", ls="none", ms=4, label="68% interval"),
          Line2D([], [], color="0.3", marker="o", ls="none", ms=4, label="95% interval")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.43, 0.0), ncol=2, fontsize=6.8, frameon=False,
               columnspacing=1.2, handletextpad=0.3, labelspacing=0.25)
    rows = [r for r in cost["rows"] if "error" not in r]
    base = [r for r in rows if r["variant"] == "base"][0]["EN95_16h_no_floor"]
    lab = []
    for r in rows:
        v = r["variant"]
        if v == "base":
            lab.append("baseline")
        elif v.startswith("+epochRM"):
            lab.append("per-epoch RM")
        elif "2nd component" in v:
            import re
            m = re.search(r"X \((\d+)\) \+ 2nd component in (\d+)%", v)
            lab.append(f"adopted: X, {m.group(1)}" + "\n" + f"+ comp. {m.group(2)}%")
        else:
            import re
            m = re.match(r"\+session (\w+), sigma_s = ([0-9.]+)", v)
            lab.append(f"session {m.group(1)}," + "\n" + f"{float(m.group(2)):g}" + r" rad m$^{-2}$")
    yy = np.arange(len(rows))[::-1]
    infl = np.array([r["offset_error_inflation_ACD"] for r in rows])
    for i, (nm, c) in enumerate((("A", "C2"), ("C", "C4"), ("D", "C5"))):
        ax2.plot(infl[:, i], yy, "o", color=c, ms=3.5, label=f"contrast {nm}" + r"$-$B")
    ax2.plot([r["EN95_16h_no_floor"] / base for r in rows], yy, "k|", ms=10, mew=1.6, label=r"$\mathcal{A}_{E,95}$")
    ax2.set_yticks(yy); ax2.set_yticklabels(lab, fontsize=7.0, linespacing=0.95)
    ax2.axvline(1.0, color="0.5", ls=":", lw=0.8)
    ax2.set_xlabel("error relative to\nthe baseline fit")
    ax2.legend(loc="upper right", bbox_to_anchor=(1.03, -0.2), ncol=2, fontsize=6.8, frameon=False,
               columnspacing=0.6, handletextpad=0.2, labelspacing=0.25)
    for a, t in ((ax0, "(a)"), (ax1, "(b)"), (ax2, "(c)")):
        a.set_title(t, loc="left", fontsize=9)
    _save(fig, "figS_faraday")
    rc.__exit__(None, None, None)


# ---------------------------------------------------------------- main-text (PRL) figures and their supplemental parts
MAIN = MAIN_FIGURES                                # figures of the Letter (single column)
PRL_W = 3.375                                      # PRL single-column width [in]
MINGUT_COL = "#C51B7D"                             # min GUT (DFSZ, A_E = 8/3) line in every figure of the set
PRL_RC = {"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7}


def _save_main(fig, name):
    os.makedirs(MAIN, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(os.path.join(MAIN, f"{name}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig); print("wrote plots/main_figures/" + name)


SCEN_LAB = {"no microlensing": "no microlensing", "ordered, 1 pc": "ordered, 1 pc", "ordered, 0.1 pc": "ordered, 0.1 pc",
            "tangled thick, 1 pc": "tangled, 0.2, 1 pc", "tangled thin, 1 pc": "tangled, 0.03, 1 pc"}


def fig_single_quad():
    """Letter Fig. 2 (plots/main_figures/fig2_single_quad): CLASS B1608+656 single-system forecast, both panels
    conditional on a crossing. (a) detection efficiency in the (A_E, T) plane (ordered region, 1 pc) with the
    P = 0.5 contour of detection with the correct partition; (b) detection and detection with the correct partition
    at 1008 h for the five scenarios. Supplemental figS_quad_floor: per-system floor against the width of the
    polarized region with the size bounds, every bound labelled by its (T_b, delta)."""
    S = json.load(open(os.path.join(REPORTS_COMMON, "results_survey.json")))["S"]
    EN = np.array(S["EN"]); T = np.array(S["T_hr"]); eff = np.array(S["eff"]); idj = np.array(S["id_joint"])
    cases = S["cases"]
    from matplotlib.lines import Line2D
    with plt.rc_context(PRL_RC):
        fig, ax = plt.subplots(2, 1, figsize=(PRL_W, 5.3), gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.36})
        ic = cases.index("ordered, 1 pc")
        pc = ax[0].pcolormesh(EN, T, eff[ic], cmap="viridis", vmin=0, vmax=1, shading="auto", rasterized=True)
        cs = ax[0].contour(EN, T, eff[ic], levels=[0.1, 0.5, 0.9], colors="w", linewidths=[0.7, 1.3, 0.7])
        ax[0].clabel(cs, levels=[0.1, 0.9], fmt={0.1: "0.1", 0.9: "0.9"}, fontsize=6)   # 0.5 is named in the legend
        ax[0].contour(EN, T, idj[ic], levels=[0.5], colors=["C3"], linestyles="--", linewidths=1.3)
        ax[0].axvline(8.0 / 3.0, color=MINGUT_COL, ls=":", lw=1.4)
        ax[0].text(8.0 / 3.0 * 1.08, 4.0e3, "min GUT", color=MINGUT_COL, fontsize=6.5, rotation=90, va="top",
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
        ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(0.3, 30)
        ax[0].set_xlabel(r"$\mathcal{A}_{E}$"); ax[0].set_ylabel("on-source time $T$ [h]")
        cb = fig.colorbar(pc, ax=ax[0], pad=0.02, fraction=0.06); cb.set_label(r"detection efficiency $\varepsilon$")
        ax[0].legend(handles=[Line2D([], [], color="w", lw=1.3, label="detection"),
                              Line2D([], [], color="C3", ls="--", lw=1.3, label="correct partition")],
                     loc="upper right", fontsize=6, frameon=True, facecolor="0.25", edgecolor="none", labelcolor="w",
                     framealpha=0.85, handlelength=1.8, borderpad=0.4)
        it = int(np.argmin(abs(T - 1008.0)))
        cols = ["k", "C0", "C2", "C1", "C3"]
        for c, col in zip(cases[:5], cols):
            i = cases.index(c)
            ax[1].plot(EN, eff[i, it], "-", color=col, lw=1.2)
            ax[1].plot(EN, idj[i, it], "--", color=col, lw=1.2)
        ax[1].axvline(8.0 / 3.0, color=MINGUT_COL, ls=":", lw=1.4, zorder=1)
        ax[1].text(8.0 / 3.0 * 1.07, 0.33, "min GUT", color=MINGUT_COL, fontsize=6.5, rotation=90, va="bottom",
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
        ax[1].text(0.04, 0.95, "$T = 1008$ h", transform=ax[1].transAxes, fontsize=6.5, va="top", ha="left")
        ax[1].set_xscale("log"); ax[1].set_xlim(0.3, 30); ax[1].set_ylim(0, 1.02)
        ax[1].set_xlabel(r"$\mathcal{A}_{E}$"); ax[1].set_ylabel("conditional detection probability")
        h = [Line2D([], [], color=col, lw=1.2, label=SCEN_LAB[c]) for c, col in zip(cases[:5], cols)]
        h += [Line2D([], [], color="0.3", lw=1.2, label="detection"),
              Line2D([], [], color="0.3", ls="--", lw=1.2, label="detection, correct partition")]
        ax[1].legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, columnspacing=1.0,
                     handlelength=2.2)
        for a, t in zip(ax, "ab"):
            a.set_title(f"({t})", loc="left", fontsize=8)
        _save_main(fig, "fig2_single_quad")
    fig_quad_floor()


def fig_quad_floor():
    """Supplemental figS_quad_floor: per-system floor (A_E,95 for infinite time) against the width of the polarized
    region for the four structure families, with the size bounds of the source: total-intensity and polarized-flux
    lower bounds for every (T_b, delta) and the VLBI upper bound at 1.65 GHz, each labelled."""
    rc = json.load(open(os.path.join(CACHE_B1608, "reach_conditional.json")))
    sb = json.load(open(os.path.join(CACHE_COMMON, "size_bounds.json")))["B1608+656"]
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    sig = np.array(rc["sigma_pc"])
    fam_lab = {"ordered_two": "two components", "ordered_gradient": "gradient", "tangled_thick": "tangled, 0.2",
               "tangled_thin": "tangled, 0.03"}
    for fam, col in zip(fam_lab, ["C0", "C2", "C1", "C3"]):
        y = np.array(rc["curves"][f"{fam}|0.2|0.3|1e+06|0.0"]["freq"])
        ax.loglog(sig, y, "-", color=col, lw=1.4, label=fam_lab[fam])

    def _tb(e):
        m, x = f"{e['T_b']:.1e}".split("e")
        return ("$" + (f"{float(m):g}" + r"\times" if float(m) != 1 else "") + f"10^{{{int(x)}}}$ K, "
                + rf"$\delta = {e['doppler']:g}$")
    for e in sb["total"]:
        ax.axvline(e["sigma_min_pc"], color="0.3", lw=0.8, ls="-", zorder=1)
        ax.text(e["sigma_min_pc"] * 1.07, 180, _tb(e), rotation=90, fontsize=7.0, va="bottom", ha="left", color="0.15")
    for e in sb["pol"]:
        ax.axvline(e["sigma_min_pc"], color="0.3", lw=0.8, ls=":", zorder=1)
        ax.text(e["sigma_min_pc"] * 1.07, 180, _tb(e), rotation=90, fontsize=7.0, va="bottom", ha="left", color="0.4")
    vimg = min(sb["vlbi"]["per_image"], key=lambda k: sb["vlbi"]["per_image"][k]["sigma_max_strong_axis_pc"])
    vmax = sb["vlbi"]["per_image"][vimg]["sigma_max_strong_axis_pc"]
    ax.axvline(vmax, color="0.3", lw=1.0, ls="--", zorder=1)
    ax.text(vmax * 1.07, 180, f"VLBI, image {vimg}", rotation=90, fontsize=7.0, va="bottom", ha="left", color="0.15")
    ax.axhline(8.0 / 3.0, color=MINGUT_COL, lw=1.2, ls="--", zorder=1)
    ax.text(1.45e-3, 8.0 / 3.0 * 1.12, "min GUT", color=MINGUT_COL, fontsize=8, va="bottom", ha="left")
    ax.set_xlim(1e-3, 10); ax.set_ylim(0.05, 1e4)
    ax.set_xlabel(r"width $\sigma$ of the polarized region [pc]"); ax.set_ylabel(r"floor of $\mathcal{A}_{E,95}$")
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=0.8, label=r"lower bound from the total flux ($T_b$, $\delta$)"),
          Line2D([], [], color="0.3", lw=0.8, ls=":", label=r"lower bound from the polarized flux ($T_b$, $\delta$)"),
          Line2D([], [], color="0.3", lw=1.0, ls="--", label="upper bound from VLBI at 1.65 GHz")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0, frameon=False)
    _save(fig, "figS_quad_floor")


def _population_load():
    import run_population as P
    if not os.path.exists(P.RESULTS):
        print(f"skipped population figures: {P.RESULTS} not found (run run_population.py --summary)")
        return None
    return json.load(open(P.RESULTS))


POP_ORDER = ("N100_t16", "N400_t4", "N1600_t1", "N1500_t16")
POP_STY = {"N100_t16": ("#009E73", r"100 $\times$ 1008 h"), "N400_t4": ("#D55E00", r"400 $\times$ 252 h"),
           "N1600_t1": ("#0072B2", r"1600 $\times$ 63 h"), "N1500_t16": ("k", r"1500 $\times$ 1008 h")}
OVL_STY = {"washout": ("#3C3C3C", "PLANCK washout"), "polarbear": ("#1F2F7A", "POLARBEAR")}   # dark grey, dark blue


def fig_population():
    """Letter Fig. 3 (plots/main_figures/fig3_survey_power): P_det = 0.5 contours in the (xi, A_E) plane.
    Supplemental figS_population_validation: (a) realised false-alarm probability of the FROZEN threshold in the
    independent validation bank, per design and population, Clopper-Pearson 68% (thick) and 95% (thin) intervals;
    (b) selection efficiency and false candidates at xi_50. Reads results_population.json only."""
    import unified_constants as UC
    from matplotlib.lines import Line2D
    from scipy.interpolate import PchipInterpolator
    res = _population_load()
    if res is None:
        return
    D = res["designs"]; ref = "N1500_t16"

    def _fine(A, Z, n=200):
        """P_det is simulated at a few values of A_E; interpolate it monotonically in log A_E (PCHIP, per density)
        so that the P_det = 0.5 contour is not drawn as straight segments between the simulated values."""
        la = np.log(np.asarray(A, float)); lf = np.linspace(la.min(), la.max(), n)
        Zf = PchipInterpolator(la, np.asarray(Z, float), axis=0)(lf)
        return np.exp(lf), np.clip(Zf, 0.0, 1.0)

    # ---- Letter Fig. 3 (plots/main_figures/fig3_survey_power): 50%-power contours
    with plt.rc_context(PRL_RC):
        fig, ax = plt.subplots(figsize=(PRL_W, 3.3))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(4e2, 4e4); ax.set_ylim(0.5, 16)
        for dsg, (col, lab) in POP_STY.items():
            if dsg not in D or "power_clean" not in D[dsg]:
                continue
            pw = D[dsg]["power_clean"]; xi = np.array(pw["xi"])
            # the 16th-84th percentile bootstrap contours lie within the line width; not drawn
            Af, Zf = _fine(pw["A_E"], np.array(pw["P_det"]))
            lw = 1.9 if dsg == ref else 1.6
            ax.contour(xi, Af, Zf, levels=[0.5], colors=[col], linewidths=lw, zorder=3)
            ax.plot([], [], color=col, lw=lw, label=lab + (" (deep reference)" if dsg == ref else ""))
            if dsg == ref and "power_moderate" in D[dsg]:
                pm = D[dsg]["power_moderate"]
                Af, Zf = _fine(pm["A_E"], np.array(pm["P_det"]))
                ax.contour(xi, Af, Zf, levels=[0.5], colors=["k"], linestyles="--", linewidths=1.1, zorder=3)
                ax.plot([], [], color="k", ls="--", lw=1.1, label="deep reference, moderate")
        # model-dependent overlays A_E,max = C xi^-1/2 (unified_constants.py); drawn under the contours
        xr = np.logspace(np.log10(4e2), np.log10(4e4), 200)
        ovl = {"washout": UC.en_max_ambient(xr),                                   # 113 xi^-1/2, Eq. (S8)
               "polarbear": UC.en_overlay(xr, UC.OVERLAY_POLARBEAR_C)}
        for k, y in ovl.items():
            ax.plot(xr, y, color=OVL_STY[k][0], ls="-.", lw=1.0, zorder=1)
        ax.axhline(UC.EN_DFSZ, color=MINGUT_COL, ls="--", lw=1.0, zorder=2)
        ax.text(3.7e4, UC.EN_DFSZ * 1.05, "min GUT", color=MINGUT_COL, fontsize=6.5, va="bottom", ha="right", zorder=4)
        fig.canvas.draw()

        def _along(k, x0, dy, ha="center"):
            """label an overlay at x0, rotated to the slope of the line on screen, offset dy (log10) above it"""
            c = UC.OVERLAY_PLANCK_WASHOUT_C if k == "washout" else UC.OVERLAY_POLARBEAR_C
            p = ax.transData.transform([[x0 / 1.3, c / np.sqrt(x0 / 1.3)], [x0 * 1.3, c / np.sqrt(x0 * 1.3)]])
            ang = np.degrees(np.arctan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0]))
            ax.text(x0, c / np.sqrt(x0) * 10 ** dy, OVL_STY[k][1], color=OVL_STY[k][0], fontsize=6.0, rotation=ang,
                    rotation_mode="anchor", ha=ha, va="bottom", zorder=4)
        _along("washout", 1.95e4, 0.012)
        _along("polarbear", 6.2e2, 0.012)
        # headline: best ~1e5 h design at A_E = 2.49
        best = None
        for dsg in ("N100_t16", "N400_t4", "N1600_t1"):
            pw = D[dsg]["power_clean"]; i = int(np.argmin(abs(np.array(pw["A_E"]) - 2.49)))
            if pw["xi50"][i] is not None and (best is None or pw["xi50"][i] < best[1]):
                best = (dsg, pw["xi50"][i], pw["A_E"][i])
        if best:
            ax.plot([best[1]], [best[2]], "o", ms=5, mfc="none", mec=POP_STY[best[0]][0], mew=1.2, zorder=5)
            ax.annotate(rf"$\xi_{{50}} \simeq {round(best[1], -2):,.0f}$".replace(",", "{,}") + "\n"
                        + rf"at $\mathcal{{A}}_{{E}} = {best[2]:.2f}$", (best[1], best[2]),
                        xytext=(4.4e3, 1.95), fontsize=6.5, color=POP_STY[best[0]][0], ha="left", va="center", zorder=5,
                        arrowprops=dict(arrowstyle="-", color=POP_STY[best[0]][0], lw=0.7, shrinkB=3))
        ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
        ax.set_xlabel(r"network density $\xi$"); ax.set_ylabel(r"$\mathcal{A}_{E}$ at $P_{\mathrm{det}} = 0.5$")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, columnspacing=1.0)
        _save_main(fig, "fig3_survey_power")

    # ---- supplemental: validation (a) and selection (b)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.17, wspace=0.26)
    order = [d for d in POP_ORDER if d in D]
    names = {"N100_t16": "100 $\\times$\n1008 h", "N400_t4": "400 $\\times$\n252 h",
             "N1600_t1": "1600 $\\times$\n63 h", "N1500_t16": "1500 $\\times$\n1008 h"}
    pcol = {"clean": "k", "moderate": "C1", "adverse": "C3", "shared": "C0"}
    plab = {"clean": "clean", "moderate": "moderate", "adverse": "adverse (deep reference only)",
            "shared": "shared image-$D$ offset (injected stress test)"}
    off = {"clean": -0.24, "moderate": -0.08, "adverse": 0.08, "shared": 0.24}
    for xi_, dsg in enumerate(order):
        for pop, v in D[dsg].get("validation", {}).items():
            x = xi_ + off[pop]; f = max(v["fap_hat"], 1e-6)
            ax[0].plot([x, x], [max(v["cp95"][0], 1e-6), v["cp95"][1]], color=pcol[pop], lw=0.8)
            ax[0].plot([x, x], [max(v["cp68"][0], 1e-6), v["cp68"][1]], color=pcol[pop], lw=2.6, solid_capstyle="butt")
            ax[0].plot(x, f, "o", color=pcol[pop], ms=3.5, mfc="white" if v["exceed"] == 0 else pcol[pop])
    present = {p for d in order for p in D[d].get("validation", {})}
    for pop, c in pcol.items():
        if pop in present:
            ax[0].plot([], [], "o-", color=c, ms=3.5, label=plab[pop])
    ax[0].axhline(res["fap"], color="0.3", ls=":", lw=0.9)
    ax[0].set_yscale("log"); ax[0].set_ylim(3e-5, 2e-2); ax[0].set_xlim(-0.6, len(order) - 0.4)
    ax[0].set_xticks(range(len(order))); ax[0].set_xticklabels([names[d] for d in order], fontsize=7.5)
    ax[0].set_ylabel("false-alarm probability at the frozen threshold")
    ax[0].legend(loc="upper left", ncol=1, fontsize=7.0, frameon=False, borderaxespad=0.9, labelspacing=0.3)
    for dsg, (col, lab) in POP_STY.items():
        if dsg not in D or "power_clean" not in D[dsg]:
            continue
        pw = D[dsg]["power_clean"]; A = np.array(pw["A_E"]); K = np.array(pw["k_grid"], float)
        sel = np.array(pw["selection_efficiency"]); fc = np.array(pw["false_candidates"])
        se, fa, aa = [], [], []
        for i, x50 in enumerate(pw["xi50"]):
            if x50 is None:
                continue
            kbar = D[dsg]["N"] * res["p1_per_xi"] * x50
            se.append(np.interp(kbar, K, sel[i])); fa.append(np.interp(kbar, K, fc[i])); aa.append(A[i])
        ax[1].plot(aa, se, "o-", color=col, ms=3, lw=1.1)
        ax[1].plot(aa, fa, "s--", color=col, ms=3, lw=0.9, mfc="none")
    ax[1].set_xscale("log"); ax[1].set_yscale("symlog", linthresh=0.1); ax[1].set_ylim(0, 30)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    ax[1].xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10])); ax[1].xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10"]))
    ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].set_xlim(0.45, 18)
    ax[1].set_xlabel(r"$\mathcal{A}_{E}$"); ax[1].set_ylabel("selection efficiency; false candidates")
    h = [Line2D([], [], color=c, lw=1.1, label=l) for c, l in POP_STY.values()]
    h += [Line2D([], [], color="0.3", marker="o", ms=3, label="selection efficiency"),
          Line2D([], [], color="0.3", marker="s", mfc="none", ls="--", ms=3, label="false candidates per survey")]
    ax[1].legend(handles=h, loc="upper center", ncol=2, fontsize=7.0, frameon=False, borderaxespad=0.9, columnspacing=1.2)
    for a, t in zip(ax, "ab"):
        a.set_title(f"({t})", loc="left", fontsize=9)
    _save(fig, "figS_population_validation")


if __name__ == "__main__":
    which = sys.argv[1:] or ["axion", "faraday", "single", "population"]
    if "axion" in which:
        fig_axion()
    if "faraday" in which:
        fig_faraday_v2()
    if "single" in which:
        fig_single_quad()
    if "population" in which:
        fig_population()
