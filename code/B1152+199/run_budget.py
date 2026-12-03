"""
run_budget.py
=============

Unified nuisance budget of CLASS B1152+199 for a Q,U fit (Fig. S3b and Sec. III D of the supplemental).

WHAT IT DOES
    1. Collects every amplitude of the budget with its source (nuisances_anc.budget_unified):
         N4  per-epoch added error (lambda_eff^4 s^2 + w^2)^(1/2) of the adopted Faraday fit (flat prior,
             revision-3 grid, faraday_joint.py); the range over the seven priors is stored as metadata;
         A1  rough source (OU, 1.0915 deg, 120 d source frame) per epoch, whisker to the smooth source
             (SE, 6.0 deg, 50.1 d); epoch mean with the full OU covariance at 20-d observed spacing;
         C2  lower and upper ends of the Stokes-map range (b1152_data.C2_RANGE), central values as metadata;
         C3, N2, N3 per epoch; A3 = 0; A4 = 1e-7 deg; A2 = 0 (not a term); C1 line fit only, in no total.
    2. Totals total(N) = sqrt((N4^2 + C3^2 + N2^2 + N3^2)/N + A1_mean(N)^2 + C2^2 + A4^2) for N = 1, 5, 100
       at both ends of C2, verified three ways (budget_unified; an independent per-term evaluation; a Monte
       Carlo of epoch means with the OU source process drawn explicitly). Stops if they disagree by > 0.02 deg.
    3. The closure-test offsets of panel (a) (line fit minus injected value at the C1 rung and at the last
       rung) from the cached ladder of run_b1152.py (caches/B1152+199/run_b1152_plot_cache.pkl), without the A2 rung.
    4. The superseded budgets (revision-3 entries) and a log of old -> new numbers.

USAGE
    python run_budget.py             writes caches/B1152+199/budget_unified.json and prints the summary
    python make_figures.py 11        then redraws Fig. S3 (B1152_fig11_nuisance_ladder) from it
OPTIONS      none
OUTPUTS      caches/B1152+199/budget_unified.json
REQUIREMENTS numpy, scipy; nuisances_anc.py, b1152_data.py, faraday_joint.py, ../unified_nuisances.py;
             caches caches/B1152+199/stokes_table_double.json, caches/common/size_bounds.json, caches/B1152+199/run_b1152_plot_cache.pkl
RUNTIME      about 20 s on one laptop core (7 Faraday posteriors on a 41^3 grid, a 40 000-draw Monte Carlo);
             memory < 300 MB. Measured on a 2-core laptop (WSL2).
"""
import json
import os
import pickle

import numpy as np

import nuisances_anc as NA
from b1152_data import GEOMETRY, OU_SIGMA_INF_DEG, OU_TAU_DAYS, NUISANCE_AMPLITUDES

from paths import CACHE_B1152

OUT = os.path.join(CACHE_B1152, "budget_unified.json")
N_LIST = (1, 5, 100)
TOL_DEG = 0.02


def _per_term_total(n4, c2, n, a1_mean):
    """Independent evaluation of the total from the individual amplitudes."""
    per_epoch = [n4, NUISANCE_AMPLITUDES["C3"]["amplitude_deg"], NUISANCE_AMPLITUDES["N2"]["amplitude_deg"],
                 NUISANCE_AMPLITUDES["N3"]["amplitude_deg"]]
    static = [c2, NUISANCE_AMPLITUDES["A4"]["amplitude_deg"], NUISANCE_AMPLITUDES["A3"]["amplitude_deg"]]
    return float(np.sqrt(sum(x ** 2 for x in per_epoch) / n + a1_mean ** 2 + sum(x ** 2 for x in static)))


def _monte_carlo_total(n4, c2, n, spacing_obs_days, n_draw=40000, seed=20261202):
    """Rms of the epoch mean with the source angle drawn as an OU process at the emission times of both images."""
    rng = np.random.default_rng(seed)
    z = GEOMETRY.z_qso
    d = GEOMETRY.delay_obs_days / (1.0 + z)
    t = np.arange(n) * spacing_obs_days / (1.0 + z)
    tt = np.r_[t, t - d]
    cov = OU_SIGMA_INF_DEG ** 2 * np.exp(-np.abs(tt[:, None] - tt[None, :]) / OU_TAU_DAYS)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(2 * n))
    th = rng.standard_normal((n_draw, 2 * n)) @ L.T
    a1 = th[:, :n] - th[:, n:]
    sd_ind = np.sqrt(n4 ** 2 + sum(NUISANCE_AMPLITUDES[k]["amplitude_deg"] ** 2 for k in ("C3", "N2", "N3")))
    m = (a1 + rng.standard_normal((n_draw, n)) * sd_ind).mean(1) + c2 * rng.choice([-1.0, 1.0], n_draw)
    return float(np.sqrt(np.mean(m ** 2))), float(np.std(m ** 2) / (2 * np.sqrt(np.mean(m ** 2)) * np.sqrt(n_draw)))


def _ladder_offsets():
    with open(os.path.join(CACHE_B1152, "run_b1152_plot_cache.pkl"), "rb") as fh:
        for name, args, _ in pickle.load(fh):
            if name == "fig_nuisance_ladder":
                rows = [r for r in args[0] if r["term"] != "A2"]
                break
    off = {r["term"]: r["recovered_line_deg"] - r["injected_topo_deg"] for r in rows}
    off_qu = {r["term"]: r["recovered_qu_deg"] - r["injected_topo_deg"] for r in rows}
    return {"rungs": [r["term"] for r in rows],
            "line_minus_injected_deg": off, "qu_minus_injected_deg": off_qu,
            "line_offset_at_C1_deg": off["C1"], "line_offset_at_last_rung_deg": off[rows[-1]["term"]],
            "last_rung": rows[-1]["term"],
            "max_abs_qu_offset_deg": max(abs(v) for v in off_qu.values()),
            "source": "caches/B1152+199/run_b1152_plot_cache.pkl (run_b1152.py, section 3), A2 rung dropped"}


def _superseded():
    """The budgets that produced the earlier text (C1 static, A1 / sqrt(N))."""
    def tot(n4, c1, a2, c2, n, a1=0.6846):
        return float(np.sqrt((n4 ** 2 + a1 ** 2) / n + c1 ** 2 + a2 ** 2 + c2 ** 2 + 0.08 ** 2 + 0.02 ** 2 + 0.01 ** 2))
    v = {"revision 3 / v1.2 (C1 1.20 static, A2 0.062, C2 0.117, N4 8.07, A1/sqrt(N))":
             {str(n): tot(8.07, 1.20, 0.062, 0.117, n) for n in N_LIST},
         "revision 3 (C2 0.091 instead of 0.117)": {str(n): tot(8.07, 1.20, 0.062, 0.091, n) for n in N_LIST},
         "code before Dec 2026 (A2 0, C2 0.046; still C1 static, N4 8.07, A1/sqrt(N))":
             {str(n): tot(8.07, 1.20, 0.0, 0.046, n) for n in N_LIST}}
    return v


def main():
    B = NA.budget_unified(N_LIST)
    n4 = B["amplitudes"]["N4"]["deg"]
    c2lo, c2hi = B["amplitudes"]["C2"]["deg"], B["amplitudes"]["C2"]["upper_deg"]
    sp = B["amplitudes"]["A1"]["epoch_spacing_obs_days"]

    # ---- three independent evaluations of every total
    checks = {}
    for lab, c2 in (("c2_lower", c2lo), ("c2_upper", c2hi)):
        checks[lab] = {}
        for n in N_LIST:
            a = B["totals_deg"][lab][str(n)]
            b = _per_term_total(n4, c2, n, B["A1_mean_deg"][str(n)])
            c, c_err = _monte_carlo_total(n4, c2, n, sp)
            checks[lab][str(n)] = {"budget_unified": a, "per_term": b, "monte_carlo": c, "monte_carlo_err": c_err}
            assert abs(a - b) < 1e-9, (lab, n, a, b)
            assert abs(a - c) < max(TOL_DEG, 4 * c_err), (lab, n, a, c, c_err)

    # ---- the expected values (N4 = 8.2 or 8.07, C2 = 0.05 or 32.7), within 0.02 deg
    def total_with(n4x, c2x, n):
        return _per_term_total(n4x, c2x, n, B["A1_mean_deg"][str(n)])
    expected = {"N4 8.2, C2 0.05": ((8.2, 0.05), (8.23, 3.70, 0.82)),
                "N4 8.07, C2 0.05": ((8.07, 0.05), (8.10, 3.64, 0.81)),
                "N4 8.2, C2 32.7": ((8.2, 32.7), (33.7, 32.9, 32.7))}
    exp_out = {}
    for lab, ((n4x, c2x), ref) in expected.items():
        got = [total_with(n4x, c2x, n) for n in N_LIST]
        exp_out[lab] = {"computed": got, "expected": list(ref), "max_abs_diff": max(abs(g - r) for g, r in zip(got, ref))}
        assert exp_out[lab]["max_abs_diff"] <= TOL_DEG + 0.005, (lab, got, ref)   # expectations are rounded
    a1_ref = {"1": 0.685, "5": 0.436, "100": 0.045}
    assert all(abs(B["A1_mean_deg"][k] - v) < 0.002 for k, v in a1_ref.items()), B["A1_mean_deg"]

    lad = _ladder_offsets()
    sup = _superseded()
    log = [
        ("N4 [deg]", "8.07 (mean of revision-3 per-epoch inflations, hard-coded)", f"{n4:.2f} (flat-prior fit, computed)"),
        ("A2 [deg]", "0.062 static (revision 3); rung in panel (a), row in panel (b)", "0, not a term; rung and row removed"),
        ("C1 [deg]", "1.20 counted as a static floor", "1.20 shown open (line fit only), in no total"),
        ("C2 lower end [deg]", "0.091 (rev. 3) / 0.117 (v1.2) / 0.046 hard-coded", f"{c2lo:.3f} from the Stokes-map table"),
        ("C2 upper end [deg]", "32.7 hard-coded", f"{c2hi:.2f} from the Stokes-map table"),
        ("A1 epoch mean, N = 5 [deg]", "0.685/sqrt(5) = 0.306", f"{B['A1_mean_deg']['5']:.3f} (OU covariance, 20-d spacing)"),
        ("A1 epoch mean, N = 100 [deg]", "0.0685", f"{B['A1_mean_deg']['100']:.3f}"),
    ] + [(f"total, N = {n}, C2 lower end [deg]",
          f"{list(sup.values())[0][str(n)]:.2f} (text) / {list(sup.values())[2][str(n)]:.2f} (code before)",
          f"{B['totals_deg']['c2_lower'][str(n)]:.2f}") for n in N_LIST] \
        + [(f"total, N = {n}, C2 upper end [deg]", "-", f"{B['totals_deg']['c2_upper'][str(n)]:.2f}") for n in N_LIST] \
        + [("panel (a): line fit above injected, last rung [deg]", "+4.4 (text)", f"{lad['line_offset_at_last_rung_deg']:+.2f}"),
           ("panel (a): line fit above injected, C1 rung [deg]", "4.26 (Sec. II C)", f"{lad['line_offset_at_C1_deg']:+.2f}")]

    out = {"system": "CLASS B1152+199", "fit": "Q,U", **B, "verification": checks, "expected_values": exp_out,
           "panel_a": lad, "superseded_totals_deg": sup,
           "old_to_new": [{"quantity": q, "old": o, "new": nw} for q, o, nw in log]}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)

    print("UNIFIED Q,U-FIT BUDGET, CLASS B1152+199")
    print(f"   N4 {n4:.3f} deg (priors {B['amplitudes']['N4']['range_over_priors_deg'][0]:.2f}-"
          f"{B['amplitudes']['N4']['range_over_priors_deg'][1]:.2f})   C2 {c2lo:.4f}-{c2hi:.2f} deg "
          f"(central {B['amplitudes']['C2']['central_lower_deg']:.3f}, {B['amplitudes']['C2']['central_upper_deg']:.1f})")
    print("   A1_mean(N):", {k: round(v, 4) for k, v in B["A1_mean_deg"].items()})
    for lab in ("c2_lower", "c2_upper"):
        print(f"   total, {lab}:", {n: f"{v['budget_unified']:.3f} | {v['per_term']:.3f} | MC {v['monte_carlo']:.3f}"
                                   for n, v in checks[lab].items()})
    print(f"   panel (a): line - injected at C1 {lad['line_offset_at_C1_deg']:+.3f}, at {lad['last_rung']} "
          f"{lad['line_offset_at_last_rung_deg']:+.3f}; |Q,U - injected| <= {lad['max_abs_qu_offset_deg']:.3f}")
    print("\nOLD -> NEW")
    for q, o, nw in log:
        print(f"   {q:52s} {o:70s} -> {nw}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
