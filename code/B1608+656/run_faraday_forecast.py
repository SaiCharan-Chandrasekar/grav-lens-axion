"""
run_faraday_forecast.py  (gravlensax)
=================================================================

Validation, robustness and cost of the within-epoch Faraday treatment of CLASS B1608+656 on the
REALISTIC observing forecast (X + Ku + K in the A and B configurations, 4.4 yr, 21 usable epochs,
thermal noise so that the faint image D is noisy, realistic rotation measures and depolarization).

ADOPTED TREATMENT ("hier+session+cx"): one rotation measure per image and epoch under a hierarchical
prior; a session screen in EVERY image-epoch, with the session boundaries taken from the observing log;
second Faraday components selected against the model that already contains the screen
(rm_epochs.fit_bcd(session_with_cx=True)); a goodness-of-fit rule (reduced chi^2 above the 99th
percentile of the validated cases, 1.128) that rejects a fit, the acceptance entering the coverage and
the detection efficiency. The cluster-robust (sandwich) error was tested as an alternative and is not
adopted. Stages `robust` and `summary` analyse the same mocks with the session screen dropped where a
second component is selected; they are the paired comparison shown in figS_faraday.

STAGES
    cost      Asimov (noiseless) Gauss-Newton covariance of the per-image offsets on the realistic
              schedule, WITH the extra parameters of the treatment:
                base            the forecast covariance C3 as used by run_reach.py (check against
                                caches/B1608+656/q3r_realistic.json)
                +epochRM        one RM offset per image-epoch (hierarchical width 10 rad/m^2)
                +session(X)     session screen on the X-band channels (nu < 12 GHz), every image-
                                epoch, hierarchical width sigma_s = 3, 10, 30, 100 rad/m^2
                                (an unconstrained screen did not converge in 20 min and is not used)
                +session(K)     the same with the K-band channels (nu > 18 GHz) as second session
                +2nd comp       second Faraday component in 25% of the image-epochs
              For each: sigma_k of the six admissible patterns, their inflation over the base,
              and the conditional E/N_95 at 16 h per band per epoch (1008 h) for the scenario
              "ordered, 1 pc" through run_reach.evaluate. The covariance cost and the faint-
              image noise are therefore both in the numbers.                    (1 core; minutes per row,
              hours for the second-component row: its own Slurm job, resumable per row)
    robust    Monte Carlo of the complete adopted procedure (rm_epochs.fit_bcd, session_all) on
              mocks OUTSIDE the validated component models, with thermal noise:
                V2, V3 the two validated component models, one at a time, now with thermal noise
                R0 both together     session change 10 rad/m^2 at 7 GHz + complexity (f = 0.15, 150)
                R1 wrong split       session boundary at 5 GHz, analysis assumes 7 GHz
                R2 strong, near      second component f = 0.4 at sigma = 40 rad/m^2 (near-degenerate)
                R3 both, larger      session 30 rad/m^2 and complexity f = 0.3, sigma = 300 rad/m^2
              Output per case: bias, scatter, rms pull, 68/95% coverage of the amplitude.
              (--n trials per case; one trial takes 1-3 min on one core)
    v21       (v2.1) closing the combined session/component failures. The SAME mocks as `robust`
              (same seeds, so the comparison with the adopted treatment is paired), analysed with the
              ACTUAL session boundary (known from the observing log: intra_split_GHz of the mock) by
                S   adopted "hier+session" (session screen dropped where a second component is
                    selected), with the Gauss-Newton error (S-GN) and the image-epoch cluster-robust
                    (sandwich) error (S-CR, the alternative treatment)
                U   "hier+session+cx" (session screen kept in every image-epoch, second component
                    selected against it; rm_epochs.fit_bcd(session_with_cx=True)), U-GN and U-CR
              Each trial stores q, both errors and chi^2_red of each fit. Two fits per trial,
              ~1-3 min on one core. Cases: V2, V3, R0, R1 (boundary at 5 GHz, now known), R2, R3.
    summary21 bias, rms pull, 68/95% coverage per case and treatment; a goodness-of-fit rule
              (reject when chi^2_red exceeds the 99th percentile of the validated cases V2+V3, from
              their mean + 2.326 sd) is applied and its acceptance enters the coverage (accepted
              trials) and the detection efficiency (the acceptance fraction multiplies it).
USAGE
    python run_faraday_forecast.py --stage v21 --n 40 --procs 32        (resumable; cluster: run_hpc.slurm)
    python run_faraday_forecast.py --stage summary21
    python run_faraday_forecast.py --stage cost
    python run_faraday_forecast.py --stage robust --n 12 --procs 2      (resumable; trials cached)
    python run_faraday_forecast.py --stage summary
PROGRESS
    robust: one line per finished trial; trials cached in caches/B1608+656/faraday_forecast_trials/.
OUTPUT
    caches/B1608+656/faraday_forecast_cost.json, caches/B1608+656/faraday_forecast_robust.json,
    caches/B1608+656/faraday_v21_trials/*.json, caches/B1608+656/faraday_v21.json
REQUIREMENTS
    numpy, scipy; the quad modules; caches/B1608+656/q3r_realistic.json, caches/B1608+656/rmvar_threshold.json.
"""
import argparse, json, os, sys, time
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_reach as rr
import quad_forecast as qf
from quad_fit import fit_joint, rm_synthesis
from quad_mock import MockConfig, generate
from quad_model import CHI_QUANTUM_DEG
from quad_systems import BandSpec, TARGET, get_system
from paths import CACHE_B1608

CACHE = CACHE_B1608
SYS = get_system(TARGET)
I_REF = SYS.image_names().index(SYS.ref_image)
COVERAGE, YEARS = "X+Ku+K in A and B", 4.4


def _asimov():
    labels = qf.SCHEDULE_COVERAGE[COVERAGE]
    bands = [qf.BAND_LIBRARY[k] for k in labels]
    days, confs = qf.vla_schedule(YEARS)
    cfg = MockConfig(system=SYS, bands=bands, epoch_days=days, band_mask=qf.schedule_mask(labels, confs),
                     anomaly_coefficient=0.0, winding_override=(0, 0, 0, 0), noise_model="thermal",
                     t_int_hr=1.0, noiseless=True, pa_drift_rate_deg_per_day=0.05,
                     pa_drift_correlation_days=120.0, seed=4242, RM_time_jitter_rad_m2=0.0,
                     RM_image_rad_m2=dict(qf.REALISTIC_RM),
                     sigma_RM_image_rad_m2={k: qf.REALISTIC_SIGMA_RM for k in "ABCD"},
                     pol_scale=qf.REALISTIC_POL_SCALE)
    d = generate(cfg)
    _, _, R, _ = rm_synthesis(d)
    return d, R, len(days)


def _c3(d, R, **kw):
    f = fit_joint(d, "M2", RM_init=R, i_ref=I_REF, chromatic="global", **kw)
    sl = f.layout.slices["dchi_free"]
    return np.array(f.cov[sl, sl]), f.layout.n_param


def stage_cost():
    t0 = time.time()
    d, R, n_ep = _asimov()
    sh = rr.shares(CACHE)
    ms = rr.load(CACHE, rr.MICRO_TABLE)
    so = rr.static_offsets("ordered_two", 1.0, 0.2, 0.3, 600.0, table=ms)
    q3r = rr.load(CACHE, "q3r_realistic.json")
    C_cache = np.array(q3r["grid"][f"{COVERAGE}|{YEARS:g}|global"]["C3"], float)
    nI, nE = d.n_img, d.n_epoch
    allsel = np.ones((nI, nE), bool)
    rng = np.random.default_rng(63)
    variants = [("base", {})]
    variants.append(("+epochRM (10 rad/m2)", {"rm_jitter_sigma": 10.0}))
    for s in (3.0, 10.0, 30.0, 100.0):
        variants.append((f"+session X, sigma_s = {s:g}" if s < 1e3 else "+session X, free",
                         {"rm_jitter_sigma": 10.0, "session_mask": d.nu_GHz < 12.0, "session_sel": allsel, "session_prior": s}))
    variants.append(("+session K, sigma_s = 10", {"rm_jitter_sigma": 10.0, "session_mask": d.nu_GHz > 18.0,
                                                  "session_sel": allsel, "session_prior": 10.0}))
    for frac in (0.25,):
        sel = rng.random((nI, nE)) < frac if frac < 1 else allsel
        variants.append((f"+session X (10) + 2nd component in {int(round(100 * frac))}%",
                         {"rm_jitter_sigma": 10.0, "session_mask": d.nu_GHz < 12.0, "session_sel": allsel,
                          "session_prior": 10.0, "cx_sel": sel,
                          "cx_init": (np.full(int(sel.sum()), 0.15), np.full(int(sel.sum()), 150.0))}))
    out = {"coverage": COVERAGE, "years": YEARS, "n_epoch": n_ep, "t_ref_hr": 1.0, "rows": [],
           "hours_on_source_at_16h": 63 * 16.0,
           "sigma_P_over_P": {nm: float(np.mean(d.sigma[i]) / np.mean(np.hypot(d.Q[i], d.U[i])))
                              for i, nm in enumerate(SYS.image_names())}}
    prev = os.path.join(CACHE, "faraday_forecast_cost.json")          # resume: keep finished variants
    if os.path.exists(prev):
        out["rows"] = [r for r in json.load(open(prev))["rows"] if "error" not in r]
        base = next((r for r in out["rows"] if r["variant"] == "base"), None)
    done = {r["variant"] for r in out["rows"]}
    for name, kw in variants:
        if name in done:
            continue
        try:
            C3, npar = _c3(d, R, **kw)
        except Exception as e:                                   # a variant the fitter cannot evaluate
            out["rows"].append({"variant": name, "error": repr(e)[:200]}); print(f"  {name}: FAILED {e!r}"[:160], flush=True); continue
        res = {}
        for t in (4.0, 16.0, 64.0):
            res[f"{t:g}"] = rr.evaluate(C3, t, so, 0.0, n_ep, sh)[1]["profiled"]
        # per-pattern statistical errors at 16 h without the static floor
        F0 = qf.total_metric(np.asarray(C3), 1.0, 16.0, 0.0, I_REF)
        rows0 = rr.pattern_summary(F0, rr.TEMPLATES, rr.ADMISSIBLE)
        ex0 = qf.exclusion_definitions(rows0, sh)
        sig_k = {"".join(str(int(v)) for v in r["winding"]): r["sigma_dchi_deg"] for r in rows0 if r["admissible"]}
        row = {"variant": name, "n_param": int(npar), "C3_diag_deg2": np.diag(C3).tolist(),
               "EN95_4h": res["4"], "EN95_16h": res["16"], "EN95_64h": res["64"],
               "EN95_16h_no_floor": ex0["profiled"], "sigma_k_16h_no_floor_deg": sig_k}
        if name == "base":
            row["max_rel_diff_to_q3r_cache"] = float(np.max(np.abs(C3 - C_cache) / np.abs(C_cache)))
            base = row
        row["cost_factor_sigma_16h_no_floor"] = row["EN95_16h_no_floor"] / (base["EN95_16h_no_floor"])
        row["offset_error_inflation_ACD"] = np.sqrt(np.diag(C3) / np.array(base["C3_diag_deg2"])).tolist()
        out["rows"].append(row)
        json.dump(out, open(os.path.join(CACHE, "faraday_forecast_cost.json"), "w"), indent=1)   # incremental
        print(f"  {name:48s} n_par {npar:4d}  E/N95(16 h) {row['EN95_16h']:.3f}  no floor {row['EN95_16h_no_floor']:.3f} "
              f"(x{row['cost_factor_sigma_16h_no_floor']:.3f})  offsets A,C,D x{np.round(row['offset_error_inflation_ACD'], 3)}", flush=True)
    out["runtime_s"] = time.time() - t0
    json.dump(out, open(os.path.join(CACHE, "faraday_forecast_cost.json"), "w"), indent=1)


# ------------------------------------------------------------------------------------------
BANDS_R = [BandSpec("S", 3.0, 2000.0, 4), BandSpec("C", 6.0, 4000.0, 6),
           BandSpec("X", 10.0, 4000.0, 6), BandSpec("Ku", 15.0, 6000.0, 6)]
ROBUST = {
    "V2 session change only": dict(RM_time_jitter_rad_m2=30.0, RM_intra_jitter_rad_m2=10.0),
    "V3 complexity only": dict(RM_time_jitter_rad_m2=30.0, faraday_complex_frac=0.15, faraday_complex_sigma_rad_m2=150.0),
    "R0 session and complexity together": dict(RM_time_jitter_rad_m2=30.0, RM_intra_jitter_rad_m2=10.0,
                                faraday_complex_frac=0.15, faraday_complex_sigma_rad_m2=150.0),
    "R1 wrong session split (5 GHz)": dict(RM_time_jitter_rad_m2=30.0, RM_intra_jitter_rad_m2=10.0, intra_split_GHz=5.0),
    "R2 strong near-degenerate component": dict(RM_time_jitter_rad_m2=30.0, faraday_complex_frac=0.4,
                                                faraday_complex_sigma_rad_m2=40.0),
    "R3 session 30 + complexity 0.3/300": dict(RM_time_jitter_rad_m2=30.0, RM_intra_jitter_rad_m2=30.0,
                                               faraday_complex_frac=0.3, faraday_complex_sigma_rad_m2=300.0),
}


def _robust_trial(args):
    case, seed = args
    tdir = os.path.join(CACHE, "faraday_forecast_trials"); os.makedirs(tdir, exist_ok=True)
    path = os.path.join(tdir, f"{case[:2]}_{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from rm_epochs import decompose, epoch_fits, fit_bcd
    thr = json.load(open(os.path.join(CACHE, "rmvar_threshold.json")))
    t0 = time.time()
    d = generate(MockConfig(system=SYS, bands=BANDS_R, n_epochs=12, epoch_spacing_days=45.0, anomaly_coefficient=1.0,
                            winding_override=(1, 0, 1, 0), noise_model="thermal", t_int_hr=4.0, seed=seed, **ROBUST[case]))
    _, _, R, _ = rm_synthesis(d)
    dec = decompose(epoch_fits(d))
    out = {"case": case, "seed": seed}
    try:
        f, sel, info = fit_bcd(d, dec, d.nu_GHz < 7.0, thr["thr_session"], thr["thr_cx"], "M1",
                               winding=d.truth["winding"], RM_init=R, i_ref=I_REF, session_all=True)
        out.update({"q": float(f.dchi_topo_deg), "err": float(f.dchi_topo_err_deg), "chi2_red": float(f.chi2_red),
                    "frac_cx": float(sel["cx_sel"].mean())})
    except Exception as e:
        out["error"] = repr(e)[:200]
    out["time_s"] = time.time() - t0
    json.dump(out, open(path, "w"))
    return out


def stage_robust(n, procs):
    from multiprocessing import Pool
    jobs = [(c, 760000 + k) for k in range(n) for c in ROBUST]
    t0 = time.time(); rows = []
    with Pool(procs) as pool:
        for r in pool.imap_unordered(_robust_trial, jobs):
            rows.append(r)
            print(f"[{len(rows)}/{len(jobs)}] {r['case'][:28]:28s} seed {r['seed']} q {r.get('q', float('nan')):+.4f} "
                  f"+- {r.get('err', float('nan')):.4f}  {r['time_s']:.0f} s  elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
    stage_summary()


def stage_summary():
    tdir = os.path.join(CACHE, "faraday_forecast_trials")
    rows = [json.load(open(os.path.join(tdir, f))) for f in sorted(os.listdir(tdir))] if os.path.isdir(tdir) else []
    out = {"truth_deg": CHI_QUANTUM_DEG, "noise": "thermal, 4 h per band per epoch, S+C+X+Ku, 12 epochs", "cases": {}}
    for c in ROBUST:
        x = [r for r in rows if r["case"][:2] == c[:2] and "q" in r]
        if not x:
            continue
        q = np.array([r["q"] for r in x]); e = np.array([r["err"] for r in x]); z = (q - CHI_QUANTUM_DEG) / e
        out["cases"][c] = {"n": len(x), "n_failed": sum(1 for r in rows if r["case"][:2] == c[:2] and "q" not in r),
                           "bias_deg": float(q.mean() - CHI_QUANTUM_DEG), "bias_err_deg": float(q.std(ddof=1) / np.sqrt(len(q))) if len(q) > 1 else None,
                           "scatter_deg": float(q.std(ddof=1)) if len(q) > 1 else None, "median_err_deg": float(np.median(e)),
                           "rms_pull": float(np.sqrt(np.mean(z ** 2))), "cov68": float(np.mean(abs(z) < 1)), "cov95": float(np.mean(abs(z) < 1.96)),
                           "frac_cx_selected": float(np.mean([r["frac_cx"] for r in x]))}
    json.dump(out, open(os.path.join(CACHE, "faraday_forecast_robust.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------ v2.1
def _v21_trial(args):
    case, seed = args
    tdir = os.path.join(CACHE, "faraday_v21_trials"); os.makedirs(tdir, exist_ok=True)
    path = os.path.join(tdir, f"{case[:2]}_{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    from rm_epochs import decompose, epoch_fits, fit_bcd, cluster_robust_error
    thr = json.load(open(os.path.join(CACHE, "rmvar_threshold.json")))
    t0 = time.time()
    d = generate(MockConfig(system=SYS, bands=BANDS_R, n_epochs=12, epoch_spacing_days=45.0, anomaly_coefficient=1.0,
                            winding_override=(1, 0, 1, 0), noise_model="thermal", t_int_hr=4.0, seed=seed, **ROBUST[case]))
    split = ROBUST[case].get("intra_split_GHz", 7.0)          # actual session boundary (observing log)
    _, _, R, _ = rm_synthesis(d)
    dec = decompose(epoch_fits(d))
    out = {"case": case, "seed": seed, "split_GHz": split}
    for tag, kw in (("S", {}), ("U", {"session_with_cx": True})):
        try:
            f, sel, info = fit_bcd(d, dec, d.nu_GHz < split, thr["thr_session"], thr["thr_cx"], "M1",
                                   winding=d.truth["winding"], RM_init=R, i_ref=I_REF, session_all=True, **kw)
            out[tag] = {"q": float(f.dchi_topo_deg), "err_gn": float(f.dchi_topo_err_deg),
                        "err_cr": cluster_robust_error(d, f), "chi2_red": float(f.chi2_red), "dof": int(f.dof),
                        "frac_cx": float(sel["cx_sel"].mean())}
        except Exception as e:
            out[tag] = {"error": repr(e)[:200]}
    out["time_s"] = time.time() - t0
    json.dump(out, open(path, "w"))
    return out


def stage_v21(n, procs):
    from multiprocessing import Pool
    jobs = [(c, 760000 + k) for k in range(n) for c in ROBUST]
    if os.environ.get("FARADAY_REVERSE"):          # a second process can work from the other end
        jobs = jobs[::-1]
    t0 = time.time(); k = 0
    with Pool(procs) as pool:
        for r in pool.imap_unordered(_v21_trial, jobs):
            k += 1; el = time.time() - t0
            print(f"[{k}/{len(jobs)}] {r['case'][:28]:28s} seed {r['seed']} "
                  + "  ".join(f"{t}: {r[t].get('q', float('nan')):+.3f} +- {r[t].get('err_gn', float('nan')):.3f}/{r[t].get('err_cr', float('nan')):.3f} "
                              f"chi2r {r[t].get('chi2_red', float('nan')):.2f}" for t in ("S", "U"))
                  + f"  {r['time_s']:.0f} s; left ~{el / k * (len(jobs) - k) / 60:.0f} min", flush=True)
    stage_summary21()


def _cov(z):
    z = np.asarray(z)
    return {"n": int(z.size), "rms_pull": float(np.sqrt(np.mean(z ** 2))) if z.size else None,
            "cov68": float(np.mean(abs(z) < 1)) if z.size else None, "cov95": float(np.mean(abs(z) < 1.96)) if z.size else None}


def stage_summary21():
    tdir = os.path.join(CACHE, "faraday_v21_trials")
    rows = [json.load(open(os.path.join(tdir, f))) for f in sorted(os.listdir(tdir))] if os.path.isdir(tdir) else []
    out = {"truth_deg": CHI_QUANTUM_DEG, "validated": ["V2", "V3"], "gof": {}, "cases": {}}
    for t in ("S", "U"):                                        # goodness-of-fit rule, calibrated on V2 + V3
        c = np.array([r[t]["chi2_red"] for r in rows if r["case"][:2] in ("V2", "V3") and "q" in r.get(t, {})])
        if c.size > 2:
            out["gof"][t] = {"n_cal": int(c.size), "mean": float(c.mean()), "sd": float(c.std(ddof=1)),
                             "threshold": float(c.mean() + 2.326 * c.std(ddof=1))}
    for case in ROBUST:
        x = [r for r in rows if r["case"][:2] == case[:2]]
        if not x:
            continue
        D = {"n": len(x)}
        for t in ("S", "U"):
            ok = [r[t] for r in x if "q" in r.get(t, {})]
            if not ok:
                continue
            q = np.array([o["q"] for o in ok]); egn = np.array([o["err_gn"] for o in ok]); ecr = np.array([o["err_cr"] for o in ok])
            c2 = np.array([o["chi2_red"] for o in ok]); thr = out["gof"].get(t, {}).get("threshold", np.inf)
            acc = c2 <= thr
            dq = q - CHI_QUANTUM_DEG
            D[t] = {"n_ok": len(ok), "n_failed": len(x) - len(ok), "bias_deg": float(dq.mean()),
                    "bias_err_deg": float(dq.std(ddof=1) / np.sqrt(len(dq))) if len(dq) > 1 else None,
                    "scatter_deg": float(dq.std(ddof=1)) if len(dq) > 1 else None,
                    "median_err_gn_deg": float(np.median(egn)), "median_err_cr_deg": float(np.median(ecr)),
                    "chi2_red_median": float(np.median(c2)), "frac_cx": float(np.mean([o["frac_cx"] for o in ok])),
                    "GN": _cov(dq / egn), "CR": _cov(dq / ecr), "acceptance": float(acc.mean()),
                    "GN_accepted": _cov(dq[acc] / egn[acc]), "CR_accepted": _cov(dq[acc] / ecr[acc])}
        out["cases"][case] = D
    json.dump(out, open(os.path.join(CACHE, "faraday_v21.json"), "w"), indent=1)
    for case, D in out["cases"].items():
        print(case)
        for t in ("S", "U"):
            if t in D:
                v = D[t]
                print(f"   {t}: n {v['n_ok']:2d} bias {v['bias_deg']:+.4f}+-{v['bias_err_deg'] or 0:.4f} scatter {v['scatter_deg'] or 0:.4f} "
                      f"err GN {v['median_err_gn_deg']:.4f} CR {v['median_err_cr_deg']:.4f} | pull GN {v['GN']['rms_pull']:.2f} CR {v['CR']['rms_pull']:.2f} "
                      f"| cov68 GN {v['GN']['cov68']:.2f} CR {v['CR']['cov68']:.2f} | chi2r {v['chi2_red_median']:.2f} acc {v['acceptance']:.2f}")
    print("GoF:", out["gof"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["cost", "robust", "summary", "v21", "summary21"])
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    {"cost": stage_cost, "robust": lambda: stage_robust(a.n, a.procs), "summary": stage_summary,
     "v21": lambda: stage_v21(a.n, a.procs), "summary21": stage_summary21}[a.stage]()
