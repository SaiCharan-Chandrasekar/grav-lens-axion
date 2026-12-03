"""
run_population.py  (gravlensax)
============================================
Population likelihood of quad surveys at ONE common operating point: a survey-wide false-alarm
probability FAP = 1.35e-3 (one-sided 3 sigma) for the discovery statistic T_0 of the Supplemental
Material, with the nuisance population eta = (sigma_a, f_out) profiled continuously (f_out exactly,
sigma_a^2 on a lattice of 2e-5 deg^2), using the statistic of run_flagship.py.

Calibration of the operating point and power:
  1. CALIBRATION bank   n_cal string-free surveys per calibrating population (clean, moderate, and
                        adverse for N1500_t16). The threshold is the largest empirical (1 - FAP)
                        quantile over these populations (no tail extrapolation).
  2. FREEZE             --stage freeze writes caches/common/population/frozen_thresholds.json (threshold, bank
                        sizes, order-statistic interval, SHA-256 of the calibration chunks). It refuses
                        to freeze an incomplete bank. Nothing after this point can move the threshold.
  3. VALIDATION bank    n_val NEW string-free surveys per population (independent seeds), including the
                        moderate control and the SHARED-calibration control (an achromatic offset of
                        image D common to all targets of a survey, N(0, 0.05 deg)). Reported: exceedances,
                        expected count, Clopper-Pearson 68% and 95% intervals on the realised FAP.
                        --stage val refuses to run without a frozen threshold.
  4. POWER              pi_k(A_E) with k threaded targets; P_det(A_E, xi) = sum_k Binom(k|N, p xi) pi_k at
                        the FROZEN threshold; Monte Carlo uncertainty from Clopper-Pearson intervals on
                        pi_k and a parametric bootstrap of xi_50 (16th-84th percentiles).
  No 5 sigma statement is made: its tail is not resolved by banks of practical size.

Bank size from the tail precision: the relative error of an estimated FAP is 1/sqrt(n FAP), so
n = 1/(eps^2 FAP). eps = 0.10 -> 7.4e4 (n_cal = 75000, ~101 calibration events above threshold);
n_val = 1e5 -> 135 expected exceedances, eps = 0.086.

USAGE
    python run_population.py --stage cal   --list                 number of chunks of a stage
    python run_population.py --stage cal   --workers 2 [--n-cal 75000] [--designs ...]
    python run_population.py --stage freeze                       -> frozen_thresholds.json
    python run_population.py --stage val   --workers 2 [--n-val 100000]
    python run_population.py --stage power --workers 2 [--scale 16]
    python run_population.py --stage S --chunk-index I [...]      one chunk (Slurm arrays)
    python run_population.py --summary                            -> results_population.json
    POP_CACHE=<dir> python run_population.py ...                 a separate (pilot) cache and results file
    Chunks are cached in caches/common/population/<design>/ (resumable; seeds are hashes of the chunk names,
    so calibration and validation streams are independent, and machines extend one another).
PROGRESS   one line per finished chunk with elapsed time and an estimate of the time left.
COST (s per survey, one core; measured v2.1):      clean  moderate  adverse  shared
           N100_t16 (100 x 1008 h)                 0.09    0.40       -       0.06
           N400_t4  (400 x 252 h)                  0.15    0.33       -       0.10
           N1600_t1 (1600 x 63 h)                  0.45    0.88       -       0.12
           N1500_t16(1500 x 1008 h)                0.15    0.71     ~0.9      0.13
           Full banks (75000 cal + 100000 val, all populations, all designs) ~210 core-hours; power at
           --scale 16 ~80 core-hours. Pete: ~10 h on one 32-core node, ~1 h over 10 nodes (run_hpc.slurm).
           A pilot (N400_t4, banks of 5000) ran 1.4-1.7x slower per survey than this table on a laptop core.
           Laptop (16 threads): ~13 h for the banks; not recommended. Memory < 500 MB per worker.
REQUIREMENTS numpy, scipy; survey_model.py with inputs/survey_target_inputs.npz (export_target_inputs.py),
           run_survey.py, run_flagship.py.
"""
import argparse, json, os, sys, time, zlib
import numpy as np
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import run_survey as R
import run_flagship as FL
from survey_model import Target, E_IMG

from paths import CACHE_COMMON, REPORTS_COMMON

CROOT = os.environ.get("POP_CACHE", os.path.join(CACHE_COMMON, "population"))   # POP_CACHE: separate pilot runs
RESULTS = os.path.join(CROOT, "results_population.json") if "POP_CACHE" in os.environ else os.path.join(REPORTS_COMMON, "results_population.json")
FAP = 1.35e-3
DESIGNS = {"N100_t16": (100, 16.0), "N400_t4": (400, 4.0), "N1600_t1": (1600, 1.0), "N1500_t16": (1500, 16.0)}
CLASSES = [0.5, 1.0, 1.5]                         # depth multipliers, equal proportions
POPS = {"clean": (0.0, 1e-3), "moderate": (0.05, 1e-2), "adverse": (0.10, 5e-2), "shared": (0.0, 1e-3)}
SHARED_SD = 0.05                                  # deg, common offset of image D per survey (stress test)
A_E_TRUE = [0.60, 0.86, 1.22, 1.75, 2.49, 3.56, 5.08, 7.24, 10.4, 14.9]
A_E_MOD = [1.75, 3.56, 7.24]
K_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 25, 40, 65, 100]
N_NOM = {"power:clean": 40, "power:moderate": 40}   # power surveys per (A_E, k) at --scale 1
N_CAL, N_VAL = 75000, 100000                         # string-free surveys per population (see docstring)
CHUNK = 20                                           # surveys per power chunk
CHUNK_NULL = 250                                     # surveys per bank chunk
CAL_POPS = {"N1500_t16": ("clean", "moderate", "adverse")}   # populations that set the threshold
FROZEN = os.path.join(CROOT, "frozen_thresholds.json")
IQ = {a: int(np.argmin(abs(R.EN_AN - a))) for a in A_E_TRUE}
P1 = R.P1
_TG = {}


def _classes(design):
    N, t = DESIGNS[design]
    n = [N // 3, N // 3, N - 2 * (N // 3)]
    return [(n_c, t * m) for n_c, m in zip(n, CLASSES)]


def _target(t, sa, fo):
    key = (round(t, 6), round(sa, 6), round(fo, 6))
    if key not in _TG:
        _TG[key] = Target(scen=R.REF_SCEN, sigma_a_deg=sa, f_out=fo).set_time(t)
    return _TG[key]


TABDIR = os.path.join(CACHE_COMMON, "population", "tables")     # shared by all runs


def _comp(t, k2):
    """Analysis target at depth t and sigma_a^2 = k2 * 2e-5 deg^2. The outlier integral (about 1 s to
    tabulate) is stored once per (t, k2) in caches/common/population/tables/ and loaded by every later process,
    so that single-chunk Slurm tasks do not repeat it."""
    key = ("an", round(t, 6), int(k2))
    if key not in _TG:
        tg = Target(scen=R.REF_SCEN, sigma_a_deg=float(np.sqrt(k2 * FL.DS2)), f_out=0.0).set_time(t)
        tg.f = 0.5
        path = os.path.join(TABDIR, f"lnH_t{t:.4f}_k{int(k2)}.npz")
        try:
            z = np.load(path); tg.h_x, tg.lnH = z["h_x"].astype(float), z["lnH"].astype(float)
        except Exception:
            tg._tabulate_H()
            os.makedirs(TABDIR, exist_ok=True)
            tmp = path + f".{os.getpid()}.tmp.npz"
            np.savez(tmp, h_x=tg.h_x.astype(np.float32), lnH=tg.lnH.astype(np.float32)); os.replace(tmp, path)
        _TG[key] = tg
    return _TG[key]


def _null_at(cls, ds, k2):
    lg, lO = [], []
    for (n_c, t), d in zip(cls, ds):
        tg = _comp(t, k2); lg.append(FL._lg(tg, d)); lO.append(tg.log_O(d))
    lg = np.concatenate(lg); lO = np.concatenate(lO)
    f = FL._fmax(lO)
    lmix = np.logaddexp(np.log1p(-f), (np.log(f) if f > 0 else -np.inf) + lO)
    return float(lg.sum() + lmix.sum()), f, lg, lO


def stats(cls, ds, threaded_mask=None):
    """T_0, sigma_a_hat, f_hat, A_E_hat, xi_hat, n_candidates_threaded, n_candidates_unthreaded."""
    best = None
    for k2 in np.round(FL.S2_COARSE / FL.DS2).astype(int):
        v = _null_at(cls, ds, k2)[0]
        if best is None or v > best[0]:
            best = (v, int(k2))
    k0 = best[1]
    for step, lo, hi in ((10, -5, 6), (1, -10, 11)):
        for k2 in k0 + step * np.arange(lo, hi):
            if k2 >= 0:
                v = _null_at(cls, ds, int(k2))[0]
                if v > best[0]:
                    best = (v, int(k2))
        k0 = best[1]
    F0, kh = best
    f_hat = _null_at(cls, ds, kh)[1]
    top, arg = -np.inf, None
    for k2 in np.unique(np.clip(kh - FL.ALT_STEPS, 0, None)):
        _, f, lg, lO = _null_at(cls, ds, int(k2))
        lS = np.concatenate([_comp(t, k2).log_S(d, R.QAN) for (n_c, t), d in zip(cls, ds)])
        lf = np.log(f) if f > 0 else -np.inf
        a0 = np.logaddexp(np.log1p(-f) + R.L1P[None, :], lf + lO[:, None])
        m = lg.sum() + np.logaddexp(a0[:, None, :], np.log1p(-f) + R.LP[None, None, :] + lS[..., None]).sum(0)
        if m.max() > top:
            top = float(m.max()); iq, ix = np.unravel_index(int(np.argmax(m)), m.shape)
            arg = (f, lO, lS[:, iq], ix)
    top = max(top, F0)
    f, lO, lSq, ix = arg
    lf = np.log(f) if f > 0 else -np.inf
    num = np.log1p(-f) + R.LP[ix] + lSq
    den = np.logaddexp(np.logaddexp(np.log1p(-f) + R.L1P[ix], lf + lO), num)
    cand = (num - den) > np.log(0.5)
    if threaded_mask is None:
        threaded_mask = np.zeros(cand.size, bool)
    return [2.0 * (top - F0), float(np.sqrt(kh * FL.DS2)), float(f_hat), float(R.EN_AN[iq]), float(R.XI_AN[ix]),
            int((cand & threaded_mask).sum()), int((cand & ~threaded_mask).sum())]


def simulate(design, pop, rng, k=0, q=0.0):
    """Data per class; k threaded targets spread over the classes in proportion."""
    sa, fo = POPS[pop]
    cls = _classes(design)
    N = sum(n for n, _ in cls)
    kc = rng.multivariate_hypergeometric([n for n, _ in cls], k) if k else [0] * len(cls)
    ds, masks = [], []
    shared = rng.normal(0.0, SHARED_SD) if pop == "shared" else 0.0
    for (n_c, t), k_c in zip(cls, kc):
        tg = _target(t, sa, fo)
        d = tg.simulate(n_c - k_c, rng)
        if k_c:
            d = np.vstack([d, tg.simulate(k_c, rng, q_deg=q)])
        if shared:
            d = d + shared * E_IMG[3][None, :]
        ds.append(d); masks.append(np.r_[np.zeros(n_c - k_c, bool), np.ones(k_c, bool)])
    return cls, ds, np.concatenate(masks)


def cal_pops(design):
    return CAL_POPS.get(design, ("clean", "moderate"))


def val_pops(design):
    return cal_pops(design) + ("shared",)


def job(args):
    design, name, seed, n, kind, pop, a_e, k = args
    cdir = os.path.join(CROOT, design); os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, f"chunk_{name}.npz")
    if os.path.exists(path):
        return name, 0.0
    t0 = time.time(); rng = np.random.default_rng(seed); out = []
    q = a_e * R.CHI_QUANTUM_DEG if kind == "power" else 0.0
    for i in range(n):
        if kind == "power" and _saturated(cdir, pop, a_e, k):
            out = [[1.0e3] + [np.nan] * 4 + [k, 0]] * n
            break
        cls, ds, mask = simulate(design, pop, rng, k=k if kind == "power" else 0, q=q)
        out.append(stats(cls, ds, mask))
    tmp = path + ".tmp.npz"
    np.savez(tmp, x=np.array(out, float)); os.replace(tmp, path)
    return name, time.time() - t0


def _saturated(cdir, pop, a_e, k, t_sure=40.0):
    hits = 0
    for kk in [x for x in K_GRID if x < k]:
        f = os.path.join(cdir, f"chunk_power-{pop}-{a_e:g}-{kk}_000.npz")
        if os.path.exists(f):
            x = np.load(f)["x"][:, 0]
            hits = hits + 1 if np.all(x >= t_sure) else 0
    return hits >= 2


def _seed(design, name):
    return 1_000_000 + zlib.crc32(f"{design}/{name}".encode()) % 100_000_000


def job_list(stage, designs, scale=1.0, n_cal=N_CAL, n_val=N_VAL):
    jobs = []

    def add(design, tag, n_tot, kind, pop, chunk, a_e=0.0, k=0):
        nc = max(1, int(round(n_tot / chunk)))
        for c in range(nc):
            name = f"{tag}_{c:04d}" if kind == "null" else f"{tag}_{c:03d}"
            jobs.append((design, name, _seed(design, name), chunk, kind, pop, a_e, k))
    for dsg in designs:
        if stage == "cal":
            for pop in cal_pops(dsg):
                add(dsg, f"cal-{pop}", n_cal, "null", pop, CHUNK_NULL)
        elif stage == "val":
            for pop in val_pops(dsg):
                add(dsg, f"val-{pop}", n_val, "null", pop, CHUNK_NULL)
        elif stage == "power":
            for a_e in A_E_TRUE:
                for k in K_GRID:
                    add(dsg, f"power-clean-{a_e:g}-{k}", N_NOM["power:clean"] * scale, "power", "clean", CHUNK, a_e, k)
            for a_e in A_E_MOD:
                for k in K_GRID:
                    add(dsg, f"power-moderate-{a_e:g}-{k}", N_NOM["power:moderate"] * scale, "power", "moderate", CHUNK, a_e, k)
    # cheap designs first, chunk index outermost so that every block fills evenly
    order = sorted(range(len(jobs)), key=lambda i: (int(jobs[i][1].rsplit("_", 1)[1]), DESIGNS[jobs[i][0]][0], i))
    return [jobs[i] for i in order]


# ------------------------------------------------------------------------------------- freeze and summary
def _load(cdir, prefix):
    fs = sorted(f for f in os.listdir(cdir) if f.startswith("chunk_" + prefix + "_") and f.endswith(".npz")
                and not f.endswith(".tmp.npz")) if os.path.isdir(cdir) else []
    return [np.load(os.path.join(cdir, f))["x"] for f in fs], fs


def clopper_pearson(k, n, cl):
    from scipy.stats import beta
    a = (1.0 - cl) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return [lo, hi]


def freeze(designs, n_cal, force=False):
    import hashlib
    fz = json.load(open(FROZEN)) if os.path.exists(FROZEN) else {}
    failed = []
    for dsg in designs:
        if dsg in fz and not force:
            print(f"[{dsg}] already frozen at T_0 = {fz[dsg]['threshold']:.3f} (use --force to refreeze)"); continue
        cdir = os.path.join(CROOT, dsg); want = {j[1] for j in job_list("cal", [dsg], n_cal=n_cal)}
        per, h = {}, hashlib.sha256()
        for pop in cal_pops(dsg):
            xs, fs = _load(cdir, f"cal-{pop}")
            fs_ok = [f for f in fs if f[6:-4] in want]
            if len(fs_ok) < len([w for w in want if w.startswith(f"cal-{pop}_")]):
                print(f"[{dsg}] calibration bank {pop} incomplete ({len(fs_ok)} chunks); not frozen"); per = None; break
            x = np.concatenate([np.load(os.path.join(cdir, f))["x"][:, 0] for f in fs_ok])
            for f in fs_ok:
                h.update(open(os.path.join(cdir, f), "rb").read())
            n = x.size; xs_ = np.sort(x)
            r = n * (1 - FAP); dr = np.sqrt(n * FAP * (1 - FAP))          # order-statistic 68% interval
            per[pop] = {"n_cal": int(n), "q": float(np.quantile(x, 1 - FAP)),
                        "q_68": [float(xs_[max(int(r - dr), 0)]), float(xs_[min(int(r + dr), n - 1)])],
                        "events_above": int((x >= np.quantile(x, 1 - FAP)).sum())}
        if per is None:
            failed.append(dsg); continue
        pop_max = max(per, key=lambda p: per[p]["q"])
        fz[dsg] = {"threshold": per[pop_max]["q"], "set_by": pop_max, "fap": FAP, "per_population": per,
                   "sha256_calibration": h.hexdigest(), "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        print(f"[{dsg}] FROZEN T_0 threshold {per[pop_max]['q']:.3f} (set by {pop_max}; "
              + ", ".join(f"{p} {v['q']:.3f} [{v['q_68'][0]:.2f}, {v['q_68'][1]:.2f}] n={v['n_cal']}" for p, v in per.items()) + ")")
    os.makedirs(CROOT, exist_ok=True)
    json.dump(fz, open(FROZEN, "w"), indent=1)
    if failed:                       # non-zero exit, so that Slurm afterok holds the validation stage
        sys.exit(f"not frozen (incomplete calibration): {failed}")


def summarize(designs, n_boot=400):
    from scipy.stats import binom
    if not os.path.exists(FROZEN):
        sys.exit("no frozen thresholds: run --stage cal and --stage freeze first")
    fz = json.load(open(FROZEN))
    res = {"fap": FAP, "classes": CLASSES, "pops": POPS, "shared_sd_deg": SHARED_SD, "p1_per_xi": P1,
           "frozen": fz, "designs": {}}
    xi_f = np.logspace(1.0, 4.7, 200)
    rng = np.random.default_rng(20261124)
    for dsg in designs:
        if dsg not in fz:
            continue
        cdir = os.path.join(CROOT, dsg); N, t = DESIGNS[dsg]; thr = fz[dsg]["threshold"]
        D = {"N": N, "t_hr": t, "T_target_hr": 63 * t, "T_total_hr": 63 * t * N, "threshold": thr,
             "set_by": fz[dsg]["set_by"], "validation": {}}
        for pop in val_pops(dsg):
            xs, _ = _load(cdir, f"val-{pop}")
            if not xs:
                continue
            x = np.concatenate(xs); n = x.shape[0]; kx = int((x[:, 0] >= thr).sum())
            D["validation"][pop] = {"n_val": n, "exceed": kx, "expected": FAP * n, "fap_hat": kx / n,
                                    "cp68": clopper_pearson(kx, n, 0.6827), "cp95": clopper_pearson(kx, n, 0.95),
                                    "ratio_to_nominal": kx / (FAP * n),
                                    "median_T0": float(np.median(x[:, 0])),
                                    "sigma_a_hat": [float(x[:, 1].mean()), float(x[:, 1].std())],
                                    "f_out_hat": [float(x[:, 2].mean()), float(x[:, 2].std())],
                                    "false_candidates_mean": float(x[:, 6].mean())}
        kk = np.arange(0, 400)
        W = np.array([binom.pmf(kk, N, min(P1 * xi, 1.0)) for xi in xi_f])       # (xi, k)
        for pop, a_list in (("clean", A_E_TRUE), ("moderate", A_E_MOD)):
            pis, cnt, lo68, hi68, sel, fc = [], [], [], [], [], []
            for a_e in a_list:
                row, nr, l, h, sl, fcl = [], [], [], [], [], []
                for k in K_GRID:
                    xs, _ = _load(cdir, f"power-{pop}-{a_e:g}-{k}")
                    if not xs:
                        for z in (row, nr, l, h, sl, fcl):
                            z.append(np.nan)
                        continue
                    x = np.concatenate(xs); n = x.shape[0]; s_ = int((x[:, 0] >= thr).sum())
                    row.append(s_ / n); nr.append(n); ci = clopper_pearson(s_, n, 0.6827); l.append(ci[0]); h.append(ci[1])
                    ok = np.isfinite(x[:, 1])
                    sl.append(float(np.nanmean(x[ok, 5] / k)) if ok.any() else 1.0)
                    fcl.append(float(np.nanmean(x[ok, 6])) if ok.any() else 0.0)
                pis.append(row); cnt.append(nr); lo68.append(l); hi68.append(h); sel.append(sl); fc.append(fcl)
            pis = np.array(pis); cnt = np.array(cnt)

            def curve(pk):
                pik = np.concatenate([[0.0], FL._interp_pi(np.array(K_GRID, float), np.clip(pk, 1e-4, 1 - 1e-4), kk[1:])])
                return W @ pik

            def x50(r):
                return float(np.exp(np.interp(0.5, r, np.log(xi_f)))) if np.nanmax(r) >= 0.5 and np.nanmin(r) < 0.5 else None
            pm = np.full((len(a_list), xi_f.size), np.nan); pm_lo = pm.copy(); pm_hi = pm.copy()
            xi50, xi50_band = [], []
            for i in range(len(a_list)):
                if not np.all(np.isfinite(pis[i])):
                    xi50.append(None); xi50_band.append(None); continue
                pm[i] = curve(pis[i])
                boot = np.array([curve(rng.binomial(cnt[i].astype(int), pis[i]) / cnt[i]) for _ in range(n_boot)])
                pm_lo[i], pm_hi[i] = np.percentile(boot, [15.87, 84.13], axis=0)
                xi50.append(x50(pm[i]))
                bx = [x50(b) for b in boot]; bx = [b for b in bx if b]
                xi50_band.append([float(np.percentile(bx, 15.87)), float(np.percentile(bx, 84.13))] if len(bx) > 0.8 * n_boot else None)
            D[f"power_{pop}"] = {"A_E": a_list, "k_grid": K_GRID, "pi_k": pis.tolist(), "n_k": cnt.tolist(),
                                 "pi_k_cp68": [lo68, hi68], "selection_efficiency": sel, "false_candidates": fc,
                                 "xi": xi_f.tolist(), "P_det": pm.tolist(), "P_det_lo": pm_lo.tolist(),
                                 "P_det_hi": pm_hi.tolist(), "xi50": xi50, "xi50_68": xi50_band}
        res["designs"][dsg] = D
        print(f"[{dsg}] N={N} t={t:g} h: frozen threshold {thr:.2f} (set by {fz[dsg]['set_by']})")
        for p, v in D["validation"].items():
            print(f"        {p:9s} {v['exceed']:5d} / {v['expected']:7.2f} expected (n={v['n_val']}); FAP {v['fap_hat']:.2e} "
                  f"68% [{v['cp68'][0]:.2e}, {v['cp68'][1]:.2e}] 95% [{v['cp95'][0]:.2e}, {v['cp95'][1]:.2e}]")
        if "power_clean" in D:
            print("        xi50 clean: " + ", ".join((f"{a}: {x:.3g}" + (f" [{b[0]:.3g}, {b[1]:.3g}]" if b else "")) if x else f"{a}: -"
                                                 for a, x, b in zip(A_E_TRUE, D["power_clean"]["xi50"], D["power_clean"]["xi50_68"])))
    json.dump(res, open(RESULTS, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cal", "freeze", "val", "power"], default=None)
    ap.add_argument("--scale", type=float, default=1.0, help="power surveys = 40 x scale per (A_E, k)")
    ap.add_argument("--n-cal", type=int, default=N_CAL)
    ap.add_argument("--n-val", type=int, default=N_VAL)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--designs", nargs="*", default=list(DESIGNS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--chunk-index", type=int, default=None)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--force", action="store_true", help="refreeze an already frozen design; with --summary, summarize without chunk files")
    a = ap.parse_args()
    if a.summary:
        # the chunk files are not shipped: never replace the published results with an empty summary
        have = [d for d in a.designs if os.path.isdir(os.path.join(CROOT, d))
                and any(f.startswith("chunk_val-") for f in os.listdir(os.path.join(CROOT, d)))]
        if not have and not a.force:
            sys.exit(f"no validation chunks in {CROOT}: run the cal, freeze, val and power stages first "
                     "(hpc_run/run_hpc.slurm); --summary --force writes the summary anyway")
        summarize(a.designs); return
    if a.stage is None:
        sys.exit("give --stage cal|freeze|val|power or --summary")
    if a.stage == "freeze":
        freeze(a.designs, a.n_cal, a.force); return
    jobs = job_list(a.stage, a.designs, a.scale, a.n_cal, a.n_val)
    if a.list:                                     # counting is allowed before the freeze
        print(len(jobs)); return
    if a.stage == "val":
        fz = json.load(open(FROZEN)) if os.path.exists(FROZEN) else {}
        missing = [d for d in a.designs if d not in fz]
        if missing:
            sys.exit(f"thresholds not frozen for {missing}: run --stage freeze first")
    if a.chunk_index is not None:
        if a.chunk_index < len(jobs):
            nm, dt = job(jobs[a.chunk_index]); print(f"{nm} {dt:.1f} s", flush=True)
        return
    todo = [j for j in jobs if not os.path.exists(os.path.join(CROOT, j[0], f"chunk_{j[1]}.npz"))]
    print(f"{len(todo)} of {len(jobs)} chunks of stage {a.stage} to run on {a.workers} workers", flush=True)
    t0 = time.time(); done = 0
    with Pool(a.workers) as pool:
        for nm, dt in pool.imap_unordered(job, todo, chunksize=1):
            done += 1; el = time.time() - t0
            print(f"[{done}/{len(todo)}] {nm} {dt:.1f} s; elapsed {el/60:.1f} min, left ~{el/done*(len(todo)-done)/60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
