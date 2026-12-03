"""
run_flagship.py  (gravlensax)
=========================================

FLAGSHIP POPULATION CALCULATION (the unconditional reach of Section V of the Supplemental
Material). One survey configuration, validated in every step:

    N = 1500 quads, T = 1008 h on source each (16 h per band per epoch; X, Ku, K; 21 epochs over
    4.4 yr), 1.512e6 h in total. Per-target error model: CLASS B1608+656, ordered polarized region
    of 1 pc, tau = 0 -- an ASSUMED BENCHMARK population ("B1608-like"), with the ASSUMED survey
    geometry beta_eff = 1.697'' (1.2'' cross quad): p = 1.697e-6 xi per target.
    Notation: A_E is the electromagnetic anomaly coefficient (A_E = E/N, N_DW = 1); the quantum is
    q = (alpha_EM/2) A_E.

STATISTICS (population likelihood, Supplemental Material Eqs. for ln L, T_0 and t)
    Per target j and per-image residual sigma_a, with g_j the Gaussian density, O_j the outlier
    ratio and r_G,j(q) the string ratio,
        L_j(q, xi, sigma_a, f_out) = g_j [ (1 - f_out)(1 - p + p r_G,j(q)) + f_out O_j ] ,
    which is LINEAR in f_out. Hence
    null fit      sigma_a^2 profiled on a lattice of step 2e-5 deg^2 (coarse 0.001 deg^2 on
                  [0, 0.016], then step 10, then step 1), f_out profiled CONTINUOUSLY on
                  [0, 0.3] at every sigma_a (the log-likelihood is concave in f_out; bisection on
                  its derivative, 40 steps);
    alternative   sigma_a^2 = s2_hat - m 2e-5, m in {0, 1, 2, 4, 7, 12, 20, 35, 60, 100} (a string
                  adds variance, so the alternative optimum lies at or below the null optimum),
                  f_out at the null optimum for that sigma_a;
    discovery     T_0 = 2 [max_{q, xi, sigma_a} ln L - max_{sigma_a, f_out} ln L(xi = 0)] over the
                  analysis grid of 37 A_E (0.05-30) x 28 xi (1-3.16e4) of run_survey.py;
    exclusion     t(q, xi) = 2 [max ln L - max_{sigma_a} ln L(q, xi, sigma_a)].

DESIGN (every simulated survey is drawn afresh; no pools)
    null    string-free surveys from FOUR true populations: clean (0, 1e-3), intermediate
            (0.025 deg, 5e-3), moderate (0.05 deg, 1e-2), adverse (0.10 deg, 5e-2).
    power   given k threaded quads the data do not depend on xi, so surveys are simulated with
            EXACTLY k threaded quads at true A_E on the analysis grid, and
                power(A_E, xi) = sum_k Binomial(k | N, p xi) pi_k(A_E),
            with pi_k the detection probability at the adopted threshold, interpolated in k
            (logit-linear in ln k). This gives the power at any xi, not on a coarse grid.
            Clean population: 14 values of A_E (0.42-7.2); moderate population: A_E = 1.46, 2.49.
    excl    coverage of the exclusion at six (A_E, xi) points: surveys with Binomial(N, p xi)
            threaded quads; 95% critical value from even-numbered surveys tested on odd-numbered
            ones; expected exclusion = fraction of string-free surveys with t above it.

USAGE
    python run_flagship.py                       all missing chunks (resumable), then summarize
    python run_flagship.py --scale 0.5           fraction of the nominal number of surveys
    python run_flagship.py --workers 16          worker processes (laptop: 14-16; one Cimarron node: 190)
    python run_flagship.py --blocks null power   only some blocks (null | power | excl)
    python run_flagship.py --summary             summary only, from caches/common/flagship/
    python run_flagship.py --list                print the chunk list and exit (for Slurm arrays)
    python run_flagship.py --chunk-index 17      run one chunk only (Slurm array task); the outlier tables must
                                                 exist first: python -c "import run_flagship as F; F.tabulate_all(16)"
    Chunk seeds are hashes of the chunk names (v1.3), so a run at a larger --scale reuses every
    existing chunk and adds new ones; runs on the laptop and on Cimarron can share caches/common/flagship/.
PROGRESS
    one line per finished chunk with elapsed time and an estimate of the time left; chunks are
    cached in caches/common/flagship/ as they finish, so an interrupted run resumes where it stopped.
OUTPUT
    caches/common/flagship/chunk_*.npz, results_flagship.json (thresholds, null tails, pi_k tables, power
    map on a fine (A_E, xi) grid, exclusion coverage).
REQUIREMENTS
    numpy, scipy; run_survey.py, survey_model.py, inputs/survey_target_inputs.npz.
RUNTIME / HARDWARE (measured on 2 cores of the sandbox)
    one-time tabulation of the outlier integral: 5.5 min on 2 cores (caches/common/flagship_lnH.npz, 49 MB);
    then 0.11 s per string-free survey (clean population), 0.55 s for populations with sigma_a > 0,
    0.15-0.36 s with threaded quads; saturated power cells are skipped. Nominal scale 1 (66,100
    surveys before skipping): about 2.5 h on 2 cores, 20-30 min on the 16 threads of a Ryzen 7
    8745HX (32 GB), about 2 min on one Cimarron node (192 cores). Memory < 400 MB per worker.
    The --scale 4 run recommended for the final figure needs about 1.5-2 h on the laptop or
    10 min on one Cimarron node.
"""
import argparse, json, os, sys, time, zlib
import numpy as np
from multiprocessing import Pool

import run_survey as R
from survey_model import Target

from paths import CACHE_COMMON, REPORTS_COMMON

CDIR = os.path.join(CACHE_COMMON, "flagship")
N = 1500
T_HR = R.t_of_n(N)                               # 16 h per band per epoch
DS2 = 2e-5
S2_COARSE = np.arange(0.0, 0.0161, 0.001)
ALT_STEPS = np.array([0, 1, 2, 4, 7, 12, 20, 35, 60, 100])
F_MAX = 0.3
FAP = R.FAP_SURVEY
TRUE_POPS = {"clean": (0.0, 1e-3), "intermediate": (0.025, 5e-3),
             "moderate": (0.05, 1e-2), "adverse": (0.10, 5e-2)}
A_E_AN = R.EN_AN                                 # analysis grid of A_E (37 values, 0.05-30)
XI_AN = R.XI_AN                                  # analysis grid of xi (28 values, 1-3.16e4)
IQ_TRUE = [int(np.argmin(abs(A_E_AN - v))) for v in (0.42, 0.50, 0.60, 0.72, 0.86, 1.02, 1.22, 1.46,
                                                     1.75, 2.09, 2.49, 3.56, 5.08, 7.24)]
IQ_MOD = [int(np.argmin(abs(A_E_AN - v))) for v in (1.46, 2.49)]
K_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 65, 80, 100, 130]
EXCL_POINTS = [(2.49, 1000.0), (1.46, 2154.0), (1.22, 3162.0), (1.02, 4642.0), (0.86, 10000.0), (2.49, 464.0)]
N_NOMINAL = {"null:clean": 12000, "null:intermediate": 3000, "null:moderate": 3000, "null:adverse": 2000,
             "power:clean": 150, "power:moderate": 100, "excl": 400}
CHUNK = 50

_CACHE = {}


K2_MAX = 820
LNH_PATH = os.path.join(CACHE_COMMON, "flagship_lnH.npz")
_LNH = None


def tabulate_all(workers=2):
    """Tabulate the outlier integral ln H (Target._tabulate_H) once for every lattice point
    sigma_a^2 = k2 * 2e-5, k2 = 0..K2_MAX, and store it (caches/common/flagship_lnH.npz). Every worker then
    loads it instead of re-tabulating (about 1 s per lattice point)."""
    if os.path.exists(LNH_PATH):
        return
    with Pool(workers) as pool:
        res = pool.map(_tab_one, range(K2_MAX + 1), chunksize=8)
    np.savez(LNH_PATH, h_x=np.array([r[0] for r in res], np.float32), lnH=np.array([r[1] for r in res], np.float32))


def _tab_one(k2):
    t = Target(scen=R.REF_SCEN, sigma_a_deg=float(np.sqrt(k2 * DS2)), f_out=0.5).set_time(T_HR)
    return t.h_x, t.lnH


def _comp(k2):
    """Target at sigma_a^2 = k2 * DS2 (Gaussian part and outlier ratio), using the shared table."""
    global _LNH
    k2 = int(min(k2, K2_MAX))
    if k2 not in _CACHE:
        if _LNH is None and os.path.exists(LNH_PATH):
            z = np.load(LNH_PATH); _LNH = (z["h_x"], z["lnH"])
        t = Target(scen=R.REF_SCEN, sigma_a_deg=float(np.sqrt(k2 * DS2)), f_out=0.0).set_time(T_HR)
        t.f = 0.5
        if _LNH is not None:
            t.h_x, t.lnH = _LNH[0][k2].astype(float), _LNH[1][k2].astype(float)
        else:
            t._tabulate_H()
        _CACHE[k2] = t
    return _CACHE[k2]


def _lg(t, d):
    quad = np.einsum("ni,ij,nj->n", d, np.linalg.inv(t.Sigma), d)
    return -0.5 * quad - 0.5 * np.log((2.0 * np.pi) ** 3 * np.linalg.det(t.Sigma))


def _dterm(lO, f):
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return _dterm_raw(lO, f)


def _dterm_raw(lO, f):
    """d/df ln[(1 - f) + f O] = (O - 1) / ((1 - f) + f O), evaluated from ln O without overflow."""
    e = np.exp(-np.abs(lO))                               # in (0, 1]
    t_big = (1.0 - e) / ((1.0 - f) * e + f)               # ln O > 0: numerator and denominator / O
    t_small = (e - 1.0) / ((1.0 - f) + f * e)             # ln O <= 0: O = e
    return np.where(lO > 0.0, t_big, t_small)


def _fmax(lO):
    """argmax_f sum_j ln[(1 - f) + f O_j] on [0, F_MAX] (concave in f): bisection on the derivative."""
    if np.sum(_dterm(lO, 0.0)) <= 0.0:
        return 0.0
    if np.sum(_dterm(lO, F_MAX)) >= 0.0:
        return F_MAX
    lo, hi = 0.0, F_MAX
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if np.sum(_dterm(lO, m)) > 0.0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def _null_at(k2, d):
    """Null log-likelihood at sigma_a^2 = k2 * DS2 with f_out profiled continuously."""
    t = _comp(k2)
    lg = _lg(t, d)
    lO = t.log_O(d)
    f = _fmax(lO)
    lmix = np.logaddexp(np.log1p(-f), (np.log(f) if f > 0 else -np.inf) + lO)
    return float(lg.sum() + lmix.sum()), f, t, lg, lO


def stats(d, keep_profile=False):
    """T_0, sigma_a_hat, f_hat, A_E_hat, xi_hat [, profile over the analysis grid]."""
    best = None
    for k2 in np.round(S2_COARSE / DS2).astype(int):
        r = _null_at(k2, d)
        if best is None or r[0] > best[0]:
            best = (r[0], k2)
    k0 = best[1]
    for step in (10, 1):
        ks = k0 + step * np.arange(-5 if step == 10 else -10, 6 if step == 10 else 11)
        for k2 in ks[ks >= 0]:
            r = _null_at(k2, d)
            if r[0] > best[0]:
                best = (r[0], int(k2))
        k0 = best[1]
    F0, kh = best
    _, f_hat, *_ = _null_at(kh, d)
    prof = None
    for k2 in np.unique(np.clip(kh - ALT_STEPS, 0, None)):
        _, f, t, lg, lO = _null_at(k2, d)
        lS = t.log_S(d, R.QAN)                                         # (n, NQ): ln r_G
        # ln[(1-f)(1-p) + f O + (1-f) p rG] = logaddexp(a0, ln(1-f) + ln p + ln rG), all in logs
        lf = np.log(f) if f > 0 else -np.inf
        a0 = np.logaddexp(np.log1p(-f) + R.L1P[None, :], lf + lO[:, None])        # (n, NXI)
        m = lg.sum() + np.logaddexp(a0[:, None, :], np.log1p(-f) + R.LP[None, None, :] + lS[..., None]).sum(0)
        prof = m if prof is None else np.maximum(prof, m)
    top = max(float(prof.max()), F0)
    iq, ix = np.unravel_index(int(np.argmax(prof)), prof.shape)
    out = [2.0 * (top - F0), float(np.sqrt(kh * DS2)), float(f_hat), float(A_E_AN[iq]), float(XI_AN[ix])]
    if keep_profile:
        return out, (2.0 * (top - prof)).astype(np.float32)
    return out


def _saturated(pop, iq, k, t_sure=40.0):
    """True if, at the same true A_E, two smaller k already gave T_0 >= t_sure in every survey of
    their first chunk (t_sure = 40 is far above any threshold). Such cells are recorded as
    detected (T_0 = 1e3) without simulation."""
    hits = 0
    for kk in [x for x in K_GRID if x < k]:
        f = os.path.join(CDIR, f"chunk_power-{pop}-{iq}-{kk}_000.npz")
        if os.path.exists(f):
            x = np.load(f)["x"][:, 0]
            hits = hits + 1 if np.all(x >= t_sure) else 0
    return hits >= 2


def _target(pop):
    sa, fo = TRUE_POPS[pop]
    return Target(scen=R.REF_SCEN, sigma_a_deg=sa, f_out=fo).set_time(T_HR)


def job(args):
    name, seed, n, kind, pop, a, b = args
    path = os.path.join(CDIR, f"chunk_{name}.npz")
    if os.path.exists(path):
        return name, 0.0, n
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tg = _target(pop)
    out, prof_t = [], []
    for _ in range(n):
        if kind == "null":
            d = tg.simulate(N, rng)
            s, P = stats(d, keep_profile=True)
            out.append(s); prof_t.append(P[[c[0] for c in EXCL_CELLS], [c[1] for c in EXCL_CELLS]])
        elif kind == "power":                                     # a = iq, b = k (exact count)
            if _saturated(pop, a, b):                             # detection certain at two smaller k
                out = [[1.0e3, np.nan, np.nan, np.nan, np.nan]] * n
                break
            q = float(R.QAN[a])
            d = np.vstack([tg.simulate(N - b, rng), tg.simulate(b, rng, q_deg=q)])
            out.append(stats(d))
        else:                                                     # excl: a = iq, b = ix
            q, xi = float(R.QAN[a]), float(XI_AN[b])
            k = rng.binomial(N, R.P1 * xi)
            d = np.vstack([tg.simulate(N - k, rng), tg.simulate(k, rng, q_deg=q)]) if k else tg.simulate(N, rng)
            s, P = stats(d, keep_profile=True)
            out.append(s + [float(P[a, b]), k])
    extra = {"tcells": np.array(prof_t)} if prof_t else {}
    tmp = path + ".tmp.npz"
    np.savez(tmp, x=np.array(out), **extra); os.replace(tmp, path)
    return name, time.time() - t0, n


EXCL_CELLS = [(int(np.argmin(abs(A_E_AN - a))), int(np.argmin(abs(np.log(XI_AN / x))))) for a, x in EXCL_POINTS]


def job_list(scale, blocks):
    jobs, seed = [], 900000

    def add(tag, n_tot, kind, pop, a=0, b=0):
        nonlocal seed
        n_tot = max(CHUNK, int(round(n_tot * scale / CHUNK)) * CHUNK)
        for c in range(n_tot // CHUNK):
            name = f"{tag}_{c:03d}"
            # v1.3: the seed is a hash of the chunk name, so a chunk keeps its seed when --scale changes and
            # runs at different scales (laptop, Cimarron) extend one another without repeating random streams.
            seed = 900000 + zlib.crc32(name.encode()) % 100000000
            jobs.append((name, seed, CHUNK, kind, pop, a, b))
    if "null" in blocks:
        for pop in TRUE_POPS:
            add(f"null-{pop}", N_NOMINAL[f"null:{pop}"], "null", pop)
    if "power" in blocks:
        for iq in IQ_TRUE:
            for k in K_GRID:
                add(f"power-clean-{iq}-{k}", N_NOMINAL["power:clean"], "power", "clean", iq, k)
        for iq in IQ_MOD:
            for k in K_GRID:
                add(f"power-moderate-{iq}-{k}", N_NOMINAL["power:moderate"], "power", "moderate", iq, k)
    if "excl" in blocks:
        for iq, ix in EXCL_CELLS:
            add(f"excl-clean-{iq}-{ix}", N_NOMINAL["excl"], "excl", "clean", iq, ix)
    order = sorted(range(len(jobs)), key=lambda i: (int(jobs[i][0].rsplit("_", 1)[1]), i))
    return [jobs[i] for i in order]


def _load(prefix, key="x"):
    fs = [f for f in sorted(os.listdir(CDIR)) if f.startswith("chunk_" + prefix + "_") and f.endswith(".npz")]
    xs = [np.load(os.path.join(CDIR, f))[key] for f in fs]
    return np.concatenate(xs) if xs else None


def tail_quantile(x, p=FAP, q0=0.9):
    u = np.quantile(x, q0); ex = x[x > u] - u
    return float(u + ex.mean() * np.log((1 - q0) / p)), float(ex.mean() * np.log((1 - q0) / p) / np.sqrt(max(len(ex), 1)))


def _interp_pi(kgrid, pis, kk):
    """pi(k) for integer k >= 1 from the k-grid, logit-linear in ln k; constant beyond the grid."""
    eps = 1e-4
    z = np.log(np.clip(pis, eps, 1 - eps) / (1 - np.clip(pis, eps, 1 - eps)))
    zi = np.interp(np.log(kk), np.log(kgrid), z)
    return 1.0 / (1.0 + np.exp(-zi))


def power_map(pi_k, pi0, a_e_true, xi_fine):
    """power(A_E, xi) = sum_k Binom(k | N, p xi) pi_k on a fine xi grid."""
    from scipy.stats import binom
    kk = np.arange(0, 400)
    pm = np.empty((len(a_e_true), len(xi_fine)))
    for i in range(len(a_e_true)):
        pik = np.concatenate([[pi0], _interp_pi(np.array(K_GRID, float), pi_k[i], kk[1:])])
        for j, xi in enumerate(xi_fine):
            w = binom.pmf(kk, N, R.P1 * xi)
            pm[i, j] = float(np.sum(w * pik) + (1.0 - w.sum()) * pik[-1])
    return pm


def summarize():
    from scipy.stats import ks_2samp
    out = {"N": N, "hours_per_target": float(R.BAND_EPOCHS * T_HR), "budget_h": float(N * R.BAND_EPOCHS * T_HR),
           "p1_per_xi": float(R.P1), "null": {}, "notation": "A_E = E/N with N_DW = 1"}
    nulls = {p: _load(f"null-{p}") for p in TRUE_POPS}
    ref = nulls["clean"][:, 0]
    for p, x in nulls.items():
        if x is None:
            continue
        T = x[:, 0]; c, dc = tail_quantile(T)
        out["null"][p] = {"n": int(len(T)), "sigma_a_true": TRUE_POPS[p][0], "f_out_true": TRUE_POPS[p][1],
                          "median": float(np.median(T)), "q90": float(np.quantile(T, .9)), "q99": float(np.quantile(T, .99)),
                          "max": float(T.max()), "direct_quantile_fap": float(np.quantile(T, 1 - FAP)),
                          "threshold_extrapolated": c, "threshold_stat_err": dc,
                          "sigma_a_hat_mean": float(x[:, 1].mean()), "sigma_a_hat_sd": float(x[:, 1].std()),
                          "f_out_hat_mean": float(x[:, 2].mean()), "f_out_hat_sd": float(x[:, 2].std()),
                          "ks_p_vs_clean": float(ks_2samp(T, ref).pvalue) if p != "clean" else None}
    allT = np.concatenate([x[:, 0] for x in nulls.values() if x is not None])
    c_pool, dc_pool = tail_quantile(allT)
    per_pop = [max(v["threshold_extrapolated"], v["direct_quantile_fap"]) for v in out["null"].values()]
    thr = float(max(per_pop))
    out["threshold"] = {"pooled_extrapolated": c_pool, "pooled_stat_err": dc_pool,
                        "pooled_direct": float(np.quantile(allT, 1 - FAP)), "adopted": thr,
                        "rule": "largest over the four true populations of max(direct quantile, tail extrapolation)",
                        "n_null_total": int(len(allT)), "null_exceed_adopted": int(np.sum(allT >= thr)),
                        "null_expected_at_fap": float(FAP * len(allT))}
    pi0 = float(np.mean(nulls["clean"][:, 0] >= thr))
    out["pi_k"] = {}
    xi_fine = np.exp(np.linspace(np.log(30.0), np.log(3.0e4), 241))
    for pop, iqs in (("clean", IQ_TRUE), ("moderate", IQ_MOD)):
        tab, a_true = [], []
        for iq in iqs:
            row = []
            for k in K_GRID:
                x = _load(f"power-{pop}-{iq}-{k}")
                row.append(np.nan if x is None else float(np.mean(x[:, 0] >= thr)))
            if not np.all(np.isnan(row)):
                tab.append(row); a_true.append(float(A_E_AN[iq]))
        if not tab:
            continue
        tab = np.array(tab)
        for i in range(len(tab)):                     # fill missing k by monotone carry
            r = tab[i]
            for j in range(len(r)):
                if np.isnan(r[j]):
                    r[j] = r[j - 1] if j else pi0
        n_per = int(round(N_NOMINAL[f"power:{pop}"]))
        pm = power_map(tab, pi0 if pop == "clean" else float(np.mean(nulls["moderate"][:, 0] >= thr)), a_true, xi_fine)
        out["pi_k"][pop] = {"A_E_true": a_true, "k_grid": K_GRID, "pi": tab.tolist(), "surveys_per_cell_nominal": n_per}
        out[f"power_map_{pop}"] = {"A_E": a_true, "xi": xi_fine.tolist(), "power": pm.tolist()}
        xi50 = {}
        for i, a in enumerate(a_true):
            pr = pm[i]
            j = np.where(pr >= 0.5)[0]
            xi50[f"{a:.3f}"] = float(np.exp(np.interp(0.5, pr[j[0] - 1:j[0] + 1], np.log(xi_fine[j[0] - 1:j[0] + 1])))) if len(j) and j[0] > 0 else None
        out[f"xi50_{pop}"] = xi50
    out["exclusion"] = []
    for (a, xv), (iq, ix) in zip(EXCL_POINTS, EXCL_CELLS):
        x = _load(f"excl-clean-{iq}-{ix}")
        if x is None:
            continue
        tc = x[:, 5]
        crit = float(np.quantile(tc[0::2], 0.95)); cov = float(np.mean(tc[1::2] <= crit))
        tn = _load("null-clean", "tcells")[:, EXCL_CELLS.index((iq, ix))]
        out["exclusion"].append({"A_E": float(A_E_AN[iq]), "xi": float(XI_AN[ix]), "n": int(len(tc)),
                                 "mean_threaded": float(x[:, 6].mean()), "crit95_even": crit, "coverage_odd": cov,
                                 "coverage_sd": float(np.sqrt(0.05 * 0.95 / max(len(tc[1::2]), 1))),
                                 "coverage_with_5.99": float(np.mean(tc <= 5.991)),
                                 "expected_exclusion_fraction": float(np.mean(tn > crit)),
                                 "expected_exclusion_fraction_5.99": float(np.mean(tn > 5.991))})
    json.dump(out, open(os.path.join(REPORTS_COMMON, "results_flagship.json"), "w"), indent=1)
    brief = {k: v for k, v in out.items() if not k.startswith("power_map")}
    print(json.dumps(brief, indent=1)[:6000])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true"); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--blocks", nargs="*", default=["null", "power", "excl"])
    ap.add_argument("--list", action="store_true"); ap.add_argument("--chunk-index", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(CDIR, exist_ok=True)
    jobs = job_list(a.scale, a.blocks)
    if a.list:
        print(len(jobs)); sys.exit(0)
    if a.chunk_index is not None:
        if a.chunk_index < len(jobs):
            print(job(jobs[a.chunk_index]))
        sys.exit(0)
    if not a.summary:
        t0 = time.time(); tabulate_all(a.workers)
        print(f"outlier tables ready ({(time.time() - t0) / 60:.1f} min)", flush=True)
        todo = [j for j in jobs if not os.path.exists(os.path.join(CDIR, f"chunk_{j[0]}.npz"))]
        t0 = time.time(); done = 0; n_done = 0; n_tot = sum(j[2] for j in todo)
        print(f"{len(todo)} of {len(jobs)} chunks to run ({n_tot} surveys), {a.workers} workers", flush=True)
        with Pool(a.workers) as pool:
            for name, dt, n in pool.imap_unordered(job, todo):
                done += 1; n_done += n
                el = time.time() - t0
                print(f"[{done}/{len(todo)}] {name:34s} {dt:6.1f} s   elapsed {el / 60:6.1f} min   "
                      f"left ~{el / n_done * (n_tot - n_done) / 60:6.1f} min", flush=True)
    summarize()
