"""
run_micro_validation.py  (gravlensax)
=================================================
Validation of the Stokes-map microlensing treatment shared by CLASS B1152+199 and B1608+656.

STAGES
  eq2         analytic two-component response, dTheta/deta = a b sin 2phi / (2 (a^2 + b^2 + 2ab cos 2phi)),
              against the full complex sum; and the breakdown of the first-order (small-perturbation)
              angle, (1/2) Im(dP/P0), near cancellation (|P0| -> 0), against the exact wrapped angle
              (1/2) arg[(P0 + dP)/P0].                                       caches/common/microval_eq2.json  (<1 s)
  convergence map rms of the angle offset for two reference sources (two components, sigma = 1 R_E, separation 5 sigma;
              tangled field, sigma = 2 R_E, ell_c = sigma/2.5, conditioned to p_obs/p_loc = 0.2) at a minimum
              (B) and a saddle (C) image of the B1608+656 two-deflector model, varying one numerical
              setting at a time: map width, ray density, pixel size relative to ell_c, star-field margin,
              independent star fields, and an equal-mass versus a Salpeter mass function (0.1-1 Msun,
              lengths in units of R_E of the mean mass).  caches/common/microval_convergence.json
              --n-fields base fields per image and --n-seeds fields per variant. Ray density and pixel
              size keep the star field and are compared PAIRED with the base on the same seed; width,
              margin and mass function redraw the field and are compared with the base mean and the
              field-to-field scatter. Every job is cached in caches/common/microval_conv/ (resumable; not
              shipped); summary in caches/common/microval_convergence_summary.json. Cluster: --n-fields 40 --n-seeds 8
              (2 x (40 + 8 x 9) = 224 maps; a heavy image-C map takes ~1 min and 0.74 GB on Pete).
  timecov     variance of the campaign mean, Eq. (4), Var = sum_ee' a_e a_e' K(t_e, t_e'), evaluated on
              the B1608+656 maps along straight source tracks sampled at the ACTUAL epochs of the
              21-epoch A/B-configuration schedule (and at the six B1152+199 epochs, 2012 and 2022),
              against the continuous exponential model f_stat = 2(x - 1 + e^-x)/x^2, x = T/t_dec.
              Effective velocity: v_src = v_perp / (1 + z_L) * D_S / D_L (source plane, observer time).
                                                                           caches/common/microval_timecov.json (~3 min)
              Needs the B1608+656 maps: code/B1608+656/run_stokes.py --stage maps --cache cache_2def.
USAGE
    python run_micro_validation.py --stage eq2|convergence|timecov|all [--procs 2]
    python run_micro_validation.py --stage convergence --n-fields 40 --n-seeds 8 --procs 24    (cluster)
REQUIREMENTS numpy, scipy, astropy. Hardware: laptop; the convergence stage is the only expensive one.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import unified_constants as UC
from microlens_stokes import Source, magnification_map, stokes_convolve

from paths import CACHE_COMMON, CACHE_B1608, CACHE_B1608_2DEF, CODE_B1608

CACHE = CACHE_COMMON
KMS_YR_PC = 1.0227e-6


# --------------------------------------------------------------------------------------------- eq2
def stage_eq2():
    a, b = 1.0, 0.6
    phis = np.radians(np.linspace(1, 89, 45))
    eta = 1e-6
    num, ana = [], []
    for ph in phis:
        P0 = a + b * np.exp(2j * ph); P1 = a + b * (1 + eta) * np.exp(2j * ph)
        num.append(0.5 * np.angle(P1 / P0) / eta)
        ana.append(a * b * np.sin(2 * ph) / (2 * (a * a + b * b + 2 * a * b * np.cos(2 * ph))))
    num, ana = np.array(num), np.array(ana)
    # near cancellation: b -> a at phi = 90 deg (|P0| = a - b); finite perturbation eta = 0.2
    ratios = np.linspace(0.5, 0.995, 60); eta = 0.2; ph = np.radians(80.0)
    exact, first = [], []
    for r in ratios:
        P0 = 1 + r * np.exp(2j * ph); dP = r * eta * np.exp(2j * ph)
        exact.append(np.degrees(0.5 * np.angle((P0 + dP) / P0)))
        first.append(np.degrees(0.5 * np.imag(dP / P0)))
    out = {"phi_deg": np.degrees(phis).tolist(), "numeric": num.tolist(), "analytic": ana.tolist(),
           "max_abs_diff": float(np.max(np.abs(num - ana))),
           "cancel_ratio_b_over_a": ratios.tolist(), "cancel_phi_deg": 80.0, "cancel_eta": eta,
           "exact_deg": exact, "first_order_deg": first,
           "P0_over_sum": [float(abs(1 + r * np.exp(2j * ph)) / (1 + r)) for r in ratios]}
    json.dump(out, open(os.path.join(CACHE, "microval_eq2.json"), "w"))
    print(f"[eq2] max |numeric - analytic| = {out['max_abs_diff']:.2e} rad per unit eta")
    i = int(np.argmin(np.abs(np.array(exact) - np.array(first)) < 0.1 * np.abs(np.array(exact))))
    print(f"[eq2] near cancellation: exact {exact[-1]:.1f} deg vs first order {first[-1]:.1f} deg at b/a = {ratios[-1]}")
    return out


# ------------------------------------------------------------------------------------- convergence
def _lm2def():
    lm = json.load(open(os.path.join(CACHE_B1608_2DEF, "micro_lensmodel.json")))
    return {d["image"]: d for d in lm["images"]}


def _salpeter(rng, n, lo=0.1, hi=1.0, alpha=2.35):
    u = rng.uniform(0, 1, n); e = 1 - alpha
    return (lo ** e + u * (hi ** e - lo ** e)) ** (1 / e)


def _ref_sources(rng):
    two = Source.two(1.0, 5.0, 1.0, 30.0, 45.0, p=1.0)      # sigma = 1 R_E, separation 5 sigma: fits the 12 R_E map
    tang = None
    for k in range(200):                     # condition the tangled field on p_obs/p_loc ~ 0.2
        t = Source.tangled(2.0, 0.8, np.random.default_rng(1000 + k), p_loc=1.0)
        if abs(t.desc["p_ratio"] - 0.2) < 0.03:
            tang = t; break
    return {"two": two, "tangled": tang if tang is not None else t}


def _conv_job(args):
    img, label, kw, seed = args
    lm = _lm2def()[img]
    d = dict(W=24.0, N=384, rays_per_pixel=30.0, star_margin=30.0)
    d.update({k: v for k, v in kw.items() if k != "mass"})
    ms = _salpeter if kw.get("mass") == "salpeter" else None
    t0 = time.time()
    mm = magnification_map(lm["kappa"], lm["gamma"], 0.2 * lm["kappa"], W=d["W"], N=d["N"],
                           rng=np.random.default_rng(seed), rays_per_pixel=d["rays_per_pixel"],
                           star_margin=d["star_margin"], mass_sampler=ms)
    res = {"img": img, "label": label, "seed": seed, "settings": {k: (v if not callable(v) else "salpeter")
                                                                  for k, v in {**d, **kw}.items()},
           "mean_mu": float(mm.m.mean()), "n_stars": mm.n_stars, "dt": 0.0}
    srcs = _ref_sources(np.random.default_rng(5))
    for nm, src in srcs.items():
        dth = stokes_convolve(mm, src)
        res[nm + "_rms_deg"] = float(np.degrees(np.sqrt(np.nanmean(dth ** 2))))
    res["dt"] = time.time() - t0
    return res


def _conv_cached(args):
    """One convergence job, cached in caches/common/microval_conv/ (resumable; v2.1)."""
    img, label, kw, seed = args
    cdir = os.path.join(CACHE, "microval_conv"); os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, f"{img}_{label}_{seed}.json".replace("=", "-"))
    if os.path.exists(path):
        return json.load(open(path))
    r = _conv_job(args)
    tmp = path + ".tmp"; json.dump(r, open(tmp, "w")); os.replace(tmp, path)
    return r


def stage_convergence(procs, n_fields=6, n_seeds=1):
    """Base setting on n_fields independent star fields per image; every variant on n_seeds fields (the
    first n_seeds base seeds). Variants that keep the star field (ray density, pixel size) are compared
    with the base on the same seed (paired); variants that redraw it (width, margin, mass function) with
    the base mean and the field-to-field scatter. Cluster: n_fields=40, n_seeds=8."""
    jobs = []
    for img in ("B", "C"):
        for s in range(n_fields):                               # independent fields at the base setting
            jobs.append((img, "base", {}, 7100 + s))
        for s in range(n_seeds):
            sd = 7100 + s
            for W in (12.0, 48.0):                              # map width at fixed pixel 0.0625 R_E
                jobs.append((img, f"W={W:g}", {"W": W, "N": int(W / 0.0625)}, sd))
            for rp in (10.0, 100.0):                            # ray density
                jobs.append((img, f"rays={rp:g}", {"rays_per_pixel": rp}, sd))
            jobs.append((img, "pix=0.125", {"N": 192}, sd))    # coarser pixel
            jobs.append((img, "pix=0.031", {"N": 768}, sd))    # finer pixel (several GB for image C)
            for sm in (15.0, 60.0):                             # star-field margin
                jobs.append((img, f"margin={sm:g}", {"star_margin": sm}, sd))
            jobs.append((img, "salpeter", {"mass": "salpeter"}, sd))
    # heavy jobs first so that they do not finish last on a large node
    jobs.sort(key=lambda j: -(j[2].get("N", 384) ** 2 * j[2].get("rays_per_pixel", 30.0)))
    t0 = time.time(); out = []
    with Pool(procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_conv_cached, jobs), 1):
            out.append(r)
            el = time.time() - t0
            print(f"  [{k}/{len(jobs)}] {r['img']} {r['label']:12s} seed {r['seed']}  two {r['two_rms_deg']:.3f}  tangled "
                  f"{r['tangled_rms_deg']:.3f} deg  <mu> {r['mean_mu']:.3f}  ({r['dt']:.0f} s; {el:.0f} s, "
                  f"left ~{el / k * (len(jobs) - k) / 60:.0f} min)", flush=True)
    json.dump(out, open(os.path.join(CACHE, "microval_convergence.json"), "w"), indent=1)
    summ = {}
    for img in ("B", "C"):
        b = {r["seed"]: r for r in out if r["img"] == img and r["label"] == "base"}
        for nm in ("two", "tangled"):
            v = np.array([r[nm + "_rms_deg"] for r in b.values()])
            summ[f"{img}|{nm}|base"] = {"n": int(v.size), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
            print(f"[convergence] {img} {nm}: base {v.mean():.4f} +/- {v.std(ddof=1):.4f} (field-to-field sd, {v.size} fields)")
            for lab in sorted({r["label"] for r in out if r["img"] == img and r["label"] != "base"}):
                if lab.startswith(("rays", "pix")):        # same star field: paired with the base on each seed
                    pr = [(r[nm + "_rms_deg"], b[r["seed"]][nm + "_rms_deg"]) for r in out
                          if r["img"] == img and r["label"] == lab and r["seed"] in b]
                    if not pr:
                        continue
                    rel = np.array([a / c - 1.0 for a, c in pr])
                    summ[f"{img}|{nm}|{lab}"] = {"n": len(pr), "comparison": "paired (same star field)",
                                                 "rel_mean": float(rel.mean()), "rel_max_abs": float(np.max(np.abs(rel))),
                                                 "rel_sem": float(rel.std(ddof=1) / np.sqrt(len(rel))) if len(rel) > 1 else None}
                    print(f"      {lab:12s} paired change {100 * rel.mean():+.2f}% (max {100 * np.max(np.abs(rel)):.2f}%, {len(rel)} fields)")
                else:                                     # width, margin, mass function redraw the star field
                    w = np.array([r[nm + "_rms_deg"] for r in out if r["img"] == img and r["label"] == lab
                                  and np.isfinite(r[nm + "_rms_deg"])])
                    if not w.size:
                        continue
                    summ[f"{img}|{nm}|{lab}"] = {"n": int(w.size), "comparison": "field redrawn (vs base mean)",
                                                 "ratio_to_base_mean": float(w.mean() / v.mean()),
                                                 "z_vs_field_scatter": float((w.mean() - v.mean()) / (v.std(ddof=1) / np.sqrt(w.size)))}
                    print(f"      {lab:12s} mean / base mean {w.mean() / v.mean():.3f} ({w.size} fields)")
    json.dump(summ, open(os.path.join(CACHE, "microval_convergence_summary.json"), "w"), indent=1)
    return out


# ----------------------------------------------------------------------------------------- timecov
def v_src_RE_per_yr(v_kms, zl, zs, M=0.3):
    DL = UC.angular_diameter_distance_pc(zl); DS = UC.angular_diameter_distance_pc(zs)
    v_pc_yr = v_kms * KMS_YR_PC / (1 + zl) * DS / DL
    return v_pc_yr / UC.einstein_radius_source_plane_pc(M, zl, zs)


def f_stat_exp(x):
    x = np.asarray(x, float)
    return np.where(x < 1e-6, 1.0, 2.0 * (x - 1 + np.exp(-x)) / np.maximum(x, 1e-300) ** 2)


def _sample_tracks(field, pix, t_yr, v_RE_yr, rng, n=6000):
    """Values of the map at the epochs of straight tracks (bilinear), for random starts/directions."""
    nN = field.shape[0]
    L = v_RE_yr * (t_yr.max() - t_yr.min()) / pix
    pad = int(np.ceil(L)) + 2
    x0 = rng.uniform(pad, nN - 1 - pad, n); y0 = rng.uniform(pad, nN - 1 - pad, n)
    th = rng.uniform(0, 2 * np.pi, n)
    s = (t_yr - t_yr.mean()) * v_RE_yr / pix
    xs = x0[:, None] + s[None, :] * np.cos(th)[:, None]; ys = y0[:, None] + s[None, :] * np.sin(th)[:, None]
    i0 = np.floor(xs).astype(int); j0 = np.floor(ys).astype(int); fx = xs - i0; fy = ys - j0
    return ((1 - fx) * (1 - fy) * field[i0, j0] + fx * (1 - fy) * field[i0 + 1, j0]
            + (1 - fx) * fy * field[i0, j0 + 1] + fx * fy * field[i0 + 1, j0 + 1])


def stage_timecov():
    import glob
    import sys
    sys.path.insert(0, CODE_B1608)
    import quad_forecast as qf
    days, _ = qf.vla_schedule(4.4); t_q = np.asarray(days, float) / 365.25
    t_d = np.array([2012.87, 2022.18, 2022.24, 2022.29, 2022.35, 2022.40])          # B1152+199 epochs (yr)
    out = {"B1608+656": [], "B1152+199": []}
    rng = np.random.default_rng(11)
    paths = sorted(glob.glob(os.path.join(CACHE_B1608_2DEF, "maps", "B_0.2_fine_*.npz")))[:2]
    if not paths:
        paths = sorted(glob.glob(os.path.join(CACHE_B1608, "maps", "B_0.2_fine_*.npz")))[:2]
    from microlens_stokes import MagMap
    for lens, t_yr, zl, zs in (("B1608+656", t_q, 0.6304, 1.394), ("B1152+199", t_d, 0.439, 1.019)):
        for v in (600.0, 1000.0, 3000.0):
            vre = v_src_RE_per_yr(v, zl, zs)
            for sig in (0.25, 0.5, 1.0, 2.0):
                vals = []
                for pth in paths:
                    z = np.load(pth, allow_pickle=True); meta = z["meta"].item()
                    mm = MagMap(m=z["m"].astype(float), W=float(meta["W"]), kappa=meta["kappa"], gamma=meta["gamma"],
                                kappa_star=meta["kappa_star"], n_rays_per_pixel=meta["rpp"], n_stars=meta["n_stars"])
                    dth = stokes_convolve(mm, Source.two(sig, 5 * sig, 1.0, 30.0, 45.0, p=1.0))
                    pix = mm.W / mm.m.shape[0]
                    v_e = _sample_tracks(dth, pix, t_yr, vre, rng)
                    vals.append((np.var(v_e.mean(1)), np.var(v_e[:, 0])))
                fst = float(np.mean([a for a, b in vals]) / np.mean([b for a, b in vals]))
                t_dec = sig / vre                                    # crossing time of the structure, yr
                x = (t_yr.max() - t_yr.min()) / t_dec
                out[lens].append({"v_kms": v, "sigma_RE": sig, "v_src_RE_per_yr": vre, "span_yr": float(t_yr.max() - t_yr.min()),
                                  "f_stat_sampled": fst, "f_stat_exponential": float(f_stat_exp(x)), "x": float(x)})
                print(f"[timecov] {lens} v={v:g} sigma={sig:g} R_E: displacement {vre*(t_yr.max()-t_yr.min()):.3f} R_E, "
                      f"f_stat sampled {fst:.3f}, exponential model {float(f_stat_exp(x)):.3f}", flush=True)
    json.dump(out, open(os.path.join(CACHE, "microval_timecov.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["eq2", "convergence", "timecov", "all"])
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--n-fields", type=int, default=6, help="convergence: independent base fields per image (cluster: 40)")
    ap.add_argument("--n-seeds", type=int, default=1, help="convergence: fields per variant (cluster: 8)")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    if a.stage in ("eq2", "all"):
        stage_eq2()
    if a.stage in ("convergence", "all"):
        stage_convergence(a.procs, a.n_fields, a.n_seeds)
    if a.stage in ("timecov", "all"):
        stage_timecov()
