"""
run_stokes_double_stages.py  (double-lens codebase, revision 4)
===============================================================

Analysis stages of run_stokes_double.py (fo, stats, faraday, table, crosscheck); see that
file for the description, usage and runtime. Split out only to keep each file readable.

Requirements: numpy, scipy; microlens_stokes.py, microlensing.py, microlensing_rayshoot.py.
"""

from __future__ import annotations

import glob
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import _unified_path  # noqa: F401
from microlens_stokes import (Source, first_order_rms, g_eff, scalar_prescription,
                              stokes_convolve, track_average)
from run_stokes_double import (CACHE, MAPDIR, LENS, IMAGES, FSTARS, SCALES, TRACK_L, PHIS,
                               TWO_SHAPES, GRAD_SHAPES, TANGLED_RATIOS, SIGMAS, ELLS,
                               N_TANGLED_PER_MAP, load_map)

DEG = 180.0 / np.pi


# ----------------------------------------------------------------------------
# first order and scalar prescription (scale-free references)
# ----------------------------------------------------------------------------
def shape_sources(phi):
    out = {}
    for dr, q, dth in TWO_SHAPES:
        out[f"two|{dr:g}|{q:g}|{dth:g}|{phi:g}"] = Source.two(1.0, dr, q, dth, phi, p=1.0)
    for b in GRAD_SHAPES:
        out[f"grad|{b:g}|{phi:g}"] = Source.gradient(1.0, b, phi, p=1.0)
    return out


def stage_fo():
    t0 = time.time()
    out = {"note": "first-order angle rms (rad) at structure scale 1 R_E and kappa_star = 1; "
                   "scales as sqrt(kappa_star) / scale", "G": {}, "fo": {}, "scalar": {}, "tangled": {}}
    for img in IMAGES:
        k, g = LENS[img]["kappa"], LENS[img]["gamma"]
        G = g_eff(k, g); out["G"][img] = G
        for phi in PHIS:
            for key, src in shape_sources(phi).items():
                out["fo"][f"{img}|{key}"] = first_order_rms(k, g, 1.0, src, n_theta=8000)["dTheta_rms_rad"]
                out["scalar"][f"{img}|{key}"] = scalar_prescription(k, g, 1.0, src, G)
        rng = np.random.default_rng(4100 + IMAGES.index(img))
        for r in TANGLED_RATIOS:
            fo, sc, pr = [], [], []
            for _ in range(12):
                s = Source.tangled(r, 1.0, rng)
                fo.append(first_order_rms(k, g, 1.0, s, n_theta=8000)["dTheta_rms_rad"])
                sc.append(scalar_prescription(k, g, 1.0, s, G)); pr.append(s.desc["p_ratio"])
            out["tangled"][f"{img}|{r:g}"] = {"fo_rms": float(np.sqrt(np.mean(np.square(fo)))),
                                             "fo_median": float(np.median(fo)),
                                             "scalar_rms": float(np.sqrt(np.mean(np.square(sc)))),
                                             "p_ratio_median": float(np.median(pr)),
                                             "fo_over_scalar": float(np.mean(np.array(fo) / np.array(sc)))}
        print(f"  {img}: G = {G:.3f} ({time.time()-t0:.0f} s)", flush=True)
    summ = {}
    for img in IMAGES:
        for kind in ["two|5|1|30", "two|2.5|1|30", "two|10|0.3|90", "grad|0.35", "grad|1"]:
            r = [out["fo"][f"{img}|{kind}|{phi:g}"] / out["scalar"][f"{img}|{kind}|{phi:g}"] for phi in PHIS]
            f = [out["fo"][f"{img}|{kind}|{phi:g}"] for phi in PHIS]
            summ[f"{img}|{kind}"] = {"ratio_fo_scalar": r, "fo_max_over_min": max(f) / max(min(f), 1e-300)}
            print(f"  {img} {kind:14s} FO/scalar at phi 0/45/90/135: " + " ".join(f"{x:.2f}" for x in r))
        for rr in TANGLED_RATIOS:
            t = out["tangled"][f"{img}|{rr:g}"]
            print(f"  {img} tangled sigma/ell {rr:4g}: FO/scalar {t['fo_over_scalar']:.2f}, p_obs/p_loc median {t['p_ratio_median']:.3f}")
    out["summary"] = summ
    json.dump(out, open(os.path.join(CACHE, "stokes_fo_double.json"), "w"), indent=1)
    print(f"[fo] {time.time()-t0:.0f} s")


# ----------------------------------------------------------------------------
# statistics over the maps
# ----------------------------------------------------------------------------
def configs_for(scale, rng):
    W = SCALES[scale]["W"]
    lim = 0.4 * W
    cfg = []
    for s in ([0.5, 2.0] if scale == "fine" else [2.0, 8.0]):
        cfg.append((f"uniform|{s:g}", Source.uniform(s), s))
    for s in SIGMAS[scale]:
        for phi in PHIS:
            for dr, q, dth in TWO_SHAPES:
                src = Source.two(s, dr * s, q, dth, phi)
                if src.extent <= lim:
                    cfg.append((f"two|{dr:g}|{q:g}|{dth:g}|{phi:g}|{s:g}", src, s))
            for b in GRAD_SHAPES:
                src = Source.gradient(s, b, phi)
                if src.extent <= lim:
                    cfg.append((f"grad|{b:g}|{phi:g}|{s:g}", src, s))
        src = Source.two(s, 5 * s, 1.0, 30.0, 45.0, sigma_halo=2 * s, halo_frac=0.9)
        if src.extent <= lim:
            cfg.append((f"diluted|5|1|30|45|{s:g}", src, s))
    for ell in ELLS[scale]:
        for r in TANGLED_RATIOS:
            for j in range(N_TANGLED_PER_MAP):
                src = Source.tangled(r * ell, ell, rng)
                if src.extent <= lim:
                    cfg.append((f"tangled|{r:g}|{ell:g}|{j}", src, ell))
    return cfg


def _stats_one(path):
    mm = load_map(path)
    meta = mm.meta
    rng = np.random.default_rng(int(meta["seed"]) + 7)
    rows = {}
    for name, src, s in configs_for(meta["scale"], rng):
        dth = stokes_convolve(mm, src)
        if dth.shape[0] < 8:
            continue
        rec = {"inst": float(np.sqrt(np.mean(dth ** 2))), "mean": float(dth.mean()),
               "max_abs": float(np.abs(dth).max()), "n_side": int(dth.shape[0]), "scale": s}
        stat = {}
        for L in TRACK_L:
            v = track_average(dth, L / mm.pix, rng, n_tracks=3000)
            stat[f"{L:g}"] = float(np.sqrt(np.mean(v ** 2))) if v.size else None
        rec["static"] = stat
        if src.desc.get("kind") == "tangled":
            rec["p_ratio"] = src.desc["p_ratio"]
            rec["fo"] = first_order_rms(mm.kappa, mm.gamma, mm.kappa_star, src, n_theta=8000)["dTheta_rms_rad"]
        if name.startswith("diluted"):
            ref = Source.two(src.desc["sigma"], 5 * src.desc["sigma"], 1.0, 30.0, 45.0)
            dref = stokes_convolve(mm, ref)
            o = (dref.shape[0] - dth.shape[0]) // 2          # both valid regions are centred
            dref = dref[o:o + dth.shape[0], o:o + dth.shape[1]]
            rec["max_abs_diff_vs_undiluted"] = float(np.abs(dref - dth).max())
        if name.startswith("uniform"):
            _, _, Il, _, I0 = stokes_convolve(mm, src, return_P=True)
            rec["flux_rms"] = float((Il / I0).std())
        rows[name] = rec
    return os.path.basename(path), meta, rows


def stage_stats(procs=2):
    t0 = time.time()
    paths = sorted(glob.glob(os.path.join(MAPDIR, "*.npz")))
    out = {"track_L_RE": TRACK_L, "maps": {}}
    with Pool(procs) as pool:
        for name, meta, rows in pool.imap_unordered(_stats_one, paths):
            out["maps"][name] = {"meta": meta, "rows": rows}
            print(f"  {name}: {len(rows)} configurations ({time.time()-t0:.0f} s)", flush=True)
    json.dump(out, open(os.path.join(CACHE, "stokes_stats_double.json"), "w"))
    ctrl = [r["max_abs"] for m in out["maps"].values() for k, r in m["rows"].items() if k.startswith("uniform")]
    dil = [r["max_abs_diff_vs_undiluted"] for m in out["maps"].values() for k, r in m["rows"].items()
           if k.startswith("diluted")]
    print(f"  zero-rotation control: max |delta Theta| = {max(ctrl):.2e} rad over {len(ctrl)} cases")
    print(f"  dilution check: max |difference| = {max(dil):.2e} rad over {len(dil)} cases")
    print(f"[stats] {time.time()-t0:.0f} s")


# ----------------------------------------------------------------------------
# Faraday-structured sources over the 2022 band (2-8 GHz)
# ----------------------------------------------------------------------------
def _lam2_band():
    c = 299792458.0
    nus = np.linspace(2.01e9, 7.99e9, 30)
    return (c / nus) ** 2


def _fit_theta0(lam2, P):
    """Weighted linear fit of the unwrapped angle against lambda^2; Theta_0 in rad."""
    psi = 0.5 * np.unwrap(np.angle(P), axis=0)
    w = np.abs(P) ** 2
    X = np.vstack([np.ones_like(lam2), lam2]).T
    fp = psi.reshape(len(lam2), -1); fw = w.reshape(len(lam2), -1)
    res = np.empty(fp.shape[1])
    for j in range(fp.shape[1]):
        Wj = fw[:, j]
        res[j] = np.linalg.solve(X.T @ (Wj[:, None] * X), X.T @ (Wj * fp[:, j]))[0]
    return res.reshape(P.shape[1:])


def stage_faraday():
    """Uniform or two-component intrinsic polarization behind a screen varying across the
    source; per-image Theta_0 fit over 2-8 GHz, lensed minus unlensed, compared with the
    lambda -> 0 offset of the same source. RM structure scaled to B1152+199 (RM_B ~ 550,
    RM_A ~ 20 rad m^-2): gradients and random cells of 30 and 100 rad m^-2. The maps are
    subsampled 2x to keep the 30-channel convolution within memory."""
    t0 = time.time()
    lam2 = _lam2_band()
    out = {"lam2_m2": lam2.tolist(), "cases": {}}
    rng = np.random.default_rng(5150)
    for img in IMAGES:
        for scale, s in (("fine", 1.0), ("wide", 4.0)):
            path = os.path.join(MAPDIR, f"{img}_0.2_{scale}_0.npz")
            mm = load_map(path)
            mm.m = mm.m[:mm.N // 2 * 2, :mm.N // 2 * 2].reshape(mm.N // 2, 2, mm.N // 2, 2).mean((1, 3))
            base = Source.uniform(s, p=0.1)
            two = Source.two(s, 5 * s, 1.0, 30.0, 45.0)
            cases = {
                "uniform, RM gradient 30 rad/m2 per sigma": Source.faraday(base, grad_RM=30.0),
                "uniform, RM gradient 100 rad/m2 per sigma": Source.faraday(base, grad_RM=100.0),
                "uniform, random RM 100 rad/m2, cells sigma": Source.faraday(base, sigma_RM=100.0, ell_RM=s, rng=rng),
                "two components, no screen": Source.faraday(two),
                "two components, random RM 100 rad/m2, cells sigma": Source.faraday(two, sigma_RM=100.0, ell_RM=s, rng=rng),
            }
            for name, src in cases.items():
                Pl, P0 = stokes_convolve(mm, src, lam2=lam2)
                th_l = _fit_theta0(lam2, Pl)
                th_0 = _fit_theta0(lam2, P0[:, None])[0]
                d = (th_l - th_0 + np.pi / 2) % np.pi - np.pi / 2
                dth0 = stokes_convolve(mm, Source(I=src.I, P=lambda y1, y2, _s=src: _s.P(y1, y2, 0.0),
                                                  extent=src.extent, desc=src.desc))
                out["cases"][f"{img}|{scale}|{name}"] = {
                    "sigma_RE": s, "fit_theta0_rms_deg": float(np.degrees(np.sqrt(np.mean(d ** 2)))),
                    "lambda0_rms_deg": float(np.degrees(np.sqrt(np.mean(dth0 ** 2))))}
                print(f"  {img} {scale} {name:52s}: fitted Theta_0 rms {np.degrees(np.sqrt(np.mean(d**2))):.3f} deg;"
                      f" lambda->0 rms {np.degrees(np.sqrt(np.mean(dth0**2))):.3f} deg", flush=True)
    json.dump(out, open(os.path.join(CACHE, "stokes_faraday_double.json"), "w"), indent=1)
    print(f"[faraday] {time.time()-t0:.0f} s")


# ----------------------------------------------------------------------------
# per-family table against the polarized-component size in pc
# ----------------------------------------------------------------------------
FAMILY_SHAPE = {"ordered_two": ("two", "two|5|1|30"), "ordered_gradient": ("grad", "grad|0.35"),
                "ordered_gradient_1": ("grad", "grad|1"),
                "tangled_thick": ("tangled", "2.5"), "tangled_thin": ("tangled", "16")}
P_TARGET = {"tangled_thick": 0.2, "tangled_thin": 0.03}      # as in B1608+656/run_stokes_table.py
SIGMA_PC = np.logspace(-4, 1, 41)
MASSES = [0.1, 0.3, 1.0]
RE_03 = None


def _re_pc(m):
    from microlensing import einstein_radius_pc
    return einstein_radius_pc(m, plane="source")


def _map_rows(stats, img, fs, prefix, scale_filter=None):
    out = {}
    for name, mp in stats["maps"].items():
        meta = mp["meta"]
        if meta["image"] != img or abs(meta["fstar"] - fs) > 1e-6:
            continue
        for key, r in mp["rows"].items():
            if key.startswith(prefix):
                out.setdefault(r["scale"], []).append((key, r, meta["scale"]))
    return out


def _calibration(stats, fo, img, fs, fam):
    """C_F(s) = map rms / exact first-order rms, pooled over orientations, realizations and
    (for tangled) coherence lengths, per structure scale s (R_E)."""
    kind, shape = FAMILY_SHAPE[fam]
    kst = fs * LENS[img]["kappa"]
    res = {}
    for name, mp in stats["maps"].items():
        meta = mp["meta"]
        if meta["image"] != img or abs(meta["fstar"] - fs) > 1e-6:
            continue
        for key, r in mp["rows"].items():
            parts = key.split("|")
            if kind == "two" and key.startswith(shape + "|"):
                phi = parts[4]; s = r["scale"]
                ref = fo["fo"][f"{img}|{shape}|{phi}"] * np.sqrt(kst) / s
            elif kind == "grad" and key.startswith(shape + "|"):
                phi = parts[2]; s = r["scale"]
                ref = fo["fo"][f"{img}|{shape}|{phi}"] * np.sqrt(kst) / s
            elif kind == "tangled" and key.startswith(f"tangled|{shape}|"):
                s = r["scale"]; ref = r["fo"]
            else:
                continue
            res.setdefault(s, {"map": [], "fo": [], "static": {}})
            res[s]["map"].append(r["inst"]); res[s]["fo"].append(ref)
            for L, v in r["static"].items():
                if v is not None:
                    res[s]["static"].setdefault(L, []).append(v)
    out = {}
    for s, d in sorted(res.items()):
        if kind == "tangled":
            # medians over realizations: the rms is dominated by realizations whose net polarization
            # nearly cancels (p_obs/p_loc < 0.01), where the angle is undefined and first order fails
            m = float(np.median(d["map"])); f = float(np.median(d["fo"]))
            Cv = float(np.median(np.array(d["map"]) / np.array(d["fo"])))
        else:
            m = float(np.sqrt(np.mean(np.square(d["map"])))); f = float(np.sqrt(np.mean(np.square(d["fo"]))))
            Cv = m / f if f > 0 else np.nan
        out[s] = {"map_rms": m, "fo_rms": f, "C": Cv,
                  "static_over_inst": {L: float(np.sqrt(np.mean(np.square(v)))) / m for L, v in d["static"].items()}}
    return out


def stage_table():
    """Differential offset rms(delta Theta_A - delta Theta_B) per family against the size of
    the polarized structure in pc: from the maps where the source fits (orientation-averaged
    instantaneous rms, which is static over the 80-day 2022 campaign), beyond the largest map
    scale from the exact first order times the calibration at that scale, and held constant
    (saturated) below the smallest scale."""
    t0 = time.time()
    stats = json.load(open(os.path.join(CACHE, "stokes_stats_double.json")))
    fo = json.load(open(os.path.join(CACHE, "stokes_fo_double.json")))
    out = {"sigma_pc": SIGMA_PC.tolist(), "masses": MASSES, "fstars": FSTARS, "families": list(FAMILY_SHAPE),
           "RE_pc": {str(m): _re_pc(m) for m in MASSES}, "calibration": {}, "grid": {}}
    for fam in FAMILY_SHAPE:
        for fs in FSTARS:
            per_img = {}
            for img in IMAGES:
                cal = _calibration(stats, fo, img, fs, fam)
                out["calibration"][f"{fam}|{img}|{fs:g}"] = {f"{s:g}": v for s, v in cal.items()}
                per_img[img] = cal
            for m in MASSES:
                re = _re_pc(m)
                key = f"{fam}|{fs:g}|{m:g}"
                vals, uncond = {}, {}
                for img in IMAGES:
                    cal = per_img[img]
                    ss = np.array(sorted(cal))
                    mr = np.array([cal[s]["map_rms"] for s in ss])
                    smax = ss[-1]
                    # first-order reference for this family at unit scale, orientation-averaged
                    kind, shape = FAMILY_SHAPE[fam]
                    kst = fs * LENS[img]["kappa"]
                    if kind == "tangled":
                        fo1 = fo["tangled"][f"{img}|{shape}"]["fo_median"]   # at ell_c = 1 R_E: per coherence length
                    else:
                        fo1 = float(np.sqrt(np.mean([fo["fo"][f"{img}|{shape}|{p:g}"] ** 2 for p in PHIS])))
                    s_re = SIGMA_PC / re
                    if kind == "tangled":
                        s_re = s_re / float(shape)                 # structure scale = coherence length
                    # beyond the largest map scale: exact first order times C_F, with C_F interpolated
                    # in log s from its value at the largest map scale to 1 at 16 R_E (the rule of the
                    # quad analysis, version 6.2), and 1 beyond
                    c_hi = cal[smax]["C"]
                    c_ext = np.where(s_re >= 16.0, 1.0,
                                     c_hi + (1.0 - c_hi) * np.clip(np.log(np.maximum(s_re, smax) / smax) / np.log(16.0 / smax), 0, 1))
                    fo_ext = fo1 * np.sqrt(kst) / np.maximum(s_re, 1e-12) * c_ext
                    v_map = np.exp(np.interp(np.log(np.clip(s_re, ss[0], smax)), np.log(ss), np.log(mr)))
                    v = np.where(s_re <= ss[0], mr[0], np.where(s_re <= smax, v_map, fo_ext))
                    if kind == "tangled":
                        # Version 1.1: tangled fields are CONDITIONED on the observed fraction
                        # ratio p_obs/p_loc = P_TARGET, the convention of the B1608+656 table (the angle
                        # response scales as 1/|P_0|); the median over realizations used before
                        # corresponds to p_obs/p_loc = p_ratio_median (0.12-0.13 thick, 0.023-0.028 thin).
                        uncond[img] = v
                        v = v * fo["tangled"][f"{img}|{shape}"]["p_ratio_median"] / P_TARGET[fam]
                    vals[img] = v
                diff = np.sqrt(vals["A"] ** 2 + vals["B"] ** 2)
                out["grid"][key] = {"A_deg": (DEG * vals["A"]).tolist(), "B_deg": (DEG * vals["B"]).tolist(),
                                    "diff_deg": (DEG * diff).tolist()}
                if kind == "tangled":
                    out["grid"][key]["diff_deg_unconditioned"] = (DEG * np.sqrt(uncond["A"] ** 2 + uncond["B"] ** 2)).tolist()
    json.dump(out, open(os.path.join(CACHE, "stokes_table_double.json"), "w"), indent=1)
    print(f"[table] {time.time()-t0:.0f} s")


# ----------------------------------------------------------------------------
# cross-checks
# ----------------------------------------------------------------------------
QUAD_REF = {"A": (0.4855, 0.4598, 0.60), "B": (0.47, 0.44, 0.66), "C": (0.50, 0.54, 0.50), "D": (0.54, 0.58, 0.50)}


def stage_crosscheck():
    t0 = time.time()
    out = {"quad_reference": {}, "engines": {}}
    # (a) quad v6.2 reference numbers with this copy of the engine
    for img, (k, g, Gq) in QUAD_REF.items():
        out["quad_reference"][f"G_{img}"] = {"quad_v62": Gq, "here": g_eff(k, g)}
    k, g, G = QUAD_REF["A"][0], QUAD_REF["A"][1], g_eff(QUAD_REF["A"][0], QUAD_REF["A"][1])
    for phi in PHIS:
        s2 = Source.two(1.0, 5.0, 1.0, 30.0, phi, p=1.0); sg = Source.gradient(1.0, 0.35, phi, p=1.0)
        out["quad_reference"][f"A_two_phi{phi:g}"] = first_order_rms(k, g, 1.0, s2, n_theta=8000)["dTheta_rms_rad"] / scalar_prescription(k, g, 1.0, s2, G)
        out["quad_reference"][f"A_grad_phi{phi:g}"] = first_order_rms(k, g, 1.0, sg, n_theta=8000)["dTheta_rms_rad"] / scalar_prescription(k, g, 1.0, sg, G)
    out["quad_reference"]["quad_v62_ranges"] = {"two_phi_0_45_135": [1.04, 1.23], "two_phi_90": [0.31, 0.50],
                                                "grad_phi_0": [1.38, 1.83], "grad_phi_90": [0.30, 0.48]}
    # (b) the same sources on the revision-3 numba maps of this codebase and on the new maps
    import microlensing_rayshoot as MR
    from microlens_stokes import MagMap
    nb = MR.build_maps()
    stats = json.load(open(os.path.join(CACHE, "stokes_stats_double.json")))
    for img in IMAGES:
        for fs in (0.3, 1.0):
            for kind, pix, W in (("fine", 0.05, 32.0), ("coarse", 0.25, 160.0)):
                sizes = (0.5, 2.0) if kind == "fine" else (2.0, 8.0)
                for s in sizes:
                    fl, an = [], []
                    for r in range(MR.N_REAL):
                        key = f"{img}_{fs}_{kind}_{r}"
                        if key not in nb:
                            continue
                        mm = MagMap(m=nb[key].astype(float), W=W, kappa=LENS[img]["kappa"], gamma=LENS[img]["gamma"],
                                    kappa_star=fs * LENS[img]["kappa"], n_rays_per_pixel=0, n_stars=0)
                        su = Source.uniform(s, p=1.0)
                        _, _, Il, _, I0 = stokes_convolve(mm, su, return_P=True)
                        fl.append(float((Il / I0).std()))
                        a2 = [np.sqrt(np.mean(stokes_convolve(mm, Source.two(s, 5 * s, 1.0, 30.0, phi)) ** 2)) for phi in PHIS]
                        an.append(float(np.sqrt(np.mean(np.square(a2)))))
                    scale = "fine" if kind == "fine" else "wide"
                    new_fl = [mp["rows"].get(f"uniform|{s:g}", {}).get("flux_rms") for nm, mp in stats["maps"].items()
                              if mp["meta"]["image"] == img and abs(mp["meta"]["fstar"] - fs) < 1e-6 and mp["meta"]["scale"] == scale]
                    new_an = []
                    for nm, mp in stats["maps"].items():
                        if mp["meta"]["image"] == img and abs(mp["meta"]["fstar"] - fs) < 1e-6 and mp["meta"]["scale"] == scale:
                            v = [mp["rows"].get(f"two|5|1|30|{phi:g}|{s:g}", {}).get("inst") for phi in PHIS]
                            if all(x is not None for x in v):
                                new_an.append(float(np.sqrt(np.mean(np.square(v)))))
                    new_fl = [x for x in new_fl if x is not None]
                    rec = {"numba_flux_rms": fl, "stokes_flux_rms": new_fl,
                           "numba_angle_rms_deg": [DEG * x for x in an], "stokes_angle_rms_deg": [DEG * x for x in new_an]}
                    out["engines"][f"{img}|{fs:g}|{kind}|{s:g}"] = rec
                    print(f"  {img} f*={fs} {kind} sigma={s}: flux numba {np.mean(fl) if fl else np.nan:.4f} vs Stokes-map "
                          f"{np.mean(new_fl) if new_fl else np.nan:.4f};  angle numba {DEG*np.mean(an) if an else np.nan:.3f} vs "
                          f"{DEG*np.mean(new_an) if new_an else np.nan:.3f} deg", flush=True)
    json.dump(out, open(os.path.join(CACHE, "stokes_crosscheck_double.json"), "w"), indent=1)
    print(f"[crosscheck] {time.time()-t0:.0f} s")
