"""
run_stokes_table.py
===================

Builds the version-6.2 microlensing scenario table from the Stokes-map
statistics (``python run_stokes.py --stage table`` calls ``stage_table``).

Inputs (caches/B1608+656/)
    stokes_fo.json       exact first-order angle rms of every shape at unit
                         structure scale and kappa_star = 1, per image and source
                         orientation (run_stokes.py --stage fo)
    stokes_stats.json    map statistics (run_stokes.py --stage stats)
    micro_lensmodel.json per-image kappa, gamma
    micro_scenarios.json version-6 table, for the size bounds only

Method
    For each family the map rms of the angle offset is divided by the exact
    first-order prediction for the same source, orientation, image and
    kappa_star, giving a calibration C_F(s / R_E) per family (no longer the
    tangled-field calibration applied to every family). Beyond the largest
    structure scale in the maps the first-order result, which scales exactly as
    sqrt(kappa_star) R_E / s, is used, with the calibration interpolated in log s
    from its value at the largest map scale to 1 at S_FO_EXACT = 16 R_E; below
    the smallest scale the offset is held constant (saturation). The campaign
    average is taken from the track averages of the maps, R_F(L / s) =
    static / instantaneous rms, L = v_perp T / R_E.

Families (sigma: rms radius of a component, or of the envelope for tangled fields)
    ordered_two       two equal components, separation 5 sigma, 30 deg apart
    ordered_gradient  one component, angle gradient 0.35 rad per sigma
    tangled_thick     envelope sigma, coherence length sigma / 2.5, conditioned on
                      p_obs/p_loc = 0.2 (the rms ratio of such fields is 0.19)
    tangled_thin      envelope sigma, coherence length sigma / 16, conditioned on
                      p_obs/p_loc = 0.03 (rms ratio 0.030)
    The conditioning removes the Rayleigh scatter of the net polarization between
    realizations: the angle response scales as 1/|P_0|.
Ordered families are averaged over the source orientation relative to the
shear axes (uniform), per image.

Output
    caches/B1608+656/micro_scenarios_v62.json   same schema as micro_scenarios.json (grid of
                                     per-image inst_deg / static_deg over sigma_pc),
                                     plus calibration curves and the structure table.

Runtime < 10 s. Requirements: numpy.
"""

from __future__ import annotations

import json
import os

import numpy as np

from microlensing import einstein_radius_source_plane_pc

IMAGES = ["A", "B", "C", "D"]
PHIS = [0.0, 45.0, 90.0, 135.0]
FAMILY_SHAPE = {
    "ordered_two": ("two", "two|5|1|30"),
    "ordered_gradient": ("grad", "grad|0.35"),
    "tangled_thick": ("tangled", "2.5"),
    "tangled_thin": ("tangled", "16"),
}
# tangled families are conditioned on the observed fraction ratio p_obs/p_loc
P_TARGET = {"tangled_thick": 0.2, "tangled_thin": 0.03}
S_FO_EXACT = 16.0   # R_E: beyond this structure scale the first order is used uncalibrated
T_YR = 4.4
KMS_YR_PC = 1.0227e-6           # 1 km/s x 1 yr in pc


def _pool(vals):
    v = np.asarray(vals, float)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else np.nan


def fo_ref(fo, img, fam):
    kind, key = FAMILY_SHAPE[fam]
    if kind == "tangled":
        return fo["tangled"][f"{img}|{key}"]["fo_x_pratio_rms"] / P_TARGET[fam]
    return _pool([fo["fo"][f"{img}|{key}|{phi:g}"] for phi in PHIS])


def collect(stats, fo, fam):
    """Per (image, f_star, s) the map rms (pooled over orientation / realization),
    the first-order prediction, and the static ratios per track length."""
    kind, key = FAMILY_SHAPE[fam]
    recs = {}
    for name, m in stats["maps"].items():
        meta = m["meta"]; img = meta["image"]; ks = meta["kappa_star"]; fs = meta["fstar"]
        for cname, r in m["rows"].items():
            parts = cname.split("|")
            if kind == "two" and cname.startswith(key + "|"):
                phi, s = float(parts[4]), float(parts[5])
                pred = fo["fo"][f"{img}|{key}|{phi:g}"] * np.sqrt(ks) / s
            elif kind == "grad" and cname.startswith(key + "|"):
                phi, s = float(parts[2]), float(parts[3])
                pred = fo["fo"][f"{img}|{key}|{phi:g}"] * np.sqrt(ks) / s
            elif kind == "tangled" and parts[0] == "tangled" and parts[1] == key:
                s = float(parts[2]); pred = r["fo"]
            else:
                continue
            k = (img, fs, s, meta["scale"])
            d = recs.setdefault(k, {"map": [], "pred": [], "static": {}})
            d["map"].append(r["inst"]); d["pred"].append(pred)
            for L, v in r["static"].items():
                if v is not None:
                    d["static"].setdefault(L, []).append(v)
    return recs


def calibration_curve(recs):
    """C(s) pooled over images and f_star, with per-(image, f_star) scatter."""
    by_s = {}
    for (img, fs, s, scale), d in recs.items():
        c = _pool(d["map"]) / _pool(d["pred"])
        by_s.setdefault(s, []).append({"img": img, "fs": fs, "scale": scale, "C": c,
                                       "n": len(d["map"])})
    out = []
    for s in sorted(by_s):
        cs = np.array([x["C"] for x in by_s[s]])
        w = np.array([x["n"] for x in by_s[s]], float)
        out.append({"s_RE": s, "C": float(np.sum(w * cs) / w.sum()),
                    "C_spread": float(cs.std(ddof=1)) if cs.size > 1 else 0.0,
                    "C_min": float(cs.min()), "C_max": float(cs.max()), "entries": by_s[s]})
    return out


def static_curve(recs, track_L):
    """R(L/s) = static / instantaneous rms, pooled."""
    pts = {}
    for (img, fs, s, scale), d in recs.items():
        inst = _pool(d["map"])
        for L in track_L:
            v = d["static"].get(f"{L:g}")
            if v:
                x = L / s
                pts.setdefault(round(np.log10(x), 2), []).append(_pool(v) / inst)
    xs = np.array(sorted(pts)); rs = np.array([np.mean(pts[x]) for x in xs])
    return (10 ** xs).tolist(), rs.tolist()


def static_fraction_v6(x):
    x = np.asarray(x, float)
    with np.errstate(over="ignore", invalid="ignore"):
        f = 2.0 / x ** 2 * (x - 1.0 + np.exp(-x))
    return np.where(x < 1e-4, 1.0, f)


def stage_table(cache):
    fo = json.load(open(os.path.join(cache, "stokes_fo.json")))
    stats = json.load(open(os.path.join(cache, "stokes_stats.json")))
    lm = {d["image"]: d for d in json.load(open(os.path.join(cache, "micro_lensmodel.json")))["images"]}
    old = json.load(open(os.path.join(cache, "micro_scenarios.json")))
    track_L = stats["track_L_RE"]
    sigma_pc = np.logspace(-3, 1, 81)
    alphas, masses, v_kms = [0.1, 0.2, 0.3], [0.1, 0.3, 1.0], [300.0, 600.0, 1000.0]
    out = {"version": "6.2", "method": "Stokes maps + exact first order", "sigma_pc": sigma_pc.tolist(),
           "alphas": alphas, "masses": masses, "v_kms": v_kms, "T_yr": T_YR,
           "families": list(FAMILY_SHAPE), "images": IMAGES, "grid": {}, "bounds": old["bounds"],
           "calibration": {}, "static_ratio": {}, "fo_ref_rad": {},
           "note": "f_star is the population prior of Jimenez-Vicente et al. (2015), 0.20 +/- 0.05; "
                   "it is not a B1608+656-specific measurement"}
    RE = {M: einstein_radius_source_plane_pc(M, 0.6304, 1.394) for M in masses}
    for fam in FAMILY_SHAPE:
        recs = collect(stats, fo, fam)
        cal = calibration_curve(recs)
        xs, rs = static_curve(recs, track_L)
        out["calibration"][fam] = [{k: v for k, v in c.items() if k != "entries"} for c in cal]
        out["calibration"][fam + "|entries"] = [c["entries"] for c in cal]
        out["static_ratio"][fam] = {"L_over_s": xs, "ratio": rs,
                                    "v6_sqrt_fstat": np.sqrt(static_fraction_v6(np.array(xs))).tolist()}
        s_cal = np.array([c["s_RE"] for c in cal] + [S_FO_EXACT]); c_cal = np.array([c["C"] for c in cal] + [1.0])
        ratio_t = 1.0 if FAMILY_SHAPE[fam][0] != "tangled" else float(FAMILY_SHAPE[fam][1])
        out["fo_ref_rad"][fam] = {img: fo_ref(fo, img, fam) for img in IMAGES}
        for a in alphas:
            for M in masses:
                for v in v_kms:
                    L = v * T_YR * KMS_YR_PC / RE[M]
                    per = []
                    for img in IMAGES:
                        ks = a * lm[img]["kappa"]
                        s = sigma_pc / RE[M] / ratio_t                   # structure scale, R_E
                        s_eff = np.maximum(s, s_cal[0])                  # saturation below the smallest scale
                        C = np.interp(np.log(s_eff), np.log(s_cal), c_cal, right=1.0)
                        inst = out["fo_ref_rad"][fam][img] * np.sqrt(ks) / s_eff * C
                        inst = np.minimum(inst, np.deg2rad(45.0))
                        xr = L / s_eff
                        R = np.interp(np.log(xr), np.log(xs), rs, left=1.0,
                                      right=float(np.sqrt(static_fraction_v6(xr.max()))))
                        R = np.where(xr > xs[-1], np.sqrt(static_fraction_v6(xr)) * rs[-1] /
                                     np.sqrt(static_fraction_v6(xs[-1])), R)
                        stat = inst * np.minimum(R, 1.0)
                        per.append({"inst_deg": np.degrees(inst).tolist(),
                                    "static_deg": np.degrees(stat).tolist()})
                    out["grid"][f"{fam}|{a}|{M}|{v}"] = per
        print(f"  {fam:17s} C(s/R_E): " + "  ".join(f"{c['s_RE']:g}: {c['C']:.2f} [{c['C_min']:.2f}-{c['C_max']:.2f}]"
                                                    for c in cal))
        print(f"  {'':17s} static/inst vs L/s: " + "  ".join(f"{x:.2g}: {r:.2f}" for x, r in zip(xs, rs)))
    # structure table: image-B-like summary at f_star 0.2, 0.3 Msun, 600 km/s (static ~ inst for s >> L)
    st = {}
    calo = {fam: (np.array([c["s_RE"] for c in out["calibration"][fam]] + [S_FO_EXACT]),
                  np.array([c["C"] for c in out["calibration"][fam]] + [1.0])) for fam in FAMILY_SHAPE}
    for img in IMAGES:
        ks = 0.2 * lm[img]["kappa"]
        for key in [k for k in fo["summary"] if k.startswith(img + "|")]:
            shape = key.split("|", 1)[1]
            fam = "ordered_two" if shape.startswith("two") else "ordered_gradient"
            s_cal, c_cal = calo[fam]
            for sig in (0.1, 1.0):
                s = sig / RE[0.3]
                C = np.interp(np.log(max(s, s_cal[0])), np.log(s_cal), c_cal)
                vals = [fo["fo"][f"{img}|{shape}|{phi:g}"] * np.sqrt(ks) / s * C for phi in PHIS]
                st[f"{img}|{shape}|{sig:g}pc"] = {"rms_over_phi_deg": float(np.degrees(_pool(vals))),
                                                  "min_deg": float(np.degrees(min(vals))),
                                                  "max_deg": float(np.degrees(max(vals)))}
        for r in ("2.5", "6", "16"):
            t = fo["tangled"][f"{img}|{r}"]
            for sig in (0.1, 1.0):
                ell = sig / float(r) / RE[0.3]
                s_cal, c_cal = calo["tangled_thick"]
                C = np.interp(np.log(max(ell, s_cal[0])), np.log(s_cal), c_cal)
                st[f"{img}|tangled|{r}|{sig:g}pc"] = {
                    "rms_deg_at_rms_pratio": float(np.degrees(t["fo_x_pratio_rms"] / t["p_ratio_rms"] * np.sqrt(ks)
                                                               / max(ell, s_cal[0]) * C)),
                    "p_ratio_rms": t["p_ratio_rms"]}
    out["structure_table"] = st
    json.dump(out, open(os.path.join(cache, "micro_scenarios_v62.json"), "w"))
    for fam in FAMILY_SHAPE:
        s0 = out["grid"][f"{fam}|0.2|0.3|600.0"]
        row = []
        for sg in (0.01, 0.1, 1.0):
            i = int(np.argmin(abs(sigma_pc - sg)))
            row.append(f"sigma {sg:g} pc: " + "/".join(f"{p['static_deg'][i]:.3g}" for p in s0))
        print(f"  {fam:17s} static A/B/C/D (deg), f* 0.2, 0.3 Msun, 600 km/s: " + ";  ".join(row))
