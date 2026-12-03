#!/usr/bin/env python3
"""
run_followup.py
===============

Source-by-source follow-up table for the candidates of the selection matrix
(fig01): for each candidate, what currently limits its use for the
topological-birefringence test, which observation would remove that limit, the
observing effort, and how much the projected reach in E/N (or the ability to
assign the winding of the faintest image) improves if the measurement succeeds
and returns the stated fiducial value.

The projection is a PROXY, calibrated on the full B1608+656 forecast:

    sigma_i,stat(t) = K_cal * 1.10 * (DEG / 2) / sqrt( N_ep * t * sum_bands (P_i,nu / s_nu)^2 )

with P_i,nu the polarized flux of image i in band nu, s_nu the VLA thermal noise
in 1 h (X 3.0, Ku 3.0, K 5.0 microJy; the values of the forecast), t the
integration per band per epoch, N_ep the usable epochs in 4.4 yr (21 when the
closest pair is resolved in VLA A and B configurations at X, Ku and K, 12 when
only A configuration resolves it), 1.10 the Fisher calibration of the forecast
and K_cal the ratio of the full joint-fit errors to this analytic estimate,
obtained by matching the per-image errors implied by the B1608+656 contrast
covariance C3 (q3r, X+Ku+K, 4.4 yr). Each image carries in quadrature a static
floor: the delay-times-drift (A2) term, equal to the base floor of B1608+656
(reach_basefloor.json) at rho = 0.05 deg/d and sigma_dt = 1.5 d and scaled
linearly in rho * sigma_dt for the other systems, and the microlensing offset of the named scenario scaled with
the Einstein radius of the system. The frequentist E/N_95 is 1.96 times the
worst amplitude error over the seven partitions (all assumed admissible), in
units of alpha_EM / 2; Z_id(faintest) = (alpha_EM / 2) / s_faint is the
significance with which an E/N = 1 crossing assigns the faintest image.

Validated against the full calculation for B1608+656 (printed). For systems
with unmeasured inputs the 'after' column assumes the fiducial value listed in
the table; it is a statement about what success would buy, not a prediction.

Usage
    python run_followup.py            # writes caches/B1608+656/followup.json and prints the table

Requirements: numpy, scipy. Runtime < 5 s.
"""

from __future__ import annotations

import _unified_path  # noqa: F401
from paths import CACHE_B1608

import json
import os
from itertools import combinations

import numpy as np

from microlensing import einstein_radius_source_plane_pc
from quad_model import CHI_QUANTUM_DEG

DEG = 180.0 / np.pi
NOISE_1H_UJY = {"X": 3.0, "Ku": 3.0, "K": 5.0}
NU_GHZ = {"X": 10.0, "Ku": 15.0, "K": 22.25}
FISHER_CAL = 1.10
T_PER_BAND = 4.8            # h per band per epoch: 21 x 3 x 4.8 = 300 h on source
YEARS = 4.4
B1608_ZL, B1608_ZS = 0.6304, 1.394


def burn_p(nu_GHz, p_max, sigma_RM):
    lam2 = (0.299792458 / nu_GHz) ** 2
    return p_max * np.exp(-2.0 * sigma_RM ** 2 * lam2 ** 2)


# ----------------------------------------------------------------------------
# candidate inputs (published values with references; fiducial assumptions flagged)
# ----------------------------------------------------------------------------

CANDIDATES = {
    "CLASS B1608+656": {
        "z": (0.6304, 1.394),
        "S_ref_mJy": {"A": 23.3, "B": 11.6, "C": 11.9, "D": 3.97}, "nu_ref": 8.5, "alpha": 0.0,
        "ref": "Fassnacht+02 (fluxes, delays); Mitra 2012 (p, RM)",
        "p_now": ("burn", 0.0206, 589.0), "p_after": ("burn", 0.0206, 589.0),
        "p_status": "A-C 0.6-1.1 +/- 0.3-0.5 per cent band-averaged (Mitra 2012), Burn law preferred at 1.9 sigma; "
                    "D unconstrained; Patnaik+99 reported < 0.5 per cent",
        "epochs": 21, "sigma_dt_now": 1.5, "sigma_dt_after": 1.5, "rho_now": 0.05, "rho_after": 0.05,
    },
    "JVAS B1422+231": {
        "z": (0.338, 3.62),
        # A, B, C >~ 100 mJy at 8.4 GHz with f_B/A = 1.071, f_C/A = 0.549 and D more than
        # 30 times fainter than the brightest image (Biggs 2023); A = 100 mJy is a lower value.
        "S_ref_mJy": {"A": 100.0, "B": 107.1, "C": 54.9, "D": 107.1 / 30.0}, "nu_ref": 8.4, "alpha": -0.2,
        "ref": "Biggs 2023 (MNRAS 522, arXiv:2303.11987)",
        # 1.5 per cent at 8.4 GHz, more than twice that at 15 GHz: 3 per cent adopted at Ku and K
        "p_now": ("bands", {"X": 0.015, "Ku": 0.03, "K": 0.03}),
        "p_after": ("bands", {"X": 0.015, "Ku": 0.03, "K": 0.03}),
        "p_status": "~1.5 per cent at 8.4 GHz, >2x at 15 GHz (A-C); D 1.7 per cent at 8.4 GHz in a stacked map only; "
                    "RM A-C measured, D not",
        "epochs": 21,
        # delays B-A, C-A unconstrained (errors 4-8 d); predicted <~1 d (B, C) and ~1 week (D)
        "sigma_dt_now": 5.0, "sigma_dt_after": 0.1, "sigma_dt_after_D": 0.5,
        "rho_now": 0.31, "rho_after": 0.31,
    },
    "MG J0414+0534": {
        "z": (0.9584, 2.639),
        "S_ref_mJy": {"A1": 162.0, "A2": 142.0, "B": 64.0, "C": 23.0}, "nu_ref": 15.0, "alpha": -0.8,
        "ref": "Katz, Moore & Hewitt 1997 (fluxes, p); Rumbaugh+15 (predicted delays)",
        "p_now": None, "p_after": ("bands", {"X": 0.008, "Ku": 0.0125, "K": 0.0125}),
        "p_status": "A1 1.26 +/- 0.11, A2 1.23 +/- 0.09 per cent at 15 GHz; < 1 per cent at 8 GHz; B and C not reported",
        "epochs": 12,          # A1-A2 0.40 arcsec: resolved at Ku and K in A configuration only
        "sigma_dt_now": 14.0, "sigma_dt_after": 14.0,   # 20 per cent of the predicted 70.8 d
        "rho_now": 0.05, "rho_after": 0.002,             # after: a polarization-monitoring bound
    },
    "CLASS B1933+503": {
        "z": (0.755, 2.62),
        "S_ref_mJy": {"1": 4.3, "3": 3.3, "4": 15.7, "6": 3.4}, "nu_ref": 8.4, "alpha": 0.0,
        "ref": "Biggs+00 (8.4 GHz monitoring); Sykes+98",
        "p_now": None, "p_after": ("bands", {"X": 0.015, "Ku": 0.015, "K": 0.015}),
        "p_status": "no polarimetry of the flat-spectrum core images published",
        "epochs": 21, "sigma_dt_now": 2.0, "sigma_dt_after": 2.0,     # 25 per cent of the predicted 7-9 d
        "rho_now": 0.05, "rho_after": 0.002,
    },
    "CLASS B0712+472": {
        "z": (0.406, 1.34),
        # A and B blended at 8.46 GHz (23.8 mJy): an equal split is ASSUMED
        "S_ref_mJy": {"A": 11.9, "B": 11.9, "C": 5.6, "D": 1.2}, "nu_ref": 8.46, "alpha": -0.3,
        "ref": "Rumbaugh+15 (8.46 GHz VLA/JVLA)",
        "p_now": None, "p_after": ("bands", {"X": 0.015, "Ku": 0.015, "K": 0.015}),
        "p_status": "no polarimetry published",
        "epochs": 12, "sigma_dt_now": 9.0, "sigma_dt_after": 1.0,
        "rho_now": 0.05, "rho_after": 0.05,
    },
    "CLASS B2045+265": {
        "z": (0.8673, 1.28),
        "S_ref_mJy": {"A": 15.5, "B": 9.18, "C": 11.8, "D": 1.22}, "nu_ref": 14.9, "alpha": -0.6,
        "ref": "Fassnacht+99; JBO lens archive",
        "p_now": None, "p_after": ("bands", {"X": 0.002, "Ku": 0.002, "K": 0.002}),
        "p_status": "< 0.34 per cent at 8.5 GHz (Fassnacht+99)",
        "epochs": 12, "sigma_dt_now": 40.0, "sigma_dt_after": 40.0,  # D: ~200 d predicted
        "rho_now": 0.05, "rho_after": 0.05,
    },
}


# ----------------------------------------------------------------------------
# proxy
# ----------------------------------------------------------------------------


def pol_flux(c, which):
    spec = c[which]
    out = {}
    for im, S0 in c["S_ref_mJy"].items():
        out[im] = {}
        for b, nu in NU_GHZ.items():
            S = S0 * (nu / c["nu_ref"]) ** c["alpha"] * 1e3      # microJy
            if spec[0] == "burn":
                p = burn_p(nu, spec[1], spec[2])
            else:
                p = spec[1][b]
            out[im][b] = p * S * c.get("p_scale", {}).get(im, 1.0)
    return out


def analytic_sigma_deg(P, n_ep, t):
    """Per-image angle error (deg) from thermal noise only, no degeneracies."""
    return {im: 0.5 * DEG / np.sqrt(n_ep * t * sum((P[im][b] / NOISE_1H_UJY[b]) ** 2 for b in NU_GHZ))
            for im in P}


def worst_partition(sig):
    """Largest amplitude error over the 7 bipartitions of four images; returns
    (s_max, s_faint) with s_faint the error isolating the noisiest image."""
    ims = list(sig)
    w = {k: 1.0 / v ** 2 for k, v in sig.items()}
    best = 0.0
    for r in (1, 2):
        for grp in combinations(ims, r):
            if r == 2 and ims[0] not in grp:
                continue
            rest = [i for i in ims if i not in grp]
            s2 = 1.0 / sum(w[i] for i in grp) + 1.0 / sum(w[i] for i in rest)
            best = max(best, np.sqrt(s2))
    jf = max(sig, key=sig.get)
    s_faint = np.sqrt(sig[jf] ** 2 + 1.0 / sum(w[i] for i in ims if i != jf))
    return best, s_faint


def efficiency(sig, a_e=2.49, fap=1.35e-3, n_null=200000, n_sig=40000, seed=5):
    """v2.0: detection efficiency of a threaded system at the post-search operating point, from the per-image
    errors sig (deg): contrasts relative to the first image, statistic max_k u_k^2/c_k over the seven
    bipartitions with equal weights (geometry unknown for most candidates), threshold calibrated by Monte
    Carlo at false-alarm probability fap, signal = random bipartition and sense with q = a_e alpha_EM/2."""
    ims = list(sig); s = np.array([sig[i] for i in ims])
    B = np.hstack([-np.ones((3, 1)), np.eye(3)])                    # contrasts Theta_i - Theta_0
    C = B @ np.diag(s ** 2) @ B.T; L = np.linalg.cholesky(C); Ci = np.linalg.inv(C)
    pats = []
    for r in (1, 2):
        for grp in combinations(range(4), r):
            if r == 2 and 0 not in grp:
                continue
            n = np.zeros(4); n[list(grp)] = 1.0; pats.append(B @ n)
    T = np.array(pats); G = Ci @ T.T; c = np.einsum("kj,jk->k", T, G)
    rng = np.random.default_rng(seed)
    lam = lambda d: ((d @ G) ** 2 / c).max(1)
    thr = np.quantile(lam(rng.standard_normal((n_null, 3)) @ L.T), 1 - fap)
    k = rng.integers(0, len(pats), n_sig); sg = rng.choice([-1.0, 1.0], n_sig)
    d = rng.standard_normal((n_sig, 3)) @ L.T + (sg * a_e * CHI_QUANTUM_DEG)[:, None] * T[k]
    return float(np.mean(lam(d) >= thr))


def micro_offset(cache, z, sigma_pc, family="ordered_two"):
    """Static offset (deg) of the B1608+656 image-B curve at the same sigma in
    units of R_E (0.3 Msun), applied to a system at redshifts z (same kappa,
    gamma, f_star assumed)."""
    path = os.path.join(cache, "micro_scenarios_v62.json")
    if not os.path.exists(path):
        path = os.path.join(cache, "micro_scenarios.json")
    t = json.load(open(path))
    re_sys = einstein_radius_source_plane_pc(0.3, *z)
    re_ref = einstein_radius_source_plane_pc(0.3, B1608_ZL, B1608_ZS)
    sig_equiv = sigma_pc * re_ref / re_sys
    per = t["grid"][f"{family}|0.2|0.3|600.0"]
    x = np.log(np.asarray(t["sigma_pc"]))
    v = [np.exp(np.interp(np.log(sig_equiv), x, np.log(p["static_deg"]))) for p in per]
    return float(np.median(v)), path


def main(cache=CACHE_B1608):
    q3r = json.load(open(os.path.join(cache, "q3r_realistic.json")))
    C3 = np.array(q3r["grid"]["X+Ku+K in A and B|4.4|global"]["C3"])
    # per-image errors implied by C3 (reference image B carries the common part)
    sB2 = np.mean([C3[0, 1], C3[0, 2], C3[1, 2]])
    full = {"A": np.sqrt(C3[0, 0] - sB2), "B": np.sqrt(sB2), "C": np.sqrt(C3[1, 1] - sB2),
            "D": np.sqrt(C3[2, 2] - sB2)}
    c = CANDIDATES["CLASS B1608+656"]
    ana = analytic_sigma_deg(pol_flux(c, "p_now"), 21, 1.0)
    ratios = {k: full[k] / ana[k] for k in full}
    K_cal = float(np.median(list(ratios.values())))
    base = json.load(open(os.path.join(cache, "reach_basefloor.json")))["sigma_base_deg"] \
        if os.path.exists(os.path.join(cache, "reach_basefloor.json")) else 0.005
    a_per_rho_dt = base / (0.05 * 1.5)        # B1608 A2 floor per (deg/d x d)
    out = {"K_cal": K_cal, "K_ratios": ratios, "sigma_base_deg": base, "t_per_band_h": T_PER_BAND,
           "rows": {}}
    print(f"K_cal = {K_cal:.2f} (per image {', '.join(f'{k} {v:.2f}' for k, v in ratios.items())}); "
          f"sigma_base = {base:.4f} deg")

    def reach(cand, which, scen, sigma_dt, rho, t=T_PER_BAND):
        if cand[which] is None:
            return None
        P = pol_flux(cand, which)
        sig = analytic_sigma_deg(P, cand["epochs"], t)
        sig = {k: K_cal * FISHER_CAL * v for k, v in sig.items()}
        mic = 0.0 if scen is None else micro_offset(cache, cand["z"], scen[1], scen[0])[0]
        tot = {}
        for k, v in sig.items():
            sdt = sigma_dt.get(k, sigma_dt["_"]) if isinstance(sigma_dt, dict) else sigma_dt
            a_term = a_per_rho_dt * rho * sdt
            # the base floor IS the A2 term of B1608+656 (A3 cancels, A4 negligible),
            # so it is not added separately: a_term = base for rho = 0.05, sigma_dt = 1.5
            tot[k] = np.sqrt(v ** 2 + a_term ** 2 + mic ** 2)
        s_max, s_f = worst_partition(tot)
        return {"EN95": 1.96 * s_max / CHI_QUANTUM_DEG, "Z_id_faint": CHI_QUANTUM_DEG / s_f,
                "eps_249": efficiency(tot),
                "sigma_stat_deg": sig, "sigma_tot_deg": tot, "micro_deg": mic}

    # validation on B1608+656 against the full calculation (no microlensing, tau = 0)
    rc = json.load(open(os.path.join(cache, "reach_conditional.json")))
    for t in (4.0, 16.0, 64.0):
        pr = reach(c, "p_now", None, 1.5, 0.05, t=t)["EN95"]
        fu = rc["curves"][f"none|{t:g}|0.0"]["freq"]
        print(f"  B1608+656 {t:4g} h/band/epoch, no microlensing: proxy E/N95 {pr:.2f}, full {fu:.2f}")
        out.setdefault("validation", {})[f"{t:g}"] = {"proxy": pr, "full": fu}

    scen = {"none": None, "ordered 1 pc": ("ordered_two", 1.0), "ordered 0.1 pc": ("ordered_two", 0.1),
            "tangled 0.2, 1 pc": ("tangled_thick", 1.0)}
    for name, cd in CANDIDATES.items():
        row = {"inputs": {k: v for k, v in cd.items() if k not in ("p_now", "p_after")},
               "R_E_0p3_pc": einstein_radius_source_plane_pc(0.3, *cd["z"])}
        sdt_after = {"_": cd["sigma_dt_after"]}
        if "sigma_dt_after_D" in cd:
            sdt_after["D"] = cd["sigma_dt_after_D"]
        for tag, sc in scen.items():
            row[f"now|{tag}"] = reach(cd, "p_now", sc, cd["sigma_dt_now"], cd["rho_now"])
            row[f"after|{tag}"] = reach(cd, "p_after", sc, sdt_after, cd["rho_after"])
        out["rows"][name] = row
        n = row["now|ordered 1 pc"]; a = row["after|ordered 1 pc"]
        fmt = lambda r, k: "--" if r is None else f"{r[k]:.2f}"
        print(f"  {name:18s} E/N95 now {fmt(n,'EN95'):>6s} -> after {fmt(a,'EN95'):>6s};"
              f"  Z_id(faint) now {fmt(n,'Z_id_faint'):>6s} -> after {fmt(a,'Z_id_faint'):>6s}"
              f"   [ordered 1 pc, micro {a['micro_deg'] if a else float('nan'):.3f} deg]")
        for tag in ("none", "ordered 0.1 pc", "tangled 0.2, 1 pc"):
            a = row[f"after|{tag}"]
            print(f"      after, {tag:18s}: E/N95 {fmt(a,'EN95')}, Z_id(faint) {fmt(a,'Z_id_faint')}")
    # B1608+656: what its follow-up observations change (300 h on source, X+Ku+K)
    var = {}
    for tag, mod in (("baseline (rho 0.05 deg/d)", {}),
                     ("drift rate measured 0.01 deg/d", {"rho_now": 0.01}),
                     ("drift rate measured 0.1 deg/d", {"rho_now": 0.1}),
                     ("p_D half of A-C", {"p_scale": {"D": 0.5}}),
                     ("p_D twice A-C", {"p_scale": {"D": 2.0}}),
                     ("p (all) 0.5 per cent at 10-22 GHz", {"p_now": ("bands", {"X": 0.005, "Ku": 0.005, "K": 0.005})})):
        cd = dict(c, **mod)
        for sc_tag in ("none", "ordered 1 pc", "ordered 0.1 pc", "tangled 0.2, 1 pc"):
            r = reach(cd, "p_now", scen[sc_tag], cd["sigma_dt_now"], cd["rho_now"])
            var[f"{tag}|{sc_tag}"] = {"EN95": r["EN95"], "Z_id_faint": r["Z_id_faint"]}
        print(f"  B1608 {tag:36s}: E/N95 none {var[tag+'|none']['EN95']:.2f}, ordered 1 pc "
              f"{var[tag+'|ordered 1 pc']['EN95']:.2f}, ordered 0.1 pc {var[tag+'|ordered 0.1 pc']['EN95']:.2f}, "
              f"tangled 0.2 {var[tag+'|tangled 0.2, 1 pc']['EN95']:.2f}; Z_id(D) {var[tag+'|ordered 1 pc']['Z_id_faint']:.2f}")
    out["b1608_variants"] = var
    json.dump(out, open(os.path.join(cache, "followup.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
