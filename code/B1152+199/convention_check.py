"""
convention_check.py  (double-lens codebase, revision 4)
=======================================================

Explicit check of the error and concentration conventions of the two published analyses,
before any difference between a reproduction and a published number is attributed to the
published analysis. Every reading the source text allows is evaluated with the same
Monte-Carlo machinery and compared with the published numbers.

SOURCE TEXT (quoted in the Supplemental Material)
    Basu et al. (2021), arXiv:2007.01440 (Supplemental Material of PRL 126, 191102):
      * Eq. (6), modified von Mises on -pi/2 <= theta <= pi/2,
      * "kappa is the concentration parameter given by the inverse square of the respective
        error of the measured angle in Table I expressed in radians",
      * weights: the text says "the inverse of the dispersion", the printed equation reads
        w_i = sigma_{Delta theta_i};
      * "If uniform weighting (w_i = 1) is used instead, the bounds on |Delta theta| improve by
        about 1 deg";
      * the Table I errors are not stated to be 1 sigma.
    Deshmukh et al. (2026), arXiv:2602.12863v1, App. C:
      * weights "the inverse of 68% width of the PDF";
      * draws "from a modified von Mises distribution ... with their respective angle given in
        table 5 and corresponding 68% interval as the concentration parameter"; the mapping
        from the interval to kappa is not stated.

READINGS EVALUATED
    Basu: kappa in {published 1/sigma^2, matched (68.27% within +-sigma)} x weights in
          {1/dispersion (text), dispersion (printed equation), uniform, 1/dispersion^2}, with the
          dispersion taken as half the 68% width of each difference.
    Deshmukh: kappa from the 68% interval read as {1/h^2 with h the half-width (revision 3),
          1/W^2 with W the full width, matched to h, matched to W}; E6 entered as the Basu
          posterior reproduced with the published convention; weights 1/W.

OUTPUT
    check_basu(), check_deshmukh() -> rows with median, 16/84 and 2.5/97.5 percentiles and the
    95th percentile of the magnitude; published values for comparison.

USAGE
    python convention_check.py          prints both tables (~1 min, one core)

REQUIREMENTS
    numpy, scipy; b1152_data.py, deshmukh_data.py, estimator_validation.py (kappa_matched).
"""

from typing import Dict, List
import numpy as np

from b1152_data import FARADAY
from deshmukh_data import DESHMUKH_EPOCHS, PUBLISHED_COMBINED
from estimator_validation import kappa_matched

D2R, R2D = np.pi / 180.0, 180.0 / np.pi
BASU_PUBLISHED = {"median": 1.04, "q16": 1.04 - 1.80, "q84": 1.04 + 3.90,
                  "q2.5": 1.04 - 5.59, "q97.5": 1.04 + 7.67, "UL95_quoted": 8.71}


def _kappa(sig_deg, conv):
    return 1.0 / (sig_deg * D2R) ** 2 if conv == "published" else kappa_matched(sig_deg)


def _vm(mu, sig, n, rng, conv):
    return 0.5 * rng.vonmises(2 * mu * D2R, _kappa(sig, conv), n) * R2D


def _dirmean(vals, w):
    a = np.asarray(vals) * D2R
    w = np.asarray(w, float)[:, None]
    return R2D * np.arctan2((w * np.sin(a)).sum(0), (w * np.cos(a)).sum(0))


def _summ(x):
    q = np.percentile(x, [2.5, 16, 50, 84, 97.5])
    return {"q2.5": q[0], "q16": q[1], "median": q[2], "q84": q[3], "q97.5": q[4],
            "abs95": float(np.percentile(np.abs(x), 95)), "abs68": float(np.percentile(np.abs(x), 68))}


def basu_samples(conv="published", weights="1/dispersion", n=50000, seed=3):
    rng = np.random.default_rng(seed)
    f = FARADAY
    d = {k: _vm(getattr(f, f"chi_{k.lower()}_deg"), getattr(f, f"chi_{k.lower()}_err"), n, rng, conv)
         for k in ("A1", "A2", "B1", "B2")}
    d1 = d["A1"] - d["B1"]; d2 = d["A2"] - d["B2"]; d12 = (d["A1"] - d["A2"]) - (d["B1"] - d["B2"])
    sig = np.array([0.5 * np.subtract(*np.percentile(x, [84, 16])) for x in (d1, d2, d12)])
    w = {"1/dispersion": 1 / sig, "dispersion": sig, "uniform": np.ones(3), "1/dispersion^2": 1 / sig ** 2}[weights]
    return _dirmean(np.vstack([d1, d2, d12]), w)


def check_basu(seeds=(3, 4, 5)) -> List[Dict]:
    rows = []
    for conv in ("published", "matched"):
        for wt in ("1/dispersion", "dispersion", "uniform", "1/dispersion^2"):
            ss = [_summ(basu_samples(conv, wt, seed=s)) for s in seeds]
            r = {k: float(np.mean([s[k] for s in ss])) for k in ss[0]}
            r["mc_scatter_q97.5"] = float(np.std([s["q97.5"] for s in ss]))
            r.update({"kappa": conv, "weights": wt})
            rows.append(r)
    return rows


def _kappa_from_interval(e, reading):
    h = e.sigma_sym; W = abs(e.delta_theta_hi) + abs(e.delta_theta_lo)
    return {"1/h^2 (rev. 3)": 1 / (h * D2R) ** 2, "1/W^2": 1 / (W * D2R) ** 2,
            "matched to h": kappa_matched(h), "matched to W": kappa_matched(W)}[reading]


def deshmukh_samples(reading, eps, e6, n=50000, seed=5):
    rng = np.random.default_rng(seed)
    draws, w = [], []
    for e in eps:
        if e.n == 6:
            draws.append(rng.permutation(e6)[:n])
        else:
            draws.append(0.5 * rng.vonmises(2 * e.delta_theta_deg * D2R, _kappa_from_interval(e, reading), n) * R2D)
        w.append(1.0 / (abs(e.delta_theta_hi) + abs(e.delta_theta_lo)))
    return _dirmean(np.vstack(draws), w)


def check_deshmukh(seeds=(5, 6, 7)) -> List[Dict]:
    e6 = basu_samples("published", "1/dispersion", n=50000, seed=3)
    rows = []
    sets = {"5-Epochs": DESHMUKH_EPOCHS[:5], "6-Epochs": DESHMUKH_EPOCHS,
            "6-Epochs-minus-E1": DESHMUKH_EPOCHS[1:]}
    for reading in ("1/h^2 (rev. 3)", "1/W^2", "matched to h", "matched to W"):
        for lab, eps in sets.items():
            ss = [_summ(deshmukh_samples(reading, eps, e6, seed=s)) for s in seeds]
            r = {k: float(np.mean([s[k] for s in ss])) for k in ss[0]}
            pub = PUBLISHED_COMBINED[lab]
            r.update({"reading": reading, "dataset": lab, "pub_median": pub["median"],
                      "pub_UL95": pub["upper_limit_95"]})
            rows.append(r)
    return rows


if __name__ == "__main__":
    print("BASU ET AL. (2021): published median +1.04, 68% [-0.76, +4.94], 95% [-4.55, +8.71]")
    for r in check_basu():
        print(f"  kappa {r['kappa']:9s} w {r['weights']:15s} median {r['median']:+.2f}  68% [{r['q16']:+.2f}, {r['q84']:+.2f}]"
              f"  95% [{r['q2.5']:+.2f}, {r['q97.5']:+.2f}]  |.|95 {r['abs95']:.2f}  (MC {r['mc_scatter_q97.5']:.2f})")
    print("\nDESHMUKH ET AL. (2026)")
    for r in check_deshmukh():
        print(f"  {r['reading']:15s} {r['dataset']:18s} median {r['median']:+.2f} (pub {r['pub_median']:+.2f})"
              f"  95% [{r['q2.5']:+.2f}, {r['q97.5']:+.2f}] (pub UL {r['pub_UL95']:.2f})  |.|95 {r['abs95']:.2f}")
