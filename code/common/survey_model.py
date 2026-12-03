"""
survey_model.py  (quantization-test codebase)
=============================================

Per-target model of the survey calculation: data, nuisance population, the per-target
likelihood ratio r_j(q) entering the mixture likelihood, simulators, and the single-target
detection statistic. Used by run_survey.py.

DATA OF ONE TARGET
    D_j = d in R^3: the contrasts Theta_i - Theta_B (i = A, C, D) of a quad whose error model is
    that of the reference quad CLASS B1608+656 (inputs/survey_target_inputs.npz, exported by
    export_target_inputs.py). At t hours per band per epoch (T = 63 t hours on source)
        Sigma(t) = C3_1h_cal / t + N(s_tot),   s_tot,i^2 = s_static,i^2 + tau^2/n_epoch + sigma_a^2,
    N(s) = diag(s_i^2, i != B) + s_B^2 1 1^T (independent per-image offsets seen as contrasts).
    s_static is the source-structure (microlensing) floor, tau the within-epoch Faraday width,
    sigma_a an extra, unmodelled per-image achromatic residual of the nuisance population.

HYPOTHESES (one straight string, N_DW = 1, unit winding)
    no string     d = e + o,                         e ~ N(0, Sigma)
    string, q     d = s q T_k + e + o,               k ~ Crofton shares w_k, s = +-1
    T_k = E w_k is the contrast pattern of admissible winding pattern k; o is an anomalous
    single-image offset: with probability f_out one image (uniform) is offset by b, |b|
    log-uniform in [B_MIN, B_MAX] deg, random sign (the nuisance population eta).

PER-TARGET LIKELIHOOD RATIO
    With u_k = d^T Sigma^-1 T_k, c_k = T_k^T Sigma^-1 T_k, a_i = d^T Sigma^-1 e_i,
    g_i = e_i^T Sigma^-1 e_i (e_i the contrast vector of a unit offset on image i):
        S(q) = f_1,string / f_Gauss = sum_k w_k exp(-q^2 c_k / 2) cosh(q u_k)
        O    = f_outlier  / f_Gauss = (1/4) sum_i H_i(a_i),
               H_i(a) = < exp(-b^2 g_i / 2) cosh(b a) >_b
        r(q) = [(1 - f) S(q) + f O] / [(1 - f) + f O].
    The analysis density f_1 replaces the string-plus-outlier term by the outlier term alone (a
    target with an anomalous image is treated as uninformative about the string). This is an
    approximation of the analysis model only; the simulations contain the full population,
    and every threshold is calibrated by Monte Carlo, so the test stays valid.
    E[r(q)] = 1 under f_0 when f = 0 (checked in run_survey.py block V).

SINGLE-TARGET STATISTIC (figure 19)
    lambda = max_k u_k^2 / c_k: the likelihood ratio profiled over the admissible pattern, the
    winding sense and q >= 0. The detection threshold is set by Monte Carlo at a fixed
    false-alarm probability (look-elsewhere over the patterns included). The identified
    pattern is argmax_k u_k^2 / c_k.

USAGE
    from survey_model import Target
    tg = Target(scen=1, tau_deg=0.0, sigma_a_deg=0.0, f_out=1e-3)
    tg.set_time(16.0)                     # hours per band per epoch
    d = tg.simulate(n, rng, q_deg=0.2)    # (n, 3) contrasts; q_deg=0 for no string
    lr = tg.log_r(d, q_grid_deg)          # (n, len(q_grid)) log r(q)
    lf = tg.log_f0(d)                     # (n,) ln f_0(d | eta), for profiling eta
    python survey_model.py                prints self-checks (< 10 s)

REQUIREMENTS
    numpy, scipy. Memory: log_r on 1e6 targets x 36 q needs ~0.3 GB (run in chunks).
"""

import os
import numpy as np
from scipy.special import logsumexp

from unified_constants import CHI_QUANTUM_DEG

from paths import INPUTS as _INPUT_DIR

INPUTS = os.path.join(_INPUT_DIR, "survey_target_inputs.npz")
B_MIN, B_MAX = 0.03, 10.0          # deg, anomalous-image amplitude range (as in block H)

_X = np.load(INPUTS)
C3_1H = _X["C3_1h_cal"]
LIFT = _X["lift"]
WINDINGS = _X["windings"]
SHARES = _X["shares"]
SCEN_NAMES = [str(s) for s in _X["scen_names"]]
S_STATIC = _X["s_static_deg"]
N_EPOCH = int(_X["n_epoch"])
BAND_EPOCHS = int(_X["band_epochs"])
I_REF = int(_X["i_ref"])
TEMPL = (LIFT @ WINDINGS.T).T.astype(float)          # (K, 3) contrast patterns
E_IMG = LIFT.T.astype(float)                         # (4, 3) unit offset of each image
K = TEMPL.shape[0]


def logcosh(x):
    x = np.abs(x)
    return x + np.log1p(np.exp(-2.0 * x)) - np.log(2.0)


def nuis_cov(s):
    s = np.asarray(s, float)
    oth = np.array([s[i] for i in range(4) if i != I_REF])
    return np.diag(oth ** 2) + s[I_REF] ** 2 * np.ones((3, 3))


class Target:
    """Error model and likelihood of one target at a given depth."""

    def __init__(self, scen=1, tau_deg=0.0, sigma_a_deg=0.0, f_out=0.0):
        self.scen, self.tau, self.sigma_a, self.f = int(scen), float(tau_deg), float(sigma_a_deg), float(f_out)
        self.t_hr = None

    def set_time(self, t_hr):
        self.t_hr = float(t_hr)
        s_tot = np.sqrt(S_STATIC[self.scen] ** 2 + self.tau ** 2 / N_EPOCH + self.sigma_a ** 2)
        self.Sigma = C3_1H / self.t_hr + nuis_cov(s_tot)
        self.L = np.linalg.cholesky(self.Sigma)
        Si = np.linalg.inv(self.Sigma)
        self.G = Si @ TEMPL.T                              # (3, K): u = d @ G
        self.c = np.einsum("kj,jk->k", TEMPL, self.G)      # c_k
        self.Ge = Si @ E_IMG.T                             # (3, 4): a = d @ Ge
        self.g = np.einsum("ij,ji->i", E_IMG, self.Ge)     # g_i
        self.sigma_k = 1.0 / np.sqrt(self.c)               # error on Delta Theta_topo per pattern
        self._tabulate_H()
        return self

    # ---------------------------------------------------------------- outlier integral
    def _tabulate_H(self, n_b=2000, n_a=3000):
        if self.f <= 0.0:
            self.lnH = None
            return
        beta = np.exp(np.linspace(np.log(B_MIN), np.log(B_MAX), n_b))
        a_max = B_MAX * self.g.max() * 1.5 + 60.0 * np.sqrt(self.g.max())
        self.h_x = np.linspace(0.0, np.arcsinh(a_max), n_a)
        a = np.sinh(self.h_x)
        self.lnH = np.empty((4, n_a))
        for i in range(4):
            v = -0.5 * beta[None, :] ** 2 * self.g[i] + logcosh(beta[None, :] * a[:, None])
            self.lnH[i] = logsumexp(v, axis=1) - np.log(n_b)

    def log_O(self, d):
        a = np.abs(d @ self.Ge)                            # (n, 4)
        x = np.arcsinh(a)
        lh = np.stack([np.interp(x[:, i], self.h_x, self.lnH[i]) for i in range(4)], 1)
        return logsumexp(lh, axis=1) - np.log(4.0)

    # ---------------------------------------------------------------- likelihood ratio
    def log_S(self, d, q_deg):
        q = np.atleast_1d(np.asarray(q_deg, float))
        u = d @ self.G                                     # (n, K)
        lw = np.log(SHARES)
        out = np.empty((d.shape[0], q.size))
        for j, qq in enumerate(q):
            v = lw[None, :] - 0.5 * qq ** 2 * self.c[None, :] + logcosh(qq * u)
            out[:, j] = logsumexp(v, axis=1)
        return out

    def log_f0(self, d):
        """Absolute ln f_0(d | eta): Gaussian part times the outlier mixture factor."""
        quad = np.einsum("ni,ij,nj->n", d, np.linalg.inv(self.Sigma), d)
        lg = -0.5 * quad - 0.5 * np.log((2.0 * np.pi) ** 3 * np.linalg.det(self.Sigma))
        if self.f <= 0.0:
            return lg
        return lg + np.logaddexp(np.log1p(-self.f), np.log(self.f) + self.log_O(d))

    def log_r(self, d, q_deg):
        lS = self.log_S(d, q_deg)
        if self.f <= 0.0:
            return lS
        lO = self.log_O(d)[:, None]
        l1, lf = np.log1p(-self.f), np.log(self.f)
        return np.logaddexp(l1 + lS, lf + lO) - np.logaddexp(l1, lf + lO)

    # ---------------------------------------------------------------- simulation
    def simulate(self, n, rng, q_deg=0.0, return_pattern=False, outlier=None, r2_range=None):
        """outlier=None: anomalous image with probability f_out; True: in every target;
        False: in none. r2_range=(lo, hi): the whitened noise |L^-1 e|^2 is drawn from chi^2_3
        truncated to [lo, hi) (stratified sampling of rare Gaussian fluctuations)."""
        if r2_range is None:
            d = rng.standard_normal((n, 3)) @ self.L.T
        else:
            from scipy.stats import chi2
            lo, hi = chi2.cdf(r2_range[0], 3), chi2.cdf(r2_range[1], 3)
            r = np.sqrt(chi2.ppf(rng.uniform(lo, hi, n), 3))
            u = rng.standard_normal((n, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
            d = (u * r[:, None]) @ self.L.T
        if outlier is not False and (self.f > 0.0 or outlier):
            m = np.ones(n, bool) if outlier else rng.random(n) < self.f
            idx = np.where(m)[0]
            img = rng.integers(0, 4, idx.size)
            b = rng.choice([-1.0, 1.0], idx.size) * np.exp(rng.uniform(np.log(B_MIN), np.log(B_MAX), idx.size))
            d[idx] += b[:, None] * E_IMG[img]
        k = None
        if q_deg > 0.0:
            k = rng.choice(K, n, p=SHARES)
            s = rng.choice([-1.0, 1.0], n)
            d += (s * q_deg)[:, None] * TEMPL[k]
        return (d, k) if return_pattern else d

    # ---------------------------------------------------------------- single-target test
    def lam(self, d):
        """lambda = max_k u_k^2 / c_k and the identified pattern."""
        z2 = (d @ self.G) ** 2 / self.c[None, :]
        return z2.max(1), z2.argmax(1)

    def ul95_profiled(self):
        """Conditional frequentist E/N_95 with the pattern profiled: 1.96 max_k sigma_k / (alpha/2)."""
        return 1.96 * self.sigma_k.max() / CHI_QUANTUM_DEG


if __name__ == "__main__":
    X = np.load(INPUTS)
    print("templates (contrasts relative to B):\n", TEMPL)
    for sc in range(len(SCEN_NAMES)):
        tg = Target(scen=sc)
        uls = [tg.set_time(t).ul95_profiled() for t in X["check_t_hr"]]
        print(f"{SCEN_NAMES[sc]:30s} E/N95 {np.round(uls, 3)}  quad codebase {np.round(X['check_en95_freq'][sc], 3)}")
    rng = np.random.default_rng(1)
    for f in (0.0, 1e-2):
        tg = Target(scen=1, f_out=f).set_time(16.0)
        d = tg.simulate(400000, rng)
        r = np.exp(tg.log_r(d, [0.02, 0.05, 0.1]))
        print(f"f_out={f:g}: E_0[r(q)] at q = 0.02, 0.05, 0.1 deg: {r.mean(0).round(3)} +- {(r.std(0)/np.sqrt(len(r))).round(3)}")
