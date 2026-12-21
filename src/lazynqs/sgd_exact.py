"""Exact second moments of the frozen-kernel VMC stochastic gradient descent of lazynqs.sgd.

The model of lazynqs.sgd is linear in the error e with noise that is quadratic in e, so the second moments of e close on
themselves, for any batch size B and any step eta.  With M = K^1/2 Bm K^1/2 = Psi Theta Psi^T write

    e_k = ebar_k + K^1/2 Psi z_k,      ebar_k = E[e_k],      C_k = E[z_k z_k^T].

For B independent configurations ~ p = psi*^2 and the batch-mean baseline (alpha = 1 - 1/B, beta = 1/B):

    E[g | e]   = 2 alpha Bm e
    Cov[g | e] = (4/B) sum_x wt_x d_x d_x^T - 4 alpha beta (alpha - beta) (Bm e)(Bm e)^T,
                 d_x = delta_x - p,    wt = alpha^2 w + (alpha/B) (sum_x w_x) p,    w_x = u_x^2,    u = (H - E0) D e,

which gives the exact recursion (o: element-wise product)

    ebar_k+1 = (1 - 2 eta alpha K Bm) ebar_k                                             (full-batch descent with step eta alpha)
    C_k+1    = F o C_k + (4 eta^2/B) Y^T diag(wt_k) Y - c2 m_k m_k^T,
    F_ij     = r_i r_j - c2 theta_i theta_j,   r = 1 - 2 eta alpha theta,   c2 = 4 eta^2 alpha beta (alpha - beta),
    w_k      = ubar_k^2 + diag(X C_k X^T),     X = (H - E0) D K^1/2 Psi,    Y_x. = Psi^T K^1/2 d_x,    m_k = Psi^T K^1/2 Bm ebar_k,

with the energy error per site  E_k = [ebar_k^T Bm ebar_k + sum_i theta_i C_k,ii] / N  and the local-energy variance per site
S_k = sum_x w_k,x / N.  The noise enters only through the vector w (the second moment of the local-energy numerator on every
configuration), and the recursion is a linear renewal equation for it: noise made at one step raises w at all later steps by

    (L w)_x' = [X ((4 eta^2/B) Y^T diag(wt(w)) Y / (1 - F)) X^T]_x'x'        (/: element-wise).

The second moments are stable if and only if the spectral radius of L is below 1.  For eta -> 0 at fixed samples per unit time
rho = B / (eta omega), L -> Lhat / rho with (Lhat w)_x' = (2/omega) [X (Y^T diag(w) Y / (theta_i + theta_j)) X^T]_x'x', and the
threshold is rho_c = the Perron eigenvalue of Lhat.  Its column sums r(x) = sum_x' Lhat_x'x are the total variance made by a unit
of noise at configuration x: rho_c is the average of r over the self-generated noise distribution w* (the Perron vector), and
a mode-decoupled estimate is its average over p instead.

To first order in 1/rho (rho -> infinity at fixed step) the noise is that of the full-batch trajectory, and only the diagonal
of C is needed:  rho (E_SGD - E_GD)(k) = (4 eta^2/eta_w)/N [ sum_{j<k} sum_x ubar_j(x)^2 y_x^T Theta R^(2(k-1-j)) y_x - k q_k-1 ],
R = 1 - 2 eta Theta, q_j = (K Bm ebar_j)^T Bm (K Bm ebar_j), eta_w = eta omega.  `large_rho` evaluates it with dense matrices;
`large_rho_sampled` without them, for the infinite-width kernel on long chains: the configurations x are drawn from ubar^2 at
the time the noise is made, with one Lanczos run each.

Times are in units of 1/omega (omega_max of the infinite-width kernel unless given), steps eta_w = eta omega.
Dense n x n matrices throughout the class (n = 2^N): N <= 12 on a laptop, N = 14 on a workstation.
"""
from multiprocessing import get_context

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs


def step_counts(t_out, eta_w):
    """the number of steps after which lazynqs.sgd.run measures the time t: the first k with k eta_w >= t."""
    return np.ceil(np.asarray(t_out, dtype=float) / eta_w * (1 - 1e-12)).astype(int)


class ExactMoments:
    """Second moments of the SGD of `problem` (lazynqs.sgd.LinearisedVMC) with its infinite-width kernel, or with the dense
    symmetric positive semi-definite kernel matrix K (e.g. the empirical NTK of a finite-width network) if one is given."""

    def __init__(self, problem, K=None, omega=None):
        P = self.problem = problem
        self.N, self.n = P.N, P.n
        if K is None:
            Kh = P.kmul_sqrt(np.eye(P.n))
        else:
            lam, V = np.linalg.eigh((K + K.T) / 2)
            Kh = (V * np.sqrt(np.clip(lam, 0, None))) @ V.T
        Kh = (Kh + Kh.T) / 2
        M = Kh @ (P.psi[:, None] * P.residual(Kh).T)             # K^1/2 Bm K^1/2
        theta, Psi = np.linalg.eigh((M + M.T) / 2)
        del M
        self.theta = np.clip(theta, 0, None)
        self.live = self.theta > 1e-10 * self.theta[-1]          # the other modes are not seen by H - E0 (X vanishes there)
        self.KP = Kh @ Psi
        del Kh, Psi
        self.X = P.residual(self.KP.T).T
        self.X[:, ~self.live] = 0
        self.p = P.psi**2
        self.Y = self.KP - (self.p @ self.KP)[None, :]
        self.u0 = P.residual(P.e0[None, :])[0]
        self.h = self.KP.T @ (P.psi * self.u0)                   # Psi^T K^1/2 Bm e0
        self.om = P.omega_max() if omega is None else omega

    # ------------------------------------------------------------------ mean trajectory
    def mean(self, k, eta, alpha=1.0):
        """ubar_k, m_k and the energy error per site of ebar_k = (1 - 2 eta alpha K Bm)^k e0 (eta in raw units)."""
        x = 2 * eta * alpha * self.theta
        small = x < 0.5
        log = k * np.log1p(-np.where(small, x, 0))
        decay = np.where(small, np.exp(log), np.power(1 - x, k))
        gone = np.where(small, -np.expm1(log), 1 - decay)                        # 1 - (1 - x)^k without cancellation
        zeta = np.where(self.live, -self.h / np.where(self.live, self.theta, 1) * gone, -2 * eta * alpha * k * self.h)
        ubar = self.u0 + self.X @ zeta
        ebar = self.problem.e0 + self.KP @ zeta
        return ubar, self.h * decay, float(ebar @ (self.problem.psi * ubar)) / self.N

    def _coefficients(self, eta, B):
        alpha, beta = 1 - 1 / B, 1 / B
        c1, c2 = 4 * eta**2 / B, 4 * eta**2 * alpha * beta * (alpha - beta)
        r = 1 - 2 * eta * alpha * self.theta
        return alpha, c1, c2, np.outer(r, r) - c2 * np.outer(self.theta, self.theta)

    def _weights(self, w, B, alpha):
        return alpha**2 * w + (alpha / B) * w.sum() * self.p

    # ------------------------------------------------------------------ stability
    def _response(self, G, wt):
        S = (self.Y.T * wt) @ self.Y
        S *= G
        return np.einsum('xi,xi->x', self.X @ S, self.X)

    def _perron(self, apply, v0, tol):
        lam, v = eigs(LinearOperator((self.n, self.n), matvec=apply, dtype=float), k=1, which='LM', v0=v0, tol=tol,
                      ncv=min(self.n - 1, 12))
        v = np.real(v[:, 0])
        return float(np.real(lam[0])), v / v.sum()

    def _gain_continuum(self):
        ok = np.outer(self.live, self.live)
        return np.where(ok, (2 / self.om) / np.where(ok, self.theta[:, None] + self.theta[None, :], 1), 0)

    def radius(self, eta_w, B, v0=None, tol=1e-7):
        """spectral radius of L for step eta_w / omega and B samples per step (B may be any real number > 1), and its
        eigenvector normalised to sum 1 (the distribution of the self-generated noise over the configurations)."""
        alpha, c1, _, F = self._coefficients(eta_w / self.om, B)
        ok = np.outer(self.live, self.live)
        G = np.where(ok, c1 / np.where(ok, 1 - F, 1), 0)
        return self._perron(lambda w: self._response(G, self._weights(w, B, alpha)), self.p if v0 is None else v0, tol)

    def threshold(self, eta_w=None, start=None, tol=1e-7):
        """rho_c: the samples per unit time below which the second moments diverge, and the eigenvector.  eta_w = None: the
        limit eta -> 0 (Perron eigenvalue of Lhat); otherwise for the step eta_w / omega, by refinements rho <- rho x radius
        (the radius is close to proportional to 1/rho) from `start` = (rho, eigenvector) of an earlier call, by default the
        continuum values."""
        if eta_w is None:
            G = self._gain_continuum()
            return self._perron(lambda w: self._response(G, w), self.p, tol)
        rho, v0 = self.threshold(tol=tol) if start is None else start
        for _ in range(4):
            lam, v0 = self.radius(eta_w, rho * eta_w, v0=v0, tol=tol)
            rho *= lam
            if abs(lam - 1) < 1e-3:
                break
        return rho, v0

    def response_per_configuration(self, baseline=True):
        """r(x) = sum_x' Lhat_x'x: the total local-energy variance (time-integrated, per unit rho) made by noise at x."""
        Y = self.Y if baseline else self.KP
        return np.einsum('xi,xi->x', Y @ ((self.X.T @ self.X) * self._gain_continuum()), Y)

    def decoupled_threshold(self, baseline=False):
        """the mode-decoupled estimate: r averaged over p.  baseline=False drops the batch-mean baseline (it only removes
        the constant in the mode-decoupled picture)."""
        return float(self.p @ self.response_per_configuration(baseline))

    # ------------------------------------------------------------------ exact evolution
    def evolve(self, eta_w, B, t_out, stop_factor=1e8):
        """E_mean, E_fluct (energy errors per site of the mean and of the fluctuations; their sum is E[E_SGD]) and S (variance
        per site) after the step counts of t_out (step_counts: the convention of lazynqs.sgd.run), by single steps.  Two
        n^3 products per step.  Returns the times k eta_w and an array (len(t_out), 3); nan after the energy has grown by
        stop_factor."""
        eta = eta_w / self.om
        alpha, c1, c2, F = self._coefficients(eta, B)
        ks = step_counts(t_out, eta_w)
        C = np.zeros((self.n, self.n))
        out = np.full((len(ks), 3), np.nan)
        order = np.argsort(ks)
        E0 = self.mean(0, eta, alpha)[2]
        k = 0
        for i in order:
            for k in range(k, ks[i]):
                ubar, m, _ = self.mean(k, eta, alpha)
                w = ubar**2 + np.einsum('xi,xi->x', self.X @ C, self.X)
                C *= F
                C += c1 * ((self.Y.T * self._weights(w, B, alpha)) @ self.Y) - c2 * np.outer(m, m)
            k = ks[i]
            ubar, _, Em = self.mean(k, eta, alpha)
            w = ubar**2 + np.einsum('xi,xi->x', self.X @ C, self.X)
            out[i] = Em, float(self.theta @ np.diag(C)) / self.N, w.sum() / self.N
            if not np.isfinite(out[i, 1]) or out[i, 1] > stop_factor * E0:
                break
        return ks * eta_w, out

    def large_rho(self, eta_w, t_out):
        """rho (E_SGD - E_GD) for rho -> infinity at step eta_w / omega, exactly and with the decoupling u(x)^2 -> p(x) |u|^2
        (same step, baseline and mean-square term), with the full-batch energy and variance per site.  n^2 operations per
        step.  Returns the times and an array (len(t_out), 4): exact, decoupled, E_GD, S_GD."""
        eta = eta_w / self.om
        Y2 = self.Y**2
        qdec = Y2.T @ self.p
        Fd = (1 - 2 * eta * self.theta)**2
        c1 = 4 * eta**2 / eta_w                                   # (4 eta^2 / B) x rho
        ks = step_counts(t_out, eta_w)
        c, cd = np.zeros(self.n), np.zeros(self.n)
        out = np.zeros((len(ks), 4))
        k = 0
        for i in np.argsort(ks):
            for k in range(k, ks[i]):
                ubar, m, _ = self.mean(k, eta)
                w = ubar**2
                c = Fd * c + c1 * (Y2.T @ w - m**2)
                cd = Fd * cd + c1 * (w.sum() * qdec - m**2)
            k = ks[i]
            ubar, _, Em = self.mean(k, eta)
            out[i] = self.theta @ c / self.N, self.theta @ cd / self.N, Em, np.sum(ubar**2) / self.N
        return ks * eta_w, out


# ---------------------------------------------------------------------- large rho without dense matrices
_WORK = {}


def _ritz(x):
    """Ritz values and weights of K^1/2 (delta_x - p) for M (one Lanczos run), for the problem of the current pool."""
    P, Kp, steps = _WORK['problem'], _WORK['Kp'], _WORK['steps']
    d = np.zeros((1, P.n))
    d[0, x] = 1
    v = P.kmul_sqrt(d)[0] - Kp
    v -= v.mean()                                                # the constant is a zero mode of M
    th, c, _ = P.lanczos(v, steps)
    return th, c**2


def _full_batch(P, eta, kmax, keep_steps=(), keep_configs=None):
    """full-batch descent with step eta (raw): W_j = |u_j|^2 and E_j for j <= kmax, q_j for j < kmax, u_j on all configurations
    at the steps keep_steps and on the configurations keep_configs at every step j < kmax."""
    e = P.e0[None, :].copy()
    W, q, E = np.empty(kmax + 1), np.empty(kmax), np.empty(kmax + 1)
    at_steps = {}
    at_configs = np.empty((kmax, len(keep_configs))) if keep_configs is not None else None
    for k in range(kmax + 1):
        u = P.residual(e)
        E[k] = np.sum(P.psi * e * u) / P.N
        W[k] = np.sum(u**2)
        if k == kmax:
            break
        if k in keep_steps:
            at_steps[k] = u[0].copy()
        if at_configs is not None:
            at_configs[k] = u[0, keep_configs]
        d = P.kmul(P.psi * u)                                     # K Bm e
        q[k] = np.sum(d * P.psi * P.residual(d))
        e -= 2 * eta * d
    return W, q, E, at_steps, at_configs


def large_rho_sampled(problem, omega, eta_ws, t_out, configs=128, per_decade=4, steps=300, seed=0, procs=1, groups=4,
                      tilts=(0.0, 0.5, 1.0, 1.5)):
    """rho (E_SGD - E_GD) for rho -> infinity for the infinite-width kernel of `problem`, for every step eta_w in eta_ws, at the
    step counts of t_out.  Source times on a logarithmic grid (per_decade); at each, `configs` configurations, one Lanczos run
    of `steps` steps each (procs processes); the noise made at a step is assigned to the nearest source time and reweighted
    exactly, w_j(x) / proposal(x), so that the same Lanczos runs serve all steps eta_w.  The response to noise made at x grows
    by orders of magnitude with the number of domain walls of x at long lags, so the proposal is ubar^2 of the trajectory of
    eta_ws[0] at the source time, tilted by exp(b x domain walls) (an equal mixture over b in `tilts`); the decoupled value
    uses 2 x `configs` configurations from p tilted in the same way.  Returns a dict per eta_w: t, exact, exact_se (standard
    error over `groups` groups of configurations), decoupled, decoupled_se, E_gd, S_gd, source_times."""
    P = problem
    rng = np.random.default_rng(seed)
    tmax = float(np.max(t_out))
    ref = eta_ws[0]
    nodes = np.concatenate([[0.0], 10**np.arange(np.log10(ref), np.log10(tmax) + 1e-9, 1 / per_decade)])
    node_steps = np.unique(np.minimum(np.round(nodes / ref).astype(int), step_counts([tmax], ref)[0] - 1))
    nodes = node_steps * ref
    _, _, _, at_steps, _ = _full_batch(P, ref / omega, int(node_steps[-1]) + 1, keep_steps=set(node_steps.tolist()))
    p = P.psi**2
    walls = (P.Hd - P.Hd.min()) / (2 * abs(P.J))                  # domain walls: the diagonal of H is -J sum z z

    def tilted(base):
        return np.mean([base * np.exp(b * walls) / np.sum(base * np.exp(b * walls)) for b in tilts], axis=0)

    xs, weight = [], []
    for j in node_steps:                                          # proposals at the source times
        pr = tilted(at_steps[j]**2)
        x = rng.choice(P.n, size=configs, p=pr / pr.sum())
        xs.append(x)
        weight.append(1 / pr[x])
    xs, weight = np.concatenate(xs), np.concatenate(weight)
    pr = tilted(p)
    xp = rng.choice(P.n, size=2 * configs, p=pr / pr.sum())
    weightp = p[xp] / pr[xp]
    _WORK.update(problem=P, Kp=P.kmul_sqrt(p[None, :])[0], steps=steps)
    todo = np.concatenate([xs, xp])
    if procs > 1:
        with get_context('fork').Pool(procs) as pool:
            ritz = pool.map(_ritz, todo, chunksize=1)
    else:
        ritz = [_ritz(x) for x in todo]
    A = len(node_steps)
    th = np.concatenate([r[0] for r in ritz[:A * configs]])
    g = np.concatenate([r[1] for r in ritz[:A * configs]]) / configs
    sample = np.repeat(np.arange(A * configs), [len(r[0]) for r in ritz[:A * configs]])
    start = np.searchsorted(sample, np.arange(A + 1) * configs)   # Ritz pairs of node a: start[a]:start[a+1]
    thp = np.concatenate([r[0] for r in ritz[A * configs:]])
    gp = np.concatenate([r[1] for r in ritz[A * configs:]]) / (2 * configs)
    samplep = np.repeat(np.arange(2 * configs), [len(r[0]) for r in ritz[A * configs:]])
    out = {}
    for eta_w in eta_ws:
        eta = eta_w / omega
        ks = step_counts(t_out, eta_w)
        kmax = int(ks.max())
        W, q, E, _, u = _full_batch(P, eta, kmax, keep_configs=xs)
        tj = np.arange(kmax) * eta_w
        node = np.argmin(np.abs(np.log((tj[:, None] + ref) / (nodes[None, :] + ref))), axis=1)
        Fd, Fdp = (1 - 2 * eta * th)**2, (1 - 2 * eta * thp)**2
        c, cp = np.zeros_like(th), np.zeros_like(thp)
        res = np.zeros((len(ks), 2 + 2 * groups))
        k = 0
        for i in np.argsort(ks):
            for k in range(k, ks[i]):
                a = node[k]
                c *= Fd
                sl = slice(start[a], start[a + 1])
                c[sl] += (u[k, a * configs:(a + 1) * configs]**2 * weight[a * configs:(a + 1) * configs])[sample[sl] - a * configs]
                cp = Fdp * cp + W[k] * weightp[samplep]
            k = ks[i]
            ms = k * q[k - 1] if k > 0 else 0.0                    # mean-square term of the gradient covariance
            for gr in range(groups):
                res[i, 2 + gr] = groups * np.sum((g * th * c)[sample % groups == gr]) - ms
                res[i, 2 + groups + gr] = groups * np.sum((gp * thp * cp)[samplep % groups == gr]) - ms
            res[i, 0] = np.sum(g * th * c) - ms
            res[i, 1] = np.sum(gp * thp * cp) - ms
        res *= (4 * eta**2 / eta_w) / P.N
        out[eta_w] = dict(t=ks * eta_w, exact=res[:, 0], decoupled=res[:, 1],
                          exact_se=res[:, 2:2 + groups].std(axis=1, ddof=1) / np.sqrt(groups),
                          decoupled_se=res[:, 2 + groups:].std(axis=1, ddof=1) / np.sqrt(groups),
                          E_gd=E[ks], S_gd=W[ks] / P.N, source_times=nodes)
    return out
