"""Frozen-kernel VMC with Monte Carlo gradients: stochastic gradient descent at a finite number of samples per step.

The model is the frozen-kernel flow of the paper (Eq. (46)), linearised around the ground state psi* > 0: the network output f
enters through the error e = f - log psi* on all 2^N configurations, the energy error per site is

    E = e^T Bm e / N,        Bm = D (H - E0) D,   D = diag psi*        (normalised psi*),

and the exact (infinite-batch) flow is de/dtau = -2 K Bm e.  Variational Monte Carlo replaces the exact gradient 2 Bm e by an
estimate from B configurations x_s drawn from psi*^2 (exact sampling, no Markov chain):

    l(x) = E_loc(x) - E0 = [(H - E0) D e](x) / psi*(x)            (local energy, linearised in e)
    g    = (2/B) sum_s delta_{x, x_s} (l(x_s) - mean_s l(x_s))     (the batch mean is the usual VMC baseline)
    e   <- e - eta K g.

E[g] = 2 Bm e (the mean of l over psi*^2 vanishes at linear order), so tau = eta * steps and the full-batch limit is the exact
gradient flow.  The noise vanishes with the error (E_loc = E0 at the ground state): it is purely multiplicative, as for minibatch
SGD on a noiseless regression target.  Step size eta and batch size B are fixed for a whole run; runs are compared at fixed
samples per unit time rho = B / (eta omega_max).

Kernels: the infinite-width kernel K(x, y) = kappa(x XOR y) is applied with the fast Walsh-Hadamard transform (lazynqs.walsh).
Models on all 2^N configurations whose only off-diagonal elements are -1 for single spin flips: the TFIM, the ANNNI chain and the
TFIM with its left end pinned (lazynqs.models, --model).  The pinned chain has no reflection or spin-flip symmetry, so nothing is
projected for it.
"""
import numpy as np

from lazynqs import models, walsh
from lazynqs.kernel import KernelSpec, kappa_table


class LinearisedVMC:
    """TFIM (or ANNNI, model='annni') chain of N sites at coupling J, infinite-width kernel `kern`; replicas of the error are rows
    of an (R, 2^N) array."""

    def __init__(self, N, J, kern='h4_exp1_relu', bc='op', model='tfim'):
        assert model in ('tfim', 'annni', 'tfimpin'), 'single spin flips with element -1 must be the only off-diagonal terms'
        self.N, self.J, self.kern, self.n, self.model = N, J, kern, 1 << N, model
        self.H = models.hamiltonian(model, N, J, bc).tocsr()
        self.Hd = self.H.diagonal()
        self.E0, self.psi, _ = models.ground_state(models.symmetrised(self.H))
        kappa = kappa_table(N, KernelSpec.parse(kern), bc).astype(float)
        self.kappa0 = kappa[0]
        self.kappa_flip = kappa[1 << np.arange(N)].copy()
        self.khat = walsh.kernel_eigenvalues(kappa)            # in place: kappa is now the spectrum of K
        e0 = -np.log(self.psi)
        self.e0 = e0 - np.sum(self.psi**2 * e0)                  # constant shifts are a zero mode of Bm
        self.cdf = np.cumsum(self.psi**2)
        self.cdf /= self.cdf[-1]
        self.flips = 1 << np.arange(N)
        self._work = np.empty(self.n)

    # ------------------------------------------------------------------ operators
    def kmul(self, g):
        """K g for every row of g."""
        out = np.empty_like(g)
        for r in range(g.shape[0]):
            walsh.kmul_full(np.ascontiguousarray(g[r]), self.khat, self._work, out[r])
        return out

    def residual(self, e):
        """u = (H - E0) D e for every row (the numerator of the linearised local energy)."""
        De = self.psi * e
        return (self.H @ De.T).T - self.E0 * De

    def energy(self, e):
        """energy error per site e^T Bm e / N and local-energy variance per site |u|^2 / N, per row."""
        u = self.residual(e)
        return np.sum(self.psi * e * u, axis=1) / self.N, np.sum(u**2, axis=1) / self.N

    def exact_gradient(self, e):
        return 2 * self.psi * self.residual(e)

    def sampled_gradient(self, e, B, rng):
        """the centred Monte Carlo estimate of the gradient from B configurations ~ psi*^2, independently for every row."""
        R = e.shape[0]
        rows = np.arange(R)[:, None]
        X = np.minimum(np.searchsorted(self.cdf, rng.random((R, B))), self.n - 1)
        De = self.psi * e
        u = (self.Hd[X] - self.E0) * De[rows, X] - De[rows[..., None], X[..., None] ^ self.flips].sum(-1)
        l = u / self.psi[X]
        l -= l.mean(axis=1, keepdims=True)
        return np.bincount((rows * self.n + X).ravel(), weights=(2.0 / B) * l.ravel(), minlength=R * self.n).reshape(R, self.n)

    # ------------------------------------------------------------------ rates
    def _apply(self, v):
        """K Bm v"""
        return self.kmul(self.psi * self.residual(v))

    def _bdot(self, a, b):
        return float(np.sum(a * self.psi * self.residual(b)))

    def symmetrise(self, v):
        """projection on the sector of the target: invariant under reflection of the chain and global spin flip (the identity for
        the pinned chain, which has neither symmetry)."""
        if self.model == 'tfimpin':
            return v
        idx = np.arange(self.n)
        rev = np.zeros(self.n, dtype=np.int64)
        for i in range(self.N):
            rev |= ((idx >> i) & 1) << (self.N - 1 - i)
        flip = idx ^ (self.n - 1)
        return (v + v[:, rev] + v[:, flip] + v[:, rev[flip]]) / 4

    def omega_max(self, steps=80):
        """top rate of K Bm with weight on the target e0 (the time unit of the figures): Lanczos in the Bm inner product from e0,
        kept in the target's symmetry sector (rounding errors would otherwise let it find larger rates of other sectors)."""
        q = self.e0[None, :] / np.sqrt(self._bdot(self.e0[None, :], self.e0[None, :]))
        Q, al, be = [q], [], []
        for k in range(steps):
            w = self.symmetrise(self._apply(Q[-1]))
            a = self._bdot(Q[-1], w)
            for p in Q:                                           # full reorthogonalisation
                w = w - self._bdot(p, w) * p
            b = np.sqrt(max(self._bdot(w, w), 0.0))
            al.append(a)
            if b < 1e-12 * abs(a) or k == steps - 1:
                break
            be.append(b)
            Q.append(w / b)
        T = np.diag(al) + np.diag(be[:len(al) - 1], 1) + np.diag(be[:len(al) - 1], -1)
        return float(np.linalg.eigvalsh(T)[-1])

    def omega_top(self, its=300, seed=1):
        """top rate of K Bm on the whole space (all symmetry sectors; sampling noise is not symmetric): power iteration."""
        v = np.random.default_rng(seed).standard_normal((1, self.n))
        lam = 0.0
        for _ in range(its):
            w = self._apply(v)
            lam = self._bdot(w, w) / self._bdot(v, w)
            v = w / np.linalg.norm(w)
        return lam

    def kmul_sqrt(self, g):
        """K^1/2 g for every row of g.  walsh.kmul_full computes W (khat * (W g)) = K g, i.e. K = W diag(khat) W with the
        eigenvalues 2^N khat; hence K^1/2 = W diag(sqrt(khat / 2^N)) W."""
        if not hasattr(self, '_sqrt_khat'):
            self._sqrt_khat = np.sqrt(np.clip(self.khat, 0, None) / self.n)
        out = np.empty_like(g)
        for r in range(g.shape[0]):
            walsh.kmul_full(np.ascontiguousarray(g[r]), self._sqrt_khat, self._work, out[r])
        return out

    def lanczos(self, v, steps, gram=False):
        """Lanczos for M = K^1/2 Bm K^1/2 from the vector v (full reorthogonalisation).  Returns the Ritz values theta and the
        coefficients c of v in the Ritz basis, so that v^T f(M) v ~= sum_i c_i^2 f(theta_i) (Gauss quadrature).  With gram, also
        G_ij = (W r_i) . (W r_j) for the Ritz vectors r_i and W = (H - E0) D K^1/2, the map from a = K^-1/2 e to the numerator
        of the local energy: |W exp(-2 M t) v|^2 ~= sum_ij c_i c_j G_ij exp(-2 (theta_i + theta_j) t).  The images W q_k of the
        Lanczos vectors are a by-product of the products with M, so G costs no extra product."""
        nv = float(np.linalg.norm(v))
        Q = np.zeros((steps, self.n))
        U = np.zeros((steps, self.n)) if gram else None
        Q[0] = v / nv
        al, be = [], []
        for k in range(steps):
            u = self.residual(self.kmul_sqrt(Q[k][None, :]))
            if gram:
                U[k] = u[0]
            w = self.kmul_sqrt(self.psi * u)[0]
            a = float(Q[k] @ w)
            w -= Q[:k + 1].T @ (Q[:k + 1] @ w)
            w -= Q[:k + 1].T @ (Q[:k + 1] @ w)
            b = float(np.linalg.norm(w))
            al.append(a)
            if k == steps - 1 or b < 1e-12 * abs(a):
                break
            be.append(b)
            Q[k + 1] = w / b
        m = len(al)
        th, V = np.linalg.eigh(np.diag(al) + np.diag(be[:m - 1], 1) + np.diag(be[:m - 1], -1))
        G = V.T @ (U[:m] @ U[:m].T) @ V if gram else None
        return np.clip(th, 0, None), nv * V[0], G

    def rate_density(self, steps=300, vectors=20, seed=0):
        """Stochastic Lanczos quadrature of the spectrum of M = K^1/2 Bm K^1/2 on all 2^N configurations (its eigenvalues are the
        rates of K Bm): nodes and weights with  sum_k f(omega_k) ~= sum_j weights_j f(nodes_j)  for smooth f.  Rademacher
        vectors, `steps` Lanczos steps each, Gauss quadrature per vector, averaged."""
        rng = np.random.default_rng(seed)
        nodes, weights = [], []
        for _ in range(vectors):
            th, c, _ = self.lanczos(rng.choice([-1.0, 1.0], size=self.n), steps)
            nodes.append(th)
            weights.append(c**2 / vectors)                         # |z|^2 = 2^N
        return np.concatenate(nodes), np.concatenate(weights)

    def rate_sum(self):
        """Tr(K Bm), the sum of all 2^N rates: kappa(0) sum_x Bm_xx + sum_i kappa(2^i) sum_x Bm_{x, x XOR 2^i}."""
        idx = np.arange(self.n)
        diag = self.kappa0 * np.sum(self.psi**2 * (self.Hd - self.E0))
        off = sum(k * np.sum(self.psi * self.psi[idx ^ f] * -1.0) for k, f in zip(self.kappa_flip, self.flips))
        return float(diag + off)


def run(problem, eta, B, taus, R=8, rng=None, stop_factor=1e3):
    """SGD (B > 0) or full-batch gradient descent (B = 0) with fixed step eta (raw units: tau = eta * steps), started from e0.
    Returns E and the local-energy variance (R x len(taus); per site, measured exactly on the iterate) at the times taus, and the
    time at which the run was stopped as diverged (energy above stop_factor x E(0); nan if it was not)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    R = R if B else 1
    e = np.repeat(problem.e0[None, :], R, axis=0)
    T = len(taus)
    E, S = np.full((R, T), np.nan), np.full((R, T), np.nan)
    step, k, diverged_at = 0, 0, np.nan
    while k < T:
        while k < T and step * eta >= taus[k] * (1 - 1e-12):
            E[:, k], S[:, k] = problem.energy(e)
            k += 1
            if not np.isfinite(E[:, k - 1]).all() or np.max(E[:, k - 1]) > stop_factor * E[0, 0]:
                diverged_at = float(taus[k - 1])
                k = T
        if k >= T:
            break
        g = problem.exact_gradient(e) if B == 0 else problem.sampled_gradient(e, B, rng)
        e -= eta * problem.kmul(g)
        step += 1
    return E, S, diverged_at
