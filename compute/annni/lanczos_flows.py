"""Infinite-width NTK flows of the ANNNI chain, Eq. (H1), on long open chains (Fig. 10): Lanczos recursion of the linearised
VMC flow (lazynqs.lanczos), at a finite coupling J or in the critical limit J = infinity.

Finite J: the full space of 2^N configurations, the matrix-free flow of lazynqs.lanczos with the ANNNI diagonal
-J sum s_i s_{i+1} + (J/2) sum s_i s_{i+2}.

J = infinity (Appendix H): the ground state lives on the configurations of n* domain walls on bonds 1 ... N-3, no two on
neighbouring bonds; psi = |det[phi_k(x_i)]| with the n* lowest sine orbitals phi_k of the hard-rod gas, x_i = b_i - i - 1 for
the walls on bonds b_i (both orientations s and -s of the spins share the weight).  psi vanishes everywhere else, so the VMC
metric D (H - E0) D only contains the wall hops inside this set, and the flow is that of lazynqs.lanczos.lanczos_run restricted
to it (same start -log psi, same time unit omega_max), with the kernel restricted to the set (dense):
    K_ab = kappa(s_a s_b) + kappa(-s_a s_b)            on vectors symmetric under the global flip (one orientation, m patterns).
With --reflect the vectors are symmetric under the site reflection as well, in orthonormal orbit coordinates: about four times
fewer coordinates, the same curves; --float32 stores that dense kernel in float32 (products accumulated in float64).

    python compute/annni/lanczos_flows.py --J 64 --N 12,14,16 --kmax 2000 [--kern h3_poly1_cos --threads 8]
    python compute/annni/lanczos_flows.py --J inf --N 28,30 --kmax 2000 --reflect

Writes runs/annni/infinite_lanczos/annni_k0.5_N<N>op_J<J>/<kern>.json (summary, q0) and .npz (Lanczos coefficients al, be;
E/N on the grid tl).  Existing results are kept.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numba as nb
import numpy as np
import scipy.sparse as sp

from lazynqs import lanczos, spectral
from lazynqs.kernel import KernelSpec, kappa_table
from lazynqs.models import problem_tag
from lazynqs.walsh import kernel_eigenvalues

ROOT = Path(__file__).resolve().parents[2]
KAPPA = 0.5


# ---------------------------------------------------------------- finite J: the full space
@nb.njit(parallel=True, cache=True)
def count_antiparallel_second(states, N):
    """Number of antiparallel second-neighbour pairs (i, i + 2) of each configuration of an open chain."""
    out = np.empty(states.size, np.int8)
    for a in nb.prange(states.size):
        x = states[a]
        c = 0
        for i in range(N - 2):
            c += ((x >> i) ^ (x >> (i + 2))) & 1
        out[a] = c
    return out


class AnnniProblem(lanczos.Problem):
    """The open-chain problem of lazynqs.lanczos with the ANNNI diagonal -J sum s_i s_{i+1} + kappa J sum s_i s_{i+2}."""

    def __init__(self, N):
        super().__init__('tfim', N)
        self.zz2 = (N - 2) - 2.0 * count_antiparallel_second(self.states, N)

    def set_par(self, J):
        self.par = J
        self.diag = -J * self.zz + (KAPPA * J) * self.zz2


def run_finite(N, J, kern, a, log):
    P = AnnniProblem(N)
    P.set_par(J)
    g = P.ground(log=log)
    log(f'{problem_tag("annni", N, J)}: {P.n} states, E0/N {g["E0"] / N:.10f}, residual {g["res"]:.1e}, min/max amplitude {g["amp_range"]:.1e}')
    khat = kernel_eigenvalues(kappa_table(N, KernelSpec.parse(kern), 'op', threads=a.threads))
    meta, arrays = lanczos.lanczos_run(P, khat, a.kmax, log, tmax=a.tmax)
    meta.update(states=int(P.n), ground=g, metric='vmc', method='lanczos')
    return meta, arrays


# ---------------------------------------------------------------- J = infinity: the wall manifold
def hard_rod_levels(N):
    """{n: E_n}: ground-state energy of n domain walls (free fermions on M = N - 2 - n sites) of the open chain at J = infinity."""
    L = N - 3
    out = {}
    for n in range(0, L // 2 + 2):
        M = L - n + 1
        if n > M:
            break
        out[n] = -2.0 * float(np.sum(np.cos(np.pi * np.arange(1, n + 1) / (M + 1))))
    return out


def manifold(N):
    """(n*, sorted bit patterns of both orientations, psi on them (normalised), E0) of the J = infinity ground state."""
    E = hard_rod_levels(N)
    n = min(E, key=E.get)
    M = N - 2 - n
    Phi = np.sqrt(2.0 / (M + 1)) * np.sin(np.pi * np.outer(np.arange(1, M + 1), np.arange(1, n + 1)) / (M + 1))
    Y = np.array(list(itertools.combinations(range(M), n)), dtype=np.int64).reshape(-1, n)
    walls = Y + np.arange(n) + 1                                    # bond b_i lies between sites b_i and b_i + 1
    sites = np.arange(N)
    flips = (walls[:, :, None] < sites[None, None, :]).sum(1) % 2   # s_j = -1 iff an odd number of walls lie left of site j
    x = (flips << sites).sum(1)
    amp = np.abs(np.linalg.det(Phi[Y]))
    full = (1 << N) - 1
    states = np.concatenate([x, full - x])
    order = np.argsort(states)
    states = states[order]
    psi = np.concatenate([amp, amp])[order]
    psi /= np.linalg.norm(psi)
    assert np.all(states[::-1] == full - states), 'index reversal must be the global flip'
    return n, states, psi, E[n]


def find(states, y):
    i = np.minimum(np.searchsorted(states, y), states.size - 1)
    return np.where(states[i] == y, i, -1)


def hop_matrix(states, N):
    """Minus the single spin flips that connect two patterns of the set (sparse, symmetric)."""
    rows, cols = [], []
    for j in range(N):
        k = find(states, states ^ (1 << j))
        ok = k >= 0
        rows.append(np.flatnonzero(ok))
        cols.append(k[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((-np.ones(rows.size), (rows, cols)), shape=(states.size, states.size))


def reflection(states, N):
    y = np.zeros_like(states)
    for i in range(N):
        y |= ((states >> i) & 1) << (N - 1 - i)
    k = find(states, y)
    assert np.all(k >= 0), 'the set must be closed under site reflection'
    return k.astype(np.int64)


@nb.njit(parallel=True, cache=True)
def gather_kernel(kappa, xs, full):
    """Ks[a, b] = kappa[x_a ^ x_b] + kappa[x_a ^ ~x_b] for the patterns xs of one orientation."""
    m = xs.size
    out = np.empty((m, m))
    for a in nb.prange(m):
        for b in range(m):
            d = xs[a] ^ xs[b]
            out[a, b] = kappa[d] + kappa[d ^ full]
    return out


@nb.njit(parallel=True, cache=True)
def dense_matvec(A, v, out):
    m = A.shape[0]
    for a in nb.prange(m):
        s = 0.0
        for b in range(m):
            s += A[a, b] * v[b]
        out[a] = s


class JinfProblem:
    """The attributes and operators lazynqs.lanczos.lanczos_run uses (N, n, psi, reflected, tmp, B, K), on the wall manifold."""

    def __init__(self, N):
        self.N = N
        self.n_walls, self.states, self.psi, E0_exact = manifold(N)
        self.n = self.states.size
        self.m = self.n // 2
        self.H = hop_matrix(self.states, N)
        self.reflected = reflection(self.states, N)
        self.tmp = np.empty(self.n)
        Hpsi = self.H @ self.psi
        self.E0 = float(self.psi @ Hpsi)
        self.res = float(np.linalg.norm(Hpsi - self.E0 * self.psi))
        assert abs(self.E0 - E0_exact) < 1e-9 and self.res < 1e-9, (self.E0, E0_exact, self.res)
        self.Ks = None

    def set_kernel(self, kappa):
        self.Ks = gather_kernel(kappa, self.states[:self.m], (1 << self.N) - 1)
        self.half = np.empty(self.m)

    def B(self, v, out):
        t = self.psi * v
        out[:] = self.psi * (self.H @ t - self.E0 * t)

    def K(self, p, khat, out):
        """K p for a vector symmetric under the global flip (index reversal), the only kind lanczos_run multiplies."""
        dense_matvec(self.Ks, np.ascontiguousarray(p[:self.m]), self.half)
        out[:self.m] = self.half
        out[self.m:] = self.half[::-1]


@nb.njit(parallel=True, cache=True)
def gather_reduced(kappa, xs, reps, partner, size_r, full, out):
    """Kernel in orthonormal orbit coordinates, into `out` (float64 or float32): K[O, O'] = sqrt(|O| / |O'|) sum_{b in O'} K(rep O, b),
    the sum over both orientations of the representative b' of O' and, for |O'| = 2, of its reflection partner."""
    n = reps.size
    for i in nb.prange(n):
        xa = xs[reps[i]]
        for j in range(n):
            b = reps[j]
            d = xa ^ xs[b]
            v = kappa[d] + kappa[d ^ full]
            if size_r[j] == 2:
                d2 = xa ^ xs[partner[b]]
                v += kappa[d2] + kappa[d2 ^ full]
            out[i, j] = v * np.sqrt(size_r[i] / size_r[j])


class JinfReduced:
    """The same problem on vectors symmetric under the global flip and the site reflection, in orthonormal orbit coordinates:
    K, B and psi as U^T K U, U^T B U, U^T psi with U the orthonormal orbit basis (used with lanczos_reduced)."""

    def __init__(self, N):
        self.N = N
        self.n_walls, states, psi, E0_exact = manifold(N)
        n2 = states.size
        m = n2 // 2
        H = hop_matrix(states, N)
        refl = reflection(states, N)
        idx = np.arange(n2)
        half = np.where(idx < m, idx, n2 - 1 - idx)                 # the first-orientation partner of every pattern
        rt = half[refl[:m]]                                         # reflection followed by the flip back to the first half
        assert np.all(rt[rt] == np.arange(m))
        rep = np.minimum(np.arange(m), rt)
        self.reps, orbit_of = np.unique(rep, return_inverse=True)
        self.partner = rt
        self.size_r = np.where(rt[self.reps] == self.reps, 1, 2).astype(np.int64)
        size_g = 2 * self.size_r
        member = orbit_of[half]
        U = sp.csr_matrix((1 / np.sqrt(size_g[member]), (idx, member)), shape=(n2, self.reps.size))
        self.n = self.reps.size
        self.g = np.sqrt(size_g.astype(float))                      # the all-ones vector in these coordinates
        Hpsi = H @ psi
        self.E0 = float(psi @ Hpsi)
        self.res = float(np.linalg.norm(Hpsi - self.E0 * psi))
        assert abs(self.E0 - E0_exact) < 1e-9 and self.res < 1e-9, (self.E0, E0_exact, self.res)
        Dp = sp.diags(psi)
        self.Bm = (U.T @ (Dp @ (H - self.E0 * sp.identity(n2)) @ Dp) @ U).tocsr()
        self.w2 = (U.T @ psi)**2 / self.g                           # psi^2-weighted mean: s = w2 . v
        self.e0 = U.T @ (-np.log(psi))
        self.xs = states
        self.patterns = int(n2)
        self.amp_range = float(psi.min() / psi.max())
        self.Kt = None

    def set_kernel(self, kappa, dtype=np.float64):
        self.Kt = None
        self.Kt = np.empty((self.n, self.n), dtype=dtype)
        gather_reduced(kappa, self.xs, self.reps, self.partner, self.size_r, (1 << self.N) - 1, self.Kt)

    def remove_null(self, v):
        v -= float(self.w2 @ v) * self.g

    def K(self, v):
        out = np.empty(self.n)
        dense_matvec(self.Kt, np.ascontiguousarray(v), out)
        return out


def lanczos_reduced(P, kmax, log=print, tmax=1e6, stages=lanczos.STAGES, tol_beta=2.5e-2, tol_fit=1e-3, tol_E=1e-3):
    """lazynqs.lanczos.lanczos_run for a JinfReduced problem (same recursion, stages and stopping rule)."""
    taus = spectral.time_grid(tmax)
    q = P.e0.copy()
    P.remove_null(q)
    p = P.Bm @ q
    q0 = float(q @ p)
    norm = np.sqrt(q0)
    q, p = q / norm, p / norm
    q_prev = np.zeros(P.n)
    al, be, b_prev, previous, convergence = [], [], 0.0, None, None
    t0 = time.time()
    for j in range(kmax):
        w = P.K(p)
        a = float(p @ w)
        w -= a * q + b_prev * q_prev
        P.remove_null(w)
        Bw = P.Bm @ w
        b2 = float(w @ Bw)
        al.append(a)
        if not b2 > 1e-28 * max(1.0, a * a):
            be.append(0.0)
            log(f'   Krylov space exhausted at k={j + 1}')
            break
        b = np.sqrt(b2)
        be.append(b)
        q_prev, q = q, w / b
        p = Bw / b
        b_prev = b
        if (j + 1) in stages or j + 1 == kmax:
            meta, El = spectral.analyse_coefficients(al, be, q0, P.N, taus)
            fits = meta['fits']
            if previous is not None:
                ok = (taus <= tmax) & (previous[1] > 1e-10 * previous[1][0])
                with np.errstate(divide='ignore', invalid='ignore'):
                    dE = float(np.max(np.abs(El / previous[1] - 1)[ok]))
                dbeta = abs(meta['beta'] - previous[0]['beta'])
                dfit = max(abs(fits[key] - previous[0]['fits'][key]) for key in ('100-10000', '1000-100000'))
                convergence = dict(k=j + 1, d_beta=dbeta, d_bE=dfit, d_E=dE)
                log(f"   k={j + 1}: b_E[1e2-1e4] {fits['100-10000']:.4f}, [1e3-1e5] {fits['1000-100000']:.4f}; change since last stage: "
                    f"beta {dbeta:.1e}, b_E {dfit:.1e}, E_lin {dE:.1e} [{time.time() - t0:.0f}s]")
                if dbeta < tol_beta and dfit < tol_fit and dE < tol_E:
                    break
            previous = (meta, El)
    meta, El = spectral.analyse_coefficients(al, be, q0, P.N, taus)
    meta.update(k_lanczos=len(al), convergence=convergence, lanczos_seconds=time.time() - t0, tmax=tmax)
    return meta, dict(al=np.array(al), be=np.array(be), El=El, tl=taus)


def run_infinite(N, kern, a, log):
    P = JinfReduced(N) if a.reflect else JinfProblem(N)
    patterns = P.patterns if a.reflect else int(P.n)
    log(f'{problem_tag("annni", N, np.inf)}: n* = {P.n_walls} walls, {patterns} patterns ({P.n} coordinates), E0 {P.E0:.12f}, residual {P.res:.1e}')
    kappa = kappa_table(N, KernelSpec.parse(kern), 'op', threads=a.threads)
    if a.reflect:
        P.set_kernel(kappa, np.float32 if a.float32 else np.float64)
    else:
        P.set_kernel(kappa)
    del kappa
    meta, arrays = lanczos_reduced(P, a.kmax, log, tmax=a.tmax) if a.reflect else lanczos.lanczos_run(P, None, a.kmax, log, tmax=a.tmax)
    meta.update(states=int(P.n), ground=dict(E0=P.E0, res=P.res, n_walls=P.n_walls, patterns=patterns),
                metric='vmc (J = infinity: hops inside the wall manifold)',
                method='lanczos-dense-Jinf' + ('-reflect' if a.reflect else '') + ('-float32' if a.float32 else ''))
    return meta, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--J', required=True, help="coupling, or 'inf' for the critical limit")
    ap.add_argument('--N', required=True, help='comma-separated chain lengths')
    ap.add_argument('--kern', default='h3_poly1_cos')
    ap.add_argument('--kmax', type=int, default=8000, help='largest number of Lanczos steps')
    ap.add_argument('--tmax', type=float, default=1e6, help='horizon of the convergence test, in units of 1/omega_max')
    ap.add_argument('--reflect', action='store_true', help='J = inf: orbits of the site reflection as well (4x less memory and time)')
    ap.add_argument('--float32', action='store_true', help='with --reflect: the dense kernel in float32')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default=str(ROOT / 'runs' / 'annni' / 'infinite_lanczos'))
    a = ap.parse_args()
    nb.set_num_threads(a.threads)
    J = float(a.J)
    log = lambda s: print(s, flush=True)
    for N in [int(x) for x in a.N.split(',')]:
        tag = problem_tag('annni', N, J)
        folder = Path(a.out) / tag
        if (folder / f'{a.kern}.json').exists():
            log(f'{tag}: done already')
            continue
        t0 = time.time()
        meta, arrays = run_infinite(N, a.kern, a, log) if np.isinf(J) else run_finite(N, J, a.kern, a, log)
        meta.update(name=a.kern, problem=tag, N=N, bc='op', model='annni', par=J, kappa=KAPPA, seconds=time.time() - t0)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f'{a.kern}.npz', **arrays)
        (folder / f'{a.kern}.json').write_text(json.dumps(meta, indent=1))
        log(f"{tag} {a.kern}: b_E[1e2-1e4] {meta['fits']['100-10000']:.3f}, [1e3-1e5] {meta['fits']['1000-100000']:.3f}, "
            f"k {meta['k_lanczos']} [{time.time() - t0:.0f}s]")


if __name__ == '__main__':
    main()
