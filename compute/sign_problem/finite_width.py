"""Finite-width learning curves of the chain with a sign problem, Eq. (G6): frozen empirical NTKs of networks of width C (Figs. 8, 12).

log psi = f + i g with separate networks f (seed s) and g (seed s + 1) of the same shape (Appendix G 2).  The complex residual
r = log psi - log psi0 obeys

    d Re r / dtau = -2 K_f Re(B r),    d Im r / dtau = -2 K_g Im(B r),    B = D^dagger (H - E0) D,  D = diag psi0,

started from r = -log psi0 on the branch of perturbation theory.  K B (K_f on the real, K_g on the imaginary part) is self-adjoint in
the inner product Re <r, B r'>; Lanczos from the start error gives coefficients (al, be) from which lazynqs.spectral computes E(t).

The cosine networks without biases are exactly even in the spins, so only the configurations with the last spin up are kept: kernels
of 2^(N-1) x 2^(N-1) (8.6 GB each on 16 sites, written to disk).  They do not depend on the Hamiltonian, and all couplings run at
once.  For the products they are taken on the Walsh functions whose infinite-width rate is above `--cut` times the largest: an empirical
kernel couples two Walsh functions by about sqrt(omega_A omega_B / C), so the slower ones are not learned before t ~ 1 / cut.

    python compute/sign_problem/finite_width.py build --C 32 --seed 0        (and --seed 1; likewise for C = 128, 512)
        -> runs/sign_problem/kernels/ntk_even_N16_<kern>_C<C>_seed<seed>.npy (+ .json)
    python compute/sign_problem/finite_width.py run --C 32 --J 0.025 0.05 ... 0.5
        -> runs/sign_problem/finite_width/two_N16_th30_J<J>_<kern>_C<C>_seed0.npz (al, be, q0) and .json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.linalg import eigh_tridiagonal

from lazynqs.kernel import KernelSpec, kappa_table
from model import KERNEL, N_SITES, THETA, Even, Problem, local_branch, strings, tag, wht

RUNS = Path(__file__).resolve().parents[2] / 'runs' / 'sign_problem'


def kernel_file(a, C, seed):
    return Path(a.runs) / 'kernels' / f'ntk_even_N{a.N}_{a.kern}_C{C}_seed{seed}.npy'


def even_spins(N):
    return (1 - 2 * ((np.arange(1 << (N - 1))[:, None] >> np.arange(N)) & 1)).astype(np.int8)


def empirical(N, kern, C, seed, block=128, log=None, out=None):
    """The empirical NTK of the network `seed` on the configurations with the last spin up."""
    import jax
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_threefry_partitionable', True)
    from lazynqs.network import LCN, empirical_ntk
    net = LCN(N, C, KernelSpec.parse(kern))
    return empirical_ntk(net, net.init(jax.random.PRNGKey(seed)), even_spins(N), block=block, chunk=2048, log=log, out=out)


def build(a):
    t0 = time.time()
    f = kernel_file(a, a.C, a.seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    n = 1 << (a.N - 1)
    tmp = f.with_suffix('.part.npy')
    K = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float64, shape=(n, n))
    empirical(a.N, a.kern, a.C, a.seed, log=lambda s: print(s, f'[{time.time() - t0:.0f}s]', flush=True), out=K)
    kappa = kappa_table(a.N, KernelSpec.parse(a.kern), threads=4)
    x = np.arange(n)
    diff = norm = 0.0
    for i in range(0, n, 1024):
        Kinf = kappa[x[i:i + 1024, None] ^ x[None, :]]
        diff += float(np.sum((K[i:i + 1024] - Kinf)**2))
        norm += float(np.sum(Kinf**2))
    K.flush()
    del K
    tmp.replace(f)
    info = dict(C=a.C, seed=a.seed, N=a.N, kern=a.kern, frobenius_distance_inf=math.sqrt(diff / norm), seconds=time.time() - t0)
    f.with_suffix('.json').write_text(json.dumps(info))
    print('built', f, info, flush=True)


@nb.njit(parallel=True, cache=True)
def _apply(col, val_x, val_v, J, E0, U, out):
    """out = (H - E0) U for every column j, H_j = H_x + J_j V: col (n, k) neighbours, val_x and val_v their matrix elements."""
    n, m = U.shape
    for x in nb.prange(n):
        for j in range(m):
            out[x, j] = -E0[j] * U[x, j]
        for k in range(col.shape[1]):
            y = col[x, k]
            if y < 0:
                break
            a, v = val_x[x, k], val_v[x, k]
            for j in range(m):
                out[x, j] += (a + J[j] * v) * U[y, j]


class Flow:
    """The problems (N, theta, J in Js) on even functions, and Lanczos for K B."""

    def __init__(self, N, theta, Js):
        self.N, self.Js, even = N, np.array(Js, float), Even(N)
        n = self.n = even.n
        table = []
        for J in (0.0, 1.0):                                         # H is linear in J: H_x at J = 0, V from the difference
            table.append(even.hamiltonian(strings(N, math.radians(theta), J)).tocsr())
        Hx, V = table[0], (table[1] - table[0]).tocsr()
        pattern = (abs(Hx) + abs(V)).tocsr()
        pattern.sort_indices()
        k = int(np.diff(pattern.indptr).max())
        self.col = np.full((n, k), -1, dtype=np.int64)
        self.val_x, self.val_v = np.zeros((n, k), complex), np.zeros((n, k), complex)
        for x in range(n):
            c = pattern.indices[pattern.indptr[x]:pattern.indptr[x + 1]]
            self.col[x, :len(c)] = c
        rows = np.repeat(np.arange(n), k)
        flat = self.col.ravel()
        ok = flat >= 0
        for M, dst in ((Hx, self.val_x), (V, self.val_v)):
            dst.ravel()[ok] = np.asarray(M[rows[ok], flat[ok]]).ravel()
        psi, f0, E0 = [], [], []
        for J in Js:
            ev, p = Problem(N, theta, J).ground()
            p = p / np.linalg.norm(p)
            f0.append(local_branch(p, N)[0][:n])
            psi.append(p[:n])
            E0.append(ev[0])
        self.psi, self.f0, self.E0 = np.stack(psi, 1), np.stack(f0, 1), np.array(E0)
        self.born = 2 * np.abs(self.psi)**2                          # weight of x and of its flip
        self._out = np.empty_like(self.psi)

    def B(self, r):
        _apply(self.col, self.val_x, self.val_v, self.Js, self.E0, np.ascontiguousarray(self.psi * r), self._out)
        return self.psi.conj() * self._out

    @staticmethod
    def dot(a, b):
        return 2 * np.sum(a.real * b.real + a.imag * b.imag, axis=0)

    def no_constant(self, r):
        return r - np.sum(self.born * r, axis=0)

    def lanczos(self, kmul, steps, log, every=500):
        """kmul(X) = K_f Re X + i K_g Im X on the values at x < 2^(N-1), both flips counted."""
        t0 = time.time()
        e0 = self.no_constant(-self.f0)
        Be = self.B(e0)
        q0 = self.dot(e0, Be)
        Q, P = e0 / np.sqrt(q0), Be / np.sqrt(q0)
        Qp, b = np.zeros_like(Q), np.zeros(len(q0))
        al, be = [], []
        for k in range(steps):
            W = kmul(P)
            a = self.dot(P, W)
            W = self.no_constant(W - a * Q - b * Qp)
            BW = self.B(W)
            b = np.sqrt(self.dot(W, BW))
            Qp, Q, P = Q, W / b, BW / b
            al.append(a)
            be.append(b)
            if not np.all(np.isfinite(b)):
                raise FloatingPointError('Lanczos breakdown')
            if (k + 1) % every == 0 or k + 1 == steps:
                log(f'   Lanczos step {k + 1} [{time.time() - t0:.0f}s]')
        return np.array(al), np.array(be), q0


@nb.njit(parallel=True, cache=True)
def _walsh_rows(K, modes, out):
    """out[x, k] = sum_y K[x, y] chi_modes[k](y): the Walsh transform of every row, at the selected modes."""
    n = K.shape[1]
    for x in nb.prange(K.shape[0]):
        a = K[x].copy()
        h = 1
        while h < n:
            for i in range(0, n, 2 * h):
                for j in range(i, i + h):
                    u, v = a[j], a[j + h]
                    a[j], a[j + h] = u + v, u - v
            h *= 2
        for k in range(modes.size):
            out[x, k] = a[modes[k]]


@nb.njit(parallel=True, cache=True)
def _walsh_columns(a):
    """In-place Walsh transform of every column."""
    n, c = a.shape
    h = 1
    while h < n:
        for b in nb.prange(n // (2 * h)):
            for j in range(2 * h * b, 2 * h * b + h):
                for q in range(c):
                    u, v = a[j, q], a[j + h, q]
                    a[j, q], a[j + h, q] = u + v, u - v
        h *= 2


def selected_modes(N, kern, cut):
    """The even Walsh functions with rate above cut x the largest (without the constant), as subsets of the first N - 1 spins: on the
    configurations with the last spin up, the last spin only completes a subset to an even one."""
    rate = wht(kappa_table(N, KernelSpec.parse(kern), threads=4))
    S = np.arange(1 << (N - 1))
    parity = np.zeros(len(S), dtype=np.int64)
    for r in range(N - 1):
        parity ^= (S >> r) & 1
    even_rate = rate[S | (parity << (N - 1))]
    return np.flatnonzero((S > 0) & (even_rate > cut * even_rate[1:].max()))


def on_walsh(K, modes):
    """The kernel on the selected Walsh functions (orthonormal on the configurations with the last spin up)."""
    n = len(K)
    half = np.empty((n, len(modes)))
    _walsh_rows(K, modes, half)
    turned = np.ascontiguousarray(half.T)
    del half
    out = np.empty((len(modes), len(modes)))
    _walsh_rows(turned, modes, out)
    return (out + out.T) / (2 * n)


def product(Wf, Wg, modes, n):
    """X -> K X for a pair of kernels on the selected Walsh functions; every even function counts twice."""
    def kmul(X):
        m = X.shape[1]
        a = np.empty((n, 2 * m))
        a[:, :m], a[:, m:] = X.real, X.imag
        _walsh_columns(a)
        c = a[modes]
        a[:] = 0
        a[modes, :m], a[modes, m:] = Wf @ np.ascontiguousarray(c[:, :m]), Wg @ np.ascontiguousarray(c[:, m:])
        _walsh_columns(a)
        a *= 2.0 / n
        return a[:, :m] + 1j * a[:, m:]
    return kmul


def run(a):
    t0 = time.time()
    log = lambda s: print(f'[C={a.C}] {s} [{time.time() - t0:.0f}s]', flush=True)
    flow = Flow(a.N, a.theta, a.J)
    log(f'{len(a.J)} couplings set up')
    modes = selected_modes(a.N, a.kern, a.cut)
    Wf, Wg = (on_walsh(np.load(kernel_file(a, a.C, s), mmap_mode='r'), modes) for s in (a.seed, a.seed + 1))
    log(f'kernels on {len(modes)} Walsh functions')
    al, be, q0 = flow.lanczos(product(Wf, Wg, modes, flow.n), a.steps, log)
    out = Path(a.runs) / 'finite_width'
    out.mkdir(parents=True, exist_ok=True)
    for j, J in enumerate(a.J):
        name = f'{tag(a.N, a.theta, J, a.kern)}_C{a.C}_seed{a.seed}'
        np.savez(out / f'{name}.npz', al=al[:, j], be=be[:, j], q0=q0[j])
        top = eigh_tridiagonal(al[:, j], be[:-1, j], select='i', select_range=(len(al) - 1,) * 2)[0][0]
        info = [json.loads(kernel_file(a, a.C, s).with_suffix('.json').read_text()) for s in (a.seed, a.seed + 1)]
        (out / f'{name}.json').write_text(json.dumps(dict(N=a.N, theta=a.theta, J=J, kern=a.kern, C=a.C, seeds=[a.seed, a.seed + 1],
                                                          q0=float(q0[j]), steps=a.steps, cut=a.cut, modes=len(modes), om_max=float(top),
                                                          E0=float(flow.E0[j]), kernels=info), indent=1))
    log('done')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('build', help='the empirical NTK of one network at initialisation')
    s.add_argument('--C', type=int, required=True, help='width (channels per site)')
    s.add_argument('--seed', type=int, required=True)
    s = sub.add_parser('run', help='Lanczos coefficients of the frozen-kernel flow for every coupling')
    s.add_argument('--C', type=int, required=True)
    s.add_argument('--J', type=float, nargs='+', required=True)
    s.add_argument('--theta', type=float, default=THETA, help='angle phi of the second-neighbour easy axis, in degrees')
    s.add_argument('--seed', type=int, default=0, help='seed of the amplitude network; the phase network has seed + 1')
    s.add_argument('--steps', type=int, default=5000)
    s.add_argument('--cut', type=float, default=1e-11, help='smallest infinite-width Walsh rate kept, relative to the largest')
    for s in sub.choices.values():
        s.add_argument('--N', type=int, default=N_SITES)
        s.add_argument('--kern', default=KERNEL)
        s.add_argument('--runs', default=str(RUNS), help='output folder (default runs/sign_problem)')
    a = ap.parse_args()
    {'build': build, 'run': run}[a.cmd](a)


if __name__ == '__main__':
    main()
