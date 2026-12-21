"""Matrix-free linearised frozen flow of an infinite-width LCN NTK on large open chains (CPU, numba).

Same definitions as the dense code (kernel table kappa[z], VMC metric B = D (H - E0) D, start e0 = -log psi*,
E_lin(t) = <e0, exp(-4 t K B / omega_max) e0>_B / N), but nothing is stored densely:

    K v = W (khat * (W v))                  fast Walsh-Hadamard transforms (lazynqs.walsh)
    B v = psi* . ((H - E0) (psi* . v))      matrix-free Hamiltonian

K B is self-adjoint in the B inner product <a, b>_B = a^T B b.  The Lanczos recursion for K B in this inner product,
started from e0, gives the tridiagonal coefficients (alpha, beta); the curve follows from them by Gauss quadrature
(lazynqs.spectral).  Two projections at every step keep the recursion stable:

  * the psi*^2-weighted mean is removed: the uniform shift of f is the null direction of B (zero B norm), and its
    coefficient would otherwise grow like the Lanczos polynomials at omega = 0 and destroy B w by rounding;
  * the vector is projected on the sector symmetric under site reflection and global spin flip, in which H, K and the
    start live (components outside it grow from rounding).

Models as in lazynqs.models: tfim on all 2^N configurations (parameter J), xxz in the Sz = 0 sector (parameter lam).
Output per run: <out>/<problem>/<kernel>[.T<log10 tmax>].json (summary) and .npz (al, be: Lanczos coefficients; El, tl: the
curve), with problem = tfim_N22op_J1 or xxz_N22op_lam0.5.
"""
import dataclasses
import json
import time
from pathlib import Path

import numba as nb
import numpy as np
import scipy.sparse.linalg as sla
from scipy.linalg import eigh_tridiagonal

from . import spectral
from .kernel import KernelSpec, kappa_table
from .models import problem_tag
from .walsh import kernel_eigenvalues, kmul_full, kmul_sector

STAGES = (500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000, 48000, 64000, 96000, 128000)


# ---------------------------------------------------------------- matrix-free operators
@nb.njit(parallel=True, cache=True)
def count_antiparallel(states, N, closed):
    """Number of antiparallel nearest-neighbour bonds of each configuration."""
    out = np.empty(states.size, np.int8)
    for a in nb.prange(states.size):
        x = states[a]
        c = 0
        for i in range(N - 1):
            c += ((x >> i) ^ (x >> (i + 1))) & 1
        if closed:
            c += ((x >> (N - 1)) ^ x) & 1
        out[a] = c
    return out


@nb.njit(parallel=True, cache=True)
def h_tfim(t, diag, N, out):
    """out = H t for the TFIM: diagonal `diag`, minus the sum over single spin flips."""
    for x in nb.prange(t.size):
        s = diag[x] * t[x]
        for i in range(N):
            s -= t[x ^ (1 << i)]
        out[x] = s


@nb.njit(parallel=True, cache=True)
def h_xxz(t, diag, states, index_of, N, closed, out):
    """out = H t for the XXZ chain in the Sz = 0 sector: diagonal `diag`, -1/2 for the exchange of each antiparallel bond."""
    for a in nb.prange(states.size):
        x = states[a]
        s = diag[a] * t[a]
        for i in range(N - 1):
            if ((x >> i) ^ (x >> (i + 1))) & 1:
                s -= 0.5 * t[index_of[x ^ (3 << i)]]
        if closed and (((x >> (N - 1)) ^ x) & 1):
            s -= 0.5 * t[index_of[x ^ (1 | (1 << (N - 1)))]]
        out[a] = s


@nb.njit(parallel=True, cache=True)
def reflect_index(states, index_of, N):
    """Position in `states` of the site-reflected image of each configuration (index_of empty: all 2^N configurations)."""
    out = np.empty(states.size, np.int64)
    for a in nb.prange(states.size):
        x = states[a]
        y = 0
        for i in range(N):
            y |= ((x >> i) & 1) << (N - 1 - i)
        out[a] = y if index_of.size == 0 else index_of[y]
    return out


@nb.njit(parallel=True, cache=True)
def symmetrise(v, reflected, tmp):
    """Projection on the sector symmetric under site reflection (index map `reflected`) and global flip (index reversal)."""
    n = v.size
    for a in nb.prange(n):
        tmp[a] = 0.25 * (v[a] + v[n - 1 - a] + v[reflected[a]] + v[n - 1 - reflected[a]])
    for a in nb.prange(n):
        v[a] = tmp[a]


@nb.njit(parallel=True, cache=True)
def remove_null(w, psi):
    """Remove the psi^2-weighted mean of w (the null direction of B)."""
    s = 0.0
    for i in nb.prange(w.size):
        s += psi[i] * psi[i] * w[i]
    for i in nb.prange(w.size):
        w[i] -= s


@nb.njit(parallel=True, cache=True)
def _multiply(a, b, out):
    for i in nb.prange(a.size):
        out[i] = a[i] * b[i]


@nb.njit(parallel=True, cache=True)
def _axpy(y, x, a):
    for i in nb.prange(y.size):
        y[i] += a * x[i]


@nb.njit(parallel=True, cache=True)
def _lanczos_update(w, q, q_prev, a, b):
    for i in nb.prange(w.size):
        w[i] -= a * q[i] + b * q_prev[i]


# ---------------------------------------------------------------- problem
class Problem:
    """Open chain of N sites: basis, matrix-free H, ground state and the operators B and K of the linearised flow."""

    def __init__(self, model, N, bc='op'):
        assert bc == 'op', 'only open chains (the symmetry projection has no translations)'
        self.model, self.N, self.bc = model, N, bc
        closed = bc == 'pp'
        k = np.arange(1 << N, dtype=np.int64)
        if model == 'tfim':
            self.states = k
            self.index_of = np.zeros(0, np.int32)
        else:
            popcount = np.zeros(1 << N, np.int8)
            for t in range(N):
                popcount += ((k >> t) & 1).astype(np.int8)
            self.states = k[popcount == N // 2]
            del popcount
            self.index_of = np.full(1 << N, -1, np.int32)
            self.index_of[self.states] = np.arange(self.states.size, dtype=np.int32)
        del k
        self.n = self.states.size
        self.nbonds = N - 1 + (1 if closed else 0)
        self.zz = self.nbonds - 2.0 * count_antiparallel(self.states, N, closed)      # sum over bonds of s_i s_j
        self.reflected = reflect_index(self.states, self.index_of, N)
        self.tmp = np.empty(self.n)
        self.tmp2 = np.empty(self.n)
        self.work = None if model == 'tfim' else np.empty(1 << N)
        self.force_lanczos = False      # use the two-pass Lanczos ground-state solver at any size (for tests)

    def set_par(self, par):
        """Set the coupling: J for the tfim, lam for the xxz chain."""
        self.par = par
        self.diag = (-par * self.zz) if self.model == 'tfim' else ((2 * par - 1) / 4 * self.zz)

    def H(self, t, out):
        if self.model == 'tfim':
            h_tfim(t, self.diag, self.N, out)
        else:
            h_xxz(t, self.diag, self.states, self.index_of, self.N, self.bc == 'pp', out)

    def ground_lanczos(self, m=300, tol=1e-10, cycles=12, log=print):
        """Lowest eigenvector by restarted two-pass Lanczos (5 vectors of memory): pass 1 keeps only the tridiagonal
        coefficients, pass 2 regenerates the same Lanczos vectors and accumulates the lowest Ritz vector."""
        n = self.n
        v = np.full(n, 1 / np.sqrt(n))
        q = np.empty(n)
        q_prev = np.empty(n)
        w = np.empty(n)
        x = np.empty(n)
        for cycle in range(cycles):
            al, be = [], []
            q[:] = v
            q_prev[:] = 0
            b = 0.0
            for j in range(m):
                self.H(q, w)
                a = float(q @ w)
                _lanczos_update(w, q, q_prev, a, b)
                al.append(a)
                b = float(np.linalg.norm(w))
                be.append(b)
                if b < 1e-13:
                    break
                q_prev, q = q, q_prev
                np.multiply(w, 1 / b, out=q)
            k = len(al)
            th, Y = eigh_tridiagonal(np.array(al), np.array(be[:k - 1]))
            y = Y[:, 0]
            resid = abs(be[k - 1] * y[-1])
            q[:] = v
            q_prev[:] = 0
            b = 0.0
            np.multiply(v, y[0], out=x)
            for j in range(k - 1):
                self.H(q, w)
                _lanczos_update(w, q, q_prev, al[j], b)
                b = be[j]
                q_prev, q = q, q_prev
                np.multiply(w, 1 / b, out=q)
                _axpy(x, q, y[j + 1])
            np.abs(x, out=x)
            symmetrise(x, self.reflected, self.tmp)
            x /= np.linalg.norm(x)
            v, x = x, v
            log(f'   ground state Lanczos cycle {cycle + 1}: E0 {th[0]:.12f}, residual estimate {resid:.1e}')
            if resid < tol * max(1.0, abs(th[0])):
                break
        return v

    def ground(self, maxit=4000, log=print):
        """Ground state psi* > 0 (stored as self.psi, with self.E0), every amplitude to relative accuracy.

        ARPACK (or the two-pass Lanczos above when ARPACK's n * ncv work array would pass the 32-bit limit, N >= 27) gives
        the eigenvector; it is then polished by power iteration with c - H, a sum of positive terms only, because the
        amplitudes span many decades and log psi* is the target."""
        n = self.n
        out = np.empty(n)

        def matvec(x):
            self.H(np.ascontiguousarray(x, dtype=float).ravel(), out)
            return out.copy()

        if n * 24 < 2**31 and not self.force_lanczos:
            _, V = sla.eigsh(sla.LinearOperator((n, n), matvec=matvec, dtype=float), k=1, which='SA', v0=np.ones(n), tol=1e-12, ncv=24)
            v0 = V[:, 0]
            del V
        else:
            v0 = self.ground_lanczos(log=log)
        v = np.maximum(np.abs(v0), 1e-300)
        del v0
        symmetrise(v, self.reflected, self.tmp)
        c = float(self.diag.max())
        change = np.inf
        v2 = np.empty(n)
        for it in range(maxit):
            self.H(v, v2)
            v2 *= -1
            v2 += c * v
            v2 /= np.linalg.norm(v2)
            if it % 50 == 49:
                change = float(np.max(np.abs(v2 / v - 1)))
                if change < 1e-11:
                    v, v2 = v2, v
                    break
            v, v2 = v2, v
        symmetrise(v, self.reflected, self.tmp)
        v /= np.linalg.norm(v)
        self.H(v, v2)
        E0 = float(v @ v2)
        res = float(np.linalg.norm(v2 - E0 * v))
        assert v.min() > 0 and change < 1e-6, f'ground state polish failed ({change:.1e})'
        self.psi, self.E0 = v, E0
        return dict(E0=E0, res=res, polish_its=it + 1, polish_change=change, amp_range=float(v.min() / v.max()))

    def B(self, v, out):
        """out = B v = psi* . ((H - E0)(psi* . v))."""
        _multiply(self.psi, v, self.tmp)
        self.H(self.tmp, self.tmp2)
        _axpy(self.tmp2, self.tmp, -self.E0)
        _multiply(self.psi, self.tmp2, out)

    def K(self, p, khat, out):
        """out = K p with the kernel eigenvalues khat."""
        if self.model == 'tfim':
            if self.work is None:
                self.work = np.empty(self.n)
            kmul_full(p, khat, self.work, out)
        else:
            kmul_sector(p, khat, self.states, self.work, out)


# ---------------------------------------------------------------- Lanczos in the B inner product
def lanczos_run(P, khat, kmax, log=print, stages=STAGES, tol_beta=2.5e-2, tol_fit=1e-3, tol_E=1e-3, stage_callback=None, tmax=1e6):
    """Lanczos recursion for K B started from e0 = -log psi*, for a Problem P with its ground state set.

    At the step numbers in `stages` the curve is evaluated; the recursion stops when, between two successive stages, E_lin on
    tau * omega_max <= tmax changed by less than tol_E (relative), the window slopes on [1e2, 1e4] and [1e3, 1e5] by less than
    tol_fit and the grid beta by less than tol_beta (the grid beta is a 41-point fit to the step-like quadrature distribution and
    wobbles by ~1e-2 with k; E_lin and its slopes are the converged quantities).  stage_callback(meta, arrays) receives every
    stage result.  Returns (meta, arrays) with arrays = dict(al, be, El, tl)."""
    N, n = P.N, P.n
    taus = spectral.time_grid(tmax)
    q = -np.log(P.psi)
    remove_null(q, P.psi)
    p = np.empty(n)
    P.B(q, p)
    q0 = float(q @ p)
    norm = np.sqrt(q0)
    q /= norm
    p /= norm
    q_prev = np.zeros(n)
    w = np.empty(n)
    Bw = np.empty(n)
    al, be = [], []
    b_prev = 0.0
    previous = None
    convergence = None
    t0 = time.time()
    for j in range(kmax):
        P.K(p, khat, w)
        a = float(p @ w)
        _lanczos_update(w, q, q_prev, a, b_prev)
        symmetrise(w, P.reflected, P.tmp)
        remove_null(w, P.psi)
        P.B(w, Bw)
        b2 = float(w @ Bw)
        al.append(a)
        if not b2 > 1e-28 * max(1.0, a * a):
            be.append(0.0)
            log(f'   Krylov space exhausted at k={j + 1}')
            break
        b = np.sqrt(b2)
        be.append(b)
        q_prev, q = q, q_prev
        np.multiply(w, 1 / b, out=q)
        np.multiply(Bw, 1 / b, out=p)
        b_prev = b
        if (j + 1) in stages or j + 1 == kmax:
            meta, El = spectral.analyse_coefficients(al, be, q0, N, taus)
            fits = meta['fits']
            if previous is not None:
                ok = (taus <= tmax) & (previous[1] > 1e-10 * previous[1][0])
                with np.errstate(divide='ignore', invalid='ignore'):      # (zeros of the curve at late times lie outside `ok`)
                    dE = float(np.max(np.abs(El / previous[1] - 1)[ok]))
                dbeta = abs(meta['beta'] - previous[0]['beta'])
                dfit = max(abs(fits[key] - previous[0]['fits'][key]) for key in ('100-10000', '1000-100000'))
                convergence = dict(k=j + 1, d_beta=dbeta, d_bE=dfit, d_E=dE)
                log(f"   k={j + 1}: beta {meta['beta']:.4f}, b_E[1e2-1e4] {fits['100-10000']:.4f}, [1e3-1e5] {fits['1000-100000']:.4f}; "
                    f"change since last stage: beta {dbeta:.1e}, b_E {dfit:.1e}, E_lin {dE:.1e} [{time.time() - t0:.0f}s]")
                if dbeta < tol_beta and dfit < tol_fit and dE < tol_E:
                    break
            else:
                log(f"   k={j + 1}: beta {meta['beta']:.4f}, b_E[1e2-1e4] {fits['100-10000']:.4f} [{time.time() - t0:.0f}s]")
            previous = (meta, El)
            if stage_callback is not None:
                stage_callback(dict(meta, k_lanczos=j + 1, convergence=convergence, lanczos_seconds=time.time() - t0),
                               dict(al=np.array(al), be=np.array(be), El=El, tl=taus))
    meta, El = spectral.analyse_coefficients(al, be, q0, N, taus)
    meta.update(k_lanczos=len(al), convergence=convergence, lanczos_seconds=time.time() - t0, tmax=tmax)
    return meta, dict(al=np.array(al), be=np.array(be), El=El, tl=taus)


def run(model, N, pars, kernels, out_dir, kmax=8000, threads=4, tmax=1e6, bc='op', log=print):
    """Run all (parameter, kernel) combinations that have no result file yet and write <out_dir>/<problem>/<kernel>.json/.npz.
    Runs with more than 3e6 configurations or a long horizon also write <kernel>.partial.json/.npz after every stage."""
    nb.set_num_threads(threads)
    out_dir = Path(out_dir)
    t0 = time.time()
    suffix = spectral.horizon_suffix(tmax)
    todo = [(par, kn) for par in pars for kn in kernels if not (out_dir / problem_tag(model, N, par, bc) / f'{kn}{suffix}.json').exists()]
    if not todo:
        log(f'nothing to do for {model} N{N}{bc}')
        return
    P = Problem(model, N, bc)
    log(f'{model} N={N}{bc}: {P.n} states [{time.time() - t0:.0f}s]')
    grounds = {}
    for par in sorted({t[0] for t in todo}, key=pars.index):
        P.set_par(par)
        g = P.ground(log=log)
        grounds[par] = (P.psi.copy(), g)
        log(f'{problem_tag(model, N, par, bc)}: E0/N {g["E0"] / N:.10f}, residual {g["res"]:.1e}, polish {g["polish_its"]} its ({g["polish_change"]:.0e}), '
            f'min/max amplitude {g["amp_range"]:.1e} [{time.time() - t0:.0f}s]')
    for kn in kernels:
        if not any(t[1] == kn for t in todo):
            continue
        spec = KernelSpec.parse(kn)
        t1 = time.time()
        khat = kernel_eigenvalues(kappa_table(N, spec, bc, threads=threads))
        log(f'{kn}: kernel table and transform [{time.time() - t1:.0f}s], khat min {khat.min():.1e} max {khat.max():.3e}')
        for par in pars:
            if (par, kn) not in todo:
                continue
            tag = problem_tag(model, N, par, bc)
            folder = out_dir / tag
            folder.mkdir(parents=True, exist_ok=True)
            P.set_par(par)
            P.psi, g = grounds[par]
            P.E0 = g['E0']
            t1 = time.time()
            log(f'{tag} {kn}:')
            common = dict(name=kn, problem=tag, N=N, bc=bc, model=model, par=par, states=int(P.n), ground=g, method='lanczos', **dataclasses.asdict(spec))

            def save_partial(meta, arrays):
                np.savez(folder / f'{kn}{suffix}.partial.npz', **arrays)
                (folder / f'{kn}{suffix}.partial.json').write_text(json.dumps(dict(meta, partial=True, **common), indent=1))

            meta, arrays = lanczos_run(P, khat, kmax, log, stage_callback=save_partial if (P.n > 3e6 or tmax > 1e6) else None, tmax=tmax)
            meta.update(seconds=time.time() - t1, **common)
            np.savez(folder / f'{kn}{suffix}.npz', **arrays)
            (folder / f'{kn}{suffix}.json').write_text(json.dumps(meta, indent=1))
            for leftover in (folder / f'{kn}{suffix}.partial.npz', folder / f'{kn}{suffix}.partial.json'):
                leftover.unlink(missing_ok=True)
            fits = meta['fits']
            log(f"{tag} {kn}: beta {meta['beta']:.3f} (mode {meta['beta_mode']:.3f}), b_E[1e2-1e4] {fits['100-10000']:.3f}, [1e3-1e5] {fits['1000-100000']:.3f}, "
                f"k {meta['k_lanczos']} [{time.time() - t1:.0f}s]")
    log(f'DONE {model} N{N}{bc} [{time.time() - t0:.0f}s]')
