"""GPU version (JAX, float64) of lazynqs.lanczos: linearised frozen flow of the infinite-width ReLU LCN NTK on open chains.

Everything lives in the full 2^N configuration space as flat arrays (bit r of the index = site r), and every operator is a
few passes over the array:

    K v = W (khat * (W v))                  fast Walsh-Hadamard transform, 3 bits per pass
    tfim:  H t = -J zz t - sum_i t[flip i]
    xxz:   H t = (2 lam - 1)/4 zz t - 1/2 sum_{antiparallel bonds} t[swap]      (Sz = 0 sector embedded, psi = 0 outside)
    B v = psi* . ((H - E0)(psi* . v))

Lanczos for K B in the B inner product started from -log psi*, as in lazynqs.lanczos: at every step the vector is
symmetrised (reflection, global flip), its psi*^2-weighted mean is removed and, for the xxz chain, the components outside
the sector are set to zero.  Ground state: restarted two-pass Lanczos and the positivity-preserving power-iteration
polish, all on the GPU.  Output files as lazynqs.lanczos (method 'lanczos-gpu').

This module does not use numba (not installed on the GPU nodes): the quadrature uses LAPACK there.
Memory: N = 28 runs on a 48 GB card (N = 27 on 24 GB); N = 29 ran out of memory on 48 GB in the Lanczos step.
"""
import dataclasses
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh_tridiagonal

from . import spectral
from .kernel import KernelSpec, filter_matrix, layer_variances
from .models import problem_tag

jax.config.update('jax_enable_x64', True)

STAGES = (500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000)


# ---------------------------------------------------------------- kernel table
def _phi_relu(S, q):
    rho = jnp.clip(S / q, -1, 1)
    rho = jnp.where(rho > 1 - 1e-13, 1.0, jnp.where(rho < -1 + 1e-13, -1.0, rho))
    th = jnp.arccos(rho)
    return q / (2 * jnp.pi) * (jnp.sqrt(1 - rho**2) + (jnp.pi - th) * rho), (jnp.pi - th) / (2 * jnp.pi)


def kappa_table(N, spec):
    """kappa[z] over the 2^N patterns on the device (the recursion of lazynqs.kernel, ReLU only), in chunks of 2^19."""
    assert spec.act == 'relu' and spec.form in ('poly', 'exp'), 'the GPU kernel table is implemented for ReLU with a poly or exp filter'
    lam = jnp.asarray(filter_matrix(N, spec.form, spec.s, 'op', spec.cut))
    sw2, sb2 = spec.sw2, spec.sb2
    qs = layer_variances(spec)
    chunk_bits = min(N, 19)

    @jax.jit
    def work(start):
        k = start + jnp.arange(1 << chunk_bits, dtype=jnp.int64)
        z = 1.0 - 2.0 * ((k[:, None] >> jnp.arange(N)[None, :]) & 1)
        S = sw2 * (z @ lam.T) + sb2
        Th = S
        for l in range(1, spec.depth):
            P, dP = _phi_relu(S, qs[l - 1])
            T = P + dP * Th
            S = sw2 * (P @ lam.T) + sb2
            Th = sw2 * (T @ lam.T) + sb2
        P, dP = _phi_relu(S, qs[-1])
        return (P + dP * Th).mean(1)

    return jnp.concatenate([work(jnp.int64(start)) for start in range(0, 1 << N, 1 << chunk_bits)])


# ---------------------------------------------------------------- passes over the 2^N array
def _split(x, i, g):
    """The 2^g slices of x with fixed values of bits i .. i+g-1."""
    y = x.reshape(-1, 1 << g, 1 << i)
    return [y[:, k, :] for k in range(1 << g)]


def _join(slices):
    return jnp.stack(slices, axis=1).reshape(-1)


def fwht(x, N):
    """Unnormalised Walsh-Hadamard transform, three bits per pass over the array."""
    i = 0
    while i < N:
        g = min(3, N - i)
        s = _split(x, i, g)
        for b in range(g):
            h = 1 << b
            t = list(s)
            for k in range(1 << g):
                if not k & h:
                    t[k] = s[k] + s[k | h]
                    t[k | h] = s[k] - s[k | h]
            s = t
        x = _join(s)
        i += g
    return x


def flipsum(x, N):
    """sum_i x[index XOR (1 << i)]: the sum over single spin flips."""
    out = None
    i = 0
    while i < N:
        g = min(3, N - i)
        s = _split(x, i, g)
        y = _join([sum(s[k ^ (1 << b)] for b in range(g)) for k in range(1 << g)])
        out = y if out is None else out + y
        i += g
    return out


def swapsum(x, N):
    """Sum over the bonds (i, i+1) with antiparallel bits of x[index with the two bits exchanged]."""
    out = None
    i = 0
    while i < N - 1:
        g = min(4, N - i)
        s = _split(x, i, g)
        t = []
        for k in range(1 << g):
            terms = [s[k ^ (3 << j)] for j in range(g - 1) if ((k >> j) ^ (k >> (j + 1))) & 1]
            t.append(sum(terms) if terms else jnp.zeros_like(s[0]))
        y = _join(t)
        out = y if out is None else out + y
        i += g - 1
    return out


def reflect_index(N):
    """Bit-reversed index (site reflection) as a device array.  A gather with it replaces a rank-N transpose, whose XLA
    compilation takes minutes at N = 24 and exhausts the host memory at N = 26."""
    k = jnp.arange(1 << N, dtype=jnp.int32)
    r = jnp.zeros(1 << N, dtype=jnp.int32)
    for i in range(N):
        r = r | (((k >> i) & 1) << (N - 1 - i))
    return r


# ---------------------------------------------------------------- problem
class Problem:
    """Open chain of N sites in the full 2^N space: jitted H, projections, ground state and the Lanczos step."""

    def __init__(self, model, N):
        self.model, self.N = model, N
        n = 1 << N
        k = jnp.arange(n, dtype=jnp.int64)
        anti = jax.lax.population_count((k ^ (k >> 1)) & ((1 << (N - 1)) - 1))
        self.zz = (N - 1 - 2 * anti).astype(jnp.int8)                                   # sum over bonds of s_i s_j
        self.mask = None if model == 'tfim' else (jax.lax.population_count(k) == N // 2)
        del k, anti
        tfim = model == 'tfim'
        self.reflected = jax.jit(lambda: reflect_index(N))()

        def H(t, zz, c):                                                              # c = -J (tfim) or (2 lam - 1)/4 (xxz)
            return c * zz * t - (flipsum(t, N) if tfim else 0.5 * swapsum(t, N))

        def symmetrise(w, reflected):
            w = 0.5 * (w + w[::-1])
            return 0.5 * (w + w[reflected])

        def project(w, psi, mask):                                                    # remove the psi^2-weighted mean; zero outside the sector
            w = w - jnp.vdot(psi * psi, w)
            return w if mask is None else jnp.where(mask, w, 0.0)

        def B(v, psi, zz, c, E0):
            t = psi * v
            return psi * (H(t, zz, c) - E0 * t)

        def ground_step(q, q_prev, b, zz, c):                                         # pass 1 of the ground-state Lanczos
            w = H(q, zz, c)
            a = jnp.vdot(q, w)
            w = w - a * q - b * q_prev
            bn = jnp.linalg.norm(w)
            return w / bn, a, bn

        def ground_step2(q, q_prev, a, b, bn, x, y, zz, c):                           # pass 2: regenerate the vectors, accumulate the Ritz vector
            w = H(q, zz, c) - a * q - b * q_prev
            qn = w / bn
            return qn, x + y * qn

        def polish(v, zz, c, cmax, mask):
            v2 = cmax * v - H(v, zz, c)
            v2 = v2 / jnp.linalg.norm(v2)
            r = jnp.abs(v2 / jnp.where(v > 0, v, 1.0) - 1)
            return v2, jnp.max(r if mask is None else jnp.where(mask, r, 0.0))

        def step(q, q_prev, p, b_prev, khat, psi, zz, c, E0, mask, reflected):       # one Lanczos step for K B in the B inner product
            w = fwht(khat * fwht(p, N), N)
            a = jnp.vdot(p, w)
            w = w - a * q - b_prev * q_prev
            w = project(symmetrise(w, reflected), psi, mask)
            Bw = B(w, psi, zz, c, E0)
            b = jnp.sqrt(jnp.vdot(w, Bw))
            return w / b, Bw / b, a, b

        self.H = jax.jit(H)
        self.symmetrise = jax.jit(symmetrise)
        self.project = jax.jit(project)
        self.B = jax.jit(B)
        self.ground_step = jax.jit(ground_step)
        self.ground_step2 = jax.jit(ground_step2)
        self.polish = jax.jit(polish)
        self.step = jax.jit(step)
        self.fwht = jax.jit(lambda x: fwht(x, N))

    def coefficient(self, par):
        """Coefficient of the diagonal term zz: -J (tfim) or (2 lam - 1)/4 (xxz)."""
        return -par if self.model == 'tfim' else (2 * par - 1) / 4

    def ground(self, par, log=print, m=300, tol=1e-10, cycles=10):
        """Ground state psi* (device array, zero outside the sector) and a dict with E0 and diagnostics."""
        N, zz, mask = self.N, self.zz, self.mask
        c = self.coefficient(par)
        t0 = time.time()
        v = jnp.ones(1 << N) if mask is None else mask.astype(jnp.float64)
        v = v / jnp.linalg.norm(v)
        for cycle in range(cycles):
            al, be = [], []
            q = v
            q_prev = jnp.zeros_like(v)
            b = 0.0
            for j in range(m):
                qn, a, bn = self.ground_step(q, q_prev, b, zz, c)
                al.append(float(a))
                be.append(float(bn))
                q_prev, q, b = q, qn, be[-1]
                if be[-1] < 1e-13:
                    break
            del qn
            k = len(al)
            th, Y = eigh_tridiagonal(np.array(al), np.array(be[:k - 1]))
            y = Y[:, 0]
            resid = abs(be[k - 1] * y[-1])
            q = v
            q_prev = jnp.zeros_like(v)
            b = 0.0
            x = y[0] * v
            for j in range(k - 1):
                qn, x = self.ground_step2(q, q_prev, al[j], b, be[j], x, y[j + 1], zz, c)
                q_prev, q, b = q, qn, be[j]
            del qn, q, q_prev
            v = self.symmetrise(jnp.abs(x), self.reflected)
            del x
            v = v / jnp.linalg.norm(v)
            log(f'   ground state Lanczos cycle {cycle + 1}: E0 {th[0]:.12f}, residual estimate {resid:.1e} [{time.time() - t0:.0f}s]')
            if resid < tol * max(1.0, abs(th[0])):
                break
        cmax = float(jnp.max(c * zz))
        change = np.inf
        for it in range(1000):
            v, r = self.polish(v, zz, c, cmax, mask)
            if it % 50 == 49:
                change = float(r)
                if change < 1e-11:
                    break
        v = self.symmetrise(v, self.reflected)
        v = v / jnp.linalg.norm(v)
        Hv = self.H(v, zz, c)
        E0 = float(jnp.vdot(v, Hv))
        res = float(jnp.linalg.norm(Hv - E0 * v))
        del Hv
        vmin = float(jnp.min(v) if mask is None else jnp.min(jnp.where(mask, v, 1.0)))
        assert vmin > 0 and change < 1e-6, f'ground state polish failed ({change:.1e}, min {vmin:.1e})'
        return v, dict(E0=E0, res=res, polish_its=it + 1, polish_change=change, amp_range=vmin / float(jnp.max(v)), seconds=time.time() - t0)


# ---------------------------------------------------------------- Lanczos in the B inner product
def lanczos_run(P, khat, psi, par, E0, kmax, log=print, tmax=1e6, stage_callback=None, stages=STAGES, tol_fit=1e-3, tol_E=1e-3):
    """Lanczos recursion for K B started from -log psi* (see lazynqs.lanczos.lanczos_run; here the stopping rule uses
    E_lin and the window slopes only).  Returns (meta, arrays) with arrays = dict(al, be, El, tl)."""
    N = P.N
    taus = spectral.time_grid(tmax)
    zz, mask = P.zz, P.mask
    c = P.coefficient(par)
    q = -jnp.log(jnp.where(psi > 0, psi, 1.0))
    q = P.project(q, psi, mask)
    p = P.B(q, psi, zz, c, E0)
    q0 = float(jnp.vdot(q, p))
    norm = math.sqrt(q0)
    q = q / norm
    p = p / norm
    q_prev = jnp.zeros_like(q)
    al, be = [], []
    b_prev = 0.0
    previous = None
    convergence = None
    t0 = time.time()
    for j in range(kmax):
        # (the full symmetrisation inside every step is essential: components odd under reflection grow ~4x per step otherwise)
        qn, pn, a, b = P.step(q, q_prev, p, b_prev, khat, psi, zz, c, E0, mask, P.reflected)
        a = float(a)
        b = float(b)
        al.append(a)
        if not b * b > 1e-28 * max(1.0, a * a):
            be.append(0.0)
            log(f'   Krylov space exhausted at k={j + 1}')
            break
        be.append(b)
        q_prev, q, p, b_prev = q, qn, pn, b
        del qn, pn
        if j + 1 == 20:
            jax.block_until_ready(q)
            t20 = time.time()
        if j + 1 == 120:
            jax.block_until_ready(q)
            log(f'   {(time.time() - t20) * 10:.1f} ms per Lanczos step')
        if (j + 1) in stages or j + 1 == kmax:
            meta, El = spectral.analyse_coefficients(al, be, q0, N, taus, driver='lapack')
            fits = meta['fits']
            if previous is not None:
                ok = (taus <= tmax) & (previous[1] > 1e-10 * previous[1][0])
                with np.errstate(divide='ignore', invalid='ignore'):      # (zeros of the curve at late times lie outside `ok`)
                    dE = float(np.max(np.abs(El / previous[1] - 1)[ok]))
                dfit = max(abs(fits[key] - previous[0]['fits'][key]) for key in ('100-10000', '1000-100000'))
                convergence = dict(k=j + 1, d_bE=dfit, d_E=dE)
                log(f"   k={j + 1}: beta {meta['beta_floor']:.4f}, b_E[1e2-1e4] {fits['100-10000']:.4f}, [1e3-1e5] {fits['1000-100000']:.4f}; "
                    f"change since last stage: b_E {dfit:.1e}, E_lin {dE:.1e} [{time.time() - t0:.0f}s]")
                if dfit < tol_fit and dE < tol_E:
                    break
            else:
                log(f"   k={j + 1}: beta {meta['beta_floor']:.4f}, b_E[1e2-1e4] {fits['100-10000']:.4f} [{time.time() - t0:.0f}s]")
            previous = (meta, El)
            if stage_callback is not None:
                stage_callback(dict(meta, k_lanczos=j + 1, convergence=convergence, lanczos_seconds=time.time() - t0),
                               dict(al=np.array(al), be=np.array(be), El=El, tl=taus))
    meta, El = spectral.analyse_coefficients(al, be, q0, N, taus, driver='lapack')
    meta.update(k_lanczos=len(al), convergence=convergence, lanczos_seconds=time.time() - t0, tmax=tmax, ms_per_step=(time.time() - t0) / len(al) * 1e3)
    return meta, dict(al=np.array(al), be=np.array(be), El=El, tl=taus)


def run(model, N, pars, kernels, out_dir, kmax=8000, tmax=1e6, log=print):
    """Run all (parameter, kernel) combinations that have no result file yet and write <out_dir>/<problem>/<kernel>.json/.npz
    (and <kernel>.partial.json/.npz after every stage of a run in progress)."""
    out_dir = Path(out_dir)
    t0 = time.time()
    suffix = spectral.horizon_suffix(tmax)
    todo = [(par, kn) for par in pars for kn in kernels if not (out_dir / problem_tag(model, N, par) / f'{kn}{suffix}.json').exists()]
    if not todo:
        log(f'nothing to do for {model} N{N}')
        return
    P = Problem(model, N)
    log(f'{model} N={N}: 2^{N} configurations on {jax.devices()[0]} [{time.time() - t0:.0f}s]')
    khats = {}      # at most one kernel table is kept on the device
    for par in pars:
        if not any(t[0] == par for t in todo):
            continue
        tag = problem_tag(model, N, par)
        psi, g = P.ground(par, log)
        log(f'{tag}: E0/N {g["E0"] / N:.10f}, residual {g["res"]:.1e}, polish {g["polish_its"]} its ({g["polish_change"]:.0e}), '
            f'min/max amplitude {g["amp_range"]:.1e} [{time.time() - t0:.0f}s]')
        for kn in kernels:
            if (par, kn) not in todo:
                continue
            spec = KernelSpec.parse(kn)
            t1 = time.time()
            if kn not in khats:
                khats.clear()
                khat = P.fwht(kappa_table(N, spec)) / (1 << N)
                khats[kn] = khat
                log(f'{kn}: kernel table and transform [{time.time() - t1:.0f}s], khat min {float(khat.min()):.1e} max {float(khat.max()):.3e}')
                del khat
            folder = out_dir / tag
            folder.mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            log(f'{tag} {kn}:')
            common = dict(name=kn, problem=tag, N=N, bc='op', model=model, par=par, ground=g, method='lanczos-gpu', **dataclasses.asdict(spec))

            def save_partial(meta, arrays):
                np.savez(folder / f'{kn}{suffix}.partial.npz', **arrays)
                (folder / f'{kn}{suffix}.partial.json').write_text(json.dumps(dict(meta, partial=True, **common), indent=1))

            meta, arrays = lanczos_run(P, khats[kn], psi, par, g['E0'], kmax, log, tmax=tmax, stage_callback=save_partial)
            meta.update(seconds=time.time() - t1, device=str(jax.devices()[0]), **common)
            np.savez(folder / f'{kn}{suffix}.npz', **arrays)
            (folder / f'{kn}{suffix}.json').write_text(json.dumps(meta, indent=1))
            for leftover in (folder / f'{kn}{suffix}.partial.npz', folder / f'{kn}{suffix}.partial.json'):
                leftover.unlink(missing_ok=True)
            fits = meta['fits']
            log(f"{tag} {kn}: beta {meta['beta_floor']:.3f}, b_E[1e2-1e4] {fits['100-10000']:.4f}, [1e3-1e5] {fits['1000-100000']:.4f}, om_max {meta['om_max']:.6g}, "
                f"k {meta['k_lanczos']}, {meta['ms_per_step']:.1f} ms/step [{time.time() - t1:.0f}s]")
        del psi
    log(f'DONE {model} N{N} [{time.time() - t0:.0f}s]')
