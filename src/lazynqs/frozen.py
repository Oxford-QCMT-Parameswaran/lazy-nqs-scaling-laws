"""Linearised frozen-kernel flow on the whole basis for a kernel given only through its product with a block of vectors (JAX).

For a finite-width network the kernel is not invariant under the lattice symmetries, so its flow leaves the symmetric sector and
the whole basis is needed.  The flow  d e/dtau = -2 K B e,  B = D (H - E0) D,  D = diag psi*,  is solved as in lazynqs.lanczos:
K B is self-adjoint in the B inner product, and Lanczos started from the error e0 gives the tridiagonal coefficients (alpha, beta)
whose Ritz values and weights are a Gauss quadrature of the spectral measure (lazynqs.spectral turns them into E_lin(tau)).

The recursions of several couplings run together: K is applied to a block of vectors (n, couplings), one column per coupling,
so a kernel product that is expensive to set up (a stored matrix in slabs, or the Jacobian of a network applied twice) serves all.
"""
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

from . import models


def load_problems(model, N, pars, bc='op'):
    """Ground states and Hamiltonians of all couplings on the whole basis: columns of psi, diag, E0 (arrays (n, couplings)),
    and the off-diagonal elements (row, col, val), which must be the same for every coupling."""
    out = dict(psi=[], diag=[], E0=[], ground=[])
    orbit_data = models.orbits(model, N, bc)
    for par in pars:
        H = models.hamiltonian(model, N, par, bc).tocoo()
        off = H.row != H.col
        elements = (H.row[off].astype(np.int32), H.col[off].astype(np.int32), H.data[off])
        if 'row' in out:
            assert all(np.array_equal(u, v) for u, v in zip(elements, (out['row'], out['col'], out['val']))), 'off-diagonal elements depend on the coupling'
        out['row'], out['col'], out['val'] = elements
        E0, v, ground = models.ground_state(models.symmetrised(models.hamiltonian(model, N, par, bc, orbit_data), orbit_data[3]))
        out['psi'].append((v / np.sqrt(orbit_data[3]))[orbit_data[2]])
        out['diag'].append(H.diagonal())
        out['E0'].append(E0)
        out['ground'].append(ground)
    out.update(psi=np.stack(out['psi'], 1), diag=np.stack(out['diag'], 1), E0=np.array(out['E0']))
    return out


def load_translation_problems(model, N, pars):
    """As load_problems, for a closed chain reduced to functions that are invariant under translations (the functions a
    weight-shared network can represent): one entry per translation orbit, in the orthonormal orbit basis.

    With v the ground state in that basis (psi(x) = v_a / sqrt(size_a) on orbit a) the metric is B = D (H_s - E0) D,
    D = diag v, H_s the symmetrised reduced Hamiltonian: the same form as on the whole basis, so lanczos() applies unchanged
    with kmul(V)[a] = sum_b K(rep_a, rep_b) V[b] (a translation-invariant kernel evaluated on the orbit representatives) and
    f_start = out['f_start'] = log sqrt(size), which makes the start vector e0 = -log psi*.
    Also returns reps (the representatives) and size (the orbit sizes)."""
    out = dict(psi=[], diag=[], E0=[], ground=[])
    orbit_data = models.translation_orbits(model, N)
    size = np.asarray(orbit_data[3], float)
    for par in pars:
        H = models.symmetrised(models.hamiltonian(model, N, par, 'pp', orbit_data), size).tocoo()
        off = H.row != H.col
        elements = (H.row[off].astype(np.int32), H.col[off].astype(np.int32), H.data[off])
        if 'row' in out:
            assert all(np.array_equal(u, v) if u.dtype.kind == 'i' else np.allclose(u, v, rtol=1e-13, atol=0) for u, v in zip(elements, (out['row'], out['col'], out['val']))), \
                'off-diagonal elements depend on the coupling'
        out['row'], out['col'], out['val'] = elements
        E0, v, ground = models.ground_state(H.tocsr())
        out['psi'].append(v)
        out['diag'].append(H.tocsr().diagonal())
        out['E0'].append(E0)
        out['ground'].append(ground)
    out.update(psi=np.stack(out['psi'], 1), diag=np.stack(out['diag'], 1), E0=np.array(out['E0']), reps=orbit_data[1], size=size, f_start=0.5 * np.log(size))
    return out


def lanczos(kmul, pr, steps, log, f_start=None, report_every=2000, checkpoint=None, metric='vmc', e0=None):
    """Lanczos coefficients of K B in the B inner product, started from e0 = f_start - log psi* (f_start = 0 if not given),
    for all couplings of pr = load_problems(...) at once.

    kmul(V) returns K V for a device array V of shape (n, couplings).  Returns alpha, beta (steps, couplings), q0 = <e0, B e0>
    per coupling and the top Ritz value per coupling.
    checkpoint: optional function called at every report as checkpoint(alpha, beta, q0, top) with the coefficients so far
    (the first k coefficients are a valid, shorter recursion: a long run can be analysed, or lost, at any report).
    metric: the metric B of the loss e^T B e.  'vmc' (default) is D (H - E0) D, the energy; 'born' is D (1 - psi psi^T) D, the
    variance of the error under psi*^2; 'identity' is (1 - P_const) / n, its variance under the uniform measure.  All three
    vanish on the constant function.
    e0: optional start vectors (n, couplings) used instead of f_start - log psi*.  The recursion then gives the spectral
    measure of that vector; for e0 = J t with t a unit normal vector of parameters (lazynqs.network.jacobian_product) its
    mean over t is sum_j theta_j delta(theta - theta_j), the rates of K B weighted by themselves, so that
    q0 sum_i W_i exp(-4 theta_i tau) estimates Tr[K B exp(-4 K B tau)]."""
    import jax
    import jax.numpy as jnp
    n, m = pr['psi'].shape
    psi, diag, E0, row, col, val = (jnp.asarray(pr[k]) for k in ('psi', 'diag', 'E0', 'row', 'col', 'val'))

    assert metric in ('vmc', 'born', 'identity'), metric

    def B(V):
        if metric == 'born':
            return psi * psi * (V - jnp.sum(psi * psi * V, axis=0))
        if metric == 'identity':
            return (V - jnp.mean(V, axis=0)) / n
        U = psi * V
        return psi * (diag * U + jax.ops.segment_sum(val[:, None] * U[col], row, num_segments=n) - E0 * U)

    def remove_null(V):
        # the uniform shift of f is the null direction of B; its coefficient would otherwise grow by rounding (lazynqs.lanczos)
        return V - jnp.sum(psi * psi * V, axis=0)

    @jax.jit
    def step(W, Q, Q_prev, P, b_prev):
        a = jnp.sum(P * W, axis=0)
        W = remove_null(W - a * Q - b_prev * Q_prev)
        BW = B(W)
        b = jnp.sqrt(jnp.sum(W * BW, axis=0))
        return W / b, Q, BW / b, a, b

    if e0 is None:
        e0 = (0. if f_start is None else jnp.asarray(f_start)[:, None]) - jnp.log(psi)
    e0 = remove_null(jnp.asarray(e0))
    Be0 = B(e0)
    q0 = jnp.sum(e0 * Be0, axis=0)
    Q, Q_prev, P, b = e0 / jnp.sqrt(q0), jnp.zeros((n, m)), Be0 / jnp.sqrt(q0), jnp.zeros(m)
    alpha, beta, t0 = [], [], time.time()
    for k in range(steps):
        Q, Q_prev, P, a, b = step(kmul(P), Q, Q_prev, P, b)            # P = B Q, so kmul(P) = K B Q
        alpha.append(a)
        beta.append(b)
        if (k + 1) % report_every == 0 or k + 1 == steps:
            al, be = np.array(jnp.stack(alpha)), np.array(jnp.stack(beta))
            if not np.all(np.isfinite(be)):
                raise FloatingPointError('Lanczos breakdown')
            top = [float(eigh_tridiagonal(al[:, c], be[:-1, c], select='i', select_range=(k, k))[0][0]) for c in range(m)]
            log(f'   Lanczos step {k + 1}: top Ritz values {" ".join(f"{t:.10f}" for t in top)} [{time.time() - t0:.0f}s]')
            if checkpoint is not None:
                checkpoint(al, be, np.asarray(q0), top)
    return al, be, np.asarray(q0), top
