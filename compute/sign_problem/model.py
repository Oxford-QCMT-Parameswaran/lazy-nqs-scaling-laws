"""The chain with a sign problem of Appendix G 2, Eq. (G6), shared by the scripts in this folder.

    H = -sum_i X_i - J sum_i [Z_i Z_{i+1} + A_i A_{i+2}],    A_i = cos(phi) Z_i + sin(phi) Y_i,

on an open chain of N spins: nearest neighbours with easy axis Z, second neighbours with easy axis A(phi) in the plane transverse to
the field.  No rotation of single spins makes it sign-free for 0 < phi < 90 degrees; the paper uses phi = 30 degrees.  At J = 0
psi0(s) = 1 for every s.

Branch of log psi0 (Eq. (G5)).  log psi0 = a + i g on the branch that is continuous from J = 0, the branch of perturbation theory:
flip one spin at a time and take every phase difference in (-pi, pi) (`local_branch`).

Configurations are integers: bit r set <=> s_r = -1.
"""
import math

import numba as nb
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from lazynqs.walsh import fwht

KERNEL = 'h3_exp0.6_cos'                   # 3-layer cosine CNN without biases, exponential filter w = 0.6 (Sec. III D)
N_SITES, THETA = 16, 30.0                  # chain length and the angle phi in degrees of the paper's example


def tag(N, theta, J, kern=KERNEL):
    """Name of a problem in file names."""
    return f'two_N{N}_th{theta:g}_J{J:g}_{kern}'


def wht(v):
    """Unnormalised Walsh-Hadamard transform of a real or complex vector (new array)."""
    if np.iscomplexobj(v):
        re, im = np.array(v.real, dtype=float), np.array(v.imag, dtype=float)
        fwht(re)
        fwht(im)
        return re + 1j * im
    out = np.array(v, dtype=float)
    fwht(out)
    return out


def popcounts(n):
    return np.array([bin(k).count('1') for k in range(n)])


# ---------------------------------------------------------------- the Hamiltonian as Pauli strings
def axis_bond(i, j, J, th):
    """-J A_i A_j with axis angle th (radians) on both sites, as strings (flip mask, sign mask, coefficient):
    (P psi)(s) = coefficient (-1)^|s & sign mask| psi(s ^ flip mask); Y acts as (Y psi)(s) = -i s psi(s flipped)."""
    c, s, both = math.cos(th), math.sin(th), (1 << i) | (1 << j)
    out = [(0, both, -J * c * c), (1 << i, both, 1j * J * s * c), (1 << j, both, 1j * J * c * s), (both, both, J * s * s)]
    return [x for x in out if abs(x[2]) > 1e-12 * abs(J) or x[0] == 0]


def strings(N, th, J):
    """Eq. (G6) as a list of Pauli strings; th is the angle phi in radians."""
    out = [(1 << r, 0, -1.0) for r in range(N)]
    axes = [((i, i + 1), 0.0) for i in range(N - 1)] + [((i, i + 2), th) for i in range(N - 2)]
    for (i, j), angle in axes:
        out += axis_bond(i, j, J, angle)
    return out


@nb.njit(cache=True)
def _apply(v, out, diag, masks, zmasks, coefs):
    n = v.size
    for s in range(n):
        out[s] = diag[s] * v[s]
    for k in range(masks.size):
        m, z, c = masks[k], zmasks[k], coefs[k]
        for s in range(n):
            x = s & z
            x ^= x >> 16
            x ^= x >> 8
            x ^= x >> 4
            x ^= x >> 2
            x ^= x >> 1
            out[s] += (-c if x & 1 else c) * v[s ^ m]


class Problem:
    """Matrix-free H on all 2^N configurations; theta in degrees."""

    def __init__(self, N, theta, J):
        self.N, self.n = N, 1 << N
        terms = strings(N, theta * math.pi / 180, J)
        idx = np.arange(self.n)
        pop8 = popcounts(256) & 1
        sign = lambda z: 1.0 - 2.0 * pop8[((idx & z) ^ ((idx & z) >> 8) ^ ((idx & z) >> 16)) & 255]
        self.diag = np.zeros(self.n)
        for m, z, c in terms:
            if m == 0:
                self.diag += np.real(c) * sign(z)
        off = [t for t in terms if t[0]]
        self.masks = np.array([t[0] for t in off], dtype=np.int64)
        self.zmasks = np.array([t[1] for t in off], dtype=np.int64)
        self.coefs = np.array([t[2] for t in off], dtype=complex)

    def H(self, v):
        v = np.ascontiguousarray(np.asarray(v).reshape(-1), dtype=complex)
        out = np.empty_like(v)
        _apply(v, out, self.diag, self.masks, self.zmasks, self.coefs)
        return out

    def ground(self):
        """The two lowest levels with the symmetry of the uniform state, and psi0 (modulus 1 at J = 0, mean real positive)."""
        op = sla.LinearOperator((self.n, self.n), matvec=self.H, dtype=complex)
        w, V = sla.eigsh(op, k=2, which='SA', v0=np.ones(self.n, complex), tol=1e-14, ncv=60)
        order = np.argsort(w)
        psi = V[:, order[0]] * math.sqrt(self.n)
        return w[order], psi * np.exp(-1j * np.angle(psi.sum()))


def local_branch(psi, N):
    """(log psi0, vortices, largest phase change of a single flip): the phase unwrapped along single flips.  The result does not
    depend on the order of the flips if no square face of the hypercube of configurations carries a vortex (counted)."""
    n = 1 << N
    idx = np.arange(n)
    phi = np.zeros(n)
    phi[0] = np.angle(psi[0])
    for r in range(N):
        lo = np.arange(1 << r)
        phi[lo | (1 << r)] = phi[lo] + np.angle(psi[lo | (1 << r)] * np.conj(psi[lo]))
    d = [np.angle(psi[idx ^ (1 << r)] * np.conj(psi)) for r in range(N)]
    vortices = 0
    for a in range(N):
        for b in range(a + 1, N):
            s = idx[(((idx >> a) | (idx >> b)) & 1) == 0]
            w = d[a][s] + d[b][s ^ (1 << a)] - d[a][s ^ (1 << b)] - d[b][s]
            vortices += int(np.sum(np.abs(np.round(w / (2 * np.pi))) > 0.5))
    phi -= 2 * np.pi * np.round(phi.mean() / (2 * np.pi))
    return np.log(np.abs(psi)) + 1j * phi, vortices, float(max(np.max(np.abs(x)) for x in d))


# ---------------------------------------------------------------- functions even under the global spin flip
class Even:
    """Functions of N spins that are even under the global flip: one value per configuration x < 2^(N-1) (the last spin up).
    The cosine network without biases and log psi0 are even, and both are symmetric under reflection of the chain."""

    def __init__(self, N):
        self.N, self.n, self.full = N, 1 << (N - 1), (1 << N) - 1
        x = np.arange(self.n)
        rev = np.zeros(self.n, dtype=np.int64)
        for r in range(N):
            rev |= ((x >> r) & 1) << (N - 1 - r)
        self.rev = self.fold(rev)                                    # the reflected configuration
        self.first = np.minimum(x, self.rev)
        self.reps, self.orbit, size = np.unique(self.first, return_inverse=True, return_counts=True)
        self.size = size                                             # 1 or 2 configurations x per reflection orbit
        pair = np.flatnonzero(size == 2)
        self.odd_reps = self.reps[pair]
        odd_index = np.full(len(self.reps), -1)
        odd_index[pair] = np.arange(len(pair))
        rows, cols = np.arange(self.n), odd_index[self.orbit]
        ok = cols >= 0
        sign = np.where(x == self.first, 1.0, -1.0)
        self.U_even = sp.csr_matrix((1 / np.sqrt(size[self.orbit]), (rows, self.orbit)), shape=(self.n, len(self.reps)))
        self.U_odd = sp.csr_matrix((sign[ok] / math.sqrt(2), (rows[ok], cols[ok])), shape=(self.n, len(pair)))

    def fold(self, y):
        return np.where(y >= self.n, y ^ self.full, y)

    def hamiltonian(self, terms):
        """H on even functions, as a sparse complex matrix acting on the values at x < 2^(N-1)."""
        x = np.arange(self.n)
        rows, cols, vals = [], [], []
        for mask, zmask, c in terms:
            parity = np.zeros(self.n, dtype=np.int64)
            for r in range(self.N):
                if zmask >> r & 1:
                    parity ^= (x >> r) & 1
            rows.append(x)
            cols.append(self.fold(x ^ mask))
            vals.append(c * (1.0 - 2.0 * parity))
        H = sp.csr_matrix((np.concatenate(vals).astype(complex), (np.concatenate(rows), np.concatenate(cols))), shape=(self.n, self.n))
        H.sum_duplicates()
        return H

    def walsh(self, rate, cut, odd=False, block=256):
        """(X, lam): the Walsh functions of one reflection sector with rate above cut x the largest, as orthonormal columns on the
        reflection orbits, and their rates; the constant function, which the VMC metric annihilates, is left out."""
        N = self.N
        S = np.arange(1 << N)
        parity = np.zeros(1 << N, dtype=np.int8)
        for r in range(N):
            parity ^= ((S >> r) & 1).astype(np.int8)
        rev = np.zeros(1 << N, dtype=np.int64)
        for r in range(N):
            rev |= ((S >> r) & 1) << (N - 1 - r)
        keep = (S > 0) & (parity == 0) & (rate > cut * rate[1:].max()) & ((S < rev) if odd else (S <= rev))
        modes = S[keep][np.argsort(-rate[keep], kind='stable')]
        x = self.odd_reps if odd else self.reps
        weight = np.sqrt(2.0 * (2 if odd else self.size) / (1 << N))
        X = np.empty((len(x), len(modes)))
        chi = lambda m: 1.0 - 2.0 * parity[x[:, None] & m[None, :]]
        for k in range(0, len(modes), block):
            m = modes[k:k + block]
            pair = rev[m] != m
            value = chi(m)
            value[:, pair] = (value[:, pair] + (-1 if odd else 1) * chi(rev[m[pair]])) / math.sqrt(2)
            X[:, k:k + block] = (value.T * weight).T
        return X, rate[modes]


def sector_modes(X, lam, B, log):
    """Rates (ascending) and modes of Lam^1/2 X^T B X Lam^1/2, the modes as coefficients on the columns of X."""
    import time
    t0 = time.time()
    root = np.sqrt(lam)
    Mr, Mi = X.T @ (B.real.tocsr() @ X), X.T @ (B.imag.tocsr() @ X)
    M = np.empty(Mr.shape, dtype=complex, order='F')
    M.real, M.imag = root[:, None] * (Mr + Mr.T) / 2 * root, root[:, None] * (Mi - Mi.T) / 2 * root
    del Mr, Mi
    log(f'   matrix {M.shape[0]} built [{time.time() - t0:.0f}s]')
    om, Phi = la.eigh(M, driver='evr', overwrite_a=True, check_finite=False)
    log(f'   diagonalised [{time.time() - t0:.0f}s]')
    return om, Phi
