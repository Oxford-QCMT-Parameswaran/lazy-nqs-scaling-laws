"""All-to-all transverse-field Ising model and the infinite-width kernel of an MLP in the permutation-symmetric sector.

    H = -sum_a X_a - (J / 2d) M^2,        M = sum_a Z_a,   d spins;   J < 1: paramagnet, J = 1: transition.

Permutation-symmetric functions of the configuration z in {+-1}^d depend only on k, the number of down spins (M = d - 2k),
and the orbit of k has b_k = binomial(d, k) configurations.  The ground state is permutation symmetric (and even under the
global flip k -> d - k), and so is everything an infinite-width MLP does with it: the kernel of an MLP with inputs scaled by
1/sqrt(d) depends on two configurations only through rho = x.y / d, so it is a convolution on Z_2^d whose eigenvalue on the
Walsh function chi_S depends only on the order l = |S|,

    lambda_l = sum_w b_w kappa(1 - 2w/d) K_l(w) / b_l,        K_l(w) = sum_j (-1)^j binom(w, j) binom(d - w, l - j)  (Krawtchouk)

(the sum over the b_w configurations of weight w of chi_S is K_w(l) = b_w K_l(w) / b_l).

In the orthonormal Dicke basis |k> (vector entries v_k = sqrt(b_k) f_k for a symmetric function f), the symmetrised order-l
Walsh function is the row U_l of the orthogonal matrix U_lk = sqrt(b_k / (2^d b_l)) K_l(k), and the kernel is U^T diag(lambda) U.
The Hamiltonian is tridiagonal, <k+1| sum_a X_a |k> = sqrt((k + 1)(d - k)), and the VMC metric B = D (H - E0) D (D = diag psi*,
psi* the configuration amplitude) is tridiagonal too.  The constant function (l = 0) is the null direction of B, and odd orders
decouple by the global flip: the linearised frozen flow involves only the even orders l = 2, 4, ...

Because lambda_l falls like d^-l, the problem is strongly graded and is solved in high precision (mpmath).  The kernel restricted
to orders <= L can only move f within those orders, so the flow from e0 = -log psi* converges to the best approximation of the
target with orders <= L, at energy

    E*_L = q0 - g^T G^-1 g,        G = U_L B U_L^T,   g = U_L B e0,   q0 = e0^T B e0          (U_L: rows of even order 2..L),

and the approach to it is a sum of decaying modes with the rates of M = Lambda^1/2 G Lambda^1/2.  With L large enough that the
slowest rate kept is far below 1 / tau_max, the truncated curve is the full one up to tau_max.  Energies here are TOTAL energy
errors E - E0 (the mean-field model has an O(1) total error at the start); divide by d for the error per spin.
"""
import math

import mpmath as mp
import numpy as np
from scipy.linalg import eigh_tridiagonal

from .kernel import KernelSpec, dual_activation


# ---------------------------------------------------------------- model in the Dicke basis
def hamiltonian(d, J):
    """Diagonal and off-diagonal of H in the Dicke basis |k> (k = 0..d down spins), as mpmath numbers."""
    diag = [-mp.mpf(J) / (2 * d) * (d - 2 * k)**2 for k in range(d + 1)]
    off = [-mp.sqrt((k + 1) * (d - k)) for k in range(d)]
    return diag, off


def _tridiag_solve(diag, off, shift, rhs):
    """Solve (T - shift) x = rhs for the symmetric tridiagonal T (Thomas algorithm, mpmath)."""
    n = len(diag)
    c, r = [mp.mpf(0)] * n, [mp.mpf(0)] * n
    b0 = diag[0] - shift
    c[0], r[0] = (off[0] / b0 if n > 1 else 0), rhs[0] / b0
    for i in range(1, n):
        den = diag[i] - shift - off[i - 1] * c[i - 1]
        c[i] = off[i] / den if i < n - 1 else 0
        r[i] = (rhs[i] - off[i - 1] * r[i - 1]) / den
    x = [mp.mpf(0)] * n
    x[-1] = r[-1]
    for i in range(n - 2, -1, -1):
        x[i] = r[i] - c[i] * x[i + 1]
    return x


def ground_state(d, J, tol=None):
    """Ground-state energy and configuration amplitudes psi_k (sum_k b_k psi_k^2 = 1), to the working precision of mpmath.

    The float64 eigenvalue is refined by inverse iteration with a shift just below it: H - shift is then a non-singular
    M-matrix, its inverse is entrywise positive, and every component (including the exponentially small tails) converges
    with relative accuracy.  A final Rayleigh-quotient step fixes E0 to full precision."""
    diag, off = hamiltonian(d, J)
    ev = eigh_tridiagonal(np.array([float(x) for x in diag]), np.array([float(x) for x in off]), select='i', select_range=(0, 0))[0][0]
    tol = tol or mp.mpf(10)**(-(mp.mp.dps - 5)) * (d + 1)               # rounding in the sweep of _tridiag_solve grows with its length
    shift = mp.mpf(ev) - mp.mpf(1e-9) * (1 + abs(ev))
    closest = (1 + abs(mp.mpf(ev))) * mp.mpf(10)**(-(mp.mp.dps - 15))   # keep the shift this far below E0, well above rounding of E
    v = [mp.mpf(1)] * (d + 1)
    E = mp.mpf(ev)
    for it in range(200):
        w = _tridiag_solve(diag, off, shift, v)
        nrm = mp.sqrt(mp.fsum(x * x for x in w))
        w = [x / nrm for x in w]
        Hw = [diag[i] * w[i] + (off[i - 1] * w[i - 1] if i else 0) + (off[i] * w[i + 1] if i < d else 0) for i in range(d + 1)]
        E_new = mp.fsum(a * b for a, b in zip(w, Hw))
        change = max(abs(a / b - 1) for a, b in zip(w, v)) if it else mp.inf
        v, E = w, E_new
        if change < tol:
            break
        shift = E - max((E - shift) * mp.mpf(10)**-4, closest) if it > 1 else shift      # move the shift closer to E0 from below
    assert min(v) > 0, 'ground state not positive'
    b = binomials(d)
    psi = [v[k] / mp.sqrt(b[k]) for k in range(d + 1)]                   # configuration amplitudes
    return E, psi


def binomials(d):
    """[binomial(d, k) for k = 0..d], exact, by the recurrence b_{k+1} = b_k (d - k) / (k + 1) (math.comb one at a time costs
    far more at d ~ 10^4)."""
    b = [1]
    for k in range(d):
        b.append(b[-1] * (d - k) // (k + 1))
    return b


# ---------------------------------------------------------------- kernel of the MLP
def kappa(rho, spec):
    """Infinite-width NTK of an MLP with flat filter (spec.form == 'flat') as a function of rho = x.y/d, in mpmath:
    the recursion of lazynqs.kernel with every site seeing every input with weight 1/d (identical for all sites)."""
    assert spec.form == 'flat', 'the permutation-symmetric reduction needs a fully connected network'
    act, sw2, sb2 = spec.act, mp.mpf(spec.sw2), mp.mpf(spec.sb2)
    S = sw2 * rho + sb2
    Th = S
    q = sw2 + sb2
    for _ in range(1, spec.depth):
        P, dP = _dual(S, q, act)
        S, Th = sw2 * P + sb2, sw2 * (P + dP * Th) + sb2
        q = sw2 * _dual(q, q, act)[0] + sb2
    P, dP = _dual(S, q, act)
    return P + dP * Th


def _dual(S, q, act):
    """(E[phi phi], E[phi' phi']) for Gaussian variables of variance q and covariance S, in mpmath (ReLU only)."""
    if act != 'relu':
        raise NotImplementedError('high-precision dual activation implemented for ReLU only')
    rho = S / q
    rho = min(max(rho, mp.mpf(-1)), mp.mpf(1))
    th = mp.acos(rho)
    return q / (2 * mp.pi) * (mp.sqrt(1 - rho**2) + (mp.pi - th) * rho), (mp.pi - th) / (2 * mp.pi)


def krawtchouk_iter(d):
    """Yields (l, [K_l(w) for w = 0..d]) for l = 0, 1, ..., d: exact integer Krawtchouk polynomials (three-term recurrence in l)."""
    prev, cur = [1] * (d + 1), [d - 2 * w for w in range(d + 1)]
    yield 0, prev
    yield 1, cur
    for l in range(1, d):
        nxt = []
        for w in range(d + 1):
            q, r = divmod((d - 2 * w) * cur[w] - (d - l + 1) * prev[w], l + 1)
            assert r == 0
            nxt.append(q)
        prev, cur = cur, nxt
        yield l + 1, cur


def krawtchouk_rows(d, orders):
    """Exact integer Krawtchouk polynomials K_l(w), w = 0..d, for the requested orders."""
    want, out = set(orders), {}
    for l, row in krawtchouk_iter(d):
        if l in want:
            out[l] = row
        if l >= max(orders):
            return out


EXP = 'exp'          # kernel name of K(x, y) = exp(x.y / d), the simplest inner-product kernel (not the NTK of a network)


def exp_kernel_eigenvalue(d, l):
    """lambda_l of K(x, y) = exp(x.y / d) = prod_a (cosh(1/d) + x_a y_a sinh(1/d)), in the normalisation of walsh_eigenvalues:
    2^d cosh(1/d)^(d - l) sinh(1/d)^l, i.e. d^-l (1 + O(1/d)) per configuration."""
    return mp.mpf(2)**d * mp.cosh(mp.mpf(1) / d)**(d - l) * mp.sinh(mp.mpf(1) / d)**l


def walsh_eigenvalues(d, spec, orders, kappas=None):
    """lambda_l (unnormalised Walsh transform of the kernel table) for the requested orders, in mpmath."""
    b = binomials(d)
    kap = kappas or [kappa(1 - mp.mpf(2 * w) / d, spec) for w in range(d + 1)]
    K = krawtchouk_rows(d, orders)
    return {l: mp.fsum(b[w] * kap[w] * K[l][w] for w in range(d + 1)) / b[l] for l in orders}


# ---------------------------------------------------------------- the truncated linearised flow
def solve(d, J, kern='h1_flat_relu', L=None, rel=30, log=None, dps=None):
    """See _solve; works at dps significant digits (default 40 + 2 rel: the plateau energies are differences of O(1)
    numbers that fall to ~10^-rel, and the Krawtchouk sums cancel by up to ~rel digits)."""
    with mp.workdps(dps or 40 + 2 * rel):
        return _solve(d, J, kern, L, rel, log)


def _solve(d, J, kern, L, rel, log):
    """Linearised frozen flow of the infinite-width kernel in the permutation- and flip-symmetric sector.

    Even orders 2..L are kept; L defaults to the largest even order whose eigenvalue is above 10^-rel of the order-2 one
    (or d).  Returns a dict with the rates omega (descending), weights c2 of the energy error on them, the floor E*_L, q0,
    the plateau energies E*_l for every even l <= L, the eigenvalues lambda_l, E0 and the time unit omega_max.
    All quantities are mpmath numbers (the caller converts)."""
    log = log or (lambda s: None)
    E0, psi = ground_state(d, J)
    b = binomials(d)
    bm = [mp.mpf(x) for x in b]                                         # converted once: the integers have ~d bits
    if kern != EXP:
        kap = [kappa(1 - mp.mpf(2 * w) / d, KernelSpec.parse(kern)) for w in range(d + 1)]
        kb = [x * y for x, y in zip(bm, kap)]
    lam, K, orders = {}, {}, []
    for l, row in krawtchouk_iter(d):                                   # lambda_l as in walsh_eigenvalues, rows generated once
        if l < 2 or l % 2:
            continue
        lam[l] = exp_kernel_eigenvalue(d, l) if kern == EXP else mp.fsum(x * k for x, k in zip(kb, row)) / bm[l]
        K[l] = row
        orders.append(l)
        if (L is not None and l >= L) or (L is None and lam[l] < lam[2] * mp.mpf(10)**-rel):
            break
    two_d = mp.mpf(2)**d
    U = [[mp.sqrt(bm[k] / (two_d * bm[l])) * K[l][k] for k in range(d + 1)] for l in orders]
    diag, off = hamiltonian(d, J)
    # B = D (H - E0) D in the Dicke basis (tridiagonal), D = diag(psi_k) with psi_k the configuration amplitude
    Bd = [psi[k]**2 * (diag[k] - E0) for k in range(d + 1)]
    Bo = [psi[k] * off[k] * psi[k + 1] for k in range(d)]

    def Bmul(v):
        return [Bd[k] * v[k] + (Bo[k - 1] * v[k - 1] if k else 0) + (Bo[k] * v[k + 1] if k < d else 0) for k in range(d + 1)]
    logpsi = [mp.log(p) for p in psi]
    e0 = [-mp.sqrt(bm[k]) * logpsi[k] for k in range(d + 1)]               # target error -log psi* as a Dicke-basis vector
    Be0 = Bmul(e0)
    q0 = mp.fsum(x * y for x, y in zip(e0, Be0))
    BU = [Bmul(u) for u in U]
    n = len(orders)
    G = mp.matrix(n, n)
    g = mp.matrix(n, 1)
    for i in range(n):
        g[i] = mp.fsum(x * y for x, y in zip(U[i], Be0))
        for j in range(i, n):
            G[i, j] = G[j, i] = mp.fsum(x * y for x, y in zip(U[i], BU[j]))
    # plateaus: best approximation with orders <= l
    plateau = {}
    for m in range(1, n + 1):
        Gm = G[:m, :m]
        gm = g[:m, 0]
        plateau[orders[m - 1]] = q0 - (gm.T * mp.lu_solve(Gm, gm))[0]
    a0 = mp.lu_solve(G, g)
    floor = plateau[orders[-1]]
    sl = [mp.sqrt(lam[l]) for l in orders]
    M = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            M[i, j] = sl[i] * G[i, j] * sl[j]
    om, Q = mp.eigsy(M)
    s0 = mp.matrix([a0[i] / sl[i] for i in range(n)])
    proj = Q.T * s0
    c2 = [om[i] * proj[i]**2 for i in range(n)]
    order = sorted(range(n), key=lambda i: -om[i])
    om = [om[i] for i in order]
    c2 = [c2[i] for i in order]
    check = abs(mp.fsum(c2) + floor - q0) / q0
    log(f'd={d} J={J}: orders 2..{orders[-1]}, E0 {mp.nstr(E0, 15)}, q0 {mp.nstr(q0, 8)}, floor {mp.nstr(floor, 4)}, '
        f'omega_max {mp.nstr(om[0], 10)}, slowest rate kept / omega_max {mp.nstr(om[-1] / om[0], 3)}, sum check {mp.nstr(check, 3)}')
    return dict(d=d, J=J, kern=kern, orders=orders, E0=E0, q0=q0, floor=floor, omega=om, c2=c2, om_max=om[0], plateau=plateau,
                lam={l: lam[l] for l in orders}, sum_check=check)


def curve(sol, taus):
    """E_lin(tau) - E0 (total) on taus in units of 1/omega_max, as float64 (exponentials evaluated in mpmath)."""
    om_max = sol['om_max']
    return np.array([float(mp.fsum(c * mp.exp(-4 * (w / om_max) * mp.mpf(t)) for c, w in zip(sol['c2'], sol['omega'])) + sol['floor']) for t in taus])
