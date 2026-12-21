"""Fast Walsh-Hadamard transform and the kernel product (numba, in place, multi-threaded).

K[x, y] = kappa[x XOR y] is a convolution on Z_2^N, so with the unnormalised transform W (W W = 2^N)

    K v = W (khat * (W v)),          khat = W kappa / 2^N    (the eigenvalues of K, one per Walsh function).

For a model that lives in a subset of the configurations (the Sz = 0 sector), the vector is embedded in the 2^N space,
multiplied, and restricted again: this is the kernel restricted to the sector.
"""
import numba as nb
import numpy as np

CACHE_BLOCK = 1 << 13      # elements transformed completely before the passes over the higher bits


@nb.njit(cache=True)
def _fwht_small(a, base, n):
    h = 1
    while h < n:
        for i in range(base, base + n, 2 * h):
            for j in range(i, i + h):
                x = a[j]
                y = a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h *= 2


@nb.njit(parallel=True, cache=True)
def _fwht_blocks(a):
    for b in nb.prange(a.size // CACHE_BLOCK):
        _fwht_small(a, b * CACHE_BLOCK, CACHE_BLOCK)


@nb.njit(parallel=True, cache=True)
def _fwht_pass4(a, h):
    per = h // CACHE_BLOCK
    for c in nb.prange((a.size // (4 * h)) * per):
        i = (c // per) * 4 * h + (c % per) * CACHE_BLOCK
        for j in range(i, i + CACHE_BLOCK):
            a0 = a[j]
            a1 = a[j + h]
            a2 = a[j + 2 * h]
            a3 = a[j + 3 * h]
            s0 = a0 + a1
            d0 = a0 - a1
            s1 = a2 + a3
            d1 = a2 - a3
            a[j] = s0 + s1
            a[j + h] = d0 + d1
            a[j + 2 * h] = s0 - s1
            a[j + 3 * h] = d0 - d1


@nb.njit(parallel=True, cache=True)
def _fwht_pass2(a, h):
    per = h // CACHE_BLOCK
    for c in nb.prange((a.size // (2 * h)) * per):
        i = (c // per) * 2 * h + (c % per) * CACHE_BLOCK
        for j in range(i, i + CACHE_BLOCK):
            x = a[j]
            y = a[j + h]
            a[j] = x + y
            a[j + h] = x - y


def _fwht_passes(a):
    n = a.size
    if n <= CACHE_BLOCK:
        _fwht_small(a, 0, n)
        return
    _fwht_blocks(a)
    h = CACHE_BLOCK
    while h < n:
        if 4 * h <= n:
            _fwht_pass4(a, h)
            h *= 4
        else:
            _fwht_pass2(a, h)
            h *= 2


# The same sequence of passes, compiled, for use inside the compiled kernel products below.  It must not be called from Python:
# a cached non-parallel function that links parallel ones crashes (numba 0.60) when it is the first compiled function to run,
# because loading it from the cache does not start numba's threading layer.  From Python, use fwht.
_fwht_compiled = nb.njit(cache=True)(_fwht_passes)


def fwht(a):
    """In-place unnormalised Walsh-Hadamard transform of a float64 vector of length 2^N: cache-sized blocks first, then
    radix-4 passes over the high bits (each pass is compiled and multi-threaded)."""
    _fwht_passes(a)


def kernel_eigenvalues(kappa):
    """khat = W kappa / 2^N: the eigenvalue of K on each Walsh function (index = subset of sites as a bit pattern).
    Computed IN PLACE in the array kappa, which is returned (the table has 2^N entries)."""
    fwht(kappa)
    kappa /= kappa.size
    return kappa


@nb.njit(parallel=True, cache=True)
def kmul_full(p, khat, work, out):
    """out = K p on all 2^N configurations (work: scratch vector of length 2^N)."""
    for i in nb.prange(p.size):
        work[i] = p[i]
    _fwht_compiled(work)
    for i in nb.prange(p.size):
        work[i] *= khat[i]
    _fwht_compiled(work)
    for i in nb.prange(p.size):
        out[i] = work[i]


@nb.njit(parallel=True, cache=True)
def kmul_sector(p, khat, states, work, out):
    """out = K p for a vector on the configurations `states` (work: scratch vector of length 2^N)."""
    for i in nb.prange(work.size):
        work[i] = 0.0
    for a in nb.prange(states.size):
        work[states[a]] = p[a]
    _fwht_compiled(work)
    for i in nb.prange(work.size):
        work[i] *= khat[i]
    _fwht_compiled(work)
    for a in nb.prange(states.size):
        out[a] = work[states[a]]


@nb.njit(parallel=True, cache=True)
def reduce_kernel(kappa, reps, states, orbit_id, m):
    """Kernel reduced to the m symmetry orbits: out[a, b] = sum_{y in orbit b} kappa[rep_a XOR y]."""
    out = np.zeros((m, m))
    for a in nb.prange(m):
        ra = reps[a]
        for y in range(len(states)):
            out[a, orbit_id[y]] += kappa[ra ^ states[y]]
    return out
