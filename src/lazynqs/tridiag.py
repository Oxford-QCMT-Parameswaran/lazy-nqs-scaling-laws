"""Gauss quadrature from a symmetric tridiagonal matrix (numba; imported only where numba is available)."""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def gauss_tridiag(dd, ee):
    """Eigenvalues and FIRST eigenvector components of the symmetric tridiagonal matrix with diagonal dd and off-diagonal
    ee[0 .. n-2]: implicit QL with the rotations applied to the first row only (Golub-Welsch), O(n) memory.

    Returns (d, z, ok): eigenvalues (unsorted), first components, and ok = False if an eigenvalue did not converge."""
    n = dd.size
    d = dd.copy()
    e = np.zeros(n)
    e[:n - 1] = ee[:n - 1]
    z = np.zeros(n)
    z[0] = 1.0
    for l in range(n):
        it = 0
        while True:
            m = l
            while m < n - 1:
                t = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) + t == t:
                    break
                m += 1
            if m == l:
                break
            it += 1
            if it > 200:
                return d, z, False
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = np.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0 else -r))
            s = 1.0
            c = 1.0
            p = 0.0
            i = m - 1
            underflow = False
            while i >= l:
                f = s * e[i]
                b = c * e[i]
                r = np.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    underflow = True
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                f = z[i + 1]
                z[i + 1] = s * z[i] + c * f
                z[i] = c * z[i] - s * f
                i -= 1
            if underflow:
                continue
            d[l] -= p
            e[l] = g
            e[m] = 0.0
    return d, z, True
