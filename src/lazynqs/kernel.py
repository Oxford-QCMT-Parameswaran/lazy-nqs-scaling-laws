"""Infinite-width neural tangent kernel (NTK) of the locally connected network (LCN) on a spin chain.

Network (NTK parametrisation, every site r has its own weights, `depth` hidden layers of C channels per site):

    z_1[r]     = sqrt(sw2) sum_r' sqrt(lam[r, r']) W_1[r, r'] x_r'                        + sqrt(sb2) b_1[r]
    z_{l+1}[r] = sqrt(sw2) sum_r' sqrt(lam[r, r']) W_{l+1}[r, r'] phi(z_l[r']) / sqrt(C)  + sqrt(sb2) b_{l+1}[r]
    g(x)       = sum_r v[r] . phi(z_depth[r]) / sqrt(N C)

with all weights and biases standard normal.  The filter is a row-normalised function of the distance d = |r - r'|
(minimal image on a closed chain),

    lam[r, r'] = w(d) / sum_r'' w(d(r, r'')),      poly: w = s^2 / (s^2 + d^2),   exp: w = exp(-d / s),   flat: w = 1,

optionally cut at a range R (w = 0 for d > R; the rows are normalised after the cut).

For spin configurations x, y in {-1, +1}^N the kernel depends on (x, y) only through the product pattern z = x * y,
so it is one table kappa[z] over the 2^N patterns (bit r of the index set  <=>  x_r y_r = -1):

    Sigma_1[r] = sw2 sum_r' lam[r, r'] z_r' + sb2,                       Theta_1 = Sigma_1,
    Sigma_{l+1} = sw2 lam Phi_l + sb2,                                    Theta_{l+1} = sw2 lam (Phi_l + dPhi_l Theta_l) + sb2,
    kappa = mean_r (Phi_depth + dPhi_depth Theta_depth),

where Phi_l = E[phi(u) phi(v)] and dPhi_l = E[phi'(u) phi'(v)] for Gaussian (u, v) with variance q_l and covariance Sigma_l,
q_1 = sw2 + sb2, q_{l+1} = sw2 E[phi(u)^2] + sb2.  As an operator on functions of x the kernel K[x, y] = kappa[x * y] is a
convolution on Z_2^N: its eigenvectors are the Walsh functions and its eigenvalues the Walsh-Hadamard transform of kappa.

A kernel is named  h<depth>_<form><s>[r<R>]_<act>[_sw<sw2>][_sb<sb2>],  e.g. h4_poly3_relu, h3_exp0.6r3_cos (filter cut at R = 3).
"""
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

FORMS = ('poly', 'exp', 'flat')
ACTIVATIONS = ('relu', 'gelu', 'erf', 'cos')


@dataclass(frozen=True)
class KernelSpec:
    """Architecture of the LCN whose infinite-width NTK is computed."""
    depth: int            # number of hidden layers
    form: str             # filter shape: 'poly', 'exp' or 'flat'
    s: float              # filter length scale (ignored for 'flat')
    act: str = 'relu'     # activation
    sw2: float = 1.0      # weight variance
    sb2: float = 0.0      # bias variance
    cut: int = 0          # range R of the filter: lam = 0 for distances d > R (0: no cut)

    def __post_init__(self):
        if self.form not in FORMS or self.act not in ACTIVATIONS or self.depth < 1 or self.cut < 0 or (self.cut and self.form == 'flat'):
            raise ValueError(f'invalid kernel specification {self}')

    @classmethod
    def parse(cls, name):
        m = re.fullmatch(r'h(\d+)_(?:(poly|exp)([\d.]*\d)(?:r(\d+))?|(flat))_(relu|gelu|cos|erf)(?:_sw([\d.]+))?(?:_sb([\d.]+))?', name)
        if not m:
            raise ValueError(f'cannot parse kernel name {name!r}')
        return cls(depth=int(m[1]), form=m[2] or m[5], s=float(m[3] or 0), act=m[6], sw2=float(m[7] or 1), sb2=float(m[8] or 0),
                   cut=int(m[4] or 0))

    @property
    def name(self):
        cut = f'r{self.cut}' if self.cut else ''
        out = f'h{self.depth}_flat_{self.act}' if self.form == 'flat' else f'h{self.depth}_{self.form}{self.s:g}{cut}_{self.act}'
        if self.sw2 != 1:
            out += f'_sw{self.sw2:g}'
        if self.sb2 != 0:
            out += f'_sb{self.sb2:g}'
        return out


def filter_matrix(N, form, s, bc='op', cut=0):
    """lam[r, r'] (rows sum to 1) on a chain of N sites, open ('op') or closed ('pp'); cut > 0: zero beyond distance cut."""
    r = np.arange(N)
    d = np.abs(r[:, None] - r[None, :]).astype(float)
    if bc == 'pp':
        d = np.minimum(d, N - d)
    if form == 'flat':
        w = np.ones((N, N))
    elif form == 'poly':
        w = s**2 / (s**2 + d**2)
    elif form == 'exp':
        w = np.exp(-d / s)
    else:
        raise ValueError(form)
    if cut:
        w = np.where(d <= cut, w, 0.0)
    return w / w.sum(1, keepdims=True)


# ---------------------------------------------------------------- Gaussian expectations of the activation
def _gelu(u):
    from scipy.special import erf
    return 0.5 * u * (1 + erf(u / math.sqrt(2)))


def _dgelu(u):
    from scipy.special import erf
    return 0.5 * (1 + erf(u / math.sqrt(2))) + u * np.exp(-u**2 / 2) / math.sqrt(2 * math.pi)


def _gauss_expect(fn, q, rho, nq=160):
    """E[fn(u) fn(v)] for u, v ~ N(0, q) with correlations rho (vector), by 2D Gauss-Hermite quadrature."""
    z, w = np.polynomial.hermite_e.hermegauss(nq)
    w = w / w.sum()
    Z1, Z2 = np.meshgrid(z, z, indexing='ij')
    W = np.outer(w, w)
    sq = math.sqrt(q)
    rho = np.atleast_1d(rho)
    a = fn(sq * Z1)
    return np.array([np.sum(W * a * fn(sq * (r * Z1 + math.sqrt(max(0., 1 - r * r)) * Z2))) for r in rho])


@lru_cache(maxsize=None)
def _gelu_chebyshev(q, deg=90):
    """Chebyshev coefficients in rho on [-1, 1] of E[gelu gelu] and E[gelu' gelu'] at variance q (accuracy checked to 1e-10)."""
    k = np.arange(deg + 1)
    nodes = np.cos(np.pi * (k + 0.5) / (deg + 1))
    test = np.r_[np.random.default_rng(0).uniform(-1, 1, 400), -1., 1.]
    coefs = []
    for fn in (_gelu, _dgelu):
        coef = np.polynomial.chebyshev.chebfit(nodes, _gauss_expect(fn, q, nodes), deg)
        err = np.max(np.abs(np.polynomial.chebyshev.chebval(test, coef) - _gauss_expect(fn, q, test)))
        if err > 1e-10:
            raise ArithmeticError(f'Chebyshev accuracy {err:.1e} for GELU at q={q:.3f}')
        coefs.append(coef)
    return tuple(coefs)


def dual_activation(S, q, act):
    """(Phi, dPhi) = (E[phi(u) phi(v)], E[phi'(u) phi'(v)]) for Gaussian u, v with variance q and covariance S (array)."""
    if act == 'relu':
        rho = np.clip(S / q, -1, 1)
        # snap rounding at |rho| = 1 (x = y): arccos is singular there
        rho = np.where(rho > 1 - 1e-13, 1.0, np.where(rho < -1 + 1e-13, -1.0, rho))
        th = np.arccos(rho)
        return q / (2 * np.pi) * (np.sqrt(1 - rho**2) + (np.pi - th) * rho), (np.pi - th) / (2 * np.pi)
    if act == 'gelu':
        cP, cD = _gelu_chebyshev(float(q))
        X = np.clip(S / q, -1, 1)
        return np.polynomial.chebyshev.chebval(X, cP), np.polynomial.chebyshev.chebval(X, cD)
    if act == 'erf':
        d = 1 + 2 * q
        return (2 / np.pi) * np.arcsin(2 * S / d), (4 / np.pi) / np.sqrt(d**2 - 4 * S**2)
    if act == 'cos':
        return math.exp(-q) * np.cosh(S), math.exp(-q) * np.sinh(S)
    raise ValueError(act)


def second_moment(q, act):
    """E[phi(u)^2] for u ~ N(0, q)."""
    if act == 'relu':
        return q / 2
    if act == 'gelu':
        return float(_gauss_expect(_gelu, q, [1.0])[0])
    if act == 'erf':
        return (2 / np.pi) * math.asin(2 * q / (1 + 2 * q))
    if act == 'cos':
        return (1 + math.exp(-2 * q)) / 2
    raise ValueError(act)


# ---------------------------------------------------------------- kernel table
def layer_variances(spec):
    """q_l for l = 1 .. depth."""
    qs = [spec.sw2 + spec.sb2]
    for _ in range(1, spec.depth):
        qs.append(spec.sw2 * second_moment(qs[-1], spec.act) + spec.sb2)
    return qs


def kappa_patterns(z, lam, spec):
    """kappa for product patterns z of shape (n, N) with entries +-1, given the filter lam."""
    qs = layer_variances(spec)
    S = spec.sw2 * (z @ lam.T) + spec.sb2
    Th = S.copy()
    for l in range(1, spec.depth):
        P, dP = dual_activation(S, qs[l - 1], spec.act)
        T = P + dP * Th
        S = spec.sw2 * (P @ lam.T) + spec.sb2
        Th = spec.sw2 * (T @ lam.T) + spec.sb2
    P, dP = dual_activation(S, qs[-1], spec.act)
    return (P + dP * Th).mean(1)


def kappa_table(N, spec, bc='op', threads=4, chunk=1 << 15):
    """kappa[z] for all 2^N patterns (bit r of the index set <=> z_r = -1), computed in chunks on `threads` threads."""
    lam = filter_matrix(N, spec.form, spec.s, bc, spec.cut)
    out = np.empty(1 << N)
    bits = np.arange(N)[None, :]

    def work(start):
        k = np.arange(start, min(start + chunk, 1 << N))
        out[start:start + len(k)] = kappa_patterns(1.0 - 2.0 * ((k[:, None] >> bits) & 1), lam, spec)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(work, range(0, 1 << N, chunk)))
    return out
