"""Exact second moments of the finite-batch SGD (lazynqs.sgd_exact) at N = 6: against Monte Carlo, against the Lanczos
form of the decoupled threshold, dense-kernel path against the Walsh path, and the large-rho limit."""
import numpy as np
import pytest

from lazynqs.sgd import LinearisedVMC
from lazynqs.sgd_exact import ExactMoments, large_rho_sampled


@pytest.fixture(scope='module', params=[0.5, 1.0])
def exact(request):
    P = LinearisedVMC(6, request.param)
    return ExactMoments(P)


def test_monte_carlo(exact):
    """E[E] and E[S] of 30000 replicas over 4 steps, for a small and a moderate batch (finite-B terms of order 1 at B = 4)."""
    P = exact.problem
    K = P.kmul(np.eye(P.n))
    for B in (4, 40):
        rng = np.random.default_rng(B)
        e = np.repeat(P.e0[None, :], 30000, axis=0)
        t, ex = exact.evolve(0.3, B, 0.3 * np.arange(1, 5))
        for k in range(4):
            e -= (0.3 / exact.om) * (P.sampled_gradient(e, B, rng) @ K)
            E, S = P.energy(e)
            assert abs(E.mean() - ex[k, 0] - ex[k, 1]) < 5 * E.std() / np.sqrt(len(E))
            assert abs(S.mean() - ex[k, 2]) < 5 * S.std() / np.sqrt(len(S))


def test_dense_kernel_path(exact):
    """a dense kernel matrix given by the caller gives the same moments as the Walsh form of the infinite-width kernel."""
    P = exact.problem
    D = ExactMoments(P, K=P.kmul(np.eye(P.n)), omega=exact.om)
    assert np.isclose(D.threshold()[0], exact.threshold()[0], rtol=1e-6)
    assert np.isclose(D.decoupled_threshold(), exact.decoupled_threshold(), rtol=1e-8)
    t = np.array([1.0, 3.0, 10.0])
    assert np.allclose(D.evolve(0.3, 30, t)[1], exact.evolve(0.3, 30, t)[1], rtol=1e-6)


def test_thresholds(exact):
    """The Perron eigenvalue against plain power iteration; the radius is 1 at the threshold of a finite step; the decoupled
    estimate against its Lanczos form (theory.py: rho_c = E_{x~p} int |W exp(-2 M t) v_x|^2 dt, v_x = K^1/2 delta_x)."""
    P, om = exact.problem, exact.om
    rho_c, w = exact.threshold()
    G = exact._gain_continuum()
    v = exact.p.copy()
    for _ in range(400):
        v = exact._response(G, v)
        lam, v = v.sum(), v / v.sum()
    assert np.isclose(rho_c, lam, rtol=1e-6) and np.allclose(w, v, atol=1e-6)
    rho3 = exact.threshold(0.3)[0]
    assert np.isclose(exact.radius(0.3, 0.3 * rho3)[0], 1, atol=2e-3)
    lanczos = 0.0
    for x in range(P.n):
        d = np.zeros((1, P.n))
        d[0, x] = 1
        vx = P.kmul_sqrt(d)[0]
        th, c, Gram = P.lanczos(vx - vx.mean(), P.n - 1, gram=True)
        L = 2 * (th[:, None] + th[None, :]) / om
        ok = L > 1e-9
        lanczos += exact.p[x] * np.sum((4 * np.outer(c, c) * Gram / om**2)[ok] / L[ok])
    assert np.isclose(exact.decoupled_threshold(), lanczos, rtol=1e-5)
    assert exact.p @ exact.response_per_configuration() < rho_c < exact.response_per_configuration().max()


def test_large_rho(exact):
    """first order in 1/rho: against the full recursion at a very large batch, and the sampled form against the dense one."""
    t = np.array([1.0, 3.0, 10.0])
    tk, lr = exact.large_rho(0.3, t)
    B = 3e6
    assert np.allclose(lr[:, 0], exact.evolve(0.3, B, t)[1][:, 1] * B / 0.3, rtol=1e-3)
    s = large_rho_sampled(exact.problem, exact.om, [0.3], t[:2], configs=40, per_decade=2, steps=63, seed=0)[0.3]
    assert np.allclose(s['t'], tk[:2])
    assert np.allclose(s['E_gd'], lr[:2, 2], rtol=1e-9) and np.allclose(s['S_gd'], lr[:2, 3], rtol=1e-9)
    assert np.all(np.abs(s['exact'] - lr[:2, 0]) < 5 * s['exact_se'] + 0.1 * lr[:2, 0])
    assert np.all(np.abs(s['decoupled'] - lr[:2, 1]) < 5 * s['decoupled_se'] + 0.1 * lr[:2, 1])
