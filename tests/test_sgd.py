"""Frozen-kernel VMC with Monte Carlo gradients (lazynqs.sgd) against dense matrices at N = 6."""
import numpy as np
import pytest
import scipy.linalg as sl

from lazynqs.kernel import KernelSpec, kappa_table
from lazynqs.sgd import LinearisedVMC, run


@pytest.fixture(scope='module', params=[0.5, 1.0])
def problem(request):
    return LinearisedVMC(6, request.param)


def dense(P):
    idx = np.arange(P.n)
    kappa = kappa_table(P.N, KernelSpec.parse(P.kern))
    K = kappa[idx[:, None] ^ idx[None, :]]
    Bm = P.psi[:, None] * (P.H.toarray() - P.E0 * np.eye(P.n)) * P.psi[None, :]
    return K, Bm


def test_kernel_product(problem):
    K, _ = dense(problem)
    v = np.random.default_rng(0).standard_normal((3, problem.n))
    assert np.allclose(problem.kmul(v), v @ K, atol=1e-12 * np.abs(K).max() * problem.n)


def test_energy_residual_gradient(problem):
    _, Bm = dense(problem)
    e = np.random.default_rng(1).standard_normal((2, problem.n))
    E, S = problem.energy(e)
    assert np.allclose(E, np.einsum('rx,xy,ry->r', e, Bm, e) / problem.N, rtol=1e-12)
    assert np.allclose(problem.exact_gradient(e), 2 * e @ Bm, atol=1e-12)
    l = problem.residual(e) / problem.psi                           # linearised local energy: zero mean under psi*^2
    assert np.allclose(np.sum(problem.psi**2 * l, axis=1), 0, atol=1e-11)


def test_sampled_gradient_mean(problem):
    """The batch-centred estimator (the standard VMC covariance estimate) has mean (1 - 1/B) x the exact gradient:
    E[g(x)] = 2 p(x) l(x) - (2/B) p(x) l(x) - (2/B)(B - 1) p(x) sum_y p(y) l(y), and the last sum vanishes at linear order."""
    rng = np.random.default_rng(2)
    e = problem.e0[None, :] + 0.1 * rng.standard_normal((1, problem.n))
    exact = problem.exact_gradient(e)[0]
    reps, B = 40000, 8
    acc = np.zeros(problem.n)
    for _ in range(reps // 1000):
        acc += problem.sampled_gradient(np.repeat(e, 1000, axis=0), B, rng).sum(0)
    mean = acc / reps
    assert np.abs(mean - (1 - 1 / B) * exact).max() < 0.05 * np.abs(exact).max()


def test_full_batch_descent_follows_the_flow(problem):
    """gradient descent with a small step reproduces E(tau) of the exact flow de/dtau = -2 K Bm e."""
    K, Bm = dense(problem)
    om = problem.omega_max()
    taus = np.array([0.5, 2.0, 8.0])
    E, _, d = run(problem, 0.005 / om, 0, taus / om)
    exact = [problem.e0 @ sl.expm(-2 * Bm @ K * t / om) @ Bm @ sl.expm(-2 * K @ Bm * t / om) @ problem.e0 / problem.N for t in taus]
    assert np.isnan(d)
    assert np.allclose(E[0], exact, rtol=0.02)


def test_rate_density(problem):
    """stochastic Lanczos quadrature against the dense spectrum: moments and a decaying function of the rates."""
    K, Bm = dense(problem)
    w = np.clip(np.linalg.eigvals(K @ Bm).real, 0, None)
    nodes, weights = problem.rate_density(steps=40, vectors=400, seed=3)
    om = problem.omega_max()
    for f in (lambda x: x, lambda x: x**2, lambda x: x**2 * np.exp(-4 * x / om * 10)):
        assert np.isclose(np.sum(weights * f(nodes)), np.sum(f(w)), rtol=0.05)


def test_rates(problem):
    K, Bm = dense(problem)
    w = np.sort(np.linalg.eigvals(K @ Bm).real)
    assert np.isclose(problem.rate_sum(), np.trace(K @ Bm), rtol=1e-10)
    assert np.isclose(problem.omega_top(its=2000), w[-1], rtol=1e-6)
    # omega_max: top rate with weight on the (symmetric) target
    lam, V = np.linalg.eigh(sl.sqrtm(Bm).real @ K @ sl.sqrtm(Bm).real)
    c = (V.T @ sl.sqrtm(Bm).real @ problem.e0)**2
    assert np.isclose(problem.omega_max(), lam[c > 1e-20 * c.sum()].max(), rtol=1e-8)


def test_lanczos_response(problem):
    """Lanczos from v = K^1/2 delta_x: the quadratic form v^T M exp(-4 M s) v (noise kernel of the energy) and
    |W exp(-2 M s) v|^2, W = (H - E0) D K^1/2 (noise kernel of the local-energy variance), against dense matrices."""
    K, Bm = dense(problem)
    Kh = sl.sqrtm(K).real
    M = Kh @ Bm @ Kh
    W = (problem.H.toarray() - problem.E0 * np.eye(problem.n)) @ np.diag(problem.psi) @ Kh
    om = problem.omega_max()
    for x in (0, 5, 42):
        d = np.zeros((1, problem.n))
        d[0, x] = 1.0
        v = problem.kmul_sqrt(d)[0]
        assert np.allclose(v, Kh[:, x], atol=1e-10 * np.abs(Kh).max())
        v -= v.mean()
        th, c, G = problem.lanczos(v, 50, gram=True)
        for s in (0.0, 0.3 / om, 3.0 / om, 30.0 / om):
            a = sl.expm(-2 * M * s) @ v
            assert np.isclose(np.sum(c**2 * th * np.exp(-4 * th * s)), a @ M @ a, rtol=1e-6)
            y = c * np.exp(-2 * th * s)
            assert np.isclose(y @ G @ y, np.sum((W @ a)**2), rtol=1e-6)
