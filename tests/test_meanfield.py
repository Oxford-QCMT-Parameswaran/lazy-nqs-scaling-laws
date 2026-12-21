"""All-to-all TFIM: the permutation-symmetric infinite-width solution against dense full-space calculations,
and the MLP with its matrix-free kernel product and frozen-kernel Lanczos on the whole basis."""

import mpmath as mp
import numpy as np
import pytest

from lazynqs import meanfield, models, spectral, walsh
from lazynqs.kernel import KernelSpec, kappa_table

KERN = 'h1_flat_relu'


def dense_flow(d, J, K, taus, om_max):
    """Linearised frozen flow on the whole basis by dense diagonalisation: E_lin(taus) (total energy error) and the
    largest rate that carries weight."""
    od = models.orbits('aatfim', d)
    E0, v, _ = models.ground_state(models.symmetrised(models.hamiltonian('aatfim', d, J, orbit_data=od), od[3]))
    psi = (v / np.sqrt(od[3]))[od[2]]
    H = models.hamiltonian('aatfim', d, J).toarray()
    B = psi[:, None] * (H - E0 * np.eye(len(H))) * psi[None, :]
    b, V = np.linalg.eigh((B + B.T) / 2)
    R = (V * np.sqrt(np.clip(b, 0, None))) @ V.T
    om, Q = np.linalg.eigh(R @ K @ R)
    om = np.clip(om, 0, None)
    e0 = -np.log(psi)
    e0 -= np.sum(psi**2 * e0)               # drop the constant (null direction of B): R has ~1e-8 rounding components along it
    c2 = (Q.T @ (R @ e0))**2
    return spectral.energy_curve(om / om_max, c2, taus, 1), om[c2 > 1e-20 * c2.sum()].max(), E0, c2.sum()


def test_hamiltonian_in_the_dicke_basis():
    d, J = 9, 0.7
    diag, off = meanfield.hamiltonian(d, J)
    Hd = np.diag([float(x) for x in diag]) + np.diag([float(x) for x in off], 1) + np.diag([float(x) for x in off], -1)
    full = np.linalg.eigvalsh(models.hamiltonian('aatfim', d, J).toarray())
    assert abs(np.linalg.eigvalsh(Hd)[0] - full[0]) < 1e-12


@pytest.mark.parametrize('kern', [KERN, 'h2_flat_relu_sb0.5'])
def test_walsh_eigenvalues(kern):
    d = 8
    spec = KernelSpec.parse(kern)
    kap = kappa_table(d, spec)
    idx = np.arange(1 << d)
    assert max(abs(kap[idx[models.popcount(idx, d) == w][0]] - float(meanfield.kappa(1 - mp.mpf(2 * w) / d, spec))) for w in range(d + 1)) < 1e-14
    khat = kap.copy()
    walsh.fwht(khat)
    order = models.popcount(idx, d)
    lam = meanfield.walsh_eigenvalues(d, spec, range(d + 1))
    for l in range(d + 1):
        assert np.max(np.abs(khat[order == l] - float(lam[l]))) < 1e-12 * khat[0]


@pytest.mark.parametrize('d, J', [(8, 0.6), (10, 0.3), (10, 0.9)])
def test_symmetric_sector_is_the_full_space_flow(d, J):
    sol = meanfield.solve(d, J, KERN, L=d, rel=20)
    idx = np.arange(1 << d)
    K = kappa_table(d, KernelSpec.parse(KERN))[idx[:, None] ^ idx[None, :]]
    taus = 10.**np.arange(0, 3.01, .5)
    dense, om_max, E0, q0 = dense_flow(d, J, K, taus, float(sol['om_max']))
    assert abs(float(sol['E0']) - E0) < 1e-11 and abs(float(sol['q0']) / q0 - 1) < 1e-10
    assert abs(float(sol['om_max']) / om_max - 1) < 1e-10
    mine = meanfield.curve(sol, taus)
    # the dense float64 reference has a rounding floor near 1e-12 of the initial error (its exact level depends on the BLAS threads)
    assert np.all(np.abs(mine - dense) < 1e-6 * dense + 1e-11 * dense[0])


def test_exponential_kernel():
    """K(x, y) = exp(x.y / d): closed-form eigenvalues against the Walsh transform of its table, and the symmetric-sector flow
    against the dense flow on all 2^d configurations."""
    d, J = 8, 0.5
    idx = np.arange(1 << d)
    S = models.spins(idx, d).astype(float)
    table = np.exp(S @ S[0] / d)                                        # K(x, x_0) for every x: a function of x xor x_0 only
    khat = table.copy()
    walsh.fwht(khat)
    order = models.popcount(idx, d)
    for l in range(d + 1):
        assert np.max(np.abs(khat[order == l] - float(meanfield.exp_kernel_eigenvalue(d, l)))) < 1e-12 * khat[0]
    sol = meanfield.solve(d, J, meanfield.EXP, L=d, rel=20)
    taus = 10.**np.arange(0, 3.01, .5)
    dense, om_max, E0, q0 = dense_flow(d, J, np.exp(S @ S.T / d), taus, float(sol['om_max']))
    assert abs(float(sol['q0']) / q0 - 1) < 1e-10 and abs(float(sol['om_max']) / om_max - 1) < 1e-10
    assert np.all(np.abs(meanfield.curve(sol, taus) - dense) < 1e-6 * dense + 1e-11 * dense[0])


def test_truncation_and_precision():
    """Cutting the orders above L changes the rates of the kept modes by about lambda_{L+2} / lambda_L (~ d^-2 here), so
    the curve changes by less than a per cent while the order-L modes decay; more digits change nothing that is resolved."""
    full = meanfield.solve(48, 0.6, KERN, rel=25)
    short = meanfield.solve(48, 0.6, KERN, L=8, rel=25)
    finer = meanfield.solve(48, 0.6, KERN, rel=25, dps=150)
    taus = 10.**np.arange(0, 4.01, 1)
    assert np.max(np.abs(meanfield.curve(short, taus) / meanfield.curve(full, taus) - 1)) < 5e-3
    for l, v in full['plateau'].items():
        if v > mp.mpf(10)**-60:
            assert abs(v / finer['plateau'][l] - 1) < 1e-20
    assert abs(full['om_max'] / finer['om_max'] - 1) < 1e-30


jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)
jnp = jax.numpy
from lazynqs import frozen, network  # noqa: E402

from lazynqs.run import train_network  # noqa: E402


@pytest.mark.parametrize('kern, n', [(KERN, 64), ('h2_flat_relu_sb0.5', 48)])
def test_mlp_kernel_product(kern, n):
    d = 8
    net = network.MLP(d, n, KernelSpec.parse(kern))
    P = net.init(jax.random.PRNGKey(0))
    assert sum(int(np.prod(v.shape)) for v in P.values()) == net.n_params()
    S = models.spins(models.basis('aatfim', d), d)
    K = network.jacobian_ntk(net, P, S)
    V = np.random.default_rng(0).standard_normal((len(S), 3))
    assert np.abs(np.asarray(network.ntk_product(net, P, S, chunk=100)(jnp.asarray(V))) - K @ V).max() < 1e-12 * np.abs(K @ V).max()


def test_mlp_kernel_approaches_infinite_width():
    d = 8
    spec = KernelSpec.parse(KERN)
    S = models.spins(models.basis('aatfim', d), d)
    idx = np.arange(1 << d)
    K_inf = kappa_table(d, spec)[idx[:, None] ^ idx[None, :]]
    dist = [np.linalg.norm(network.jacobian_ntk(net, net.init(jax.random.PRNGKey(1)), S) - K_inf) / np.linalg.norm(K_inf)
            for net in (network.MLP(d, 256, spec), network.MLP(d, 4096, spec))]
    assert dist[1] < 0.06 and dist[1] < 0.4 * dist[0]


@pytest.mark.parametrize('d, n', [(8, 8), (10, 32), (10, 64)])
def test_mlp_jacobian_rank_by_parity(d, n):
    """Without biases relu(z) = (z + |z|) / 2, so the odd part of the network is linear in x: on the 2^d configurations the
    Jacobian has rank d on odd functions and at most min(n d, 2^(d-1)) on even ones (the second-layer weights add nothing, by the
    homogeneity of relu; a few units whose sign patterns overlap on a small cube lose a little more).  A frozen kernel can
    therefore fit the even target -log psi* only if n d >= 2^(d-1)."""
    net = network.MLP(d, n, KernelSpec.parse(KERN))
    P = net.init(jax.random.PRNGKey(0))
    S = models.spins(models.basis('aatfim', d), d)
    from jax.flatten_util import ravel_pytree
    flat, unravel = ravel_pytree(P)
    Jac = np.asarray(jax.jacobian(lambda th: net(unravel(th), jnp.asarray(S)))(flat))
    flip = (1 << d) - 1 - np.arange(1 << d)                          # index of the configuration with every spin flipped
    rank = lambda A: np.linalg.matrix_rank(A, tol=1e-10 * np.linalg.norm(A, 2))
    assert np.array_equal(S[flip], -S)
    assert rank((Jac - Jac[flip]) / 2) == d
    bound = min(n * d, 1 << (d - 1))
    assert 0.9 * bound <= rank((Jac + Jac[flip]) / 2) <= bound


def test_finite_width_lanczos_is_the_dense_flow():
    d, couplings = 8, (0.3, 0.9)
    net = network.MLP(d, 32, KernelSpec.parse(KERN))
    P = net.init(jax.random.PRNGKey(0))
    S = models.spins(models.basis('aatfim', d), d)
    pr = frozen.load_problems('aatfim', d, couplings)
    al, be, q0, top = frozen.lanczos(network.ntk_product(net, P, S), pr, 200, lambda s: None)
    K = network.jacobian_ntk(net, P, S)
    taus = 10.**np.arange(-1, 3.01, .5)
    for c, J in enumerate(couplings):
        curve, om_max = spectral.curve_from_coefficients(al[:, c], be[:, c], float(q0[c]), 1, taus, driver='lapack')
        dense, om_dense, _, q_dense = dense_flow(d, J, K, taus, om_max)
        assert abs(om_max / om_dense - 1) < 1e-10 and abs(float(q0[c]) / q_dense - 1) < 1e-10
        ok = dense > 1e-12 * dense[0]
        assert np.max(np.abs(curve[ok] / dense[ok] - 1)) < 1e-8


def test_mlp_training_step_follows_the_energy_gradient():
    import argparse
    d, J = 8, 0.6
    a = argparse.Namespace(model='aatfim', N=d, par=J, kern=KERN, C=0, arch='mlp', width=48, mode='learn', gamma0=1.0, ns=0, om_max=0.05,
                           compute='f64', chunk=100)
    pr = train_network.load_problem('aatfim', d, J)
    net = train_network.network(a, KernelSpec.parse(KERN))
    g_all, step, _ = train_network.build(a, net, pr)
    P0 = net.init(jax.random.PRNGKey(0))
    g0 = g_all(P0)
    P = {k: w + 0.3 * jax.random.normal(jax.random.PRNGKey(i), w.shape) for i, (k, w) in enumerate(P0.items())}
    S = jnp.asarray(pr['spins'])
    H = jnp.asarray(models.hamiltonian('aatfim', d, J).toarray())
    scale = 1 / (a.gamma0 * np.sqrt(net.width))

    def energy(Q):
        psi = jnp.exp((net(Q, S) - g0) * scale)
        return psi @ H @ psi / (psi @ psi)

    grad = jax.grad(energy)(P)
    lr = 0.37
    P1, _, E, _ = step(P, jax.random.PRNGKey(5), lr, P0, g0)
    assert abs(float(E) - float(energy(P))) < 1e-12
    assert max(float(jnp.max(jnp.abs(P1[k] - P[k] + lr * grad[k]))) for k in P) < 1e-10 * max(float(jnp.max(jnp.abs(lr * grad[k]))) for k in P)
