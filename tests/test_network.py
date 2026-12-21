"""Finite-width LCN (lazynqs.network) and the drivers train_network and frozen_kernel (lazynqs.run), on an 8-site chain."""
import argparse

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jax.config.update('jax_enable_x64', True)
jnp = jax.numpy

from lazynqs import models, network, spectral  # noqa: E402
from lazynqs.kernel import KernelSpec, kappa_table  # noqa: E402

from lazynqs.run import frozen_kernel  # noqa: E402
from lazynqs.run import train_network  # noqa: E402

N, J, KERN = 8, 1.0, 'h4_poly3_relu'


def trainer_args(**changes):
    a = dict(model='tfim', N=N, par=J, kern=KERN, C=24, mode='learn', gamma0=1.0, ns=0, om_max=0.0398206761, compute='f64', chunk=100,
             optimizer='gd', minsr_lambda=1e-4)
    a.update(changes)
    return argparse.Namespace(**a)


@pytest.fixture(scope='module')
def problem():
    return train_network.load_problem('tfim', N, J)


@pytest.mark.parametrize('name, n_sites, C', [('h4_poly3_relu', 6, 6), ('h3_exp2_gelu_sb0.5', 6, 5), ('h2_poly1.5_relu_sw2', 5, 7)])
def test_layerwise_ntk_is_the_jacobian_ntk(name, n_sites, C):
    net = network.LCN(n_sites, C, KernelSpec.parse(name))
    P = net.init(jax.random.PRNGKey(1))
    assert sum(int(np.prod(w.shape)) for w in P.values()) == net.n_params()
    S = models.spins(models.basis('tfim', n_sites), n_sites)
    assert np.max(np.abs(network.empirical_ntk(net, P, S, block=16, chunk=24) - network.jacobian_ntk(net, P, S))) < 1e-12


def test_ntk_approaches_the_infinite_width_kernel():
    spec = KernelSpec.parse(KERN)
    idx = models.basis('tfim', N)
    K_inf = kappa_table(N, spec)[idx[:, None] ^ idx[None, :]]
    S = models.spins(idx, N)
    distance = []
    for C in (32, 512):
        net = network.LCN(N, C, spec)
        K = network.empirical_ntk(net, net.init(jax.random.PRNGKey(0)), S, block=64, chunk=64)
        distance.append(np.linalg.norm(K - K_inf) / np.linalg.norm(K_inf))
    assert distance[1] < 0.1 and distance[1] < 0.4 * distance[0]     # fluctuations ~ C^-1/2


def test_float32_network_arithmetic_stays_float32():
    net = network.LCN(N, 8, KernelSpec.parse(KERN))
    P = jax.tree_util.tree_map(lambda w: w.astype(jnp.float32), net.init(jax.random.PRNGKey(0)))
    assert net(P, jnp.asarray(models.spins(models.basis('tfim', N), N))).dtype == jnp.float32


def test_exact_gradient_step_follows_the_energy_gradient(problem):
    a = trainer_args()
    net = network.LCN(N, a.C, KernelSpec.parse(KERN))
    g_all, step, _ = train_network.build(a, net, problem)
    P0 = net.init(jax.random.PRNGKey(0))
    g0 = g_all(P0)
    P = {k: w + 0.3 * jax.random.normal(jax.random.PRNGKey(i), w.shape) for i, (k, w) in enumerate(P0.items())}
    S = jnp.asarray(problem['spins'])
    H = jnp.asarray(models.hamiltonian('tfim', N, J).toarray())
    scale = 1 / (a.gamma0 * np.sqrt(net.width))

    def energy(Q):
        psi = jnp.exp((net(Q, S) - g0) * scale)
        return psi @ H @ psi / (psi @ psi)

    grad = jax.grad(energy)(P)
    lr = 0.37
    P1, _, E, _ = step(P, jax.random.PRNGKey(5), lr, P0, g0)
    assert abs(float(E) - float(energy(P))) < 1e-12
    scale_of_step = max(float(jnp.max(jnp.abs(lr * grad[k]))) for k in P)
    assert max(float(jnp.max(jnp.abs(P1[k] - P[k] + lr * grad[k]))) for k in P) < 1e-10 * scale_of_step


def test_linearised_run_is_the_frozen_kernel_flow(problem):
    """Linearised network with the exact gradient = function-space flow df = -(eta / omega_max) K grad_f E with its NTK."""
    a = trainer_args(mode='linearised')
    net = network.LCN(N, a.C, KernelSpec.parse(KERN))
    g_all, step, measure = train_network.build(a, net, problem)
    P0 = net.init(jax.random.PRNGKey(0))
    g0 = g_all(P0)
    K = network.empirical_ntk(net, P0, problem['spins'], block=64, chunk=64)
    H = models.hamiltonian('tfim', N, J).toarray()
    eta = 0.05
    lr = eta * a.gamma0**2 * net.width / a.om_max
    f = np.zeros(len(K))
    P, key = P0, jax.random.PRNGKey(1)
    for _ in range(200):
        psi = np.exp(f)
        p = psi**2 / np.sum(psi**2)
        eloc = (H @ psi) / psi
        E_flow = p @ eloc
        f = f - (eta / a.om_max) * K @ (2 * p * (eloc - E_flow))
        P, key, E, _ = step(P, key, lr, P0, jnp.zeros(len(K)))
        assert abs(float(E) - E_flow) < 1e-11
    assert np.max(np.abs(np.asarray(measure(P, P0, jnp.zeros(len(K)), jnp.asarray(problem['psi']))[3]) - f)) < 1e-11


def test_sgd_follows_the_exact_gradient(problem):
    net = network.LCN(N, 24, KernelSpec.parse(KERN))
    P0 = net.init(jax.random.PRNGKey(0))
    errors = {}
    for ns in (0, 1024):
        a = trainer_args(ns=ns, compute='f32')
        g_all, step, _ = train_network.build(a, net, problem)
        g0 = g_all(P0)
        P, key = P0, jax.random.PRNGKey(2)
        for _ in range(300):
            P, key, E, _ = step(P, key, 1e-3 * a.gamma0**2 * net.width / a.om_max, P0, g0)
        errors[ns] = (float(E) - problem['E0']) / N
    assert 0 < errors[0] < 0.1                                       # well below the initial 0.23
    assert abs(errors[1024] / errors[0] - 1) < 0.2


def run_args_default(**changes):
    a = dict(model='tfim', N=N, par=J, kern=KERN, C=24, mode='learn', gamma0=1.0, ns=0, om_max=0.0398206761, compute='f64', chunk=100, eta=1e-6, eta_max=0.2,
             eta_min=1e-9, rise=1.05, grow_per_decade=2, tau_min=1e-4, tau_max=0.1, floor=1e-12, records_per_decade=20, f_per_decade=5, params_per_decade=0,
             start_from='', seed=0, ckpt_every=1e9, wall=0., resume=False, tag='', arch='lcn', width=0, data='', group=0,
             integrator='euler', eta_stiff=1., rkc_from=1., rkc_frac=0.06, rkc_safety=1.3, rkc_damping=2. / 13, rkc_power=3, rkc_eps=3e-5,
             rkc_hmin=1. / 64)
    a.update(changes)
    return argparse.Namespace(**a)


def history(path):
    z = np.load(path)
    return {str(c): z['history'][:, i] for i, c in enumerate(z['columns'])}


def test_saved_states_resume_and_frozen_continuation(tmp_path):
    run_args = lambda **c: run_args_default(data=str(tmp_path), **c)
    folder = tmp_path / models.problem_tag('tfim', N, J)
    train_network.run(run_args(tag='full', params_per_decade=1))                     # state saved at tau = 0.01 (and 0.1)
    full = history(folder / 'full.npz')
    state = folder / 'full_params_tau0.01.npz'
    assert state.exists()
    at_state = full['energy_error'][np.argmin(np.abs(full['tau'] - 0.01))]
    # resume: stop at tau = 0.01, continue to 0.1
    train_network.run(run_args(tag='parts', tau_max=0.01))
    train_network.run(run_args(tag='parts', resume=True))
    parts = history(folder / 'parts.npz')
    assert len(parts['tau']) == len(full['tau']) and abs(parts['energy_error'][-1] / full['energy_error'][-1] - 1) < 0.05
    # the same network started from the saved state reproduces the run it came from
    train_network.run(run_args(tag='restart', start_from=str(state)))
    restart = history(folder / 'restart.npz')
    assert abs(restart['tau'][0] / 0.01 - 1) < 0.02 and abs(restart['energy_error'][0] / at_state - 1) < 1e-9
    assert abs(restart['energy_error'][-1] / full['energy_error'][-1] - 1) < 0.05
    # kernel frozen at the saved state: continuous there, and a different curve afterwards (the kernel was still changing)
    train_network.run(run_args(tag='frozen', mode='linearised', start_from=str(state)))
    frozen = history(folder / 'frozen.npz')
    assert abs(frozen['energy_error'][0] / at_state - 1) < 1e-9
    assert frozen['energy_error'][-1] < frozen['energy_error'][0] and abs(frozen['energy_error'][-1] / full['energy_error'][-1] - 1) > 0.05


def test_finite_width_lanczos_is_the_dense_frozen_curve(tmp_path):
    """Joint Lanczos for two couplings (through the scratch kernel file) against dense diagonalisations on the whole basis."""
    jax.config.update('jax_threefry_partitionable', True)            # the random scheme of the driver's build, for the same network
    C, couplings = 32, (1.0, 0.7)
    frozen_kernel.main(['--model', 'tfim', '--N', str(N), '--par', ','.join(map(str, couplings)), '--kern', KERN, '--C', str(C), '--seed', '0',
                        '--steps', '250', '--block', '64', '--slabs', '3', '--scratch', str(tmp_path), '--kernel-dtype', 'float32',
                        '--data', str(tmp_path)])
    assert not list(tmp_path.glob('ntk_*'))                           # the scratch kernel file is removed
    net = network.LCN(N, C, KernelSpec.parse(KERN))
    S = models.spins(models.basis('tfim', N), N)
    K = network.jacobian_ntk(net, net.init(jax.random.PRNGKey(0)), S)
    taus = 10**np.arange(-1, 3.01, .25)
    for par in couplings:
        z = np.load(tmp_path / models.problem_tag('tfim', N, par) / f'{KERN}_C{C}_seed0_ntk0.npz')
        El, om_max = spectral.curve_from_coefficients(z['al'], z['be'], float(z['q0']), N, taus, driver='lapack')
        pr = train_network.load_problem('tfim', N, par)
        psi = pr['psi']
        B = psi[:, None] * (models.hamiltonian('tfim', N, par).toarray() - pr['E0'] * np.eye(len(psi))) * psi[None, :]
        b, V = np.linalg.eigh((B + B.T) / 2)
        R = (V * np.sqrt(np.clip(b, 0, None))) @ V.T
        om, Q = np.linalg.eigh(R @ K @ R)
        c2 = (Q.T @ (R @ -np.log(psi)))**2
        dense = spectral.energy_curve(np.clip(om, 0, None) / om[-1], c2, taus, N)
        assert abs(om_max / om[-1] - 1) < 1e-6 and abs(float(z['q0']) / c2.sum() - 1) < 1e-10
        ok = dense > 1e-9 * dense[0]                                  # (below, absolute rounding errors of ~1e-14 dominate)
        assert np.max(np.abs(El - dense)[ok] / dense[ok]) < 1e-4       # K is held in single precision here (--kernel-dtype float32)


@pytest.mark.parametrize('name, n_sites, C, k, channels', [('h3_exp0.6_cos', 6, 8, 4, 4), ('h3_exp1r1_relu_sb0.5', 6, 6, 2, None),
                                                           ('h2_poly1.5_gelu_sw2', 5, 6, 3, 3)])
def test_grouped_ntk_is_the_jacobian_ntk(name, n_sites, C, k, channels):
    net = network.GroupedLCN(n_sites, C, KernelSpec.parse(name), k)
    P = net.init(jax.random.PRNGKey(2))
    assert sum(int(np.prod(w.shape)) for w in P.values()) == net.n_params()
    S = models.spins(models.basis('tfim', n_sites), n_sites)
    K = network.grouped_empirical_ntk(net, P, S, block=16, chunk=24, channels=channels)
    assert np.max(np.abs(K - network.jacobian_ntk(net, P, S))) < 1e-12


def test_grouped_network_with_one_group_is_the_dense_lcn():
    n_sites, C = 6, 5
    spec = KernelSpec.parse('h3_exp0.6_cos')
    dense, grouped = network.LCN(n_sites, C, spec), network.GroupedLCN(n_sites, C, spec, C)
    P = dense.init(jax.random.PRNGKey(3))
    W2 = np.asarray(P['W2']).transpose(0, 2, 1, 3)[:, :, None]                      # [r, c, s, c'] -> [r, s, 1, o = c, i = c']
    W3 = np.asarray(P['W3'])[:, :, :, grouped.perm[3]].transpose(0, 2, 1, 3)[:, :, None]
    Q = dict(v=P['v'], W1=P['W1'], W2=jnp.asarray(W2), W3=jnp.asarray(W3))
    S = jnp.asarray(models.spins(models.basis('tfim', n_sites), n_sites))
    assert np.max(np.abs(np.asarray(grouped(Q, S)) - np.asarray(dense(P, S)))) < 1e-12


@pytest.mark.parametrize('name, n_sites, C', [('h3_exp0.6_cos', 6, 5), ('h3_exp2_gelu_sb0.5', 6, 4)])
def test_sample_ntk_is_the_jacobian_ntk(name, n_sites, C):
    net = network.LCN(n_sites, C, KernelSpec.parse(name))
    P = net.init(jax.random.PRNGKey(4))
    S = models.spins(models.basis('tfim', n_sites), n_sites)[[0, 3, 7, 7, 12, 20]]          # a sample with a repeated configuration
    K = np.asarray(jax.jit(lambda Q, s: network.sample_ntk(net, Q, s))(P, jnp.asarray(S)))
    assert np.max(np.abs(K - network.jacobian_ntk(net, P, S))) < 1e-12


def test_minsr_step_is_the_explicit_formula(problem):
    """One MinSR step of the trainer: theta - eta Obar^T (Obar Obar^T + lambda)^-1 epsbar with the explicit Jacobian on the same samples."""
    from jax.flatten_util import ravel_pytree
    C, M, lam_, eta = 6, 40, 1e-3, 0.02
    a = trainer_args(C=C, optimizer='minsr', minsr_lambda=lam_, ns=M, gamma0=1 / np.sqrt(N * C))
    net = network.LCN(N, C, KernelSpec.parse(KERN))
    g_all, step, measure = train_network.build(a, net, problem)
    P0 = net.init(jax.random.PRNGKey(5))
    ref = g_all(P0)
    key = jax.random.PRNGKey(9)
    P1 = step(P0, key, eta, P0, ref)[0]
    scale = 1.0 / (a.gamma0 * np.sqrt(net.width))
    f = (np.asarray(g_all(P0)) - np.asarray(ref)) * scale
    p = np.exp(2 * (f - f.max())); p /= p.sum()
    n = len(p)
    H = problem
    eloc = H['diag'] + np.bincount(H['row'], weights=H['val'] * np.exp(f[H['col']] - f[H['row']]), minlength=n)
    _, k1 = jax.random.split(key)
    idx = np.clip(np.searchsorted(np.cumsum(p), np.asarray(jax.random.uniform(k1, (M,), jnp.float64))), 0, n - 1)
    flat, unravel = ravel_pytree(P0)
    S = jnp.asarray(problem['spins'])[idx]
    Jac = np.asarray(jax.jacobian(lambda th: net(unravel(th), S))(flat)) * scale
    Ob = (Jac - Jac.mean(0)) / np.sqrt(M)
    eb = (eloc[idx] - eloc[idx].mean()) / np.sqrt(M)
    dtheta = Ob.T @ np.linalg.solve(Ob @ Ob.T + lam_ * np.eye(M), eb)
    assert np.max(np.abs(np.asarray(ravel_pytree(P1)[0]) - (np.asarray(flat) - eta * dtheta))) < 1e-10
