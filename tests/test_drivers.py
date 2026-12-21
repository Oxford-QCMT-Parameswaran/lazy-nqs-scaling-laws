"""Smoke tests of the command-line drivers (lazynqs.run) on chains of at most 8 sites, writing into a temporary folder."""
import json

import numpy as np
import pytest

from lazynqs import models, spectral

KERN = 'h3_exp0.6_cos_sb0.5'
quick = pytest.mark.filterwarnings('ignore::RuntimeWarning')      # (log of zero curve values past convergence)


@pytest.fixture(autouse=True)
def restore_jax_config():
    """The JAX drivers switch global JAX settings (x64, random-number scheme) in their process; restore them for later tests."""
    try:
        import jax
    except ImportError:
        yield
        return
    keys = ('jax_enable_x64', 'jax_threefry_partitionable', 'jax_default_matmul_precision')
    keep = {k: getattr(jax.config, k) for k in keys}
    yield
    for k, v in keep.items():
        jax.config.update(k, v)


@quick
def test_infinite_lanczos_agrees_with_infinite_dense(tmp_path):
    """The matrix-free Lanczos flow and the dense diagonalisation of the pinned chain: same omega_max, q0 and curve."""
    from lazynqs.run import infinite_dense, infinite_lanczos
    infinite_lanczos.main(['--N', '8', '--J', '0.5', '2', '--kmax', '300', '--tmax', '1e6', '--threads', '2', '--data', str(tmp_path / 'lz')])
    infinite_dense.main(['--model', 'tfimpin', '--N', '8', '--J', '0.5,2', '--threads', '2', '--data', str(tmp_path / 'dense')])
    for J in (0.5, 2):
        problem = models.problem_tag('tfimpin', 8, J)
        lz = json.loads((tmp_path / 'lz' / problem / f'{KERN}.json').read_text())
        dn = json.loads((tmp_path / 'dense' / problem / f'{KERN}.json').read_text())
        z = np.load(tmp_path / 'dense' / problem / f'{KERN}.npz')
        assert lz['model'] == 'tfimpin' and lz['k'] <= 300
        assert abs(lz['om_max'] / dn['om_max'] - 1) < 1e-8 and abs(lz['q0'] / dn['q0'] - 1) < 1e-8
        t, E = np.array(lz['tl']), np.array(lz['El'])
        ok = (t <= min(lz['tau_converged'], 1e4)) & (E > 1e-10 * E[0])
        dense_E = spectral.energy_curve(z['oo'], z['c2'], t[ok], 8)
        assert np.max(np.abs(E[ok] / dense_E - 1)) < 1e-6


def test_infinite_dense_annni(tmp_path):
    from lazynqs.run import infinite_dense
    infinite_dense.main(['--model', 'annni', '--N', '8', '--J', '1', '--threads', '2', '--data', str(tmp_path)])
    d = json.loads((tmp_path / models.problem_tag('annni', 8, 1.0) / 'h3_poly1_cos.json').read_text())
    assert d['om_max'] > 0 and d['N'] == 8


@quick
def test_frozen_kernel_dense_and_grouped(tmp_path):
    """Both stages (the build in a subprocess), two couplings at once; the scratch kernel file is removed; q0 = <e0, B e0> does not
    depend on the kernel."""
    pytest.importorskip('jax')
    from lazynqs.run import frozen_kernel, infinite_lanczos
    common = ['--model', 'tfimpin', '--N', '8', '--kern', KERN, '--steps', '120', '--block', '64', '--scratch', str(tmp_path),
              '--data', str(tmp_path / 'fk')]
    frozen_kernel.main(common + ['--par', '0.5,2', '--C', '8'])
    frozen_kernel.main(common + ['--par', '0.5', '--C', '8', '--group', '4', '--channels', '4'])
    assert not list(tmp_path.glob('ntk_*'))
    infinite_lanczos.main(['--N', '8', '--J', '0.5', '--kmax', '50', '--threads', '2', '--data', str(tmp_path / 'lz')])
    q0 = json.loads((tmp_path / 'lz' / models.problem_tag('tfimpin', 8, 0.5) / f'{KERN}.json').read_text())['q0']
    for J, name in ((0.5, f'{KERN}_C8_seed0_ntk0'), (2.0, f'{KERN}_C8_seed0_ntk0'), (0.5, f'{KERN}_C8k4_seed0_ntk0')):
        folder = tmp_path / 'fk' / models.problem_tag('tfimpin', 8, J)
        m, z = json.loads((folder / f'{name}.json').read_text()), np.load(folder / f'{name}.npz')
        assert m['om_max'] > 0 and len(z['al']) == len(z['be']) and np.isfinite(m['frobenius_distance_inf'])
        if J == 0.5:
            assert abs(float(z['q0']) / q0 - 1) < 1e-8


def test_train_network_gradient_flow_and_resume(tmp_path):
    """Runge-Kutta-Chebyshev gradient flow (the settings of the paper's runs, a short time): the energy falls; a run stopped
    halfway and resumed in float64 continues the same history."""
    pytest.importorskip('jax')
    from lazynqs.run import train_network
    base = ['--model', 'tfimpin', '--N', '8', '--par', '0.5', '--kern', KERN, '--C', '8', '--gamma0', '0.125', '--ns', '0',
            '--integrator', 'rkc', '--rkc-frac', '0.12', '--rkc-damping', '10', '--chunk', '256', '--om-max', '0.056',
            '--records-per-decade', '4', '--params-per-decade', '1', '--resume', '--data', str(tmp_path)]
    train_network.main(base + ['--compute', 'f32', '--tau-max', '1'])
    train_network.main(base + ['--compute', 'f64', '--tau-max', '10'])
    folder = tmp_path / models.problem_tag('tfimpin', 8, 0.5)
    name = f'{KERN}_C8_learn_g0.125_ns0_seed0'
    z = np.load(folder / f'{name}.npz')
    h = {str(c): z['history'][:, i] for i, c in enumerate(z['columns'])}
    assert abs(h['tau'][-1] - 10) < 1e-9 and np.all(np.diff(h['tau']) > 0)
    assert h['energy_error'][-1] < 0.1 * h['energy_error'][0]
    assert [r['compute'] for r in json.loads(str(z['meta']))['resumes']] == ['f64']
    assert (folder / f'{name}_params_tau1.npz').exists() and (folder / f'{name}_ckpt.npz').exists()
    with pytest.raises(SystemExit):                                   # a float64 history is not continued in float32
        train_network.main(base + ['--compute', 'f32', '--tau-max', '100'])


def test_train_network_minsr(tmp_path):
    pytest.importorskip('jax')
    from lazynqs.run import train_network
    train_network.main(['--model', 'tfimpin', '--N', '8', '--par', '2', '--kern', KERN, '--C', '8', '--gamma0', '0.125',
                        '--optimizer', 'minsr', '--eta', '0.01', '--eta-max', '0.01', '--rise', '1e9', '--integrator', 'euler',
                        '--tau-min', '0.01', '--tau-max', '0.3', '--chunk', '256', '--minsr-lambda', '1e-4', '--ns', '32',
                        '--om-max', '0.05', '--data', str(tmp_path)])
    z = np.load(tmp_path / models.problem_tag('tfimpin', 8, 2.0) / f'{KERN}_C8_learn_g0.125_ns32_seed0_minsr_l0.0001.npz')
    h = {str(c): z['history'][:, i] for i, c in enumerate(z['columns'])}
    assert abs(h['step'][-1] - h['tau'][-1] / 0.01) < 1e-6 and h['energy_error'][-1] < 0.5 * h['energy_error'][0]   # MinSR: tau = 0.01 steps


def test_batch_sgd(tmp_path):
    from lazynqs.run import batch_sgd
    batch_sgd.main(['--model', 'tfimpin', '--N', '8', '--par', '0.5', '--kern', KERN, '--eta', '0.3', '--rho', '0,100', '--R', '2',
                    '--tau-max', '100', '--data', str(tmp_path)])
    folder = tmp_path / models.problem_tag('tfimpin', 8, 0.5)
    for rho in (0, 100):
        z = np.load(folder / f'{KERN}_eta0.3_rho{rho}_seed0.npz')
        m = json.loads((folder / f'{KERN}_eta0.3_rho{rho}_seed0.json').read_text())
        E = np.nanmean(z['E'], axis=0)
        assert E[-1] < 1e-3 * E[0] and m['B'] == (0 if rho == 0 else 30)


def test_noise_kernel(tmp_path):
    from lazynqs.run import noise_kernel
    noise_kernel.main(['--model', 'tfimpin', '--N', '8', '--par', '0.5', '--kern', KERN, '--deflate', '40', '--steps', '40',
                       '--vectors', '4', '--tmax', '1e4', '--derived', str(tmp_path)])
    d = json.loads((tmp_path / f'noise_kernel_tfimpin_N8_J0.5_{KERN}.json').read_text())
    t, Nk = np.array(d['t']), np.array(d['Nk'])
    assert abs(t[-1] / 1e4 - 1) < 1e-9 and np.all(Nk[t <= d['t_converged']] > 0) and d['modes'] > 0
