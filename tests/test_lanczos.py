"""Matrix-free Lanczos (CPU) against the dense analysis and against stored runs (reference/lanczos_runs.json)."""
import json
from pathlib import Path

import numpy as np
import pytest

from lazynqs import dense, lanczos, models, spectral, walsh
from lazynqs.kernel import KernelSpec, kappa_table

REFERENCE = json.loads((Path(__file__).resolve().parent / 'reference' / 'lanczos_runs.json').read_text())
quiet = lambda s: None


def lanczos_curve(model, N, par, name, kmax=4000, force_lanczos_ground=False):
    P = lanczos.Problem(model, N)
    P.force_lanczos = force_lanczos_ground
    P.set_par(par)
    ground = P.ground(log=quiet)
    khat = walsh.kernel_eigenvalues(kappa_table(N, KernelSpec.parse(name), threads=2))
    meta, arrays = lanczos.lanczos_run(P, khat, kmax, quiet)
    return P, ground, meta, arrays


def test_fwht():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1 << 15)
    H = np.array([[1.]])
    for _ in range(5):
        H = np.block([[H, H], [H, -H]])
    z = x[:32].copy()
    walsh.fwht(z)
    assert np.max(np.abs(z - H @ x[:32])) < 1e-13
    y = x.copy()
    walsh.fwht(y)
    walsh.fwht(y)
    assert np.max(np.abs(y / x.size - x)) < 1e-12      # W W = 2^N (uses the blocked passes: 2^15 > cache block)


@pytest.mark.parametrize('model, N, par', [('tfim', 10, 1.0), ('xxz', 10, 0.5)])
def test_matrix_free_operators(model, N, par):
    """H, the kernel product and the ground state against the explicit sparse / dense matrices."""
    rng = np.random.default_rng(1)
    P = lanczos.Problem(model, N)
    P.set_par(par)
    H = models.hamiltonian(model, N, par)
    v = rng.normal(size=P.n)
    out = np.empty(P.n)
    P.H(v, out)
    assert np.max(np.abs(out - H @ v)) < 1e-12
    kappa = kappa_table(N, KernelSpec.parse('h4_poly3_relu'))
    K = kappa[P.states[:, None] ^ P.states[None, :]]
    P.K(v, walsh.kernel_eigenvalues(kappa.copy()), out)
    assert np.max(np.abs(out - K @ v)) < 1e-10
    ground = P.ground(log=quiet)
    E0, psi, _ = models.ground_state(models.symmetrised(H))
    assert abs(ground['E0'] - E0) < 1e-10 and np.max(np.abs(P.psi / psi - 1)) < 1e-8
    P.B(v, out)
    assert np.max(np.abs(out - psi * (H @ (psi * v) - E0 * psi * v))) < 1e-10


def test_two_pass_ground_state_solver():
    """The Lanczos ground-state solver used at N >= 27 gives the ARPACK result (N = 12: the symmetric sector must be larger
    than the 300 Lanczos steps of one cycle)."""
    a, ga, _, _ = lanczos_curve('tfim', 12, 1.0, 'h4_poly3_relu', kmax=10)
    b, gb, _, _ = lanczos_curve('tfim', 12, 1.0, 'h4_poly3_relu', kmax=10, force_lanczos_ground=True)
    assert abs(ga['E0'] - gb['E0']) < 1e-10 and np.max(np.abs(a.psi / b.psi - 1)) < 1e-8


@pytest.mark.parametrize('model, N, par, name', [('tfim', 10, 0.7, 'h3_poly1.5_relu'), ('tfim', 11, 1.3, 'h4_exp3_relu'), ('xxz', 12, 1.0, 'h4_poly3_relu'),
                                                 ('tfim', 12, 1.0, 'h2_exp1_relu_sb0.5'), ('xxz', 12, 0.5, 'h4_exp3_relu')])
def test_against_dense(model, N, par, name):
    od = models.orbits(model, N)
    M = dense.metric_root(models.hamiltonian(model, N, par, 'op', od), od[3])
    Ks, _ = dense.symmetric_kernel(kappa_table(N, KernelSpec.parse(name)), od)
    dense_meta, dense_arrays = dense.analyse(Ks, M, N)
    _, ground, meta, arrays = lanczos_curve(model, N, par, name)
    assert abs(ground['E0'] - M['E0']) < 1e-9
    assert abs(meta['om_max'] / dense_meta['om_max'] - 1) < 1e-7 and abs(meta['q0'] / dense_meta['q0'] - 1) < 1e-7
    taus = spectral.time_grid()
    if dense_arrays['El'][taus <= 1e4][-1] > 1e-9 * dense_arrays['El'][0]:      # (a gapped small chain is at rounding level by then)
        assert abs(meta['fits']['100-10000'] - dense_meta['fits']['100-10000']) < 1e-4
    ok = (dense_arrays['El'] > 1e-9 * dense_arrays['El'][0]) & (taus <= 1e6)
    assert np.max(np.abs(arrays['El'][ok] / dense_arrays['El'][ok] - 1)) < 1e-4


@pytest.mark.parametrize('run', sorted(REFERENCE))
def test_against_stored_runs(run):
    """Stored runs of the original code (CPU and GPU) are reproduced: the curve to 1e-6, and the first Lanczos coefficients
    tightly (without reorthogonalisation the later coefficients amplify rounding differences between machines, while the
    quadrature they define stays the same)."""
    stored = REFERENCE[run]
    name = run.split('/')[-1]
    _, ground, meta, arrays = lanczos_curve(stored['model'], stored['N'], stored['par'], name, kmax=stored['k_lanczos'])
    assert abs(ground['E0'] - stored['E0']) < 1e-9
    assert abs(meta['om_max'] / stored['om_max'] - 1) < 1e-8 and abs(meta['q0'] / stored['q0'] - 1) < 1e-8
    assert np.max(np.abs(arrays['al'][:10] / np.array(stored['al10']) - 1)) < 1e-9
    assert np.max(np.abs(arrays['be'][:10] / np.array(stored['be10']) - 1)) < 1e-9
    tl, El = np.array(stored['tl']), np.array(stored['El'])
    idx = np.searchsorted(arrays['tl'], tl * (1 - 1e-9))
    assert np.allclose(arrays['tl'][idx], tl, rtol=1e-12)
    assert np.max(np.abs(arrays['El'][idx] / El - 1)) < 1e-6
    for key in ('100-10000', '1000-100000'):
        assert abs(meta['fits'][key] - stored['fits'][key]) < 1e-4
