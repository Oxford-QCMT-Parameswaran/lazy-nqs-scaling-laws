"""JAX implementation (run here on whatever device JAX finds, CPU included) against the numba implementation."""
import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')

from lazynqs import gpu, lanczos, spectral, walsh  # noqa: E402
from lazynqs.kernel import KernelSpec, kappa_table  # noqa: E402

quiet = lambda s: None


def test_passes_over_the_array():
    N = 7
    rng = np.random.default_rng(0)
    x = rng.normal(size=1 << N)
    idx = np.arange(1 << N)
    y = x.copy()
    walsh.fwht(y)
    assert np.max(np.abs(np.asarray(gpu.fwht(jnp.asarray(x), N)) - y)) < 1e-12
    assert np.max(np.abs(np.asarray(gpu.flipsum(jnp.asarray(x), N)) - sum(x[idx ^ (1 << i)] for i in range(N)))) < 1e-13
    swaps = sum(np.where(((idx >> i) ^ (idx >> (i + 1))) & 1, x[idx ^ (3 << i)], 0.0) for i in range(N - 1))
    assert np.max(np.abs(np.asarray(gpu.swapsum(jnp.asarray(x), N)) - swaps)) < 1e-13
    reflected = np.array([int(format(k, f'0{N}b')[::-1], 2) for k in idx])
    assert np.array_equal(np.asarray(gpu.reflect_index(N)), reflected)


@pytest.mark.parametrize('name', ['h4_poly3_relu', 'h4_exp3_relu', 'h3_poly1.5_relu_sb0.5'])
def test_kernel_table(name):
    spec = KernelSpec.parse(name)
    assert np.max(np.abs(np.asarray(gpu.kappa_table(10, spec)) - kappa_table(10, spec))) < 1e-13


@pytest.mark.parametrize('model, N, par, name', [('tfim', 10, 1.0, 'h4_poly3_relu'), ('xxz', 10, 1.0, 'h4_poly3_relu'), ('xxz', 12, 0.5, 'h4_exp3_relu')])
def test_against_cpu(model, N, par, name):
    spec = KernelSpec.parse(name)
    P = lanczos.Problem(model, N)
    P.set_par(par)
    ground = P.ground(log=quiet)
    meta, arrays = lanczos.lanczos_run(P, walsh.kernel_eigenvalues(kappa_table(N, spec)), 3000, quiet)
    G = gpu.Problem(model, N)
    psi, g = G.ground(par, quiet)
    assert abs(g['E0'] - ground['E0']) < 1e-9
    psi_sector = np.asarray(psi)[P.states]
    assert np.max(np.abs(psi_sector / P.psi - 1)) < 1e-7
    khat = G.fwht(gpu.kappa_table(N, spec)) / (1 << N)
    gmeta, garrays = gpu.lanczos_run(G, khat, psi, par, g['E0'], 3000, quiet)
    assert abs(gmeta['om_max'] / meta['om_max'] - 1) < 1e-7 and abs(gmeta['q0'] / meta['q0'] - 1) < 1e-7
    assert np.max(np.abs(garrays['al'][:10] / arrays['al'][:10] - 1)) < 1e-8
    taus = spectral.time_grid()
    ok = (arrays['El'] > 1e-9 * arrays['El'][0]) & (taus <= 1e6)
    assert np.max(np.abs(garrays['El'][ok] / arrays['El'][ok] - 1)) < 1e-4
    for key in ('100-10000', '1000-100000'):
        if np.isfinite(meta['fits'][key]) and abs(meta['fits'][key]) < 50:
            assert abs(gmeta['fits'][key] - meta['fits'][key]) < 1e-4
