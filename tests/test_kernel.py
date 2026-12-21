"""Kernel table kappa[z] against explicit position-resolved kernel matrices."""
import numpy as np
import pytest

from lazynqs.kernel import KernelSpec, dual_activation, filter_matrix, kappa_table, second_moment


@pytest.mark.parametrize('name', ['h4_poly3_relu', 'h4_exp3_relu', 'h2_poly1.5_gelu', 'h3_poly1.5_relu_sb0.5', 'h2_flat_erf_sb0.5', 'h3_exp2_cos_sw4', 'h3_exp0.6r3_cos'])
def test_name_round_trip(name):
    assert KernelSpec.parse(name).name == name


@pytest.mark.parametrize('form', ['poly', 'exp', 'flat'])
@pytest.mark.parametrize('bc', ['op', 'pp'])
def test_filter_rows_sum_to_one(form, bc):
    lam = filter_matrix(9, form, 3.0, bc)
    assert np.allclose(lam.sum(1), 1, atol=1e-15)
    assert np.allclose(lam[::-1, ::-1], lam, atol=1e-15)      # reflection symmetry


@pytest.mark.parametrize('N, bc', [(6, 'op'), (6, 'pp'), (8, 'op')])
@pytest.mark.parametrize('name', ['h3_poly1.5_relu_sb0.5', 'h2_exp1_gelu', 'h3_exp2_cos', 'h4_poly3_relu', 'h3_exp0.6r2_cos'])
def test_kappa_table_against_explicit_matrices(N, bc, name):
    """The NTK recursion carried out with full 2^N x 2^N covariance matrices per site reproduces kappa[x XOR y]."""
    spec = KernelSpec.parse(name)
    kappa = kappa_table(N, spec, bc)
    lam = filter_matrix(N, spec.form, spec.s, bc, spec.cut)
    n = 1 << N
    x = 1.0 - 2.0 * ((np.arange(n)[:, None] >> np.arange(N)[None, :]) & 1)
    S = [spec.sw2 * (x * lam[r][None, :]) @ x.T + spec.sb2 for r in range(N)]
    Th = [s.copy() for s in S]
    q = spec.sw2 + spec.sb2
    for _ in range(1, spec.depth):
        PD = [dual_activation(S[r], q, spec.act) for r in range(N)]
        T = [PD[r][0] + PD[r][1] * Th[r] for r in range(N)]
        S = [spec.sw2 * sum(lam[r, rp] * PD[rp][0] for rp in range(N)) + spec.sb2 for r in range(N)]
        Th = [spec.sw2 * sum(lam[r, rp] * T[rp] for rp in range(N)) + spec.sb2 for r in range(N)]
        q = spec.sw2 * second_moment(q, spec.act) + spec.sb2
    K = sum(P + dP * Th[r] for r, (P, dP) in enumerate(dual_activation(S[r], q, spec.act) for r in range(N))) / N
    idx = np.arange(n)
    assert np.max(np.abs(K - kappa[idx[:, None] ^ idx[None, :]])) < 1e-12
    assert np.linalg.eigvalsh(K)[0] > -1e-10      # positive semi-definite
