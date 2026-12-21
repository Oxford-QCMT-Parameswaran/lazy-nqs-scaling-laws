"""The pinned chain of lazynqs.models ('tfimpin') against an explicit dense Hamiltonian."""
import numpy as np
import pytest

from lazynqs import models


@pytest.mark.parametrize('N, J', [(6, 0.7), (8, 1.5), (9, 3.0)])
def test_tfimpin_against_dense(N, J):
    idx = np.arange(1 << N)
    s = 1 - 2 * ((idx[:, None] >> np.arange(N)) & 1)
    Hd = np.diag((-J * (s[:, :-1] * s[:, 1:]).sum(1) - J * s[:, 0]).astype(float))     # bonds, and the bond of site 0 to a fixed up spin
    for i in range(N):
        Hd[idx, idx ^ (1 << i)] -= 1
    assert np.array_equal(models.hamiltonian('tfimpin', N, J).toarray(), Hd)
    od = models.orbits('tfimpin', N)
    assert np.array_equal(od[2], idx) and np.all(od[3] == 1)                           # no symmetry: every configuration is an orbit
    E0, v, _ = models.ground_state(models.symmetrised(models.hamiltonian('tfimpin', N, J, 'op', od), od[3]))
    E, V = np.linalg.eigh(Hd)
    assert abs(E0 - E[0]) < 1e-11 and np.max(np.abs(v / np.abs(V[:, 0]) - 1)) < 1e-9
    assert v**2 @ s[:, 0] > 0                                                            # polarised towards the pinned end
    assert models.problem_tag('tfimpin', N, J) == f'tfimpin_N{N}op_J{J:g}'
