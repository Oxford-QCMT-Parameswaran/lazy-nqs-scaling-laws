"""Finite-width locally connected network (LCN): the network whose infinite-width NTK is lazynqs.kernel (JAX),
its weight-shared counterpart on a closed chain (CNN), a fully connected network (MLP), and the LCN with grouped (sparse)
channel maps for very wide runs (GroupedLCN, NTK by grouped_empirical_ntk).

Parameters (all standard normal, float64): W1[r, c, r'], W_l[r, c, r', c'] for l = 2 .. depth, v[r, c] and, if the bias
variance sb2 is non-zero, b_l[r, c].  With sq = sqrt(lam) the filter of lazynqs.kernel.filter_matrix,

    z_1[r, c] = sqrt(sw2) sum_r' sq[r, r'] W1[r, c, r'] x_r'                                   (+ sqrt(sb2) b_1[r, c])
    z_l[r, c] = sqrt(sw2) sum_r' sq[r, r'] sum_c' W_l[r, c, r', c'] phi(z_{l-1}[r', c']) / sqrt(C)   (+ sqrt(sb2) b_l[r, c])
    g(x)      = sum_{r, c} v[r, c] phi(z_depth[r, c]) / sqrt(N C)

The empirical NTK  K[x, y] = sum_theta dg(x)/dtheta dg(y)/dtheta  is assembled layer by layer from Gram matrices, without ever
forming a Jacobian: with a_l = phi(z_l) (a_0 = x), delta_l = dg/dz_l,

    G_l[r'](x, y) = a_l[r', :](x) . a_l[r', :](y) / C     (G_0[r'] = x_r' y_r'),      D_l[r](x, y) = delta_l[r, :](x) . delta_l[r, :](y),
    K = sum_{l=1..depth} sum_r D_l[r] (sw2 sum_r' lam[r, r'] G_{l-1}[r'] + sb2)  +  mean_r G_depth[r].

JAX must run with float64 enabled (jax.config.update('jax_enable_x64', True)) before these functions are called.
"""
import math

import numpy as np

from .kernel import filter_matrix


def _activation(name):
    import jax
    import jax.numpy as jnp
    return {'relu': jax.nn.relu,
            'gelu': lambda z: jax.nn.gelu(z, approximate=False),
            'erf': jax.scipy.special.erf,
            'cos': jnp.cos}[name]


class LCN:
    """g_theta(s) for spin configurations s of shape (n, N); `spec` is a lazynqs.kernel.KernelSpec."""

    def __init__(self, N, C, spec, bc='op'):
        self.N, self.C, self.spec, self.bc = N, C, spec, bc
        self.width = N * C                                           # fan-in of the readout
        self.lam = filter_matrix(N, spec.form, spec.s, bc, spec.cut)
        self.sq = np.sqrt(self.lam)

    def init(self, key):
        """Standard-normal float64 parameters."""
        import jax
        import jax.numpy as jnp
        N, C, depth = self.N, self.C, self.spec.depth
        keys = jax.random.split(key, 2 * depth + 1)
        draw = lambda k, shape: jax.random.normal(k, shape, jnp.float64)
        P = dict(W1=draw(keys[0], (N, C, N)), v=draw(keys[depth], (N, C)))
        for l in range(2, depth + 1):
            P[f'W{l}'] = draw(keys[l - 1], (N, C, N, C))
        if self.spec.sb2 != 0:
            for l in range(1, depth + 1):
                P[f'b{l}'] = draw(keys[depth + l], (N, C))
        return P

    def n_params(self):
        N, C, depth = self.N, self.C, self.spec.depth
        return N * C * N + (depth - 1) * (N * C)**2 + N * C + (depth * N * C if self.spec.sb2 != 0 else 0)

    def _layers(self, P, s, offsets=None):
        """Activations [a_0 = s, a_1, ..., a_depth], each of shape (n, N C) with column index (r, c) (a_0: (n, N)).
        offsets: optional list of arrays added to the pre-activations z_l (used to obtain delta_l = dg/dz_l by autodiff)."""
        import jax.numpy as jnp
        N, C, spec = self.N, self.C, self.spec
        dtype = P['v'].dtype
        phi = _activation(spec.act)
        sq = jnp.asarray(self.sq, dtype)
        sw, sb = math.sqrt(spec.sw2), math.sqrt(spec.sb2)          # Python floats: no dtype promotion
        acts = [s.astype(dtype)]
        for l in range(1, spec.depth + 1):
            if l == 1:
                z = sw * acts[-1] @ (P['W1'] * sq[:, None, :]).reshape(N * C, N).T
            else:
                z = sw * acts[-1] @ (P[f'W{l}'] * sq[:, None, :, None]).reshape(N * C, N * C).T / math.sqrt(C)
            if spec.sb2 != 0:
                z = z + sb * P[f'b{l}'].reshape(N * C)
            if offsets is not None:
                z = z + offsets[l - 1]
            acts.append(phi(z))
        return acts

    def __call__(self, P, s):
        """g_theta(s), shape (n,), computed in the dtype of the parameters."""
        return self._layers(P, s)[-1] @ P['v'].reshape(self.N * self.C) / math.sqrt(self.N * self.C)

    def layer_factors(self, P, s, l):
        """The two factors of the layer-l part of the NTK for configurations s: (a_{l-1}, delta_l) for l = 1 .. depth, each
        reshaped to (n, N, channels); for the readout (l = depth + 1): (a_depth, None)."""
        import jax
        import jax.numpy as jnp
        N, C, depth = self.N, self.C, self.spec.depth
        n = s.shape[0]
        if l == depth + 1:
            return self._layers(P, s)[-1].reshape(n, N, C), None
        zeros = [jnp.zeros((n, N * C), P['v'].dtype) for _ in range(depth)]

        def total(offsets):
            acts = self._layers(P, s, offsets)
            return jnp.sum(acts[-1] @ P['v'].reshape(N * C)) / math.sqrt(N * C), acts

        deltas, acts = jax.grad(total, has_aux=True)(zeros)           # configurations are independent: per-configuration dg/dz_l
        return acts[l - 1].reshape(n, N, -1), deltas[l - 1].reshape(n, N, C)


class GroupedLCN:
    """Sparse LCN for very wide runs: the LCN with grouped channel maps.

    The sites are connected as in the LCN (every site to every site, weighted by the filter lam of `spec`).  In layers l >= 2 the
    C channels form G = C / k groups of k: output channel (g, o) reads the k input channels of group g at every site, taken after a
    fixed random permutation pi_l of the input channels for l >= 3, so that the groups mix from one layer to the next (pi_l depends
    only on C, k and l).  Parameters (standard normal, float64): W1[r, c, s], W_l[r, s, g, o, i], v[r, c] and, if sb2 != 0,
    b_l[r, c].  With sq = sqrt(lam) and a~_{l-1} = a_{l-1}[..., pi_l] split into groups,

        z_1[r, c]    = sqrt(sw2) sum_s sq[r, s] W1[r, c, s] x_s                                          (+ sqrt(sb2) b_1[r, c])
        z_l[r, g, o] = sqrt(sw2) sum_s sq[r, s] sum_i W_l[r, s, g, o, i] a~_{l-1}[s, g, i] / sqrt(k)      (+ sqrt(sb2) b_l[r, (g, o)])
        g(x)         = sum_{r, c} v[r, c] phi(z_depth[r, c]) / sqrt(N C)

    Every pre-activation has the variance it has in the LCN; the C -> infinity limit at fixed k differs from the infinite-width
    kernel by O(1/k).  With k = C this is the LCN with its input channels relabelled.  Hidden-layer cost and parameters
    N^2 C k per layer instead of N^2 C^2."""

    def __init__(self, N, C, spec, k, bc='op'):
        if k < 1 or C % k:
            raise ValueError(f'C = {C} is not a multiple of k = {k}')
        self.N, self.C, self.k, self.G, self.spec, self.bc = N, C, k, C // k, spec, bc
        self.width = N * C                                           # fan-in of the readout
        self.lam = filter_matrix(N, spec.form, spec.s, bc, spec.cut)
        self.sq = np.sqrt(self.lam)
        self.perm = {l: np.random.default_rng([C, k, l]).permutation(C) for l in range(3, spec.depth + 1)}

    def init(self, key):
        """Standard-normal float64 parameters."""
        import jax
        import jax.numpy as jnp
        N, C, k, G, depth = self.N, self.C, self.k, self.G, self.spec.depth
        keys = jax.random.split(key, 2 * depth + 1)
        draw = lambda kk, shape: jax.random.normal(kk, shape, jnp.float64)
        P = dict(W1=draw(keys[0], (N, C, N)), v=draw(keys[depth], (N, C)))
        for l in range(2, depth + 1):
            P[f'W{l}'] = draw(keys[l - 1], (N, N, G, k, k))
        if self.spec.sb2 != 0:
            for l in range(1, depth + 1):
                P[f'b{l}'] = draw(keys[depth + l], (N, C))
        return P

    def n_params(self):
        N, C, k, depth = self.N, self.C, self.k, self.spec.depth
        return N * C * N + (depth - 1) * N * N * C * k + N * C + (depth * N * C if self.spec.sb2 != 0 else 0)

    def _layers(self, P, s, offsets=None):
        """Activations [a_0 = s (n, N), a_1, ..., a_depth (n, N, C)].  offsets: optional list of (n, N, C) arrays added to the
        pre-activations z_l (used to obtain delta_l = dg/dz_l by autodiff)."""
        import jax.numpy as jnp
        N, C, k, G, spec = self.N, self.C, self.k, self.G, self.spec
        dtype = P['v'].dtype
        phi = _activation(spec.act)
        sq = jnp.asarray(self.sq, dtype)
        sw, sb = math.sqrt(spec.sw2), math.sqrt(spec.sb2)          # Python floats: no dtype promotion
        n = s.shape[0]
        acts = [s.astype(dtype)]
        for l in range(1, spec.depth + 1):
            if l == 1:
                z = sw * jnp.einsum('ns,rcs->nrc', acts[0], P['W1'] * sq[:, None, :])
            else:
                a = acts[-1] if l not in self.perm else acts[-1][:, :, self.perm[l]]
                z = jnp.einsum('nsgi,rsgoi->nrgo', a.reshape(n, N, G, k), P[f'W{l}'] * sq[:, :, None, None, None])
                z = (sw / math.sqrt(k)) * z.reshape(n, N, C)
            if spec.sb2 != 0:
                z = z + sb * P[f'b{l}']
            if offsets is not None:
                z = z + offsets[l - 1]
            acts.append(phi(z))
        return acts

    def __call__(self, P, s):
        """g_theta(s), shape (n,), computed in the dtype of the parameters."""
        a = self._layers(P, s)[-1]
        return a.reshape(s.shape[0], self.N * self.C) @ P['v'].reshape(self.N * self.C) / math.sqrt(self.N * self.C)

    def layer_factors(self, P, s, l):
        """The two factors of the layer-l part of the NTK for configurations s: (a~_{l-1}, delta_l), the layer's input with its
        channels in group order ((n, N, 1) spins for l = 1) and dg/dz_l (n, N, C); for the readout (l = depth + 1): (a_depth, None)."""
        import jax
        import jax.numpy as jnp
        N, C, depth = self.N, self.C, self.spec.depth
        n = s.shape[0]
        if l == depth + 1:
            return self._layers(P, s)[-1], None
        zeros = [jnp.zeros((n, N, C), P['v'].dtype) for _ in range(depth)]

        def total(offsets):
            acts = self._layers(P, s, offsets)
            return jnp.sum(acts[-1].reshape(n, N * C) @ P['v'].reshape(N * C)) / math.sqrt(N * C), acts

        deltas, acts = jax.grad(total, has_aux=True)(zeros)
        a = acts[l - 1]
        if l == 1:
            a = a[:, :, None]
        elif l in self.perm:
            a = a[:, :, self.perm[l]]
        return a, deltas[l - 1]


def grouped_empirical_ntk(net, P, S, block=256, chunk=2048, channels=None, log=None, out=None, start_unit=0, on_unit=None):
    """Dense empirical NTK of a GroupedLCN on the configurations S (n, N): numpy float64 array (n, n).

    Resumable (for builds on preemptible GPUs): the sum runs over units = (layer, channel chunk) in a fixed order,
    (depth + 1) * (C / channels) of them; the first `start_unit` are skipped (their sum is already in `out`), and on_unit(u, K) is
    called after unit u (1-based) has been added, e.g. to save K and u together as a checkpoint.

    The layer-by-layer assembly of empirical_ntk, with one Gram matrix per group in the layers l >= 2:

        K = sum_r D_1[r] (sw2 sum_r' lam[r, r'] x_r' y_r' + sb2)
          + sum_{l=2..depth} sum_{r, g} D_l[r, g] (sw2 sum_r' lam[r, r'] G_{l-1}[r', g] + sb2)  +  sum_{r, c} a_depth[r, c] a_depth[r, c] / (N C)

    with G_{l-1}[r', g] = a~_{l-1}[r', g, :] . a~_{l-1}[r', g, :] / k and D_l[r, g] = delta_l[r, g, :] . delta_l[r, g, :] (D_1[r]: over
    all channels).  Every term is a sum over channels, so the factors are gathered `channels` channels at a time (a multiple of k
    dividing C; default all): the device holds two (N, channels, n) arrays and three (N, block, n) work arrays at a time.
    out: optional zero-initialised (n, n) array to fill instead of a new one (e.g. a numpy memmap)."""
    import jax
    import jax.numpy as jnp
    spec, N, C, k = net.spec, net.N, net.C, net.k
    n = S.shape[0]
    cc = C if channels is None else channels
    if cc % k or C % cc:
        raise ValueError(f'channels = {cc} must be a multiple of k = {k} and divide C = {C}')
    S = jnp.asarray(S)
    lam = jnp.asarray(net.lam)
    K = np.zeros((n, n)) if out is None else out
    factors = jax.jit(net.layer_factors, static_argnums=2)

    @jax.jit
    def block_first(xb, dx, xT, dT):
        # xb (N, b, 1), dx (N, b, cc): the row block; xT (N, 1, n), dT (N, cc, n): all configurations
        A = spec.sw2 * jnp.einsum('rs,sbn->rbn', lam, jnp.matmul(xb, xT)) + spec.sb2
        return jnp.einsum('rbn,rbn->bn', jnp.matmul(dx, dT), A)

    @jax.jit
    def block_grouped(ax, dx, aT, dT):
        # ax, dx: (groups, N, b, k) for the row block; aT, dT: (groups, N, k, n); one group at a time
        def body(acc, xs):
            axg, dxg, aTg, dTg = xs
            A = spec.sw2 * jnp.einsum('rs,sbn->rbn', lam, jnp.matmul(axg, aTg) / k) + spec.sb2
            return acc + jnp.einsum('rbn,rbn->bn', jnp.matmul(dxg, dTg), A), None
        return jax.lax.scan(body, jnp.zeros((ax.shape[2], aT.shape[3]), aT.dtype), (ax, dx, aT, dT))[0]

    @jax.jit
    def block_readout(ab, aT):
        return jnp.einsum('rbc,rcn->bn', ab, aT) / (N * C)

    def gathered(l, which, c0, c1, grouped=False):
        """Factor `which` (0: input activations, 1: deltas) of layer l, channels c0:c1, for all configurations: (N, c1 - c0, n),
        or (groups, N, k, n) if grouped."""
        parts = [factors(P, S[i:i + chunk], l)[which][:, :, c0:c1] for i in range(0, n, chunk)]
        x = jnp.concatenate(parts)
        if grouped:
            return x.reshape(n, N, (c1 - c0) // k, k).transpose(2, 1, 3, 0)
        return x.transpose(1, 2, 0)

    u = 0
    for l in range(1, spec.depth + 2):
        for c0 in range(0, C, cc):
            u += 1
            if u <= start_unit:                                       # already in K (resumed build)
                continue
            aT = dT = None                                            # release the previous factors before gathering the next
            if l == 1:
                aT, dT = gathered(1, 0, 0, 1), gathered(1, 1, c0, c0 + cc)
                for i in range(0, n, block):
                    K[i:i + block] += np.asarray(block_first(aT[:, :, i:i + block].transpose(0, 2, 1), dT[:, :, i:i + block].transpose(0, 2, 1), aT, dT))
            elif l <= spec.depth:
                aT, dT = gathered(l, 0, c0, c0 + cc, grouped=True), gathered(l, 1, c0, c0 + cc, grouped=True)
                for i in range(0, n, block):
                    K[i:i + block] += np.asarray(block_grouped(aT[..., i:i + block].transpose(0, 1, 3, 2), dT[..., i:i + block].transpose(0, 1, 3, 2), aT, dT))
            else:
                aT = gathered(l, 0, c0, c0 + cc)
                for i in range(0, n, block):
                    K[i:i + block] += np.asarray(block_readout(aT[:, :, i:i + block].transpose(0, 2, 1), aT))
            if on_unit is not None:
                on_unit(u, K)
        if log:
            log(f'  NTK layer {l}/{spec.depth + 1} done')
    return K


class MLP:
    """Fully connected network: `depth` hidden layers of width n, NTK parametrisation (spec.form must be 'flat').

        z_1 = sqrt(sw2) W_1 x / sqrt(N) (+ sqrt(sb2) b_1),   z_l = sqrt(sw2) W_l phi(z_{l-1}) / sqrt(n) (+ sqrt(sb2) b_l),
        g(x) = v . phi(z_depth) / sqrt(n),

    all weights standard normal.  Its infinite-width kernel is the flat-filter limit of the LCN (lazynqs.kernel with
    form 'flat'), a function of rho = x.y / N only (lazynqs.meanfield.kappa); with n = N C it is the LCN with the flat
    filter and C channels per site, regrouped."""

    def __init__(self, N, n, spec):
        assert spec.form == 'flat', 'an MLP has the flat filter'
        self.N, self.n, self.spec = N, n, spec
        self.width = n                                               # fan-in of the readout

    def init(self, key):
        import jax
        import jax.numpy as jnp
        N, n, depth = self.N, self.n, self.spec.depth
        keys = jax.random.split(key, 2 * depth + 1)
        draw = lambda k, shape: jax.random.normal(k, shape, jnp.float64)
        P = dict(W1=draw(keys[0], (n, N)), v=draw(keys[depth], (n,)))
        for l in range(2, depth + 1):
            P[f'W{l}'] = draw(keys[l - 1], (n, n))
        if self.spec.sb2 != 0:
            for l in range(1, depth + 1):
                P[f'b{l}'] = draw(keys[depth + l], (n,))
        return P

    def n_params(self):
        N, n, depth = self.N, self.n, self.spec.depth
        return n * N + (depth - 1) * n * n + n + (depth * n if self.spec.sb2 != 0 else 0)

    def __call__(self, P, s):
        """g_theta(s) for configurations s (m, N) with entries +-1, computed in the dtype of the parameters."""
        spec = self.spec
        dtype = P['v'].dtype
        phi = _activation(spec.act)
        sw, sb = math.sqrt(spec.sw2), math.sqrt(spec.sb2)
        h = s.astype(dtype)
        for l in range(1, spec.depth + 1):
            z = sw * h @ P[f'W{l}'].T / math.sqrt(h.shape[1])
            if spec.sb2 != 0:
                z = z + sb * P[f'b{l}']
            h = phi(z)
        return h @ P['v'] / math.sqrt(self.n)


class CNN:
    """Weight-shared (convolutional) counterpart of the LCN on a closed chain: the same filter and normalisation, with the
    weights shared by all sites and a readout shared by all sites, so that g(T x) = g(x) for every translation T.

    Parameters (standard normal): W1[c, d], W_l[c, d, c'] (d = 0 .. N-1 the displacement), v[c], and b_l[c] if sb2 != 0.
    With sq[d] = sqrt(lam[0, d]) of the closed-chain filter,

        z_1[r, c] = sqrt(sw2) sum_d sq[d] W1[c, d] x_{r+d}                                          (+ sqrt(sb2) b_1[c])
        z_l[r, c] = sqrt(sw2) sum_d sq[d] sum_c' W_l[c, d, c'] phi(z_{l-1}[r+d, c']) / sqrt(C)       (+ sqrt(sb2) b_l[c])
        g(x)      = sum_{r, c} v[c] phi(z_depth[r, c]) / sqrt(N C).

    Its infinite-width NTK is the kernel of the closed-chain LCN summed over translations of one argument,
    K(x, y) = sum_t K_LCN(x, T^t y): on translation-invariant functions the two infinite-width kernels act alike (up to the
    factor N), while every finite-width CNN kernel is exactly translation invariant."""

    def __init__(self, N, C, spec):
        self.N, self.C, self.spec = N, C, spec
        self.width = N * C
        self.lam = filter_matrix(N, spec.form, spec.s, 'pp', spec.cut)[0]
        self.sq = np.sqrt(self.lam)

    def init(self, key):
        import jax
        import jax.numpy as jnp
        N, C, depth = self.N, self.C, self.spec.depth
        keys = jax.random.split(key, 2 * depth + 1)
        draw = lambda k, shape: jax.random.normal(k, shape, jnp.float64)
        P = dict(W1=draw(keys[0], (C, N)), v=draw(keys[depth], (C,)))
        for l in range(2, depth + 1):
            P[f'W{l}'] = draw(keys[l - 1], (C, N, C))
        if self.spec.sb2 != 0:
            for l in range(1, depth + 1):
                P[f'b{l}'] = draw(keys[depth + l], (C,))
        return P

    def n_params(self):
        N, C, depth = self.N, self.C, self.spec.depth
        return C * N + (depth - 1) * C * N * C + C + (depth * C if self.spec.sb2 != 0 else 0)

    def _layers(self, P, s, offsets=None):
        """Activations [a_0 = s, a_1, ..., a_depth], each of shape (n, N, channels) (a_0: (n, N, 1)).
        offsets: optional list of arrays (n, N, C) added to the pre-activations (to obtain delta_l = dg/dz_l by autodiff)."""
        import jax.numpy as jnp
        N, C, spec = self.N, self.C, self.spec
        dtype = P['v'].dtype
        phi = _activation(spec.act)
        sq = jnp.asarray(self.sq, dtype)
        sw, sb = math.sqrt(spec.sw2), math.sqrt(spec.sb2)
        shifted = jnp.asarray((np.arange(N)[:, None] + np.arange(N)[None, :]) % N)      # shifted[r, d] = r + d on the ring
        acts = [s.astype(dtype)[:, :, None]]
        for l in range(1, spec.depth + 1):
            a = acts[-1]
            w = P['W1'][:, :, None] * sq[None, :, None] if l == 1 else P[f'W{l}'] * sq[None, :, None] / math.sqrt(C)    # (out, d, in)
            # z[n, r, c] = sum_{d, c'} w[c, d, c'] a[n, r + d, c'], as one matrix product
            z = sw * (a[:, shifted, :].reshape(a.shape[0] * N, -1) @ w.reshape(w.shape[0], -1).T).reshape(a.shape[0], N, -1)
            if spec.sb2 != 0:
                z = z + sb * P[f'b{l}']
            if offsets is not None:
                z = z + offsets[l - 1]
            acts.append(phi(z))
        return acts

    def __call__(self, P, s):
        """g_theta(s), shape (n,), in the dtype of the parameters."""
        import jax.numpy as jnp
        return jnp.einsum('nrc,c->n', self._layers(P, s)[-1], P['v']) / math.sqrt(self.N * self.C)

    def factors(self, P, s):
        """(activations [a_0 .. a_depth], [delta_1 .. delta_depth]) for configurations s, delta_l = dg/dz_l of shape (n, N, C)."""
        import jax
        import jax.numpy as jnp
        N, C, depth = self.N, self.C, self.spec.depth
        zeros = [jnp.zeros((s.shape[0], N, C), P['v'].dtype) for _ in range(depth)]
        total = lambda offsets: jnp.sum(jnp.einsum('nrc,c->n', self._layers(P, s, offsets)[-1], P['v'])) / math.sqrt(N * C)
        return self._layers(P, s), jax.grad(total)(zeros)


def cnn_empirical_ntk(net, P, S, block=64, chunk=1024, log=None):
    """Dense empirical NTK of a CNN on the configurations S (n, N): numpy float64 array (n, n), without a Jacobian.

    With the weights shared by all sites, the layer-l part of the kernel needs the products of activations and of the
    back-propagated factors between every pair of sites of the two configurations:

        G_l[r, r'](x, y) = a_l[r, :](x) . a_l[r', :](y) / channels  (G_0 = x_r y_r'),   D_l[r, r'](x, y) = delta_l[r, :](x) . delta_l[r', :](y),
        K = sum_{l=1..depth} sum_{r, r'} D_l[r, r'] (sw2 sum_d lam[d] G_{l-1}[r + d, r' + d] + sb2)  +  sum_{r, r'} G_depth[r, r'] / N.

    Assembled in row blocks of `block` configurations: the device holds a few arrays of block x N x n x N numbers
    (0.5 GB each for n = 4116 orbit representatives, N = 16, block = 64)."""
    import jax
    import jax.numpy as jnp
    spec, N = net.spec, net.N
    n = S.shape[0]
    S = jnp.asarray(S)
    lam = jnp.asarray(net.lam)
    acts, deltas = [], []
    for i in range(0, n, chunk):                                       # all factors, computed in chunks of configurations
        a, d = jax.jit(net.factors)(P, S[i:i + chunk])
        acts.append(a)
        deltas.append(d)
    acts = [jnp.concatenate([c[l] for c in acts]) for l in range(spec.depth + 1)]
    deltas = [jnp.concatenate([c[l] for c in deltas]) for l in range(spec.depth)]

    @jax.jit
    def layer_block(a_x, a_all, d_x, d_all):
        G = jnp.einsum('xrc,ysc->xrys', a_x, a_all) / a_all.shape[-1]
        H = jnp.zeros_like(G)
        for d in range(N):                                             # sum_d lam[d] G[r + d, r' + d]
            H = H + lam[d] * jnp.roll(G, (-d, -d), axis=(1, 3))
        return jnp.einsum('xrys,xrc,ysc->xy', spec.sw2 * H + spec.sb2, d_x, d_all)

    readout_block = jax.jit(lambda a_x, a_all: jnp.einsum('xc,yc->xy', a_x.sum(1), a_all.sum(1)) / (a_all.shape[-1] * N))
    K = np.empty((n, n))
    for i in range(0, n, block):
        row = readout_block(acts[-1][i:i + block], acts[-1])
        for l in range(1, spec.depth + 1):
            row = row + layer_block(acts[l - 1][i:i + block], acts[l - 1], deltas[l - 1][i:i + block], deltas[l - 1])
        K[i:i + block] = np.asarray(row)
        if log is not None and (i // block) % 16 == 0:
            log(f'  NTK rows {i + block}/{n}')
    return K


def ntk_product(net, P, S, chunk=8192):
    """Matrix-free kernel product: returns kmul(V) = K V for V of shape (n_configurations, columns), K = J J^T the empirical
    NTK of g on the configurations S, J = dg/dtheta.  Each product is one backward and one forward-mode pass of the network
    over all configurations (in chunks), in the dtype of the parameters; nothing of size n_configurations^2 is formed."""
    import jax
    import jax.numpy as jnp
    S = jnp.asarray(S)
    n = S.shape[0]
    chunk = min(chunk, n)
    nch = -(-n // chunk)
    pad = nch * chunk - n
    Sc = jnp.concatenate([S, S[:pad]]).reshape(nch, chunk, -1)
    valid = jnp.asarray((np.arange(nch * chunk) < n).reshape(nch, chunk), P['v'].dtype)

    def one_column(v):
        Vc = jnp.concatenate([v, jnp.zeros(pad, v.dtype)]).reshape(nch, chunk) * valid
        zero = jax.tree_util.tree_map(jnp.zeros_like, P)

        def back(acc, sv):                                           # J^T v, accumulated over chunks
            _, vjp = jax.vjp(lambda Q: net(Q, sv[0]), P)
            return jax.tree_util.tree_map(jnp.add, acc, vjp(sv[1])[0]), None
        t = jax.lax.scan(back, zero, (Sc, Vc))[0]
        return jax.lax.map(lambda s: jax.jvp(lambda Q: net(Q, s), (P,), (t,))[1], Sc).reshape(-1)[:n]

    product = jax.jit(jax.vmap(one_column, in_axes=1, out_axes=1))
    return product


def jacobian_product(net, P, S, chunk=8192):
    """Returns jmul(t) = J t for a parameter-space vector t (same tree as P): the change of g on all configurations S to first
    order in the change t of the parameters (forward mode, in chunks).  With t drawn from a unit normal, J t is a draw of the
    Gaussian process whose covariance is the empirical NTK J J^T: a random function of the linearised network."""
    import jax
    import jax.numpy as jnp
    S = jnp.asarray(S)
    n = S.shape[0]
    chunk = min(chunk, n)
    nch = -(-n // chunk)
    Sc = jnp.concatenate([S, S[:nch * chunk - n]]).reshape(nch, chunk, -1)
    return jax.jit(lambda t: jax.lax.map(lambda s: jax.jvp(lambda Q: net(Q, s), (P,), (t,))[1], Sc).reshape(-1)[:n])


def empirical_ntk(net, P, S, block=256, chunk=4096, log=None, out=None):
    """Dense empirical NTK of g on the configurations S (n, N): numpy float64 array (n, n).

    Assembled layer by layer on the JAX device in row blocks of `block` configurations; the result is accumulated on the host
    (n = 2^16 needs 34 GB of host memory; the device holds two (N, C, n) arrays and three (N, block, n) work arrays:
    4.3 + 6.4 GB at C = 256, block = 256).
    out: optional zero-initialised (n, n) array to fill instead of a new one (e.g. a numpy memmap)."""
    import jax
    import jax.numpy as jnp
    spec, N, C = net.spec, net.N, net.C
    n = S.shape[0]
    S = jnp.asarray(S)
    lam = jnp.asarray(net.lam)
    K = np.zeros((n, n)) if out is None else out
    factors = jax.jit(net.layer_factors, static_argnums=2)

    @jax.jit
    def block_hidden(ax, dx, aT, dT, scale):
        # ax, dx: (N, b, channels) for the row block; aT, dT: (N, channels, n) for all configurations
        G = jnp.matmul(ax, aT) * scale
        A = spec.sw2 * jnp.einsum('rs,sbn->rbn', lam, G) + spec.sb2
        return jnp.einsum('rbn,rbn->bn', jnp.matmul(dx, dT), A)

    @jax.jit
    def block_readout(ax, aT):
        return jnp.einsum('rbc,rcn->bn', ax, aT) / (N * C)

    def gathered(l, which):
        """Factor `which` (0: activations, 1: deltas) of layer l for all configurations, as (N, channels, n)."""
        parts = [factors(P, S[i:i + chunk], l)[which] for i in range(0, n, chunk)]
        return jnp.concatenate(parts).transpose(1, 2, 0)

    for l in range(1, spec.depth + 2):
        aT = dT = None                                                # release the previous layer before gathering the next
        aT = gathered(l, 0)
        if l <= spec.depth:
            dT = gathered(l, 1)
            scale = 1.0 if l == 1 else 1.0 / C
        for i in range(0, n, block):
            ax = aT[:, :, i:i + block].transpose(0, 2, 1)             # (N, block, channels)
            if l <= spec.depth:
                K[i:i + block] += np.asarray(block_hidden(ax, dT[:, :, i:i + block].transpose(0, 2, 1), aT, dT, scale))
            else:
                K[i:i + block] += np.asarray(block_readout(ax, aT))
        if log:
            log(f'  NTK layer {l}/{spec.depth + 1} done')
    return K


def sample_ntk(net, P, S):
    """Empirical NTK K[a, b] = sum_theta dg(s_a)/dtheta dg(s_b)/dtheta of an LCN on a small set of configurations S (n, N), on the
    device and jit-able (no host loops): the layer-factor formula of empirical_ntk, with the N Gram matrices of each layer input
    held at once and the rest done one site at a time (memory about N n^2 numbers of the parameter dtype; cost O(depth N C n^2 +
    depth N^2 n^2)).  Matrix products in the dtype of the parameters,
    the sum over layers in float64.  Used for the per-step matrix of MinSR, n = number of samples (up to a few thousand)."""
    import jax
    import jax.numpy as jnp
    if not isinstance(net, LCN):
        raise NotImplementedError('sample_ntk is implemented for the dense LCN')
    spec, N, C, depth = net.spec, net.N, net.C, net.spec.depth
    n = S.shape[0]
    dtype = P['v'].dtype
    zeros = [jnp.zeros((n, N * C), dtype) for _ in range(depth)]

    def total(offsets):
        acts = net._layers(P, S, offsets)
        return jnp.sum(acts[-1] @ P['v'].reshape(N * C)) / math.sqrt(N * C), acts

    deltas, acts = jax.grad(total, has_aux=True)(zeros)
    lam = jnp.asarray(net.lam, dtype)
    K = jnp.zeros((n, n), jnp.float64)
    for l in range(1, depth + 1):
        a = acts[l - 1].reshape(n, N, -1)                                       # layer input: spins (n, N, 1) or a_{l-1} (n, N, C)
        G = jnp.einsum('arc,brc->rab', a, a) * (1.0 if l == 1 else 1.0 / C)    # G_{l-1}[r'] (N, n, n), the only N n^2 array
        d = deltas[l - 1].reshape(n, N, C)
        for r in range(N):                                                      # one site at a time: a few n^2 arrays besides G
            A = (spec.sw2 * jnp.tensordot(lam[r], G, axes=1)).astype(jnp.float64) + spec.sb2
            K = K + (d[:, r, :] @ d[:, r, :].T).astype(jnp.float64) * A
    a = acts[-1].reshape(n, N, C)
    return K + jnp.einsum('arc,brc->ab', a, a).astype(jnp.float64) / (N * C)


def jacobian_ntk(net, P, S):
    """Empirical NTK from the explicit Jacobian (small systems only; the reference for empirical_ntk)."""
    import jax
    import jax.numpy as jnp
    from jax.flatten_util import ravel_pytree
    flat, unravel = ravel_pytree(P)
    Jac = jax.jacobian(lambda th: net(unravel(th), jnp.asarray(S)))(flat)
    return np.asarray(Jac @ Jac.T)
