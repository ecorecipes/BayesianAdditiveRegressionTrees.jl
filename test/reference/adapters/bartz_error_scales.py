"""Deterministic fixtures of bartz 0.14.0's per-component error scales.

bartz is MIT-licensed (Copyright (c) 2024-2026 The Bartz Contributors); this
script only calls it. It writes the fixture that
test/test_fixed_depth_mv_scales.jl compares with the package's port
(decision 0021 item 5a), at `atol = rtol = 1e-11`:

    python -I bartz_error_scales.py OUT.json

bartz computes in float32. To compare at 1e-11 the functions are run with
JAX's 64-bit mode on float64 inputs. One helper refuses float64:
`bartz.mcmcstep._state.pow2_near_sqrt` (a power of two near the square root,
read from the float32 exponent bits). It is replaced here by the same rule
on the float64 exponent bits, `2^ceil(e / 2)` for `x = m 2^e`, `1 <= m < 2`;
every other function is bartz's own:

- `scales`: `compute_scale_related_attrs` (the reciprocal error scales, zeroed
  at masked entries, their storage unit and the counts), on `(k, n)` error
  scales with no mask, a mask of rows `(n,)` and a mask of entries `(k, n)`;
- `leaves`: the split of a node with per-component error scales and a dense
  error precision: the precision totals `sum outer(d, d)` and the residual
  totals `sum outer(d, d) * r` of the two children (bartz's `resid *
  prec_scale` and its sum), plus `prec_tree * prev_leaf_tree`, the node's
  totals by `_fill_lrt_total`, then `_precompute_leaf_terms_mv_het`,
  `_precompute_likelihood_terms_mv_het`, `_compute_likelihood_ratio_mv_het`,
  `compute_B` and `solve_leaf` with the normal variates supplied.

Inputs are drawn from numpy's PCG64 with seed 20261202 and written to the
fixture with the outputs; every number is a float64 written by `repr`, which
round-trips exactly.
"""

import json
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402

jax.config.update('jax_enable_x64', True)

import numpy as np  # noqa: E402
from jax import lax  # noqa: E402
from jax import numpy as jnp  # noqa: E402

import bartz  # noqa: E402
from bartz.mcmcstep import _state, _step  # noqa: E402


def pow2_near_sqrt_f64(x):
    e = (lax.bitcast_convert_type(x, jnp.int64) >> 52) - 1023
    n = (e + 1) >> 1
    pow2 = lax.bitcast_convert_type((n + 1023) << 52, jnp.float64)
    inv_pow2 = lax.bitcast_convert_type((1023 - n) << 52, jnp.float64)
    return pow2, inv_pow2


_state.pow2_near_sqrt = pow2_near_sqrt_f64


def tolist(x):
    return np.asarray(x, dtype=np.float64).tolist()


def spd(rng, k, scale):
    """A positive definite matrix with moderate condition number."""
    A = rng.normal(size=(k, k))
    Q, _ = np.linalg.qr(A)
    ev = scale * np.exp(rng.uniform(-1.5, 1.5, size=k))
    M = (Q * ev) @ Q.T
    return (M + M.T) / 2


def scales_case(rng, k, n, mask_kind):
    s = np.exp(rng.normal(0.0, 0.7, size=(k, n)))
    if mask_kind == 'none':
        missing = None
    elif mask_kind == 'rows':
        missing = rng.uniform(size=n) < 0.3
    else:
        missing = rng.uniform(size=(k, n)) < 0.3
    attrs = _state.compute_scale_related_attrs(
        jnp.asarray(s), None if missing is None else jnp.asarray(missing),
        jnp.float64, n)
    unit = np.asarray(attrs.inv_sdev_unit)
    d = np.asarray(attrs.inv_sdev_scale) * unit[..., None]
    prec = np.asarray(attrs.prec_scale) * (unit[:, None] * unit[None, :])[..., None]
    return {
        'k': k, 'n': n, 'error_scale': tolist(s),
        'missing': None if missing is None else np.asarray(missing).tolist(),
        'mask_kind': mask_kind,
        'inv_sdev': tolist(d),
        'prec_total': tolist(prec.sum(axis=-1)),
        'n_non_missing': np.asarray(attrs.n_non_missing).tolist(),
        'sum_diag_prec_scale': tolist(attrs.sum_diag_prec_scale),
    }


def leaves_case(rng, k, nl, nr):
    P = spd(rng, k, 2.0)
    Lam = spd(rng, k, 8.0)
    n = nl + nr
    r = rng.normal(0.0, 0.8, size=(k, n))
    s = np.exp(rng.normal(0.0, 0.5, size=(k, n)))
    old = rng.normal(0.0, 0.3, size=k)
    z = rng.normal(size=(k, 3))
    attrs = _state.compute_scale_related_attrs(jnp.asarray(s), None, jnp.float64, n)
    prec_scale = attrs.prec_scale                      # (k, k, n), unit^-2 units
    unit = attrs.inv_sdev_unit
    scaled_P = jnp.asarray(P) * (unit[:, None] * unit[None, :])
    scaled_resid = jnp.asarray(r) * prec_scale        # bartz: resid * prec_scale
    sides = [slice(0, nl), slice(nl, n)]
    prec_lr = jnp.stack([prec_scale[..., sl].sum(axis=-1) for sl in sides], axis=-1)
    resid_lr = jnp.stack([scaled_resid[..., sl].sum(axis=-1) for sl in sides], axis=-1)
    prec_lrt = jnp.concatenate([prec_lr, jnp.zeros((k, k, 1))], axis=-1)
    resid_lrt = jnp.concatenate([resid_lr, jnp.zeros((k, k, 1))], axis=-1)
    # resid_tree += prec_tree * prev_leaf_tree (the old leaf of the node)
    resid_lrt = resid_lrt + prec_lrt * jnp.asarray(old)[None, :, None]
    prec_lrt = _step._fill_lrt_total(prec_lrt)
    resid_lrt = _step._fill_lrt_total(resid_lrt)
    prelf = _step._precompute_leaf_terms_mv_het(
        jax.random.key(0), prec_lrt[None], scaled_P, jnp.asarray(Lam), jnp.asarray(z)[None])
    lrt_nodes = jnp.array([[0, 1, 2]], dtype=jnp.int32)
    prelkv = _step._precompute_likelihood_terms_mv_het(jnp.asarray(Lam), prelf, lrt_nodes)
    llr = _step._compute_likelihood_ratio_mv_het(resid_lrt, scaled_P,
                                                 jax.tree.map(lambda a: a[0], prelkv))
    L = prelf.mean_factor[0]                           # (k, k, 3)
    centered = prelf.centered_leaves[0]                # (k, 3)
    B = _step.compute_B(scaled_P, resid_lrt)           # (k, 3)
    mean = _step.solve_leaf(L, B)                      # (k, 3)
    logdets = jnp.stack([_step._logdet_from_chol(L[..., q]) for q in range(3)])
    return {
        'k': k, 'nl': nl, 'nr': nr, 'P': tolist(P), 'Lambda': tolist(Lam),
        'residual': tolist(r), 'error_scale': tolist(s), 'old_leaf': tolist(old),
        'z': tolist(z),
        'prec_total': tolist(prec_lrt * (unit[:, None] * unit[None, :])[..., None]),
        'chol': tolist(L), 'logdet': tolist(logdets), 'score': tolist(B),
        'mean': tolist(mean), 'centered': tolist(centered),
        'leaf': tolist(mean + centered), 'log_likelihood_ratio': float(llr),
    }


def main(path):
    rng = np.random.Generator(np.random.PCG64(20261202))
    scales = []
    for k, n in ((2, 7), (3, 12), (4, 20)):
        for mask_kind in ('none', 'rows', 'entries'):
            scales.append(scales_case(rng, k, n, mask_kind))
    leaves = []
    for case in range(60):
        k = 2 + case % 3
        nl = int(rng.integers(0, 16))
        nr = int(rng.integers(0, 16))
        leaves.append(leaves_case(rng, k, nl, nr))
    out = {
        'description': 'bartz 0.14.0 per-component error scales in float64 '
                       '(test/reference/adapters/bartz_error_scales.py)',
        'bartz_version': bartz.__version__, 'jax_version': jax.__version__,
        'seed': 20261202, 'scales': scales, 'leaves': leaves,
    }
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main(sys.argv[1])
