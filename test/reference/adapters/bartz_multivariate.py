"""Black-box driver of bartz 0.14.0 for the M9 multivariate comparisons.

bartz is MIT-licensed (Copyright (c) 2024-2026 The Bartz Contributors); this
script only calls it. Two commands, each reading a JSON request and writing a
JSON result:

    python -I bartz_multivariate.py kernels REQUEST.json RESULT.json
    python -I bartz_multivariate.py chains REQUEST.json RESULT.json

`kernels` evaluates bartz's deterministic multivariate functions (P0 kernel
parity) on inputs prepared by test/reference/bartz_multivariate.jl: the
stabilized Cholesky factor, the leaf terms and the likelihood terms and ratio
of a split, the leaf draw given its normal variates, the Wishart draw (with
the Bartlett factor it was built from, recovered from the same keys), and the
default priors of bartz's interface. Every float crosses as its IEEE-754
float32 bit pattern.

`chains` runs bartz's MCMC (`bartz.mcmcstep.init` and `step`) with vector
leaves on a binned design and response supplied by the caller, with the
priors stated in the request (and the error scales of its optional key
`error_scale`, shape `(n,)` or `(k, n)`), and returns the draws of the error and leaf
covariances, of the regression function at probe rows and of the mean number
of leaves per tree (P2 statistical equivalence).
"""

import json
import os
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax import numpy as jnp  # noqa: E402

import bartz  # noqa: E402
from bartz import _interface, grove  # noqa: E402
from bartz._jaxext import split  # noqa: E402
from bartz._jaxext.random import loggamma  # noqa: E402
from bartz.mcmcstep import (  # noqa: E402
    DiagWishart,
    Wishart,
    init,
    make_p_nonterminal,
    step,
)
from bartz.mcmcstep import _state, _step  # noqa: E402


def f32(bits):
    return np.asarray(np.array(bits, dtype=np.uint32).view(np.float32))


def bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32).tolist()


@jax.jit
def _bartlett_replica(key, df, scale_inv):
    keys = split(key)
    k, _ = scale_inv.shape
    df_vector = df - jnp.arange(k)
    diag_A = jnp.sqrt(2.0) * jnp.exp(loggamma(keys.pop(), df_vector / 2.0) / 2.0)
    off_diag_A = jax.random.normal(keys.pop(), (k, k))
    A = jnp.tril(off_diag_A, -1) + jnp.diag(diag_A)
    L = _state.chol_with_gersh(scale_inv, absolute_eps=True)
    T = _step.solve_triangular(L, A, lower=True, trans='T')
    return A, T @ T.T


def kernels(request):
    out = {'bartz_version': bartz.__version__, 'jax_version': jax.__version__,
           'chol': [], 'leaf': [], 'wishart': [], 'priors': []}
    for case in request['chol']:
        M = jnp.asarray(f32(case['M']))
        L = _state.chol_with_gersh(M, absolute_eps=case['absolute_eps'])
        out['chol'].append({'L': bits(L)})
    key = jax.random.key(0)
    for case in request['leaf']:
        P = jnp.asarray(f32(case['P']))
        Lam = jnp.asarray(f32(case['Lambda']))
        nl, nr = case['counts']
        prec_trees = jnp.array([[0, nl + nr, nl, nr]], dtype=jnp.uint32)
        k = P.shape[0]
        # z[t, :, node]: node 1 the parent, 2 and 3 the children.
        z = np.zeros((1, k, 4), dtype=np.float32)
        zc = f32(case['z'])  # 3 x k: parent, left, right
        for q, node in enumerate((1, 2, 3)):
            z[0, :, node] = zc[q]
        prelf = _step._precompute_leaf_terms_mv(key, prec_trees, P, Lam, jnp.asarray(z))
        lrt_nodes = jnp.array([[2, 3, 1]], dtype=jnp.int32)
        prelkv = _step._precompute_likelihood_terms_mv(P, Lam, prelf, lrt_nodes)
        sl = f32(case['sl'])
        sr = f32(case['sr'])
        resid_lrt = jnp.asarray(np.stack([sl, sr, np.zeros(k, np.float32)], axis=-1))
        resid_lrt = _step._fill_lrt_total(resid_lrt)
        one = jax.tree.map(lambda x: x[0], prelkv)
        llk = _step._compute_likelihood_ratio_mv(resid_lrt, one)
        resid_tree = jnp.stack([jnp.zeros(k), resid_lrt[:, 2], resid_lrt[:, 0],
                                resid_lrt[:, 1]], axis=-1)
        mean_post = jnp.einsum('kil,kl->il', prelf.mean_factor[0], resid_tree)
        leaves = mean_post + prelf.centered_leaves[0]
        out['leaf'].append({
            # parent, left, right
            'mean_factor': [bits(prelf.mean_factor[0, :, :, node]) for node in (1, 2, 3)],
            'centered': [bits(prelf.centered_leaves[0, :, node]) for node in (1, 2, 3)],
            'logdet': [bits(prelf.logdet_prec[0, node]) for node in (1, 2, 3)],
            # left, right, parent
            'lrt': [bits(one.lrt[q]) for q in range(3)],
            'log_sqrt_term': bits(one.log_sqrt_term),
            'log_ratio': bits(llk),
            'leaves': [bits(leaves[:, node]) for node in (1, 2, 3)],
        })
    for case in request['wishart']:
        S = jnp.asarray(f32(case['scale_inv']))
        df = jnp.float32(f32(case['df']))
        wkey = jax.random.key(case['seed'])
        W = _step._sample_wishart_bartlett(wkey, df, S)
        # The Bartlett factor, from the same keys in the same order, by a
        # jitted replica of bartz's (jitted) function that also returns it;
        # the replica's draw must equal bartz's bit for bit.
        A, W_replica = _bartlett_replica(wkey, df, S)
        out['wishart'].append({'A': bits(A), 'W': bits(W),
                               'replica_equal': bool(np.array_equal(
                                   np.asarray(W_replica), np.asarray(W)))})
    for case in request['priors']:
        y = jnp.asarray(np.array(case['y'], dtype=np.float32))  # k x n
        binary = [t == 'binary' for t in case['outcome_types']]
        mask = jnp.array(binary)
        outcome_type = tuple(bartz.mcmcstep.OutcomeType(t) for t in case['outcome_types'])
        if len(set(outcome_type)) == 1:
            outcome_type = outcome_type[0]
        offset = _interface._process_offset_settings(y, mask, None, None)
        sigma_mu_df = case['sigma_mu_df']
        leaf = _interface._process_leaf_variance_settings(
            y, mask, None, k=jnp.float32(case['k']), num_trees=case['ntrees'],
            tau_num=None,
            sigma_mu_df=None if sigma_mu_df is None else jnp.float32(sigma_mu_df))
        result = {'offset': bits(offset), 'leaf_value': bits(leaf.value),
                  'leaf_nu': None if leaf.nu is None else bits(leaf.nu),
                  'leaf_rate': None if leaf.rate is None else bits(leaf.rate)}
        if all(binary):
            result['error'] = None
        else:
            error = _interface._process_error_variance_settings(
                y, mask, None, outcome_type=outcome_type, sigma_df=case['sigma_df'],
                sigma_scale='auto', sigma_init='auto', error_scale=None)
            result['error'] = {'nu': bits(error.nu), 'rate': bits(error.rate),
                               'value': bits(error.value),
                               'diagonal': isinstance(error, DiagWishart)}
        out['priors'].append(result)
    return out


def wishart_from(spec):
    if spec['nu'] is None:
        return Wishart(None, None, jnp.asarray(np.array(spec['value'], dtype=np.float32)))
    cls = DiagWishart if spec.get('diagonal', False) else Wishart
    return cls(spec['nu'], jnp.asarray(np.array(spec['rate'], dtype=np.float32)),
               jnp.asarray(np.array(spec['value'], dtype=np.float32)))


def chains(request):
    X_np = np.array(request['X'], dtype=np.uint16)  # p x n
    y_np = np.array(request['y'], dtype=np.float32)  # k x n
    max_split_np = np.array(request['max_split'], dtype=np.uint16)
    probes = jnp.asarray(np.array(request['probes'], dtype=np.uint16))  # p x q
    p_nonterminal = make_p_nonterminal(int(request['levels']), request['alpha'],
                                       request['beta'])
    nburn, nsave = int(request['nburn']), int(request['nsave'])
    thin = int(request.get('thin', 1))
    # Optional per-datapoint error scales: (n,) or (k, n), float32.
    error_scale = request.get('error_scale')
    error_scale_np = (None if error_scale is None
                      else np.array(error_scale, dtype=np.float32))
    results = []
    for seed in request['seeds']:
        # `init` donates its array arguments, so each chain gets fresh copies.
        state = init(
            X=jnp.array(X_np),
            y=jnp.array(y_np),
            outcome_type=list(request['outcome_types']),
            offset=jnp.asarray(np.array(request['offset'], dtype=np.float32)),
            max_split=jnp.array(max_split_np),
            num_trees=int(request['ntrees']),
            p_nonterminal=p_nonterminal,
            leaf_prior_cov_inv=wishart_from(request['leaf_prior']),
            error_cov_inv=wishart_from(request['error_prior'])
            if request['error_prior'] is not None else None,
            min_points_per_leaf=request['min_leaf_n'],
            min_points_per_decision_node=None,
            filter_splitless_vars=int(np.sum(max_split_np == 0)),
            error_scale=None if error_scale_np is None else jnp.array(error_scale_np),
        )
        key = jax.random.key(seed)
        sigma, leafcov, f, leaves = [], [], [], []
        start = time.perf_counter()
        for sweep in range(nburn + thin * nsave):
            key, sub = jax.random.split(key)
            state = step(sub, state)
            if sweep >= nburn and (sweep - nburn + 1) % thin == 0:
                prec = np.asarray(state.error_cov_inv.value, dtype=np.float64)
                sigma.append(np.linalg.inv(prec).tolist())
                lp = np.asarray(state.forest.leaf_prior_cov_inv.value, dtype=np.float64)
                leafcov.append(np.linalg.inv(lp).tolist())
                values = grove.evaluate_forest(probes, state.forest, sum_batch_axis=0)
                values = np.asarray(values, dtype=np.float64) + np.asarray(
                    state.forest.offset, dtype=np.float64)[:, None]
                f.append(values.tolist())  # k x q
                leaves.append(float(grove.forest_mean_leaves(state.forest.split_tree)))
        elapsed = time.perf_counter() - start
        results.append({'seed': seed, 'sigma': sigma, 'leafcov': leafcov, 'f': f,
                        'mean_leaves': leaves, 'wall_seconds': elapsed})
    return {'bartz_version': bartz.__version__, 'jax_version': jax.__version__,
            'numpy_version': np.__version__, 'devices': [str(d) for d in jax.devices()],
            'chains': results}


def main():
    command, request_path, result_path = sys.argv[1:4]
    with open(request_path) as io:
        request = json.load(io)
    if command == 'kernels':
        result = kernels(request)
    elif command == 'chains':
        result = chains(request)
    else:
        raise SystemExit(f'unknown command {command!r}; expected kernels or chains')
    with open(result_path, 'w') as io:
        json.dump(result, io)


if __name__ == '__main__':
    main()
