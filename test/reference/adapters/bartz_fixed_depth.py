"""Black-box driver of bartz 0.14.0 for the M9 fixed-depth comparisons.

bartz is MIT-licensed (Copyright (c) 2024-2026 The Bartz Contributors); this
script only calls it. Two commands, each reading a JSON request and writing a
JSON result:

    python -I bartz_fixed_depth.py kernels REQUEST.json RESULT.json
    python -I bartz_fixed_depth.py chains REQUEST.json RESULT.json

`kernels` evaluates bartz's deterministic functions (P0 kernel parity) on
inputs prepared by test/reference/bartz_fixed_depth.jl: eligible cutpoint
ranges, the leaf choices of the grow and prune proposals and their
probabilities, the partial and complete Metropolis-Hastings ratio, the
univariate likelihood ratio and leaf conditional draw given the normal
variate, and forest evaluation; for backlog gap 7, the same likelihood terms
with real per-leaf precision totals (`error_scale`) and the blocked mass of
the data augmentation of the sparse prior (`log_blocked_mass_tree`) with the
exponential variates it drew. Every float crosses as its IEEE-754 float32
bit pattern, so nothing is rounded in transit.

`chains` runs bartz's MCMC (`bartz.mcmcstep.init` and `step`) on a binned
design and transformed response supplied by the caller, with the priors
stated in the request, and returns the draws of the noise variance, of the
regression function at probe rows and of the mean number of leaves per tree,
all on the transformed scale (P2 statistical equivalence).
"""

import json
import sys
import time

import os

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax import numpy as jnp  # noqa: E402

import bartz  # noqa: E402
from bartz import grove  # noqa: E402
from bartz.mcmcstep import Wishart, init, make_p_nonterminal, step  # noqa: E402
from bartz.mcmcstep import _moves, _step  # noqa: E402


def f32(bits):
    return np.asarray(np.array(bits, dtype=np.uint32).view(np.float32))


def bits(x):
    return np.asarray(x, dtype=np.float32).view(np.uint32).tolist()


def as_uint(values, dtype):
    return jnp.asarray(np.array(values, dtype=dtype))


def tree_arrays(tree):
    var = as_uint(tree['var'], np.uint16)
    split = as_uint(tree['split'], np.uint16)
    affluence = jnp.asarray(np.array(tree['affluence'], dtype=bool))
    max_split = as_uint(tree['max_split'], np.uint16)
    p_propose_grow = jnp.asarray(f32(tree['p_propose_grow']))
    p_nonterminal = jnp.asarray(f32(tree['p_nonterminal']))
    return var, split, affluence, max_split, p_propose_grow, p_nonterminal


def kernels(request):
    out = {'bartz_version': bartz.__version__, 'jax_version': jax.__version__,
           'trees': [], 'likelihood': [], 'forests': []}
    for tree in request['trees']:
        var, split, affluence, max_split, ppg, pnt = tree_arrays(tree)
        result = {'split_range': [], 'num_available': [], 'grow': [], 'prune': [],
                  'complete': []}
        for node, v in tree['range_queries']:
            l, r = _moves.split_range(var, split, max_split, jnp.int32(node), jnp.int32(v))
            result['split_range'].append([int(l), int(r)])
        p = int(max_split.size)
        for node in tree['available_queries']:
            used = _moves.fully_used_variables(var, split, max_split, jnp.int32(node))
            _, num = _moves._process_exclude(p, used)
            result['num_available'].append(int(num))
        for seed in tree['choice_seeds']:
            key = jax.random.key(seed)
            leaf, num_growable, prob, num_prunable = _moves.choose_leaf(
                key, split, affluence, ppg)
            partial = _moves.compute_partial_ratio(prob, num_prunable, leaf)
            result['grow'].append({'node': int(leaf), 'num_growable': int(num_growable),
                                   'prob_choose': bits(prob)[0] if np.ndim(prob) else bits([prob])[0],
                                   'num_prunable': int(num_prunable),
                                   'partial_ratio': bits([partial])[0]})
            node, num_prunable, prob = _moves.choose_leaf_parent(key, split, affluence, ppg)
            partial = _moves.compute_partial_ratio(prob, num_prunable, node)
            result['prune'].append({'node': int(node), 'num_prunable': int(num_prunable),
                                    'prob_choose': bits([prob])[0],
                                    'partial_ratio': bits([partial])[0]})
        for query in tree['complete_queries']:
            u = query['node']
            lrt_nodes = jnp.array([[2 * u, 2 * u + 1, u]], dtype=jnp.int32)
            moves = _moves.Moves(
                allowed=jnp.array([True]),
                grow=jnp.array([query['grow']]),
                num_growable=jnp.array([query['num_growable']], dtype=jnp.int32),
                lrt_nodes=lrt_nodes,
                partial_ratio=jnp.asarray(f32([query['partial_ratio']])),
                log_trans_prior_ratio=None,
                grow_var=jnp.array([0], dtype=jnp.int32),
                grow_split=jnp.array([0], dtype=jnp.int32),
                var_tree=var[None, :],
                lrt_growable=jnp.array([[query['rule_left'], query['rule_right'], True]]),
                lrt_affluent=jnp.array([[query['affluent_left'], query['affluent_right'],
                                         True]]),
                logu=jnp.zeros(1, dtype=jnp.float32),
                acc=None,
                to_prune=None,
            )
            completed = _step.complete_ratio(moves, pnt)
            result['complete'].append(bits(completed.log_trans_prior_ratio)[0])
        out['trees'].append(result)
    key = jax.random.key(0)
    for case in request['likelihood']:
        nl, nr = case['counts']
        prec_trees = jnp.array([[0, nl + nr, nl, nr]], dtype=jnp.uint32)
        eci = jnp.asarray(f32([case['error_cov_inv']])[0])
        lpci = jnp.asarray(f32([case['leaf_prior_cov_inv']])[0])
        z = jnp.asarray(f32([0] + case['z'])[None, :])
        prelf = _step._precompute_leaf_terms_uv(key, prec_trees, eci, lpci, z)
        lrt_nodes = jnp.array([[2, 3, 1]], dtype=jnp.int32)
        prelkv = _step._precompute_likelihood_terms_uv(eci, lpci, prelf, lrt_nodes)
        sl, sr = f32(case['sums'])
        resid_lrt = jnp.asarray(np.array([sl, sr, 0.0], dtype=np.float32))
        resid_lrt = _step._fill_lrt_total(resid_lrt)
        one = jax.tree.map(lambda x: x[0], prelkv)
        llk = _step._compute_likelihood_ratio_uv(resid_lrt, one)
        resid_tree = jnp.stack([jnp.float32(0), resid_lrt[2], resid_lrt[0], resid_lrt[1]])
        leaves = resid_tree * prelf.mean_factor[0] + prelf.centered_leaves[0]
        out['likelihood'].append({'log_ratio': bits([llk])[0],
                                  'leaves': bits(leaves[1:4]),
                                  'lrt': bits(one.lrt),
                                  'log_sqrt_term': bits([one.log_sqrt_term])[0]})
    # Backlog gap 7: real precision totals per leaf (error scales).
    out['weighted_likelihood'] = []
    for case in request.get('weighted_likelihood', []):
        wl, wr = f32(case['precisions'])
        prec_trees = jnp.asarray(np.array([[0.0, wl + wr, wl, wr]], dtype=np.float32))
        eci = jnp.asarray(f32([case['error_cov_inv']])[0])
        lpci = jnp.asarray(f32([case['leaf_prior_cov_inv']])[0])
        z = jnp.asarray(f32([0] + case['z'])[None, :])
        prelf = _step._precompute_leaf_terms_uv(key, prec_trees, eci, lpci, z)
        lrt_nodes = jnp.array([[2, 3, 1]], dtype=jnp.int32)
        prelkv = _step._precompute_likelihood_terms_uv(eci, lpci, prelf, lrt_nodes)
        sl, sr = f32(case['sums'])
        resid_lrt = _step._fill_lrt_total(jnp.asarray(np.array([sl, sr, 0.0], dtype=np.float32)))
        one = jax.tree.map(lambda x: x[0], prelkv)
        llk = _step._compute_likelihood_ratio_uv(resid_lrt, one)
        resid_tree = jnp.stack([jnp.float32(0), resid_lrt[2], resid_lrt[0], resid_lrt[1]])
        leaves = resid_tree * prelf.mean_factor[0] + prelf.centered_leaves[0]
        out['weighted_likelihood'].append({'log_ratio': bits([llk])[0],
                                           'leaves': bits(leaves[1:4]),
                                           'lrt': bits(one.lrt)})
    # Backlog gap 7: the blocked mass of the sparse prior's augmentation, and
    # the exponential variates `lambda_u` it drew from the same key.
    out['blocked'] = []
    for case in request.get('blocked', []):
        var, split, _, max_split, _, _ = tree_arrays(case['tree'])
        (half,) = split.shape
        d_minus_1 = half.bit_length() - 1
        log_s = jnp.asarray(f32(case['log_s']))
        s = _step.S.from_log_s(log_s, max_split > 0, 2 * d_minus_1)
        key_b = jax.random.key(case['seed'])
        blocked = _step.log_blocked_mass_tree(key_b, var, split, max_split, s)
        lam = jax.random.exponential(key_b, (half,))
        out['blocked'].append({'log_blocked': bits(blocked), 'lambda': bits(lam)})
    for case in request['forests']:
        X = as_uint(case['X'], np.uint16)
        trees = grove.TreesTrace(
            var_tree=as_uint(case['var'], np.uint16),
            split_tree=as_uint(case['split'], np.uint16),
            leaf_tree=jnp.asarray(f32(case['leaf'])),
        )
        values = grove.evaluate_forest(X, trees, sum_batch_axis=0)
        indices = grove.traverse_forest(X, trees.var_tree, trees.split_tree)
        out['forests'].append({'values': bits(values),
                               'indices': np.asarray(indices).astype(int).tolist()})
    return out


def chains(request):
    # `init` donates its array arguments, so each chain gets fresh copies.
    X_np = np.array(request['X'], dtype=np.uint16)  # p x n
    y_np = np.array(request['y'], dtype=np.float32)
    max_split_np = np.array(request['max_split'], dtype=np.uint16)
    probes = as_uint(request['probes'], np.uint16)  # p x q
    levels = int(request['levels'])
    p_nonterminal = make_p_nonterminal(levels, request['alpha'], request['beta'])
    nburn, nsave = int(request['nburn']), int(request['nsave'])
    thin = int(request.get('thin', 1))
    results = []
    for seed in request['seeds']:
        state = init(
            X=jnp.array(X_np),
            y=jnp.array(y_np),
            offset=0.0,
            max_split=jnp.array(max_split_np),
            num_trees=int(request['ntrees']),
            p_nonterminal=p_nonterminal,
            leaf_prior_cov_inv=Wishart(None, None, 1.0 / request['tau2']),
            error_cov_inv=Wishart(request['nu'], request['nu'] * request['lambda'],
                                  1.0 / request['sigma2_init']),
            min_points_per_leaf=request['min_leaf_n'],
            min_points_per_decision_node=None,
            filter_splitless_vars=int(np.sum(np.array(request['max_split']) == 0)),
        )
        key = jax.random.key(seed)
        sigma2, f, leaves = [], [], []
        start = time.perf_counter()
        for sweep in range(nburn + thin * nsave):
            key, sub = jax.random.split(key)
            state = step(sub, state)
            if sweep >= nburn and (sweep - nburn + 1) % thin == 0:
                sigma2.append(float(1.0 / state.error_cov_inv.value))
                values = grove.evaluate_forest(probes, state.forest, sum_batch_axis=0)
                f.append(np.asarray(values + state.forest.offset, dtype=np.float64).tolist())
                leaves.append(float(grove.forest_mean_leaves(state.forest.split_tree)))
        elapsed = time.perf_counter() - start
        results.append({'seed': seed, 'sigma2': sigma2, 'f': f, 'mean_leaves': leaves,
                        'wall_seconds': elapsed})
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
