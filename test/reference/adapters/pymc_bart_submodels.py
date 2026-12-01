"""Fixture of PyMC-BART 0.13.1's submodel predictions (backlog gap 10).

Black-box run, clean room: PyMC-BART is used through its public interface
(`pymc_bart.BART`, `pymc_bart.compute_variable_importance`) and the tree
arrays its BART variable exposes after sampling (`op.all_trees`); no source
is read. Writes the training rows, the full forest of every saved draw
(heap-ordered node arrays: split variable, split value, leaf value) and the
submodel predictions `preds` and full-model predictions `preds_all` that
`compute_variable_importance` returns, so that the package's submodel
traversal can be compared with the engine's offline
(test/test_pgbart_extensions.jl).

The forest of each draw is rebuilt from the run's record: `all_trees[0][0]`
holds the trees at the start of sampling and `all_trees[0][1][d]` the trees
replaced at draw d (the first index of the batch and the new trees, the
batch's trees being consecutive). This reading was confirmed by the sum of
the rebuilt trees reproducing every posterior draw of the variable to
1e-14.

Usage: python -I pymc_bart_submodels.py OUT.json
"""

import json
import sys

import numpy as np
import pymc as pm
import pymc_bart as pmb

NONE = 4294967295


def tree_record(tr):
    size = int(tr.size)
    return dict(
        split_var=[int(v) if int(v) != NONE else -1 for v in list(tr.split_var)[:size]],
        split_val=[float(v) for v in list(tr.split_val)[:size]],
        leaf_val=[float(v) for v in list(tr.leaf_val)[:size]],
    )


def heap_predict(t, x):
    i = 0
    while t["split_var"][i] >= 0:
        i = 2 * i + 1 if x[t["split_var"][i]] <= t["split_val"][i] else 2 * i + 2
    return t["leaf_val"][i]


def main(out_path):
    rng = np.random.default_rng(20261130)
    n, p, m = 60, 3, 20
    X = rng.uniform(size=(n, p))
    Y = (3 * (X[:, 0] > 0.5) + 2 * X[:, 1] + X[:, 2] * (X[:, 0] > 0.3)
         + rng.normal(scale=0.3, size=n))
    with pm.Model():
        mu = pmb.BART("mu", X, Y, m=m)
        s = pm.HalfNormal("s", 1)
        pm.Normal("y", mu, s, observed=Y)
        idata = pm.sample(tune=200, draws=30, chains=1, random_seed=3, progressbar=False,
                          compute_convergence_checks=False)
    record = mu.owner.op.all_trees[0]
    state = [tree_record(t) for t in record[0]]
    forests = []
    for first, trees in record[1]:
        for k, t in enumerate(trees):
            state[(int(first) + k) % m] = tree_record(t)
        forests.append(list(state))
    draws = idata.posterior["mu"].values[0]
    rebuilt = np.array([[sum(heap_predict(t, x) for t in f) for x in X] for f in forests])
    err = float(np.abs(rebuilt - draws).max())
    assert err < 1e-10, err
    vi = pmb.compute_variable_importance(idata, mu, X, samples=30, random_seed=0)
    out = dict(engine="pymc-bart", version=pmb.__version__, X=X.tolist(),
               forests=forests, indices=[int(i) for i in vi["indices"]],
               preds=np.asarray(vi["preds"]).tolist(),
               preds_all=np.asarray(vi["preds_all"]).tolist(),
               r2_mean=[float(v) for v in vi["r2_mean"]],
               rebuild_error=err)
    with open(out_path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1])
