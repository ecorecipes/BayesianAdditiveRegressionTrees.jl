"""Black-box adapter for PyMC-BART 0.13.1 (M9 particle-Gibbs screen).

Usage: python -I pymc_bart.py REQUEST.json RESULT.json

Builds the workload's model through PyMC-BART's public interface only
(pymc_bart.BART, pymc_bart.bartrs.PGBART as the step for the tree variable,
PyMC's own step for the noise variance), samples it with one seed per chain,
and writes the draws of the sum of trees at the probe rows, the noise
variance where there is one, and the realized settings. No PyMC-BART source
was read to write this file.

The probes are extra rows of the BART variable's covariate matrix, with the
likelihood on the training rows only, and the sum of trees at those rows is
read from the posterior draws (manifest amendment 1: pm.set_data followed by
pm.sample_posterior_predictive returned the training-row values unchanged in
this release). Y at the probe rows is the mean of Y.
"""

import json
import sys
import warnings

import numpy as np


def main(request_path, result_path):
    with open(request_path) as io:
        req = json.load(io)
    import pymc as pm
    import pymc_bart as pmb

    X = np.asarray(req["X"], dtype=float)
    y = np.asarray(req["y"], dtype=float)
    probes = np.asarray(req["probes"], dtype=float)
    kind = req["kind"]
    m = int(req["ntrees"])
    chains, burn, thin, nsave = (int(req[k]) for k in ("chains", "burn", "thin", "nsave"))
    seeds = [int(s) for s in req["seeds"]]
    batch = float(req["batch"])
    n = X.shape[0]

    # Y is what PyMC-BART uses for its starting value and leaf scale; for
    # counts it is given on the scale of the sum of trees.
    Y = np.log(y + 1) if kind == "poisson" else y
    X_all = np.vstack([X, probes])
    Y_all = np.concatenate([Y, np.full(probes.shape[0], Y.mean())])

    with pm.Model():
        mu = pmb.BART("mu", X_all, Y_all, m=m, alpha=float(req["alpha"]),
                      beta=float(req["beta"]))
        eta = mu[:n]
        if kind == "gaussian":
            sigma2 = pm.InverseGamma("sigma2", alpha=float(req["sigma2_shape"]),
                                     beta=float(req["sigma2_scale"]))
            pm.Normal("y", mu=eta, sigma=pm.math.sqrt(sigma2), observed=y)
        elif kind == "poisson":
            pm.Poisson("y", mu=pm.math.exp(eta), observed=y)
        elif kind == "bernoulli":
            pm.Bernoulli("y", logit_p=eta, observed=y)
        else:
            raise ValueError(f"unknown kind {kind}")
        step = pmb.bartrs.PGBART([mu], num_particles=int(req["nparticles"]),
                                 batch=(batch, batch))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            idata = pm.sample(draws=thin * nsave, tune=burn, chains=chains, cores=1,
                              step=[step], random_seed=seeds, progressbar=False,
                              compute_convergence_checks=False)

    f = np.asarray(idata.posterior["mu"])[:, ::thin, n:]
    result = {"f": f.tolist()}
    if kind == "gaussian":
        result["sigma2"] = np.asarray(idata.posterior["sigma2"])[:, ::thin].tolist()
    result["realized"] = {
        "version": pmb.__version__,
        "pymc": pm.__version__,
        "ntrees": m,
        "num_particles": int(req["nparticles"]),
        "batch": [batch, batch],
        "chains": int(f.shape[0]),
        "ndraws": int(f.shape[1]),
        "tune": burn,
        "seeds": seeds,
    }
    with open(result_path, "w") as io:
        json.dump(result, io)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
