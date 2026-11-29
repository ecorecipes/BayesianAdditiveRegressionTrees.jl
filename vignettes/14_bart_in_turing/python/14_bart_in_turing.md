# BART inside a probabilistic program: the PyMC-BART companion
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [The dispersion](#the-dispersion)
- [The regression function](#the-regression-function)

## Overview

The Python companion of vignette 14 fits the same negative binomial
model, with a BART prior on the log mean and an unknown dispersion, in
[PyMC](https://www.pymc.io) with PyMC-BART 0.13.1, on the same CSV
files. It is not a validation: PyMC-BART’s sampler draws leaf values
without an explicit leaf prior, so the two engines are not expected to
agree number for number. A matched comparison of the two samplers is in
the repository’s parity report for PyMC-BART.

## Setup

``` python
import numpy as np
import pandas as pd
import pymc as pm
import pymc_bart as pmb

print("pymc", pm.__version__, "pymc-bart", pmb.__version__)
```

    pymc 6.4.0 pymc-bart 0.13.1

## Data

``` python
df = pd.read_csv("../data.csv")
test = pd.read_csv("../data_test.csv")
X = df[["x1", "x2"]].to_numpy()
y = df["y"].to_numpy()
Xtest = test[["x1", "x2"]].to_numpy()
n, ntest = len(y), len(Xtest)
print(f"mean count {y.mean():.2f}, variance {y.var(ddof=1):.2f}")
```

    mean count 4.39, variance 21.24

## The model

As in the Julia vignette the test rows are extra rows of the BART
variable’s covariate matrix and are left out of the likelihood.
PyMC-BART uses its `Y` argument to start the trees and to scale its leaf
values; it is given the log counts.

``` python
X_all = np.vstack([X, Xtest])
Y = np.log(y + 1)
Y_all = np.concatenate([Y, np.full(ntest, Y.mean())])

with pm.Model() as model:
    mu = pmb.BART("mu", X_all, Y_all, m=20)
    r = pm.Gamma("r", alpha=2, beta=0.5)
    pm.NegativeBinomial("y", mu=pm.math.exp(mu[:n]), alpha=r, observed=y)
    idata = pm.sample(draws=2000, tune=500, chains=1, cores=1, random_seed=2026,
                      progressbar=False, compute_convergence_checks=False)
```

    Sequential sampling (1 chains in 1 job)
    CompoundStep
    >PGBART: [mu]
    >NUTS: [r]
    Sampling 1 chain for 500 tune and 2_000 draw iterations (500 + 2_000 draws total) took 5 seconds.

PyMC’s `Gamma(alpha = 2, beta = 0.5)` is the Gamma with shape 2 and
scale 2 of the Julia vignette, and `NegativeBinomial(mu, alpha)` has
mean `mu` and size `alpha`.

## The dispersion

``` python
rs = idata.posterior["r"].to_numpy().ravel()
print(f"posterior mean of r {rs.mean():.2f}, 90% interval "
      f"({np.quantile(rs, 0.05):.2f}, {np.quantile(rs, 0.95):.2f}); true r = 3")
```

    posterior mean of r 3.20, 90% interval (2.23, 4.40); true r = 3

## The regression function

``` python
F = idata.posterior["mu"].to_numpy().reshape(-1, n + ntest)[:, n:]
fhat = F.mean(axis=0)
lo, hi = np.quantile(F, [0.05, 0.95], axis=0)
f = test["f"].to_numpy()
print(f"test RMSE of the log mean {np.sqrt(np.mean((fhat - f) ** 2)):.3f}; "
      f"90% intervals cover the truth at {100 * np.mean((lo <= f) & (f <= hi)):.0f}% of rows")
```

    test RMSE of the log mean 0.237; 90% intervals cover the truth at 82% of rows

PyMC-BART has no offset: its trees start at the mean of `Y`, the log of
the counts plus one, and fit the log mean directly.
