# Multivariate and mixed outcomes: bartz companion
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Two continuous outcomes](#two-continuous-outcomes)
- [Adding a binary outcome](#adding-a-binary-outcome)

## Overview

The same analysis as the Julia vignette, with bartz 0.14.0 (the engine
the package’s multivariate model was ported from) through its public
`Bart` interface, on the same CSV files. This is not a validation.
bartz’s defaults differ from the Julia call (its quantile cutpoint grid,
its minimum of ten rows per decision node, its own random streams;
`num_chain_devices = None` runs the chains on one device), so the
numbers are not expected to agree with the Julia render. The matched
comparison of the two samplers is the package’s parity work, not this
page.

## Setup

``` python
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import csv
import math

import bartz
import numpy as np

bartz.__version__
```

    '0.14.0'

## Data

``` python
def read(path):
    with open(path) as io:
        rows = list(csv.DictReader(io))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}

df = read('../data.csv')
test = read('../data_test.csv')
X = np.stack([df[f'x{j}'] for j in range(1, 5)])          # bartz wants p x n
Xtest = np.stack([test[f'x{j}'] for j in range(1, 5)])
X.shape, Xtest.shape
```

    ((4, 300), (4, 500))

## Two continuous outcomes

bartz takes the outcomes as the rows of `y_train` (`k x n`). `maxdepth`
counts levels, so `maxdepth = 5` is the Julia `max_depth = 4`.

``` python
Y = np.stack([df['y1'], df['y2']]).astype(np.float32)
fit = bartz.Bart(X, Y, num_trees=50, maxdepth=5, n_burn=1000, n_save=1000,
                 num_chains=2, seed=22, printevery=None, pbar=False,
                 num_chain_devices=None)
prec = np.asarray(fit.get_latent_prec())[:, 1000:]          # chains x draws x 2 x 2
C = np.linalg.inv(prec.reshape(-1, 2, 2).astype(np.float64))
rho = C[:, 0, 1] / np.sqrt(C[:, 0, 0] * C[:, 1, 1])
{'mean_covariance': np.round(C.mean(axis=0), 3).tolist(),
 'correlation': round(float(rho.mean()), 3),
 'interval': np.round(np.quantile(rho, [0.025, 0.975]), 3).tolist()}
```

    {'mean_covariance': [[0.272, 0.147], [0.147, 0.313]],
     'correlation': 0.502,
     'interval': [0.404, 0.591]}

``` python
def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

p = np.asarray(fit.predict(Xtest))                          # 2 x 500
{'y1': round(rmse(p[0], test['f1']), 3), 'y2': round(rmse(p[1], test['f2']), 3)}
```

    {'y1': 0.154, 'y2': 0.203}

## Adding a binary outcome

`outcome_type` names the kind of each row of `y_train`; `sigma_mu_df`
puts a Wishart prior on the leaf precision.

``` python
Y3 = np.stack([df['y1'], df['y2'], df['y3']]).astype(np.float32)
mixed = bartz.Bart(X, Y3, outcome_type=['continuous', 'continuous', 'binary'],
                   num_trees=50, maxdepth=5, sigma_mu_df=5.0, n_burn=1000, n_save=1000,
                   num_chains=2, seed=24, printevery=None, pbar=False,
                   num_chain_devices=None)
prec = np.asarray(mixed.get_latent_prec())[:, 1000:].reshape(-1, 3, 3).astype(np.float64)
np.round(np.linalg.inv(prec).mean(axis=0), 3)
```

    array([[0.257, 0.   , 0.   ],
           [0.   , 0.305, 0.   ],
           [0.   , 0.   , 1.   ]])

``` python
pm = np.asarray(mixed.predict(Xtest))                       # 3 x 500, probability for y3
truth = np.array([0.5 * math.erfc(-f / math.sqrt(2)) for f in test['f3']])
{'rmse_probability': round(rmse(pm[2], truth), 3),
 'brier': round(float(np.mean((pm[2] - test['y3']) ** 2)), 3),
 'brier_true_probability': round(float(np.mean((truth - test['y3']) ** 2)), 3)}
```

    {'rmse_probability': 0.111, 'brier': 0.168, 'brier_true_probability': 0.149}
