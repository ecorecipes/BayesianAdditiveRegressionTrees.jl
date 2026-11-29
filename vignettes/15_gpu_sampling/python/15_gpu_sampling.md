# GPU sampling with the fixed-depth model: bartz companion
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting](#fitting)
- [Accuracy](#accuracy)

## Overview

The same model as the Julia vignette, with bartz 0.14.0 (the engine the
package’s fixed-depth model was ported from) through its public `Bart`
interface, on the same CSV file. bartz runs on JAX, which can use a GPU;
the pinned environment on the Mac that rendered this page has no Metal
backend for JAX, so the fit runs on the CPU.

This is not a validation and not a timing comparison. bartz’s defaults
differ from the Julia call (its quantile cutpoint grid, its minimum
number of rows per decision node, its own random streams), so the
numbers are not expected to agree with the Julia render, and a time
measured here includes JAX’s compilation. The matched comparison of the
two samplers is the package’s parity work (`lab/wiki/parity/` in the
repository), not this page.

## Setup

``` python
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import csv
import time

import bartz
import jax
import numpy as np

bartz.__version__, jax.__version__, jax.devices()
```

    ('0.14.0', '0.12.1', [CpuDevice(id=0)])

## Data

``` python
with open('../data.csv') as io:
    rows = list(csv.DictReader(io))
df = {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}
X = np.stack([df[f'x{j}'] for j in range(1, 11)]).astype(np.float32)   # bartz wants p x n
y = df['y'].astype(np.float32)
X.shape
```

    (10, 10000)

## Fitting

200 trees, 200 burn-in sweeps and 200 saved draws. bartz’s `maxdepth`
counts levels, so `maxdepth = 6` is the Julia `max_depth = 5`.

``` python
start = time.perf_counter()
fit = bartz.Bart(X, y, num_trees=200, maxdepth=6, n_burn=200, n_save=200,
                 num_chains=1, seed=15, printevery=None, pbar=False,
                 num_chain_devices=None)
elapsed = time.perf_counter() - start
round(elapsed, 2)
```

    3.95

That time is one call, including compilation, on the CPU.

## Accuracy

``` python
p = np.asarray(fit.predict(X))
sd = np.asarray(fit.get_error_sdev())
{'rmse_against_f': round(float(np.sqrt(np.mean((p - df['f']) ** 2))), 4),
 'posterior_mean_sigma': round(float(sd.mean()), 4)}
```

    {'rmse_against_f': 0.3236, 'posterior_mean_sigma': 1.0237}
