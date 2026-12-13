# Migrating from R and Python
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [dbarts::bart](#dbartsbart)
- [BART::wbart](#bartwbart)
- [StochTree bart (R and Python)](#stochtree-bart-r-and-python)
- [The same data, three ways](#the-same-data-three-ways)
- [Summary](#summary)

## Overview

This vignette maps the documented arguments of three widely used BART
functions to this package: `bart` from the R package **dbarts**
(0.9-34), `wbart` from the R package **BART** (2.9.10), and `bart` from
**StochTree** (0.4.5, whose R and Python interfaces take the same
parameters). The argument lists come from each function’s help page.

Two cautions come first.

**A matching argument is not a matching model.** The engines’ defaults
differ from this package’s and from each other’s: cutpoint grids, the
response transform, the leaf prior, the tree prior’s treatment of rules
that leave a node empty, the move set. Setting the same `k` and the same
number of trees does not make two engines sample the same posterior. The
table entries say “same role” where a parameter plays the same part in
the model, not that its effect is identical.

**What has been compared, and what was found.** The package’s
comparisons with the classic R engines are reported on the documentation
page “Comparison with Other Engines” and in the project’s parity
reports. In short: dbarts restricted to grow and prune moves, run on a
matched target (`constraint_policy = :globally_conditioned_prior` here),
agreed with the exact posterior on two enumerable problems and with this
package on the Friedman data. dbarts with its default moves and
BayesTree failed one of the two exact problems. BART’s `wbart` did not
sample the target its specification describes, on any problem tried, and
no equivalence with it is claimed. StochTree’s MCMC sampler has a
separate, experimental compatibility profile that reproduces its
transitions bit for bit on a development machine; it is not what `bart`
runs. Nothing else is claimed.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Printf
using Statistics
```

## dbarts::bart

| dbarts argument (default) | This package | Notes |
|:---|:---|:---|
| `x.train`, `y.train` | `X`, `y` | `X` a matrix or any table; a data frame’s factors are dummy coded by both (see the Predictors page for the convention here). |
| `x.test` | `predict(fit, Xtest; draws = true)` | Prediction is a separate call. |
| `sigest` (`NA`: residual sd of a linear fit) | `sigest` (`nothing`: the same idea, `noise_scale_estimate`) | Same role. |
| `sigdf` (3), `sigquant` (0.9) | `nu` (3.0), `calibration_q` (0.9) | Same role. |
| `k` (2) | `k` (2.0) | Same role. |
| `power` (2), `base` (0.95) | `beta` (2.0), `alpha` (0.95) | Same role. |
| `splitprobs` | `split_prior = FixedSplitPrior(weights)` | Or `DirichletSplitPrior(...)` for a learned sparse prior. |
| `binaryOffset` | `outcome = ProbitOutcome(; offset = ...)` | Also `LogitOutcome(; offset = ...)` for logistic regression. |
| `weights` | `weights = w` | Precision weights by default (`weight_convention = :precision`); `:sd_multiplier` matches `wbart`’s `w`. |
| `ntree` (200) | `ntrees` (200) |  |
| `ndpost` (1000), `nskip` (100), `keepevery` (1) | `nsave` (1000), `nburn` (1000), `nthin` (1) | The burn-in default differs. `nsave` is per chain. |
| `nchain` (1), `nthread` (1), `combinechains` (TRUE) | `nchains` (1); threads from `julia --threads`; chains never combined | Draw arrays keep a chain axis; pool with `vec`. |
| `usequants` (FALSE), `numcut` (100) | `cutpoints = UniformGrid(100)` or `QuantileGrid(100)` | Same conventions; the grids are not identical in detail. The default here is every midpoint. |
| `printcutoffs` | `fit.data.cutpoints` |  |
| `keeptrainfits` (TRUE) | always: `fitted(fit)`, `fit.fitted_sd`; draws with `retain = (:trees, :fitted)` |  |
| `keeptrees` (FALSE) | `retain = :trees` (the default) |  |
| `proposalprobs` | `grow_weight`, `prune_weight`, `change_weight`, `swap_weight` | All four moves are supported (defaults `0.5, 0.5, 0.0, 0.0`). |
| `keepsampler`, `sampleronly` | `BARTSampler` | A mutable sampler that can be advanced with `sample!`. |
| `seed` (`NA`) | `seed` (`nothing`) | Unseeded unless given; the drawn seed is recorded. |
| `printevery`, `verbose`, `keepcall` | none |  |
| to state the target dbarts’s specification describes | `constraint_policy = :globally_conditioned_prior` | Changes the tree prior and the model fingerprint. |

Outputs: `fit$sigma` is `sigma(fit)` (draws × chains),
`fit$yhat.train.mean` is `fitted(fit)`, `fit$varcount` is
`varcount(fit)` (draws × chains × columns), and `predict(fit, newdata)`
(draws × rows) corresponds to `predict(fit, Xnew; draws = true)` (draws
× chains × rows).

## BART::wbart

| wbart argument (default) | This package | Notes |
|:---|:---|:---|
| `x.train`, `y.train`, `x.test` | `X`, `y`, `predict` |  |
| `sparse`, `theta`, `omega`, `a`, `b`, `augment`, `rho` | `split_prior = DirichletSplitPrior(; a, b, rho, concentration, groups, augment)` | `concentration` fixes $\theta$; `omega` is omitted because it has no effect in R BART 2.9.x. |
| `xinfo` | `cutpoints = [grid1, grid2, ...]` | One strictly increasing vector per column. |
| `usequants` (FALSE), `numcut` (100) | `UniformGrid(100)`, `QuantileGrid(100)` | As for dbarts. |
| `cont` | none |  |
| `rm.const` (TRUE) | not needed | A constant column has no cutpoint and is never split. |
| `sigest`, `sigdf`, `sigquant`, `k`, `power`, `base` | `sigest`, `nu`, `calibration_q`, `k`, `beta`, `alpha` | Same roles. |
| `sigmaf` | none; set `k` | The leaf prior scale is `0.5 / (k sqrt(ntrees))` on the transformed response. |
| `lambda` | none; set `sigest` | `lambda` is calibrated from `sigest` (`calibrate_lambda`). |
| `fmean` (`mean(y.train)`) | `response_transform` | wbart centres the response at its mean; this package maps its range to `[-0.5, 0.5]`. A supplied transform requires an explicit `k`. |
| `w` | `weights = w, weight_convention = :sd_multiplier` | `bart` defaults to `:precision` ($\sigma^2 / w_i$); `:sd_multiplier` gives $\sigma w_i$ as in `wbart`. |
| `ntree`, `ndpost`, `nskip`, `keepevery` | `ntrees`, `nsave`, `nburn`, `nthin` |  |
| `nkeeptrain`, `nkeeptest`, `nkeeptestmean`, `nkeeptreedraws` | `retain` | `:trees`, `:fitted`, `:probes` or `:summary`. |
| `printevery`, `transposed` | none |  |
| to state the target wbart’s specification describes | `constraint_policy = :globally_conditioned_prior`, `variable_mass = :uniform_all_variables`, `min_leaf_n = 5` | wbart was found not to sample this target; see above. |

Outputs: `wbart` returns every iteration of `sigma`, burn-in included
(length `nskip + ndpost * keepevery`, so post-burn-in draws are
`fit$sigma[nskip + keepevery * seq_len(ndpost)]`; by contrast `dbarts`
puts burn-in draws in `first.sigma`). In this package `sigma(fit)` holds
the `nsave` retained draws only; pass `keep_burnin = true` (and read
`warmup_draws(fit)`) when you also want burn-in draws. `fit$varcount`
and `fit$varprob` correspond to `varcount(fit)` and
`variable_inclusion(fit).proportions`.

## StochTree bart (R and Python)

| StochTree parameter (default) | This package | Notes |
|:---|:---|:---|
| `X_train`, `y_train`, `X_test` | `X`, `y`, `predict` | StochTree one-hot encodes unordered factors and passes ordered ones as integers, as `PredictorMap` does. |
| `leaf_basis_*` | `bart_basis(X, B, y; ...)` | Or `bart_composite` when combining with random effects or a variance forest. |
| `rfx_*` | `bart_random_effects(X, groups, y; ...)` | Or `bart_composite` when combining with a basis or variance forest. |
| `observation_weights` | `weights = w` | Precision weights by default (`weight_convention = :precision`). |
| `num_gfr` (5) | `ngfr` (0) | Grow-from-root warm starts; set `ngfr = 5` to warm-start, or `num_gfr = 0` in StochTree for pure MCMC. |
| `num_burnin` (0), `num_mcmc` (100) | `nburn` (1000), `nsave` (1000) |  |
| `previous_model_json` | `BARTSampler` and `sample!` to continue; `save_fit` to store | The formats differ. |
| `general_params$standardize` (TRUE) | always a range transform | StochTree standardizes by mean and standard deviation. |
| `sample_sigma2_global` (TRUE) | always sampled |  |
| `sigma2_global_init` | `initial_sigma2` (transformed scale) |  |
| `sigma2_global_shape`, `sigma2_global_scale` (0, 0) | `nu`, `sigest`, `calibration_q` | StochTree’s default is the improper limit; this package always calibrates a proper prior (shape `nu / 2`, scale `nu * lambda / 2`). |
| `variable_weights` | `split_prior = FixedSplitPrior(weights)` | Or `DirichletSplitPrior(...)` for a learned sparse prior. |
| `random_seed` | `seed` |  |
| `keep_every`, `num_chains` | `nthin`, `nchains` |  |
| `keep_burnin`, `keep_gfr`, `verbose`, `num_threads` | `keep_burnin`, `keep_gfr` (via `warmup_draws(fit)`); threads from `julia --threads` | Within-chain threading is available via `row_block`; no `verbose`. |
| `outcome_model`, `probit_outcome_model` | `outcome = ProbitOutcome()`, `LogitOutcome()`, or `bart_cloglog` | Also `bart_multinomial`, `bart_survival`, `bart_aft`, `bart_heteroskedastic` and `bcf`. |
| `mean_forest_params$num_trees` (200) | `ntrees` (200) |  |
| `alpha` (0.95), `beta` (2) | `alpha`, `beta` | Same role. |
| `min_samples_leaf` (5) | `min_leaf_n` (1) | The defaults differ. |
| `max_depth` (10) | `max_depth` (`nothing`, no limit) | The defaults differ. |
| `sigma2_leaf_init` (`1/num_trees`), `sample_sigma2_leaf` (FALSE) | `k`, or `sample_leaf_scale = true` / `InverseGammaLeafScale(...)` | Different parameterization on a different response scale; `sample_leaf_scale` samples $\tau^2$. |
| `keep_vars`, `drop_vars` | select the columns |  |
| `cutpoint_grid_size`, `num_features_subsample` | `num_features_subsample` (with `ngfr > 0`) | Also `nosplit_penalty`; cutpoints come from `cutpoints = ...`. |

The compatibility profile
`BayesianAdditiveRegressionTrees.Compat.StochTree(v"0.4.5")` reproduces
StochTree’s own MCMC transitions; it is experimental, unexported and
described on the “Compatibility Mode” page.

## The same data, three ways

The data are Friedman’s function on five uniform predictors with unit
noise (200 rows, `vignettes/generate_data.jl`).

``` julia
df = CSV.read("data.csv", DataFrame)
X = Matrix(df[:, ["x1", "x2", "x3", "x4", "x5"]])
y = df.y
settings = Dict(:ntrees => 200, :k => 2.0, :nu => 3.0, :calibration_q => 0.9,
    :alpha => 0.95, :beta => 2.0, :nburn => 1000, :nsave => 1000, :seed => 1)
default = bart(X, y; settings...)
dbarts_target = bart(X, y; settings..., cutpoints = UniformGrid(100),
    constraint_policy = :globally_conditioned_prior)
wbart_target = bart(X, y; settings..., cutpoints = UniformGrid(100),
    constraint_policy = :globally_conditioned_prior,
    variable_mass = :uniform_all_variables, min_leaf_n = 5)
```

    BARTFit{Float64}: Gaussian BART, 200 observations, 5 predictors
      trees: 200, chains: 1, saved draws per chain: 1000 (burn-in 1000, thinning 1)
      retained: trees
      noise calibration: sigest = 2.849 (ols)
      posterior mean of sigma: 0.8588
      acceptance: grow 28.0% prune 31.6%
      note: R-hat and effective sample sizes were not computed: load MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them.

The three are different models and have different fingerprints:

``` julia
fits = ["package default" => default, "dbarts target" => dbarts_target,
    "wbart target" => wbart_target]
DataFrame(model = first.(fits),
    fingerprint = [last(f).model_fingerprint[1:12] for f in fits],
    mean_sigma = [round(mean(sigma(last(f))); digits = 3) for f in fits],
    leaves_per_tree = [round(mean(tree_sizes(last(f))); digits = 3) for f in fits],
    rmse_to_f = [round(sqrt(mean(abs2, fitted(last(f)) .- df.f)); digits = 3) for f in fits])
```

<div><div style = "float: left;"><span>3×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model           | fingerprint  | mean_sigma | leaves_per_tree | rmse_to_f |
|----:|:----------------|:-------------|-----------:|----------------:|----------:|
|     | String          | String       |    Float64 |         Float64 |   Float64 |
|   1 | package default | eb08777df0da |      0.852 |           2.509 |     0.668 |
|   2 | dbarts target   | 7e37e6c68785 |      0.842 |           2.485 |     0.661 |
|   3 | wbart target    | 2db62fbdea25 |      0.859 |           2.375 |     0.665 |

</div>

The regression functions are close; the ensembles differ in their size,
because the tree priors differ. The companion in `R/` runs
`dbarts::bart`, `BART::wbart` and `stochtree::bart` on the same CSV file
with the arguments in the tables above.

## Summary

Most arguments of the three functions — including split priors,
observation weights, binary/ordinal outcomes, grow-from-root warm
starts, leaf regression and random effects — have a counterpart here
(either on `bart` directly or via dedicated `bart_*` entry points); the
counterpart plays the same role in the model, and the defaults often
differ. A comparison of results between engines is meaningful only for
matched models, and the recorded comparisons are in the parity reports.
