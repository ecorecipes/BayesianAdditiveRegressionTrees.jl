# Diagnostics

A BART posterior is explored by a Markov chain, and nothing guarantees that
a finite chain has explored it. This page lists what the package reports
about a run and what each report can and cannot show. Summaries of the
fitted function (variable inclusion, partial dependence) are at the end.

## What the display of a fit reports

The REPL display of a [`BARTFit`](@ref) gives the acceptance rates of the
tree moves, pooled over chains, and, when the MCMCDiagnosticTools package is
loaded, the rank-normalized split R-hat and the bulk and tail effective
sample sizes of the noise standard deviation `sigma`, with a plain warning
for each check that fails.

```@example diagnostics
using BayesianAdditiveRegressionTrees
using Random

rng = Xoshiro(3)
n = 200
X = rand(rng, n, 5)
y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
    10 .* X[:, 4] .+ 5 .* X[:, 5] .+ randn(rng, n)
fit = bart(X, y; ntrees = 50, nburn = 200, nsave = 200, nchains = 2, seed = 1)
```

Without MCMCDiagnosticTools the display says that R-hat and the effective
sample sizes were not computed. With it:

```julia
using MCMCDiagnosticTools
fit                                   # now shows R-hat and ESS of sigma
convergence_diagnostics(fit)          # the same as a named tuple
```

The thresholds are those Vehtari, Gelman, Simpson, Carpenter and Bürkner
(2021) recommend: R-hat below 1.01 and both effective sample sizes above
400. [`convergence_diagnostics`](@ref) takes others as keywords.

MCMCDiagnosticTools is a weak dependency rather than a dependency: through
StatsFuns it loads `libRmath`, which is GPL-licensed, and the package keeps
GPL binaries out of its runtime dependencies
(`lab/wiki/plan/licensing-and-clean-room.md` in the repository).

## What the checks can show

`sigma` is the one scalar that every BART model samples and that is
comparable across draws; the trees themselves are not, because their
labels and structures change from draw to draw. A poor R-hat or a small
effective sample size on `sigma` is a reason not to trust the run. A good
one is a necessary condition, not a sufficient one: the ensemble can be
stuck in one region of tree space while `sigma` looks settled. Check more
functionals: the regression function at fixed points (`retain = :probes`),
the mean tree size ([`tree_sizes`](@ref)) and the split counts
([`varcount`](@ref)), across several chains started from different random
streams (`nchains`). The MCMCChains extension puts all of these in one
`Chains` object (see [Integrations](integrations.md)).

```@example diagnostics
size(tree_sizes(fit)), round.(sum(tree_sizes(fit); dims = 1) ./ 200; digits = 2)
```

Acceptance rates of the grow and prune moves are typically low, because
most proposals change a tree that already fits; a rate near zero for a long
run says that the trees are no longer moving. The rates are counted over the
saved sweeps:

```@example diagnostics
acceptance_rates(fit)
```

## Posterior tree deviance

[`tree_deviance`](@ref) is a scalar per draw that does see the trees: minus
twice the log posterior of the tree structures and `sigma` with the leaf
values integrated out (the `ptd` diagnostic of Butcher's BART.jl, ported).
Trace it, and compute its R-hat across chains, like `sigma`; a trend or a
disagreement between chains says the ensemble has not settled.

```@example diagnostics
round.(tree_deviance(fit)[1:3, :]; digits = 1)
```

## Variable inclusion

[`variable_inclusion`](@ref) counts the split rules that use each variable,
per draw, and summarizes them over draws: the mean count, the mean
proportion of rules (Chipman, George and McCulloch 2010, section 4.4) and the
fraction of draws in which the variable is used at all. Dummy columns of a
factor, and a missingness indicator, are counted with their variable unless
`by = :column` is passed.

```@example diagnostics
inclusion = variable_inclusion(fit)
round.(inclusion.mean_proportion; digits = 3)
```

Split counts measure how often a variable is used, not how much it matters,
and they are biased towards variables with many cutpoints or many columns;
with many irrelevant predictors every variable is used now and then. A
sparsity-inducing prior on the split variables is the remedy that the BART
literature proposes; it is part of milestone M5's sampler work.

## Partial dependence

[`partial_dependence`](@ref) evaluates, for each posterior draw, the average
prediction over the training rows with one variable set to a grid value and
the others left at their training values (Friedman 2001). Its credible band
comes from the draws. With `ice = true` it also returns the individual
conditional expectation curves of Goldstein et al. (2015), one per training
row.

```@example diagnostics
pd = partial_dependence(fit, 4; grid = [0.1, 0.5, 0.9])
round.(hcat(pd.grid, pd.lower, pd.mean, pd.upper); digits = 2)
```

Partial dependence averages over the empirical distribution of the other
predictors, which is not the conditional distribution given the variable.
Where predictors are dependent it evaluates the function at combinations
that do not occur in the data, and a flat curve can hide an interaction that
the ICE curves show. The computation costs one tree traversal per training
row, grid value, draw and tree; pass `rows` to average over a subset.

## Two variables

With a tuple of two variables, [`partial_dependence`](@ref) evaluates the
same average on the product of two grids (the two-variable partial
dependence of dbarts' and BayesTree's `pd2bart`). Its posterior mean is a
matrix with one row per value of the first variable; the draws give a
credible band for each cell. The cost is one prediction at every row for
each pair of grid values, so the default grids have up to 10 values each.

```@example diagnostics
pd2 = partial_dependence(fit, (1, 2); grid = ([0.1, 0.5, 0.9], [0.1, 0.9]))
round.(pd2.mean; digits = 2)
```

An interaction shows as a mean whose differences along one variable change
with the other: here the effect of `x1` depends on `x2` through
`sin(pi x1 x2)`.

## Other fit types

[`partial_dependence`](@ref), [`convergence_diagnostics`](@ref) and the
MCMCChains conversion have methods for every fit type with a prediction
function or a Markov chain, computed from the draws that `predict` reports;
the table in the [API overview](api.md) lists them, and the methods'
docstrings below say what each fit type averages (the CATE of a causal fit,
the point prediction of BART-BMA). A verb that is not defined for a fit
type raises an `ArgumentError` that says why.

## API

```@docs
convergence_diagnostics
tree_deviance
variable_inclusion
partial_dependence
```
