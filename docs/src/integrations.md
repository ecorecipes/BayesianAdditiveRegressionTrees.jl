# Integrations

The core package depends on Tables.jl and a few small packages. Everything
else is a package extension: it is loaded automatically when you load the
package it integrates with, and costs nothing otherwise.

| Load | Provides |
| :---- | :---- |
| (core) Tables.jl | Any table as predictors: `bart(table, y)`, `predict(fit, table)` ([Predictors](predictors.md)) |
| StatsModels | `bart(@formula(y ~ x1 + x2), table)` |
| CategoricalArrays | `CategoricalArray` columns as unordered or ordered categoricals, with their declared levels |
| MLJModelInterface (or MLJ) | [`BARTRegressor`](@ref), [`BARTClassifier`](@ref) and [`MIARegressor`](@ref), MLJ models |
| MCMCChains | `Chains(fit)` |
| MCMCDiagnosticTools | R-hat and effective sample sizes in [`convergence_diagnostics`](@ref) and the display of a fit |
| RecipesBase (loaded by Plots) | Plot recipes for a fit |
| JSON | `save_fit(path, fit; format = :json)` and reading JSON records |
| DecisionTree (`import DecisionTree`) | The random forests of `bart_mia(...; impute_forest = true)` ([Missing Data](missing_data.md)) |

The examples on this page are not run when the manual is built, because the
documentation environment does not load these packages; each extension is
tested in the package's test suite.

## Formulas

```julia
using BayesianAdditiveRegressionTrees, StatsModels, DataFrames

fit = bart(@formula(y ~ x1 + x2 + group), df; ntrees = 100, seed = 1)
predict(fit, newdf)
```

The formula names the response and the predictor columns, nothing more.
Trees find interactions and nonlinear effects themselves, so interaction
terms and function terms (`x1 & x2`, `log(x1)`) are rejected; an intercept
term is ignored. Categorical and missing values are handled by the options
of [`PredictorMap`](@ref) (`ordered`, `missing_values`, `unseen_levels`,
...), passed as keywords, not by StatsModels contrasts. The fit keeps the
map, so `predict(fit, newdf)` needs only the predictor columns.
`StatsAPI.fit(BARTFit, formula, df)` is the same call.

## CategoricalArrays

A `CategoricalArray` column is an unordered categorical, or an ordered one
if the array is ordered. Its declared levels, in their declared order, are
the levels of the variable, including levels that do not occur in the
training rows; each gets an indicator column (or a code) that is constant in
training and therefore never split on. At prediction a `CategoricalArray`
column and a column of plain values are both matched by level.

## MLJ

```julia
using MLJ, BayesianAdditiveRegressionTrees

model = BARTRegressor(ntrees = 100, nburn = 500, nsave = 500, seed = 1)
mach = machine(model, X, y)
fit!(mach)
predict(mach, Xnew)                  # posterior mean
fitted_params(mach).fit              # the BARTFit, for intervals and draws
```

[`BARTRegressor`](@ref) is deterministic: `predict` returns the posterior
mean of the regression function. Credible and predictive intervals come
from the [`BARTFit`](@ref) in the fitted parameters. The model accepts
`Continuous`, `Count`, `Multiclass` and `OrderedFactor` columns and, with
`missing_values` set, missing values. It passes the interface tests of
MLJTestInterface in the package's test suite.

Because an extension cannot add names to the package, the model type lives
in the extension and `BARTRegressor` is a function that constructs it; its
MLJ load path is `BayesianAdditiveRegressionTrees._mlj_model_type(:BARTRegressor)`.

### Classifier

```julia
model = BARTClassifier(link = :probit, nburn = 500, nsave = 500, seed = 1)
mach = machine(model, X, y)          # y a Multiclass or OrderedFactor vector
fit!(mach)
predict(mach, Xnew)                  # UnivariateFinite distributions
predict_mode(mach, Xnew)
```

[`BARTClassifier`](@ref) is probabilistic: each prediction is a
`UnivariateFinite` distribution whose class probabilities are posterior
means. With two classes it is one probit or logit fit (`link`) of the
second class of the target's pool against the first; with more, it is
[`bart_multinomial`](@ref) with `link` and `construction` (`:sequential` or
`:one_vs_rest`). Every class of the pool must have training rows. It passes
the interface tests of MLJTestInterface for binary and multiclass targets
in the package's test suite. Its load path is
`BayesianAdditiveRegressionTrees._mlj_model_type(:BARTClassifier)`.

### The missing-data model

```julia
model = MIARegressor(ntrees = 50, nsave = 500, seed = 1, missing_indicators = true)
mach = machine(model, X, y)          # X a table of numeric columns with missing values
fit!(mach)
predict(mach, Xnew)
```

[`MIARegressor`](@ref) fits [`bart_mia`](@ref) (bartMachine's missingness
incorporated in attributes) and predicts the posterior mean. Its
hyperparameters are `bart_mia`'s, including `missing_indicators`,
`impute_mean`, `impute_forest` and `interaction_constraints`. It passes the
interface tests of MLJTestInterface in the package's test suite. Its load
path is `BayesianAdditiveRegressionTrees._mlj_model_type(:MIARegressor)`.

## MCMCChains

```julia
using MCMCChains

chains = Chains(fit)                 # draws × parameters × chains
summarystats(chains)
```

The chains of the fit stay separate chains and the iterations are the
sweep numbers of the saved draws. The parameters are `sigma` and, when the
fit retained probes, the regression function at each probe row
(`f_probe[i]`); the internals are `mean_tree_size`, `mean_tree_depth` and
`total_leaves`. The model and transition fingerprints are in `chains.info`.
`Chains(fit; probes = false)` leaves the probes out.

Every other MCMC fit converts too: its parameters are those that
[`convergence_diagnostics`](@ref) checks, `sigma` where the model has one,
`mean_f` (or `mean_f[k]` per output or category), the mean over the
training rows of the regression function as `predict` reports it, and `ate`
for a [`BCFFit`](@ref). A [`BMAFit`](@ref) has no posterior draws and the
time-to-event fits are converted through their underlying `BARTFit`; both
refuse with an `ArgumentError`.

## Plots

```julia
using Plots

plot(fit)                                            # sigma trace per chain
plot(fit; kind = :fitted)                            # posterior mean against observed
plot(fit; kind = :inclusion)                         # mean split proportion per variable
plot(fit; kind = :partial_dependence, variable = :x1, ice = true)
plot(fit; kind = :partial_dependence, variable = (:x1, :x2))   # heatmap of the mean
```

The recipes are written with RecipesBase, which Plots loads. A partial
dependence plot takes the keywords of [`partial_dependence`](@ref) (`ngrid`,
`level`, `ice`, `rows`), with the grid passed as `pd_grid` because `grid` is
a Plots attribute; a numeric variable is drawn as a curve with
a credible ribbon, a categorical one as points with error bars. With a
tuple of two variables (and `pd_grid` a tuple of two grids, or `nothing`)
the posterior mean of the two-variable partial dependence is drawn as a
heatmap, with the levels of a categorical variable as tick labels. The
inclusion plot takes `by = :column` to show model columns.

## Saving and loading fits

[`save_fit`](@ref) writes a fit and [`load_fit`](@ref) reads it back. The
record holds everything prediction and the summaries need (retained trees,
cutpoint grids, the binned training predictors, the response transform, the
preprocessing map), the model and transition configurations with their
fingerprints, and every draw and statistic of the fit. The loaded fit is
equal to the original (`==`), and its predictions are bit-identical.

```@example serialization
using BayesianAdditiveRegressionTrees

X = reshape(collect(0.0:0.05:1.95), 40, 1)
fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 50, nsave = 50, seed = 1)
path = tempname() * ".bart"
save_fit(path, fit)
loaded = load_fit(path)
loaded == fit, predict(loaded, X) == predict(fit, X)
```

There are two encodings of one format:

- **Binary** (the default), written with the standard library alone. Every
  number is stored little-endian with its type, so a file written on one
  platform reads identically on any other.
- **JSON** (`format = :json`, with `using JSON`), a portable text document.
  Floating-point numbers are stored as decimal strings that parse back to
  the same bits (and as their bits in hexadecimal for a NaN that carries a
  payload); 64-bit unsigned integers are stored as decimal strings.

A record is a document with `"format"`, `"version"` (currently 5; versions 1
and 2 hold a [`BARTFit`](@ref) and are still read; versions 3 to 5 hold any
fit type; version 4 adds the move counts of a [`FixedDepthFit`](@ref), the
offsets and kept warm-up draws of a [`BARTFit`](@ref), the mask of a
[`MultivariateFit`](@ref), the digest of a supplied starting ensemble and the
fields of a sampled leaf scale; version 5 adds the final chain states of a
[`BARTFit`](@ref) and the parent of a resumed run, the grow-from-root sweeps
and feature subsamples of the basis, random-effects, heteroskedastic,
causal-forest and cloglog fits and of a run's transition configuration, the
outputs, tuning batch and adapted split proposal of a
[`ParticleGibbsFit`](@ref), and the split-probability draws, weights and
leaf-variance draws of a [`FixedDepthFit`](@ref) and the weights of a
[`MultivariateFit`](@ref). A record of an older version is read with each
field it lacks empty, as a fit made without the option it records, and one
that already holds such a field is refused as damaged),
`"package_version"` (informational) and `"fit"`. The fit is a tree of
tagged nodes: every package struct is written field by field with its type
name and parameters, arrays with their element type and dimensions. The
layout is documented at the top of `src/serialization.jl`. Loading rebuilds
every object through its validating constructor and checks the recorded
fingerprints and digests, so a damaged or edited record is rejected. A
record with another format version is rejected with a message naming the
version; a change to any type a fit contains bumps the version.

A record contains the binned training predictors and the training response,
so it discloses the training data up to the cutpoint grids.

## Resuming a fit

[`resume`](@ref) continues the chains of a [`BARTFit`](@ref), in memory or
loaded from a record, as StochTree's `previous_model_json` does. Every fit
records the state in which each chain stopped (its trees and leaf values,
the noise variance, a sampled leaf variance and the state of a Dirichlet
split prior), whatever it retains. A resumed run starts each chain there and
runs the same kernel on the same model and data; it is a new run with its
own seed, not a replay of one longer run, and its transition records the
parent's transition fingerprint and a digest of the starting states.

```@example serialization
more = resume(loaded; nsave = 50, seed = 2)
more.model_fingerprint == fit.model_fingerprint,
more.transition.parent_transition_sha256 == fit.transition_fingerprint
```

Only `BARTFit`s can be resumed; the other fit types do not record the final
state of their chains and are refused, as is a record older than format 5.

```@docs
resume
```

## Reading a model saved by StochTree

[`load_stochtree`](@ref) reads a model that StochTree's R package (version
0.4.5) saved with `saveBARTModelToJsonFile` or `saveBCFModelToJsonFile`,
and `predict` computes from it what StochTree's own `predict` returns: the
same draws, in StochTree's layout (rows by draws) and order of operations.
It needs `using JSON`.

```julia
using BayesianAdditiveRegressionTrees, JSON

model = load_stochtree("bcf_model.json")
cate = predict(model, X; term = :cate, propensity = pihat)
yhat = predict(model, X; treatment = z, propensity = pihat, draws = true)
```

The result is a prediction-only [`StochTreeFit`](@ref), not a
[`BARTFit`](@ref) or [`BCFFit`](@ref): a StochTree file holds the forests
with real-valued thresholds and the parameters prediction needs, not the
training data, cutpoint grids and fingerprints of the package's fits, and
the reader does not invent them. Its `provenance` says that the draws were
made by StochTree, records the file's SHA-256 and the sampler settings the
file states, and has no model fingerprint; `save_fit` refuses it.

Read: BART with a mean forest (constant leaves or a leaf regression on a
basis) and optionally a variance forest, for a continuous outcome or a
binary outcome with the probit link; BCF with one treatment column, with or
without adaptive coding and the treatment intercept, a supplied or internal
propensity model, and a variance forest. Refused with an error: random
effects, cloglog and ordinal outcomes, categorical covariates, several
treatment columns, files written by StochTree's Python package and other
StochTree versions. The test suite compares the draws and means with
StochTree 0.4.5's output on stored fixtures at `atol = rtol = 1e-11`.

```@docs
load_stochtree
StochTreeFit
predict(::StochTreeFit, ::Any)
```

## AbstractMCMC

The particle-Gibbs sampler implements the AbstractMCMC interface, in a
package extension that loads with AbstractMCMC, Distributions and
LogDensityProblems. [`bart_prior`](@ref) is a Distributions.jl multivariate
distribution for the sum of trees at the training rows, and [`PGBART`](@ref)
is an `AbstractMCMC.AbstractSampler` on an `AbstractMCMC.LogDensityModel`
(`step`, `getparams`, `setparams!!`). Turing runs it through
`externalsampler`, inside `Gibbs` with other samplers; see
[Particle Gibbs and Turing](particle_gibbs.md).

The Gaussian samplers ([`bart`](@ref) and the other fitting functions) do not
implement the interface. They run their own chains, and
[`BARTSampler`](@ref) is the embeddable sampler for a caller that drives the
sweeps itself.

## EcologicalInterfaces

For a [`BARTFit`](@ref), the package implements two functions of
[EcologicalInterfaces.jl](https://github.com/ecorecipes/EcologicalInterfaces.jl):
`parameter_draws` returns the posterior draws as a column table with one
row per saved draw across all chains, and `draw_weights` returns the matching
uniform weights. Packages that consume these functions, such as a sample-based
belief in a decision analysis, can then use a fit without depending on this
package.

## API

```@docs
save_fit
load_fit
BARTRegressor
BARTClassifier
MIARegressor
BayesianAdditiveRegressionTrees.EcologicalInterfaces.parameter_draws(::BARTFit)
BayesianAdditiveRegressionTrees.EcologicalInterfaces.draw_weights(::BARTFit)
```
