# Particle Gibbs and Turing

The samplers elsewhere in this package update a tree by Metropolis-Hastings
moves whose acceptance ratio needs the leaf values integrated out, which is
possible for a Gaussian (or Gaussian-latent) likelihood. *Particle Gibbs*
(Lakshminarayanan, Roy and Teh 2015) replaces a whole tree at a time by
conditional sequential Monte Carlo over the tree's growth and needs only
evaluations of the likelihood. That makes the sum of trees usable with any
likelihood, and as one variable of a larger probabilistic model, as
PyMC-BART does for PyMC (Quiroga et al. 2022).

## The model

At the rows of a predictor matrix `X`,

```math
\mu = \sum_{j=1}^{m} g(X;\, T_j, M_j), \qquad
M_{j\ell} \sim N(0, \sigma_\mu^2)\ \text{for every leaf } \ell,
```

with each tree ``T_j`` from the tree prior of [`TreePrior`](@ref)
(`alpha`, `beta`, `max_depth`, `min_leaf_n`, `variable_weights`) and
`σ_μ = leaf_sd`, which you choose on the scale of `μ` (there is no
response to calibrate it from; the prior standard deviation of `μ` at any
point is `leaf_sd * sqrt(ntrees)`). You supply `loglik(μ)`, the log
likelihood of the vector `μ`; the posterior is the prior times
`exp(loglik(μ))`. An offset (a mean, a log rate) belongs in `loglik`.

## Using it

```jldoctest pg
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 60)), 60, 1);

julia> counts = [round(Int, 2 + 3 * (x > 0.5) + sin(7x)) for x in X[:, 1]];

julia> poisson(mu) = sum(counts .* mu .- exp.(mu));   # log link, constants dropped

julia> fit = bart_particle_gibbs(X, poisson; leaf_sd = 0.3, ntrees = 20, nburn = 200, nsave = 200,
           seed = 1)
ParticleGibbsFit(200 draws, 20 trees, 10 particles, Float64)

julia> rate = exp.(predict(fit, [0.25; 0.75;;]; draws = true));

julia> sum(rate[:, 1, 1]) / 200 < sum(rate[:, 1, 2]) / 200
true
```

The sampler itself can be driven step by step, for example inside a Gibbs
loop over other parameters: after they change, [`set_loglikelihood!`](@ref)
gives it the new likelihood.

```jldoctest pg
julia> y = [x < 0.5 ? -1.0 : 1.0 for x in X[:, 1]] .+ 0.3 .* sin.(1:60);

julia> gaussian(v) = mu -> -sum(abs2, y .- mu) / (2v);

julia> s = ParticleGibbsSampler(X, gaussian(1.0); leaf_sd = 0.25, ntrees = 20, seed = 2);

julia> for _ in 1:200
           sample!(s, 1)
           v = (1 + sum(abs2, y .- s.mu) / 2) / (1 + length(y) / 2)   # a crude update
           set_loglikelihood!(s, gaussian(v))
       end

julia> fitted(s)[1] < 0 < fitted(s)[end]
true
```

```@docs
ParticleGibbsSampler
sample!(::ParticleGibbsSampler, ::Any)
set_loglikelihood!
predict(::ParticleGibbsSampler{T}, ::Any) where {T}
bart_particle_gibbs
ParticleGibbsFit
fitted(::ParticleGibbsFit)
predict(::ParticleGibbsFit{T}, ::Any) where {T}
credible_interval(::ParticleGibbsFit, ::Any)
```

## What a step does

For each tree in turn (all of them by default; `batch` sets how many per
step), the tree is removed from the sum and regrown by `nparticles`
particles. Every particle starts as a single leaf and expands its nodes
first in, first out: a node splits with the prior's probability for its
depth, its rule is drawn from the prior's rule measure, and each new child
gets a value from a proposal. Between expansions the particles are
resampled in proportion to their weights; the current tree is replayed by
the first particle, which is never resampled away (the *reference*
particle). When every particle is complete, one is chosen in proportion to
its weight and becomes the tree. Then one elliptical slice step (Murray,
Adams and MacKay 2010) refreshes the tree's leaf values
(`leaf_refresh = :none` turns it off).

The weights are exact. A new node's value is proposed from the prior times a
Gaussian fitted to the likelihood around the node's current value from two
extra evaluations (`leaf_proposal = :local_gaussian`, the default) or from
the prior (`leaf_proposal = :prior`), and the ratio of the prior to the
proposal enters the particle's weight together with the likelihood ratio, so
every step leaves the posterior invariant whatever the proposal. This is
where the package departs from PyMC-BART, which draws leaf values around a
data-derived mean without that correction. The test suite checks the chain
against exact posteriors on supports small enough to enumerate, with a
Gaussian and with a Poisson likelihood, against the package's
Metropolis-Hastings sampler, and inside an outer Gibbs loop.

The cost is in the likelihood: about three evaluations per particle per node
grown, each on the whole vector `μ`. `loglik` receives a vector it must
neither modify nor keep.

## Several outputs

With `noutputs = k` (PyMC-BART's `shape`) the sum of trees is an `n × k`
matrix and `loglik` receives that matrix, for example a mean and a log
standard deviation:

```jldoctest pg
julia> z = [(x < 0.5 ? 0.0 : 2.0) + (x < 0.5 ? 0.1 : 0.5) * sin(9i) for (i, x) in
           enumerate(X[:, 1])];

julia> normal(M) = sum(@. -M[:, 2] - (z - M[:, 1])^2 / (2 * exp(2 * M[:, 2])));

julia> fit2 = bart_particle_gibbs(X, normal; leaf_sd = 0.3, ntrees = 10, noutputs = 2,
           nburn = 100, nsave = 50, seed = 3)
ParticleGibbsFit(50 draws, 10 trees, 2 outputs (shared trees), 10 particles, Float64)

julia> size(predict(fit2, [0.25; 0.75;;]))
(2, 2)
```

By default the outputs share their trees: each tree has one structure and,
in each leaf, an independent `N(0, leaf_sd^2)` value per output; the
particles propose a value for every output of a new node, and the elliptical
slice step refreshes all of them together. `separate_trees = true` gives
each output its own `ntrees` trees, updated in turn with the other outputs
held fixed. Either way the stationary law is the posterior. The tests check
both against exact posteriors with two outputs on an enumerable support, and
the shared trees by a Geweke joint-distribution test whose negative control
(a chain run with the wrong leaf scale) fails.

## Burn-in options

PyMC-BART tunes two things before it samples, and [`bart_particle_gibbs`](@ref)
offers both for the burn-in:

- `batch = (b_burnin, b_sampling)` replaces a different number of trees per
  step during the burn-in and afterwards. Any batch leaves the posterior
  invariant.
- `adapt_split_variables = true` draws the split variable of a new node from
  a proposal that favours the variables used by the trees chosen so far
  (weights `1 + count`), with the cutpoint drawn as under the prior. The
  ratio of the prior's variable probability to the proposal's enters the
  particle weights, so each proposal gives a kernel that leaves the
  posterior invariant. The counts stop changing when the burn-in ends: the
  saved draws come from one fixed kernel, and the prior over trees is the
  one you declared. PyMC-BART's adaptation is different. It draws split
  variables from its adapted proportions without a correction, which
  replaces the prior's split-variable law by one learned from the data. The
  package does not offer that, and the tests show what it would do: with
  the correction removed, the chain fails its exact-posterior test.

PyMC-BART also adapts the spread of its leaf-value proposal during tuning.
The package's default leaf proposal is already fitted at each node, and the
weights correct for it, so there is nothing to adapt.

## Variable importance by submodels

[`submodel_importance`](@ref) ranks the predictors and scores nested
submodels, as PyMC-BART's `compute_variable_importance`. A submodel is not
refitted: its predictions are those of the posterior trees with the left-out
predictors averaged over, branch by branch, in proportion to the training
rows (Friedman's partial-dependence traversal). Its score is the squared
correlation `R²` between its predictions and the full model's, each from a
randomly chosen posterior draw. The full model scored the same way shows how
far the posterior's own variation allows the score to go. The test suite
rebuilds PyMC-BART 0.13.1's posterior trees from a stored run and reproduces
its submodel predictions to `1e-11`.

```jldoctest pg
julia> Xv = hcat(collect(range(0, 1; length = 40)), repeat([0.0, 1.0], 20));   # x2 irrelevant

julia> yv = sin.(4 .* Xv[:, 1]);

julia> fitv = bart_particle_gibbs(Xv, mu -> -sum(abs2, yv .- mu) / 0.02; leaf_sd = 0.3,
           ntrees = 10, nburn = 100, nsave = 100, seed = 1);

julia> vi = submodel_importance(fitv);

julia> vi.ranking[1], vi.r2_mean[1] > 0.9
(1, true)
```

`method = :backward` orders the predictors by backward elimination: it
drops, again and again, the predictor whose removal leaves the largest mean
`R²`. `:backward_vi` never drops the `fixed` predictors with the most
splits. PyMC-BART's documentation says the backward search "removes the one
with the lowest R²". The package takes the usual meaning of backward
elimination, and PyMC-BART 0.13.1's backward methods raised an error when
they were run, so the two could not be compared.

```@docs
submodel_importance
```

## PyMC-BART options not offered

- Linear and mixed leaves (`response = "linear"`, `"mix"`, experimental in
  PyMC-BART): its documentation says only that a leaf holds "a linear
  regression". It does not say which covariates enter or what prior the
  coefficients have, so the model cannot be stated without guessing.
- Subset split rules for categorical predictors (`SubsetSplitRule`):
  available in [`bart_flex`](@ref), not yet in particle Gibbs.
- Several outputs, a burn-in batch and split-variable adaptation through
  `PGBART` in Turing: the AbstractMCMC sampler has one output and no
  burn-in of its own.

## Inside a Turing model

With Turing loaded (it loads AbstractMCMC, Distributions and
LogDensityProblems, which activate the package's extension),
[`bart_prior`](@ref) is a distribution for the vector of the sum of trees
at the rows of `X`, and [`PGBART`](@ref) is its sampler, which Turing runs
through `externalsampler`, alone or as one component of `Gibbs`:

```julia
using Turing, BayesianAdditiveRegressionTrees, LinearAlgebra

@model function regression(X, y, prior)
    sigma2 ~ InverseGamma(3, 0.5)
    f ~ prior
    y ~ MvNormal(f, sigma2 * I)
end

prior = bart_prior(X; leaf_sd = 0.1, ntrees = 50)
sampler = Gibbs(:f => externalsampler(PGBART(prior)), :sigma2 => NUTS())
chain = sample(regression(X, y, prior), sampler, 2000)
```

The prior has no density with respect to Lebesgue measure. Its `logpdf` is
zero, the density of the prior with respect to itself, so the log density
Turing reports for the model excludes it, and no sampler other than `PGBART`
may update the variable; `PGBART` refuses a vector it did not produce. The
chain starts from the prior draw that initialized the variable. To predict
at new points, add them as rows of `X` and leave them out of the
likelihood: the tree prior is then defined by all the rows. The tests run
this composition against the exact posterior of a small problem with the
noise variance integrated.

```@docs
bart_prior
PGBART
```

## References

- B. Lakshminarayanan, D. M. Roy and Y. W. Teh (2015). Particle Gibbs for
  Bayesian additive regression trees. *AISTATS*.
- C. Andrieu, A. Doucet and R. Holenstein (2010). Particle Markov chain Monte
  Carlo methods. *Journal of the Royal Statistical Society B* 72, 269–342.
- M. Quiroga, P. G. Garay, J. M. Alonso, J. M. Loyola and O. A. Martin (2022).
  Bayesian additive regression trees for probabilistic programming.
  arXiv:2206.03619.
- I. Murray, R. P. Adams and D. J. C. MacKay (2010). Elliptical slice
  sampling. *AISTATS*.
