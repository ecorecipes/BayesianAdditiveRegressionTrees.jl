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
