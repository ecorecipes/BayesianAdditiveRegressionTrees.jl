# Multivariate and Mixed Outcomes

A response with several columns (outcome components) can be fitted jointly
with one forest whose leaves hold a vector of values, one per component. Each
component is continuous or binary. The model and its sampler are a port of
bartz 0.14.0 (MIT) and live on the [fixed-depth model](fixed_depth.md): the
trees are heaps with a hard maximum depth, with the same tree prior and the
same grow and prune proposal.

## The model

For row ``i`` with predictors ``x_i`` and ``K`` components,

```math
t_i = c + \sum_{t=1}^{m} \mu_t(x_i) + e_i, \qquad
e_i \sim N_K(0, P^{-1}), \qquad
\mu_t(\text{leaf}) \sim N_K(0, \Lambda^{-1}),
```

where ``c`` is a fixed offset and ``t_i`` is the response for a continuous
component and, for a binary component, a latent variable with
``y = 1\{t > 0\}`` (probit, by data augmentation). The components share the
trees and are linked through the leaf covariance ``\Lambda^{-1}`` and, when
every component is continuous, the error covariance ``P^{-1}``:

| Components | Error precision ``P`` |
| :---- | :---- |
| all continuous | dense, Wishart prior |
| continuous and binary | diagonal: a gamma prior on each continuous entry, one for each binary entry |
| all binary | the identity |

The leaf precision ``\Lambda`` is fixed, or has a Wishart prior
(`sigma_mu_df`). The response is used in its own units: nothing is rescaled,
and the offset is the mean of a continuous component and ``\Phi^{-1}`` of
the proportion of ones of a binary one. The other defaults are those of
bartz's `Bart`: the leaf standard deviation of a component is
`tau_num / (k sqrt(ntrees))` with `tau_num` half its range (3 for a binary
component), and the error prior has `sigma_df + K - 1` degrees of freedom
with each marginal variance's harmonic mean the variance of the component.
The decision-node minimum of bartz's interface (10 rows) is not part of this
model; the minimum leaf size `min_leaf_n` is.

A sweep draws the latent variables of the binary components, proposes a move
for every tree, accepts or rejects each in turn and draws its leaves from
their Gaussian conditional, then draws ``\Lambda`` and ``P`` from their
conjugate conditionals.

## Using it

```jldoctest multivariate
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:1.975), 80, 1);

julia> Y = hcat(ifelse.(vec(X) .< 1, -1.0, 1.0), Float64.(vec(X) .> 1));

julia> fit = bart_multivariate(X, Y; outcome_types = [:continuous, :binary],
           max_depth = 2, ntrees = 20, nburn = 200, nsave = 200, seed = 11)
MultivariateFit(200 draws x 1 chains, 2 components [continuous, binary], 20 trees of maximum depth 2, Float64)

julia> f = predict(fit, [0.5; 1.5;;]);   # rows of Xnew by components

julia> f[1, 1] < -0.8 && f[2, 1] > 0.8 && f[1, 2] < 0.2 && f[2, 2] > 0.8
true

julia> size(error_covariance(fit))      # K x K x nsave x nchains
(2, 2, 200, 1)
```

`predict` gives the probability of a one for a binary component and the mean
for a continuous one (`scale = :latent` gives the offset plus the forest for
every component). [`error_covariance`](@ref) and [`leaf_covariance`](@ref)
return the draws of ``P^{-1}`` and ``\Lambda^{-1}``.
[`posterior_predictive`](@ref posterior_predictive(::MultivariateFit, ::Any))
draws new outcome vectors: for each retained draw, the offset plus the forest
plus an error from ``N_K(0, P^{-1})``, a binary component reporting whether
its latent variable is positive.

```jldoctest multivariate
julia> using Random

julia> size(posterior_predictive(fit, [0.5; 1.5;;]; rng = Xoshiro(1)))
(200, 1, 2, 2)
```

## Missing responses

`missing` masks entries of `Y` that were not observed (bartz's `missing`):
a vector of `n` Booleans masks whole rows, an `n × K` Boolean matrix single
entries; `true` means masked, and the value of `Y` there may be anything,
`NaN` included. A masked entry has zero error precision: it enters neither
the leaf conditionals nor the update of ``P``, and the default offset, leaf
scale and error scale are computed from the observed entries. Because
masking one entry of a correlated error is not the marginal model of the
others, an entry mask makes ``P`` diagonal even when every component is
continuous; a row mask keeps it dense. The regression function is predicted
at the masked entries like anywhere else.

```jldoctest multivariate
julia> Ymiss = copy(Y); Ymiss[1:10, 1] .= NaN;

julia> masked = bart_multivariate(X, Ymiss; outcome_types = [:continuous, :binary],
           missing = isnan.(Ymiss), max_depth = 2, ntrees = 20, nburn = 200,
           nsave = 200, seed = 11);

julia> masked.priors.error_mode, size(masked.missing)
(:diagonal, (80, 2))
```

Not available: error scales and sparsity of bartz, GPU backends, and vector
leaves on the package's pointer-based trees.

## Evidence

The kernels are checked against dense Gaussian algebra, the chain against
exact posteriors of small problems (every tree structure enumerated) and, with
the precisions sampled and with binary components, by Geweke's
joint-distribution test (`test/test_fixed_depth_mv.jl`). Against bartz
0.14.0, the stabilized Cholesky factor is identical to the bit in Float32 and
the other kernels agree to within the rounding of their sums; the
statistical screen on two workloads passed 17 of 21 functionals, failed none
and left 4 short of its convergence gates, so it is inconclusive as a whole.
The workloads and margins are declared in
`test/reference/bartz-multivariate-manifest.json`, and the results are the
summaries `test/reference/results/summary-bartz-mv-*.json`.

```@docs
MultivariateSampler
bart_multivariate
MultivariateFit
predict(::MultivariateFit, ::Any)
fitted(::MultivariateFit)
posterior_predictive(::MultivariateFit, ::Any)
error_covariance
leaf_covariance
```
