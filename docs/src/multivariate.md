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

## Error scales (observation weights)

`weights` gives known error scales, with `weight_convention = :precision`
(the default; a weight multiplies the error precision) or `:sd_multiplier`
(a weight multiplies the error standard deviation: bartz's `error_scale`).
A vector holds one weight per row: row ``i`` has error precision
``\omega_i P``. An ``n \times K`` matrix holds one weight per entry, bartz's
`error_scale` of shape `(k, n)`: row ``i`` has error precision
``D_i P D_i`` with ``D_i = \operatorname{diag}(\sqrt{\omega_{i1}}, \dots,
\sqrt{\omega_{iK}})``. With a dense ``P`` a leaf then has precision
``\Lambda + P \circ C`` with ``C = \sum_i d_i d_i'`` over its rows
(``d_i = \sqrt{\omega_i}``), so a leaf carries ``K \times K`` totals instead
of ``K`` sums; with a diagonal ``P`` each component has its own totals. On a
binary component the weight scales the latent error, so that
``P(y_{ij} = 1) = \Phi(f_{ij} \sqrt{\omega_{ij}})``. The weights are
precision weights, not frequency weights: the conditional of ``P`` counts
rows (or observed entries), not their total weight. The default priors
ignore the weights (bartz weights the variance that sets its default error
scale). `predict` and `posterior_predictive` describe the model at unit
weight.

```jldoctest multivariate
julia> W = hcat(fill(1.0, 80), [i <= 40 ? 2.0 : 0.5 for i in 1:80]);

julia> weighted = bart_multivariate(X, Y; outcome_types = [:continuous, :binary],
           weights = W, weight_convention = :sd_multiplier, max_depth = 2,
           ntrees = 20, nburn = 200, nsave = 200, seed = 11);

julia> size(weighted.weights), weighted.weight_convention
((80, 2), :sd_multiplier)
```

## GPU and other KernelAbstractions backends

As for the [fixed-depth model](fixed_depth.md), `device` may be a
KernelAbstractions backend (loaded with `using KernelAbstractions`): the
passes over the rows (the routing of each tree's proposed move, the update
of the residual vectors and their sums by leaf, weighted or as ``K \times K``
totals) and the sums over trees of `predict` and `fitted` then run as
kernels on it. Apple GPUs through Metal.jl support `Float32` only:

```julia
using BayesianAdditiveRegressionTrees, KernelAbstractions, Metal

fit = bart_multivariate(X, Y; float_type = Float32, device = MetalBackend())
predict(fit, Xnew; device = MetalBackend())
```

The decisions on the trees, the latent variables of the binary components
and the updates of ``P`` and ``\Lambda`` stay on the host, which receives the
residuals once per sweep. Every reduction over rows has a fixed order that
depends only on the number of rows, so a seed gives the same chain, bit for
bit, on Metal and on `KernelAbstractions.CPU()`; the test suite checks this
on Metal in every row mode. The host loops sum the rows in another order, so
their chain for the same seed differs from the device chain by rounding
(in `Float64` the test suite finds the same trees, and leaves within
``10^{-10}``, after 20 sweeps); the sums of one pass are checked against the
bound ``(\lceil n / G \rceil + \log_2 W + g + 1)\,\epsilon \sum |x|`` of their
order (``G`` the stride of the grid, ``W = 256`` the work-group size, ``g``
the number of groups). Prediction sums over trees in tree order and equals
the host's bit for bit. A list of devices is not supported for this model,
and no timing of the multivariate kernels has been recorded.

Not available: sparsity of bartz, the decision-node minimum, a list of
devices, and vector leaves on the package's pointer-based trees.

## Evidence

The kernels are checked against dense Gaussian algebra, the chain against
exact posteriors of small problems (every tree structure enumerated) and, with
the precisions sampled and with binary components, by Geweke's
joint-distribution test (`test/test_fixed_depth_mv.jl`). The error scales
are checked the same way, and against bartz's own kernels run in `Float64`
on fixed inputs at a tolerance of ``10^{-11}``
(`test/test_fixed_depth_mv_scales.jl`; the fixture is written by
`test/reference/adapters/bartz_error_scales.py`); the device kernels in
`test/test_fixed_depth_mv_kernels.jl` and `test/gpu/test_metal.jl`. Against bartz
0.14.0, the stabilized Cholesky factor is identical to the bit in Float32 and
the other kernels agree to within the rounding of their sums. The
statistical screen on two workloads (a continuous pair, and a continuous
with a binary outcome; neither with error scales or a device) passes 21 of
21 functionals at the length of its second amendment (`long2`: eight chains
of 510,000 sweeps), on the development Mac and on the reference runner, and
every predeclared verdict held. The shorter plans before it failed no
functional but left some short of their convergence gates (17 of 21 passed
at the length of the first amendment); no margin was changed between them.
The workloads, margins and amendments are declared in
`test/reference/bartz-multivariate-manifest.json`, the results are the
summaries `test/reference/results/summary-bartz-mv-*.json` (the `long2`
summary is the development Mac's), and the parity record
*bartz-multivariate* (2026-11-29) reports both machines' runs.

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
