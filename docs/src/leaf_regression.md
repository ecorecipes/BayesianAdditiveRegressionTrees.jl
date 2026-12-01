# Leaf Regression on a Basis

In ordinary BART every leaf of every tree holds one number. With leaf
regression each leaf holds a vector of coefficients ``\beta`` on a basis
``w_i`` supplied with the data, and the forest predicts

```math
y_i = \sum_{t=1}^{m} w_i^\top \beta_{t,\ell_t(x_i)} + \varepsilon_i,
\qquad \varepsilon_i \sim N(0, \sigma^2),
\qquad \beta_{t,\ell} \sim N(0, \Sigma_0).
```

The trees still split on the predictors ``x``; the basis enters only the
leaves. The sum ``\beta(x) = \sum_t \beta_{t,\ell_t(x)}`` is a coefficient
function: with ``w_i = (1, z_i)`` the model is a linear regression on ``z``
whose intercept and slope vary with ``x``, and with a basis of ones it is
ordinary BART. This is StochTree's `leaf_basis_train`.

## Using it

```jldoctest leafreg
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.025:0.975), 40, 1);

julia> z = repeat([-1.0, 1.0], 20);

julia> y = 1.0 .+ ifelse.(vec(X) .< 0.5, 2.0, -2.0) .* z;   # the slope on z changes sign

julia> fit = bart_basis(X, y, hcat(ones(40), z); ntrees = 10, nsave = 300, nburn = 300,
           seed = 1)
BasisFit(300 draws, 10 trees, 2 basis columns)

julia> beta = basis_coefficients(fit, [0.2; 0.8;;]);     # (2, 2, 300): coefficient, row, draw

julia> slope = vec(sum(beta[2, :, :]; dims = 2)) ./ 300;

julia> slope[1] > 1.5 && slope[2] < -1.5
true
```

[`bart_basis`](@ref) runs one chain and keeps its draws in a
[`BasisFit`](@ref); [`basis_coefficients`](@ref) gives the draws of
``\beta(x)`` and `predict(fit, X, basis)` the posterior mean of the fitted
mean. [`BasisSampler`](@ref) is the chain itself, advanced by
[`sample!`](@ref).

The response is transformed as by [`bart`](@ref), to the interval
``[-0.5, 0.5]``; the offset of that transform is a constant term outside the
basis, and coefficients are reported in original units (response units per
unit of the basis). The default prior covariance of a leaf's coefficients is
the package's leaf variance times the identity, which suits basis columns of
order one; rescale the basis or pass `leaf_covariance` otherwise. With one
basis column, `sample_leaf_scale = true` gives the coefficient variance an
inverse-gamma prior with harmonic mean that default (or the given
`leaf_covariance`) and draws it at every sweep
([`InverseGammaLeafScale`](@ref)); with several columns it is refused.

```@docs
BasisSampler
bart_basis
BasisFit
basis_coefficients
fitted(::BasisSampler)
predict(::BasisSampler, ::AbstractMatrix, ::Any)
fitted(::BasisFit)
predict(::BasisFit, ::AbstractMatrix, ::Any)
sigma(::BasisFit)
credible_interval(::BasisFit, ::AbstractMatrix, ::Any)
posterior_predictive(::BasisFit, ::AbstractMatrix, ::Any)
predictive_interval(::BasisFit, ::AbstractMatrix, ::Any)
leaf_scale(::BasisFit)
```

## What a sweep does

For each tree in turn, its fit is added back to the partial residual ``r``.
Its structure is updated by the package's grow and prune
Metropolis-Hastings step with the coefficients integrated out: the proposal
and prior ratios are those of the constant-leaf sampler, and the likelihood
of a leaf with rows ``S`` is the marginal normal
``N(r_S \mid 0, \sigma^2 I + W_S \Sigma_0 W_S^\top)``, which, up to terms that
do not depend on the tree, is

```math
-\tfrac12 \log\det\Sigma_0 - \tfrac12 \log\det P + \tfrac12\, b^\top P^{-1} b,
\qquad P = \Sigma_0^{-1} + W_S^\top W_S / \sigma^2, \quad b = W_S^\top r_S / \sigma^2.
```

Then the coefficients of every leaf are drawn from ``N(P^{-1} b, P^{-1})``,
the new fit is subtracted, and after the last tree the noise variance is
drawn from its inverse-gamma conditional.

These are checked by tests that do not use the package's code: the leaf
likelihood against the dense normal density and, for a basis of ones,
against the constant-leaf kernel; the coefficient draws against their
closed-form mean and covariance; and the chain's tree frequencies against
the exact posterior of every tree of small problems, enumerated, for one
tree and for the joint state of two trees.

Grow-from-root warm-start sweeps are offered (`ngfr` of
[`bart_basis`](@ref), and `grow_from_root!` on a [`BasisSampler`](@ref); see
[Grow-from-Root Warm Starts](gfr.md)), but not with a sampled leaf scale.

Not offered yet: change and swap moves, single precision, and a `basis`
keyword of [`bart`](@ref).

## StochTree's leaf regression

The [Compatibility Mode](compat.md) profile `Compat.StochTree(v"0.4.5")`
reproduces StochTree's leaf regression on one basis column and on two, by
MCMC and by grow-from-root followed by MCMC (`basis` argument of
`Compat.sample`). StochTree calibrates the leaf scale as for constant leaves,
samples it for one basis column and not for two, and evaluates the
two-column model with Eigen, whose rounding the profile reproduces,
including the fused multiply-add Eigen uses on 64-bit ARM.
