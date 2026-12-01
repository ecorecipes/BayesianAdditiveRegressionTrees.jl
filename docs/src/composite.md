# Composite Models

[`bart_composite`](@ref) fits one model that combines the package's model
extensions, as StochTree's `bart()` combines them: a mean forest with
constant leaves or with leaf regression on a basis
([Leaf Regression on a Basis](leaf_regression.md)), additive random effects
([Random Effects](random_effects.md)) and a log-linear variance forest
([Heteroskedastic Regression](heteroskedastic.md)), with a Gaussian or a
probit outcome. Each component is switched on by its input: `basis`,
`groups` (with `rfx_basis` for random slopes) and `ntrees_variance > 0`.

```math
y_i = c + s\,\bigl(f(x_i) + w_i^\top b_{g(i)}\bigr) + \varepsilon_i,
\qquad \varepsilon_i \sim N\bigl(0,\; s^2 \sigma^2 e^{h(x_i)} / \omega_i\bigr),
```

with ``f`` the mean forest (``f(x_i) = v_i^\top \beta(x_i)`` with a leaf
basis ``v``), ``b_g`` the random effects of group ``g`` with basis row
``w_i``, ``h`` the variance forest (zero without one) and ``\omega_i`` the
observation weights. For a probit outcome
``P(y_i = 1) = \Phi(o + f(x_i) + w_i^\top b_{g(i)})``.

## Using it

```jldoctest composite
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1); site = repeat(["a", "b", "c", "d"], 25);

julia> level = Dict("a" => -1.0, "b" => -0.3, "c" => 0.3, "d" => 1.0);

julia> y = sin.(6 .* vec(X)) .+ [level[s] for s in site] .+
           (0.05 .+ 0.3 .* vec(X)) .* cos.(97 .* (1:100));   # noise grows with x

julia> fit = bart_composite(X, y; groups = site, ntrees_variance = 10, ntrees = 20,
           nsave = 200, nburn = 200, seed = 1)
CompositeFit(gaussian, 200 draws, 20 trees, constant leaves, 4 groups, 10 variance trees)

julia> b = vec(sum(random_effects(fit); dims = 3)) ./ 200;

julia> issorted(b)
true

julia> v = vec(sum(conditional_variance(fit, [0.1; 0.9;;]); dims = 2)) ./ 200;

julia> v[2] > v[1]
true
```

Random effects under a probit outcome, which no single-component entry
point offers:

```jldoctest composite
julia> latent = sin.(6 .* vec(X)) .+ [2 * level[s] for s in site];

julia> ybin = Int.(latent .+ 0.5 .* cos.(53 .* (1:100)) .> 0);

julia> probit = bart_composite(X, ybin; groups = site, outcome = ProbitOutcome(), ntrees = 10,
           nsave = 200, nburn = 200, seed = 2)
CompositeFit(probit, 200 draws, 10 trees, constant leaves, 4 groups)

julia> p = predict(probit, X; groups = site);    # P(y = 1), trees and random effects

julia> all(0 .< p .< 1)
true
```

A prediction needs the per-row inputs of the components the fit has:
`basis` rows for a leaf basis, training `groups` (and `rfx_basis` rows) for
random effects. Every reader of the separate models is a method here:
[`random_effects`](@ref random_effects(::CompositeFit)),
[`conditional_variance`](@ref conditional_variance(::CompositeFit, ::AbstractMatrix)),
[`basis_coefficients`](@ref basis_coefficients(::CompositeFit, ::AbstractMatrix)),
[`sigma`](@ref sigma(::CompositeFit)), [`leaf_scale`](@ref leaf_scale(::CompositeFit)),
`credible_interval`, `posterior_predictive`, `predictive_interval`, and the
shared verbs (`partial_dependence`, `convergence_diagnostics`, `Chains`,
`save_fit`).

## What is combined, and what is refused

| Mean forest | Random effects | Variance forest | Outcome | |
| :---- | :---: | :---: | :---- | :---- |
| constant or basis | optional | optional | Gaussian | offered |
| constant | optional | none | probit | offered |
| any | any | `ntrees_variance > 0` | probit | refused: the latent variance is one |
| basis | any | none | probit | refused: leaf regression is Gaussian only |

Observation weights are refused with a probit outcome, and so are other
outcomes, `prior_only`, single precision and a model without a mean forest.
A sampled leaf scale (`sample_leaf_scale`) can be combined with the random
effects and the variance forest, which `bart_random_effects` and
`bart_heteroskedastic` do not offer.

## A sweep

Every block sees the others through an offset (the random effect, for the
mean forest) and a precision ``\omega_i e^{-h(x_i)}`` (for the mean forest
and the random effects). A sweep updates, in order: the probit latents (if
any) and the mean forest with its noise variance and leaf scale; every
variance tree given the mean residual; the random effects given the partial
residual and the new precisions. StochTree draws the noise variance after
the variance forest instead; both orders are valid Gibbs scans.

With a component switched off, the sweep is that of [`bart`](@ref),
[`bart_basis`](@ref), [`bart_random_effects`](@ref) or
[`bart_heteroskedastic`](@ref), call for call: with the same seed and
keywords `bart_composite` gives their draws bit for bit. The tests check
each block's conditional against a closed form, an exact posterior by
enumeration, and Geweke joint-distribution tests of three compositions.

```@docs
bart_composite
CompositeFit
predict(::CompositeFit, ::AbstractMatrix)
fitted(::CompositeFit)
random_effects(::CompositeFit)
sigma(::CompositeFit)
conditional_variance(::CompositeFit, ::AbstractMatrix)
basis_coefficients(::CompositeFit, ::AbstractMatrix)
leaf_scale(::CompositeFit)
credible_interval(::CompositeFit, ::AbstractMatrix)
posterior_predictive(::CompositeFit, ::AbstractMatrix)
predictive_interval(::CompositeFit, ::AbstractMatrix)
```
