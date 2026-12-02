# Log-Linear Multinomial Outcomes

[`bart_loglinear_multinomial`](@ref) fits the multinomial logistic BART
model of Murray (2021), "Log-linear Bayesian additive regression trees for
multinomial logistic and count regression models" (JASA 116(534),
756–769). With ``K`` categories,

```math
P(Y = j \mid x) = \frac{f_j(x)}{\sum_{l=1}^K f_l(x)},
\qquad \log f_j(x) = \sum_{h=1}^m g(x; T_{jh}, M_{jh}),
```

each category with its own ``m`` trees (`ntrees`). There is no reference
category: every ``f_j`` has a proper prior and the model is left
unidentified, as the paper recommends (its supplement, section S.1.1, shows
that this parameterisation mixes adequately at every probability, where the
identified one mixes poorly for rare outcomes). Class probabilities and odds
ratios are identified, and they are what the fit reports.

This is a different model from [`bart_multinomial`](@ref), which combines
binary probit or logit BART fits by R BART's constructions (see
[Outcomes](outcomes.md)): here the softmax of the ``K`` sums of trees is the
likelihood, and its posterior is sampled exactly.

## Using it

```jldoctest loglinear
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = [x < 0.3 ? "a" : x < 0.7 ? "b" : "c" for x in vec(X)];

julia> fit = bart_loglinear_multinomial(X, y; ntrees = 10, nsave = 200, nburn = 200, seed = 1)
LogLinearMultinomialFit(200 draws, 10 trees per category, 3 categories)

julia> p = predict(fit, [0.1; 0.5; 0.9;;]);

julia> p[1, 1] > 0.5, p[2, 2] > 0.5, p[3, 3] > 0.5
(true, true, true)
```

`y` is a vector of labels (one observation per row; the categories are its
sorted distinct values), or an `n × K` matrix of counts, row ``i`` holding
the number of observations of each category at the covariate value
`X[i, :]` (the paper's ``y_{ij}``, with ``n_i = \sum_j y_{ij} \ge 1``).
Column ``k`` of every result is `fit.categories[k]`.
[`class_probabilities`](@ref) gives the posterior mean and an equal-tailed
credible interval of each category's probability, `predict(fit, X)` and
`fitted(fit)` the posterior means, [`posterior_predictive`](@ref) draws of a
new label at each row and [`credible_interval`](@ref) the intervals of the
class probabilities. [`convergence_diagnostics`](@ref) checks the mean
probability of each category over the training rows, [`varcount`](@ref),
[`variable_inclusion`](@ref) and [`partial_dependence`](@ref) work as for
the other fits (split counts are of all the categories' trees together), and
[`acceptance_rates`](@ref) reports the four tree moves.

```@docs
bart_loglinear_multinomial
LogLinearMultinomialFit
class_probabilities(::LogLinearMultinomialFit, ::Any)
predict(::LogLinearMultinomialFit, ::AbstractMatrix)
fitted(::LogLinearMultinomialFit)
```

## The prior

A leaf ``\mu = \log\lambda`` has the paper's symmetric, conditionally
conjugate prior ``\mathcal{P}(c, d)``: ``\lambda = W`` or ``1/W`` with equal
probability, ``W \sim \text{Gamma}(c, \text{rate } d)``, so that

```math
p(\lambda) = \tfrac12\,\text{GIG}(\lambda \mid -c, 2d, 0)
           + \tfrac12\,\text{GIG}(\lambda \mid c, 0, 2d),
```

a mixture of generalized inverse Gaussian distributions
(``\text{GIG}(\lambda \mid \eta, \chi, \psi) \propto
\lambda^{\eta - 1} e^{-(\chi/\lambda + \psi\lambda)/2}``). Then ``\mu`` is
symmetric about zero with variance ``\psi_1(c) + (\psi_0(c) - \log d)^2``
(``\psi_0``, ``\psi_1`` the digamma and trigamma functions), and the paper's
calibration (its Proposition 4.1) sets

```math
\psi_1(c) = a_0^2 / m, \qquad d = e^{\psi_0(c)},
```

so that each ``\log f_j(x)`` is approximately ``N(0, a_0^2)`` and each log
odds approximately ``N(0, 2a_0^2)`` a priori. ``c`` is found numerically
(the paper's approximation ``c \approx m/a_0^2 + 1/2``,
``d \approx m/a_0^2`` is not used). The default ``a_0 = 3.5/\sqrt2`` (`a0`)
puts the log odds in ``(-7, 7)`` with probability about 0.95; the default
`ntrees = 100` per category is one of the paper's two defaults, the other
being about 200 trees in all. The tree prior is that of Chipman, George and
McCulloch (`alpha`, `beta`, `min_leaf_n`, `max_depth`).

## A sweep

The multinomial likelihood of row ``i`` has the sum ``\sum_l f_l(x_i)`` in
its denominator. The paper's augmentation adds a latent
``\phi_i \mid y, f \sim \text{Gamma}(n_i, \sum_j f_j(x_i))``, after which the
complete-data likelihood is, up to factors free of ``f``,
``\prod_i \prod_j f_j(x_i)^{y_{ij}} e^{-\phi_i f_j(x_i)}``: the categories
separate. A sweep draws

1. every ``\phi_i`` from that gamma distribution;
2. every tree of every category in turn, the others fixed. For tree ``h`` of
   category ``j`` let ``f_{(h)}(x_i)`` be the product of the other trees'
   ``\lambda``; a leaf with rows ``A`` has the count
   ``r = \sum_A y_{ij}`` and the rate ``s = \sum_A \phi_i f_{(h)}(x_i)``, and
   its likelihood ``\lambda^r e^{-s\lambda}`` integrates against the prior
   in closed form:
   ```math
   M(r, s) = \frac{Z(r - c, 2d, 2s) + Z(r + c, 0, 2(d + s))}{2\,\Gamma(c)\, d^{-c}},
   ```
   with ``Z`` the GIG normalising constant (a modified Bessel function of
   the second kind, or a gamma function when ``\chi = 0``). The structure is
   updated by a grow, prune, change or swap Metropolis–Hastings move with
   that integrated likelihood (move weights `grow_weight`, `prune_weight`,
   `change_weight`, `swap_weight`, default 0.25, 0.25, 0.4, 0.1: the paper
   uses all four moves but does not state their probabilities, which change
   the kernel and not the posterior), then each leaf is drawn from its
   conditional, the mixture
   ``\pi\,\text{GIG}(r - c, 2d, 2s) + (1 - \pi)\,\text{Gamma}(c + r, d + s)``
   with ``\pi = Z(r - c, 2d, 2s) / [Z(r - c, 2d, 2s) + Z(r + c, 0, 2(d + s))]``.

The paper gives the formulas; the numerical methods are this package's.
``\log K_\nu(x)`` is computed by the trapezoidal rule on
``K_\nu(x) = \int_0^\infty e^{-x\cosh t}\cosh(\nu t)\,dt`` (DLMF 10.32.9),
which converges geometrically for this entire integrand, with the step halved
until two sums agree to rounding. A GIG variate is drawn as
``u = \log\lambda``, whose density is strictly log-concave, by rejection from
an envelope of three tangent lines, so every draw is exact.

These are checked without the package's code: the Bessel function against
SpecialFunctions, a closed form and the recurrence in the order; the
integrated likelihood and the leaf conditional against quadrature; the
augmentation against the multinomial probabilities it integrates to; the
exact conditional posterior over the trees of one category given the latent
variables, with all four moves; the exact joint posterior over the trees of
a two-category model with one tree per category; prior draws against the
sampler run on data drawn from them (a Geweke test); and the recovery of
class probabilities. Each comparison has a negative control.

Not offered: observation weights (a row's counts are the model's own
replication) and grow-from-root warm starts. The paper's count models
(Poisson and negative binomial regression, with or without zero inflation)
are [`bart_loglinear_count`](@ref) (see
[Log-Linear Count Outcomes](loglinear_count.md)).
