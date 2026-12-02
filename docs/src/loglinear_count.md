# Log-Linear Count Outcomes

[`bart_loglinear_count`](@ref) fits the count regression models of Murray
(2021), "Log-linear Bayesian additive regression trees for multinomial
logistic and count regression models" (JASA 116(534), 756–769): Poisson and
negative binomial regression, each with or without zero inflation, with the
mean function a sum of trees on the log scale. Row ``i`` has a count
``y_i``, an exposure ``t_i`` and

```math
E(y_i \mid x_i) = \mu_{0i}\, f(x_i), \qquad \mu_{0i} = \mu_0 t_i,
\qquad \log f(x) = \sum_{h=1}^m g(x; T_h, M_h).
```

`family` chooses the likelihood:

| `family` | count distribution | zero inflation |
| :---- | :---- | :---- |
| `:poisson` | Poisson with mean ``m = \mu_{0i} f(x_i)`` | no |
| `:negbin` | negative binomial, ``\text{Var}(y) = m(1 + m/\kappa)`` | no |
| `:zip` | Poisson | yes |
| `:zinb` | negative binomial | yes |

With zero inflation a zero is an excess zero with probability
``1 - \omega(x)``, and otherwise comes from the count distribution:

```math
P(y = 0 \mid x) = 1 - \omega(x) + \omega(x)\, p(0 \mid x),
\qquad
\omega(x) = \frac{f_1(x)}{f_0(x) + f_1(x)},
```

where ``\log f_0`` and ``\log f_1`` are each a sum of `ntrees_zero` trees, so
that the log odds of an excess zero, ``\log f_0 - \log f_1``, is a
log-linear BART logistic regression (the two-category case of
[`bart_loglinear_multinomial`](@ref)).

## Using it

```jldoctest loglinear_count
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = [x < 0.5 ? (1, 2, 3)[i % 3 + 1] : (10, 14, 11, 13, 12)[i % 5 + 1]
            for (i, x) in enumerate(vec(X))];

julia> fit = bart_loglinear_count(X, y; family = :negbin, ntrees = 20, nsave = 200,
           nburn = 200, seed = 1)
LogLinearCountFit(:negbin, 200 draws, 20 trees)

julia> m = predict(fit, [0.25; 0.75;;]);

julia> 1 < m[1] < 3.5, 9 < m[2] < 15
(true, true)

julia> size(fit.kappa)
(200, 1)
```

`exposure` gives each row's ``t_i`` (or `offset` its logarithm), a number or
a vector; it is 1 by default. `mu0` is a base rate and defaults to the pooled
rate ``\sum_i y_i / \sum_i t_i``, so that the prior of the mean is centred at
the rate that ignores ``x``. That default is this package's choice; the
paper leaves ``\mu_0`` to the user.

`predict(fit, X)` is the posterior mean of the expected count
``\omega(x)\,\mu_0 t f(x)`` at exposure 1, or at the `exposure` (or
`offset`) given for the new rows; `quantity = :count_mean` gives the mean of
the count component, ``\mu_0 t f(x)``, and `quantity = :excess_zero` the
probability of an excess zero, ``1 - \omega(x)``. `fitted(fit)` uses the
training rows' exposures. [`credible_interval`](@ref
credible_interval(::LogLinearCountFit, ::Any)) gives intervals for any of these quantities,
[`posterior_predictive`](@ref posterior_predictive(::LogLinearCountFit, ::Any))
draws new counts, and
[`predictive_interval`](@ref predictive_interval(::LogLinearCountFit, ::Any))
gives intervals for them. [`convergence_diagnostics`](@ref) and `Chains`
check `mean_f`, the mean expected count over the training rows at exposure 1,
and the dispersion `kappa` where there is one. [`varcount`](@ref) and
[`variable_inclusion`](@ref) count the split rules of all the forests
together, [`partial_dependence`](@ref) is of the expected count at exposure
1, and [`acceptance_rates`](@ref) pools the tree moves of all forests and
adds the rate of the dispersion step.

```jldoctest loglinear_count
julia> X0 = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> y0 = [x < 0.5 ? 0 : 5 for x in vec(X0)];

julia> zfit = bart_loglinear_count(X0, y0; family = :zip, ntrees = 10, ntrees_zero = 10,
           nsave = 100, nburn = 100, seed = 2);

julia> p = predict(zfit, [0.2; 0.8;;]; quantity = :excess_zero);

julia> p[1] > 0.5 > p[2]
true
```

```@docs
bart_loglinear_count
LogLinearCountFit
predict(::LogLinearCountFit, ::AbstractMatrix)
fitted(::LogLinearCountFit)
credible_interval(::LogLinearCountFit, ::Any)
posterior_predictive(::LogLinearCountFit, ::Any)
predictive_interval(::LogLinearCountFit, ::Any)
```

## The priors

Every leaf ``\mu = \log\lambda`` of every tree has the symmetric,
conditionally conjugate prior ``\mathcal{P}(c, d)`` of the multinomial model
(see [Log-Linear Multinomial Outcomes](loglinear_multinomial.md)),
calibrated so that ``\log f(x)`` is approximately ``N(0, a_0^2)``. The
expected count then lies within a factor ``e^{2a_0}`` of ``\mu_0 t`` with
probability about 0.95, and the paper suggests
``a_0 = \tfrac12[\log y^* - \log \mu_0]`` for a near-maximum count
``y^*``. The defaults are taken from the paper: `ntrees = 200` and `a0 = 2`
are those of its patent-citation example, and `ntrees_zero = 100` trees for
each of ``f_0`` and ``f_1`` with `a0_zero` ``= 3.5/\sqrt2`` (so that
the log odds of an excess zero is approximately ``N(0, 2a_{z0}^2)``) are its
suggested defaults for the zero inflation.

The dispersion has the beta prime prior
``p(\kappa) \propto \kappa^{a-1}(1 + \kappa)^{-(a+b)}``, equivalently a
``\text{Beta}(a, b)`` prior on ``\kappa/(1+\kappa)``. The default
`kappa_prior = (5, 3)` (mode 1, mean 2.5, variance 8.75) is again the
patent example's. The paper prints the exponent as ``-a_\kappa + b_\kappa``,
but its equivalence with the beta distribution and those three moments hold
only for ``-(a + b)``, which is used here.

## A sweep

The paper's augmentation (its equations (10) to (14)) introduces, for each
row, an indicator ``Z_i`` of the count component (fixed at 1 when
``y_i > 0``), a gamma latent ``\xi_i`` for the negative binomial, and an
exponential latent ``\phi_i`` for the zero inflation. Given them, the
likelihood of each of ``f``, ``f_0`` and ``f_1`` has the form
``\prod_t \lambda_t^{r_t} e^{-s_t \lambda_t}`` over its leaves, and each
tree is updated exactly as in the multinomial model. A sweep follows the
paper's supplement (section S.1.3):

1. ``\kappa`` by a random-walk Metropolis–Hastings step on ``\log\kappa``
   whose target is ``p(\kappa)\prod_i p(y_i \mid f, f_0, f_1, \kappa)``, the
   latent variables integrated out;
2. each ``Z_i`` with ``y_i = 0`` from its Bernoulli conditional, probability
   ``\omega\,p(0) / [1 - \omega + \omega\,p(0)]``;
3. ``\xi_i \sim \text{Gamma}(\kappa + y_i, \text{rate } \kappa + \mu_{0i} f(x_i))``
   where ``Z_i = 1``, and ``\phi_i \sim \text{Exp}(\text{rate } f_0(x_i) + f_1(x_i))``;
4. every tree of ``f_0`` and ``f_1``, with leaf counts
   ``r = \sum 1(Z_i = j)`` and rates ``s = \sum \phi_i f^{(j)}_{(h)}(x_i)``;
5. every tree of ``f``, with ``r = \sum Z_i y_i`` and
   ``s = \sum Z_i \xi_i \mu_{0i} f_{(h)}(x_i)``.

The negative binomial model has ``Z_i = 1`` throughout (steps 2 and 4
drop out), the zero-inflated Poisson has ``\xi_i = 1`` and no ``\kappa``
(steps 1 and 3's gamma latent drop out), and the Poisson model needs no
latent variables at all: its trees use ``r = \sum y_i`` and
``s = \sum \mu_{0i} f_{(h)}(x_i)``.

The paper tunes the random walk to an acceptance rate of about 0.23 but does
not say how. Here the scale `kappa_step` starts at 0.3 and is adapted during
burn-in only, by a Robbins–Monro step on its logarithm towards 0.23; it is
then held fixed, so every kept draw comes from one exact kernel. A given
`kappa_step` fixes the scale and turns adaptation off. The chain starts at
``\kappa = 1``, and the tree move weights are those of the multinomial model.
The negative binomial probabilities are computed through
``\log B(y, \kappa)``, which stays accurate when ``\kappa`` is large and the
model is close to Poisson.

These are checked without the package's code: the probability mass
functions (normalisation, moments, the Poisson limit); the augmentation,
integrated by quadrature, against the zero-inflated likelihoods it
represents; the conditionals of ``Z_i``, ``\xi_i`` and ``\phi_i`` against
their closed forms; the dispersion step against the quadrature posterior of
``\kappa``; the exact tree posterior of a one-tree Poisson model with
exposures, by enumeration; the exact joint posterior of the tree and
``\kappa`` of a one-tree negative binomial model; the exact posterior of
the mean, the excess-zero probability and ``\kappa`` of the zero-inflated
models at one covariate value; prior draws against the sampler for the
zero-inflated negative binomial (a Geweke test); the predictive counts
against the probability mass function; and the recovery of a mean
function. Each comparison has a negative control.

Not offered: observation weights (a count is its own replication; rows
observed over different periods take an `exposure`), hurdle models,
covariate-dependent dispersion, and grow-from-root warm starts.
`kappa_prior` and `kappa_step` are refused for the Poisson families, and
`ntrees_zero` and `a0_zero` for the families without zero inflation.
