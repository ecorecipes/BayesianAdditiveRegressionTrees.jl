# Binary and Categorical Outcomes

The models on this page cover the binary and categorical outcome models of
the R package BART (Sparapani, Spanbauer and McCulloch 2021): logit as well
as probit binary regression, categorical responses, sharded probit
regression for large `n`, and the hot-deck imputation of missing predictors.
Its time-to-event models (discrete-time survival, competing risks, recurrent
events and accelerated failure time) are on
[Time-to-Event Outcomes](time_to_event.md). They were written from
functional specifications of BART 2.9.10's behaviour, not from its source,
and they sample the models those specifications state. Where BART 2.9.10's
own sampler does not sample its stated model, the package does not copy it;
the differences are listed below.

Every model here is built on the binary samplers, which are exact
Metropolis-within-Gibbs samplers of their posteriors: probit by the latent
normal variables of Albert and Chib (1993), logit by the Pólya-Gamma
variables of Polson, Scott and Windle (2013). Both are tested against exact
posteriors computed by enumeration and quadrature.

## Binary outcomes: probit and logit

```julia
fit = bart(X, y; outcome = LogitOutcome())     # or ProbitOutcome()
p = predict(fit, Xnew)                         # posterior mean of P(y = 1 | x)
```

The logit model is `P(y = 1 | x) = L(o + f(x))` with `L` the logistic
distribution function. Its defaults are those of BART's `gbart` for a binary
response: 50 trees, leaf standard deviation `tau_numerator / (k sqrt(ntrees))`
with `tau_numerator = 6` and `k = 2`, and the offset `o = L⁻¹(ȳ)`. BART's
`lbart` uses the leaf numerator `L⁻¹(1 - a/2)` (3.66 by default), which
`LogitOutcome(; tau_numerator)` reproduces.

BART 2.9.10's logit sampler updates each latent variance by one independence
step that ignores the latent value and the offset, so it is not an exact
sampler of the logit posterior. The package's Pólya-Gamma sampler is.

## Categorical outcomes

```julia
fit = bart_multinomial(X, y; construction = :sequential, link = :probit)
P = predict(fit, Xnew)          # nrows × K class probabilities
```

`construction = :sequential` is BART's `mbart`: a binary model of
`y = c_j` among the rows with `y >= c_j` for each category but the last,
combined as `π_j = p_j ∏_{l<j}(1 - p_l)`. The multinomial likelihood
factorizes into these binary likelihoods, so the independent binary fits are
exact for this model. `construction = :one_vs_rest` is BART's `mbart2`: one
binary model per category, combined by the softmax of the latent values.
That is the product of independent one-against-rest posteriors, not the
posterior of a multinomial logit model. Labels are matched by value; BART
2.9.10 requires the labels `1, ..., K`. The multinomial logit model itself,
with a sum of trees for each category's log odds, is
[`bart_loglinear_multinomial`](@ref) (Murray 2021; see
[Log-Linear Multinomial Outcomes](loglinear_multinomial.md)).

## Hot-deck imputation

[`hotdeck_impute`](@ref) fills missing predictor values the way BART's
`gbart` does: each missing entry is copied from a randomly chosen row of the
same column, independently of the response and of the other columns, and
the completed matrix is fixed for the fit (single imputation).

Inside a fit, `bart(X, y; missing_values = :hotdeck)` does the same in the
order of `gbart`: the cutpoint grid of each column is built from its observed
values, the default `sigest` from the rows with every predictor observed,
and then every chain draws its own imputation from a stream of its own,
which stays fixed while the chain samples. A probe matrix equal to `X`
shares each chain's training imputation; any other probe matrix is imputed
from its own rows. The imputed values are kept in `fit.imputation`, and
`predict` does not impute: complete new rows first, or pass them as probes.
The details are under [`bart`](@ref).

## Known standard-deviation multipliers

BART's weights `w` multiply the noise standard deviation:
`y_i = f(x_i) + w_i σ ε_i`. This is `bart(X, y; weights = w,
weight_convention = :sd_multiplier)`, described with [`bart`](@ref).

## Sharded probit BART

```julia
fit = bart_sharded(X, y; nshards = 4)
p = predict(fit, Xnew)
```

R BART's `rs.pbart` for large `n`: the rows are split into shards by
[`stratified_shards`](@ref) (each shard gets its share of each label), each
shard gets its own probit fit on its rows only, all on one cutpoint grid
built from every row, and the draws of all shards are pooled with equal
weight. The pooled draws describe the equal-weight mixture of the shard
posteriors, an approximation of a different object than the posterior given
all rows: each shard conditions on about `n / C` rows, so the mixture is
wider. `fitted(fit)` gives each row's fit from its own shard.

## Reference

```@docs
LogitOutcome
LogitModelConfig
logit_model_config
bart_multinomial
MultinomialFit
predict(::MultinomialFit, ::Any)
class_probabilities(::MultinomialFit, ::Any)
hotdeck_impute
bart_sharded
ShardedFit
stratified_shards
predict(::ShardedFit, ::Any)
predict_latent(::ShardedFit, ::Any)
fitted(::ShardedFit)
```
