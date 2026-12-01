# BART-BMA (Approximate)

**BART-BMA is an approximate method.** [`bart_bma`](@ref) implements the
greedy Bayesian model averaging of sums of trees of Hernández, Raftery,
Pennington and Parnell (2018), as the R package bartBMA 1.0 computes it
(reimplemented from the paper and a functional specification; bartBMA is GPL
and none of its code was used). It is a deterministic search: it returns a
set of sum-of-trees models and their posterior model probabilities
renormalised over Occam's window. It does not sample the posterior, and its
answer depends on the search heuristics (the candidate split rules, the
window, the caps), not only on the model.

## The model and the score

The response is scaled to `y* = (y - min y) / (max y - min y) - 1/2`. Given a
model `S` (a set of trees with leaf-incidence matrix `W`), leaves are
`N(0, σ²/a)` and `1/σ²` is `Gamma(ν/2, rate νλ/2)`; both are integrated out
and a model is scored by `-2` times its log unnormalised posterior
probability, with the Chipman-George-McCulloch tree prior. The tests check
the score against the exact multivariate `t` density of `y*`.

## The search

Trees are added one per round. In each round, candidate rules come from the
current model's residuals (changepoints in mean and variance of the
residuals ordered by each predictor, or a grid), and each new tree is grown
split by split, every leaf by every candidate rule, keeping at each step the
models whose score is within `log(window)` of the best seen (Occam's window).

```jldoctest bma
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(range(0, 1; length = 60)); X = [x mod.(7 .* (1:60), 13) ./ 13];

julia> y = ifelse.(x .< 0.4, 0.0, 2.0) .+ 0.05 .* sin.(11 .* (1:60));

julia> fit = bart_bma(X, y; ntrees = 3);

julia> p = predict(fit, [0.2 0.5; 0.8 0.5]);

julia> abs(p[1]) < 0.2 && abs(p[2] - 2) < 0.2
true

julia> ci = predictive_interval(fit, [0.2 0.5]);

julia> ci.lower[1] < p[1] < ci.upper[1]
true
```

Predictions average each model's posterior mean with the model weights. The
prediction interval is exact for the mixture of the models' Student `t`
predictive distributions.

How the package's search and predictions compare with bartBMA 1.0 on
declared workloads, and where the two searches differ, is recorded in the
repository's report (`lab/wiki/parity/bartbma.md`).

```@docs
bart_bma
BMAFit
predict(::BMAFit, ::Any)
predictive_interval(::BMAFit, ::Any)
credible_interval(::BMAFit, ::Any)
variable_inclusion(::BMAFit)
```
