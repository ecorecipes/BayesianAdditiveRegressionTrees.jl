# Simple functionals of a fit: acceptance rates, tree sizes and depths, and
# split counts by predictor. Convergence diagnostics (R-hat, effective sample
# size) are computed through the MCMCDiagnosticTools extension (roadmap M5).

_rate(accepted::Int, proposed::Int) = proposed == 0 ? NaN : accepted / proposed

# The move kinds whose counts a `move_counts` result holds, in a fixed order:
# grow and prune always, change and swap when the sampler records them.
const _MOVE_KINDS = (:grow, :prune, :change, :swap)

_move_kinds(names::Tuple) =
    Tuple(
    kind for kind in _MOVE_KINDS
        if Symbol(kind, :_proposed) in names && Symbol(kind, :_accepted) in names
)
_move_kinds(counts::NamedTuple) = _move_kinds(keys(counts))

# Generated so that the result type follows from the field names alone and
# `acceptance_rates` stays inferrable whichever moves are counted.
@generated function _acceptance(counts::NamedTuple{names}) where {names}
    kinds = _move_kinds(names)
    accepted = [:(getfield(counts, $(QuoteNode(Symbol(kind, :_accepted))))) for kind in kinds]
    proposed = [:(getfield(counts, $(QuoteNode(Symbol(kind, :_proposed))))) for kind in kinds]
    rates = [:(_rate.($a, $p)) for (a, p) in zip(accepted, proposed)]
    total_accepted = foldl((a, b) -> :($a .+ $b), accepted)
    total_proposed = foldl((a, b) -> :($a .+ $b), proposed)
    return :(
        NamedTuple{$((kinds..., :overall))}(
            (
                $(rates...),
                _rate.($total_accepted, $total_proposed),
            )
        )
    )
end

"""
    acceptance_rates(fit::BARTFit) -> (; grow, prune, overall)
    acceptance_rates(sampler::BARTSampler) -> (; grow, prune, overall)

Return the Metropolis-Hastings acceptance rates of the structure steps:
accepted over proposed, for grow moves, for prune moves and for all moves
together (and for change and swap moves when the sampler records them, in
entries `change` and `swap` before `overall`). For a fit each entry is a
vector with one rate per chain, counted over the sweeps after burn-in; for a
sampler the entries are numbers counted since it was created.

Steps in which no move was available are not proposals and are in neither
the numerator nor the denominator; [`move_counts`](@ref) reports them. A
rate with no proposal is `NaN`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 50, nchains = 2,
           seed = 3);

julia> rates = acceptance_rates(fit);

julia> length(rates.overall), all(0 .<= rates.overall .<= 1)
(2, true)
```
"""
acceptance_rates(fit::BARTFit) = _acceptance(fit.move_counts)
acceptance_rates(sampler::BARTSampler) = _acceptance(move_counts(sampler))

"""
    tree_sizes(fit::BARTFit) -> Matrix{Float64}

Return the mean number of leaves per tree at each retained draw, as an
`nsave × nchains` matrix. A value of one means every tree is a root.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 50, seed = 3);

julia> size(tree_sizes(fit)), all(>=(1), tree_sizes(fit))
((50, 1), true)
```
"""
tree_sizes(fit::BARTFit) = fit.nleaves ./ fit.model.ntrees

"""
    tree_depths(fit::BARTFit) -> Matrix{Float64}

Return the mean depth of the trees at each retained draw, as an
`nsave × nchains` matrix. The depth of a tree is the largest depth of one of
its leaves; a root-only tree has depth zero.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 50, seed = 3,
           max_depth = 2);

julia> size(tree_depths(fit)), all(0 .<= tree_depths(fit) .<= 2)
((50, 1), true)
```
"""
tree_depths(fit::BARTFit) = fit.depth_sum ./ fit.model.ntrees

"""
    varcount(fit::BARTFit) -> Array{Int,3}

Return, for each retained draw, the number of split rules in the ensemble
that use each predictor, as an `nsave × nchains × p` array (a copy). The sum
over predictors is the number of internal nodes of the ensemble at that draw.
A predictor that is constant in the training data has no cutpoint and its
count is always zero.

A count measures how often a predictor is used to split, which is not a
measure of its effect on the response.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:1.95);

julia> X = hcat(x, ones(40));     # the second predictor is constant

julia> fit = bart(X, sin.(3 .* x); ntrees = 10, nburn = 20, nsave = 50, seed = 3);

julia> counts = varcount(fit);

julia> size(counts), sum(counts[:, :, 2])
((50, 1, 2), 0)

julia> vec(sum(counts; dims = 3)) == vec(fit.nleaves) .- 10
true
```
"""
varcount(fit::BARTFit) = copy(fit.varcounts)

# ─── Convergence ────────────────────────────────────────────────────────────
# R-hat and effective sample sizes are computed by MCMCDiagnosticTools, which
# is a weak dependency: it loads Rmath through StatsFuns, and a runtime
# dependency must not load GPL code (design note plan/licensing-and-clean-room).
# The extension adds a method to `_rhat_ess`; without it the diagnostics say
# that they were not computed.

function _rhat_ess end

# Thresholds recommended by Vehtari, Gelman, Simpson, Carpenter and Buerkner
# (2021), "Rank-normalization, folding, and localization: an improved R-hat
# for assessing convergence of MCMC", Bayesian Analysis 16(2), section 4:
# rank-normalized split R-hat below 1.01 and bulk and tail effective sample
# sizes above 400.
const _RHAT_THRESHOLD = 1.01
const _ESS_THRESHOLD = 400.0

"""
    convergence_diagnostics(fit::BARTFit; rhat_threshold = 1.01,
                            ess_threshold = 400)
        -> (; computed, rhat, ess_bulk, ess_tail, acceptance, warnings)

Convergence diagnostics of the noise standard deviation `sigma`, the scalar
that a Gaussian BART fit samples, and the acceptance rates of the tree moves.
For a model without a noise standard deviation (probit) `computed` is
`false` and `warnings` says which functionals to check instead.

`rhat` is the rank-normalized split R-hat and `ess_bulk` and `ess_tail` the
bulk and tail effective sample sizes of Vehtari et al. (2021), computed by
MCMCDiagnosticTools from the `nsave × nchains` draws of `sigma` with the
chains kept separate. They need the MCMCDiagnosticTools package to be loaded
(`using MCMCDiagnosticTools`); without it `computed` is `false`, the three
values are `NaN` and `warnings` says so. A split R-hat is defined for a
single chain, but several chains are a stronger check.

`warnings` holds one plain sentence for each failed check: R-hat above
`rhat_threshold` or an effective sample size below `ess_threshold` (the
thresholds Vehtari et al. recommend). Passing these checks on `sigma` does
not show that the trees have converged; it is a necessary condition, not a
sufficient one. `acceptance` is [`acceptance_rates`](@ref). The REPL display
of a fit prints the same information.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 10, nburn = 20, nsave = 30, seed = 3);

julia> diagnostics = convergence_diagnostics(fit);

julia> diagnostics.computed   # MCMCDiagnosticTools is not loaded here
false

julia> isequal(diagnostics.acceptance, acceptance_rates(fit))
true
```
"""
function convergence_diagnostics(
        fit::BARTFit; rhat_threshold = _RHAT_THRESHOLD,
        ess_threshold = _ESS_THRESHOLD
    )
    rhat_limit = _check_positive("rhat_threshold", rhat_threshold)
    ess_limit = _check_positive("ess_threshold", ess_threshold)
    acceptance = acceptance_rates(fit)
    draws = Float64.(fit.sigma)
    warnings = String[]
    if isempty(draws)
        push!(
            warnings, "This model has no noise standard deviation, so the checks on sigma " *
                "do not apply; check functionals such as the predictions at fixed " *
                "probes (retain = :probes) across chains, for example with MCMCChains."
        )
        return (
            computed = false, rhat = NaN, ess_bulk = NaN, ess_tail = NaN,
            acceptance = acceptance, warnings = warnings,
        )
    end
    if !applicable(_rhat_ess, draws)
        push!(
            warnings, "R-hat and effective sample sizes were not computed: load " *
                "MCMCDiagnosticTools (`using MCMCDiagnosticTools`) to compute them."
        )
        return (
            computed = false, rhat = NaN, ess_bulk = NaN, ess_tail = NaN,
            acceptance = acceptance, warnings = warnings,
        )
    end
    rhat, ess_bulk, ess_tail = _rhat_ess(draws)
    if !(isfinite(rhat) && isfinite(ess_bulk) && isfinite(ess_tail))
        push!(
            warnings, "R-hat or the effective sample sizes of sigma could not be computed " *
                "from $(size(draws, 1)) draws in $(size(draws, 2)) chain(s); save more " *
                "draws."
        )
    end
    isfinite(rhat) && rhat > rhat_limit && push!(
        warnings,
        "R-hat of sigma is $(round(rhat; digits = 3)), above $rhat_limit: the chains " *
            "disagree or have not mixed; run longer chains or more of them before using the fit."
    )
    isfinite(ess_bulk) && ess_bulk < ess_limit && push!(
        warnings,
        "The bulk effective sample size of sigma is $(round(ess_bulk; digits = 1)), below " *
            "$ess_limit: posterior means and intervals are imprecise; save more draws."
    )
    isfinite(ess_tail) && ess_tail < ess_limit && push!(
        warnings,
        "The tail effective sample size of sigma is $(round(ess_tail; digits = 1)), below " *
            "$ess_limit: interval endpoints are imprecise; save more draws."
    )
    return (
        computed = true, rhat = rhat, ess_bulk = ess_bulk, ess_tail = ess_tail,
        acceptance = acceptance, warnings = warnings,
    )
end
