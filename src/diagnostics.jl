# Simple functionals of a fit: acceptance rates, tree sizes and depths, and
# split counts by predictor. Convergence diagnostics (R-hat, effective sample
# size) are roadmap M5, through an extension.

_rate(accepted::Int, proposed::Int) = proposed == 0 ? NaN : accepted / proposed

"""
    acceptance_rates(fit::BARTFit) -> (; grow, prune, overall)
    acceptance_rates(sampler::BARTSampler) -> (; grow, prune, overall)

Return the Metropolis-Hastings acceptance rates of the structure steps:
accepted over proposed, for grow moves, for prune moves and for both
together. For a fit each entry is a vector with one rate per chain, counted
over the sweeps after burn-in; for a sampler the entries are numbers counted
since it was created.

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
function acceptance_rates(fit::BARTFit)
    counts = fit.move_counts
    return (grow = _rate.(counts.grow_accepted, counts.grow_proposed),
        prune = _rate.(counts.prune_accepted, counts.prune_proposed),
        overall = _rate.(counts.grow_accepted .+ counts.prune_accepted,
            counts.grow_proposed .+ counts.prune_proposed))
end

function acceptance_rates(sampler::BARTSampler)
    counts = move_counts(sampler)
    return (grow = _rate(counts.grow_accepted, counts.grow_proposed),
        prune = _rate(counts.prune_accepted, counts.prune_proposed),
        overall = _rate(counts.grow_accepted + counts.prune_accepted,
            counts.grow_proposed + counts.prune_proposed))
end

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
