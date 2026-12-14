# The grow-from-root sweep of the StochTree 0.4.5 profile and the warm start
# of its MCMC chain. Split from gfr.jl only because these two functions take
# the profile's sampler state, which sampler.jl defines after gfr.jl.
#
# PORTED FILE. Translated from
#
#   StochTree, https://github.com/StochasticTree/stochtree
#   tag v0.4.5, commit 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b
#   files include/stochtree/tree_sampler.h (`GFRSampleOneIter`), R/bart.R
#   (the grow-from-root loop of `bart` and the reset of the forest before its
#   MCMC chain) and src/partition_tracker.cpp
#   (`ForestTracker::ReconstituteFromForest`,
#   `UpdateSampleTrackersResidualInternalNoBasis`)
#   Copyright (c) 2023-2025 stochtree authors, MIT License
#
# The upstream notice is reproduced in THIRD_PARTY_NOTICES.md and the
# provenance record is design note provenance/stochtree-gfr-port.

"""
    stochtree_gfr_sweep!(profile, config, gfr, calibration, state, presort, source)

One grow-from-root sweep: [`stochtree_gfr_tree_update!`](@ref) for every tree
in turn under the state's variances, then
[`stochtree_variance_updates!`](@ref), as in the MCMC sweep. The leaf model
is built anew for the sweep, so the cached normal variate is discarded
([`begin_block!`](@ref)). Returns a [`StochTreeGFRSweepTrace`](@ref).
"""
function stochtree_gfr_sweep!(
        profile::StochTree, config::StochTreeConfig,
        gfr::StochTreeGFRConfig, calibration::StochTreeCalibration, state::StochTreeState,
        presort::StochTreePresort, source::VariateSource
    )
    begin_block!(source)
    sigma2, tau = state.sigma2, state.tau
    traces = Vector{StochTreeGFRTreeTrace}(undef, length(state.trees))
    for j in eachindex(state.trees)
        tree, traces[j] = stochtree_gfr_tree_update!(
            profile, config, gfr, state.X, presort,
            state.residual, view(state.tree_prediction, :, j), state.forest_prediction,
            state.weights, sigma2, tau, source; model = state.model
        )
        state.trees[j] = tree
    end
    return StochTreeGFRSweepTrace(
        traces,
        stochtree_variance_updates!(profile, config, calibration, state, source)...
    )
end

"""
    stochtree_warm_start!(state)

What the engine does to the last grow-from-root forest before its MCMC chain
starts from it (`resetActiveForest` and `resetForestModel` in `bart()`): it
evaluates every tree at every observation again and, observation by
observation and tree by tree, replaces the residual `r` by `(r - new) + old`,
where `old` is the stored prediction of the tree and `new` the recomputed
one. The two are equal, so in exact arithmetic nothing changes, but the
rounding of `r - new` can move the last bit of `r`. The running forest
prediction is replaced by a fresh left-to-right sum over the trees. The
observation order of each tree, which the engine rebuilds from scratch, comes
out as the sweep left it, because a stable partition of a node's range does
not depend on the order in which disjoint ranges are partitioned.
"""
function stochtree_warm_start!(state::StochTreeState)
    n, m = size(state.tree_prediction)
    recomputed = Matrix{Float64}(undef, n, m)
    for j in 1:m
        t = state.trees[j]
        for leaf in t.leaves
            for position in _node_range(t, leaf)
                i = t.indices[position]
                recomputed[i, j] = _stochtree_leaf_prediction(t, state.model, leaf, i)
            end
        end
    end
    for i in 1:n
        total = 0.0
        for j in 1:m
            old = state.tree_prediction[i, j]
            new = recomputed[i, j]
            state.residual[i] = (state.residual[i] - new) + old
            state.tree_prediction[i, j] = new
            total += new
        end
        state.forest_prediction[i] = total
    end
    return state
end
