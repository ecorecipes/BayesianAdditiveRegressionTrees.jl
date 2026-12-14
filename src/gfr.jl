# Grow-from-root sweeps of the package's own sampler (roadmap M7), and the
# warm start of the exact MCMC chain from them.
#
# Written for this package from He and Hahn (2023), "Stochastic tree
# ensembles for regularized nonlinear regression", J. Amer. Statist. Assoc.
# 118, 551-570 (the XBART algorithm; arXiv:2002.03375), and from the
# package's own tree prior (the review's AGENTS.md, "Tree prior,
# rule measure and legal support"). Not ported from any engine: StochTree's
# grow-from-root sampler is ported separately, as the compatibility profile
# in src/compat/stochtree/gfr.jl, and differs from this one in the rule
# measure and the candidate cutpoints (divergence `gfr_cutpoint_mass` of
# that profile). Provenance: design note provenance/native-grow-from-root.
#
# The algorithm. For one tree, with the other trees' fit removed from the
# residual `r`, the tree is discarded and a new one grown from the root.
# At a node u with rows R_u, depth d and at least one legal rule, every
# legal rule (v, c) of the node and "no split" are weighed:
#
#     no split:  (1 - p_u) * L(R_u)
#     (v, c):    p_u * pi_u(v, c) * L(R_left) * L(R_right)
#
# where p_u and pi_u are the package's split probability and rule mass
# (node_split_probability, rule_log_prior) and L is the integrated Gaussian
# likelihood of a leaf (leaf_log_marginal). One option is drawn in
# proportion to its weight; after a split both children are treated the same
# way. Then every leaf value is drawn from its conditional and the noise
# variance from its conditional, as in an MCMC sweep. This is the local
# "split or stop" rule of XBART with the BART tree prior in place of XBART's
# own: the split weights are those of a one-step look-ahead in which the
# children are leaves. The resulting draw is not a Markov chain step that
# leaves the posterior invariant; it is an approximate sampler, used to start
# an exact chain. With the likelihood switched off (`prior_only`) every
# factor L is one and the procedure is the generative definition of the tree
# prior, which the tests use: the tree is then an exact draw from
# p(T | X), the distribution `draw_tree` samples.
#
# Histogram sufficient statistics. The likelihood factors depend on the rows
# of a child only through its weight total W = sum(w_i) and weighted sum
# S = sum(w_i r_i) (the centred sum of squares and the Jacobian of the
# weights cancel between "split" and "no split"), so for each variable the
# rows of the node are binned once by grid code and the statistics of every
# cutpoint's left child are prefix sums over the bins, the right child's the
# node's minus the left's: O(|R_u| + grid size) per variable, not
# O(|R_u| * grid size).

"""
    grow_from_root!(sampler::BARTSampler, nsweeps = 1) -> sampler

Run `nsweeps` grow-from-root sweeps of `sampler`: each tree in turn is
discarded and grown again from the root by drawing, at every node, between
"no split" and each legal rule of the node with probability proportional to
its prior mass under the package's tree prior times the integrated
likelihood of the node's rows as one leaf or as two (the XBART algorithm of
He and Hahn with the BART tree prior). Leaf values, the noise variance, the
latent variables of a probit model and the split probabilities of a
Dirichlet split prior are then updated as in [`sample!`](@ref).

**Grow-from-root is an approximate sampler.** Its sweeps do not leave the
posterior invariant, and draws taken from them are not posterior draws. Its
use is to move the chain quickly to a plausible ensemble before the exact
sampler takes over: call `grow_from_root!` first and then
[`sample!`](@ref), whose sweeps are exact Metropolis-within-Gibbs steps
whatever state they start from. The sweeps count in `sampler.nsweeps`.

With `prior_only = true` the likelihood is switched off and each regrown
tree is an exact draw from the tree prior.

`num_features_subsample = nothing`: with an integer `m` smaller than the
number of predictors of positive weight, each tree of each sweep is grown
from `m` predictors drawn without replacement, successively in proportion to
their current weights in the tree prior (equal weights, fixed split weights
or the current draw of a Dirichlet split prior), under the tree prior
restricted to them (StochTree's `num_features_subsample`). The exact sweeps
that follow use every predictor. `nothing`, or an `m` at least that number,
uses every predictor and draws no random number for the subset.

`nosplit_penalty = 1.0`: a positive multiplier `kappa` of the weight of "no
split" at every node, the "additional multiplier [...] to encourage/discourage
tree growth" of He, Yalov and Hahn (2019, section 3.1). The weight of "no
split" becomes `kappa * (1 - p_u) * L(R_u)`; the split weights are unchanged.
`kappa > 1` grows smaller trees and `kappa < 1` larger ones; with the
likelihood switched off a node then splits with probability
`p_u / (p_u + kappa * (1 - p_u))`. The default `1` is XBART's own weight (the
BART tree prior) and leaves the sweeps bit for bit as before. The multiplier
changes only the approximate warm start: the exact sweeps that follow target
the same posterior whatever its value.

The same sweeps exist for a [`BasisSampler`](@ref)
(`grow_from_root!(sampler::BasisSampler, nsweeps; num_features_subsample, nosplit_penalty)`,
with the coefficients of a leaf integrated out of the split weights), and
inside [`bcf`](@ref), [`bart_basis`](@ref), [`bart_random_effects`](@ref),
[`bart_heteroskedastic`](@ref) and [`bart_cloglog`](@ref) through their
keyword `ngfr`; each of these takes the multiplier as well
(`nosplit_penalty`; `nosplit_penalty_mu` and `nosplit_penalty_tau` in `bcf`,
`variance_nosplit_penalty` for the variance ensemble of
`bart_heteroskedastic`).

Only the default `constraint_policy = :local_legal_rule_prior` is
supported; the globally conditioned prior is not a product of local draws
and raises `NotImplementedError`, as does a sampler with a sampled leaf
scale (`sample_leaf_scale`).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> y = sin.(3 .* vec(X));

julia> sampler = BARTSampler(X, y; ntrees = 10, seed = 3);

julia> grow_from_root!(sampler, 5);      # approximate warm start

julia> sample!(sampler, 50);             # exact sweeps from there

julia> sampler.nsweeps, validate_sampler(sampler)
(55, true)

julia> X3 = hcat(X, reverse(X; dims = 1), X .^ 2);

julia> warm = grow_from_root!(BARTSampler(X3, y; ntrees = 10, seed = 3), 5;
           num_features_subsample = 2);

julia> warm.nsweeps, validate_sampler(warm)
(5, true)

julia> small = grow_from_root!(BARTSampler(X, y; ntrees = 10, seed = 3), 5;
           nosplit_penalty = 10.0);

julia> small.nsweeps, validate_sampler(small)
(5, true)
```
"""
function grow_from_root!(
        sampler::BARTSampler, nsweeps::Integer = 1;
        num_features_subsample = nothing, nosplit_penalty = 1.0
    )
    nsweeps >= 0 || throw(ArgumentError("nsweeps must be nonnegative, got $nsweeps"))
    subsample = _check_features_subsample(
        "num_features_subsample", num_features_subsample,
        size(sampler.data.bins, 2)
    )
    penalty = _check_nosplit_penalty("nosplit_penalty", nosplit_penalty)
    _check_gfr_sampler(sampler)
    workspace = _GFRWorkspace(sampler.data; nosplit_penalty = penalty)
    for _ in 1:nsweeps
        _gfr_sweep!(sampler, workspace, subsample)
    end
    return sampler
end

# The refusals of grow-from-root sweeps on a `BARTSampler`, which the models
# that run them also check before any chain starts.
function _check_gfr_sampler(sampler::BARTSampler)
    prior = sampler.prior
    prior.grid && throw(
        NotImplementedError(
            "constraint_policy of grow_from_root!",
            repr(prior.constraint_policy), ":local_legal_rule_prior"
        )
    )
    # The warm start is derived for a fixed leaf variance; a sampled one would
    # need its own derivation (design note provenance/sampled-leaf-variance).
    _samples_leaf_variance(sampler.model) && throw(
        NotImplementedError(
            "sample_leaf_scale with grow_from_root!",
            "an InverseGammaLeafScale leaf prior", "a fixed leaf scale (sample_leaf_scale = false)"
        )
    )
    return nothing
end

# `nothing` or an integer in 1:p: the number of predictors each tree of a
# grow-from-root sweep is grown from.
function _check_features_subsample(name::AbstractString, value, p::Integer)
    value === nothing && return nothing
    (value isa Integer && !(value isa Bool)) || throw(
        ArgumentError(
            "$name must be nothing or a positive integer, got $(repr(value))"
        )
    )
    1 <= value <= p || throw(
        ArgumentError(
            "$name must be between 1 and the number of predictors ($p), got $value"
        )
    )
    return Int(value)
end

# A subsample acts on grow-from-root sweeps only: refuse one given without
# them rather than ignore it.
function _check_subsample_needs_gfr(name::AbstractString, value, ngfr::Integer)
    value === nothing || ngfr > 0 || throw(
        ArgumentError(
            "$name applies to grow-from-root sweeps only and needs ngfr > 0, got " *
                "$name = $(repr(value)) with ngfr = $ngfr"
        )
    )
    return nothing
end

# ─── Feature subsampling ────────────────────────────────────────────────────
# StochTree's `num_features_subsample`, as `GFRSampleTreeOneIter`
# (include/stochtree/tree_sampler.h, StochTree 0.4.5, MIT) defines it: before
# a tree is grown, when more than `m` predictors have positive weight, `m` of
# them are drawn without replacement, each draw in proportion to the weights
# of the predictors not yet drawn, and only those are candidates at every
# node of that tree. StochTree's batched algorithm (discrete_sampler.h, after
# numpy) draws the same distribution of sets as this successive one; the
# variates differ. Here the tree is grown under the package's tree prior
# restricted to the drawn predictors: their weights, zero elsewhere.

# The tree prior restricted to a subsample of `m` predictors, or `prior`
# itself (and no random number drawn) when at most `m` have positive weight.
function _gfr_subsample_prior(
        rng::AbstractRNG, prior::TreePrior, m::Int, p::Int,
        scratch::Vector{Float64}
    )
    eligible = count(v -> _has_weight(prior, v), 1:p)
    eligible > m || return prior
    # `scratch[v]`: the weight of an undrawn eligible predictor relative to
    # the largest undrawn one, recomputed at every draw from the logarithms,
    # so that weights spanning more than the range of a float (a Dirichlet
    # split prior) neither vanish nor leave nothing to draw; 0 once drawn or
    # not eligible.
    resize!(scratch, p)
    restricted = fill(-Inf, p)
    for _ in 1:m
        top = -Inf
        for v in 1:p
            (_has_weight(prior, v) && restricted[v] == -Inf) &&
                (top = max(top, _log_weight(prior, v)))
        end
        total = 0.0
        last_open = 0
        for v in 1:p
            open = _has_weight(prior, v) && restricted[v] == -Inf
            scratch[v] = open ? exp(_log_weight(prior, v) - top) : 0.0
            total += scratch[v]
            open && (last_open = v)
        end
        target = rand(rng) * total
        cumulative = 0.0
        chosen = last_open
        for v in 1:p
            scratch[v] > 0 || continue
            cumulative += scratch[v]
            if cumulative > target
                chosen = v
                break
            end
        end
        restricted[chosen] = _log_weight(prior, chosen)
    end
    return _tree_prior_unchecked(prior, nothing, restricted)
end

# The tree prior one tree of a sweep is grown under.
@inline _gfr_tree_prior(
    ::AbstractRNG, prior::TreePrior, ::Nothing, ::Int,
    ::Vector{Float64}
) = prior
@inline _gfr_tree_prior(
    rng::AbstractRNG, prior::TreePrior, subsample::Int, p::Int,
    scratch::Vector{Float64}
) = _gfr_subsample_prior(rng, prior, subsample, p, scratch)

# A tree grown under a restricted prior has a partition that is legal under
# the full one, but its flags (which nodes have a legal rule) are those of the
# restriction: rebuild its state under the full prior, which the exact sweeps
# use.
@inline _gfr_restate(state::TreeState, data::BARTData, grown::TreePrior, prior::TreePrior) =
    grown === prior ? state : TreeState(state.tree, data, prior)

# Scratch for one sweep: the legal enumeration of a node, a histogram of
# grid codes, the per-code statistics of one variable, the candidates of a
# node and the stable split of its rows.
struct _GFRWorkspace
    legal_first::Vector{Int32}
    legal_count::Vector{Int32}
    hist::Vector{Int32}
    code_weight::Vector{Float64}
    code_sum::Vector{Float64}
    candidate_variable::Vector{Int32}
    candidate_cutpoint::Vector{Int32}
    candidate_logweight::Vector{Float64}
    stack::Vector{Int32}
    scratch::Vector{Int32}
    # The weights of the predictors not yet drawn into a subsample.
    subsample_weights::Vector{Float64}
    # Backlog gap 22: the logarithm of XBART's no-split multiplier kappa
    # (`nosplit_penalty`), added to the log weight of "no split" at every
    # node; 0.0 (kappa = 1, the default) adds nothing.
    log_nosplit::Float64
end

function _GFRWorkspace(data::BARTData; nosplit_penalty::Real = 1.0)
    n, p = size(data.bins)
    ncodes = maximum(length, data.cutpoints; init = 0) + 1
    return _GFRWorkspace(
        zeros(Int32, p), zeros(Int32, p), _histogram_scratch(data),
        zeros(ncodes), zeros(ncodes), Int32[], Int32[], Float64[], Int32[],
        Vector{Int32}(undef, n), Float64[], log(Float64(nosplit_penalty))
    )
end

# The log weight of "no split" at a node whose split probability is `split`:
# log(1 - split), plus log(kappa) when XBART's no-split multiplier is not one
# (design note provenance/xbart-gfr-options). With kappa = 1 nothing is added,
# so the default weights are those of the earlier releases bit for bit.
@inline _gfr_nosplit_logweight(split::Float64, log_nosplit::Float64) =
    log_nosplit == 0.0 ? log1p(-split) : log1p(-split) + log_nosplit

# `nothing`, or a positive finite multiplier of the "no split" weight of a
# grow-from-root draw (XBART's no-split penalty); `nothing` and 1.0 are the
# unmodified recursion.
function _check_nosplit_penalty(name::AbstractString, value)
    value === nothing && return 1.0
    (value isa Real && !(value isa Bool) && isfinite(value) && value > 0) ||
        throw(ArgumentError("$name must be a positive finite number, got $(repr(value))"))
    return Float64(value)
end

# A multiplier other than one acts on grow-from-root sweeps only: refuse one
# given without them rather than ignore it.
function _check_penalty_needs_gfr(name::AbstractString, value::Float64, ngfr::Integer)
    value == 1.0 || ngfr > 0 || throw(
        ArgumentError(
            "$name applies to grow-from-root sweeps only and needs ngfr > 0, got " *
                "$name = $value with ngfr = $ngfr"
        )
    )
    return nothing
end

# The terms of the log integrated likelihood of a leaf that do not cancel
# between "split" and "no split" at one node: weight total W and weighted sum
# S, noise variance v and leaf variance tau2 (leaf_log_marginal with the
# centred sum of squares and the Jacobian removed; they are the same for the
# node and for its two children together).
@inline _gfr_leaf_term(W::Float64, S::Float64, v::Float64, tau2::Float64) =
    -log1p(W * tau2 / v) / 2 + tau2 * S * S / (2 * v * (v + W * tau2))

function _gfr_sweep!(
        sampler::BARTSampler{T}, workspace::_GFRWorkspace,
        subsample::Union{Nothing, Int} = nothing
    ) where {T}
    _draw_latents!(sampler)
    r = sampler.residual
    v = sampler.sigma2
    tau2 = sampler.tau2
    rng = sampler.rng
    weights = sampler.workspace.weights
    p = size(sampler.data.bins, 2)
    for j in eachindex(sampler.trees)
        _restore_fit!(r, sampler.trees[j], weights)
        prior = _gfr_tree_prior(rng, sampler.prior, subsample, p, workspace.subsample_weights)
        state = _gfr_tree(
            rng, sampler.data, prior, r, weights, Float64(v),
            Float64(tau2), sampler.prior_only, workspace
        )
        state = _gfr_restate(state, sampler.data, prior, sampler.prior)
        refresh_leaf_stats!(state, r, weights)
        _draw_leaves!(rng, r, state, v, tau2, sampler.prior_only)
        sampler.trees[j] = state
    end
    _draw_sigma2!(sampler)
    proposal_workspace = sampler.workspace
    _update_split_state!(
        rng, sampler.split, sampler.trees, sampler.data.bins, sampler.prior,
        proposal_workspace.legal_first, proposal_workspace.legal_count, proposal_workspace.hist
    )
    sampler.nsweeps += 1
    sampler.sweeps_since_check += 1
    if sampler.check_every > 0 && sampler.sweeps_since_check >= sampler.check_every
        _check_residual!(sampler, true)
    end
    return sampler
end

# Grow one tree from the root for the residual `r` and return its state. The
# leaf statistics are not filled in.
function _gfr_tree(
        rng::AbstractRNG, data::BARTData{T}, prior::TreePrior, r::Vector{T},
        weights::Vector{T}, v::Float64, tau2::Float64, prior_only::Bool,
        ws::_GFRWorkspace
    ) where {T}
    return _gfr_grow(rng, data, prior, _GFRGaussianKernel(r, weights, v, tau2, prior_only), ws)
end

# The constant Gaussian leaf of `_gfr_candidates!`, as a kernel of `_gfr_grow`.
struct _GFRGaussianKernel{V <: AbstractVector, W <: AbstractVector}
    r::V
    weights::W
    v::Float64
    tau2::Float64
    prior_only::Bool
end

@inline _gfr_choose(
    rng::AbstractRNG, state::TreeState, data::BARTData, prior::TreePrior,
    node::Integer, k::_GFRGaussianKernel, ws::_GFRWorkspace
) =
    _gfr_choose(rng, state, data, prior, node, k.r, k.weights, k.v, k.tau2, k.prior_only, ws)

# Grow one tree from the root, drawing at every node among the options whose
# weights `kernel` gives (`_gfr_choose`), and return its state; the leaf
# statistics are not filled in.
function _gfr_grow(
        rng::AbstractRNG, data::BARTData{T}, prior::TreePrior, kernel,
        workspace
    ) where {T}
    ws = _gfr_base(workspace)
    state = TreeState(data, prior)
    tree = state.tree
    bins = data.bins
    empty = _empty_leaf_stats(T)
    stack = empty!(ws.stack)
    push!(stack, ROOT_NODE)
    while !isempty(stack)
        node = pop!(stack)
        state.splittable[node] || continue
        variable, cutpoint = _gfr_choose(rng, state, data, prior, node, kernel, workspace)
        variable == 0 && continue
        depth = Int(tree.depth[node])
        count = Int(state.count[node])
        nleft = _split_into!(
            ws.scratch, state.indices, Int(state.first[node]), count, bins,
            variable, cutpoint
        )
        left_splittable =
            _has_legal_rule(bins, view(ws.scratch, 1:nleft), prior, depth + 1, ws.hist)
        right_splittable =
            _has_legal_rule(bins, view(ws.scratch, (nleft + 1):count), prior, depth + 1, ws.hist)
        l, rr = _apply_grow!(
            state, node, variable, cutpoint, ws.scratch, nleft,
            left_splittable, right_splittable, empty, empty
        )
        push!(stack, rr)
        push!(stack, l)
    end
    return state
end

# Fill `ws.candidate_*` with every option of the grow-from-root draw at
# `node` and its unnormalized log weight: first "no split" (variable 0), then
# every legal rule in increasing variable and cutpoint. Returns the number of
# options. The tests compare it with an independent enumeration.
function _gfr_candidates!(
        ws::_GFRWorkspace, state::TreeState{T}, data::BARTData{T},
        prior::TreePrior, node::Integer, r::AbstractVector{T}, weights::AbstractVector{T},
        v::Float64, tau2::Float64, prior_only::Bool
    ) where {T}
    tree = state.tree
    bins = data.bins
    depth = Int(tree.depth[node])
    count = Int(state.count[node])
    rows = _node_rows(state, node)
    _, weight_sum = _enumerate_legal!(
        ws.legal_first, ws.legal_count, ws.hist, bins, rows,
        prior, depth
    )
    split = _node_split(prior, depth, count)
    variables = empty!(ws.candidate_variable)
    cutpoints = empty!(ws.candidate_cutpoint)
    logweights = empty!(ws.candidate_logweight)
    push!(variables, 0)
    push!(cutpoints, 0)
    push!(logweights, _gfr_nosplit_logweight(split, ws.log_nosplit))
    log_split = log(split)
    weighted = !isempty(weights)
    W = 0.0
    S = 0.0
    if !prior_only
        for i in rows
            w = weighted ? Float64(weights[i]) : 1.0
            W += w
            S += w * Float64(r[i])
        end
    end
    node_term = prior_only ? 0.0 : _gfr_leaf_term(W, S, v, tau2)
    hw = ws.code_weight
    hs = ws.code_sum
    for variable in axes(bins, 2)
        legal = Int(ws.legal_count[variable])
        legal > 0 || continue
        first = Int(ws.legal_first[variable])
        rule_prior = _log_rule_prior(prior, variable, legal, weight_sum)
        if !prior_only
            # Rows with code below `first` go left at every legal cutpoint;
            # the codes `first : first + legal - 1` are binned.
            last = first + legal - 1
            fill!(view(hw, first:last), 0.0)
            fill!(view(hs, first:last), 0.0)
            W_left = 0.0
            S_left = 0.0
            for i in rows
                code = Int(bins[i, variable])
                w = weighted ? Float64(weights[i]) : 1.0
                if code < first
                    W_left += w
                    S_left += w * Float64(r[i])
                elseif code < last
                    # Codes are zero-based; bin `code` sits at `code + 1`.
                    hw[code + 1] += w
                    hs[code + 1] += w * Float64(r[i])
                end
            end
        end
        for cutpoint in first:(first + legal - 1)
            loglik = 0.0
            if !prior_only
                if cutpoint > first
                    W_left += hw[cutpoint]
                    S_left += hs[cutpoint]
                end
                loglik = _gfr_leaf_term(W_left, S_left, v, tau2) +
                    _gfr_leaf_term(W - W_left, S - S_left, v, tau2) - node_term
            end
            push!(variables, variable)
            push!(cutpoints, cutpoint)
            push!(logweights, log_split + rule_prior + loglik)
        end
    end
    return length(logweights)
end

# Draw one option of `_gfr_candidates!` in proportion to its weight. Returns
# `(variable, cutpoint)`, `(0, 0)` for "no split".
function _gfr_choose(
        rng::AbstractRNG, state::TreeState, data::BARTData, prior::TreePrior,
        node::Integer, r, weights, v::Float64, tau2::Float64, prior_only::Bool, ws::_GFRWorkspace
    )
    count = _gfr_candidates!(ws, state, data, prior, node, r, weights, v, tau2, prior_only)
    return _gfr_draw_option(rng, ws, count)
end

# Draw one of the `count` options of `ws.candidate_*` in proportion to its
# weight. Returns `(variable, cutpoint)`, `(0, 0)` for "no split".
function _gfr_draw_option(rng::AbstractRNG, ws::_GFRWorkspace, count::Int)
    logweights = ws.candidate_logweight
    top = maximum(logweights)
    total = 0.0
    for k in 1:count
        total += exp(logweights[k] - top)
    end
    target = rand(rng) * total
    cumulative = 0.0
    chosen = count
    for k in 1:count
        cumulative += exp(logweights[k] - top)
        if cumulative > target
            chosen = k
            break
        end
    end
    return (Int(ws.candidate_variable[chosen]), Int(ws.candidate_cutpoint[chosen]))
end

# ─── Grow-from-root under the other leaf models (backlog gap 11) ────────────
# Derivation: design note provenance/grow-from-root-models. The recursion is
# the one above, with the integrated likelihood L of a leaf replaced by that
# of the model's own leaf prior and likelihood, conditional on everything
# outside the tree being grown:
#
# - leaf regression on a basis (`bart_basis`, the treatment forest of
#   `bcf`): the coefficients of a leaf integrated against N(0, Sigma0), with
#   sufficient statistics G = sum w_i W_i W_i' and b = sum w_i W_i r_i;
# - a log-gamma leaf (the variance ensemble of `bart_heteroskedastic`, the
#   cloglog forest): exp(leaf) integrated against its gamma or inverse-gamma
#   prior, with two additive sufficient statistics.
#
# Every factor that is the same for "no split" and for every split of a node
# (the residual sum of squares of the basis model, the data-only factors of
# the log-gamma models) is left out, as for the constant leaf. The
# statistics are additive over rows, so the same histogram method applies:
# per variable the rows are binned once by grid code and a cutpoint's left
# statistics are prefix sums, the right ones the node's minus the left's.

using LinearAlgebra: issuccess, ldiv!

abstract type _GFRLeafKernel end

# Scratch of a kernel's sweep: the workspace of the constant leaf and, per
# grid code, the kernel's statistics (one column per code), with those of the
# node and of a cutpoint's two children.
struct _GFRKernelWorkspace
    base::_GFRWorkspace
    hist::Matrix{Float64}
    total::Vector{Float64}
    left::Vector{Float64}
    right::Vector{Float64}
end

function _GFRKernelWorkspace(data::BARTData, nstats::Integer; nosplit_penalty::Real = 1.0)
    base = _GFRWorkspace(data; nosplit_penalty = nosplit_penalty)
    ncodes = length(base.code_weight)
    return _GFRKernelWorkspace(
        base, zeros(nstats, ncodes), zeros(nstats), zeros(nstats),
        zeros(nstats)
    )
end

_gfr_base(ws::_GFRWorkspace) = ws
_gfr_base(ws::_GFRKernelWorkspace) = ws.base

# Leaf regression on a basis W (n x d) for the partial residual r, with
# precisions omega (empty: none), noise variance v and leaf prior N(0,
# Sigma0). A row adds omega_i W_i W_i' (d^2 entries, column-major) and
# omega_i W_i r_i (d entries). The log integrated likelihood of a leaf, up to
# the factors that cancel, is that of `_basis_log_marginal`:
#
#     -1/2 log det(Sigma0) - 1/2 log det(P) + 1/2 b' P^-1 b / v^2,
#     P = Sigma0^-1 + G / v.
struct _GFRBasisKernel <: _GFRLeafKernel
    W::Matrix{Float64}
    r::Vector{Float64}
    omega::Vector{Float64}
    v::Float64
    precision::Matrix{Float64}
    logdet_covariance::Float64
    P::Matrix{Float64}
    z::Vector{Float64}
end

function _GFRBasisKernel(
        W::Matrix{Float64}, r::Vector{Float64}, omega::Vector{Float64},
        v::Float64, precision::Matrix{Float64}, logdet_covariance::Float64
    )
    d = size(W, 2)
    return _GFRBasisKernel(W, r, omega, v, precision, logdet_covariance, zeros(d, d), zeros(d))
end

_gfr_nstats(k::_GFRBasisKernel) = (d = size(k.W, 2); d * d + d)

@inline function _gfr_add_row!(acc::AbstractVector{Float64}, k::_GFRBasisKernel, i::Int)
    W = k.W
    d = size(W, 2)
    wi = isempty(k.omega) ? 1.0 : k.omega[i]
    ri = k.r[i]
    @inbounds for a in 1:d
        wa = wi * W[i, a]
        acc[d * d + a] += wa * ri
        for c in 1:d
            acc[(c - 1) * d + a] += wa * W[i, c]
        end
    end
    return acc
end

function _gfr_log_ml(k::_GFRBasisKernel, s::AbstractVector{Float64})
    d = size(k.W, 2)
    v = k.v
    if d == 1
        P = k.precision[1, 1] + s[1] / v
        bv = s[2] / v
        return -0.5 * (k.logdet_covariance + log(P)) + 0.5 * bv * bv / P
    end
    P = k.P
    for c in 1:d, a in 1:d
        P[a, c] = k.precision[a, c] + s[(c - 1) * d + a] / v
    end
    factor = cholesky!(Symmetric(P); check = false)
    issuccess(factor) || throw(
        NumericalStateError(
            "the posterior precision of a leaf's coefficients is not positive definite in a " *
                "grow-from-root sweep"
        )
    )
    z = k.z
    for a in 1:d
        z[a] = s[d * d + a] / v
    end
    ldiv!(factor.L, z)
    return -0.5 * (k.logdet_covariance + logdet(factor)) + 0.5 * sum(abs2, z)
end

# A leaf theta = exp(mu) with a gamma prior of shape a and rate b (or an
# inverse-gamma prior of shape a and scale b on exp(mu), whose likelihood in
# 1 / theta has the same form), and a likelihood theta^A exp(-theta B) (in
# 1 / theta for the variance ensemble) with A = xscale * sum x_i and
# B = yscale * sum y_i over the rows of the leaf. Its log integrated
# likelihood, up to the factors that cancel, is
#
#     a log b - lgamma(a) + lgamma(a + A) - (a + A) log(b + B):
#
# the variance ensemble has x_i = 1, xscale = yscale = 1/2 and y_i the
# scaled squared residual s_i (`_variance_leaf_log_marginal`); the cloglog
# forest has x_i the indicator of a label below the last, y_i the term w_i of
# the latent representation and xscale = yscale = 1
# (`_cloglog_leaf_log_marginal`).
struct _GFRGammaKernel <: _GFRLeafKernel
    x::Vector{Float64}
    y::Vector{Float64}
    xscale::Float64
    yscale::Float64
    a::Float64
    b::Float64
    prior_term::Float64
end

_GFRGammaKernel(
    x::Vector{Float64}, y::Vector{Float64}, xscale::Float64, yscale::Float64,
    a::Float64, b::Float64
) =
    _GFRGammaKernel(x, y, xscale, yscale, a, b, a * log(b) - loggamma(a))

_gfr_nstats(::_GFRGammaKernel) = 2

@inline function _gfr_add_row!(acc::AbstractVector{Float64}, k::_GFRGammaKernel, i::Int)
    @inbounds acc[1] += k.x[i]
    @inbounds acc[2] += k.y[i]
    return acc
end

@inline function _gfr_log_ml(k::_GFRGammaKernel, s::AbstractVector{Float64})
    shape = k.a + k.xscale * s[1]
    return k.prior_term + loggamma(shape) - shape * log(k.b + k.yscale * s[2])
end

# Fill `kws.base.candidate_*` with every option of the draw at `node` and its
# unnormalized log weight, as `_gfr_candidates!` does for the constant leaf:
# "no split" first, then every legal rule in increasing variable and
# cutpoint. Returns the number of options.
function _gfr_kernel_candidates!(
        kws::_GFRKernelWorkspace, state::TreeState,
        data::BARTData, prior::TreePrior, node::Integer, kernel::_GFRLeafKernel
    )
    ws = kws.base
    bins = data.bins
    depth = Int(state.tree.depth[node])
    count = Int(state.count[node])
    rows = _node_rows(state, node)
    _, weight_sum = _enumerate_legal!(
        ws.legal_first, ws.legal_count, ws.hist, bins, rows,
        prior, depth
    )
    split = _node_split(prior, depth, count)
    variables = empty!(ws.candidate_variable)
    cutpoints = empty!(ws.candidate_cutpoint)
    logweights = empty!(ws.candidate_logweight)
    push!(variables, 0)
    push!(cutpoints, 0)
    push!(logweights, _gfr_nosplit_logweight(split, ws.log_nosplit))
    log_split = log(split)
    total = fill!(kws.total, 0.0)
    for i in rows
        _gfr_add_row!(total, kernel, Int(i))
    end
    node_term = _gfr_log_ml(kernel, total)
    hist = kws.hist
    left = kws.left
    right = kws.right
    for variable in axes(bins, 2)
        legal = Int(ws.legal_count[variable])
        legal > 0 || continue
        first = Int(ws.legal_first[variable])
        rule_prior = _log_rule_prior(prior, variable, legal, weight_sum)
        # Rows with code below `first` go left at every legal cutpoint; the
        # codes `first : first + legal - 1` are binned (bin `code` at column
        # `code + 1`).
        last = first + legal - 1
        fill!(view(hist, :, first:last), 0.0)
        fill!(left, 0.0)
        for i in rows
            code = Int(bins[i, variable])
            if code < first
                _gfr_add_row!(left, kernel, Int(i))
            elseif code < last
                _gfr_add_row!(view(hist, :, code + 1), kernel, Int(i))
            end
        end
        for cutpoint in first:last
            if cutpoint > first
                for k in eachindex(left)
                    left[k] += hist[k, cutpoint]
                end
            end
            for k in eachindex(right)
                right[k] = total[k] - left[k]
            end
            loglik = _gfr_log_ml(kernel, left) + _gfr_log_ml(kernel, right) - node_term
            push!(variables, variable)
            push!(cutpoints, cutpoint)
            push!(logweights, log_split + rule_prior + loglik)
        end
    end
    return length(logweights)
end

function _gfr_choose(
        rng::AbstractRNG, state::TreeState, data::BARTData, prior::TreePrior,
        node::Integer, kernel::_GFRLeafKernel, kws::_GFRKernelWorkspace
    )
    count = _gfr_kernel_candidates!(kws, state, data, prior, node, kernel)
    return _gfr_draw_option(rng, kws.base, count)
end

# One tree of a model's grow-from-root sweep: the subsample of predictors (if
# any), the tree grown under `prior` (or its restriction) with `kernel`, its
# state rebuilt under `prior` and its leaf statistics those of
# `zero_residual`, as the model's grow and prune steps keep them.
function _gfr_model_tree(
        rng::AbstractRNG, data::BARTData{Float64}, prior::TreePrior,
        kernel::_GFRLeafKernel, kws::_GFRKernelWorkspace, subsample::Union{Nothing, Int},
        zero_residual::Vector{Float64}
    )
    grown = _gfr_tree_prior(
        rng, prior, subsample, size(data.bins, 2),
        kws.base.subsample_weights
    )
    state = _gfr_restate(_gfr_grow(rng, data, grown, kernel, kws), data, grown, prior)
    refresh_leaf_stats!(state, zero_residual)
    return state
end
