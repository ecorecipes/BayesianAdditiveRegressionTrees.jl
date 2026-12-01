# Grow-from-root sweeps of the package's own sampler (roadmap M7), and the
# warm start of the exact MCMC chain from them.
#
# Written for this package from He and Hahn (2023), "Stochastic tree
# ensembles for regularized nonlinear regression", J. Amer. Statist. Assoc.
# 118, 551-570 (the XBART algorithm; arXiv:2002.03375), and from the
# package's own tree prior (lab/reviews/bart-review/AGENTS.md, "Tree prior,
# rule measure and legal support"). Not ported from any engine: StochTree's
# grow-from-root sampler is ported separately, as the compatibility profile
# in src/compat/stochtree/gfr.jl, and differs from this one in the rule
# measure and the candidate cutpoints (divergence `gfr_cutpoint_mass` of
# that profile). Provenance: lab/wiki/provenance/native-grow-from-root.md.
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
```
"""
function grow_from_root!(sampler::BARTSampler, nsweeps::Integer = 1)
    nsweeps >= 0 || throw(ArgumentError("nsweeps must be nonnegative, got $nsweeps"))
    prior = sampler.prior
    prior.grid && throw(NotImplementedError("constraint_policy of grow_from_root!",
        repr(prior.constraint_policy), ":local_legal_rule_prior"))
    # The warm start is derived for a fixed leaf variance; a sampled one would
    # need its own derivation (lab/wiki/provenance/sampled-leaf-variance.md).
    _samples_leaf_variance(sampler.model) && throw(NotImplementedError(
        "sample_leaf_scale with grow_from_root!",
        "an InverseGammaLeafScale leaf prior", "a fixed leaf scale (sample_leaf_scale = false)"))
    workspace = _GFRWorkspace(sampler.data)
    for _ in 1:nsweeps
        _gfr_sweep!(sampler, workspace)
    end
    return sampler
end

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
end

function _GFRWorkspace(data::BARTData)
    n, p = size(data.bins)
    ncodes = maximum(length, data.cutpoints; init = 0) + 1
    return _GFRWorkspace(zeros(Int32, p), zeros(Int32, p), _histogram_scratch(data),
        zeros(ncodes), zeros(ncodes), Int32[], Int32[], Float64[], Int32[],
        Vector{Int32}(undef, n))
end

# The terms of the log integrated likelihood of a leaf that do not cancel
# between "split" and "no split" at one node: weight total W and weighted sum
# S, noise variance v and leaf variance tau2 (leaf_log_marginal with the
# centred sum of squares and the Jacobian removed; they are the same for the
# node and for its two children together).
@inline _gfr_leaf_term(W::Float64, S::Float64, v::Float64, tau2::Float64) =
    -log1p(W * tau2 / v) / 2 + tau2 * S * S / (2 * v * (v + W * tau2))

function _gfr_sweep!(sampler::BARTSampler{T}, workspace::_GFRWorkspace) where {T}
    _draw_latents!(sampler)
    r = sampler.residual
    v = sampler.sigma2
    tau2 = sampler.tau2
    rng = sampler.rng
    weights = sampler.workspace.weights
    for j in eachindex(sampler.trees)
        _restore_fit!(r, sampler.trees[j], weights)
        state = _gfr_tree(rng, sampler.data, sampler.prior, r, weights, Float64(v),
            Float64(tau2), sampler.prior_only, workspace)
        refresh_leaf_stats!(state, r, weights)
        _draw_leaves!(rng, r, state, v, tau2, sampler.prior_only)
        sampler.trees[j] = state
    end
    _draw_sigma2!(sampler)
    proposal_workspace = sampler.workspace
    _update_split_state!(rng, sampler.split, sampler.trees, sampler.data.bins, sampler.prior,
        proposal_workspace.legal_first, proposal_workspace.legal_count, proposal_workspace.hist)
    sampler.nsweeps += 1
    sampler.sweeps_since_check += 1
    if sampler.check_every > 0 && sampler.sweeps_since_check >= sampler.check_every
        _check_residual!(sampler, true)
    end
    return sampler
end

# Grow one tree from the root for the residual `r` and return its state. The
# leaf statistics are not filled in.
function _gfr_tree(rng::AbstractRNG, data::BARTData{T}, prior::TreePrior, r::Vector{T},
    weights::Vector{T}, v::Float64, tau2::Float64, prior_only::Bool,
    ws::_GFRWorkspace) where {T}
    state = TreeState(data, prior)
    tree = state.tree
    bins = data.bins
    empty = _empty_leaf_stats(T)
    stack = empty!(ws.stack)
    push!(stack, ROOT_NODE)
    while !isempty(stack)
        node = pop!(stack)
        state.splittable[node] || continue
        variable, cutpoint = _gfr_choose(rng, state, data, prior, node, r, weights, v, tau2,
            prior_only, ws)
        variable == 0 && continue
        depth = Int(tree.depth[node])
        count = Int(state.count[node])
        nleft = _split_into!(ws.scratch, state.indices, Int(state.first[node]), count, bins,
            variable, cutpoint)
        left_splittable =
            _has_legal_rule(bins, view(ws.scratch, 1:nleft), prior, depth + 1, ws.hist)
        right_splittable =
            _has_legal_rule(bins, view(ws.scratch, nleft+1:count), prior, depth + 1, ws.hist)
        l, rr = _apply_grow!(state, node, variable, cutpoint, ws.scratch, nleft,
            left_splittable, right_splittable, empty, empty)
        push!(stack, rr)
        push!(stack, l)
    end
    return state
end

# Fill `ws.candidate_*` with every option of the grow-from-root draw at
# `node` and its unnormalized log weight: first "no split" (variable 0), then
# every legal rule in increasing variable and cutpoint. Returns the number of
# options. The tests compare it with an independent enumeration.
function _gfr_candidates!(ws::_GFRWorkspace, state::TreeState{T}, data::BARTData{T},
    prior::TreePrior, node::Integer, r::AbstractVector{T}, weights::AbstractVector{T},
    v::Float64, tau2::Float64, prior_only::Bool) where {T}
    tree = state.tree
    bins = data.bins
    depth = Int(tree.depth[node])
    count = Int(state.count[node])
    rows = _node_rows(state, node)
    _, weight_sum = _enumerate_legal!(ws.legal_first, ws.legal_count, ws.hist, bins, rows,
        prior, depth)
    split = _node_split(prior, depth, count)
    variables = empty!(ws.candidate_variable)
    cutpoints = empty!(ws.candidate_cutpoint)
    logweights = empty!(ws.candidate_logweight)
    push!(variables, 0)
    push!(cutpoints, 0)
    push!(logweights, log1p(-split))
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
                    hw[code+1] += w
                    hs[code+1] += w * Float64(r[i])
                end
            end
        end
        for cutpoint in first:first+legal-1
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
function _gfr_choose(rng::AbstractRNG, state::TreeState, data::BARTData, prior::TreePrior,
    node::Integer, r, weights, v::Float64, tau2::Float64, prior_only::Bool, ws::_GFRWorkspace)
    count = _gfr_candidates!(ws, state, data, prior, node, r, weights, v, tau2, prior_only)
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
