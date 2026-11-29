# The Gaussian sampler of the categorical-subset model with varying
# coefficients (milestone M9).
#
# Written from lab/wiki/specs/flexbart.md, sections "Varying coefficients"
# and "Gaussian sampler", and Deshpande (2025), appendix B. On the internal
# scale
#
#     y~_i = sum_r z~_ir beta~_r(x_i) + sigma eps_i,   beta~_r = sum of M_r trees,
#
# with z~_0 = 1 (the intercept ensemble). A leaf of a tree of ensemble r has
# the prior N(mu0_r, tau_r^2); with rho_i the partial residual of the tree,
#
#     P = tau^-2 + sigma^-2 sum z_i^2,   Theta = tau^-2 mu0 + sigma^-2 sum z_i rho_i,
#     mu | . ~ N(Theta / P, 1 / P),
#     log integrated likelihood = -log tau - mu0^2 / (2 tau^2) - log(P) / 2 + Theta^2 / (2 P)
#
# up to terms that do not depend on the partition. One iteration updates
# every tree of every ensemble in order (one grow-or-prune Metropolis-Hastings
# step on the structure with the leaves integrated out, then every leaf from
# its conditional), then sigma^2 from its inverse-gamma conditional.
#
# The move: with G the leaves that have a rule and C the nodes whose two
# children are leaves, grow with probability 1/2 when both are non-empty
# (1 when C is empty, 0 when G is empty); a leaf uniform in G and a rule from
# the prior; prune a node uniform in C. The ratio for a grow of leaf u into
# l, r is
#
#     L(l) L(r) / L(u) * p_u (1 - p_l)(1 - p_r) / (1 - p_u)
#         * [q_prune(T') / |C(T')|] / [q_grow(T) / |G(T)|],
#
# the rule's prior density cancelling against its proposal density; prune is
# the reciprocal. The provenance record is
# lab/wiki/provenance/flex-subset-rules.md.

mutable struct _FlexEnsemble
    const prior::_FlexRulePrior
    const z::Vector{Float64}
    const tau::Float64
    const mu0::Float64
    const trees::Vector{_FlexTree}
    const leafof::Vector{Vector{Int32}}
end

mutable struct _FlexSampler{R<:AbstractRNG}
    const rng::R
    const codes::Matrix{Int32}
    const y::Vector{Float64}
    const residual::Vector{Float64}
    const ensembles::Vector{_FlexEnsemble}
    sigma2::Float64
    const nu::Float64
    const lambda::Float64
    const fixed_sigma::Bool
    const ctx::_FlexContext
    # Per-node scratch (indexed by node id).
    s1::Vector{Float64}
    s2::Vector{Float64}
    # proposed and accepted grows and prunes
    const counts::Vector{Int}
    # Node lists and the previous leaf values, reused.
    const leaves::Vector{Int32}
    const growable::Vector{Int32}
    const cherries::Vector{Int32}
    old::Vector{Float64}
end

function _FlexSampler(rng::AbstractRNG, codes::Matrix{Int32}, y::Vector{Float64},
    ensembles::Vector{_FlexEnsemble}, sigma2::Float64, nu::Float64, lambda::Float64;
    fixed_sigma::Bool = false)
    n = length(y)
    residual = copy(y)
    for ens in ensembles, (t, tree) in enumerate(ens.trees)
        leafof = ens.leafof[t]
        resize!(leafof, n)
        for i in 1:n
            leaf = _flex_leaf(tree, codes, i, ens.prior.numeric)
            leafof[i] = leaf
            residual[i] -= ens.z[i] * tree.value[leaf]
        end
    end
    p = size(codes, 2)
    return _FlexSampler(rng, codes, y, residual, ensembles, sigma2, nu, lambda, fixed_sigma,
        _FlexContext(p), Float64[], Float64[], zeros(Int, 4), Int32[], Int32[], Int32[],
        Float64[])
end

function _flex_ensemble(prior::_FlexRulePrior, z::Vector{Float64}, ntrees::Integer,
    tau::Float64, mu0::Float64)
    return _FlexEnsemble(prior, z, tau, mu0, [_FlexTree() for _ in 1:ntrees],
        [Int32[] for _ in 1:ntrees])
end

@inline function _flex_log_marginal(s1::Float64, s2::Float64, sigma2::Float64, tau::Float64,
    mu0::Float64)
    P = 1 / tau^2 + s2 / sigma2
    Theta = mu0 / tau^2 + s1 / sigma2
    return -log(tau) - mu0^2 / (2 * tau^2) - log(P) / 2 + Theta^2 / (2 * P)
end

function _flex_count_growable(s::_FlexSampler, ens::_FlexEnsemble, tree::_FlexTree,
    leaves::Vector{Int32})
    out = s.growable
    empty!(out)
    for leaf in leaves
        _flex_split_probability(s.ctx, tree, leaf, ens.prior) > 0 && push!(out, leaf)
    end
    return out
end

# Sufficient statistics of the rows of `node` under the partial residual,
# split by the rule at `node` when `split` (both children's statistics).
function _flex_rows_stats(s::_FlexSampler, ens::_FlexEnsemble, t::Int, node::Integer)
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    z = ens.z
    l1 = l2 = r1 = r2 = 0.0
    numeric = ens.prior.numeric
    for i in eachindex(leafof)
        leafof[i] == node || continue
        rho = s.residual[i] + z[i] * tree.value[node]
        if _flex_goes_left(tree, node, s.codes, i, numeric)
            l1 += z[i] * rho
            l2 += z[i]^2
        else
            r1 += z[i] * rho
            r2 += z[i]^2
        end
    end
    return l1, l2, r1, r2
end

# One grow-or-prune step of tree t of ensemble `ens`. Leaf values of the
# tree are those of the current state; the partial residual is formed on the
# fly. Returns (:grow or :prune or :none, accepted).
function _flex_structure_step!(s::_FlexSampler, ens::_FlexEnsemble, t::Int)
    rng = s.rng
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    prior = ens.prior
    leaves = _flex_leaves!(s.leaves, tree)
    growable = _flex_count_growable(s, ens, tree, leaves)
    cherries = _flex_cherries!(s.cherries, tree)
    nG, nC = length(growable), length(cherries)
    nG == 0 && nC == 0 && return (:none, false)
    grow = nC == 0 ? true : nG == 0 ? false : rand(rng) < 0.5
    sigma2, tau, mu0 = s.sigma2, ens.tau, ens.mu0
    if grow
        u = growable[rand(rng, 1:nG)]
        p_u = _flex_split_probability(s.ctx, tree, u, prior)
        v, c, sub, A = _flex_draw_rule(rng, s.ctx, prior)
        value_u = tree.value[u]
        sibling_leaf = u != 1 && _flex_isleaf(tree,
            tree.left[tree.parent[u]] == u ? tree.right[tree.parent[u]] : tree.left[tree.parent[u]])
        l, r = _flex_grow!(tree, u, v, c, sub, A)
        # Children inherit the parent's value so that the partial residual
        # is unchanged while the statistics are gathered.
        tree.value[l] = value_u
        tree.value[r] = value_u
        p_l = _flex_split_probability(s.ctx, tree, l, prior)
        p_r = _flex_split_probability(s.ctx, tree, r, prior)
        l1, l2, r1, r2 = _flex_rows_stats_parent(s, ens, t, u)
        nG_new = nG - 1 + (p_l > 0) + (p_r > 0)
        nC_new = nC + 1 - (sibling_leaf ? 1 : 0)
        q_rev = (nG_new > 0 ? 0.5 : 1.0) / nC_new
        q_fwd = (nC > 0 ? 0.5 : 1.0) / nG
        log_ratio = _flex_log_marginal(l1, l2, sigma2, tau, mu0) +
                    _flex_log_marginal(r1, r2, sigma2, tau, mu0) -
                    _flex_log_marginal(l1 + r1, l2 + r2, sigma2, tau, mu0) +
                    log(p_u) + log1p(-p_l) + log1p(-p_r) - log1p(-p_u) + log(q_rev) - log(q_fwd)
        s.counts[1] += 1
        if log(rand(rng)) < log_ratio
            s.counts[2] += 1
            numeric = prior.numeric
            for i in eachindex(leafof)
                leafof[i] == u || continue
                leafof[i] = _flex_goes_left(tree, u, s.codes, i, numeric) ? l : r
            end
            return (:grow, true)
        end
        _flex_prune!(tree, u)
        tree.value[u] = value_u
        return (:grow, false)
    else
        u = cherries[rand(rng, 1:nC)]
        l, r = tree.left[u], tree.right[u]
        p_u = _flex_split_probability(s.ctx, tree, u, prior)
        p_l = _flex_split_probability(s.ctx, tree, l, prior)
        p_r = _flex_split_probability(s.ctx, tree, r, prior)
        l1, l2, r1, r2 = _flex_children_stats(s, ens, t, l, r)
        sibling_leaf = u != 1 && _flex_isleaf(tree,
            tree.left[tree.parent[u]] == u ? tree.right[tree.parent[u]] : tree.left[tree.parent[u]])
        nG_new = nG - (p_l > 0) - (p_r > 0) + 1
        nC_new = nC - 1 + (sibling_leaf ? 1 : 0)
        q_rev = (nC_new > 0 ? 0.5 : 1.0) / nG_new
        q_fwd = (nG > 0 ? 0.5 : 1.0) / nC
        log_ratio = _flex_log_marginal(l1 + r1, l2 + r2, sigma2, tau, mu0) -
                    _flex_log_marginal(l1, l2, sigma2, tau, mu0) -
                    _flex_log_marginal(r1, r2, sigma2, tau, mu0) +
                    log1p(-p_u) - log(p_u) - log1p(-p_l) - log1p(-p_r) + log(q_rev) - log(q_fwd)
        s.counts[3] += 1
        if log(rand(rng)) < log_ratio
            s.counts[4] += 1
            # The pruned node's rows take the value of the left child until
            # the leaves are redrawn; the residual is restored first.
            z = ens.z
            for i in eachindex(leafof)
                (leafof[i] == l || leafof[i] == r) || continue
                s.residual[i] += z[i] * tree.value[leafof[i]]
                leafof[i] = u
            end
            _flex_prune!(tree, u)
            tree.value[u] = 0.0
            return (:prune, true)
        end
        return (:prune, false)
    end
end

# Statistics of the rows of leaf u (whose children l, r were just created
# and carry u's value) split by u's new rule.
function _flex_rows_stats_parent(s::_FlexSampler, ens::_FlexEnsemble, t::Int, u::Integer)
    return _flex_rows_stats(s, ens, t, u)
end

# Statistics of the rows of two sibling leaves.
function _flex_children_stats(s::_FlexSampler, ens::_FlexEnsemble, t::Int, l::Integer,
    r::Integer)
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    z = ens.z
    l1 = l2 = r1 = r2 = 0.0
    for i in eachindex(leafof)
        leaf = leafof[i]
        (leaf == l || leaf == r) || continue
        rho = s.residual[i] + z[i] * tree.value[leaf]
        if leaf == l
            l1 += z[i] * rho
            l2 += z[i]^2
        else
            r1 += z[i] * rho
            r2 += z[i]^2
        end
    end
    return l1, l2, r1, r2
end

# Draw every leaf of tree t from its conditional and update the residual.
function _flex_draw_leaves!(s::_FlexSampler, ens::_FlexEnsemble, t::Int)
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    z = ens.z
    m = length(tree.parent)
    length(s.s1) < m && (resize!(s.s1, m); resize!(s.s2, m))
    fill!(view(s.s1, 1:m), 0.0)
    fill!(view(s.s2, 1:m), 0.0)
    for i in eachindex(leafof)
        leaf = leafof[i]
        rho = s.residual[i] + z[i] * tree.value[leaf]
        s.s1[leaf] += z[i] * rho
        s.s2[leaf] += z[i]^2
    end
    length(s.old) < m && resize!(s.old, m)
    old = s.old
    copyto!(old, 1, tree.value, 1, m)
    for leaf in _flex_leaves!(s.leaves, tree)
        P = 1 / ens.tau^2 + s.s2[leaf] / s.sigma2
        Theta = ens.mu0 / ens.tau^2 + s.s1[leaf] / s.sigma2
        tree.value[leaf] = Theta / P + randn(s.rng) / sqrt(P)
    end
    for i in eachindex(leafof)
        leaf = leafof[i]
        s.residual[i] += z[i] * (old[leaf] - tree.value[leaf])
    end
    return nothing
end

# One iteration: every tree of every ensemble, then sigma^2.
function _flex_iterate!(s::_FlexSampler)
    for ens in s.ensembles
        for t in eachindex(ens.trees)
            _flex_structure_step!(s, ens, t)
            _flex_draw_leaves!(s, ens, t)
        end
    end
    if !s.fixed_sigma
        rss = sum(abs2, s.residual)
        s.sigma2 = draw_noise_variance(s.rng, s.nu, s.lambda, length(s.y), rss)
    end
    return s
end

# The value of ensemble r's sum of trees at every row of `codes`.
function _flex_ensemble_values(ens::_FlexEnsemble, trees::Vector{_FlexTree},
    codes::AbstractMatrix{Int32})
    n = size(codes, 1)
    out = zeros(n)
    for tree in trees
        for i in 1:n
            out[i] += tree.value[_flex_leaf(tree, codes, i, ens.prior.numeric)]
        end
    end
    return out
end
