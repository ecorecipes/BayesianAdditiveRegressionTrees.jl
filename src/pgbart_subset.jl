# Particle Gibbs with subset split rules for categorical predictors (backlog
# gap 10, item 3: PyMC-BART's `SubsetSplitRule`), selected in
# `bart_particle_gibbs` by `categorical` or a table `X`.
#
# Clean room. The sampler is the conditional sequential Monte Carlo of
# src/pgbart.jl (Lakshminarayanan, Roy and Teh 2015; Andrieu, Doucet and
# Holenstein 2010), written from those papers, with the trees and the rule
# prior of the package's categorical-subset model (src/flex/rules.jl, written
# from the approved specification design note specs/flexbart and Deshpande
# 2025). No PyMC-BART, bartrs or flexBART source was read; PyMC-BART is
# reimplemented from its paper (Quiroga et al. 2022, arXiv:2206.03619), which
# names subset rules for categorical predictors without stating their prior.
# The provenance record is design note provenance/particle-gibbs-subset-rules.
#
# The model. `mu = sum_j g(X; T_j, M_j)`, each `T_j` from the rule prior
# `_FlexRulePrior` (a node at depth d is internal with probability
# alpha (1 + d)^(-beta) when some predictor has a rule there, and terminal
# otherwise; the variable uniform over the predictors with a rule; a numeric
# cutpoint uniform inside the interval its ancestors leave; a categorical
# rule a uniformly chosen proper split of the levels its ancestors leave, or
# a cut of a network predictor's level graph), leaf values independently
# N(0, leaf_sd^2), likelihood `exp(loglik(mu))`.
#
# The rule prior depends on the ancestors' rules only, not on the rows, so
# the CSMC is that of src/pgbart.jl with this prior as the proposal of the
# growth decisions: a node's split decision and rule are drawn from the prior
# and cancel in the weights, which are the likelihood ratio times the leaf
# values' prior-to-proposal ratios exactly as there. The reference particle
# replays the current tree in first-in first-out order. A replayed rule is in
# the prior's support at its node (the ancestors are the same, so is the set
# of available levels recorded with the rule), and the replay needs no ratio
# because nothing is proposed. Since the rules ignore the rows, a node may
# receive no training row: its value then does not enter the likelihood, and
# its proposal is the prior (no likelihood evaluation), a choice that depends
# on the particle's history only and so keeps the weights exact.

# A particle: a tree, its queue of undecided nodes, and the training rows of
# every node (`order[first[u]:first[u] + count[u] - 1]` for node u).
mutable struct _PGSubsetParticle
    tree::_FlexTree
    queue::Vector{Int32}
    head::Int
    order::Vector{Int32}
    first::Vector{Int32}
    count::Vector{Int32}
    g::Vector{Float64}
    loglik::Float64
    lq::Vector{Float64}
end

_pg_active(p::_PGSubsetParticle) = p.head <= length(p.queue)

@inline _pgs_rows(p::_PGSubsetParticle, node::Integer) =
    view(p.order, Int(p.first[node]):(Int(p.first[node]) + Int(p.count[node]) - 1))

function _pgs_copy_tree!(dst::_FlexTree, src::_FlexTree)
    copy!(dst.parent, src.parent)
    copy!(dst.left, src.left)
    copy!(dst.right, src.right)
    copy!(dst.var, src.var)
    copy!(dst.cut, src.cut)
    copy!(dst.subset, src.subset)
    copy!(dst.avail, src.avail)
    copy!(dst.depth, src.depth)
    copy!(dst.value, src.value)
    copy!(dst.used, src.used)
    copy!(dst.free, src.free)
    return dst
end

function _pgs_copy_particle!(dst::_PGSubsetParticle, src::_PGSubsetParticle)
    _pgs_copy_tree!(dst.tree, src.tree)
    copy!(dst.queue, src.queue)
    dst.head = src.head
    copyto!(dst.order, src.order)
    copy!(dst.first, src.first)
    copy!(dst.count, src.count)
    copyto!(dst.g, src.g)
    dst.loglik = src.loglik
    copy!(dst.lq, src.lq)
    return dst
end

# The sampler: the fields that `_pg_loglik!`, `_pg_loglik_at!` and
# `_pg_value_proposal` (src/pgbart.jl) read have the names of the
# `ParticleGibbsSampler` fields, and one output.
mutable struct _PGSubsetSampler{R <: AbstractRNG}
    const ensemble::_PGSubsetEnsemble
    loglik::Any
    const nparticles::Int
    batch::Int
    const leaf_refresh::Symbol
    const leaf_proposal::Symbol
    const noutputs::Int
    const trees::Vector{_FlexTree}
    # n x ntrees: the value of each tree at each training row.
    const fits::Matrix{Float64}
    const mu::Vector{Float64}
    offset::Int
    loglik_value::Float64
    const rng::R
    const seed::Union{Nothing, UInt64}
    cursor::Int
    nsteps::Int
    nupdates::Int
    nkept::Int
    nevaluations::Int
    # Workspace.
    const particles::Vector{_PGSubsetParticle}
    const spare::Vector{_PGSubsetParticle}
    const base::Vector{Float64}
    const work::Vector{Float64}
    const zero_g::Vector{Float64}
    const logw::Vector{Float64}
    const ancestors::Vector{Int}
    const refnode::Vector{Int32}
    const ctx::_FlexContext
    const scratch::Vector{Int32}
end

# The keywords of the cutpoint prior that the subset rule prior does not
# have; `nothing` (not requested) is accepted.
const _PGS_CUTPOINT_ONLY = (
    :max_depth, :min_leaf_n, :variable_weights, :feature_names,
    :trees,
)

# The ensemble of a fit with subset split rules from the predictors `X` and
# the keywords of `bart_particle_gibbs`, and the keywords left for the
# sampler.
function _pgs_ensemble(
        X; categorical = nothing, ordered = nothing,
        missing_level::Bool = false, adjacency = nothing, graph_cut::Symbol = :uniform_edge,
        nest_variables::Bool = false, nest_option::Integer = 3, nest_levels::Bool = false,
        ntrees = 50, leaf_sd = nothing, alpha = 0.95, beta = 2.0, cutpoints = nothing,
        nparticles = 10, leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian,
        noutputs = 1, separate_trees = false, kwargs...
    )
    for (key, value) in kwargs
        if key in _PGS_CUTPOINT_ONLY
            (value === nothing && key !== :min_leaf_n) && continue
            throw(
                ArgumentError(
                    "$key = $(repr(value)) is an option of the cutpoint rule prior; with subset " *
                        "split rules (categorical, or a table X) the tree prior is the rule prior " *
                        "of bart_flex, which has no $key" *
                        (
                        key === :max_depth ? " (beta limits the depth)" :
                            key === :min_leaf_n ? " (its rules do not depend on the rows)" : ""
                    )
                )
            )
        end
        throw(
            ArgumentError(
                "bart_particle_gibbs with subset split rules has no keyword " *
                    "$key (got $key = $(repr(value)))"
            )
        )
    end
    noutputs == 1 || throw(
        NotImplementedError(
            "noutputs with subset split rules",
            repr(noutputs), "1 (several outputs are implemented for cutpoint rules)"
        )
    )
    separate_trees === false || throw(
        NotImplementedError(
            "separate_trees with subset split rules", repr(separate_trees),
            "false (several outputs are implemented for cutpoint rules)"
        )
    )
    leaf_sd === nothing && throw(
        ArgumentError(
            "leaf_sd, the prior standard deviation of a leaf value on the scale of the " *
                "sum of trees, must be supplied; there is no response from which to set it"
        )
    )
    sd = _check_positive("leaf_sd", leaf_sd)
    m = _check_integer("ntrees", ntrees; min = 1)
    names, columns = _flex_columns(X, "X")
    isempty(columns) && throw(ArgumentError("X must have at least one column"))
    n = length(columns[1])
    for (name, column) in zip(names, columns)
        length(column) == n || throw(
            ArgumentError(
                "column $name of X has " *
                    "$(length(column)) rows, but column $(names[1]) has $n"
            )
        )
    end
    n >= 1 || throw(ArgumentError("X must have at least one row"))
    layout = _flex_layout(
        names, columns, _name_list("categorical", categorical),
        _ordered_spec(ordered), missing_level, cutpoints, adjacency
    )
    codes = _flex_encode(layout, X, "X")
    if nest_variables || nest_levels
        append!(layout.nesting, _flex_detect_nesting(layout, codes))
        isempty(layout.nesting) && throw(
            ArgumentError(
                "nest_variables or nest_levels " *
                    "was requested, but no categorical predictor is nested in another in the " *
                    "training rows"
            )
        )
    end
    prior = _FlexRulePrior(
        layout, collect(1:length(names)); alpha = alpha, beta = beta,
        graph_cut = graph_cut, nest_v = nest_variables, nest_option = nest_option,
        nest_c = nest_levels
    )
    options = (
        nparticles = nparticles, leaf_refresh = leaf_refresh,
        leaf_proposal = leaf_proposal,
    )
    return _PGSubsetEnsemble(prior, codes, m, Float64(sd)), options
end

function _pgs_sampler(
        ens::_PGSubsetEnsemble, loglik; nparticles = 10, batch = nothing,
        leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian, seed = nothing,
        rng = nothing
    )
    N = _check_integer("nparticles", nparticles; min = 2)
    M = ens.ntrees
    b = batch === nothing ? M : _check_integer("batch", batch; min = 1)
    b <= M || throw(
        ArgumentError(
            "batch must be at most the number of trees, $M, got $(repr(batch))"
        )
    )
    leaf_refresh isa Symbol && leaf_refresh in _PG_LEAF_REFRESH || throw(
        ArgumentError(
            "leaf_refresh must be one of $(join(repr.(_PG_LEAF_REFRESH), ", ")), got " *
                "$(repr(leaf_refresh))"
        )
    )
    leaf_proposal isa Symbol && leaf_proposal in _PG_LEAF_PROPOSAL || throw(
        ArgumentError(
            "leaf_proposal must be one of $(join(repr.(_PG_LEAF_PROPOSAL), ", ")), got " *
                "$(repr(leaf_proposal))"
        )
    )
    stream, realized = _resolve_stream(seed, rng, 1)
    n, p = size(ens.codes)
    newparticle() = _PGSubsetParticle(
        _FlexTree(), Int32[], 1, Int32.(1:n), Int32[1],
        Int32[n], zeros(n), 0.0, zeros(1)
    )
    s = _PGSubsetSampler(
        ens, loglik, N, b, leaf_refresh, leaf_proposal, 1,
        [_FlexTree() for _ in 1:M], zeros(n, M), zeros(n), 0, NaN, stream, realized, 1, 0,
        0, 0, 0, [newparticle() for _ in 1:N], [newparticle() for _ in 1:N], zeros(n),
        zeros(n), zeros(n), zeros(N), zeros(Int, N), zeros(Int32, 1), _FlexContext(p),
        Vector{Int32}(undef, n)
    )
    s.loglik_value = _pg_loglik!(s, s.mu)
    return s
end

function _pg_advance!(s::_PGSubsetSampler, nsteps)
    count = _check_integer("nsteps", nsteps; min = 0)
    for _ in 1:count
        _pgs_step!(s, s.rng)
    end
    return s
end
_pg_forest_type(::_PGSubsetSampler) = Vector{_FlexTree}
_pg_saved_forest(s::_PGSubsetSampler) = [copy(tree) for tree in s.trees]

# One step: `batch` trees in cyclic order, then the sum of trees recomputed
# from the per-tree values.
function _pgs_step!(s::_PGSubsetSampler, rng::AbstractRNG)
    M = length(s.trees)
    for _ in 1:s.batch
        j = s.cursor
        _pgs_update_tree!(s, rng, j)
        s.cursor = j == M ? 1 : j + 1
    end
    fill!(s.mu, 0.0)
    for j in 1:M, i in eachindex(s.mu)
        s.mu[i] += s.fits[i, j]
    end
    s.loglik_value = _pg_loglik!(s, s.mu)
    s.nsteps += 1
    return s
end

# Start a particle at the root, every row there, with value `v` whose log
# prior - log proposal is `lq`.
function _pgs_reset!(
        s::_PGSubsetSampler, particle::_PGSubsetParticle, v::Float64,
        lq::Float64
    )
    t = particle.tree
    for a in (t.parent, t.left, t.right, t.var, t.cut, t.depth)
        resize!(a, 1)
        a[1] = 0
    end
    resize!(t.subset, 1)
    t.subset[1] = 0
    resize!(t.avail, 1)
    t.avail[1] = 0
    resize!(t.value, 1)
    t.value[1] = v
    resize!(t.used, 1)
    t.used[1] = true
    empty!(t.free)
    empty!(particle.queue)
    push!(particle.queue, Int32(1))
    particle.head = 1
    n = length(particle.g)
    for i in 1:n
        particle.order[i] = i
    end
    resize!(particle.first, 1)
    resize!(particle.count, 1)
    particle.first[1] = 1
    particle.count[1] = n
    fill!(particle.g, v)
    resize!(particle.lq, 1)
    particle.lq[1] = lq
    particle.loglik = _pg_loglik_at!(s, particle.g)
    return particle
end

# Split leaf `node` with a rule; the children hold the parent's value (so `g`
# and the likelihood are unchanged), their rows are partitioned (left rows
# first, in their order) and they join the queue.
function _pgs_split!(
        s::_PGSubsetSampler, particle::_PGSubsetParticle, node::Int32,
        var::Integer, cut::Integer, subset::UInt64, avail::UInt64
    )
    t = particle.tree
    v0 = t.value[node]
    l, r = _flex_grow!(t, node, var, cut, subset, avail)
    t.value[l] = v0
    t.value[r] = v0
    cap = length(t.parent)
    length(particle.first) < cap && resize!(particle.first, cap)
    length(particle.count) < cap && resize!(particle.count, cap)
    length(particle.lq) < cap && resize!(particle.lq, cap)
    f = Int(particle.first[node])
    c = Int(particle.count[node])
    order = particle.order
    scratch = s.scratch
    codes = s.ensemble.codes
    numeric = s.ensemble.prior.numeric
    nl = 0
    for k in f:(f + c - 1)
        i = order[k]
        if _flex_goes_left(t, node, codes, i, numeric)
            nl += 1
            scratch[nl] = i
        end
    end
    nr = nl
    for k in f:(f + c - 1)
        i = order[k]
        if !_flex_goes_left(t, node, codes, i, numeric)
            nr += 1
            scratch[nr] = i
        end
    end
    copyto!(order, f, scratch, 1, c)
    particle.first[l] = f
    particle.count[l] = nl
    particle.first[r] = f + nl
    particle.count[r] = c - nl
    push!(particle.queue, l)
    push!(particle.queue, r)
    return (l, r)
end

# The proposal of a new node's value: that of src/pgbart.jl, or the prior for
# a node without training rows.
function _pgs_proposal(
        s::_PGSubsetSampler, particle::_PGSubsetParticle, node::Int32,
        v0::Float64, l0::Float64
    )
    particle.count[node] == 0 && return (0.0, s.ensemble.leaf_sd)
    return _pg_value_proposal(s, particle.g, _pgs_rows(particle, node), v0, l0)
end

function _pgs_set_value!(particle::_PGSubsetParticle, node::Int32, v::Float64)
    particle.tree.value[node] = v
    g = particle.g
    for i in _pgs_rows(particle, node)
        g[i] = v
    end
    return particle
end

# Give the two new children of `node` their values, drawn from their
# proposals or kept from the reference tree (`ref_l`, `ref_r`: node ids in
# `reference`, 0 for a draw). Returns the change of log prior - log proposal
# (the children's terms less the parent's, whose value is no longer used).
function _pgs_children!(
        s::_PGSubsetSampler, rng::AbstractRNG,
        particle::_PGSubsetParticle, node::Int32, l::Int32, r::Int32, reference::_FlexTree,
        ref_l::Int32, ref_r::Int32
    )
    t = particle.tree
    l0 = particle.loglik
    tau = s.ensemble.leaf_sd
    v0 = t.value[l]
    ml, sl = _pgs_proposal(s, particle, l, v0, l0)
    mr, sr = _pgs_proposal(s, particle, r, v0, l0)
    vl = ref_l == 0 ? ml + sl * randn(rng) : reference.value[ref_l]
    vr = ref_r == 0 ? mr + sr * randn(rng) : reference.value[ref_r]
    ql = _pg_log_ratio(vl, ml, sl, tau)
    qr = _pg_log_ratio(vr, mr, sr, tau)
    _pgs_set_value!(particle, l, vl)
    _pgs_set_value!(particle, r, vr)
    particle.lq[l] = ql
    particle.lq[r] = qr
    return ql + qr - particle.lq[node]
end

# The decision of the next node of a free particle: split and rule from the
# rule prior, values from the proposal; `nothing` if the node stays a leaf.
function _pgs_propose!(s::_PGSubsetSampler, rng::AbstractRNG, particle::_PGSubsetParticle)
    node = particle.queue[particle.head]
    particle.head += 1
    t = particle.tree
    prior = s.ensemble.prior
    probability = _flex_split_probability(s.ctx, t, node, prior)
    probability > 0 || return nothing
    rand(rng) < probability || return nothing
    var, cut, subset, avail = _flex_draw_rule(rng, s.ctx, prior)
    l, r = _pgs_split!(s, particle, node, var, cut, subset, avail)
    return _pgs_children!(s, rng, particle, node, l, r, t, Int32(0), Int32(0))
end

# The decision of the next node of the reference particle: replay the
# reference tree. A child that is a leaf there keeps its value; a child that
# is internal there gets a fresh auxiliary value from its proposal.
function _pgs_replay!(
        s::_PGSubsetSampler, rng::AbstractRNG, particle::_PGSubsetParticle,
        reference::_FlexTree
    )
    node = particle.queue[particle.head]
    particle.head += 1
    refnode = s.refnode
    u = refnode[node]
    _flex_isleaf(reference, u) && return nothing
    l, r = _pgs_split!(
        s, particle, node, reference.var[u], reference.cut[u],
        reference.subset[u], reference.avail[u]
    )
    cap = max(Int(l), Int(r))
    length(refnode) < cap && resize!(refnode, max(cap, 2 * length(refnode)))
    rl, rr = reference.left[u], reference.right[u]
    refnode[l] = rl
    refnode[r] = rr
    keep_l = _flex_isleaf(reference, rl) ? rl : Int32(0)
    keep_r = _flex_isleaf(reference, rr) ? rr : Int32(0)
    return _pgs_children!(s, rng, particle, node, l, r, reference, keep_l, keep_r)
end

# Replace tree j by conditional SMC (src/pgbart.jl, `_pg_update_tree!`, with
# one output), then refresh its leaves.
function _pgs_update_tree!(s::_PGSubsetSampler, rng::AbstractRNG, j::Int)
    n = length(s.mu)
    base = s.base
    for i in 1:n
        base[i] = s.mu[i] - s.fits[i, j]
    end
    reference = s.trees[j]
    particles = s.particles
    N = s.nparticles
    tau = s.ensemble.leaf_sd
    logw = s.logw
    zero_g = s.zero_g
    fill!(zero_g, 0.0)
    l_empty = s.leaf_proposal === :prior ? NaN : _pg_loglik_at!(s, zero_g)
    m0, sd0 = _pg_value_proposal(s, zero_g, 1:n, 0.0, l_empty)
    root_leaf = _flex_isleaf(reference, 1)
    for i in 1:N
        v = (i == 1 && root_leaf) ? reference.value[1] : m0 + sd0 * randn(rng)
        lq = _pg_log_ratio(v, m0, sd0, tau)
        _pgs_reset!(s, particles[i], v, lq)
        logw[i] = particles[i].loglik + lq
    end
    s.refnode[1] = 1
    while any(_pg_active, particles)
        # Conditional multinomial resampling: slot 1 keeps the reference.
        top, total = _pg_weight_total(logw)
        ancestors = s.ancestors
        ancestors[1] = 1
        for i in 2:N
            ancestors[i] = _pg_draw_index(rng, logw, top, total)
        end
        spare = s.spare
        for i in 2:N
            _pgs_copy_particle!(spare[i], particles[ancestors[i]])
        end
        for i in 2:N
            particles[i], spare[i] = spare[i], particles[i]
        end
        for i in 1:N
            particle = particles[i]
            if !_pg_active(particle)
                logw[i] = 0.0
                continue
            end
            dq = i == 1 ? _pgs_replay!(s, rng, particle, reference) :
                _pgs_propose!(s, rng, particle)
            if dq === nothing
                logw[i] = 0.0
            else
                old = particle.loglik
                particle.loglik = _pg_loglik_at!(s, particle.g)
                increment = particle.loglik - old
                isnan(increment) && (increment = -Inf)  # -Inf - (-Inf)
                logw[i] = increment + dq
            end
        end
    end
    top, total = _pg_weight_total(logw)
    k = _pg_draw_index(rng, logw, top, total)
    chosen = particles[k]
    s.nupdates += 1
    k == 1 && (s.nkept += 1)
    _pgs_copy_tree!(s.trees[j], chosen.tree)
    copyto!(view(s.fits, :, j), chosen.g)
    loglik = chosen.loglik
    if s.leaf_refresh === :elliptical_slice
        loglik = _pgs_elliptical_slice!(s, rng, j, chosen, loglik)
    end
    for i in 1:n
        s.mu[i] = base[i] + s.fits[i, j]
    end
    return s
end

# One elliptical slice step (Murray, Adams and MacKay 2010) on the leaf values
# of tree j, whose rows are those of the chosen particle.
function _pgs_elliptical_slice!(
        s::_PGSubsetSampler, rng::AbstractRNG, j::Int,
        particle::_PGSubsetParticle, loglik::Float64
    )
    tree = s.trees[j]
    leaves = _flex_leaves(tree)
    L = length(leaves)
    current = Float64[tree.value[u] for u in leaves]
    nu = Float64[_pg_leaf_draw(rng, s.ensemble.leaf_sd, Float64) for _ in 1:L]
    threshold = loglik + log(rand(rng))
    theta = 2pi * rand(rng)
    lo, hi = theta - 2pi, theta
    g = view(s.fits, :, j)
    proposal = similar(current)
    function place!(values)
        for (a, u) in enumerate(leaves)
            v = values[a]
            for i in _pgs_rows(particle, u)
                g[i] = v
            end
        end
        return
    end
    while true
        c, sn = cos(theta), sin(theta)
        for a in eachindex(proposal)
            proposal[a] = current[a] * c + nu[a] * sn
        end
        place!(proposal)
        value = _pg_loglik_at!(s, g)
        if value > threshold
            for (a, u) in enumerate(leaves)
                tree.value[u] = proposal[a]
            end
            return value
        end
        theta < 0 ? (lo = theta) : (hi = theta)
        if hi - lo < 1.0e-12
            place!(current)
            return loglik
        end
        theta = lo + (hi - lo) * rand(rng)
    end
    return
end

# ─── Fits with subset rules ─────────────────────────────────────────────────

# The draws of the sum of trees at the rows of `X` (in the form of the
# training predictors): `(nsave, nchains, nrows)`.
function _pgs_mean_draws(fit::ParticleGibbsFit, X)
    ens = fit.ensemble
    codes = _flex_encode(ens.prior.layout, X, "X")
    numeric = ens.prior.numeric
    forests = fit.subset_forests
    nsave = length(forests) ÷ fit.nchains
    out = Array{Float64, 3}(undef, nsave, fit.nchains, size(codes, 1))
    for (index, forest) in enumerate(forests)
        c, d = divrem(index - 1, nsave)
        for i in axes(codes, 1)
            v = 0.0
            for tree in forest
                v += tree.value[_flex_leaf(tree, codes, i, numeric)]
            end
            out[d + 1, c + 1, i] = v
        end
    end
    return out
end

# Split counts per predictor at every saved draw, `nsave × nchains × p`.
function _pgs_varcount(fit::ParticleGibbsFit)
    forests = fit.subset_forests
    nsave = length(forests) ÷ fit.nchains
    counts = zeros(Int, nsave, fit.nchains, length(fit.ensemble.prior.layout.names))
    for (k, forest) in enumerate(forests)
        c, d = divrem(k - 1, nsave)
        for tree in forest, node in eachindex(tree.used)
            (tree.used[node] && !_flex_isleaf(tree, node)) || continue
            counts[d + 1, c + 1, tree.var[node]] += 1
        end
    end
    return counts
end
