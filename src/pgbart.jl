# Particle Gibbs for a sum of trees with a likelihood supplied by the caller
# (milestone M9, "particle-Gibbs BART usable inside a Turing model").
#
# Written from the papers, not from any implementation (clean room; PyMC-BART
# is Apache-2.0 but reimplemented from its paper by the licensing policy):
#
# - B. Lakshminarayanan, D. M. Roy and Y. W. Teh (2015), "Particle Gibbs for
#   Bayesian additive regression trees", AISTATS: one tree at a time is
#   replaced by conditional sequential Monte Carlo (CSMC) over the growth of
#   the tree, the nodes of each particle expanded in first-in first-out
#   order, the prior as proposal, the current tree kept as the reference
#   particle, multinomial resampling at every stage, the new tree drawn
#   from the final weights.
# - C. Andrieu, A. Doucet and R. Holenstein (2010), "Particle Markov chain
#   Monte Carlo methods", JRSS B: the CSMC kernel leaves the target invariant.
# - M. Quiroga, P. G. Garay, J. M. Alonso, J. M. Loyola and O. A. Martin
#   (2022), "Bayesian additive regression trees for probabilistic
#   programming", arXiv:2206.03619: the likelihood is any log density of the
#   sum-of-trees vector, so the trees can sit inside a probabilistic program.
# - I. Murray, R. P. Adams and D. J. C. MacKay (2010), "Elliptical slice
#   sampling", AISTATS: the refresh of a tree's leaf values under their
#   Gaussian prior.
#
# The model. `mu = sum_j g(X; T_j, M_j)` at the rows of `X`; every `T_j` from
# the package's tree prior (`TreePrior`, local legal-rule policy) and every
# leaf value independently `N(0, leaf_sd^2)`; the likelihood is
# `exp(loglik(mu))`. The Lakshminarayanan et al. sampler integrates Gaussian
# leaves analytically; with a general likelihood that is not possible, so a
# particle carries leaf values. The growth decisions (split or not, rule) are
# drawn from the tree prior. A node gets a value when it is created, from a
# proposal q_u that may depend on the particle's history: the prior
# (`leaf_proposal = :prior`), or by default (`:local_gaussian`) the prior
# times a Gaussian fitted to the log likelihood as a function of the node's
# value from three evaluations, a Laplace-type approximation of the node
# value's conditional. A node's value is no longer used once it splits. The
# extended target carries the values of internal nodes as auxiliary variables
# with density q_u (each integrates to one given what was created before it,
# so they marginalize away); its final form is the tree prior times the leaf
# prior times the likelihood. The incremental weight of a stage is the
# likelihood ratio times N(v; 0, leaf_sd^2) / q(v) for each new value and
# q_u(v_u) / N(v_u; 0, leaf_sd^2) for the node that split. The reference
# particle replays the current tree in the same order, its internal nodes
# getting fresh auxiliary values from their q_u (an exact Gibbs draw of the
# auxiliaries). PyMC-BART also draws leaf values around a data-derived mean,
# but without a matching correction (the paper, section 3); here the
# proposal's density enters the weights, so every step is exact for the
# stated prior. A particle whose nodes are all decided is carried forward
# with incremental weight one, and the stages end when every particle is
# complete, as in Lakshminarayanan et al.
#
# After the CSMC choice the leaf values of the tree are refreshed by one
# elliptical slice step (default), which leaves the conditional of the values
# given the structure invariant and needs only evaluations of `loglik`.

const _PG_LEAF_REFRESH = (:elliptical_slice, :none)
const _PG_LEAF_PROPOSAL = (:local_gaussian, :prior)

# The prior of the ensemble: training design, tree prior, number of trees and
# leaf scale. Shared by the sampler and by the Distributions extension.
struct _PGEnsemble{T<:AbstractFloat,B<:Unsigned}
    data::BARTData{T,B}
    prior::TreePrior
    ntrees::Int
    leaf_sd::Float64
end

function _pg_ensemble(X; ntrees = 50, leaf_sd = nothing, alpha = 0.95, beta = 2.0,
    max_depth = nothing, min_leaf_n = 1, variable_weights = nothing, cutpoints = nothing,
    feature_names = nothing)
    X isa AbstractMatrix || throw(ArgumentError(
        "X must be an AbstractMatrix (rows are observations), got $(typeof(X))"))
    leaf_sd === nothing && throw(ArgumentError(
        "leaf_sd, the prior standard deviation of a leaf value on the scale of the " *
        "sum of trees, must be supplied; there is no response from which to set it"))
    sd = _check_positive("leaf_sd", leaf_sd)
    m = _check_integer("ntrees", ntrees; min = 1)
    data = BARTData(X, zeros(size(X, 1)); cutpoints = cutpoints,
        feature_names = feature_names, response_transform = ResponseTransform(0.0, 1.0))
    prior = TreePrior(; alpha = alpha, beta = beta, max_depth = max_depth,
        min_leaf_n = min_leaf_n, variable_weights = variable_weights)
    return _PGEnsemble(data, prior, m, Float64(sd))
end

# ─── Particles ──────────────────────────────────────────────────────────────

mutable struct _PGParticle{T<:AbstractFloat}
    state::TreeState{T}
    # Nodes waiting for their decision, first in first out: queue[head:end].
    queue::Vector{Int32}
    head::Int
    # The tree's value at every training row.
    g::Vector{T}
    loglik::Float64
    # Per node: log prior - log proposal of the value the node got when it
    # was created.
    lq::Vector{Float64}
end

_pg_active(p::_PGParticle) = p.head <= length(p.queue)

function _copy_tree!(dst::Tree{T}, src::Tree{T}) where {T}
    copy!(dst.parent, src.parent)
    copy!(dst.left, src.left)
    copy!(dst.right, src.right)
    copy!(dst.variable, src.variable)
    copy!(dst.cutpoint, src.cutpoint)
    copy!(dst.depth, src.depth)
    copy!(dst.value, src.value)
    copy!(dst.used, src.used)
    copy!(dst.free, src.free)
    dst.nfree = src.nfree
    dst.nleaves = src.nleaves
    dst.ncherries = src.ncherries
    return dst
end

function _copy_state!(dst::TreeState{T}, src::TreeState{T}) where {T}
    _copy_tree!(dst.tree, src.tree)
    copy!(dst.indices, src.indices)
    copy!(dst.first, src.first)
    copy!(dst.count, src.count)
    copy!(dst.stats, src.stats)
    copy!(dst.splittable, src.splittable)
    dst.ngrowable = src.ngrowable
    return dst
end

function _copy_particle!(dst::_PGParticle{T}, src::_PGParticle{T}) where {T}
    _copy_state!(dst.state, src.state)
    copy!(dst.queue, src.queue)
    dst.head = src.head
    copyto!(dst.g, src.g)
    dst.loglik = src.loglik
    copy!(dst.lq, src.lq)
    return dst
end

function _copy_state(src::TreeState{T}) where {T}
    dst = _tree_state_unchecked(Tree{T}(; capacity = 1), 0)
    return _copy_state!(dst, src)
end

# ─── The sampler ────────────────────────────────────────────────────────────

"""
    ParticleGibbsSampler(X, loglik; leaf_sd, ntrees = 50, nparticles = 10,
                         batch = ntrees, leaf_refresh = :elliptical_slice,
                         leaf_proposal = :local_gaussian, alpha = 0.95, beta = 2.0, max_depth = nothing,
                         min_leaf_n = 1, variable_weights = nothing,
                         cutpoints = nothing, feature_names = nothing,
                         seed = nothing, rng = nothing)

A particle-Gibbs sampler for a sum of `ntrees` regression trees whose
likelihood is supplied by the caller: `loglik(mu)` returns the log
likelihood (up to a constant) of the vector `mu` of the sum of trees at the
rows of `X`. The likelihood can be anything, so the trees can be one part
of a larger model; [`set_loglikelihood!`](@ref) replaces it when the other
parameters of that model change.

The prior is the package's tree prior ([`TreePrior`](@ref) with `alpha`,
`beta`, `max_depth`, `min_leaf_n`, `variable_weights`; cutpoints from the
rows of `X` as in [`BARTData`](@ref)) and independent `N(0, leaf_sd^2)`
leaf values; `leaf_sd` must be given, on the scale of `mu`. The prior
standard deviation of `mu` at any point is `leaf_sd * sqrt(ntrees)`.

One step ([`sample!`](@ref)) replaces `batch` trees, in cyclic order, each
by conditional sequential Monte Carlo with `nparticles` particles grown
from the prior (the current tree is the reference particle), and then, with
`leaf_refresh = :elliptical_slice`, refreshes the tree's leaf values by one
elliptical slice step; `:none` skips the refresh. The value of a new node
is proposed from a Gaussian fitted to the likelihood around the node's
current value (`leaf_proposal = :local_gaussian`, two extra evaluations per
node) or from the prior (`:prior`); either way the proposal's density
enters the particle weights, and every step leaves the posterior invariant.
`loglik` is called with a vector it must not modify or keep, about
`3 * nparticles` times per node grown.

`seed` or `rng` as for [`BARTSampler`](@ref): with neither, a seed is drawn
from the default generator and recorded in the field `seed`. The trees
start as single leaves of value zero. There are no observation weights: any
weighting belongs in `loglik`, and `weights` or `weight_convention` other
than `nothing` raises an `ArgumentError`.

The fields `trees` (one [`TreeState`](@ref) per tree, leaf values in
`tree.value`) and `mu` hold the current state; [`fitted`](@ref) returns a
copy of `mu`, and `predict(sampler, X)` evaluates the current trees at new
rows.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 40)), 40, 1);

julia> y = [x < 0.5 ? 1 : 6 for x in X[:, 1]];     # counts

julia> poisson(mu) = sum(y .* mu .- exp.(mu));     # log likelihood, log link

julia> s = ParticleGibbsSampler(X, poisson; leaf_sd = 0.5, ntrees = 10, seed = 1);

julia> sample!(s, 200);

julia> f = fitted(s); sum(f[1:20]) < sum(f[21:40])     # one draw of the log rates
true
```
"""
mutable struct ParticleGibbsSampler{T<:AbstractFloat,B<:Unsigned,R<:AbstractRNG}
    const ensemble::_PGEnsemble{T,B}
    # Any callable; replaced by `set_loglikelihood!`, so not a type parameter.
    loglik::Any
    const nparticles::Int
    const batch::Int
    const leaf_refresh::Symbol
    const leaf_proposal::Symbol
    const trees::Vector{TreeState{T}}
    # n x ntrees: the value of each tree at each training row.
    const fits::Matrix{T}
    const mu::Vector{T}
    loglik_value::Float64
    const rng::R
    const seed::Union{Nothing,UInt64}
    cursor::Int
    nsteps::Int
    # Counters: tree updates, updates that kept the reference tree's
    # structure, log-likelihood evaluations.
    nupdates::Int
    nkept::Int
    nevaluations::Int
    # Workspace.
    const particles::Vector{_PGParticle{T}}
    const spare::Vector{_PGParticle{T}}
    const root::TreeState{T}
    const base::Vector{T}
    const work::Vector{T}
    const zero_g::Vector{T}
    const logw::Vector{Float64}
    const ancestors::Vector{Int}
    const refnode::Vector{Int32}
    const legal_first::Vector{Int32}
    const legal_count::Vector{Int32}
    const hist::Vector{Int32}
    const scratch::Vector{Int32}
end

const _PG_WEIGHTS_REASON = "the likelihood is the caller's; write any weighting of the " *
    "observations into loglik"

function ParticleGibbsSampler(X, loglik; ntrees = 50, leaf_sd = nothing, alpha = 0.95,
    beta = 2.0, max_depth = nothing, min_leaf_n = 1, variable_weights = nothing,
    cutpoints = nothing, feature_names = nothing, weights = nothing,
    weight_convention = nothing, kwargs...)
    _refuse_observation_weights("ParticleGibbsSampler", weights, weight_convention;
        planned = false, reason = _PG_WEIGHTS_REASON)
    ens = _pg_ensemble(X; ntrees = ntrees, leaf_sd = leaf_sd, alpha = alpha, beta = beta,
        max_depth = max_depth, min_leaf_n = min_leaf_n,
        variable_weights = variable_weights, cutpoints = cutpoints,
        feature_names = feature_names)
    return _pg_sampler(ens, loglik; kwargs...)
end

function _pg_sampler(ens::_PGEnsemble{T}, loglik; nparticles = 10, batch = nothing,
    leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian, seed = nothing,
    rng = nothing, trees = nothing) where {T}
    N = _check_integer("nparticles", nparticles; min = 2)
    m = ens.ntrees
    b = batch === nothing ? m : _check_integer("batch", batch; min = 1)
    b <= m || throw(ArgumentError(
        "batch must be at most ntrees = $m, got $(repr(batch))"))
    leaf_refresh isa Symbol && leaf_refresh in _PG_LEAF_REFRESH || throw(ArgumentError(
        "leaf_refresh must be one of $(join(repr.(_PG_LEAF_REFRESH), ", ")), got " *
        "$(repr(leaf_refresh))"))
    leaf_proposal isa Symbol && leaf_proposal in _PG_LEAF_PROPOSAL || throw(ArgumentError(
        "leaf_proposal must be one of $(join(repr.(_PG_LEAF_PROPOSAL), ", ")), got " *
        "$(repr(leaf_proposal))"))
    stream, realized = _resolve_stream(seed, rng, 1)
    data = ens.data
    n, p = size(data.bins)
    root = TreeState(data, ens.prior)
    states = if trees === nothing
        [_copy_state(root) for _ in 1:m]
    else
        length(trees) == m || throw(ArgumentError(
            "trees must hold ntrees = $m tree states, got $(length(trees))"))
        [_copy_state(t) for t in trees]
    end
    fits = zeros(T, n, m)
    for j in 1:m
        _pg_tree_values!(view(fits, :, j), states[j])
    end
    mu = vec(sum(fits; dims = 2))
    newparticle() = _PGParticle{T}(_copy_state(root), Int32[], 1, zeros(T, n), 0.0,
        zeros(length(root.tree.parent)))
    s = ParticleGibbsSampler(ens, loglik, N, b, leaf_refresh, leaf_proposal, states, fits,
        mu, NaN, stream, realized, 1, 0, 0, 0, 0, [newparticle() for _ in 1:N],
        [newparticle() for _ in 1:N], root, zeros(T, n), zeros(T, n), zeros(T, n), zeros(N),
        zeros(Int, N), zeros(Int32, 1), zeros(Int32, p), zeros(Int32, p),
        _histogram_scratch(data), Vector{Int32}(undef, n))
    s.loglik_value = _pg_loglik!(s, s.mu)
    return s
end

function Base.show(io::IO, s::ParticleGibbsSampler{T}) where {T}
    n, p = size(s.ensemble.data.bins)
    print(io, "ParticleGibbsSampler{", T, "}(", n, " observations, ", p, " predictors, ",
        s.ensemble.ntrees, " trees, ", s.nparticles, " particles, ", s.nsteps, " steps)")
    return nothing
end

# The value of a tree at every training row, from its partition.
function _pg_tree_values!(g::AbstractVector, state::TreeState)
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        v = tree.value[node]
        for i in _node_rows(state, node)
            g[i] = v
        end
    end
    return g
end

function _pg_loglik!(s::ParticleGibbsSampler, mu::AbstractVector)
    s.nevaluations += 1
    value = s.loglik(mu)
    value isa Real || throw(ArgumentError(
        "loglik must return a real number, got $(repr(value)) of type $(typeof(value))"))
    isnan(value) && throw(ArgumentError(
        "loglik returned NaN; it must return a number or -Inf"))
    return Float64(value)
end

# loglik(base + g), through the work vector.
function _pg_loglik_at!(s::ParticleGibbsSampler, g::AbstractVector)
    work = s.work
    base = s.base
    @inbounds for i in eachindex(work)
        work[i] = base[i] + g[i]
    end
    return _pg_loglik!(s, work)
end

"""
    set_loglikelihood!(sampler::ParticleGibbsSampler, loglik) -> sampler

Replace the log likelihood of the sum of trees, for example after the other
parameters of an enclosing model have been updated, and recompute its value
at the current trees. The trees are not changed. The new function is
called as `loglik(mu)` like the one given to
[`ParticleGibbsSampler`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(1.0:20.0), 20, 1); y = 0.1 .* X[:, 1];

julia> gaussian(sigma) = mu -> -sum(abs2, y .- mu) / (2 * sigma^2);

julia> s = ParticleGibbsSampler(X, gaussian(1.0); leaf_sd = 0.3, ntrees = 5, seed = 2);

julia> sample!(s, 10); set_loglikelihood!(s, gaussian(0.5)); sample!(s, 10);

julia> length(fitted(s))
20
```
"""
function set_loglikelihood!(s::ParticleGibbsSampler, loglik)
    s.loglik = loglik
    s.loglik_value = _pg_loglik!(s, s.mu)
    return s
end

"""
    sample!(sampler::ParticleGibbsSampler, nsteps) -> sampler

Run `nsteps` steps of a [`ParticleGibbsSampler`](@ref); each step replaces
`batch` trees by conditional sequential Monte Carlo and refreshes their leaf
values.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(1.0:10.0), 10, 1);

julia> s = ParticleGibbsSampler(X, mu -> -sum(abs2, mu .- 1); leaf_sd = 0.5, ntrees = 4,
           seed = 3);

julia> sample!(s, 5).nsteps
5
```
"""
function sample!(s::ParticleGibbsSampler, nsteps)
    count = _check_integer("nsteps", nsteps; min = 0)
    for _ in 1:count
        _pg_step!(s, s.rng)
    end
    return s
end

fitted(s::ParticleGibbsSampler) = copy(s.mu)

"""
    predict(sampler::ParticleGibbsSampler, X) -> Vector

The sum of the current trees of a [`ParticleGibbsSampler`](@ref) at the rows
of `X`, binned on the training cutpoints.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(1.0:10.0), 10, 1);

julia> s = ParticleGibbsSampler(X, mu -> -sum(abs2, mu .- 1); leaf_sd = 0.5, ntrees = 4,
           seed = 3);

julia> sample!(s, 20); predict(s, X) ≈ fitted(s)
true
```
"""
function predict(s::ParticleGibbsSampler{T}, X) where {T}
    bins = bin_predictors(s.ensemble.data, X)
    return _pg_forest_predict(T, [state.tree for state in s.trees], bins)
end

function _pg_forest_predict(::Type{T}, trees, bins::AbstractMatrix) where {T}
    out = zeros(T, size(bins, 1))
    for tree in trees, i in axes(bins, 1)
        out[i] += tree.value[leaf_node(tree, bins, i)]
    end
    return out
end

# One step: `batch` trees in cyclic order, then the sum of trees recomputed
# from the per-tree values so that no rounding accumulates.
function _pg_step!(s::ParticleGibbsSampler{T}, rng::AbstractRNG) where {T}
    m = s.ensemble.ntrees
    for _ in 1:s.batch
        j = s.cursor
        _pg_update_tree!(s, rng, j)
        s.cursor = j == m ? 1 : j + 1
    end
    fill!(s.mu, zero(T))
    for j in 1:m, i in eachindex(s.mu)
        s.mu[i] += s.fits[i, j]
    end
    s.loglik_value = _pg_loglik!(s, s.mu)
    s.nsteps += 1
    return s
end

@inline _pg_leaf_draw(rng::AbstractRNG, sd::Float64, ::Type{T}) where {T} =
    T(sd * randn(rng))

@inline _pg_lognormal(v, m, sd) = -0.5 * abs2((v - m) / sd) - log(sd) - 0.5 * log(2pi)

# The proposal for the value of a new node over `rows`, whose rows hold the
# value v0 in `g` with log likelihood l0: the prior with `:prior`; with
# `:local_gaussian` the product of the prior and the Gaussian that matches
# the log likelihood as a function of the node's value at v0 and v0 +- h,
# h = leaf_sd (a Laplace-type approximation from three evaluations, of which
# l0 is known). Falls back to the prior where the fitted curvature is not
# positive. Any proposal is exact here: its density enters the weights.
function _pg_value_proposal(s::ParticleGibbsSampler{T}, g::AbstractVector{T}, rows,
    v0::T, l0::Float64) where {T}
    tau = s.ensemble.leaf_sd
    s.leaf_proposal === :prior && return (0.0, tau)
    h = tau
    for i in rows
        g[i] = v0 + h
    end
    lp = _pg_loglik_at!(s, g)
    for i in rows
        g[i] = v0 - h
    end
    lm = _pg_loglik_at!(s, g)
    for i in rows
        g[i] = v0
    end
    c = -(lp - 2 * l0 + lm) / h^2
    b = (lp - lm) / (2h)
    (isfinite(c) && isfinite(b) && c > 0) || return (0.0, tau)
    precision = c + 1 / tau^2
    return ((c * v0 + b) / precision, sqrt(1 / precision))
end

# log prior - log proposal of a value.
@inline _pg_log_ratio(v, m, sd, tau) = _pg_lognormal(v, 0.0, tau) - _pg_lognormal(v, m, sd)

function _pg_set_value!(particle::_PGParticle{T}, node::Int32, v::T) where {T}
    state = particle.state
    state.tree.value[node] = v
    g = particle.g
    for i in _node_rows(state, node)
        g[i] = v
    end
    return particle
end

# Start a particle at the root with value `v`, whose log prior - log
# proposal is `lq`.
function _pg_reset!(s::ParticleGibbsSampler{T}, particle::_PGParticle{T}, v::T,
    lq::Float64) where {T}
    _copy_state!(particle.state, s.root)
    particle.state.tree.value[ROOT_NODE] = v
    empty!(particle.queue)
    push!(particle.queue, ROOT_NODE)
    particle.head = 1
    fill!(particle.g, v)
    length(particle.lq) < length(particle.state.tree.parent) &&
        resize!(particle.lq, length(particle.state.tree.parent))
    particle.lq[ROOT_NODE] = lq
    particle.loglik = _pg_loglik_at!(s, particle.g)
    return particle
end

# Split leaf `node` of a particle with the rule (variable, cutpoint): the
# children hold the parent's value, so `g` and the likelihood are unchanged;
# they join the queue.
function _pg_split!(s::ParticleGibbsSampler{T}, particle::_PGParticle{T}, node::Int32,
    variable::Integer, cutpoint::Integer) where {T}
    state = particle.state
    data = s.ensemble.data
    prior = s.ensemble.prior
    bins = data.bins
    count = Int(state.count[node])
    depth = Int(state.tree.depth[node])
    scratch = s.scratch
    v0 = state.tree.value[node]
    nleft = _split_into!(scratch, state.indices, Int(state.first[node]), count, bins,
        variable, cutpoint)
    left_splittable =
        _has_legal_rule(bins, view(scratch, 1:nleft), prior, depth + 1, s.hist)
    right_splittable =
        _has_legal_rule(bins, view(scratch, nleft+1:count), prior, depth + 1, s.hist)
    empty = _empty_leaf_stats(T)
    l, r = _apply_grow!(state, node, variable, cutpoint, scratch, nleft, left_splittable,
        right_splittable, empty, empty)
    state.tree.value[l] = v0
    state.tree.value[r] = v0
    cap = length(state.tree.parent)
    length(particle.lq) < cap && resize!(particle.lq, cap)
    push!(particle.queue, l)
    push!(particle.queue, r)
    return (l, r)
end

# Give the two new children of `node` their values: proposals fitted at the
# state before the split (both children at the parent's value), then the
# values drawn, or the reference's values where given (`fixed_l`, `fixed_r`;
# NaN for a draw). Returns the change of log prior - log proposal: the two
# children's terms less the parent's, whose value is no longer used (under
# the extended target its density is its proposal).
function _pg_children!(s::ParticleGibbsSampler{T}, rng::AbstractRNG,
    particle::_PGParticle{T}, node::Int32, l::Int32, r::Int32, fixed_l::T,
    fixed_r::T) where {T}
    state = particle.state
    v0 = state.tree.value[l]           # the children hold the parent's value
    l0 = particle.loglik
    tau = s.ensemble.leaf_sd
    ml, sl = _pg_value_proposal(s, particle.g, _node_rows(state, l), v0, l0)
    mr, sr = _pg_value_proposal(s, particle.g, _node_rows(state, r), v0, l0)
    vl = isnan(fixed_l) ? T(ml + sl * randn(rng)) : fixed_l
    vr = isnan(fixed_r) ? T(mr + sr * randn(rng)) : fixed_r
    ql = _pg_log_ratio(vl, ml, sl, tau)
    qr = _pg_log_ratio(vr, mr, sr, tau)
    particle.lq[l] = ql
    particle.lq[r] = qr
    _pg_set_value!(particle, l, vl)
    _pg_set_value!(particle, r, vr)
    return ql + qr - particle.lq[node]
end

# The decision of the next node of a free particle: split from the prior,
# rule from the prior, values from the proposal. Returns the change of log
# prior - log proposal, or `nothing` if the node stays a leaf.
function _pg_propose!(s::ParticleGibbsSampler{T}, rng::AbstractRNG,
    particle::_PGParticle{T}) where {T}
    node = particle.queue[particle.head]
    particle.head += 1
    state = particle.state
    state.splittable[node] || return nothing
    prior = s.ensemble.prior
    depth = Int(state.tree.depth[node])
    rand(rng) < _node_split(prior, depth, state.count[node]) || return nothing
    nvariables, weight_sum = _enumerate_legal!(s.legal_first, s.legal_count, s.hist,
        s.ensemble.data.bins, _node_rows(state, node), prior, depth)
    variable, cutpoint = _draw_rule(rng, prior, s.legal_first, s.legal_count, nvariables,
        weight_sum)
    l, r = _pg_split!(s, particle, node, variable, cutpoint)
    return _pg_children!(s, rng, particle, node, l, r, T(NaN), T(NaN))
end

# The decision of the next node of the reference particle: replay the
# reference tree. A child that is a leaf of the reference keeps its value; a
# child that is internal there gets a fresh auxiliary value from its
# proposal, which is its conditional under the extended target.
function _pg_replay!(s::ParticleGibbsSampler{T}, rng::AbstractRNG,
    particle::_PGParticle{T}, reference::Tree{T}) where {T}
    node = particle.queue[particle.head]
    particle.head += 1
    refnode = s.refnode
    u = refnode[node]
    _is_leaf(reference, u) && return nothing
    rl, rr = reference.left[u], reference.right[u]
    l, r = _pg_split!(s, particle, node, reference.variable[u], reference.cutpoint[u])
    cap = max(Int(l), Int(r))
    length(refnode) < cap && resize!(refnode, max(cap, 2 * length(refnode)))
    refnode[l] = rl
    refnode[r] = rr
    fixed_l = _is_leaf(reference, rl) ? reference.value[rl] : T(NaN)
    fixed_r = _is_leaf(reference, rr) ? reference.value[rr] : T(NaN)
    return _pg_children!(s, rng, particle, node, l, r, fixed_l, fixed_r)
end

# Draw an index in 1:N in proportion to exp.(logw), by inversion.
function _pg_draw_index(rng::AbstractRNG, logw::Vector{Float64}, top::Float64,
    total::Float64)
    target = rand(rng) * total
    cumulative = 0.0
    last = 0
    for i in eachindex(logw)
        w = exp(logw[i] - top)
        w > 0 || continue
        cumulative += w
        last = i
        cumulative > target && return i
    end
    return last
end

function _pg_weight_total(logw::Vector{Float64})
    top = maximum(logw)
    top == -Inf && throw(ArgumentError(
        "every particle has log likelihood -Inf; the likelihood gives probability zero " *
        "to every tree proposed, including the current one"))
    total = 0.0
    for w in logw
        total += exp(w - top)
    end
    return top, total
end

# Replace tree j by conditional SMC, then refresh its leaves.
function _pg_update_tree!(s::ParticleGibbsSampler{T}, rng::AbstractRNG, j::Int) where {T}
    n = length(s.mu)
    base = s.base
    for i in 1:n
        base[i] = s.mu[i] - s.fits[i, j]
    end
    reference = s.trees[j].tree
    particles = s.particles
    N = s.nparticles
    tau = s.ensemble.leaf_sd
    logw = s.logw
    # Stage 0: every particle is a root. The proposal of the root's value is
    # fitted once, with the tree at zero; the reference's root keeps its
    # value if it is a leaf, and otherwise draws an auxiliary one.
    zero_g = s.zero_g
    fill!(zero_g, zero(T))
    l_empty = s.leaf_proposal === :prior ? NaN : _pg_loglik_at!(s, zero_g)
    m0, sd0 = _pg_value_proposal(s, zero_g, 1:n, zero(T), l_empty)
    for i in 1:N
        v = (i == 1 && _is_leaf(reference, ROOT_NODE)) ? reference.value[ROOT_NODE] :
            T(m0 + sd0 * randn(rng))
        lq = _pg_log_ratio(v, m0, sd0, tau)
        _pg_reset!(s, particles[i], v, lq)
        logw[i] = particles[i].loglik + lq
    end
    s.refnode[ROOT_NODE] = ROOT_NODE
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
            _copy_particle!(spare[i], particles[ancestors[i]])
        end
        for i in 2:N
            particles[i], spare[i] = spare[i], particles[i]
        end
        # Propagate and weight.
        for i in 1:N
            particle = particles[i]
            if !_pg_active(particle)
                logw[i] = 0.0
                continue
            end
            dq = i == 1 ? _pg_replay!(s, rng, particle, reference) :
                 _pg_propose!(s, rng, particle)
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
    _copy_state!(s.trees[j], chosen.state)
    copyto!(view(s.fits, :, j), chosen.g)
    loglik = chosen.loglik
    if s.leaf_refresh === :elliptical_slice
        loglik = _pg_elliptical_slice!(s, rng, j, loglik)
    end
    for i in 1:n
        s.mu[i] = base[i] + s.fits[i, j]
    end
    return s
end

# One elliptical slice step (Murray, Adams and MacKay 2010, figure 2) on the
# leaf values of tree j under their N(0, leaf_sd^2) prior, the other trees
# fixed. `loglik` is the current value of loglik(base + g_j).
function _pg_elliptical_slice!(s::ParticleGibbsSampler{T}, rng::AbstractRNG, j::Int,
    loglik::Float64) where {T}
    state = s.trees[j]
    tree = state.tree
    leaves_ids = Int32[node for node in _node_ids(tree)
                       if tree.used[node] && _is_leaf(tree, node)]
    L = length(leaves_ids)
    current = T[tree.value[u] for u in leaves_ids]
    nu = T[_pg_leaf_draw(rng, s.ensemble.leaf_sd, T) for _ in 1:L]
    threshold = loglik + log(rand(rng))
    theta = 2pi * rand(rng)
    lo, hi = theta - 2pi, theta
    g = view(s.fits, :, j)
    proposal = similar(current)
    while true
        c, sn = cos(theta), sin(theta)
        for a in 1:L
            proposal[a] = current[a] * c + nu[a] * sn
        end
        for (a, u) in enumerate(leaves_ids)
            v = proposal[a]
            for i in _node_rows(state, u)
                g[i] = v
            end
        end
        value = _pg_loglik_at!(s, g)
        if value > threshold
            for (a, u) in enumerate(leaves_ids)
                tree.value[u] = proposal[a]
            end
            return value
        end
        theta < 0 ? (lo = theta) : (hi = theta)
        if hi - lo < 1e-12
            # The bracket has shrunk onto the current point (theta = 0),
            # which always satisfies the slice; restore it exactly.
            for (a, u) in enumerate(leaves_ids)
                v = current[a]
                for i in _node_rows(state, u)
                    g[i] = v
                end
            end
            return loglik
        end
        theta = lo + (hi - lo) * rand(rng)
    end
end

# ─── Fits ───────────────────────────────────────────────────────────────────

"""
    ParticleGibbsFit

The result of [`bart_particle_gibbs`](@ref): saved draws of the sum of trees at the
training rows (`draws`, observations by draws, `nsave * nchains` columns with
chain `c` in columns `(c - 1) * nsave + 1` to `c * nsave`), the saved forests
for prediction at new rows (in the same order), and the settings. `fitted(fit)` is the posterior
mean at the training rows and `predict(fit, X)` the draws at new rows.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(1.0:10.0), 10, 1);

julia> fit = bart_particle_gibbs(X, mu -> -sum(abs2, mu .- 2); leaf_sd = 1.0, ntrees = 3, nburn = 10,
           nsave = 20, seed = 5);

julia> size(fit.draws), length(fit.forests)
((10, 20), 20)
```
"""
struct ParticleGibbsFit{T<:AbstractFloat,B<:Unsigned}
    ensemble::_PGEnsemble{T,B}
    draws::Matrix{T}
    forests::Vector{Vector{Tree{T}}}
    nparticles::Int
    batch::Int
    leaf_refresh::Symbol
    nburn::Int
    nthin::Int
    seed::Union{Nothing,UInt64}
    kept_fraction::Float64
    nchains::Int
end

function Base.show(io::IO, fit::ParticleGibbsFit{T}) where {T}
    print(io, "ParticleGibbsFit(", _draws_label(size(fit.draws, 2) ÷ fit.nchains, fit.nchains),
        ", ", fit.ensemble.ntrees,
        " trees, ", fit.nparticles, " particles, ", T, ")")
    return nothing
end

"""
    bart_particle_gibbs(X, loglik; leaf_sd, nburn = 200, nsave = 1000, nthin = 1,
            nchains = 1, seed = nothing, rng = nothing, kwargs...) -> ParticleGibbsFit

Run a [`ParticleGibbsSampler`](@ref) (every other keyword is passed to it)
for `nburn` steps and then save `nsave` draws, one every `nthin` steps, of
the sum of trees at the training rows and of the forest. Returns a
[`ParticleGibbsFit`](@ref).

With `nchains > 1` the chains run in parallel when Julia has several
threads, chain `c` drawing from a stream that depends on the seed and `c`
only, so a seed alone reproduces the run. `loglik` is then called from
several tasks at once and must not mutate shared state. Observation weights
are not a keyword here: a likelihood supplied by the caller states any
weighting itself (for example `sum(w .* logpdf.(...))`), and `weights` or
`weight_convention` other than `nothing` raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 30)), 30, 1);

julia> y = ifelse.(X[:, 1] .< 0.5, 0, 1);

julia> bernoulli(mu) = sum(@. y * mu - log1p(exp(mu)));      # logit link

julia> fit = bart_particle_gibbs(X, bernoulli; leaf_sd = 0.5, ntrees = 10, nburn = 100,
           nsave = 100, seed = 4)
ParticleGibbsFit(100 draws, 10 trees, 10 particles, Float64)

julia> f = predict(fit, [0.1; 0.9;;]); f[1] < 0 < f[2]
true
```
"""
function bart_particle_gibbs(X, loglik; nburn = 200, nsave = 1000, nthin = 1, nchains = 1,
    seed = nothing, rng = nothing, weights = nothing, weight_convention = nothing, kwargs...)
    _refuse_observation_weights("bart_particle_gibbs", weights, weight_convention;
        planned = false, reason = _PG_WEIGHTS_REASON)
    burn = _check_integer("nburn", nburn; min = 0)
    save = _check_integer("nsave", nsave; min = 1)
    thin = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    streams, realized = _chain_streams(seed, rng, chains)
    first_sampler = ParticleGibbsSampler(X, loglik; rng = streams[1], kwargs...)
    function run_chain(c)
        s = c == 1 ? first_sampler : ParticleGibbsSampler(X, loglik; rng = streams[c], kwargs...)
        sample!(s, burn)
        n = length(s.mu)
        draws = Matrix{eltype(s.mu)}(undef, n, save)
        forests = Vector{Vector{Tree{eltype(s.mu)}}}(undef, save)
        updates0, kept0 = s.nupdates, s.nkept
        for d in 1:save
            sample!(s, thin)
            draws[:, d] = s.mu
            forests[d] = [copy(state.tree) for state in s.trees]
        end
        return (draws = draws, forests = forests, updates = s.nupdates - updates0,
            kept = s.nkept - kept0)
    end
    parts = _run_chains(run_chain, chains)
    s1 = first_sampler
    kept = sum(p.kept for p in parts) / max(sum(p.updates for p in parts), 1)
    return ParticleGibbsFit(s1.ensemble, _pool_chains_last([p.draws for p in parts]),
        _pool_chains([p.forests for p in parts]), s1.nparticles, s1.batch, s1.leaf_refresh,
        burn, thin, realized, kept, chains)
end

"""
    fitted(fit::ParticleGibbsFit) -> Vector

The posterior mean of the sum of trees at the training rows.
"""
fitted(fit::ParticleGibbsFit) = vec(sum(fit.draws; dims = 2)) ./ size(fit.draws, 2)

"""
    predict(fit::ParticleGibbsFit, X; draws = false)

The sum of trees at the rows of `X` (on the scale of the caller's
likelihood): the posterior mean, a vector with one element per row, or with
`draws = true` the saved draws, an array of size `(nsave, nchains, nrows)`,
as for the other fit types. `fit.draws` holds the draws at the training rows,
rows by draws.
"""
function predict(fit::ParticleGibbsFit{T}, X; draws::Bool = false) where {T}
    out = _pg_mean_draws(fit, X)
    draws && return out
    return vec(sum(out; dims = (1, 2))) ./ length(fit.forests)
end

function _pg_mean_draws(fit::ParticleGibbsFit{T}, X) where {T}
    bins = bin_predictors(fit.ensemble.data, X)
    nsave = length(fit.forests) ÷ fit.nchains
    out = Array{T,3}(undef, nsave, fit.nchains, size(bins, 1))
    for (k, forest) in enumerate(fit.forests)
        c, d = divrem(k - 1, nsave)
        out[d+1, c+1, :] = _pg_forest_predict(T, forest, bins)
    end
    return out
end

"""
    credible_interval(fit::ParticleGibbsFit, X; level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of the sum of trees at the rows of
`X` (on the scale of the caller's likelihood), from the draws pooled over
chains. There is no predictive interval: the likelihood is the caller's.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(1.0:10.0), 10, 1);

julia> fit = bart_particle_gibbs(X, mu -> -sum(abs2, mu .- 2); leaf_sd = 1.0, ntrees = 3,
           nburn = 10, nsave = 20, nchains = 2, seed = 5);

julia> ci = credible_interval(fit, X[1:2, :]); all(ci.lower .<= ci.upper)
true
```
"""
credible_interval(fit::ParticleGibbsFit, X; level = 0.95) =
    _draws_interval(_pg_mean_draws(fit, X), level)

# ─── Prior draws (used by the Distributions extension) ──────────────────────

# A draw of the ensemble from its prior: tree states and leaf values.
function _pg_prior_draw(rng::AbstractRNG, ens::_PGEnsemble{T}) where {T}
    states = Vector{TreeState{T}}(undef, ens.ntrees)
    mu = zeros(T, size(ens.data.bins, 1))
    g = similar(mu)
    for j in 1:ens.ntrees
        state = draw_tree(rng, ens.data, ens.prior)
        tree = state.tree
        for node in _node_ids(tree)
            (tree.used[node] && _is_leaf(tree, node)) || continue
            tree.value[node] = _pg_leaf_draw(rng, ens.leaf_sd, T)
        end
        _pg_tree_values!(g, state)
        mu .+= g
        states[j] = state
    end
    return mu, states
end

# ─── Entry points of the AbstractMCMC/Distributions extension ───────────────

const _PPL_TYPES = Dict{Symbol,Type}()

function _ppl_type(name::Symbol)
    haskey(_PPL_TYPES, name) || throw(ArgumentError(
        "$name needs the AbstractMCMC, Distributions and LogDensityProblems packages: " *
        "run `using Turing` (which loads all three), or load them directly, first"))
    return _PPL_TYPES[name]
end

"""
    bart_prior(X; leaf_sd, ntrees = 50, alpha = 0.95, beta = 2.0,
               max_depth = nothing, min_leaf_n = 1, variable_weights = nothing,
               cutpoints = nothing)

The prior of a sum of `ntrees` trees at the rows of `X`, as a multivariate
distribution for use in a probabilistic program: `f ~ bart_prior(X; ...)`
in a Turing model makes `f` the vector of the sum of trees at those rows.
Sample it with [`PGBART`](@ref), alone or as a component of Turing's
`Gibbs`. Needs the AbstractMCMC, Distributions and LogDensityProblems
packages (`using Turing` loads them).

The prior is that of [`ParticleGibbsSampler`](@ref). `rand` draws from it.
It has no density with respect to Lebesgue measure; `logpdf` returns 0,
its density with respect to itself, so the log density a Turing model
reports excludes this prior and a sampler of `f` other than `PGBART` would
be wrong. To predict at new points, include them as rows of `X` and leave
them out of the likelihood; the prior (cutpoints and legal rules) is then
defined by all the rows.

# Example

```julia
using Turing, BayesianAdditiveRegressionTrees
@model function poisson_bart(X, y, prior)
    f ~ prior
    y .~ Poisson.(exp.(f))
end
prior = bart_prior(X; leaf_sd = 0.3, ntrees = 20)
chain = sample(poisson_bart(X, y, prior), externalsampler(PGBART(prior)), 1000)
```
"""
bart_prior(X; kwargs...) = _ppl_type(:BARTPriorDistribution)(_pg_ensemble(X; kwargs...))

"""
    PGBART(prior; nparticles = 10, batch = nothing,
           leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian)

The particle-Gibbs sampler of a [`bart_prior`](@ref) variable as an
`AbstractMCMC.AbstractSampler` on an `AbstractMCMC.LogDensityModel` whose
log density is that of the model with the tree variable as its parameter
vector. In Turing, wrap it with `externalsampler`, alone or in `Gibbs` with
other samplers for the other variables: `Gibbs(:f => externalsampler(PGBART(prior)),
:sigma => NUTS())`. `prior` must be the object the model draws the variable
from. One step replaces `batch` trees (default: all of them) as in
[`ParticleGibbsSampler`](@ref).

The chain starts from the prior draw that initialized the variable (Turing's
default) or, if the initial vector is constant, from single-leaf trees with
that constant split evenly; any other initial vector is refused, since it
cannot be mapped to trees. Between steps the vector must not be changed by
another component; that is checked.

# Example

```julia
using Turing, BayesianAdditiveRegressionTrees
@model function regression(X, y, prior)
    sigma ~ truncated(Normal(0, 1); lower = 0)
    f ~ prior
    y ~ MvNormal(f, sigma^2 * I)
end
prior = bart_prior(X; leaf_sd = 0.1, ntrees = 50)
sampler = Gibbs(:f => externalsampler(PGBART(prior)), :sigma => NUTS())
chain = sample(regression(X, y, prior), sampler, 1000)
```
"""
PGBART(prior; kwargs...) = _ppl_type(:PGBART)(prior; kwargs...)
