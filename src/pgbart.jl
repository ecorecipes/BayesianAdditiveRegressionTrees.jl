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

# The keywords of the subset-rule model (src/pgbart_subset.jl), which only
# `bart_particle_gibbs` offers.
const _PG_SUBSET_KEYWORDS = (
    :categorical, :ordered, :missing_level, :adjacency, :graph_cut,
    :nest_variables, :nest_option, :nest_levels,
)

function _pg_refuse_subset_keywords(caller::AbstractString, kwargs)
    for key in keys(kwargs)
        key in _PG_SUBSET_KEYWORDS || continue
        throw(
            NotImplementedError(
                "$key in $caller", repr(kwargs[key]),
                "subset split rules for categorical predictors through bart_particle_gibbs " *
                    "only; $caller grows trees with numeric cutpoint rules"
            )
        )
    end
    return nothing
end

# The prior of the ensemble: training design, tree prior, number of trees and
# leaf scale. Shared by the sampler and by the Distributions extension.
struct _PGEnsemble{T <: AbstractFloat, B <: Unsigned}
    data::BARTData{T, B}
    prior::TreePrior
    ntrees::Int
    leaf_sd::Float64
end

function _pg_ensemble(
        X; ntrees = 50, leaf_sd = nothing, alpha = 0.95, beta = 2.0,
        max_depth = nothing, min_leaf_n = 1, variable_weights = nothing, cutpoints = nothing,
        feature_names = nothing
    )
    X isa AbstractMatrix || throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations), got $(typeof(X)); a table " *
                "with categorical predictors is taken by bart_particle_gibbs, whose subset split " *
                "rules are selected by the keyword categorical"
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
    data = BARTData(
        X, zeros(size(X, 1)); cutpoints = cutpoints,
        feature_names = feature_names, response_transform = ResponseTransform(0.0, 1.0)
    )
    prior = TreePrior(;
        alpha = alpha, beta = beta, max_depth = max_depth,
        min_leaf_n = min_leaf_n, variable_weights = variable_weights
    )
    return _PGEnsemble(data, prior, m, Float64(sd))
end

# The prior of an ensemble with subset split rules (src/pgbart_subset.jl):
# the package's rule prior of the categorical-subset model (src/flex/rules.jl)
# on the predictors of `prior.layout`, the coded training rows, the number of
# trees and the leaf scale.
struct _PGSubsetEnsemble
    prior::_FlexRulePrior
    codes::Matrix{Int32}
    ntrees::Int
    leaf_sd::Float64
end

# The prior of an ensemble with linear leaves on a basis supplied by the
# caller (src/pgbart_linear.jl): training design, tree prior, number of
# trees, the basis at the training rows (n x d) and the prior covariance
# `Sigma0` of a leaf's coefficients (d x d).
struct _PGLinearEnsemble{T <: AbstractFloat, B <: Unsigned}
    data::BARTData{T, B}
    prior::TreePrior
    ntrees::Int
    basis::Matrix{Float64}
    leaf_covariance::Matrix{Float64}
end

# The leaf models of particle Gibbs: constant leaves, or linear leaves on a
# basis supplied by the caller (src/pgbart_linear.jl). PyMC-BART's "mix" is
# refused: its published material does not define it.
const _PG_LEAF_MODELS = (:constant, :linear_basis)

const _PG_MIX_REASON = "PyMC-BART's response = \"mix\" is not offered: its paper and API " *
    "reference say only that it chooses between constant and linear leaves at random, " *
    "without the probability of that choice, the covariates of a linear leaf or the " *
    "prior of its coefficients, so the model is not defined (decision 0021)"

# The leaf model from `leaf_model` (a symbol or string, or `nothing`: linear
# exactly when a basis is given) and `basis`.
function _pg_leaf_model(leaf_model, basis)
    model = leaf_model === nothing ? (basis === nothing ? :constant : :linear_basis) :
        leaf_model isa AbstractString ? Symbol(leaf_model) : leaf_model
    model === :mix && throw(
        ArgumentError(
            "leaf_model = $(repr(leaf_model)): " * _PG_MIX_REASON * "; use :constant, or " *
                ":linear_basis with a basis"
        )
    )
    (model isa Symbol && model in _PG_LEAF_MODELS) || throw(
        ArgumentError(
            "leaf_model must be :constant or :linear_basis (linear leaves on a basis " *
                "supplied as basis), got $(repr(leaf_model))" * (
                model === :linear ?
                    "; PyMC-BART's response = \"linear\" does not state its covariates or the " *
                    "prior of its coefficients, and the package's linear leaves are its own model " *
                    "on the basis the caller gives" : ""
            )
        )
    )
    model === :linear_basis && basis === nothing && throw(
        ArgumentError(
            "leaf_model = :linear_basis needs basis, a vector or a matrix with one row per " *
                "row of X"
        )
    )
    model === :constant && basis !== nothing && throw(
        ArgumentError(
            "a basis was given with leaf_model = :constant; linear leaves are " *
                "leaf_model = :linear_basis (the default when basis is given)"
        )
    )
    return model
end

# Callers that offer constant leaves only (`ParticleGibbsSampler`,
# `bart_prior`): `leaf_model = :constant` and no basis or leaf covariance.
function _pg_constant_only(caller::AbstractString, leaf_model, basis, leaf_covariance)
    model = _pg_leaf_model(leaf_model, basis)
    model === :constant && leaf_covariance === nothing && return nothing
    throw(
        NotImplementedError(
            "linear leaves in $caller",
            model === :constant ? "leaf_covariance given" : repr(model),
            "linear leaves through bart_particle_gibbs only; $caller has constant leaves"
        )
    )
end

# ─── Particles ──────────────────────────────────────────────────────────────

mutable struct _PGParticle{T <: AbstractFloat}
    state::TreeState{T}
    # Nodes waiting for their decision, first in first out: queue[head:end].
    queue::Vector{Int32}
    head::Int
    # The tree's value at every training row, output after output (length
    # n times the number of outputs the tree carries).
    g::Vector{T}
    loglik::Float64
    # Per node: log prior - log proposal of the values the node got when it
    # was created (summed over the outputs the tree carries).
    lq::Vector{Float64}
    # Node values of outputs 2, 3, ... of a tree that carries several
    # (several outputs with shared trees); 0 x capacity otherwise. Output 1
    # is in `state.tree.value`.
    extra::Matrix{T}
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
    if size(src.extra, 1) > 0
        size(dst.extra) == size(src.extra) ? copyto!(dst.extra, src.extra) :
            (dst.extra = copy(src.extra))
    end
    return dst
end

# Make room for node ids up to the tree's capacity in a matrix of extra
# node values.
function _pg_fit_extra(extra::Matrix{T}, cap::Int) where {T}
    size(extra, 2) >= cap && return extra
    grown = zeros(T, size(extra, 1), max(cap, 2 * size(extra, 2)))
    copyto!(view(grown, :, 1:size(extra, 2)), extra)
    return grown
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
                         noutputs = 1, separate_trees = false,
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

Several outputs (PyMC-BART's `shape`): with `noutputs = k > 1` the sum of
trees is an `n × k` matrix, `loglik` receives that matrix, and
[`fitted`](@ref) and `predict` return matrices. By default the trees are
shared (`separate_trees = false`): every tree has one structure and an
independent `N(0, leaf_sd^2)` value per output in each leaf. With
`separate_trees = true` each output has its own `ntrees` trees (tree `J`
belongs to output `(J - 1) ÷ ntrees + 1`); `batch` then counts trees of all
outputs, at most `k * ntrees`.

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
mutable struct ParticleGibbsSampler{T <: AbstractFloat, B <: Unsigned, R <: AbstractRNG}
    const ensemble::_PGEnsemble{T, B}
    # Any callable; replaced by `set_loglikelihood!`, so not a type parameter.
    loglik::Any
    const nparticles::Int
    # Trees replaced per step; `bart_particle_gibbs` may use another value
    # during burn-in (`batch = (burn-in, sampling)`).
    batch::Int
    const leaf_refresh::Symbol
    const leaf_proposal::Symbol
    # Several outputs: `noutputs` columns of the sum of trees; with shared
    # trees every tree carries a value per output (`tree_outputs ==
    # noutputs`), with separate trees each output has its own `ntrees` trees
    # (tree J belongs to output (J - 1) ÷ ntrees + 1) carrying one value.
    const noutputs::Int
    const separate_trees::Bool
    const tree_outputs::Int
    const trees::Vector{TreeState{T}}
    # Node values of outputs 2, 3, ... of each tree (shared trees only).
    const extras::Vector{Matrix{T}}
    # (n * tree_outputs) x (number of trees): the value of each tree at each
    # training row, output after output.
    const fits::Matrix{T}
    # The sum of trees, n x noutputs in column-major order.
    const mu::Vector{T}
    # Offset in `mu` of the tree being replaced (separate trees).
    offset::Int
    # Split-variable proposal (tuning-time adaptation): `nothing` draws the
    # split variable from the prior; otherwise from weights proportional to
    # `1 + rule_counts`, with the prior-to-proposal ratio in the particle
    # weights. `adapting` adds the split variables of every new tree to
    # `rule_counts`.
    rule_counts::Union{Nothing, Vector{Float64}}
    adapting::Bool
    # Always true; false drops the prior-to-proposal ratio of the split
    # variable (PyMC-BART's uncorrected adaptation), for the tests' negative
    # control only.
    rule_correction::Bool
    loglik_value::Float64
    const rng::R
    const seed::Union{Nothing, UInt64}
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
    # Proposal moments of the values of two new children, per output
    # (rows: left mean, left sd, right mean, right sd), and root values.
    const props::Matrix{Float64}
    const rootvals::Vector{T}
end

const _PG_WEIGHTS_REASON = "the likelihood is the caller's; write any weighting of the " *
    "observations into loglik"

function ParticleGibbsSampler(X, loglik; adapt_split_variables = false, kwargs...)
    adapt_split_variables === false || throw(
        ArgumentError(
            "adapt_split_variables = $(repr(adapt_split_variables)) is an option of " *
                "bart_particle_gibbs, which adapts during burn-in only and then fixes the " *
                "proposal; a ParticleGibbsSampler has no burn-in to end the adaptation"
        )
    )
    return _particle_gibbs_sampler(X, loglik; kwargs...)
end

function _particle_gibbs_sampler(
        X, loglik; ntrees = 50, leaf_sd = nothing, alpha = 0.95,
        beta = 2.0, max_depth = nothing, min_leaf_n = 1, variable_weights = nothing,
        cutpoints = nothing, feature_names = nothing, weights = nothing,
        weight_convention = nothing, leaf_model = nothing, basis = nothing,
        leaf_covariance = nothing, kwargs...
    )
    _pg_refuse_subset_keywords("ParticleGibbsSampler", kwargs)
    _pg_constant_only("ParticleGibbsSampler", leaf_model, basis, leaf_covariance)
    _refuse_observation_weights(
        "ParticleGibbsSampler", weights, weight_convention;
        planned = false, reason = _PG_WEIGHTS_REASON
    )
    ens = _pg_ensemble(
        X; ntrees = ntrees, leaf_sd = leaf_sd, alpha = alpha, beta = beta,
        max_depth = max_depth, min_leaf_n = min_leaf_n,
        variable_weights = variable_weights, cutpoints = cutpoints,
        feature_names = feature_names
    )
    return _pg_sampler(ens, loglik; kwargs...)
end

function _pg_sampler(
        ens::_PGEnsemble{T}, loglik; nparticles = 10, batch = nothing,
        leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian, seed = nothing,
        rng = nothing, trees = nothing, noutputs = 1, separate_trees::Bool = false,
        adapt_split_variables::Bool = false
    ) where {T}
    N = _check_integer("nparticles", nparticles; min = 2)
    k = _check_integer("noutputs", noutputs; min = 1)
    separate = separate_trees && k > 1
    m = ens.ntrees
    M = separate ? m * k : m                # trees in the sampler
    K = separate ? 1 : k                    # outputs carried by a tree
    b = batch === nothing ? M : _check_integer("batch", batch; min = 1)
    b <= M || throw(
        ArgumentError(
            "batch must be at most the number of trees, $M" *
                (separate ? " (ntrees = $m for each of $k outputs)" : "") * ", got $(repr(batch))"
        )
    )
    (trees === nothing || k == 1) || throw(
        ArgumentError(
            "starting trees can be supplied only with one output, got noutputs = $k"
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
    data = ens.data
    n, p = size(data.bins)
    root = TreeState(data, ens.prior)
    states = if trees === nothing
        [_copy_state(root) for _ in 1:M]
    else
        length(trees) == m || throw(
            ArgumentError(
                "trees must hold ntrees = $m tree states, got $(length(trees))"
            )
        )
        [_copy_state(t) for t in trees]
    end
    cap0 = length(root.tree.parent)
    extras = [zeros(T, K - 1, length(state.tree.parent)) for state in states]
    fits = zeros(T, n * K, M)
    for j in 1:M
        _pg_tree_values!(view(fits, 1:n, j), states[j])
    end
    mu = if separate
        total = zeros(T, n * k)
        for j in 1:M, i in axes(fits, 1)
            total[((j - 1) ÷ m) * n + i] += fits[i, j]
        end
        total
    else
        vec(sum(fits; dims = 2))
    end
    newparticle() = _PGParticle{T}(
        _copy_state(root), Int32[], 1, zeros(T, n * K), 0.0,
        zeros(cap0), zeros(T, K - 1, cap0)
    )
    rule_counts = adapt_split_variables ? zeros(p) : nothing
    s = ParticleGibbsSampler(
        ens, loglik, N, b, leaf_refresh, leaf_proposal, k, separate, K,
        states, extras, fits, mu, 0, rule_counts, adapt_split_variables, true, NaN, stream,
        realized, 1, 0, 0, 0, 0, [newparticle() for _ in 1:N],
        [newparticle() for _ in 1:N], root, zeros(T, n * k), zeros(T, n * k),
        zeros(T, n * K), zeros(N), zeros(Int, N), zeros(Int32, 1), zeros(Int32, p),
        zeros(Int32, p), _histogram_scratch(data), Vector{Int32}(undef, n), zeros(4, K),
        zeros(T, K)
    )
    s.loglik_value = _pg_loglik!(s, s.mu)
    return s
end

# The offset in `mu` of tree J, and the number of training rows.
@inline _pg_offset(s::ParticleGibbsSampler, J::Int) =
    s.separate_trees ? ((J - 1) ÷ s.ensemble.ntrees) * size(s.ensemble.data.bins, 1) : 0

function Base.show(io::IO, s::ParticleGibbsSampler{T}) where {T}
    n, p = size(s.ensemble.data.bins)
    print(
        io, "ParticleGibbsSampler{", T, "}(", n, " observations, ", p, " predictors, ",
        s.ensemble.ntrees, " trees, "
    )
    s.noutputs > 1 && print(
        io, s.noutputs, " outputs (",
        s.separate_trees ? "separate" : "shared", " trees), "
    )
    print(io, s.nparticles, " particles, ", s.nsteps, " steps)")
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

# `s` is a `ParticleGibbsSampler` or the subset-rule sampler of
# src/pgbart_subset.jl (`_PGSubsetSampler`), which has the fields read here.
function _pg_loglik!(s, mu::AbstractVector)
    s.nevaluations += 1
    # Several outputs: the likelihood sees the n x noutputs matrix.
    value = s.noutputs == 1 ? s.loglik(mu) :
        s.loglik(reshape(mu, size(s.ensemble.data.bins, 1), s.noutputs))
    value isa Real || throw(
        ArgumentError(
            "loglik must return a real number, got $(repr(value)) of type $(typeof(value))"
        )
    )
    isnan(value) && throw(
        ArgumentError(
            "loglik returned NaN; it must return a number or -Inf"
        )
    )
    return Float64(value)
end

# loglik(base + g), through the work vector; g covers the outputs of the
# tree being replaced, from `s.offset` on.
function _pg_loglik_at!(s, g::AbstractVector)
    work = s.work
    base = s.base
    if length(g) == length(work)
        @inbounds for i in eachindex(work)
            work[i] = base[i] + g[i]
        end
    else
        copyto!(work, base)
        off = s.offset
        @inbounds for i in eachindex(g)
            work[off + i] = base[off + i] + g[i]
        end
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

fitted(s::ParticleGibbsSampler) = s.noutputs == 1 ? copy(s.mu) :
    reshape(copy(s.mu), size(s.ensemble.data.bins, 1), s.noutputs)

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
    s.noutputs == 1 && return _pg_forest_predict(T, [state.tree for state in s.trees], bins)
    forest = _pg_output_forest(s)
    m = s.ensemble.ntrees
    return reduce(
        hcat, [
            _pg_forest_predict(T, view(forest, ((o - 1) * m + 1):(o * m)), bins)
                for o in 1:s.noutputs
        ]
    )
end

# The current trees as one scalar-valued tree per tree and output, output
# after output: tree j of output o at (o - 1) * ntrees + j. With shared trees
# the copies of a tree share its structure and differ in their values.
function _pg_output_forest(s::ParticleGibbsSampler{T}) where {T}
    s.tree_outputs == 1 && return [copy(state.tree) for state in s.trees]
    forest = Tree{T}[]
    for o in 1:s.noutputs, (J, state) in enumerate(s.trees)
        tree = copy(state.tree)
        if o > 1
            extra = s.extras[J]
            # Internal nodes hold zero, as in every tree of the package.
            for u in eachindex(tree.value)
                leaf = tree.used[u] && _is_leaf(tree, u) && u <= size(extra, 2)
                tree.value[u] = leaf ? extra[o - 1, u] : zero(T)
            end
        end
        push!(forest, tree)
    end
    return forest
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
    M = length(s.trees)
    for _ in 1:s.batch
        j = s.cursor
        _pg_update_tree!(s, rng, j)
        s.cursor = j == M ? 1 : j + 1
    end
    fill!(s.mu, zero(T))
    if s.separate_trees
        for j in 1:M
            off = _pg_offset(s, j)
            for i in axes(s.fits, 1)
                s.mu[off + i] += s.fits[i, j]
            end
        end
    else
        for j in 1:M, i in eachindex(s.mu)
            s.mu[i] += s.fits[i, j]
        end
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
# `off` selects the output: rows of output o are at (o - 1) * n + i in `g`.
function _pg_value_proposal(
        s, g::AbstractVector{T}, rows, v0::T, l0::Float64,
        off::Int = 0
    ) where {T}
    tau = s.ensemble.leaf_sd
    s.leaf_proposal === :prior && return (0.0, tau)
    h = tau
    for i in rows
        g[off + i] = v0 + h
    end
    lp = _pg_loglik_at!(s, g)
    for i in rows
        g[off + i] = v0 - h
    end
    lm = _pg_loglik_at!(s, g)
    for i in rows
        g[off + i] = v0
    end
    c = -(lp - 2 * l0 + lm) / h^2
    b = (lp - lm) / (2h)
    (isfinite(c) && isfinite(b) && c > 0) || return (0.0, tau)
    precision = c + 1 / tau^2
    return ((c * v0 + b) / precision, sqrt(1 / precision))
end

# log prior - log proposal of a value.
@inline _pg_log_ratio(v, m, sd, tau) = _pg_lognormal(v, 0.0, tau) - _pg_lognormal(v, m, sd)

function _pg_set_value!(
        particle::_PGParticle{T}, node::Int32, v::T, o::Int = 1,
        n::Int = 0
    ) where {T}
    state = particle.state
    if o == 1
        state.tree.value[node] = v
    else
        particle.extra[o - 1, node] = v
    end
    g = particle.g
    off = (o - 1) * n
    for i in _node_rows(state, node)
        g[off + i] = v
    end
    return particle
end

# Start a particle at the root with value `v` (and `s.rootvals[2:end]` for
# the other outputs of a tree that carries several), whose log prior - log
# proposal is `lq`.
function _pg_reset!(
        s::ParticleGibbsSampler{T}, particle::_PGParticle{T}, v::T,
        lq::Float64
    ) where {T}
    _copy_state!(particle.state, s.root)
    particle.state.tree.value[ROOT_NODE] = v
    empty!(particle.queue)
    push!(particle.queue, ROOT_NODE)
    particle.head = 1
    fill!(particle.g, v)
    K = s.tree_outputs
    if K > 1
        n = size(s.ensemble.data.bins, 1)
        particle.extra = _pg_fit_extra(particle.extra, length(particle.state.tree.parent))
        for o in 2:K
            w = s.rootvals[o]
            particle.extra[o - 1, ROOT_NODE] = w
            fill!(view(particle.g, ((o - 1) * n + 1):(o * n)), w)
        end
    end
    length(particle.lq) < length(particle.state.tree.parent) &&
        resize!(particle.lq, length(particle.state.tree.parent))
    particle.lq[ROOT_NODE] = lq
    particle.loglik = _pg_loglik_at!(s, particle.g)
    return particle
end

# Split leaf `node` of a particle with the rule (variable, cutpoint): the
# children hold the parent's value, so `g` and the likelihood are unchanged;
# they join the queue.
function _pg_split!(
        s::ParticleGibbsSampler{T}, particle::_PGParticle{T}, node::Int32,
        variable::Integer, cutpoint::Integer
    ) where {T}
    state = particle.state
    data = s.ensemble.data
    prior = s.ensemble.prior
    bins = data.bins
    count = Int(state.count[node])
    depth = Int(state.tree.depth[node])
    scratch = s.scratch
    v0 = state.tree.value[node]
    nleft = _split_into!(
        scratch, state.indices, Int(state.first[node]), count, bins,
        variable, cutpoint
    )
    left_splittable =
        _has_legal_rule(bins, view(scratch, 1:nleft), prior, depth + 1, s.hist)
    right_splittable =
        _has_legal_rule(bins, view(scratch, (nleft + 1):count), prior, depth + 1, s.hist)
    empty = _empty_leaf_stats(T)
    l, r = _apply_grow!(
        state, node, variable, cutpoint, scratch, nleft, left_splittable,
        right_splittable, empty, empty
    )
    state.tree.value[l] = v0
    state.tree.value[r] = v0
    cap = length(state.tree.parent)
    length(particle.lq) < cap && resize!(particle.lq, cap)
    if s.tree_outputs > 1
        particle.extra = _pg_fit_extra(particle.extra, cap)
        extra = particle.extra
        for o in 1:size(extra, 1)
            extra[o, l] = extra[o, node]
            extra[o, r] = extra[o, node]
        end
    end
    push!(particle.queue, l)
    push!(particle.queue, r)
    return (l, r)
end

# Give the two new children of `node` their values: proposals fitted at the
# state before the split (both children at the parent's values), then the
# values drawn, or the reference's values where given (`ref_l`, `ref_r`: node
# ids in `reference` whose values the children keep, 0 for a draw). With
# several outputs on the tree, every output's proposal is fitted at the
# state before the split and the values are drawn output after output.
# Returns the change of log prior - log proposal: the two children's terms
# less the parent's, whose values are no longer used (under the extended
# target their density is their proposal).
function _pg_children!(
        s::ParticleGibbsSampler{T}, rng::AbstractRNG,
        particle::_PGParticle{T}, node::Int32, l::Int32, r::Int32, reference::Tree{T},
        reference_extra::Matrix{T}, ref_l::Int32, ref_r::Int32
    ) where {T}
    state = particle.state
    l0 = particle.loglik
    tau = s.ensemble.leaf_sd
    K = s.tree_outputs
    n = size(s.ensemble.data.bins, 1)
    props = s.props
    for o in 1:K
        # The children hold the parent's values.
        v0 = o == 1 ? state.tree.value[l] : particle.extra[o - 1, l]
        off = (o - 1) * n
        props[1, o], props[2, o] =
            _pg_value_proposal(s, particle.g, _node_rows(state, l), v0, l0, off)
        props[3, o], props[4, o] =
            _pg_value_proposal(s, particle.g, _node_rows(state, r), v0, l0, off)
    end
    ql = 0.0
    qr = 0.0
    for o in 1:K
        ml, sl, mr, sr = props[1, o], props[2, o], props[3, o], props[4, o]
        vl = ref_l == 0 ? T(ml + sl * randn(rng)) :
            (o == 1 ? reference.value[ref_l] : reference_extra[o - 1, ref_l])
        vr = ref_r == 0 ? T(mr + sr * randn(rng)) :
            (o == 1 ? reference.value[ref_r] : reference_extra[o - 1, ref_r])
        ql += _pg_log_ratio(vl, ml, sl, tau)
        qr += _pg_log_ratio(vr, mr, sr, tau)
        _pg_set_value!(particle, l, vl, o, n)
        _pg_set_value!(particle, r, vr, o, n)
    end
    particle.lq[l] = ql
    particle.lq[r] = qr
    return ql + qr - particle.lq[node]
end

# The decision of the next node of a free particle: split from the prior,
# rule from the prior, values from the proposal. Returns the change of log
# prior - log proposal, or `nothing` if the node stays a leaf.
function _pg_propose!(
        s::ParticleGibbsSampler{T}, rng::AbstractRNG,
        particle::_PGParticle{T}
    ) where {T}
    node = particle.queue[particle.head]
    particle.head += 1
    state = particle.state
    state.splittable[node] || return nothing
    prior = s.ensemble.prior
    depth = Int(state.tree.depth[node])
    rand(rng) < _node_split(prior, depth, state.count[node]) || return nothing
    nvariables, weight_sum = _enumerate_legal!(
        s.legal_first, s.legal_count, s.hist,
        s.ensemble.data.bins, _node_rows(state, node), prior, depth
    )
    if s.rule_counts === nothing
        variable, cutpoint = _draw_rule(
            rng, prior, s.legal_first, s.legal_count,
            nvariables, weight_sum
        )
        dq = 0.0
    else
        variable = _pg_draw_adapted_variable(rng, s)
        cutpoint = _draw_cutpoint(rng, s.legal_first, s.legal_count, variable)
        dq = s.rule_correction ?
            _pg_rule_log_ratio(s, prior, variable, nvariables, weight_sum) : 0.0
    end
    l, r = _pg_split!(s, particle, node, variable, cutpoint)
    # No reference values are kept (ids 0), so the tree passed is not read.
    return dq + _pg_children!(
        s, rng, particle, node, l, r, s.root.tree, particle.extra,
        Int32(0), Int32(0)
    )
end

# Tuning-time adaptation of the split variable (an importance-corrected
# proposal; the target is unchanged). The proposal draws a variable with a
# legal rule at the node with probability proportional to 1 + its count of
# splits in the trees chosen while adapting; the cutpoint is then drawn as
# under the prior (uniform over the variable's legal cutpoints), so the
# ratio of prior to proposal is that of the variable alone.
function _pg_draw_adapted_variable(rng::AbstractRNG, s::ParticleGibbsSampler)
    counts = s.rule_counts
    total = 0.0
    for v in eachindex(s.legal_count)
        s.legal_count[v] > 0 && (total += 1 + counts[v])
    end
    target = rand(rng) * total
    cumulative = 0.0
    variable = 0
    for v in eachindex(s.legal_count)
        s.legal_count[v] > 0 || continue
        cumulative += 1 + counts[v]
        variable = v
        cumulative > target && break
    end
    return variable
end

# log P(variable) - log q(variable) at a node whose legal variables are in
# `s.legal_count` (P: the prior's variable probability; q: the adapted
# proposal of `_pg_draw_adapted_variable`).
function _pg_rule_log_ratio(
        s::ParticleGibbsSampler, prior::TreePrior, variable::Integer,
        nvariables::Int, weight_sum::Float64
    )
    lw = prior.log_weights
    logp = lw === nothing ? -log(nvariables) : lw[variable] - weight_sum
    counts = s.rule_counts
    total = 0.0
    for v in eachindex(s.legal_count)
        s.legal_count[v] > 0 && (total += 1 + counts[v])
    end
    return logp - log((1 + counts[variable]) / total)
end

# The decision of the next node of the reference particle: replay the
# reference tree. A child that is a leaf of the reference keeps its values; a
# child that is internal there gets fresh auxiliary values from its
# proposal, which is their conditional under the extended target. With an
# adapted split-variable proposal the replayed rule carries the same
# prior-to-proposal ratio as a proposed one.
function _pg_replay!(
        s::ParticleGibbsSampler{T}, rng::AbstractRNG,
        particle::_PGParticle{T}, reference::Tree{T}, reference_extra::Matrix{T}
    ) where {T}
    node = particle.queue[particle.head]
    particle.head += 1
    refnode = s.refnode
    u = refnode[node]
    _is_leaf(reference, u) && return nothing
    rl, rr = reference.left[u], reference.right[u]
    dq = 0.0
    if s.rule_counts !== nothing && s.rule_correction
        state = particle.state
        prior = s.ensemble.prior
        nvariables, weight_sum = _enumerate_legal!(
            s.legal_first, s.legal_count, s.hist,
            s.ensemble.data.bins, _node_rows(state, node), prior,
            Int(state.tree.depth[node])
        )
        dq = _pg_rule_log_ratio(s, prior, reference.variable[u], nvariables, weight_sum)
    end
    l, r = _pg_split!(s, particle, node, reference.variable[u], reference.cutpoint[u])
    cap = max(Int(l), Int(r))
    length(refnode) < cap && resize!(refnode, max(cap, 2 * length(refnode)))
    refnode[l] = rl
    refnode[r] = rr
    keep_l = _is_leaf(reference, rl) ? rl : Int32(0)
    keep_r = _is_leaf(reference, rr) ? rr : Int32(0)
    return dq + _pg_children!(
        s, rng, particle, node, l, r, reference, reference_extra,
        keep_l, keep_r
    )
end

# Draw an index in 1:N in proportion to exp.(logw), by inversion.
function _pg_draw_index(
        rng::AbstractRNG, logw::Vector{Float64}, top::Float64,
        total::Float64
    )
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
    # Unreachable after `_pg_weight_total`: the largest weight is exp(0) = 1.
    last == 0 && throw(
        NumericalStateError(
            "no particle has a positive weight (log weights $(repr(logw)))"
        )
    )
    return last
end

# The largest log weight and the total of exp(logw - top). A log weight is a
# number or -Inf: NaN, or +Inf (the increment of a particle whose log
# likelihood was -Inf at the previous stage and is now finite, which only the
# reference particle can carry forward), leaves the weights undefined, and is
# refused rather than resolved by a convention.
function _pg_weight_total(logw::Vector{Float64})
    top = maximum(logw)
    (isnan(top) || top == Inf) && throw(
        NumericalStateError(
            "a particle's log weight is $top (log weights $(repr(logw))): the conditional " *
                "SMC weights are undefined. +Inf is the weight of a particle whose log " *
                "likelihood was -Inf at the previous stage and is finite now (the reference " *
                "particle, whose intermediate nodes have fresh auxiliary values); the " *
                "likelihood must be positive wherever the proposals put mass"
        )
    )
    top == -Inf && throw(
        ArgumentError(
            "every particle has log likelihood -Inf; the likelihood gives probability zero " *
                "to every tree proposed, including the current one"
        )
    )
    total = 0.0
    for w in logw
        total += exp(w - top)
    end
    return top, total
end

# Replace tree j by conditional SMC, then refresh its leaves. With several
# outputs on separate trees the tree covers its output's block of `mu`
# (`s.offset`); with shared trees it covers all of `mu`.
function _pg_update_tree!(s::ParticleGibbsSampler{T}, rng::AbstractRNG, j::Int) where {T}
    n = size(s.ensemble.data.bins, 1)
    G = size(s.fits, 1)                  # n times the outputs the tree carries
    K = s.tree_outputs
    base = s.base
    off = _pg_offset(s, j)
    s.offset = off
    G == length(s.mu) || copyto!(base, s.mu)
    for i in 1:G
        base[off + i] = s.mu[off + i] - s.fits[i, j]
    end
    reference = s.trees[j].tree
    reference_extra = s.extras[j]
    particles = s.particles
    N = s.nparticles
    tau = s.ensemble.leaf_sd
    logw = s.logw
    # Stage 0: every particle is a root. The proposal of the root's values is
    # fitted once, with the tree at zero; the reference's root keeps its
    # values if it is a leaf, and otherwise draws auxiliary ones.
    zero_g = s.zero_g
    fill!(zero_g, zero(T))
    l_empty = s.leaf_proposal === :prior ? NaN : _pg_loglik_at!(s, zero_g)
    props = s.props
    for o in 1:K
        props[1, o], props[2, o] =
            _pg_value_proposal(s, zero_g, 1:n, zero(T), l_empty, (o - 1) * n)
    end
    root_leaf = _is_leaf(reference, ROOT_NODE)
    rootvals = s.rootvals
    for i in 1:N
        lq = 0.0
        for o in 1:K
            m0, sd0 = props[1, o], props[2, o]
            v = (i == 1 && root_leaf) ?
                (o == 1 ? reference.value[ROOT_NODE] : reference_extra[o - 1, ROOT_NODE]) :
                T(m0 + sd0 * randn(rng))
            rootvals[o] = v
            lq += _pg_log_ratio(v, m0, sd0, tau)
        end
        _pg_reset!(s, particles[i], rootvals[1], lq)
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
            dq = i == 1 ? _pg_replay!(s, rng, particle, reference, reference_extra) :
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
    if K > 1
        s.extras[j] = copy(chosen.extra)
    end
    copyto!(view(s.fits, :, j), chosen.g)
    if s.adapting
        # Tuning-time adaptation: count the split variables of the new tree.
        tree = s.trees[j].tree
        for node in internal_nodes(tree)
            s.rule_counts[tree.variable[node]] += 1
        end
    end
    loglik = chosen.loglik
    if s.leaf_refresh === :elliptical_slice
        loglik = _pg_elliptical_slice!(s, rng, j, loglik)
    end
    for i in 1:G
        s.mu[off + i] = base[off + i] + s.fits[i, j]
    end
    return s
end

# One elliptical slice step (Murray, Adams and MacKay 2010, figure 2) on the
# leaf values of tree j (of every output it carries) under their
# N(0, leaf_sd^2) prior, the other trees fixed. `loglik` is the current
# value of loglik(base + g_j).
function _pg_elliptical_slice!(
        s::ParticleGibbsSampler{T}, rng::AbstractRNG, j::Int,
        loglik::Float64
    ) where {T}
    state = s.trees[j]
    tree = state.tree
    extra = s.extras[j]
    K = s.tree_outputs
    n = size(s.ensemble.data.bins, 1)
    leaves_ids = Int32[
        node for node in _node_ids(tree)
            if tree.used[node] && _is_leaf(tree, node)
    ]
    L = length(leaves_ids)
    # Values output after output: entry (o - 1) * L + a is leaf a, output o.
    current = T[o == 1 ? tree.value[u] : extra[o - 1, u] for o in 1:K for u in leaves_ids]
    nu = T[_pg_leaf_draw(rng, s.ensemble.leaf_sd, T) for _ in 1:(L * K)]
    threshold = loglik + log(rand(rng))
    theta = 2pi * rand(rng)
    lo, hi = theta - 2pi, theta
    g = view(s.fits, :, j)
    proposal = similar(current)
    function place!(values)
        for o in 1:K, (a, u) in enumerate(leaves_ids)
            v = values[(o - 1) * L + a]
            off = (o - 1) * n
            for i in _node_rows(state, u)
                g[off + i] = v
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
            for o in 1:K, (a, u) in enumerate(leaves_ids)
                v = proposal[(o - 1) * L + a]
                o == 1 ? (tree.value[u] = v) : (extra[o - 1, u] = v)
            end
            return value
        end
        theta < 0 ? (lo = theta) : (hi = theta)
        if hi - lo < 1.0e-12
            # The bracket has shrunk onto the current point (theta = 0),
            # which always satisfies the slice; restore it exactly.
            place!(current)
            return loglik
        end
        theta = lo + (hi - lo) * rand(rng)
    end
    return
end

# ─── Fits ───────────────────────────────────────────────────────────────────

"""
    ParticleGibbsFit

The result of [`bart_particle_gibbs`](@ref): saved draws of the sum of trees at the
training rows (`draws`, observations by draws, `nsave * nchains` columns with
chain `c` in columns `(c - 1) * nsave + 1` to `c * nsave`), the saved forests
for prediction at new rows (in the same order), and the settings. `fitted(fit)` is the posterior
mean at the training rows and `predict(fit, X)` the draws at new rows.

With several outputs (`noutputs > 1`) a column of `draws` is the `n × noutputs`
matrix of the sum of trees in column-major order, and a saved forest holds
`ntrees` trees per output, output after output (tree `j` of output `o` at
`(o - 1) * ntrees + j`); with shared trees (`separate_trees = false`) the
trees of the outputs have the same structures and differ in their values.
`tuning_batch` is the batch of the burn-in when it differed from `batch`,
and `split_proposal` the adapted split-variable proposal weights of each
chain (`p × nchains`) when `adapt_split_variables` was set.

A fit with subset split rules (`bart_particle_gibbs(...; categorical)`) keeps
its saved trees in `subset_forests` (`forests` is then empty) and its
predictors and rule prior in `ensemble`; it is a `ParticleGibbsFit{Float64,
UInt8}`, the second parameter (the bin type of a cutpoint fit) being unused.

A fit with linear leaves (`bart_particle_gibbs(...; basis)`) keeps the tree
structures in `forests` (their `value` fields are zero), the coefficients of
their nodes in `leaf_coefficients` (draw by draw, tree by tree, a `d × nodes`
matrix), and the training basis and the prior covariance of a leaf's
coefficients in `ensemble` (`ensemble.basis`, `ensemble.leaf_covariance`);
it is predicted with `predict(fit, X, basis)`.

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
struct ParticleGibbsFit{T <: AbstractFloat, B <: Unsigned}
    ensemble::Union{_PGEnsemble{T, B}, _PGSubsetEnsemble, _PGLinearEnsemble{T, B}}
    draws::Matrix{T}
    forests::Vector{Vector{Tree{T}}}
    nparticles::Int
    batch::Int
    leaf_refresh::Symbol
    nburn::Int
    nthin::Int
    seed::Union{Nothing, UInt64}
    kept_fraction::Float64
    nchains::Int
    # Fit format 5 (backlog gap 10).
    noutputs::Int
    separate_trees::Bool
    tuning_batch::Union{Nothing, Int}
    split_proposal::Union{Nothing, Matrix{Float64}}
    # Fit format 7 (backlog gap 10, subset split rules): the saved trees of a
    # fit with subset split rules, whose `ensemble` is then a
    # `_PGSubsetEnsemble`; `nothing` for a fit with cutpoint rules.
    subset_forests::Union{Nothing, Vector{Vector{_FlexTree}}}
    # Fit format 11 (backlog gap 10, linear leaves): the coefficients of the
    # nodes of every saved tree (draw by draw, tree by tree, `d × nodes`) of
    # a fit with linear leaves, whose `ensemble` is then a
    # `_PGLinearEnsemble`; `nothing` for constant leaves.
    leaf_coefficients::Union{Nothing, Vector{Vector{Matrix{Float64}}}}
end

# The ensemble of a fit: cutpoint rules on binned predictors, or subset rules
# (src/pgbart_subset.jl). Declared as a union so that one fit type holds both.
_pg_is_subset(fit::ParticleGibbsFit) = fit.subset_forests !== nothing
_pg_is_linear(fit::ParticleGibbsFit) = fit.leaf_coefficients !== nothing

# The type parameters of a fit from its ensemble.
_pg_type_parameters(::Union{_PGEnsemble{T, B}, _PGLinearEnsemble{T, B}}) where {T, B} = (T, B)

# The saved forests of either kind, draw by draw.
_pg_forests(fit::ParticleGibbsFit) = _pg_is_subset(fit) ? fit.subset_forests : fit.forests

function Base.show(io::IO, fit::ParticleGibbsFit{T}) where {T}
    print(
        io, "ParticleGibbsFit(", _draws_label(size(fit.draws, 2) ÷ fit.nchains, fit.nchains),
        ", ", fit.ensemble.ntrees, " trees, "
    )
    fit.noutputs > 1 && print(
        io, fit.noutputs, " outputs (",
        fit.separate_trees ? "separate" : "shared", " trees), "
    )
    _pg_is_subset(fit) && print(io, "subset rules, ")
    _pg_is_linear(fit) && print(
        io, "linear leaves on ", size(fit.ensemble.basis, 2),
        " basis columns, "
    )
    print(io, fit.nparticles, " particles, ", T, ")")
    return nothing
end

"""
    bart_particle_gibbs(X, loglik; leaf_sd, nburn = 200, nsave = 1000, nthin = 1,
            nchains = 1, batch = nothing, adapt_split_variables = false,
            categorical = nothing, basis = nothing, leaf_model = nothing,
            leaf_covariance = nothing, seed = nothing, rng = nothing,
            kwargs...) -> ParticleGibbsFit

Run a [`ParticleGibbsSampler`](@ref) (every other keyword is passed to it)
for `nburn` steps and then save `nsave` draws, one every `nthin` steps, of
the sum of trees at the training rows and of the forest. Returns a
[`ParticleGibbsFit`](@ref).

Two options act on the burn-in only, the tuning phase of PyMC-BART:

- `batch = (b_burnin, b_sampling)` replaces `b_burnin` trees per step during
  the burn-in and `b_sampling` afterwards (an integer is used for both;
  default all the trees). Any batch leaves the posterior invariant.
- `adapt_split_variables = true` draws the split variable of a new node
  from a proposal with weights `1 + c_v`, `c_v` the number of splits on
  variable `v` in the trees chosen so far in the burn-in (cutpoints as under
  the prior), and puts the ratio of the prior's variable probability to the
  proposal's in the particle weights. Every value of the weights gives a
  kernel that leaves the posterior invariant; the counts stop at the end of
  the burn-in, so the saved draws come from one fixed kernel. The prior is
  not changed. PyMC-BART instead draws split variables from its adapted
  proportions without a correction, which changes the prior; that is not
  offered. Needs `nburn > 0`.

# Subset split rules for categorical predictors

Naming the unordered categorical columns in `categorical` (a name or a
vector of names, possibly empty), or passing `X` as a Tables.jl table,
selects trees whose rules split a categorical predictor by a **subset of its
levels** (PyMC-BART's `SubsetSplitRule`). The tree prior is then that of
[`bart_flex`](@ref), with its keywords and their meaning there: `categorical`,
`ordered`, `missing_level`, `adjacency`, `graph_cut`, `nest_variables`,
`nest_option`, `nest_levels`, `alpha`, `beta` and `cutpoints`. A node at
depth `d` splits with probability `alpha (1 + d)^(-beta)` when it has a rule;
the variable is uniform over the predictors with a rule there; a numeric
cutpoint is uniform over the grid points inside the interval its ancestors
leave; a categorical rule sends a uniformly chosen proper subset of the
levels that reach the node left (or a cut of the level graph of a network
predictor). The rules do not depend on the rows, so a leaf may hold no
training row. Particles draw structures and rules from this prior, and the
reference particle replays the current tree's rules. `max_depth`,
`min_leaf_n`, `variable_weights`, `feature_names` and starting `trees` are
options of the cutpoint prior and are refused, as are several outputs and
`adapt_split_variables` (not implemented with subset rules). `predict`
takes rows in the form of `X` (a table with the same columns, or a matrix),
and an unseen categorical level is an error. Subset rules are not offered by
[`ParticleGibbsSampler`](@ref) or Turing's [`PGBART`](@ref).

# Linear leaves on a basis

Passing `basis` (a matrix with one row per row of `X` and `d` columns, or a
vector for one column), or `leaf_model = :linear_basis`, gives every leaf a
vector of `d` coefficients: the sum of trees at row `i` is
`mu_i = sum_j basis[i, :]' * beta_j`, `beta_j` the coefficients of the leaf
of tree `j` that the row reaches. This is the leaf model of
[`bart_basis`](@ref) with the caller's likelihood: the coefficients of each
leaf are independently `N(0, Sigma0)`, with `Sigma0` given as
`leaf_covariance` (`d × d`, positive definite) or as `leaf_sd` (then
`leaf_sd^2` times the identity), in units of `mu` per unit of the basis. The
basis is the caller's and the same for every tree; nothing is added to it,
so an intercept is a column of ones. A new node's coefficients are proposed
from the prior (`leaf_proposal = :prior`) or, by default, from the prior
times a Gaussian fitted to the log likelihood around the parent's
coefficients by central finite differences (`2d + 2d(d - 1)` evaluations per node);
for a Gaussian likelihood that proposal is the conjugate update of
`bart_basis`. Either way the proposal's density enters the particle weights,
and the elliptical slice refresh acts on all the coefficients of the chosen
tree. Prediction needs the basis at the new rows: `predict(fit, X, basis)`
and `credible_interval(fit, X, basis)`.

This is the package's own model. PyMC-BART's `response = "linear"` is not
reproduced (its published material does not state the covariates of a
linear leaf, the prior of its coefficients or how they are drawn), and no
parity with it is claimed. `leaf_model = :mix` (PyMC-BART's `"mix"`, which
chooses constant or linear leaves "at random" with no stated probability) is
refused with an `ArgumentError`. With linear leaves, several outputs
(`noutputs`, `separate_trees`), starting `trees`, `adapt_split_variables`
and subset split rules are not implemented (`NotImplementedError`);
[`ParticleGibbsSampler`](@ref) and [`bart_prior`](@ref) have constant leaves
only, and [`submodel_importance`](@ref) refuses a fit with linear leaves.

# Chains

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

julia> Xc = (group = repeat(["a", "b", "c", "d"], 10),);        # subset split rules

julia> yc = [g in ("a", "c") ? 1 : 0 for g in Xc.group];

julia> fitc = bart_particle_gibbs(Xc, mu -> sum(@. yc * mu - log1p(exp(mu))); leaf_sd = 0.5,
           ntrees = 10, nburn = 100, nsave = 100, seed = 4)
ParticleGibbsFit(100 draws, 10 trees, subset rules, 10 particles, Float64)

julia> f = predict(fitc, (group = ["a", "b", "c", "d"],)); f[1] > f[2] && f[3] > f[4]
true
```
"""
function bart_particle_gibbs(
        X, loglik; nburn = 200, nsave = 1000, nthin = 1, nchains = 1,
        seed = nothing, rng = nothing, weights = nothing, weight_convention = nothing,
        batch = nothing, adapt_split_variables = false, leaf_model = nothing, basis = nothing,
        leaf_covariance = nothing, kwargs...
    )
    _refuse_observation_weights(
        "bart_particle_gibbs", weights, weight_convention;
        planned = false, reason = _PG_WEIGHTS_REASON
    )
    # Linear leaves on a basis (src/pgbart_linear.jl): selected by `basis`.
    linear = _pg_leaf_model(leaf_model, basis) === :linear_basis
    (linear || leaf_covariance === nothing) || throw(
        ArgumentError(
            "leaf_covariance is the prior covariance of the coefficients of linear leaves, " *
                "which are selected by giving basis; with constant leaves the prior is leaf_sd"
        )
    )
    # Subset split rules (src/pgbart_subset.jl): selected by `categorical` or
    # by a table `X`.
    subset = !(X isa AbstractMatrix) || get(kwargs, :categorical, nothing) !== nothing
    (linear && subset) && throw(
        NotImplementedError(
            "linear leaves with subset split rules", "a basis with " *
                (X isa AbstractMatrix ? "categorical" : "a table X"),
            "linear leaves with cutpoint rules (a matrix X and no categorical)"
        )
    )
    (linear && adapt_split_variables === true) && throw(
        NotImplementedError(
            "adapt_split_variables with linear leaves", "true",
            "false (the adapted split-variable proposal is implemented for constant leaves)"
        )
    )
    if !subset
        for key in keys(kwargs)
            key in _PG_SUBSET_KEYWORDS && throw(
                ArgumentError(
                    "$key = $(repr(kwargs[key])) is an option of the subset split rules, " *
                        "which are selected by naming the categorical columns in categorical (or " *
                        "by passing X as a table); X is a matrix and categorical was not given"
                )
            )
        end
    end
    burn = _check_integer("nburn", nburn; min = 0)
    save = _check_integer("nsave", nsave; min = 1)
    thin = _check_integer("nthin", nthin; min = 1)
    chains = _check_integer("nchains", nchains; min = 1)
    adapt_split_variables isa Bool || throw(
        ArgumentError(
            "adapt_split_variables must be true or false, got $(repr(adapt_split_variables))"
        )
    )
    (subset && adapt_split_variables) && throw(
        NotImplementedError(
            "adapt_split_variables with subset split rules", "true",
            "false (the adapted split-variable proposal is implemented for cutpoint rules)"
        )
    )
    (adapt_split_variables && burn == 0) && throw(
        ArgumentError(
            "adapt_split_variables = true adapts during the burn-in, and nburn = 0"
        )
    )
    batch_burn, batch_save = if batch isa Tuple
        length(batch) == 2 || throw(
            ArgumentError(
                "batch must be nothing, an integer or a tuple (burn-in, sampling), got " *
                    "$(repr(batch))"
            )
        )
        batch
    else
        (batch, batch)
    end
    make = if subset
        ensemble, options = _pgs_ensemble(X; kwargs...)
        streams, realized = _chain_streams(seed, rng, chains)
        c -> _pgs_sampler(ensemble, loglik; rng = streams[c], batch = batch_burn, options...)
    elseif linear
        ensemble, options = _pgl_ensemble(
            X, basis; leaf_covariance = leaf_covariance,
            kwargs...
        )
        streams, realized = _chain_streams(seed, rng, chains)
        c -> _pgl_sampler(ensemble, loglik; rng = streams[c], batch = batch_burn, options...)
    else
        streams, realized = _chain_streams(seed, rng, chains)
        c -> _particle_gibbs_sampler(
            X, loglik; rng = streams[c], batch = batch_burn,
            adapt_split_variables = adapt_split_variables, kwargs...
        )
    end
    first_sampler = make(1)
    M = length(first_sampler.trees)
    b_save = batch_save === nothing ? M : _check_integer("batch", batch_save; min = 1)
    b_save <= M || throw(
        ArgumentError(
            "batch must be at most the number of trees, $M, got $(repr(batch))"
        )
    )
    function run_chain(c)
        local s = c == 1 ? first_sampler : make(c)
        _pg_advance!(s, burn)
        s.batch = b_save
        s isa ParticleGibbsSampler && (s.adapting = false)
        local N = length(s.mu)
        local draws = Matrix{eltype(s.mu)}(undef, N, save)
        local forests = Vector{_pg_forest_type(s)}(undef, save)
        local updates0, kept0 = s.nupdates, s.nkept
        for d in 1:save
            _pg_advance!(s, thin)
            draws[:, d] = s.mu
            forests[d] = _pg_saved_forest(s)
        end
        # `local`: `weights` is also a keyword of this function, and without
        # it the chains' tasks would share one variable.
        local weights = (s isa ParticleGibbsSampler && s.rule_counts !== nothing) ?
            1 .+ s.rule_counts : nothing
        return (
            draws = draws, forests = forests, updates = s.nupdates - updates0,
            kept = s.nkept - kept0, weights = weights,
        )
    end
    parts = _run_chains(run_chain, chains)
    s1 = first_sampler
    kept = sum(p.kept for p in parts) / max(sum(p.updates for p in parts), 1)
    b_burn = batch_burn === nothing ? M : batch_burn
    tuning = b_burn == b_save ? nothing : Int(b_burn)
    # Names not used inside `run_chain`, whose locals the chains' tasks
    # would otherwise share.
    pooled_draws = _pool_chains_last([p.draws for p in parts])
    pooled_forests = _pool_chains([p.forests for p in parts])
    if subset
        return ParticleGibbsFit{Float64, UInt8}(
            s1.ensemble, pooled_draws,
            Vector{Tree{Float64}}[], s1.nparticles, b_save, s1.leaf_refresh, burn, thin,
            realized, kept, chains, 1, false, tuning, nothing, pooled_forests, nothing
        )
    end
    if linear
        T1, B1 = _pg_type_parameters(s1.ensemble)
        return ParticleGibbsFit{T1, B1}(
            s1.ensemble, pooled_draws,
            Vector{Tree{T1}}[f[1] for f in pooled_forests], s1.nparticles, b_save,
            s1.leaf_refresh, burn, thin, realized, kept, chains, 1, false, tuning, nothing,
            nothing, Vector{Matrix{Float64}}[f[2] for f in pooled_forests]
        )
    end
    proposal = adapt_split_variables ? reduce(hcat, [p.weights for p in parts]) : nothing
    T, B = _pg_type_parameters(s1.ensemble)
    return ParticleGibbsFit{T, B}(
        s1.ensemble, pooled_draws, pooled_forests, s1.nparticles, b_save,
        s1.leaf_refresh, burn, thin, realized, kept, chains, s1.noutputs, s1.separate_trees,
        tuning, proposal, nothing, nothing
    )
end

# Run steps of either sampler, and the forest it saves at a draw.
_pg_advance!(s::ParticleGibbsSampler, nsteps) = sample!(s, nsteps)
_pg_forest_type(::ParticleGibbsSampler{T}) where {T} = Vector{Tree{T}}
_pg_saved_forest(s::ParticleGibbsSampler) = _pg_output_forest(s)

"""
    fitted(fit::ParticleGibbsFit)

The posterior mean of the sum of trees at the training rows: a vector, or
with several outputs an `n × noutputs` matrix.
"""
function fitted(fit::ParticleGibbsFit)
    mean = vec(sum(fit.draws; dims = 2)) ./ size(fit.draws, 2)
    fit.noutputs == 1 && return mean
    return reshape(mean, :, fit.noutputs)
end

"""
    predict(fit::ParticleGibbsFit, X; draws = false)

The sum of trees at the rows of `X` (on the scale of the caller's
likelihood): the posterior mean, a vector with one element per row, or with
`draws = true` the saved draws, an array of size `(nsave, nchains, nrows)`,
as for the other fit types. With several outputs the mean is an
`nrows × noutputs` matrix and the draws an array
`(nsave, nchains, nrows, noutputs)`. `fit.draws` holds the draws at the
training rows, rows by draws.
"""
function predict(fit::ParticleGibbsFit{T}, X; draws::Bool = false) where {T}
    out = _pg_mean_draws(fit, X)
    draws && return out
    mean = sum(out; dims = (1, 2)) ./ length(_pg_forests(fit))
    return fit.noutputs == 1 ? vec(mean) : dropdims(mean; dims = (1, 2))
end

function _pg_mean_draws(fit::ParticleGibbsFit{T}, X) where {T}
    _pg_is_subset(fit) && return _pgs_mean_draws(fit, X)
    _pg_is_linear(fit) && throw(
        ArgumentError(
            "this particle-Gibbs fit has linear leaves: its prediction needs the basis at the " *
                "new rows, predict(fit, X, basis) or credible_interval(fit, X, basis)"
        )
    )
    bins = bin_predictors(fit.ensemble.data, X)
    nsave = length(fit.forests) ÷ fit.nchains
    k = fit.noutputs
    m = fit.ensemble.ntrees
    if k == 1
        out = Array{T, 3}(undef, nsave, fit.nchains, size(bins, 1))
        for (index, forest) in enumerate(fit.forests)
            c, d = divrem(index - 1, nsave)
            out[d + 1, c + 1, :] = _pg_forest_predict(T, forest, bins)
        end
        return out
    end
    out = Array{T, 4}(undef, nsave, fit.nchains, size(bins, 1), k)
    for (index, forest) in enumerate(fit.forests)
        c, d = divrem(index - 1, nsave)
        for o in 1:k
            out[d + 1, c + 1, :, o] = _pg_forest_predict(T, view(forest, ((o - 1) * m + 1):(o * m)), bins)
        end
    end
    return out
end

"""
    credible_interval(fit::ParticleGibbsFit, X; level = 0.95) -> (; lower, upper)

The equal-tailed `level` credible interval of the sum of trees at the rows of
`X` (on the scale of the caller's likelihood), from the draws pooled over
chains: vectors, or `nrows × noutputs` matrices with several outputs. There
is no predictive interval: the likelihood is the caller's.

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

"""
    predict(fit::ParticleGibbsFit, X, basis; draws = false)
    credible_interval(fit::ParticleGibbsFit, X, basis; level = 0.95)

Prediction and credible intervals for a fit with linear leaves
(`bart_particle_gibbs(...; basis)`): `basis` holds the basis at the rows of
`X` (one row per row of `X`, the columns of the training basis; a vector is
one column). The sum of trees at row `i` is `sum_j basis[i, :]' * beta_j`,
`beta_j` the coefficients of the leaf of tree `j` that the row reaches. The
results have the shapes of `predict(fit, X)` and `credible_interval(fit, X)`
for constant leaves (one output). A fit with constant leaves
takes no basis.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(range(0, 1; length = 30)), 30, 1); W = [ones(30) X[:, 1]];

julia> y = ifelse.(X[:, 1] .< 0.5, 1.0, -1.0) .+ 2 .* X[:, 1];

julia> fit = bart_particle_gibbs(X, mu -> -sum(abs2, y .- mu) / 0.02; basis = W,
           leaf_sd = 1.0, ntrees = 5, nburn = 50, nsave = 50, seed = 1);

julia> f = predict(fit, X, W); maximum(abs, f .- y) < 0.5
true

julia> ci = credible_interval(fit, X[1:2, :], W[1:2, :]); all(ci.lower .<= ci.upper)
true
```
"""
function predict(fit::ParticleGibbsFit, X, basis; draws::Bool = false)
    out = _pgl_draws(fit, X, basis)
    draws && return out
    return vec(sum(out; dims = (1, 2)) ./ length(fit.forests))
end

credible_interval(fit::ParticleGibbsFit, X, basis; level = 0.95) =
    _draws_interval(_pgl_draws(fit, X, basis), level)

function _pgl_draws(fit::ParticleGibbsFit, X, basis)
    _pg_is_linear(fit) || throw(
        ArgumentError(
            "this particle-Gibbs fit has constant leaves and takes no basis; use " *
                "predict(fit, X) or credible_interval(fit, X)"
        )
    )
    return _pgl_mean_draws(fit, X, basis)
end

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

const _PPL_TYPES = Dict{Symbol, Type}()

function _ppl_type(name::Symbol)
    haskey(_PPL_TYPES, name) || throw(
        ArgumentError(
            "$name needs the AbstractMCMC, Distributions and LogDensityProblems packages: " *
                "run `using Turing` (which loads all three), or load them directly, first"
        )
    )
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
function bart_prior(
        X; leaf_model = nothing, basis = nothing, leaf_covariance = nothing,
        kwargs...
    )
    _pg_refuse_subset_keywords("bart_prior", kwargs)
    _pg_constant_only("bart_prior", leaf_model, basis, leaf_covariance)
    return _ppl_type(:BARTPriorDistribution)(_pg_ensemble(X; kwargs...))
end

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
