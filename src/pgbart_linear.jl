# Particle Gibbs with linear leaves on a basis supplied by the caller
# (backlog gap 10, item 4; decision 0021, item 1), selected in
# `bart_particle_gibbs` by `basis` (or `leaf_model = :linear_basis`).
#
# The model is the package's own, not PyMC-BART's. PyMC-BART's
# `response = "linear"` fits "a linear regression" at each leaf, but its
# paper and API reference (Quiroga et al. 2022, arXiv:2206.03619; PyMC-BART
# 0.13.1) do not state the covariates, the prior of the coefficients or how
# they are drawn, so nothing here claims to reproduce it, and its `"mix"`
# (constant or linear "at random", with no stated probability) is refused.
# No PyMC-BART or bartrs source was read. The provenance record is design note
# provenance/particle-gibbs-linear-leaves.
#
# The model. A basis W (n x d, supplied by the caller, the same for every
# tree) and
#
#     mu_i = sum_j w_i' beta_{j, l_j(x_i)},   beta_{j, l} ~ N(0, Sigma0),
#
# independently over trees and leaves, with the package's tree prior
# (`TreePrior`, cutpoint rules) and the likelihood `exp(loglik(mu))`. This is
# the leaf model of `bart_basis` (src/leafregression.jl: the prior of a
# leaf's coefficients, and for a Gaussian likelihood its conjugate update
# N(P^-1 b, P^-1), P = Sigma0^-1 + W_S'W_S / v, b = W_S'r_S / v), with the
# caller's likelihood in place of the Gaussian one. With W a column of ones
# and Sigma0 = leaf_sd^2 it is the constant-leaf model of src/pgbart.jl.
#
# The sampler is the conditional sequential Monte Carlo of src/pgbart.jl
# (Lakshminarayanan, Roy and Teh 2015; Andrieu, Doucet and Holenstein 2010)
# with the coefficient vector of a node in place of its value. A new node's
# coefficients are drawn from a proposal q_u that may depend on the
# particle's history; its density enters the weights (log prior - log
# proposal), the coefficients of a node that splits are auxiliary variables
# with density q_u under the extended target, and the reference particle's
# internal nodes get fresh auxiliary coefficients, exactly as for scalar
# values. Proposals:
#
# - `:prior`: N(0, Sigma0).
# - `:local_gaussian` (default): the prior times the Gaussian whose log
#   density matches a quadratic fitted to the log likelihood as a function of
#   the node's coefficients beta around their current value beta0 (the
#   parent's): the gradient and Hessian by central finite differences with
#   steps h_k = sqrt(Sigma0[k, k]) along each coordinate, the mixed partials
#   by the four-point rule (f(+h_k, +h_l) - f(+h_k, -h_l) - f(-h_k, +h_l)
#   + f(-h_k, -h_l)) / (4 h_k h_l), so every entry has error O(h^2)
#   (2d + 2d(d - 1) evaluations besides the known one at beta0). With
#   C = -Hessian, the proposal is N(m, P^-1), P = C + Sigma0^-1,
#   m = P^-1 (C beta0 + gradient). A quadratic log likelihood is fitted
#   exactly, so for a Gaussian likelihood this is the conjugate update of
#   `bart_basis` above (up to rounding). If C is not positive semidefinite
#   (up to sqrt(eps) of Sigma0^-1) or a value is not finite, the proposal is
#   the prior. Any proposal is exact: its density is in the weights, but an
#   indefinite C (until 2026-12, when the mixed partials were one-sided, with
#   error O(h), a concave log likelihood gave one) once made P nearly
#   singular, with a mean so far out that every particle's log likelihood
#   was -Inf. (With d = 1 and W = 1
#   the fit is the three-point one of src/pgbart.jl, whose fallback is taken
#   when C <= 0, here when C < -sqrt(eps) Sigma0^-1.)
#
# After the CSMC choice the coefficients of the chosen tree are refreshed by
# one elliptical slice step (Murray, Adams and MacKay 2010) under their
# N(0, Sigma0) prior (default), or not (`leaf_refresh = :none`).

using LinearAlgebra: UpperTriangular, diag, dot

mutable struct _PGLinearParticle
    state::TreeState{Float64}
    queue::Vector{Int32}
    head::Int
    # The tree's value at every training row.
    g::Vector{Float64}
    loglik::Float64
    # Per node: log prior - log proposal of the coefficients it got when it
    # was created.
    lq::Vector{Float64}
    # d x capacity: the coefficients of every node.
    coef::Matrix{Float64}
end

_pg_active(p::_PGLinearParticle) = p.head <= length(p.queue)

function _pgl_fit_coef(coef::Matrix{Float64}, cap::Int)
    size(coef, 2) >= cap && return coef
    grown = zeros(size(coef, 1), max(cap, 2 * size(coef, 2)))
    copyto!(view(grown, :, 1:size(coef, 2)), coef)
    return grown
end

function _pgl_copy_particle!(dst::_PGLinearParticle, src::_PGLinearParticle)
    _copy_state!(dst.state, src.state)
    copy!(dst.queue, src.queue)
    dst.head = src.head
    copyto!(dst.g, src.g)
    dst.loglik = src.loglik
    copy!(dst.lq, src.lq)
    size(dst.coef) == size(src.coef) ? copyto!(dst.coef, src.coef) :
        (dst.coef = copy(src.coef))
    return dst
end

# The sampler: the fields that `_pg_loglik!` and `_pg_loglik_at!`
# (src/pgbart.jl) read have the names of the `ParticleGibbsSampler` fields,
# and one output.
mutable struct _PGLinearSampler{B <: Unsigned, R <: AbstractRNG}
    const ensemble::_PGLinearEnsemble{Float64, B}
    loglik::Any
    const nparticles::Int
    batch::Int
    const leaf_refresh::Symbol
    const leaf_proposal::Symbol
    const noutputs::Int
    const trees::Vector{TreeState{Float64}}
    # d x capacity per tree: the coefficients of every node.
    const coefficients::Vector{Matrix{Float64}}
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
    # The prior N(0, Sigma0): U0 upper triangular with U0'U0 = Sigma0^-1, so
    # a draw is U0 \ z; the precision Sigma0^-1; the steps of the
    # finite differences.
    const prior_factor::UpperTriangular{Float64, Matrix{Float64}}
    const prior_precision::Matrix{Float64}
    const steps::Vector{Float64}
    # Workspace.
    const particles::Vector{_PGLinearParticle}
    const spare::Vector{_PGLinearParticle}
    const root::TreeState{Float64}
    const base::Vector{Float64}
    const work::Vector{Float64}
    const zero_g::Vector{Float64}
    const saved_g::Vector{Float64}
    const logw::Vector{Float64}
    const ancestors::Vector{Int}
    const refnode::Vector{Int32}
    const legal_first::Vector{Int32}
    const legal_count::Vector{Int32}
    const hist::Vector{Int32}
    const scratch::Vector{Int32}
end

# The keywords of the cutpoint ensemble that linear leaves do not take.
const _PGL_REFUSED = (:noutputs, :separate_trees, :trees)

# The ensemble of a fit with linear leaves, and the keywords left for the
# sampler.
function _pgl_ensemble(
        X, basis; leaf_covariance = nothing, ntrees = 50, leaf_sd = nothing,
        alpha = 0.95, beta = 2.0, max_depth = nothing, min_leaf_n = 1, variable_weights = nothing,
        cutpoints = nothing, feature_names = nothing, nparticles = 10,
        leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian, kwargs...
    )
    for (key, value) in kwargs
        if key === :noutputs
            value == 1 && continue
            throw(
                NotImplementedError(
                    "noutputs with linear leaves", repr(value),
                    "1 (several outputs are implemented for constant leaves)"
                )
            )
        elseif key === :separate_trees
            value === false && continue
            throw(
                NotImplementedError(
                    "separate_trees with linear leaves", repr(value),
                    "false (several outputs are implemented for constant leaves)"
                )
            )
        elseif key === :trees
            value === nothing && continue
            throw(
                NotImplementedError(
                    "starting trees with linear leaves", "given",
                    "nothing (the trees start as single leaves with zero coefficients)"
                )
            )
        end
        throw(
            ArgumentError(
                "bart_particle_gibbs with linear leaves has no keyword " *
                    "$key (got $key = $(repr(value)))"
            )
        )
    end
    X isa AbstractMatrix || throw(
        ArgumentError(
            "X must be an AbstractMatrix (rows are observations) with linear leaves, got " *
                "$(typeof(X))"
        )
    )
    n = size(X, 1)
    W = _basis_matrix(basis, n)
    d = size(W, 2)
    covariance = if leaf_covariance === nothing
        leaf_sd === nothing && throw(
            ArgumentError(
                "linear leaves need the prior of a leaf's coefficients: leaf_covariance, a " *
                    "$d x $d positive definite matrix, or leaf_sd (then leaf_sd^2 times the " *
                    "identity), on the scale of the sum of trees per unit of the basis"
            )
        )
        sd = _check_positive("leaf_sd", leaf_sd)
        Matrix{Float64}(sd^2 * I, d, d)
    else
        leaf_sd === nothing || throw(
            ArgumentError(
                "give leaf_covariance or leaf_sd, not both (got leaf_sd = $(repr(leaf_sd)) " *
                    "and a leaf_covariance)"
            )
        )
        (leaf_covariance isa AbstractMatrix && size(leaf_covariance) == (d, d)) ||
            throw(
            ArgumentError(
                "leaf_covariance must be a $d x $d matrix (d = the " *
                    "number of basis columns), got $(repr(leaf_covariance))"
            )
        )
        S = Matrix{Float64}(leaf_covariance)
        (all(isfinite, S) && S == S') ||
            throw(ArgumentError("leaf_covariance must be finite and symmetric, got $(repr(S))"))
        cholesky(Symmetric(S); check = false).info == 0 || throw(
            ArgumentError(
                "leaf_covariance must be positive definite, got $(repr(S))"
            )
        )
        S
    end
    m = _check_integer("ntrees", ntrees; min = 1)
    data = BARTData(
        X, zeros(n); cutpoints = cutpoints, feature_names = feature_names,
        response_transform = ResponseTransform(0.0, 1.0)
    )
    prior = TreePrior(;
        alpha = alpha, beta = beta, max_depth = max_depth,
        min_leaf_n = min_leaf_n, variable_weights = variable_weights
    )
    options = (
        nparticles = nparticles, leaf_refresh = leaf_refresh,
        leaf_proposal = leaf_proposal,
    )
    return _PGLinearEnsemble(data, prior, m, W, covariance), options
end

function _pgl_sampler(
        ens::_PGLinearEnsemble{Float64}, loglik; nparticles = 10,
        batch = nothing, leaf_refresh = :elliptical_slice, leaf_proposal = :local_gaussian,
        seed = nothing, rng = nothing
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
    data = ens.data
    n, p = size(data.bins)
    d = size(ens.basis, 2)
    root = TreeState(data, ens.prior)
    cap0 = length(root.tree.parent)
    precision = Matrix(inv(cholesky(Symmetric(ens.leaf_covariance))))
    precision = (precision + precision') / 2
    U0 = cholesky(Symmetric(precision)).U
    newparticle() = _PGLinearParticle(
        _copy_state(root), Int32[], 1, zeros(n), 0.0,
        zeros(cap0), zeros(d, cap0)
    )
    s = _PGLinearSampler(
        ens, loglik, N, b, leaf_refresh, leaf_proposal, 1,
        [_copy_state(root) for _ in 1:M], [zeros(d, cap0) for _ in 1:M], zeros(n, M),
        zeros(n), 0, NaN, stream, realized, 1, 0, 0, 0, 0, UpperTriangular(Matrix(U0)),
        precision, sqrt.(diag(ens.leaf_covariance)), [newparticle() for _ in 1:N],
        [newparticle() for _ in 1:N], root, zeros(n), zeros(n), zeros(n), zeros(n),
        zeros(N), zeros(Int, N), zeros(Int32, 1), zeros(Int32, p), zeros(Int32, p),
        _histogram_scratch(data), Vector{Int32}(undef, n)
    )
    s.loglik_value = _pg_loglik!(s, s.mu)
    return s
end

function _pg_advance!(s::_PGLinearSampler, nsteps)
    count = _check_integer("nsteps", nsteps; min = 0)
    for _ in 1:count
        _pgl_step!(s, s.rng)
    end
    return s
end

# A saved draw: the trees (structures; their `value` fields are zero) and the
# coefficients of their nodes.
_pg_forest_type(::_PGLinearSampler) = Tuple{Vector{Tree{Float64}}, Vector{Matrix{Float64}}}
function _pg_saved_forest(s::_PGLinearSampler)
    trees = Tree{Float64}[]
    for state in s.trees
        tree = copy(state.tree)
        fill!(tree.value, 0.0)
        push!(trees, tree)
    end
    return (trees, [copy(c) for c in s.coefficients])
end

function _pgl_step!(s::_PGLinearSampler, rng::AbstractRNG)
    M = length(s.trees)
    for _ in 1:s.batch
        j = s.cursor
        _pgl_update_tree!(s, rng, j)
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

# w_i' beta for the coefficients in column `node` of `coef`.
@inline function _pgl_row_value(
        W::Matrix{Float64}, i::Integer, coef::AbstractMatrix{Float64},
        node::Integer
    )
    v = 0.0
    @inbounds for a in axes(W, 2)
        v += W[i, a] * coef[a, node]
    end
    return v
end

# log N(beta; mean, (U'U)^-1) for an upper-triangular factor U of the
# precision.
function _pgl_lognormal(
        beta::AbstractVector, mean::AbstractVector,
        U::UpperTriangular{Float64}
    )
    z = U * (beta .- mean)
    return -0.5 * sum(abs2, z) + sum(log, diag(U)) - 0.5 * length(beta) * log(2pi)
end

# log prior - log proposal of coefficients.
_pgl_log_ratio(s::_PGLinearSampler, beta, mean, U) =
    _pgl_lognormal(beta, zeros(length(beta)), s.prior_factor) - _pgl_lognormal(beta, mean, U)

# The proposal of the coefficients of a new node over `rows`, whose rows hold
# w_i' beta0 in `g` with log likelihood l0 (file header): `(mean, U)` with U
# the upper Cholesky factor of the proposal's precision.
function _pgl_proposal(
        s::_PGLinearSampler, g::Vector{Float64}, rows,
        beta0::AbstractVector{Float64}, l0::Float64
    )
    d = length(beta0)
    prior = (zeros(d), s.prior_factor)
    (s.leaf_proposal === :prior || isempty(rows)) && return prior
    W = s.ensemble.basis
    h = s.steps
    saved = s.saved_g
    for i in rows
        saved[i] = g[i]
    end
    # loglik with the node's coefficients at beta0 + delta.
    function at(delta)
        for i in rows
            v = 0.0
            for a in 1:d
                v += W[i, a] * delta[a]
            end
            g[i] = saved[i] + v
        end
        value = _pg_loglik_at!(s, g)
        for i in rows
            g[i] = saved[i]
        end
        return value
    end
    delta = zeros(d)
    fp = zeros(d)
    fm = zeros(d)
    for k in 1:d
        delta[k] = h[k]
        fp[k] = at(delta)
        delta[k] = -h[k]
        fm[k] = at(delta)
        delta[k] = 0.0
    end
    H = zeros(d, d)
    gradient = zeros(d)
    for k in 1:d
        gradient[k] = (fp[k] - fm[k]) / (2 * h[k])
        H[k, k] = (fp[k] - 2 * l0 + fm[k]) / h[k]^2
    end
    # Mixed partials by the four-point central rule.
    for k in 1:d, l in (k + 1):d
        delta[k] = h[k]
        delta[l] = h[l]
        fpp = at(delta)
        delta[l] = -h[l]
        fpm = at(delta)
        delta[k] = -h[k]
        fmm = at(delta)
        delta[l] = h[l]
        fmp = at(delta)
        delta[k] = 0.0
        delta[l] = 0.0
        H[k, l] = (fpp - fpm - fmp + fmm) / (4 * h[k] * h[l])
        H[l, k] = H[k, l]
    end
    (all(isfinite, H) && all(isfinite, gradient)) || return prior
    C = -H
    # The fitted curvature must be concave (C positive semidefinite, up to
    # sqrt(eps) of the prior precision for rounding in a direction the rows
    # do not identify); otherwise P = C + Sigma0^-1 can be positive definite
    # but nearly singular, and its mean far outside the likelihood's support.
    cholesky(Symmetric(C + sqrt(eps()) * s.prior_precision); check = false).info == 0 ||
        return prior
    P = C + s.prior_precision
    factor = cholesky(Symmetric(P); check = false)
    factor.info == 0 || return prior
    mean = factor \ (C * beta0 + gradient)
    all(isfinite, mean) || return prior
    return (mean, UpperTriangular(Matrix(factor.U)))
end

_pgl_draw(rng::AbstractRNG, mean::Vector{Float64}, U::UpperTriangular{Float64}) =
    mean .+ (U \ randn(rng, length(mean)))

function _pgl_set_coef!(
        s::_PGLinearSampler, particle::_PGLinearParticle, node::Int32,
        beta::AbstractVector{Float64}
    )
    coef = particle.coef
    for a in eachindex(beta)
        coef[a, node] = beta[a]
    end
    W = s.ensemble.basis
    g = particle.g
    for i in _node_rows(particle.state, node)
        g[i] = _pgl_row_value(W, i, coef, node)
    end
    return particle
end

# Start a particle at the root with coefficients `beta`, whose log prior -
# log proposal is `lq`.
function _pgl_reset!(
        s::_PGLinearSampler, particle::_PGLinearParticle,
        beta::AbstractVector{Float64}, lq::Float64
    )
    _copy_state!(particle.state, s.root)
    empty!(particle.queue)
    push!(particle.queue, ROOT_NODE)
    particle.head = 1
    cap = length(particle.state.tree.parent)
    particle.coef = _pgl_fit_coef(particle.coef, cap)
    length(particle.lq) < cap && resize!(particle.lq, cap)
    _pgl_set_coef!(s, particle, ROOT_NODE, beta)
    particle.lq[ROOT_NODE] = lq
    particle.loglik = _pg_loglik_at!(s, particle.g)
    return particle
end

# Split leaf `node` with the rule (variable, cutpoint): the children hold the
# parent's coefficients, so `g` and the likelihood are unchanged; they join
# the queue.
function _pgl_split!(
        s::_PGLinearSampler, particle::_PGLinearParticle, node::Int32,
        variable::Integer, cutpoint::Integer
    )
    state = particle.state
    data = s.ensemble.data
    prior = s.ensemble.prior
    bins = data.bins
    count = Int(state.count[node])
    depth = Int(state.tree.depth[node])
    scratch = s.scratch
    nleft = _split_into!(
        scratch, state.indices, Int(state.first[node]), count, bins,
        variable, cutpoint
    )
    left_splittable =
        _has_legal_rule(bins, view(scratch, 1:nleft), prior, depth + 1, s.hist)
    right_splittable =
        _has_legal_rule(bins, view(scratch, (nleft + 1):count), prior, depth + 1, s.hist)
    empty = _empty_leaf_stats(Float64)
    l, r = _apply_grow!(
        state, node, variable, cutpoint, scratch, nleft, left_splittable,
        right_splittable, empty, empty
    )
    cap = length(state.tree.parent)
    length(particle.lq) < cap && resize!(particle.lq, cap)
    particle.coef = _pgl_fit_coef(particle.coef, cap)
    coef = particle.coef
    for a in axes(coef, 1)
        coef[a, l] = coef[a, node]
        coef[a, r] = coef[a, node]
    end
    push!(particle.queue, l)
    push!(particle.queue, r)
    return (l, r)
end

# Give the two new children of `node` their coefficients: proposals fitted at
# the state before the split (both children at the parent's coefficients),
# then drawn, or kept from the reference (`ref_l`, `ref_r`: node ids in the
# reference, 0 for a draw). Returns the change of log prior - log proposal.
function _pgl_children!(
        s::_PGLinearSampler, rng::AbstractRNG, particle::_PGLinearParticle,
        node::Int32, l::Int32, r::Int32, reference_coef::Matrix{Float64}, ref_l::Int32,
        ref_r::Int32
    )
    state = particle.state
    l0 = particle.loglik
    beta0 = particle.coef[:, l]
    ml, Ul = _pgl_proposal(s, particle.g, _node_rows(state, l), beta0, l0)
    mr, Ur = _pgl_proposal(s, particle.g, _node_rows(state, r), beta0, l0)
    bl = ref_l == 0 ? _pgl_draw(rng, ml, Ul) : reference_coef[:, ref_l]
    br = ref_r == 0 ? _pgl_draw(rng, mr, Ur) : reference_coef[:, ref_r]
    ql = _pgl_log_ratio(s, bl, ml, Ul)
    qr = _pgl_log_ratio(s, br, mr, Ur)
    _pgl_set_coef!(s, particle, l, bl)
    _pgl_set_coef!(s, particle, r, br)
    particle.lq[l] = ql
    particle.lq[r] = qr
    return ql + qr - particle.lq[node]
end

# The decision of the next node of a free particle: split and rule from the
# tree prior, coefficients from the proposal; `nothing` if the node stays a
# leaf.
function _pgl_propose!(s::_PGLinearSampler, rng::AbstractRNG, particle::_PGLinearParticle)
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
    variable, cutpoint = _draw_rule(
        rng, prior, s.legal_first, s.legal_count, nvariables,
        weight_sum
    )
    l, r = _pgl_split!(s, particle, node, variable, cutpoint)
    return _pgl_children!(s, rng, particle, node, l, r, particle.coef, Int32(0), Int32(0))
end

# The decision of the next node of the reference particle: replay the
# reference tree. A child that is a leaf there keeps its coefficients; a
# child that is internal there gets fresh auxiliary coefficients from its
# proposal.
function _pgl_replay!(
        s::_PGLinearSampler, rng::AbstractRNG, particle::_PGLinearParticle,
        reference::Tree{Float64}, reference_coef::Matrix{Float64}
    )
    node = particle.queue[particle.head]
    particle.head += 1
    refnode = s.refnode
    u = refnode[node]
    _is_leaf(reference, u) && return nothing
    rl, rr = reference.left[u], reference.right[u]
    l, r = _pgl_split!(s, particle, node, reference.variable[u], reference.cutpoint[u])
    cap = max(Int(l), Int(r))
    length(refnode) < cap && resize!(refnode, max(cap, 2 * length(refnode)))
    refnode[l] = rl
    refnode[r] = rr
    keep_l = _is_leaf(reference, rl) ? rl : Int32(0)
    keep_r = _is_leaf(reference, rr) ? rr : Int32(0)
    return _pgl_children!(s, rng, particle, node, l, r, reference_coef, keep_l, keep_r)
end

# Replace tree j by conditional SMC (src/pgbart.jl, `_pg_update_tree!`, with
# coefficient vectors for values), then refresh its coefficients.
function _pgl_update_tree!(s::_PGLinearSampler, rng::AbstractRNG, j::Int)
    n = length(s.mu)
    base = s.base
    for i in 1:n
        base[i] = s.mu[i] - s.fits[i, j]
    end
    reference = s.trees[j].tree
    reference_coef = s.coefficients[j]
    particles = s.particles
    N = s.nparticles
    logw = s.logw
    d = size(s.ensemble.basis, 2)
    # Stage 0: every particle is a root; the proposal of the root's
    # coefficients is fitted once, with the tree at zero.
    zero_g = s.zero_g
    fill!(zero_g, 0.0)
    l_empty = s.leaf_proposal === :prior ? NaN : _pg_loglik_at!(s, zero_g)
    m0, U0 = _pgl_proposal(s, zero_g, 1:n, zeros(d), l_empty)
    root_leaf = _is_leaf(reference, ROOT_NODE)
    for i in 1:N
        beta = (i == 1 && root_leaf) ? reference_coef[:, ROOT_NODE] : _pgl_draw(rng, m0, U0)
        lq = _pgl_log_ratio(s, beta, m0, U0)
        _pgl_reset!(s, particles[i], beta, lq)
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
            _pgl_copy_particle!(spare[i], particles[ancestors[i]])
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
            dq = i == 1 ? _pgl_replay!(s, rng, particle, reference, reference_coef) :
                _pgl_propose!(s, rng, particle)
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
    s.coefficients[j] = copy(chosen.coef)
    copyto!(view(s.fits, :, j), chosen.g)
    loglik = chosen.loglik
    if s.leaf_refresh === :elliptical_slice
        loglik = _pgl_elliptical_slice!(s, rng, j, loglik)
    end
    for i in 1:n
        s.mu[i] = base[i] + s.fits[i, j]
    end
    return s
end

# One elliptical slice step (Murray, Adams and MacKay 2010, figure 2) on the
# coefficients of every leaf of tree j under their N(0, Sigma0) prior, the
# other trees fixed. `loglik` is the current value of loglik(base + g_j).
function _pgl_elliptical_slice!(
        s::_PGLinearSampler, rng::AbstractRNG, j::Int,
        loglik::Float64
    )
    state = s.trees[j]
    tree = state.tree
    coef = s.coefficients[j]
    W = s.ensemble.basis
    d = size(W, 2)
    leaves_ids = Int32[
        node for node in _node_ids(tree)
            if tree.used[node] && _is_leaf(tree, node)
    ]
    L = length(leaves_ids)
    # Coefficients leaf after leaf: entry (a - 1) * d + k is coefficient k of
    # leaf a.
    current = Float64[coef[k, u] for u in leaves_ids for k in 1:d]
    nu = Vector{Float64}(undef, L * d)
    for a in 1:L
        nu[((a - 1) * d + 1):(a * d)] = s.prior_factor \ randn(rng, d)
    end
    threshold = loglik + log(rand(rng))
    theta = 2pi * rand(rng)
    lo, hi = theta - 2pi, theta
    g = view(s.fits, :, j)
    proposal = similar(current)
    function place!(values)
        for (a, u) in enumerate(leaves_ids)
            for i in _node_rows(state, u)
                v = 0.0
                for k in 1:d
                    v += W[i, k] * values[(a - 1) * d + k]
                end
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
            for (a, u) in enumerate(leaves_ids), k in 1:d
                coef[k, u] = proposal[(a - 1) * d + k]
            end
            return value
        end
        theta < 0 ? (lo = theta) : (hi = theta)
        if hi - lo < 1.0e-12
            # The bracket has shrunk onto the current point; restore it.
            place!(current)
            return loglik
        end
        theta = lo + (hi - lo) * rand(rng)
    end
    return
end

# ─── Fits with linear leaves ────────────────────────────────────────────────

# The draws of the sum of trees at the rows of `X` with the basis `W` at
# those rows: `(nsave, nchains, nrows)`.
function _pgl_mean_draws(fit::ParticleGibbsFit, X, basis)
    ens = fit.ensemble
    bins = bin_predictors(ens.data, X)
    nrows = size(bins, 1)
    W = _basis_matrix(basis, nrows)
    size(W, 2) == size(ens.basis, 2) || throw(
        ArgumentError(
            "basis must have $(size(ens.basis, 2)) columns, the basis of the fit, got " *
                "$(size(W, 2))"
        )
    )
    forests = fit.forests
    coefficients = fit.leaf_coefficients
    nsave = length(forests) ÷ fit.nchains
    out = Array{Float64, 3}(undef, nsave, fit.nchains, nrows)
    for (index, forest) in enumerate(forests)
        c, dd = divrem(index - 1, nsave)
        coefs = coefficients[index]
        for i in 1:nrows
            v = 0.0
            for (t, tree) in enumerate(forest)
                v += _pgl_row_value(W, i, coefs[t], leaf_node(tree, bins, i))
            end
            out[dd + 1, c + 1, i] = v
        end
    end
    return out
end
