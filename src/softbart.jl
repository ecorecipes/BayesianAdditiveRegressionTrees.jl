# Soft decision-tree ensembles with learned bandwidths (milestone M9, the
# SoftBart strand): the native model.
#
# Written for this package (clean room, implementer role) from Linero and
# Yang (2018), "Bayesian regression tree ensembles that adapt to smoothness
# and sparsity", JRSS-B 80(5), sections 2.1 to 2.5 and supplement S.1,
# Linero (2022), "SoftBart: Soft Bayesian Additive Regression Trees", arXiv
# 2210.16375, and the maintainer-approved functional specification
# design note specs/softbart. No engine source was read. The provenance
# record is design note provenance/native-softbart.
#
# Model, on the normalised scale. A soft tree routes x left at branch b with
# probability psi_b(x) = logistic((c_b - x_{j_b}) / tau), tau the tree's
# bandwidth, and leaf l receives the product of the branch probabilities on
# its path; the tree's value is sum_l mu_l phi_l(x) and the ensemble the sum
# of its trees. y_i ~ N(f(x_i), sigma^2) (or a probit latent with sigma = 1).
# Priors: depth-d node a branch with probability alpha (1 + d)^-beta; split
# group from the split proportions s, column uniform within it; cutpoint
# uniform on the cell range of the variable; mu_l ~ N(0, sigma_mu^2);
# tau ~ Exponential(rate); s ~ Dirichlet(a/G, ..., a/G); a/(a + A) ~
# Beta(a1, a2); sigma ~ Cauchy+(0, sigma_hat); sigma_mu ~ Cauchy+(0,
# sigma_mu_0).
#
# The transition is built so that every step leaves the stated posterior
# invariant; where the specification records that SoftBart 1.0.3's step does
# not (its omitted move-type factor, its change interval away from the root,
# its bandwidth reset on a prior redraw, its grid for the concentration),
# this file uses the exact step instead and says so at the step.

# ─── Trees ──────────────────────────────────────────────────────────────────

# A soft tree. Node 1 is the root; `var[i] == 0` marks a leaf. Nodes are
# stored in preorder (`_soft_compact!` restores it after a death).
mutable struct _SoftTree
    var::Vector{Int}
    cut::Vector{Float64}
    left::Vector{Int}
    right::Vector{Int}
    parent::Vector{Int}
    depth::Vector{Int}
    mu::Vector{Float64}
    tau::Float64
end

_soft_stump(tau::Float64) = _SoftTree([0], [0.0], [0], [0], [0], [0], [0.0], tau)

Base.copy(t::_SoftTree) = _SoftTree(
    copy(t.var), copy(t.cut), copy(t.left), copy(t.right),
    copy(t.parent), copy(t.depth), copy(t.mu), t.tau
)

_soft_isleaf(t::_SoftTree, i::Int) = t.var[i] == 0

# Preorder node list (root, left subtree, right subtree).
function _soft_preorder(t::_SoftTree)
    order = Int[]
    stack = [1]
    while !isempty(stack)
        i = pop!(stack)
        push!(order, i)
        if !_soft_isleaf(t, i)
            push!(stack, t.right[i])
            push!(stack, t.left[i])
        end
    end
    return order
end

_soft_leaves(t::_SoftTree) = filter(i -> _soft_isleaf(t, i), _soft_preorder(t))
_soft_branches(t::_SoftTree) = filter(i -> !_soft_isleaf(t, i), _soft_preorder(t))
_soft_nleaves(t::_SoftTree) = count(iszero, t.var[_soft_preorder(t)])

# Branches whose two children are leaves.
_soft_nogs(t::_SoftTree) = filter(
    i -> !_soft_isleaf(t, i) && _soft_isleaf(t, t.left[i]) &&
        _soft_isleaf(t, t.right[i]), _soft_preorder(t)
)

# Split leaf `i` on column `j` at `c`; the children are leaves with value 0.
function _soft_split!(t::_SoftTree, i::Int, j::Int, c::Float64)
    _soft_isleaf(t, i) || throw(ArgumentError("node $i is not a leaf"))
    for _ in 1:2
        push!(t.var, 0)
        push!(t.cut, 0.0)
        push!(t.left, 0)
        push!(t.right, 0)
        push!(t.parent, i)
        push!(t.depth, t.depth[i] + 1)
        push!(t.mu, 0.0)
    end
    k = length(t.var)
    t.var[i] = j
    t.cut[i] = c
    t.left[i] = k - 1
    t.right[i] = k
    t.mu[i] = 0.0
    return t
end

# Renumber the nodes reachable from the root in preorder, dropping the rest.
function _soft_compact!(t::_SoftTree)
    order = _soft_preorder(t)
    index = zeros(Int, length(t.var))
    for (k, i) in enumerate(order)
        index[i] = k
    end
    remap(i) = i == 0 ? 0 : index[i]
    t.var, t.cut, t.mu = t.var[order], t.cut[order], t.mu[order]
    t.depth = t.depth[order]
    t.left = [remap(t.left[i]) for i in order]
    t.right = [remap(t.right[i]) for i in order]
    t.parent = [remap(t.parent[i]) for i in order]
    return t
end

# Collapse branch `i` (both children leaves) into a leaf.
function _soft_collapse!(t::_SoftTree, i::Int)
    t.var[i] = 0
    t.cut[i] = 0.0
    t.left[i] = 0
    t.right[i] = 0
    t.mu[i] = 0.0
    return _soft_compact!(t)
end

# The cell range [lo, hi] of column `j` at node `i`: starting from [0, 1],
# every ancestor on `j` whose left subtree holds `i` caps hi at its cutpoint,
# every one whose right subtree holds it raises lo. In a tree whose cutpoints
# lie in their own ranges the nearest such ancestor gives the bound.
function _soft_range(t::_SoftTree, i::Int, j::Int)
    lo, hi = 0.0, 1.0
    child = i
    a = t.parent[i]
    while a != 0
        if t.var[a] == j
            if t.left[a] == child
                hi = min(hi, t.cut[a])
            else
                lo = max(lo, t.cut[a])
            end
        end
        child = a
        a = t.parent[a]
    end
    return lo, hi
end

# Whether node `d` lies in the subtree rooted at `b` (excluding b itself).
function _soft_below(t::_SoftTree, d::Int, b::Int)
    a = t.parent[d]
    while a != 0
        a == b && return true
        a = t.parent[a]
    end
    return false
end

@inline _soft_logistic(z::Float64) = z >= 0 ? 1 / (1 + exp(-z)) : (e = exp(z); e / (1 + e))

# The leaf weights phi of tree `t` at the rows of `X` (n x P), one column per
# leaf in preorder. `W` is n x nnodes scratch.
function _soft_phi(t::_SoftTree, X::AbstractMatrix{Float64})
    n = size(X, 1)
    order = _soft_preorder(t)
    W = Matrix{Float64}(undef, n, length(t.var))
    fill!(view(W, :, 1), 1.0)
    leafcols = Int[]
    for i in order
        if _soft_isleaf(t, i)
            push!(leafcols, i)
            continue
        end
        j, c, tau = t.var[i], t.cut[i], t.tau
        l, r = t.left[i], t.right[i]
        @inbounds for row in 1:n
            z = (c - X[row, j]) / tau
            w = W[row, i]
            W[row, l] = w * _soft_logistic(z)
            W[row, r] = w * _soft_logistic(-z)
        end
    end
    return W[:, leafcols]
end

# g_t(x) at the rows of X.
_soft_tree_values(t::_SoftTree, X::AbstractMatrix{Float64}) =
    _soft_phi(t, X) * t.mu[_soft_leaves(t)]

# ─── The integrated likelihood of one tree ─────────────────────────────────

# In-place lower Cholesky factor of a small symmetric positive-definite matrix.
function _soft_cholesky!(A::Matrix{Float64})
    L = size(A, 1)
    for j in 1:L
        s = A[j, j]
        for k in 1:(j - 1)
            s -= A[j, k]^2
        end
        # A safepoint per column: the loops below never allocate, so without
        # it a large factor would hold up every other thread that must
        # collect (design note specs/soft-bounded-redraw, "Threads"). It adds
        # no arithmetic.
        GC.safepoint()
        s > 0 || throw(
            NumericalStateError(
                "the leaf precision matrix of a soft tree is not positive definite"
            )
        )
        d = sqrt(s)
        A[j, j] = d
        for i in (j + 1):L
            v = A[i, j]
            for k in 1:(j - 1)
                v -= A[i, k] * A[j, k]
            end
            A[i, j] = v / d
        end
        for i in 1:(j - 1)
            A[i, j] = 0.0
        end
    end
    return A
end

# The factor of the leaf precision, dispatched by size (design note
# specs/soft-bounded-redraw, "Threads"): the hand-written factor above for at
# most 64 leaves, so that every fit whose trees never exceed 64 leaves is bit
# for bit unchanged, and LAPACK's `potrf` above, for speed only (it differs
# from the hand-written factor in the last bits). Both read the lower triangle
# of `A` (a weighted Q from `gemm` need not be exactly symmetric) and return
# `A` holding the lower factor with the strict upper triangle zeroed, so the
# log-determinant, the forward solve and the leaf draw read the same storage
# in both branches. `_SOFT_HAND_FACTOR_LIMIT` can only raise the threshold; a
# test uses it to run the hand-written factor at every size. The BLAS thread
# count is left as the caller set it.
const _SOFT_HAND_FACTOR_MAX = 64
const _SOFT_HAND_FACTOR_LIMIT = Base.ScopedValues.ScopedValue(_SOFT_HAND_FACTOR_MAX)

function _soft_factor!(A::Matrix{Float64})
    L = size(A, 1)
    (L <= _SOFT_HAND_FACTOR_MAX || L <= _SOFT_HAND_FACTOR_LIMIT[]) &&
        return _soft_cholesky!(A)
    F = cholesky!(Symmetric(A, :L); check = false)
    # `potrf` stops at the first non-positive pivot; a NaN pivot is caught by
    # the diagonal check, as `s > 0` catches it in the hand-written factor.
    ok = issuccess(F)
    if ok
        for j in 1:L
            A[j, j] > 0 || (ok = false; break)
        end
    end
    ok || throw(
        NumericalStateError(
            "the leaf precision matrix of a soft tree is not positive definite"
        )
    )
    for j in 2:L, i in 1:(j - 1)
        A[i, j] = 0.0
    end
    return A
end

# The integrated likelihood of tree weights `Phi` for residuals `r`, noise sd
# `sigma` and leaf sd `sigma_mu` (leaf values integrated out), with the
# Cholesky factor `C` of the leaf precision Q and the whitened vector `v`
# (C v = Phi' r / sigma^2), from which the conditional mean is C' \ v.
function _soft_marginal(
        Phi::Matrix{Float64}, r::AbstractVector{Float64}, sigma::Float64,
        sigma_mu::Float64
    )
    n, L = size(Phi)
    s2 = sigma^2
    Q = (Phi' * Phi) ./ s2
    for l in 1:L
        Q[l, l] += 1 / sigma_mu^2
    end
    C = _soft_factor!(Q)
    b = (Phi' * r) ./ s2
    v = _soft_forward(C, b)
    rr = sum(abs2, r)
    logdet = 0.0
    for l in 1:L
        logdet += 2 * log(C[l, l])
    end
    logm = -n / 2 * log(2pi * s2) - L / 2 * log(2pi * sigma_mu^2) -
        (logdet - L * log(2pi)) / 2 - rr / (2 * s2) + sum(abs2, v) / 2
    return (logm = logm, C = C, v = v)
end

# Forward substitution C v = b with C lower triangular.
function _soft_forward(C::Matrix{Float64}, b::Vector{Float64})
    L = length(b)
    v = similar(b)
    for i in 1:L
        x = b[i]
        for k in 1:(i - 1)
            x -= C[i, k] * v[k]
        end
        v[i] = x / C[i, i]
    end
    return v
end

# The same with per-row precisions `p` (observation i has variance
# sigma^2 / p_i): Q = Phi' P Phi / sigma^2 + I / sigma_mu^2, b = Phi' P r /
# sigma^2 (design note specs/observation-weights-soft). `p` holds the product
# of the temperature and the observation precisions; a row with p_i = 0 does
# not enter the likelihood. `logp` is the sum of log p_i over the `m` rows
# with p_i > 0, so that `logm` is the log density of those rows. An empty `p`
# is the unweighted, untempered kernel above.
function _soft_marginal(
        Phi::Matrix{Float64}, r::AbstractVector{Float64}, sigma::Float64,
        sigma_mu::Float64, p::Vector{Float64}, logp::Float64, m::Int
    )
    isempty(p) && return _soft_marginal(Phi, r, sigma, sigma_mu)
    n, L = size(Phi)
    s2 = sigma^2
    Pw = Phi .* p
    Q = (Pw' * Phi) ./ s2
    for l in 1:L
        Q[l, l] += 1 / sigma_mu^2
    end
    C = _soft_factor!(Q)
    b = (Pw' * r) ./ s2
    v = _soft_forward(C, b)
    rr = 0.0
    for i in 1:n
        rr += p[i] * r[i]^2
    end
    logdet = 0.0
    for l in 1:L
        logdet += 2 * log(C[l, l])
    end
    logm = -m / 2 * log(2pi * s2) + logp / 2 - L / 2 * log(2pi * sigma_mu^2) -
        (logdet - L * log(2pi)) / 2 - rr / (2 * s2) + sum(abs2, v) / 2
    return (logm = logm, C = C, v = v)
end

# A draw of the leaf values from N(Q^-1 b, Q^-1): mu = C' \ (v + z).
function _soft_draw_leaves(rng::AbstractRNG, C::Matrix{Float64}, v::Vector{Float64})
    L = length(v)
    w = v .+ randn(rng, L)
    mu = similar(w)
    for i in L:-1:1                    # back substitution C' mu = w
        x = w[i]
        for k in (i + 1):L
            x -= C[k, i] * mu[k]
        end
        mu[i] = x / C[i, i]
    end
    return mu
end

# ─── Sampler ────────────────────────────────────────────────────────────────

struct _SoftSettings
    ntrees::Int             # initial number of trees
    alpha::Float64          # tree-shape base (initial value when learned)
    beta::Float64           # tree-shape power (initial value when learned)
    redraw_probability::Float64
    birth_death_probability::Float64
    bandwidth_step::Float64 # half-width of the log-scale bandwidth step
    width::Float64          # initial bandwidth
    bandwidth_rate::Float64 # rate of the bandwidth prior (initial value when learned)
    update_bandwidth::Bool
    update_sigma::Bool
    update_sigma_mu::Bool
    sparse::Bool
    sparse_start::Int       # first iteration at which s and the concentration move
    concentration_scale::Float64
    concentration_shape::NTuple{2, Float64}
    sigma_hat::Float64
    sigma_mu_0::Float64     # half-Cauchy scale of sigma_mu at `ntrees` trees
    # Addendum 1 (backlog gap 8): learned tree-prior parameters, the
    # bandwidth-rate update, the tree-count move and tempering.
    update_alpha::Bool
    update_beta::Bool
    update_bandwidth_rate::Bool
    update_ntrees::Bool
    ntrees_probability::Float64   # q of the tree-count prior
    temperature::Float64
    # The largest tree, in leaves, that a prior-redraw or tree-count-birth
    # proposal may have (`typemax(Int)`: no bound); design note
    # specs/soft-bounded-redraw.
    proposal_max_leaves::Int
end

# The settings of a sampler without the options of addendum 1, and of one
# without a bound on the proposals.
_SoftSettings(
    ntrees, alpha, beta, redraw, bd, step, width, rate, ub, us, usm, sparse, start,
    scale, shape, sigma_hat, sigma_mu_0
) = _SoftSettings(
    ntrees, alpha, beta, redraw, bd, step,
    width, rate, ub, us, usm, sparse, start, scale, shape, sigma_hat, sigma_mu_0, false, false,
    false, false, 0.5, 1.0
)
_SoftSettings(
    ntrees, alpha, beta, redraw, bd, step, width, rate, ub, us, usm, sparse, start,
    scale, shape, sigma_hat, sigma_mu_0, ua, ubeta, urate, untrees, q, kappa
) = _SoftSettings(
    ntrees, alpha, beta, redraw, bd, step, width, rate, ub, us, usm, sparse, start, scale, shape,
    sigma_hat, sigma_mu_0, ua, ubeta, urate, untrees, q, kappa, typemax(Int)
)

# The kinds of event of the bound on the proposals: a redraw proposal over
# the bound, a redraw skipped because the current tree is over it, and a
# tree-count birth or death of a tree over it.
const _SOFT_CAP_KINDS = (:redraw_proposal, :redraw_current, :ntrees_birth, :ntrees_death)

# The rate of the Exponential hyperprior of the bandwidth rate (specification
# addendum 1, "Bandwidth-rate update").
const _SOFT_RATE_HYPERRATE = 0.1
# The number of independence steps for each tree-prior parameter per
# iteration, and their priors: alpha ~ Uniform(0.5, 1), beta ~ N+(0, 2^2)
# (addendum 1, "Learned tree-prior parameters").
const _SOFT_DEPTH_STEPS = 10
const _SOFT_ALPHA_RANGE = (0.5, 1.0)
const _SOFT_BETA_SD = 2.0

mutable struct _SoftSampler
    const X::Matrix{Float64}
    const y::Vector{Float64}             # response (Gaussian) or latent minus offset
    const labels::Union{Nothing, Vector{Bool}}
    const offset::Float64
    const groups::Vector{Int}
    const members::Vector{Vector{Int}}
    const settings::_SoftSettings
    const rng::Xoshiro
    const trees::Vector{_SoftTree}
    const fits::Vector{Vector{Float64}}   # g_t at the training rows, one per tree
    const total::Vector{Float64}
    const residual::Vector{Float64}
    # Per-row precisions: the temperature times the observation precisions
    # (empty: every one is 1, the unweighted untempered kernel); the sum of
    # their logs and the number of positive ones.
    const precision::Vector{Float64}
    logprecision::Float64
    nlikelihood::Int
    logs::Vector{Float64}                 # log split proportions over groups
    concentration::Float64
    sigma::Float64
    sigma_mu::Float64
    sigma_mu_0::Float64                   # changes with the number of trees
    alpha::Float64
    beta::Float64
    bandwidth_rate::Float64
    iteration::Int
    const accepted::Dict{Symbol, Int}
    const proposed::Dict{Symbol, Int}
    const cap_events::Dict{Symbol, Int}    # by kind of `_SOFT_CAP_KINDS`
end

function _SoftSampler(
        X, y, labels, offset, groups, settings, rng; concentration = 1.0,
        precision::Vector{Float64} = Float64[]
    )
    n = size(X, 1)
    T = settings.ntrees
    G = maximum(groups)
    members = [findall(==(g), groups) for g in 1:G]
    moves = Symbol[:redraw, :birth, :death, :change, :bandwidth, :sigma, :sigma_mu]
    settings.update_alpha && push!(moves, :alpha)
    settings.update_beta && push!(moves, :beta)
    settings.update_ntrees && push!(moves, :ntrees)
    isempty(precision) || length(precision) == n || throw(
        ArgumentError(
            "precision must have one element per row ($n), got $(length(precision))"
        )
    )
    s = _SoftSampler(
        X, y, labels, offset, groups, members, settings, rng,
        [_soft_stump(settings.width) for _ in 1:T], [zeros(n) for _ in 1:T], zeros(n),
        zeros(n), copy(precision), 0.0, n, fill(-log(G), G), Float64(concentration),
        settings.sigma_hat, settings.sigma_mu_0, settings.sigma_mu_0, settings.alpha,
        settings.beta, settings.bandwidth_rate, 0, Dict(m => 0 for m in moves),
        Dict(m => 0 for m in moves), Dict(k => 0 for k in _SOFT_CAP_KINDS)
    )
    _soft_set_precision!(s, precision)
    return s
end

# Replace the per-row precisions (empty: all one).
function _soft_set_precision!(s::_SoftSampler, precision::Vector{Float64})
    p = s.precision
    resize!(p, length(precision))
    copyto!(p, precision)
    s.logprecision = 0.0
    s.nlikelihood = isempty(p) ? length(s.y) : 0
    for x in p
        (x >= 0 && isfinite(x)) || throw(
            ArgumentError(
                "row precisions must be finite and non-negative, got $x"
            )
        )
        if x > 0
            s.logprecision += log(x)
            s.nlikelihood += 1
        end
    end
    return s
end

_soft_kernel(s::_SoftSampler, Phi::Matrix{Float64}, r::AbstractVector{Float64}) =
    _soft_marginal(Phi, r, s.sigma, s.sigma_mu, s.precision, s.logprecision, s.nlikelihood)

# The branch probability at depth d under the current tree-prior parameters.
_soft_q(s::_SoftSampler, d::Int) = s.alpha * (1 + d)^(-s.beta)

# A column from the split prior: a group with probability s_g, then a column
# uniformly within it.
function _soft_draw_variable(s::_SoftSampler)
    u = rand(s.rng)
    acc = 0.0
    G = length(s.logs)
    g = G
    for k in 1:G
        acc += exp(s.logs[k])
        if u < acc
            g = k
            break
        end
    end
    m = s.members[g]
    return m[rand(s.rng, 1:length(m))]
end

# A tree drawn from the tree prior at the current split proportions, or
# `nothing` as soon as it is certain to have more than `N` leaves (design note
# specs/soft-bounded-redraw, Lemma 2). The tree grows breadth first and each
# split adds one leaf, so the running count `1 + splits` never decreases; it
# is checked right after a split's coin succeeds, before the split's column
# and cutpoint are drawn. The check makes no generator call, so a draw that
# stays within the bound consumes the generator exactly as an unbounded one.
function _soft_draw_tree(s::_SoftSampler, tau::Float64, N::Int = typemax(Int))
    t = _soft_stump(tau)
    queue = [1]
    nleaves = 1
    while !isempty(queue)
        i = popfirst!(queue)
        if rand(s.rng) < _soft_q(s, t.depth[i])
            nleaves += 1
            nleaves > N && return nothing
            j = _soft_draw_variable(s)
            lo, hi = _soft_range(t, i, j)
            _soft_split!(t, i, j, lo + (hi - lo) * rand(s.rng))
            push!(queue, t.left[i], t.right[i])
        end
    end
    return _soft_compact!(t)
end

# The symmetric factor of the bounded prior redraw, 1{Lcur <= N} 1{Lprop <= N}
# with Lcur and Lprop the leaf counts of the current and proposed trees
# (design note specs/soft-bounded-redraw, Lemma 1 and Theorem 1); the
# tree-count pair applies it to the tree created or removed (Theorem 2).
_soft_cap_admissible(Lcur::Int, Lprop::Int, N::Int) = Lcur <= N && Lprop <= N

_soft_move_probabilities(st::_SoftSettings, nleaves::Int) = nleaves == 1 ? (1.0, 0.0, 0.0) :
    (
        st.birth_death_probability / 2, st.birth_death_probability / 2,
        1 - st.birth_death_probability,
    )

# Metropolis-Hastings steps for tree t's structure, given its residuals. Each
# returns the (possibly new) tree, its weights and its integrated likelihood.

function _soft_birth(s::_SoftSampler, t::_SoftTree, current, r)
    st = s.settings
    leaves = _soft_leaves(t)
    L = length(leaves)
    pb = _soft_move_probabilities(st, L)[1]
    i = leaves[rand(s.rng, 1:L)]
    j = _soft_draw_variable(s)
    lo, hi = _soft_range(t, i, j)
    proposal = copy(t)
    _soft_split!(proposal, i, j, lo + (hi - lo) * rand(s.rng))
    _soft_compact!(proposal)
    d = t.depth[i]
    pd = _soft_move_probabilities(st, L + 1)[2]
    Phi = _soft_phi(proposal, s.X)
    m = _soft_kernel(s, Phi, r)
    log_ratio = m.logm - current.m.logm + log(_soft_q(s, d)) +
        2 * log1p(-_soft_q(s, d + 1)) - log1p(-_soft_q(s, d)) +
        log(pd / length(_soft_nogs(proposal))) - log(pb / L)
    return log_ratio, (tree = proposal, Phi = Phi, m = m)
end

function _soft_death(s::_SoftSampler, t::_SoftTree, current, r)
    st = s.settings
    nogs = _soft_nogs(t)
    L = _soft_nleaves(t)
    pd = _soft_move_probabilities(st, L)[2]
    i = nogs[rand(s.rng, 1:length(nogs))]
    d = t.depth[i]
    proposal = _soft_collapse!(copy(t), i)
    pb = _soft_move_probabilities(st, L - 1)[1]
    Phi = _soft_phi(proposal, s.X)
    m = _soft_kernel(s, Phi, r)
    log_ratio = m.logm - current.m.logm - (
        log(_soft_q(s, d)) +
            2 * log1p(-_soft_q(s, d + 1)) - log1p(-_soft_q(s, d))
    ) +
        log(pb / (L - 1)) - log(pd / length(nogs))
    return log_ratio, (tree = proposal, Phi = Phi, m = m)
end

# Change: a branch uniformly among all branches, a new column from the split
# prior and a new cutpoint uniform on the branch's cell range for it (which
# depends only on its ancestors). The variable and cutpoint terms of the
# branch cancel with the proposal; what remains is the ratio of the cutpoint
# prior densities of its descendants, whose ranges may change, and the prior
# is zero when a descendant's cutpoint leaves its new range. This is the
# exact step for the stated prior; SoftBart 1.0.3 draws the new cutpoint on a
# different interval (specification, "Change").
function _soft_change(s::_SoftSampler, t::_SoftTree, current, r)
    branches = _soft_branches(t)
    b = branches[rand(s.rng, 1:length(branches))]
    j = _soft_draw_variable(s)
    lo, hi = _soft_range(t, b, j)
    proposal = copy(t)
    proposal.var[b] = j
    proposal.cut[b] = lo + (hi - lo) * rand(s.rng)
    log_prior = 0.0
    for d in branches
        _soft_below(t, d, b) || continue
        lo0, hi0 = _soft_range(t, d, t.var[d])
        lo1, hi1 = _soft_range(proposal, d, t.var[d])
        c = t.cut[d]
        (lo1 <= c <= hi1) || return -Inf, nothing
        log_prior += log(hi0 - lo0) - log(hi1 - lo1)
    end
    Phi = _soft_phi(proposal, s.X)
    m = _soft_kernel(s, Phi, r)
    return m.logm - current.m.logm + log_prior, (tree = proposal, Phi = Phi, m = m)
end

function _soft_accept!(s::_SoftSampler, move::Symbol, log_ratio::Float64)
    s.proposed[move] += 1
    isnan(log_ratio) && throw(
        NumericalStateError(
            "the log acceptance ratio of a soft-tree $(move) is NaN"
        )
    )
    ok = log(rand(s.rng)) < min(0.0, log_ratio)
    ok && (s.accepted[move] += 1)
    return ok
end

# `redraw = :one_sided` drops the indicator on the current tree: a wrong
# variant for the negative controls of the tests, never set by an entry point.
function _soft_update_tree!(s::_SoftSampler, k::Int; redraw::Symbol = :exact)
    st = s.settings
    rng = s.rng
    r = s.residual
    fk = s.fits[k]
    @inbounds for i in eachindex(r)
        r[i] = s.y[i] - s.total[i] + fk[i]
    end
    tree = s.trees[k]
    Phi = _soft_phi(tree, s.X)
    current = (tree = tree, Phi = Phi, m = _soft_kernel(s, Phi, r))
    # 1. Prior redraw: an independence proposal from the prior (bandwidth
    # included when it is learned), accepted on the likelihood ratio. Drawing
    # the bandwidth from its prior, rather than resetting it to `width` as
    # SoftBart 1.0.3 does, is what makes the step exact. The acceptance is
    # multiplied by 1{L(T) <= N} 1{L(T') <= N} (design note
    # specs/soft-bounded-redraw): with the current tree over the bound the
    # move is skipped, and a proposal is abandoned as soon as it passes the
    # bound; either counts as a rejected proposal and as an event.
    if rand(rng) < st.redraw_probability
        N = st.proposal_max_leaves
        # A stump (one leaf) is the smallest proposal: if the factor is 0 for
        # it, it is 0 for every proposal.
        Lcur = redraw === :one_sided ? 1 : _soft_nleaves(tree)
        if !_soft_cap_admissible(Lcur, 1, N)
            s.cap_events[:redraw_current] += 1
            s.proposed[:redraw] += 1
        else
            tau = st.update_bandwidth ? randexp(rng) / s.bandwidth_rate : tree.tau
            proposal = _soft_draw_tree(s, tau, N)
            if proposal === nothing
                s.cap_events[:redraw_proposal] += 1
                s.proposed[:redraw] += 1
            else
                P = _soft_phi(proposal, s.X)
                m = _soft_kernel(s, P, r)
                if _soft_accept!(s, :redraw, m.logm - current.m.logm)
                    current = (tree = proposal, Phi = P, m = m)
                end
            end
        end
    end
    # 2. Birth, death or change, with the move-type probabilities in the ratio.
    L = _soft_nleaves(current.tree)
    pb, pd, _ = _soft_move_probabilities(st, L)
    u = rand(rng)
    move = u < pb ? :birth : u < pb + pd ? :death : :change
    log_ratio, proposal = move === :birth ? _soft_birth(s, current.tree, current, r) :
        move === :death ? _soft_death(s, current.tree, current, r) :
        _soft_change(s, current.tree, current, r)
    if _soft_accept!(s, move, log_ratio)
        current = proposal
    end
    # 3. Bandwidth: a log-scale random walk with the Jacobian term.
    if st.update_bandwidth
        t0 = current.tree
        tau1 = t0.tau * exp(st.bandwidth_step * (2 * rand(rng) - 1))
        proposal = copy(t0)
        proposal.tau = tau1
        P = _soft_phi(proposal, s.X)
        m = _soft_kernel(s, P, r)
        log_ratio = m.logm - current.m.logm - s.bandwidth_rate * (tau1 - t0.tau) +
            log(tau1) - log(t0.tau)
        if _soft_accept!(s, :bandwidth, log_ratio)
            current = (tree = proposal, Phi = P, m = m)
        end
    end
    # 4. Leaves from their Gaussian full conditional.
    tree = current.tree
    mu = _soft_draw_leaves(rng, current.m.C, current.m.v)
    tree.mu[_soft_leaves(tree)] = mu
    values = current.Phi * mu
    @inbounds for i in eachindex(values)
        s.total[i] += values[i] - fk[i]
        fk[i] = values[i]
    end
    s.trees[k] = tree
    return nothing
end

# Independence Metropolis-Hastings for a scale with a half-Cauchy prior of
# scale `A`, given a Gaussian likelihood sigma^-n exp(-ss / (2 sigma^2)) (n
# need not be an integer: with tempering it is the temperature times the
# number of rows): the precision is proposed from Gamma(n/2 + 1, rate ss/2),
# proportional to the likelihood in the precision, and accepted on the prior
# times the Jacobian sigma^3.
function _soft_scale_step(rng::AbstractRNG, current::Float64, n::Real, ss::Float64, A::Float64)
    precision = _rand_gamma(rng, n / 2 + 1.0) / (ss / 2)
    proposal = 1 / sqrt(precision)
    logpost(x) = -log1p((x / A)^2) + 3 * log(x)
    accept = log(rand(rng)) < logpost(proposal) - logpost(current)
    return accept ? proposal : current, accept
end

# log of a Gamma(shape) variate, accurate for small shapes.
function _soft_log_gamma_draw(rng::AbstractRNG, shape::Float64)
    shape >= 1 && return log(_rand_gamma(rng, shape))
    return log(_rand_gamma(rng, shape + 1)) + log(rand(rng)) / shape
end

# log of the concentration's conditional in rho = a / (a + A), up to a
# constant: the Dirichlet density of s times the Beta(a1, a2) prior on rho.
function _soft_rho_logdensity(s::_SoftSampler, rho::Float64)
    (0 < rho < 1) || return -Inf
    st = s.settings
    G = length(s.logs)
    a = st.concentration_scale * rho / (1 - rho)
    a1, a2 = st.concentration_shape
    return loggamma(a) - G * loggamma(a / G) + (a / G) * sum(s.logs) +
        (a1 - 1) * log(rho) + (a2 - 1) * log1p(-rho)
end

# The branch and leaf counts of the ensemble by depth (index d + 1).
function _soft_depth_counts(s::_SoftSampler)
    branches = Int[]
    leaves = Int[]
    for t in s.trees, i in _soft_preorder(t)
        d = t.depth[i] + 1
        while length(branches) < d
            push!(branches, 0)
            push!(leaves, 0)
        end
        _soft_isleaf(t, i) ? (leaves[d] += 1) : (branches[d] += 1)
    end
    return branches, leaves
end

# The log probability of the ensemble's shapes under the branching process
# with parameters (alpha, beta): a node at depth d is a branch with
# probability alpha (1 + d)^-beta. The variable and cutpoint factors of the
# tree prior do not depend on (alpha, beta) and are left out.
function _soft_shape_loglik(
        branches::Vector{Int}, leaves::Vector{Int}, alpha::Float64,
        beta::Float64
    )
    ll = 0.0
    for k in eachindex(branches)
        q = alpha * k^(-beta)
        branches[k] > 0 && (ll += branches[k] * log(q))
        leaves[k] > 0 && (ll += leaves[k] * log1p(-q))
    end
    return ll
end

# beta, then alpha: ten independence Metropolis-Hastings steps each, proposed
# from the prior (beta ~ N+(0, 2^2), alpha ~ Uniform(0.5, 1)) and accepted on
# the ratio of the branching-process likelihood, which is the exact
# conditional of each given the trees (addendum 1).
function _soft_update_shape!(s::_SoftSampler)
    st = s.settings
    rng = s.rng
    branches, leaves = _soft_depth_counts(s)
    current = _soft_shape_loglik(branches, leaves, s.alpha, s.beta)
    if st.update_beta
        for _ in 1:_SOFT_DEPTH_STEPS
            proposal = _SOFT_BETA_SD * abs(randn(rng))
            ll = _soft_shape_loglik(branches, leaves, s.alpha, proposal)
            if _soft_accept!(s, :beta, ll - current)
                s.beta, current = proposal, ll
            end
        end
    end
    if st.update_alpha
        lo, hi = _SOFT_ALPHA_RANGE
        for _ in 1:_SOFT_DEPTH_STEPS
            proposal = lo + (hi - lo) * rand(rng)
            ll = _soft_shape_loglik(branches, leaves, proposal, s.beta)
            if _soft_accept!(s, :alpha, ll - current)
                s.alpha, current = proposal, ll
            end
        end
    end
    return nothing
end

function _soft_global_update!(s::_SoftSampler)
    st = s.settings
    rng = s.rng
    if st.update_sigma
        ss = 0.0
        p = s.precision
        if isempty(p)
            for i in eachindex(s.y)
                ss += (s.y[i] - s.total[i])^2
            end
        else
            for i in eachindex(s.y)
                ss += p[i] * (s.y[i] - s.total[i])^2
            end
        end
        # The tempered likelihood is sigma^-(kappa n) exp(-ss / (2 sigma^2))
        # with ss = sum kappa omega_i r_i^2.
        nterms = st.temperature == 1 ? length(s.y) : st.temperature * length(s.y)
        s.sigma, ok = _soft_scale_step(rng, s.sigma, nterms, ss, st.sigma_hat)
        s.proposed[:sigma] += 1
        ok && (s.accepted[:sigma] += 1)
    end
    if st.update_sigma_mu
        ss = 0.0
        count = 0
        for t in s.trees, l in _soft_leaves(t)
            ss += t.mu[l]^2
            count += 1
        end
        s.sigma_mu, ok = _soft_scale_step(rng, s.sigma_mu, count, ss, s.sigma_mu_0)
        s.proposed[:sigma_mu] += 1
        ok && (s.accepted[:sigma_mu] += 1)
    end
    (st.update_alpha || st.update_beta) && _soft_update_shape!(s)
    if st.update_bandwidth_rate
        # lambda | tau ~ Gamma(T + 1, rate 0.1 + sum tau_t) under the
        # Exponential(0.1) hyperprior.
        total = _SOFT_RATE_HYPERRATE
        for t in s.trees
            total += t.tau
        end
        s.bandwidth_rate = _rand_gamma(rng, length(s.trees) + 1.0) / total
    end
    if st.sparse && s.iteration >= st.sparse_start
        G = length(s.logs)
        counts = zeros(Int, G)
        for t in s.trees, b in _soft_branches(t)
            counts[s.groups[t.var[b]]] += 1
        end
        # s ~ Dirichlet(a/G + n_g), on the log scale through gamma variates.
        logg = [_soft_log_gamma_draw(rng, s.concentration / G + counts[g]) for g in 1:G]
        top = maximum(logg)
        lse = top + log(sum(exp(x - top) for x in logg))
        s.logs = logg .- lse
        # The concentration: a slice sampler with shrinkage on rho in (0, 1)
        # (Neal 2003), exact for the continuous Beta prior. SoftBart 1.0.3
        # draws rho from a 999-point grid instead (specification).
        A = st.concentration_scale
        rho = s.concentration / (s.concentration + A)
        level = _soft_rho_logdensity(s, rho) - randexp(rng)
        lo, hi = 0.0, 1.0
        while true
            candidate = lo + (hi - lo) * rand(rng)
            if _soft_rho_logdensity(s, candidate) > level
                rho = candidate
                break
            end
            candidate < rho ? (lo = candidate) : (hi = candidate)
        end
        s.concentration = A * rho / (1 - rho)
    end
    return nothing
end

# The chain's log likelihood of the fit `f` at the current sigma, up to a
# constant: -(1/(2 sigma^2)) sum kappa omega_i (y_i - f_i)^2. With
# `unweighted = true`, sum (y_i - f_i)^2 whatever the precisions (SoftBart
# 1.0.3's acceptance; the negative control of the tests only).
function _soft_fit_loglik(s::_SoftSampler, f::Vector{Float64}, unweighted::Bool)
    p = s.precision
    ss = 0.0
    if isempty(p) || unweighted
        for i in eachindex(f)
            ss += (s.y[i] - f[i])^2
        end
    else
        for i in eachindex(f)
            ss += p[i] * (s.y[i] - f[i])^2
        end
    end
    return -ss / (2 * s.sigma^2)
end

# The tree-count move (addendum 1, "Tree-count prior"; decision 0020 item 5):
# a reversible-jump step whose target has the count prior P~(T) proportional
# to q (1 - q)^(T - 1) with the mass at T = 1 halved, the half-Cauchy scale
# sigma_mu_0(T) = sigma_mu_0 sqrt(T0 / T), and trees iid from the tree prior.
# A birth (probability 1/2, or 1 at T = 1) draws a tree from the tree prior
# with leaves N(0, sigma_mu^2) and appends it; a death removes a tree chosen
# uniformly. Every leaf, sigma_mu and sigma_mu_0 are then multiplied by
# sqrt(T / T'). The scale-family prior factors cancel the Jacobian of that
# rescaling exactly, so no Jacobian is added; the ratio is the chain's own
# weighted and tempered likelihood ratio times (1 - q) for a birth and
# 1 / (1 - q) for a death. An accepted move refreshes the running fit.
# With a bound N on the proposals (design note specs/soft-bounded-redraw,
# Theorem 2) both acceptances are multiplied by 1{L(t*) <= N}, t* the tree
# created or removed: a birth whose tree passes N is abandoned as soon as it
# does, and a death that chooses (uniformly among all trees) a tree over N is
# rejected; each counts as a rejected proposal and as an event.
# `jacobian` and `unweighted` give two wrong variants for the negative
# controls of the tests (a rescaling Jacobian added; SoftBart 1.0.3's
# unweighted untempered likelihood), and so do `death = :one_sided` (no
# indicator on the death) and `death = :restricted` (the tree chosen among
# those within the bound); they are never set by an entry point.
function _soft_ntrees_move!(
        s::_SoftSampler; jacobian::Bool = false, unweighted::Bool = false,
        death::Symbol = :exact
    )
    st = s.settings
    rng = s.rng
    T = length(s.trees)
    q = st.ntrees_probability
    N = st.proposal_max_leaves
    birth = T == 1 || rand(rng) < 0.5
    old = _soft_fit_loglik(s, s.total, unweighted)
    if birth
        tau = st.update_bandwidth ? randexp(rng) / s.bandwidth_rate : st.width
        tree = _soft_draw_tree(s, tau, N)
        if tree === nothing
            s.cap_events[:ntrees_birth] += 1
            s.proposed[:ntrees] += 1
            return false
        end
        for l in _soft_leaves(tree)
            tree.mu[l] = s.sigma_mu * randn(rng)
        end
        g = _soft_tree_values(tree, s.X)
        c = sqrt(T / (T + 1))
        f = c .* (s.total .+ g)
        log_ratio = _soft_fit_loglik(s, f, unweighted) - old + log1p(-q)
        if jacobian
            m = sum(_soft_nleaves, s.trees) + _soft_nleaves(tree)
            log_ratio += (m + 1) * log(c)
        end
    else
        if death === :restricted
            small = findall(t -> _soft_nleaves(t) <= N, s.trees)
            if isempty(small)
                s.cap_events[:ntrees_death] += 1
                s.proposed[:ntrees] += 1
                return false
            end
            k = small[rand(rng, 1:length(small))]
        else
            k = rand(rng, 1:T)
        end
        if death === :exact && !_soft_cap_admissible(_soft_nleaves(s.trees[k]), 1, N)
            s.cap_events[:ntrees_death] += 1
            s.proposed[:ntrees] += 1
            return false
        end
        c = sqrt(T / (T - 1))
        f = c .* (s.total .- s.fits[k])
        log_ratio = _soft_fit_loglik(s, f, unweighted) - old - log1p(-q)
        if jacobian
            m = sum(_soft_nleaves, s.trees) - _soft_nleaves(s.trees[k])
            log_ratio += (m + 1) * log(c)
        end
    end
    _soft_accept!(s, :ntrees, log_ratio) || return false
    if birth
        push!(s.trees, tree)
        push!(s.fits, g)
    else
        deleteat!(s.trees, k)
        deleteat!(s.fits, k)
    end
    for (t, fit) in zip(s.trees, s.fits)
        t.mu .*= c
        fit .*= c
    end
    s.sigma_mu *= c
    s.sigma_mu_0 *= c
    _soft_refresh_total!(s)
    return true
end

function _soft_refresh_total!(s::_SoftSampler)
    fill!(s.total, 0.0)
    for fit in s.fits
        s.total .+= fit
    end
    return s
end

# `redraw` reaches the prior redraw of every tree (`:one_sided` only in the
# negative controls of the tests).
function _soft_iterate!(s::_SoftSampler; redraw::Symbol = :exact)
    s.iteration += 1
    if s.labels !== nothing
        for i in eachindex(s.y)
            s.y[i] = _draw_probit_latent(s.rng, s.labels[i], s.offset + s.total[i]) - s.offset
        end
    end
    for k in eachindex(s.trees)
        _soft_update_tree!(s, k; redraw)
    end
    _soft_global_update!(s)
    s.settings.update_ntrees && _soft_ntrees_move!(s)
    return nothing
end

# ─── Recording draws ────────────────────────────────────────────────────────

# The draws of one soft-tree ensemble, as a fit keeps them (a `SoftFit` copies
# them into its own fields; the varying-coefficient and partial-linear fits
# hold one per ensemble).
#
# - `forests`: one vector of soft trees per draw; `sigma_mu` the leaf scale;
#   `bandwidths` `(nsave, nchains, T)`, `T` the largest number of trees of
#   any draw, `NaN` where a draw has fewer trees; `split_proportions`,
#   `concentration`, `varcounts` (branches per column) and `nleaves` (leaves
#   of the ensemble) as for a `SoftFit`;
# - `tree_alpha`, `tree_beta`, `bandwidth_rate`, `ntrees`: the draws of the
#   tree-prior parameters, the bandwidth rate and the number of trees, or
#   `nothing` where they are fixed;
# - `acceptance`: proposals and acceptances per move, summed over chains (a
#   proposal rejected by the bound `proposal_max_leaves` counts as rejected);
# - `proposal_cap_events`: the events of that bound by kind
#   (`:redraw_proposal`, `:redraw_current`, `:ntrees_birth`, `:ntrees_death`),
#   one count per chain (fit format 13).
struct _SoftEnsembleDraws
    forests::Matrix{Vector{_SoftTree}}
    sigma_mu::Matrix{Float64}
    bandwidths::Array{Float64, 3}
    split_proportions::Array{Float64, 3}
    concentration::Matrix{Float64}
    varcounts::Array{Int, 3}
    nleaves::Matrix{Int}
    tree_alpha::Union{Nothing, Matrix{Float64}}
    tree_beta::Union{Nothing, Matrix{Float64}}
    bandwidth_rate::Union{Nothing, Matrix{Float64}}
    ntrees::Union{Nothing, Matrix{Int}}
    acceptance::Dict{Symbol, NTuple{2, Int}}
    proposal_cap_events::Dict{Symbol, Vector{Int}}
end

struct _SoftTrace
    forests::Matrix{Vector{_SoftTree}}
    sigma_mu::Matrix{Float64}
    props::Array{Float64, 3}
    conc::Matrix{Float64}
    counts::Array{Int, 3}
    nleaves::Matrix{Int}
    alpha::Matrix{Float64}
    beta::Matrix{Float64}
    rate::Matrix{Float64}
    ntrees::Matrix{Int}
end

_SoftTrace(draws::Int, C::Int, G::Int, P::Int) = _SoftTrace(
    Matrix{Vector{_SoftTree}}(undef, draws, C), Matrix{Float64}(undef, draws, C),
    Array{Float64, 3}(undef, draws, C, G), Matrix{Float64}(undef, draws, C),
    zeros(Int, draws, C, P), Matrix{Int}(undef, draws, C), Matrix{Float64}(undef, draws, C),
    Matrix{Float64}(undef, draws, C), Matrix{Float64}(undef, draws, C),
    Matrix{Int}(undef, draws, C)
)

function _soft_record!(tr::_SoftTrace, s::_SoftSampler, d::Int, c::Int)
    tr.forests[d, c] = [copy(t) for t in s.trees]
    tr.sigma_mu[d, c] = s.sigma_mu
    tr.props[d, c, :] = exp.(s.logs)
    tr.conc[d, c] = s.concentration
    total = 0
    for tree in s.trees
        for b in _soft_branches(tree)
            tr.counts[d, c, tree.var[b]] += 1
        end
        total += _soft_nleaves(tree)
    end
    tr.nleaves[d, c] = total
    tr.alpha[d, c] = s.alpha
    tr.beta[d, c] = s.beta
    tr.rate[d, c] = s.bandwidth_rate
    tr.ntrees[d, c] = length(s.trees)
    return nothing
end

function _soft_finish(tr::_SoftTrace, samplers::Vector{_SoftSampler}, st::_SoftSettings)
    draws, C = size(tr.forests)
    Tmax = maximum(length, tr.forests)
    tau = fill(NaN, draws, C, Tmax)
    for c in 1:C, d in 1:draws, (t, tree) in enumerate(tr.forests[d, c])
        tau[d, c, t] = tree.tau
    end
    acceptance = Dict(
        m => (
            sum(s.proposed[m] for s in samplers),
            sum(s.accepted[m] for s in samplers),
        ) for m in keys(samplers[1].proposed)
    )
    events = Dict(k => [s.cap_events[k] for s in samplers] for k in _SOFT_CAP_KINDS)
    return _SoftEnsembleDraws(
        tr.forests, tr.sigma_mu, tau, tr.props, tr.conc, tr.counts,
        tr.nleaves, st.update_alpha ? tr.alpha : nothing, st.update_beta ? tr.beta : nothing,
        st.update_bandwidth_rate ? tr.rate : nothing, st.update_ntrees ? tr.ntrees : nothing,
        acceptance, events
    )
end

# Every event count zero, for `nchains` chains (a fit in which the bound never
# acted, or a record older than format 13).
_soft_zero_cap_events(nchains::Int) = Dict(k => zeros(Int, nchains) for k in _SOFT_CAP_KINDS)

# The one warning of a fit whose bound on the proposals acted, after every
# chain has finished: `ensembles` pairs a name ("" for a fit of one ensemble)
# with its per-chain events. Silent when every count is zero.
function _soft_cap_warning(ensembles, N::Int, st::_SoftSettings)
    any(e -> any(v -> any(>(0), v), values(last(e))), ensembles) || return nothing
    lines = String[]
    for (name, events) in ensembles
        for k in _SOFT_CAP_KINDS
            counts = events[k]
            any(>(0), counts) || continue
            push!(
                lines, (isempty(name) ? "" : "$name ensemble, ") * "$k: " *
                    join(("chain $c: $n" for (c, n) in enumerate(counts)), ", ")
            )
        end
    end
    learned = st.update_beta || st.update_alpha
    @warn "proposal_max_leaves = $N rejected prior-redraw or tree-count proposals of trees " *
        "with more than $N leaves (counts by kind and chain below). The bound changes " *
        "only the proposals: the posterior is unchanged and the chain is exact, though " *
        "the affected trees may mix more slowly. " *
        (
        learned ? "With update_beta or update_alpha this is expected: the learned " *
            "tree-prior parameters visited a region where trees drawn from the " *
            "prior can be very large. " : ""
    ) *
        "A larger proposal_max_leaves widens the bound.\n" * join(lines, "\n")
    return nothing
end

# The bound of the keyword `proposal_max_leaves` (`nothing`: none).
_soft_proposal_bound(v) = v === nothing ? typemax(Int) :
    _check_integer("proposal_max_leaves", v; min = 1)

# The bound as a fit records it.
_soft_recorded_bound(N::Int) = N == typemax(Int) ? nothing : N

# Run `run_chain(c)` for chains 1..C, on threads when there are several.
function _soft_run_chains(run_chain, C::Int)
    if C == 1 || Threads.nthreads() == 1
        foreach(run_chain, 1:C)
    else
        foreach(wait, [Threads.@spawn run_chain(c) for c in 1:C])
    end
    return nothing
end

# The draws of f (normalised scale) of the forests at the transformed rows Z:
# (nsave, nchains, nrows).
function _soft_forest_draws(forests::Matrix{Vector{_SoftTree}}, Z::Matrix{Float64})
    nsave, nchains = size(forests)
    out = zeros(nsave, nchains, size(Z, 1))
    for c in 1:nchains, d in 1:nsave
        acc = zeros(size(Z, 1))
        for t in forests[d, c]
            acc .+= _soft_tree_values(t, Z)
        end
        out[d, c, :] = acc
    end
    return out
end
# ─── Predictor and response normalisation ──────────────────────────────────

# The map of one predictor column fitted on the training rows: the empirical
# distribution function of the training values, except that a column with
# two distinct values maps them linearly to 0 and 1 and a constant column is
# left unchanged (the convention of SoftBart's formula interfaces,
# specification "Normalisation").
struct _SoftColumnMap
    kind::Symbol            # :ecdf, :binary, :constant, :identity
    sorted::Vector{Float64}
end

function _soft_column_map(x::AbstractVector{Float64}, mode::Symbol)
    mode === :identity && return _SoftColumnMap(:identity, Float64[])
    u = unique(sort(x))
    length(u) == 1 && return _SoftColumnMap(:constant, u)
    length(u) == 2 && return _SoftColumnMap(:binary, u)
    return _SoftColumnMap(:ecdf, sort(x))
end

function _soft_apply(m::_SoftColumnMap, x::Float64)
    m.kind === :identity && return x
    m.kind === :constant && return x
    m.kind === :binary && return (x - m.sorted[1]) / (m.sorted[2] - m.sorted[1])
    return searchsortedlast(m.sorted, x) / length(m.sorted)
end

function _soft_matrix(name, X)
    X isa AbstractMatrix || throw(
        ArgumentError(
            "$name must be a matrix with one row per observation, got $(typeof(X))"
        )
    )
    A = Matrix{Float64}(undef, size(X))
    for idx in eachindex(X)
        v = X[idx]
        v isa Real || throw(
            ArgumentError(
                "$name must hold real numbers, got $(repr(v)) of type $(typeof(v))"
            )
        )
        x = Float64(v)
        isfinite(x) || throw(ArgumentError("$name must be finite, got $x"))
        A[idx] = x
    end
    return A
end

function _soft_transform(maps::Vector{_SoftColumnMap}, X::AbstractMatrix)
    A = _soft_matrix("X", X)
    size(A, 2) == length(maps) || throw(
        ArgumentError(
            "X must have $(length(maps)) columns, as the training predictors, got $(size(A, 2))"
        )
    )
    for j in axes(A, 2), i in axes(A, 1)
        A[i, j] = _soft_apply(maps[j], A[i, j])
    end
    return A
end


# ─── Options shared by the soft-tree entry points ──────────────────────────

const _SOFT_PREDICTORS = (:ecdf, :identity)

# The training predictors on [0, 1], their maps, the column groups and the
# concentration scale A (by default the number of columns).
function _soft_predictors(X, groups, predictors::Symbol, concentration_scale)
    _check_option("predictors", predictors, _SOFT_PREDICTORS)
    Xraw = _soft_matrix("X", X)
    n, P = size(Xraw)
    n >= 2 || throw(ArgumentError("X must have at least two rows, got $n"))
    P >= 1 || throw(ArgumentError("X must have at least one column"))
    group = groups === nothing ? collect(1:P) : _check_groups(groups)
    length(group) == P || throw(
        ArgumentError(
            "groups must have one entry per column ($P), got $(length(group))"
        )
    )
    A = concentration_scale === nothing ? Float64(P) :
        _check_positive("concentration_scale", concentration_scale)
    maps = [_soft_column_map(view(Xraw, :, j), predictors) for j in 1:P]
    return (Xraw = Xraw, Xs = _soft_transform(maps, Xraw), maps = maps, group = group, A = A)
end

# A Gaussian response as finite floats, and its standardisation.
function _soft_gaussian_response(y, n::Int, standardize::Bool)
    y isa AbstractVector || throw(ArgumentError("y must be a vector, got $(typeof(y))"))
    length(y) == n || throw(
        ArgumentError(
            "y must have one element per row of X ($n), got length $(length(y))"
        )
    )
    yraw = Float64[]
    for (i, v) in enumerate(y)
        (v isa Real && !ismissing(v) && isfinite(v)) || throw(
            ArgumentError(
                "y must hold finite real numbers, got $(repr(v)) at $i"
            )
        )
        push!(yraw, Float64(v))
    end
    center, scale = 0.0, 1.0
    if standardize
        center = sum(yraw) / n
        scale = sqrt(sum(abs2, yraw .- center) / (n - 1))
        scale > 0 || throw(
            ArgumentError(
                "y is constant (every value equals $(yraw[1])); it cannot be standardized"
            )
        )
    end
    return (yraw .- center) ./ scale, center, scale
end

# The options of specification addendum 1, checked: the tree-count
# probability q (a placeholder 0.5 when the count is fixed) and the
# temperature.
function _soft_extension_options(
        T::Int; alpha, update_alpha, update_beta, update_bandwidth,
        update_bandwidth_rate, update_ntrees, ntrees_probability, temperature
    )
    for (name, value) in (
            ("update_alpha", update_alpha), ("update_beta", update_beta),
            ("update_bandwidth_rate", update_bandwidth_rate),
            ("update_ntrees", update_ntrees),
        )
        value isa Bool || throw(ArgumentError("$name must be true or false, got $(repr(value))"))
    end
    if update_alpha
        lo, hi = _SOFT_ALPHA_RANGE
        (lo < alpha < hi) || throw(
            ArgumentError(
                "with update_alpha = true, alpha (its initial value) must lie in ($lo, $hi), the " *
                    "support of its Uniform($lo, $hi) prior; got $alpha"
            )
        )
    end
    (update_bandwidth_rate && !update_bandwidth) && throw(
        ArgumentError(
            "update_bandwidth_rate = true needs update_bandwidth = true: with fixed bandwidths " *
                "the rate of the bandwidth prior is not a parameter of the model"
        )
    )
    q = 0.5
    if ntrees_probability === nothing
        (update_ntrees && T < 3) && throw(
            ArgumentError(
                "the default ntrees_probability = 2 / ntrees needs ntrees >= 3, got ntrees = $T; " *
                    "give ntrees_probability in (0, 1)"
            )
        )
        T >= 3 && (q = 2 / T)
    else
        update_ntrees || throw(
            ArgumentError(
                "ntrees_probability = $(repr(ntrees_probability)) applies only with " *
                    "update_ntrees = true"
            )
        )
        (ntrees_probability isa Real && 0 < ntrees_probability < 1) || throw(
            ArgumentError(
                "ntrees_probability must lie in (0, 1), got $(repr(ntrees_probability))"
            )
        )
        q = Float64(ntrees_probability)
    end
    kappa = _check_positive("temperature", temperature)
    isfinite(kappa) || throw(ArgumentError("temperature must be finite, got $temperature"))
    return Float64(q), Float64(kappa)
end

# Known observation weights: (as supplied or nothing, the convention or
# :none, the precisions omega or an empty vector).
function _soft_weights(weights, weight_convention, n::Int)
    convention = _check_weight_convention(weight_convention)
    weights === nothing && return (nothing, :none, Float64[])
    raw = _check_precision_weights(Float64, weights, n)
    return (raw, convention, _precision_weights!(Float64[], raw, convention))
end

# The per-row precisions of the sampler: temperature times the observation
# precisions, or an empty vector (the unweighted kernel, bit for bit) when
# the temperature is 1 and every precision is 1.
function _soft_row_precision(omega::Vector{Float64}, kappa::Float64, n::Int)
    kappa == 1 && (isempty(omega) || all(==(1.0), omega)) && return Float64[]
    return isempty(omega) ? fill(kappa, n) : kappa .* omega
end

function _soft_settings(
        T::Int, sparse_start::Int, sigma_hat::Float64, sigma_mu_0::Float64,
        update_sigma::Bool, q::Float64, kappa::Float64; alpha, beta, width, bandwidth_rate,
        update_bandwidth, update_sigma_mu, sparse, A, concentration_shape, update_alpha,
        update_beta, update_bandwidth_rate, update_ntrees, proposal_max_leaves = typemax(Int)
    )
    a1, a2 = concentration_shape
    return _SoftSettings(
        T, Float64(alpha), Float64(beta), 0.4, 0.7, log(5.0), Float64(width),
        Float64(bandwidth_rate), update_bandwidth, update_sigma, update_sigma_mu, sparse,
        sparse_start, A, (a1, a2), sigma_hat, sigma_mu_0, update_alpha, update_beta,
        update_bandwidth_rate, update_ntrees, q, kappa, proposal_max_leaves
    )
end

# The checks of the base options that every soft-tree entry point shares.
# `beta = 0` is refused when `alpha > 1/2` or `alpha` is learned (its prior
# is on (0.5, 1)): the tree prior is then a supercritical branching process
# that gives positive probability to infinite trees (design note
# specs/soft-bounded-redraw, "The model rule"). Under `update_beta` the given
# `beta` is the starting value, which the first sweep's redraws use.
function _soft_check_base(;
        alpha, beta, width, bandwidth_rate, concentration,
        concentration_shape, update_alpha = false
    )
    (0 < alpha < 1) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    _check_nonnegative("beta", beta)
    (iszero(beta) && (alpha > 0.5 || update_alpha === true)) && throw(
        ArgumentError(
            "beta = $beta with alpha = $alpha and update_alpha = $(repr(update_alpha)): with " *
                "beta = 0 and alpha > 1/2 (with update_alpha = true, alpha ranges over (0.5, 1)) " *
                "the tree prior gives positive probability to infinite trees, so it is not a " *
                "proper prior on finite trees; use beta > 0"
        )
    )
    _check_positive("width", width)
    _check_positive("bandwidth_rate", bandwidth_rate)
    _check_positive("concentration", concentration)
    (concentration_shape isa Tuple && length(concentration_shape) == 2) || throw(
        ArgumentError(
            "concentration_shape must be a tuple of two positive numbers, got " *
                repr(concentration_shape)
        )
    )
    a1 = _check_positive("concentration_shape[1]", concentration_shape[1])
    a2 = _check_positive("concentration_shape[2]", concentration_shape[2])
    return (Float64(a1), Float64(a2))
end

# ─── Fit ────────────────────────────────────────────────────────────────────

"""
    SoftFit

The result of [`bart_soft`](@ref): posterior draws of a soft-tree ensemble
with learned bandwidths, of size `(nsave, nchains)` in every per-draw field.

- `outcome`: `:gaussian` or `:probit`.
- `forests`: one vector of soft trees per draw (internal representation).
- `sigma`: the noise standard deviation in original units (`NaN` for probit).
- `sigma_mu`: the leaf standard deviation on the normalised scale.
- `bandwidths`: `(nsave, nchains, T)` bandwidths `tau`; `T` is `ntrees`, or
  with `update_ntrees` the largest number of trees of any draw, with `NaN`
  where a draw has fewer.
- `split_proportions`: `(nsave, nchains, ngroups)` split proportions `s`.
- `concentration`: the Dirichlet concentration per draw.
- `varcounts`: `(nsave, nchains, npredictors)` branch counts per column.
- `nleaves`: total number of leaves of the ensemble per draw.
- `tree_alpha`, `tree_beta`, `bandwidth_rate`, `ntrees`: the draws of the
  tree-prior parameters `alpha` and `beta`, of the bandwidth prior's rate
  and of the number of trees, or `nothing` where the option that learns
  them is off; `ntrees_probability` is `q` of the tree-count prior
  (`nothing` without `update_ntrees`).
- `temperature`, `weights` (as supplied, or `nothing`) and
  `weight_convention` (`:none` without weights).
- `groups`, `response_offset`, `response_scale`, `probit_offset`, `seed`,
  `nburn`, `nsave`, `nthin`, `nchains`, and `acceptance` (proposals and
  acceptances per move type, summed over chains; a proposal rejected by the
  bound `proposal_max_leaves` counts as rejected).
- `proposal_max_leaves`: the bound on the proposals (`nothing`: none), and
  `proposal_cap_events`: its events by kind (`:redraw_proposal`,
  `:redraw_current`, `:ntrees_birth`, `:ntrees_death`), one count per chain;
  see [`proposal_cap_events`](@ref).

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_soft(X, sin.(4 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> fit isa SoftFit, size(fit.sigma), size(fit.bandwidths)
(true, (10, 1), (10, 1, 5))
```
"""
struct SoftFit
    outcome::Symbol
    maps::Vector{_SoftColumnMap}
    forests::Matrix{Vector{_SoftTree}}
    sigma::Matrix{Float64}
    sigma_mu::Matrix{Float64}
    bandwidths::Array{Float64, 3}
    split_proportions::Array{Float64, 3}
    concentration::Matrix{Float64}
    varcounts::Array{Int, 3}
    nleaves::Matrix{Int}
    groups::Vector{Int}
    response_offset::Float64
    response_scale::Float64
    probit_offset::Float64
    X::Matrix{Float64}
    y::Vector{Float64}
    seed::UInt64
    nburn::Int
    nsave::Int
    nthin::Int
    nchains::Int
    acceptance::Dict{Symbol, NTuple{2, Int}}
    # Fit format 9 (backlog gap 8, specification addendum 1).
    tree_alpha::Union{Nothing, Matrix{Float64}}
    tree_beta::Union{Nothing, Matrix{Float64}}
    bandwidth_rate::Union{Nothing, Matrix{Float64}}
    ntrees::Union{Nothing, Matrix{Int}}
    ntrees_probability::Union{Nothing, Float64}
    temperature::Float64
    weights::Union{Nothing, Vector{Float64}}
    weight_convention::Symbol
    # Fit format 13 (design note specs/soft-bounded-redraw).
    proposal_max_leaves::Union{Nothing, Int}
    proposal_cap_events::Dict{Symbol, Vector{Int}}
end

# ", n proposal-bound events" when the bound acted, for `show`.
_soft_cap_suffix(total::Int) = total == 0 ? "" : ", $total proposal-bound events"
_soft_cap_total(events::Dict{Symbol, Vector{Int}}) = sum(sum, values(events); init = 0)

function Base.show(io::IO, fit::SoftFit)
    print(
        io, "SoftFit(", fit.outcome, ", ", fit.nsave, " draws x ", fit.nchains,
        " chain", fit.nchains == 1 ? "" : "s", ", ", length(fit.forests[1]), " soft trees",
        _soft_cap_suffix(_soft_cap_total(fit.proposal_cap_events)), ")"
    )
    return nothing
end

"""
    bart_soft(X, y; outcome = GaussianOutcome(), ntrees = 20, k = nothing,
              nburn = 1000, nsave = 1000, nthin = 1, nchains = 1,
              alpha = 0.95, beta = 2.0, width = 0.1, bandwidth_rate = 10.0,
              update_bandwidth = true, sparse = true, groups = nothing,
              concentration = 1.0, concentration_scale = nothing,
              concentration_shape = (0.5, 1.0), sigma_hat = nothing,
              sigma_mu = nothing, update_sigma = nothing, update_sigma_mu = true,
              update_alpha = false, update_beta = false,
              update_bandwidth_rate = false, update_ntrees = false,
              ntrees_probability = nothing, temperature = 1.0,
              weights = nothing, weight_convention = :precision,
              proposal_max_leaves = 256, predictors = :ecdf,
              standardize = true, seed = nothing, rng = nothing) -> SoftFit

Fit a sum of soft decision trees with learned bandwidths (Linero and Yang
2018), the model of SoftBart. A soft tree sends `x` left at a branch on
column `j` with cutpoint `c` with probability `logistic((c - x_j) / tau)`,
`tau` the tree's bandwidth, so every observation reaches every leaf with a
weight, and the fitted function is smooth. The leaves have
`mu ~ N(0, sigma_mu^2)`; each tree has `tau ~ Exponential(rate =
bandwidth_rate)`; branches arise at depth `d` with probability
`alpha (1 + d)^-beta`; cutpoints are continuous and uniform on the cell; the
split proportions `s` over groups of columns have the sparse
`Dirichlet(a/G, ..., a/G)` prior, with `a / (a + A) ~ Beta(concentration_shape)`
and `A = concentration_scale` (by default the number of columns). `sigma` has
a half-Cauchy prior of scale `sigma_hat` and `sigma_mu` one of scale its
initial value.

`outcome = GaussianOutcome()` standardizes `y` (unless `standardize = false`);
`outcome = ProbitOutcome()` takes 0/1 labels and fits `P(y = 1) = Phi(a + f(x))`
with `a` the normal quantile of the mean label (or the outcome's `offset`
when one is given) and `sigma = 1`, by data augmentation. Other outcomes are
refused. The leaf scale starts at `3 / (k sqrt(ntrees))`, with
`k = 2` (Gaussian) or `1` (probit) by default. `sigma_hat` defaults to the
package's [`noise_scale_estimate`](@ref) on the standardized response.

Predictors are mapped to `[0, 1]` by maps fitted on the training rows
(`predictors = :ecdf`: the empirical distribution function; a two-valued
column linearly to `{0, 1}`; a constant column unchanged), or used as given
(`:identity`).

Every Metropolis-Hastings step of the transition is exact for the stated
prior: a prior redraw of a whole tree (probability 0.4, bandwidth from its
prior), birth, death or change of a branch with the move-type probabilities
in the ratio, a log-scale random walk on the bandwidth, the leaves from their
Gaussian conditional; then `sigma` and `sigma_mu` by independence steps, and
(with `sparse`, from iteration `nburn ÷ 2 + 1`) `s` from its Dirichlet
conditional and the concentration by slice sampling. Where SoftBart 1.0.3
departs from these, the package does not copy it (see the manual page).

`beta >= 0`; `beta = 0` is refused when `alpha > 1/2` (or `alpha` is
learned), where the tree prior gives positive probability to infinite trees
and is not a proper prior. `proposal_max_leaves` is the largest tree, in
leaves, that a prior-redraw or tree-count-birth proposal may have: a larger
proposal is rejected (abandoned as soon as it passes the bound), and a
redraw of a tree already larger is skipped. The acceptance is multiplied by
an indicator on both the current and the proposed tree, so the chain stays
exact and the posterior is unchanged; trees larger than the bound remain
possible, reached by births. At the default prior the bound does not act in
practice. `nothing` removes it; the sampler may then not terminate when
`update_beta` is on. Its events are recorded per chain
([`proposal_cap_events`](@ref)), and a fit in which it acted warns once.

Options of SoftBart's addendum (each off by default; Gaussian and probit
unless stated):

- `update_beta`, `update_alpha`: learn the tree-shape power and base, with
  priors `beta ~ N+(0, 2^2)` and `alpha ~ Uniform(0.5, 1)` (then `alpha`
  is the initial value and must lie in `(0.5, 1)`), by ten independence
  steps each per iteration, exact given the trees. This prior gives mass to
  `beta` near zero, where with `alpha > 1/2` the prior's expected tree size
  grows without bound (it is infinite averaged over the prior of `beta`).
  The prior-redraw and tree-count-birth proposals are therefore bounded by
  `proposal_max_leaves`, which then acts routinely and is expected to: the
  posterior is unchanged, and the affected trees mix more slowly.
- `update_bandwidth_rate`: learn the rate `lambda` of the bandwidth prior,
  `lambda ~ Exponential(rate 0.1)`, by its Gamma conditional; needs
  `update_bandwidth`.
- `update_ntrees`: let the number of trees move, by a reversible-jump step
  whose target has the count prior `P(T) ∝ q (1 - q)^(T - 1)` with the mass
  at `T = 1` halved, `q = ntrees_probability` (by default `2 / ntrees`), the
  half-Cauchy scale of `sigma_mu` proportional to `T^(-1/2)` (its value at
  `ntrees` trees as above), and trees drawn from the tree prior. A birth
  adds a tree from the prior, a death removes one chosen uniformly, and the
  leaves and both leaf scales are rescaled by `sqrt(T / T')`; the step uses
  the chain's own weighted and tempered likelihood.
- `temperature = κ` (Gaussian only): sample the prior times the likelihood to
  the power `κ`, which enters every tree step, the leaves and `sigma`.
- `weights` (Gaussian only): known observation weights, with
  `weight_convention = :precision` (observation `i` has noise variance
  `sigma^2 / weights[i]`) or `:sd_multiplier` (standard deviation
  `sigma weights[i]`). They are precision weights, not frequency weights;
  the default `sigma_hat` ignores them. Unit weights reproduce the
  unweighted chain bit for bit.

Chains run on threads when there are several; `seed` alone determines them.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = sin.(2pi .* vec(X)) .+ 0.1 .* cos.(37 .* (1:100));

julia> fit = bart_soft(X, y; nburn = 200, nsave = 200, seed = 3)
SoftFit(gaussian, 200 draws x 1 chain, 20 soft trees)

julia> maximum(abs, predict(fit, X) .- sin.(2pi .* vec(X))) < 0.2
true

julia> moving = bart_soft(X, y; update_ntrees = true, update_alpha = true,
           nburn = 50, nsave = 20, seed = 3);

julia> size(moving.ntrees), all(0.5 .< moving.tree_alpha .< 1)
((20, 1), true)
```
"""
function bart_soft(
        X, y; outcome::AbstractOutcome = GaussianOutcome(), ntrees = 20, k = nothing,
        nburn = 1000, nsave = 1000, nthin = 1, nchains = 1, alpha::Real = 0.95,
        beta::Real = 2.0, width::Real = 0.1, bandwidth_rate::Real = 10.0,
        update_bandwidth::Bool = true, sparse::Bool = true, groups = nothing,
        concentration::Real = 1.0, concentration_scale = nothing,
        concentration_shape = (0.5, 1.0), sigma_hat = nothing, sigma_mu = nothing,
        update_sigma = nothing, update_sigma_mu::Bool = true, update_alpha = false,
        update_beta = false, update_bandwidth_rate = false, update_ntrees = false,
        ntrees_probability = nothing, temperature::Real = 1.0, predictors::Symbol = :ecdf,
        standardize::Bool = true, seed = nothing, rng = nothing, weights = nothing,
        weight_convention = :precision, proposal_max_leaves = 256
    )
    (outcome isa GaussianOutcome || outcome isa ProbitOutcome) || throw(
        ArgumentError(
            "bart_soft supports outcome = GaussianOutcome() or ProbitOutcome(), got $(outcome)"
        )
    )
    kind = outcome isa GaussianOutcome ? :gaussian : :probit
    T = _check_integer("ntrees", ntrees; min = 1)
    warmup = _check_integer("nburn", nburn; min = 0)
    draws = _check_integer("nsave", nsave; min = 1)
    step = _check_integer("nthin", nthin; min = 1)
    C = _check_integer("nchains", nchains; min = 1)
    bound = _soft_proposal_bound(proposal_max_leaves)
    shape = _soft_check_base(;
        alpha, beta, width, bandwidth_rate, concentration,
        concentration_shape, update_alpha
    )
    q, kappa = _soft_extension_options(
        T; alpha, update_alpha, update_beta, update_bandwidth,
        update_bandwidth_rate, update_ntrees, ntrees_probability, temperature
    )
    pre = _soft_predictors(X, groups, predictors, concentration_scale)
    Xraw, Xs, maps, group = pre.Xraw, pre.Xs, pre.maps, pre.group
    n, P = size(Xraw)
    labels = nothing
    if kind === :gaussian
        ys, center, scale = _soft_gaussian_response(y, n, standardize)
        raw_weights, convention, omega = _soft_weights(weights, weight_convention, n)
        kk = k === nothing ? 2.0 : _check_positive("k", k)
        sh = sigma_hat === nothing ? noise_scale_estimate(Xraw, ys).sigest :
            _check_positive("sigma_hat", sigma_hat)
        offset = 0.0
        upd_sigma = update_sigma === nothing ? true : update_sigma::Bool
    else
        _check_weight_convention(weight_convention)
        weights === nothing || throw(
            NotImplementedError(
                "weights",
                "$(summary(weights)) with ProbitOutcome()", "weights = nothing with a probit outcome"
            )
        )
        kappa == 1 || throw(
            NotImplementedError(
                "temperature",
                "$(repr(temperature)) with ProbitOutcome()", "temperature = 1 with a probit outcome"
            )
        )
        y isa AbstractVector || throw(ArgumentError("y must be a vector, got $(typeof(y))"))
        length(y) == n || throw(
            ArgumentError(
                "y must have one element per row of X ($n), got length $(length(y))"
            )
        )
        raw_weights, convention, omega = nothing, :none, Float64[]
        labels = _check_binary_labels(y)
        nones = count(labels)
        (0 < nones < n) || throw(
            ArgumentError(
                "a probit outcome needs both labels; got $nones ones among $n"
            )
        )
        sigma_hat === nothing || throw(
            ArgumentError(
                "sigma_hat is fixed at 1 for a probit outcome, got $(repr(sigma_hat))"
            )
        )
        update_sigma === true && throw(
            ArgumentError(
                "update_sigma = true does not apply to a probit outcome (sigma is fixed at 1)"
            )
        )
        center, scale = 0.0, 1.0
        offset = outcome.offset === nothing ? _normal_quantile(nones / n) : outcome.offset
        ys = zeros(n)
        kk = k === nothing ? 1.0 : _check_positive("k", k)
        sh = 1.0
        upd_sigma = false
    end
    smu0 = sigma_mu === nothing ? 3 / (kk * sqrt(T)) : _check_positive("sigma_mu", sigma_mu)
    settings = _soft_settings(
        T, warmup ÷ 2 + 1, Float64(sh), Float64(smu0), upd_sigma, q,
        kappa; alpha, beta, width, bandwidth_rate, update_bandwidth, update_sigma_mu, sparse,
        A = pre.A, concentration_shape = shape, update_alpha, update_beta,
        update_bandwidth_rate, update_ntrees, proposal_max_leaves = bound
    )
    precision = _soft_row_precision(omega, kappa, n)
    realized_seed = _resolve_seed(seed, rng)
    G = maximum(group)
    trace = _SoftTrace(draws, C, G, P)
    sig = Matrix{Float64}(undef, draws, C)
    samplers = Vector{_SoftSampler}(undef, C)
    function run_chain(c)
        s = _SoftSampler(
            Xs, copy(ys), labels, offset, group, settings,
            _chain_rng(realized_seed, c); concentration = concentration, precision = precision
        )
        for _ in 1:warmup
            _soft_iterate!(s)
        end
        for d in 1:draws
            for _ in 1:step
                _soft_iterate!(s)
            end
            _soft_record!(trace, s, d, c)
            sig[d, c] = kind === :gaussian ? s.sigma * scale : NaN
        end
        samplers[c] = s
        return nothing
    end
    _soft_run_chains(run_chain, C)
    e = _soft_finish(trace, samplers, settings)
    _soft_cap_warning(("" => e.proposal_cap_events,), bound, settings)
    yout = kind === :gaussian ? (ys .* scale .+ center) : Float64.(labels)
    return SoftFit(
        kind, maps, e.forests, sig, e.sigma_mu, e.bandwidths, e.split_proportions,
        e.concentration, e.varcounts, e.nleaves, group, center, scale, offset, Xs, yout,
        realized_seed, warmup, draws, step, C, e.acceptance, e.tree_alpha, e.tree_beta,
        e.bandwidth_rate, e.ntrees, update_ntrees ? q : nothing, kappa, raw_weights,
        convention, _soft_recorded_bound(bound), e.proposal_cap_events
    )
end

"""
    proposal_cap_events(x)

The events of the bound `proposal_max_leaves` on the prior-redraw and
tree-count-birth proposals of a soft-tree ensemble, by kind:
`:redraw_proposal` (a redraw proposal over the bound, rejected),
`:redraw_current` (a redraw skipped because the current tree is over the
bound), `:ntrees_birth` and `:ntrees_death` (a tree-count birth or death of
a tree over the bound, rejected). Each such proposal also counts as a
rejected one in the fit's `acceptance`.

- For a [`SoftFit`](@ref): a dictionary of one count per chain.
- For a [`SoftVaryingFit`](@ref): `(intercept = ..., slope = ...)`, one such
  dictionary per ensemble; for a [`SoftPartialLinearFit`](@ref), that of its
  forest.
- For a [`SoftSampler`](@ref): the current totals of the sampler.

All counts are zero when the bound never acted, which at the default tree
prior is the rule; with `update_beta` they are expected to be positive.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_soft(X, sin.(4 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> proposal_cap_events(fit)[:redraw_proposal]
1-element Vector{Int64}:
 0
```
"""
proposal_cap_events(fit::SoftFit) = deepcopy(fit.proposal_cap_events)
proposal_cap_events(e::_SoftEnsembleDraws) = deepcopy(e.proposal_cap_events)

# The draws of f (normalised scale) at the transformed rows Z: (nsave, nchains, nrows).
_soft_latent_draws(fit::SoftFit, Z::Matrix{Float64}) = _soft_forest_draws(fit.forests, Z)


function _soft_output(fit::SoftFit, latent::Array{Float64, 3})
    fit.outcome === :probit && return _normal_cdf.(latent .+ fit.probit_offset)
    return latent .* fit.response_scale .+ fit.response_offset
end

"""
    predict(fit::SoftFit, X; draws = false)

The posterior mean at the rows of `X` of the regression function in original
units (Gaussian) or of the probability `P(y = 1)` (probit). With
`draws = true`, the draws themselves, of size `(nsave, nchains, nrows)`.
Predictors are mapped by the maps fitted on the training rows.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_soft(X, Float64.(vec(X) .> 0.5); outcome = ProbitOutcome(), ntrees = 5,
           nburn = 50, nsave = 20, seed = 2);

julia> p = predict(fit, [0.1; 0.9;;]); p[1] < 0.5 < p[2]
true

julia> size(predict(fit, X; draws = true))
(20, 1, 50)
```
"""
function predict(fit::SoftFit, X; draws::Bool = false)
    out = _soft_output(fit, _soft_latent_draws(fit, _soft_transform(fit.maps, X)))
    draws && return out
    return vec(sum(out; dims = (1, 2))) ./ (fit.nsave * fit.nchains)
end

"""
    fitted(fit::SoftFit)

The posterior mean of the regression function (Gaussian, original units) or
of `P(y = 1)` (probit) at the training rows.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.01:0.02:0.99), 50, 1);

julia> fit = bart_soft(X, vec(X); ntrees = 5, nburn = 20, nsave = 10, seed = 4);

julia> length(fitted(fit))
50
```
"""
function fitted(fit::SoftFit)
    out = _soft_output(fit, _soft_latent_draws(fit, fit.X))
    return vec(sum(out; dims = (1, 2))) ./ (fit.nsave * fit.nchains)
end

"""
    posterior_inclusion_probabilities(fit::SoftFit; groups = fit.groups)

For each group of columns (by default the groups of the split prior), the
fraction of draws, pooled over chains, in which some branch of the ensemble
splits on a column of the group.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.01:0.02:0.99), fill(0.5, 50));

julia> fit = bart_soft(X, sin.(4 .* X[:, 1]); ntrees = 5, nburn = 20, nsave = 10, seed = 5);

julia> length(posterior_inclusion_probabilities(fit))
2
```
"""
function posterior_inclusion_probabilities(fit::SoftFit; groups = fit.groups)
    group = _check_groups(groups)
    nsave, nchains, p = size(fit.varcounts)
    length(group) == p || throw(
        ArgumentError(
            "groups must have one entry per column ($p), got $(length(group))"
        )
    )
    G = maximum(group)
    included = zeros(G)
    for c in 1:nchains, d in 1:nsave
        used = falses(G)
        for v in 1:p
            fit.varcounts[d, c, v] > 0 && (used[group[v]] = true)
        end
        included .+= used
    end
    return included ./ (nsave * nchains)
end
