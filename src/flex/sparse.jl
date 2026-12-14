# The sparse Dirichlet prior on the splitting variables of one ensemble of
# the categorical-subset model (backlog gap 5).
#
# Written from design note specs/flexbart-addendum-1, "The sparse prior as
# implemented" (approved 2026-12-01), and the package's own rule prior
# (src/flex/rules.jl). For ensemble r with predictor set S_r, p_r = |S_r|,
#
#     theta | eta ~ Dirichlet(eta, ..., eta) on S_r,  theta_j = 0 off S_r,
#     u = eta / (1 + eta) ~ Beta(a, b)              (defaults a = 0.5, b = 1),
#
# eta the concentration of each coordinate (Linero's alpha / (alpha + rho)
# with rho = p_r). The start is theta uniform on S_r and eta = 1 / p_r.
#
# The variable of a rule at node u has probability theta_j / W_u(theta), W_u
# the total of theta over the variables that have a rule at u (the package's
# rule prior forces nothing else; flexBART lets every variable split
# everywhere, so there W_u = 1). The tree prior is normalized for every
# theta, so given the trees
#
#     p(theta | T, eta) ∝ Dir(theta; eta + c) prod_u 1 / W_u(theta),
#
# c_j the number of rules on j in the ensemble's current trees. One update:
#
# 1. theta' ~ Dir(eta + c) on S_r, accepted with probability
#    min(1, prod_u W_u(theta) / W_u(theta')) (independence
#    Metropolis-Hastings; the ratio is one when every variable of S_r has a
#    rule at every internal node, which is the engine's exact Gibbs draw);
# 2. eta' from the prior (u' ~ Beta(a, b), eta' = u' / (1 - u'), drawn as the
#    ratio of two gamma variates in logarithms), accepted with probability
#    min(1, Dir(theta; eta') / Dir(theta; eta)), an exact independence step.
#
# Both are exact for the stated model. The Dirichlet draw is made in
# logarithms (src/splitupdates.jl), so no coordinate underflows to zero and
# none is excluded (the engine's permanent exclusion of an underflowed
# coordinate, F3, does not occur). The update always covers S_r (the
# engine's several-ensemble heteroskedastic sampler covers every predictor,
# F1, which is recorded as a divergence and not copied). The provenance
# record is design note provenance/flex-sparse-prior.

mutable struct _FlexSparse
    const vars::Vector{Int}
    # log theta_j for every predictor; -Inf off S_r.
    const log_theta::Vector{Float64}
    const proposal::Vector{Float64}
    const draw::Vector{Float64}
    const shape::Vector{Float64}
    const counts::Vector{Int}
    eta::Float64
    const a::Float64
    const b::Float64
    theta_proposed::Int
    theta_accepted::Int
end

function _FlexSparse(vars::Vector{Int}, p::Int, a::Float64, b::Float64)
    S = sort(vars)
    pr = length(S)
    pr >= 1 || throw(
        ArgumentError(
            "the sparse prior needs an ensemble with at least one " *
                "predictor"
        )
    )
    log_theta = fill(-Inf, p)
    for j in S
        log_theta[j] = -log(pr)
    end
    return _FlexSparse(
        S, log_theta, copy(log_theta), zeros(pr), zeros(pr), zeros(Int, p),
        1 / pr, a, b, 0, 0
    )
end

# The variable of a rule among the eligible ones.
function _flex_pick_variable(rng::AbstractRNG, eligible::Vector{Int}, ::Nothing)
    return eligible[rand(rng, 1:length(eligible))]
end

function _flex_pick_variable(rng::AbstractRNG, eligible::Vector{Int}, sparse::_FlexSparse)
    length(eligible) == 1 && return eligible[1]
    lt = sparse.log_theta
    top = -Inf
    for j in eligible
        top = max(top, lt[j])
    end
    total = 0.0
    for j in eligible
        total += exp(lt[j] - top)
    end
    u = rand(rng) * total
    acc = 0.0
    for j in eligible
        acc += exp(lt[j] - top)
        u < acc && return j
    end
    return eligible[end]
end

# log W = log of the total of exp(log_theta) over `eligible`.
function _flex_log_total(log_theta::Vector{Float64}, eligible::Vector{Int})
    top = -Inf
    for j in eligible
        top = max(top, log_theta[j])
    end
    total = 0.0
    for j in eligible
        total += exp(log_theta[j] - top)
    end
    return top + log(total)
end

# log Dir(theta; eta, ..., eta) on p_r coordinates with sum of log theta `sumlog`.
function _flex_log_dirichlet(eta::Float64, pr::Int, sumlog::Float64)
    (isfinite(eta) && eta > 0) || return -Inf
    value = loggamma(pr * eta) - pr * loggamma(eta) + (eta - 1) * sumlog
    return isnan(value) ? -Inf : value
end

# One update of the sparse prior of `ens` given its current trees.
_flex_sparse_update!(::AbstractRNG, ::_FlexContext, ::Nothing, trees, prior) = nothing

function _flex_sparse_update!(
        rng::AbstractRNG, ctx::_FlexContext, sp::_FlexSparse,
        trees::Vector{_FlexTree}, prior::_FlexRulePrior
    )
    pr = length(sp.vars)
    if pr > 1
        fill!(sp.counts, 0)
        for tree in trees, id in eachindex(tree.used)
            (tree.used[id] && !_flex_isleaf(tree, id)) || continue
            sp.counts[tree.var[id]] += 1
        end
        for (k, j) in enumerate(sp.vars)
            sp.shape[k] = sp.eta + sp.counts[j]
        end
        _log_rand_dirichlet!(rng, sp.draw, sp.shape)
        for (k, j) in enumerate(sp.vars)
            sp.proposal[j] = sp.draw[k]
        end
        log_accept = 0.0
        for tree in trees, id in eachindex(tree.used)
            (tree.used[id] && !_flex_isleaf(tree, id)) || continue
            _flex_context!(ctx, tree, id, prior)
            length(ctx.eligible) == pr && continue
            log_accept += _flex_log_total(sp.log_theta, ctx.eligible) -
                _flex_log_total(sp.proposal, ctx.eligible)
        end
        sp.theta_proposed += 1
        if log_accept >= 0 || log(rand(rng)) < log_accept
            copyto!(sp.log_theta, sp.proposal)
            sp.theta_accepted += 1
        end
    end
    eta_new = exp(_log_rand_gamma(rng, sp.a) - _log_rand_gamma(rng, sp.b))
    sumlog = 0.0
    for j in sp.vars
        sumlog += sp.log_theta[j]
    end
    log_accept = _flex_log_dirichlet(eta_new, pr, sumlog) -
        _flex_log_dirichlet(sp.eta, pr, sumlog)
    if isfinite(eta_new) && eta_new > 0 && (log_accept >= 0 || log(rand(rng)) < log_accept)
        sp.eta = eta_new
    end
    return nothing
end

_flex_sparse_update!(rng::AbstractRNG, ctx::_FlexContext, ens) =
    _flex_sparse_update!(rng, ctx, ens.sparse, ens.trees, ens.prior)
