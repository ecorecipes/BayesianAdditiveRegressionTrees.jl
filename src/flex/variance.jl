# The variance ensemble of the heteroskedastic categorical-subset model
# (backlog gap 5, flexBART's `sigma(...)` term).
#
# Written from design note specs/flexbart, "Heteroskedastic Gaussian" and
# "Non-conjugate updates", and design note specs/flexbart-addendum-1,
# "Heteroskedastic ensemble". On the internal scale
#
#     y~_i ~ N(mu(x_i), exp(lambda(x_i))),   lambda = sum of M_v trees,
#
# each leaf of a variance tree with the prior N(mu0_v, tau_v^2); mu is the sum
# of the mean ensembles (with modifiers). The mean trees are updated by the
# Gaussian kernel with precision weights w_i = exp(-lambda_i) and sigma = 1
# (src/flex/sampler.jl), which is exact given lambda.
#
# The variance trees. For tree t of the variance ensemble, with the mean
# residual r_i and the other trees' log variance lambda_{-t,i}, let
# s_i = r_i^2 exp(-lambda_{-t,i}). A leaf with n rows and S = sum s_i has, as a
# function of its value m, the log target
#
#     ell(m) = -n m / 2 - S e^{-m} / 2 + log N(m; mu0_v, tau_v^2)
#
# up to terms that do not depend on m or on the partition. ell is strictly
# concave; its Laplace approximation q = N(m_hat, v), m_hat the mode found by
# a safeguarded Newton iteration from a bracket and v = 1 / (tau^-2 +
# S e^{-m_hat} / 2), is a deterministic function of (n, S), that is of the
# rows of the leaf and of lambda_{-t} and r, which no move of tree t changes.
#
# flexBART moves these trees by a joint structure-and-leaf step whose ratio
# uses stale approximations, then redraws every leaf from its approximation
# without a correction, with the prior mean ignored (the approved
# specification, departures 1 to 4): not an exact sampler. The package
# implements the stated model exactly with the same ingredients:
#
# - grow leaf u (value m_u) into l and r with a rule from the prior: draw
#   m_l ~ q_l and m_r ~ q_r and accept with
#       ell_l(m_l) + ell_r(m_r) - ell_u(m_u) + log q_u(m_u) - log q_l(m_l)
#       - log q_r(m_r) + [the tree-prior and move terms of the Gaussian step];
# - prune l and r into u: draw m_u ~ q_u, the reciprocal ratio;
#
# a reversible-jump step whose dimension-matching proposals are the fresh
# approximations of both directions (identity Jacobian), hence exact; then
# every leaf by an independence Metropolis-Hastings step with proposal q,
# also exact. The provenance record is
# design note provenance/flex-heteroskedastic.

function _FlexVariance(ens::_FlexEnsemble, n::Int)
    return _FlexVariance(ens, zeros(n), zeros(n), zeros(Int, 6))
end

function _flex_attach_variance!(s::_FlexSampler, v::_FlexVariance)
    n = length(s.y)
    ens = v.ens
    resize!(v.lambda, n)
    resize!(v.s, n)
    fill!(v.lambda, 0.0)
    for (t, tree) in enumerate(ens.trees)
        leafof = ens.leafof[t]
        resize!(leafof, n)
        for i in 1:n
            leaf = _flex_leaf(tree, s.codes, i, ens.prior.numeric)
            leafof[i] = leaf
            v.lambda[i] += tree.value[leaf]
        end
    end
    for i in 1:n
        s.w[i] = exp(-v.lambda[i])
    end
    s.variance = v
    return s
end

const _LOG_2PI = log(2pi)

@inline _flex_log_normal(x::Float64, m::Float64, var::Float64) =
    -0.5 * (_LOG_2PI + log(var)) - (x - m)^2 / (2 * var)

# The log target of a variance leaf with `n` rows and statistic `S`.
@inline _flex_variance_target(m::Float64, n::Int, S::Float64, mu0::Float64, tau::Float64) =
    -n * m / 2 - S * exp(-m) / 2 + _flex_log_normal(m, mu0, tau^2)

# The Laplace approximation (mode, variance) of a variance leaf: the root of
# the decreasing g(m) = -n/2 + S e^{-m} / 2 - (m - mu0) / tau^2. With S = 0
# the root is mu0 - n tau^2 / 2. Otherwise g(lo) > 0 at lo = mu0 - n tau^2 / 2
# and g(hi) <= 0 at hi = max(mu0, log(S / n)), and Newton steps are kept
# inside the bracket (bisection when a step leaves it).
function _flex_laplace(n::Int, S::Float64, mu0::Float64, tau::Float64)
    tau2 = tau^2
    lo = mu0 - n * tau2 / 2
    if !(S > 0)
        return lo, tau2
    end
    hi = max(mu0, log(S / n))
    lo < hi || return lo, 1 / (1 / tau2 + S * exp(-lo) / 2)
    m = (lo + hi) / 2
    for _ in 1:200
        e = S * exp(-m) / 2
        g = -n / 2 + e - (m - mu0) / tau2
        if g > 0
            lo = m
        else
            hi = m
        end
        step = g / (e + 1 / tau2)
        next = m + step
        if !(lo < next < hi)
            next = (lo + hi) / 2
        end
        abs(next - m) <= 1e-12 * (1 + abs(m)) && (m = next; break)
        m = next
    end
    return m, 1 / (1 / tau2 + S * exp(-m) / 2)
end

# n and S of the rows of `node` of variance tree t, split by its rule.
function _flex_variance_split_stats(s::_FlexSampler, v::_FlexVariance, t::Int,
    node::Integer)
    ens = v.ens
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    numeric = ens.prior.numeric
    nl = nr = 0
    Sl = Sr = 0.0
    for i in eachindex(leafof)
        leafof[i] == node || continue
        if _flex_goes_left(tree, node, s.codes, i, numeric)
            nl += 1
            Sl += v.s[i]
        else
            nr += 1
            Sr += v.s[i]
        end
    end
    return nl, Sl, nr, Sr
end

function _flex_variance_children_stats(v::_FlexVariance, t::Int, l::Integer, r::Integer)
    leafof = v.ens.leafof[t]
    nl = nr = 0
    Sl = Sr = 0.0
    for i in eachindex(leafof)
        leaf = leafof[i]
        if leaf == l
            nl += 1
            Sl += v.s[i]
        elseif leaf == r
            nr += 1
            Sr += v.s[i]
        end
    end
    return nl, Sl, nr, Sr
end

# One grow-or-prune step of variance tree t (joint with the leaf values).
function _flex_variance_structure_step!(s::_FlexSampler, v::_FlexVariance, t::Int)
    rng = s.rng
    ens = v.ens
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    prior = ens.prior
    tau, mu0 = ens.tau, ens.mu0
    leaves = _flex_leaves!(s.leaves, tree)
    growable = _flex_count_growable(s, ens, tree, leaves)
    cherries = _flex_cherries!(s.cherries, tree)
    nG, nC = length(growable), length(cherries)
    nG == 0 && nC == 0 && return nothing
    grow = nC == 0 ? true : nG == 0 ? false : rand(rng) < 0.5
    if grow
        u = growable[rand(rng, 1:nG)]
        p_u = _flex_split_probability(s.ctx, tree, u, prior)
        var, c, sub, A = _flex_draw_rule(rng, s.ctx, prior, ens.sparse)
        value_u = tree.value[u]
        sibling_leaf = u != 1 && _flex_isleaf(tree,
            tree.left[tree.parent[u]] == u ? tree.right[tree.parent[u]] : tree.left[tree.parent[u]])
        l, r = _flex_grow!(tree, u, var, c, sub, A)
        p_l = _flex_split_probability(s.ctx, tree, l, prior)
        p_r = _flex_split_probability(s.ctx, tree, r, prior)
        nl, Sl, nr, Sr = _flex_variance_split_stats(s, v, t, u)
        ml_hat, vl = _flex_laplace(nl, Sl, mu0, tau)
        mr_hat, vr = _flex_laplace(nr, Sr, mu0, tau)
        mu_hat, vu = _flex_laplace(nl + nr, Sl + Sr, mu0, tau)
        ml = ml_hat + sqrt(vl) * randn(rng)
        mr = mr_hat + sqrt(vr) * randn(rng)
        nG_new = nG - 1 + (p_l > 0) + (p_r > 0)
        nC_new = nC + 1 - (sibling_leaf ? 1 : 0)
        q_rev = (nG_new > 0 ? 0.5 : 1.0) / nC_new
        q_fwd = (nC > 0 ? 0.5 : 1.0) / nG
        log_ratio = _flex_variance_target(ml, nl, Sl, mu0, tau) +
                    _flex_variance_target(mr, nr, Sr, mu0, tau) -
                    _flex_variance_target(value_u, nl + nr, Sl + Sr, mu0, tau) +
                    _flex_log_normal(value_u, mu_hat, vu) - _flex_log_normal(ml, ml_hat, vl) -
                    _flex_log_normal(mr, mr_hat, vr) +
                    log(p_u) + log1p(-p_l) + log1p(-p_r) - log1p(-p_u) + log(q_rev) - log(q_fwd)
        v.counts[1] += 1
        if log(rand(rng)) < log_ratio
            v.counts[2] += 1
            numeric = prior.numeric
            for i in eachindex(leafof)
                leafof[i] == u || continue
                if _flex_goes_left(tree, u, s.codes, i, numeric)
                    leafof[i] = l
                    v.lambda[i] += ml - value_u
                else
                    leafof[i] = r
                    v.lambda[i] += mr - value_u
                end
            end
            tree.value[l] = ml
            tree.value[r] = mr
            return nothing
        end
        _flex_prune!(tree, u)
        tree.value[u] = value_u
        return nothing
    else
        u = cherries[rand(rng, 1:nC)]
        l, r = tree.left[u], tree.right[u]
        p_u = _flex_split_probability(s.ctx, tree, u, prior)
        p_l = _flex_split_probability(s.ctx, tree, l, prior)
        p_r = _flex_split_probability(s.ctx, tree, r, prior)
        nl, Sl, nr, Sr = _flex_variance_children_stats(v, t, l, r)
        ml, mr = tree.value[l], tree.value[r]
        ml_hat, vl = _flex_laplace(nl, Sl, mu0, tau)
        mr_hat, vr = _flex_laplace(nr, Sr, mu0, tau)
        mu_hat, vu = _flex_laplace(nl + nr, Sl + Sr, mu0, tau)
        mu = mu_hat + sqrt(vu) * randn(rng)
        sibling_leaf = u != 1 && _flex_isleaf(tree,
            tree.left[tree.parent[u]] == u ? tree.right[tree.parent[u]] : tree.left[tree.parent[u]])
        nG_new = nG - (p_l > 0) - (p_r > 0) + 1
        nC_new = nC - 1 + (sibling_leaf ? 1 : 0)
        q_rev = (nC_new > 0 ? 0.5 : 1.0) / nG_new
        q_fwd = (nG > 0 ? 0.5 : 1.0) / nC
        log_ratio = _flex_variance_target(mu, nl + nr, Sl + Sr, mu0, tau) -
                    _flex_variance_target(ml, nl, Sl, mu0, tau) -
                    _flex_variance_target(mr, nr, Sr, mu0, tau) +
                    _flex_log_normal(ml, ml_hat, vl) + _flex_log_normal(mr, mr_hat, vr) -
                    _flex_log_normal(mu, mu_hat, vu) +
                    log1p(-p_u) - log(p_u) - log1p(-p_l) - log1p(-p_r) + log(q_rev) - log(q_fwd)
        v.counts[3] += 1
        if log(rand(rng)) < log_ratio
            v.counts[4] += 1
            for i in eachindex(leafof)
                leaf = leafof[i]
                (leaf == l || leaf == r) || continue
                v.lambda[i] += mu - tree.value[leaf]
                leafof[i] = u
            end
            _flex_prune!(tree, u)
            tree.value[u] = mu
        end
        return nothing
    end
end

# Every leaf of variance tree t by an independence Metropolis-Hastings step
# with its Laplace approximation as the proposal.
function _flex_variance_leaves!(s::_FlexSampler, v::_FlexVariance, t::Int)
    rng = s.rng
    ens = v.ens
    tree = ens.trees[t]
    leafof = ens.leafof[t]
    tau, mu0 = ens.tau, ens.mu0
    m = length(tree.parent)
    length(s.s1) < m && (resize!(s.s1, m); resize!(s.s2, m))
    fill!(view(s.s1, 1:m), 0.0)
    fill!(view(s.s2, 1:m), 0.0)
    for i in eachindex(leafof)
        leaf = leafof[i]
        s.s1[leaf] += v.s[i]
        s.s2[leaf] += 1.0
    end
    length(s.old) < m && resize!(s.old, m)
    old = s.old
    copyto!(old, 1, tree.value, 1, m)
    for leaf in _flex_leaves!(s.leaves, tree)
        n = round(Int, s.s2[leaf])
        S = s.s1[leaf]
        hat, var = _flex_laplace(n, S, mu0, tau)
        current = tree.value[leaf]
        proposal = hat + sqrt(var) * randn(rng)
        log_ratio = _flex_variance_target(proposal, n, S, mu0, tau) -
                    _flex_variance_target(current, n, S, mu0, tau) +
                    _flex_log_normal(current, hat, var) - _flex_log_normal(proposal, hat, var)
        v.counts[5] += 1
        if log(rand(rng)) < log_ratio
            v.counts[6] += 1
            tree.value[leaf] = proposal
        end
    end
    for i in eachindex(leafof)
        leaf = leafof[i]
        v.lambda[i] += tree.value[leaf] - old[leaf]
    end
    return nothing
end

# Every tree of the variance ensemble in turn (each followed by its sparse
# update), then the mean ensembles' precision weights.
function _flex_variance_sweep!(s::_FlexSampler, v::_FlexVariance)
    ens = v.ens
    for t in eachindex(ens.trees)
        tree = ens.trees[t]
        leafof = ens.leafof[t]
        for i in eachindex(leafof)
            v.s[i] = s.residual[i]^2 * exp(-(v.lambda[i] - tree.value[leafof[i]]))
        end
        _flex_variance_structure_step!(s, v, t)
        _flex_variance_leaves!(s, v, t)
        _flex_sparse_update!(s.rng, s.ctx, ens)
    end
    for i in eachindex(s.w)
        s.w[i] = exp(-v.lambda[i])
    end
    return nothing
end
