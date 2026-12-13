# The structure kernels the classic engines actually run, rebuilt test-side
# from the approved addenda (milestone M4, oracle close-out), and their
# stationary distributions on the one-tree supports of the tiny problems.
#
#   design note specs/bart-r-wbart-gaussian-addendum-1
#   design note specs/dbarts-gaussian-addendum-1
#   design note specs/bayestree-gaussian-addendum-1
#
# and the approved pages they amend (sections "Transition"). Nothing here is
# taken from engine source, and nothing here uses the package.
#
# Setting. One tree (`ntrees = 1`), so the partial residuals are the
# transformed response itself, and the noise variance held at one value `v`
# on the transformed scale. At fixed `v` the structure update of one
# iteration is a Markov chain on the enumerated support by itself (the leaf
# values are integrated out of every acceptance and redrawn afterwards from
# their exact conditional), so its transition matrix can be written down and
# its stationary law computed exactly. None of the three engines can hold the
# noise variance fixed through its documented interface (approved pages,
# "Observable behaviour for black-box matching": "Fixed sigma: none"); the
# engine runs therefore use a very large `sigdf`, which concentrates the
# noise variance at `lambda`, and `kernel_sensitivity` bounds what the
# remaining spread can change.
#
# Kernels, all on the support of the engine's stated tree prior
# (GridTreeReference with the policy of M4Tiny.POLICIES):
#
# - grow and prune as the approved pages state them, with the engine's own
#   rule proposal: the prior rule measure `pi'_u` (for `wbart` the variable is
#   uniform on all `p` columns and a variable with no cut left at the node is
#   a rejected proposal);
# - `wbart`: every grow from a single-split tree accepted with
#   `min{1, kappa * R_g}`, `kappa = 1/2` (wbart addendum, "Effective
#   acceptance probabilities");
# - change, as dbarts and BayesTree accept it: node uniform on the internal
#   nodes, variable from the variable part of `pi'_u`, cut uniform on the
#   admissible set `R_u(v')`, acceptance `min{1, pi(T')/pi(T)}` with no
#   proposal ratio (`corrected = true` gives the Metropolis-Hastings
#   probability `A*_ch` of the addenda instead);
# - swap, with acceptance `min{1, pi(T')/pi(T)}` (symmetric proposal);
# - the mixtures: dbarts `proposalprobs` (birth_death, change, swap), and
#   BayesTree's fixed 0.5, 0.4, 0.1.
#
# In every kernel a proposal that leaves the support (a leaf with no row, or
# for `wbart` with fewer than five) is a rejection, and a move with nothing to
# propose leaves the tree unchanged.

module EngineKernels

using LinearAlgebra
using ..TreeReference
using ..GridTreeReference
using ..M4Tiny

const TR = TreeReference
const GR = GridTreeReference

# ─── Setup ──────────────────────────────────────────────────────────────────

"""
    setup(problem, policy; v, tau2 = 0.25 / problem.k^2, flat = false)

The one-tree support of `problem` (an `M4Tiny` problem; its `ntrees` is
ignored, one tree is used) under the engine policy `policy` (`:dbarts`,
`:bart_r` or `:bayestree`), at noise variance `v` on the transformed scale.
`flat = true` replaces the likelihood by a constant, so that the kernels
target the prior alone.
"""
function setup(
        problem, policy::Symbol; v::Real, tau2::Real = 0.25 / problem.k^2,
        flat::Bool = false
    )
    X = Matrix{Float64}(problem.X)
    grid = getfield(M4Tiny.POLICIES, policy).grid
    s = GR.Support(
        X, M4Tiny.midpoints(X), problem.alpha, problem.beta, nothing,
        grid.min_leaf_n, ones(size(X, 2)), grid.all_variables, grid.small_node_n,
        grid.small_node_factor
    )
    t = M4Tiny.transformed(problem.y)
    trees = Any[tree for (tree, _) in GR.enumerate_trees(s)]
    index = Dict(TR.key(tree) => i for (i, tree) in enumerate(trees))
    logmass = [log(GR.tree_mass(s, tree)) for tree in trees]
    rs = GR.routing(s)
    loglik = flat ? zeros(length(trees)) :
        [TR.loglik(rs, tree, t.ystar, Float64(v), Float64(tau2)) for tree in trees]
    return (
        support = s, policy = policy, trees = trees, index = index, logmass = logmass,
        loglik = loglik, logtarget = logmass .+ loglik, ystar = t.ystar, center = t.center,
        scale = t.scale, v = Float64(v), tau2 = Float64(tau2), problem = problem,
    )
end

# The stated target of the approved page: tree prior times integrated
# likelihood, normalized over the support.
function stated_target(st)
    w = st.logtarget .- maximum(st.logtarget)
    p = exp.(w)
    return p ./ sum(p)
end

# ─── Tree helpers ───────────────────────────────────────────────────────────

# Internal nodes as (lr path, rule-step path) pairs, root first.
function internal_nodes(@nospecialize(tree), path = Any[], lr = ())
    tree === nothing && return Any[]
    v, k, left, right = tree
    return vcat(
        Any[(lr, path)],
        internal_nodes(left, vcat(path, [(v, k, true)]), (lr..., :l)),
        internal_nodes(right, vcat(path, [(v, k, false)]), (lr..., :r))
    )
end

ninternal(@nospecialize(tree)) = tree === nothing ? 0 : 1 + ninternal(tree[3]) + ninternal(tree[4])

# Every rule of the tree is grid-available given its ancestors.
function valid(s, @nospecialize(tree), path = Any[])
    tree === nothing && return true
    v, k, left, right = tree
    (v, k) in GR.eligible(s, path) || return false
    return valid(s, left, vcat(path, [(v, k, true)])) &&
        valid(s, right, vcat(path, [(v, k, false)]))
end

# m_g(T), m_p(T) of the approved pages: 0 with no eligible leaf, 1 at a
# root-only tree with an eligible leaf, `birth` otherwise.
function move_type(@nospecialize(tree), nsites::Int, birth::Float64)
    nsites == 0 && return (0.0, tree === nothing ? 0.0 : 1.0)
    tree === nothing && return (1.0, 0.0)
    return (birth, 1 - birth)
end

# Accepted mass `q * a` from state i to state j; the rest stays at i.
function _accept!(P, i, j, q, a)
    j == i && return nothing
    P[i, j] += q * a
    return nothing
end

function _close_rows!(P)
    for i in axes(P, 1)
        P[i, i] = 0.0
        P[i, i] = 1 - sum(@view P[i, :])
        P[i, i] < -1.0e-12 && error("row $i of a kernel exceeds one")
        P[i, i] = max(P[i, i], 0.0)
    end
    return P
end

# ─── Grow and prune ─────────────────────────────────────────────────────────

"""
    grow_prune(st; kappa = false, birth = 0.5) -> (P, edges)

The grow/prune kernel with the engine's rule proposal (`pi'_u`, which for
`wbart` leaves a rejected remainder when a column has no cut left). With
`kappa = true` a grow from a single-split tree is accepted with
`min{1, R_g / 2}` (wbart addendum). `edges` lists every grow with its
stated ratio `R_g` and whether the factor applied.
"""
function grow_prune(st; kappa::Bool = false, birth::Float64 = 0.5)
    s, trees, lt = st.support, st.trees, st.logtarget
    n = length(trees)
    P = zeros(n, n)
    edges = Any[]
    for (i, tree) in enumerate(trees)
        sites = GR.grow_sites(s, tree)
        cherries = TR.cherry_paths(tree)
        m_g, m_p = move_type(tree, length(sites), birth)
        for (lr, path) in sites, (variable, k) in GR.eligible(s, path)
            q_forward = m_g / length(sites) * GR.rule_mass(s, path, variable, k)
            proposed = TR.replace_at(tree, lr, (variable, k, nothing, nothing))
            GR.in_support(s, proposed) || continue
            j = st.index[TR.key(proposed)]
            sites_to = GR.grow_sites(s, proposed)
            _, m_p_to = move_type(proposed, length(sites_to), birth)
            q_reverse = m_p_to / length(TR.cherry_paths(proposed))
            ratio = exp(lt[j] - lt[i]) * q_reverse / q_forward
            factor = kappa && ninternal(tree) == 1 ? 0.5 : 1.0
            _accept!(P, i, j, q_forward, min(1.0, factor * ratio))
            push!(edges, (from = i, to = j, ratio = ratio, kappa = factor))
        end
        for lr in cherries
            variable, k, _, _ = TR.subtree(tree, lr)
            proposed = TR.replace_at(tree, lr, nothing)
            j = st.index[TR.key(proposed)]
            q_forward = m_p / length(cherries)
            sites_to = GR.grow_sites(s, proposed)
            m_g_to, _ = move_type(proposed, length(sites_to), birth)
            _, path = only(filter(site -> site[1] == lr, sites_to))
            q_reverse = m_g_to / length(sites_to) * GR.rule_mass(s, path, variable, k)
            _accept!(P, i, j, q_forward, min(1.0, exp(lt[j] - lt[i]) * q_reverse / q_forward))
        end
    end
    return (P = _close_rows!(P), edges = edges)
end

# ─── Change ─────────────────────────────────────────────────────────────────

# The variable part of pi'_u at the node: weight over the grid-available
# variables (equal weights in every engine run here).
function _variable_mass(s, path)
    variables = unique(first.(GR.eligible(s, path)))
    total = sum(s.weights[h] for h in variables)
    return Dict(h => s.weights[h] / total for h in variables)
end

# The admissible cut set R_u(v) of the addenda: the cuts of `v` available
# from the ancestors of u that keep every rule below u grid-available.
function admissible(s, @nospecialize(tree), lr, path, variable)
    _, _, left, right = TR.subtree(tree, lr)
    return [
        k for (h, k) in GR.eligible(s, path)
            if h == variable && valid(s, (variable, k, left, right), path)
    ]
end

"""
    change(st; corrected = false) -> (P, pairs)

The change kernel of dbarts and BayesTree. With `corrected = false` the
acceptance is the engines', `min{1, pi(T')/pi(T)}`; with `corrected = true`
it is the Metropolis-Hastings probability `A*_ch` of the addenda.
`pairs` lists every accepted-or-not proposal between two support trees with
the node, the old and new rules and whether the subtree of the node holds
no rule (both children leaves).
"""
function change(st; corrected::Bool = false)
    s, trees, lt = st.support, st.trees, st.logtarget
    n = length(trees)
    P = zeros(n, n)
    pairs = Any[]
    for (i, tree) in enumerate(trees)
        nodes = internal_nodes(tree)
        isempty(nodes) && continue
        for (lr, path) in nodes
            old_v, old_k, left, right = TR.subtree(tree, lr)
            omega = _variable_mass(s, path)
            old_set = admissible(s, tree, lr, path, old_v)
            for (new_v, w) in omega
                cuts = admissible(s, tree, lr, path, new_v)
                isempty(cuts) && continue
                for new_k in cuts
                    (new_v, new_k) == (old_v, old_k) && continue
                    proposed = TR.replace_at(tree, lr, (new_v, new_k, left, right))
                    GR.in_support(s, proposed) || continue
                    j = st.index[TR.key(proposed)]
                    q = 1 / length(nodes) * w / length(cuts)
                    ratio = exp(lt[j] - lt[i])
                    correction = omega[old_v] * length(cuts) / (w * length(old_set))
                    corrected && (ratio *= correction)
                    _accept!(P, i, j, q, min(1.0, ratio))
                    push!(
                        pairs, (
                            from = i, to = j, lr = lr, old = (old_v, old_k),
                            new = (new_v, new_k), cherry = left === nothing && right === nothing,
                            omitted_factor = correction,
                        )
                    )
                end
            end
        end
    end
    return (P = _close_rows!(P), pairs = pairs)
end

# ─── Swap ───────────────────────────────────────────────────────────────────

"""
    swap(st) -> P

The swap kernel of dbarts and BayesTree: node uniform on the internal nodes
with an internal child; a rule shared by two internal children is exchanged
with both, otherwise an internal child (one half each when both are) is
exchanged with the parent; an exchange that leaves a rule outside its grid
range proposes nothing; acceptance `min{1, pi(T')/pi(T)}`.
"""
function swap(st)
    s, trees, lt = st.support, st.trees, st.logtarget
    n = length(trees)
    P = zeros(n, n)
    for (i, tree) in enumerate(trees)
        nodes = [
            (lr, path) for (lr, path) in internal_nodes(tree)
                if TR.subtree(tree, lr)[3] !== nothing || TR.subtree(tree, lr)[4] !== nothing
        ]
        isempty(nodes) && continue
        for (lr, _) in nodes
            v, k, left, right = TR.subtree(tree, lr)
            options = Any[]
            if left !== nothing && right !== nothing && (left[1], left[2]) == (right[1], right[2])
                push!(
                    options, (
                        (
                            left[1], left[2], (v, k, left[3], left[4]),
                            (v, k, right[3], right[4]),
                        ), 1.0,
                    )
                )
            else
                internal = [
                    side for side in (:l, :r)
                        if (side === :l ? left : right) !== nothing
                ]
                for side in internal
                    child = side === :l ? left : right
                    moved = (v, k, child[3], child[4])
                    node = side === :l ? (child[1], child[2], moved, right) :
                        (child[1], child[2], left, moved)
                    push!(options, (node, 1 / length(internal)))
                end
            end
            for (node, share) in options
                proposed = TR.replace_at(tree, lr, node)
                valid(s, proposed) || continue
                GR.in_support(s, proposed) || continue
                j = st.index[TR.key(proposed)]
                _accept!(P, i, j, share / length(nodes), min(1.0, exp(lt[j] - lt[i])))
            end
        end
    end
    return _close_rows!(P)
end

# ─── The engines' kernels ───────────────────────────────────────────────────

"""
    engine_kernel(st, name; probabilities = nothing) -> P

- `:wbart`: grow and prune with the factor kappa (wbart addendum);
- `:grow_prune`: grow and prune, exact for the stated target (dbarts with
  `birth_death = 1 - 1e-12`; the remaining 1e-12 is neglected);
- `:mixture`: `probabilities = (grow_prune, change, swap)` with change as
  the engines accept it; default (0.5, 0.4, 0.1), the dbarts default and
  BayesTree's fixed mixture;
- `:corrected_mixture`: the same with the change acceptance `A*_ch`.
"""
function engine_kernel(st, name::Symbol; probabilities = (0.5, 0.4, 0.1))
    name === :wbart && return grow_prune(st; kappa = true).P
    name === :grow_prune && return grow_prune(st).P
    g, c, w = probabilities
    corrected = name === :corrected_mixture
    (name === :mixture || corrected) || error("unknown kernel $name")
    return g .* grow_prune(st).P .+ c .* change(st; corrected = corrected).P .+ w .* swap(st)
end

# ─── Stationary law and chain properties ────────────────────────────────────

"""
    stationary(P) -> NamedTuple

The stationary distribution of `P` (left eigenvector for eigenvalue one,
from the linear system `pi' (P - I) = 0`, `sum(pi) = 1`), with checks:
irreducible (every state reaches every other), aperiodic (irreducible with
a positive diagonal entry), the residual `maximum |pi' P - pi'|`, and the
second-largest eigenvalue modulus.
"""
function stationary(P::AbstractMatrix)
    n = size(P, 1)
    A = vcat(Matrix(P' - I), ones(1, n))
    b = vcat(zeros(n), 1.0)
    law = A \ b
    irreducible = TR.irreducible(P)
    aperiodic = irreducible && any(>(0), diag(P))
    moduli = sort(abs.(eigvals(Matrix(P))); rev = true)
    return (
        law = law, irreducible = irreducible, aperiodic = aperiodic,
        residual = maximum(abs.(P' * law .- law)), minimum = minimum(law),
        slem = length(moduli) > 1 ? moduli[2] : 0.0,
    )
end

# Largest violation of detailed balance `law_i P_ij = law_j P_ji`, relative
# to the larger flow.
function balance_violation(P, law)
    worst = 0.0
    for i in axes(P, 1), j in axes(P, 2)
        i < j || continue
        a, b = law[i] * P[i, j], law[j] * P[j, i]
        top = max(a, b)
        top > 0 && (worst = max(worst, abs(a - b) / top))
    end
    return worst
end

"""
    asymptotic_variance(P, law, f) -> Float64

`sigma^2_f = Var(f) + 2 sum_{k>=1} Cov(f(X_0), f(X_k))` per transition of
the stationary chain, from the fundamental matrix
`Z = (I - P + 1 law')^{-1}`: `sigma^2_f = <g, (2Z - I) g>_law` with
`g = f - E f`.
"""
function asymptotic_variance(P, law, f)
    g = f .- dot(law, f)
    Z = inv(I - P + ones(length(law)) * law')
    return dot(law .* g, (2 .* Z - I) * g)
end

# ─── Functionals ────────────────────────────────────────────────────────────

# The leaf of `tree` that a probe row falls in, as its training rows.
function _probe_rows(s, @nospecialize(tree), x, rows)
    tree === nothing && return rows
    v, k, left, right = tree
    left_rows, right_rows = TR.split_rows(GR.routing(s), rows, v, k)
    return x[v] <= s.cuts[v][k] ? _probe_rows(s, left, x, left_rows) :
        _probe_rows(s, right, x, right_rows)
end

# Leaf-value posterior at noise variance v: mean and variance.
function _leaf_posterior(r, v, tau2)
    n = length(r)
    V = 1 / (n / v + 1 / tau2)
    return (mean = V * sum(r; init = 0.0) / v, var = V)
end

"""
    tree_functionals(st) -> NamedTuple of vectors over the support

Per tree: the number of leaves, the split count on each variable, the
conditional mean of the regression function at every probe given the tree
(original units), and the conditional mean of the residual sum of squares
on the transformed scale.
"""
function tree_functionals(st)
    s = st.support
    rs = GR.routing(s)
    p = size(s.X, 2)
    probes = Matrix{Float64}(st.problem.probes)
    rows = GR.all_rows(s)
    leaves = Float64[]
    counts = [Float64[] for _ in 1:p]
    probe = [Float64[] for _ in axes(probes, 1)]
    rss = Float64[]
    for tree in st.trees
        split_counts = zeros(Int, p)
        for (lr, _) in internal_nodes(tree)
            split_counts[TR.subtree(tree, lr)[1]] += 1
        end
        push!(leaves, sum(split_counts) + 1)
        foreach(j -> push!(counts[j], split_counts[j]), 1:p)
        for i in axes(probes, 1)
            leaf = _probe_rows(s, tree, probes[i, :], rows)
            mu = _leaf_posterior(st.ystar[leaf], st.v, st.tau2).mean
            push!(probe[i], st.center + st.scale * mu)
        end
        total = 0.0
        for leaf in _leaf_rowsets(rs, tree, rows)
            r = st.ystar[leaf]
            post = _leaf_posterior(r, st.v, st.tau2)
            total += sum(abs2, r .- post.mean; init = 0.0) + length(r) * post.var
        end
        push!(rss, total)
    end
    return (leaves = leaves, counts = counts, probe = probe, rss = rss)
end

function _leaf_rowsets(rs, @nospecialize(tree), rows)
    tree === nothing && return Any[rows]
    v, k, left, right = tree
    left_rows, right_rows = TR.split_rows(rs, rows, v, k)
    return vcat(_leaf_rowsets(rs, left, left_rows), _leaf_rowsets(rs, right, right_rows))
end

"""
    functional_values(st, law; nu, feature_names) -> Dict

The expected values, under the structure law `law`, of the predeclared
functionals by the names `OracleRunner.functionals` gives them. The leaf
values given the tree are their exact conditional at noise variance
`st.v`, so the probe means are exact. The noise variance's mean is that of
its full conditional, `(nu * v + E RSS) / (nu + n - 2)` in original units,
with `v` the variance the kernel holds fixed and `E RSS` the stationary
mean of the residual sum of squares.
"""
function functional_values(st, law; nu::Real, feature_names)
    f = tree_functionals(st)
    n = length(st.ystar)
    values = Dict{String, Float64}("tree_size" => dot(law, f.leaves))
    for (j, name) in enumerate(feature_names)
        values["variable_count[$(name)]"] = dot(law, f.counts[j])
    end
    for i in eachindex(f.probe)
        values["f(probe:$(i))"] = dot(law, f.probe[i])
    end
    values["sigma2"] = st.scale^2 * (nu * st.v + dot(law, f.rss)) / (nu + n - 2)
    return values
end

"""
    mcse_prediction(st, P, law, functional; iterations) -> Float64

The Monte Carlo standard error of the mean of a structure functional over
`iterations` transitions of the stationary chain, from its asymptotic
variance. Used to size run lengths before any engine run; the screen uses
the MCSE estimated from the draws.
"""
mcse_prediction(P, law, values; iterations) =
    sqrt(max(asymptotic_variance(P, law, values), 0.0) / iterations)

# ─── The noise variance ─────────────────────────────────────────────────────

# Nodes and weights of the Gauss-Hermite rule for a standard normal
# expectation (Golub-Welsch: eigen-decomposition of the Jacobi matrix of the
# probabilists' Hermite polynomials).
function _gauss_hermite(count::Int)
    J = SymTridiagonal(zeros(count), sqrt.(Float64.(1:(count - 1))))
    decomposition = eigen(J)
    return (nodes = decomposition.values, weights = decomposition.vectors[1, :] .^ 2)
end

"""
    noise_averaged(problem, policy, name; lambda, nu, tau2, nodes = 20,
                   probabilities, feature_names) -> NamedTuple

What the engines run with `sigdf = nu` (large) rather than at a fixed
variance: at each iteration the structure kernel uses the noise variance
drawn at the end of the previous one, from
`IG((nu + n)/2, (nu * lambda + RSS)/2)`. With `nu` large that draw is
nearly independent of the tree (its dependence on the RSS is of order
`1/nu`), so the structure chain is driven by the kernel averaged over it,
`K_bar = E_v[K_v]`. This computes `K_bar` by Gauss-Hermite quadrature over
the normal approximation of that law (mean `(nu*lambda + E RSS)/(nu + n - 2)`,
relative standard deviation `sqrt(2/(nu + n - 4))`), its stationary law,
and the functionals averaged over the same nodes. Returns those values and
the largest absolute difference from the fixed-variance values.
"""
function noise_averaged(
        problem, policy::Symbol, name::Symbol; lambda::Real, nu::Real,
        tau2::Real, nodes::Int = 20, probabilities = (0.5, 0.4, 0.1), feature_names
    )
    fixed = setup(problem, policy; v = lambda, tau2 = tau2)
    fixed_law = stationary(engine_kernel(fixed, name; probabilities = probabilities)).law
    fixed_values = functional_values(fixed, fixed_law; nu = nu, feature_names = feature_names)
    n = length(problem.y)
    centre = (nu * lambda + dot(fixed_law, tree_functionals(fixed).rss)) / (nu + n - 2)
    spread = centre * sqrt(2 / (nu + n - 4))
    rule = _gauss_hermite(nodes)
    states = [setup(problem, policy; v = centre + spread * z, tau2 = tau2) for z in rule.nodes]
    K = sum(
        w .* engine_kernel(st, name; probabilities = probabilities)
            for (w, st) in zip(rule.weights, states)
    )
    law = stationary(K).law
    values = Dict{String, Float64}()
    for (w, st) in zip(rule.weights, states)
        for (key, value) in functional_values(st, law; nu = nu, feature_names = feature_names)
            values[key] = get(values, key, 0.0) + w * value
        end
    end
    difference = maximum(abs(values[key] - fixed_values[key]) for key in keys(values))
    return (
        values = values, fixed = fixed_values, difference = difference,
        law_difference = maximum(abs.(law .- fixed_law)), centre = centre, spread = spread,
    )
end

# ─── Addendum checks ────────────────────────────────────────────────────────

"""
    wbart_edge_check(st) -> NamedTuple

The wbart addendum's statement "One pair of trees": for every grow from a
single-split tree `T_1` to a two-split tree `T_2`,
`K(T_1 -> T_2) / K(T_2 -> T_1) = pi(T_2)/pi(T_1) * h(r)` with
`h(r) = 1/2, r/2, 1` for `r <= 1`, `1 < r < 2`, `r >= 2`; for every other
grow and its reverse prune the ratio is `pi(T')/pi(T)`. Returns the largest
relative deviation in each group and the ratios `r`.
"""
function wbart_edge_check(st)
    gp = grow_prune(st; kappa = true)
    P = gp.P
    lt = st.logtarget
    h(r) = r <= 1 ? 0.5 : r < 2 ? r / 2 : 1.0
    single, other = 0.0, 0.0
    ratios = Float64[]
    for e in gp.edges
        P[e.from, e.to] > 0 || continue
        observed = P[e.from, e.to] / P[e.to, e.from]
        exact = exp(lt[e.to] - lt[e.from])
        if e.kappa < 1
            push!(ratios, e.ratio)
            single = max(single, abs(observed / (exact * h(e.ratio)) - 1))
        else
            other = max(other, abs(observed / exact - 1))
        end
    end
    return (single_split = single, other = other, ratios = ratios)
end

"""
    modified_target(st) -> Vector

`pi~(T) ∝ pi(T) (1/2)^{1{|I(T)| >= 2}}`, the wbart addendum's modified
target.
"""
function modified_target(st)
    w = st.logtarget .+ [ninternal(t) >= 2 ? log(0.5) : 0.0 for t in st.trees]
    p = exp.(w .- maximum(w))
    return p ./ sum(p)
end

"""
    cherry_change_check(st) -> NamedTuple

The special case of the dbarts and BayesTree addenda: on a change at a node
whose two children are leaves, the engine's change kernel satisfies
`K(T -> T') / K(T' -> T) = [pi(T') pi'_u(rule'_u)] / [pi(T) pi'_u(rule_u)]`,
i.e. it counts the rule mass at the node twice; the omitted factor is
`pi'_u(v, c) / pi'_u(v', c')`. Returns the largest relative deviation of
each statement over all such pairs, and the number of pairs that change
the variable.
"""
function cherry_change_check(st)
    ch = change(st)
    P = ch.P
    lt = st.logtarget
    s = st.support
    double, factor = 0.0, 0.0
    changed = 0
    for pr in ch.pairs
        pr.cherry || continue
        P[pr.from, pr.to] > 0 || continue
        _, path = only(filter(x -> x[1] == pr.lr, internal_nodes(st.trees[pr.from])))
        mass_old = GR.rule_mass(s, path, pr.old...)
        mass_new = GR.rule_mass(s, path, pr.new...)
        observed = P[pr.from, pr.to] / P[pr.to, pr.from]
        predicted = exp(lt[pr.to] - lt[pr.from]) * mass_new / mass_old
        double = max(double, abs(observed / predicted - 1))
        factor = max(factor, abs(pr.omitted_factor / (mass_old / mass_new) - 1))
        pr.old[1] != pr.new[1] && (changed += 1)
    end
    return (double_count = double, omitted_factor = factor, variable_changes = changed)
end

end # module
