# M9, bartMachine features: the MIA model (src/mia.jl). Layers T2 to T4 and
# T8 of design note plan/testing-and-validation, against references written
# here that do not use the package's MIA code:
#
# - the rule prior of a node with missing values sums to one over its support
#   (uniform and unequal covariate weights);
# - the tree prior of an enumerated support sums to one;
# - every grow, prune and change ratio of the implementation, on every tree of
#   enumerated supports with missing values, equals the ratio of target
#   masses and proposal probabilities computed independently, which is
#   detailed balance of the Metropolis-Hastings kernel;
# - the chain (one tree, noise variance fixed) reproduces the exact posterior
#   of the tree structures and of the regression function at probes with
#   missing values; the same for a probit outcome (leaf integrals by
#   quadrature); and with two trees and the noise variance sampled (the
#   variance integrated by quadrature);
# - routing, indicators, counts and the error paths.
#
# Tolerances: 1e-11 for deterministic quantities; chains use batch means with
# 5 standard errors and a separate bound on each standard error. Seeds are
# fixed and were not selected.

using LinearAlgebra: det, I
using Random: Xoshiro
import SpecialFunctions
erfc_ref(x) = SpecialFunctions.erfc(x)
loggamma_ref(x) = SpecialFunctions.loggamma(x)

module MIARef
    # An independent reference: trees as nested tuples, `nothing` a leaf and
    # `(j, c, missleft, left, right)` an internal node. The prior is the one the
    # approved specification and src/mia.jl state, written from the formulas.

    goes_left(x, c, ml) = isnan(x) ? ml : x <= c
    present(X, rows, j) = sort!(unique!([X[i, j] for i in rows if !isnan(X[i, j])]))
    eligible(X, rows) = [j for j in axes(X, 2) if length(present(X, rows, j)) >= 2]
    weight(w, j) = w === nothing ? 1.0 : w[j]
    psplit(alpha, beta, d) = alpha * (1 + d)^(-beta)

    # Every rule of a node with its prior mass.
    function rules(X, rows, w)
        E = eligible(X, rows)
        total = sum(weight(w, j) for j in E; init = 0.0)
        out = Tuple{Int, Float64, Bool, Float64}[]
        for j in E
            vals = present(X, rows, j)
            for c in vals[1:(end - 1)], ml in (true, false)
                push!(out, (j, c, ml, weight(w, j) / total / (length(vals) - 1) / 2))
            end
        end
        return out
    end

    split_rows(X, rows, j, c, ml) = (
        [i for i in rows if goes_left(X[i, j], c, ml)],
        [i for i in rows if !goes_left(X[i, j], c, ml)],
    )

    # All trees on `rows` at depth `d`, up to `maxdepth` (beyond which none is
    # grown; supports are chosen so that this never binds).
    function trees(X, rows, w, d, maxdepth)
        out = Any[nothing]
        d >= maxdepth && return out
        for (j, c, ml, _) in rules(X, rows, w)
            L, R = split_rows(X, rows, j, c, ml)
            for l in trees(X, L, w, d + 1, maxdepth), r in trees(X, R, w, d + 1, maxdepth)
                push!(out, (j, c, ml, l, r))
            end
        end
        return out
    end

    function logprior(X, rows, w, alpha, beta, tree, d = 0)
        p = isempty(eligible(X, rows)) ? 0.0 : psplit(alpha, beta, d)
        tree === nothing && return log1p(-p)
        j, c, ml, l, r = tree
        mass = only(m for (jj, cc, mm, m) in rules(X, rows, w) if (jj, cc, mm) == (j, c, ml))
        L, R = split_rows(X, rows, j, c, ml)
        return log(p) + log(mass) + logprior(X, L, w, alpha, beta, l, d + 1) +
            logprior(X, R, w, alpha, beta, r, d + 1)
    end

    # The leaf of each row, as the list of row sets of the leaves in preorder.
    function leaf_rows(X, rows, tree)
        tree === nothing && return [rows]
        j, c, ml, l, r = tree
        L, R = split_rows(X, rows, j, c, ml)
        return vcat(leaf_rows(X, L, l), leaf_rows(X, R, r))
    end

    function leaf_of(X, rows, tree, x)
        tree === nothing && return 1
        j, c, ml, l, r = tree
        L, R = split_rows(X, rows, j, c, ml)
        goes_left(x[j], c, ml) && return leaf_of(X, L, l, x)
        return length(leaf_rows(X, L, l)) + leaf_of(X, R, r, x)
    end

    # The leaf-incidence matrix of a tree on the rows of X.
    function incidence(X, tree)
        sets = leaf_rows(X, collect(axes(X, 1)), tree)
        Z = zeros(size(X, 1), length(sets))
        for (k, s) in enumerate(sets), i in s
            Z[i, k] = 1
        end
        return Z
    end

    # Structural lists for proposal probabilities.
    function nodes(tree, path = Symbol[])
        tree === nothing && return [(path, :leaf)]
        j, c, ml, l, r = tree
        kind = (l === nothing && r === nothing) ? :cherry : :internal
        return vcat([(path, kind)], nodes(l, vcat(path, :l)), nodes(r, vcat(path, :r)))
    end
    subtree(tree, path) = isempty(path) ? tree :
        subtree(tree[path[1] === :l ? 4 : 5], path[2:end])
    replace_at(tree, path, new) = isempty(path) ? new :
        (
            path[1] === :l ? (tree[1], tree[2], tree[3], replace_at(tree[4], path[2:end], new), tree[5]) :
            (tree[1], tree[2], tree[3], tree[4], replace_at(tree[5], path[2:end], new))
        )
    function rows_at(X, tree, path)
        rows = collect(axes(X, 1))
        t = tree
        for step in path
            j, c, ml, l, r = t
            L, R = split_rows(X, rows, j, c, ml)
            rows, t = step === :l ? (L, l) : (R, r)
        end
        return rows
    end
    growable_leaves(X, tree) = [
        p for (p, k) in nodes(tree) if k === :leaf &&
            !isempty(eligible(X, rows_at(X, tree, p)))
    ]
    cherries(tree) = [p for (p, k) in nodes(tree) if k === :cherry]
end # module MIARef

# The log marginal likelihood of `y` given a set of trees, leaves N(0, tau2)
# and noise variance sigma2, from the multivariate normal density.
function mia_ref_loglik(X, y, trees, tau2, sigma2)
    n = length(y)
    S = sigma2 * Matrix(1.0I, n, n)
    for t in trees
        Z = MIARef.incidence(X, t)
        S += tau2 * Z * Z'
    end
    return -0.5 * (n * log(2pi) + log(det(S)) + y' * (S \ y))
end

# Load a reference tree into tree `t` of a sampler, with the growable flags of
# the leaves and the training rows' leaves.
function mia_load!(s, t, tree)
    BART = BayesianAdditiveRegressionTrees
    X = s.X
    n = size(X, 1)
    newtree = BART._MIATree(BART._mia_growable(X, 1:n))
    function walk(node, sub, rows)
        sub === nothing && return
        j, c, ml, l, r = sub
        L, R = MIARef.split_rows(X, rows, j, c, ml)
        a, b = BART._mia_split!(
            newtree, node, j, c, ml, BART._mia_growable(X, L),
            BART._mia_growable(X, R)
        )
        for i in L
            s.leaf_of[i, t] = a
        end
        for i in R
            s.leaf_of[i, t] = b
        end
        walk(a, l, L)
        return walk(b, r, R)
    end
    s.leaf_of[:, t] .= 1
    walk(Int32(1), tree, collect(1:n))
    s.trees[t] = newtree
    return s
end

# The node id of a reference path in a loaded tree.
function mia_node(tree, path)
    node = Int32(1)
    for step in path
        node = step === :l ? tree.left[node] : tree.right[node]
    end
    return node
end

# A tree key of the sampler's tree, comparable with reference trees.
function mia_ref_of(tree, node = Int32(1))
    BART = BayesianAdditiveRegressionTrees
    BART._mia_isleaf(tree, node) && return nothing
    return (
        Int(tree.var[node]), tree.cut[node], tree.missleft[node],
        mia_ref_of(tree, tree.left[node]), mia_ref_of(tree, tree.right[node]),
    )
end

const MIA_X1 = [0.0 1.0; 1.0 NaN; 2.0 0.0; NaN 1.0; 3.0 2.0]
const MIA_Y1 = [-0.3, 0.1, 0.25, 0.4, 0.05]
const MIA_X2 = [0.0 NaN; 1.0 1.0; NaN 0.0; 2.0 NaN]
const MIA_Y2 = [0.4, -0.2, 0.3, -0.1]
const MIA_Z = 5.0

function mia_test_sampler(
        X, y; ntrees = 1, tau2 = 0.04, alpha = 0.95, beta = 2.0,
        sigma2 = 0.02, sample_sigma2 = false, moves = (2.5, 2.5, 4.0) ./ 9, weights = nothing,
        seed = 1, labels = nothing, nu = 3.0, lambda = 0.01, offset = 0.0
    )
    BART = BayesianAdditiveRegressionTrees
    return BART._mia_sampler(
        Float64.(X), Float64.(y), labels, offset; ntrees = ntrees,
        tau2 = tau2, alpha = alpha, beta = beta, nu = nu, lambda = lambda, sigma2 = sigma2,
        sample_sigma2 = sample_sigma2, moves = moves, weights = weights,
        rng = BART._chain_rng(UInt64(seed), 1)
    )
end

@testset "M9: MIA model (bartMachine features)" begin
    BART = BayesianAdditiveRegressionTrees

    @testset "rule prior: normalisation with missing values" begin
        for X in (MIA_X1, MIA_X2), w in (nothing, [1.0, 3.5])
            rows = collect(axes(X, 1))
            total = 0.0
            for j in axes(X, 2), c in unique(filter(!isnan, X[:, j])), ml in (true, false)
                lp = BART._mia_rule_logprior(X, rows, w, j, c, ml)
                isfinite(lp) && (total += exp(lp))
            end
            @test isapprox(total, 1.0; atol = 1.0e-12)
            for (j, c, ml, mass) in MIARef.rules(X, rows, w)
                @test isapprox(
                    exp(BART._mia_rule_logprior(X, rows, w, j, c, ml)), mass;
                    rtol = 1.0e-11
                )
            end
        end
        # The largest present value is not a split value, and a predictor with
        # a single present value (and missing ones) is not eligible.
        X = [0.0 5.0; 1.0 NaN; 2.0 NaN]
        @test BART._mia_rule_logprior(X, 1:3, nothing, 1, 2.0, true) == -Inf
        @test BART._mia_rule_logprior(X, 1:3, nothing, 2, 5.0, true) == -Inf
        @test isapprox(
            exp(BART._mia_rule_logprior(X, 1:3, nothing, 1, 0.0, false)), 1 / 4;
            rtol = 1.0e-12
        )
        @test !BART._mia_eligible(X, 1:3, 2)
    end

    @testset "tree prior of an enumerated support sums to one" begin
        for (X, w) in ((MIA_X1, nothing), (MIA_X2, nothing), (MIA_X2, [2.0, 1.0]))
            support = MIARef.trees(X, collect(axes(X, 1)), w, 0, 10)
            total = sum(
                exp(MIARef.logprior(X, collect(axes(X, 1)), w, 0.95, 2.0, t))
                    for t in support
            )
            @test isapprox(total, 1.0; atol = 1.0e-12)
            @test length(support) > 10
        end
    end

    @testset "detailed balance of grow, prune and change by enumeration" begin
        alpha, beta, tau2, sigma2 = 0.95, 1.0, 0.04, 0.02
        moves = (2.5, 2.5, 4.0) ./ 9
        checked = 0
        for (X, y, w) in ((MIA_X1, MIA_Y1, nothing), (MIA_X2, MIA_Y2, [2.0, 1.0]))
            rows = collect(axes(X, 1))
            support = MIARef.trees(X, rows, w, 0, 10)
            target(t) = MIARef.logprior(X, rows, w, alpha, beta, t) +
                mia_ref_loglik(X, y, [t], tau2, sigma2)
            pmove(t, k) = t === nothing ? (k == 1 ? 1.0 : 0.0) : moves[k]
            s = mia_test_sampler(
                X, y; tau2 = tau2, alpha = alpha, beta = beta,
                sigma2 = sigma2, weights = w
            )
            for tree in support
                G = MIARef.growable_leaves(X, tree)
                W = MIARef.cherries(tree)
                # Grow at every growable leaf by every rule: the reverse is a
                # prune of the new cherry.
                for path in G, (j, c, ml, mass) in MIARef.rules(X, MIARef.rows_at(X, tree, path), w)
                    new = MIARef.replace_at(tree, path, (j, c, ml, nothing, nothing))
                    forward = log(pmove(tree, 1)) - log(length(G)) + log(mass)
                    backward = log(pmove(new, 2)) - log(length(MIARef.cherries(new)))
                    expected = target(new) - target(tree) + backward - forward
                    mia_load!(s, 1, tree)
                    BART._mia_residual!(s, 1)
                    logr, = BART._mia_grow_logratio(s, 1, mia_node(s.trees[1], path), j, c, ml)
                    @test isapprox(logr, expected; atol = 1.0e-11)
                    # The prune from the new tree has the opposite ratio.
                    mia_load!(s, 1, new)
                    BART._mia_residual!(s, 1)
                    @test isapprox(
                        BART._mia_prune_logratio(s, 1, mia_node(s.trees[1], path)),
                        -expected; atol = 1.0e-11
                    )
                    checked += 2
                end
                # Change every cherry to every rule of its node.
                for path in W
                    old = MIARef.subtree(tree, path)
                    for (j, c, ml, mass) in MIARef.rules(X, MIARef.rows_at(X, tree, path), w)
                        new = MIARef.replace_at(tree, path, (j, c, ml, nothing, nothing))
                        oldmass = only(
                            m for (jj, cc, mm, m) in
                                MIARef.rules(X, MIARef.rows_at(X, tree, path), w)
                                if (jj, cc, mm) == old[1:3]
                        )
                        expected = target(new) - target(tree) + log(oldmass) - log(mass)
                        mia_load!(s, 1, tree)
                        BART._mia_residual!(s, 1)
                        logr, = BART._mia_change_logratio(
                            s, 1, mia_node(s.trees[1], path), j,
                            c, ml
                        )
                        @test isapprox(logr, expected; atol = 1.0e-11)
                        checked += 1
                    end
                end
            end
        end
        @test checked > 500
        REFERENCE_MODE.progress && println(
            stderr, "  MIA detailed balance: ", checked,
            " move ratios checked"
        )
    end

    # Batch means of indicator and probe functionals of a chain.
    function mia_chain_batches(s, functionals, nbatches, batch_length, burn)
        for _ in 1:burn
            BART._mia_sweep!(s)
        end
        out = zeros(nbatches, length(functionals(s)))
        for b in 1:nbatches
            acc = zeros(size(out, 2))
            for _ in 1:batch_length
                BART._mia_sweep!(s)
                acc .+= functionals(s)
            end
            out[b, :] .= acc ./ batch_length
        end
        return out
    end

    function mia_check_chain(estimate_batches, targets, scales, label)
        estimate, mcse = m3_batch_summary(estimate_batches)
        worst = 0.0
        for j in eachindex(targets)
            @test mcse[j] < 0.05 * scales[j]
            if mcse[j] == 0
                @test targets[j] < 1.0e-3
                continue
            end
            z = abs(estimate[j] - targets[j]) / mcse[j]
            worst = max(worst, z)
            @test z <= MIA_Z
        end
        REFERENCE_MODE.progress && println(stderr, "  MIA ", label, ": worst |z| = ", worst)
        return worst
    end

    # Probe rows (with missing values) and the value of a tree at them.
    probes = [0.5 NaN; NaN 0.5; NaN NaN; 2.5 1.5]
    function mia_probe_values(s)
        vals = zeros(size(probes, 1))
        for t in eachindex(s.trees), i in axes(probes, 1)
            tree = s.trees[t]
            node = Int32(1)
            while !BART._mia_isleaf(tree, node)
                node = BART._mia_goes_left(
                        probes[i, tree.var[node]], tree.cut[node],
                        tree.missleft[node]
                    ) ? tree.left[node] : tree.right[node]
            end
            vals[i] += tree.value[node]
        end
        return vals
    end

    @testset "chain against the exact posterior: one tree, Gaussian, sigma fixed" begin
        X, y = MIA_X1, MIA_Y1
        rows = collect(axes(X, 1))
        alpha, beta, tau2, sigma2 = 0.95, 1.0, 0.04, 0.02
        support = MIARef.trees(X, rows, nothing, 0, 10)
        logpost = [
            MIARef.logprior(X, rows, nothing, alpha, beta, t) +
                mia_ref_loglik(X, y, [t], tau2, sigma2) for t in support
        ]
        post = exp.(logpost .- maximum(logpost))
        post ./= sum(post)
        # Posterior mean at probes: E[mu_leaf | T, y] of the probe's leaf.
        probe_mean = zeros(size(probes, 1))
        for (k, t) in enumerate(support)
            sets = MIARef.leaf_rows(X, rows, t)
            for i in axes(probes, 1)
                leaf = MIARef.leaf_of(X, rows, t, probes[i, :])
                S = sum(y[sets[leaf]]; init = 0.0)
                nl = length(sets[leaf])
                probe_mean[i] += post[k] * tau2 * S / (sigma2 + nl * tau2)
            end
        end
        order = sortperm(post; rev = true)
        top = order[1:8]
        keyindex = Dict(support[k] => k for k in eachindex(support))
        for seed in 1:2
            s = mia_test_sampler(
                X, y; tau2 = tau2, alpha = alpha, beta = beta,
                sigma2 = sigma2, seed = 100 + seed
            )
            functionals(s) = vcat(
                [
                    Float64(get(keyindex, mia_ref_of(s.trees[1]), 0) == k)
                        for k in top
                ], mia_probe_values(s)
            )
            batches = mia_chain_batches(s, functionals, 40, 5000, 1000)
            targets = vcat(post[top], probe_mean)
            scales = vcat(fill(0.2, length(top)), fill(0.2, size(probes, 1)))
            mia_check_chain(batches, targets, scales, "Gaussian one tree (seed $seed)")
        end
    end

    @testset "chain against the exact posterior: probit, one tree" begin
        X = MIA_X2
        labels = Bool[1, 0, 1, 0]
        rows = collect(axes(X, 1))
        alpha, beta, tau2, offset = 0.95, 1.0, 0.5, 0.2
        Phi(x) = 0.5 * erfc_ref(-x / sqrt(2))
        grid = range(-8 * sqrt(tau2), 8 * sqrt(tau2); length = 4001)
        h = step(grid)
        function leaf_log_marginal(set)
            vals = [
                exp(-mu^2 / (2tau2)) / sqrt(2pi * tau2) *
                    prod(
                    (labels[i] ? Phi(offset + mu) : 1 - Phi(offset + mu)) for i in set;
                    init = 1.0
                ) for mu in grid
            ]
            return log(h * (sum(vals) - (vals[1] + vals[end]) / 2))
        end
        function leaf_mean(set)
            num = [
                mu * exp(-mu^2 / (2tau2)) *
                    prod(
                    (labels[i] ? Phi(offset + mu) : 1 - Phi(offset + mu)) for i in set;
                    init = 1.0
                ) for mu in grid
            ]
            den = [
                exp(-mu^2 / (2tau2)) *
                    prod(
                    (labels[i] ? Phi(offset + mu) : 1 - Phi(offset + mu)) for i in set;
                    init = 1.0
                ) for mu in grid
            ]
            return sum(num) / sum(den)
        end
        support = MIARef.trees(X, rows, nothing, 0, 10)
        logpost = [
            MIARef.logprior(X, rows, nothing, alpha, beta, t) +
                sum(leaf_log_marginal(set) for set in MIARef.leaf_rows(X, rows, t))
                for t in support
        ]
        post = exp.(logpost .- maximum(logpost))
        post ./= sum(post)
        probe_mean = zeros(size(probes, 1))
        for (k, t) in enumerate(support)
            sets = MIARef.leaf_rows(X, rows, t)
            for i in axes(probes, 1)
                probe_mean[i] += post[k] * leaf_mean(sets[MIARef.leaf_of(X, rows, t, probes[i, :])])
            end
        end
        top = sortperm(post; rev = true)[1:6]
        keyindex = Dict(support[k] => k for k in eachindex(support))
        s = mia_test_sampler(
            X, zeros(4); tau2 = tau2, alpha = alpha, beta = beta,
            sigma2 = 1.0, seed = 7, labels = labels, offset = offset
        )
        functionals(s) = vcat(
            [
                Float64(get(keyindex, mia_ref_of(s.trees[1]), 0) == k)
                    for k in top
            ], mia_probe_values(s)
        )
        batches = mia_chain_batches(s, functionals, 40, 5000, 1000)
        mia_check_chain(
            batches, vcat(post[top], probe_mean),
            vcat(fill(0.2, length(top)), fill(1.0, size(probes, 1))), "probit one tree"
        )
    end

    @testset "chain against the exact posterior: two trees, noise variance sampled" begin
        X, y = MIA_X2, MIA_Y2
        rows = collect(axes(X, 1))
        alpha, beta, tau2, nu, lambda = 0.95, 1.5, 0.02, 3.0, 0.02
        support = MIARef.trees(X, rows, nothing, 0, 10)
        lp = [MIARef.logprior(X, rows, nothing, alpha, beta, t) for t in support]
        # The noise variance on a grid of log sigma2, integrated by the
        # trapezoid rule: weight of (T1, T2, sigma2) and its moments.
        lgrid = range(log(1.0e-4), log(20.0); length = 600)
        hl = step(lgrid)
        loginvgamma(v) = (nu / 2) * log(nu * lambda / 2) - loggamma_ref(nu / 2) -
            (nu / 2 + 1) * log(v) - nu * lambda / (2v)
        npair = length(support)^2
        w = zeros(length(support), length(support))
        s2 = zeros(size(w))
        for a in eachindex(support), b in eachindex(support)
            vals = [
                exp(
                    mia_ref_loglik(X, y, [support[a], support[b]], tau2, exp(l)) +
                        loginvgamma(exp(l)) + l
                ) for l in lgrid
            ]
            trap(v) = hl * (sum(v) - (v[1] + v[end]) / 2)
            w[a, b] = exp(lp[a] + lp[b]) * trap(vals)
            s2[a, b] = exp(lp[a] + lp[b]) * trap(vals .* exp.(lgrid))
        end
        Z = sum(w)
        Es2 = sum(s2) / Z
        # Marginal of the first tree being a stump, and of both being stumps.
        pstump1 = sum(w[1, :]) / Z
        pboth = w[1, 1] / Z
        s = mia_test_sampler(
            X, y; ntrees = 2, tau2 = tau2, alpha = alpha, beta = beta,
            sigma2 = 0.05, sample_sigma2 = true, seed = 11, nu = nu, lambda = lambda
        )
        functionals(s) = [
            Float64(BART._mia_isleaf(s.trees[1], 1)),
            Float64(BART._mia_isleaf(s.trees[1], 1) && BART._mia_isleaf(s.trees[2], 1)),
            s.sigma2,
        ]
        batches = mia_chain_batches(s, functionals, 40, 5000, 1000)
        @test npair > 100
        mia_check_chain(
            batches, [pstump1, pboth, Es2], [0.2, 0.2, Es2],
            "two trees, sigma2 sampled"
        )
    end

    @testset "fits: routing, indicators, prediction, seeds" begin
        X = Matrix{Union{Missing, Float64}}(
            [
                0.0 1.0; 1.0 missing; 2.0 3.0; 3.0 2.0;
                4.0 missing; 5.0 0.0; 6.0 1.0; 7.0 missing
            ]
        )
        y = [1.0, 2.0, 2.5, 4.0, 5.0, 6.5, 7.0, 9.0]
        fit = bart_mia(
            X, y; ntrees = 4, nburn = 20, nsave = 30, seed = 5,
            missing_indicators = true
        )
        @test fit.names == ["x1", "x2", "M_x2"]
        @test fit.indicator_sources == [2]
        @test occursin("1 missingness indicators", sprint(show, fit))
        # Prediction by hand from the stored forests.
        Xnew = [0.5 missing; 6.5 2.0; missing missing]
        draws = predict(fit, Xnew; draws = true)
        @test size(draws) == (30, 1, 3)
        model = [0.5 NaN 1.0; 6.5 2.0 0.0; NaN NaN 1.0]
        f = fit.forests
        for d in 1:30, i in 1:3
            total = 0.0
            for t in 1:4
                k = f.start[t, d, 1]
                node = k
                while f.left[node] != 0
                    x = model[i, f.var[node]]
                    left = isnan(x) ? f.missleft[node] : x <= f.cut[node]
                    node = k + (left ? f.left[node] : f.right[node])
                end
                total += f.value[node]
            end
            @test isapprox(
                draws[d, 1, i], (total + 0.5) * fit.y_range + fit.y_min;
                rtol = 1.0e-12
            )
        end
        @test predict(fit, Xnew) ≈ vec(sum(draws; dims = (1, 2))) ./ 30
        @test length(fitted(fit)) == 8
        @test size(sigma(fit)) == (30, 1)
        # Seeds: same seed, same draws; chains on threads reproduce serial ones.
        again = bart_mia(
            X, y; ntrees = 4, nburn = 20, nsave = 30, seed = 5,
            missing_indicators = true
        )
        @test predict(again, Xnew; draws = true) == draws
        two = bart_mia(
            X, y; ntrees = 4, nburn = 20, nsave = 30, seed = 5, nchains = 2,
            missing_indicators = true
        )
        @test predict(two, Xnew; draws = true)[:, 1:1, :] == draws
        # Tables of numeric columns.
        table = (a = X[:, 1], b = X[:, 2])
        tfit = bart_mia(
            table, y; ntrees = 4, nburn = 20, nsave = 30, seed = 5,
            missing_indicators = true
        )
        @test tfit.names == ["a", "b", "M_b"]
        @test predict(tfit, (a = [0.5, 6.5], b = [missing, 2.0])) ≈
            predict(fit, [0.5 missing; 6.5 2.0])
        # Probit.
        labels = [0, 0, 0, 1, 0, 1, 1, 1]
        pfit = bart_mia(
            X, labels; outcome = ProbitOutcome(; offset = 0.0), ntrees = 4,
            nburn = 20, nsave = 30, seed = 5
        )
        @test all(0 .< predict(pfit, Xnew) .< 1)
        @test_throws ArgumentError sigma(pfit)
        # Errors are explicit.
        @test_throws ArgumentError bart_mia([1.0 NaN; 2.0 1.0], [1.0, 2.0])
        @test_throws ArgumentError bart_mia(Any[1.0 "a"; 2.0 "b"], [1.0, 2.0])
        @test_throws ArgumentError bart_mia(X, y; sigest = :mse)
        @test_throws ArgumentError bart_mia(X, y; covariate_weights = [1.0, 1.0, 1.0])
        @test_throws ArgumentError bart_mia(X, y; move_probabilities = (1.0, 0.0, 1.0))
        @test_throws ArgumentError bart_mia(X, fill(1.0, 8))
        @test_throws ArgumentError predict(fit, [1.0 2.0 3.0])
        @test_throws ArgumentError variable_inclusion(fit; unit = :nodes)
    end

    @testset "inclusion proportions and interaction counts" begin
        fit = bart_mia(
            [collect(0.0:0.1:3.0) sin.(0.0:0.1:3.0) ones(31)], cos.(0.0:0.1:3.0);
            ntrees = 6, nburn = 50, nsave = 40, seed = 3
        )
        f = fit.forests
        # Independent recount from the stored preorder forests.
        p = 3
        splits = zeros(Int, p)
        treesc = zeros(Int, p)
        pairs = zeros(Int, p, p)
        for d in 1:40, t in 1:6
            k = f.start[t, d, 1]
            seen = falses(p)
            present = falses(p, p)
            function walk(node, anc)
                f.left[node] == 0 && return
                j = f.var[node]
                splits[j] += 1
                seen[j] = true
                for a in anc
                    present[min(a, j), max(a, j)] = true
                end
                walk(k + f.left[node], vcat(anc, j))
                walk(k + f.right[node], vcat(anc, j))
            end
            walk(k, Int[])
            treesc .+= seen
            pairs .+= present
        end
        props = variable_inclusion(fit)
        @test vec(sum(props.counts; dims = (1, 2))) == splits
        @test props.pooled_proportion ≈ splits ./ sum(splits)
        @test props.pooled_proportion[3] == 0
        tprops = variable_inclusion(fit; unit = :trees)
        @test vec(sum(tprops.counts; dims = (1, 2))) == treesc
        ic = interaction_counts(fit)
        @test ic.counts == pairs
        @test all(ic.counts[a, b] == 0 for a in 1:p, b in 1:p if a > b)
        @test acceptance_rates(fit).grow > 0
    end
end
