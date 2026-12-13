# Feature-superset gap 13: bartMachine's interaction constraints on the MIA
# model (src/mia.jl), against a reference written here from the rule of
# design note specs/bartmachine-addendum-1 ("The rule on a path") that does
# not use the package's constraint code:
#
# - the constrained tree prior of an enumerated support sums to one;
# - every grow, prune and change ratio on every tree of enumerated supports
#   equals the ratio of target masses and proposal probabilities computed
#   independently (detailed balance), for three constraint sets including a
#   non-transitive one and the additive one;
# - the chain (one tree, noise variance fixed) reproduces the exact
#   constrained posterior of the tree structures and of the regression
#   function at probes;
# - every retained tree of a fit obeys the path rule, the additive constraint
#   gives trees of one variable, and the resolution and validation of the
#   constraints (numbers, names of indicators and copies, errors).
#
# Tolerances: 1e-11 for deterministic quantities; chains use batch means with
# 5 standard errors and a separate bound on each standard error. Seeds are
# fixed and were not selected.

using LinearAlgebra: det, I
using Random: Xoshiro

module MIAConRef
    # Trees as nested tuples: `nothing` a leaf, `(j, c, missleft, left, right)` an
    # internal node. `groups` are constraint vectors of column numbers;
    # `allowed` a set of columns or `nothing` (every column).

    goes_left(x, c, ml) = isnan(x) ? ml : x <= c
    present(X, rows, j) = sort!(unique!([X[i, j] for i in rows if !isnan(X[i, j])]))
    eligible(X, rows, allowed) = [
        j for j in axes(X, 2) if (allowed === nothing || j in allowed) &&
            length(present(X, rows, j)) >= 2
    ]
    psplit(alpha, beta, d) = alpha * (1 + d)^(-beta)

    # Below a rule on `j`: `j` and its partners if `j` is listed, else the
    # parent's set.
    function below(groups, j, allowed)
        holding = [g for g in groups if j in g]
        isempty(holding) && return allowed
        return Set(vcat([j], holding...))
    end

    function rules(X, rows, allowed)
        E = eligible(X, rows, allowed)
        out = Tuple{Int, Float64, Bool, Float64}[]
        for j in E
            vals = present(X, rows, j)
            for c in vals[1:(end - 1)], ml in (true, false)
                push!(out, (j, c, ml, 1 / length(E) / (length(vals) - 1) / 2))
            end
        end
        return out
    end

    split_rows(X, rows, j, c, ml) = (
        [i for i in rows if goes_left(X[i, j], c, ml)],
        [i for i in rows if !goes_left(X[i, j], c, ml)],
    )

    function trees(X, rows, groups, allowed)
        out = Any[nothing]
        for (j, c, ml, _) in rules(X, rows, allowed)
            L, R = split_rows(X, rows, j, c, ml)
            child = below(groups, j, allowed)
            for l in trees(X, L, groups, child), r in trees(X, R, groups, child)
                push!(out, (j, c, ml, l, r))
            end
        end
        return out
    end

    function logprior(X, rows, groups, allowed, alpha, beta, tree, d = 0)
        p = isempty(eligible(X, rows, allowed)) ? 0.0 : psplit(alpha, beta, d)
        tree === nothing && return log1p(-p)
        j, c, ml, l, r = tree
        mass = only(m for (jj, cc, mm, m) in rules(X, rows, allowed) if (jj, cc, mm) == (j, c, ml))
        L, R = split_rows(X, rows, j, c, ml)
        child = below(groups, j, allowed)
        return log(p) + log(mass) + logprior(X, L, groups, child, alpha, beta, l, d + 1) +
            logprior(X, R, groups, child, alpha, beta, r, d + 1)
    end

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

    function incidence(X, tree)
        sets = leaf_rows(X, collect(axes(X, 1)), tree)
        Z = zeros(size(X, 1), length(sets))
        for (k, s) in enumerate(sets), i in s
            Z[i, k] = 1
        end
        return Z
    end

    function nodes(tree, path = Symbol[])
        tree === nothing && return [(path, :leaf)]
        j, c, ml, l, r = tree
        kind = (l === nothing && r === nothing) ? :cherry : :internal
        return vcat([(path, kind)], nodes(l, vcat(path, :l)), nodes(r, vcat(path, :r)))
    end
    subtree(tree, path) = isempty(path) ? tree : subtree(tree[path[1] === :l ? 4 : 5], path[2:end])
    replace_at(tree, path, new) = isempty(path) ? new :
        (
            path[1] === :l ? (tree[1], tree[2], tree[3], replace_at(tree[4], path[2:end], new), tree[5]) :
            (tree[1], tree[2], tree[3], tree[4], replace_at(tree[5], path[2:end], new))
        )

    # The rows and the allowed set at the node `path`.
    function state_at(X, groups, tree, path)
        rows = collect(axes(X, 1))
        allowed = nothing
        t = tree
        for step in path
            j, c, ml, l, r = t
            L, R = split_rows(X, rows, j, c, ml)
            allowed = below(groups, j, allowed)
            rows, t = step === :l ? (L, l) : (R, r)
        end
        return rows, allowed
    end
    growable_leaves(X, groups, tree) = [
        p for (p, k) in nodes(tree) if k === :leaf &&
            !isempty(eligible(X, state_at(X, groups, tree, p)...))
    ]
    cherries(tree) = [p for (p, k) in nodes(tree) if k === :cherry]

    # Every parent -> child variable pair of a tree.
    function edges(tree, out = Tuple{Int, Int}[])
        tree === nothing && return out
        j, c, ml, l, r = tree
        for child in (l, r)
            child === nothing || push!(out, (j, child[1]))
        end
        edges(l, out)
        edges(r, out)
        return out
    end
end # module MIAConRef

function micon_loglik(X, y, tree, tau2, sigma2)
    n = length(y)
    Z = MIAConRef.incidence(X, tree)
    S = sigma2 * Matrix(1.0I, n, n) + tau2 * Z * Z'
    return -0.5 * (n * log(2pi) + log(det(S)) + y' * (S \ y))
end

# Load a reference tree into tree 1 of a sampler, with the reference's own
# growable flags.
function micon_load!(s, groups, tree)
    BART = BayesianAdditiveRegressionTrees
    X = s.X
    n = size(X, 1)
    newtree = BART._MIATree(!isempty(MIAConRef.eligible(X, collect(1:n), nothing)))
    function walk(node, sub, rows, allowed)
        sub === nothing && return
        j, c, ml, l, r = sub
        L, R = MIAConRef.split_rows(X, rows, j, c, ml)
        child = MIAConRef.below(groups, j, allowed)
        a, b = BART._mia_split!(
            newtree, node, j, c, ml,
            !isempty(MIAConRef.eligible(X, L, child)), !isempty(MIAConRef.eligible(X, R, child))
        )
        for i in L
            s.leaf_of[i, 1] = a
        end
        for i in R
            s.leaf_of[i, 1] = b
        end
        walk(a, l, L, child)
        return walk(b, r, R, child)
    end
    s.leaf_of[:, 1] .= 1
    walk(Int32(1), tree, collect(1:n), nothing)
    s.trees[1] = newtree
    return s
end

function micon_node(tree, path)
    node = Int32(1)
    for step in path
        node = step === :l ? tree.left[node] : tree.right[node]
    end
    return node
end

function micon_key(tree, node = Int32(1))
    BART = BayesianAdditiveRegressionTrees
    BART._mia_isleaf(tree, node) && return nothing
    return (
        Int(tree.var[node]), tree.cut[node], tree.missleft[node],
        micon_key(tree, tree.left[node]), micon_key(tree, tree.right[node]),
    )
end

function micon_sampler(
        X, y, groups; tau2 = 0.04, alpha = 0.95, beta = 1.0, sigma2 = 0.02,
        seed = 1
    )
    BART = BayesianAdditiveRegressionTrees
    return BART._mia_sampler(
        Float64.(X), Float64.(y), nothing, 0.0; ntrees = 1, tau2 = tau2,
        alpha = alpha, beta = beta, nu = 3.0, lambda = 0.01, sigma2 = sigma2,
        sample_sigma2 = false, moves = (2.5, 2.5, 4.0) ./ 9, weights = nothing,
        rng = BART._chain_rng(UInt64(seed), 1),
        constraint = BART._mia_constraint(groups, size(X, 2))
    )
end

const MICON_X = [0.0 1.0 0.0; 1.0 NaN 1.0; 2.0 0.0 NaN; NaN 1.0 2.0]
const MICON_Y = [-0.3, 0.2, 0.35, -0.1]
const MICON_GROUPS = ([[1, 2]], [[1, 2], [2, 3]], [[1], [2], [3]])

@testset "Gap 13: interaction constraints on the MIA model" begin
    BART = BayesianAdditiveRegressionTrees
    X, y = MICON_X, MICON_Y
    rows = collect(axes(X, 1))

    @testset "partner sets: unions, not transitive" begin
        c = BART._mia_constraint([[1, 2], [2, 3]], 4)
        @test c.listed == [true, true, true, false]
        @test findall(c.partners[:, 1]) == [1, 2]
        @test findall(c.partners[:, 2]) == [1, 2, 3]
        @test findall(c.partners[:, 3]) == [2, 3]
        single = BART._mia_constraint([[4]], 4)
        @test single.listed == [false, false, false, true]
        @test findall(single.partners[:, 4]) == [4]
    end

    @testset "constrained tree prior of an enumerated support sums to one" begin
        for groups in MICON_GROUPS
            support = MIAConRef.trees(X, rows, groups, nothing)
            total = sum(
                exp(MIAConRef.logprior(X, rows, groups, nothing, 0.95, 1.0, t))
                    for t in support
            )
            @test isapprox(total, 1.0; atol = 1.0e-12)
            @test length(support) > 10
        end
        # The constraint removes trees: the unconstrained support is larger.
        @test length(MIAConRef.trees(X, rows, [], nothing)) >
            length(MIAConRef.trees(X, rows, [[1, 2]], nothing))
    end

    @testset "detailed balance of grow, prune and change by enumeration" begin
        alpha, beta, tau2, sigma2 = 0.95, 1.0, 0.04, 0.02
        moves = (2.5, 2.5, 4.0) ./ 9
        checked = 0
        for groups in MICON_GROUPS
            support = MIAConRef.trees(X, rows, groups, nothing)
            target(t) = MIAConRef.logprior(X, rows, groups, nothing, alpha, beta, t) +
                micon_loglik(X, y, t, tau2, sigma2)
            pmove(t, k) = t === nothing ? (k == 1 ? 1.0 : 0.0) : moves[k]
            s = micon_sampler(
                X, y, groups; tau2 = tau2, alpha = alpha, beta = beta,
                sigma2 = sigma2
            )
            for tree in support
                G = MIAConRef.growable_leaves(X, groups, tree)
                for path in G
                    leafrows, allowed = MIAConRef.state_at(X, groups, tree, path)
                    for (j, c, ml, mass) in MIAConRef.rules(X, leafrows, allowed)
                        new = MIAConRef.replace_at(tree, path, (j, c, ml, nothing, nothing))
                        forward = log(pmove(tree, 1)) - log(length(G)) + log(mass)
                        backward = log(pmove(new, 2)) - log(length(MIAConRef.cherries(new)))
                        expected = target(new) - target(tree) + backward - forward
                        micon_load!(s, groups, tree)
                        BART._mia_residual!(s, 1)
                        logr, = BART._mia_grow_logratio(
                            s, 1, micon_node(s.trees[1], path), j,
                            c, ml
                        )
                        @test isapprox(logr, expected; atol = 1.0e-11)
                        micon_load!(s, groups, new)
                        BART._mia_residual!(s, 1)
                        @test isapprox(
                            BART._mia_prune_logratio(
                                s, 1,
                                micon_node(s.trees[1], path)
                            ), -expected; atol = 1.0e-11
                        )
                        checked += 2
                    end
                end
                for path in MIAConRef.cherries(tree)
                    old = MIAConRef.subtree(tree, path)
                    noderows, allowed = MIAConRef.state_at(X, groups, tree, path)
                    candidates = MIAConRef.rules(X, noderows, allowed)
                    oldmass = only(m for (jj, cc, mm, m) in candidates if (jj, cc, mm) == old[1:3])
                    for (j, c, ml, mass) in candidates
                        new = MIAConRef.replace_at(tree, path, (j, c, ml, nothing, nothing))
                        expected = target(new) - target(tree) + log(oldmass) - log(mass)
                        micon_load!(s, groups, tree)
                        BART._mia_residual!(s, 1)
                        logr, = BART._mia_change_logratio(
                            s, 1, micon_node(s.trees[1], path),
                            j, c, ml
                        )
                        @test isapprox(logr, expected; atol = 1.0e-11)
                        checked += 1
                    end
                end
            end
        end
        @test checked > 500
        REFERENCE_MODE.progress && println(
            stderr, "  MIA constraints detailed balance: ",
            checked, " move ratios checked"
        )
    end

    @testset "rule draws stay in the allowed set" begin
        # A rule drawn at a node is from its allowed and eligible columns, and
        # its log prior is the reference mass.
        c = BART._mia_constraint([[1, 2]], 3)
        mask = view(c.partners, :, 1)
        vals = Float64[]
        eligible = Bool[]
        r = Xoshiro(5)
        for _ in 1:200
            j, = BART._mia_draw_rule(r, X, rows, nothing, vals, eligible, mask)
            @test j in (1, 2)
        end
        for (j, cut, ml, mass) in MIAConRef.rules(X, rows, Set([1, 2]))
            @test isapprox(
                exp(BART._mia_rule_logprior(X, rows, nothing, j, cut, ml, mask)),
                mass; rtol = 1.0e-12
            )
        end
        @test BART._mia_rule_logprior(X, rows, nothing, 3, 0.0, true, mask) == -Inf
    end

    @testset "chain against the exact constrained posterior" begin
        alpha, beta, tau2, sigma2 = 0.95, 1.0, 0.04, 0.02
        probes = [0.5 NaN 1.5; NaN 0.5 NaN; 1.5 1.0 0.5]
        for (k, groups) in enumerate(([[1, 2], [2, 3]], [[1], [2], [3]]))
            support = MIAConRef.trees(X, rows, groups, nothing)
            logpost = [
                MIAConRef.logprior(X, rows, groups, nothing, alpha, beta, t) +
                    micon_loglik(X, y, t, tau2, sigma2) for t in support
            ]
            post = exp.(logpost .- maximum(logpost))
            post ./= sum(post)
            probe_mean = zeros(size(probes, 1))
            for (t, tree) in enumerate(support)
                sets = MIAConRef.leaf_rows(X, rows, tree)
                for i in axes(probes, 1)
                    leaf = sets[MIAConRef.leaf_of(X, rows, tree, probes[i, :])]
                    probe_mean[i] += post[t] * tau2 * sum(y[leaf]; init = 0.0) /
                        (sigma2 + length(leaf) * tau2)
                end
            end
            top = sortperm(post; rev = true)[1:6]
            keyindex = Dict(support[t] => t for t in eachindex(support))
            s = micon_sampler(
                X, y, groups; tau2 = tau2, alpha = alpha, beta = beta,
                sigma2 = sigma2, seed = 40 + k
            )
            function probe_values(s)
                tree = s.trees[1]
                vals = zeros(size(probes, 1))
                for i in axes(probes, 1)
                    node = Int32(1)
                    while !BART._mia_isleaf(tree, node)
                        node = BART._mia_goes_left(
                                probes[i, tree.var[node]], tree.cut[node],
                                tree.missleft[node]
                            ) ? tree.left[node] : tree.right[node]
                    end
                    vals[i] = tree.value[node]
                end
                return vals
            end
            for _ in 1:1000
                BART._mia_sweep!(s)
            end
            nb, bl = 40, 5000
            batches = zeros(nb, length(top) + size(probes, 1))
            outside = 0
            for b in 1:nb
                acc = zeros(size(batches, 2))
                for _ in 1:bl
                    BART._mia_sweep!(s)
                    key = micon_key(s.trees[1])
                    haskey(keyindex, key) || (outside += 1)
                    t = get(keyindex, key, 0)
                    acc .+= vcat([Float64(t == q) for q in top], probe_values(s))
                end
                batches[b, :] .= acc ./ bl
            end
            # Every visited tree is in the constrained support.
            @test outside == 0
            estimate, mcse = m3_batch_summary(batches)
            targets = vcat(post[top], probe_mean)
            worst = 0.0
            for j in eachindex(targets)
                @test mcse[j] < 0.05 * 0.2
                if mcse[j] == 0
                    @test targets[j] < 1.0e-3
                    continue
                end
                z = abs(estimate[j] - targets[j]) / mcse[j]
                worst = max(worst, z)
                @test z <= 5.0
            end
            REFERENCE_MODE.progress && println(
                stderr, "  MIA constraints chain $groups: ",
                "worst |z| = ", worst
            )
        end
    end

    @testset "fits: the path rule in every retained tree" begin
        rng = Xoshiro(2026)
        n = 150
        Xf = Matrix{Union{Missing, Float64}}(rand(rng, n, 5))
        yf = 10 .* sin.(pi .* Xf[:, 1] .* Xf[:, 2]) .+ 20 .* (Xf[:, 3] .- 0.5) .^ 2 .+
            5 .* Xf[:, 4] .+ randn(rng, n)
        Xf[1:20, 1] .= missing
        for (groups, given) in (
                ([[1, 2], [3, 4]], [[1, 2], [3, 4]]),
                ([[1, 2], [2, 3]], [["x1", "x2"], [2, :x3]]),
                ([[1, 6], [2, 3], [4], [5]], [[1, "M_x1"], [2, 3], [4], [5]]),
            )
            fit = bart_mia(
                Xf, yf; ntrees = 10, nburn = 50, nsave = 40, seed = 3,
                missing_indicators = true, interaction_constraints = given
            )
            @test fit.interaction_constraints == groups
            listed = Set(vcat(groups...))
            partners(a) = Set(vcat([a], [g for g in groups if a in g]...))
            f = fit.forests
            violations = 0
            edges = 0
            for d in 1:fit.nsave, t in 1:fit.ntrees
                k = f.start[t, d, 1]
                # Walk with the allowed set of each node.
                stack = Tuple{Int, Union{Nothing, Set{Int}}}[(k, nothing)]
                while !isempty(stack)
                    node, allowed = pop!(stack)
                    f.left[node] == 0 && continue
                    j = Int(f.var[node])
                    allowed === nothing || j in allowed || (violations += 1)
                    child = j in listed ? partners(j) : allowed
                    for c in (k + f.left[node], k + f.right[node])
                        f.left[c] == 0 || (edges += 1)
                        push!(stack, (c, child))
                    end
                end
            end
            @test violations == 0
            @test edges > 0
        end
        # The additive constraint: no tree splits on two columns.
        fit = bart_mia(
            Xf, yf; ntrees = 10, nburn = 50, nsave = 40, seed = 4,
            interaction_constraints = [[j] for j in 1:5]
        )
        f = fit.forests
        for d in 1:fit.nsave, t in 1:fit.ntrees
            k = f.start[t, d, 1]
            vars = Set{Int}()
            stack = [k]
            while !isempty(stack)
                node = pop!(stack)
                f.left[node] == 0 && continue
                push!(vars, f.var[node])
                push!(stack, k + f.left[node], k + f.right[node])
            end
            @test length(vars) <= 1
        end
        counts = interaction_counts(fit).counts
        @test sum(counts) == sum(counts[i, i] for i in axes(counts, 1))
        @test occursin("interaction constraints", sprint(show, fit))
        # A constrained fit round-trips through the saved format.
        loaded = BART._fit_from_document(deepcopy(BART._fit_document(fit)))
        @test loaded.interaction_constraints == fit.interaction_constraints
        @test predict(loaded, Xf[1:5, :]) == predict(fit, Xf[1:5, :])
        # A seed reproduces a constrained fit, with two chains on any thread count.
        a = bart_mia(
            Xf, yf; ntrees = 5, nburn = 10, nsave = 10, nchains = 2, seed = 9,
            interaction_constraints = [[1, 2]]
        )
        b = bart_mia(
            Xf, yf; ntrees = 5, nburn = 10, nsave = 10, nchains = 2, seed = 9,
            interaction_constraints = [[1, 2]]
        )
        @test predict(a, Xf; draws = true) == predict(b, Xf; draws = true)
    end

    @testset "validation" begin
        Xs = rand(Xoshiro(1), 20, 3)
        ys = Xs[:, 1]
        fitc(c) = bart_mia(
            Xs, ys; ntrees = 2, nburn = 1, nsave = 1, seed = 1,
            interaction_constraints = c
        )
        message(c) = try
            fitc(c)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("non-empty vector of vectors", message([]))
        @test occursin("non-empty vector of vectors", message(1))
        @test occursin("interaction_constraints[1] must be a non-empty vector", message([1]))
        @test occursin(
            "interaction_constraints[2] must be a non-empty vector",
            message([[1], Int[]])
        )
        @test occursin("column number 4", message([[1, 4]]))
        @test occursin("column number 0", message([[0]]))
        @test occursin("\"zz\", which is not a model-matrix column", message([["zz"]]))
        @test occursin("type Bool", message([[true]]))
        @test occursin("type Float64", message([[1.0]]))
        @test occursin("type Missing", message([[missing]]))
        # Repeated elements and a vector of one column are accepted.
        @test fitc([[1, 1, 2], [3]]).interaction_constraints == [[1, 2], [3]]
    end
end
