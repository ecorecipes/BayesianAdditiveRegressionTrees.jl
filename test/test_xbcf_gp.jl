# XBCF-GP and the quantile hypercube (backlog gap 22 item 5, decision 0021
# item 4; src/gp_extrapolation.jl, the arm-count rule in src/partitions.jl
# and src/bcf.jl). Wang, He and Hahn (2024), sections 3.3 and 4.2.
#
# Checks, in the order of CLAUDE.md:
#
# - the ranks of the quantile box, (t + 1, N - t) with t = floor(N / 40) at
#   level 0.95, against exact integer arithmetic for every N up to 100,000
#   and a table written out by hand; other levels;
# - equation 12 with one noise variance per training row against the
#   precision-matrix route of the joint normal;
# - one extrapolated row of a hand-built tree, for predict_gp's quantile box
#   (including a box of zero width, whose length scale is the leaf's range)
#   and for cate_gp's overlap box, a leaf without overlap and a control row
#   without adaptive coding, against the conditional normal written out here
#   (the draw is the mean plus the standard deviation times the generator's
#   next normal variate);
# - the arm-count rule: the legal rules of every node against a brute-force
#   count of each arm in each child on tied data; the tree prior by complete
#   enumeration of a small support (every tree's log prior and the total
#   mass one), and the frequencies of 100,000 trees drawn from the prior;
#   every leaf of every treatment tree of bcf fits with tied covariates (MCMC
#   and grow-from-root sweeps) keeps the required rows of each arm;
# - a Geweke joint-distribution test of the bcf sweep with the rule, against
#   the enumerated prior, with a negative control (the prior without the
#   rule);
# - the interior rows of predict_gp's quantile box on a fit with one tree,
#   decided per draw from the stored trees; cate_gp's draws of a one-tree
#   fit against the conditional normal computed here (4,000 replications);
# - defaults bit for bit, seeded reproducibility, threads 1 and 2, fit
#   format 11, refusals.
#
# Seeds are fixed and were not selected. Thresholds: 5 Monte Carlo standard
# errors, with a separate bound on each standard error.

using LinearAlgebra: Symmetric, I, diag
using Statistics: mean, var
using Random: Xoshiro, randn

const XG_Z = 5.0

# ─── Brute-force tree prior with the arm-count rule (no package code) ─────
# As test/tree_reference.jl, with the count of each arm in each child.
module ArmReference

    struct Support
        X::Matrix{Float64}
        cuts::Vector{Vector{Float64}}
        alpha::Float64
        beta::Float64
        max_depth::Union{Nothing, Int}
        treated::Vector{Bool}
        min_arm_n::Int     # 0: no arm-count rule
    end

    goes_left(s::Support, i, v, k) = s.X[i, v] <= s.cuts[v][k]

    function legal(s::Support, rows, depth)
        rules = Tuple{Int, Int}[]
        (s.max_depth === nothing || depth < s.max_depth) || return rules
        for v in axes(s.X, 2), k in eachindex(s.cuts[v])
            left = [i for i in rows if goes_left(s, i, v, k)]
            right = [i for i in rows if !goes_left(s, i, v, k)]
            ok = !isempty(left) && !isempty(right)
            if s.min_arm_n > 0
                for arm in (false, true)
                    ok &= count(i -> s.treated[i] == arm, left) >= s.min_arm_n
                    ok &= count(i -> s.treated[i] == arm, right) >= s.min_arm_n
                end
            end
            ok && push!(rules, (v, k))
        end
        return rules
    end

    function enumerate_trees(s::Support, rows = collect(axes(s.X, 1)), depth = 0)
        rules = legal(s, rows, depth)
        isempty(rules) && return Tuple{Any, Float64}[(nothing, 1.0)]
        p = s.alpha / (1 + depth)^s.beta
        out = Tuple{Any, Float64}[(nothing, 1 - p)]
        variables = unique(first.(rules))
        for (v, k) in rules
            mass = p / length(variables) / count(r -> r[1] == v, rules)
            left = [i for i in rows if goes_left(s, i, v, k)]
            right = [i for i in rows if !goes_left(s, i, v, k)]
            for (l, pl) in enumerate_trees(s, left, depth + 1), (r, pr) in
                    enumerate_trees(s, right, depth + 1)
                push!(out, ((v, k, l, r), mass * pl * pr))
            end
        end
        return out
    end

    nleaves(::Nothing) = 1
    nleaves(tree::Tuple) = nleaves(tree[3]) + nleaves(tree[4])

    key(@nospecialize(tree)) = tree === nothing ? "." :
        "(" * string(tree[1]) * ":" * string(tree[2]) * " " * key(tree[3]) *
        " " * key(tree[4]) * ")"

    function leaf_count_prior(s::Support, maxleaves)
        p = zeros(maxleaves)
        for (tree, q) in enumerate_trees(s)
            p[nleaves(tree)] += q
        end
        return p
    end

end # module ArmReference

# A reference tree (v, k, left, right) as a package tree.
function xg_tree(@nospecialize(reference))
    tree = Tree()
    stack = Any[(Int32(1), reference)]
    while !isempty(stack)
        node, sub = pop!(stack)
        sub === nothing && continue
        l, r = grow!(tree, node, sub[1], sub[2])
        push!(stack, (l, sub[3]))
        push!(stack, (r, sub[4]))
    end
    return tree
end

xg_arm_prior(prior, treated, k) =
    BART._with_arm_rule(prior, BART._ArmRule(collect(Bool, treated), k))

function xg_batch_means(step!, nfun; batches = 40, len = 5_000)
    means = zeros(batches, nfun)
    for b in 1:batches, _ in 1:len
        means[b, :] .+= step!() ./ len
    end
    return m3_batch_summary(means)
end

xg_report(label, z) = REFERENCE_MODE.progress &&
    println(stderr, "  xbcf-gp, ", label, ": worst |z| = ", round(z; digits = 2))

# The conditional normal of rows `te` given rows `tr` of a process with
# kernel matrix `K` (over te then tr), prior mean `mu`, noise `noise` on the
# training rows: by the precision matrix of the joint normal.
function xg_conditional(K, k, mu, r, noise)
    J = copy(K)
    J[(k + 1):end, (k + 1):end] .+= Matrix(Diagonal(noise))
    Q = inv(J)
    C = inv(Q[1:k, 1:k])
    m = mu .- C * (Q[1:k, (k + 1):end] * (r .- mu))
    return m, C
end
using LinearAlgebra: Diagonal

xg_kernel(a, b, active, delta, tau, theta) =
    tau * exp(
    -theta * sum(
        ((a[v] - b[v]) / delta[j])^2 / 2 for (j, v) in enumerate(active);
        init = 0.0
    )
)

@testset "XBCF-GP and the quantile hypercube (gap 22 item 5)" begin
    @testset "the ranks of the quantile box" begin
        level = BART._gp_level(:quantile, nothing, :quantile)
        @test level == 19 // 20
        @test all(N -> BART._gp_box_ranks(N, level) == (N ÷ 40 + 1, N - N ÷ 40), 1:100_000)
        # By hand: the range up to 39 rows, then one row more from each end
        # every 40 rows.
        table = [
            1 => (1, 1), 2 => (1, 2), 20 => (1, 20), 39 => (1, 39), 40 => (2, 39),
            41 => (2, 40), 42 => (2, 41), 79 => (2, 78), 80 => (3, 78), 81 => (3, 79),
            100 => (3, 98), 119 => (3, 117), 120 => (4, 117), 121 => (4, 118),
            159 => (4, 156), 160 => (5, 156), 161 => (5, 157),
        ]
        for (N, ranks) in table
            @test BART._gp_box_ranks(N, level) == ranks
        end
        # The same number of rows trimmed from each end, always.
        @test all(N -> (r = BART._gp_box_ranks(N, level); r[1] - 1 == N - r[2]), 1:5000)
        # Other levels: 0.9 trims floor(N / 20), the range is level 1.
        @test BART._gp_level(:quantile, 0.9, :quantile) == 9 // 10
        @test all(N -> BART._gp_box_ranks(N, 9 // 10) == (N ÷ 20 + 1, N - N ÷ 20), 1:5000)
        @test BART._gp_level(:range, nothing, :range) == 1 // 1
        @test all(N -> BART._gp_box_ranks(N, 1 // 1) == (1, N), 1:100)
        @test BART._gp_level(:quantile, 1 // 2, :quantile) == 1 // 2
        @test_throws ArgumentError BART._gp_level(:range, 0.95, :range)
        @test_throws ArgumentError BART._gp_level(:quantile, 1.0, :quantile)
        @test_throws ArgumentError BART._gp_level(:quantile, 0.0, :quantile)
        @test_throws ArgumentError BART._gp_level(:quantile, NaN, :quantile)
        @test_throws ArgumentError BART._gp_level(:box, nothing, :quantile)
        # The box of one predictor: order statistics, and the range.
        X = reshape([float(i) for i in [7, 3, 9, 1, 5]], 5, 1)
        @test BART._gp_box(X, [1, 2, 3, 4, 5], 1, 1 // 1) == (1.0, 9.0, 1.0, 9.0)
        @test BART._gp_box(X, [1, 2, 3, 4, 5], 1, 1 // 2) == (3.0, 7.0, 1.0, 9.0)
    end

    @testset "equation 12 with a noise variance per training row" begin
        rng = StableRNG(1)
        Xtr = rand(rng, 6, 2)
        Xte = rand(rng, 3, 2) .+ 0.5
        r = randn(rng, 6)
        noise = 0.05 .+ rand(rng, 6)
        active, delta, tau, theta, mu = [1, 2], [0.7, 1.3], 0.8, 0.4, 0.3
        m, C = BART._gp_conditional(Xtr, r, Xte, mu, active, delta, tau, theta, noise)
        Xall = vcat(Xte, Xtr)
        K = [xg_kernel(Xall[i, :], Xall[j, :], active, delta, tau, theta) for i in 1:9, j in 1:9]
        m2, C2 = xg_conditional(K, 3, mu, r, noise)
        @test m ≈ m2 rtol = 1.0e-10
        @test C ≈ C2 rtol = 1.0e-9
        # One value for every row is the vector of that value.
        a = BART._gp_conditional(Xtr, r, Xte, mu, active, delta, tau, theta, 0.2)
        b = BART._gp_conditional(Xtr, r, Xte, mu, active, delta, tau, theta, fill(0.2, 6))
        @test a == b
    end

    @testset "predict_gp's quantile box: one exterior row of a hand-built tree" begin
        # x1 is 0..46 then 100..146 (the root splits between); on the right
        # x2 is 0 once, 5 forty-five times and 10 once, and a second split on
        # x2 leaves a leaf of 46 rows (45 fives and one ten) whose quantile box
        # on x2 (ranks 2 and 45) is [5, 5], of zero width.
        n = 94
        x1 = vcat(collect(0.0:46.0), collect(100.0:146.0))
        x2 = vcat(rand(StableRNG(2), 47), [0.0; fill(5.0, 45); 10.0])
        X = hcat(x1, x2)
        y = sin.(x1 ./ 10) .+ x2 ./ 5
        data = BART.BARTData(X, y)
        tree = Tree()
        k = findfirst(c -> c > 50, data.cutpoints[1])
        l, r = grow!(tree, 1, 1, k)
        k2 = findfirst(c -> c > 2.5, data.cutpoints[2])
        grow!(tree, r, 2, k2)     # right leaf of x1 split on x2 at 2.5..5
        tree.value .= 0.0
        for (j, leaf) in enumerate(collect(BART.leaves(tree)))
            tree.value[leaf] = 0.1 * j
        end
        ystar = Float64.(data.y)
        fit_tr = [Float64(tree.value[leaf_node(tree, data.bins, i)]) for i in 1:n]
        tau, theta, noise = 0.6, 0.1, 0.02
        level = 19 // 20
        # The leaf x1 > 50, x2 > c: rows 49..94.
        leaf_rows = [i for i in 1:n if x1[i] > 50 && x2[i] > data.cutpoints[2][k2]]
        @test length(leaf_rows) == 46
        # A row inside the x1 range but above the 95% box on x2 (whose ranks
        # 2 and 45 are both 5, width zero: the length scale is the range 5).
        Xte = [120.0 7.0]
        tb = bin_predictors(data, Xte)
        leaf = leaf_node(tree, tb, 1)
        @test leaf == leaf_node(tree, data.bins, leaf_rows[1])
        g = StableRNG(3)
        pred = zeros(1)
        BART._gp_tree!(
            pred, copy(g), tree, data.bins, tb, Matrix{Float64}(X), Xte, ystar, fit_tr,
            zeros(n), tau, theta, noise, 100, level
        )
        mu = Float64(tree.value[leaf])
        res = [ystar[i] - (fit_tr[i] - mu) for i in leaf_rows]
        active = [2]               # x1 inside, x2 outside; both on the path
        delta = [maximum(x2[leaf_rows]) - minimum(x2[leaf_rows])]
        @test delta == [5.0]
        Xall = vcat(Xte, X[leaf_rows, :])
        K = [
            xg_kernel(Xall[i, :], Xall[j, :], active, delta, tau, theta)
                for i in 1:47, j in 1:47
        ]
        m, C = xg_conditional(K, 1, mu, res, fill(noise, 46))
        @test pred[1] ≈ m[1] + sqrt(C[1, 1]) * randn(copy(g)) rtol = 1.0e-10
        # The range box: the row is inside on x2 ([5, 10]), so takes mu.
        pred2 = zeros(1)
        BART._gp_tree!(
            pred2, copy(g), tree, data.bins, tb, Matrix{Float64}(X), Xte, ystar,
            fit_tr, zeros(n), tau, theta, noise, 100, 1 // 1
        )
        @test pred2[1] == mu
    end

    @testset "cate_gp's overlap box: one leaf, written out" begin
        # One predictor; a root split at 10. Left leaf: control rows 0..9 and
        # treated rows 4..9 and 9.5 (overlap [4, 9]); right leaf: control only.
        xc = collect(0.0:9.0)
        xt = vcat(collect(4.0:9.0), 9.5)
        xr = collect(11.0:20.0)
        x = vcat(xc, xt, xr)
        treated = collect(Bool, vcat(falses(10), trues(7), falses(10)))
        n = length(x)
        X = reshape(x, n, 1)
        data = BART.BARTData(X, randn(StableRNG(4), n))
        tree = Tree()
        l, r = grow!(tree, 1, 1, findfirst(c -> c > 10, data.cutpoints[1]))
        beta = zeros(length(tree.value))
        beta[l], beta[r] = 0.4, -0.2
        resid = randn(StableRNG(5), n)
        noise = [treated[i] ? 0.03 : 0.05 for i in 1:n]
        tau, theta = 0.7, 0.1
        level = 1 // 1                       # fewer than 40 rows per arm: ranges
        Xte = [2.0; 9.25; 25.0;;]
        tb = bin_predictors(data, Xte)
        g = StableRNG(6)
        pred = zeros(3)
        BART._gp_overlap_tree!(
            pred, copy(g), tree, beta, data.bins, tb, Matrix{Float64}(X),
            Xte, treated, resid, noise, tau, theta, 100, level
        )
        # The control box is [0, 9] and the treated box [4, 9.5], so the
        # overlap is [4, 9]: 2.0 and 9.25 are exterior and drawn jointly.
        train = [i for i in 1:17 if 4.0 <= x[i] <= 9.0]
        Xall = vcat(Xte[1:2, :], X[train, :])
        nn = 2 + length(train)
        K = [xg_kernel(Xall[i, :], Xall[j, :], [1], [5.0], tau, theta) for i in 1:nn, j in 1:nn]
        m, C = xg_conditional(K, 2, beta[l], resid[train], noise[train])
        plan = BART._gp_overlap_leaf(
            tree, l, Matrix{Float64}(X), Xte, collect(1:17), [1, 2],
            treated, noise, level
        )
        @test plan.exterior == [1, 2] && plan.active == [1] && plan.delta == [5.0]
        @test plan.train == train
        mean2, cov2 = BART._gp_overlap_conditional(
            Matrix{Float64}(X), Xte, train, [1, 2],
            resid, noise, beta[l], [1], [5.0], tau, theta
        )
        @test mean2 ≈ m rtol = 1.0e-10
        @test cov2 ≈ C rtol = 1.0e-9
        # The right leaf has no treated row: no overlap, a draw from the
        # prior with mean the leaf value and variance tau (one row). The
        # variates are taken leaf by leaf: the left leaf's two first.
        g2 = copy(g)
        F = BART.eigen(Symmetric(cov2))
        zl = randn(g2, 2)
        left = m .+ F.vectors * (sqrt.(max.(F.values, 0.0)) .* zl)
        @test pred[1:2] ≈ left rtol = 1.0e-10
        @test pred[3] ≈ beta[r] + sqrt(tau) * randn(g2) rtol = 1.0e-12
        # A control row without adaptive coding (b = 0, infinite noise) is
        # never a training row.
        noise0 = copy(noise)
        noise0[5] = Inf
        plan0 = BART._gp_overlap_leaf(
            tree, l, Matrix{Float64}(X), Xte, collect(1:17), [1, 2],
            treated, noise0, level
        )
        @test plan0.train == setdiff(train, [5])
        # Disjoint boxes: no overlap, every row extrapolated with the path's
        # predictors active and the leaf's range as length scale.
        treated2 = copy(treated)
        Xd = copy(X)
        Xd[11:17, 1] .= [9.5, 9.6, 9.7, 9.8, 9.85, 9.9, 9.95]
        plan2 = BART._gp_overlap_leaf(
            tree, l, Xd, Xte, collect(1:17), [1, 2], treated2,
            noise, level
        )
        @test plan2.exterior == [1, 2] && isempty(plan2.train) && plan2.active == [1]
        @test plan2.delta ≈ [9.95]
        # A quantile box at 0.95 is the range for these arm sizes.
        @test BART._gp_overlap_box(Matrix{Float64}(X), collect(11:17), collect(1:10), 19 // 20) ==
            BART._gp_overlap_box(Matrix{Float64}(X), collect(11:17), collect(1:10), 1 // 1)
    end

    @testset "the arm-count rule: legal rules on tied data" begin
        rng = StableRNG(7)
        n = 30
        X = hcat(Float64.(rand(rng, 0:4, n)), Float64.(rand(rng, 0:2, n)))
        treated = rand(rng, n) .< 0.4
        data = BART.BARTData(X, randn(rng, n))
        for k in (1, 2, 3)
            prior = xg_arm_prior(TreePrior(; alpha = 0.95, beta = 0.5), treated, k)
            for s in 1:30
                state = draw_tree(StableRNG(100 * k + s), data, prior)
                tree = state.tree
                for node in BART._node_ids(tree)
                    tree.used[node] || continue
                    got = legal_rules(state, data, prior, node)
                    @test got == BART.legal_rules_reference(tree, data, prior, node)
                    # Brute force on the raw values of the node's rows.
                    rows = [i for i in 1:n if BART._passes_through(tree, data.bins, i, node)]
                    want = Dict{Int, Vector{Int}}()
                    if BART._depth_permits(prior, tree.depth[node])
                        for v in 1:2, (c, cut) in enumerate(data.cutpoints[v])
                            ok = true
                            for arm in (false, true)
                                left = count(i -> treated[i] == arm && X[i, v] <= cut, rows)
                                right = count(i -> treated[i] == arm && X[i, v] > cut, rows)
                                ok &= left >= k && right >= k
                            end
                            ok && push!(get!(want, v, Int[]), c)
                        end
                    end
                    @test Dict(g.variable => collect(g.cutpoints) for g in got) == want
                    # Every realised leaf keeps k rows of each arm.
                    if BART._is_leaf(tree, node) && node != 1
                        @test count(i -> treated[i], rows) >= k
                        @test count(i -> !treated[i], rows) >= k
                    end
                end
            end
        end
    end

    @testset "the arm-count rule: the tree prior by enumeration" begin
        # Three rows at each of four values of x1 (ties), arms alternating.
        X = hcat([0.0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], [0.0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1])
        treated = Bool[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        data = BART.BARTData(X, zeros(12))
        for (k, depth) in ((1, 3), (2, 2))
            base = TreePrior(; alpha = 0.9, beta = 0.5, max_depth = depth)
            prior = xg_arm_prior(base, treated, k)
            s = ArmReference.Support(X, data.cutpoints, 0.9, 0.5, depth, treated, k)
            trees = ArmReference.enumerate_trees(s)
            @test sum(last.(trees)) ≈ 1 rtol = 1.0e-12
            for (ref, q) in trees
                @test logprior(xg_tree(ref), data, prior) ≈ log(q) rtol = 1.0e-12
            end
            @test length(trees) > 2
            # A rule that leaves a child without k rows of an arm is not in
            # the support: x1 <= 0.5 keeps one control row on its left.
            bad = xg_tree((1, 1, nothing, nothing))
            if k == 2
                @test (1, 1) ∉ ArmReference.legal(s, collect(1:12), 0)
                @test logprior(bad, data, prior) == -Inf
            else
                @test isfinite(logprior(bad, data, prior))
            end
            # Frequencies of trees drawn from the prior.
            N = 100_000
            counts = Dict{String, Int}()
            g = StableRNG(10 + k)
            for _ in 1:N
                key = tree_key(draw_tree(g, data, prior).tree)
                counts[key] = get(counts, key, 0) + 1
            end
            exact = Dict(ArmReference.key(t) => q for (t, q) in trees)
            @test all(key -> haskey(exact, key), keys(counts))
            z = [
                abs(get(counts, key, 0) - N * q) / sqrt(N * q * (1 - q)) for (key, q) in exact
                    if 1.0e-4 < q < 1
            ]
            xg_report("draw_tree with min_arm_n = $k", maximum(z))
            @test maximum(z) < XG_Z
            # Negative control: the prior without the rule.
            s0 = ArmReference.Support(X, data.cutpoints, 0.9, 0.5, depth, treated, 0)
            exact0 = Dict(ArmReference.key(t) => q for (t, q) in ArmReference.enumerate_trees(s0))
            z0 = [
                abs(get(counts, key, 0) - N * q) / sqrt(N * q * (1 - q)) for (key, q) in exact0
                    if 1.0e-4 < q < 1
            ]
            @test maximum(z0) > 3 * XG_Z
        end
        # The rule itself: k >= 1, never with the grid policy, never saved.
        @test_throws ArgumentError BART._ArmRule(treated, 0)
        grid = TreePrior(; constraint_policy = :globally_conditioned_prior, max_depth = 2)
        @test_throws BART.NotImplementedError xg_arm_prior(grid, treated, 1)
        prior = xg_arm_prior(TreePrior(), treated, 2)
        @test occursin("min_arm_n = 2", sprint(show, prior))
        @test_throws ArgumentError BART._encode_node(prior)
        @test BART._encode_node(TreePrior()) isa AbstractDict
        @test !haskey(BART._encode_node(TreePrior())["fields"], "arm_rule")
    end

    @testset "bcf: every treatment leaf keeps min_arm_n rows of each arm (ties)" begin
        rng = StableRNG(12)
        n = 150
        X = hcat(Float64.(rand(rng, 0:6, n)), round.(rand(rng, n); digits = 1))
        z = Float64.(rand(rng, n) .< 0.35 .+ 0.08 .* X[:, 1])
        y = X[:, 1] .+ z .* (1 .+ X[:, 2]) .+ 0.3 .* randn(rng, n)
        smallest(fit) = minimum(
            begin
                bins = fit.tau_data.bins
                leaves = [leaf_node(t, bins, i) for i in 1:n]
                minimum(
                    min(
                        count(i -> leaves[i] == l && z[i] == 1, 1:n),
                        count(i -> leaves[i] == l && z[i] == 0, 1:n)
                    )
                        for l in unique(leaves)
                )
            end for d in fit.tau_trees for t in d
        )
        kw = (
            propensity = nothing, ntrees_mu = 5, ntrees_tau = 4, alpha_tau = 0.95,
            beta_tau = 1.0, nsave = 40, nburn = 20, seed = 3,
        )
        for (k, extra) in ((4, (;)), (6, (ngfr = 3,)), (2, (adaptive_coding = true, ngfr = 2)))
            fit = bcf(X, z, y; kw..., extra..., min_arm_n = k)
            @test fit.min_arm_n == k
            @test smallest(fit) >= k
            @test maximum(t.nleaves for d in fit.tau_trees for t in d) > 1
        end
        # Without the rule the same fits have smaller leaves (the check is
        # informative).
        @test smallest(bcf(X, z, y; kw..., ngfr = 3)) < 4
        @test bcf(X, z, y; kw...).min_arm_n == 0
        # The prognostic trees are not restricted.
        mu_small = bcf(X, z, y; kw..., min_arm_n = 6, alpha_mu = 0.95, beta_mu = 0.5)
        bins = mu_small.mu_data.bins
        @test any(
            begin
                leaves = [leaf_node(t, bins, i) for i in 1:n]
                any(l -> count(i -> leaves[i] == l && z[i] == 1, 1:n) < 6, unique(leaves))
            end for d in mu_small.mu_trees for t in d
        )
    end

    @testset "Geweke: the bcf sweep with min_arm_n" begin
        X = reshape([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0], 8, 1)
        Z = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        Y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.0, 0.6]
        treated = Z .== 1.0
        for control in (false, true)
            prep = BART._bcf_prepare(
                X, Z, Y; propensity = nothing, ntrees_mu = 1,
                ntrees_tau = 1, max_depth_mu = 2, max_depth_tau = 2, alpha_tau = 0.95,
                beta_tau = 1.0, seed = 1, min_arm_n = 1
            )
            mu, tau = prep.make_samplers(StableRNG(21))
            ch = BART._bcf_new_chain(prep, mu, tau)
            rng = StableRNG(22)
            transform = mu.data.transform
            nu, lambda = mu.model.nu, mu.model.lambda
            s_tau = ArmReference.Support(
                X, tau.data.cutpoints, 0.95, 1.0, 2, treated,
                control ? 0 : 1
            )
            s_mu = ArmReference.Support(X, mu.data.cutpoints, 0.95, 2.0, 2, treated, 0)
            exact = vcat(
                ArmReference.leaf_count_prior(s_mu, 4),
                ArmReference.leaf_count_prior(s_tau, 4),
                [nu / (nu * lambda), (nu / 2) * (nu / 2 + 1) / (nu * lambda / 2)^2, 1.0, 1.0]
            )
            function regenerate!()
                f = [Float64(mu.target[i] - mu.residual[i]) for i in 1:8]
                sd = sqrt(Float64(mu.sigma2))
                for i in 1:8
                    ch.ystar[i] = f[i] + ch.tau_fit[i] + sd * randn(rng)
                end
                set_response!(
                    mu, Float64(transform.offset) .+
                        Float64(transform.scale) .* ch.ystar
                )
            end
            leafcount(tree) = count(Returns(true), BART.leaves(tree))
            ind(k) = [Float64(k == j) for j in 1:4]
            function step!()
                BART._bcf_sweep!(ch)
                regenerate!()
                mt, tt = mu.trees[1].tree, tau.trees[1]
                lt = collect(BART.leaves(tt.tree))
                lm = collect(BART.leaves(mt))
                return vcat(
                    ind(leafcount(mt)), ind(leafcount(tt.tree)),
                    [
                        1 / mu.sigma2, 1 / mu.sigma2^2,
                        sum(tau.coefficients[1][1, l]^2 for l in lt) / length(lt) /
                            tau.leaf_covariance[1, 1],
                        sum(mt.value[l]^2 for l in lm) / length(lm) / mu.tau2,
                    ]
                )
            end
            regenerate!()
            for _ in 1:2_000
                step!()
            end
            estimate, mcse = xg_batch_means(step!, length(exact))
            zs = abs.(estimate .- exact) ./ max.(mcse, 1.0e-12)
            rare = [j <= 8 && exact[j] <= 1.0e-3 for j in eachindex(exact)]
            zmax = maximum(zs[.!rare])
            bounded = all(mcse .<= 0.05 .* max.(1.0, abs.(exact))) && all(estimate[rare] .< 5.0e-3)
            if control
                # Only functionals that vary: the trees the rule forbids are
                # never visited, which alone would fail without measure.
                zvar = maximum(zs[mcse .> 1.0e-9])
                xg_report("bcf Geweke, prior without the rule (negative control)", zvar)
                @test zvar > 3 * XG_Z
            else
                xg_report("bcf Geweke with min_arm_n = 1", zmax)
                @test zmax < XG_Z
                @test bounded
            end
        end
    end

    @testset "predict_gp's quantile box on a one-tree fit" begin
        x = collect(1.0:120.0)
        X = reshape(x, 120, 1)
        y = 3 .* (x .> 60) .+ 0.1 .* cos.(1:120)
        fit = bart(
            X, y; ntrees = 1, nburn = 50, nsave = 30, seed = 5, alpha = 0.95,
            beta = 0.5
        )
        grid = reshape(collect(-2.0:0.5:123.0), :, 1)
        gp = predict_gp(fit, X, grid; hypercube = :quantile, draws = true, rng = StableRNG(6))
        plain = predict(fit, grid; draws = true)
        gbins = bin_predictors(fit.data, grid)
        nint = 0
        for d in 1:30
            tree = retained_trees(fit; draw = d)[1]
            tr_leaf = [leaf_node(tree, fit.data.bins, i) for i in 1:120]
            for (j, g) in enumerate(grid[:, 1])
                rows = findall(==(leaf_node(tree, gbins, j)), tr_leaf)
                N = length(rows)
                s = sort(x[rows])
                t = N ÷ 40
                inside = s[t + 1] <= g <= s[N - t]
                if inside
                    nint += 1
                    @test isapprox(gp[d, 1, j], plain[d, 1, j]; rtol = 1.0e-11)
                else
                    @test gp[d, 1, j] != plain[d, 1, j]
                end
            end
        end
        @test 0 < nint < 30 * size(grid, 1)
        # The default is the range box, bit for bit the call without it.
        Xn = [-3.0; 50.5; 130.0;;]
        @test predict_gp(fit, X, Xn; draws = true, rng = StableRNG(7)) ==
            predict_gp(fit, X, Xn; hypercube = :range, draws = true, rng = StableRNG(7))
        @test_throws ArgumentError predict_gp(fit, X, Xn; hypercube_level = 0.9)
        @test_throws ArgumentError predict_gp(fit, X, Xn; hypercube = :box)
    end

    # A fit with one treatment tree and one draw, its covariates and data.
    xg_x = collect(0.0:0.25:24.75)
    xg_n = length(xg_x)
    xg_z = Float64.(
        [
            (x > 8 && isodd(round(Int, 4x))) || (x > 16) || (x < 3 && x % 1 == 0.5)
                for x in xg_x
        ]
    )
    xg_y = sin.(xg_x ./ 5) .+ (1 .+ xg_x ./ 10) .* xg_z .+ 0.05 .* cos.(1:xg_n)

    @testset "cate_gp against the conditional normal (one tree, one draw)" begin
        X = reshape(xg_x, xg_n, 1)
        fit = bcf(
            X, xg_z, xg_y; propensity = nothing, ntrees_mu = 2, ntrees_tau = 1,
            nsave = 1, nburn = 300, seed = 11, adaptive_coding = true, min_arm_n = 3,
            alpha_tau = 0.95, beta_tau = 1.0
        )
        tree = fit.tau_trees[1][1]
        beta = fit.tau_coefficients[1][1]
        b0, b1 = fit.b0[1], fit.b1[1]
        scale = Float64(fit.mu_data.transform.scale)
        ystar = Float64.(fit.mu_data.y)
        mu = [
            sum(t.value[leaf_node(t, fit.mu_data.bins, i)] for t in fit.mu_trees[1])
                for i in 1:xg_n
        ]
        own = [beta[leaf_node(tree, fit.tau_data.bins, i)] for i in 1:xg_n]
        b = [t == 1 ? b1 : b0 for t in xg_z]
        resid = (ystar .- mu) ./ b .- (own .- own)      # one tree: no other trees
        sig2 = (fit.sigma[1] / scale)^2
        noise = sig2 ./ (3 .* b .^ 2)
        tau = sig2 / 1
        Xn = [-4.0; 1.1; 12.3; 13.1; 14.4; 30.0;;]
        nr = size(Xn, 1)
        nb = bin_predictors(fit.tau_data, Xn)
        want_mean = zeros(nr)
        want_var = zeros(nr)
        leaf_tr = [leaf_node(tree, fit.tau_data.bins, i) for i in 1:xg_n]
        leaf_te = [leaf_node(tree, nb, i) for i in 1:nr]
        nleaf = 0
        for leaf in unique(leaf_te)
            te = findall(==(leaf), leaf_te)
            tr = findall(==(leaf), leaf_tr)
            arms = [filter(i -> xg_z[i] == a, tr) for a in (1.0, 0.0)]
            boxes = map(arms) do rows
                s = sort(xg_x[rows])
                t = length(s) ÷ 40
                (s[t + 1], s[end - t])
            end
            lo, hi = maximum(first.(boxes)), minimum(last.(boxes))
            overlap = lo <= hi
            path = tree.nleaves > 1 ? [1] : Int[]
            ext = overlap ? [i for i in te if Xn[i, 1] < lo || Xn[i, 1] > hi] : te
            for i in setdiff(te, ext)
                want_mean[i] = scale * (b1 - b0) * beta[leaf]
            end
            isempty(ext) && continue
            nleaf += 1
            train = overlap ? [i for i in tr if lo <= xg_x[i] <= hi] : Int[]
            delta = overlap && hi > lo ? hi - lo : maximum(xg_x[tr]) - minimum(xg_x[tr])
            Xall = vcat(Xn[ext, :], X[train, :])
            nn = length(ext) + length(train)
            K = [
                xg_kernel(Xall[i, :], Xall[j, :], path, fill(delta, length(path)), tau, 0.1)
                    for i in 1:nn, j in 1:nn
            ]
            m, C = xg_conditional(K, length(ext), beta[leaf], resid[train], noise[train])
            want_mean[ext] .= scale * (b1 - b0) .* m
            want_var[ext] .= (scale * (b1 - b0))^2 .* diag(C)
        end
        @test nleaf >= 1 && any(>(0), want_var)
        # Interior rows: cate's value, and no variate drawn.
        inner = findall(==(0), want_var)
        @test !isempty(inner)
        g = StableRNG(13)
        before = copy(g)
        @test cate_gp(fit, X, Xn[inner, :]; rng = g) ≈ cate(fit, Xn[inner, :]) rtol = 1.0e-12
        @test rand(g) == rand(before)
        R = 4000
        sims = zeros(R, nr)
        g = StableRNG(12)
        for r in 1:R
            sims[r, :] .= vec(cate_gp(fit, X, Xn; rng = g))
        end
        for i in 1:nr
            if want_var[i] == 0
                @test all(==(sims[1, i]), sims[:, i])
                @test sims[1, i] ≈ want_mean[i] rtol = 1.0e-11
            else
                m, v = mean(sims[:, i]), var(sims[:, i])
                @test abs(m - want_mean[i]) / sqrt(want_var[i] / R) < XG_Z
                @test abs(v - want_var[i]) / (want_var[i] * sqrt(2 / (R - 1))) < XG_Z
            end
        end
    end

    @testset "cate_gp: interior rows, determinism, threads" begin
        X = reshape(xg_x, xg_n, 1)
        fit = bcf(
            X, xg_z, xg_y; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
            nsave = 15, nburn = 30, nchains = 2, seed = 13, min_arm_n = 3
        )
        Xn = [-2.0; 10.0; 20.0; 27.0;;]
        a = cate_gp(fit, X, Xn; rng = StableRNG(14))
        @test size(a) == (4, 30)
        @test a == cate_gp(fit, X, Xn; rng = StableRNG(14))
        @test a != cate_gp(fit, X, Xn; rng = StableRNG(15))
        # A row beyond the training data is extrapolated in every draw.
        @test any(a[4, :] .!= cate(fit, Xn)[4, :])
        r = cate_gp(fit, X, Xn; hypercube = :range, rng = StableRNG(14))
        @test size(r) == (4, 30) && all(isfinite, r)
        # Threads: a seeded multi-chain fit with the rule and its cate_gp.
        code = """
        using BayesianAdditiveRegressionTrees, SHA, StableRNGs
        x = collect(0.0:0.25:24.75); n = length(x)
        z = Float64.([(v > 8 && isodd(round(Int, 4v))) || (v > 16) || (v < 3 && v % 1 == 0.5) for v in x])
        y = sin.(x ./ 5) .+ (1 .+ x ./ 10) .* z .+ 0.05 .* cos.(1:n)
        X = reshape(x, n, 1)
        f = bcf(X, z, y; propensity = nothing, ntrees_mu = 4, ntrees_tau = 3, nsave = 8,
            nburn = 8, nchains = 3, seed = 9, min_arm_n = 3, ngfr = 2)
        c = cate_gp(f, X, [-2.0; 10.0; 27.0;;]; rng = StableRNG(1))
        print(bytes2hex(sha256(reinterpret(UInt8, vcat(vec(cate(f)), vec(c))))))
        """
        project = Base.active_project()
        digests = map((1, 2)) do threads
            cmd = addenv(
                `$(Base.julia_cmd()) --project=$project -e $code`,
                "JULIA_NUM_THREADS" => string(threads)
            )
            read(cmd, String)
        end
        @test digests[1] == digests[2] && length(digests[1]) == 64
    end

    @testset "bcf without min_arm_n is unchanged; fit format 11" begin
        X = reshape(xg_x, xg_n, 1)
        same(a, b) = isequal(BART._fit_document(a)["fit"], BART._fit_document(b)["fit"])
        run(; kw...) = bcf(
            X, xg_z, xg_y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2,
            nsave = 6, nburn = 4, nchains = 2, seed = 9, kw...
        )
        plain = run()
        @test same(plain, run(; min_arm_n = nothing))
        # A rule that never binds changes nothing: with alternating arms and
        # two rows in every leaf, each child of a rule holds both arms.
        alt = Float64.(isodd.(1:xg_n))
        fa(; kw...) = bcf(
            X, alt, xg_y; propensity = nothing, ntrees_mu = 3, ntrees_tau = 2,
            nsave = 6, nburn = 4, seed = 9, min_leaf_n = 2, ngfr = 2, kw...
        )
        @test cate(fa(; min_arm_n = 1)) == cate(fa()) && fitted(fa(; min_arm_n = 1)) == fitted(fa())
        ruled = run(; min_arm_n = 3)
        back = BART._fit_from_document(BART._fit_document(ruled))
        @test same(back, ruled) && back.min_arm_n == 3
        doc = BART._fit_document(ruled)
        @test doc["version"] == 16
        @test "min_arm_n" in first.(BART._FIELDS_ADDED_V11["BCFFit"])
        old = deepcopy(BART._fit_document(plain))
        old["version"] = 10
        BART._strip_added_fields!(old["fit"], 10)
        @test !haskey(old["fit"]["fields"], "min_arm_n")
        upgraded = BART._fit_from_document(old)
        @test same(upgraded, plain) && upgraded.min_arm_n == 0
    end

    @testset "refusals" begin
        X = reshape(xg_x, xg_n, 1)
        kw = (
            propensity = nothing, ntrees_mu = 2, ntrees_tau = 2, nsave = 2, nburn = 2,
            seed = 1,
        )
        msg(f) = try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("min_arm_n must be", msg(() -> bcf(X, xg_z, xg_y; kw..., min_arm_n = 0)))
        @test occursin("binary", msg(() -> bcf(X, xg_z .* 2, xg_y; kw..., min_arm_n = 1)))
        @test bcf(X, xg_z, xg_y; kw..., min_arm_n = 1) isa BCFFit
        @test_throws BART.NotImplementedError bcf(
            X, hcat(xg_z, 1 .- xg_z), xg_y; kw...,
            min_arm_n = 1
        )
        @test_throws ArgumentError bcf(X, xg_z, xg_y; kw..., min_arm_n = 1.5)
        fit = bcf(X, xg_z, xg_y; kw...)
        @test_throws ArgumentError cate_gp(fit, X[1:(end - 1), :], X)
        @test_throws ArgumentError cate_gp(fit, reverse(X; dims = 1), X)
        @test_throws ArgumentError cate_gp(fit, X, [NaN;;])
        @test_throws ArgumentError cate_gp(fit, X, X; theta = -1.0)
        @test_throws ArgumentError cate_gp(fit, X, X; max_leaf_train = 0)
        @test_throws ArgumentError cate_gp(fit, X, X; hypercube = :range, hypercube_level = 0.9)
        @test_throws ArgumentError cate_gp(fit, X, X; propensity = fill(0.5, xg_n))
        @test_throws BART.NotImplementedError cate_gp(
            bcf(
                X, xg_z, xg_y .> 1; kw...,
                outcome = ProbitOutcome()
            ), X, X
        )
        @test_throws BART.NotImplementedError cate_gp(bcf(X, xg_z .* 2, xg_y; kw...), X, X)
        @test_throws BART.NotImplementedError cate_gp(
            bcf(
                X, xg_z, xg_y; kw...,
                weights = fill(2.0, xg_n)
            ), X, X
        )
        @test_throws BART.NotImplementedError cate_gp(
            bcf(
                X, xg_z, xg_y; kw...,
                groups = repeat([1, 2], xg_n ÷ 2)
            ), X, X
        )
        @test_throws BART.NotImplementedError cate_gp(
            bcf(
                X, xg_z, xg_y; kw...,
                ntrees_variance = 1
            ), X, X
        )
        @test_throws BART.NotImplementedError cate_gp(
            bcf(X, hcat(xg_z, 1 .- xg_z), xg_y; kw...),
            X, X
        )
        arms = bcf(X, xg_z, xg_y; kw..., arm_variances = true)
        @test occursin("give tau", msg(() -> cate_gp(arms, X, X)))
        @test size(cate_gp(arms, X, X[1:2, :]; tau = 0.01)) == (2, 2)
        # With the propensity in the treatment forest both are needed.
        pm = bcf(X, xg_z, xg_y; kw..., propensity = fill(0.5, xg_n), include_pi = :moderate)
        @test_throws ArgumentError cate_gp(pm, X, X[1:2, :])
        @test size(
            cate_gp(
                pm, X, X[1:2, :]; propensity_train = fill(0.5, xg_n),
                propensity = [0.5, 0.5]
            )
        ) == (2, 2)
    end
end
