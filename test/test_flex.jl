# M9: categorical subset rules with network and nested priors, the dedicated
# missing level and varying coefficients (src/flex/). Analytic tests against
# the independent enumeration in test/flex_reference.jl: the rule prior and
# the tree prior by enumeration, prior simulation against them, the exact
# grow-and-prune kernel (detailed balance, and the package's step against
# its rows), and exact posteriors of one tree and of two varying-coefficient
# ensembles with the noise variance fixed. Thresholds: 4.5 Monte Carlo
# standard errors, with a bound on each standard error.

using Random: Xoshiro
using LinearAlgebra: I

const FR = FlexReference

# The package's layout and rule prior for a reference setting.
function flex_layout_of(S::FR.Setting)
    p = length(S.kinds)
    kind = copy(S.kinds)
    cut = [S.kinds[j] === :numeric ? collect(1.0:S.ncut[j]) : Float64[] for j in 1:p]
    lev = [S.kinds[j] === :categorical ? string.(0:(S.K[j] - 1)) : String[] for j in 1:p]
    adj = Union{Nothing, BitMatrix}[
        S.adj[j] === nothing ? nothing : BitMatrix(S.adj[j])
            for j in 1:p
    ]
    return BART._FlexLayout(
        ["x$j" for j in 1:p], kind, cut, lev, [String[] for _ in 1:p],
        fill(-1, p), adj, copy(S.nest)
    )
end

flex_prior_of(S::FR.Setting) = BART._FlexRulePrior(
    flex_layout_of(S), S.vars;
    alpha = S.alpha, beta = S.beta, graph_cut = S.cut, nest_v = S.nest_v,
    nest_option = S.option, nest_c = S.nest_c
)

function flex_tree_of(t)
    tree = BART._FlexTree()
    function build(node, sub)
        sub === nothing && return
        (j, c, s, A, l, r) = sub
        a, b = BART._flex_grow!(tree, node, j, c, FR.bits(s), FR.bits(A))
        build(a, l)
        return build(b, r)
    end
    build(Int32(1), t)
    return tree
end

# Batch-means standard error of the mean of a series.
function flex_mcse(x::AbstractVector; nbatch = 50)
    b = length(x) ÷ nbatch
    means = [sum(view(x, ((k - 1) * b + 1):(k * b))) / b for k in 1:nbatch]
    m = sum(means) / nbatch
    return sqrt(sum(abs2, means .- m) / (nbatch - 1) / nbatch)
end

# N iterations of a sampler whose ensembles have one tree each: the value of
# each ensemble's tree at each query row (N × rows × ensembles) and the
# number of leaves of the first tree.
function flex_chain(s, Xq::Matrix{Int32}, N::Int)
    R = length(s.ensembles)
    draws = zeros(N, size(Xq, 1), R)
    nleaves = zeros(N)
    for it in 1:N
        BART._flex_iterate!(s)
        for r in 1:R
            ens = s.ensembles[r]
            tree = ens.trees[1]
            for q in axes(Xq, 1)
                draws[it, q, r] = tree.value[BART._flex_leaf(tree, Xq, q, ens.prior.numeric)]
            end
        end
        nleaves[it] = BART._flex_nleaves(s.ensembles[1].trees[1])
    end
    return draws, nleaves
end

function graph(K, edges)
    G = falses(K, K)
    for (a, b) in edges
        G[a + 1, b + 1] = G[b + 1, a + 1] = true
    end
    return Matrix(G)
end

const FLEX_SETTINGS = [
    "uniform K=4" => FR.Setting(kinds = [:categorical], K = [4]),
    "network path, uniform edge" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3)])]
    ),
    "network cycle, balanced edge" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])], cut = :balanced_edge
    ),
    "network diamond, uniform edge" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])]
    ),
    "network disconnected" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (2, 3)])]
    ),
    "numeric and categorical" => FR.Setting(
        kinds = [:numeric, :categorical],
        ncut = [2, 0], K = [0, 3], alpha = 0.9, beta = 1.0
    ),
]

# Fiedler-vector cuts (gap 23): the package's convention draws the Fiedler
# vector uniformly on the unit sphere of the eigenspace of lambda_2.
const FIEDLER_SETTINGS = [
    "network path, fiedler" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3)])], cut = :fiedler
    ),
    "network star, fiedler" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (0, 2), (0, 3)])], cut = :fiedler
    ),
    "network cycle, fiedler" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])], cut = :fiedler
    ),
    "network diamond, fiedler" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])], cut = :fiedler
    ),
    "network diamond, spanning-tree fiedler" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])],
        cut = :spanning_tree_fiedler
    ),
    "network cycle, spanning-tree fiedler" => FR.Setting(
        kinds = [:categorical], K = [4],
        adj = Any[graph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])], cut = :spanning_tree_fiedler
    ),
]

nested_setting(option, nest_c; nest_v = true) = FR.Setting(
    kinds = [:categorical, :categorical], K = [4, 2], nest = [(1, 2, [0, 0, 1, 1])],
    nest_v = nest_v, option = option, nest_c = nest_c, alpha = 0.8, beta = 1.0
)

@testset "M9 categorical subset rules (src/flex)" begin

    @testset "layout, missing level and encoding" begin
        X = (g = ["b", "a", missing, "c", "a"], x = [1.0, 2.0, 3.0, 2.0, 1.0])
        @test_throws ArgumentError bart_flex(X, collect(1.0:5); nburn = 1, nsave = 1, seed = 1)
        names, cols = BART._flex_columns(X, "X")
        layout = BART._flex_layout(
            names, cols, String[], Dict{String, Vector{String}}(), true,
            nothing, nothing
        )
        @test layout.levels[1] == ["a", "b", "c", "missing"]
        @test layout.missing_code == [3, -1]
        @test layout.kind == [:categorical, :numeric]
        @test layout.cutpoints[2] == [1.5, 2.5]
        codes = BART._flex_encode(layout, X, "X")
        @test codes[:, 1] == [1, 0, 3, 2, 0]
        @test codes[:, 2] == [0, 1, 2, 1, 0]
        @test_throws ArgumentError BART._flex_encode(layout, (g = ["d"], x = [1.0]), "X")
        @test_throws ArgumentError BART._flex_encode(layout, (g = ["a"], x = [missing]), "X")
        # A reserved label, a missing numeric value, a one-level column.
        @test_throws ArgumentError bart_flex(
            (g = ["missing", missing, "a"],), [1.0, 2, 3];
            missing_level = true, nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError bart_flex(
            (x = [1.0, missing, 2.0],), [1.0, 2, 3];
            nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError bart_flex(
            (g = ["a", "a", "a"],), [1.0, 2, 3];
            nburn = 1, nsave = 1, seed = 1
        )
        # Networks: a missing level, weights, asymmetry, unknown column.
        G = [0 1 0; 1 0 1; 0 1 0]
        Xg = (g = ["a", "b", "c", "a"],)
        @test_throws ArgumentError bart_flex(
            (g = ["a", "b", missing, "c"],), [1.0, 2, 3, 4];
            missing_level = true, adjacency = Dict("g" => [0 1 0 1; 1 0 1 0; 0 1 0 1; 1 0 1 0]),
            nburn = 1, nsave = 1, seed = 1
        )
        @test_throws BART.NotImplementedError bart_flex(
            Xg, [1.0, 2, 3, 4];
            adjacency = Dict("g" => 2 .* G), nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError bart_flex(
            Xg, [1.0, 2, 3, 4];
            adjacency = Dict("g" => [0 1 0; 0 0 1; 0 1 0]), nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError bart_flex(
            Xg, [1.0, 2, 3, 4];
            adjacency = Dict("h" => G), nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError bart_flex(
            Xg, [1.0, 2, 3, 4];
            adjacency = Dict("g" => G), graph_cut = :spectral, nburn = 1, nsave = 1, seed = 1
        )
        @test_throws ArgumentError bart_flex(
            Xg, [1.0, 2, 3, 4]; nest_variables = true,
            nburn = 1, nsave = 1, seed = 1
        )
        # Levels given with the matrix are reordered to the column's levels.
        names, cols = BART._flex_columns(Xg, "X")
        l2 = BART._flex_layout(
            names, cols, String[], Dict{String, Vector{String}}(), false,
            nothing, Dict("g" => (["c", "b", "a"], [0 1 1; 1 0 0; 1 0 0]))
        )
        @test l2.adjacency[1] == BitMatrix([0 0 1; 0 0 1; 1 1 0])
    end

    @testset "nesting detection" begin
        X = (
            f = ["a1", "a2", "b1", "b2", "a1", "b2"], c = ["a", "a", "b", "b", "a", "b"],
            u = ["x", "y", "x", "y", "y", "x"],
        )
        names, cols = BART._flex_columns(X, "X")
        layout = BART._flex_layout(
            names, cols, String[], Dict{String, Vector{String}}(),
            false, nothing, nothing
        )
        pairs = BART._flex_detect_nesting(layout, BART._flex_encode(layout, X, "X"))
        @test pairs == [(1, 2, [0, 0, 1, 1])]
        fit = bart_flex(
            X, collect(1.0:6); nest_variables = true, nburn = 2, nsave = 2,
            seed = 1
        )
        @test fit.nesting == [("f", "c")]
    end

    @testset "rule prior and tree prior by enumeration: $name" for (name, S) in vcat(
            FLEX_SETTINGS, FIEDLER_SETTINGS,
            ["nested, option $o, nest_c $c" => nested_setting(o, c) for o in 0:3 for c in (false, true)],
            ["nested levels only" => nested_setting(3, true; nest_v = false)]
        )
        support = FR.all_trees(S)
        @test sum(last, support) ≈ 1 atol = 1.0e-12
        @test sum(last, FR.rule_law(S, Any[]); init = 0.0) ≈ (FR.split_prob(S, Any[]) > 0 ? 1 : 0) atol = 1.0e-12
        @test allunique(FR.key.(first.(support)))
        # Prior simulation by the package against the enumerated prior.
        prior = flex_prior_of(S)
        rng = Xoshiro(20261129)
        N = 100_000
        counts = Dict{String, Int}()
        for _ in 1:N
            k = BART._flex_key(BART._flex_draw_prior_tree(rng, prior))
            counts[k] = get(counts, k, 0) + 1
        end
        probs = Dict(FR.key(t) => p for (t, p) in support)
        @test issubset(keys(counts), keys(probs))
        # Cells with an expected count of at least 20 one by one, the rest
        # pooled into one cell (a normal approximation needs the counts).
        worst = 0.0
        pooled_p, pooled_count = 0.0, 0
        for (k, p) in probs
            if p * N >= 20 && (1 - p) * N >= 20
                worst = max(worst, abs(get(counts, k, 0) / N - p) / sqrt(p * (1 - p) / N))
            else
                pooled_p += p
                pooled_count += get(counts, k, 0)
            end
        end
        if pooled_p * N >= 20 && (1 - pooled_p) * N >= 20
            worst = max(
                worst, abs(pooled_count / N - pooled_p) /
                    sqrt(pooled_p * (1 - pooled_p) / N)
            )
        end
        @test worst <= 4.5
    end

    @testset "Fiedler-vector cuts: exact laws and the package's draws" begin
        S(edges, cut = :fiedler) = FR.Setting(
            kinds = [:categorical], K = [4],
            adj = Any[graph(4, edges)], cut = cut
        )
        law(Sx, A) = FR.split_law(Sx, 1, Set(A))
        # Laws derived by hand: the reference must reproduce them.
        path = [(0, 1), (1, 2), (2, 3)]
        cycle = [(0, 1), (1, 2), (2, 3), (3, 0)]
        diamond = vcat(cycle, [(0, 2)])
        star = [(0, 1), (0, 2), (0, 3)]
        exact = [
            (S(path), [0, 1], Dict(Set([0]) => 0.5, Set([1]) => 0.5)),
            # P3: the middle entry of the Fiedler vector is zero and goes right.
            (S(path), [0, 1, 2], Dict(Set([0]) => 0.5, Set([2]) => 0.5)),
            # P4: the Fiedler vector is cos(pi (k + 1/2) / 4), signs ++--.
            (S(path), [0, 1, 2, 3], Dict(Set([0, 1]) => 0.5, Set([2, 3]) => 0.5)),
            # Star: lambda_2 = 1 is double, its eigenspace is the vectors with
            # centre 0 and leaf entries summing to 0; by symmetry each single
            # leaf and each pair of leaves is the negative set with 1/6.
            (
                S(star), [0, 1, 2, 3], Dict(
                    Set([1]) => 1 / 6, Set([2]) => 1 / 6,
                    Set([3]) => 1 / 6, Set([1, 2]) => 1 / 6, Set([1, 3]) => 1 / 6,
                    Set([2, 3]) => 1 / 6
                ),
            ),
            # C4: lambda_2 = 2 is double, v = (cos t, sin t, -cos t, -sin t).
            (
                S(cycle), [0, 1, 2, 3], Dict(
                    Set([0, 1]) => 0.25, Set([1, 2]) => 0.25,
                    Set([2, 3]) => 0.25, Set([0, 3]) => 0.25
                ),
            ),
            # Diamond: lambda_2 = 2 simple, v = (0, 1, 0, -1).
            (S(diamond), [0, 1, 2, 3], Dict(Set([1]) => 0.5, Set([3]) => 0.5)),
            # C4 by spanning trees: each of the four paths around the cycle.
            (
                S(cycle, :spanning_tree_fiedler), [0, 1, 2, 3], Dict(
                    Set([0, 1]) => 0.25,
                    Set([1, 2]) => 0.25, Set([2, 3]) => 0.25, Set([0, 3]) => 0.25
                ),
            ),
        ]
        for (Sx, A, expected) in exact
            computed = law(Sx, A)
            @test Set(keys(computed)) == Set(keys(expected))
            @test all(isapprox(computed[k], expected[k]; atol = 1.0e-12) for k in keys(expected))
        end
        # The package's draws of the cut against the reference law.
        N = 200_000
        for (Sx, A) in [
                (S(path), [0, 1, 2]), (S(path), [0, 1, 2, 3]), (S(star), [0, 1, 2, 3]),
                (S(cycle), [0, 1, 2, 3]), (S(diamond), [0, 1, 2, 3]),
                (S(diamond, :spanning_tree_fiedler), [0, 1, 2, 3]),
                (S(vcat(diamond, [(1, 3)]), :spanning_tree_fiedler), [0, 1, 2, 3]),
            ]
            ref = law(Sx, A)
            Abits = FR.bits(Set(A))
            G = BitMatrix(Sx.adj[1])
            rng = Xoshiro(20261130)
            counts = Dict{UInt64, Int}()
            for _ in 1:N
                s = BART._flex_network_split(rng, Abits, G, Sx.cut)
                counts[s] = get(counts, s, 0) + 1
            end
            @test issubset(keys(counts), Set(FR.bits(k) for k in keys(ref)))
            z = [
                abs(get(counts, FR.bits(k), 0) / N - p) / sqrt(p * (1 - p) / N)
                    for (k, p) in ref if p < 1
            ]
            @test maximum(z; init = 0.0) <= 4.5
        end
        # K4: lambda_2 = 4 is triple (every vector orthogonal to the
        # constant), which the reference does not cover. Under the
        # convention every proper non-empty left set occurs, and a set and
        # its complement are equally likely (v and -v): given their total
        # m, a count is Binomial(m, 1/2).
        rng = Xoshiro(7)
        K4 = BitMatrix(graph(4, [(a, b) for a in 0:3 for b in (a + 1):3]))
        counts = Dict{UInt64, Int}()
        for _ in 1:N
            s = BART._flex_network_split(rng, UInt64(15), K4, :fiedler)
            counts[s] = get(counts, s, 0) + 1
        end
        @test length(counts) == 14
        for (s, c) in counts
            m = c + counts[UInt64(15) & ~s]
            @test abs(c - m / 2) <= 4.5 * sqrt(m / 4)
        end
        # A fit with Fiedler cuts runs and is reproducible.
        Xg = (g = repeat(["a", "b", "c", "d"], 5),)
        yg = [g in ("a", "b") ? 1.0 : -1.0 for g in Xg.g] .+ 0.1 .* sin.(1:20)
        G4 = [0 1 0 0; 1 0 1 0; 0 1 0 1; 0 0 1 0]
        for cut in (:fiedler, :spanning_tree_fiedler)
            f1 = bart_flex(
                Xg, yg; adjacency = Dict("g" => G4), graph_cut = cut,
                ntrees = 5, nburn = 20, nsave = 20, seed = 3
            )
            f2 = bart_flex(
                Xg, yg; adjacency = Dict("g" => G4), graph_cut = cut,
                ntrees = 5, nburn = 20, nsave = 20, seed = 3
            )
            @test f1.sigma == f2.sigma
            @test all(isfinite, predict(f1, Xg))
        end
    end

    @testset "prior tree draws and the co-clustering kernel" begin
        X = (g = repeat(["a", "b", "c"], 4), x = collect(1.0:12))
        d = flex_prior_draws(X; ndraws = 300, seed = 4)
        @test d == flex_prior_draws(X; ndraws = 300, seed = 4)
        @test d.seed == 4 && d.predictors == ["g", "x"]
        K = d.coclustering
        @test K == K' && all(K[i, i] == 1 for i in 1:12) && all(0 .<= K .<= 1)
        @test all(sum.(d.leaf_sizes) .== 12)
        @test d.nleaves == length.(d.leaf_sizes)
        @test d.nsingleton == [count(==(1), s) for s in d.leaf_sizes]
        @test d.nempty == [count(==(0), s) for s in d.leaf_sizes]
        @test vec(sum(d.varcounts; dims = 2)) == d.nleaves .- 1
        # A prior that never splits: one leaf holding every row.
        d0 = flex_prior_draws(X; ndraws = 20, alpha = 1.0e-300, seed = 1)
        @test all(==(1), d0.nleaves) && all(==([12]), d0.leaf_sizes)
        @test all(==(1.0), d0.coclustering) && all(==(0), d0.nempty)
        @test_throws ArgumentError flex_prior_draws(X; ndraws = 0, seed = 1)
        @test_throws ArgumentError flex_prior_draws(X; graph_cut = :spectral, seed = 1)
        @test_throws ArgumentError flex_prior_draws(X; nest_variables = true, seed = 1)
        # Against the enumerated prior: the expected number of leaves, of
        # empty and singleton leaves and the co-clustering kernel.
        for (S, codes) in [
                (
                    FR.Setting(
                        kinds = [:numeric, :categorical], ncut = [2, 0], K = [0, 3],
                        alpha = 0.9, beta = 1.0
                    ),
                    Int32[0 0; 1 0; 2 0; 0 1; 1 1; 2 2; 2 2],
                ),
                (FIEDLER_SETTINGS[3][2], collect(Int32[0 1 1 2 3 3]')),
            ]
            support = FR.all_trees(S)
            n = size(codes, 1)
            rows = [collect(codes[i, :]) for i in 1:n]
            E_leaves = sum(p * length(FR.leaves(t)) for (t, p) in support)
            function sizes(t)
                paths = [FR.leaf_path(t, r) for r in rows]
                [count(==(l), paths) for l in FR.leaves(t)]
            end
            E_empty = sum(p * count(==(0), sizes(t)) for (t, p) in support)
            E_single = sum(p * count(==(1), sizes(t)) for (t, p) in support)
            E_K = sum(
                p * [
                    FR.leaf_path(t, rows[i]) == FR.leaf_path(t, rows[j])
                        for i in 1:n, j in 1:n
                ] for (t, p) in support
            )
            N = 200_000
            out = BART._flex_prior_draws(Xoshiro(20261130), flex_prior_of(S), codes, N)
            for (x, m) in [
                    (out.nleaves, E_leaves), (out.nempty, E_empty),
                    (out.nsingleton, E_single),
                ]
                v = sum(abs2, x .- m) / N
                v > 0 && @test abs(sum(x) / N - m) <= 4.5 * sqrt(v / N)
            end
            for i in 1:n, j in 1:n
                p = E_K[i, j]
                # Probabilities of 0 or 1 up to the rounding of the sum.
                if p < 1.0e-9 || p > 1 - 1.0e-9
                    @test out.coclustering[i, j] == round(p)
                    continue
                end
                @test abs(out.coclustering[i, j] - p) <= 4.5 * sqrt(p * (1 - p) / N)
            end
        end
    end

    @testset "option 3 never splits a two-predictor component without a run" begin
        S = nested_setting(3, false)
        @test FR.split_prob(S, Any[]) == 0
        prior = flex_prior_of(S)
        @test BART._flex_split_probability(BART._FlexContext(2), BART._FlexTree(), 1, prior) == 0
    end

    @testset "grow-and-prune kernel: detailed balance and the package's step" begin
        S = FR.Setting(kinds = [:categorical], K = [3], alpha = 0.9, beta = 1.0)
        codes = collect(Int32[0 0 1 1 2 2 0 1 2]')
        y = [1.0, 1.2, 0.9, 1.1, -1.0, -0.8, 1.0, 1.05, -0.9]
        sigma2, tau, mu0 = 0.25, 0.8, 0.1
        K = FR.exact_kernel(S, codes, y, sigma2, tau, mu0)
        n = length(K.trees)
        @test n == 19
        @test all(sum(K.P; dims = 2) .≈ 1)
        @test maximum(abs.(K.pi .* K.P .- (K.pi .* K.P)')) <= 1.0e-14
        @test maximum(abs.(K.pi' * K.P .- K.pi')) <= 1.0e-14
        prior = flex_prior_of(S)
        rng = Xoshiro(7)
        N = 20_000
        for a in [1, 2, 5, 9, n]
            counts = zeros(Int, n)
            for _ in 1:N
                ens = BART._flex_ensemble(prior, ones(length(y)), 1, tau, mu0)
                ens.trees[1] = flex_tree_of(K.trees[a])
                s = BART._FlexSampler(rng, codes, y, [ens], sigma2, 3.0, 1.0; fixed_sigma = true)
                BART._flex_structure_step!(s, ens, 1)
                counts[findfirst(==(BART._flex_key(ens.trees[1])), K.keys)] += 1
            end
            z = [
                abs(counts[b] / N - K.P[a, b]) / sqrt(K.P[a, b] * (1 - K.P[a, b]) / N)
                    for b in 1:n if 20 <= K.P[a, b] * N <= N - 20
            ]
            @test maximum(z; init = 0.0) <= 4.5
            @test all(counts[b] == 0 for b in 1:n if K.P[a, b] == 0)
        end
    end

    @testset "exact posterior of one tree: $name" for (name, S, codes, y) in [
            (
                "uniform K=4", FR.Setting(kinds = [:categorical], K = [4]),
                collect(Int32[0 0 0 1 1 1 2 2 2 3 3 3]'), [1.0, 1.3, 0.8, 1.1, 0.9, 1.2, -1, -0.7, -1.2, 0.1, 0.3, -0.1],
            ),
            (
                "network path", FR.Setting(
                    kinds = [:categorical], K = [4],
                    adj = Any[graph(4, [(0, 1), (1, 2), (2, 3)])]
                ),
                collect(Int32[0 0 0 1 1 1 2 2 2 3 3 3]'), [1.0, 1.3, 0.8, -1.1, -0.9, -1.2, 1, 0.7, 1.2, 0.1, 0.3, -0.1],
            ),
            (
                "numeric and categorical", FR.Setting(
                    kinds = [:numeric, :categorical],
                    ncut = [2, 0], K = [0, 3], alpha = 0.9, beta = 1.0
                ),
                Int32[0 0; 1 0; 2 0; 0 1; 1 1; 2 1; 0 2; 1 2; 2 2; 2 2],
                [0.0, 0.2, 1.0, 0.1, 0.3, 1.2, -1.0, -0.8, 0.5, 0.4],
            ),
            (
                "nested, option 1, nest_c", nested_setting(1, true),
                Int32[0 0; 1 0; 2 1; 3 1; 0 0; 1 0; 2 1; 3 1],
                [1.0, 0.0, -1.0, -1.2, 1.1, 0.1, -0.9, -1.0],
            ),
        ]
        # The noise variance is large enough for the chain to mix: with 0.2
        # the uniform K=4 kernel's relaxation time is about 1e8 steps, with
        # 1.0 about 130 (computed from FlexReference.exact_kernel).
        sigma2, tau, mu0 = 1.0, 0.7, 0.0
        Xq = unique(codes; dims = 1)
        exact = FR.exact_posterior([S], codes, y, [ones(length(y))], sigma2, [tau], [mu0], Xq)
        prior = flex_prior_of(S)
        ens = BART._flex_ensemble(prior, ones(length(y)), 1, tau, mu0)
        s = BART._FlexSampler(Xoshiro(11), codes, y, [ens], sigma2, 3.0, 1.0; fixed_sigma = true)
        for _ in 1:2000
            BART._flex_iterate!(s)
        end
        N = 1_000_000
        draws, nleaves = flex_chain(s, Xq, N)
        draws = draws[:, :, 1]
        exact_leaves = sum(
            exact.weights[k] * count(==('.'), exact.keys[k][1])
                for k in eachindex(exact.weights)
        )
        for q in axes(Xq, 1)
            se = flex_mcse(draws[:, q])
            @test se <= 0.015
            @test abs(sum(draws[:, q]) / N - exact.mean[q, 1]) <= 4.5 * se
        end
        se = flex_mcse(nleaves)
        @test se <= 0.03
        @test abs(sum(nleaves) / N - exact_leaves) <= 4.5 * se
    end

    @testset "exact posterior of varying coefficients (two ensembles, one tree each)" begin
        S = FR.Setting(kinds = [:categorical], K = [3], alpha = 0.9, beta = 1.0)
        codes = collect(Int32[0 0 0 0 1 1 1 1 2 2 2 2]')
        z = [-1.0, -0.5, 0.5, 1.0, -1.0, -0.4, 0.6, 1.0, -0.8, -0.3, 0.3, 0.9]
        beta0 = [1.0, 1.0, -0.5][codes[:, 1] .+ 1]
        beta1 = [2.0, -1.0, -1.0][codes[:, 1] .+ 1]
        y = beta0 .+ beta1 .* z .+ 0.1 .* sin.(1:12)
        sigma2, tau, mu0 = 1.0, [0.8, 0.6], [0.0, 0.2]
        Xq = collect(Int32[0 1 2]')
        exact = FR.exact_posterior([S, S], codes, y, [ones(12), z], sigma2, tau, mu0, Xq)
        priors = [flex_prior_of(S), flex_prior_of(S)]
        ens = [
            BART._flex_ensemble(priors[1], ones(12), 1, tau[1], mu0[1]),
            BART._flex_ensemble(priors[2], z, 1, tau[2], mu0[2]),
        ]
        s = BART._FlexSampler(Xoshiro(13), codes, y, ens, sigma2, 3.0, 1.0; fixed_sigma = true)
        for _ in 1:2000
            BART._flex_iterate!(s)
        end
        N = 1_000_000
        draws, _ = flex_chain(s, Xq, N)
        for r in 1:2, q in 1:3
            se = flex_mcse(draws[:, q, r])
            @test se <= 0.015
            @test abs(sum(draws[:, q, r]) / N - exact.mean[q, r]) <= 4.5 * se
        end
    end

    @testset "fit: seeds, threads, back-transform, prediction, missing level" begin
        n = 60
        g = Union{Missing, String}[["a", "b", "c", "d"][1 + (i % 4)] for i in 1:n]
        g[[5, 17, 33]] .= missing
        x = collect(range(0, 1; length = n))
        z = cos.(1:n)
        y = [ismissing(v) ? 0.5 : v in ("a", "b") ? 1.0 : -1.0 for v in g] .+ 2 .* z .* x .+
            0.1 .* sin.(1:n)
        X = (g = g, x = x)
        kw = (Z = z, missing_level = true, ntrees = 10, nburn = 30, nsave = 20)
        f1 = bart_flex(X, y; kw..., nchains = 2, seed = 5)
        f2 = bart_flex(X, y; kw..., nchains = 2, seed = 5)
        @test f1.sigma == f2.sigma
        @test f1.varcounts == f2.varcounts
        @test f1.seed == 5
        @test f1.levels[1] == ["a", "b", "c", "d", "missing"]
        @test size(f1.varcounts) == (20, 2, 2, 2)
        beta = varying_coefficients(f1, X)
        pred = reshape(predict(f1, X; Z = z, draws = true), 40, n)
        @test size(predict(f1, X; Z = z, draws = true)) == (20, 2, n)
        @test pred ≈ beta[:, :, 1] .+ beta[:, :, 2] .* z' rtol = 1.0e-10
        @test vec(sum(pred; dims = 1)) ./ 40 ≈ f1.fitted_mean rtol = 1.0e-10
        @test predict(f1, X; Z = z) ≈ f1.fitted_mean rtol = 1.0e-10
        @test fitted(f1) == f1.fitted_mean
        @test_throws ArgumentError predict(f1, X)
        # New data with a missing value use the missing level.
        @test size(predict(f1, (g = [missing], x = [0.5]); Z = [0.0], draws = true)) == (20, 2, 1)
        f3 = bart_flex(
            (g = ["a", "b", "c", "d"][1 .+ (0:(n - 1)) .% 4], x = x), y; ntrees = 5,
            nburn = 5, nsave = 5, seed = 1
        )
        @test_throws ArgumentError predict(f3, (g = [missing], x = [0.5]))
        @test_throws ArgumentError bart_flex(
            X, y; missing_level = true, ensembles = [["g"]],
            Z = z, nburn = 1, nsave = 1, seed = 1
        )
        f4 = bart_flex(
            X, y; missing_level = true, Z = z, ensembles = [["g"], ["x"]],
            ntrees = 5, nburn = 20, nsave = 5, seed = 2
        )
        @test all(f4.varcounts[:, :, 2, 1] .== 0)
        @test all(f4.varcounts[:, :, 1, 2] .== 0)
        @test f4.ensembles == [["g"], ["x"]]
        # Draws at probes equal predictions from the kept trees; without the
        # trees only the probe draws remain.
        P = (g = Union{Missing, String}["a", missing, "d"], x = [0.1, 0.5, 0.9])
        Pz = [1.0, -0.5, 0.3]
        f5 = bart_flex(X, y; kw..., nchains = 2, seed = 5, probes = P, probes_Z = Pz)
        f6 = bart_flex(
            X, y; kw..., nchains = 2, seed = 5, probes = P, probes_Z = Pz,
            keep_trees = false
        )
        @test f5.sigma == f1.sigma
        @test f5.probe_draws ≈ predict(f5, P; Z = Pz, draws = true) rtol = 1.0e-12
        @test reshape(f5.probe_coefficients, 40, 3, 2) ≈ varying_coefficients(f5, P) rtol = 1.0e-12
        @test f6.probe_draws == f5.probe_draws
        @test_throws ArgumentError predict(f6, P; Z = Pz)
        @test_throws ArgumentError bart_flex(X, y; kw..., seed = 5, probes = P)
    end
end
