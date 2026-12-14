# M2: observation partitions and legal-rule enumeration (src/partitions.jl).
# Layers T2 (boundary cases of the legal support) and T4 (agreement with a
# slow full recomputation).

using StableRNGs: StableRNG

# Legal rules as (variable, [cutpoint indices]) from the efficient and from
# the reference enumeration, in one comparable form.
m2_rules(rules) = [(rule.variable, collect(rule.cutpoints)) for rule in rules]

# The same from tree_reference.jl, which routes the raw values.
function m2_independent_rules(reference::TreeReference.Support, rows, depth)
    grouped = Tuple{Int, Vector{Int}}[]
    for (v, k) in TreeReference.legal(reference, rows, depth)
        if !isempty(grouped) && grouped[end][1] == v
            push!(grouped[end][2], k)
        else
            push!(grouped, (v, [k]))
        end
    end
    return grouped
end

one_column(x) = reshape(Float64.(x), :, 1)
response(n) = collect(1.0:n)

@testset "Partitions and legal rules" begin

    @testset "root state" begin
        data = BARTData(one_column([0, 1, 2, 3]), response(4))
        prior = TreePrior()
        state = TreeState(data, prior)
        @test state isa TreeState{Float64}
        @test validate_state(state, data, prior)
        @test state.indices == 1:4
        @test (state.first[1], state.count[1]) == (1, 4)
        @test state.splittable[1] && state.ngrowable == 1
        @test all(s -> s.n == 0, state.stats)        # empty until refreshed
        @test length(state.tree.parent) == 7         # 2n - 1 nodes
        @test length(TreeState(data, TreePrior(; max_depth = 1)).tree.parent) == 3
        @test length(TreeState(data, prior; capacity = 40).first) == 40
        @test sprint(show, state) ==
            "TreeState{Float64}(4 observations, 1 leaves, 1 growable, 0 prunable, .)"

        big = BARTData(one_column(1:200), response(200))
        @test length(TreeState(big, prior).tree.parent) == 63     # default cap
        @test length(TreeState(big, TreePrior(; max_depth = 2)).tree.parent) == 7
    end

    @testset "a state built from a tree equals full routing" begin
        rng = StableRNG(3)
        n = 50
        X = hcat(rand(rng, 0:6, n), rand(rng, 0:3, n), fill(1, n), round.(randn(rng, n); digits = 1))
        data = BARTData(X, randn(rng, n))
        r = randn(rng, n)
        for prior in (
                TreePrior(), TreePrior(; min_leaf_n = 3), TreePrior(; max_depth = 2),
                TreePrior(; variable_weights = [1.0, 0.0, 2.0, 0.5]),
            )
            for trial in 1:25
                # Any tree whose rules exist in the grids, legal or not: a
                # leaf may even be empty.
                tree = Tree()
                for _ in 1:rand(rng, 0:7)
                    variable = rand(rng, [1, 2, 4])
                    grow!(
                        tree, rand(rng, collect(leaves(tree))), variable,
                        rand(rng, eachindex(data.cutpoints[variable]))
                    )
                end
                state = TreeState(tree, data, prior)
                refresh_leaf_stats!(state, r)
                @test validate_state(state, data, prior, r)
                @test state.tree == tree && state.tree !== tree     # a copy
                routed = leaf_nodes(tree, data)
                for node in leaves(state.tree)
                    rows = findall(==(node), routed)
                    @test state.indices[state.first[node]:(state.first[node] + state.count[node] - 1)] == rows
                    # Bit-identical to a fresh computation over the routed rows.
                    @test state.stats[node] === leaf_sufficient_stats(r, rows)
                    # And equal, to rounding, to a plain sum in another order.
                    @test isapprox(
                        state.stats[node].sum, sum(r[reverse(rows)]; init = 0.0);
                        atol = 1.0e-12
                    )
                    @test isapprox(
                        state.stats[node].sumsq, sum(abs2, r[reverse(rows)]; init = 0.0);
                        atol = 1.0e-12
                    )
                end
                @test sum(state.count[node] for node in leaves(state.tree)) == n
                # The efficient enumeration equals the reference at every node.
                for node in vcat(collect(leaves(state.tree)), collect(internal_nodes(state.tree)))
                    @test m2_rules(legal_rules(state, data, prior, node)) ==
                        m2_rules(legal_rules_reference(state.tree, data, prior, node))
                end
            end
        end
    end

    @testset "legal rules against the independent raw-value enumeration" begin
        for support in vcat([m2_fixture_support()], m2_own_supports())
            reference = support.reference
            for (reference_tree, _) in TreeReference.enumerate_trees(reference)
                state = m2_state(support, reference_tree)
                # Every node of every tree in the support: walk both
                # representations together.
                stack = Any[(Int32(1), reference_tree, TreeReference.all_rows(reference), 0)]
                while !isempty(stack)
                    node, subtree, rows, depth = pop!(stack)
                    expected = m2_independent_rules(reference, rows, depth)
                    @test m2_rules(legal_rules(state, support.data, support.prior, node)) == expected
                    @test m2_rules(legal_rules_reference(state.tree, support.data, support.prior, node)) == expected
                    @test state.splittable[node] == !isempty(expected)
                    @test sort(state.indices[state.first[node]:(state.first[node] + state.count[node] - 1)]) == rows
                    subtree === nothing && continue
                    v, k, left, right = subtree
                    left_rows, right_rows = TreeReference.split_rows(reference, rows, v, k)
                    push!(stack, (state.tree.left[node], left, left_rows, depth + 1))
                    push!(stack, (state.tree.right[node], right, right_rows, depth + 1))
                end
            end
        end
    end

    @testset "no legal rule: p = 0, constant columns, n = 1" begin
        for (X, n) in (
                (zeros(3, 0), 3), (ones(4, 2), 4), (one_column([7]), 1),
                (hcat([2.0], [3.0]), 1),
            )
            data = BARTData(X, n == 1 ? [1.0] : response(n))
            for prior in (TreePrior(), TreePrior(; min_leaf_n = 2), TreePrior(; max_depth = 3))
                state = TreeState(data, prior)
                @test validate_state(state, data, prior)
                @test !state.splittable[1] && state.ngrowable == 0
                @test isempty(legal_rules(state, data, prior, 1))
                @test isempty(legal_rules_reference(state.tree, data, prior, 1))
            end
        end
    end

    @testset "exactly one rule" begin
        data = BARTData(one_column([4, 9]), response(2))
        prior = TreePrior()
        state = TreeState(data, prior)
        @test m2_rules(legal_rules(state, data, prior, 1)) == [(1, [1])]
        @test state.ngrowable == 1
        # Its two children hold one row each and have no rule.
        stump = Tree()
        grow!(stump, 1, 1, 1)
        grown = TreeState(stump, data, prior)
        @test validate_state(grown, data, prior)
        @test !grown.splittable[2] && !grown.splittable[3] && grown.ngrowable == 0
    end

    @testset "maximum depth" begin
        data = BARTData(one_column(0:7), response(8))
        @test isempty(
            legal_rules(
                TreeState(data, TreePrior(; max_depth = 0)), data,
                TreePrior(; max_depth = 0), 1
            )
        )
        tree = Tree()
        l, r = grow!(tree, 1, 1, 4)
        grow!(tree, l, 1, 2)
        for (max_depth, expected) in (
                (nothing, [true, true, true, true, true]),
                (3, [true, true, true, true, true]), (2, [true, true, true, false, false]),
                (1, [true, false, false, false, false]), (0, [false, false, false, false, false]),
            )
            prior = TreePrior(; max_depth = max_depth)
            state = TreeState(tree, data, prior)
            @test validate_state(state, data, prior)
            @test state.splittable[1:5] == expected
        end
    end

    @testset "min_leaf_n boundaries" begin
        # n = 2m - 1: no rule; n = 2m: exactly the middle cut; n = 2m + 1: two.
        for m in 1:4
            for (n, expected) in ((2m - 1, Vector{Int}[]), (2m, [[m]]), (2m + 1, [[m, m + 1]]))
                data = BARTData(one_column(1:n), response(n))
                prior = TreePrior(; min_leaf_n = m)
                state = TreeState(data, prior)
                @test [last(rule) for rule in m2_rules(legal_rules(state, data, prior, 1))] == expected
                @test m2_rules(legal_rules(state, data, prior, 1)) ==
                    m2_rules(legal_rules_reference(state.tree, data, prior, 1))
            end
        end

        # Ties: values 0,0,0,1,2,2 with cuts 0.5 and 1.5.
        data = BARTData(one_column([0, 0, 0, 1, 2, 2]), response(6))
        for (m, expected) in (
                (1, [(1, [1, 2])]), (2, [(1, [1, 2])]), (3, [(1, [1])]),
                (4, Tuple{Int, Vector{Int}}[]),
            )
            prior = TreePrior(; min_leaf_n = m)
            state = TreeState(data, prior)
            @test m2_rules(legal_rules(state, data, prior, 1)) == expected
            @test m2_rules(legal_rules_reference(state.tree, data, prior, 1)) == expected
        end
        @test_throws BART.NotImplementedError TreePrior(; min_leaf_n = 0)
    end

    @testset "duplicate partitions are distinct labelled rules" begin
        # Two cutpoints between the same pair of training values, and
        # cutpoints outside the training range, in a supplied grid.
        data = BARTData(
            one_column([0, 1, 2]), response(3);
            cutpoints = [[-1.0, 0.5, 0.7, 1.5, 9.0]]
        )
        prior = TreePrior()
        state = TreeState(data, prior)
        @test m2_rules(legal_rules(state, data, prior, 1)) == [(1, [2, 3, 4])]
        @test m2_rules(legal_rules_reference(state.tree, data, prior, 1)) == [(1, [2, 3, 4])]
        # Cutpoints 2 and 3 give the same two children.
        @test leaf_nodes(m2_to_tree((1, 2, nothing, nothing)), data) ==
            leaf_nodes(m2_to_tree((1, 3, nothing, nothing)), data)

        # A second variable that is an increasing function of the first:
        # same partitions, counted again.
        x = [0.0, 0.0, 1.0, 2.0, 2.0]
        data = BARTData(hcat(x, 10 .* x .+ 3), response(5))
        state = TreeState(data, prior)
        @test m2_rules(legal_rules(state, data, prior, 1)) == [(1, [1, 2]), (2, [1, 2])]

        # Within a node: after x <= 0.5 | x > 0.5 on 0,1,5,6 with a dense
        # supplied grid, the right child {1,5,6} has four cuts between 1 and
        # 5 that all split it the same way.
        data = BARTData(
            one_column([0, 1, 5, 6]), response(4);
            cutpoints = [[0.5, 2.0, 3.0, 4.0, 4.5, 5.5]]
        )
        tree = Tree()
        _, right = grow!(tree, 1, 1, 1)
        state = TreeState(tree, data, prior)
        @test m2_rules(legal_rules(state, data, prior, right)) == [(1, [2, 3, 4, 5, 6])]
        @test m2_rules(legal_rules_reference(tree, data, prior, right)) == [(1, [2, 3, 4, 5, 6])]
        # With two rows required on each side none of them is legal there.
        strict = TreePrior(; min_leaf_n = 2)
        @test isempty(legal_rules(TreeState(tree, data, strict), data, strict, right))
    end

    @testset "zero-weight variables" begin
        X = hcat([0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 3.0, 3.0], [5.0, 6.0, 5.0, 6.0])
        data = BARTData(X, response(4))
        uniform = TreePrior()
        @test first.(m2_rules(legal_rules(TreeState(data, uniform), data, uniform, 1))) == [1, 2, 3]
        weighted = TreePrior(; variable_weights = [1.0, 0.0, 3.0])
        state = TreeState(data, weighted)
        @test first.(m2_rules(legal_rules(state, data, weighted, 1))) == [1, 3]
        @test first.(m2_rules(legal_rules_reference(state.tree, data, weighted, 1))) == [1, 3]
        none = TreePrior(; variable_weights = [0.0, 0.0, 0.0])
        state = TreeState(data, none)
        @test isempty(legal_rules(state, data, none, 1)) && state.ngrowable == 0
        @test validate_state(state, data, none)

        @test_throws ArgumentError(
            "variable_weights must have one weight per predictor (3), got 2 weights"
        ) TreeState(data, TreePrior(; variable_weights = [1.0, 1.0]))
        @test_throws ArgumentError(
            "variable_weights[2] must be nonnegative, got -1.0"
        ) TreePrior(; variable_weights = [1.0, -1.0])
        @test_throws ArgumentError TreePrior(; variable_weights = [1.0, Inf])
        @test_throws ArgumentError TreePrior(; variable_weights = 1.0)
    end

    @testset "argument errors" begin
        data = BARTData(one_column([0, 1, 2, 3]), response(4))
        prior = TreePrior()
        state = TreeState(data, prior)
        @test_throws ArgumentError(
            "node must be the id of a node in use in the tree of the state, got 2"
        ) legal_rules(state, data, prior, 2)
        @test_throws ArgumentError("node must be the id of a node in use, got 5") legal_rules_reference(state.tree, data, prior, 5)
        @test_throws ArgumentError(
            "the residual vector must have one element per training row (4), got length 3"
        ) refresh_leaf_stats!(state, zeros(3))
        wrong = Tree()
        grow!(wrong, 1, 1, 9)
        @test_throws ArgumentError(
            "the rule of node 1 names cutpoint 9 of variable 1, which has 3 cutpoints"
        ) TreeState(wrong, data, prior)
        @test_throws ArgumentError TreeState(Tree{Float32}(), data, prior)
    end

    @testset "validate_state reports each disagreement" begin
        data = BARTData(one_column([0, 1, 2, 3]), response(4))
        prior = TreePrior()
        r = [0.3, -0.2, 0.9, 0.1]
        function broken(change!)
            tree = Tree()
            grow!(tree, 1, 1, 2)
            state = TreeState(tree, data, prior)
            refresh_leaf_stats!(state, r)
            change!(state)
            return state
        end
        @test validate_state(broken(identity), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.indices[1] = 2)), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.indices[1:2] = [2, 1])), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.indices[2:3] = [3, 2])), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.count[2] = 1)), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.first[3] = 2)), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.splittable[2] = false)), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.ngrowable = 1)), data, prior, r)
        @test_throws ErrorException validate_state(broken(s -> (s.tree.depth[2] = 3)), data, prior, r)
        # Stale statistics: the residuals changed without a refresh.
        @test_throws ErrorException validate_state(broken(identity), data, prior, r .+ 1)
        # Without residuals the statistics are not examined.
        @test validate_state(broken(identity), data, prior)
        # A prior other than the one the state was built with is detected.
        @test_throws ErrorException validate_state(broken(identity), data, TreePrior(; max_depth = 1), r)
    end

    @testset "type stability and allocations" begin
        rng = StableRNG(5)
        n = 30
        data = BARTData(hcat(rand(rng, 0:5, n), randn(rng, n)), randn(rng, n))
        r = randn(rng, n)
        for prior in (TreePrior(), TreePrior(; min_leaf_n = 3))
            state = draw_tree(StableRNG(2), data, prior)
            @test (@inferred refresh_leaf_stats!(state, r)) === state
            @test (@inferred legal_rules(state, data, prior, 1)) isa Vector
            @test (@inferred validate_state(state, data, prior, r)) === true
            hist = BART._histogram_scratch(data)
            rows = BART._node_rows(state, 1)
            @test (@inferred BART._has_legal_rule(data.bins, rows, prior, 0, hist)) isa Bool
            @test (@inferred BART._legal_cut_range(data.bins, 1, rows, prior.min_leaf_n, hist)) isa
                Tuple{Int, Int}
            refresh_allocations(state, r) = @allocated refresh_leaf_stats!(state, r)
            legal_allocations(bins, rows, prior, hist) =
                @allocated BART._has_legal_rule(bins, rows, prior, 0, hist)
            refresh_allocations(state, r)
            legal_allocations(data.bins, rows, prior, hist)
            @test refresh_allocations(state, r) == 0
            @test legal_allocations(data.bins, rows, prior, hist) == 0
        end

        # Float32 data give a Float32 state.
        data32 = BARTData(hcat(rand(rng, 0:5, n), randn(rng, n)), randn(rng, n); float_type = Float32)
        state32 = TreeState(data32, TreePrior())
        r32 = randn(rng, Float32, n)
        @test (@inferred refresh_leaf_stats!(state32, r32)) isa TreeState{Float32}
        @test state32.stats[1] === leaf_sufficient_stats(r32)
        @test validate_state(state32, data32, TreePrior(), r32)
    end
end
