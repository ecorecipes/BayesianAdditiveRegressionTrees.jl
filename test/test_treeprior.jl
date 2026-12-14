# M2: the tree prior (src/priors.jl `TreePrior`, src/treeprior.jl).
# Layer T2: the prior of every tree of each enumerated support against the
# independent enumeration of tree_reference.jl, normalization, and the
# boundary cases of the legal support. Layer T3: prior simulation against the
# exact prior.

using StableRNGs: StableRNG

@testset "Tree prior" begin

    @testset "TreePrior validation" begin
        prior = TreePrior()
        @test (prior.alpha, prior.beta, prior.max_depth, prior.min_leaf_n) == (0.95, 2.0, nothing, 1)
        @test prior.variable_weights === nothing
        @test_throws ArgumentError("alpha must satisfy 0 < alpha < 1, got 0.0") TreePrior(; alpha = 0.0)
        @test_throws ArgumentError("alpha must satisfy 0 < alpha < 1, got 1") TreePrior(; alpha = 1)
        @test_throws ArgumentError("beta must be nonnegative, got -0.5") TreePrior(; beta = -0.5)
        @test_throws ArgumentError("max_depth must be an integer >= 0, got -1") TreePrior(; max_depth = -1)
        @test_throws ArgumentError TreePrior(; max_depth = 1.5)
        @test_throws ArgumentError TreePrior(; min_leaf_n = 1.0)
        @test_throws ArgumentError TreePrior(; alpha = NaN)
        # The weights are copied.
        weights = [1.0, 2.0]
        weighted = TreePrior(; variable_weights = weights)
        weights[1] = 9.0
        @test weighted.variable_weights == [1.0, 2.0]
        @test TreePrior(; variable_weights = [1, 2]).variable_weights == [1.0, 2.0]
        @test sprint(show, TreePrior(; max_depth = 2)) ==
            "TreePrior(alpha = 0.95, beta = 2.0, max_depth = 2, min_leaf_n = 1, variable_weights = nothing)"

        config = reference_model(; alpha = 0.6, beta = 1.5, max_depth = 4, min_leaf_n = 3)
        from_config = TreePrior(config)
        @test (from_config.alpha, from_config.beta, from_config.max_depth, from_config.min_leaf_n) ==
            (0.6, 1.5, 4, 3)
    end

    @testset "nominal split probability" begin
        prior = TreePrior(; alpha = 0.95, beta = 2.0)
        @test split_probability(prior, 0) == 0.95
        @test split_probability(prior, 1) == 0.95 / 4
        @test split_probability(prior, 3) == 0.95 / 16
        @test split_probability(TreePrior(; alpha = 0.5, beta = 0.0), 9) == 0.5
        @test m2_close(split_probability(TreePrior(; alpha = 0.7, beta = 0.5), 3), 0.7 / sqrt(4))
        @test_throws ArgumentError("depth must be a nonnegative integer, got -1") split_probability(prior, -1)
        @test (@inferred split_probability(prior, 2)) isa Float64
    end

    for support in vcat([m2_fixture_support()], m2_own_supports())
        @testset "$(support.name): every tree against the enumeration" begin
            reference = support.reference
            enumerated = TreeReference.enumerate_trees(reference)
            trees = first.(enumerated)
            @test allunique(TreeReference.key.(trees))

            # (a) the prior sums to one over the support.
            @test isapprox(sum(last.(enumerated)), 1.0; atol = 1.0e-13)

            total = 0.0
            for (reference_tree, probability) in enumerated
                # The enumeration's recursive product equals the node product.
                @test m2_close(probability, TreeReference.tree_prior(reference, reference_tree))
                tree = m2_to_tree(reference_tree)
                state = TreeState(tree, support.data, support.prior)
                value = logprior(tree, support.data, support.prior)
                @test m2_close(value, log(probability))
                @test logprior(state, support.data, support.prior) == value
                total += exp(value)

                # Node by node: p_u and the mass of the rule in place.
                stack = Any[(Int32(1), reference_tree, TreeReference.all_rows(reference), 0)]
                while !isempty(stack)
                    node, subtree, rows, depth = pop!(stack)
                    @test m2_close(
                        node_split_probability(state, support.prior, node),
                        TreeReference.node_split(reference, rows, depth)
                    )
                    # The masses of the legal rules of a node sum to one.
                    rules = TreeReference.legal(reference, rows, depth)
                    if !isempty(rules)
                        masses = [
                            exp(rule_log_prior(state, support.data, support.prior, node, v, k))
                                for (v, k) in rules
                        ]
                        @test isapprox(sum(masses), 1.0; atol = 1.0e-13)
                        for ((v, k), mass) in zip(rules, masses)
                            @test m2_close(mass, TreeReference.rule_mass(reference, rows, depth, v, k))
                        end
                    end
                    subtree === nothing && continue
                    v, k, left, right = subtree
                    left_rows, right_rows = TreeReference.split_rows(reference, rows, v, k)
                    push!(stack, (state.tree.left[node], left, left_rows, depth + 1))
                    push!(stack, (state.tree.right[node], right, right_rows, depth + 1))
                end
            end
            @test isapprox(total, 1.0; atol = 1.0e-13)
        end
    end

    @testset "the supplied fixture's prior masses" begin
        support = m2_fixture_support()
        @test support.data.cutpoints == [[0.5, 1.5, 2.5]]
        for fixture_state in M2_FIXTURE["states"]
            tree = Tree()
            if fixture_state["cutpoint"] !== nothing
                k = only(findall(==(fixture_state["cutpoint"]), support.data.cutpoints[1]))
                grow!(tree, 1, 1, k)
            end
            @test m2_close(
                exp(logprior(tree, support.data, support.prior)),
                fixture_state["prior_probability"]
            )
        end
        root = TreeState(support.data, support.prior)
        @test node_split_probability(root, support.prior, 1) == M2_FIXTURE["root_split_probability"]
        stump = m2_state(support, (1, 2, nothing, nothing))
        @test node_split_probability(stump, support.prior, 2) == M2_FIXTURE["child_split_probability"]
        @test node_split_probability(stump, support.prior, 3) == M2_FIXTURE["child_split_probability"]
    end

    @testset "forced terminal nodes contribute one" begin
        data = BARTData(reshape(collect(0.0:7.0), :, 1), collect(1.0:8.0))
        alpha, beta = 0.9, 1.0
        stump = (1, 4, nothing, nothing)

        # No depth limit: the children can split and contribute 1 - p(1).
        free = TreePrior(; alpha = alpha, beta = beta)
        p0, p1 = alpha, alpha / 2
        @test m2_close(logprior(m2_to_tree(stump), data, free), log(p0 / 7 * (1 - p1)^2))

        # max_depth = 1: the children are forced terminal and contribute 1,
        # not the nominal 1 - p(1).
        capped = TreePrior(; alpha = alpha, beta = beta, max_depth = 1)
        @test m2_close(logprior(m2_to_tree(stump), data, capped), log(p0 / 7))
        state = TreeState(m2_to_tree(stump), data, capped)
        @test node_split_probability(state, capped, 2) == 0.0
        @test split_probability(capped, 1) == p1            # the nominal value is not zero

        # max_depth = 0: the root is forced terminal with probability one.
        root_only = TreePrior(; alpha = alpha, beta = beta, max_depth = 0)
        @test logprior(Tree(), data, root_only) == 0.0
        @test logprior(m2_to_tree(stump), data, root_only) == -Inf

        # A child with a single row has no rule either, whatever the depth.
        edge = (1, 1, nothing, nothing)                    # {0} | {1, ..., 7}
        @test m2_close(logprior(m2_to_tree(edge), data, free), log(p0 / 7 * (1 - p1)))

        # No rule at all: the root-only tree has prior one.
        for X in (zeros(3, 0), ones(3, 2))
            constant = BARTData(X, [1.0, 2.0, 3.0])
            @test logprior(Tree(), constant, free) == 0.0
            @test node_split_probability(TreeState(constant, free), free, 1) == 0.0
        end
        single = BARTData(reshape([1.0], 1, 1), [1.0])
        @test logprior(Tree(), single, free) == 0.0

        # Exactly one rule: its mass is one, and both children are forced.
        pair = BARTData(reshape([4.0, 9.0], 2, 1), [1.0, 2.0])
        @test m2_close(logprior(Tree(), pair, free), log(1 - alpha))
        @test m2_close(logprior(m2_to_tree((1, 1, nothing, nothing)), pair, free), log(alpha))
        @test rule_log_prior(TreeState(pair, free), pair, free, 1, 1, 1) == 0.0
    end

    @testset "trees outside the support have prior zero" begin
        data = BARTData(hcat(collect(0.0:5.0), [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]), collect(1.0:6.0))
        # A rule that leaves fewer than min_leaf_n rows in a child.
        @test logprior(m2_to_tree((1, 1, nothing, nothing)), data, TreePrior(; min_leaf_n = 2)) == -Inf
        @test isfinite(logprior(m2_to_tree((1, 2, nothing, nothing)), data, TreePrior(; min_leaf_n = 2)))
        # A rule on a variable of weight zero.
        zero_weight = TreePrior(; variable_weights = [1.0, 0.0])
        @test logprior(m2_to_tree((2, 1, nothing, nothing)), data, zero_weight) == -Inf
        @test isfinite(logprior(m2_to_tree((1, 3, nothing, nothing)), data, zero_weight))
        # A rule below a rule that already separated the same values: the
        # second leaves one child empty.
        @test logprior(m2_to_tree((1, 3, (1, 5, nothing, nothing), nothing)), data, TreePrior()) == -Inf
        # A node deeper than the limit.
        @test logprior(
            m2_to_tree((1, 3, (1, 1, nothing, nothing), nothing)), data,
            TreePrior(; max_depth = 1)
        ) == -Inf

        state = TreeState(data, TreePrior())
        @test rule_log_prior(state, data, TreePrior(), 1, 2, 2) == -Inf
        @test rule_log_prior(state, data, TreePrior(), 1, 1, 0) == -Inf
        @test_throws ArgumentError("variable must be a predictor index in 1:2, got 3") rule_log_prior(state, data, TreePrior(), 1, 3, 1)
        @test_throws ArgumentError rule_log_prior(state, data, TreePrior(), 4, 1, 1)
        @test_throws ArgumentError node_split_probability(state, TreePrior(), 4)
    end

    @testset "the rule measure is not uniform over pairs" begin
        # Variable 1 has three legal cutpoints and variable 2 has one. Uniform
        # variables then uniform cutpoints gives 1/6 and 1/2, not 1/4 each.
        data = BARTData(hcat([0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 3.0, 3.0]), collect(1.0:4.0))
        prior = TreePrior()
        state = TreeState(data, prior)
        @test m2_close(exp(rule_log_prior(state, data, prior, 1, 1, 1)), 1 / 6)
        @test m2_close(exp(rule_log_prior(state, data, prior, 1, 2, 1)), 1 / 2)
        weighted = TreePrior(; variable_weights = [3.0, 1.0])
        state = TreeState(data, weighted)
        @test m2_close(exp(rule_log_prior(state, data, weighted, 1, 1, 3)), 3 / 4 / 3)
        @test m2_close(exp(rule_log_prior(state, data, weighted, 1, 2, 1)), 1 / 4)
    end

    @testset "prior simulation matches the exact prior" begin
        # Each tree's frequency over `ndraws` independent draws is binomial
        # with the enumerated probability, so the standard error is exact,
        # not estimated. With a threshold of 4.5 standard errors and fewer
        # than 300 comparisons in this testset, a correct sampler fails with
        # probability below 2e-3 for a random seed; the seeds are fixed and
        # were not selected.
        ndraws = 40_000
        z = 4.5
        for (index, support) in enumerate(vcat([m2_fixture_support()], m2_own_supports()))
            enumerated = TreeReference.enumerate_trees(support.reference)
            exact = Dict(TreeReference.key(tree) => probability for (tree, probability) in enumerated)
            counts = Dict(key => 0 for key in keys(exact))
            rng = StableRNG(500 + index)
            depth_splits = zeros(Int, 8)
            depth_visits = zeros(Int, 8)
            for draw in 1:ndraws
                state = draw_tree(rng, support.data, support.prior)
                key = tree_key(state.tree)
                @test haskey(counts, key)              # never outside the support
                haskey(counts, key) && (counts[key] += 1)
                draw <= 200 && @test validate_state(state, support.data, support.prior)
                # Split frequency by depth among nodes that have a legal rule.
                for node in vcat(collect(leaves(state.tree)), collect(internal_nodes(state.tree)))
                    state.splittable[node] || continue
                    depth = state.tree.depth[node] + 1
                    depth_visits[depth] += 1
                    depth_splits[depth] += state.tree.left[node] != 0
                end
            end
            for (key, probability) in exact
                se = sqrt(probability * (1 - probability) / ndraws)
                @test abs(counts[key] / ndraws - probability) <= z * se
            end
            # A node with a legal rule splits with the nominal probability of
            # its depth, independently of everything that made the node
            # exist, so the split count among such nodes has the binomial
            # variance p (1 - p) per node.
            for depth in 1:8
                depth_visits[depth] >= 1000 || continue
                p = split_probability(support.prior, depth - 1)
                se = sqrt(p * (1 - p) / depth_visits[depth])
                @test abs(depth_splits[depth] / depth_visits[depth] - p) <= z * se
            end
        end
    end

    @testset "type stability" begin
        support = m2_own_supports()[1]
        state = TreeState(support.data, support.prior)
        @test (@inferred logprior(state, support.data, support.prior)) isa Float64
        @test (@inferred logprior(Tree(), support.data, support.prior)) isa Float64
        @test (@inferred node_split_probability(state, support.prior, 1)) isa Float64
        @test (@inferred rule_log_prior(state, support.data, support.prior, 1, 1, 1)) isa Float64
        @test (@inferred draw_tree(StableRNG(1), support.data, support.prior)) isa TreeState{Float64}
    end
end
