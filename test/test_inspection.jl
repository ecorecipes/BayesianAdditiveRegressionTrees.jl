# Gap 15 of the feature-superset audit: tree inspection (retained and live
# trees, node tables with data counts, leaf membership, projection weights)
# and a supplied starting ensemble (src/inspection.jl). Every check is exact:
# the inspected quantities are recomputed here from the fit's predictions or
# by walking the node table, independently of the routines under test.

@testset "Tree inspection and a supplied starting ensemble" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    rng = StableRNG(2026113015)
    n = 30
    X = hcat(rand(rng, n), rand(rng, n))
    y = sin.(3 .* X[:, 1]) .+ X[:, 2]
    Xnew = hcat(rand(rng, 7), rand(rng, 7))
    fit = bart(X, y; ntrees = 6, nburn = 20, nsave = 8, nchains = 2, seed = 15)
    m, nsave, nchains = 6, 8, 2
    transform = fit.data.transform

    @testset "retained trees reproduce the predictions bit for bit" begin
        bins = bin_predictors(fit.data, Xnew)
        draws = predict(fit, Xnew; draws = true)
        for chain in 1:nchains, draw in 1:nsave
            trees = retained_trees(fit; draw = draw, chain = chain)
            @test length(trees) == m && all(validate_tree, trees)
            for i in axes(Xnew, 1)
                f = 0.0
                for tree in trees
                    f += tree.value[leaf_node(tree, bins, i)]
                end
                @test mean_to_original(transform, f) == draws[draw, chain, i]
            end
        end
        @test tree_key.(retained_trees(fit)) == tree_key.(retained_trees(fit; draw = nsave))
        @test occursin("draw must be in 1:8", message_of(() -> retained_trees(fit; draw = 9)))
        @test occursin("chain must be in 1:2", message_of(() -> retained_trees(fit; chain = 3)))
        summary = bart(X, y; ntrees = 3, nburn = 2, nsave = 2, seed = 1, retain = :summary)
        @test occursin("needs retained trees", message_of(() -> retained_trees(summary)))
        @test occursin("needs retained trees", message_of(() -> tree_nodes(summary)))
        @test occursin("needs retained trees", message_of(() -> leaf_membership(summary)))
        @test occursin("needs retained trees", message_of(() -> projection_weights(summary)))
    end

    @testset "node tables: routing, counts and values" begin
        for (rows, Xrows) in ((X, nothing), (Xnew, Xnew))
            nodes = tree_nodes(fit; X = Xrows)
            @test Set(keys(nodes)) == Set(
                (
                    :chain, :draw, :tree, :node, :parent, :depth,
                    :is_leaf, :variable, :cutpoint, :threshold, :value, :n,
                )
            )
            @test allequal(length.(values(nodes)))
            membership = leaf_membership(fit, Xrows)
            draws = predict(fit, rows; draws = true)
            for chain in 1:nchains, draw in 1:nsave, tree in 1:m
                sel = findall(
                    (nodes.chain .== chain) .& (nodes.draw .== draw) .&
                        (nodes.tree .== tree)
                )
                node(k) = sel[k]
                @test nodes.node[sel] == 1:length(sel)
                @test nodes.n[node(1)] == size(rows, 1) && nodes.parent[node(1)] == 0
                @test count(nodes.is_leaf[sel]) == length(sel) - count(.!nodes.is_leaf[sel])
                # Children's counts add up to their parent's; depths follow.
                for k in 2:length(sel)
                    parent = nodes.parent[node(k)]
                    @test nodes.depth[node(k)] == nodes.depth[node(parent)] + 1
                end
                for k in 1:length(sel)
                    nodes.is_leaf[node(k)] && continue
                    children = findall(==(k), nodes.parent[sel])
                    @test length(children) == 2
                    @test sum(nodes.n[sel[children]]) == nodes.n[node(k)]
                end
                # Walking the table with `x <= threshold` reaches the leaf that
                # leaf_membership reports, and the leaf counts agree.
                for i in axes(rows, 1)
                    k = 1
                    while !nodes.is_leaf[node(k)]
                        goes_left = rows[i, nodes.variable[node(k)]] <= nodes.threshold[node(k)]
                        children = findall(==(k), nodes.parent[sel])
                        k = goes_left ? children[1] : children[2]
                    end
                    @test membership[draw, chain, i, tree] == k
                end
                for k in 1:length(sel)
                    nodes.is_leaf[node(k)] || continue
                    @test nodes.n[node(k)] == count(==(k), membership[draw, chain, :, tree])
                    @test isnan(nodes.threshold[node(k)]) && nodes.variable[node(k)] == 0
                end
            end
            # The centre plus the leaf values of the trees gives the draw.
            for chain in 1:nchains, draw in 1:nsave, i in axes(rows, 1)
                total = transform.offset
                for tree in 1:m
                    k = membership[draw, chain, i, tree]
                    sel = findall(
                        (nodes.chain .== chain) .& (nodes.draw .== draw) .&
                            (nodes.tree .== tree) .& (nodes.node .== k)
                    )
                    total += only(nodes.value[sel])
                end
                @test total ≈ draws[draw, chain, i] rtol = 1.0e-12
            end
        end
        one = tree_nodes(fit; draw = 3, chain = 2)
        @test all(==(3), one.draw) && all(==(2), one.chain)
        @test count(one.is_leaf) == fit.nleaves[3, 2]
        @test leaf_membership(fit, Xnew; draw = 3, chain = 2) ==
            leaf_membership(fit, Xnew)[3, 2, :, :]
        @test occursin(
            "columns of the training data",
            message_of(() -> tree_nodes(fit; X = ones(2, 3)))
        )
    end

    @testset "live trees of a sampler" begin
        sampler = sample!(BARTSampler(X, y; ntrees = 5, seed = 4), 12)
        nodes = tree_nodes(sampler)
        membership = leaf_membership(sampler)
        @test size(membership) == (n, 5)
        @test leaf_membership(sampler, Xnew) == leaf_membership(sampler, Xnew)
        f = fill(transform_response(sampler.data.transform, 0.0) * 0, n)
        for i in 1:n
            total = sampler.data.transform.offset
            for tree in 1:5
                sel = findall((nodes.tree .== tree) .& (nodes.node .== membership[i, tree]))
                @test only(nodes.is_leaf[sel])
                total += only(nodes.value[sel])
            end
            @test total ≈ fitted(sampler)[i] rtol = 1.0e-12
        end
        @test sum(nodes.n[nodes.is_leaf]) == 5n
        # The live trees and their retained copies have the same numbering.
        sampler2 = sample!(BARTSampler(X, y; ntrees = 5, seed = 4), 12)
        @test isequal(tree_nodes(sampler2), nodes)
    end

    @testset "projection weights" begin
        for Xrows in (nothing, Xnew)
            H = projection_weights(fit, Xrows)
            rows = Xrows === nothing ? n : size(Xnew, 1)
            @test size(H) == (rows, n)
            @test all(>=(0), H)
            @test all(isapprox.(sum(H; dims = 2), 1; rtol = 1.0e-12))
            # An independent computation from the leaf memberships.
            train = leaf_membership(fit)
            new = leaf_membership(fit, Xrows)
            expected = zeros(rows, n)
            for chain in 1:nchains, draw in 1:nsave, tree in 1:m, i in 1:rows
                leaf = new[draw, chain, i, tree]
                members = findall(==(leaf), train[draw, chain, :, tree])
                for j in members
                    expected[i, j] += 1 / (length(members) * m * nsave * nchains)
                end
            end
            @test H ≈ expected rtol = 1.0e-12
        end
        # Root-only trees: every training row shares every leaf, so H is
        # uniform.
        stumps = bart(X, y; ntrees = 3, nburn = 0, nsave = 2, seed = 1, alpha = 1.0e-12)
        @test all(==(0), stumps.nleaves .- 3)
        @test projection_weights(stumps, Xnew) ≈ fill(1 / n, 7, n) rtol = 1.0e-12
    end

    @testset "a supplied starting ensemble" begin
        common = (ntrees = 6, nburn = 5, nsave = 6, seed = 151)
        # Root-only trees with zero leaves are the default initial state: the
        # chain is the same draw for draw; only the transition record differs.
        stumps = [Tree() for _ in 1:6]
        default = bart(X, y; common...)
        started = bart(X, y; common..., initial_trees = stumps)
        @test started.transition.initialization === :supplied_ensemble
        @test default.transition.initialization === :root_only
        @test default.transition.initial_trees_sha256 === nothing
        @test started.transition.initial_trees_sha256 == BART._ensemble_digest(stumps)
        @test started.sigma == default.sigma && started.fitted_mean == default.fitted_mean
        @test started.varcounts == default.varcounts
        @test started.transition_fingerprint != default.transition_fingerprint
        @test occursin(
            "\"format\":\"bart-transition/3\"",
            BART._canonical_string(started.transition)
        )
        @test occursin("\"initial_trees_sha256\":", BART._canonical_string(started.transition))
        @test !occursin("initial_trees_sha256", BART._canonical_string(default.transition))
        @test started.transition_fingerprint == transition_fingerprint(started.transition)

        # From the trees of another fit: the sampler starts in that state.
        trees = retained_trees(fit; draw = nsave, chain = 1)
        sampler = BARTSampler(X, y; ntrees = 6, seed = 3)
        BART._set_initial_trees!(sampler, BART._check_initial_trees(trees, Float64, 6))
        @test validate_sampler(sampler)
        @test tree_key.(t.tree for t in sampler.trees) == tree_key.(trees)
        bins = sampler.data.bins
        expected = [
            mean_to_original(
                sampler.data.transform,
                sum(tree.value[leaf_node(tree, bins, i)] for tree in trees)
            ) for i in 1:n
        ]
        @test fitted(sampler) ≈ expected rtol = 1.0e-12
        # The caller's trees are copied, not taken over.
        keys_before = tree_key.(trees)
        warm = bart(X, y; ntrees = 6, nburn = 3, nsave = 4, seed = 2, initial_trees = trees)
        @test tree_key.(trees) == keys_before
        @test warm.transition.initial_trees_sha256 == BART._ensemble_digest(trees)
        @test warm == bart(
            X, y; ntrees = 6, nburn = 3, nsave = 4, seed = 2,
            initial_trees = retained_trees(fit; draw = nsave, chain = 1)
        )
        @test warm != bart(X, y; ntrees = 6, nburn = 3, nsave = 4, seed = 2)
        # Several chains each start from the supplied trees; a probit model too.
        two = bart(
            X, y; ntrees = 6, nburn = 0, nsave = 2, nchains = 2, seed = 5,
            initial_trees = trees
        )
        @test size(two.sigma) == (2, 2)
        labels = Float64.(y .> sort(y)[n ÷ 2])
        probit = bart(
            X, labels; outcome = ProbitOutcome(), ntrees = 6, nburn = 2, nsave = 2,
            seed = 6, initial_trees = trees
        )
        @test probit.transition.initialization === :supplied_ensemble
        # The digest depends on the leaf values as well as on the structure.
        moved = copy.(trees)
        leaf = first(leaves(moved[1]))
        moved[1].value[leaf] += 1.0
        @test BART._ensemble_digest(moved) != BART._ensemble_digest(trees)
        # A saved fit keeps the record.
        io = IOBuffer()
        save_fit(io, warm)
        @test load_fit(seekstart(io)) == warm

        @test occursin(
            "one tree per tree of the model (6), got 2",
            message_of(() -> bart(X, y; common..., initial_trees = stumps[1:2]))
        )
        @test occursin(
            "must be a vector of Tree",
            message_of(() -> bart(X, y; common..., initial_trees = fit))
        )
        @test occursin(
            "Tree{Float32}",
            message_of(
                () -> bart(
                    X, y; common..., float_type = Float32,
                    initial_trees = stumps
                )
            )
        )
        @test occursin(
            "cannot be combined with grow-from-root",
            message_of(() -> bart(X, y; common..., ngfr = 2, initial_trees = stumps))
        )
        bad = [Tree() for _ in 1:6]
        grow!(bad[1], 1, 1, 10_000)
        @test occursin(
            "tree 1 of initial_trees does not fit this model",
            message_of(() -> bart(X, y; common..., initial_trees = bad))
        )
        deep = [Tree() for _ in 1:6]
        grow!(deep[2], 1, 1, 1)
        grow!(deep[2], 2, 1, 1)
        @test occursin(
            "tree 2 of initial_trees does not fit this model",
            message_of(() -> bart(X, y; common..., initial_trees = deep))
        )
        nonfinite = [Tree() for _ in 1:6]
        nonfinite[3].value[1] = NaN
        @test occursin(
            "must be finite (tree 3)",
            message_of(() -> bart(X, y; common..., initial_trees = nonfinite))
        )
    end

    @testset "TransitionConfig: the supplied-ensemble record" begin
        digest = "a"^64
        t = TransitionConfig(;
            seed = 1, initial_sigma2 = 0.1,
            initialization = :supplied_ensemble, initial_trees_sha256 = digest
        )
        @test t.initial_trees_sha256 == digest
        @test occursin(
            "needs initial_trees_sha256", message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 0.1, initialization = :supplied_ensemble
                )
            )
        )
        @test occursin(
            "must be nothing with initialization = :root_only",
            message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 0.1,
                    initial_trees_sha256 = digest
                )
            )
        )
        @test occursin(
            "cannot be combined with grow-from-root",
            message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 0.1, ngfr = 1,
                    initialization = :supplied_ensemble, initial_trees_sha256 = digest
                )
            )
        )
        @test occursin(
            "initial_trees_sha256 must be", message_of(
                () -> TransitionConfig(;
                    seed = 1, initial_sigma2 = 0.1, initialization = :supplied_ensemble,
                    initial_trees_sha256 = "xyz"
                )
            )
        )
    end
end
