# Parity of the StochTree 0.4.5 profile's leaf regression on a basis
# (milestone M7, part 2) against the fixture set stochtree-0.4.5-m7, which
# test/reference/stochtree/m7/generate-m7-fixtures.sh wrote from the
# unpatched engine and a harness of its kernels. No engine is needed.
#
# - P0: the multivariate kernels (log marginal likelihood, posterior mean and
#   covariance, normal draw) against the engine's own expressions evaluated
#   with the Eigen it vendors.
# - P1b: whole runs from the seed alone (MCMC, and grow-from-root followed by
#   MCMC) with one and with two basis columns. The shape of every kept forest
#   is required to be identical everywhere; its floats and the returned
#   fitted values are required to be identical on the generating platform
#   with the system library, and the returned variances are held to the
#   declared budget elsewhere.

isdefined(Main, :StochTreeM7Layout) || Base.include(
    Main,
    joinpath(@__DIR__, "reference", "stochtree", "m7", "m7_layout.jl")
)

@testset "StochTree 0.4.5 leaf regression on a basis (M7)" begin
    S = CompatStochTreeSupport
    C = S.C
    L = StochTreeM7Layout
    set = S.load_set(L.SET_M7)
    generating = S.on_generating_platform(set.manifest)

    @testset "multivariate leaf kernels (P0)" begin
        path = "kernel/multivariate-leaf.json"
        fixture = set.fixtures[path]
        cases = fixture["cases"]
        @test length(cases) >= 64
        evaluate(profile, inputs; fused = inputs["eigen_fma"]) = begin
            model = C.StochTreeMultivariateLeaf(zeros(1, 2), inputs["sigma0"]; fused)
            stat = C.StochTreeMultivariateStat(6, inputs["XtWX"], inputs["ytWX"])
            sigma2 = inputs["sigma2"]
            mean, covariance = C.stochtree_mv_leaf_posterior(model, stat, sigma2)
            Dict(
                "log_ml" => C.stochtree_log_marginal(profile, model, NaN, stat, sigma2),
                "mean" => mean, "covariance" => covariance,
                "draw" => C.stochtree_mv_normal(model, mean, covariance, inputs["z"])
            )
        end
        for (name, math) in S.computed_providers()
            profile = C.StochTree(v"0.4.5"; math)
            failures = 0
            for case in cases
                inputs = S.values_of(case["inputs"], set.dir)
                expected = S.values_of(case["expected"], set.dir)
                got = evaluate(profile, inputs)
                for (quantity, want) in expected
                    tolerance = ParitySupport.tolerance_for(set, path, quantity)
                    result = ParitySupport.check_tolerance(tolerance, got[quantity], want)
                    S.track!(
                        "P0 multivariate leaf kernels, $quantity, $name",
                        got[quantity], want, "$(case["name"])"
                    )
                    result.pass || (failures += 1)
                end
            end
            @test failures == 0
        end
        # The draws and means depend on whether Eigen fused its multiply-add:
        # the other choice must fail on some case.
        profile = C.StochTree(v"0.4.5")
        flipped = count(cases) do case
            inputs = S.values_of(case["inputs"], set.dir)
            expected = S.values_of(case["expected"], set.dir)
            got = evaluate(profile, inputs; fused = !inputs["eigen_fma"])
            ParitySupport.compare_ulp(got["draw"], expected["draw"]).n_bit_mismatch > 0
        end
        @test flipped > 0
    end

    # The fixture-layout tree of a profile tree.
    function m7_tree(t, leaf_dimension)
        a = C.stochtree_export_tree(t)
        slots = length(a.deleted)
        values = zeros(leaf_dimension, slots)
        for slot in 0:(slots - 1)
            node = t.node_of[slot + 1]
            (node == 0 || a.left[slot + 1] != -1) && continue
            if leaf_dimension == 1
                values[1, slot + 1] = a.leaf_value[slot + 1]
            else
                values[:, slot + 1] = t.vectors[:, node]
            end
        end
        return L.M7Tree(
            a.deleted, a.parent, a.left, a.right, a.split_feature, a.threshold,
            values, a.leaves, a.leaf_parents, a.deleted_stack
        )
    end

    function run_case(fixture, math)
        ext = fixture["extensions"][S.EXTENSION]
        c = S.values_of(ext["config"], set.dir)
        X = ParitySupport.decode_value(ext["X"]; root = set.dir)
        y = ParitySupport.decode_value(ext["y"]; root = set.dir)
        basis = haskey(ext, "basis") ? ParitySupport.decode_value(ext["basis"]; root = set.dir) :
            nothing
        config = C.StochTreeConfig(
            num_trees = c["num_trees"], alpha = c["alpha"],
            beta = c["beta"], min_samples_leaf = c["min_samples_leaf"],
            max_depth = c["max_depth"], standardize = c["standardize"],
            sample_sigma2_global = c["sample_sigma2_global"],
            sample_sigma2_leaf = c["sample_sigma2_leaf"]
        )
        leaf_dimension = max(c["leaf_dimension"], 1)
        forests = Vector{Any}[]
        chain = C.sample(
            C.StochTree(v"0.4.5"; math), X, y; num_gfr = c["num_gfr"],
            num_mcmc = c["num_mcmc"], config, basis,
            eigen_fma = set.manifest["extensions"][S.EXTENSION]["eigen_fma"],
            source = C.StochTreeGenerator(c["seed"]; math),
            callback = (sweep, state, trace) ->
            push!(forests, Any[m7_tree(t, leaf_dimension) for t in state.trees])
        )
        return chain, forests
    end

    @testset "whole runs from the seed (P1b)" begin
        paths = sort!([path for (path, f) in set.fixtures if f["kind"] == "trajectory"])
        @test length(paths) >= 5
        for path in paths, (name, math) in S.computed_providers()
            fixture = set.fixtures[path]
            gate = generating && math isa C.SystemLibm
            chain, forests = run_case(fixture, math)
            sweeps = fixture["sweeps"]
            n_sweeps = fixture["n_sweeps"]
            @test length(forests) == n_sweeps
            hashes = sweeps["hashes"]
            discrete = S.values_of(sweeps["discrete"], set.dir)
            structure_ok = all(1:n_sweeps) do s
                ParitySupport.value_sha256(L.m7_structure_words(forests[s])) ==
                    hashes["structure"]["sha256"][s]
            end
            leaves_ok = all(
                s -> Int64[length(t.leaves) for t in forests[s]] ==
                    discrete["num_leaves"][:, s], 1:n_sweeps
            )
            float_mismatches = count(1:n_sweeps) do s
                ParitySupport.value_sha256(L.m7_value_words(forests[s])) !=
                    hashes["tree_values"]["sha256"][s] ||
                    ParitySupport.value_sha256(chain.y_hat[:, s]) !=
                    hashes["y_hat_returned"]["sha256"][s]
            end
            (structure_ok && leaves_ok) || @info "trajectory mismatch" path name structure_ok leaves_ok
            @test structure_ok
            @test leaves_ok
            gate && @test float_mismatches == 0
            got = Dict("sigma2_returned" => chain.sigma2, "leaf_scale_returned" => chain.sigma2_leaf)
            for (quantity, want) in S.values_of(sweeps["continuous"], set.dir)
                tolerance = ParitySupport.tolerance_for(set, path, "sweeps.$quantity")
                result = ParitySupport.check_tolerance(tolerance, got[quantity], want)
                report = S.track!(
                    "P1b seed, leaf regression, $quantity, $name",
                    got[quantity], want, "$(fixture["id"])"
                )
                @test result.pass
                gate && @test report.n_bit_mismatch == 0
            end
            push!(
                S.IDENTITY_NOTES, "P1b seed, $(fixture["id"]), $name: every float " *
                    "identical over $n_sweeps sweeps: $(float_mismatches == 0)"
            )
        end
    end

    @testset "what the profile refuses" begin
        X = reshape(collect(0.0:0.125:4.875), 20, 2)
        y = X[:, 1] .- X[:, 2] ./ 2
        source() = C.StochTreeGenerator(1)
        profile = C.StochTree(v"0.4.5")
        two = hcat(ones(20), X[:, 2])
        # The engine switches the leaf-scale update off with a warning; the
        # profile asks for it to be off.
        @test_throws ArgumentError C.sample(
            profile, X, y; num_mcmc = 1, source = source(),
            basis = two, config = C.StochTreeConfig(num_trees = 2)
        )
        config = C.StochTreeConfig(num_trees = 2, sample_sigma2_leaf = false)
        @test_throws ArgumentError C.sample(
            profile, X, y; num_mcmc = 1, source = source(),
            basis = hcat(two, X[:, 1]), config
        )
        @test_throws ArgumentError C.sample(
            profile, X, y; num_mcmc = 1, source = source(),
            basis = ones(19), config
        )
        @test_throws ArgumentError C.sample(
            profile, X, y; num_mcmc = 1, source = source(),
            basis = fill(NaN, 20), config
        )
        # Without standardization the starting value is fitted with R's lm.
        @test_throws ArgumentError C.sample(
            profile, X, y .+ 10; num_mcmc = 1,
            source = source(), basis = X[:, 1],
            config = C.StochTreeConfig(num_trees = 2, standardize = false)
        )
        @test_throws C.StochTreeInvalidState C._eigen_llt_lower([1.0 2.0; 2.0 1.0])
        ids = Set(d.id for d in C.divergences(profile))
        @test issubset(
            [
                :root_reset_residual_rounding, :leaf_regression_starting_fit,
                :multivariate_leaf_scale_fixed, :multivariate_eigen_rounding,
                :multivariate_unchecked_cholesky,
            ], ids
        )
        # Constant leaves are unchanged by the new argument.
        a = C.sample(profile, X, y; num_mcmc = 3, source = source(), config)
        b = C.sample(profile, X, y; num_mcmc = 3, source = source(), config, basis = nothing)
        @test a.y_hat == b.y_hat
    end
end
