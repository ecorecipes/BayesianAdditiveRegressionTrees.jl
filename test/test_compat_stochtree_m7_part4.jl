# Parity of the StochTree 0.4.5 profile's Bayesian causal forests and
# complementary log-log outcomes (milestone M7, part 4) against the fixture
# set stochtree-0.4.5-m7-part4, which
# test/reference/stochtree/m7/generate-m7-part4-fixtures.sh wrote from the
# unpatched engine's public bcf() and bart(). No engine is needed.
#
# P1b: whole runs from the seed alone. The shape of every kept forest is
# required to be identical everywhere; its floats, the returned fits and the
# sampled parameters are required to be identical on the generating platform
# with the system library, and are held to the declared budget elsewhere.

isdefined(Main, :StochTreeM7Layout) || Base.include(
    Main,
    joinpath(@__DIR__, "reference", "stochtree", "m7", "m7_layout.jl")
)

@testset "StochTree 0.4.5 causal forests and cloglog outcomes (M7)" begin
    S = CompatStochTreeSupport
    C = S.C
    L = StochTreeM7Layout
    set = S.load_set("stochtree-0.4.5-m7-part4")
    generating = S.on_generating_platform(set.manifest)

    function m7_tree(t)
        a = C.stochtree_export_tree(t)
        values = zeros(1, length(a.deleted))
        for slot in eachindex(a.deleted)
            (a.deleted[slot] || a.left[slot] != -1) && continue
            values[1, slot] = a.leaf_value[slot]
        end
        return L.M7Tree(
            a.deleted, a.parent, a.left, a.right, a.split_feature, a.threshold,
            values, a.leaves, a.leaf_parents, a.deleted_stack
        )
    end

    # Runs the case and returns the forests per sweep (name => vector of
    # forests), the returned fits (name => n x sweeps) and the continuous
    # parameters (name => vector).
    function run_case(fixture, math)
        ext = fixture["extensions"][S.EXTENSION]
        c = S.values_of(ext["config"], set.dir)
        decode(key) = ParitySupport.decode_value(ext[key]; root = set.dir)
        X, y = decode("X"), decode("y")
        profile = C.StochTree(v"0.4.5"; math)
        source = C.StochTreeGenerator(c["seed"]; math)
        if c["function"] == "bcf"
            config = C.StochTreeBCFConfig(
                num_trees_mu = c["num_trees_mu"],
                alpha_mu = c["alpha_mu"], beta_mu = c["beta_mu"],
                min_samples_leaf_mu = c["min_samples_leaf_mu"], max_depth_mu = c["max_depth_mu"],
                sample_sigma2_leaf_mu = c["sample_sigma2_leaf_mu"],
                num_trees_tau = c["num_trees_tau"], alpha_tau = c["alpha_tau"],
                beta_tau = c["beta_tau"], min_samples_leaf_tau = c["min_samples_leaf_tau"],
                max_depth_tau = c["max_depth_tau"],
                sample_sigma2_leaf_tau = c["sample_sigma2_leaf_tau"],
                standardize = c["standardize"], sample_sigma2_global = c["sample_sigma2_global"],
                propensity_covariate = Symbol(c["propensity_covariate"]),
                sample_intercept = c["sample_intercept"], adaptive_coding = c["adaptive_coding"]
            )
            propensity = haskey(ext, "pi") ? decode("pi") : nothing
            mu_forests = Vector{Any}[]
            tau_forests = Vector{Any}[]
            chain = C.sample_bcf(
                profile, X, decode("z"), y; propensity, config, source,
                num_gfr = c["num_gfr"], num_mcmc = c["num_mcmc"],
                callback = (sweep, mu, tau) -> begin
                    push!(mu_forests, Any[m7_tree(t) for t in mu.trees])
                    push!(tau_forests, Any[m7_tree(t) for t in tau.trees])
                end
            )
            forests = Dict("mu_" => mu_forests, "tau_" => tau_forests)
            fits = Dict(
                "mu_hat_returned" => chain.mu_hat, "tau_hat_returned" => chain.tau_hat,
                "y_hat_returned" => chain.y_hat
            )
            continuous = Dict(
                "sigma2_returned" => chain.sigma2,
                "leaf_scale_mu_returned" => chain.sigma2_leaf_mu,
                "leaf_scale_tau_returned" => chain.sigma2_leaf_tau
            )
        else
            config = C.StochTreeConfig(
                num_trees = c["num_trees"], alpha = c["alpha"],
                beta = c["beta"], min_samples_leaf = c["min_samples_leaf"],
                max_depth = c["max_depth"], sample_sigma2_global = false,
                sample_sigma2_leaf = false
            )
            mean_forests = Vector{Any}[]
            chain = C.sample_cloglog(
                profile, X, y; config, source, num_gfr = c["num_gfr"],
                num_mcmc = c["num_mcmc"],
                callback = (sweep, state) -> push!(mean_forests, Any[m7_tree(t) for t in state.trees])
            )
            forests = Dict("" => mean_forests)
            fits = Dict("y_hat_returned" => chain.y_hat)
            continuous = Dict("cutpoints_returned" => chain.cutpoints)
        end
        return forests, fits, continuous
    end

    @testset "whole runs from the seed (P1b)" begin
        paths = sort!([path for (path, f) in set.fixtures if f["kind"] == "trajectory"])
        @test length(paths) >= 7
        @test count(p -> occursin("bcf-", p), paths) >= 4
        @test count(p -> occursin("cloglog-", p), paths) >= 3
        for path in paths, (name, math) in S.computed_providers()
            fixture = set.fixtures[path]
            gate = generating && math isa C.SystemLibm
            forests, fits, continuous = run_case(fixture, math)
            sweeps = fixture["sweeps"]
            n_sweeps = fixture["n_sweeps"]
            hashes = sweeps["hashes"]
            discrete = S.values_of(sweeps["discrete"], set.dir)
            structure_ok = true
            leaves_ok = true
            float_mismatches = 0
            for (prefix, draws) in forests
                @test length(draws) == n_sweeps
                structure_ok &= all(
                    s -> ParitySupport.value_sha256(L.m7_structure_words(draws[s])) ==
                        hashes[prefix * "structure"]["sha256"][s], 1:n_sweeps
                )
                leaves_ok &= all(
                    s -> Int64[length(t.leaves) for t in draws[s]] ==
                        discrete[prefix * "num_leaves"][:, s], 1:n_sweeps
                )
                float_mismatches += count(
                    s -> ParitySupport.value_sha256(L.m7_value_words(draws[s])) !=
                        hashes[prefix * "tree_values"]["sha256"][s], 1:n_sweeps
                )
            end
            for (key, values) in fits
                float_mismatches += count(
                    s -> ParitySupport.value_sha256(values[:, s]) !=
                        hashes[key]["sha256"][s], 1:n_sweeps
                )
            end
            (structure_ok && leaves_ok) ||
                @info "trajectory mismatch" path name structure_ok leaves_ok
            @test structure_ok
            @test leaves_ok
            gate && @test float_mismatches == 0
            for (quantity, want) in S.values_of(sweeps["continuous"], set.dir)
                tolerance = ParitySupport.tolerance_for(set, path, "sweeps.$quantity")
                got = continuous[quantity]
                result = ParitySupport.check_tolerance(tolerance, got, want)
                report = S.track!(
                    "P1b seed, part 4, $quantity, $name", got, want,
                    "$(fixture["id"])"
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
        X = reshape(collect(range(0, 1; length = 120)), 60, 2)
        z = repeat([0.0, 1.0], 30)
        y = X[:, 1] .+ z
        p = C.StochTree(v"0.4.5")
        source() = C.StochTreeGenerator(1)
        small = (; num_trees_mu = 2, num_trees_tau = 2)
        @test_throws ArgumentError C.StochTreeBCFConfig(; sample_intercept = true)
        @test_throws ArgumentError C.StochTreeBCFConfig(; adaptive_coding = true)
        @test_throws ArgumentError C.StochTreeBCFConfig(; propensity_covariate = :both)
        cfg = C.StochTreeBCFConfig(; small...)
        # No internal propensity model: the propensity must be supplied.
        @test_throws ArgumentError C.sample_bcf(
            p, X, z, y; propensity = nothing,
            num_mcmc = 1, source = source(), config = cfg
        )
        @test_throws ArgumentError C.sample_bcf(
            p, X, z, y; propensity = fill(0.5, 59),
            num_mcmc = 1, source = source(), config = cfg
        )
        @test_throws ArgumentError C.sample_bcf(
            p, X, z, y; propensity = fill(0.5, 60),
            num_mcmc = 1, source = source(),
            config = C.StochTreeBCFConfig(; small..., propensity_covariate = :none)
        )
        @test_throws ArgumentError C.sample_bcf(
            p, X, z[1:59], y; propensity = fill(0.5, 60),
            num_mcmc = 1, source = source(), config = cfg
        )
        # Variable weights: the propensity has weight 1/p in the prognostic
        # forest and none in the treatment forest, then each is normalized.
        wmu, wtau = C.stochtree_bcf_variable_weights(2, :prognostic)
        @test wmu ≈ fill(1 / 3, 3) && wtau ≈ [0.5, 0.5, 0.0]
        # The cloglog model: integer labels from 0 or 1, consecutive, no
        # variance or leaf-scale sampling.
        cc = C.StochTreeConfig(
            num_trees = 2, sample_sigma2_global = false,
            sample_sigma2_leaf = false
        )
        @test_throws ArgumentError C.sample_cloglog(
            p, X, X[:, 1]; num_mcmc = 1,
            source = source(), config = cc
        )
        @test_throws ArgumentError C.sample_cloglog(
            p, X, fill(2.0, 60) .+ (X[:, 1] .> 0.5);
            num_mcmc = 1, source = source(), config = cc
        )
        @test_throws ArgumentError C.sample_cloglog(
            p, X, 2.0 .* (X[:, 1] .> 0.5);
            num_mcmc = 1, source = source(), config = cc
        )
        @test_throws ArgumentError C.sample_cloglog(
            p, X, Float64.(X[:, 1] .> 0.5);
            num_mcmc = 1, source = source(), config = C.StochTreeConfig(num_trees = 2)
        )
        @test_throws ArgumentError C.strict_log1p(
            C.ReplayMath(
                Int[], Float64[], Float64[],
                Float64[]
            ), 0.5
        )
        ids = Set(d.id for d in C.divergences(C.StochTree(v"0.4.5")))
        @test issubset(
            [
                :bcf_initial_forest_subtracted_twice, :bcf_gfr_tau_leaf_scale,
                :bcf_r_generator_options, :bcf_propensity_weight_sum,
                :bcf_probit_latent_omits_tau0, :cloglog_leaf_prior_ignored,
                :cloglog_first_cutpoint_drawn, :cloglog_lgamma,
            ], ids
        )
        # The truncated exponential lies in (0, 1) and inverts its distribution
        # function: P(Z <= z) = (1 - exp(-r z)) / (1 - exp(-r)), evaluated with expm1.
        for rate in (0.01, 1.0, 30.0), u in (1.0e-9, 0.25, 0.5, 0.999)
            zval = C.stochtree_truncated_exponential(C.JuliaMath(), u, rate)
            @test 0 < zval < 1
            @test expm1(-rate * zval) / expm1(-rate) ≈ u rtol = 1.0e-9
        end
    end
end
