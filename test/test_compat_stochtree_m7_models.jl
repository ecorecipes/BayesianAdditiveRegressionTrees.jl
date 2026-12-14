# Parity of the StochTree 0.4.5 profile's additive random effects (milestone
# M7, part 3) against the fixture set stochtree-0.4.5-m7-models, which
# test/reference/stochtree/m7/generate-m7-models-fixtures.sh wrote from the
# unpatched engine and a harness of its kernels. No engine is needed.
#
# - P0: one random-effects update (group and working-parameter posteriors and
#   draws, variance scales, residuals, predictions, the tracker's reset, the
#   stored prediction) against the engine's own expressions evaluated with
#   the Eigen it vendors, one and two basis columns, groups of 1 to 47 rows.
# - P1b: whole runs from the seed alone. The shape of every kept forest is
#   required to be identical everywhere; its floats, the returned fitted
#   values and the random-effect samples are required to be identical on the
#   generating platform with the system library, and are held to the
#   declared budget elsewhere.

isdefined(Main, :StochTreeM7Layout) || Base.include(
    Main,
    joinpath(@__DIR__, "reference", "stochtree", "m7", "m7_layout.jl")
)

# A variate source that hands out given standard normals.
mutable struct M7GivenNormals <: CompatStochTreeSupport.C.VariateSource
    z::Vector{Float64}
    i::Int
end
CompatStochTreeSupport.C.draw_standard_normal(s::M7GivenNormals) = (s.i += 1; s.z[s.i])

@testset "StochTree 0.4.5 random effects and variance forests (M7)" begin
    S = CompatStochTreeSupport
    C = S.C
    L = StochTreeM7Layout
    set = S.load_set("stochtree-0.4.5-m7-models")
    generating = S.on_generating_platform(set.manifest)

    # One update in the harness's order, returning its outputs in order.
    function rfx_outputs(record::Vector{Float64}, fused::Bool)
        position = Ref(0)
        take(m) = (out = record[(position[] + 1):(position[] + m)]; position[] += m; out)
        k, G, n = Int.(take(3))
        sigma2 = take(1)[1]
        X = reshape(take(n * k), n, k)
        group = Int.(take(n))
        residual = take(n)
        prediction = take(n)
        alpha = take(k)
        xi = reshape(take(k * G), k, G)
        sa = reshape(take(k * k), k, k)
        sx = reshape(take(k * k), k, k)
        scale = take(1)[1]
        z = take(k * (G + 1))
        @assert position[] == length(record)
        rfx = C.StochTreeRandomEffects(group, X; fused, scale)
        rfx.alpha .= alpha
        rfx.xi .= xi
        rfx.working_cov .= sa
        rfx.group_cov .= sx
        rfx.prediction .= prediction
        out = Float64[]
        r = residual .+ prediction
        source = M7GivenNormals(z, 0)
        for g in 1:G
            mean, V = C.stochtree_rfx_group_posterior(rfx, r, sigma2, g)
            draw = C._rfx_normal_draw!(rfx, source, mean, V)
            append!(out, mean, vec(V), draw)
            rfx.xi[:, g] = draw
        end
        mean, V = C.stochtree_rfx_working_posterior(rfx, r, sigma2)
        draw = C._rfx_normal_draw!(rfx, source, mean, V)
        append!(out, mean, vec(V), draw)
        rfx.alpha .= draw
        append!(out, [C.stochtree_rfx_variance_parameters(rfx, c)[2] for c in 1:k])
        new = [C._rfx_prediction(rfx, i) for i in 1:n]
        r .-= new
        append!(out, r, new)
        rfx.prediction .= new
        C.stochtree_rfx_warm_reset!(rfx, r)
        append!(out, r, C.stochtree_rfx_stored_prediction(rfx))
        return out
    end

    @testset "random-effects kernels (P0)" begin
        path = "kernel/random-effects.json"
        fixture = set.fixtures[path]
        ext = fixture["extensions"][S.EXTENSION]
        inputs = ParitySupport.decode_value(ext["inputs"]; root = set.dir)
        outputs = ParitySupport.decode_value(ext["outputs"]; root = set.dir)
        cases = fixture["cases"]
        @test length(cases) >= 64
        failures = 0
        flipped = 0
        blocked = 0
        for case in cases
            c = S.values_of(case["inputs"], set.dir)
            record = inputs[(c["input_offset"] + 1):(c["input_offset"] + c["input_length"])]
            e = S.values_of(case["expected"], set.dir)
            want = outputs[(e["output_offset"] + 1):(e["output_offset"] + e["output_length"])]
            @test ParitySupport.value_sha256(want) == e["outputs_sha256"]
            got = rfx_outputs(record, c["eigen_fma"])
            S.track!("P0 random-effects kernels", got, want, case["name"])
            ParitySupport.compare_ulp(got, want).n_bit_mismatch == 0 || (failures += 1)
            # With two columns the multiply-adds of Eigen's matrix-vector and
            # blocked products are visible: the other fusion must fail somewhere.
            if record[1] == 2
                other = rfx_outputs(record, !c["eigen_fma"])
                ParitySupport.compare_ulp(other, want).n_bit_mismatch > 0 && (flipped += 1)
                k, G, n = Int.(record[1:3])
                groups = Int.(record[(4 + n * k + 1):(4 + n * k + n)])
                any(g -> count(==(g), groups) >= 16, 0:(G - 1)) && (blocked += 1)
            end
        end
        @test failures == 0
        @test flipped > 0
        @test blocked > 0
    end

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

    function run_case(fixture, math)
        ext = fixture["extensions"][S.EXTENSION]
        c = S.values_of(ext["config"], set.dir)
        decode(key) = ParitySupport.decode_value(ext[key]; root = set.dir)
        X, y = decode("X"), decode("y")
        n = length(y)
        config = C.StochTreeConfig(
            num_trees = c["num_trees"], alpha = c["alpha"],
            beta = c["beta"], min_samples_leaf = c["min_samples_leaf"],
            max_depth = c["max_depth"], standardize = c["standardize"],
            sample_sigma2_global = c["sample_sigma2_global"],
            sample_sigma2_leaf = c["sample_sigma2_leaf"]
        )
        fused = set.manifest["extensions"][S.EXTENSION]["eigen_fma"]
        rfx = c["rfx_k"] == 0 ? nothing :
            C.StochTreeRandomEffects(
                Int.(decode("rfx_group")),
                reshape(decode("rfx_basis"), n, c["rfx_k"]); fused
            )
        variance = c["num_trees_variance"] == 0 ? nothing :
            C.StochTreeVarianceForestConfig(
                c["num_trees_variance"];
                alpha = c["alpha_variance"], beta = c["beta_variance"],
                min_samples_leaf = c["min_samples_leaf_variance"],
                max_depth = c["max_depth_variance"]
            )
        forests = Vector{Any}[]
        variance_forests = Vector{Any}[]
        chain = C.sample(
            C.StochTree(v"0.4.5"; math), X, y; num_gfr = c["num_gfr"],
            num_mcmc = c["num_mcmc"], config, rfx, variance,
            source = C.StochTreeGenerator(c["seed"]; math),
            callback = (sweep, state, trace) -> push!(forests, Any[m7_tree(t) for t in state.trees]),
            variance_callback = (sweep, forest) ->
            push!(variance_forests, Any[m7_tree(t) for t in forest.trees])
        )
        return chain, forests, variance_forests
    end

    @testset "whole runs from the seed (P1b)" begin
        paths = sort!([path for (path, f) in set.fixtures if f["kind"] == "trajectory"])
        @test length(paths) >= 7
        for path in paths, (name, math) in S.computed_providers()
            fixture = set.fixtures[path]
            gate = generating && math isa C.SystemLibm
            chain, forests, variance_forests = run_case(fixture, math)
            sweeps = fixture["sweeps"]
            n_sweeps = fixture["n_sweeps"]
            @test length(forests) == n_sweeps
            hashes = sweeps["hashes"]
            discrete = S.values_of(sweeps["discrete"], set.dir)
            structure_ok = all(
                s -> ParitySupport.value_sha256(L.m7_structure_words(forests[s])) ==
                    hashes["structure"]["sha256"][s], 1:n_sweeps
            )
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
            if haskey(hashes, "variance_structure")
                @test length(variance_forests) == n_sweeps
                structure_ok &= all(
                    s -> ParitySupport.value_sha256(
                        L.m7_structure_words(variance_forests[s])
                    ) ==
                        hashes["variance_structure"]["sha256"][s], 1:n_sweeps
                )
                leaves_ok &= all(
                    s -> Int64[length(t.leaves) for t in variance_forests[s]] ==
                        discrete["variance_num_leaves"][:, s], 1:n_sweeps
                )
                float_mismatches += count(1:n_sweeps) do s
                    ParitySupport.value_sha256(L.m7_value_words(variance_forests[s])) !=
                        hashes["variance_values"]["sha256"][s] ||
                        ParitySupport.value_sha256(chain.sigma2_x[:, s]) !=
                        hashes["sigma2_x_returned"]["sha256"][s]
                end
            end
            (structure_ok && leaves_ok) ||
                @info "trajectory mismatch" path name structure_ok leaves_ok
            @test structure_ok
            @test leaves_ok
            gate && @test float_mismatches == 0
            got = Dict(
                "sigma2_returned" => chain.sigma2, "leaf_scale_returned" => chain.sigma2_leaf,
                "rfx_beta" => reshape(chain.rfx_beta, :, n_sweeps),
                "rfx_xi" => reshape(chain.rfx_xi, :, n_sweeps),
                "rfx_alpha" => reshape(chain.rfx_alpha, :, n_sweeps),
                "rfx_sigma" => reshape(chain.rfx_sigma, :, n_sweeps)
            )
            for (quantity, want) in S.values_of(sweeps["continuous"], set.dir)
                tolerance = ParitySupport.tolerance_for(set, path, "sweeps.$quantity")
                result = ParitySupport.check_tolerance(tolerance, got[quantity], want)
                report = S.track!(
                    "P1b seed, random effects, $quantity, $name",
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
        groups = repeat(1:2, 30)
        X = reshape(collect(range(0, 1; length = 120)), 60, 2)
        @test_throws ArgumentError C.StochTreeRandomEffects(ones(Int, 10), ones(10))
        @test_throws ArgumentError C.StochTreeRandomEffects(groups, ones(60, 3))
        @test_throws ArgumentError C.StochTreeRandomEffects(groups[1:59], ones(60))
        @test_throws ArgumentError C.StochTreeRandomEffects(groups, fill(NaN, 60))
        # Two columns and a group of 48 or more rows: Eigen blocks its product.
        rfx = C.StochTreeRandomEffects(vcat(fill(1, 50), fill(2, 10)), hcat(ones(60), X[:, 1]))
        @test_throws ArgumentError C.sample(
            C.StochTree(v"0.4.5"), X, X[:, 1]; num_mcmc = 1,
            source = C.StochTreeGenerator(1), rfx,
            config = C.StochTreeConfig(num_trees = 2)
        )
        ids = Set(d.id for d in C.divergences(C.StochTree(v"0.4.5")))
        @test issubset(
            [
                :rfx_prior_means_are_starting_values, :rfx_variance_component_update,
                :rfx_eigen_blocked_product, :rfx_tracker_reset_rounding,
                :variance_forest_fixes_global_variance, :variance_weights_round_trip,
                :variance_forest_lgamma,
            ], ids
        )
        # The variance forest: pure MCMC, constant mean leaves, no global variance draw.
        vf = C.StochTreeVarianceForestConfig(2)
        cfg = C.StochTreeConfig(num_trees = 2, sample_sigma2_global = false)
        @test_throws ArgumentError C.sample(
            C.StochTree(v"0.4.5"), X, X[:, 1]; num_mcmc = 1,
            source = C.StochTreeGenerator(1), variance = vf,
            config = C.StochTreeConfig(num_trees = 2)
        )
        @test_throws ArgumentError C.sample(
            C.StochTree(v"0.4.5"), X, X[:, 1]; num_mcmc = 1,
            num_gfr = 1, source = C.StochTreeGenerator(1), variance = vf, config = cfg
        )
        @test_throws ArgumentError C.sample(
            C.StochTree(v"0.4.5"), X, X[:, 1]; num_mcmc = 1,
            source = C.StochTreeGenerator(1), variance = vf, config = cfg, basis = X[:, 2]
        )
        @test vf.shape ≈ 2 / 2.25 + 0.5 && vf.scale ≈ 2 / 2.25
    end
end
