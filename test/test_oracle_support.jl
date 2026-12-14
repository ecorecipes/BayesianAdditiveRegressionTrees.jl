# M4: the Julia side of the classic-engine oracles, checked without any
# engine: the convergence diagnostics on series whose answers are known, the
# screen's four verdicts, workload preparation, the predeclared manifest, and
# the record validation on stored records.
#
# The diagnostics are those of Vehtari, Gelman, Simpson, Carpenter and
# Bürkner (2021), "Rank-normalization, folding, and localization: an improved
# R-hat for assessing convergence of MCMC", Bayesian Analysis 16(2), computed
# by MCMCDiagnosticTools.jl. The tests below check that this suite calls them
# with the right array layout and reads the right quantities, on independent
# draws and on a first-order autoregression, for which the effective sample
# size of the mean is known in closed form: with lag-one correlation `rho`
# the integrated autocorrelation time is `(1 + rho) / (1 - rho)`.
#
# The stored records under test/fixtures/oracle-records/ were written by the
# adapters on a development machine (tiny_p2, two chains of five draws).
# They are records, not evidence about any posterior.

using StableRNGs: StableRNG

# `chains × draws` matrix of a stationary Gaussian AR(1) with unit marginal
# variance.
function m4_ar1(rng, chains::Int, draws::Int, rho::Float64)
    x = Matrix{Float64}(undef, chains, draws)
    for c in 1:chains
        x[c, 1] = randn(rng)
        for t in 2:draws
            x[c, t] = rho * x[c, t - 1] + sqrt(1 - rho^2) * randn(rng)
        end
    end
    return x
end

@testset "Oracle support (M4)" begin
    OR = OracleRunner
    manifest = OR.manifest()
    policy = manifest["policy"]

    @testset "diagnostics on known cases" begin
        chains, draws = 4, 5000
        total = chains * draws
        iid = randn(StableRNG(1), chains, draws)
        s = OR.summarize(iid)
        @test s.status == "ok" && s.tail_applicable
        @test isapprox(s.mean, sum(iid) / total; atol = 1.0e-12)
        # Independent draws: the effective sample size is the sample size,
        # and the standard error is sd / sqrt(N).
        @test 0.85 * total <= s.ess_bulk <= 1.15 * total
        @test 0.8 * total <= s.ess_tail <= 1.2 * total
        @test isapprox(s.mcse, s.sd / sqrt(total); rtol = 0.1)
        @test abs(s.rhat - 1) < 0.005
        @test OR.diagnostics_ok(s, policy)

        # AR(1): ESS of the mean is N (1 - rho) / (1 + rho).
        for rho in (0.5, 0.9)
            x = m4_ar1(StableRNG(2), chains, 20_000, rho)
            n = length(x)
            expected = n * (1 - rho) / (1 + rho)
            a = OR.summarize(x)
            @test isapprox(a.ess_bulk, expected; rtol = 0.2)
            @test isapprox(a.mcse, 1 / sqrt(expected); rtol = 0.15)
            @test a.rhat < 1.01
        end
        # A strongly autocorrelated short run fails the gates.
        short = OR.summarize(m4_ar1(StableRNG(3), chains, 500, 0.99))
        @test !OR.diagnostics_ok(short, policy)

        # One chain shifted by half a standard deviation, and one chain with
        # three times the spread: both are seen by the rank-normalized
        # split R-hat (the second through its folded part).
        shifted = copy(iid)
        shifted[1, :] .+= 0.5
        @test OR.summarize(shifted).rhat > 1.01
        @test !OR.diagnostics_ok(OR.summarize(shifted), policy)
        wide = copy(iid)
        wide[1, :] .*= 3
        @test OR.summarize(wide).rhat > 1.01
        # A drift within every chain is seen because chains are split.
        drift = iid .+ range(0, 1; length = draws)'
        @test OR.summarize(drift).rhat > 1.01

        # A binary functional: the tail effective sample size is undefined
        # and recorded as not applicable; the other gates apply.
        binary = Float64.(rand(StableRNG(4), chains, draws) .< 0.2)
        b = OR.summarize(binary)
        @test b.status == "ok" && !b.tail_applicable && isnan(b.ess_tail)
        @test isapprox(b.mcse, sqrt(0.2 * 0.8 / total); rtol = 0.1)
        @test OR.diagnostics_ok(b, policy)
        # A constant series has no diagnostics at all.
        constant = OR.summarize(zeros(chains, draws))
        @test constant.status == "not_available" && !OR.diagnostics_ok(constant, policy)
        # The layout is chains × draws: transposing an autocorrelated series
        # changes the answer, so the orientation matters and is the right one.
        x = m4_ar1(StableRNG(5), 4, 4000, 0.9)
        @test OR.summarize(x).ess_bulk < 0.2 * length(x)
    end

    @testset "the screen" begin
        ok(mean, mcse) = (
            mean = mean, sd = 1.0, mcse = mcse, rhat = 1.001, ess_bulk = 5000.0,
            ess_tail = 5000.0, tail_applicable = true, status = "ok", reason = nothing,
        )
        @test policy["z"] == 4.0 && policy["precision_fraction"] == 0.25
        @test policy["rhat_max"] == 1.01
        @test policy["ess_bulk_min"] == 400 && policy["ess_tail_min"] == 400
        # se = sqrt(0.003^2 + 0.004^2) = 0.005; bound = 4 * 0.005 + 0.05 = 0.07.
        pass = OR.screen(ok(1.06, 0.003), ok(1.0, 0.004), 0.05, policy)
        @test pass.verdict == "pass"
        @test isapprox(pass.se, 0.005; atol = 1.0e-12) && isapprox(pass.bound, 0.07; atol = 1.0e-12)
        @test isapprox(pass.statistic, 0.06 / 0.07; atol = 1.0e-9)
        @test OR.screen(ok(1.08, 0.003), ok(1.0, 0.004), 0.05, policy).verdict == "fail"
        # Too imprecise: se = 0.05 > 0.25 * 0.05, whatever the difference.
        @test OR.screen(ok(1.0, 0.03), ok(1.0, 0.04), 0.05, policy).verdict == "inconclusive"
        @test OR.screen(ok(9.0, 0.03), ok(1.0, 0.04), 0.05, policy).verdict == "inconclusive"
        # A missed readiness gate comes first.
        unready = merge(ok(1.0, 0.003), (rhat = 1.02,))
        @test OR.screen(unready, ok(1.0, 0.004), 0.05, policy).verdict == "diagnostics_failed"
        low = merge(ok(1.0, 0.003), (ess_tail = 399.0,))
        @test OR.screen(ok(1.0, 0.003), low, 0.05, policy).verdict == "diagnostics_failed"
        discrete = merge(ok(1.0, 0.003), (ess_tail = NaN, tail_applicable = false))
        @test OR.screen(discrete, ok(1.0, 0.004), 0.05, policy).verdict == "pass"
        # Against an exact value there is one standard error.
        exact = OR.screen(ok(1.0, 0.01), 1.085, 0.05, policy)
        @test exact.verdict == "pass" && isapprox(exact.se, 0.01; atol = 1.0e-12)
        @test OR.screen(ok(1.0, 0.01), 1.095, 0.05, policy).verdict == "fail"

        rng = StableRNG(6)
        a = ["sigma2" => 1 .+ 0.1 .* randn(rng, 4, 5000), "tree_size" => 2 .+ 0.1 .* randn(rng, 4, 5000)]
        margins = Dict("sigma2" => 0.05, "tree_size" => 0.05)
        @test OR.compare(
            a, Dict("sigma2" => 1.0, "tree_size" => 2.0), margins, policy;
            label_a = "a", label_b = "exact"
        )["verdict"] == "pass"
        failed = OR.compare(
            a, Dict("sigma2" => 1.0, "tree_size" => 2.2), margins, policy;
            label_a = "a", label_b = "exact"
        )
        @test failed["verdict"] == "fail" && failed["counts"] == Dict("pass" => 1, "fail" => 1)
        # Readiness gates met, but a standard error of about 0.016 against a
        # margin of 0.05.
        loose = ["sigma2" => 1 .+ randn(rng, 4, 1000), "tree_size" => a[2][2]]
        @test OR.compare(loose, a, margins, policy; label_a = "a", label_b = "b")["verdict"] ==
            "inconclusive"
        @test_throws ErrorException OR.margin_for("outcome_test", margins)
    end

    @testset "engine policies and the manifest" begin
        # The policy the runner fits for an engine is the one whose exact
        # posterior the tiny problems are compared with.
        for (engine, profile) in OR.ENGINES
            @test profile.policy == getfield(M4Tiny.POLICIES, m4_policy_name(engine)).keywords
        end
        @test OR.chain_seed("2026112701", 3) == "112701003"
        @test parse(Int, OR.chain_seed("2026112799", 999)) < 2^31

        entries = Dict(entry["id"] => entry for entry in manifest["workloads"])
        @test Set(keys(entries)) == Set(["tiny_p1", "tiny_p2", "friedman1_n200_p10"])
        @test Set(keys(manifest["engines"])) == Set(keys(OR.ENGINES))
        for (engine, declared) in manifest["engines"]
            @test declared["kernel"] in OR.ENGINES[engine].kernels
        end
        for entry in values(entries), plan_name in ("full", "short", "extended")
            haskey(entry, plan_name) || continue
            plan = entry[plan_name]
            @test Set(keys(plan["margins"])) == Set(entry["quantities"])
            @test all(>(0), values(plan["margins"]))
            @test plan["burn"] % plan["thin"] == 0
            @test all(label -> occursin(r"^[0-9]+$", label), plan["seed_labels"])
        end
        # No seed label is shared between two plans of a workload.
        for entry in values(entries)
            labels = [
                plan["seed_labels"] for plan in values(entry)
                    if plan isa AbstractDict && haskey(plan, "seed_labels")
            ]
            @test allunique(reduce(vcat, labels))
        end
        # Every change made to the manifest after a run is recorded in it.
        @test length(manifest["amendments"]) == 5
        @test all(
            a -> all(haskey(a, key) for key in ("when", "what", "why")),
            manifest["amendments"]
        )

        # The declared data are the data: tiny problems and the saved files.
        for id in ("tiny_p1", "tiny_p2")
            loaded = m4_problem(entries[id])
            workload = OR.prepare_workload(
                mktempdir(), loaded.problem, "dbarts";
                kernel = "grow_prune_only", regime = "exact_target_equivalence", chains = 2,
                burn = 10, nsave = 5, thin = 1, seed_label = "7"
            )
            for name in ("X_train", "y_train", "X_probe")
                @test workload.hashes[name] == entries[id]["data_sha256"][name]
            end
        end
        friedman = m4_problem(entries["friedman1_n200_p10"]).problem
        @test size(friedman.X) == (200, 10) && size(friedman.probes) == (10, 10)
        @test friedman.ntrees == 200
    end

    @testset "workload preparation" begin
        dir = mktempdir()
        workload = OR.prepare_workload(
            dir, M4Tiny.P2, "bart-r"; kernel = "grow_prune_only",
            regime = "exact_target_equivalence", chains = 3, burn = 20, nsave = 5, thin = 2,
            seed_label = "2026112703"
        )
        settings = workload.settings
        @test settings["target_profile"] == "wbart_all_variables_min_leaf_5"
        @test settings["constraint_policy"] == "globally_conditioned_prior"
        @test settings["variable_mass"] == "uniform_all_variables"
        @test settings["min_leaf_n"] == "5"
        @test settings["chain_seeds"] == "112703001,112703002,112703003"
        @test settings["model_fingerprint_sha256"] == workload.realized.fingerprint
        # The fingerprint is that of the matched model, not of the default.
        @test workload.realized.fingerprint != OR.realize(M4Tiny.P2, "native").fingerprint
        @test workload.realized.fingerprint != OR.realize(M4Tiny.P2, "dbarts").fingerprint
        # Canonical files round-trip exactly.
        names, X = OR.read_tsv(joinpath(dir, "X_train.tsv"))
        @test names == ["x1", "x2"] && X == M4Tiny.P2.X
        _, y = OR.read_tsv(joinpath(dir, "y_train.tsv"))
        @test vec(y) == M4Tiny.P2.y
        @test readlines(joinpath(dir, "cutpoints.tsv")) ==
            ["feature\tindex\tvalue", "1\t1\t0.5", "1\t2\t1.5", "2\t1\t0.5"]
        @test !occursin('\r', read(joinpath(dir, "X_train.tsv"), String))
        # The dataset manifest is valid against the kit's schema.
        schema = OR.output_schema()
        dataset = JSON.parsefile(joinpath(dir, "dataset.json"))
        fragment = Dict("\$ref" => "#/\$defs/dataset_manifest", "\$defs" => schema["\$defs"])
        @test isempty(ParitySupport.validate_schema(dataset, fragment))
        @test dataset["X_train"]["sha256"] == workload.hashes["X_train"]
        @test dataset["n_train"] == 18 && dataset["n_test"] == 0
        # The realized numbers are those of the package's configuration.
        model = workload.realized.model
        @test parse(Float64, settings["lambda_transformed"]) === model.lambda
        @test parse(Float64, settings["leaf_variance_transformed"]) === 0.25 / (1.5^2 * 1)
        @test parse(Float64, settings["response_scale"]) ===
            maximum(M4Tiny.P2.y) - minimum(M4Tiny.P2.y)
    end

    @testset "stored records: schema and semantic checks" begin
        schema = OR.output_schema()
        directory = joinpath(_TESTDIR, "fixtures", "oracle-records")
        stored = sort!(filter(endswith(".json"), readdir(directory)))
        @test stored == [
            "bart-r__ok.json", "bayestree__model_mismatch.json",
            "bayestree__ok.json", "dbarts__ok.json",
        ]
        records = Dict(name => JSON.parsefile(joinpath(directory, name)) for name in stored)
        for (name, record) in records
            @test isempty(OR.validate_record(record; schema = schema))
        end
        rejected = records["bayestree__model_mismatch.json"]
        @test rejected["status"] == "model_mismatch" && isempty(rejected["draws"])
        @test rejected["errors"][1]["code"] == "kernel_target"

        record = records["dbarts__ok.json"]
        @test record["status"] == "ok" && record["engine"]["id"] == "dbarts"
        @test record["matching"]["target_match"] == "verified"
        @test record["matching"]["transition_match"] == "different_valid_kernel"
        @test records["bayestree__ok.json"]["matching"]["target_match"] == "unverified"
        @test records["bayestree__ok.json"]["regime"] == "exact_predictive"
        @test size(OR.draws_array(record, "sigma2")) == (2, 5)
        @test size(OR.draws_array(record, "mean_function_probe")) == (2, 5, 5)
        series = OR.functionals(record; feature_names = ["x1", "x2"])
        @test first.(series) == [
            "sigma2", "f(probe:1)", "f(probe:2)", "f(probe:3)",
            "f(probe:4)", "f(probe:5)", "tree_size", "variable_count[x1]", "variable_count[x2]",
        ]

        # Each defect below is one the schema alone does not see.
        function broken(change!)
            copy = JSON.parse(JSON.json(record))
            change!(copy)
            return OR.validate_record(copy; schema = schema)
        end
        sigma2 = d -> only(filter(x -> x["quantity"] == "sigma2", d["draws"]))
        @test any(contains("declared shape"), broken(d -> pop!(sigma2(d)["data"]["values"][1])))
        @test any(contains("not positive"), broken(d -> (sigma2(d)["data"]["values"][1][1] = -1.0)))
        @test any(contains("chain_seeds"), broken(d -> pop!(d["run_controls"]["chain_seeds"])))
        @test any(
            contains("saved counts"),
            broken(d -> (d["run_controls"]["actual_saved_draws_per_chain"] = [4, 4]))
        )
        @test any(
            contains("without the capability"),
            broken(d -> filter!(c -> c != "draws:sigma2", d["engine"]["implemented_capabilities"]))
        )
        @test any(
            contains("accepted exceeds attempted"), broken(
                d -> push!(
                    d["proposal_counts"],
                    Dict(
                        "move" => "grow", "attempted" => 1, "accepted" => 2, "unavailable" => 0,
                        "invalid" => 0
                    )
                )
            )
        )
        @test any(
            contains("verified exactly when"),
            broken(d -> push!(d["matching"]["unresolved_fields"], "something"))
        )
        @test any(contains("wall unit"), broken(d -> (d["timings"][1]["wall"]["unit"] = "ms")))
        @test any(
            contains("axes are"),
            broken(d -> (sigma2(d)["data"]["axes"] = ["draw", "chain"]))
        )
        @test any(
            contains("must not carry draws"), broken(
                d -> begin
                    d["status"] = "engine_error"
                    d["errors"] = [Dict("code" => "x", "message" => "x", "phase" => "x", "details" => [])]
                end
            )
        )
        # A defect the schema does see.
        @test !isempty(broken(d -> delete!(d, "hardware")))
        @test !isempty(broken(d -> (d["model"]["noise_prior"]["scale"] = 0.0)))

        # Against the request that produced it: the same workload, rebuilt.
        workload = OR.prepare_workload(
            mktempdir(), M4Tiny.P2, "dbarts";
            kernel = "grow_prune_only", regime = "exact_target_equivalence", chains = 2,
            burn = 10, nsave = 5, thin = 1, seed_label = "2026112703", run_tag = "fixture",
            quantities = ["sigma2", "mean_function_probe", "variable_counts", "tree_size"]
        )
        against = OR.semantic_errors(record; workload = workload)
        # The stored record carries the hash of the adapter that wrote it; a
        # later edit of the adapter is the one difference allowed here.
        @test all(contains("adapter_sha256"), against)
        other = OR.prepare_workload(
            mktempdir(), M4Tiny.P2, "dbarts";
            kernel = "grow_prune_only", regime = "exact_target_equivalence", chains = 2,
            burn = 10, nsave = 5, thin = 1, seed_label = "2026112704", run_tag = "fixture",
            quantities = ["sigma2", "mean_function_probe", "variable_counts", "tree_size"]
        )
        @test any(contains("chain seeds differ"), OR.semantic_errors(record; workload = other))
        different_model = OR.prepare_workload(
            mktempdir(), merge(M4Tiny.P2, (k = 2.0,)),
            "dbarts"; kernel = "grow_prune_only", regime = "exact_target_equivalence",
            chains = 2, burn = 10, nsave = 5, thin = 1, seed_label = "2026112703",
            run_tag = "fixture",
            quantities = ["sigma2", "mean_function_probe", "variable_counts", "tree_size"]
        )
        mismatches = OR.semantic_errors(record; workload = different_model)
        @test any(contains("model fingerprint differs"), mismatches)
        @test any(contains("leaf variance differs"), mismatches)
    end
end
