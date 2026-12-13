# Reference suite (layer T6): the black-box adapters for dbarts, BART `wbart`
# and BayesTree, and the short plans of equivalence-manifest.json.
#
# It needs the three engines at their pinned releases
# (test/reference/setup.sh). Without them the suite is skipped, or, with
# BART_REQUIRE_REFERENCE=true, fails. What runs here:
#
# 1. capability declarations;
# 2. structured rejections: an adapter given a request it cannot honour
#    answers with a status and no draws, never with substituted defaults;
# 3. a smoke run of each adapter on the Friedman workload: the record
#    validates against the benchmark kit's schema and the semantic checks;
# 4. the reduced equivalence check: each engine and the package, under the
#    tree-prior policy that states the engine's target, against the exact
#    posterior of the two tiny problems, with the manifest's short plan.
#
# The thresholds are the manifest's: the screen
# `abs(delta) <= 4 * sqrt(mcse_a^2 + mcse_b^2) + margin`, a combined standard
# error of at most a quarter of the margin, rank-normalized split R-hat at
# most 1.01 and bulk and tail effective sample size at least 400. The full
# plans (long chains, the Friedman comparison) are run by
# test/reference/run_equivalence.jl, outside `Pkg.test()`; this suite makes
# no equivalence claim for the Friedman workload.
#
# For dbarts restricted to grow and prune moves the target is matched and a
# pass is asserted. The other three runs are not matched targets, and their
# adapters say so (`target_match = "unverified"`):
#
# - BayesTree, and dbarts with its default mixture: the specifications do not
#   establish that the change and swap moves leave the stated target
#   invariant, and on tiny_p2 the draws fail the screen against the exact
#   posterior;
# - `wbart`: its draws fail the screen against the exact posterior of tiny_p1
#   under the target its specification states.
#
# Those failures are recorded divergences of an engine from a stated target
# (the parity design notes), not defects of the package: the package under the same
# policy passes against the same exact posterior in every run. The suite
# asserts that each is still seen, so that a change in an engine pin, in an
# adapter or in a policy cannot go unnoticed. A comparison that is neither a
# matched pass nor a recorded divergence is computed and printed only.

# Rewrite one setting of a prepared workload, to build a request the adapter
# must refuse.
function m4_tamper!(workload, changes::Pair{String, String}...)
    path = joinpath(workload.dir, "settings.tsv")
    replaced = Dict(changes)
    lines = map(readlines(path)) do line
        key = first(split(line, '\t'))
        haskey(replaced, key) ? key * "\t" * replaced[key] : line
    end
    write(path, join(lines, '\n') * "\n")
    return workload
end

function m4_reference_output()
    dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
    isempty(dir) && return mktempdir()
    mkpath(dir)
    return dir
end

@testset "Classic engine oracles (reference)" begin
    engines = sort!(collect(keys(OracleRunner.ENGINES)))
    available = OracleRunner.available_engines()
    absent = setdiff(engines, available)
    if !isempty(absent) && REFERENCE_MODE.required
        error(
            "BART_REQUIRE_REFERENCE=true but these engines are not installed at their " *
                "pinned release: " * join(absent, ", ") * "; found " *
                repr(OracleRunner.engine_versions())
        )
    end
    if isempty(available)
        @info "Classic engine oracles: no engine is installed at its pinned release; skipped" versions = OracleRunner.engine_versions()
        @test_skip "classic engines not installed"
    else
        isempty(absent) || @info "Classic engine oracles: some engines are absent and skipped" absent
        manifest = OracleRunner.manifest()
        policy = manifest["policy"]
        schema = OracleRunner.output_schema()
        entries = Dict(entry["id"] => entry for entry in manifest["workloads"])
        outdir = m4_reference_output()
        summaries = Any[]

        @testset "capabilities" begin
            for engine in available
                declared = OracleRunner.adapter_capabilities(engine)
                @test declared["id"] == engine
                @test declared["version"] == OracleRunner.ENGINES[engine].pinned
                @test declared["adapter_status"] == "implemented"
                @test declared["adapter_sha256"] == OracleRunner.sha256_file(
                    joinpath(OracleRunner.ADAPTER_DIR, OracleRunner.ENGINES[engine].adapter)
                )
                capabilities = declared["implemented_capabilities"]
                @test "likelihood:gaussian_identity" in capabilities
                for quantity in OracleRunner.QUANTITIES
                    @test "draws:$quantity" in capabilities
                end
                for kernel in OracleRunner.ENGINES[engine].kernels
                    @test any(startswith("kernel:$kernel"), capabilities)
                end
            end
        end

        @testset "structured rejections" begin
            tiny = (chains = 1, burn = 10, nsave = 5, thin = 1, seed_label = "2026112703")
            function rejected(engine, problem, kernel, regime, changes...)
                workload = OracleRunner.prepare_workload(
                    mktempdir(), problem, engine;
                    kernel = kernel, regime = regime, tiny...
                )
                m4_tamper!(workload, changes...)
                record = OracleRunner.run_adapter(workload).record
                # A rejection is a valid record with no draws.
                @test isempty(OracleRunner.validate_record(record; schema = schema))
                @test isempty(record["draws"]) && !isempty(record["errors"])
                return record["status"], record["errors"][1]["code"]
            end
            native_kernel(engine) = first(OracleRunner.ENGINES[engine].kernels)
            native_regime(engine) = manifest["engines"][engine]["regime"]
            for engine in available
                kernel, regime = native_kernel(engine), native_regime(engine)
                other = first(e for e in engines if e != engine)
                profile = OracleRunner.ENGINES[other].target_profile
                # Another engine's target.
                @test rejected(
                    engine, M4Tiny.P2, kernel, regime,
                    "target_profile" => profile
                ) == ("model_mismatch", "target_profile")
                # The package's default tree prior.
                @test rejected(
                    engine, M4Tiny.P2, kernel, regime,
                    "constraint_policy" => "local_legal_rule_prior"
                ) ==
                    ("model_mismatch", "target_profile")
                @test rejected(
                    engine, M4Tiny.P2, kernel, regime,
                    "min_leaf_n" => "3"
                ) == ("model_mismatch", "support")
                @test rejected(
                    engine, M4Tiny.P2, kernel, regime,
                    "likelihood" => "probit_bernoulli"
                ) ==
                    ("unsupported_configuration", "unsupported_setting")
                @test rejected(engine, M4Tiny.P2, kernel, regime, "max_depth" => "3") ==
                    ("unsupported_configuration", "unsupported_setting")
                @test rejected(
                    engine, M4Tiny.P2, kernel, regime,
                    "requested_quantities" => "sigma2,outcome_test"
                ) ==
                    ("unsupported_configuration", "unsupported_quantity")
                @test rejected(engine, M4Tiny.P2, kernel, regime, "kernel" => "particle_gibbs") ==
                    ("unsupported_configuration", "kernel")
                @test rejected(
                    engine, M4Tiny.P2, kernel, regime,
                    "x_train_sha256" => "0"^64
                ) == ("input_error", "hash_mismatch")
                @test rejected(engine, M4Tiny.P2, kernel, regime, "chain_seeds" => "1,2") ==
                    ("input_error", "chain_seeds")
            end
            if "dbarts" in available
                # Scales the engine would not realize from k and sigest.
                @test rejected(
                    "dbarts", M4Tiny.P2, "grow_prune_only", "exact_target_equivalence",
                    "lambda_transformed" => "0.5"
                ) == ("model_mismatch", "noise_prior")
                @test rejected(
                    "dbarts", M4Tiny.P2, "grow_prune_only", "exact_target_equivalence",
                    "leaf_variance_transformed" => "0.5"
                ) == ("model_mismatch", "leaf_variance")
                @test rejected(
                    "dbarts", M4Tiny.P2, "grow_prune_only", "exact_target_equivalence",
                    "response_scale" => "1.0"
                ) == ("model_mismatch", "response_transform")
                # The default mixture is not offered as a verified target.
                @test rejected(
                    "dbarts", M4Tiny.P2, "engine_default",
                    "exact_target_equivalence"
                ) == ("model_mismatch", "kernel_target")
                @test rejected(
                    "dbarts", M4Tiny.P2, "grow_prune_only", "exact_target_equivalence",
                    "burnin_sweeps" => "10", "thin_sweeps" => "3"
                ) ==
                    ("unsupported_configuration", "schedule")
            end
            if "bart-r" in available
                # The target is not offered as verified.
                @test rejected(
                    "bart-r", M4Tiny.P2, "grow_prune_only",
                    "exact_target_equivalence"
                ) == ("model_mismatch", "target_unverified")
                # A probe on a cutpoint: the engine would send it right.
                on_cutpoint = merge(M4Tiny.P1, (probes = reshape([-1.0, 1.5, 2.9], 3, 1),))
                @test rejected(
                    "bart-r", on_cutpoint, "grow_prune_only",
                    "exact_predictive"
                ) == ("model_mismatch", "routing")
            end
            if "bayestree" in available
                @test rejected(
                    "bayestree", M4Tiny.P2, "engine_default",
                    "exact_target_equivalence"
                ) == ("model_mismatch", "kernel_target")
                @test rejected(
                    "bayestree", M4Tiny.P2, "engine_default", "exact_predictive",
                    "nu" => "3.5"
                ) == ("model_mismatch", "noise_prior")
            end
        end

        @testset "smoke: Friedman workload, record validation" begin
            entry = entries["friedman1_n200_p10"]
            plan = entry["smoke"]
            problem = m4_problem(entry).problem
            for engine in available
                declared = manifest["engines"][engine]
                workload = OracleRunner.prepare_workload(
                    joinpath(outdir, "smoke__" * engine), problem, engine;
                    kernel = declared["kernel"], regime = declared["regime"],
                    chains = plan["chains"], burn = plan["burn"], nsave = plan["nsave"],
                    thin = plan["thin"], seed_label = first(plan["seed_labels"]),
                    quantities = String.(entry["quantities"]), run_tag = "smoke"
                )
                # The files written are the declared data.
                @test workload.hashes["X_train"] == entry["data_sha256"]["X_train"]
                @test workload.hashes["y_train"] == entry["data_sha256"]["y_train"]
                record = OracleRunner.run_adapter(workload).record
                @test record["status"] == "ok"
                errors = OracleRunner.validate_record(record; workload = workload, schema = schema)
                @test isempty(errors)
                isempty(errors) || foreach(e -> println(stderr, "  ", engine, ": ", e), errors)
                record["status"] == "ok" || continue
                @test record["engine"]["version"] == OracleRunner.ENGINES[engine].pinned
                @test size(OracleRunner.draws_array(record, "sigma2")) ==
                    (plan["chains"], plan["nsave"])
                @test size(OracleRunner.draws_array(record, "mean_function_probe")) ==
                    (plan["chains"], plan["nsave"], 10)
                @test size(OracleRunner.draws_array(record, "variable_counts")) ==
                    (plan["chains"], plan["nsave"], 10)
                # Tree size is derived from the counts: leaves = splits + trees.
                counts = OracleRunner.draws_array(record, "variable_counts")
                @test OracleRunner.draws_array(record, "tree_size") ≈
                    dropdims(sum(counts; dims = 3); dims = 3) ./ problem.ntrees .+ 1
                # Chains are separate and differ.
                sigma2 = OracleRunner.draws_array(record, "sigma2")
                @test sigma2[1, :] != sigma2[2, :]
                verified = engine == "dbarts"
                @test (record["matching"]["target_match"] == "verified") == verified
                @test record["regime"] == declared["regime"]
                # The same request gives the same draws: the seeds are honoured.
                again = OracleRunner.run_adapter(workload).record
                @test OracleRunner.draws_array(again, "sigma2") == sigma2
            end
        end

        @testset "reduced equivalence: tiny problems, short plan" begin
            # (workload, engine, kernel) => the verdict of the engine against
            # the exact posterior that the suite asserts.
            expected = Dict(
                ("tiny_p1", "dbarts", "grow_prune_only") => "pass",
                ("tiny_p2", "dbarts", "grow_prune_only") => "pass",
                # Recorded divergences.
                ("tiny_p1", "bart-r", "grow_prune_only") => "fail",
                ("tiny_p2", "bayestree", "engine_default") => "fail",
                ("tiny_p2", "dbarts", "engine_default") => "fail"
            )
            runs = Any[]
            for engine in available
                declared = manifest["engines"][engine]
                push!(
                    runs, (
                        engine = engine, kernel = declared["kernel"],
                        regime = declared["regime"], label = declared["label"],
                    )
                )
            end
            for secondary in manifest["secondary"]
                secondary["engine"] in available || continue
                push!(
                    runs, (
                        engine = secondary["engine"], kernel = secondary["kernel"],
                        regime = secondary["regime"], label = secondary["label"],
                    )
                )
            end
            for id in ("tiny_p1", "tiny_p2"), run in runs
                entry = entries[id]
                plan = entry["short"]
                @testset "$id, $(run.engine), $(run.kernel)" begin
                    summary = m4_run(
                        entry, plan, policy; engine = run.engine,
                        kernel = run.kernel, regime = run.regime, label = run.label,
                        seed_label = first(plan["seed_labels"]), outdir = outdir
                    )
                    push!(summaries, summary)
                    @test summary["status"] == "ok"
                    @test isempty(summary["validation_errors"])
                    summary["status"] == "ok" || continue
                    by_pair = Dict((c["a"], c["b"]) => c for c in summary["comparisons"])
                    engine_exact = by_pair[(run.engine, "exact")]
                    julia_exact = by_pair[("julia", "exact")]
                    julia_engine = by_pair[("julia", run.engine)]
                    if REFERENCE_MODE.progress
                        for comparison in (engine_exact, julia_exact, julia_engine)
                            worst = m4_worst(comparison)
                            println(
                                stderr, "  ", id, " ", run.engine, "/", run.kernel, ": ",
                                comparison["a"], " vs ", comparison["b"], " -> ",
                                comparison["verdict"], " (worst statistic ",
                                round(worst.statistic; digits = 3), " at ", worst.functional, ")"
                            )
                        end
                    end
                    # The package under the engine's policy reproduces the
                    # exact posterior whatever the engine does.
                    @test julia_exact["verdict"] == "pass"
                    matched = run.engine == "dbarts" && run.kernel == "grow_prune_only"
                    @test (summary["matching"]["target_match"] == "verified") == matched
                    verdict = get(expected, (id, run.engine, run.kernel), nothing)
                    if verdict !== nothing
                        @test engine_exact["verdict"] == verdict
                    else
                        @test engine_exact["verdict"] in ("pass", "fail", "inconclusive")
                    end
                    # Two Monte Carlo sides: the matched engine and the
                    # package agree with each other as well.
                    matched && @test julia_engine["verdict"] == "pass"
                end
            end
        end

        write(
            joinpath(outdir, "summary-short.json"), JSON.json(
                Dict(
                    "manifest_sha256" => OracleRunner.sha256_file(OracleRunner.MANIFEST_PATH),
                    "plan" => "short", "engine_versions" => OracleRunner.engine_versions(),
                    "julia_version" => string(VERSION), "platform" => string(Sys.MACHINE),
                    "runs" => summaries
                ), 1
            )
        )
        REFERENCE_MODE.progress && println(stderr, "  oracle records written to ", outdir)
    end
end

# The engines against the kernels their approved addenda specify (manifest
# section kernel_stationary, short plan); see test_engine_kernels.jl.
include(joinpath(@__DIR__, "engine_kernels.jl"))
include(joinpath(@__DIR__, "kernel_equivalence.jl"))
include(joinpath(@__DIR__, "test_engine_kernels.jl"))
