# Regenerate the stored adapter records of test/fixtures/oracle-records/,
# which test/test_oracle_support.jl validates without any engine. Needs the
# three engines (test/reference/setup.sh). Run from the repository root:
#
#     julia +1.13 --project=test/reference/runner test/reference/make_fixture_records.jl
#
# The records are tiny_p2 with two chains of five draws: enough to exercise
# the schema and the semantic checks, and nothing more.

const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "parity_support.jl"))
include(joinpath(_TESTDIR, "m4_tiny_problems.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))

let target = joinpath(_TESTDIR, "fixtures", "oracle-records")
    mkpath(target)
    quantities = ["sigma2", "mean_function_probe", "variable_counts", "tree_size"]
    cases = (
        ("dbarts", "grow_prune_only", "exact_target_equivalence", "dbarts__ok.json"),
        ("bart-r", "grow_prune_only", "exact_predictive", "bart-r__ok.json"),
        ("bayestree", "engine_default", "exact_predictive", "bayestree__ok.json"),
        (
            "bayestree", "engine_default", "exact_target_equivalence",
            "bayestree__model_mismatch.json",
        ),
    )
    for (engine, kernel, regime, name) in cases
        workload = OracleRunner.prepare_workload(
            mktempdir(), M4Tiny.P2, engine;
            kernel = kernel, regime = regime, chains = 2, burn = 10, nsave = 5, thin = 1,
            seed_label = "2026112703", run_tag = "fixture", quantities = quantities
        )
        result = OracleRunner.run_adapter(workload)
        errors = OracleRunner.validate_record(result.record; workload = workload)
        isempty(errors) || error("$name is not a valid record: $errors")
        cp(result.path, joinpath(target, name); force = true)
        println(name, ": ", result.record["status"])
    end
end
