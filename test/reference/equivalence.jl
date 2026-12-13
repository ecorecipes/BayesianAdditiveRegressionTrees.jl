# The statistical-equivalence runs of milestone M4, as declared in
# equivalence-manifest.json: one engine against the exact posterior of a tiny
# problem, or against the package under the tree-prior policy that states
# the engine's target.
#
# Included after tree_reference.jl, ensemble_reference.jl,
# grid_tree_reference.jl, m4_tiny_problems.jl, m4_exact_support.jl and
# oracle_runner.jl, by the reference suite (the manifest's short plans) and
# by run_equivalence.jl (its full plans). Nothing here decides a threshold:
# margins, run lengths, seeds and the screen all come from the manifest.

# The name of an engine's policy in `M4Tiny.POLICIES`.
m4_policy_name(engine::AbstractString) = Symbol(replace(engine, "-" => "_"))

# The problem a manifest entry names, with its declared hashes checked.
function m4_problem(entry::AbstractDict)
    id = entry["id"]
    declared = entry["data_sha256"]
    if entry["kind"] == "exact_truth"
        problem = id == "tiny_p1" ? M4Tiny.P1 : id == "tiny_p2" ? M4Tiny.P2 :
            error("unknown tiny problem $id")
        return (problem = problem, declared = declared)
    end
    dir = joinpath(dirname(dirname(OracleRunner.REFERENCE_DIR)), entry["source"])
    for name in ("X_train", "y_train", "X_test", "y_test")
        OracleRunner.sha256_file(joinpath(dir, name * ".tsv")) == declared[name] ||
            error("$name of $id does not have the SHA-256 the manifest declares")
    end
    names, X = OracleRunner.read_tsv(joinpath(dir, "X_train.tsv"))
    _, y = OracleRunner.read_tsv(joinpath(dir, "y_train.tsv"))
    _, Xtest = OracleRunner.read_tsv(joinpath(dir, "X_test.tsv"))
    _, ytest = OracleRunner.read_tsv(joinpath(dir, "y_test.tsv"))
    model = entry["model"]
    problem = (
        id = id, X = X, y = vec(y), probes = Xtest, Xtest = Xtest, ytest = vec(ytest),
        feature_names = names, ntrees = Int(model["ntrees"]), k = Float64(model["k"]),
        sigest = Float64(model["sigest"]), nu = Float64(model["nu"]),
        calibration_q = Float64(model["calibration_q"]), alpha = Float64(model["alpha"]),
        beta = Float64(model["beta"]),
    )
    return (problem = problem, declared = declared)
end

# The exact posterior means of the functionals of a tiny problem under the
# policy of `engine`, by the names `OracleRunner.functionals` gives them.
function m4_exact_values(problem, engine::AbstractString, lambda::Float64)
    exact = m4_tiny_exact(problem, m4_policy_name(engine), lambda)
    names = OracleRunner.feature_names(problem)
    values = Dict{String, Float64}(
        "sigma2" => exact.sigma2,
        "tree_size" => exact.leaves / problem.ntrees
    )
    for (i, value) in enumerate(exact.probe)
        values["f(probe:$(i))"] = value
    end
    for (j, value) in enumerate(exact.varcount)
        values["variable_count[$(names[j])]"] = value
    end
    return values
end

"""
    m4_run(entry, plan, policy; engine, kernel, regime, label, seed_label, outdir)

One declared run: the engine through its adapter and the package under the
engine's policy, with the same chains, burn-in, thinning and saved draws.
The record is validated, diagnostics are computed from its draws, and the
screen is applied: for a tiny problem the engine and the package each
against the exact posterior, and always the package against the engine.

Returns a `Dict` for the summary. Records are written under `outdir`. A
record that is not `ok`, or not valid, is reported as it is: no comparison
is made from it.
"""
function m4_run(
        entry::AbstractDict, plan::AbstractDict, policy::AbstractDict;
        engine::AbstractString, kernel::AbstractString, regime::AbstractString,
        label::AbstractString, seed_label::AbstractString, outdir::AbstractString
    )
    loaded = m4_problem(entry)
    problem = loaded.problem
    chains, burn = Int(plan["chains"]), Int(plan["burn"])
    thin, nsave = Int(plan["thin"]), Int(plan["nsave"])
    tag = join((entry["id"], engine, kernel, seed_label), "__")
    dir = joinpath(outdir, tag)
    workload = OracleRunner.prepare_workload(
        dir, problem, engine; kernel = kernel,
        regime = regime, chains = chains, burn = burn, nsave = nsave, thin = thin,
        seed_label = seed_label, quantities = String.(entry["quantities"])
    )
    for (name, key) in (("X_train", "X_train"), ("y_train", "y_train"))
        workload.hashes[key] == loaded.declared[name] ||
            error("$name of $(entry["id"]) is not the data the manifest declares")
    end
    haskey(loaded.declared, "X_probe") && workload.hashes["X_probe"] != loaded.declared["X_probe"] &&
        error("the probes of $(entry["id"]) are not the ones the manifest declares")

    result = OracleRunner.run_adapter(workload)
    record = result.record
    errors = OracleRunner.validate_record(record; workload = workload)
    summary = Dict{String, Any}(
        "workload" => entry["id"], "engine" => engine,
        "kernel" => kernel, "regime" => regime, "label" => label, "seed_label" => seed_label,
        "plan" => Dict("chains" => chains, "burn" => burn, "thin" => thin, "nsave" => nsave),
        "status" => record["status"], "validation_errors" => errors,
        "engine_version" => record["engine"]["version"],
        "adapter_sha256" => record["engine"]["adapter_sha256"],
        "model_fingerprint_sha256" => workload.realized.fingerprint,
        "record" => relpath(result.path, outdir), "comparisons" => Any[]
    )
    if record["status"] != "ok" || !isempty(errors)
        summary["errors"] = record["errors"]
        summary["verdict"] = record["status"] == "ok" ? "invalid_record" : record["status"]
        return summary
    end
    summary["matching"] = record["matching"]
    names = OracleRunner.feature_names(problem)
    margins = plan["margins"]
    engine_series = OracleRunner.functionals(record; feature_names = names)
    summary["engine_diagnostics"] = OracleRunner.diagnostic_entries(engine_series, policy)

    julia = OracleRunner.julia_draws(
        problem, engine; chains = chains, burn = burn,
        nsave = nsave, thin = thin, seed = parse(Int, seed_label)
    )
    julia_series = OracleRunner.functionals(julia.draws; feature_names = names)
    wanted = Set(first.(engine_series))
    julia_series = [pair for pair in julia_series if first(pair) in wanted]
    julia.fit.model_fingerprint == workload.realized.fingerprint ||
        error("the package was not fitted to the model the adapter was given")
    summary["julia"] = Dict{String, Any}(
        "transition_fingerprint_sha256" => julia.fit.transition_fingerprint,
        "seed" => string(julia.fit.transition.seed),
        # A move never attempted has no rate (NaN); JSON gets null.
        "acceptance" => Dict(
            String(k) => OracleRunner._json_number.(v)
                for (k, v) in pairs(acceptance_rates(julia.fit))
        ),
        "diagnostics" => OracleRunner.diagnostic_entries(julia_series, policy)
    )

    comparisons = summary["comparisons"]
    if entry["kind"] == "exact_truth"
        exact = m4_exact_values(problem, engine, workload.realized.model.lambda)
        push!(
            comparisons, OracleRunner.compare(
                engine_series, exact, margins, policy;
                label_a = engine, label_b = "exact"
            )
        )
        push!(
            comparisons, OracleRunner.compare(
                julia_series, exact, margins, policy;
                label_a = "julia", label_b = "exact"
            )
        )
    end
    push!(
        comparisons, OracleRunner.compare(
            julia_series, engine_series, margins, policy;
            label_a = "julia", label_b = engine
        )
    )
    verdicts = [comparison["verdict"] for comparison in comparisons]
    summary["verdict"] = "fail" in verdicts ? "fail" :
        all(==("pass"), verdicts) ? "pass" : "inconclusive"
    return summary
end

# The worst screen statistic `abs(delta) / (z * se + margin)` of a
# comparison and the functional it belongs to; at most one for a pass.
function m4_worst(comparison::AbstractDict)
    rows = [row for row in comparison["functionals"] if row["statistic"] !== nothing]
    isempty(rows) && return (statistic = NaN, functional = "")
    row = rows[argmax([r["statistic"] for r in rows])]
    return (statistic = row["statistic"], functional = row["functional"])
end
