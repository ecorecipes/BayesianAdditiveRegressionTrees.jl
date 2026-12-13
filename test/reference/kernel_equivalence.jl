# The kernel-stationary comparisons of equivalence-manifest.json (section
# `kernel_stationary`): each classic engine, run black-box through its
# adapter, against the exact stationary law of the structure kernel its
# approved addendum specifies, and against the stated target of its approved
# page as a control. Everything is at a nearly fixed noise variance on
# one-tree versions of the tiny problems; see engine_kernels.jl.
#
# Included after oracle_runner.jl, equivalence.jl and engine_kernels.jl, by
# the reference suite (short plan, test_engine_kernels.jl) and by
# run_equivalence.jl (`--suite kernels`, full plan). Thresholds, run lengths,
# seeds and expectations all come from the manifest.

m4k_section() = OracleRunner.manifest()["kernel_stationary"]

# The problem of a kernel workload: the base tiny problem with the declared
# model changes, its data checked against the declared hashes by the caller.
function m4k_problem(workload::AbstractDict)
    base = workload["base"] == "tiny_p1" ? M4Tiny.P1 :
        workload["base"] == "tiny_p2" ? M4Tiny.P2 : error("unknown base $(workload["base"])")
    model = workload["model"]
    return merge(
        base, (
            id = workload["id"], ntrees = Int(model["ntrees"]),
            nu = Float64(model["nu"]),
        )
    )
end

# The specified kernel of a run as the arguments of `EngineKernels.engine_kernel`.
function m4k_kernel(run::AbstractDict)
    spec = run["specified_kernel"]
    kind = spec["kind"]
    kind == "wbart_kappa" && return (name = :wbart, probabilities = (0.5, 0.4, 0.1))
    kind == "grow_prune" && return (name = :grow_prune, probabilities = (0.5, 0.4, 0.1))
    if kind == "mixture"
        p = spec["probabilities"]
        return (
            name = :mixture,
            probabilities = (Float64(p["grow_prune"]), Float64(p["change"]), Float64(p["swap"])),
        )
    end
    error("unknown specified kernel $kind")
end

"""
    m4k_exact(problem, engine, run; lambda, tau2) -> NamedTuple

The exact values of the functionals under the stationary law of the run's
specified kernel and under the stated target, both at noise variance
`lambda` (transformed scale), with the chain checks and the noise-variance
validation of the manifest.
"""
function m4k_exact(
        problem, engine::AbstractString, run::AbstractDict; lambda::Real,
        tau2::Real
    )
    policy = m4_policy_name(engine)
    kernel = m4k_kernel(run)
    names = OracleRunner.feature_names(problem)
    st = EngineKernels.setup(problem, policy; v = lambda, tau2 = tau2)
    P = EngineKernels.engine_kernel(st, kernel.name; probabilities = kernel.probabilities)
    chain = EngineKernels.stationary(P)
    target = EngineKernels.stated_target(st)
    averaged = EngineKernels.noise_averaged(
        problem, policy, kernel.name; lambda = lambda,
        nu = problem.nu, tau2 = tau2, probabilities = kernel.probabilities,
        feature_names = names
    )
    return (
        kernel = EngineKernels.functional_values(
            st, chain.law; nu = problem.nu,
            feature_names = names
        ),
        stated = EngineKernels.functional_values(
            st, target; nu = problem.nu,
            feature_names = names
        ),
        states = length(st.trees), irreducible = chain.irreducible, aperiodic = chain.aperiodic,
        residual = chain.residual, slem = chain.slem,
        stated_is_stationary = maximum(abs.(P' * target .- target)) < 1.0e-10,
        reversible = EngineKernels.balance_violation(P, chain.law) < 1.0e-8,
        noise_difference = averaged.difference,
    )
end

# The runs a plan declares, as (workload entry, run entry) pairs.
function m4k_runs(section::AbstractDict, plan::AbstractDict)
    workloads = Dict(w["id"] => w for w in section["workloads"])
    runs = Dict(r["id"] => r for r in section["runs"])
    plan["runs"] == "all" &&
        return [(workloads[w["id"]], r) for w in section["workloads"] for r in section["runs"]]
    return [(workloads[pair[1]], runs[pair[2]]) for pair in plan["runs"]]
end

"""
    m4k_run(section, workload, run, plan, policy; seed_label, outdir) -> Dict

One declared kernel comparison: the engine through its adapter, its record
validated, then the screen against the exact stationary law of the
specified kernel and against the stated target. A record that is not `ok`
or not valid is reported as it is, with no comparison; a run whose
noise-variance validation fails is `not_comparable`.
"""
function m4k_run(
        section::AbstractDict, workload::AbstractDict, run::AbstractDict,
        plan::AbstractDict, policy::AbstractDict; seed_label::AbstractString,
        outdir::AbstractString
    )
    problem = m4k_problem(workload)
    engine = run["engine"]
    chains, burn = Int(plan["chains"]), Int(plan["burn"])
    thin, nsave = Int(plan["thin"]), Int(plan["nsave"])
    dir = joinpath(outdir, join((workload["id"], run["id"], seed_label), "__"))
    prepared = OracleRunner.prepare_workload(
        dir, problem, engine; kernel = run["kernel"],
        regime = run["regime"], chains = chains, burn = burn, nsave = nsave, thin = thin,
        seed_label = seed_label, quantities = String.(section["quantities"])
    )
    for name in ("X_train", "y_train", "X_probe")
        prepared.hashes[name] == workload["data_sha256"][name] ||
            error("$name of $(workload["id"]) is not the data the manifest declares")
    end
    model = prepared.realized.model
    exact = m4k_exact(
        problem, engine, run; lambda = model.lambda,
        tau2 = BayesianAdditiveRegressionTrees._leaf_variance(model)
    )
    summary = Dict{String, Any}(
        "workload" => workload["id"], "run" => run["id"],
        "engine" => engine, "kernel" => run["kernel"], "regime" => run["regime"],
        "label" => run["label"], "seed_label" => seed_label,
        "plan" => Dict("chains" => chains, "burn" => burn, "thin" => thin, "nsave" => nsave),
        "specified_kernel" => run["specified_kernel"],
        "exact" => Dict(
            "specified_kernel" => exact.kernel, "stated_target" => exact.stated,
            "states" => exact.states, "irreducible" => exact.irreducible,
            "aperiodic" => exact.aperiodic, "stationarity_residual" => exact.residual,
            "second_eigenvalue_modulus" => exact.slem,
            "stated_target_is_stationary" => exact.stated_is_stationary,
            "kernel_reversible" => exact.reversible,
            "noise_variance_validation" => exact.noise_difference
        ),
        "expected" => Dict(k => v[workload["id"]] for (k, v) in run["expected"]),
        "comparisons" => Any[]
    )
    result = OracleRunner.run_adapter(prepared)
    record = result.record
    errors = OracleRunner.validate_record(record; workload = prepared)
    summary["status"] = record["status"]
    summary["validation_errors"] = errors
    summary["engine_version"] = record["engine"]["version"]
    summary["adapter_sha256"] = record["engine"]["adapter_sha256"]
    summary["record"] = relpath(result.path, outdir)
    if record["status"] != "ok" || !isempty(errors)
        summary["errors"] = record["errors"]
        summary["verdict"] = record["status"] == "ok" ? "invalid_record" : record["status"]
        return summary
    end
    summary["matching"] = record["matching"]
    names = OracleRunner.feature_names(problem)
    series = OracleRunner.functionals(record; feature_names = names)
    summary["engine_diagnostics"] = OracleRunner.diagnostic_entries(series, policy)
    if !(exact.irreducible && exact.aperiodic && exact.noise_difference <= 0.001)
        summary["verdict"] = "not_comparable"
        return summary
    end
    margins = plan["margins"]
    for (label, values) in (("specified_kernel", exact.kernel), ("stated_target", exact.stated))
        comparison = OracleRunner.compare(
            series, values, margins, policy;
            label_a = engine, label_b = label
        )
        comparison["expected"] = summary["expected"][label]
        push!(summary["comparisons"], comparison)
    end
    summary["verdict"] = Dict(c["b"] => c["verdict"] for c in summary["comparisons"])
    summary["as_predicted"] = all(c["verdict"] == c["expected"] for c in summary["comparisons"])
    return summary
end

"""
    m4k_main(plan_name; outdir, jobs, tag)

Every run the plan `plan_name` of the section declares, `jobs` engine
processes at a time; writes `summary-kernels-<plan>[-<tag>].json` to
`outdir` and the records to `outdir/records/kernels/`.
"""
function m4k_main(
        plan_name::AbstractString; outdir::AbstractString, jobs::Int = 3,
        tag::AbstractString = "", only_engines::AbstractString = ""
    )
    manifest = OracleRunner.manifest()
    section = manifest["kernel_stationary"]
    policy = manifest["policy"]
    plan = section[plan_name]
    records = joinpath(outdir, "records", "kernels")
    mkpath(records)
    available = OracleRunner.available_engines()
    println("engines at their pinned release: ", available)
    pairs = [
        (w, r, s) for (w, r) in m4k_runs(section, plan) for s in plan["seed_labels"]
            if isempty(only_engines) || r["engine"] in split(only_engines, ',')
    ]
    summaries = Vector{Any}(undef, length(pairs))
    asyncmap(eachindex(pairs); ntasks = jobs) do index
        workload, run, seed_label = pairs[index]
        name = join((workload["id"], run["id"], seed_label), " ")
        if !(run["engine"] in available)
            summaries[index] = Dict{String, Any}(
                "workload" => workload["id"], "run" => run["id"],
                "engine" => run["engine"], "seed_label" => seed_label, "status" => "not_run",
                "verdict" => "not_run",
                "reason" => "the engine is not installed at its pinned release"
            )
            return nothing
        end
        started = time()
        summary = m4k_run(
            section, workload, run, plan, policy; seed_label = seed_label,
            outdir = records
        )
        summaries[index] = summary
        println(
            rpad(name, 56), " -> ", summary["verdict"], "  (",
            round(Int, time() - started), " s)"
        )
        return nothing
    end
    summary = Dict{String, Any}(
        "section" => "kernel_stationary", "plan" => plan_name,
        "written_at" => string(Dates.now(Dates.UTC)) * "Z",
        "manifest_sha256" => OracleRunner.sha256_file(OracleRunner.MANIFEST_PATH),
        "policy" => policy, "julia_version" => string(VERSION),
        "platform" => string(Sys.MACHINE), "engine_versions" => OracleRunner.engine_versions(),
        "runs" => summaries
    )
    path = joinpath(
        outdir, isempty(tag) ? "summary-kernels-$(plan_name).json" :
            "summary-kernels-$(plan_name)-$(tag).json"
    )
    write(path, JSON.json(summary, 1))
    println("summary written to ", path)
    return summary
end
