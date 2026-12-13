# The separate screen of the SoftBart learned tree prior
# (test/reference/softbart-tree-prior-manifest.json): sb_tree_prior under a
# new seed label, one process per chain on each side, every chain under the
# declared per-chain wall-time budget. Long chains; run outside `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=test/reference/runner \
#         test/reference/run_softbart_tree_prior_screen.jl run
#     julia +1.13 --project=test/reference/runner \
#         test/reference/run_softbart_tree_prior_screen.jl assemble
#
# Commands:
#     run          the package's chains (one Julia process and one BLAS
#                  thread each) and the engine's chains (one R process each),
#                  at most --package-slots and --engine-slots at a time,
#                  every chain stopped at the budget; writes run.json
#     assemble     writes results/summary-softbart-tree-prior-screen.json
#                  (plan screen) or DIR/summary.json (other plans) from run.json
#     chain C      (internal) package chain C
#
# Options:
#     --plan NAME          the manifest's plan (default screen; smoke for the
#                          plumbing check)
#     --budget SECONDS     per-chain wall-time budget (default the plan's)
#     --package-slots K    package processes at a time (default the manifest's 2)
#     --engine-slots K     R processes at a time (default the manifest's 3)
#     --dir DIR            working directory (default
#                          test/reference/results/records/softbart-tree-prior/<plan>)
#
# The verdict rule is the manifest's: a chain not completed on either side
# makes the screen inconclusive; nothing is compared from the completed
# chains, whose functionals are reported as observations. The data
# generator, both sides' settings and the screen are those of
# softbart_addendum1_equivalence.jl, applied to this manifest's entry.

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using LinearAlgebra
using SHA

include(joinpath(dirname(@__DIR__), "parity_support.jl"))
include(joinpath(@__DIR__, "oracle_runner.jl"))
include(joinpath(@__DIR__, "softbart_addendum1_equivalence.jl"))

const M = SoftAddendum1Equivalence
const B = BayesianAdditiveRegressionTrees
const MANIFEST = joinpath(@__DIR__, "softbart-tree-prior-manifest.json")
const WORKLOAD = "sb_tree_prior"
const RESULTS = joinpath(@__DIR__, "results")

manifest() = JSON.parsefile(MANIFEST)
entry_of(manifest) = only(e for e in manifest["workloads"] if e["id"] == WORKLOAD)
plan_of(manifest, entry, name) =
    merge(manifest[name], get(get(entry, "plans", Dict()), name, Dict()))
seed_of(manifest, name) = parse(Int, only(manifest[name]["seed_labels"]))

# ─── One package chain (a process of its own) ───────────────────────────────

# Columns of a package chain's file: raw probe values, sigma, the forest's
# number of leaves, the variable counts, alpha and beta.
function package_chain(c::Int, planname::String, dir::String)
    BLAS.set_num_threads(1)
    manifest = Main.manifest()
    entry = entry_of(manifest)
    plan = plan_of(manifest, entry, planname)
    seed_label = seed_of(manifest, planname)
    data = M.workload(entry)
    m = data.model
    nburn, nthin, nsave = Int(plan["burn"]), Int(plan["thin"]), Int(plan["nsave"])
    T = Int(m["ntrees"])
    P = size(data.X, 2)
    nq = size(data.probes, 1)
    ys = M.engine_scaled(data.y)
    t0 = time()
    # The settings of run_package's bart_soft call for this workload; chain c
    # of bart_soft(...; seed = seed_label, nchains) is the stream of
    # SoftSampler(...; seed = seed_label, chain = c, sparse_start = nburn ÷ 2 + 1).
    s = SoftSampler(
        data.X, ys; ntrees = T, alpha = Float64(m["gamma"]),
        beta = Float64(m["beta"]), width = Float64(m["width"]),
        bandwidth_rate = Float64(m["tau_rate"]), update_bandwidth = m["update_tau"],
        sparse = true, sigma_hat = M.sigma_hat(data), sigma_mu = Float64(m["sigma_mu"]),
        predictors = :identity, standardize = false, weights = nothing,
        temperature = Float64(m["temperature"]), update_alpha = m["update_gamma"],
        update_beta = m["update_beta"], update_bandwidth_rate = m["update_tau_mean"],
        update_sigma_mu = true, proposal_max_leaves = 256, seed = seed_label, chain = c,
        sparse_start = nburn ÷ 2 + 1
    )
    out = Matrix{Float64}(undef, nsave, nq + 4 + P)
    progress = joinpath(dir, "package_progress_$c.txt")
    total = nburn + nthin * nsave
    maxleaves = 0
    for it in 1:total
        sample!(s, 1)
        if it % 1000 == 0 || it == total
            leaves = sum(B._soft_nleaves(t) for t in s.state.trees)
            maxleaves = max(maxleaves, leaves)
            open(progress, "w") do io
                println(
                    io, it, '\t', round(time() - t0; digits = 1), '\t', leaves, '\t',
                    s.state.alpha, '\t', s.state.beta, '\t',
                    sum(values(proposal_cap_events(s)); init = 0)
                )
            end
        end
        if it > nburn && (it - nburn) % nthin == 0
            d = (it - nburn) ÷ nthin
            out[d, 1:nq] = predict(s, data.probes)
            out[d, nq + 1] = B.sigma(s)
            counts = zeros(Int, P)
            leaves = 0
            for t in s.state.trees
                for b in B._soft_branches(t)
                    counts[t.var[b]] += 1
                end
                leaves += B._soft_nleaves(t)
            end
            maxleaves = max(maxleaves, leaves)
            out[d, nq + 2] = leaves
            out[d, (nq + 3):(nq + 2 + P)] = counts
            out[d, nq + 3 + P] = s.state.alpha
            out[d, nq + 4 + P] = s.state.beta
        end
    end
    header = vcat(
        ["probe_$q" for q in 1:nq], ["sigma", "nleaves"], ["count_$j" for j in 1:P],
        ["alpha", "beta"]
    )
    open(joinpath(dir, "package_draws_$c.tsv"), "w") do io
        println(io, join(header, '\t'))
        for row in eachrow(out)
            println(io, join((repr(x) for x in row), '\t'))
        end
    end
    open(joinpath(dir, "package_chain_$c.json"), "w") do io
        JSON.print(
            io, Dict(
                "chain" => c, "seconds" => round(time() - t0; digits = 1),
                "iterations" => total, "max_forest_leaves_observed" => maxleaves,
                "min_beta_saved" => minimum(out[:, nq + 4 + P]),
                "proposal_cap_events" => Dict(String(k) => v for (k, v) in proposal_cap_events(s)),
                "acceptance" => Dict(
                    String(k) => (s.state.proposed[k], s.state.accepted[k])
                        for k in keys(s.state.proposed)
                ),
                "blas_threads" => BLAS.get_num_threads(), "julia_threads" => Threads.nthreads()
            ), 1
        )
    end
    return nothing
end

# The package's series of the completed chains (rows in chain order).
function package_series(data, dir, chains)
    u = M.unit(data)
    T = Int(data.model["ntrees"])
    P = size(data.X, 2)
    nq = size(data.probes, 1)
    files = [OracleRunner.read_tsv(joinpath(dir, "package_draws_$c.tsv")) for c in chains]
    col(name) = permutedims(
        reduce(
            hcat, [
                values[:, findfirst(==(name), header)]
                    for (header, values) in files
            ]
        )
    )
    series = Dict{String, Matrix{Float64}}()
    for q in 1:nq
        series["f(probe $q)"] = col("probe_$q") ./ u
    end
    series["sigma2"] = col("sigma") .^ 2 ./ u^2
    series["tree_size"] = col("nleaves") ./ T
    for j in 1:P
        series["variable_count[x$j]"] = col("count_$j")
    end
    series["tree_alpha"] = col("alpha")
    series["tree_beta"] = col("beta")
    return series
end

# ─── Both sides under the budget ────────────────────────────────────────────

now_utc() = string(now(UTC))

# Run `start(c)` for every chain, at most `slots` at a time, each stopped at
# `budget` seconds. Returns one record per chain.
function scheduled(start, chains, slots, budget, label; progress = c -> nothing)
    records = Dict{Int, Dict{String, Any}}()
    queue = collect(chains)
    running = Dict{Int, Any}()
    while !isempty(queue) || !isempty(running)
        while length(running) < slots && !isempty(queue)
            c = popfirst!(queue)
            running[c] = (process = start(c), t0 = time(), started = now_utc())
            println(stderr, label, " chain ", c, " started at ", running[c].started)
        end
        sleep(5)
        for (c, job) in collect(running)
            elapsed = time() - job.t0
            if process_exited(job.process)
                records[c] = Dict{String, Any}(
                    "chain" => c, "started" => job.started,
                    "finished" => now_utc(), "seconds" => round(elapsed; digits = 1),
                    "completed" => success(job.process),
                    "status" => success(job.process) ? "completed" : "process_error",
                    "exit_code" => job.process.exitcode
                )
                delete!(running, c)
                println(
                    stderr, label, " chain ", c, " ", records[c]["status"], " after ",
                    records[c]["seconds"], " s"
                )
            elseif elapsed > budget
                kill(job.process)
                wait(job.process)
                records[c] = Dict{String, Any}(
                    "chain" => c, "started" => job.started,
                    "stopped" => now_utc(), "seconds" => round(elapsed; digits = 1),
                    "completed" => false, "status" => "not_completed (budget)",
                    "at_stop" => progress(c)
                )
                delete!(running, c)
                println(
                    stderr, label, " chain ", c, " stopped at the budget after ",
                    records[c]["seconds"], " s"
                )
            end
        end
    end
    return [records[c] for c in sort(collect(keys(records)))]
end

function package_progress(dir, c)
    path = joinpath(dir, "package_progress_$c.txt")
    isfile(path) || return nothing
    f = split(strip(read(path, String)), '\t')
    return Dict(
        "iteration" => parse(Int, f[1]), "seconds" => parse(Float64, f[2]),
        "forest_leaves" => parse(Int, f[3]), "alpha" => parse(Float64, f[4]),
        "beta" => parse(Float64, f[5]), "cap_events" => parse(Int, f[6])
    )
end

function run_both(planname, dir, budget, pslots, eslots)
    manifest = Main.manifest()
    entry = entry_of(manifest)
    plan = plan_of(manifest, entry, planname)
    seed_label = seed_of(manifest, planname)
    data = M.workload(entry)
    chains = 1:Int(plan["chains"])
    M.available() || error("SoftBart 1.0.3 is not installed")
    mkpath(dir)
    edir = joinpath(dir, "engine")
    M.prepare_engine(data, plan, seed_label, edir)
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    project = Base.active_project()
    script = @__FILE__
    start_package(c) = Base.run(
        pipeline(
            ignorestatus(
                `$julia --startup-file=no -t 1 --project=$project $script chain $c --plan $planname --dir $dir`
            );
            stdout = joinpath(dir, "package_log_$c.txt"), stderr = joinpath(dir, "package_log_$c.txt")
        );
        wait = false
    )
    start_engine(c) = M.launch_engine(edir, c, c).process
    t0 = time()
    started = now_utc()
    tp = Threads.@spawn scheduled(
        start_package, chains, pslots, budget, "package";
        progress = c -> package_progress(dir, c)
    )
    te = Threads.@spawn scheduled(start_engine, chains, eslots, budget, "engine")
    precs, erecs = fetch(tp), fetch(te)
    for r in precs
        r["completed"] || continue
        info = JSON.parsefile(joinpath(dir, "package_chain_$(r["chain"]).json"))
        for k in (
                "proposal_cap_events", "acceptance", "max_forest_leaves_observed",
                "min_beta_saved",
            )
            r[k] = info[k]
        end
        r["sampling_seconds"] = info["seconds"]
    end
    record = Dict{String, Any}(
        "workload" => WORKLOAD, "plan" => planname,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "data_sha256" => data.digest,
        "budget_seconds" => budget, "package_slots" => pslots, "engine_slots" => eslots,
        "started" => started, "wall_seconds" => round(time() - t0; digits = 1),
        "package_chains" => precs, "engine_chains" => erecs,
        "package_commit" => strip(read(`git -C $(@__DIR__) rev-parse --short HEAD`, String))
    )
    open(joinpath(dir, "run.json"), "w") do io
        JSON.print(io, record, 1)
    end
    println(stderr, "wrote ", joinpath(dir, "run.json"))
    return record
end

# ─── The summary ────────────────────────────────────────────────────────────

function assemble(planname, dir)
    manifest = Main.manifest()
    entry = entry_of(manifest)
    plan = plan_of(manifest, entry, planname)
    data = M.workload(entry)
    run = JSON.parsefile(joinpath(dir, "run.json"))
    done(recs) = [Int(r["chain"]) for r in recs if r["completed"]]
    pc, ec = done(run["package_chains"]), done(run["engine_chains"])
    nchains = Int(plan["chains"])
    all_done = length(pc) == nchains && length(ec) == nchains
    observations(series) = Dict(
        name => OracleRunner._summary_dict(OracleRunner.summarize(x))
            for (name, x) in series
    )
    pkg = isempty(pc) ? nothing : package_series(data, dir, pc)
    eng = isempty(ec) ? nothing :
        first(M.read_engine(data, plan, joinpath(dir, "engine"), ec, length(ec)))
    result = Dict{String, Any}(run)
    result["package_completed_chains"] = pc
    result["engine_completed_chains"] = ec
    result["expected"] = get(entry["expected"], planname, nothing)
    if all_done
        margins = Dict{String, Any}(manifest["margins"])
        policy = Dict{String, Any}(manifest["policy"])
        cmp = M.compare(pkg, eng, margins, policy)
        result["comparisons"] = Dict("package_vs_engine" => cmp)
        result["verdict"] = cmp["verdict"]
    else
        result["verdict"] = "inconclusive"
        result["verdict_reason"] = "chains not completed within the budget: package " *
            string(setdiff(1:nchains, pc)) * ", engine " * string(setdiff(1:nchains, ec)) *
            "; by the manifest's verdict_rule no comparison is computed and no chain is dropped"
        result["observations"] = Dict(
            "package" => pkg === nothing ? nothing : observations(pkg),
            "softbart_completed_chains" => eng === nothing ? nothing : observations(eng),
            "note" => "summaries of each side's completed chains, for the record only; not a comparison"
        )
    end
    summary = Dict{String, Any}(
        "manifest" => "test/reference/softbart-tree-prior-manifest.json",
        "plan" => planname, "seed_label" => run["seed_label"], "written" => now_utc(),
        "julia" => string(VERSION), "engine" => "SoftBart 1.0.3", "results" => [result]
    )
    path = planname == "screen" ?
        joinpath(RESULTS, "summary-softbart-tree-prior-screen.json") :
        joinpath(dir, "summary.json")
    open(path, "w") do io
        JSON.print(io, summary, 1)
    end
    println(stderr, "wrote ", path, ": verdict ", result["verdict"])
    return summary
end

function main(args)
    isempty(args) && error("a command is required: run, assemble or chain C")
    command = args[1]
    manifest = Main.manifest()
    planname, budget, pslots, eslots, dir, chain = "screen", nothing, 2, 3, nothing, nothing
    i = 2
    if command == "chain"
        chain = parse(Int, args[2])
        i = 3
    end
    while i <= length(args)
        if args[i] == "--plan"
            planname = args[i + 1]
        elseif args[i] == "--budget"
            budget = parse(Float64, args[i + 1])
        elseif args[i] == "--package-slots"
            pslots = parse(Int, args[i + 1])
        elseif args[i] == "--engine-slots"
            eslots = parse(Int, args[i + 1])
        elseif args[i] == "--dir"
            dir = args[i + 1]
        else
            error("unknown option $(args[i])")
        end
        i += 2
    end
    budget === nothing &&
        (budget = Float64(get(manifest[planname], "budget_seconds", manifest["screen"]["budget_seconds"])))
    dir === nothing && (dir = joinpath(RESULTS, "records", "softbart-tree-prior", planname))
    return if command == "chain"
        package_chain(chain, planname, dir)
    elseif command == "run"
        run_both(planname, dir, budget, pslots, eslots)
    elseif command == "assemble"
        assemble(planname, dir)
    else
        error("unknown command $command")
    end
end

main(ARGS)
