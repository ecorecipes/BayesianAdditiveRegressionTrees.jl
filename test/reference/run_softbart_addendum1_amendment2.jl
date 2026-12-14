# Amendment 2 of the SoftBart addendum-1 screen
# (test/reference/softbart-addendum1-manifest.json, amendments[2]):
# sb_tree_prior under plan full_long, one process per chain on each side,
# under the declared per-chain wall-time budget, and the zero-cap-event
# check of the package side of the other six full_long workloads. Long
# chains; run outside `Pkg.test()`.
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=test/reference/runner \
#         test/reference/run_softbart_addendum1_amendment2.jl run
#     julia +1.13 -t 4 --project=test/reference/runner \
#         test/reference/run_softbart_addendum1_amendment2.jl check
#     julia +1.13 --project=test/reference/runner \
#         test/reference/run_softbart_addendum1_amendment2.jl assemble
#
# Commands:
#     run          sb_tree_prior: the package's chains (one Julia process and
#                  one BLAS thread each) and the engine's chains (one R
#                  process each), at most --slots of each side at a time,
#                  every chain stopped at the budget; writes run.json
#     check        the six other full_long workloads, package side only, with
#                  proposal_max_leaves = 256 and = nothing; writes check.json
#     assemble     writes results/summary-softbart-addendum1-full_long-amendment2.json
#                  from run.json and check.json
#     chain C      (internal) package chain C of sb_tree_prior
#
# Options:
#     --plan NAME       the manifest's plan (default full_long; smoke for the
#                       plumbing check against bart_soft)
#     --budget SECONDS  per-chain wall-time budget (default the amendment's 2 h)
#     --slots K         processes of each side at a time (default 4)
#     --dir DIR         working directory (default
#                       test/reference/results/records/softbart-addendum1-amendment2/<plan>)
#
# The verdict rule is the amendment's: a chain not completed on either side
# makes the workload inconclusive; nothing is compared from the completed
# chains, whose functionals are reported as observations.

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
const WORKLOAD = "sb_tree_prior"
const CHECKED = [
    "sb_control", "sb_weights", "sb_bandwidth_rate", "forest_ntrees",
    "embedded_weighted", "gs",
]
const BUDGET = 2 * 3600.0
const RESULTS = joinpath(@__DIR__, "results")

entry_of(manifest, id) = only(e for e in manifest["workloads"] if e["id"] == id)
plan_of(manifest, entry, name) =
    merge(manifest[name], get(get(entry, "plans", Dict()), name, Dict()))
seed_of(manifest, name) = parse(Int, only(manifest[name]["seed_labels"]))

# ─── One package chain (a process of its own) ───────────────────────────────

# Columns of a package chain's file: raw probe values, sigma, the forest's
# number of leaves, the variable counts, alpha and beta.
function package_chain(c::Int, planname::String, dir::String)
    BLAS.set_num_threads(1)
    manifest = M.manifest()
    entry = entry_of(manifest, WORKLOAD)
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
    for it in 1:total
        sample!(s, 1)
        if it % 1000 == 0 || it == total
            leaves = sum(B._soft_nleaves(t) for t in s.state.trees)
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
                "iterations" => total,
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

function now_utc()
    return string(now(UTC))
end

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

function run_both(planname, dir, budget, slots)
    manifest = M.manifest()
    entry = entry_of(manifest, WORKLOAD)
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
        start_package, chains, slots, budget, "package";
        progress = c -> package_progress(dir, c)
    )
    te = Threads.@spawn scheduled(start_engine, chains, slots, budget, "engine")
    precs, erecs = fetch(tp), fetch(te)
    for r in precs
        r["completed"] || continue
        info = JSON.parsefile(joinpath(dir, "package_chain_$(r["chain"]).json"))
        r["proposal_cap_events"] = info["proposal_cap_events"]
        r["acceptance"] = info["acceptance"]
        r["sampling_seconds"] = info["seconds"]
    end
    record = Dict{String, Any}(
        "workload" => WORKLOAD, "plan" => planname,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "data_sha256" => data.digest,
        "budget_seconds" => budget, "slots_per_side" => slots, "started" => started,
        "wall_seconds" => round(time() - t0; digits = 1),
        "package_chains" => precs, "engine_chains" => erecs,
        "package_commit" => strip(read(`git -C $(@__DIR__) rev-parse --short HEAD`, String))
    )
    open(joinpath(dir, "run.json"), "w") do io
        JSON.print(io, record, 1)
    end
    println(stderr, "wrote ", joinpath(dir, "run.json"))
    return record
end

# ─── The zero-cap-event check ───────────────────────────────────────────────

cap_total(x::AbstractDict) = sum(cap_total(v) for v in values(x); init = 0)
cap_total(x::AbstractVector) = sum(x; init = 0)

function check(planname, dir)
    manifest = M.manifest()
    seed_label = seed_of(manifest, planname)
    recorded = JSON.parsefile(joinpath(RESULTS, "summary-softbart-addendum1-full_long.json"))
    previous = Dict(r["workload"] => r for r in recorded["results"] if haskey(r, "comparisons"))
    out = Any[]
    mkpath(dir)
    for id in CHECKED
        entry = entry_of(manifest, id)
        plan = plan_of(manifest, entry, planname)
        data = M.workload(entry)
        println(stderr, "check ", id, " at ", now_utc())
        t = time()
        a, _, caps = M.run_package(data, plan, seed_label; proposal_max_leaves = 256)
        ta = time() - t
        t = time()
        b, _, capsb = M.run_package(data, plan, seed_label; proposal_max_leaves = nothing)
        tb = time() - t
        identical = keys(a) == keys(b) && all(a[k] == b[k] for k in keys(a))
        row = Dict{String, Any}(
            "workload" => id, "proposal_cap_events" => caps,
            "cap_events_total" => cap_total(caps), "unbounded_cap_events_total" => cap_total(capsb),
            "bitwise_equal_to_unbounded" => identical,
            "seconds_bounded" => round(ta; digits = 1),
            "seconds_unbounded" => round(tb; digits = 1)
        )
        if haskey(previous, id)
            rows = previous[id]["comparisons"]["package_vs_engine"]["functionals"]
            mism = String[]
            for r in rows
                now_s = OracleRunner._summary_dict(OracleRunner.summarize(a[r["functional"]]))
                for (k, v) in r["package"]
                    # JSON round trip of the recorded value
                    v2 = JSON.parse(JSON.json(now_s[k]))
                    v2 == v || push!(mism, "$(r["functional"]).$k: recorded $v, now $v2")
                end
            end
            row["recorded_summary_functionals"] = length(rows)
            row["recorded_summary_equal"] = isempty(mism)
            row["recorded_summary_mismatches"] = mism
        else
            row["recorded_summary_equal"] = nothing
            row["recorded_summary_note"] = "amendment 1 recorded no package summary for this workload"
        end
        println(stderr, "  ", row)
        push!(out, row)
        open(joinpath(dir, "check.json"), "w") do io
            JSON.print(
                io, Dict(
                    "plan" => planname, "seed_label" => seed_label,
                    "threads" => Threads.nthreads(), "written" => now_utc(),
                    "package_commit" => strip(read(`git -C $(@__DIR__) rev-parse --short HEAD`, String)),
                    "workloads" => out
                ), 1
            )
        end
    end
    return out
end

# ─── The summary ────────────────────────────────────────────────────────────

function assemble(planname, dir)
    manifest = M.manifest()
    entry = entry_of(manifest, WORKLOAD)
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
    result["expected"] = Dict("amendment_2" => "inconclusive", "full" => entry["expected"]["full"])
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
            "; by amendment 2 no comparison is computed and no chain is dropped"
        result["observations"] = Dict(
            "package" => pkg === nothing ? nothing : observations(pkg),
            "softbart_completed_chains" => eng === nothing ? nothing : observations(eng),
            "note" => "summaries of each side's completed chains, for the record only; not a comparison"
        )
    end
    checkpath = joinpath(dir, "check.json")
    summary = Dict{String, Any}(
        "manifest" => "test/reference/softbart-addendum1-manifest.json",
        "amendment" => 2, "plan" => planname, "seed_label" => run["seed_label"],
        "written" => now_utc(), "julia" => string(VERSION), "engine" => "SoftBart 1.0.3",
        "results" => [result],
        "zero_cap_check" => isfile(checkpath) ? JSON.parsefile(checkpath) : nothing
    )
    path = planname == "full_long" ?
        joinpath(RESULTS, "summary-softbart-addendum1-full_long-amendment2.json") :
        joinpath(dir, "summary.json")
    open(path, "w") do io
        JSON.print(io, summary, 1)
    end
    println(stderr, "wrote ", path, ": verdict ", result["verdict"])
    return summary
end

function main(args)
    isempty(args) && error("a command is required: run, check, assemble or chain C")
    command = args[1]
    planname, budget, slots, dir, chain = "full_long", BUDGET, 4, nothing, nothing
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
        elseif args[i] == "--slots"
            slots = parse(Int, args[i + 1])
        elseif args[i] == "--dir"
            dir = args[i + 1]
        else
            error("unknown option $(args[i])")
        end
        i += 2
    end
    dir === nothing &&
        (dir = joinpath(RESULTS, "records", "softbart-addendum1-amendment2", planname))
    return if command == "chain"
        package_chain(chain, planname, dir)
    elseif command == "run"
        run_both(planname, dir, budget, slots)
    elseif command == "check"
        check(planname, dir)
    elseif command == "assemble"
        assemble(planname, dir)
    else
        error("unknown command $command")
    end
end

main(ARGS)
