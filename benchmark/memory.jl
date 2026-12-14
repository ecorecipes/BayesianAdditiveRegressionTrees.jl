# Retained-draw memory and peak resident memory by retention policy
# (milestone M6).
#
#     julia +1.13 --project=benchmark benchmark/memory.jl [output.md]
#
# For each workload, retention policy and float type, a fresh Julia process
# loads the package, fits `bart` (200 trees, 4 chains run one after another
# on one thread, 200 burn-in and 1,000 retained sweeps each, the
# workload's model under the native policy) and reports:
#
#   - retained bytes: `Base.summarysize` of each retained part of the fit
#     (trees, fitted draws, probe draws) and of the whole fit object;
#   - peak RSS: `Sys.maxrss()` at the end of the process, a high-water mark
#     that includes the Julia runtime, the compiler and the data;
#   - baseline RSS: `Sys.maxrss()` of a process that loads the package and the
#     data and compiles a 2-tree fit, without the long fit, so that the
#     difference is roughly what the fit itself adds.
#
# Output: a Markdown table, by default benchmark/results/memory-<date>.md.

using Dates
using JSON
using Printf

const WORKLOADS = ("friedman1_n1000", "friedman1_n10000")
const POLICIES = (
    ("summary", ":summary"), ("trees", ":trees"), ("probes", "(:probes,)"),
    ("trees+fitted", "(:trees, :fitted)"),
)
const FLOATS = ("Float64", "Float32")

function child_script(workload, retain, float, baseline_only)
    return """
    using BayesianAdditiveRegressionTrees, JSON
    include($(repr(joinpath(@__DIR__, "src", "BARTBench.jl"))))
    p = BARTBench.load_problem($(repr(workload))).problem
    probes = p.probes
    retain = $retain
    kw = :probes in (retain isa Tuple ? retain : (retain,)) ? (; probes = probes) : (;)
    small = bart(p.X, p.y; sigest = p.sigest, ntrees = 2, nburn = 2, nsave = 2, retain = retain,
        float_type = $float, seed = 1, kw...)
    out = Dict{String,Any}("rss_before_fit" => Sys.maxrss())
    if !$baseline_only
        fit = bart(p.X, p.y; sigest = p.sigest, ntrees = 200, nburn = 200, nsave = 1000,
            nchains = 4, retain = retain, float_type = $float, seed = 2026112801, kw...)
        out["fit_bytes"] = Base.summarysize(fit)
        out["trees_bytes"] = fit.forests === nothing ? 0 : Base.summarysize(fit.forests)
        out["fitted_draws_bytes"] = fit.fitted_draws === nothing ? 0 : Base.summarysize(fit.fitted_draws)
        out["probe_draws_bytes"] = fit.probe_draws === nothing ? 0 : Base.summarysize(fit.probe_draws)
        out["nodes"] = fit.forests === nothing ? 0 : sum(length(f.variable) for f in fit.forests)
    end
    out["peak_rss"] = Sys.maxrss()
    print(JSON.json(out))
    """
end

function run_child(args...)
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    script = child_script(args...)
    out = read(`$julia --startup-file=no --project=$(@__DIR__) -e $script`, String)
    return JSON.parse(out)
end

mb(x) = @sprintf("%.1f", x / 2^20)

function main(path)
    lines = String[]
    push!(
        lines, "Retained-draw memory and peak RSS by retention policy (benchmark/memory.jl), " *
            string(now(UTC)) * "Z"
    )
    push!(lines, "Julia $(VERSION), $(Sys.cpu_info()[1].model); 200 trees, 4 chains x 1,000 retained draws; load average $(join(round.(Sys.loadavg(); digits = 2), " "))")
    push!(lines, "")
    push!(lines, "| workload | retain | float | trees (MB) | fitted draws (MB) | probe draws (MB) | whole fit (MB) | stored nodes | bytes/node | peak RSS (MB) | baseline RSS (MB) | RSS added (MB) |")
    push!(lines, "| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |")
    for w in WORKLOADS, (label, retain) in POLICIES, float in FLOATS
        base = run_child(w, retain, float, true)
        full = run_child(w, retain, float, false)
        nodes = full["nodes"]
        per = nodes > 0 ? @sprintf("%.1f", full["trees_bytes"] / nodes) : "–"
        push!(lines, "| $w | $label | $float | $(mb(full["trees_bytes"])) | $(mb(full["fitted_draws_bytes"])) | $(mb(full["probe_draws_bytes"])) | $(mb(full["fit_bytes"])) | $nodes | $per | $(mb(full["peak_rss"])) | $(mb(base["peak_rss"])) | $(mb(full["peak_rss"] - base["peak_rss"])) |")
        println(lines[end])
    end
    mkpath(dirname(path))
    return write(path, join(lines, "\n") * "\n")
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__())
    main(
        isempty(ARGS) ? joinpath(
                @__DIR__, "results",
                "memory-" * Dates.format(now(UTC), "yyyy-mm-dd") * ".md"
            ) : ARGS[1]
    )
end
