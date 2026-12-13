# The benchmark kit's runner (milestone M6): workload loading, the Julia
# worker that measures the package phase by phase, the subprocess driver for
# the R adapters, record completion and validation, and summaries.
#
# The record format is the kit's per-seed output schema
# (test/fixtures/bart-review/benchmark-kit/reference-output.schema.json),
# validated with the project's own checker (test/parity_support.jl) and the
# semantic checks of the oracle runner (test/reference/oracle_runner.jl),
# which this module reuses rather than duplicates: workload directories are
# written by `OracleRunner.prepare_workload`, so every engine, the package
# included, reads the same canonical files.
#
# Nothing here optimises or changes the sampler. It measures it.

module BARTBench

using BayesianAdditiveRegressionTrees
using Dates
using JSON
using LinearAlgebra
using Printf
using SHA
using Statistics

const BART = BayesianAdditiveRegressionTrees
const BENCH = dirname(@__DIR__)
const REPO = dirname(BENCH)
const MANIFESTS = joinpath(BENCH, "data", "manifests")
const WORKLOADS = joinpath(BENCH, "workloads.json")
const WORKER = joinpath(@__DIR__, "julia_worker.jl")
const ADAPTERS = joinpath(REPO, "test", "reference", "adapters")

include(joinpath(REPO, "test", "parity_support.jl"))
include(joinpath(REPO, "test", "reference", "oracle_runner.jl"))
const OR = OracleRunner

# ─── Engines ────────────────────────────────────────────────────────────────
# `policy` is the tree-prior policy (OracleRunner.ENGINES) under which the
# workload's model is realized; the package runs under the policy of the
# engine it is compared with, which is the matched target of milestone M4.

const ENGINES = Dict(
    "julia" => (
        kind = :julia, policy = "dbarts", kernel = "grow_prune_only",
        regime = "exact_predictive",
    ),
    "dbarts" => (
        kind = :r, adapter = "dbarts.R", package = "dbarts", policy = "dbarts",
        kernel = "grow_prune_only", regime = "exact_predictive",
    ),
    "dbarts-default" => (
        kind = :r, adapter = "dbarts.R", package = "dbarts",
        policy = "dbarts", kernel = "engine_default", regime = "exact_predictive",
    ),
    "bart-r" => (
        kind = :r, adapter = "bart-r.R", package = "BART", policy = "bart-r",
        kernel = "grow_prune_only", regime = "exact_predictive",
    ),
    "stochtree" => (
        kind = :r, adapter = "stochtree.R", package = "stochtree",
        policy = "dbarts", kernel = "engine_default", regime = "exact_predictive",
    ),
)

engine_record_id(engine) = engine == "julia" ? "julia-bart" :
    engine == "dbarts-default" ? "dbarts" : engine

# ─── Small utilities ────────────────────────────────────────────────────────

sha256_file(path) = bytes2hex(open(sha256, path))
now_utc() = Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SS.sss") * "Z"
json_number(x) = x === nothing ? nothing : (isfinite(x) ? Float64(x) : nothing)

"User plus system CPU seconds of this process (getrusage RUSAGE_SELF)."
function cpu_seconds()
    buf = zeros(UInt8, 256)
    ccall(:getrusage, Cint, (Cint, Ptr{UInt8}), 0, buf) == 0 || return NaN
    # struct timeval is 16 bytes on 64-bit Linux and macOS; tv_usec is read
    # from its low 4 bytes (little-endian), which holds on both.
    sec(o) = reinterpret(Int64, buf[(o + 1):(o + 8)])[1] + reinterpret(Int32, buf[(o + 9):(o + 12)])[1] / 1.0e6
    return sec(0) + sec(16)
end

"Run `f` and measure wall, CPU, allocations and compilation."
function measure(f)
    gc0 = Base.gc_num()
    comp0 = Base.cumulative_compile_time_ns()
    c0 = cpu_seconds()
    t0 = time_ns()
    value = f()
    t1 = time_ns()
    c1 = cpu_seconds()
    comp1 = Base.cumulative_compile_time_ns()
    diff = Base.GC_Diff(Base.gc_num(), gc0)
    return (
        value = value, wall = (t1 - t0) / 1.0e9, cpu = c1 - c0,
        bytes = diff.allocd, count = Base.gc_alloc_count(diff),
        gc_s = diff.total_time / 1.0e9, compile_s = (comp1[1] - comp0[1]) / 1.0e9,
        recompile_s = (comp1[2] - comp0[2]) / 1.0e9,
    )
end

function git_info()
    try
        commit = readchomp(`git -C $REPO rev-parse HEAD`)
        status = readchomp(`git -C $REPO status --porcelain -- src Project.toml`)
        return (commit = commit, dirty = !isempty(status))
    catch
        return (commit = nothing, dirty = true)
    end
end

"SHA-256 over the package's source files (path and content, sorted by path)."
function src_tree_sha256()
    ctx = SHA.SHA256_CTX()
    files = String[]
    for (root, _, names) in walkdir(joinpath(REPO, "src")), name in names
        endswith(name, ".jl") && push!(files, joinpath(root, name))
    end
    for file in sort!(files)
        SHA.update!(ctx, Vector{UInt8}(relpath(file, REPO) * "\n"))
        SHA.update!(ctx, read(file))
    end
    return bytes2hex(SHA.digest!(ctx))
end

function sysctl(key)
    try
        return readchomp(`sysctl -n $key`)
    catch
        return nothing
    end
end

"""
The hardware block of the output schema, plus a software manifest (Julia, R,
BLAS, package state) used by the summary.
"""
function hardware_manifest(; threads_per_chain = 1)
    cpu = Sys.isapple() ? something(sysctl("machdep.cpu.brand_string"), "unknown") :
        (
            isfile("/proc/cpuinfo") ? begin
                line = findfirst(l -> startswith(l, "model name"), readlines("/proc/cpuinfo"))
                line === nothing ? "unknown" : strip(split(readlines("/proc/cpuinfo")[line], ':')[2])
            end : "unknown"
        )
    physical = Sys.isapple() ? something(
            tryparse(Int, something(sysctl("hw.physicalcpu"), "")),
            Sys.CPU_THREADS
        ) : Sys.CPU_THREADS
    blas = BLAS.get_config()
    vendor = join((basename(l.libname) for l in blas.loaded_libs), ", ")
    hardware = Dict{String, Any}(
        "os" => "$(Sys.KERNEL) $(Sys.isapple() ? something(sysctl("kern.osrelease"), "") : read(`uname -r`, String) |> strip) $(Sys.ARCH)",
        "cpu_model" => cpu, "physical_cores" => physical, "logical_cores" => Sys.CPU_THREADS,
        "ram_bytes" => Int(Sys.total_memory()), "device_kind" => "cpu", "devices" => Any[],
        "processes" => 1, "threads_per_chain" => threads_per_chain,
        "blas_threads" => BLAS.get_num_threads(), "blas_vendor" => vendor,
        "compiler" => "Julia $(VERSION), LLVM $(Base.libllvm_version)",
        "precision" => "float64",
        "concurrency_policy" => "one worker process per record; chains run one after another on one Julia thread; one BLAS thread"
    )
    return hardware
end

function software_manifest()
    git = git_info()
    r = try
        readchomp(`Rscript --version`)
    catch
        "R not found"
    end
    macos = Sys.isapple() ? something(
            try
                readchomp(`sw_vers -productVersion`)
        catch
                nothing
        end, ""
        ) : ""
    return Dict{String, Any}(
        "julia" => string(VERSION), "R" => r,
        "macos_product_version" => macos,
        "package_version" => string(pkgversion(BART)), "package_commit" => git.commit,
        "package_src_dirty" => git.dirty, "package_src_tree_sha256" => src_tree_sha256(),
        "julia_threads" => Threads.nthreads(), "blas_threads" => BLAS.get_num_threads(),
        "cpu_performance_cores" => Sys.isapple() ? sysctl("hw.perflevel0.physicalcpu") : nothing,
        "cpu_efficiency_cores" => Sys.isapple() ? sysctl("hw.perflevel1.physicalcpu") : nothing,
        "hostname_recorded" => false
    )
end

# ─── Workloads ──────────────────────────────────────────────────────────────

workloads() = JSON.parsefile(WORKLOADS)

function workload_spec(id)
    for w in workloads()["workloads"]
        w["id"] == id && return w
    end
    error("unknown workload $id; see benchmark/workloads.json")
end

function dataset_manifest(dataset_id)
    path = joinpath(MANIFESTS, "$dataset_id.json")
    isfile(path) || error("no manifest $path; run benchmark/data/prepare.jl")
    return JSON.parsefile(path; dicttype = Dict{String, Any})
end

function checked_tsv(artifact)
    path = joinpath(REPO, artifact["path"])
    isfile(path) || error("$(artifact["path"]) is missing; run benchmark/data/prepare.jl")
    sha256_file(path) == artifact["sha256"] ||
        error("$(artifact["path"]) does not have the SHA-256 its manifest records")
    return OR.read_tsv(path)
end

"""
    load_problem(workload_id) -> (problem, manifest, spec)

The data of a workload, read from the prepared canonical files after their
digests are checked against the dataset manifest, in the form
`OracleRunner.prepare_workload` takes. The probes are fixed test rows chosen
by the rule in `workloads.json`; `sigest` is the package's default estimate
(`noise_scale_estimate`) from the training data, computed once here and given
to every engine as a number.
"""
function load_problem(workload_id)
    spec = workload_spec(workload_id)
    manifest = dataset_manifest(spec["dataset"])
    names, X = checked_tsv(manifest["X_train"])
    _, y = checked_tsv(manifest["y_train"])
    _, Xtest = checked_tsv(manifest["X_test"])
    _, ytest = checked_tsv(manifest["y_test"])
    _, test_ids = checked_tsv(manifest["test_row_ids"])
    names == manifest["feature_names"] || error("feature names differ from the manifest")
    ntest = size(Xtest, 1)
    nprobe = Int(spec["probes"]["count"])
    positions = unique(round.(Int, range(1, ntest; length = nprobe)))
    probes = Xtest[positions, :]
    probe_source_ids = Int.(test_ids[positions, 1])
    model = spec["model"]
    sigest = model["sigest"] == "package_default" ?
        BART.noise_scale_estimate(X, vec(y)).sigest : Float64(model["sigest"])
    problem = (
        id = workload_id, X = X, y = vec(y), probes = probes, Xtest = Xtest,
        ytest = vec(ytest), feature_names = names, ntrees = Int(model["ntrees"]),
        k = Float64(model["k"]), sigest = sigest, nu = Float64(model["nu"]),
        calibration_q = Float64(model["calibration_q"]), alpha = Float64(model["alpha"]),
        beta = Float64(model["beta"]),
    )
    return (
        problem = problem, manifest = manifest, spec = spec,
        probe_source_ids = probe_source_ids,
    )
end

"""
Write the workload directory of one run: `OracleRunner.prepare_workload` under
the policy of `engine`, the real dataset manifest in place of the synthetic
one it writes, and the benchmark's settings (`benchmark_phases = split`, the
engine id for adapters the oracle runner does not know, X_test and y_test).
"""
function write_workload(
        dir, loaded, engine; chains, burn, nsave, thin, seed_label,
        time_limit_s, run_tag
    )
    e = ENGINES[engine]
    w = OR.prepare_workload(
        dir, loaded.problem, e.policy; kernel = e.kernel,
        regime = e.regime, chains = chains, burn = burn, nsave = nsave, thin = thin,
        seed_label = seed_label, time_limit_s = time_limit_s, run_tag = run_tag
    )
    # The predictor files prepare_workload wrote must be the prepared files,
    # byte for byte. The response files differ only in the header (it writes
    # "y"); the prepared ones replace them so that every engine reads, and
    # every record names, exactly the prepared bytes.
    m = loaded.manifest
    for key in ("X_train", "X_test")
        sha256_file(joinpath(dir, "$key.tsv")) == m[key]["sha256"] || error(
            "the workload file $key.tsv differs from the prepared file; canonical writers disagree"
        )
    end
    hashes = copy(w.hashes)
    for key in ("y_train", "y_test")
        cp(joinpath(REPO, m[key]["path"]), joinpath(dir, "$key.tsv"); force = true)
        sha256_file(joinpath(dir, "$key.tsv")) == m[key]["sha256"] || error("copy of $key failed")
    end
    hashes["y_train"] = m["y_train"]["sha256"]
    write(joinpath(dir, "dataset.json"), JSON.json(m))
    settings = copy(w.settings)
    settings["y_train_sha256"] = hashes["y_train"]
    run_id = join((loaded.problem.id, engine, e.kernel, seed_label, run_tag), "__")
    settings["run_id"] = run_id
    settings["engine_id"] = engine_record_id(engine)
    settings["benchmark_phases"] = "split"
    settings["probe_source_row_ids"] = join(loaded.probe_source_ids, ',')
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (key, value) in sort!(collect(settings); by = first)
            println(io, key, '\t', value)
        end
    end
    write(joinpath(dir, "workload.json"), JSON.json(settings, 2))
    return merge(w, (settings = settings, run_id = run_id, engine = engine, hashes = hashes))
end

# ─── Running a process ──────────────────────────────────────────────────────

"""
    run_measured(cmd; timeout_s, log) -> NamedTuple

Run `cmd` under `/usr/bin/time` and return its exit status, wall time
measured here, whether it timed out (it is then killed), and the peak
resident set size the kernel reports for the process (`/usr/bin/time -l` on
macOS: ru_maxrss in bytes; `-v` on Linux: kilobytes, converted).
"""
function run_measured(cmd::Cmd; timeout_s::Real, log::AbstractString)
    timer_cmd = Sys.isapple() ? `/usr/bin/time -l` : `/usr/bin/time -v`
    full = Cmd(`$timer_cmd $(cmd.exec)`; env = cmd.env, dir = cmd.dir)
    io = open(log, "w")
    t0 = time()
    process = run(pipeline(ignorestatus(full); stdout = io, stderr = io); wait = false)
    timed_out = false
    while process_running(process)
        if time() - t0 > timeout_s
            timed_out = true
            kill(process)
            sleep(0.5)
            process_running(process) && kill(process, Base.SIGKILL)
            break
        end
        sleep(0.05)
    end
    wait(process)
    wall = time() - t0
    close(io)
    text = read(log, String)
    rss = nothing
    if Sys.isapple()
        m = match(r"(\d+)\s+maximum resident set size", text)
        m === nothing || (rss = parse(Int, m[1]))
    else
        m = match(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
        m === nothing || (rss = 1024 * parse(Int, m[1]))
    end
    return (
        exitcode = process.exitcode, wall = wall, timed_out = timed_out,
        peak_rss = rss, log = text,
    )
end

function adapter_env()
    env = OR.adapter_environment()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    return env
end

# ─── Failure records ────────────────────────────────────────────────────────

"""
A record for a run that produced none of its own: a timeout, a crash, or an
engine that is not installed. Measured times are kept; nothing is zero.
"""
function failure_record(
        workload, engine; status, code, message, phase, details = String[],
        started, wall = nothing, peak_rss = nothing, capabilities = String[], version = "unknown",
        adapter_sha = nothing
    )
    e = ENGINES[engine]
    timings = Any[]
    wall === nothing || push!(
        timings, timing_entry(
            "total", wall, nothing,
            "launch to exit of the engine process, measured by benchmark/run.jl", false
        )
    )
    return Dict{String, Any}(
        "schema_version" => "1.0.0", "run_id" => workload.run_id,
        "workload_id" => workload.settings["workload_id"], "regime" => e.regime,
        "seed_label" => workload.settings["seed_label"], "status" => status,
        "started_at" => started, "finished_at" => now_utc(),
        "errors" => [
            Dict(
                "code" => code, "message" => message, "phase" => phase,
                "details" => details
            ),
        ],
        "engine" => Dict{String, Any}(
            "id" => engine_record_id(engine), "version" => version,
            "commit" => nothing, "adapter_status" => "implemented",
            "adapter_revision" => nothing, "adapter_sha256" => adapter_sha,
            "language" => e.kind == :julia ? "Julia $(VERSION)" : "R",
            "license" => "see engine", "dependencies" => Any[], "source_urls" => String[],
            "implemented_capabilities" => capabilities
        ),
        "timings" => timings, "subtimings" => Any[], "draws" => Any[], "diagnostics" => Any[],
        "metrics" => Any[], "proposal_counts" => Any[], "artifacts" => Any[],
        "resources" => resources_block(
            peak_rss = peak_rss,
            peak_rss_method = "ru_maxrss of the engine process from /usr/bin/time"
        ),
        "warnings" => ["record written by benchmark/run.jl because the engine process produced none"]
    )
end

function measurement(value, unit, method, reason = nothing)
    v = value === nothing ? nothing : (value isa Integer ? value : json_number(value))
    return Dict{String, Any}(
        "value" => v, "unit" => unit,
        "method" => v === nothing ? "none" : method,
        "unavailable_reason" => v === nothing ? something(reason, "not measured") : nothing
    )
end

function timing_entry(
        phase, wall, cpu, boundaries, compilation_included;
        reason = nothing, method = "time_ns around the phase"
    )
    return Dict{String, Any}(
        "phase" => phase,
        "wall" => measurement(wall, "s", method, reason),
        "cpu" => measurement(cpu, "s", "getrusage user + system time of the process", reason),
        "boundaries" => boundaries, "compilation_included" => compilation_included
    )
end

function resources_block(;
        peak_rss = nothing, peak_rss_method = "", allocated = nothing,
        allocation_count = nothing, alloc_method = "", reason_alloc = "not instrumentable from outside the engine process"
    )
    return Dict{String, Any}(
        "peak_rss" => measurement(
            peak_rss, "bytes", peak_rss_method,
            "the engine process did not report its peak resident set size"
        ),
        "allocated_bytes" => measurement(allocated, "bytes", alloc_method, reason_alloc),
        "allocation_count" => measurement(allocation_count, "count", alloc_method, reason_alloc),
        "peak_device_memory" => measurement(nothing, "bytes", "", "CPU only; no device")
    )
end

# ─── Completing and validating a record ─────────────────────────────────────

function timing_value(record, phase, field = "wall")
    for t in get(record, "timings", [])
        t["phase"] == phase && return t[field]["value"]
    end
    return nothing
end

"""
Fill what the runner measures for every engine: diagnostics from the
record's own draws (when the adapter left them out), ESS per second of hot
sampling and per CPU second, and the peak RSS of the engine process
measured from outside. Each addition is named in the record's warnings.
"""
function complete_record!(record, workload, external; policy)
    record["status"] == "ok" || return record
    names = split(workload.settings["feature_names"], ',')
    series = OR.functionals(record; feature_names = names)
    added = String[]
    if isempty(record["diagnostics"])
        record["diagnostics"] = OR.diagnostic_entries(series, policy)
        push!(added, "diagnostics computed by benchmark/run.jl from the record's draws (MCMCDiagnosticTools)")
    end
    wall = timing_value(record, "sampling_hot")
    cpu = timing_value(record, "sampling_hot", "cpu")
    for d in record["diagnostics"]
        ess = d["ess_bulk"]
        d["ess_per_sampling_wall_s"] = (ess === nothing || wall === nothing || !(wall > 0)) ?
            nothing : ess / wall
        d["ess_per_sampling_cpu_s"] = (ess === nothing || cpu === nothing || !(cpu > 0)) ?
            nothing : ess / cpu
    end
    resources = get!(record, "resources", resources_block())
    if external.peak_rss !== nothing
        if resources["peak_rss"]["value"] === nothing
            resources["peak_rss"] = measurement(
                external.peak_rss, "bytes",
                "ru_maxrss of the whole engine process (R startup, engine package and run), from /usr/bin/time -l run by benchmark/run.jl"
            )
            push!(added, "resources.peak_rss measured by benchmark/run.jl around the engine process")
        end
        push!(
            record["metrics"], Dict{String, Any}(
                "name" => "process_peak_rss_bytes",
                "value" => Float64(external.peak_rss), "units" => "bytes",
                "quantity" => "peak resident set size of the whole engine process",
                "interval_level" => nothing,
                "method" => "/usr/bin/time ru_maxrss, measured by benchmark/run.jl", "reason" => nothing
            )
        )
    end
    # ESS per second of the whole engine run (initialization, burn-in,
    # sampling and prediction), for engines whose burn-in and sampling cannot
    # be timed apart. Boundaries differ slightly by engine; the quantity text
    # says which.
    metric_value(name) = begin
        i = findfirst(m -> m["name"] == name, record["metrics"])
        i === nothing ? nothing : record["metrics"][i]["value"]
    end
    engine_wall, boundary = if record["engine"]["id"] == "julia-bart"
        parts = [timing_value(record, ph) for ph in ("initialization", "burnin", "sampling_hot", "prediction")]
        any(isnothing, parts) ? (nothing, "") :
            (sum(parts), "initialization + burn-in + sampling + prediction at the probe and test rows (timed phases of the worker)")
    else
        (
            metric_value("engine_call_wall_s"),
            "the adapter's engine calls: setup, burn-in, sampling and prediction at the probe rows (engine_call_wall_s)",
        )
    end
    if engine_wall !== nothing && engine_wall > 0
        push!(
            record["metrics"], Dict{String, Any}(
                "name" => "engine_run_wall_s", "value" => engine_wall,
                "units" => "s", "quantity" => boundary, "interval_level" => nothing,
                "method" => "from the record's own timings", "reason" => nothing
            )
        )
        for d in record["diagnostics"]
            d["functional"] in ("sigma2", "log_likelihood") || continue
            d["ess_bulk"] === nothing && continue
            push!(
                record["metrics"], Dict{String, Any}(
                    "name" => "ess_bulk_per_engine_run_wall_s:" * d["functional"],
                    "value" => d["ess_bulk"] / engine_wall, "units" => "1/s",
                    "quantity" => "bulk ESS of $(d["functional"]) divided by engine_run_wall_s", "interval_level" => nothing,
                    "method" => "MCMCDiagnosticTools bulk ESS / engine_run_wall_s", "reason" => nothing
                )
            )
        end
    end
    push!(
        record["metrics"], Dict{String, Any}(
            "name" => "process_wall_s",
            "value" => external.wall, "units" => "s",
            "quantity" => "launch to exit of the engine process, including startup and the file write",
            "interval_level" => nothing, "method" => "time() in benchmark/run.jl around the process",
            "reason" => nothing
        )
    )
    isempty(added) || append!(record["warnings"], added)
    return record
end

"""
Schema errors, then the oracle runner's semantic checks. The request-specific
checks of `OracleRunner.semantic_errors` apply to the engines it knows
(dbarts, bart-r); for the others the same comparisons with the request are
made here.
"""
function validate(record, workload, schema)
    errors = vcat(
        ParitySupport.validate_schema(record, schema),
        OR.semantic_errors(record; workload = nothing)
    )
    s = workload.settings
    get(record, "run_id", "") == workload.run_id || push!(errors, "run_id differs from the request")
    get(record, "seed_label", "") == s["seed_label"] || push!(errors, "seed_label differs")
    get(record, "workload_id", "") == s["workload_id"] || push!(errors, "workload_id differs")
    if record["status"] == "ok"
        d = record["dataset"]
        d["X_train"]["sha256"] == workload.hashes["X_train"] || push!(errors, "X_train hash differs")
        d["y_train"]["sha256"] == workload.hashes["y_train"] || push!(errors, "y_train hash differs")
        record["model"]["model_fingerprint_sha256"] == workload.realized.fingerprint ||
            push!(errors, "model fingerprint differs from the request")
        all(==(workload.nsave), record["run_controls"]["actual_saved_draws_per_chain"]) ||
            push!(errors, "saved draws differ from the request")
    end
    return errors
end

# ─── Driving one run ────────────────────────────────────────────────────────

"""
    run_engine(loaded, engine; ...) -> Vector{Dict}

Run one engine on one workload and seed in a fresh process and return its
records: for the package one cold and, when `hot`, one hot record from the
same process; for an R engine one cold record. Every outcome is a record,
failures included. Records are validated; validation errors are stored in
the record's summary entry, never hidden.
"""
function run_engine(
        loaded, engine; chains, burn, nsave, thin, seed_label, time_limit_s,
        outdir, hot = true, predict_test = true, policy
    )
    run_tag = "bench"
    workdir = joinpath(outdir, "work", join((loaded.problem.id, engine, seed_label), "__"))
    rm(workdir; force = true, recursive = true)
    workload = write_workload(
        workdir, loaded, engine; chains, burn, nsave, thin, seed_label,
        time_limit_s, run_tag
    )
    mkpath(joinpath(outdir, "logs"))
    log = joinpath(outdir, "logs", basename(workdir) * ".log")
    started = now_utc()
    e = ENGINES[engine]
    outputs = String[]
    if e.kind == :julia
        request = Dict(
            "workload_dir" => workdir, "modes" => hot ? ["cold", "hot"] : ["cold"],
            "outputs" => [joinpath(workdir, "record_$m.json") for m in (hot ? ["cold", "hot"] : ["cold"])],
            "predict_test" => predict_test, "policy_engine" => e.policy, "engine" => engine,
            "run_id" => workload.run_id, "launch_time" => time()
        )
        write(joinpath(workdir, "request.json"), JSON.json(request))
        julia = joinpath(Sys.BINDIR, Base.julia_exename())
        cmd = `$julia --startup-file=no --threads=1 --project=$BENCH $WORKER $(joinpath(workdir, "request.json"))`
        env = copy(ENV)
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["JULIA_NUM_THREADS"] = "1"
        env["BENCH_LAUNCH_TIME"] = string(time())
        result = run_measured(setenv(cmd, env); timeout_s = time_limit_s, log = log)
        outputs = request["outputs"]
    else
        rscript = OR.rscript()
        adapter = joinpath(ADAPTERS, e.adapter)
        out = joinpath(workdir, "record_cold.json")
        if rscript === nothing
            return [
                finish!(
                    failure_record(
                        workload, engine; status = "not_implemented",
                        code = "engine_absent", message = "Rscript was not found", phase = "process_startup",
                        started
                    ), workload, nothing, outdir, policy
                ),
            ]
        end
        result = run_measured(
            setenv(
                `$rscript --no-save --no-restore $adapter $workdir $out`,
                adapter_env()
            ); timeout_s = time_limit_s, log = log
        )
        outputs = [out]
    end
    records = Dict{String, Any}[]
    for (k, out) in enumerate(outputs)
        record = if result.timed_out
            failure_record(
                workload, engine; status = "timeout", code = "time_limit",
                message = "the engine process exceeded the time limit of $(time_limit_s) s and was killed",
                phase = "sampling_hot", details = [string(time_limit_s)], started,
                wall = result.wall, peak_rss = result.peak_rss
            )
        elseif !isfile(out)
            failure_record(
                workload, engine; status = "engine_error", code = "no_record",
                message = "the engine process exited with status $(result.exitcode) without writing a record",
                phase = "process", details = [last(result.log, 2000)], started,
                wall = result.wall, peak_rss = result.peak_rss
            )
        else
            JSON.parsefile(out; dicttype = Dict{String, Any})
        end
        if e.kind == :julia && k == 2 && haskey(record, "run_controls")
            record["run_controls"]["cold_hot"] = "hot"
        end
        push!(records, finish!(record, workload, result, outdir, policy))
    end
    return records
end

function finish!(record, workload, result, outdir, policy)
    result === nothing || complete_record!(record, workload, result; policy)
    schema = OR.output_schema()
    errors = validate(record, workload, schema)
    mode = get(get(record, "run_controls", Dict()), "cold_hot", "cold")
    record["__validation_errors"] = errors
    mkpath(joinpath(outdir, "records"))
    path = joinpath(outdir, "records", "$(record["run_id"])__$(mode).json")
    clean = filter(p -> first(p) != "__validation_errors", record)
    open(path, "w") do io
        JSON.json(io, clean)
    end
    record["__path"] = path
    return record
end

# ─── Summaries ──────────────────────────────────────────────────────────────

const PHASES = [
    "process_startup", "ingestion", "preprocessing", "compilation",
    "initialization", "burnin", "sampling_hot", "prediction", "diagnostics", "serialization",
    "total",
]

function summary_row(record)
    status = record["status"]
    timings = Dict{String, Any}()
    for t in get(record, "timings", [])
        timings[t["phase"]] = Dict(
            "wall_s" => t["wall"]["value"], "cpu_s" => t["cpu"]["value"],
            "wall_reason" => t["wall"]["unavailable_reason"],
            "compilation_included" => t["compilation_included"]
        )
    end
    diags = Dict{String, Any}()
    for d in get(record, "diagnostics", [])
        f = d["functional"]
        (f == "sigma2" || startswith(f, "f(") || f == "log_likelihood" || f == "tree_size") || continue
        diags[f] = Dict(
            "mean" => d["mean"], "mcse_mean" => d["mcse_mean"],
            "ess_bulk" => d["ess_bulk"], "ess_tail" => d["ess_tail"],
            "rhat" => d["rhat_rank_split"], "ess_per_sampling_wall_s" => d["ess_per_sampling_wall_s"],
            "ess_per_sampling_cpu_s" => d["ess_per_sampling_cpu_s"], "status" => d["status"]
        )
    end
    metrics = Dict(m["name"] => m["value"] for m in get(record, "metrics", []))
    res = get(record, "resources", Dict())
    resv(k) = haskey(res, k) ? res[k]["value"] : nothing
    return Dict{String, Any}(
        "run_id" => record["run_id"], "workload" => record["workload_id"],
        "engine" => record["engine"]["id"], "engine_version" => record["engine"]["version"],
        "seed_label" => record["seed_label"],
        "cold_hot" => get(get(record, "run_controls", Dict()), "cold_hot", "cold"),
        "status" => status, "errors" => get(record, "errors", []),
        "validation_errors" => record["__validation_errors"], "record" => record["__path"],
        "target_match" => get(get(record, "matching", Dict()), "target_match", nothing),
        "timings" => timings, "diagnostics" => diags, "metrics" => metrics,
        "peak_rss_bytes" => resv("peak_rss"),
        "peak_rss_method" => haskey(res, "peak_rss") ? res["peak_rss"]["method"] : nothing,
        "allocated_bytes" => resv("allocated_bytes"), "allocation_count" => resv("allocation_count")
    )
end

end # module
