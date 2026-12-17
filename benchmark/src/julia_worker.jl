# The package's side of a benchmark run, executed in a fresh Julia process by
# benchmark/run.jl:
#
#     julia +1.13 --threads=1 --project=benchmark benchmark/src/julia_worker.jl request.json
#
# It reads the same workload directory the R adapters read and writes one
# record of the kit's output schema per mode: "cold" (this fresh process,
# compilation measured as its own phase) and then, when requested, "hot"
# (the same workload again in the same process, everything compiled).
#
# Phases, in order and without overlap (benchmark-spec.json, timing_policy):
#   process_startup  launch of the process (time stamp from the parent) to
#                    the end of loading the package and this module
#   ingestion        reading settings.tsv and the canonical TSV files, with
#                    their SHA-256 checks
#   preprocessing    BARTData (cutpoint grid, binning, response transform)
#                    and binning of the probe and test rows
#   compilation      cold only: a 2-tree sampler on the prepared data, run
#                    for 3 sweeps with one retained draw and prediction, which
#                    compiles the methods the timed phases call; JIT time
#                    inside it is measured by Base.cumulative_compile_time_ns
#   initialization   one BARTSampler per chain
#   burnin           sample!(sampler, burn) for each chain
#   sampling_hot     the retained sweeps and the per-draw retention of
#                    sigma2, log likelihood, split counts and tree sizes
#   prediction       the per-draw evaluation of the ensemble at the probe
#                    rows and the test rows
#   diagnostics      R-hat, ESS and MCSE of the functionals
#                    (MCMCDiagnosticTools through test/reference/oracle_runner.jl)
#   serialization    assembling and writing the record
#
# Any compilation left inside a later phase is measured and reported with
# that phase (`compilation_included`).

const _launch = let t = get(ENV, "BENCH_LAUNCH_TIME", "")
    isempty(t) ? nothing : parse(Float64, t)
end
include(joinpath(@__DIR__, "BARTBench.jl"))
using .BARTBench
using .BARTBench: BART, OR, measure, cpu_seconds, timing_entry, resources_block,
    measurement, now_utc, sha256_file
using BayesianAdditiveRegressionTrees
using JSON
using Printf
using SHA

const STARTUP_WALL = _launch === nothing ? nothing : time() - _launch
const STARTUP_CPU = cpu_seconds()
Base.cumulative_compile_timing(true)

function read_settings(dir)
    s = Dict{String, String}()
    for line in eachline(joinpath(dir, "settings.tsv"))
        k, v = split(line, '\t'; limit = 2)
        s[k] = v
    end
    return s
end

function checked(dir, name, hash)
    path = joinpath(dir, name)
    sha256_file(path) == hash || error("$name does not have the SHA-256 the workload declares")
    return OR.read_tsv(path)
end

function ingest(dir)
    s = read_settings(dir)
    names, X = checked(dir, "X_train.tsv", s["x_train_sha256"])
    _, y = checked(dir, "y_train.tsv", s["y_train_sha256"])
    _, probes = checked(dir, "X_probe.tsv", s["x_probe_sha256"])
    manifest = JSON.parsefile(joinpath(dir, "dataset.json"); dicttype = Dict{String, Any})
    _, Xtest = checked(dir, "X_test.tsv", manifest["X_test"]["sha256"])
    _, ytest = checked(dir, "y_test.tsv", manifest["y_test"]["sha256"])
    return (
        settings = s, names = names, X = X, y = vec(y), probes = probes, Xtest = Xtest,
        ytest = vec(ytest), manifest = manifest,
    )
end

num(s, k) = parse(Float64, s[k])
int(s, k) = parse(Int, s[k])

function problem_of(d)
    s = d.settings
    return (
        id = s["workload_id"], X = d.X, y = d.y, probes = d.probes,
        feature_names = d.names, ntrees = int(s, "m"), k = num(s, "k"),
        sigest = num(s, "sigest_original"), nu = num(s, "nu"),
        calibration_q = num(s, "calibration_q"), alpha = num(s, "alpha"), beta = num(s, "beta"),
    )
end

# The ensemble's value at row i of `bins` on the transformed scale.
function ensemble_at(trees, bins, i)
    g = 0.0
    for state in trees
        g += state.tree.value[leaf_node(state.tree, bins, i)]
    end
    return g
end

proposal_weights(p) = begin
    w = Dict{String, Float64}()
    for m in ("grow", "prune", "change", "swap")
        f = Symbol(m, "_weight")
        w[m] = hasfield(typeof(p), f) ? Float64(getfield(p, f)) : 0.0
    end
    total = sum(values(w))
    Dict(k => v / total for (k, v) in w)
end

"""
Run one mode. Returns the record (a Dict) after writing it to `output`.
"""
function run_mode(request, mode, output; compile_first)
    started = now_utc()
    t_mode = time_ns()
    c_mode = cpu_seconds()
    dir = request["workload_dir"]
    timings = Any[]
    metrics = Any[]
    warnings = String["record written by benchmark/src/julia_worker.jl"]
    phase_alloc = Dict{String, Any}()
    add(phase, m, boundaries; extra_compile_ok = false) = begin
        included = m.compile_s > 0
        push!(
            timings, timing_entry(
                phase, m.wall, m.cpu,
                boundaries * (included ? @sprintf("; includes %.3f s of JIT compilation", m.compile_s) : ""),
                included
            )
        )
        phase_alloc[phase] = (bytes = m.bytes, count = m.count, gc_s = m.gc_s, compile_s = m.compile_s)
    end

    if mode == "cold"
        push!(
            timings, timing_entry(
                "process_startup", STARTUP_WALL, STARTUP_CPU,
                "launch of the worker process by benchmark/run.jl to the end of loading the package, the benchmark module and their dependencies",
                true; reason = "the parent did not pass its launch time",
                method = "time() difference against the parent's launch time stamp"
            )
        )
    else
        push!(
            timings, timing_entry(
                "process_startup", nothing, nothing,
                "hot run: the process was started for the preceding cold run", false;
                reason = "hot run in an already running process; startup is reported with the cold record"
            )
        )
    end

    ing = measure(() -> ingest(dir))
    d = ing.value
    s = d.settings
    add("ingestion", ing, "reading settings.tsv, dataset.json and the canonical TSV files, with SHA-256 checks")

    problem = problem_of(d)
    keywords = OR.model_keywords(problem, request["policy_engine"])
    pre = measure(
        () -> begin
            data = BARTData(d.X, d.y; feature_names = d.names)
            (
                data = data, probe_bins = bin_predictors(data, d.probes),
                test_bins = request["predict_test"] ? bin_predictors(data, d.Xtest) : nothing,
            )
        end
    )
    data, probe_bins, test_bins = pre.value.data, pre.value.probe_bins, pre.value.test_bins
    add("preprocessing", pre, "BARTData (cutpoint grid, binning, response transform) and binning of the probe and test rows")

    chains, burn = int(s, "chains"), int(s, "burnin_sweeps")
    nsave, thin = int(s, "saved_draws_per_chain"), int(s, "thin_sweeps")
    seed = parse(Int, s["seed_label"])
    n, p = size(d.X)
    sigest = num(s, "sigest_original")

    if compile_first
        # The prepared data are reused so that every type parameter (float
        # type, bin type) is the one the timed phases see.
        comp = measure(
            () -> begin
                sm = BARTSampler(
                    data; sigest = sigest, seed = 1, chain = 1,
                    merge(keywords, (ntrees = 2,))...
                )
                sample!(sm, 2)
                sample_and_record!(
                    sm, 1, 1, zeros(1, 1), zeros(1, 1), zeros(Int, 1, 1, p),
                    zeros(1, 1), zeros(1, 1, size(probe_bins, 1)),
                    zeros(test_bins === nothing ? 0 : size(test_bins, 1)), probe_bins, test_bins,
                    Ref(0.0), Ref(0.0), Ref(0), Ref(0.0), Ref(0); thin = 1
                )
                OR.summarize(randn(2, 10))
                nothing
            end
        )
        add(
            "compilation", comp,
            "a 2-tree sampler on the prepared data run for 3 sweeps with one retained draw and prediction, compiling the methods the timed phases call; the wall time includes that small run"
        )
        push!(
            metrics, metric(
                "compilation_jit_s", comp.compile_s, "s",
                "JIT compilation time inside the compilation phase", "Base.cumulative_compile_time_ns"
            )
        )
    else
        push!(
            timings, timing_entry(
                "compilation", nothing, nothing,
                "hot run: compiled by the cold run of the same workload in this process", false;
                reason = "not performed: the methods were compiled in the preceding cold run"
            )
        )
    end

    init = measure(
        () -> [
            BARTSampler(data; sigest = sigest, seed = seed, chain = c, keywords...)
                for c in 1:chains
        ]
    )
    samplers = init.value
    initial_sigma2 = Float64(samplers[1].sigma2)
    add("initialization", init, "one BARTSampler per chain (root-only trees, residuals, workspaces)")
    fingerprint = model_fingerprint(samplers[1].model)
    if fingerprint != s["model_fingerprint_sha256"]
        error("model_mismatch: the realized model fingerprint $fingerprint differs from the workload's $(s["model_fingerprint_sha256"])")
    end

    bi = measure(() -> foreach(sm -> sample!(sm, burn), samplers))
    add("burnin", bi, "sample!(sampler, burnin_sweeps) for each chain, one after another")

    nprobe = size(probe_bins, 1)
    sigma2 = zeros(chains, nsave)
    loglik = zeros(chains, nsave)
    varcount = zeros(Int, chains, nsave, p)
    treesize = zeros(chains, nsave)
    probe = zeros(chains, nsave, nprobe)
    ntest = test_bins === nothing ? 0 : size(test_bins, 1)
    test_sum = zeros(ntest)
    sweep_s, pred_s = Ref(0.0), Ref(0.0)
    sweep_bytes, pred_bytes = Ref(0), Ref(0)
    pred_cpu = Ref(0.0)
    before = [move_counts(sm) for sm in samplers]
    samp = measure(
        () -> for c in 1:chains
            sample_and_record!(
                samplers[c], c, nsave, sigma2, loglik, varcount, treesize, probe,
                test_sum, probe_bins, test_bins, sweep_s, pred_s, sweep_bytes, pred_cpu, pred_bytes; thin
            )
        end
    )
    after = [move_counts(sm) for sm in samplers]
    # Prediction was timed inside the loop; it is reported as its own phase
    # and removed from the sampling phase so that the two do not overlap.
    samp_wall = samp.wall - pred_s[]
    samp_cpu = samp.cpu - pred_cpu[]
    push!(
        timings, timing_entry(
            "sampling_hot", samp_wall, samp_cpu,
            "the retained sweeps (thin per draw) of every chain and the per-draw retention of sigma2, log likelihood, split counts and tree size; prediction at the probe and test rows excluded (see prediction)" *
                (samp.compile_s > 0 ? @sprintf("; includes %.3f s of JIT compilation", samp.compile_s) : ""),
            samp.compile_s > 0
        )
    )
    push!(
        timings, timing_entry(
            "prediction", pred_s[], pred_cpu[],
            "per retained draw, the ensemble evaluated at the $(nprobe) probe rows and the $(ntest) test rows (bins prepared in preprocessing)",
            false
        )
    )
    phase_alloc["sampling_hot"] = (
        bytes = samp.bytes - pred_bytes[], count = samp.count, gc_s = samp.gc_s,
        compile_s = samp.compile_s,
    )
    total_sweeps = chains * nsave * thin
    push!(
        metrics, metric(
            "sweep_wall_s", sweep_s[], "s",
            "wall time inside sample! over the retained sweeps of all chains (retention excluded)", "time_ns per call"
        )
    )
    push!(
        metrics, metric(
            "sweep_wall_s_per_sweep", sweep_s[] / total_sweeps, "s",
            "mean wall time of one retained sweep (all trees and the variance draw)", "sweep_wall_s / sweeps"
        )
    )
    push!(
        metrics, metric(
            "sweep_allocated_bytes", Float64(sweep_bytes[]), "bytes",
            "bytes allocated inside sample! over the retained sweeps", "Base.gc_num difference per call"
        )
    )
    push!(
        metrics, metric(
            "burnin_wall_s_per_sweep", bi.wall / (chains * burn), "s",
            "mean wall time of one burn-in sweep", "burnin wall / sweeps"
        )
    )
    for (phase, a) in phase_alloc
        push!(
            metrics, metric(
                "allocated_bytes:$phase", Float64(a.bytes), "bytes",
                "bytes allocated in the $phase phase", "Base.gc_num difference"
            )
        )
        push!(
            metrics, metric(
                "gc_s:$phase", a.gc_s, "s", "garbage-collection time in the $phase phase",
                "Base.gc_num difference"
            )
        )
    end
    if ntest > 0
        transform = data.transform
        pred = [mean_to_original(transform, v / (chains * nsave)) for v in test_sum]
        rmse = sqrt(sum(abs2, pred .- d.ytest) / ntest)
        push!(
            metrics, metric(
                "test_rmse", rmse, "original response units",
                "RMSE of the posterior mean of f at the $(ntest) test rows against the test responses",
                "mean over all retained draws of all chains"
            )
        )
    end

    names = d.names
    draws = Dict{String, Any}(
        "sigma2" => sigma2, "mean_function_probe" => probe,
        "variable_counts" => Float64.(varcount), "tree_size" => treesize, "log_likelihood" => loglik
    )
    policy = OR.manifest()["policy"]
    dg = measure(() -> OR.diagnostic_entries(OR.functionals(draws; feature_names = names), policy))
    add("diagnostics", dg, "R-hat, bulk and tail ESS and MCSE of every functional from the retained draws")
    diagnostics = dg.value
    for e in diagnostics
        ess = e["ess_bulk"]
        e["ess_per_sampling_wall_s"] = ess === nothing ? nothing : ess / samp_wall
        e["ess_per_sampling_cpu_s"] = ess === nothing ? nothing : ess / samp_cpu
    end

    counts = Dict{String, Tuple{Int, Int}}()
    for c in 1:chains, m in ("grow", "prune", "change", "swap")
        kp, ka = Symbol(m, "_proposed"), Symbol(m, "_accepted")
        haskey(after[c], kp) || continue
        a, b = get(counts, m, (0, 0))
        counts[m] = (a + after[c][kp] - before[c][kp], b + after[c][ka] - before[c][ka])
    end
    unavailable = Dict("grow" => :grow_unavailable, "prune" => :prune_unavailable)
    proposal_counts = [
        Dict{String, Any}(
            "move" => m, "attempted" => v[1], "accepted" => v[2],
            "unavailable" => haskey(unavailable, m) && haskey(after[1], unavailable[m]) ?
                sum(after[c][unavailable[m]] - before[c][unavailable[m]] for c in 1:chains) : 0,
            "invalid" => 0
        ) for (m, v) in sort!(collect(counts); by = first)
    ]

    # serialization: assembling the record and writing its JSON, measured
    # together; the final rewrite that adds this timing and the total is
    # excluded.
    ser = measure(
        () -> begin
            record = build_record(
                request, mode, s, d, samplers, draws, diagnostics, timings, metrics,
                proposal_counts, warnings, started, phase_alloc, fingerprint, initial_sigma2
            )
            write(output, JSON.json(record))
            record
        end
    )
    record = ser.value
    push!(
        record["timings"], timing_entry(
            "serialization", ser.wall, ser.cpu,
            "assembling the record and writing its JSON (the final rewrite that adds this timing is excluded)" *
                (ser.compile_s > 0 ? @sprintf("; includes %.3f s of JIT compilation", ser.compile_s) : ""),
            ser.compile_s > 0
        )
    )
    total_wall = (time_ns() - t_mode) / 1.0e9 + (mode == "cold" && STARTUP_WALL !== nothing ? STARTUP_WALL : 0.0)
    total_cpu = cpu_seconds() - c_mode + (mode == "cold" ? STARTUP_CPU : 0.0)
    push!(
        record["timings"], timing_entry(
            "total", total_wall, total_cpu,
            mode == "cold" ? "launch of the worker process to the written record, measured independently of the phases" :
                "start of the hot run to the written record, measured independently of the phases", false
        )
    )
    record["finished_at"] = now_utc()
    write(output, JSON.json(record))
    return record
end

metric(name, value, units, quantity, method) = Dict{String, Any}(
    "name" => name,
    "value" => BARTBench.json_number(value), "units" => units, "quantity" => quantity,
    "interval_level" => nothing, "method" => method,
    "reason" => isfinite(value) ? nothing : "not finite"
)

"""
Advance one chain by `nsave * thin` sweeps, retaining the declared
quantities after every `thin`-th sweep. Wall time and allocations inside
`sample!` and inside prediction are accumulated separately.
"""
function sample_and_record!(
        sm, c, nsave, sigma2, loglik, varcount, treesize, probe, test_sum,
        probe_bins, test_bins, sweep_s, pred_s, sweep_bytes, pred_cpu, pred_bytes; thin = 1
    )
    transform = sm.data.transform
    n = length(sm.residual)
    m = length(sm.trees)
    for draw in 1:nsave
        g0 = Base.gc_num()
        t0 = time_ns()
        sample!(sm, thin)
        sweep_s[] += (time_ns() - t0) / 1.0e9
        sweep_bytes[] += Base.GC_Diff(Base.gc_num(), g0).allocd
        v = Float64(sm.sigma2)
        v_orig = variance_to_original(transform, v)
        sigma2[c, draw] = v_orig
        rss = 0.0
        for r in sm.residual
            rss += Float64(r)^2
        end
        loglik[c, draw] = -n / 2 * log(2pi * v_orig) - rss / (2v)
        leaves = 0
        for state in sm.trees
            tree = state.tree
            leaves += tree.nleaves
            for node in internal_nodes(tree)
                varcount[c, draw, tree.variable[node]] += 1
            end
        end
        treesize[c, draw] = leaves / m
        g1 = Base.gc_num()
        c1 = cpu_seconds()
        t1 = time_ns()
        for i in axes(probe_bins, 1)
            probe[c, draw, i] = mean_to_original(transform, ensemble_at(sm.trees, probe_bins, i))
        end
        if test_bins !== nothing
            for i in axes(test_bins, 1)
                test_sum[i] += ensemble_at(sm.trees, test_bins, i)
            end
        end
        pred_s[] += (time_ns() - t1) / 1.0e9
        pred_cpu[] += cpu_seconds() - c1
        pred_bytes[] += Base.GC_Diff(Base.gc_num(), g1).allocd
    end
    return nothing
end

nested(a::AbstractMatrix) = [collect(a[c, :]) for c in axes(a, 1)]
nested(a::AbstractArray{<:Any, 3}) = [[collect(a[c, d, :]) for d in axes(a, 2)] for c in axes(a, 1)]

function build_record(
        request, mode, s, d, samplers, draws, diagnostics, timings, metrics,
        proposal_counts, warnings, started, phase_alloc, fingerprint, initial_sigma2
    )
    chains = parse(Int, s["chains"])
    nsave = parse(Int, s["saved_draws_per_chain"])
    p = length(d.names)
    git = BARTBench.git_info()
    srcsha = BARTBench.src_tree_sha256()
    model = samplers[1].model
    weights = proposal_weights(samplers[1].proposal)
    # The transition fingerprint bart() would record for the same run, when
    # the package's TransitionConfig accepts these keywords.
    base = (
        seed = parse(Int, s["seed_label"]), initial_sigma2 = initial_sigma2,
        grow_weight = weights["grow"], prune_weight = weights["prune"],
        nburn = parse(Int, s["burnin_sweeps"]), nsave = nsave,
        nthin = parse(Int, s["thin_sweeps"]), nchains = chains,
    )
    transition_fp = try
        transition_fingerprint(
            TransitionConfig(;
                base...,
                change_weight = weights["change"], swap_weight = weights["swap"]
            )
        )
    catch
        try
            transition_fingerprint(TransitionConfig(; base...))
        catch
            bytes2hex(sha256("julia-bart|" * JSON.json(base)))
        end
    end
    capabilities = [
        "likelihood:gaussian_identity", "target_profile:" * s["target_profile"],
        "cutpoints:frozen_grid(package default from the training data, fingerprint-checked)",
        "kernel:grow_prune_only", "draws:sigma2", "draws:mean_function_probe",
        "draws:variable_counts", "draws:tree_size", "draws:log_likelihood",
        "chains:sequential,one thread", "timing:all_phases_separate",
        "resources:peak_rss(getrusage),allocations(Base.gc_num)",
    ]
    alloc_total = sum(a.bytes for a in values(phase_alloc))
    count_total = sum(a.count for a in values(phase_alloc))
    unit_tau = parse(Float64, s["leaf_variance_transformed"])
    nu, lambda = parse(Float64, s["nu"]), parse(Float64, s["lambda_transformed"])
    scale = parse(Float64, s["response_scale"])
    record = Dict{String, Any}(
        "schema_version" => "1.0.0", "run_id" => request["run_id"], "workload_id" => s["workload_id"],
        "regime" => s["regime"], "seed_label" => s["seed_label"], "status" => "ok",
        "started_at" => started, "finished_at" => now_utc(), "errors" => Any[],
        "engine" => Dict{String, Any}(
            "id" => "julia-bart",
            "version" => string(pkgversion(BayesianAdditiveRegressionTrees)),
            "commit" => git.commit, "adapter_status" => "implemented",
            "adapter_revision" => "m6-1; package src tree sha256:$(srcsha); uncommitted changes in src: $(git.dirty)",
            "adapter_sha256" => sha256_file(@__FILE__), "language" => "Julia $(VERSION)",
            "license" => "MIT",
            "dependencies" => [Dict("name" => "julia", "version" => string(VERSION))],
            "source_urls" => ["https://github.com/ecorecipes/BayesianAdditiveRegressionTrees.jl"],
            "implemented_capabilities" => capabilities
        ),
        "dataset" => d.manifest,
        "model" => Dict{String, Any}(
            "model_id" => s["model_id"], "likelihood" => "gaussian_identity",
            "routing" => "hard_le_left_gt_right",
            "response_transform" => Dict{String, Any}(
                "kind" => "affine",
                "offset" => parse(Float64, s["response_offset"]), "scale" => scale,
                "fit_on" => "training_only",
                "constant_response_policy" => "constant responses rejected by the package"
            ),
            "offset" => 0.0, "m" => parse(Int, s["m"]),
            "tree_prior" => Dict{String, Any}(
                "alpha" => parse(Float64, s["alpha"]),
                "beta" => parse(Float64, s["beta"]), "root_depth" => 0,
                "forced_terminal_policy" => s["forced_terminal_policy"]
            ),
            "leaf_prior" => Dict{String, Any}(
                "kind" => "normal_zero_mean", "variance" => unit_tau,
                "k" => parse(Float64, s["k"]),
                "calibration_description" => "0.25 / (k^2 m) on the response mapped to [-0.5, 0.5]"
            ),
            "noise_prior" => Dict{String, Any}(
                "kind" => "inverse_gamma", "shape" => nu / 2,
                "scale" => nu * lambda / 2, "fixed_variance" => nothing,
                "calibration_sigest_transformed" => parse(Float64, s["sigest_original"]) / scale,
                "calibration_q" => parse(Float64, s["calibration_q"]),
                "parameterization" => "IG density proportional to v^(-shape-1) exp(-scale/v); v is variance"
            ),
            "support" => Dict{String, Any}(
                "min_leaf_n" => parse(Int, s["min_leaf_n"]),
                "max_depth" => s["max_depth"] == "null" ? nothing : parse(Int, s["max_depth"]),
                "constraint_policy" => s["constraint_policy"],
                "empty_leaf_policy" => "a rule that leaves a child with fewer than min_leaf_n training rows is not legal",
                "additional_constraints" => String[]
            ),
            "cutpoints" => Dict{String, Any}(
                "construction" => s["cutpoint_construction"],
                "fit_on" => "training_only",
                "frozen_grid" => Dict{String, Any}(
                    "path" => "cutpoints.tsv", "format" => "tsv",
                    "sha256" => s["cutpoints_sha256"],
                    "shape" => [countlines(joinpath(request["workload_dir"], "cutpoints.tsv")) - 1, 3],
                    "axes" => ["cutpoint", "column"], "dtype" => "float64", "units" => "predictor units"
                ),
                "ordered_feature_names_sha256" => s["features_sha256"],
                "tie_policy" => "x <= c goes left",
                "boundary_policy" => "cutpoints are fixed from the training rows before sampling"
            ),
            "rule_prior" => Dict{String, Any}(
                "variable_mass" => "uniform_eligible_variables",
                "variable_weights" => ones(p), "cutpoint_mass" => "uniform_eligible_cuts",
                "labelled_rule_multiplicity" => "every grid cutpoint is a separate labelled rule",
                "blocked_rule_normalization" => "per the package's tree-prior policy $(s["constraint_policy"])",
                "profile_evidence" => ["design note parity/dbarts", "test/reference/oracle_runner.jl ENGINES policy"]
            ),
            "weights_semantics" => "none", "sparsity" => "off",
            "categorical_semantics" => "numeric matrix only", "missing_semantics" => "no missing values",
            "leaf_model" => "constant", "model_fingerprint_sha256" => fingerprint
        ),
        "transition" => Dict{String, Any}(
            "algorithm" => "local_mh_gibbs",
            "proposal_weights" => weights,
            "unavailable_moves" => "renormalize over available move types; self-loop when none",
            "grow_node_selection" => "uniform over leaves with a legal rule",
            "prune_node_selection" => "uniform over nodes whose two children are leaves",
            "rule_proposal" => "the prior rule measure", "proposal_evidence" => ["src/proposals.jl docstrings"],
            "tree_update_order" => "fixed order, one structure step per tree per sweep",
            "leaf_update" => "every leaf value drawn from its Gaussian conditional after the structure step",
            "variance_update" => "inverse-gamma draw after all trees, every sweep",
            "initialization" => "root-only trees; sigma2 starts at the square of the calibration scale",
            "adaptation" => "none", "algorithm_controls" => Dict{String, Any}(),
            "burnin_sweeps" => parse(Int, s["burnin_sweeps"]), "saved_draws_per_chain" => nsave,
            "thin_sweeps" => parse(Int, s["thin_sweeps"]),
            "save_schedule" => "burn-in, then thin * saved sweeps, saving every thin-th",
            "transition_fingerprint_sha256" => transition_fp
        ),
        "hardware" => BARTBench.hardware_manifest(),
        "run_controls" => Dict{String, Any}(
            "chains" => chains,
            "chain_seeds" => [string(parse(Int, s["seed_label"]) * 1000 + c) for c in 1:chains],
            "rng_algorithm" => "Xoshiro256++ per chain, state from SplitMix64 of (seed = seed_label, chain number) as BARTSampler(seed, chain) derives it; chain_seeds lists seed_label * 1000 + chain as a label only, not as a value passed to the package",
            "cold_hot" => mode, "cache_policy" => mode == "cold" ?
                "fresh Julia process; package code precompiled (pkgimages), method compilation in the compilation phase; operating-system caches uncontrolled" :
                "same process after the cold run of this workload; everything compiled",
            "actual_saved_draws_per_chain" => fill(nsave, chains), "storage_policy" => "fixed_probes",
            "probe_row_ids" => split(s["probe_row_ids"], ','),
            "time_limit_s" => parse(Int, s["time_limit_s"])
        ),
        "timings" => timings, "subtimings" => Any[],
        "resources" => resources_block(
            peak_rss = Sys.maxrss(),
            peak_rss_method = "Sys.maxrss() (getrusage ru_maxrss) of the worker process at the end of this run: a process high-water mark including the Julia runtime and compiler" *
                (mode == "hot" ? ", and the preceding cold run" : ""),
            allocated = alloc_total, allocation_count = count_total,
            alloc_method = "Base.gc_num differences summed over the measured phases of this run (process startup excluded)"
        ),
        "draws" => [
            Dict(
                "quantity" => "sigma2", "data" => Dict(
                    "storage" => "inline", "values" => nested(draws["sigma2"]),
                    "shape" => [chains, nsave], "axes" => ["chain", "draw"], "dtype" => "float64",
                    "units" => "original response units squared"
                )
            ),
            Dict(
                "quantity" => "mean_function_probe", "data" => Dict(
                    "storage" => "inline",
                    "values" => nested(draws["mean_function_probe"]),
                    "shape" => collect(size(draws["mean_function_probe"])),
                    "axes" => ["chain", "draw", "observation"], "dtype" => "float64",
                    "units" => "original response units"
                )
            ),
            Dict(
                "quantity" => "variable_counts", "data" => Dict(
                    "storage" => "inline",
                    "values" => nested(Int.(draws["variable_counts"])),
                    "shape" => collect(size(draws["variable_counts"])),
                    "axes" => ["chain", "draw", "feature"], "dtype" => "int64",
                    "units" => "internal nodes splitting on the feature, summed over the trees"
                )
            ),
            Dict(
                "quantity" => "tree_size", "data" => Dict(
                    "storage" => "inline",
                    "values" => nested(draws["tree_size"]), "shape" => [chains, nsave],
                    "axes" => ["chain", "draw"], "dtype" => "float64",
                    "units" => "leaves per tree, mean over the trees of the ensemble"
                )
            ),
            Dict(
                "quantity" => "log_likelihood", "data" => Dict(
                    "storage" => "inline",
                    "values" => nested(draws["log_likelihood"]), "shape" => [chains, nsave],
                    "axes" => ["chain", "draw"], "dtype" => "float64",
                    "units" => "nats, Gaussian log likelihood of the training response in original units"
                )
            ),
        ],
        "diagnostics" => diagnostics, "metrics" => metrics, "proposal_counts" => proposal_counts,
        "artifacts" => Any[],
        "matching" => Dict{String, Any}(
            "target_match" => "unverified", "transition_match" => "unverified",
            "checked_fields" => ["model fingerprint equals the workload's", "data hashes"],
            "unresolved_fields" => ["benchmark record: the matched-target screen of milestone M4 (the design notes under parity/) is the evidence for the target, not this run"],
            "reference_run_ids" => String[]
        ),
        "warnings" => vcat(
            warnings,
            mode == "hot" ? ["the hot run repeats the cold run's chains with the same seed in the same process; its draws equal the cold run's"] : String[],
            git.dirty ? ["the package's src/ had uncommitted changes when this record was made; the src tree hash identifies them"] : String[]
        )
    )
    return record
end

function main(path)
    request = JSON.parsefile(path; dicttype = Dict{String, Any})
    for (k, mode) in enumerate(request["modes"])
        output = request["outputs"][k]
        try
            run_mode(request, mode, output; compile_first = mode == "cold")
        catch err
            msg = sprint(showerror, err)
            status = startswith(msg, "model_mismatch") ? "model_mismatch" :
                err isa OutOfMemoryError ? "out_of_memory" : "engine_error"
            record = Dict{String, Any}(
                "schema_version" => "1.0.0", "run_id" => request["run_id"],
                "workload_id" => read_settings(request["workload_dir"])["workload_id"],
                "regime" => "exact_predictive",
                "seed_label" => read_settings(request["workload_dir"])["seed_label"],
                "status" => status, "started_at" => now_utc(), "finished_at" => now_utc(),
                "errors" => [
                    Dict(
                        "code" => "exception", "message" => first(msg, 2000),
                        "phase" => "worker", "details" => [first(sprint(Base.show_backtrace, catch_backtrace()), 4000)]
                    ),
                ],
                "engine" => Dict{String, Any}(
                    "id" => "julia-bart",
                    "version" => string(pkgversion(BayesianAdditiveRegressionTrees)),
                    "commit" => BARTBench.git_info().commit, "adapter_status" => "implemented",
                    "adapter_revision" => "m6-1", "adapter_sha256" => sha256_file(@__FILE__),
                    "language" => "Julia $(VERSION)", "license" => "MIT", "dependencies" => Any[],
                    "source_urls" => String[], "implemented_capabilities" => String[]
                ),
                "timings" => Any[], "subtimings" => Any[], "draws" => Any[], "diagnostics" => Any[],
                "metrics" => Any[], "proposal_counts" => Any[], "artifacts" => Any[],
                "resources" => resources_block(
                    peak_rss = Sys.maxrss(),
                    peak_rss_method = "Sys.maxrss() of the worker process"
                ),
                "warnings" => ["the worker raised an exception"]
            )
            write(output, JSON.json(record))
        end
    end
    return
end

main(ARGS[1])
