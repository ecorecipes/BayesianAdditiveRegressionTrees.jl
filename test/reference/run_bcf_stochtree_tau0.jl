# The StochTree tau0 rerun (the approved specification of the translation
# move of bcf's treatment intercept, section "The StochTree screen rerun";
# fit format 12). Run outside `Pkg.test()`:
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_bcf_stochtree_tau0.jl pilot
#
# Mode "pilot": the recorded engine pilot, written before the declaration.
# StochTree 0.4.5's bcf() on the workloads intercept and
# treatment_matrix_intercept of test/reference/bcf-stochtree-manifest.json
# (the same data generators and data seeds, the same matched priors), with
# the pilot seeds below, no burn-in and every keep_every-th draw kept, to
# measure the integrated autocorrelation time of tau_0 and the engine's
# escape from its start. It is not a comparison and gives no verdict.
# Writes test/reference/results/summary-bcf-stochtree-tau0-pilot.json.
#
# Mode "screen": the declared comparison of
# test/reference/bcf-stochtree-tau0-manifest.json (written after the pilot,
# before any comparison run). The package through bcf (the move always on),
# the engine through test/reference/adapters/stochtree_bcf_tau0.R, 16 runs
# per arm. Writes results/summary-bcf-stochtree-tau0-screen.json.
#
# Mode "internal": the manifest's supplementary package-internal check. The
# arm with the move is the screen's package arm (read from the screen's
# summary); the arm without it runs through _bcf_prepare(...; _tau0_update =
# :conditional), _run_chains and _bcf_assemble. Writes
# results/summary-bcf-stochtree-tau0-internal.json.
#
# Every margin, length, seed and rule of these two modes is the manifest's;
# nothing here chooses one. BCF_TAU0_WORKLOADS (comma-separated ids) limits
# a run.
#
# The engine is looked for in $BART_REFERENCE_DIR/r-lib (default
# test/reference/.env/r-lib). Work directories and traces go to
# test/reference/results/records/bcf-stochtree-tau0/ (git-ignored).

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs
using Statistics

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const ORIGINAL = JSON.parsefile(joinpath(HERE, "bcf-stochtree-manifest.json"))
const MODE = isempty(ARGS) ? "pilot" : ARGS[1]
const NTREES_MU, NTREES_TAU = 50, 20
const WORKLOADS = ["intercept", "treatment_matrix_intercept"]

reference_library() = joinpath(get(ENV, "BART_REFERENCE_DIR", joinpath(HERE, ".env")), "r-lib")
original_workload(id) = only(w for w in ORIGINAL["workloads"] if w["id"] == id)

# --- Data (the original manifest's generators, as in run_bcf_stochtree_screen.jl) ----

propensity_of(x1) = 0.2 .+ 0.6 .* x1

function workload_data(id, seed)
    rng = StableRNG(seed)
    if id == "intercept"
        n = 400
        x1, x2, u, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
        ps = propensity_of(x1)
        z = Float64.(u .< ps)
        y = 2 .* sin.(2pi .* x1) .+ x2 .+ (1 .+ x2) .* z .+ 0.5 .* e
        return (; x1, x2, z1 = z, z2 = zeros(n), y, pi = ps, q = 1, with_pi = true)
    elseif id == "treatment_matrix_intercept"
        n = 400
        x1, x2, z1, z2, e = rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n),
            randn(rng, n)
        y = 2 .* sin.(2pi .* x1) .+ (1 .+ x1) .* z1 .+ (x2 .- 1) .* z2 .+ 0.5 .* e
        return (; x1, x2, z1, z2, y, pi = fill(NaN, n), q = 2, with_pi = false)
    end
    error("unknown workload $id")
end

treatment(data) = data.q == 1 ? data.z1 : hcat(data.z1, data.z2)
covariates(data) = hcat(data.x1, data.x2)
prognostic_covariates(data) = data.with_pi ? hcat(data.x1, data.x2, data.pi) : covariates(data)

# The engine's matched settings (original manifest, conversion), computed
# from the package's own samplers exactly as the original runner does for a
# Gaussian outcome without random effects or a variance forest.
function engine_settings(data)
    X = prognostic_covariates(data)
    vy = var(data.y)
    mu = BARTSampler(X, data.y; ntrees = NTREES_MU, k = 2.0, seed = 1)
    s = Float64(mu.data.transform.scale)
    conv = s^2 / vy
    tau = BasisSampler(
        covariates(data), data.y, treatment(data); ntrees = NTREES_TAU,
        k = 2.0, alpha = 0.25, beta = 3.0, sigest = mu.sigest, seed = 1
    )
    L = tau.leaf_covariance
    all(L[i, j] == (i == j ? L[1, 1] : 0.0) for i in axes(L, 1), j in axes(L, 2)) ||
        error("the treatment leaf covariance is not a multiple of the identity")
    nu, lambda = mu.model.nu, mu.model.lambda
    V0 = BART._bcf_tau0_default_variance(data.y)
    return Pair{String, Any}[
        "treatment_columns" => data.q,
        "propensity" => data.with_pi ? "prognostic" : "none",
        "ntrees_mu" => NTREES_MU, "ntrees_tau" => NTREES_TAU,
        "leaf_mu" => Float64(mu.tau2) * conv, "leaf_tau" => L[1, 1] * conv,
        "sigma2_shape" => nu / 2, "sigma2_scale" => nu * lambda * conv / 2,
        "tau0_prior_var" => V0 / vy,
    ]
end

function write_work(work, data, settings; nburn, nmcmc, keep_every)
    mkpath(work)
    open(joinpath(work, "settings.tsv"), "w") do io
        for (k, v) in settings
            println(io, k, '\t', v)
        end
        println(io, "nburn\t", nburn)
        println(io, "nmcmc\t", nmcmc)
        println(io, "keep_every\t", keep_every)
    end
    return open(joinpath(work, "data.tsv"), "w") do io
        println(io, "x1\tx2\tz1\tz2\ty\tpi")
        for i in eachindex(data.y)
            println(
                io, join(
                    (
                        repr(data.x1[i]), repr(data.x2[i]), repr(data.z1[i]),
                        repr(data.z2[i]), repr(data.y[i]),
                        isnan(data.pi[i]) ? "NA" : repr(data.pi[i]),
                    ), '\t'
                )
            )
        end
    end
end

# One engine run per seed, `parallel` Rscript processes at a time (each with
# one thread). Returns, per seed, the run's functionals and, with
# `trace = true`, its tau0 trace (iterations, kept draws x q).
function run_engine_runs(work, seeds; trace = false, parallel = 8)
    env = copy(ENV)
    env["R_LIBS_USER"] = reference_library()
    env["R_LIBS_SITE"] = reference_library()
    delete!(env, "R_LIBS")
    env["OMP_NUM_THREADS"] = "1"
    adapter = joinpath(HERE, "adapters", "stochtree_bcf_tau0.R")
    results = asyncmap(seeds; ntasks = parallel) do seed
        out = joinpath(work, "engine-$seed.tsv")
        tr = joinpath(work, "trace-$seed.tsv")
        cmd = trace ? `Rscript $adapter $work $seed $out $tr` : `Rscript $adapter $work $seed $out`
        t = @elapsed run(setenv(cmd, env))
        values = Dict{String, Float64}()
        for line in readlines(out)[2:end]
            _, f, v = split(line, '\t')
            values[String(f)] = parse(Float64, v)
        end
        traced = nothing
        if trace
            lines = readlines(tr)[2:end]
            its = [parse(Int, split(l, '\t')[2]) for l in lines]
            draws = reduce(vcat, [permutedims(parse.(Float64, split(l, '\t')[3:end])) for l in lines])
            traced = (; iterations = its, draws)
        end
        (; seed, seconds = t, values, trace = traced)
    end
    return results
end

# --- Integrated autocorrelation time ------------------------------------------------

# Geyer's (1992) initial monotone sequence estimator of the integrated
# autocorrelation time tau = 1 + 2 sum_k rho_k of one chain: the sums of
# adjacent pairs of autocovariances (biased, divisor N), truncated at the
# first non-positive pair and made monotone non-increasing.
function geyer_iat(x::AbstractVector{<:Real})
    N = length(x)
    xc = x .- mean(x)
    acov(k) = sum(@view(xc[1:(N - k)]) .* @view(xc[(1 + k):N])) / N
    g0 = acov(0)
    total = -g0
    prev = Inf
    m = 0
    while 2m + 1 < N
        G = acov(2m) + acov(2m + 1)
        G <= 0 && break
        G = min(G, prev)
        total += 2G
        prev = G
        m += 1
    end
    return total / g0
end

# --- The pilot ----------------------------------------------------------------------

const PILOT_SEEDS = Dict("intercept" => 9001:9004, "treatment_matrix_intercept" => 9011:9014)
const PILOT_NMCMC, PILOT_KEEP = 20_000, 10          # 200,000 iterations, no burn-in
const PILOT_DISCARD = 20_000                        # iterations dropped before the IAT

function pilot()
    isdir(reference_library()) || error("no reference R library at $(reference_library())")
    records = joinpath(HERE, "results", "records", "bcf-stochtree-tau0", "pilot")
    summary = Dict{String, Any}(
        "label" => "pilot", "engine" => "stochtree 0.4.5",
        "julia" => string(VERSION), "original_manifest" => "test/reference/bcf-stochtree-manifest.json",
        "purpose" => "Recorded engine pilot of the tau0 rerun, before its declaration: the integrated autocorrelation time (IAT) of tau_0 and the escape from the start. Not a comparison, no verdict.",
        "design" => Dict(
            "num_burnin" => 0, "num_mcmc" => PILOT_NMCMC, "keep_every" => PILOT_KEEP,
            "iterations" => PILOT_NMCMC * PILOT_KEEP, "num_gfr" => 0, "num_threads" => 1,
            "iat_discard_iterations" => PILOT_DISCARD,
            "iat_estimator" => "Geyer (1992) initial monotone sequence estimator on the thinned trace after the discard, multiplied by keep_every (IAT in iterations; accurate when the IAT is much larger than keep_every)",
            "escape" => "the first kept iteration at which the trace reaches the pooled mean (the mean over every run of the draws after the discard), from the side of its first kept draw"
        ),
        "workloads" => Any[]
    )
    for id in WORKLOADS
        w = original_workload(id)
        data = workload_data(id, w["data_seed"])
        settings = engine_settings(data)
        work = joinpath(records, id)
        write_work(work, data, settings; nburn = 0, nmcmc = PILOT_NMCMC, keep_every = PILOT_KEEP)
        t = @elapsed runs = run_engine_runs(work, collect(PILOT_SEEDS[id]); trace = true)
        q = data.q
        names = q == 1 ? ["tau0"] : ["tau0_$j" for j in 1:q]
        keep = runs[1].trace.iterations .> PILOT_DISCARD
        rows = Any[]
        for (j, name) in enumerate(names)
            pooled = mean(vcat([r.trace.draws[keep, j] for r in runs]...))
            pooled_sd = std(vcat([r.trace.draws[keep, j] for r in runs]...))
            per_run = Any[]
            for r in runs
                x = r.trace.draws[:, j]
                its = r.trace.iterations
                post = x[keep]
                iat_thin = geyer_iat(post)
                side = sign(x[1] - pooled)
                k = findfirst(v -> sign(v - pooled) != side, x)
                blocks = [mean(x[(its .> b) .& (its .<= b + 20_000)]) for b in 0:20_000:(PILOT_NMCMC * PILOT_KEEP - 20_000)]
                push!(
                    per_run, Dict(
                        "seed" => r.seed, "first_kept_draw" => x[1],
                        "escape_iteration" => k === nothing ? nothing : its[k],
                        "mean_after_discard" => mean(post), "sd_after_discard" => std(post),
                        "iat_thinned" => iat_thin, "iat_iterations" => iat_thin * PILOT_KEEP,
                        "ess_after_discard" => length(post) / iat_thin,
                        "block_means_20000" => blocks
                    )
                )
            end
            push!(
                rows, Dict(
                    "functional" => name, "pooled_mean_after_discard" => pooled,
                    "pooled_sd_after_discard" => pooled_sd, "runs" => per_run,
                    "iat_iterations_max" => maximum(d["iat_iterations"] for d in per_run),
                    "iat_iterations_median" => median([d["iat_iterations"] for d in per_run])
                )
            )
            println(
                stderr, id, " ", name, ": pooled mean ", round(pooled; digits = 4),
                " sd ", round(pooled_sd; digits = 4), " IAT ",
                [round(Int, d["iat_iterations"]) for d in per_run], " escape ",
                [d["escape_iteration"] for d in per_run]
            )
        end
        ate_names = q == 1 ? ["ate"] : ["ate$j" for j in 1:q]
        push!(
            summary["workloads"], Dict(
                "id" => id, "data_seed" => w["data_seed"],
                "engine_seeds" => collect(PILOT_SEEDS[id]), "engine_settings" => Dict(settings),
                "wall_seconds" => t, "run_seconds" => [r.seconds for r in runs],
                "tau0" => rows,
                "run_means" => Dict(n => [r.values[n] for r in runs] for n in vcat(names, ate_names))
            )
        )
        println(stderr, id, ": ", round(t; digits = 1), " s")
    end
    path = joinpath(HERE, "results", "summary-bcf-stochtree-tau0-pilot.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

# --- The declared comparison and the internal check ---------------------------------

const MANIFEST_PATH = joinpath(HERE, "bcf-stochtree-tau0-manifest.json")

function seed_range(spec::AbstractString)
    m = match(r"^(\d+) to (\d+)$", spec)
    m === nothing && error("unknown seed range $spec")
    return parse(Int, m.captures[1]):parse(Int, m.captures[2])
end

# "num_burnin = 40000, num_mcmc = 17000, keep_every = 20" -> the three numbers.
function engine_lengths(spec::AbstractString)
    field(key) = parse(Int, match(Regex(key * " = (\\d+)"), spec).captures[1])
    return (;
        nburn = field("num_burnin"), nmcmc = field("num_mcmc"),
        keep_every = field("keep_every"),
    )
end

selected(id) = !haskey(ENV, "BCF_TAU0_WORKLOADS") || id in split(ENV["BCF_TAU0_WORKLOADS"], ",")

package_kwargs(data, seed) = (;
    propensity = data.with_pi ? data.pi : nothing,
    ntrees_mu = NTREES_MU, ntrees_tau = NTREES_TAU, treatment_intercept = true, seed = seed,
    ngfr = 0,
)

# Per-chain posterior means of tau0 (original units) and of the average effect.
function package_run_means(fit, data, nsave, nchains)
    cm(v) = vec(mean(reshape(v, nsave, nchains); dims = 1))
    s = Float64(fit.mu_data.transform.scale)
    V = Dict{String, Vector{Float64}}()
    a = ate(fit)
    if data.q == 1
        V["tau0"] = cm(fit.tau0[1, :] .* s)
        V["ate"] = cm(a)
    else
        for j in 1:data.q
            V["tau0_$j"] = cm(fit.tau0[j, :] .* s)
            V["ate$j"] = cm(a[:, j])
        end
    end
    return V
end

function compare(p::Vector{Float64}, e::Vector{Float64}, m::Float64)
    d = mean(p) - mean(e)
    se = sqrt(var(p) / length(p) + var(e) / length(e))
    verdict = (abs(d) + 2se <= m && se <= m / 4) ? "pass" :
        (abs(d) - 2se > m ? "fail" : "inconclusive")
    return Dict(
        "package" => mean(p), "engine" => mean(e), "difference" => d, "se" => se,
        "margin" => m, "verdict" => verdict, "n_package" => length(p), "n_engine" => length(e)
    )
end

workload_verdict(rows) = any(r -> r["verdict"] == "fail", rows) ? "fail" :
    all(r -> r["verdict"] == "pass", rows) ? "pass" : "inconclusive"

function screen()
    isdir(reference_library()) || error("no reference R library at $(reference_library())")
    M = JSON.parsefile(MANIFEST_PATH)
    pk = M["runs"]["package"]
    occursin("nchains = 16", pk) && occursin("nburn = 500", pk) && occursin("nsave = 1000", pk) ||
        error("the manifest's package arm is not the one this runner implements")
    nchains, nburn, nsave = 16, 500, 1000
    records = joinpath(HERE, "results", "records", "bcf-stochtree-tau0", "screen")
    summary = Dict{String, Any}(
        "manifest" => "test/reference/bcf-stochtree-tau0-manifest.json",
        "label" => "screen", "engine" => "stochtree 0.4.5", "julia" => string(VERSION),
        "threads" => Threads.nthreads(), "package" => Dict(
            "nchains" => nchains,
            "nburn" => nburn, "nsave" => nsave
        ), "workloads" => Any[]
    )
    for w in M["workloads"]
        id = w["id"]
        selected(id) || continue
        data = workload_data(id, w["data_seed"])
        t0 = time()
        fit = bcf(
            covariates(data), treatment(data), data.y;
            package_kwargs(data, w["package_seed"])..., nchains, nburn, nsave
        )
        fit.tau0_update === :translation || error("the package arm did not run the move")
        P = package_run_means(fit, data, nsave, nchains)
        tp = time() - t0
        fit = nothing
        GC.gc()
        settings = engine_settings(data)
        L = engine_lengths(M["runs"]["engine"][id])
        seeds = collect(seed_range(w["engine_seeds"]))
        work = joinpath(records, id)
        write_work(work, data, settings; L...)
        te = @elapsed runs = run_engine_runs(work, seeds)
        E = Dict(f => [r.values[f] for r in runs] for f in keys(runs[1].values))
        rows = Any[]
        println(
            stderr, id, " (package ", round(tp; digits = 1), " s, engine ",
            round(te; digits = 1), " s)"
        )
        for f in w["functionals"]
            fid = f["id"]
            r = compare(P[fid], E[fid], Float64(f["margin"]))
            r["functional"] = fid
            r["role"] = f["role"]
            push!(rows, r)
            println(
                stderr, "    ", rpad(fid, 8), " package ", round(r["package"]; digits = 4),
                " engine ", round(r["engine"]; digits = 4), " D ",
                round(r["difference"]; digits = 4), " SE ", round(r["se"]; digits = 4),
                " margin ", r["margin"], " ", r["verdict"]
            )
        end
        verdict = workload_verdict(rows)
        println(stderr, id, ": ", verdict)
        push!(
            summary["workloads"], Dict(
                "id" => id, "verdict" => verdict,
                "package_seed" => w["package_seed"], "engine_seeds" => seeds,
                "engine_lengths" => Dict(String(k) => v for (k, v) in pairs(L)),
                "engine_settings" => Dict(settings), "package_tau0_update" => "translation",
                "package_seconds" => tp, "engine_seconds" => te,
                "engine_run_seconds" => [r.seconds for r in runs],
                "arms" => Dict("P" => P, "E" => E), "functionals" => rows
            )
        )
    end
    path = joinpath(HERE, "results", "summary-bcf-stochtree-tau0-screen.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

function internal()
    M = JSON.parsefile(MANIFEST_PATH)
    C = M["supplementary_internal_check"]
    off = C["arm_off"]
    occursin("16 chains", off) && occursin("nburn = 50000", off) &&
        occursin("nsave = 1000", off) && occursin("nthin = 3000", off) &&
        occursin("package_seed + 100", off) ||
        error("the manifest's arm_off is not the one this runner implements")
    nchains, nburn, nsave, nthin = 16, 50_000, 1000, 3000
    screen_summary = JSON.parsefile(
        joinpath(
            HERE, "results",
            "summary-bcf-stochtree-tau0-screen.json"
        )
    )
    on_arms = Dict(w["id"] => w["arms"]["P"] for w in screen_summary["workloads"])
    summary = Dict{String, Any}(
        "manifest" => "test/reference/bcf-stochtree-tau0-manifest.json",
        "label" => "internal", "supplementary" => true, "julia" => string(VERSION),
        "threads" => Threads.nthreads(),
        "arm_on" => "the package arm of summary-bcf-stochtree-tau0-screen.json (bcf, move on, 16 x (500 + 1000))",
        "arm_off" => Dict(
            "tau0_update" => "conditional", "nchains" => nchains, "nburn" => nburn,
            "nsave" => nsave, "nthin" => nthin
        ), "workloads" => Any[]
    )
    for w in M["workloads"]
        id = w["id"]
        selected(id) || continue
        haskey(on_arms, id) || error("no screen result for $id")
        data = workload_data(id, w["data_seed"])
        seed = w["package_seed"] + 100
        t = @elapsed begin
            prep = BART._bcf_prepare(
                covariates(data), treatment(data), data.y;
                package_kwargs(data, seed)..., nchains, nburn, nsave, nthin,
                _tau0_update = :conditional
            )
            parts = BART._run_chains(c -> BART._bcf_run_chain(prep, c), prep.nchains)
            fit = BART._bcf_assemble(prep, parts)
        end
        fit.tau0_update === :conditional || error("the arm without the move ran the move")
        OFF = package_run_means(fit, data, nsave, nchains)
        prep = parts = fit = nothing
        GC.gc()
        rows = Any[]
        println(stderr, id, " (arm off ", round(t; digits = 1), " s)")
        for f in C["functionals"]
            f["workload"] == id || continue
            fid = f["id"]
            r = compare(Float64.(on_arms[id][fid]), OFF[fid], Float64(f["margin"]))
            r["on"] = pop!(r, "package")
            r["off"] = pop!(r, "engine")
            r["n_on"] = pop!(r, "n_package")
            r["n_off"] = pop!(r, "n_engine")
            r["functional"] = fid
            push!(rows, r)
            println(
                stderr, "    ", rpad(fid, 8), " on ", round(r["on"]; digits = 4),
                " off ", round(r["off"]; digits = 4), " D ", round(r["difference"]; digits = 4),
                " SE ", round(r["se"]; digits = 4), " margin ", r["margin"], " ", r["verdict"]
            )
        end
        verdict = workload_verdict(rows)
        println(stderr, id, ": ", verdict)
        push!(
            summary["workloads"], Dict(
                "id" => id, "verdict" => verdict, "seed_off" => seed,
                "off_seconds" => t, "arms" => Dict("on" => on_arms[id], "off" => OFF),
                "functionals" => rows
            )
        )
    end
    path = joinpath(HERE, "results", "summary-bcf-stochtree-tau0-internal.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

if MODE == "pilot"
    pilot()
elseif MODE == "screen"
    screen()
elseif MODE == "internal"
    internal()
elseif MODE == "lib"   # definitions only, for an interactive session
else
    error("unknown mode $MODE")
end
