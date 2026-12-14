# The black-box P2 screen of test/reference/bcf-r-manifest.json: the
# package's bcf (include_pi, x_moderate, the half-Cauchy and half-normal
# scales, backlog gap 3) against R's bcf 2.0.2. Run outside `Pkg.test()`:
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 3 --project=test/reference/runner test/reference/run_bcf_r_screen.jl [label]
#
# The engine is looked for in $BART_REFERENCE_DIR/r-lib (default
# test/reference/.env/r-lib). At most BCF_R_PROCESSES (default 3) engine
# chains run at once, each in its own R process. Writes
# test/reference/results/summary-bcf-r-<label>.json (label "original" by
# default); the work directories with the data and the engine's per-chain
# output go to test/reference/results/records/bcf-r/ (git-ignored). Every
# margin, length, seed and rule is the manifest's; nothing here chooses one.
# Labels: "original" (the declared run, every workload, nsave = 4000) and
# "amendment1" (the manifest's amendment 1: six workloads with nsave =
# 16000). The environment variable BCF_SCREEN_WORKLOADS (comma-separated
# ids) limits a run further.

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs
using Statistics
using LinearAlgebra

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const MANIFEST = JSON.parsefile(joinpath(HERE, "bcf-r-manifest.json"))
const LABEL = isempty(ARGS) ? "original" : ARGS[1]
LABEL in ("original", "amendment1", "smoke") || error("unknown label $LABEL")
const SEEDS = 1:8
# "smoke" checks the plumbing with 20 + 20 sweeps; its summary is not a
# result and is written to the records directory only.
# Amendment 1 of the manifest: nsave 4000 -> 16000 for six workloads.
const NBURN, NSAVE, NCHAINS = LABEL == "smoke" ? (20, 20, 8) :
    LABEL == "amendment1" ? (1000, 16000, 8) : (1000, 4000, 8)
const LABEL_WORKLOADS = LABEL == "amendment1" ?
    [
        "default", "tauscale_only", "pi_moderate", "pi_both", "pi_none",
        "x_moderate",
    ] : nothing
const NTREES_MU, NTREES_TAU = 200, 50
const NU, Q = 3.0, 0.9
const BCF_MEDIAN = 0.674   # bcf's constant for the median of |N(0, 1)| (the note)
const PROCESSES = parse(Int, get(ENV, "BCF_R_PROCESSES", "3"))

reference_library() = joinpath(get(ENV, "BART_REFERENCE_DIR", joinpath(HERE, ".env")), "r-lib")

# --- Data (the manifest's generator) --------------------------------------------

propensity_of(x1) = 0.2 .+ 0.6 .* x1

function screen_data(seed)
    rng = StableRNG(seed)
    n = 500
    x1, x2, x3, u, e = rand(rng, n), rand(rng, n), rand(rng, n), rand(rng, n), randn(rng, n)
    ps = propensity_of(x1)
    z = Float64.(u .< ps)
    y = 2 .* sin.(2pi .* x1) .+ x3 .+ (1 .+ x2) .* z .+ 0.5 .* e
    return (; X = hcat(x1, x2, x3), x1, x2, x3, z, y, pi = ps)
end

# (id, kind, x1, x2, x3) of the six probes.
const PROBES = [
    ("mu_x0.1", "mu", 0.1, 0.5, 0.5), ("mu_x0.5", "mu", 0.5, 0.5, 0.5),
    ("mu_x0.9", "mu", 0.9, 0.5, 0.5), ("cate_x0.1", "cate", 0.5, 0.1, 0.5),
    ("cate_x0.5", "cate", 0.5, 0.5, 0.5), ("cate_x0.9", "cate", 0.5, 0.9, 0.5),
]

# --- Settings -------------------------------------------------------------------

settings_of(w) = w["settings"]
include_pi(w) = Symbol(settings_of(w)["include_pi"])
pi_in_mu(w) = include_pi(w) in (:control, :both)
pi_in_tau(w) = include_pi(w) in (:moderate, :both)
muscale(w) = settings_of(w)["muscale"]
moderate_columns(w) = settings_of(w)["x_moderate"] == "X" ? [1, 2, 3] : [2]
moderate_names(w) = settings_of(w)["x_moderate"] == "X" ? "x1,x2,x3" : "x2"
x_moderate(w, data) = settings_of(w)["x_moderate"] == "X" ? nothing :
    data.X[:, moderate_columns(w)]
prognostic_covariates(w, data) = pi_in_mu(w) ? hcat(data.X, data.pi) : data.X

# The manifest's sigest: the residual standard deviation sqrt(RSS / (n - p))
# of the least-squares fit of y on an intercept, z and the prognostic
# forest's covariates.
function screen_sigest(w, data)
    D = hcat(ones(length(data.y)), data.z, prognostic_covariates(w, data))
    beta = D \ data.y
    r = data.y .- D * beta
    return sqrt(sum(abs2, r) / (size(D, 1) - size(D, 2)))
end

# k_mu and k_tau that give the package bcf's leaf standard deviations in
# response units (manifest, conversion, scales). The package's transform
# scale is the range of y.
function screen_ks(data)
    s = maximum(data.y) - minimum(data.y)
    sdy = std(data.y)
    return (; s, sdy, k_mu = s / (4 * sdy), k_tau = 0.5 * s * BCF_MEDIAN / (BART._HALF_NORMAL_MEDIAN * sdy))
end

function package_fit(w, data)
    ks = screen_ks(data)
    hc = settings_of(w)["half_cauchy_update"]
    kw = Dict{Symbol, Any}(
        :ntrees_mu => NTREES_MU, :ntrees_tau => NTREES_TAU,
        :k_mu => ks.k_mu, :k_tau => ks.k_tau, :nu => NU, :calibration_q => Q,
        :sigest => screen_sigest(w, data), :nburn => NBURN, :nsave => NSAVE, :nthin => 1,
        :nchains => NCHAINS, :seed => w["package_seed"], :ngfr => 0,
        :include_pi => include_pi(w), :sample_leaf_scale_tau => :half_normal
    )
    if muscale(w)
        kw[:sample_leaf_scale_mu] = :half_cauchy
        kw[:half_cauchy_update] = Symbol(hc)
    end
    xm = x_moderate(w, data)
    xm === nothing || (kw[:x_moderate] = xm)
    return bcf(
        data.X, data.z, data.y; propensity = include_pi(w) === :none ? nothing : data.pi,
        kw...
    )
end

# The engine's matched settings, with the checks of the conversion.
function engine_settings(w, data, fit)
    ks = screen_ks(data)
    s = Float64(fit.mu_data.transform.scale)
    isapprox(s, ks.s; rtol = 1.0e-12) || error("the package's transform scale $s is not the range $(ks.s)")
    Xmu = prognostic_covariates(w, data)
    mu = BARTSampler(
        Xmu, data.y; ntrees = NTREES_MU, k = ks.k_mu, nu = NU, calibration_q = Q,
        sigest = screen_sigest(w, data), seed = 1
    )
    # Prognostic leaf standard deviation in response units: bcf's 2 sd(y) / sqrt(200).
    target_mu = 2 * ks.sdy / sqrt(NTREES_MU)
    isapprox(sqrt(Float64(mu.tau2)) * s, target_mu; rtol = 1.0e-12) ||
        error("prognostic leaf sd $(sqrt(Float64(mu.tau2)) * s) != $target_mu")
    # Treatment leaf standard deviation of tau~ (half-normal): bcf's
    # (sd(y) / 0.674) / sqrt(50).
    Xtau0 = x_moderate(w, data) === nothing ? data.X : x_moderate(w, data)
    Xtau = pi_in_tau(w) ? hcat(Xtau0, data.pi) : Xtau0
    basis = [t == 1.0 ? 0.5 : -0.5 for t in data.z]
    tau = BasisSampler(
        Xtau, data.y, basis; ntrees = NTREES_TAU,
        k = ks.k_tau * BART._HALF_NORMAL_MEDIAN, alpha = 0.25, beta = 3.0,
        sigest = mu.sigest, seed = 1
    )
    target_tau = ks.sdy / BCF_MEDIAN / sqrt(NTREES_TAU)
    isapprox(sqrt(tau.leaf_covariance[1, 1]) * s, target_tau; rtol = 1.0e-12) ||
        error("treatment leaf sd $(sqrt(tau.leaf_covariance[1, 1]) * s) != $target_tau")
    # The fit's own record of the leaf scales: with the half-Cauchy scale,
    # mu_leaf_variance = m^2 s0^2 / delta; with the half-normal scale,
    # tau_leaf_variance = (b1 - b0)^2 d^2.
    if muscale(w)
        base = fit.mu_leaf_variance .* fit.mu_precision ./ fit.mu_multiplier .^ 2
        maximum(abs.(base ./ Float64(mu.tau2) .- 1)) < 1.0e-9 ||
            error("the fit's prognostic base leaf variance differs from the sampler's")
    end
    d2 = fit.tau_leaf_variance ./ (fit.b1 .- fit.b0) .^ 2
    maximum(abs.(d2 ./ tau.leaf_covariance[1, 1] .- 1)) < 1.0e-9 ||
        error("the fit's treatment leaf variance differs from the sampler's")
    # The noise prior: bcf's lambda on its standardized scale.
    lambda_engine = Float64(mu.model.lambda) * s^2 / ks.sdy^2
    return Pair{String, Any}[
        "include_pi" => String(include_pi(w)),
        "use_muscale" => muscale(w) ? "true" : "false", "use_tauscale" => "true",
        "x_moderate" => moderate_names(w), "ntree_control" => NTREES_MU,
        "ntree_moderate" => NTREES_TAU, "nu" => NU, "lambda" => lambda_engine,
        "nburn" => NBURN, "nsim" => NSAVE, "package_k_mu" => ks.k_mu,
        "package_k_tau" => ks.k_tau, "package_sigest" => screen_sigest(w, data),
        "package_lambda_transformed" => Float64(mu.model.lambda),
    ]
end

# --- The package's functionals ---------------------------------------------------

chain_means(draws::AbstractVector) = vec(mean(reshape(draws, NSAVE, NCHAINS); dims = 1))
chain_means(draws::AbstractMatrix) = vec(mean(draws; dims = 1))   # nsave x nchains

function package_values(w, data, fit)
    V = Dict{String, Vector{Float64}}()
    for (id, kind, x1, x2, x3) in PROBES
        P = [x1 x2 x3]
        pr = [only(propensity_of([x1]))]
        if kind == "mu"
            xm = x_moderate(w, data) === nothing ? nothing : P[:, moderate_columns(w)]
            d = predict(
                fit, P, [0.0]; propensity = include_pi(w) === :none ? nothing : pr,
                x_moderate = xm, draws = true
            )   # nsave x nchains x 1
            V[id] = chain_means(d[:, :, 1])
        else
            Pt = P[:, moderate_columns(w)]
            c = cate(fit, Pt; propensity = pi_in_tau(w) ? pr : nothing)
            V[id] = chain_means(c[1, :])
        end
    end
    V["ate"] = chain_means(ate(fit))
    V["sigma"] = chain_means(fit.sigma)
    muscale(w) && (V["abs_m"] = chain_means(abs.(fit.mu_multiplier)))
    V["abs_b"] = chain_means(abs.(fit.b1 .- fit.b0))
    return V
end

# --- The engine ----------------------------------------------------------------------

function write_inputs(work, w, data, settings)
    mkpath(work)
    open(joinpath(work, "settings.tsv"), "w") do io
        for (k, v) in settings
            println(io, k, '\t', v)
        end
    end
    open(joinpath(work, "data.tsv"), "w") do io
        println(io, "x1\tx2\tx3\tz\ty\tpi")
        for i in eachindex(data.y)
            println(
                io, join(
                    (
                        repr(data.x1[i]), repr(data.x2[i]), repr(data.x3[i]),
                        repr(data.z[i]), repr(data.y[i]), repr(data.pi[i]),
                    ), '\t'
                )
            )
        end
    end
    return open(joinpath(work, "probes.tsv"), "w") do io
        println(io, "id\tkind\tx1\tx2\tx3\tpi")
        for (id, kind, x1, x2, x3) in PROBES
            println(
                io, join(
                    (
                        id, kind, repr(x1), repr(x2), repr(x3),
                        repr(only(propensity_of([x1]))),
                    ), '\t'
                )
            )
        end
    end
end

function engine_env()
    env = copy(ENV)
    env["R_LIBS_USER"] = reference_library()
    env["R_LIBS_SITE"] = reference_library()
    delete!(env, "R_LIBS")
    env["OMP_NUM_THREADS"] = "1"
    return env
end

# Every (workload, seed) chain of the engine, PROCESSES at a time.
function run_engine_chains(jobs)
    adapter = joinpath(HERE, "adapters", "bcf_r.R")
    env = engine_env()
    times = Dict{Tuple{String, Int}, Float64}()
    lk = ReentrantLock()
    asyncmap(jobs; ntasks = PROCESSES) do (id, work, seed)
        out = joinpath(work, "engine-$seed.tsv")
        t = @elapsed run(
            pipeline(
                setenv(`Rscript $adapter $work $seed $out`, env);
                stdout = joinpath(work, "engine-$seed.log"), stderr = joinpath(work, "engine-$seed.log")
            )
        )
        lock(lk) do
            times[(id, seed)] = t
        end
        println(stderr, "    engine ", id, " seed ", seed, ": ", round(t; digits = 1), " s")
    end
    return times
end

function read_engine(work)
    values = Dict{String, Vector{Float64}}()
    for seed in SEEDS
        for line in readlines(joinpath(work, "engine-$seed.tsv"))[2:end]
            _, f, v = split(line, '\t')
            push!(get!(values, String(f), Float64[]), parse(Float64, v))
        end
    end
    return values
end

# --- Decision ------------------------------------------------------------------------

function margin(spec, package_value)
    spec isa Number && return Float64(spec)
    m = match(r"^(\d+) percent", spec)
    m === nothing && error("unknown margin $spec")
    return parse(Int, m.captures[1]) / 100 * abs(package_value)
end

function compare(p::Vector{Float64}, e::Vector{Float64}, m::Float64)
    length(p) == NCHAINS && length(e) == length(SEEDS) || error("wrong number of chains")
    d = mean(p) - mean(e)
    se = sqrt(var(p) / length(p) + var(e) / length(e))
    verdict = (abs(d) + 2se <= m && se <= m / 4) ? "pass" :
        (abs(d) - 2se > m ? "fail" : "inconclusive")
    return Dict(
        "package" => mean(p), "engine" => mean(e), "difference" => d, "se" => se,
        "margin" => m, "verdict" => verdict
    )
end

function main()
    isdir(reference_library()) || error("no reference R library at $(reference_library())")
    only_ids = haskey(ENV, "BCF_SCREEN_WORKLOADS") ? split(ENV["BCF_SCREEN_WORKLOADS"], ",") :
        LABEL_WORKLOADS
    records = joinpath(HERE, "results", "records", "bcf-r", LABEL)
    data = screen_data(MANIFEST["data"]["data_seed"])
    workloads = [w for w in MANIFEST["workloads"] if only_ids === nothing || w["id"] in only_ids]
    t_start = time()
    # The package: one fit per workload (8 chains on the threads available).
    package = Dict{String, Any}()
    for w in workloads
        id = w["id"]
        t = @elapsed fit = package_fit(w, data)
        P = package_values(w, data, fit)
        S = engine_settings(w, data, fit)
        write_inputs(joinpath(records, id), w, data, S)
        package[id] = (; P, S, seconds = t)
        println(stderr, "package ", id, ": ", round(t; digits = 1), " s")
    end
    # The engine: 8 chains per workload, PROCESSES R processes at once.
    jobs = [(w["id"], joinpath(records, w["id"]), seed) for w in workloads for seed in SEEDS]
    t_engine = @elapsed times = run_engine_chains(jobs)
    summary = Dict{String, Any}(
        "manifest" => "test/reference/bcf-r-manifest.json",
        "label" => LABEL, "engine" => "bcf 2.0.2 (R $(readchomp(`Rscript -e 'cat(as.character(getRversion()))'`)))",
        "julia" => string(VERSION), "threads" => Threads.nthreads(), "r_processes" => PROCESSES,
        "nburn" => NBURN, "nsave" => NSAVE, "nchains" => NCHAINS,
        "engine_seeds" => collect(SEEDS), "engine_wall_seconds" => t_engine,
        "total_wall_seconds" => time() - t_start, "workloads" => Any[]
    )
    byid = Dict(c["workload"] => c for c in MANIFEST["comparisons"])
    functionals = MANIFEST["functionals"]
    for w in workloads
        id = w["id"]
        P, S = package[id].P, package[id].S
        E = read_engine(joinpath(records, id))
        checks = Dict(
            "check_tau_scale" => maximum(E["check_tau_scale"]),
            "check_yhat" => maximum(E["check_yhat"])
        )
        rows = Any[]
        println(stderr, id)
        for f in functionals
            fid = f["id"]
            fid == "abs_m" && !muscale(w) && continue
            (haskey(P, fid) && haskey(E, fid)) || error("functional $fid missing in an arm")
            r = compare(P[fid], E[fid], margin(f["margin"], mean(P[fid])))
            r["functional"] = fid
            push!(rows, r)
            println(
                stderr, "    ", rpad(fid, 10), " package ", round(r["package"]; digits = 4),
                " engine ", round(r["engine"]; digits = 4), " D ",
                round(r["difference"]; digits = 4), " SE ", round(r["se"]; digits = 4),
                " margin ", round(r["margin"]; digits = 4), " ", r["verdict"]
            )
        end
        verdicts = [r["verdict"] for r in rows]
        verdict = any(==("fail"), verdicts) ? "fail" :
            all(==("pass"), verdicts) ? "pass" : "inconclusive"
        c = byid[id]
        println(stderr, id, ": ", verdict, " (predicted ", c["predicted"], ")")
        push!(
            summary["workloads"], Dict(
                "id" => id, "predicted" => c["predicted"],
                "verdict" => verdict, "engine_settings" => Dict(S),
                "package_seconds" => package[id].seconds,
                "engine_chain_seconds" => [times[(id, s)] for s in SEEDS],
                "engine_checks" => checks,
                "arms" => Dict("P" => P, "E" => Dict(k => v for (k, v) in E if !startswith(k, "check_"))),
                "functionals" => rows
            )
        )
    end
    path = LABEL == "smoke" ? joinpath(records, "summary-smoke.json") :
        joinpath(HERE, "results", "summary-bcf-r-$LABEL.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

main()
