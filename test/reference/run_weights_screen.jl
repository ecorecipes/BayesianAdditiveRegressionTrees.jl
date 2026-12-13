# The black-box screen of test/reference/weights-models-manifest.json: the
# package's observation weights in bart_basis and bcf against StochTree
# 0.4.5's observation_weights. Run outside `Pkg.test()`:
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_weights_screen.jl
#
# Writes test/reference/results/summary-weights-models-amendment1.json. The work
# directories with the data and the engine's output go to
# test/reference/results/records/weights/ (git-ignored). Every margin,
# length, seed and rule is the manifest's; nothing here chooses one.

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs
using Statistics

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const MANIFEST = JSON.parsefile(joinpath(HERE, "weights-models-manifest.json"))
const SEEDS = 1:8
const NBURN, NSAVE, NCHAINS = 500, 1000, 8

function reference_library()
    dir = get(ENV, "BART_REFERENCE_DIR", joinpath(HERE, ".env"))
    return joinpath(dir, "r-lib")
end

function run_engine(work, model_settings, data, probes)
    mkpath(work)
    open(joinpath(work, "settings.tsv"), "w") do io
        for (k, v) in model_settings
            println(io, k, '\t', v)
        end
        println(io, "seeds\t", join(SEEDS, ","))
        println(io, "nburn\t", NBURN)
        println(io, "nsave\t", NSAVE)
    end
    open(joinpath(work, "data.tsv"), "w") do io
        println(io, "x\tz\ty\tw")
        for i in eachindex(data.y)
            println(
                io, repr(data.x[i]), '\t', repr(data.z[i]), '\t', repr(data.y[i]), '\t',
                repr(data.w[i])
            )
        end
    end
    if probes !== nothing
        open(joinpath(work, "probes.tsv"), "w") do io
            println(io, "x")
            foreach(p -> println(io, repr(p)), probes)
        end
    end
    out = joinpath(work, "engine.tsv")
    env = copy(ENV)
    env["R_LIBS_USER"] = reference_library()
    env["R_LIBS_SITE"] = reference_library()
    delete!(env, "R_LIBS")
    env["OMP_NUM_THREADS"] = "1"
    cmd = `Rscript $(joinpath(HERE, "adapters", "stochtree_weights.R")) $work $out`
    run(setenv(cmd, env))
    values = Dict{String, Vector{Float64}}()
    for line in readlines(out)[2:end]
        _, f, v = split(line, '\t')
        push!(get!(values, String(f), Float64[]), parse(Float64, v))
    end
    return values
end

# Per-chain posterior means.
chain_means(draws::AbstractMatrix) = vec(mean(draws; dims = 1))   # nsave x nchains

function basis_data()
    rng = StableRNG(20261130)
    n = 400
    x = rand(rng, n)
    z = 2 .* rand(rng, n) .- 1
    e = randn(rng, n)
    a = isodd.(1:n)
    beta = ifelse.(a, 2.0, -1.0)
    y = 1 .+ 0.5 .* sin.(2pi .* x) .+ beta .* z .+ 0.3 .* e
    w = ifelse.(a, 4.0, 1.0)
    return (; x, z, y, w)
end

function bcf_data()
    rng = StableRNG(20261131)
    n = 400
    x = rand(rng, n)
    z = Float64.(rand(rng, n) .< 0.5)
    e = randn(rng, n)
    a = isodd.(1:n)
    tau = ifelse.(a, 2.0, -1.0)
    y = sin.(2pi .* x) .+ tau .* z .+ 0.3 .* e
    w = ifelse.(a, 4.0, 1.0)
    return (; x, z, y, w)
end

const PROBES = [0.1, 0.3, 0.5, 0.7, 0.9]

function package_basis(data, weights)
    X = reshape(data.x, :, 1)
    B = hcat(ones(length(data.x)), data.z)
    sd2 = var(data.y)
    fit = bart_basis(
        X, data.y, B; ntrees = 20, nburn = NBURN, nsave = NSAVE,
        nchains = NCHAINS, seed = 20261130, weights = weights,
        leaf_covariance = Matrix(sd2 / 20 * BART.I(2))
    )
    P = reshape(PROBES, :, 1)
    one = predict(fit, P, hcat(ones(5), ones(5)); draws = true)
    zero = predict(fit, P, hcat(ones(5), zeros(5)); draws = true)
    values = Dict{String, Vector{Float64}}()
    for q in 1:5
        values["slope_x$(PROBES[q])"] = chain_means(one[:, :, q] .- zero[:, :, q])
    end
    values["sigma"] = chain_means(fit.sigma)
    return values
end

function basis_engine_settings(data)
    X = reshape(data.x, :, 1)
    B = hcat(ones(length(data.x)), data.z)
    s = BasisSampler(X, data.y, B; ntrees = 20, seed = 1)
    sd2 = var(data.y)
    scale2 = Float64(s.data.transform.scale)^2
    nu, lambda = s.model.nu, s.model.lambda
    return [
        "model" => "bart_basis", "ntrees" => 20, "leaf_variance" => 1 / 20,
        "sigma2_shape" => nu / 2, "sigma2_scale" => nu * lambda * scale2 / (2 * sd2),
    ]
end

function package_bcf(data, weights)
    X = reshape(data.x, :, 1)
    fit = bcf(
        X, data.z, data.y; propensity = fill(0.5, length(data.y)), ntrees_mu = 50,
        ntrees_tau = 20, nburn = NBURN, nsave = NSAVE, nchains = NCHAINS, seed = 20261131,
        weights = weights
    )
    a = reshape(ate(fit), NSAVE, NCHAINS)
    return Dict("ate" => chain_means(a), "sigma" => chain_means(fit.sigma))
end

function bcf_engine_settings(data)
    X = reshape(data.x, :, 1)
    Xmu = hcat(X, fill(0.5, length(data.y)))
    mu = BARTSampler(Xmu, data.y; ntrees = 50, k = 2.0, seed = 1)
    tau = BasisSampler(
        X, data.y, data.z; ntrees = 20, k = 2.0, alpha = 0.25, beta = 3.0,
        sigest = mu.sigest, seed = 1
    )
    sd2 = var(data.y)
    scale2 = Float64(mu.data.transform.scale)^2
    nu, lambda = mu.model.nu, mu.model.lambda
    return [
        "model" => "bcf", "ntrees_mu" => 50, "ntrees_tau" => 20,
        "leaf_variance_mu" => Float64(mu.tau2) * scale2 / sd2,
        "leaf_variance_tau" => tau.leaf_covariance[1, 1] * scale2 / sd2,
        # Amendment 1: the engine's unweighted global treatment intercept off.
        "sample_intercept" => "false",
        "sigma2_shape" => nu / 2, "sigma2_scale" => nu * lambda * scale2 / (2 * sd2),
    ]
end

function margin(spec, package_value)
    spec isa Number && return Float64(spec)
    occursin("5 percent", spec) || error("unknown margin $spec")
    return 0.05 * abs(package_value)
end

function compare(p::Vector{Float64}, e::Vector{Float64}, m::Float64)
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
    records = joinpath(HERE, "results", "records", "weights")
    summary = Dict{String, Any}(
        "manifest" => "test/reference/weights-models-manifest.json",
        "engine" => "stochtree 0.4.5", "julia" => string(VERSION),
        "threads" => Threads.nthreads(), "workloads" => Any[]
    )
    for workload in MANIFEST["workloads"]
        id = workload["id"]
        basis = workload["model"] == "bart_basis"
        data = basis ? basis_data() : bcf_data()
        settings = basis ? basis_engine_settings(data) : bcf_engine_settings(data)
        package = basis ? package_basis : package_bcf
        arms = Dict(
            "P_w" => package(data, data.w),
            "P_inv" => package(data, 1 ./ data.w),
            "E_w" => run_engine(
                joinpath(records, id, "E_w"), settings, data,
                basis ? PROBES : nothing
            ),
            "E_inv" => run_engine(
                joinpath(records, id, "E_inv"), settings,
                merge(data, (; w = 1 ./ data.w)), basis ? PROBES : nothing
            )
        )
        comparisons = Any[]
        for c in MANIFEST["comparisons"]
            P, E = arms[c["package"]], arms[c["engine"]]
            rows = Any[]
            for f in workload["functionals"]
                r = compare(P[f["id"]], E[f["id"]], margin(f["margin"], mean(P[f["id"]])))
                r["functional"] = f["id"]
                push!(rows, r)
            end
            verdicts = [r["verdict"] for r in rows]
            verdict = any(==("fail"), verdicts) ? "fail" :
                all(==("pass"), verdicts) ? "pass" : "inconclusive"
            push!(
                comparisons, Dict(
                    "id" => c["id"], "package" => c["package"],
                    "engine" => c["engine"], "predicted" => c["predicted"], "verdict" => verdict,
                    "functionals" => rows
                )
            )
            println(stderr, id, " ", c["id"], ": ", verdict, " (predicted ", c["predicted"], ")")
            for r in rows
                println(
                    stderr, "    ", rpad(r["functional"], 12), " package ",
                    round(r["package"]; digits = 4), " engine ", round(r["engine"]; digits = 4),
                    " D ", round(r["difference"]; digits = 4), " SE ",
                    round(r["se"]; digits = 4), " margin ", round(r["margin"]; digits = 4),
                    " ", r["verdict"]
                )
            end
        end
        push!(
            summary["workloads"], Dict(
                "id" => id, "engine_settings" => Dict(settings),
                "arms" => arms, "comparisons" => comparisons
            )
        )
    end
    # The original run (before amendment 1) is summary-weights-models-original.json.
    path = joinpath(HERE, "results", "summary-weights-models-amendment1.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

main()
