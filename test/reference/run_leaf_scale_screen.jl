# The black-box screen of test/reference/leaf-scale-manifest.json: the
# package's sampled leaf variance (`bart(...; sample_leaf_scale = true)`)
# against StochTree 0.4.5's `sample_sigma2_leaf = TRUE`. Run outside
# `Pkg.test()`:
#
#     julia +1.13 --project=test/reference/runner -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 -t 8 --project=test/reference/runner test/reference/run_leaf_scale_screen.jl
#
# Writes test/reference/results/summary-leaf-scale-amendment1.json (the
# original run, nsave = 1000, is summary-leaf-scale-original.json). The work directory
# with the data and the engine's output goes to
# test/reference/results/records/leaf-scale/ (git-ignored). Every margin,
# length, seed and rule is the manifest's; nothing here chooses one.

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs
using Statistics

const HERE = @__DIR__
const MANIFEST = JSON.parsefile(joinpath(HERE, "leaf-scale-manifest.json"))
const SEEDS = 1:8
# Amendment 1 of the manifest: nsave 1000 -> 3000 (the original run was
# inconclusive on one functional's standard error).
const NBURN, NSAVE, NCHAINS = 500, 3000, 8
const NTREES = 50
const PROBES = [0.1, 0.3, 0.5, 0.7, 0.9]

reference_library() = joinpath(get(ENV, "BART_REFERENCE_DIR", joinpath(HERE, ".env")), "r-lib")

function screen_data()
    rng = StableRNG(20261201)
    n = 400
    x1 = rand(rng, n)
    x2 = rand(rng, n)
    e = randn(rng, n)
    y = 2 .* sin.(2pi .* x1) .+ x2 .+ 0.5 .* e
    return (; x1, x2, y)
end

probe_matrix() = hcat(PROBES, fill(0.5, length(PROBES)))

chain_means(draws::AbstractMatrix) = vec(mean(draws; dims = 1))   # nsave x nchains

function package_arm(data)
    X = hcat(data.x1, data.x2)
    fit = bart(
        X, data.y; ntrees = NTREES, nburn = NBURN, nsave = NSAVE, nchains = NCHAINS,
        seed = 20261201, sample_leaf_scale = true
    )
    f = predict(fit, probe_matrix(); draws = true)
    values = Dict{String, Vector{Float64}}()
    for q in eachindex(PROBES)
        values["f_x$(PROBES[q])"] = chain_means(f[:, :, q])
    end
    values["sigma"] = chain_means(fit.sigma)
    values["leaf_sd"] = chain_means(leaf_scale(fit) .* Float64(fit.data.transform.scale))
    return values, fit
end

# The engine's settings: its leaf-variance hyperparameters are twice the
# package's (it halves them) and, like the noise prior, on its standardized
# scale (variance var(y)), the package's being on its transformed scale
# (variance s^2).
function engine_settings(fit, data)
    model = fit.model
    conv = Float64(fit.data.transform.scale)^2 / var(data.y)
    nu, lambda = model.nu, model.lambda
    tau0 = 0.25 / (model.k^2 * model.ntrees)
    return [
        "ntrees" => NTREES, "leaf_shape" => 2 * model.leaf_variance_shape,
        "leaf_scale" => 2 * model.leaf_variance_scale * conv, "leaf_init" => tau0 * conv,
        "sigma2_shape" => nu / 2, "sigma2_scale" => nu * lambda * conv / 2,
    ]
end

function run_engine(work, settings, data)
    mkpath(work)
    open(joinpath(work, "settings.tsv"), "w") do io
        for (k, v) in settings
            println(io, k, '\t', v)
        end
        println(io, "seeds\t", join(SEEDS, ","))
        println(io, "nburn\t", NBURN)
        println(io, "nsave\t", NSAVE)
    end
    open(joinpath(work, "data.tsv"), "w") do io
        println(io, "x1\tx2\ty")
        for i in eachindex(data.y)
            println(io, repr(data.x1[i]), '\t', repr(data.x2[i]), '\t', repr(data.y[i]))
        end
    end
    open(joinpath(work, "probes.tsv"), "w") do io
        println(io, "x1\tx2")
        P = probe_matrix()
        for q in axes(P, 1)
            println(io, repr(P[q, 1]), '\t', repr(P[q, 2]))
        end
    end
    out = joinpath(work, "engine.tsv")
    env = copy(ENV)
    env["R_LIBS_USER"] = reference_library()
    env["R_LIBS_SITE"] = reference_library()
    delete!(env, "R_LIBS")
    env["OMP_NUM_THREADS"] = "1"
    run(
        setenv(
            `Rscript $(joinpath(HERE, "adapters", "stochtree_leaf_scale.R")) $work $out`,
            env
        )
    )
    values = Dict{String, Vector{Float64}}()
    for line in readlines(out)[2:end]
        _, f, v = split(line, '\t')
        push!(get!(values, String(f), Float64[]), parse(Float64, v))
    end
    return values
end

function margin(spec, package_value)
    spec isa Number && return Float64(spec)
    m = match(r"^(\d+) percent", spec)
    m === nothing && error("unknown margin $spec")
    return parse(Int, m.captures[1]) / 100 * abs(package_value)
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
    workload = only(MANIFEST["workloads"])
    data = screen_data()
    P, fit = package_arm(data)
    settings = engine_settings(fit, data)
    E = run_engine(
        joinpath(HERE, "results", "records", "leaf-scale", workload["id"]), settings,
        data
    )
    comparisons = Any[]
    for c in MANIFEST["comparisons"]
        rows = Any[]
        for f in workload["functionals"]
            r = compare(P[f["id"]], E[f["id"]], margin(f["margin"], mean(P[f["id"]])))
            r["functional"] = f["id"]
            push!(rows, r)
            println(
                stderr, "    ", rpad(f["id"], 8), " package ", round(r["package"]; digits = 4),
                " engine ", round(r["engine"]; digits = 4), " D ",
                round(r["difference"]; digits = 4), " SE ", round(r["se"]; digits = 4),
                " margin ", round(r["margin"]; digits = 4), " ", r["verdict"]
            )
        end
        verdicts = [r["verdict"] for r in rows]
        verdict = any(==("fail"), verdicts) ? "fail" :
            all(==("pass"), verdicts) ? "pass" : "inconclusive"
        println(stderr, c["id"], ": ", verdict, " (predicted ", c["predicted"], ")")
        push!(
            comparisons, Dict(
                "id" => c["id"], "predicted" => c["predicted"],
                "verdict" => verdict, "functionals" => rows
            )
        )
    end
    summary = Dict{String, Any}(
        "manifest" => "test/reference/leaf-scale-manifest.json",
        "engine" => "stochtree 0.4.5", "julia" => string(VERSION),
        "threads" => Threads.nthreads(), "engine_settings" => Dict(settings),
        "package_model_fingerprint" => fit.model_fingerprint, "arms" => Dict("P" => P, "E" => E),
        "comparisons" => comparisons
    )
    path = joinpath(HERE, "results", "summary-leaf-scale-amendment1.json")
    open(io -> JSON.print(io, summary, 2), path, "w")
    return println(stderr, "wrote ", path)
end

main()
