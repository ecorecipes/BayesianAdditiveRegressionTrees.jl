# The M9 equivalence screen of the package's soft-tree ensembles against
# SoftBart 1.0.3 (test/reference/m9-softbart-manifest.json): workload
# generators, both sides of each comparison, the exact posterior of the
# one-tree workloads, and the screen. Used by the short plan in
# test/reference/test_m9_softbart_oracles.jl and by the long runs of
# test/reference/run_m9_softbart_equivalence.jl.
#
# Every workload is generated here from a declared StableRNG seed and its
# digest checked against the manifest. The functionals are named so that
# OracleRunner.margin_for finds their margins: "f(...)", "sigma2",
# "tree_size", "variable_count[...]".

module M9SoftEquivalence

using BayesianAdditiveRegressionTrees
using JSON
using SHA
using StableRNGs: StableRNG
using ..OracleRunner
using ..M9SoftReference

const BART = BayesianAdditiveRegressionTrees
const MANIFEST_PATH = joinpath(@__DIR__, "m9-softbart-manifest.json")
const SCRIPT = joinpath(@__DIR__, "adapters", "softbart.R")
const PINNED = "1.0.3"

manifest() = JSON.parsefile(MANIFEST_PATH)

"The installed SoftBart version as R reports it, or `nothing`."
function engine_version()
    executable = OracleRunner.rscript()
    executable === nothing && return nothing
    script = "cat(tryCatch(as.character(utils::packageVersion('SoftBart')), " *
        "error = function(e) 'NA'))"
    out = try
        read(
            setenv(
                `$executable --no-save --no-restore -e $script`,
                OracleRunner.adapter_environment()
            ), String
        )
    catch
        return nothing
    end
    v = strip(out)
    return v == "NA" || isempty(v) ? nothing : String(v)
end

available() = engine_version() == PINNED

digest(values...) = bytes2hex(sha256(join((join(string.(vec(v)), ',') for v in values), ';')))

# ─── Workloads ──────────────────────────────────────────────────────────────

function _tiny_data(seed)
    rng = StableRNG(seed)
    n = 12
    X = rand(rng, n, 2)
    y = 0.2 .* (X[:, 1] .> 0.5) .+ 0.3 .* randn(rng, n)
    return X, y, [0.2 0.5; 0.5 0.5; 0.8 0.5]
end

friedman(x) = 10 * sin(pi * x[1] * x[2]) + 20 * (x[3] - 0.5)^2 + 10 * x[4] + 5 * x[5]

function _friedman_data(seed)
    rng = StableRNG(seed)
    n, p = 200, 10
    X = rand(rng, n, p)
    raw = [friedman(view(X, i, :)) + randn(rng) for i in 1:n]
    # Standardized here, so that both sides see the same numbers. `sum` is
    # SIMD-blocked, so its last bits depend on the vector width of the machine;
    # the standardized response declared in the manifest (computed on the
    # development Mac, arm64) is therefore stored in test/reference/data/ and
    # read from there when present. The digest check below still covers it.
    stored = joinpath(@__DIR__, "data", "m9-softbart-friedman-$(seed).txt")
    y = if isfile(stored)
        [reinterpret(Float64, parse(UInt64, line; base = 16)) for line in eachline(stored)]
    else
        m = sum(raw) / n
        s = sqrt(sum(abs2, raw .- m) / (n - 1))
        (raw .- m) ./ s
    end
    probes = fill(0.5, 5, p)
    probes[2, 1:2] .= (0.2, 0.8)
    probes[3, 3] = 0.9
    probes[4, 4] = 0.15
    probes[5, 1:5] .= (0.8, 0.7, 0.3, 0.6, 0.85)
    return X, y, probes
end

function _probit_data(seed)
    rng = StableRNG(seed)
    n = 300
    X = rand(rng, n, 2)
    latent(x) = 1.5 * sin(pi * x[1]) + (x[2] - 0.5) - 0.6
    y = [Int(rand(rng) < BART._normal_cdf(latent(view(X, i, :)))) for i in 1:n]
    probes = [0.1 0.5; 0.3 0.2; 0.5 0.5; 0.7 0.8; 0.9 0.5]
    return X, y, probes
end

"""
The data of a workload entry, with the digest of the generated data checked
against the manifest (`check = false` only to compute it for a declaration).
"""
function workload(entry; check::Bool = true)
    seed = Int(entry["generator_seed"])
    kind = entry["kind"]
    X, y, probes = kind == "tiny" ? _tiny_data(seed) :
        kind == "regression" ? _friedman_data(seed) :
        kind == "probit" ? _probit_data(seed) : error("unknown kind $kind")
    d = digest(X, y, probes)
    check && d != entry["data_sha256"] && error(
        "the generated data of $(entry["id"]) have " *
            "digest $d, the manifest declares $(entry["data_sha256"])"
    )
    return (kind = kind, X = X, y = y, probes = probes, digest = d, model = entry["model"])
end

# ─── The package's side ─────────────────────────────────────────────────────

chains_by_draws(a::AbstractMatrix) = permutedims(a)

function run_package(data, plan, seed_label)
    model = data.model
    run = (
        nburn = Int(plan["burn"]), nthin = Int(plan["thin"]), nsave = Int(plan["nsave"]),
        nchains = Int(plan["chains"]), seed = seed_label,
    )
    T = Int(model["ntrees"])
    series = Dict{String, Matrix{Float64}}()
    if data.kind == "probit"
        fit = bart_soft(
            data.X, data.y; outcome = ProbitOutcome(), ntrees = T, k = Float64(model["k"]),
            predictors = :ecdf, run...
        )
        p = predict(fit, data.probes; draws = true)
        for q in axes(data.probes, 1)
            series["f(P(y=1), probe $q)"] = chains_by_draws(p[:, :, q])
        end
    else
        fit = bart_soft(
            data.X, data.y; ntrees = T, alpha = Float64(model["alpha"]),
            beta = Float64(model["beta"]), width = Float64(model["width"]),
            bandwidth_rate = Float64(model["tau_rate"]),
            update_bandwidth = model["update_tau"], sparse = model["update_s"],
            update_sigma = model["update_sigma"], update_sigma_mu = model["update_sigma_mu"],
            sigma_hat = Float64(model["sigma_hat"]), sigma_mu = Float64(model["sigma_mu"]),
            predictors = :identity, standardize = false, run...
        )
        f = predict(fit, data.probes; draws = true)
        for q in axes(data.probes, 1)
            series["f(probe $q)"] = chains_by_draws(f[:, :, q])
        end
        model["update_sigma"] && (series["sigma2"] = chains_by_draws(fit.sigma .^ 2))
        series["tree_size"] = chains_by_draws(fit.nleaves ./ T)
        if data.kind == "regression"
            for j in axes(data.X, 2)
                series["variable_count[x$j]"] = chains_by_draws(Float64.(fit.varcounts[:, :, j]))
            end
        end
    end
    return series, fit
end

# ─── The engine's side ──────────────────────────────────────────────────────

function _tsv(path, A)
    return open(path, "w") do io
        for row in eachrow(A)
            println(io, join((repr(Float64(x)) for x in row), '\t'))
        end
    end
end

function run_engine(data, plan, seed_label, dir)
    mkpath(dir)
    model = data.model
    _tsv(joinpath(dir, "X.tsv"), data.X)
    _tsv(joinpath(dir, "y.tsv"), reshape(Float64.(data.y), :, 1))
    _tsv(joinpath(dir, "probes.tsv"), data.probes)
    settings = Pair{String, Any}[
        "model" => data.kind == "probit" ? "probit" : "forest",
        "chains" => plan["chains"], "burn" => plan["burn"], "thin" => plan["thin"],
        "nsave" => plan["nsave"], "seed_label" => seed_label, "ntrees" => model["ntrees"],
    ]
    if data.kind == "probit"
        push!(settings, "k" => model["k"])
    else
        for key in ("alpha", "beta", "width", "tau_rate", "sigma_hat", "sigma_mu")
            push!(settings, key => repr(Float64(model[key])))
        end
        for key in ("update_sigma", "update_sigma_mu", "update_s", "update_alpha", "update_tau")
            push!(settings, key => string(model[key]))
        end
    end
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (key, value) in settings
            println(io, key, '\t', value)
        end
    end
    executable = OracleRunner.rscript()
    log = IOBuffer()
    command = setenv(
        `$executable --no-save --no-restore $SCRIPT $dir`,
        OracleRunner.adapter_environment()
    )
    process = Base.run(pipeline(ignorestatus(command); stdout = log, stderr = log))
    success(process) || error("softbart.R failed:\n" * String(take!(log)))
    lines = readlines(joinpath(dir, "draws.tsv"))
    values = [parse.(Float64, replace.(split(line, '\t'), "NA" => "NaN")) for line in lines[2:end]]
    chains, nsave = Int(plan["chains"]), Int(plan["nsave"])
    length(values) == chains * nsave || error("the engine returned $(length(values)) draws")
    column(c) = permutedims(reshape([row[c] for row in values], nsave, chains))
    nq = size(data.probes, 1)
    series = Dict{String, Matrix{Float64}}()
    T = Int(model["ntrees"])
    if data.kind == "probit"
        for q in 1:nq
            series["f(P(y=1), probe $q)"] = column(2 + q)
        end
    else
        for q in 1:nq
            series["f(probe $q)"] = column(2 + q)
        end
        model["update_sigma"] && (series["sigma2"] = column(2 + nq + 1) .^ 2)
        series["tree_size"] = column(2 + nq + 3) ./ T
        if data.kind == "regression"
            for j in axes(data.X, 2)
                series["variable_count[x$j]"] = column(2 + nq + 3 + j)
            end
        end
    end
    realized = Dict(
        String(split(line, '\t')[1]) => String(strip(split(line, '\t')[2]))
            for line in readlines(joinpath(dir, "realized.tsv"))
    )
    return series, realized
end

# ─── Exact values (one-tree workloads) ─────────────────────────────────────

function exact_values(data)
    model = data.model
    tau = model["update_tau"] ? nothing : Float64(model["width"])
    ex = M9SoftReference.one_tree_posterior(
        data.X, data.y, data.probes;
        sigma = Float64(model["sigma_hat"]), sigma_mu = Float64(model["sigma_mu"]),
        alpha = Float64(model["alpha"]), beta = Float64(model["beta"]), tau = tau,
        rate = Float64(model["tau_rate"]), nc = tau === nothing ? 1000 : 2000, nu = 100
    )
    values = Dict{String, Float64}("tree_size" => 1 + ex.p_stump)
    for (q, v) in enumerate(ex.f)
        values["f(probe $q)"] = v
    end
    return values
end

"""
Run one workload with one plan: both sides, the exact values where they
exist, the screens and the realized settings. Returns a Dict for a summary.
"""
function compare_workload(entry, plan_name, seed_label, dir; manifest = manifest())
    plan = merge(manifest[plan_name], get(get(entry, "plans", Dict()), plan_name, Dict()))
    margins = Dict{String, Any}(plan["margins"])
    haskey(entry, "margins") && haskey(entry["margins"], plan_name) &&
        merge!(margins, entry["margins"][plan_name])
    data = workload(entry)
    policy = Dict{String, Any}(manifest["policy"])
    package, fit = run_package(data, plan, seed_label)
    engine, realized = run_engine(data, plan, seed_label, joinpath(dir, entry["id"]))
    comparisons = Dict{String, Any}()
    comparisons["package_vs_engine"] = OracleRunner.compare(
        package, collect(engine), margins,
        policy; label_a = "package", label_b = "softbart"
    )
    if data.kind == "tiny"
        exact = exact_values(data)
        comparisons["package_vs_exact"] = OracleRunner.compare(
            package, exact, margins, policy;
            label_a = "package", label_b = "exact"
        )
        comparisons["engine_vs_exact"] = OracleRunner.compare(
            engine, exact, margins, policy;
            label_a = "softbart", label_b = "exact"
        )
    end
    accept = Dict(String(k) => v for (k, v) in fit.acceptance)
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "realized" => realized,
        "package_acceptance" => accept, "comparisons" => comparisons,
        "expected" => entry["expected"]
    )
end

end # module
