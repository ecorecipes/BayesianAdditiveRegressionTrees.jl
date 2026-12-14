# The M9 equivalence screen of the categorical-subset model against flexBART
# 2.0.6: workload generators, the package's side and the engine's side of each
# comparison (test/reference/m9-flexbart-manifest.json). Used by the short
# plan in test/reference/test_m9_flexbart_oracles.jl and by the long runs of
# test/reference/run_m9_flexbart.jl.
#
# Every workload is generated here from a declared StableRNG seed; the
# manifest records the SHA-256 of the training and probe tables as written
# for the engine, and `workload(entry)` checks it. Both sides get the same
# number of trees, tree-prior parameters, leaf scales, sigest (standardised)
# and nu = 3, sigquant = 0.9; the engine runs with sparse = FALSE. The
# functionals are named so that OracleRunner.margin_for finds their margins:
# "f(...)" (regression function and coefficient functions), "sigma2",
# "tree_size" (mean leaves per tree over all ensembles).

module M9FlexBART

using BayesianAdditiveRegressionTrees
using JSON
using SHA
using StableRNGs: StableRNG
using ..OracleRunner

const BART = BayesianAdditiveRegressionTrees
const MANIFEST_PATH = joinpath(@__DIR__, "m9-flexbart-manifest.json")
# Backlog gap 5: the sparse prior, binary outcomes and the variance ensemble.
const ADDENDUM_MANIFEST_PATH = joinpath(@__DIR__, "m9-flexbart-addendum1-manifest.json")
const SCRIPT = joinpath(@__DIR__, "adapters", "flexbart_m9.R")
const PINNED = "2.0.6"

manifest(path = MANIFEST_PATH) = JSON.parsefile(path)

# ─── Workloads ──────────────────────────────────────────────────────────────

labels(prefix, K) = [string(prefix, lpad(k, 2, '0')) for k in 1:K]

# Balanced levels in random order.
function balanced(rng, levels, n)
    v = repeat(levels, cld(n, length(levels)))[1:n]
    for i in n:-1:2
        j = rand(rng, 1:i)
        v[i], v[j] = v[j], v[i]
    end
    return v
end

function _cat_uniform(seed)
    rng = StableRNG(seed)
    lev = labels("g", 8)
    mu = Dict(zip(lev, [1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 2.0]))
    g = balanced(rng, lev, 240)
    y = [mu[v] + 0.5 * randn(rng) for v in g]
    return (train = (g = g,), y = y, probes = (g = lev,), Z = nothing, Zprobe = nothing)
end

function grid_adjacency(rows, cols)
    K = rows * cols
    A = zeros(Int, K, K)
    id(r, c) = (r - 1) * cols + c
    for r in 1:rows, c in 1:cols
        r < rows && (A[id(r, c), id(r + 1, c)] = A[id(r + 1, c), id(r, c)] = 1)
        c < cols && (A[id(r, c), id(r, c + 1)] = A[id(r, c + 1), id(r, c)] = 1)
    end
    return A
end

function _network_grid(seed)
    rng = StableRNG(seed)
    lev = labels("v", 12)
    mu = Dict(lev[(r - 1) * 4 + c] => 0.8 * (r - 2) + 0.6 * sin(c) for r in 1:3 for c in 1:4)
    g = balanced(rng, lev, 240)
    y = [mu[v] + 0.5 * randn(rng) for v in g]
    return (
        train = (g = g,), y = y, probes = (g = lev,), Z = nothing, Zprobe = nothing,
        adjacency = (lev, grid_adjacency(3, 4)),
    )
end

function _missing_level(seed)
    rng = StableRNG(seed)
    lev = labels("g", 6)
    mu = Dict(zip(lev, [1.0, 1.0, -1.0, -1.0, 0.0, 0.5]))
    g = Vector{Union{Missing, String}}(balanced(rng, lev, 240))
    for i in 1:240
        rand(rng) < 0.15 && (g[i] = missing)
    end
    y = [(ismissing(v) ? 1.5 : mu[v]) + 0.5 * randn(rng) for v in g]
    probes = Vector{Union{Missing, String}}(vcat(lev, [missing]))
    return (train = (g = g,), y = y, probes = (g = probes,), Z = nothing, Zprobe = nothing)
end

function _vc(seed)
    rng = StableRNG(seed)
    lev = labels("g", 6)
    b0 = Dict(zip(lev, [0.0, 0.0, 1.0, 1.0, -1.0, -1.0]))
    b1 = Dict(zip(lev, [1.0, 1.0, 1.0, -1.0, -1.0, 0.5]))
    g = balanced(rng, lev, 300)
    z = randn(rng, 300)
    y = [b0[g[i]] + b1[g[i]] * z[i] + 0.5 * randn(rng) for i in 1:300]
    pg = vcat(lev, lev)
    pz = vcat(fill(-1.0, 6), fill(1.0, 6))
    return (train = (g = g,), y = y, probes = (g = pg,), Z = z, Zprobe = pz)
end

function _mixed(seed)
    rng = StableRNG(seed)
    lev = labels("g", 4)
    shift = Dict(zip(lev, [0.0, 0.0, 1.0, 1.0]))
    x = rand(rng, 300)
    g = balanced(rng, lev, 300)
    y = [2 * sin(2pi * x[i]) + shift[g[i]] + 0.4 * randn(rng) for i in 1:300]
    px = repeat([0.15, 0.35, 0.6, 0.85], 2)
    pg = vcat(fill("g01", 4), fill("g03", 4))
    return (
        train = (x = x, g = g), y = y, probes = (x = px, g = pg), Z = nothing,
        Zprobe = nothing,
    )
end

function _nested(seed)
    rng = StableRNG(seed)
    fine = labels("f", 9)
    coarse_of = Dict(fine[k] => labels("c", 3)[cld(k, 3)] for k in 1:9)
    ceff = Dict(zip(labels("c", 3), [1.0, -1.0, 0.0]))
    feff = Dict(zip(fine, [0.5, -0.5, 0.0, 0.0, 0.5, -0.5, 0.5, 0.0, -0.5]))
    f = balanced(rng, fine, 270)
    c = [coarse_of[v] for v in f]
    y = [ceff[c[i]] + feff[f[i]] + 0.5 * randn(rng) for i in 1:270]
    return (
        train = (f = f, c = c), y = y,
        probes = (f = fine, c = [coarse_of[v] for v in fine]), Z = nothing, Zprobe = nothing,
    )
end

# Backlog gap 5 (m9-flexbart-addendum1-manifest.json).
function _sparse_gaussian(seed)
    rng = StableRNG(seed)
    lev = labels("g", 4)
    shift = Dict(zip(lev, [0.0, 0.0, 1.0, 1.0]))
    n = 300
    xs = [rand(rng, n) for _ in 1:6]
    g = balanced(rng, lev, n)
    y = [
        2 * sin(2pi * xs[1][i]) + 2 * (xs[2][i] - 0.5) + shift[g[i]] + 0.5 * randn(rng)
            for i in 1:n
    ]
    px = repeat([0.15, 0.35, 0.6, 0.85], 2)
    half = fill(0.5, 8)
    train = (x1 = xs[1], x2 = xs[2], x3 = xs[3], x4 = xs[4], x5 = xs[5], x6 = xs[6], g = g)
    probes = (
        x1 = px, x2 = half, x3 = half, x4 = half, x5 = half, x6 = half,
        g = vcat(fill("g01", 4), fill("g03", 4)),
    )
    return (train = train, y = y, probes = probes, Z = nothing, Zprobe = nothing)
end

_normal_cdf(x) = BART._normal_cdf(Float64(x))
_logistic(x) = 1 / (1 + exp(-x))

function _binary(seed, link, scale)
    rng = StableRNG(seed)
    lev = labels("g", 4)
    shift = Dict(zip(lev, [-0.5, -0.5, 0.5, 0.5]))
    n = 400
    x1 = rand(rng, n)
    x2 = rand(rng, n)
    g = balanced(rng, lev, n)
    y = [
        rand(rng) < link(scale * (-0.3 + 1.2 * sin(2pi * x1[i]) + shift[g[i]])) ? 1.0 : 0.0
            for i in 1:n
    ]
    px = repeat([0.15, 0.35, 0.6, 0.85], 2)
    return (
        train = (x1 = x1, x2 = x2, g = g), y = y,
        probes = (x1 = px, x2 = fill(0.5, 8), g = vcat(fill("g01", 4), fill("g03", 4))),
        Z = nothing, Zprobe = nothing,
    )
end

_probit(seed) = _binary(seed, _normal_cdf, 1.0)
_logit(seed) = _binary(seed, _logistic, 1.6)

function _hetero(seed)
    rng = StableRNG(seed)
    lev = labels("g", 3)
    shift = Dict(zip(lev, [0.0, 1.0, -1.0]))
    n = 400
    x1 = rand(rng, n)
    x2 = rand(rng, n)
    g = balanced(rng, lev, n)
    y = [2 * sin(2pi * x1[i]) + shift[g[i]] + (0.3 + 1.2 * x2[i]) * randn(rng) for i in 1:n]
    return (
        train = (x1 = x1, x2 = x2, g = g), y = y,
        probes = (
            x1 = repeat([0.15, 0.6], 3), x2 = repeat([0.1, 0.5, 0.9]; inner = 2),
            g = fill("g01", 6),
        ), Z = nothing, Zprobe = nothing,
    )
end

const GENERATORS = Dict(
    "cat_uniform" => _cat_uniform, "network_grid" => _network_grid,
    "missing_level" => _missing_level, "vc" => _vc, "mixed" => _mixed, "nested" => _nested,
    "sparse_gaussian" => _sparse_gaussian, "probit" => _probit, "logit" => _logit,
    "hetero" => _hetero
)

# ─── Tables as the engine reads them ────────────────────────────────────────

cell(x::Missing) = "NA"
cell(x::AbstractString) = x
cell(x::Real) = repr(Float64(x))

function table_text(columns::NamedTuple, extra::Vector{Pair{String, Vector{Float64}}} = Pair{String, Vector{Float64}}[])
    names = vcat([String(k) for k in keys(columns)], first.(extra))
    cols = vcat([collect(v) for v in values(columns)], last.(extra))
    io = IOBuffer()
    println(io, join(names, '\t'))
    for i in eachindex(cols[1])
        println(io, join((cell(c[i]) for c in cols), '\t'))
    end
    return String(take!(io))
end

function train_text(data)
    extra = Pair{String, Vector{Float64}}["Y" => data.y]
    data.Z === nothing || push!(extra, "z" => data.Z)
    return table_text(data.train, extra)
end

function probe_text(data)
    extra = Pair{String, Vector{Float64}}[]
    data.Zprobe === nothing || push!(extra, "z" => data.Zprobe)
    return table_text(data.probes, extra)
end

data_sha256(data) = bytes2hex(sha256(train_text(data) * probe_text(data)))

# The generated data of a manifest entry, its digest checked.
function workload(entry::AbstractDict)
    data = GENERATORS[entry["generator_name"]](Int(entry["generator_seed"]))
    data_sha256(data) == entry["data_sha256"] ||
        error("the data of $(entry["id"]) do not have the SHA-256 the manifest declares")
    return data
end

# The standardised sigest both sides use: the package's least-squares
# estimate on the indicator (and numeric, modifier) design, divided by sd(y).
function sigest_standardized(data)
    fit = bart_flex(
        data.train, data.y; Z = data.Z, missing_level = true, nburn = 0,
        nsave = 1, ntrees = 1, seed = 1
    )
    return fit.sigest / BART._flex_sd(data.y)
end

# ─── The two sides ──────────────────────────────────────────────────────────

# Series (name => nsave × chains) of the package.
function julia_series(entry, data, plan; seed)
    model = entry["model"]
    chains, burn, nsave = Int(plan["chains"]), Int(plan["burn"]), Int(plan["nsave"])
    ntrees = Int.(model["ntrees"])
    R = length(ntrees)
    family = get(model, "family", "gaussian")
    hetero = haskey(model, "variance_ensemble")
    kw = Dict{Symbol, Any}(
        :ntrees => R == 1 ? ntrees[1] : ntrees, :alpha => 0.95,
        :beta => 2.0, :missing_level => true, :nburn => burn, :nsave => nsave,
        :nchains => chains, :seed => seed, :probes => data.probes, :probes_Z => data.Zprobe,
        :keep_trees => false, :sparse => get(model, "sparse", false)
    )
    if family == "gaussian" && !hetero
        ysd = BART._flex_sd(data.y)
        ytil = (data.y .- sum(data.y) / length(data.y)) ./ ysd
        tau = R == 1 ? [(maximum(ytil) - minimum(ytil)) / (4 * sqrt(ntrees[1]))] :
            [0.5 / sqrt(m) for m in ntrees]
        kw[:leaf_sd] = R == 1 ? tau[1] : tau
        kw[:nu] = 3.0
        kw[:calibration_q] = 0.9
        kw[:sigest] = Float64(model["sigest_standardized"]) * ysd
    end
    family == "probit" && (kw[:outcome] = ProbitOutcome())
    family == "logit" && (kw[:outcome] = LogitOutcome())
    if hetero
        kw[:variance_ensemble] = String.(model["variance_ensemble"])
        kw[:ensembles] = [String.(model["ensemble"])]
        kw[:ntrees] = vcat(ntrees, Int(model["variance_ntrees"]))
    end
    if haskey(data, :adjacency)
        kw[:adjacency] = Dict("g" => data.adjacency)
        kw[:graph_cut] = :uniform_edge
    end
    if haskey(model, "nest_option")
        kw[:nest_variables] = true
        kw[:nest_option] = Int(model["nest_option"])
        kw[:nest_levels] = true
    end
    fit = bart_flex(data.train, data.y; Z = data.Z, kw...)
    series = Pair{String, Matrix{Float64}}[]
    # Draws at the probes recorded during sampling (keep_trees = false keeps
    # the memory of long runs bounded); the same values as predict and
    # varying_coefficients on kept trees.
    for q in axes(fit.probe_draws, 3)
        push!(series, "f(probe:$q)" => fit.probe_draws[:, :, q])
    end
    if R > 1
        nlev = size(fit.probe_coefficients, 3) ÷ 2
        for r in 1:R, q in 1:nlev
            push!(series, "f(beta$(r - 1), probe:$q)" => fit.probe_coefficients[:, :, q, r])
        end
    end
    if hetero
        for q in axes(fit.probe_sigma, 3)
            push!(series, "f(sigma, probe:$q)" => fit.probe_sigma[:, :, q])
        end
    elseif family == "gaussian"
        push!(series, "sigma2" => fit.sigma .^ 2)
    end
    rules = dropdims(sum(fit.varcounts; dims = (3, 4)); dims = (3, 4))
    push!(series, "tree_size" => 1 .+ rules ./ sum(fit.ntrees))
    if haskey(model, "variable_counts")
        for (j, name) in enumerate(fit.names)
            push!(series, "variable_count($name)" => Float64.(fit.varcounts[:, :, j, 1]))
        end
    end
    return series, fit
end

function _write_settings(path, pairs)
    return open(path, "w") do io
        for (k, v) in pairs
            println(io, k, '\t', v)
        end
    end
end

# Series of the engine, through the adapter, and what it reports.
function engine_series(entry, data, plan, seed_label::Integer, dir::AbstractString)
    model = entry["model"]
    mkpath(dir)
    chains, burn, nsave = Int(plan["chains"]), Int(plan["burn"]), Int(plan["nsave"])
    write(joinpath(dir, "train.tsv"), train_text(data))
    write(joinpath(dir, "probes.tsv"), probe_text(data))
    ntrees = Int.(model["ntrees"])
    engine_ntrees = haskey(model, "variance_ntrees") ? vcat(ntrees, Int(model["variance_ntrees"])) :
        ntrees
    settings = Pair{String, Any}[
        "formula" => model["engine_formula"],
        "ntrees" => join(engine_ntrees, ","),
        "sigest" => haskey(model, "sigest_standardized") ?
            repr(Float64(model["sigest_standardized"])) : "NA",
        "chains" => chains, "burn" => burn, "nsave" => nsave,
        "seed_base" => (seed_label % 2_000_000) * 1000,
        "factors" => join([String(k) for (k, v) in pairs(data.train) if !(eltype(v) <: Real)], ","),
        "nest" => get(model, "engine_nest", "none"),
        "family" => get(model, "family", "gaussian"),
        "sparse" => get(model, "sparse", false) ? "TRUE" : "FALSE",
        "variance_ntrees" => get(model, "variance_ntrees", 0),
        "variable_counts" => haskey(model, "variable_counts") ? "TRUE" : "FALSE",
    ]
    if haskey(data, :adjacency)
        lev, A = data.adjacency
        open(joinpath(dir, "adjacency.tsv"), "w") do io
            println(io, join(lev, '\t'))
            for i in axes(A, 1)
                println(io, join(A[i, :], '\t'))
            end
        end
        push!(settings, "adjacency" => "g")
    end
    _write_settings(joinpath(dir, "settings.tsv"), settings)
    executable = OracleRunner.rscript()
    executable === nothing && error("Rscript was not found on the path")
    log = IOBuffer()
    cmd = setenv(
        `$executable --no-save --no-restore $SCRIPT $dir`,
        OracleRunner.adapter_environment()
    )
    process = run(pipeline(ignorestatus(cmd); stdout = log, stderr = log))
    text = String(take!(log))
    write(joinpath(dir, "adapter.log"), text)
    success(process) || error("the flexBART adapter failed:\n" * text)
    header, rows = _read_tsv(joinpath(dir, "draws.tsv"))
    realized = Dict{String, String}()
    for line in eachline(joinpath(dir, "realized.tsv"))
        k, v = split(line, '\t'; limit = 2)
        realized[k] = v
    end
    series = Pair{String, Matrix{Float64}}[]
    for (c, name) in enumerate(header)
        name in ("chain", "draw") && continue
        values = zeros(nsave, chains)
        for row in rows
            values[Int(row[2]), Int(row[1])] = row[c]
        end
        push!(series, name => values)
    end
    return series, realized
end

function _read_tsv(path)
    lines = readlines(path)
    header = split(lines[1], '\t')
    rows = [parse.(Float64, split(l, '\t')) for l in lines[2:end] if !isempty(l)]
    return String.(header), rows
end

engine_version() = begin
    executable = OracleRunner.rscript()
    executable === nothing && return nothing
    script = "cat(tryCatch(as.character(utils::packageVersion('flexBART')), error = function(e) 'NA'))"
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
    return v == "NA" ? nothing : v
end

available() = engine_version() == PINNED

"""
    compare_workload(entry, plan_name, seed_label, outdir; manifest)

Run one workload of the manifest on both sides under `plan_name` and apply
the screen. Returns a Dict for the summary.
"""
function compare_workload(
        entry, plan_name::AbstractString, seed_label::Integer,
        outdir::AbstractString; manifest = manifest()
    )
    plan = merge(manifest[plan_name], get(get(entry, "plan_override", Dict()), plan_name, Dict()))
    data = workload(entry)
    dir = joinpath(outdir, string(entry["id"], "__", plan_name, "__", seed_label))
    eng, realized = engine_series(entry, data, plan, seed_label, dir)
    jul, fit = julia_series(entry, data, plan; seed = seed_label)
    # OracleRunner.summarize takes chains × draws.
    names = Set(first.(eng))
    jul = [first(s) => permutedims(last(s)) for s in jul if first(s) in names]
    eng = [first(s) => permutedims(last(s)) for s in eng]
    comparison = OracleRunner.compare(
        jul, eng, plan["margins"], manifest["policy"];
        label_a = "julia", label_b = "flexbart"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "realized" => realized,
        "julia_seed" => string(fit.seed), "nsave" => Int(plan["nsave"]),
        "chains" => Int(plan["chains"]), "burn" => Int(plan["burn"]),
        "julia_acceptance" => Dict(String(k) => v for (k, v) in pairs(fit.acceptance)),
        "comparison" => comparison
    )
end

end # module
