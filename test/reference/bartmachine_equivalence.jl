# The M9 bartMachine screen, as declared in
# test/reference/bartmachine-equivalence-manifest.json: the MIA model
# (`bart_mia`) against bartMachine 1.4.2 on the declared workloads, and the
# agreement checks of permutation selection and interaction detection.
#
# Included after oracle_runner.jl by the reference suite
# (test_bartmachine_oracles.jl, short plan) and by run_bartmachine_equivalence.jl
# (full plan). Nothing here decides a threshold: margins, run lengths, seeds
# and the screen come from the manifest.

module BMEquivalence

using BayesianAdditiveRegressionTrees
using JSON
using StableRNGs: StableRNG
using ..OracleRunner

const MANIFEST_PATH = joinpath(OracleRunner.REFERENCE_DIR, "bartmachine-equivalence-manifest.json")
const ADAPTER = joinpath(OracleRunner.ADAPTER_DIR, "bartmachine.R")
const PINNED = "1.4.2"

manifest() = JSON.parsefile(MANIFEST_PATH)

# ─── Data ───────────────────────────────────────────────────────────────────

function _friedman(rng, n, p)
    X = rand(rng, n, p)
    y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
        10 .* X[:, 4] .+ 5 .* X[:, 5] .+ randn(rng, n)
    return X, y
end

"""
    workload(entry) -> (X, y, probes)

The data of a manifest workload, regenerated from its generator and seed;
missing values are `NaN`. The SHA-256 of the written files is checked
against the manifest by `write_workload`.
"""
function workload(entry::AbstractDict)
    rng = StableRNG(Int(entry["generator_seed"]))
    id = entry["generator_id"]
    if id == "mcar_friedman"
        n, p = Int(entry["n"]), Int(entry["p"])
        X, y = _friedman(rng, n, p)
        for j in (1, 4), i in 1:n
            rand(rng) < 0.2 && (X[i, j] = NaN)
        end
        h = fill(0.5, 6, p)
        h[2, 1] = NaN
        h[3, 4] = NaN
        h[4, 1] = NaN; h[4, 4] = NaN
        h[5, 1:5] .= [0.2, 0.8, 0.3, 0.7, 0.4]
        h[6, 1:5] .= [NaN, 0.1, 0.9, 0.2, 0.6]
        return (X = X, y = y, probes = h)
    elseif id == "mnar_indicators"
        n, p = Int(entry["n"]), Int(entry["p"])
        X = rand(rng, n, p)
        y = 5 .* X[:, 1] .+ 4 .* sin.(pi .* X[:, 2]) .+ 3 .* X[:, 3] .+ 0.5 .* randn(rng, n)
        for i in 1:n
            X[i, 2] > 0.6 && rand(rng) < 0.7 && (X[i, 2] = NaN)
        end
        for i in 1:n
            if rand(rng) < 0.3
                X[i, 3] = NaN
                y[i] += 2
            end
        end
        h = fill(0.5, 6, p)
        h[2, 2] = NaN
        h[3, 3] = NaN
        h[4, 2] = NaN; h[4, 3] = NaN
        h[5, 1:3] .= [0.1, 0.9, 0.2]
        h[6, 1:3] .= [0.8, 0.3, NaN]
        return (X = X, y = y, probes = h)
    end
    error("unknown generator $id")
end

_cell(x) = isnan(x) ? "NA" : repr(x)

function _write(path, header, M)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for i in axes(M, 1)
            println(io, join((_cell(M[i, j]) for j in axes(M, 2)), '\t'))
        end
    end
    return OracleRunner.sha256_file(path)
end

function write_workload(dir, entry, data)
    mkpath(dir)
    names = ["x$j" for j in axes(data.X, 2)]
    hashes = Dict(
        "X" => _write(joinpath(dir, "X.tsv"), names, data.X),
        "y" => _write(joinpath(dir, "y.tsv"), ["y"], reshape(data.y, :, 1)),
        "probes" => _write(joinpath(dir, "probes.tsv"), names, data.probes)
    )
    declared = entry["data_sha256"]
    for (k, v) in hashes
        v == declared[k] || error(
            "$k of $(entry["id"]) does not have the SHA-256 the " *
                "manifest declares ($v, declared $(declared[k]))"
        )
    end
    return hashes
end

# ─── The engine ─────────────────────────────────────────────────────────────

function environment()
    env = OracleRunner.adapter_environment()
    file = joinpath(OracleRunner.REFERENCE_DIR, ".env", "java_home")
    if !haskey(env, "JAVA_HOME") && isfile(file)
        env["JAVA_HOME"] = strip(read(file, String))
    end
    return env
end

"The installed bartMachine version, or nothing."
function engine_version()
    exe = OracleRunner.rscript()
    exe === nothing && return nothing
    out = try
        read(
            setenv(
                `$exe --no-save --no-restore -e "cat(tryCatch(as.character(utils::packageVersion('bartMachine')), error = function(e) 'NA'))"`,
                environment()
            ), String
        )
    catch
        return nothing
    end
    return out == "NA" ? nothing : String(strip(out))
end

available() = engine_version() == PINNED

function run_engine(dir, settings::Vector{<:Pair})
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (k, v) in settings
            println(io, k, '\t', v)
        end
    end
    exe = OracleRunner.rscript()
    log = IOBuffer()
    process = run(
        pipeline(
            ignorestatus(
                setenv(
                    `$exe --no-save --no-restore $ADAPTER $dir`,
                    environment()
                )
            ); stdout = log, stderr = log
        )
    )
    text = String(take!(log))
    success(process) || error("the bartMachine adapter failed:\n$text")
    realized = Dict{String, String}()
    for line in eachline(joinpath(dir, "realized.tsv"))
        k, v = split(line, '\t'; limit = 2)
        realized[k] = v
    end
    return realized
end

function _read_table(path)
    lines = readlines(path)
    header = String.(split(lines[1], '\t'))
    rows = [split(l, '\t') for l in lines[2:end]]
    return header, rows
end

_model_settings(entry) = (
    m = entry["model"];
    [
        "alpha" => m["alpha"], "beta" => m["beta"], "k" => m["k"], "q" => m["q"],
        "nu" => m["nu"], "ntrees" => m["ntrees"], "indicators" => m["indicators"] ? "true" : "false",
        "xoshiro" => m["use_xoshiro"] ? "true" : "false",
    ]
)

# Named series (chains × draws) of the engine's draws.
function engine_series(dir, nprobes)
    header, rows = _read_table(joinpath(dir, "draws.tsv"))
    data = reduce(vcat, [permutedims(parse.(Float64, r)) for r in rows])
    chain = Int.(data[:, 1])
    chains = maximum(chain)
    ndraw = count(==(1), chain)
    series(col) = permutedims(reshape(data[:, col], ndraw, chains))
    out = Pair{String, Matrix{Float64}}[]
    for q in 1:nprobes
        push!(out, "f(probe:$q)" => series(findfirst(==("f$q"), header)))
    end
    push!(out, "sigma2" => series(findfirst(==("sigma2"), header)))
    countcols = [j for j in eachindex(header) if startswith(header[j], "count:")]
    splits = sum(series(j) for j in countcols)
    for j in countcols
        push!(out, "variable_count[$(header[j][7:end])]" => series(j))
    end
    return out, splits
end

function julia_series(fit, probes)
    draws = predict(fit, [isnan(x) ? missing : x for x in probes]; draws = true)
    out = Pair{String, Matrix{Float64}}[]
    for q in axes(probes, 1)
        push!(out, "f(probe:$q)" => permutedims(draws[:, :, q]))
    end
    push!(out, "sigma2" => permutedims(sigma(fit) .^ 2))
    counts = variable_inclusion(fit).counts
    for (j, name) in enumerate(fit.names)
        push!(out, "variable_count[$name]" => permutedims(Float64.(counts[:, :, j])))
    end
    splits = permutedims(Float64.(dropdims(sum(counts; dims = 3); dims = 3)))
    return out, splits
end

_input(X) = [isnan(x) ? missing : x for x in X]

function julia_fit(entry, data, chains, burn, nsave, seed; thin = 1)
    m = entry["model"]
    return bart_mia(
        _input(data.X), data.y; ntrees = Int(m["ntrees"]), nburn = burn,
        nsave = nsave, nthin = thin, nchains = chains, seed = seed,
        missing_indicators = m["indicators"],
        k = Float64(m["k"]), alpha = Float64(m["alpha"]), beta = Float64(m["beta"]),
        nu = Float64(m["nu"]), calibration_q = Float64(m["q"])
    )
end

"""
    compare_workload(entry, plan, seed_label, outdir; manifest) -> Dict

One declared screen: the engine (one fit per chain) and the package with
the same chains, burn-in and draws, the functionals of the manifest, and
the screen of OracleRunner.compare with the manifest's policy and margins.
"""
function compare_workload(entry, plan_name, seed_label, outdir; manifest = manifest())
    plan = manifest["plans"][plan_name]
    chains, burn, nsave = Int(plan["chains"]), Int(plan["burn"]), Int(plan["nsave"])
    # Amendment 2: both sides keep every thin-th iteration (default 1).
    thin = Int(get(plan, "thin", 1))
    dir = joinpath(outdir, "$(entry["id"])__$(plan_name)__$(seed_label)")
    data = workload(entry)
    write_workload(dir, entry, data)
    settings = vcat(
        Pair{String, Any}[
            "task" => "draws", "seed_label" => seed_label,
            "chains" => chains, "burn" => burn, "nsave" => nsave,
        ],
        thin == 1 ? Pair{String, Any}[] : Pair{String, Any}["thin" => thin],
        haskey(plan, "java_heap") ? Pair{String, Any}["java_heap" => plan["java_heap"]] :
            Pair{String, Any}[], _model_settings(entry)
    )
    started = time()
    realized = run_engine(dir, settings)
    engine_seconds = time() - started
    nprobes = size(data.probes, 1)
    eseries, esplits = engine_series(dir, nprobes)
    started = time()
    fit = julia_fit(entry, data, chains, burn, nsave, parse(Int, seed_label); thin = thin)
    julia_seconds = time() - started
    jseries, jsplits = julia_series(fit, data.probes)
    m = Float64(entry["model"]["ntrees"])
    push!(eseries, "tree_size" => 1 .+ esplits ./ m)
    push!(jseries, "tree_size" => 1 .+ jsplits ./ m)
    policy = manifest["policy"]
    comparison = OracleRunner.compare(
        jseries, eseries, entry["margins"], policy;
        label_a = "julia", label_b = "bartmachine"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "chains" => chains, "burn" => burn, "nsave" => nsave,
        "thin" => thin, "realized" => realized, "julia_columns" => fit.names,
        "julia_acceptance" => Dict(String(k) => v for (k, v) in pairs(acceptance_rates(fit))),
        "engine_seconds" => engine_seconds, "julia_seconds" => julia_seconds,
        "comparison" => comparison
    )
end

# One run of each side's permutation selection with the settings of a
# manifest block (`spec`: burn, nsave, nreplicates, npermutations,
# ntrees_permute, alpha): the columns each threshold selects.
const SELECTION_METHODS = ("local", "global_max", "global_se")

function engine_selection(entry, spec, seed_label, dir)
    settings = vcat(
        [
            "task" => "selection", "seed_label" => seed_label,
            "burn" => spec["burn"], "nsave" => spec["nsave"], "nreplicates" => spec["nreplicates"],
            "npermutations" => spec["npermutations"], "ntrees_permute" => spec["ntrees_permute"],
            "sel_alpha" => spec["alpha"],
        ], _model_settings(entry)
    )
    run_engine(dir, settings)
    _, rows = _read_table(joinpath(dir, "selection.tsv"))
    selected = Dict(t => sort([String(r[2]) for r in rows if r[1] == t]) for t in SELECTION_METHODS)
    header, prows = _read_table(joinpath(dir, "props.tsv"))
    obs = only(r for r in prows if r[1] == "observed")
    observed = Dict(String(header[j]) => parse(Float64, obs[j]) for j in 2:length(header))
    return selected, observed
end

function julia_selection(entry, data, spec, seed::Integer)
    m = entry["model"]
    # The engine's regression refits keep min(burn, 250) and max(100, nsave)
    # of the original fit (specification, "Settings of the refits").
    sel = permutation_selection(
        _input(data.X), data.y;
        nreplicates = Int(spec["nreplicates"]), npermutations = Int(spec["npermutations"]),
        ntrees = Int(spec["ntrees_permute"]), alpha = Float64(spec["alpha"]),
        nburn = min(Int(spec["burn"]), 250), nsave = max(100, Int(spec["nsave"])),
        missing_indicators = m["indicators"], k = Float64(m["k"]), beta = Float64(m["beta"]),
        nu = Float64(m["nu"]), calibration_q = Float64(m["q"]), seed = seed
    )
    selected = Dict(
        "local" => sort(sel.var"local"), "global_max" => sort(sel.global_max),
        "global_se" => sort(sel.global_se)
    )
    return selected, sel
end

"""
    selection_check(entry, seed_label, outdir; manifest) -> Dict

The declared agreement check of permutation selection: the sets of columns
the three thresholds select, on the engine (var_selection_by_permute) and on
the package (permutation_selection), with the settings of the manifest.
"""
function selection_check(entry, seed_label, outdir; manifest = manifest())
    spec = manifest["selection"]
    dir = joinpath(outdir, "$(entry["id"])__selection__$(seed_label)")
    data = workload(entry)
    write_workload(dir, entry, data)
    engine, _ = engine_selection(entry, spec, seed_label, dir)
    julia, sel = julia_selection(entry, data, spec, parse(Int, seed_label))
    return Dict{String, Any}(
        "workload" => entry["id"], "engine" => engine, "julia" => julia,
        "agree" => Dict(t => engine[t] == julia[t] for t in keys(engine)),
        "julia_observed" => Dict(zip(sel.names, sel.observed)),
        "julia_multiplier" => sel.global_se_multiplier
    )
end

# ─── Selection frequency (amendment 3) ──────────────────────────────────────

"""
    wilson(x, n, z) -> (lower, upper)

Wilson's score interval for a binomial proportion `x / n` at the normal
quantile `z`.
"""
function wilson(x::Integer, n::Integer, z::Real)
    p = x / n
    d = 1 + z^2 / n
    centre = (p + z^2 / (2n)) / d
    half = z / d * sqrt(p * (1 - p) / n + z^2 / (4n^2))
    return (max(0.0, centre - half), min(1.0, centre + half))
end

"""
    newcombe(xa, na, xb, nb, z) -> (lower, upper)

Newcombe's (1998, method 10) hybrid score interval for the difference
`xa / na - xb / nb` of two independent proportions, built from the Wilson
intervals of each at the normal quantile `z`.
"""
function newcombe(xa::Integer, na::Integer, xb::Integer, nb::Integer, z::Real)
    pa, pb = xa / na, xb / nb
    la, ua = wilson(xa, na, z)
    lb, ub = wilson(xb, nb, z)
    d = pa - pb
    return (d - sqrt((pa - la)^2 + (ub - pb)^2), d + sqrt((ua - pa)^2 + (pb - lb)^2))
end

"""
    frequency_verdict(lower, upper, margin) -> String

The declared rule of amendment 3 on the interval of a difference of
selection proportions: "pass" (equivalence by two one-sided tests) when the
interval lies inside `(-margin, margin)`, "fail" when it lies entirely beyond
`margin` or `-margin`, "inconclusive" otherwise.
"""
function frequency_verdict(lower, upper, margin)
    -margin < lower && upper < margin && return "pass"
    (lower > margin || upper < -margin) && return "fail"
    return "inconclusive"
end

"""
    frequency_seed_labels(spec) -> Vector{String}

The seed label of each repetition: `seed_label_base + r` for `r` in
`1:repetitions`.
"""
frequency_seed_labels(spec) =
    [string(parse(Int, spec["seed_label_base"]) + r) for r in 1:Int(spec["repetitions"])]

"""
    selection_frequency(entry, outdir; manifest, sides) -> Dict

Amendment 3: `repetitions` independent runs of each side's permutation
selection on a workload (the engine one process each, the package one seed
each), the number of runs in which each threshold selects each column, and
the declared interval rule on the difference of proportions (package minus
engine). `sides` limits the runs to "engine" or "julia" (both by default);
the comparison is made only when both sides ran.
"""
function selection_frequency(
        entry, outdir; manifest = manifest(), sides = ("engine", "julia"),
        log = stderr
    )
    spec = manifest["selection_frequency"]
    labels = frequency_seed_labels(spec)
    R = length(labels)
    data = workload(entry)
    names = ["x$j" for j in axes(data.X, 2)]
    counts = Dict(
        side => Dict(t => Dict(c => 0 for c in names) for t in SELECTION_METHODS)
            for side in sides
    )
    observed = Dict(side => Dict(c => 0.0 for c in names) for side in sides)
    seconds = Dict(side => 0.0 for side in sides)
    runs = Dict(side => Any[] for side in sides)
    for (r, label) in enumerate(labels), side in sides
        started = time()
        if side == "engine"
            dir = joinpath(outdir, "$(entry["id"])__selection_frequency__$(label)")
            write_workload(dir, entry, data)
            selected, obs = engine_selection(entry, spec, label, dir)
        else
            selected, sel = julia_selection(entry, data, spec, parse(Int, label))
            obs = Dict(zip(sel.names, sel.observed))
        end
        seconds[side] += time() - started
        for t in SELECTION_METHODS, c in selected[t]
            counts[side][t][c] += 1
        end
        for c in names
            observed[side][c] += obs[c] / R
        end
        push!(runs[side], Dict("seed_label" => label, "selected" => selected))
        r % 25 == 0 && println(
            log, "  ", side, " repetition ", r, " of ", R, " (",
            round(seconds[side]; digits = 1), " s)"
        )
    end
    out = Dict{String, Any}(
        "workload" => entry["id"], "repetitions" => R,
        "seed_labels" => [first(labels), last(labels)], "counts" => counts,
        "mean_observed_proportion" => observed, "seconds" => seconds, "runs" => runs
    )
    if all(in(sides), ("engine", "julia"))
        z, margin = Float64(spec["z"]), Float64(spec["margin"])
        rows = Any[]
        for t in SELECTION_METHODS, c in names
            xj, xe = counts["julia"][t][c], counts["engine"][t][c]
            lo, hi = newcombe(xj, R, xe, R, z)
            push!(
                rows, Dict(
                    "method" => t, "column" => c, "julia" => xj / R,
                    "engine" => xe / R, "difference" => (xj - xe) / R, "lower" => lo,
                    "upper" => hi, "verdict" => frequency_verdict(lo, hi, margin)
                )
            )
        end
        methods = Dict{String, Any}()
        for t in SELECTION_METHODS
            v = [row["verdict"] for row in rows if row["method"] == t]
            methods[t] = Dict(
                "verdict" => any(==("fail"), v) ? "fail" :
                    all(==("pass"), v) ? "pass" : "inconclusive",
                "counts" => Dict(k => count(==(k), v) for k in ("pass", "fail", "inconclusive")),
                "expected" => spec["expected"][t]
            )
        end
        out["comparison"] = Dict(
            "margin" => margin, "z" => z, "rows" => rows,
            "methods" => methods
        )
    end
    return out
end

"""
    interaction_check(entry, seed_label, outdir; manifest) -> Dict

The declared agreement check of interaction detection: the top-ranked pair
of distinct columns by mean count over refits, on both sides, and the mean
counts of every pair.
"""
function interaction_check(entry, seed_label, outdir; manifest = manifest())
    spec = manifest["interaction"]
    dir = joinpath(outdir, "$(entry["id"])__interaction__$(seed_label)")
    data = workload(entry)
    write_workload(dir, entry, data)
    settings = vcat(
        [
            "task" => "interaction", "seed_label" => seed_label,
            "burn" => spec["burn"], "nsave" => spec["nsave"], "nreplicates" => spec["nreplicates"],
            "ntrees_bottleneck" => spec["ntrees_bottleneck"],
        ], _model_settings(entry)
    )
    run_engine(dir, settings)
    _, rows = _read_table(joinpath(dir, "interaction.tsv"))
    reps = Int(spec["nreplicates"])
    # The engine stores each unordered pair in one cell; the sum of the two
    # cells of a pair is its count.
    engine = Dict{Tuple{String, String}, Float64}()
    for r in rows
        a, b = String(r[2]), String(r[3])
        key = a <= b ? (a, b) : (b, a)
        engine[key] = get(engine, key, 0.0) + parse(Float64, r[4]) / reps
    end
    m = entry["model"]
    res = interaction_detection(
        _input(data.X), data.y; nreplicates = reps,
        ntrees = Int(spec["ntrees_bottleneck"]), nburn = Int(spec["burn"]),
        nsave = Int(spec["nsave"]), missing_indicators = m["indicators"],
        seed = parse(Int, seed_label)
    )
    julia = Dict{Tuple{String, String}, Float64}()
    for r in res.ranking
        key = r.a <= r.b ? (r.a, r.b) : (r.b, r.a)
        julia[key] = r.mean
    end
    top(d) = first(sort([(k, v) for (k, v) in d if k[1] != k[2]]; by = x -> -x[2]))[1]
    return Dict{String, Any}(
        "workload" => entry["id"], "engine_top" => collect(top(engine)),
        "julia_top" => collect(top(julia)), "agree" => top(engine) == top(julia),
        "pairs" => [
            Dict("pair" => collect(k), "engine" => v, "julia" => get(julia, k, NaN))
                for (k, v) in sort(collect(engine); by = x -> -x[2])
        ]
    )
end

end # module BMEquivalence
