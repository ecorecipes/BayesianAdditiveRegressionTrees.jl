# Julia side of the classic-engine oracles (milestone M4): prepares workloads
# for the R adapters in test/reference/adapters/, runs them as subprocesses,
# validates the records they write, computes convergence diagnostics and
# applies the statistical-equivalence screen.
#
# This is test-support code. It is loaded by the reference suite
# (test/reference/test_classic_oracles.jl), by the support tests that need no
# engine (test/test_oracle_support.jl) and by the long-run script
# (test/reference/run_equivalence.jl). `ParitySupport` (test/parity_support.jl)
# must be loaded in the enclosing module first.
#
# References:
# - adapter protocol, semantic checks, screen and failure statuses:
#   test/fixtures/bart-review/benchmark-kit/README.md and benchmark-spec.json;
# - rank-normalized split R-hat, bulk and tail effective sample size and the
#   Monte Carlo standard error of a mean: Vehtari, Gelman, Simpson, Carpenter
#   and Bürkner (2021), "Rank-normalization, folding, and localization: an
#   improved R-hat for assessing convergence of MCMC", Bayesian Analysis
#   16(2), as implemented by MCMCDiagnosticTools.jl (MIT), a test-only
#   dependency.

module OracleRunner

using BayesianAdditiveRegressionTrees
using JSON
using SHA: sha256
using Statistics: mean, std
using MCMCDiagnosticTools: ess, rhat, mcse
using ..ParitySupport: validate_schema

const BART = BayesianAdditiveRegressionTrees
const REFERENCE_DIR = @__DIR__
const ADAPTER_DIR = joinpath(REFERENCE_DIR, "adapters")
const REPO = dirname(dirname(REFERENCE_DIR))
const KIT = joinpath(REPO, "test", "fixtures", "bart-review", "benchmark-kit")
const SCHEMA_PATH = joinpath(KIT, "reference-output.schema.json")
const MANIFEST_PATH = joinpath(REFERENCE_DIR, "equivalence-manifest.json")

# ─── Engines ────────────────────────────────────────────────────────────────
# One entry per classic engine: the adapter script, the R package and its
# pinned release (test/reference/install-r-engines.R), the name of the target
# the adapter states, and the tree-prior policy of the package that states
# the same target (keywords of `bart`; see `TreePrior`). The policies are
# derived in the parity design notes from the "Differences from the Julia MVP
# contract" tables of the three approved specifications.
const ENGINES = Dict(
    "dbarts" => (
        adapter = "dbarts.R", package = "dbarts", pinned = "0.9-34",
        target_profile = "dbarts_grid_conditioned",
        policy = (constraint_policy = :globally_conditioned_prior, min_leaf_n = 1),
        kernels = ("grow_prune_only", "engine_default"),
    ),
    "bart-r" => (
        adapter = "bart-r.R", package = "BART", pinned = "2.9.10",
        target_profile = "wbart_all_variables_min_leaf_5",
        policy = (
            constraint_policy = :globally_conditioned_prior, min_leaf_n = 5,
            variable_mass = :uniform_all_variables,
        ),
        kernels = ("grow_prune_only",),
    ),
    "bayestree" => (
        adapter = "bayestree.R", package = "BayesTree", pinned = "0.3-1.5",
        target_profile = "bayestree_grid_conditioned_small_node",
        policy = (
            constraint_policy = :globally_conditioned_prior, min_leaf_n = 1,
            small_node_n = 5, small_node_split_factor = 0.001,
        ),
        kernels = ("engine_default",),
    ),
)

const QUANTITIES = [
    "sigma2", "mean_function_probe", "variable_counts", "tree_size",
    "log_likelihood",
]

# ─── Canonical files ────────────────────────────────────────────────────────
# UTF-8 TSV with LF newlines, no index column, an explicit header and floats
# in their shortest round-trip form (benchmark kit, "Dataset preparation").

sha256_file(path::AbstractString) = bytes2hex(open(sha256, path))

function write_tsv(path::AbstractString, header::Vector{String}, columns::AbstractMatrix)
    open(path, "w") do io
        println(io, join(header, '\t'))
        for i in axes(columns, 1)
            println(io, join((string(columns[i, j]) for j in axes(columns, 2)), '\t'))
        end
    end
    return sha256_file(path)
end

function read_tsv(path::AbstractString)
    lines = readlines(path)
    header = String.(split(lines[1], '\t'))
    values = [parse(Float64, field) for line in lines[2:end] for field in split(line, '\t')]
    nrows = length(lines) - 1
    return header, permutedims(reshape(values, length(header), nrows))
end

# The pinned mapping from a seed label and a chain number to the seed an
# engine receives. R seeds are 32-bit integers.
chain_seed(seed_label::AbstractString, chain::Integer) =
    string(mod(parse(Int, seed_label), 2_000_000) * 1000 + chain)

# ─── Realizing a matched model ──────────────────────────────────────────────

"""
The model keywords of `problem` under the tree-prior policy of `engine`
(`"native"` for the package's default).
"""
function model_keywords(problem, engine::AbstractString)
    base = (
        ntrees = problem.ntrees, k = problem.k, nu = problem.nu,
        calibration_q = problem.calibration_q, alpha = problem.alpha, beta = problem.beta,
        sigest = problem.sigest,
    )
    engine == "native" && return base
    profile = ENGINES[engine]
    return merge(base, profile.policy, (model_id = profile.target_profile,))
end

"""
The training data and the realized configuration of `problem` under the
policy of `engine`: every number an adapter is given comes from here.
"""
function realize(problem, engine::AbstractString)
    names = feature_names(problem)
    data = BARTData(problem.X, problem.y; feature_names = names)
    sampler = BARTSampler(data; seed = 0, model_keywords(problem, engine)...)
    return (data = data, model = sampler.model, fingerprint = model_fingerprint(sampler.model))
end

feature_names(problem) = hasproperty(problem, :feature_names) ? collect(problem.feature_names) :
    ["x$(j)" for j in axes(problem.X, 2)]

# ─── Workload directory ─────────────────────────────────────────────────────

function _artifact(path, file, shape, axes, units)
    return [
        "path" => file, "format" => "tsv", "sha256" => sha256_file(joinpath(path, file)),
        "shape" => collect(shape), "axes" => collect(axes), "dtype" => "float64",
        "units" => units,
    ]
end

"""
    prepare_workload(dir, problem, engine; kernel, regime, chains, burn, nsave, thin,
                     seed_label, quantities, time_limit_s, run_tag)

Write the workload directory an adapter reads and return what was written:
the settings, the file hashes and the realized model. `problem` has the
fields of `M4Tiny.P1` (`id`, `X`, `y`, `probes` and the model numbers), and
optionally `feature_names`, `Xtest` and `ytest`.
"""
function prepare_workload(
        dir::AbstractString, problem, engine::AbstractString;
        kernel::AbstractString, regime::AbstractString, chains::Int, burn::Int, nsave::Int,
        thin::Int, seed_label::AbstractString, quantities = QUANTITIES, time_limit_s::Int = 7200,
        run_tag::AbstractString = "run"
    )
    mkpath(dir)
    profile = ENGINES[engine]
    realized = realize(problem, engine)
    data, model = realized.data, realized.model
    names = feature_names(problem)
    X = Matrix{Float64}(problem.X)
    y = Vector{Float64}(problem.y)
    probes = Matrix{Float64}(problem.probes)
    n, p = size(X)
    Xtest = hasproperty(problem, :Xtest) ? Matrix{Float64}(problem.Xtest) : zeros(0, p)
    ytest = hasproperty(problem, :ytest) ? Vector{Float64}(problem.ytest) : Float64[]

    hashes = Dict{String, String}()
    hashes["X_train"] = write_tsv(joinpath(dir, "X_train.tsv"), names, X)
    hashes["y_train"] = write_tsv(joinpath(dir, "y_train.tsv"), ["y"], reshape(y, :, 1))
    hashes["X_probe"] = write_tsv(joinpath(dir, "X_probe.tsv"), names, probes)
    write_tsv(joinpath(dir, "X_test.tsv"), names, Xtest)
    write_tsv(joinpath(dir, "y_test.tsv"), ["y"], reshape(ytest, :, 1))
    write_tsv(joinpath(dir, "train_row_ids.tsv"), ["row"], reshape(collect(1.0:n), :, 1))
    write_tsv(
        joinpath(dir, "test_row_ids.tsv"), ["row"],
        reshape(collect(1.0:length(ytest)), :, 1)
    )
    open(joinpath(dir, "cutpoints.tsv"), "w") do io
        println(io, "feature\tindex\tvalue")
        for (j, grid) in enumerate(data.cutpoints), (i, value) in enumerate(grid)
            println(io, j, '\t', i, '\t', string(Float64(value)))
        end
    end
    hashes["cutpoints"] = sha256_file(joinpath(dir, "cutpoints.tsv"))

    transform = [
        "kind" => "affine", "offset" => model.response_offset,
        "scale" => model.response_scale, "fit_on" => "training_only",
        "constant_response_policy" => "constant responses are not used in the comparison",
    ]
    manifest = Pair{String, Any}[
        "dataset_id" => problem.id, "task" => "synthetic_gaussian_correctness",
        "sources" => Any[], "parser_revision" => "test/reference/oracle_runner.jl",
        "cleaning_log" => String[], "n_source_rows" => n + length(ytest),
        "n_clean_rows" => n + length(ytest), "n_train" => n, "n_test" => length(ytest),
        "p" => p, "feature_names" => names, "feature_names_sha256" => data.features_sha256,
        "target_name" => "y", "target_mapping" => "identity", "dtype_X" => "float64",
        "dtype_y" => "float64", "missing_policy" => "no missing values",
        "categorical_policy" => "numeric predictors only",
        "preprocessing_fit_on" => "training_only",
        "split_rule" => "fixed saved rows; nothing is split or resampled at run time",
        "train_row_ids" => _artifact(dir, "train_row_ids.tsv", (n, 1), ("row", "column"), "row index"),
        "test_row_ids" => _artifact(
            dir, "test_row_ids.tsv", (length(ytest), 1),
            ("row", "column"), "row index"
        ),
        "X_train" => _artifact(
            dir, "X_train.tsv", (n, p), ("observation", "feature"),
            "predictor units"
        ),
        "y_train" => _artifact(
            dir, "y_train.tsv", (n, 1), ("observation", "column"),
            "original response units"
        ),
        "X_test" => _artifact(
            dir, "X_test.tsv", (size(Xtest, 1), p),
            ("observation", "feature"), "predictor units"
        ),
        "y_test" => _artifact(
            dir, "y_test.tsv", (length(ytest), 1),
            ("observation", "column"), "original response units"
        ),
        "response_transform" => transform,
        "canonicalization" => "UTF-8 TSV, LF, no index column, header row, shortest round-trip Float64",
    ]
    manifest_sha = bytes2hex(sha256(_ordered_json(manifest)))
    push!(manifest, "manifest_sha256" => manifest_sha)
    write(joinpath(dir, "dataset.json"), _ordered_json(manifest))

    seeds = [chain_seed(seed_label, chain) for chain in 1:chains]
    probe_ids = ["probe:$(i)" for i in axes(probes, 1)]
    run_id = join((problem.id, engine, kernel, seed_label, run_tag), "__")
    settings = Pair{String, String}[
        "run_id" => run_id, "workload_id" => problem.id, "regime" => regime,
        "seed_label" => seed_label, "engine_id" => engine,
        "target_profile" => profile.target_profile, "kernel" => kernel,
        "n_train" => string(n), "p" => string(p), "n_probe" => string(size(probes, 1)),
        "feature_names" => join(names, ','), "probe_row_ids" => join(probe_ids, ','),
        "x_train_sha256" => hashes["X_train"], "y_train_sha256" => hashes["y_train"],
        "x_probe_sha256" => hashes["X_probe"], "cutpoints_sha256" => hashes["cutpoints"],
        "features_sha256" => data.features_sha256,
        "model_id" => model.model_id, "model_fingerprint_sha256" => realized.fingerprint,
        "likelihood" => String(model.likelihood), "routing" => String(model.routing),
        "m" => string(model.ntrees), "alpha" => string(model.alpha),
        "beta" => string(model.beta), "k" => string(model.k), "nu" => string(model.nu),
        "calibration_q" => string(model.calibration_q),
        "sigest_original" => string(Float64(problem.sigest)),
        "response_offset" => string(model.response_offset),
        "response_scale" => string(model.response_scale),
        "leaf_variance_transformed" => string(BART._leaf_variance(model)),
        "lambda_transformed" => string(model.lambda),
        "min_leaf_n" => string(model.min_leaf_n),
        "max_depth" => model.max_depth === nothing ? "null" : string(model.max_depth),
        "constraint_policy" => String(model.constraint_policy),
        "forced_terminal_policy" => String(model.forced_terminal_policy),
        "variable_mass" => String(model.variable_mass), "variable_weights" => "equal",
        "cutpoint_mass" => String(model.cutpoint_mass),
        "labelled_rule_multiplicity" => String(model.labelled_rule_multiplicity),
        "small_node_n" => string(model.small_node_n),
        "small_node_split_factor" => string(model.small_node_split_factor),
        "cutpoint_construction" => String(model.cutpoints),
        "missing_predictors" => String(model.missing_predictors),
        "categorical_predictors" => String(model.categorical_predictors),
        "weights" => String(model.weights), "sparsity" => String(model.sparsity),
        "leaf_model" => String(model.leaf_model),
        "chains" => string(chains), "chain_seeds" => join(seeds, ','),
        "burnin_sweeps" => string(burn), "saved_draws_per_chain" => string(nsave),
        "thin_sweeps" => string(thin), "requested_quantities" => join(quantities, ','),
        "storage_policy" => "fixed_probes", "cold_hot" => "cold",
        "time_limit_s" => string(time_limit_s),
    ]
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (key, value) in settings
            (occursin('\t', value) || occursin('\n', value)) &&
                error("setting $key holds a tab or a newline")
            println(io, key, '\t', value)
        end
    end
    # The same request as one JSON document, for the record. The adapters
    # read settings.tsv.
    write(joinpath(dir, "workload.json"), JSON.json(Dict(settings), 2))
    return (
        dir = dir, engine = engine, settings = Dict(settings), hashes = hashes,
        realized = realized, run_id = run_id, chains = chains, nsave = nsave,
        nprobe = size(probes, 1), p = p,
    )
end

# JSON with the member order of the pairs, written without a JSON package so
# that the manifest hash does not depend on one.
function _ordered_json(x)
    io = IOBuffer()
    _write_ordered(io, x)
    return String(take!(io))
end
_write_ordered(io, x::AbstractString) = print(io, JSON.json(String(x)))
_write_ordered(io, x::Bool) = print(io, x)
_write_ordered(io, x::Integer) = print(io, x)
_write_ordered(io, x::AbstractFloat) =
    isfinite(x) ? print(io, x) : error("non-finite number in a manifest")
_write_ordered(io, ::Nothing) = print(io, "null")
function _write_ordered(io, x::Union{AbstractVector, Tuple})
    if x isa AbstractVector{<:Pair}
        print(io, '{')
        for (i, (key, value)) in enumerate(x)
            i > 1 && print(io, ',')
            print(io, JSON.json(String(key)), ':')
            _write_ordered(io, value)
        end
        print(io, '}')
    else
        print(io, '[')
        for (i, value) in enumerate(x)
            i > 1 && print(io, ',')
            _write_ordered(io, value)
        end
        print(io, ']')
    end
    return nothing
end

# ─── Running the engines ────────────────────────────────────────────────────

# The environment of an adapter subprocess. When test/reference/.env exists
# its R library is selected, as `activate.sh` would; otherwise the
# environment is inherited (CI sources `activate.sh` before the tests).
function adapter_environment()
    env = copy(ENV)
    library = joinpath(REFERENCE_DIR, ".env", "r-lib")
    if !haskey(env, "BART_REFERENCE_DIR") && isdir(library)
        env["R_LIBS_USER"] = library
        env["R_LIBS_SITE"] = library
        delete!(env, "R_LIBS")
    end
    for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "RCPP_PARALLEL_NUM_THREADS",
        )
        env[name] = "1"
    end
    env["TZ"] = "Etc/UTC"
    return env
end

rscript() = Sys.which(get(ENV, "BART_REFERENCE_RSCRIPT", "Rscript"))

"""
The installed version of each classic engine as R reports it from the
package's DESCRIPTION, or `nothing` where R or the package is missing.
"""
function engine_versions()
    versions = Dict{String, Union{Nothing, String}}(id => nothing for id in keys(ENGINES))
    executable = rscript()
    executable === nothing && return versions
    script = "for (p in commandArgs(TRUE)) cat(p, tryCatch(utils::packageDescription(p)\$Version, " *
        "warning = function(w) NA, error = function(e) NA), '\\n')"
    packages = [ENGINES[id].package for id in sort!(collect(keys(ENGINES)))]
    output = try
        read(
            setenv(
                `$executable --no-save --no-restore -e $script $packages`,
                adapter_environment()
            ), String
        )
    catch
        return versions
    end
    for line in split(output, '\n'; keepempty = false)
        fields = split(line)
        length(fields) == 2 || continue
        for (id, engine) in ENGINES
            engine.package == fields[1] && fields[2] != "NA" && (versions[id] = fields[2])
        end
    end
    return versions
end

"The engines that are installed at their pinned release."
function available_engines()
    versions = engine_versions()
    return sort!([id for (id, engine) in ENGINES if versions[id] == engine.pinned])
end

"""
    run_adapter(workload) -> (record, path, log)

Run the adapter of `workload.engine` in a fresh R process and parse the
record it writes. The process must exit with status zero and leave a JSON
file; anything else is an error of the harness, not a record.
"""
function run_adapter(workload; output = joinpath(workload.dir, "record.json"))
    executable = rscript()
    executable === nothing && error("Rscript was not found on the path")
    adapter = joinpath(ADAPTER_DIR, ENGINES[workload.engine].adapter)
    isfile(output) && rm(output)
    log = IOBuffer()
    command = setenv(
        `$executable --no-save --no-restore $adapter $(workload.dir) $output`,
        adapter_environment()
    )
    process = run(pipeline(ignorestatus(command); stdout = log, stderr = log))
    text = String(take!(log))
    (success(process) && isfile(output)) || error(
        "the $(workload.engine) adapter did not write a record (exit status " *
            "$(process.exitcode)):\n$text"
    )
    return (record = JSON.parsefile(output), path = output, log = text)
end

"The capability declaration of an adapter (`--capabilities`)."
function adapter_capabilities(engine::AbstractString)
    executable = rscript()
    executable === nothing && error("Rscript was not found on the path")
    adapter = joinpath(ADAPTER_DIR, ENGINES[engine].adapter)
    output = read(
        setenv(
            `$executable --no-save --no-restore $adapter --capabilities`,
            adapter_environment()
        ), String
    )
    return JSON.parse(output)["engine"]
end

# ─── Validating a record ────────────────────────────────────────────────────

output_schema() = JSON.parsefile(SCHEMA_PATH)

_nested_shape(x) = x isa AbstractVector ?
    (isempty(x) ? (0,) : (length(x), _nested_shape(first(x))...)) : ()

function _nested_regular(x, shape)
    isempty(shape) && return x isa Real && !(x isa Bool) && isfinite(x)
    (x isa AbstractVector && length(x) == first(shape)) || return false
    rest = shape[2:end]
    return all(item -> _nested_regular(item, rest), x)
end

const _DRAW_AXES = Dict(
    "sigma2" => ["chain", "draw"], "tree_size" => ["chain", "draw"],
    "log_likelihood" => ["chain", "draw"],
    "mean_function_probe" => ["chain", "draw", "observation"],
    "variable_counts" => ["chain", "draw", "feature"]
)

"""
    semantic_errors(record; workload = nothing) -> Vector{String}

The cross-field checks a JSON Schema cannot express (benchmark kit, adapter
protocol item 8 and `semantic_validation_required`). With a `workload` the
record is also compared with what was requested: hashes, fingerprint, model
numbers, seeds and draw counts. Empty when nothing is wrong.
"""
function semantic_errors(record::AbstractDict; workload = nothing)
    errors = String[]
    status = get(record, "status", "")
    engine = get(record, "engine", Dict())
    capabilities = get(engine, "implemented_capabilities", [])
    draws = get(record, "draws", [])
    if status != "ok"
        isempty(draws) || push!(errors, "a record that is not ok must not carry draws")
        isempty(get(record, "errors", [])) && push!(errors, "a failure must state an error")
    end
    seen = String[]
    for draw in draws
        quantity = draw["quantity"]
        push!(seen, quantity)
        data = draw["data"]
        get(data, "storage", "") == "inline" || continue
        shape = Tuple(Int.(data["shape"]))
        length(data["axes"]) == length(shape) ||
            push!(errors, "$quantity: axes and shape differ in length")
        haskey(_DRAW_AXES, quantity) && data["axes"] != _DRAW_AXES[quantity] &&
            push!(errors, "$quantity: axes are $(data["axes"]), expected $(_DRAW_AXES[quantity])")
        _nested_regular(data["values"], shape) ||
            push!(
            errors, "$quantity: inline values do not have the declared shape $(shape) " *
                "or hold a non-finite or non-numeric entry"
        )
        "draws:$quantity" in capabilities ||
            push!(errors, "$quantity: emitted without the capability draws:$quantity")
        if quantity == "sigma2"
            occursin("squared", data["units"]) ||
                push!(errors, "sigma2: units must be squared response units")
            all(row -> all(>(0), row), data["values"]) ||
                push!(errors, "sigma2: a variance draw is not positive")
        elseif quantity == "variable_counts"
            data["dtype"] == "int64" || push!(errors, "variable_counts: dtype must be int64")
            all(v -> v isa Integer && v >= 0, Iterators.flatten(Iterators.flatten(data["values"]))) ||
                push!(errors, "variable_counts: a count is negative or not an integer")
        elseif quantity == "tree_size"
            all(row -> all(>=(1), row), data["values"]) ||
                push!(errors, "tree_size: a mean number of leaves per tree is below one")
        end
    end
    allunique(seen) || push!(errors, "a quantity is emitted more than once")

    if haskey(record, "run_controls")
        controls = record["run_controls"]
        chains = controls["chains"]
        length(controls["chain_seeds"]) == chains ||
            push!(errors, "chain_seeds has $(length(controls["chain_seeds"])) entries for $chains chains")
        allunique(controls["chain_seeds"]) || push!(errors, "chain seeds repeat")
        saved = controls["actual_saved_draws_per_chain"]
        length(saved) == chains ||
            push!(errors, "actual_saved_draws_per_chain has $(length(saved)) entries for $chains chains")
        for draw in draws
            data = draw["data"]
            get(data, "storage", "") == "inline" || continue
            shape = data["shape"]
            shape[1] == chains || push!(errors, "$(draw["quantity"]): chain axis is $(shape[1]), not $chains")
            all(==(shape[2]), saved) ||
                push!(errors, "$(draw["quantity"]): draw axis $(shape[2]) differs from the saved counts")
            draw["quantity"] == "mean_function_probe" &&
                shape[3] != length(controls["probe_row_ids"]) &&
                push!(errors, "mean_function_probe: observation axis differs from probe_row_ids")
        end
        if haskey(record, "transition")
            all(==(record["transition"]["saved_draws_per_chain"]), saved) ||
                push!(errors, "saved draws differ from transition.saved_draws_per_chain")
        end
    end
    for count in get(record, "proposal_counts", [])
        count["accepted"] <= count["attempted"] ||
            push!(errors, "proposal_counts: accepted exceeds attempted for $(count["move"])")
    end
    for timing in get(record, "timings", [])
        timing["wall"]["unit"] == "s" || push!(errors, "timing $(timing["phase"]): wall unit must be s")
        timing["cpu"]["unit"] == "s" || push!(errors, "timing $(timing["phase"]): cpu unit must be s")
    end
    if haskey(record, "resources")
        resources = record["resources"]
        for name in ("peak_rss", "allocated_bytes", "peak_device_memory")
            resources[name]["unit"] == "bytes" || push!(errors, "$name: unit must be bytes")
        end
        resources["allocation_count"]["unit"] == "count" ||
            push!(errors, "allocation_count: unit must be count")
    end
    if status == "ok"
        isempty(capabilities) && push!(errors, "an ok record must declare capabilities")
        matching = record["matching"]
        (matching["target_match"] == "verified") == isempty(matching["unresolved_fields"]) ||
            push!(errors, "target_match is verified exactly when no field is unresolved")
        model = record["model"]
        model["leaf_prior"]["variance"] > 0 || push!(errors, "leaf variance must be positive")
        weights = record["transition"]["proposal_weights"]
        isapprox(sum(values(weights)), 1.0; atol = 1.0e-9) ||
            push!(errors, "proposal weights do not sum to one")
    end

    workload === nothing && return errors
    settings = workload.settings
    get(record, "run_id", "") == workload.run_id || push!(errors, "run_id differs from the request")
    get(record, "seed_label", "") == settings["seed_label"] || push!(errors, "seed_label differs")
    get(record, "workload_id", "") == settings["workload_id"] || push!(errors, "workload_id differs")
    get(record, "regime", "") == settings["regime"] || push!(errors, "regime differs")
    adapter = joinpath(ADAPTER_DIR, ENGINES[workload.engine].adapter)
    get(engine, "adapter_sha256", "") == sha256_file(adapter) ||
        push!(errors, "adapter_sha256 is not the hash of the adapter script")
    get(engine, "id", "") == workload.engine || push!(errors, "engine id differs from the request")
    status == "ok" || return errors
    engine["version"] == ENGINES[workload.engine].pinned ||
        push!(errors, "engine version $(engine["version"]) is not the pinned release")
    dataset = record["dataset"]
    dataset["X_train"]["sha256"] == workload.hashes["X_train"] || push!(errors, "X_train hash differs")
    dataset["y_train"]["sha256"] == workload.hashes["y_train"] || push!(errors, "y_train hash differs")
    model = record["model"]
    realized = workload.realized.model
    model["model_fingerprint_sha256"] == workload.realized.fingerprint ||
        push!(errors, "model fingerprint differs from the request")
    model["cutpoints"]["frozen_grid"]["sha256"] == workload.hashes["cutpoints"] ||
        push!(errors, "cutpoint grid hash differs")
    model["cutpoints"]["ordered_feature_names_sha256"] == settings["features_sha256"] ||
        push!(errors, "feature-name hash differs")
    close(a, b) = isapprox(a, b; rtol = 1.0e-12)
    model["m"] == realized.ntrees || push!(errors, "m differs")
    close(model["tree_prior"]["alpha"], realized.alpha) || push!(errors, "alpha differs")
    close(model["tree_prior"]["beta"], realized.beta) || push!(errors, "beta differs")
    close(model["leaf_prior"]["variance"], BART._leaf_variance(realized)) ||
        push!(errors, "leaf variance differs")
    close(model["noise_prior"]["shape"], BART._noise_shape(realized)) ||
        push!(errors, "noise prior shape differs")
    close(model["noise_prior"]["scale"], BART._noise_scale(realized)) ||
        push!(errors, "noise prior scale differs")
    close(model["response_transform"]["offset"], realized.response_offset) ||
        push!(errors, "response offset differs")
    close(model["response_transform"]["scale"], realized.response_scale) ||
        push!(errors, "response scale differs")
    model["support"]["min_leaf_n"] == realized.min_leaf_n || push!(errors, "min_leaf_n differs")
    controls = record["run_controls"]
    controls["chain_seeds"] == split(settings["chain_seeds"], ',') ||
        push!(errors, "chain seeds differ from the request")
    all(==(workload.nsave), controls["actual_saved_draws_per_chain"]) ||
        push!(errors, "saved draws differ from the request")
    transition = record["transition"]
    (
        transition["burnin_sweeps"] == parse(Int, settings["burnin_sweeps"]) &&
            transition["thin_sweeps"] == parse(Int, settings["thin_sweeps"])
    ) ||
        push!(errors, "burn-in or thinning differs from the request")
    Set(seen) == Set(split(settings["requested_quantities"], ',')) ||
        push!(errors, "the emitted quantities are not the requested ones")
    if record["regime"] == "exact_target_equivalence"
        record["matching"]["target_match"] == "verified" ||
            push!(errors, "an exact-target record must have a verified target")
    end
    return errors
end

"Schema errors followed by semantic errors; empty for a valid record."
validate_record(record; workload = nothing, schema = output_schema()) =
    vcat(validate_schema(record, schema), semantic_errors(record; workload = workload))

# ─── Draws and functionals ──────────────────────────────────────────────────

function _to_array(values, shape::Tuple)
    array = Array{Float64}(undef, shape)
    if length(shape) == 2
        for c in 1:shape[1], d in 1:shape[2]
            array[c, d] = values[c][d]
        end
    else
        for c in 1:shape[1], d in 1:shape[2], k in 1:shape[3]
            array[c, d, k] = values[c][d][k]
        end
    end
    return array
end

"The draws of `quantity` in a record, with the record's axes (chain first)."
function draws_array(record::AbstractDict, quantity::AbstractString)
    for draw in record["draws"]
        draw["quantity"] == quantity || continue
        return _to_array(draw["data"]["values"], Tuple(Int.(draw["data"]["shape"])))
    end
    error("the record holds no draws of $quantity")
end

"""
The predeclared functionals as named series, each a `chains × draws` matrix,
from a record of an adapter or from `julia_draws`. A quantity the source
does not hold is skipped.
"""
function functionals(source; feature_names)
    # A record holds its draws under "draws"; `julia_draws` returns them by
    # quantity name.
    get_draws(q) = haskey(source, "draws") ?
        (any(d -> d["quantity"] == q, source["draws"]) ? draws_array(source, q) : nothing) :
        get(source, q, nothing)
    series = Pair{String, Matrix{Float64}}[]
    sigma2 = get_draws("sigma2")
    sigma2 === nothing || push!(series, "sigma2" => sigma2)
    probe = get_draws("mean_function_probe")
    if probe !== nothing
        for i in axes(probe, 3)
            push!(series, "f(probe:$(i))" => probe[:, :, i])
        end
    end
    size_draws = get_draws("tree_size")
    size_draws === nothing || push!(series, "tree_size" => size_draws)
    counts = get_draws("variable_counts")
    if counts !== nothing
        for j in axes(counts, 3)
            push!(series, "variable_count[$(feature_names[j])]" => counts[:, :, j])
        end
    end
    loglik = get_draws("log_likelihood")
    loglik === nothing || push!(series, "log_likelihood" => loglik)
    return series
end

"""
    julia_draws(problem, engine; chains, burn, nsave, thin, seed)

Fit `problem` with the package under the tree-prior policy of `engine`
(`"native"` for the default) and return the draws of the predeclared
quantities in the layout of the adapters, with the fit.
"""
function julia_draws(
        problem, engine::AbstractString; chains::Int, burn::Int, nsave::Int,
        thin::Int, seed::Integer
    )
    keywords = model_keywords(problem, engine)
    fit = bart(
        problem.X, problem.y; nburn = burn, nsave = nsave, nthin = thin,
        nchains = chains, seed = seed, retain = (:fitted, :probes),
        probes = problem.probes, feature_names = feature_names(problem), keywords...
    )
    sigma2 = permutedims(Float64.(sigma(fit)) .^ 2)
    probe = permutedims(Float64.(fit.probe_draws), (2, 1, 3))
    counts = permutedims(Float64.(varcount(fit)), (2, 1, 3))
    sizes = permutedims(tree_sizes(fit))
    y = Float64.(problem.y)
    n = length(y)
    loglik = Matrix{Float64}(undef, chains, nsave)
    for c in 1:chains, d in 1:nsave
        rss = 0.0
        for i in 1:n
            rss += (y[i] - fit.fitted_draws[d, c, i])^2
        end
        v = sigma2[c, d]
        loglik[c, d] = -n / 2 * log(2 * pi * v) - rss / (2 * v)
    end
    draws = Dict{String, Any}(
        "sigma2" => sigma2, "mean_function_probe" => probe,
        "variable_counts" => counts, "tree_size" => sizes, "log_likelihood" => loglik
    )
    return (draws = draws, fit = fit)
end

# ─── Diagnostics ────────────────────────────────────────────────────────────

"""
    summarize(x) -> NamedTuple

Posterior mean, standard deviation, Monte Carlo standard error of the mean,
rank-normalized split R-hat and bulk and tail effective sample size of one
functional, from its `chains × draws` matrix (Vehtari et al. 2021, through
MCMCDiagnosticTools.jl). `status` is `"ok"`, or `"not_available"` for a
series that is constant, for which the diagnostics are undefined.
`tail_applicable` is `false` for a discrete functional with at least 5 % of
its draws at its smallest or largest value, for which the tail effective
sample size is undefined; the tail gate is then not applied.
"""
function summarize(x::AbstractMatrix{<:Real})
    draws = permutedims(Float64.(x))        # draws × chains
    estimate = mean(draws)
    spread = std(draws)
    if !(spread > 0)
        return (
            mean = estimate, sd = 0.0, mcse = NaN, rhat = NaN, ess_bulk = NaN,
            ess_tail = NaN, tail_applicable = false, status = "not_available",
            reason = "the series is constant",
        )
    end
    values = (
        mean = estimate, sd = spread, mcse = mcse(draws; kind = mean),
        rhat = rhat(draws; kind = :rank), ess_bulk = ess(draws; kind = :bulk),
        ess_tail = ess(draws; kind = :tail),
    )
    # The tail effective sample size is the smaller of the effective sample
    # sizes of the indicators of the 5 % and 95 % quantiles. For a discrete
    # functional with at least 5 % of its draws at an extreme value one of
    # those indicators is constant and the quantity is undefined. That case
    # is recorded as not applicable, and is not a failed diagnostic.
    at_extreme = max(mean(==(minimum(draws)), draws), mean(==(maximum(draws)), draws))
    tail_applicable = !(isnan(values.ess_tail) && at_extreme >= 0.05)
    finite = all(
        isfinite, (
            values.mean, values.sd, values.mcse, values.rhat,
            values.ess_bulk,
        )
    ) && (!tail_applicable || isfinite(values.ess_tail))
    return merge(
        values, (
            tail_applicable = tail_applicable,
            status = finite ? "ok" : "not_available",
            reason = finite ? nothing : "a diagnostic is not finite",
        )
    )
end

"Whether a summary passes the readiness gates of the screen."
diagnostics_ok(s, policy) = s.status == "ok" && s.rhat <= policy["rhat_max"] &&
    s.ess_bulk >= policy["ess_bulk_min"] &&
    (!s.tail_applicable || s.ess_tail >= policy["ess_tail_min"])

"""
    screen(a, b, margin, policy) -> NamedTuple

The screen of the benchmark kit for one functional. `a` and `b` are
summaries (`summarize`), or `b` is a number, an exact value with no Monte
Carlo error. The verdict is

- `"diagnostics_failed"` when a side misses a readiness gate (R-hat, bulk or
  tail effective sample size);
- otherwise `"inconclusive"` when the combined standard error exceeds
  `precision_fraction * margin`: the comparison is too imprecise to mean
  anything, whatever the difference;
- otherwise `"pass"` when `abs(delta) <= z * se + margin`, and `"fail"` when
  not.
"""
function screen(a, b, margin::Real, policy)
    exact = b isa Real
    b_mean = exact ? Float64(b) : b.mean
    b_mcse = exact ? 0.0 : b.mcse
    delta = a.mean - b_mean
    se = sqrt(a.mcse^2 + b_mcse^2)
    bound = policy["z"] * se + margin
    ready = diagnostics_ok(a, policy) && (exact || diagnostics_ok(b, policy))
    verdict = !ready ? "diagnostics_failed" :
        !(se <= policy["precision_fraction"] * margin) ? "inconclusive" :
        abs(delta) <= bound ? "pass" : "fail"
    return (
        delta = delta, se = se, bound = bound, margin = Float64(margin),
        statistic = abs(delta) / bound, verdict = verdict,
    )
end

"The margin of a functional from the manifest's margins by name prefix."
function margin_for(name::AbstractString, margins::AbstractDict)
    for (prefix, key) in (
            ("sigma2", "sigma2"), ("f(", "mean_function_probe"),
            ("tree_size", "tree_size"), ("variable_count", "variable_counts"),
            ("log_likelihood", "log_likelihood"),
        )
        startswith(name, prefix) && return Float64(margins[key])
    end
    error("no margin is declared for the functional $name")
end

"""
    compare(a, b, margins, policy; label_a, label_b) -> Dict

Apply the screen to every functional of `a` (named series) against `b`:
either named series of the same names, or a `Dict` of exact values. Returns
the per-functional rows and the overall verdict: `"fail"` if any functional
fails, otherwise `"inconclusive"` if any is inconclusive or misses a
readiness gate, otherwise `"pass"`.
"""
function compare(a, b, margins, policy; label_a::AbstractString, label_b::AbstractString)
    exact = b isa AbstractDict
    other = exact ? b : Dict(b)
    rows = Any[]
    for (name, series) in a
        haskey(other, name) || continue
        sa = summarize(series)
        sb = exact ? Float64(other[name]) : summarize(other[name])
        result = screen(sa, sb, margin_for(name, margins), policy)
        push!(
            rows, Dict{String, Any}(
                "functional" => name, "delta" => _json_number(result.delta),
                "combined_mcse" => _json_number(result.se), "margin" => result.margin,
                "bound" => _json_number(result.bound), "statistic" => _json_number(result.statistic),
                "verdict" => result.verdict, label_a => _summary_dict(sa),
                label_b => exact ? Dict("exact" => sb) : _summary_dict(sb)
            )
        )
    end
    verdicts = [row["verdict"] for row in rows]
    overall = isempty(rows) ? "inconclusive" :
        "fail" in verdicts ? "fail" :
        all(==("pass"), verdicts) ? "pass" : "inconclusive"
    return Dict{String, Any}(
        "a" => label_a, "b" => label_b, "verdict" => overall,
        "functionals" => rows,
        "counts" => Dict(v => count(==(v), verdicts) for v in unique(verdicts))
    )
end

_json_number(x::Real) = isfinite(x) ? Float64(x) : nothing
_summary_dict(s) = Dict{String, Any}(
    "mean" => _json_number(s.mean), "sd" => _json_number(s.sd),
    "mcse_mean" => _json_number(s.mcse), "rhat_rank_split" => _json_number(s.rhat),
    "ess_bulk" => _json_number(s.ess_bulk), "ess_tail" => _json_number(s.ess_tail),
    "ess_tail_applicable" => s.tail_applicable, "status" => s.status
)

"""
The `diagnostics` entries of the output schema for the functionals of a
record, computed from its own draws.
"""
function diagnostic_entries(series, policy)
    entries = Any[]
    for (name, x) in series
        s = summarize(x)
        ok = diagnostics_ok(s, policy)
        push!(
            entries, Dict{String, Any}(
                "functional" => name,
                "units" => startswith(name, "sigma2") ? "original response units squared" :
                    startswith(name, "f(") ? "original response units" :
                    startswith(name, "log_likelihood") ? "nats" : "count",
                "mean" => _json_number(s.mean), "sd" => _json_number(s.sd),
                "mcse_mean" => _json_number(s.mcse), "rhat_rank_split" => _json_number(s.rhat),
                "ess_bulk" => _json_number(s.ess_bulk), "ess_tail" => _json_number(s.ess_tail),
                "ess_per_sampling_wall_s" => nothing, "ess_per_sampling_cpu_s" => nothing,
                "quantile_mcse" => Any[],
                "diagnostic_method" => "rank-normalized split R-hat, bulk and tail ESS, MCSE of the mean (Vehtari et al. 2021; MCMCDiagnosticTools.jl)",
                "status" => s.status != "ok" ? "not_available" : ok ? "ok" : "failed",
                "reason" => s.status != "ok" ? s.reason :
                    ok ? nothing : "a readiness gate of the screen is not met"
            )
        )
    end
    return entries
end

# ─── The predeclared manifest ───────────────────────────────────────────────

manifest() = JSON.parsefile(MANIFEST_PATH)

end # module
