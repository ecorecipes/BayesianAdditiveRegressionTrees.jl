# The M8 equivalence screen against BART 2.9.10: workload generators, the
# package's side and the engine's side of each comparison
# (test/reference/m8-equivalence-manifest.json). Used by the short plan in
# test/reference/test_m8_oracles.jl and by the long runs of
# test/reference/run_m8_equivalence.jl.
#
# Every workload is generated here from a declared StableRNG seed; the
# manifest records the SHA-256 of each generated data set, and
# `workload(id)` checks it. The package is run under the tree prior that the
# approved wbart page states for R BART (globally conditioned, variable mass
# over all columns, at least five rows per leaf), with the engine's cutpoint
# grid supplied to both sides (xinfo). The functionals are named so that
# OracleRunner.margin_for finds their margins: "f(...)", "sigma2",
# "tree_size".

module M8Equivalence

using BayesianAdditiveRegressionTrees
using JSON
using SHA
using StableRNGs: StableRNG
using ..OracleRunner

const BART = BayesianAdditiveRegressionTrees
const MANIFEST_PATH = joinpath(@__DIR__, "m8-equivalence-manifest.json")
const SCRIPT = joinpath(@__DIR__, "adapters", "bart_r_m8.R")
const R_POLICY = (
    constraint_policy = :globally_conditioned_prior, min_leaf_n = 5,
    variable_mass = :uniform_all_variables,
)

manifest() = JSON.parsefile(MANIFEST_PATH)

normal_cdf(x) = BART._normal_cdf(x)
normal_quantile(p) = BART._normal_quantile(p)
logistic_cdf(x) = BART._logistic_cdf(x)
logistic_quantile(p) = BART._logistic_quantile(p)

# ─── Workloads ──────────────────────────────────────────────────────────────

function _binary_data(seed, link)
    rng = StableRNG(seed)
    n = 200
    X = rand(rng, n, 2)
    latent(x) = link === :probit ? 1.5 * sin(pi * x[1]) + (x[2] - 0.5) - 0.8 :
        2.5 * sin(pi * x[1]) + 1.6 * (x[2] - 0.5) - 1.3
    cdf = link === :probit ? normal_cdf : logistic_cdf
    y = [Int(rand(rng) < cdf(latent(view(X, i, :)))) for i in 1:n]
    probes = [0.1 0.5; 0.3 0.2; 0.5 0.5; 0.7 0.8; 0.9 0.5]
    return X, y, probes
end

function _categorical_data(seed)
    rng = StableRNG(seed)
    n = 300
    X = rand(rng, n, 2)
    y = map(1:n) do i
        p1 = normal_cdf(2.0 * (0.35 - X[i, 1]))
        p2 = normal_cdf(2.0 * (X[i, 2] - 0.5))
        rand(rng) < p1 ? 1 : rand(rng) < p2 ? 2 : 3
    end
    probes = [0.2 0.5; 0.5 0.2; 0.5 0.8; 0.8 0.5]
    return X, y, probes
end

function _survival_data(seed)
    rng = StableRNG(seed)
    n = 150
    x = rand(rng, n)
    event = [(-log(rand(rng)) / exp(1.5 * x[i] - 0.5))^(1 / 1.5) for i in 1:n]
    censor = 3 .* rand(rng, n)
    times = min.(event, censor)
    status = Int.(event .<= censor)
    return reshape(x, n, 1), times, status, reshape([0.2, 0.5, 0.8], 3, 1)
end

function _aft_data(seed, censored)
    rng = StableRNG(seed)
    n = 120
    x = rand(rng, n)
    logt = [0.5 + sin(2pi * x[i]) + 0.3 * randn(rng) for i in 1:n]
    logc = [1.0 + 0.5 * randn(rng) for _ in 1:n]
    times = censored ? exp.(min.(logt, logc)) : exp.(logt)
    status = censored ? Int.(logt .<= logc) : ones(Int, n)
    return reshape(x, n, 1), times, status, reshape([0.1, 0.35, 0.6, 0.85], 4, 1)
end

function _weighted_data(seed)
    rng = StableRNG(seed)
    n = 120
    x = rand(rng, n)
    w = 0.5 .+ 1.5 .* rand(rng, n)
    y = [sin(2pi * x[i]) + 0.3 * w[i] * randn(rng) for i in 1:n]
    return reshape(x, n, 1), y, w, reshape([0.1, 0.35, 0.6, 0.85], 4, 1)
end

# Amendment 1: competing risks (two cause-specific exponential hazards and a
# uniform censoring) and recurrent events (a probit chance of an event at each
# integer time, rising with the number of earlier events).
function _crisk_data(seed)
    rng = StableRNG(seed)
    n = 200
    x = rand(rng, n)
    t1 = [-log(rand(rng)) / (0.35 * exp(1.2 * x[i])) for i in 1:n]
    t2 = [-log(rand(rng)) / (0.3 * exp(0.6 - 1.2 * x[i])) for i in 1:n]
    c = 4 .* rand(rng, n)
    times = min.(t1, t2, c)
    status = [t1[i] <= min(t2[i], c[i]) ? 1 : t2[i] <= c[i] ? 2 : 0 for i in 1:n]
    return reshape(x, n, 1), times, status, reshape([0.2, 0.5, 0.8], 3, 1)
end

function _recurrent_data(seed)
    rng = StableRNG(seed)
    N = 100
    x = rand(rng, N)
    follow = [8 + floor(Int, 13 * rand(rng)) for _ in 1:N]     # 8, ..., 20
    records = map(1:N) do i
        list = Tuple{Float64, Float64}[]
        count = 0
        for t in 1:follow[i]
            if rand(rng) < normal_cdf(-1.4 + 1.0 * x[i] + 0.3 * min(count, 2))
                push!(list, (t, 1.0))
                count += 1
            end
        end
        (isempty(list) || list[end][1] != follow[i]) && push!(list, (follow[i], 0.0))
        list
    end
    J = maximum(length, records)
    times = fill(NaN, N, J)
    delta = fill(NaN, N, J)
    for i in 1:N, (k, (t, d)) in enumerate(records[i])
        times[i, k] = t
        delta[i, k] = d
    end
    # Probes: the training subjects whose covariate is nearest 0.2, 0.5, 0.8.
    probes = [argmin(abs.(x .- target)) for target in (0.2, 0.5, 0.8)]
    return reshape(x, N, 1), times, delta, probes
end

digest(values...) = bytes2hex(sha256(join((join(string.(vec(v)), ',') for v in values), ';')))

"""
The data of workload `entry` (a manifest entry), with its kind, the engine
model name, the realized offsets and the cutpoint grid; the digest of the
generated data is checked against the manifest.
"""
function workload(entry)
    id = entry["id"]
    seed = Int(entry["generator_seed"])
    model = entry["model"]
    m, k = Int(model["ntrees"]), Float64(model["k"])
    if id in ("probit_n200_p2", "logit_n200_p2")
        link = id == "probit_n200_p2" ? :probit : :logit
        X, y, probes = _binary_data(seed, link)
        offset = link === :probit ? normal_quantile(sum(y) / length(y)) : 0.0
        grid = BARTData(X, Float64.(y)).cutpoints
        data = (
            kind = :binary, link = link, X = X, y = y, probes = probes, offset = offset,
            grid = grid, engine_model = link === :probit ? "pbart" : "lbart",
            design = X, digest = digest(X, y),
        )
    elseif id in ("mbart_n300_p2", "mbart2_n300_p2")
        X, y, probes = _categorical_data(seed)
        sequential = id == "mbart_n300_p2"
        offsets = sequential ?
            [
                normal_quantile(count(==(1), y) / length(y)),
                normal_quantile(count(==(2), y) / count(>=(2), y)),
            ] :
            [logistic_quantile(count(==(j), y) / length(y)) for j in 1:3]
        grid = BARTData(X, zeros(length(y))).cutpoints
        data = (
            kind = :categorical, sequential = sequential, X = X, y = y, probes = probes,
            offsets = offsets, grid = grid, engine_model = sequential ? "mbart" : "mbart2",
            design = X, digest = digest(X, y),
        )
    elseif id == "surv_n150_K12"
        X, times, status, probes = _survival_data(seed)
        K = Int(model["K"])
        expansion = survival_expansion(times, status, X; K = K)
        offset = normal_quantile(sum(expansion.y) / length(expansion.y))
        grid = BARTData(expansion.X, Float64.(expansion.y)).cutpoints
        data = (
            kind = :survival, X = X, times = times, status = status, probes = probes,
            K = K, offset = offset, grid = grid, grid_times = expansion.times,
            engine_model = "surv", design = expansion.X, digest = digest(X, times, status),
        )
    elseif id in ("aft_uncensored_n120", "aft_censored_n120")
        X, times, status, probes = _aft_data(seed, id == "aft_censored_n120")
        offset = sum(log.(times)) / length(times)
        grid = BARTData(X, log.(times)).cutpoints
        data = (
            kind = :aft, X = X, times = times, status = status, probes = probes,
            offset = offset, grid = grid, engine_model = "aft", design = X,
            digest = digest(X, times, status),
        )
    elseif id == "wbart_sd_n120"
        X, y, w, probes = _weighted_data(seed)
        grid = BARTData(X, y).cutpoints
        data = (
            kind = :weighted, X = X, y = y, w = w, probes = probes, grid = grid,
            engine_model = "wbart_sd", design = X, digest = digest(X, y, w),
        )
    elseif id in ("crisk_n200_K10", "crisk2_n200_K10")
        X, times, status, probes = _crisk_data(seed)
        K = Int(model["K"])
        specific = id == "crisk_n200_K10"
        # The engine's default offsets, computed here and supplied to it; the
        # package's defaults are the same (checked by the short plan).
        any_event = survival_expansion(times, Int.(status .> 0), X; K = K)
        first = survival_expansion(times, Int.(status .== 1), X; K = K)
        if specific
            second = survival_expansion(times, Int.(status .== 2), X; K = K)
            keep = first.y .== 0
            offsets = [
                normal_quantile(sum(first.y) / length(first.y)),
                normal_quantile(sum(second.y[keep]) / count(keep)),
            ]
            design, design2 = first.X, second.X[keep, :]
        else
            # The cause model: one row per subject with an event, outcome cause 1.
            design2 = any_event.X[any_event.y .== 1, :]
            cause = status[status .> 0] .== 1
            offsets = [
                normal_quantile(sum(any_event.y) / length(any_event.y)),
                normal_quantile(sum(cause) / length(cause)),
            ]
            design = any_event.X
            size(design2, 1) == count(>(0), status) || error("an event row is missing")
        end
        # Amendment 2: each model has the midpoint grid of its own rows, the
        # package's default and the engine's with numcut above every distinct
        # count (the engine refuses xinfo and does not use xinfo2).
        grid = BARTData(design, zeros(size(design, 1))).cutpoints
        grid2 = BARTData(design2, zeros(size(design2, 1))).cutpoints
        for (j, cuts) in enumerate(grid2)
            set = Set(cuts)
            any(in(set), view(design2, :, j)) && error("a training value of $id equals a cutpoint")
            j > 1 && any(in(set), view(probes, :, j - 1)) && error("a probe of $id equals a cutpoint")
        end
        data = (
            kind = :crisk, specific = specific, X = X, times = times, status = status,
            probes = probes, K = K, offsets = offsets, grid = grid, grid2 = grid2,
            grid_times = first.times, engine_model = specific ? "crisk" : "crisk2",
            design = design, digest = digest(X, times, status),
        )
    elseif id == "recur_n100_T20"
        X, times, delta, probes = _recurrent_data(seed)
        expansion = recurrent_expansion(times, delta, X; sojourn = :since_event_start)
        offset = normal_quantile(sum(expansion.y) / length(expansion.y))
        grid = BARTData(expansion.X, Float64.(expansion.y)).cutpoints
        data = (
            kind = :recurrent, X = X, times = times, delta = delta, probes = probes,
            offset = offset, grid = grid, grid_times = expansion.times, test = expansion.test,
            engine_model = "recur", design = vcat(expansion.X, expansion.test),
            digest = digest(X, times, delta),
        )
    else
        error("unknown M8 workload $id")
    end
    data.digest == entry["data_sha256"] || error(
        "the generated data of $id have digest $(data.digest), the manifest declares " *
            "$(entry["data_sha256"])"
    )
    # No probe or training value may sit on a cutpoint: the engine routes
    # x < c left and the package x <= c.
    for (j, cuts) in enumerate(data.grid)
        set = Set(cuts)
        any(in(set), view(data.design, :, j)) &&
            error("a training value of $id equals a cutpoint")
        # The probes hold covariates only; a survival design has time first.
        # Recurrent probes are training subjects, whose prediction rows are
        # part of `design`.
        data.kind === :recurrent && continue
        column = data.kind in (:survival, :crisk) ? j - 1 : j
        1 <= column <= size(data.probes, 2) && any(in(set), view(data.probes, :, column)) &&
            error("a probe of $id equals a cutpoint")
    end
    return merge(
        data, (
            m = m, k = k, alpha = Float64(model["alpha"]),
            beta = Float64(model["beta"]), model = model,
        )
    )
end

# ─── The package's side ─────────────────────────────────────────────────────

chains_by_draws(a::AbstractMatrix) = permutedims(a)           # nsave × nchains -> chains × draws

function run_package(data, plan, seed_label)
    run = (
        nburn = Int(plan["burn"]), nthin = Int(plan["thin"]), nsave = Int(plan["nsave"]),
        nchains = Int(plan["chains"]), seed = seed_label,
    )
    prior = (ntrees = data.m, k = data.k, alpha = data.alpha, beta = data.beta, R_POLICY...)
    series = Dict{String, Matrix{Float64}}()
    if data.kind === :binary
        outcome = data.link === :probit ? ProbitOutcome(; offset = data.offset) :
            LogitOutcome(;
                offset = data.offset,
                tau_numerator = Float64(data.model["tau_numerator"])
            )
        fit = bart(
            data.X, data.y; outcome = outcome, cutpoints = data.grid, retain = :probes,
            probes = data.probes, prior..., run...
        )
        for q in axes(data.probes, 1)
            series["f(P(y=1), probe $q)"] = chains_by_draws(fit.probe_draws[:, :, q])
        end
        series["tree_size"] = chains_by_draws(fit.nleaves ./ data.m)
    elseif data.kind === :categorical
        fit = bart_multinomial(
            data.X, data.y;
            construction = data.sequential ? :sequential : :one_vs_rest,
            link = data.sequential ? :probit : :logit, offsets = data.offsets,
            tau_numerator = data.sequential ? nothing : Float64(data.model["tau_numerator"]),
            cutpoints = data.grid, prior..., run...
        )
        draws = predict(fit, data.probes; draws = true)
        for q in axes(data.probes, 1), j in 1:3
            series["f(pi_$j, probe $q)"] = chains_by_draws(draws[:, :, q, j])
        end
    elseif data.kind === :survival
        fit = bart_survival(
            data.times, data.status, data.X; K = data.K,
            outcome = ProbitOutcome(; offset = data.offset), cutpoints = data.grid, prior...,
            run...
        )
        fit.times == data.grid_times || error("the grid of the survival fit moved")
        S = survival_function(fit, data.probes; draws = true)
        for q in axes(data.probes, 1), j in Int.(data.model["report_times"])
            series["f(S(t_$j | probe $q))"] = chains_by_draws(S[:, :, q, j])
        end
    elseif data.kind === :aft
        fit = bart_aft(
            data.times, data.status, data.X; offset = data.offset,
            sigest = Float64(data.model["sigest"]), nu = Float64(data.model["nu"]),
            calibration_q = Float64(data.model["q"]), cutpoints = data.grid, prior..., run...
        )
        mean = predict(fit.fit, data.probes; draws = true)
        for q in axes(data.probes, 1)
            series["f(mean log time, probe $q)"] = chains_by_draws(mean[:, :, q])
        end
        series["sigma2"] = chains_by_draws(fit.fit.sigma .^ 2)
        series["tree_size"] = chains_by_draws(fit.fit.nleaves ./ data.m)
    elseif data.kind === :crisk
        fit = bart_competing_risks(
            data.times, data.status, data.X; K = data.K,
            construction = data.specific ? :cause_specific : :any_cause, prior..., run...
        )
        fit.times == data.grid_times || error("the grid of the competing-risks fit moved")
        (fit.fit1.data.cutpoints == data.grid && fit.fit2.data.cutpoints == data.grid2) ||
            error("the cutpoints of the competing-risks fit are not the midpoint grids")
        # The package's default offsets are those supplied to the engine.
        realized = [fit.fit1.model.offset, fit.fit2.model.offset]
        realized ≈ data.offsets || error(
            "the package's offsets $realized differ from " *
                "$(data.offsets)"
        )
        r = cumulative_incidence(fit, data.probes; draws = true)
        for q in axes(data.probes, 1), j in Int.(data.model["report_times"])
            series["f(S(t_$j | probe $q))"] = chains_by_draws(r.survival[:, :, q, j])
            series["f(F1(t_$j | probe $q))"] = chains_by_draws(r.cif1[:, :, q, j])
            series["f(F2(t_$j | probe $q))"] = chains_by_draws(r.cif2[:, :, q, j])
        end
        series["tree_size"] = chains_by_draws(fit.fit1.nleaves ./ data.m)
        series["tree_size_2"] = chains_by_draws(fit.fit2.nleaves ./ data.m)
    elseif data.kind === :recurrent
        fit = bart_recurrent(
            data.times, data.delta, data.X; sojourn = :since_event_start,
            outcome = ProbitOutcome(; offset = data.offset), cutpoints = data.grid, prior...,
            run...
        )
        fit.times == data.grid_times || error("the grid of the recurrent fit moved")
        r = cumulative_intensity(fit; draws = true)
        for (q, subject) in enumerate(data.probes), j in Int.(data.model["report_times"])
            series["f(Lambda(t_$j | probe $q))"] = chains_by_draws(r.cumulative[:, :, subject, j])
        end
        series["tree_size"] = chains_by_draws(fit.fit.nleaves ./ data.m)
    else
        fit = bart(
            data.X, data.y; weights = data.w, weight_convention = :sd_multiplier,
            sigest = Float64(data.model["sigest"]), nu = Float64(data.model["nu"]),
            calibration_q = Float64(data.model["q"]), cutpoints = data.grid, retain = :probes,
            probes = data.probes, prior..., run...
        )
        for q in axes(data.probes, 1)
            series["f(probe $q)"] = chains_by_draws(fit.probe_draws[:, :, q])
        end
        series["sigma2"] = chains_by_draws(fit.sigma .^ 2)
        series["tree_size"] = chains_by_draws(fit.nleaves ./ data.m)
        return series, fit
    end
    return series, fit
end

# ─── The engine's side ──────────────────────────────────────────────────────

function _tsv(path, A)
    return open(path, "w") do io
        for row in eachrow(A)
            println(
                io, join(
                    (
                        x isa AbstractFloat && isnan(x) ? "NA" : repr(Float64(x))
                            for x in row
                    ), '\t'
                )
            )
        end
    end
end

"""
Run the engine on `data` with `plan`; return its series (chains × draws by
functional name) and the settings it reports.
"""
function run_engine(data, plan, seed_label, dir; package_fit = nothing)
    mkpath(dir)
    width = maximum(length, data.grid)
    xinfo = fill(NaN, length(data.grid), width)
    for (j, cuts) in enumerate(data.grid)
        xinfo[j, 1:length(cuts)] = cuts
    end
    _tsv(joinpath(dir, "xinfo.tsv"), xinfo)
    _tsv(joinpath(dir, "X.tsv"), data.X)
    _tsv(joinpath(dir, "probes.tsv"), reshape(Float64.(data.probes), size(data.probes, 1), :))
    if data.kind === :recurrent
        _tsv(joinpath(dir, "y.tsv"), data.times)
        _tsv(joinpath(dir, "status.tsv"), data.delta)
    else
        response = data.kind in (:survival, :aft, :crisk) ? data.times : data.y
        _tsv(joinpath(dir, "y.tsv"), reshape(Float64.(response), :, 1))
    end
    data.kind in (:survival, :aft, :crisk) &&
        _tsv(joinpath(dir, "status.tsv"), reshape(Float64.(data.status), :, 1))
    data.kind === :weighted && _tsv(joinpath(dir, "w.tsv"), reshape(data.w, :, 1))
    settings = Pair{String, Any}[
        "model" => data.engine_model, "chains" => plan["chains"],
        "burn" => plan["burn"], "thin" => plan["thin"], "nsave" => plan["nsave"],
        "seed_label" => seed_label, "ntrees" => data.m, "k" => data.k,
        "alpha" => data.alpha, "beta" => data.beta,
    ]
    if data.kind === :binary
        push!(settings, "offset" => repr(data.offset))
        data.link === :logit && push!(settings, "tau_numerator" => data.model["tau_numerator"])
    elseif data.kind === :categorical
        offsets = data.sequential ? vcat(data.offsets, 0.0) : data.offsets
        push!(
            settings, "offsets" => join(repr.(offsets), ','),
            "type" => data.sequential ? "pbart" : "lbart"
        )
    elseif data.kind === :survival
        push!(settings, "offset" => repr(data.offset), "K" => data.K)
    elseif data.kind === :aft
        push!(
            settings, "offset" => repr(data.offset), "sigest" => data.model["sigest"],
            "nu" => data.model["nu"], "q" => data.model["q"]
        )
    elseif data.kind === :crisk
        push!(settings, "offsets" => join(repr.(data.offsets), ','), "K" => data.K)
    elseif data.kind === :recurrent
        push!(settings, "offset" => repr(data.offset))
    else
        # wbart centres at fmean and does not rescale: the package's prior in
        # original units (design note parity/bart-r, matching checklist).
        transform = package_fit.data.transform
        model = package_fit.model
        scale = Float64(transform.scale)
        push!(
            settings, "fmean" => repr(Float64(transform.offset)),
            "sigmaf" => repr(scale * sqrt(BART._leaf_variance(model) * model.ntrees)),
            "lambda" => repr(scale^2 * model.lambda), "nu" => model.nu
        )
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
    success(process) || error("bart_r_m8.R failed:\n" * String(take!(log)))
    lines = readlines(joinpath(dir, "draws.tsv"))
    values = [parse.(Float64, split(line, '\t')) for line in lines[2:end]]
    chains, nsave = Int(plan["chains"]), Int(plan["nsave"])
    length(values) == chains * nsave || error("the engine returned $(length(values)) draws")
    column(c) = permutedims(reshape([row[c] for row in values], nsave, chains))
    series = Dict{String, Matrix{Float64}}()
    nq = size(data.probes, 1)
    if data.kind === :binary
        for q in 1:nq
            series["f(P(y=1), probe $q)"] = column(2 + q)
        end
        series["tree_size"] = (column(size(values[1], 1)) .+ data.m) ./ data.m
    elseif data.kind === :categorical
        for q in 1:nq, j in 1:3
            series["f(pi_$j, probe $q)"] = column(2 + (q - 1) * 3 + j)
        end
    elseif data.kind === :survival
        K = length(data.grid_times)
        for q in 1:nq, j in Int.(data.model["report_times"])
            series["f(S(t_$j | probe $q))"] = column(2 + (q - 1) * K + j)
        end
    elseif data.kind === :crisk
        # surv.test, cif.test, cif.test2 (each nq K columns), splits2, splits.
        K = length(data.grid_times)
        for q in 1:nq, j in Int.(data.model["report_times"])
            series["f(S(t_$j | probe $q))"] = column(2 + (q - 1) * K + j)
            series["f(F1(t_$j | probe $q))"] = column(2 + nq * K + (q - 1) * K + j)
            series["f(F2(t_$j | probe $q))"] = column(2 + 2 * nq * K + (q - 1) * K + j)
        end
        series["tree_size"] = (column(size(values[1], 1)) .+ data.m) ./ data.m
        series["tree_size_2"] = (column(size(values[1], 1) - 1) .+ data.m) ./ data.m
    elseif data.kind === :recurrent
        # cum.test: every training subject at every grid time.
        K = length(data.grid_times)
        for (q, subject) in enumerate(data.probes), j in Int.(data.model["report_times"])
            series["f(Lambda(t_$j | probe $q))"] = column(2 + (subject - 1) * K + j)
        end
        series["tree_size"] = (column(size(values[1], 1)) .+ data.m) ./ data.m
    else
        name = data.kind === :aft ? "f(mean log time, probe " : "f(probe "
        for q in 1:nq
            series[name * "$q)"] = column(2 + q)
        end
        series["sigma2"] = column(2 + nq + 1)
        series["tree_size"] = (column(size(values[1], 1)) .+ data.m) ./ data.m
    end
    realized = Dict(
        String(split(line, '\t')[1]) => String(strip(split(line, '\t')[2]))
            for line in readlines(joinpath(dir, "realized.tsv"))
    )
    if data.kind === :crisk
        # The engine's cutpoints of both models against the package's grid.
        # R's reading of 17-digit decimals can be one unit in the last place
        # off, so the comparison is relative, at 1e-14.
        lines = readlines(joinpath(dir, "grids.txt"))
        grids = [parse.(Float64, split(line, ',')) for line in lines]
        expected = vcat(data.grid, data.grid2)
        realized["grids_equal"] = string(
            length.(grids) == length.(expected) &&
                all(isapprox.(grids, expected; rtol = 1.0e-14))
        )
    end
    if data.kind === :recurrent
        # The engine's prediction design against the package's (as above).
        rows = [
            parse.(Float64, split(line, '\t')) for line in readlines(
                    joinpath(
                        dir,
                        "tx_test.tsv"
                    )
                )
        ]
        engine_test = permutedims(reduce(hcat, rows))
        realized["tx_test_equal"] = string(
            size(engine_test) == size(data.test) &&
                isapprox(engine_test, data.test; rtol = 1.0e-14)
        )
    end
    return series, realized
end

"""
Run one workload with one plan: both sides, the screen, and the realized
settings. Returns a Dict ready for a summary file.
"""
function compare_workload(entry, plan_name, seed_label, dir; manifest = manifest())
    plan = merge(manifest[plan_name], get(get(entry, "plans", Dict()), plan_name, Dict()))
    margins = Dict{String, Any}(plan["margins"])
    haskey(entry, "margins") && haskey(entry["margins"], plan_name) &&
        merge!(margins, entry["margins"][plan_name])
    data = workload(entry)
    package, fit = run_package(data, plan, seed_label)
    engine, realized = run_engine(
        data, plan, seed_label, joinpath(dir, entry["id"]);
        package_fit = fit
    )
    policy = Dict{String, Any}(manifest["policy"])
    # Named series on both sides (a Dict as side b would mean exact values).
    comparison = OracleRunner.compare(
        package, collect(engine), margins, policy;
        label_a = "package", label_b = "bart-r"
    )
    return Dict{String, Any}(
        "workload" => entry["id"], "plan" => plan_name,
        "seed_label" => seed_label, "chains" => plan["chains"], "burn" => plan["burn"],
        "thin" => plan["thin"], "nsave" => plan["nsave"], "realized" => realized,
        "comparison" => comparison, "expected" => entry["expected"]
    )
end

end # module
