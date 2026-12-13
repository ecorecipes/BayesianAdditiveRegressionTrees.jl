# Reference suite for the M5 sampler core (layer T6): dbarts 0.9-34,
# restricted to grow and prune moves, against the exact posterior of tiny
# problems for the probit outcome and for precision observation weights, as
# predeclared in test/reference/m5-oracle-manifest.json. The package under
# the same tree-prior policy (dbarts' globally conditioned prior) is run
# against the same exact posterior as a control.
#
# The engine is run through its public interface by
# test/reference/adapters/dbarts_m5.R; the exact posteriors come from
# test/m5_probit_reference.jl and test/m5_ensemble_reference.jl on the
# support of test/grid_tree_reference.jl. The screen, its margins, chains,
# lengths and seeds are the manifest's; the rule and readiness gates are
# those of equivalence-manifest.json (OracleRunner.compare). Without dbarts
# at its pinned release the suite is skipped (an error with
# BART_REQUIRE_REFERENCE=true).

const M5O_MANIFEST = JSON.parsefile(joinpath(_TESTDIR, "reference", "m5-oracle-manifest.json"))
const M5O_SCRIPT = joinpath(_TESTDIR, "reference", "adapters", "dbarts_m5.R")

function m5o_data(entry)
    if entry["id"] == "tiny_probit_p2"
        X, probes = Matrix{Float64}(M4Tiny.P2.X), Matrix{Float64}(M4Tiny.P2.probes)
    else
        X = Matrix{Float64}(reduce(vcat, permutedims.(entry["X"])))
        probes = Matrix{Float64}(reduce(vcat, permutedims.(entry["probes"])))
    end
    y = Float64.(entry["y"])
    weights = haskey(entry, "weights") ? Float64.(entry["weights"]) : nothing
    return (
        X = X, y = y, probes = probes, weights = weights, cuts = M4Tiny.midpoints(X),
        model = entry["model"], probit = entry["outcome"] == "probit",
    )
end

# The exact posterior means of the functionals, by name, under dbarts'
# policy (grid-normalized rule measure, leaves non-empty).
function m5o_exact(data)
    model = data.model
    p = size(data.X, 2)
    alpha, beta = Float64(model["alpha"]), Float64(model["beta"])
    m = Int(model["ntrees"])
    routing = TreeReference.Support(data.X, data.cuts, alpha, beta, nothing, 1, ones(p))
    grid = GridTreeReference.Support(
        data.X, data.cuts, alpha, beta, nothing, 1, ones(p),
        false, 0, 1.0
    )
    enumerated = GridTreeReference.enumerate_trees(grid)
    leaves(tree) = tree === nothing ? 1 : leaves(tree[3]) + leaves(tree[4])
    exact = Dict{String, Float64}()
    if data.probit
        tau2 = (3 / (Float64(model["k"]) * sqrt(m)))^2
        reference = ProbitReference.posterior(
            routing, Bool.(data.y), Float64(model["offset"]),
            tau2, m, data.probes; nodes = 40, enumerated = enumerated
        )
        for q in axes(data.probes, 1)
            exact["f(probability, probe $q)"] = reference.probe_mean[q]
        end
        exact["tree_size"] = sum(
            reference.probabilities[k] *
                sum(leaves(reference.trees[j]) for j in state) / m
                for (k, state) in enumerate(reference.states)
        )
        return exact
    end
    lo, hi = extrema(data.y)
    center, scale = (lo + hi) / 2, hi - lo
    ystar = (data.y .- center) ./ scale
    k = Float64(model["k"])
    tau2 = 0.25 / (k^2 * m)
    nu, q = Float64(model["nu"]), Float64(model["q"])
    lambda = calibrate_lambda(Float64(model["sigest"]) / scale, nu, q)
    trees = first.(enumerated)
    functionals = state -> [
        M5EnsembleReference.probe_functional(
            routing, trees, state,
            data.probes[r, :], tau2, m
        ) for r in axes(data.probes, 1)
    ]
    reference = M5EnsembleReference.posterior(
        routing, ystar, m, tau2, nu, lambda;
        weights = data.weights, functionals = functionals, enumerated = enumerated
    )
    for r in axes(data.probes, 1)
        exact["f(probe $r)"] = center + scale * reference.functional_mean[r]
    end
    exact["sigma2"] = scale^2 * reference.mean_v
    exact["tree_size"] = sum(
        reference.probabilities[s] *
            sum(leaves(reference.trees[j]) for j in state) / m
            for (s, state) in enumerate(reference.states)
    )
    return exact
end

# Run the engine and return its series (`chains × draws` per functional) and
# the settings it reports.
function m5o_engine(data, plan, seed_label, dir)
    mkpath(dir)
    tsv(name, A) = open(
        io -> foreach(row -> println(io, join(row, '\t')), eachrow(A)),
        joinpath(dir, name), "w"
    )
    tsv("X.tsv", data.X)
    tsv("y.tsv", reshape(data.y, :, 1))
    tsv("probes.tsv", data.probes)
    for (j, c) in enumerate(data.cuts)
        tsv("cuts_$j.tsv", reshape(c, :, 1))
    end
    data.weights === nothing || tsv("weights.tsv", reshape(data.weights, :, 1))
    model = data.model
    settings = Pair{String, Any}[
        "outcome" => data.probit ? "probit" : "gaussian",
        "chains" => plan["chains"], "burn" => plan["burn"], "thin" => plan["thin"],
        "nsave" => plan["nsave"], "seed_label" => seed_label, "ntrees" => model["ntrees"],
        "k" => model["k"], "alpha" => model["alpha"], "beta" => model["beta"],
    ]
    if data.probit
        push!(settings, "offset" => model["offset"])
    else
        append!(settings, ["sigest" => model["sigest"], "nu" => model["nu"], "q" => model["q"]])
    end
    open(joinpath(dir, "settings.tsv"), "w") do io
        for (key, value) in settings
            println(io, key, '\t', value)
        end
    end
    executable = OracleRunner.rscript()
    log = IOBuffer()
    command = setenv(
        `$executable --no-save --no-restore $M5O_SCRIPT $dir`,
        OracleRunner.adapter_environment()
    )
    process = run(pipeline(ignorestatus(command); stdout = log, stderr = log))
    success(process) || error("dbarts_m5.R failed:\n" * String(take!(log)))
    lines = readlines(joinpath(dir, "draws.tsv"))
    header = split(lines[1], '\t')
    values = [parse.(Float64, split(line, '\t')) for line in lines[2:end]]
    column(name) = [row[findfirst(==(name), header)] for row in values]
    chains, nsave = Int(plan["chains"]), Int(plan["nsave"])
    shape(x) = permutedims(reshape(x, nsave, chains))
    series = Dict{String, Matrix{Float64}}()
    m = Int(model["ntrees"])
    for r in axes(data.probes, 1)
        probe = column("probe_$r")
        if data.probit
            series["f(probability, probe $r)"] = shape(ProbitReference.normal_cdf.(probe))
        else
            series["f(probe $r)"] = shape(probe)
        end
    end
    data.probit || (series["sigma2"] = shape(column("sigma") .^ 2))
    series["tree_size"] = shape((column("splits") .+ m) ./ m)
    realized = Dict(
        split(line, '\t')[1] => strip(split(line, '\t')[2])
            for line in readlines(joinpath(dir, "realized.tsv"))
    )
    return series, realized
end

# The package under dbarts' policy, with the same chains and lengths.
function m5o_package(data, plan, seed_label)
    model = data.model
    m = Int(model["ntrees"])
    common = (
        ntrees = m, k = Float64(model["k"]), alpha = Float64(model["alpha"]),
        beta = Float64(model["beta"]), constraint_policy = :globally_conditioned_prior,
        cutpoints = data.cuts, nburn = Int(plan["burn"]), nthin = Int(plan["thin"]),
        nsave = Int(plan["nsave"]), nchains = Int(plan["chains"]), seed = seed_label,
        retain = :probes, probes = data.probes,
    )
    fit = data.probit ?
        bart(
            data.X, Int.(data.y); outcome = ProbitOutcome(; offset = Float64(model["offset"])),
            common...
        ) :
        bart(
            data.X, data.y; sigest = Float64(model["sigest"]), nu = Float64(model["nu"]),
            calibration_q = Float64(model["q"]), weights = data.weights, common...
        )
    series = Dict{String, Matrix{Float64}}()
    for r in axes(data.probes, 1)
        name = data.probit ? "f(probability, probe $r)" : "f(probe $r)"
        series[name] = permutedims(fit.probe_draws[:, :, r])
    end
    data.probit || (series["sigma2"] = permutedims(fit.sigma .^ 2))
    series["tree_size"] = permutedims(fit.nleaves ./ m)
    return series
end

@testset "M5 oracles: dbarts probit and weights" begin
    available = "dbarts" in OracleRunner.available_engines()
    if !available
        REFERENCE_MODE.required && error("dbarts 0.9-34 is required but not installed")
        @info "dbarts 0.9-34 is not installed; the M5 oracle comparisons are skipped"
    else
        manifest = M5O_MANIFEST
        policy = Dict{String, Any}(manifest["policy"])
        plan = manifest["short"]
        margins = plan["margins"]
        seed_label = parse(Int, only(plan["seed_labels"]))
        output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
            isempty(dir) ? mktempdir() : mkpath(dir)
        end
        results = Any[]
        for entry in manifest["workloads"]
            @testset "$(entry["id"])" begin
                data = m5o_data(entry)
                exact = m5o_exact(data)
                series, realized = m5o_engine(
                    data, plan, seed_label,
                    joinpath(output, "m5", entry["id"])
                )
                # The engine reports what was requested.
                number(key) = parse(Float64, realized[key])
                @test number("binary") == (data.probit ? 1 : 0)
                @test number("ntrees") == Int(data.model["ntrees"])
                @test number("base") == Float64(data.model["alpha"])
                @test number("power") == Float64(data.model["beta"])
                @test number("p_birth_death") == 1 - 1.0e-12
                data.probit && @test number("offset") == Float64(data.model["offset"])
                # The weights are passed; the sampler's copy is read back where
                # the engine exposes it.
                data.weights === nothing ||
                    @test realized["weights_match"] == "NA" || number("weights_match") == 1
                engine = OracleRunner.compare(
                    series, exact, margins, policy;
                    label_a = "dbarts", label_b = "exact"
                )
                package = OracleRunner.compare(
                    m5o_package(data, plan, seed_label), exact,
                    margins, policy; label_a = "package", label_b = "exact"
                )
                worst(c) = maximum(row -> something(row["statistic"], Inf), c["functionals"])
                println(
                    stderr, "  M5 oracle ", entry["id"], ": dbarts ", engine["verdict"],
                    " (worst statistic ", round(worst(engine); digits = 3), "), package ",
                    package["verdict"], " (", round(worst(package); digits = 3), ")"
                )
                push!(
                    results, Dict(
                        "workload" => entry["id"], "dbarts" => engine,
                        "package" => package
                    )
                )
                @test package["verdict"] == "pass"
                @test engine["verdict"] == manifest["expected"][entry["id"]]
            end
        end
        open(joinpath(output, "m5-oracles-short.json"), "w") do io
            JSON.print(
                io, Dict(
                    "manifest" => "test/reference/m5-oracle-manifest.json",
                    "plan" => "short", "seed_label" => seed_label, "results" => results
                ), 1
            )
        end
    end
end
