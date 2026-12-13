# Reference suite for backlog gaps 13 and 14 (bartMachine specification
# addendum 1): the checks declared in
# test/reference/bartmachine-addendum1-manifest.json.
#
# - The Shapiro-Wilk statistic and p-value of `error_assumptions` against R's
#   stats::shapiro.test (needs R only).
# - The fill of bartMachine 1.4.2's mean imputation against the package's
#   training means (needs bartMachine and a JDK).
# - The path rule of interaction constraints in bartMachine's trees: the rule
#   the package implements holds in every engine tree read, and the engine
#   shows the non-transitive and additive cases (needs bartMachine).
#
# Without R or bartMachine the checks that need them are skipped, an error
# with BART_REQUIRE_REFERENCE=true. Results are written under
# BART_REFERENCE_OUTPUT when it is set.

module BMAddendum

    using BayesianAdditiveRegressionTrees
    using JSON
    using Random: randexp
    using StableRNGs: StableRNG
    using ..OracleRunner

    const BART = BayesianAdditiveRegressionTrees
    const MANIFEST = joinpath(OracleRunner.REFERENCE_DIR, "bartmachine-addendum1-manifest.json")
    const ADAPTER = joinpath(OracleRunner.ADAPTER_DIR, "bartmachine_addendum.R")

    manifest() = JSON.parsefile(MANIFEST)

    function environment()
        env = OracleRunner.adapter_environment()
        file = joinpath(OracleRunner.REFERENCE_DIR, ".env", "java_home")
        if !haskey(env, "JAVA_HOME") && isfile(file)
            env["JAVA_HOME"] = strip(read(file, String))
        end
        return env
    end

    function r_available()
        exe = OracleRunner.rscript()
        exe === nothing && return false
        return success(ignorestatus(`$exe --version`))
    end

    function bartmachine_version()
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

    function run_adapter(dir, settings)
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
        success(process) || error("the bartMachine addendum adapter failed:\n$(String(take!(log)))")
        return nothing
    end

    _cell(x) = isnan(x) ? "NA" : repr(x)
    function write_frame(path, header, M)
        return open(path, "w") do io
            println(io, join(header, '\t'))
            for i in axes(M, 1)
                println(io, join((_cell(M[i, j]) for j in axes(M, 2)), '\t'))
            end
        end
    end

    function shapiro_samples(spec)
        rng = StableRNG(Int(spec["samples"]["seed"]))
        return [
            randexp(rng, n) .+ (isodd(k) ? 1.0 : 0.0) .* randn(rng, n)
                for (k, n) in enumerate(Int.(spec["samples"]["sizes"]))
        ]
    end

    function check_shapiro(spec, dir)
        samples = shapiro_samples(spec)
        open(joinpath(dir, "samples.txt"), "w") do io
            for x in samples
                println(io, join(repr.(x), " "))
            end
        end
        run_adapter(dir, ["task" => "shapiro"])
        rows = [split(l, '\t') for l in readlines(joinpath(dir, "shapiro.tsv"))]
        tol = spec["tolerance"]
        out = []
        for (x, r) in zip(samples, rows)
            W, p = parse(Float64, r[2]), parse(Float64, r[3])
            mine = BART._shapiro_wilk(x)
            push!(
                out, (
                    n = length(x), W = mine.W, W_R = W, p = mine.pvalue, p_R = p,
                    W_rel = abs(mine.W - W) / W,
                    p_rel = p >= tol["pvalue_floor"] ? abs(mine.pvalue - p) / p : 0.0,
                )
            )
        end
        return out
    end

    function mean_data(spec)
        d = spec["data"]
        rng = StableRNG(Int(d["seed"]))
        n, p = Int(d["n"]), Int(d["p"])
        X = rand(rng, n, p)
        y = 3 .* X[:, 2] .+ 0.2 .* randn(rng, n)
        for j in (1, 3), i in 1:n
            rand(rng) < 0.2 && (X[i, j] = NaN)
        end
        return X, y
    end

    function check_mean(spec, dir)
        X, y = mean_data(spec)
        names = ["x$j" for j in axes(X, 2)]
        write_frame(joinpath(dir, "X.tsv"), names, X)
        write_frame(joinpath(dir, "y.tsv"), ["y"], reshape(y, :, 1))
        run_adapter(dir, ["task" => "mean", "seed" => string(spec["engine_settings"]["seed"])])
        fit = bart_mia(
            [isnan(x) ? missing : x for x in X], y; ntrees = 2, nburn = 1, nsave = 1,
            seed = 1, impute_mean = true
        )
        rows = [split(l, '\t') for l in readlines(joinpath(dir, "fill.tsv"))[2:end]]
        return [
            (
                row = parse(Int, r[1]), column = parse(Int, r[2]), engine = parse(Float64, r[3]),
                package = fit.imputation_means[parse(Int, r[2])],
            ) for r in rows
        ]
    end

    function friedman(spec)
        d = spec["data"]
        rng = StableRNG(Int(d["seed"]))
        n, p = Int(d["n"]), Int(d["p"])
        X = rand(rng, n, p)
        y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
            10 .* X[:, 4] .+ 5 .* X[:, 5] .+ randn(rng, n)
        return X, y
    end

    # The path rule: the allowed set of every internal node from its ancestors.
    function path_rule_violations(paths_and_edges, groups, p)
        listed = Set(vcat(groups...))
        partners(a) = Set(vcat([a], [g for g in groups if a in g]...))
        violations = 0
        for cols in paths_and_edges
            allowed = nothing
            for j in cols
                allowed === nothing || j in allowed || (violations += 1)
                allowed = j in listed ? partners(j) : allowed
            end
        end
        return violations
    end

    function check_constraints(spec, set, dir)
        X, y = friedman(spec)
        p = size(X, 2)
        write_frame(joinpath(dir, "X.tsv"), ["x$j" for j in 1:p], X)
        write_frame(joinpath(dir, "y.tsv"), ["y"], reshape(y, :, 1))
        es = spec["engine_settings"]
        groups = [Int.(g) for g in set["constraints"]]
        run_adapter(
            dir, [
                "task" => "constraints", "seed" => string(es["seed"]),
                "ntrees" => string(es["num_trees"]), "burn" => string(es["num_burn_in"]),
                "nsave" => string(es["num_iterations_after_burn_in"]),
                "draws" => join(es["draws"], ","),
                "constraints" => join([join(g, ",") for g in groups], ";"),
            ]
        )
        edges = [parse.(Int, split(l, '\t')) for l in readlines(joinpath(dir, "edges.tsv"))[2:end]]
        paths = [
            let f = split(l, '\t')
                isempty(f[3]) ? Int[] : parse.(Int, split(f[3], ','))
            end
                for l in readlines(joinpath(dir, "paths.tsv"))[2:end]
        ]
        # A root-to-leaf path holds every ancestor chain of the tree, so the rule
        # is checked along each path.
        violations = path_rule_violations(paths, groups, p)
        cross = count(e -> e[3] != e[4], edges)
        with13 = count(c -> 1 in c && 3 in c, paths)
        maxdistinct = maximum(length(unique(c)) for c in paths)
        return (
            id = set["id"], constraints = groups, edges = length(edges), cross_edges = cross,
            paths = length(paths), violations = violations, paths_with_1_and_3 = with13,
            max_distinct_columns_per_path = maxdistinct,
        )
    end

end # module BMAddendum

@testset "Backlog gaps 13 and 14: bartMachine addendum 1 checks" begin
    spec = BMAddendum.manifest()["checks"]
    output = let dir = get(ENV, "BART_REFERENCE_OUTPUT", "")
        isempty(dir) ? mktempdir() : mkpath(joinpath(dir, "bartmachine-addendum1"))
    end
    summary = Dict{String, Any}()
    if !BMAddendum.r_available()
        REFERENCE_MODE.required && error("R is required for the Shapiro-Wilk check but not found")
        @info "R is not available; the Shapiro-Wilk reference check is skipped"
    else
        @testset "Shapiro-Wilk against R's shapiro.test" begin
            dir = mkpath(joinpath(output, "shapiro"))
            rows = BMAddendum.check_shapiro(spec["shapiro_wilk"], dir)
            tol = spec["shapiro_wilk"]["tolerance"]
            for r in rows
                @test r.W_rel <= tol["W_rtol"]
                @test r.p_rel <= tol["pvalue_rtol"]
            end
            summary["shapiro_wilk"] = rows
            println(
                stderr, "  Shapiro-Wilk vs R: worst relative W ", maximum(r.W_rel for r in rows),
                ", p ", maximum(r.p_rel for r in rows)
            )
        end
    end
    if BMAddendum.bartmachine_version() != "1.4.2"
        REFERENCE_MODE.required && error("bartMachine 1.4.2 is required but not installed")
        @info "bartMachine 1.4.2 is not installed; the addendum 1 engine checks are skipped"
    else
        @testset "mean imputation: bartMachine's fill equals the training mean" begin
            dir = mkpath(joinpath(output, "mean"))
            rows = BMAddendum.check_mean(spec["mean_imputation"], dir)
            @test length(rows) > 20
            rtol = spec["mean_imputation"]["tolerance"]["rtol"]
            worst = maximum(abs(r.engine - r.package) / abs(r.package) for r in rows)
            @test worst <= rtol
            summary["mean_imputation"] = (entries = length(rows), worst_relative = worst)
            println(
                stderr, "  mean imputation vs bartMachine: ", length(rows),
                " entries, worst relative difference ", worst
            )
        end
        @testset "interaction constraints: the path rule in bartMachine's trees" begin
            cspec = spec["interaction_constraints"]
            results = []
            for set in cspec["sets"]
                dir = mkpath(joinpath(output, "constraints-" * set["id"]))
                r = BMAddendum.check_constraints(cspec, set, dir)
                req = set["require"]
                @test r.violations == req["violations"]
                haskey(req, "min_edges") && @test r.edges >= req["min_edges"]
                haskey(req, "min_paths_with_1_and_3") &&
                    @test r.paths_with_1_and_3 >= req["min_paths_with_1_and_3"]
                haskey(req, "max_distinct_columns_per_path") &&
                    @test r.max_distinct_columns_per_path <= req["max_distinct_columns_per_path"]
                push!(results, r)
                println(stderr, "  constraints ", r.id, " vs bartMachine: ", r)
            end
            summary["interaction_constraints"] = results
        end
    end
    open(joinpath(output, "summary-bartmachine-addendum1.json"), "w") do io
        JSON.print(io, summary, 2)
    end
end
