# M5: the package extensions. Each is loaded here (they are test
# dependencies) and checked against the core function it wraps.

import DecisionTree
using CategoricalArrays: categorical
using DataFrames: DataFrame
using MCMCChains: MCMCChains, Chains
using MCMCDiagnosticTools: MCMCDiagnosticTools
using MLJModelInterface: MLJModelInterface
using MLJTestInterface: MLJTestInterface
using RecipesBase: RecipesBase
using StatsModels: @formula
using Statistics: median

@testset "Extensions" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    @test Base.get_extension(BART, :BayesianAdditiveRegressionTreesCategoricalArraysExt) !==
        nothing
    for ext in (
            :JSONExt, :MCMCChainsExt, :MCMCDiagnosticToolsExt, :MLJModelInterfaceExt,
            :RecipesBaseExt, :StatsModelsExt, :DecisionTreeExt,
        )
        @test Base.get_extension(BART, Symbol(:BayesianAdditiveRegressionTrees, ext)) !==
            nothing
    end

    rng = StableRNG(31)
    n = 40
    x = rand(rng, n)
    g = rand(rng, ["a", "b", "c"], n)
    s = rand(rng, ["S", "M", "L"], n)
    y = sin.(3 .* x) .+ (g .== "b") .+ 0.5 .* (s .== "L")

    @testset "CategoricalArrays" begin
        # Declared levels in declared order, unused ones included; an ordered
        # array gives integer codes.
        unordered = categorical(g; levels = ["c", "b", "a", "z"])
        ordered = categorical(s; levels = ["S", "M", "L"], ordered = true)
        table = (x = x, g = unordered, s = ordered)
        map = PredictorMap(table)
        @test map.column_names == ["x", "g[c]", "g[b]", "g[a]", "g[z]", "s"]
        @test [v.kind for v in map.variables] == [:numeric, :unordered, :ordered]
        @test map.variables[3].levels == ["S", "M", "L"]
        encoded = encode_predictors(map, table)
        @test encoded[:, 6] == [findfirst(==(v), ["S", "M", "L"]) for v in s]
        @test encoded[:, 2:5] == [Float64(v == level) for v in g, level in ["c", "b", "a", "z"]]
        # The same coding as the equivalent string columns with the same
        # level options.
        strings = PredictorMap((x = x, g = g, s = s); ordered = [:s => ["S", "M", "L"]])
        @test encode_predictors(strings, (x = x, g = g, s = s))[:, [1, 4, 3, 2]] ==
            encoded[:, 1:4]
        @test encode_predictors(strings, (x = x, g = g, s = s))[:, 5] == encoded[:, 6]
        # Prediction accepts plain strings for a categorical-array column and
        # a view of a categorical array.
        @test encode_predictors(map, (x = x[1:3], g = g[1:3], s = s[1:3])) == encoded[1:3, :]
        @test PredictorMap((g = view(unordered, 1:5),)).variables[1].levels ==
            ["c", "b", "a", "z"]
        fit = bart(DataFrame(table), y; ntrees = 5, nburn = 10, nsave = 10, seed = 1)
        @test fit.data.feature_names == map.column_names
        @test length(predict(fit, DataFrame(table)[1:4, :])) == 4
    end

    @testset "StatsModels formula" begin
        df = DataFrame(y = y, x = x, g = g, s = s, unused = randn(rng, n))
        fit = bart(
            @formula(y ~ x + g + s), df; ordered = [:s => ["S", "M", "L"]],
            ntrees = 5, nburn = 10, nsave = 10, seed = 2
        )
        direct = bart(
            (x = x, g = g, s = s), y; ordered = [:s => ["S", "M", "L"]],
            ntrees = 5, nburn = 10, nsave = 10, seed = 2
        )
        @test fit == direct
        @test predict(fit, df) == predict(direct, df)
        @test predict(fit, df[1:5, :]) == predict(
            direct, (
                x = x[1:5], g = g[1:5],
                s = s[1:5],
            )
        )
        # An intercept term is ignored; StatsAPI.fit is the same call.
        @test bart(@formula(y ~ 1 + x), df; ntrees = 5, nburn = 5, nsave = 5, seed = 3) ==
            bart((x = x,), y; ntrees = 5, nburn = 5, nsave = 5, seed = 3)
        @test BART.StatsAPI.fit(
            BARTFit, @formula(y ~ x), df; ntrees = 5, nburn = 5,
            nsave = 5, seed = 3
        ) == bart(
            (x = x,), y; ntrees = 5, nburn = 5, nsave = 5,
            seed = 3
        )
        @test occursin(
            "column names only",
            message_of(() -> bart(@formula(y ~ x * g), df; ntrees = 5))
        )
        @test occursin(
            "column names only",
            message_of(() -> bart(@formula(y ~ log(x)), df; ntrees = 5))
        )
        @test occursin("has no column q", message_of(() -> bart(@formula(y ~ q), df)))
        @test occursin("at least one predictor", message_of(() -> bart(@formula(y ~ 1), df)))
        @test occursin(
            "must be a Tables.jl table",
            message_of(() -> bart(@formula(y ~ x), ones(3, 3)))
        )
    end

    X = hcat(x, rand(rng, n))
    fit2 = bart(
        X, y; ntrees = 6, nburn = 20, nsave = 25, nchains = 2, seed = 4,
        retain = (:trees, :probes), probes = X[1:2, :]
    )

    @testset "MCMCChains" begin
        chains = Chains(fit2)
        @test size(chains) == (25, 6, 2)
        @test names(chains, :parameters) == [:sigma, Symbol("f_probe[1]"), Symbol("f_probe[2]")]
        @test names(chains, :internals) == [:mean_tree_size, :mean_tree_depth, :total_leaves]
        column(k) = Array(chains.value[:, k, :])
        @test column(1) == fit2.sigma
        @test column(3) == fit2.probe_draws[:, :, 2]
        @test column(4) == tree_sizes(fit2)
        @test column(5) == tree_depths(fit2)
        @test column(6) == fit2.nleaves
        @test collect(range(chains)) == collect(21:45)
        @test size(Chains(fit2; probes = false)) == (25, 4, 2)
        @test chains.info.model_fingerprint == fit2.model_fingerprint
    end

    @testset "MCMCDiagnosticTools and the display of a fit" begin
        diagnostics = convergence_diagnostics(fit2)
        @test diagnostics.computed
        samples = reshape(Float64.(fit2.sigma), 25, 2, 1)
        @test diagnostics.rhat == only(MCMCDiagnosticTools.rhat(samples))
        @test diagnostics.ess_bulk == only(MCMCDiagnosticTools.ess(samples; kind = :bulk))
        @test diagnostics.ess_tail == only(MCMCDiagnosticTools.ess(samples; kind = :tail))
        # 50 draws in all cannot reach an ESS of 400: a plain warning.
        @test any(
            w -> occursin("bulk effective sample size of sigma", w),
            diagnostics.warnings
        )
        relaxed = convergence_diagnostics(fit2; ess_threshold = 1, rhat_threshold = 100)
        @test isempty(relaxed.warnings)
        strict = convergence_diagnostics(fit2; rhat_threshold = 1.0 + 1.0e-12)
        @test any(w -> occursin("R-hat of sigma is", w), strict.warnings) ==
            (diagnostics.rhat > 1.0 + 1.0e-12)
        shown = sprint(show, MIME"text/plain"(), fit2)
        @test occursin("acceptance: grow", shown)
        @test occursin("sigma: R-hat", shown)
        @test occursin("WARNING: The bulk effective sample size", shown)
        # Too few draws: reported, not thrown.
        tiny = bart(X, y; ntrees = 3, nburn = 2, nsave = 2, seed = 5)
        @test any(
            w -> occursin("could not be computed", w) || occursin("below", w),
            convergence_diagnostics(tiny).warnings
        )
        @test occursin(
            "rhat_threshold must be positive",
            message_of(() -> convergence_diagnostics(fit2; rhat_threshold = 0))
        )
        # A model without a noise standard deviation (probit).
        probit = bart(
            X, Float64.(y .> median(y)); outcome = ProbitOutcome(), ntrees = 4,
            nburn = 5, nsave = 20, nchains = 2, seed = 8, retain = (:trees, :probes),
            probes = X[1:2, :]
        )
        probit_diagnostics = convergence_diagnostics(probit)
        @test !probit_diagnostics.computed
        @test occursin("no noise standard deviation", only(probit_diagnostics.warnings))
        shown_probit = sprint(show, MIME"text/plain"(), probit)
        @test occursin("probit BART", shown_probit)
        @test occursin("noise standard deviation: none", shown_probit)
        probit_chains = Chains(probit)
        @test names(probit_chains, :parameters) == [Symbol("f_probe[1]"), Symbol("f_probe[2]")]
        @test Array(probit_chains.value[:, 1, :]) == probit.probe_draws[:, :, 1]
    end

    @testset "MLJ model interface" begin
        MMI = MLJModelInterface
        model = BARTRegressor(ntrees = 5, nburn = 10, nsave = 10, seed = 6)
        @test model isa MMI.Deterministic
        @test BART._mlj_model_type(:BARTRegressor) === typeof(model)
        @test MMI.load_path(typeof(model)) ==
            "BayesianAdditiveRegressionTrees._mlj_model_type(:BARTRegressor)"
        table = (x = x, g = categorical(g))
        fitresult, cache, report = MMI.fit(model, 0, table, y)
        @test fitresult == bart(table, y; ntrees = 5, nburn = 10, nsave = 10, seed = 6)
        @test MMI.predict(model, fitresult, table) == predict(fitresult, table)
        @test MMI.fitted_params(model, fitresult).fit === fitresult
        @test isequal(report.acceptance, acceptance_rates(fitresult))
        @test report.seed == 6
        # Hyperparameters are checked by the model's constraints.
        bad = BARTRegressor(ntrees = 5)
        bad.ntrees = 0
        @test !isempty(MMI.clean!(bad))
        # MLJ's own interface tests. They construct the model from its type,
        # so they run the default hyperparameters (200 trees, 1000 + 1000
        # sweeps) on a small data set.
        X_boston, y_boston = MLJTestInterface.make_regression()
        rows = 1:60
        X_mlj = map(column -> column[rows], X_boston)
        y_mlj = y_boston[rows]
        failures, summary = MLJTestInterface.test(
            [typeof(model)], X_mlj, y_mlj;
            mod = @__MODULE__, level = 2, throw = false, verbosity = 0
        )
        @test isempty(failures)
    end

    @testset "MLJ model for bart_mia" begin
        MMI = MLJModelInterface
        model = MIARegressor(
            ntrees = 5, nburn = 10, nsave = 10, seed = 6,
            missing_indicators = true, interaction_constraints = [[1], ["x2", "M_x2"]]
        )
        @test model isa MMI.Deterministic
        @test BART._mlj_model_type(:MIARegressor) === typeof(model)
        @test MMI.load_path(typeof(model)) ==
            "BayesianAdditiveRegressionTrees._mlj_model_type(:MIARegressor)"
        x2 = Vector{Union{Missing, Float64}}(rand(StableRNG(8), n))
        x2[1:5] .= missing
        table = (x1 = x, x2 = x2)
        fitresult, cache, report = MMI.fit(model, 0, table, y)
        direct = bart_mia(
            table, y; ntrees = 5, nburn = 10, nsave = 10, seed = 6,
            missing_indicators = true, interaction_constraints = [[1], ["x2", "M_x2"]]
        )
        @test MMI.predict(model, fitresult, table) == predict(direct, table)
        @test fitresult.interaction_constraints == [[1], [2, 3]]
        @test MMI.fitted_params(model, fitresult).fit === fitresult
        @test report.names == ["x1", "x2", "M_x2"] && report.seed == 6
        bad = MIARegressor(ntrees = 5)
        bad.nsave = 0
        @test !isempty(MMI.clean!(bad))
        X_boston, y_boston = MLJTestInterface.make_regression()
        rows = 1:60
        X_mlj = map(column -> column[rows], X_boston)
        y_mlj = y_boston[rows]
        failures, summary = MLJTestInterface.test(
            [typeof(model)], X_mlj, y_mlj;
            mod = @__MODULE__, level = 2, throw = false, verbosity = 0
        )
        @test isempty(failures)
    end

    @testset "MLJ classifier" begin
        MMI = MLJModelInterface
        # The probabilities of a vector of UnivariateFinite distributions. `pdf`
        # belongs to the package that implements the distributions
        # (CategoricalDistributions, loaded by MLJTestInterface), not to MMI.
        pdf_of(d, level) = getfield(parentmodule(typeof(d)), :pdf).(d, level)
        table = (x = x, g = categorical(g))
        settings = (ntrees = 5, nburn = 10, nsave = 10, seed = 7)
        map = PredictorMap(table)
        encoded = encode_predictors(map, table)
        # Two classes, pool order ("high" second): the binary fit of "high".
        label = categorical(ifelse.(y .> median(y), "high", "low"); levels = ["low", "high"])
        for link in (:probit, :logit)
            model = BARTClassifier(; link = link, settings...)
            @test model isa MMI.Probabilistic
            @test BART._mlj_model_type(:BARTClassifier) === typeof(model)
            @test MMI.load_path(typeof(model)) ==
                "BayesianAdditiveRegressionTrees._mlj_model_type(:BARTClassifier)"
            fitresult, _, report = MMI.fit(model, 0, table, label)
            outcome = link === :probit ? ProbitOutcome() : LogitOutcome()
            reference = bart(encoded, Int.(label .== "high"); outcome = outcome, settings...)
            @test fitresult.fit == reference
            @test fitresult.preprocessing == map
            @test MMI.fitted_params(model, fitresult).fit === fitresult.fit
            @test report.seed == 7 && report.nclasses == 2
            distributions = MMI.predict(model, fitresult, table)
            p = predict(reference, encoded)
            @test pdf_of(distributions, "high") ≈ p
            @test pdf_of(distributions, "low") ≈ 1 .- p
            @test Set(string.(MMI.classes(distributions[1]))) == Set(["low", "high"])
        end
        # Three classes: bart_multinomial on the pool codes, in pool order.
        three = categorical(g; levels = ["c", "a", "b"])
        codes = [findfirst(==(v), ["c", "a", "b"]) for v in g]
        for construction in (:sequential, :one_vs_rest)
            model = BARTClassifier(; construction = construction, settings...)
            fitresult, _, report = MMI.fit(model, 0, table, three)
            reference = bart_multinomial(
                encoded, codes; construction = construction,
                settings...
            )
            @test predict(fitresult.fit, encoded) == predict(reference, encoded)
            @test report.nclasses == 3
            distributions = MMI.predict(model, fitresult, table)
            probabilities = predict(reference, encoded)
            for (j, level) in enumerate(["c", "a", "b"])
                @test pdf_of(distributions, level) ≈ probabilities[:, j]
            end
        end
        # A class of the pool without training rows is an error, not a zero.
        sparse = categorical(g[g .!= "c"]; levels = ["a", "b", "c"])
        sub = (x = x[g .!= "c"], g = categorical(g[g .!= "c"]))
        @test occursin(
            "no row has class c",
            message_of(() -> MMI.fit(BARTClassifier(; settings...), 0, sub, sparse))
        )
        bad = BARTClassifier(; settings...)
        bad.link = :cloglog
        @test !isempty(MMI.clean!(bad))
        # MLJ's own interface tests, binary and multiclass. They construct
        # the model from its type, so they run the default hyperparameters
        # (50 trees, 1000 + 1000 sweeps) on small data sets.
        for (X_mlj, y_mlj) in (MLJTestInterface.make_binary(), MLJTestInterface.make_multiclass())
            failures, summary = MLJTestInterface.test(
                [BART._mlj_model_type(:BARTClassifier)],
                X_mlj, y_mlj; mod = @__MODULE__, level = 2, throw = false, verbosity = 0
            )
            @test isempty(failures)
        end
    end

    @testset "Plots recipes through RecipesBase" begin
        # Plots answers this for its attributes; without Plots loaded every
        # attribute is accepted, so the recipe can be applied directly.
        if isempty(methods(RecipesBase.is_key_supported))
            @eval RecipesBase.is_key_supported(::Symbol) = true
        end
        # Apply recipes the way Plots does, down to series of arrays.
        function expand(attributes, args...)
            out = RecipesBase.RecipeData[]
            for data in RecipesBase.apply_recipe(attributes, args...)
                if length(data.args) == 1 && !(data.args[1] isa AbstractArray)
                    append!(out, expand(data.plotattributes, data.args[1]))
                else
                    push!(out, data)
                end
            end
            return out
        end
        apply(kind; kwargs...) = expand(Dict{Symbol, Any}(:kind => kind, kwargs...), fit2)
        sigma_series = apply(:sigma)
        @test length(sigma_series) == 2
        @test sigma_series[1].args[2] == fit2.sigma[:, 1]
        @test sigma_series[2].args[2] == fit2.sigma[:, 2]
        fitted_series = apply(:fitted)
        @test length(fitted_series) == 2
        @test fitted_series[end].args == (fit2.y, fit2.fitted_mean)
        inclusion = apply(:inclusion)
        @test inclusion[1].args[2] == variable_inclusion(fit2).mean_proportion
        pd = apply(:partial_dependence; :variable => 1, :pd_grid => [0.2, 0.8], :ice => true)
        expected = partial_dependence(fit2, 1; grid = [0.2, 0.8])
        @test length(pd) == n + 1
        @test pd[end].args == ([0.2, 0.8], expected.mean)
        table_fit = bart((x = x, g = g), y; ntrees = 5, nburn = 10, nsave = 10, seed = 7)
        categorical_pd = expand(
            Dict{Symbol, Any}(
                :kind => :partial_dependence,
                :variable => :g
            ), table_fit
        )
        @test categorical_pd[1].args[2] == partial_dependence(table_fit, :g).mean
        # Two variables: a heatmap of the mean on the product grid (gap 17).
        grids = ([0.2, 0.8], [0.1, 0.5, 0.9])
        heat = apply(:partial_dependence; :variable => (1, 2), :pd_grid => grids)
        expected2 = partial_dependence(fit2, (1, 2); grid = grids)
        @test length(heat) == 1
        @test heat[1].args == (grids[1], grids[2], permutedims(expected2.mean))
        @test heat[1].plotattributes[:seriestype] == :heatmap
        factor_heat = expand(
            Dict{Symbol, Any}(
                :kind => :partial_dependence,
                :variable => (:x, :g)
            ), table_fit
        )
        @test factor_heat[1].args[3] == permutedims(partial_dependence(table_fit, (:x, :g)).mean)
        @test occursin(
            "one variable only", message_of(
                () -> apply(
                    :partial_dependence;
                    :variable => (1, 2), :ice => true
                )
            )
        )
        @test occursin("kind must be one of", message_of(() -> apply(:violin)))
    end
end
