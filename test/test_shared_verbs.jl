# Backlog gaps 2 and 17 (design note plan/open-items, "Feature-superset audit"):
# partial dependence (one and two variables), split counts, acceptance rates,
# convergence diagnostics and Chains for every fit type, and the explicit
# refusals where a verb is not defined.

using MCMCChains: Chains
using MCMCDiagnosticTools: MCMCDiagnosticTools

@testset "Shared verbs for every fit type" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20))
    n = size(X, 1)
    y = X[:, 1] .+ X[:, 2] .+ 0.05 .* sin.(7 .* (1:n))
    z = repeat([0.0, 1.0], 20)
    groups = repeat(["a", "b"], 20)
    basis = collect(1.0:n)
    run = (nburn = 10, nsave = 12, nchains = 2)
    fits = (
        bart = bart(X, y; ntrees = 5, seed = 1, run...),
        fixed_depth = bart_fixed_depth(X, y; max_depth = 2, ntrees = 5, seed = 3, run...),
        multivariate = bart_multivariate(
            X, hcat(y, -y); max_depth = 2, ntrees = 5,
            seed = 3, run...
        ),
        heteroskedastic = bart_heteroskedastic(
            X, y; ntrees = 5, ntrees_variance = 3,
            seed = 3, run...
        ),
        cloglog = bart_cloglog(X, Int.(y .> 1); ntrees = 5, seed = 3, run...),
        multinomial = bart_multinomial(
            X, [x < 0.7 ? 1 : x < 1.4 ? 2 : 3 for x in X[:, 1]];
            ntrees = 5, seed = 3, run...
        ),
        basis = bart_basis(X, y .* basis, basis; ntrees = 4, seed = 6, run...),
        random_effects = bart_random_effects(X, y, groups; ntrees = 5, seed = 2, run...),
        bcf = bcf(
            X, z, y .+ z; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
            seed = 3, run...
        ),
        soft = bart_soft(X, y; ntrees = 5, seed = 4, run...),
        mia = bart_mia(X, y; ntrees = 5, seed = 1, run...),
        particle_gibbs = bart_particle_gibbs(
            X, mu -> -sum(abs2, mu .- y); leaf_sd = 1.0,
            ntrees = 3, seed = 5, run...
        ),
        flex = bart_flex(X, y; ntrees = 5, seed = 4, run...),
        bma = bart_bma(X, y; ntrees = 2),
    )
    # The draws `partial_dependence` averages, from the public prediction
    # functions, as (nsave, nchains, nrows, K).
    as4(a) = ndims(a) == 3 ? reshape(a, size(a)..., 1) : a
    function manual_draws(name, fit, Xg)
        name === :bcf && return begin
            values = cate(fit, Xg)
            [
                values[i, (c - 1) * fit.nsave + d] for d in 1:fit.nsave, c in 1:fit.nchains,
                    i in axes(values, 1), k in 1:1
            ]
        end
        name === :bma && return reshape(predict(fit, Xg), 1, 1, :, 1)
        name === :basis && return as4(predict(fit, Xg, basis; draws = true))
        name === :random_effects && return as4(predict(fit, Xg, groups; draws = true))
        return as4(predict(fit, Xg; draws = true))
    end
    needs_X(name) = name in (:bma, :flex)

    @testset "one variable agrees with a loop over predict: $name" for name in keys(fits)
        fit = fits[name]
        kw = needs_X(name) ? (; X = X) : (;)
        grid = [0.3, 1.6]
        pd = partial_dependence(fit, 1; grid = grid, ice = true, kw...)
        @test pd.variable == "x1"
        @test pd.grid == grid
        for (g, v) in enumerate(grid)
            Xg = copy(X)
            Xg[:, 1] .= v
            D = manual_draws(name, fit, Xg)
            S, C, _, K = size(D)
            expected = [sum(D[s, c, :, k]) / n for s in 1:S, c in 1:C, k in 1:K]
            if name === :bma
                @test pd.draws === nothing && pd.lower === nothing && pd.upper === nothing
                @test pd.mean[g] ≈ expected[1, 1, 1] rtol = 1.0e-12
                @test pd.ice_mean[:, g] ≈ D[1, 1, :, 1] rtol = 1.0e-12
                @test pd.ice_lower === nothing
            elseif K == 1
                @test pd.draws[:, :, g] ≈ expected[:, :, 1] rtol = 1.0e-12
                @test pd.mean[g] ≈ sum(expected) / (S * C) rtol = 1.0e-12
                @test pd.lower[g] <= pd.mean[g] <= pd.upper[g]
                @test pd.ice_mean[:, g] ≈ [sum(D[:, :, i, 1]) / (S * C) for i in 1:n] rtol = 1.0e-12
                @test all(pd.ice_lower[:, g] .<= pd.ice_upper[:, g])
            else
                @test pd.draws[:, :, g, :] ≈ expected rtol = 1.0e-12
                @test pd.mean[g, :] ≈ [sum(expected[:, :, k]) / (S * C) for k in 1:K] rtol = 1.0e-12
                @test size(pd.ice_mean) == (n, 2, K)
            end
        end
        # Shapes: (nsave, nchains, G[, K]) draws, G[ × K] summaries.
        if name !== :bma
            K = name in (:multivariate, :cloglog) ? 2 : name === :multinomial ? 3 : 1
            S, C = 12, 2
            @test size(pd.draws) == (K == 1 ? (S, C, 2) : (S, C, 2, K))
            @test size(pd.mean) == size(pd.lower) == (K == 1 ? (2,) : (2, K))
            @test eltype(pd.mean) == Float64
        end
        # A default grid of training percentiles.
        @test length(partial_dependence(fit, 1; ngrid = 5, kw...).grid) == 5
    end

    @testset "two variables agree with a loop over predict: $name" for name in keys(fits)
        fit = fits[name]
        kw = needs_X(name) ? (; X = X) : (;)
        grids = ([0.3, 1.0, 1.6], [0.0, 1.0])
        pd2 = partial_dependence(fit, (1, "x2"); grid = grids, kw...)
        @test pd2.variables == ("x1", "x2")
        @test pd2.grids == grids
        for (g1, v1) in enumerate(grids[1]), (g2, v2) in enumerate(grids[2])
            Xg = copy(X)
            Xg[:, 1] .= v1
            Xg[:, 2] .= v2
            D = manual_draws(name, fit, Xg)
            S, C, _, K = size(D)
            expected = [sum(D[s, c, :, k]) / n for s in 1:S, c in 1:C, k in 1:K]
            if name === :bma
                @test pd2.draws === nothing
                @test pd2.mean[g1, g2] ≈ expected[1, 1, 1] rtol = 1.0e-12
            elseif K == 1
                @test pd2.draws[:, :, g1, g2] ≈ expected[:, :, 1] rtol = 1.0e-12
                @test pd2.mean[g1, g2] ≈ sum(expected) / (S * C) rtol = 1.0e-12
            else
                @test pd2.draws[:, :, g1, g2, :] ≈ expected rtol = 1.0e-12
            end
        end
        K = name in (:multivariate, :cloglog) ? 2 : name === :multinomial ? 3 : 1
        @test size(pd2.mean) == (K == 1 ? (3, 2) : (3, 2, K))
        # The default grids have up to ngrid = 10 values each.
        default = partial_dependence(fit, (1, 2); kw...)
        @test length(default.grids[1]) <= 10 && default.grids[2] == [0.0, 1.0]
    end

    @testset "a known regression function" begin
        # Two depth-one trees, one on each predictor, the same in every draw:
        # f(x) = g1(x1) + g2(x2) on the transformed scale, so the partial
        # dependence on x1 is g1(v) plus the mean of g2 over the rows, and on
        # (x1, x2) it is g1(v) + g2(w) exactly.
        fit = bart_fixed_depth(
            X, y; max_depth = 1, ntrees = 2, nburn = 2, nsave = 3,
            seed = 7
        )
        fit.var[1, 1, :] .= 1
        fit.cut[1, 1, :] .= 10
        fit.leaf[2, 1, :] .= -1.0
        fit.leaf[3, 1, :] .= 2.0
        fit.var[1, 2, :] .= 2
        fit.cut[1, 2, :] .= 1
        fit.leaf[2, 2, :] .= 0.25
        fit.leaf[3, 2, :] .= 0.75
        bins(v, w) = bin_predictors(fit.data, [v w])
        g1(v) = bins(v, 0.0)[1, 1] >= 10 ? 2.0 : -1.0
        g2(w) = bins(0.0, w)[1, 2] >= 1 ? 0.75 : 0.25
        transform = fit.data.transform
        f(v, w) = mean_to_original(transform, g1(v) + g2(w))
        @test g1(0.0) == -1.0 && g1(1.9) == 2.0 && g2(0.0) == 0.25 && g2(1.0) == 0.75
        grid = [0.0, 0.2, 1.9]
        pd = partial_dependence(fit, 1; grid = grid)
        @test pd.mean ≈ [sum(f(v, X[i, 2]) for i in 1:n) / n for v in grid] rtol = 1.0e-12
        @test pd.lower ≈ pd.mean rtol = 1.0e-12     # every draw is the same function
        pd2 = partial_dependence(fit, (1, 2); grid = (grid, [0.0, 1.0]))
        @test pd2.mean ≈ [f(v, w) for v in grid, w in [0.0, 1.0]] rtol = 1.0e-12
        # One rule on each predictor in each draw.
        @test varcount(fit) == fill(1, 3, 1, 2)
    end

    @testset "BARTFit: the generic computation equals the bin method" begin
        fit = fits.bart
        direct = partial_dependence(fit, 1; grid = [0.3, 1.6], ice = true)
        generic = partial_dependence(fit, 1; grid = [0.3, 1.6], ice = true, X = X)
        @test generic.draws ≈ direct.draws rtol = 1.0e-12
        @test generic.ice_mean ≈ direct.ice_mean rtol = 1.0e-12
        subset = partial_dependence(fit, 1; grid = [0.3], X = X, rows = 1:10)
        @test subset.mean ≈ partial_dependence(fit, 1; grid = [0.3], rows = 1:10).mean rtol = 1.0e-12
        # Two variables of a fit from a table: a factor is one variable.
        table = (x = X[:, 1], g = groups)
        table_fit = bart(
            table, y .+ (groups .== "b"); ntrees = 5, nburn = 10, nsave = 8,
            seed = 2
        )
        pd2 = partial_dependence(table_fit, (:x, :g); grid = ([0.5, 1.5], ["a", "b"]))
        for (i, v) in enumerate([0.5, 1.5]), (j, level) in enumerate(["a", "b"])
            rows = (x = fill(v, n), g = fill(level, n))
            @test pd2.mean[i, j] ≈ sum(predict(table_fit, rows)) / n rtol = 1.0e-12
        end
        @test partial_dependence(table_fit, (:x, :g)).grids[2] == ["a", "b"]
    end

    @testset "arguments and refusals" begin
        fit = fits.fixed_depth
        @test occursin(
            "ice curves are offered for one variable only",
            message_of(() -> partial_dependence(fit, (1, 2); ice = true))
        )
        @test occursin(
            "the two variables must differ",
            message_of(() -> partial_dependence(fit, (1, "x1")))
        )
        @test occursin(
            "a tuple of two input variables",
            message_of(() -> partial_dependence(fit, (1, 2, 1)))
        )
        @test occursin(
            "grid must be a tuple of two grids",
            message_of(() -> partial_dependence(fit, (1, 2); grid = [0.1]))
        )
        @test occursin("no input variable", message_of(() -> partial_dependence(fit, :q)))
        @test occursin(
            "does not keep its training predictors",
            message_of(() -> partial_dependence(fits.flex, 1))
        )
        @test occursin(
            "X cannot be given",
            message_of(() -> partial_dependence(fits.basis, 1; X = X))
        )
        survival = bart_survival(
            [1.0, 2.0, 3.0, 2.5, 1.5, 3.5], [1, 0, 1, 1, 0, 1],
            reshape([0.1, 0.4, 0.2, 0.9, 0.5, 0.7], :, 1); ntrees = 3, nburn = 5, nsave = 5,
            seed = 1
        )
        for verb in (
                () -> partial_dependence(survival, 1), () -> varcount(survival),
                () -> variable_inclusion(survival), () -> acceptance_rates(survival),
                () -> convergence_diagnostics(survival), () -> Chains(survival),
            )
            @test_throws ArgumentError verb()
            @test occursin("underlying BARTFit", message_of(verb))
        end
        bma = fits.bma
        # credible_interval(::BMAFit) exists since gap 20 (exact or post-hoc
        # Gibbs); test/test_bartbma.jl checks it.
        @test length(credible_interval(bma, X).lower) == size(X, 1)
        @test occursin("no Markov chain", message_of(() -> convergence_diagnostics(bma)))
        @test occursin("no posterior draws", message_of(() -> Chains(bma)))
        @test occursin("no Markov chain", message_of(() -> acceptance_rates(bma)))
        for name in (:basis, :random_effects, :heteroskedastic, :bcf, :cloglog)
            @test occursin(
                "does not record the acceptance counts",
                message_of(() -> acceptance_rates(fits[name]))
            )
            @test occursin(
                "does not record its split counts",
                message_of(() -> varcount(fits[name]))
            )
            @test_throws ArgumentError variable_inclusion(fits[name])
        end
        @test occursin("fit.fits", message_of(() -> varcount(fits.multinomial)))
    end

    @testset "split counts and inclusion" begin
        for name in (:fixed_depth, :multivariate, :particle_gibbs)
            fit = fits[name]
            counts = varcount(fit)
            @test size(counts) == (12, 2, 2)
            inclusion = variable_inclusion(fit)
            @test inclusion.counts == counts
            @test inclusion.names == ["x1", "x2"]
            @test variable_inclusion(fit; by = :column).counts == counts
        end
        # Particle Gibbs: the internal nodes of the stored trees.
        pg = fits.particle_gibbs
        nsave = length(pg.forests) ÷ pg.nchains
        @test [sum(varcount(pg)[d, c, :]) for d in 1:nsave, c in 1:2] ==
            [
            sum(length(collect(internal_nodes(t))) for t in pg.forests[(c - 1) * nsave + d])
                for d in 1:nsave, c in 1:2
        ]
        # Fixed depth: a constant predictor is never split on.
        constant = bart_fixed_depth(
            hcat(X[:, 1], ones(n)), y; max_depth = 3, ntrees = 5,
            nburn = 10, nsave = 8, seed = 3
        )
        @test sum(varcount(constant)[:, :, 2]) == 0
        @test sum(varcount(constant)[:, :, 1]) > 0
        @test varcount(fits.soft) == fits.soft.varcounts
        @test varcount(fits.flex) == dropdims(sum(fits.flex.varcounts; dims = 4); dims = 4)
    end

    @testset "acceptance rates" begin
        fd = fits.fixed_depth
        rates = acceptance_rates(fd)
        counts = fd.move_counts
        @test rates.grow == counts.grow_accepted ./ counts.grow_proposed
        @test rates.overall == (counts.grow_accepted .+ counts.prune_accepted) ./
            (counts.grow_proposed .+ counts.prune_proposed)
        @test length(rates.overall) == 2
        # Counts after burn-in only: with nsave sweeps at most ntrees moves each.
        @test all(counts.grow_proposed .+ counts.prune_proposed .<= 12 * 5)
        mv = fits.multivariate
        @test acceptance_rates(mv).overall ==
            (mv.grow_accepted + mv.prune_accepted) / (mv.grow_proposed + mv.prune_proposed)
        @test acceptance_rates(fits.particle_gibbs).overall ==
            1 - fits.particle_gibbs.kept_fraction
        soft = acceptance_rates(fits.soft)
        @test all(r -> isnan(r) || 0 <= r <= 1, values(soft))
        @test keys(acceptance_rates(fits.flex)) == (:grow, :prune, :overall)
        # The counts are a record, not part of sampling: the draws of a
        # fixed-depth fit are those of the sampler run on its own.
        sampler = BART._fd_sampler(
            BARTData(X, y), BART._resolve_sigest(X, y, nothing)[1];
            seed = UInt64(3), chain = 1, device = nothing,
            BART._fd_sampler_defaults((max_depth = 2, ntrees = 5))...
        )
        sample!(sampler, 10)
        g0, p0 = sampler.grow_proposed, sampler.prune_proposed
        sample!(sampler, 12)
        @test fd.move_counts.grow_proposed[1] == sampler.grow_proposed - g0
        @test fd.move_counts.prune_proposed[1] == sampler.prune_proposed - p0
    end

    @testset "fit format 4: fixed-depth move counts" begin
        fd = fits.fixed_depth
        document = BART._fit_document(fd)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        loaded = BART._fit_from_document(deepcopy(document))
        @test loaded.move_counts == fd.move_counts
        @test isequal(acceptance_rates(loaded), acceptance_rates(fd))
        old = deepcopy(document)
        old["version"] = 3
        # A version 3 record has none of the fields of version 4 (the merged
        # version also adds fields to the model configuration it holds).
        BART._strip_added_fields!(old["fit"], 3)
        @test !haskey(old["fit"]["fields"], "move_counts")
        previous = BART._fit_from_document(old)
        @test previous.move_counts === nothing
        @test predict(previous, X) == predict(fd, X)
        @test occursin("fit format 3", message_of(() -> acceptance_rates(previous)))
        @test convergence_diagnostics(previous).acceptance === nothing
        damaged = deepcopy(document)
        damaged["version"] = 3
        @test_throws ArgumentError BART._fit_from_document(damaged)
    end

    @testset "convergence diagnostics and Chains: $name" for name in keys(fits)
        name in (:bart, :bma) && continue
        fit = fits[name]
        diagnostics = convergence_diagnostics(fit)
        functionals = BART._scalar_functionals(fit)
        @test diagnostics.parameters == first.(functionals)
        @test diagnostics.computed
        for (j, (_, draws)) in enumerate(functionals)
            samples = reshape(draws, size(draws)..., 1)
            @test isequal(diagnostics.rhat[j], only(MCMCDiagnosticTools.rhat(samples)))
            @test isequal(
                diagnostics.ess_bulk[j],
                only(MCMCDiagnosticTools.ess(samples; kind = :bulk))
            )
        end
        expected_parameters = Dict(
            :fixed_depth => ["sigma", "mean_f"], :multivariate => ["mean_f[1]", "mean_f[2]"],
            :heteroskedastic => ["mean_f"], :cloglog => ["mean_f[1]", "mean_f[2]"],
            :multinomial => ["mean_f[1]", "mean_f[2]", "mean_f[3]"],
            :basis => ["sigma", "mean_f"], :random_effects => ["sigma", "mean_f"],
            :bcf => ["sigma", "mean_f", "ate"], :soft => ["sigma", "mean_f"],
            :mia => ["sigma", "mean_f"], :particle_gibbs => ["mean_f"], :flex => ["sigma"]
        )
        @test diagnostics.parameters == expected_parameters[name]
        # `mean_f` is the mean over the training rows of the draws of predict.
        if "mean_f" in diagnostics.parameters && name !== :bcf
            D = manual_draws(name, fit, X)
            mean_f = last(functionals[findfirst(==("mean_f"), first.(functionals))])
            @test mean_f ≈ [sum(D[s, c, :, 1]) / n for s in axes(D, 1), c in axes(D, 2)] rtol = 1.0e-12
        end
        if name === :bcf
            @test last(functionals[3]) ≈ reshape(ate(fit), fit.nsave, fit.nchains) rtol = 1.0e-12
            @test last(functionals[1]) == sigma(fit)
        end
        @test (diagnostics.acceptance === nothing) ==
            (name in (:heteroskedastic, :cloglog, :multinomial, :basis, :random_effects, :bcf))
        chains = Chains(fit)
        @test names(chains, :parameters) == Symbol.(diagnostics.parameters)
        @test size(chains) == (
            size(last(first(functionals)))[1], length(functionals),
            size(last(first(functionals)))[2],
        )
        for (j, (_, draws)) in enumerate(functionals)
            @test Array(chains.value[:, j, :]) == draws
        end
        if hasfield(typeof(fit), :nthin)
            @test first(range(chains)) == fit.nburn + fit.nthin
        end
    end
end
