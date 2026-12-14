# Features developed apart and merged together: per-row offsets (superset gap
# 18), kept warm-up draws (gap 28), the shared verbs (gaps 2 and 17) and the
# sampled leaf scale (backlog gap 1). Each combination either works, checked
# exactly against a fit that has one feature fewer, or is refused by name.

using MCMCChains: Chains
using MCMCDiagnosticTools: MCMCDiagnosticTools

@testset "offsets, warm-up draws, shared verbs and sampled leaf scales together" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    rng = StableRNG(2026113021)
    n = 40
    X = hcat(rand(rng, n), rand(rng, n))
    o = 2 .* randn(rng, n)
    y = o .+ sin.(3 .* X[:, 1]) .+ 0.2 .* randn(rng, n)
    Xnew = hcat(rand(rng, 4), rand(rng, 4))
    onew = randn(rng, 4)
    common = (
        ntrees = 6, nburn = 12, nsave = 10, nchains = 2, seed = 21,
        retain = (:trees, :fitted), sample_leaf_scale = true,
    )

    with = bart(X, y; offset = o, common...)
    plain = bart(X, y .- o; common...)

    @testset "offset with a sampled leaf scale: the chain of y - offset" begin
        # The leaf-scale prior is calibrated on y - offset, as the transform is.
        @test with.model.leaf_variance_scale == plain.model.leaf_variance_scale
        @test with.model.leaf_variance_shape == plain.model.leaf_variance_shape
        @test with.leaf_variance !== nothing
        @test with.leaf_variance == plain.leaf_variance
        @test with.sigma == plain.sigma
        @test with.fitted_draws == plain.fitted_draws .+ reshape(o, 1, 1, n)
        @test predict(with, Xnew; offset = onew) == predict(plain, Xnew) .+ onew
        @test leaf_scale(with) == sqrt.(plain.leaf_variance)
        # One canonical layout for both options (bart-gaussian-model/4).
        canonical = JSON.parse(BART._canonical_string(with.model))
        @test canonical["format"] == "bart-gaussian-model/4"
        @test canonical["offset_sha256"] == with.model.offset_sha256 !== nothing
        @test canonical["leaf_variance_prior"] == "inverse_gamma"
        @test Set(keys(canonical)) ==
            Set(keys(JSON.parse(BART._canonical_string(plain.model))))
        @test with.model_fingerprint != plain.model_fingerprint
        @test with.transition_fingerprint == plain.transition_fingerprint
        # Saved and loaded, through both codecs.
        io = IOBuffer()
        save_fit(io, with)
        @test load_fit(seekstart(io)) == with
        document = BART._fit_document(with)
        @test document["version"] == BART._FIT_FORMAT_VERSION
        @test BART._fit_from_document(deepcopy(document)) == with
        # A record older than version 4 cannot hold these fields.
        older = deepcopy(document)
        older["version"] = 3
        @test occursin(
            "older than version 4 has the field",
            message_of(() -> BART._fit_from_document(older))
        )
    end

    @testset "keep_burnin with a sampled leaf scale" begin
        kept = bart(X, y; offset = o, keep_burnin = true, common...)
        # The retained draws, the chain and the fingerprints do not move.
        @test kept.leaf_variance == with.leaf_variance && kept.sigma == with.sigma
        @test kept.model_fingerprint == with.model_fingerprint
        warm = warmup_draws(kept)
        @test warm.phase == fill(:burnin, 12)
        @test size(warm.leaf_variance) == (12, 2)
        @test all(>(0), warm.leaf_variance)
        @test size(warm.sigma) == (12, 2)
        # The kept training-row draws include the offsets.
        @test size(warm.fitted) == (12, 2, n)
        @test warmup_draws(kept, Xnew; offset = onew).fitted ≈
            warmup_draws(bart(X, y .- o; keep_burnin = true, common...), Xnew).fitted .+
            reshape(onew, 1, 1, 4) atol = 1.0e-12
        io = IOBuffer()
        save_fit(io, kept)
        loaded = load_fit(seekstart(io))
        @test loaded == kept
        @test warmup_draws(loaded).leaf_variance == warm.leaf_variance
        # A fixed leaf scale keeps no leaf-variance draws.
        fixed = bart(
            X, y; offset = o, keep_burnin = true, common...,
            sample_leaf_scale = false
        )
        @test warmup_draws(fixed).leaf_variance === nothing
        # Grow-from-root sweeps with a sampled leaf scale are refused, kept or not.
        @test_throws BART.NotImplementedError bart(
            X, y; offset = o, ngfr = 2,
            keep_gfr = true, common...
        )
    end

    @testset "shared verbs on fits with offsets and sampled leaf scales" begin
        chains = Chains(with)
        @test :leaf_scale in names(chains, :parameters)
        @test vec(Array(chains[:leaf_scale])) == vec(sqrt.(with.leaf_variance))
        @test vec(Array(chains[:sigma])) == vec(with.sigma)
        diagnostics = convergence_diagnostics(with)
        @test diagnostics.computed && isfinite(diagnostics.rhat)
        # Partial dependence of a fit with offsets is that of its tree
        # ensemble: the curves of the fit of y - offset, for one variable, two
        # variables and rows supplied by the caller.
        one = partial_dependence(with, 1; grid = [0.2, 0.8])
        @test one.draws == partial_dependence(plain, 1; grid = [0.2, 0.8]).draws
        two = partial_dependence(with, (1, 2); grid = ([0.2, 0.8], [0.3, 0.6]))
        @test two.draws == partial_dependence(
            plain, (1, 2);
            grid = ([0.2, 0.8], [0.3, 0.6])
        ).draws
        rows = partial_dependence(with, 1; grid = [0.2, 0.8], X = Xnew)
        @test rows.draws == partial_dependence(plain, 1; grid = [0.2, 0.8], X = Xnew).draws
        @test variable_inclusion(with) == variable_inclusion(plain)
        @test credible_interval(with, Xnew; offset = onew).lower ≈
            credible_interval(plain, Xnew).lower .+ onew atol = 1.0e-12
        # The tree deviance of a fit with offsets is that of y - offset; with a
        # sampled leaf scale it is not defined.
        @test occursin(
            "sampled leaf variance",
            message_of(() -> tree_deviance(with))
        )
        fixed = (; common..., sample_leaf_scale = false)
        @test tree_deviance(bart(X, y; offset = o, fixed...)) ==
            tree_deviance(bart(X, y .- o; fixed...))

        # Basis and causal fits: the sampled scales are among the functionals
        # of convergence_diagnostics and Chains.
        z = repeat([0.0, 1.0], n ÷ 2)
        basis = bart_basis(
            X, y .- o, z .+ 0.5; ntrees = 4, nsave = 10, nburn = 10,
            nchains = 2, seed = 3, sample_leaf_scale = true
        )
        d = convergence_diagnostics(basis)
        j = findfirst(==("leaf_scale"), d.parameters)
        @test j !== nothing
        @test isequal(
            d.rhat[j],
            only(MCMCDiagnosticTools.rhat(reshape(sqrt.(basis.leaf_variance), 10, 2, 1)))
        )
        @test vec(Array(Chains(basis)[:leaf_scale])) == vec(sqrt.(basis.leaf_variance))
        @test !(
            "leaf_scale" in convergence_diagnostics(
                bart_basis(
                    X, y .- o, z .+ 0.5;
                    ntrees = 4, nsave = 10, nburn = 10, nchains = 2, seed = 3
                )
            ).parameters
        )
        causal = bcf(
            X, z, y .- o; propensity = nothing, ntrees_mu = 5, ntrees_tau = 3,
            nsave = 10, nburn = 10, nchains = 2, seed = 5, sample_leaf_scale_tau = true
        )
        parameters = convergence_diagnostics(causal).parameters
        @test "tau_leaf_scale" in parameters && !("mu_leaf_scale" in parameters)
        @test vec(Array(Chains(causal)[:tau_leaf_scale])) ==
            vec(sqrt.(causal.tau_leaf_variance))
        @test length(partial_dependence(causal, 1; grid = [0.2, 0.8]).mean) == 2
    end
end
