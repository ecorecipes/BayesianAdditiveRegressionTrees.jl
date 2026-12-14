# Gap 18 of the feature-superset audit: per-row offsets in `bart` for
# Gaussian fits. The model `y_i = offset_i + c + s f(x_i) + e_i` with the
# transform calibrated on `y - offset` is, draw for draw, the model of
# `y - offset` without offsets, and the chain is the one `set_offset!` gives
# a sampler built on the same data. Both are checked exactly.

@testset "bart(...; offset) for Gaussian fits" begin
    message_of(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end

    rng = StableRNG(2026113018)
    n = 40
    X = hcat(rand(rng, n), rand(rng, n))
    o = 3 .* randn(rng, n)
    y = o .+ sin.(3 .* X[:, 1]) .+ 0.2 .* randn(rng, n)
    Xnew = hcat(rand(rng, 5), rand(rng, 5))
    onew = randn(rng, 5)
    common = (
        ntrees = 8, nburn = 15, nsave = 12, nchains = 2, seed = 18,
        retain = (:trees, :fitted),
    )

    with = bart(X, y; offset = o, common...)
    plain = bart(X, y .- o; common...)

    @testset "the chain is that of y - offset, draw for draw" begin
        @test with.offset == o
        @test plain.offset === nothing
        @test with.sigma == plain.sigma
        @test with.varcounts == plain.varcounts && with.nleaves == plain.nleaves
        @test with.fitted_mean == plain.fitted_mean .+ o
        @test with.fitted_sd == plain.fitted_sd
        @test with.fitted_draws == plain.fitted_draws .+ reshape(o, 1, 1, n)
        @test with.sigest == plain.sigest && with.sigest_method == plain.sigest_method
        @test with.data.transform == plain.data.transform
        @test with.y == y
        @test fitted(with) == plain.fitted_mean .+ o
        @test predict(with) == fitted(with)
        @test residuals(with) == y .- fitted(with)
        @test predict(with, Xnew; offset = onew) == predict(plain, Xnew) .+ onew
        @test predict(with, Xnew; offset = zeros(5)) == predict(plain, Xnew)
        @test predict(with, Xnew; offset = onew, draws = true) ==
            predict(plain, Xnew; draws = true) .+ reshape(onew, 1, 1, 5)
        # At the training rows with their offsets, the draws are the fitted
        # draws.
        @test predict(with, X; offset = o, draws = true) == with.fitted_draws
        dest = zeros(5)
        @test predict!(dest, with, Xnew; offset = onew) == predict(with, Xnew; offset = onew)
        @test posterior_predictive(with, Xnew; offset = onew, rng = StableRNG(1)) ==
            posterior_predictive(plain, Xnew; rng = StableRNG(1)) .+ reshape(onew, 1, 1, 5)
        @test credible_interval(with, Xnew; offset = zeros(5)) == credible_interval(plain, Xnew)
        ci = credible_interval(with, Xnew; offset = onew)
        ref = credible_interval(plain, Xnew)
        @test ci.lower ≈ ref.lower .+ onew rtol = 1.0e-12
        @test ci.upper ≈ ref.upper .+ onew rtol = 1.0e-12
        @test predictive_interval(with, Xnew; offset = zeros(5), rng = StableRNG(2)) ==
            predictive_interval(plain, Xnew; rng = StableRNG(2))
        # Partial dependence is of the ensemble c + s f.
        @test partial_dependence(with, 1).draws == partial_dependence(plain, 1).draws
        # A fit without offsets accepts them at prediction.
        @test predict(plain, Xnew; offset = onew) == predict(plain, Xnew) .+ onew
    end

    @testset "the same chain as set_offset! on a sampler" begin
        one_chain = bart(
            X, y; offset = o, ntrees = 8, nburn = 15, nsave = 12, seed = 19,
            retain = (:trees, :fitted)
        )
        sampler = BARTSampler(X, y .- o; ntrees = 8, seed = 19, chain = 1)
        set_response!(sampler, y)
        set_offset!(sampler, o)
        @test sampler.target == one_chain.data.y
        @test sampler.response == y && sampler.offsets == o
        # The two replacements move the cached residual twice, which leaves
        # rounding differences of the last bits; the chain is the same.
        sample!(sampler, 15)
        for draw in 1:12
            sample!(sampler, 1)
            @test sigma_to_original(sampler.data.transform, sqrt(sampler.sigma2)) ≈
                one_chain.sigma[draw, 1] rtol = 1.0e-10
            # `fitted(sampler)` excludes the offsets (set_offset!'s convention).
            @test fitted(sampler) .+ o ≈ one_chain.fitted_draws[draw, 1, :] rtol = 1.0e-10
        end
        @test move_counts(sampler).grow_accepted >= one_chain.move_counts.grow_accepted[1]
    end

    @testset "the offsets enter the model fingerprint" begin
        @test with.model.offset_sha256 == BART._weights_digest(o)
        @test plain.model.offset_sha256 === nothing
        @test with.model_fingerprint == model_fingerprint(with.model)
        @test with.model_fingerprint != plain.model_fingerprint
        @test occursin(
            "\"format\":\"bart-gaussian-model/4\"",
            BART._canonical_string(with.model)
        )
        @test !occursin("offset_sha256", BART._canonical_string(plain.model))
        other = bart(X, y; offset = o .+ 1, common...)
        @test other.model_fingerprint != with.model_fingerprint
        # The transition is that of the run, whatever the offsets.
        @test with.transition_fingerprint == plain.transition_fingerprint
    end

    @testset "saved and loaded" begin
        for format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, with; format = format)
            loaded = load_fit(seekstart(io))
            @test loaded == with
            @test loaded.offset == o
            @test predict(loaded, Xnew; offset = onew) == predict(with, Xnew; offset = onew)
        end
    end

    @testset "Float32 and a table" begin
        f32 = bart(
            X, y; offset = o, ntrees = 4, nburn = 3, nsave = 3, seed = 1,
            float_type = Float32
        )
        @test f32.offset isa Vector{Float32}
        @test f32.sigma == bart(
            X, Float32.(y) .- Float32.(o); ntrees = 4, nburn = 3,
            nsave = 3, seed = 1, float_type = Float32
        ).sigma
        table = (a = X[:, 1], b = X[:, 2])
        @test bart(table, y; offset = o, ntrees = 4, nburn = 3, nsave = 3, seed = 2).sigma ==
            bart(X, y; offset = o, ntrees = 4, nburn = 3, nsave = 3, seed = 2).sigma
    end

    @testset "refusals state what was received" begin
        short = (ntrees = 3, nburn = 1, nsave = 1, seed = 1)
        @test occursin(
            "one element per training row (40), got length 3",
            message_of(() -> bart(X, y; offset = ones(3), short...))
        )
        @test occursin(
            "offset must be finite",
            message_of(() -> bart(X, y; offset = fill(NaN, n), short...))
        )
        labels = Float64.(y .> sort(y)[n ÷ 2])
        err = try
            bart(X, labels; outcome = ProbitOutcome(), offset = o, short...)
        catch e
            e
        end
        @test err isa BART.NotImplementedError
        @test occursin(
            "probe", message_of(
                () -> bart(
                    X, y; offset = o, short...,
                    retain = (:trees, :probes), probes = Xnew
                )
            )
        )
        @test occursin(
            "needs offset = one value per row of Xnew",
            message_of(() -> predict(with, Xnew))
        )
        @test occursin("needs offset", message_of(() -> predict(with, Xnew; draws = true)))
        @test occursin(
            "needs offset",
            message_of(() -> posterior_predictive(with, Xnew; rng = StableRNG(1)))
        )
        @test occursin("needs offset", message_of(() -> credible_interval(with, Xnew)))
        @test occursin(
            "needs offset",
            message_of(() -> predictive_interval(with, Xnew; rng = StableRNG(1)))
        )
        @test occursin(
            "one element per row of Xnew (5), got length 2",
            message_of(() -> predict(with, Xnew; offset = ones(2)))
        )
        probit = bart(X, labels; outcome = ProbitOutcome(), short...)
        @test occursin(
            "applies to a Gaussian fit",
            message_of(() -> predict(probit, Xnew; offset = onew))
        )
        @test occursin(
            "recorded by bart(...; offset)",
            message_of(() -> BARTSampler(X, y; offset_sha256 = "a"^64))
        )
    end
end
