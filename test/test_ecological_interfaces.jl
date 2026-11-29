using EcologicalInterfaces
using Tables

@testset "EcologicalInterfaces adapter (BARTFit)" begin
    X = reshape(collect(0.0:0.05:1.95), 40, 1)
    y = sin.(3 .* vec(X)) .+ 0.05 .* cos.(5 .* vec(X))
    Xprobe = reshape([0.25, 1.0, 1.75], 3, 1)

    @testset "Gaussian BARTFit (single chain & multi-chain)" begin
        fit1 = bart(X, y; ntrees = 5, nburn = 20, nsave = 15, nchains = 1, seed = 11)
        pd1 = EcologicalInterfaces.parameter_draws(fit1)
        w1 = EcologicalInterfaces.draw_weights(fit1)

        @test pd1 isa NamedTuple
        @test Tables.istable(pd1)
        @test haskey(pd1, :sigma)
        @test haskey(pd1, :mean_fitted)
        @test haskey(pd1, :nleaves)
        @test haskey(pd1, :mean_tree_size)
        @test haskey(pd1, :mean_tree_depth)
        @test length(pd1.sigma) == 15
        @test pd1.sigma == vec(Float64.(fit1.sigma))
        @test length(w1) == 15
        @test all(x -> x ≈ 1.0 / 15, w1)
        @test sum(w1) ≈ 1.0

        # Multi-chain with :fitted and :probes retained
        fit2 = bart(X, y; ntrees = 5, nburn = 20, nsave = 10, nchains = 2,
                    retain = (:trees, :fitted, :probes), probes = Xprobe, seed = 12)
        pd2 = EcologicalInterfaces.parameter_draws(fit2)
        w2 = EcologicalInterfaces.draw_weights(fit2)
        @test length(pd2.sigma) == 20
        @test length(w2) == 20 && sum(w2) ≈ 1.0
        @test haskey(pd2, :probe_1) && haskey(pd2, :probe_2) && haskey(pd2, :probe_3)
        @test pd2.probe_2 == vec(Float64.(fit2.probe_draws[:, :, 2]))

        # Predictions at new evaluation points X (both kwarg and 2-arg form)
        pd_pred = EcologicalInterfaces.parameter_draws(fit1; X = Xprobe)
        pd_pred2 = EcologicalInterfaces.parameter_draws(fit1, Xprobe)
        @test pd_pred == pd_pred2
        @test haskey(pd_pred, :f_1) && haskey(pd_pred, :f_3) && haskey(pd_pred, :sigma)
        pred_arr = predict(fit1, Xprobe; draws = true)
        @test pd_pred.f_1 == vec(Float64.(pred_arr[:, :, 1]))
        @test pd_pred.f_3 == vec(Float64.(pred_arr[:, :, 3]))

        # Posterior predictive draws & custom names & subsampling
        pd_pp = EcologicalInterfaces.parameter_draws(fit1, Xprobe; predictive = true,
                                                     names = [:low, :mid, :high],
                                                     n = 7, seed = 42, include_sigma = false)
        @test keys(pd_pp) == (:low, :mid, :high)
        @test length(pd_pp.low) == 7
    end

    @testset "Binary Probit BARTFit" begin
        yb = Float64.(vec(X) .> 1.0)
        fit_p = bart(X, yb; outcome = ProbitOutcome(), ntrees = 5, nburn = 20, nsave = 12,
                     nchains = 2, seed = 13)
        pd_p = EcologicalInterfaces.parameter_draws(fit_p)
        w_p = EcologicalInterfaces.draw_weights(fit_p)

        @test pd_p isa NamedTuple
        @test Tables.istable(pd_p)
        @test !haskey(pd_p, :sigma)
        @test haskey(pd_p, :mean_fitted)
        @test haskey(pd_p, :nleaves)
        @test length(pd_p.nleaves) == 24
        @test length(w_p) == 24 && sum(w_p) ≈ 1.0

        pd_px = EcologicalInterfaces.parameter_draws(fit_p, Xprobe)
        @test haskey(pd_px, :f_1) && haskey(pd_px, :f_3) && !haskey(pd_px, :sigma)
        @test all(0.0 <= p <= 1.0 for p in pd_px.f_2)
    end
end
