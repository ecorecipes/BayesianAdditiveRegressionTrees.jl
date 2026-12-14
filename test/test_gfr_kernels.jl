# Backlog gap 11: the leaf kernels of the grow-from-root sweeps of the M7
# models (src/gfr.jl; derivation in
# design note provenance/grow-from-root-models), at P0:
#
# - the basis kernel's log integrated likelihood against the engine values of
#   StochTree 0.4.5's multivariate leaf model (fixture set
#   stochtree-0.4.5-m7, kernel/multivariate-leaf.json, two basis columns)
#   and against its univariate expression;
# - the log-gamma kernels against the StochTree profile's ports of the
#   variance and cloglog leaf models (bit-identical to the engine in the P1b
#   runs of the M7 fixture sets) and, accumulated from rows, against the
#   package's own MCMC leaf functions;
# - the cloglog leaf against quadrature of its complete-data likelihood.
#
# Deterministic comparisons at atol = rtol = 1e-11. Needs no engine; also
# run by test/reference/stochtree/check-fixtures.jl --m7. Seeds are fixed.

using LinearAlgebra: logdet, inv
using StableRNGs: StableRNG

isdefined(Main, :StochTreeM7Layout) || Base.include(
    Main,
    joinpath(@__DIR__, "reference", "stochtree", "m7", "m7_layout.jl")
)

@testset "Grow-from-root leaf kernels (backlog gap 11, P0)" begin
    BART = BayesianAdditiveRegressionTrees
    loggamma = BART.loggamma

    @testset "kernels (P0)" begin
        S = CompatStochTreeSupport
        C = S.C
        set = S.load_set(StochTreeM7Layout.SET_M7)
        cases = set.fixtures["kernel/multivariate-leaf.json"]["cases"]
        @test length(cases) >= 64
        worst = 0.0
        for case in cases
            inputs = S.values_of(case["inputs"], set.dir)
            want = S.values_of(case["expected"], set.dir)["log_ml"]
            Sigma0 = Matrix{Float64}(inputs["sigma0"])
            k = BART._GFRBasisKernel(
                zeros(1, 2), zeros(1), Float64[], inputs["sigma2"],
                inv(Sigma0), logdet(Sigma0)
            )
            got = BART._gfr_log_ml(k, vcat(vec(inputs["XtWX"]), vec(inputs["ytWX"])))
            worst = max(worst, abs(got - want))
            @test isapprox(got, want; atol = 1.0e-11, rtol = 1.0e-11)
        end
        get(ENV, "BART_TEST_PROGRESS", "false") == "true" &&
            println(
            "  basis kernel against StochTree's multivariate leaf: worst |diff| = ",
            worst
        )
        # One column: StochTree's univariate expression (leaf_model.cpp,
        # GaussianUnivariateRegressionLeafModel), written out.
        rng = StableRNG(2)
        profile = C.StochTree(v"0.4.5")
        for _ in 1:50
            tau, v = 0.1 + rand(rng), 0.2 + rand(rng)
            sxx, syx = 5 * rand(rng), 3 * randn(rng)
            want = -0.5 * log(1 + tau * (sxx / v)) +
                (tau * syx * syx) / (2.0 * v * (tau * sxx + v))
            k = BART._GFRBasisKernel(
                zeros(1, 1), zeros(1), Float64[], v, fill(1 / tau, 1, 1),
                log(tau)
            )
            @test isapprox(BART._gfr_log_ml(k, [sxx, syx]), want; atol = 1.0e-11, rtol = 1.0e-11)
            # The variance and cloglog leaves of the profile.
            a, b = 1 + 3 * rand(rng), 0.5 + 2 * rand(rng)
            n, sum_ei, sigma2 = rand(rng, 1:30), 10 * rand(rng), 0.2 + rand(rng)
            vleaf = C.StochTreeVarianceLeaf(a, b, profile.math, zeros(1), zeros(1, 1), 1)
            want = C.stochtree_log_marginal(
                profile, vleaf, NaN,
                C.StochTreeVarianceStat(n, sum_ei), sigma2
            )
            kv = BART._GFRGammaKernel(Float64[], Float64[], 0.5, 0.5, a, b)
            @test isapprox(
                BART._gfr_log_ml(kv, [Float64(n), sum_ei / sigma2]), want;
                atol = 1.0e-11, rtol = 1.0e-11
            )
            below, other = Float64(rand(rng, 0:n)), 5 * rand(rng)
            cleaf = C.StochTreeCloglogLeaf(
                a, b, profile.math, Int[], Float64[], Float64[],
                Float64[], Float64[]
            )
            want = C.stochtree_log_marginal(
                profile, cleaf, NaN,
                C.StochTreeCloglogStat(n, below, other), NaN
            )
            kc = BART._GFRGammaKernel(Float64[], Float64[], 1.0, 1.0, a, b)
            @test isapprox(
                BART._gfr_log_ml(kc, [below, other]), want; atol = 1.0e-11,
                rtol = 1.0e-11
            )
        end
        # Accumulated from rows, against the package's own MCMC leaf functions.
        X = reshape(collect(1.0:9.0), 9, 1)
        for d in (1, 2)
            W = d == 1 ? reshape(collect(0.5:0.25:2.5), 9, 1) : hcat(ones(9), collect(-2.0:0.5:2.0))
            s = BasisSampler(
                X, randn(rng, 9), W; ntrees = 2, seed = 3,
                weights = collect(0.5:0.25:2.5)
            )
            s.residual .= randn(rng, 9)
            k = BART._basis_gfr_kernel(s)
            for rows in ([1, 2, 3], [4, 9], collect(1:9))
                acc = zeros(BART._gfr_nstats(k))
                foreach(i -> BART._gfr_add_row!(acc, k, i), rows)
                @test isapprox(
                    BART._gfr_log_ml(k, acc), BART._basis_log_marginal(s, rows);
                    atol = 1.0e-11, rtol = 1.0e-11
                )
            end
        end
        data = BARTData(X, zeros(9))
        ve = BART._VarianceEnsemble(data, TreePrior(), 1, 2.5, 1.5)
        ve.s .= abs2.(randn(rng, 9))
        kv = BART._GFRGammaKernel(ones(9), ve.s, 0.5, 0.5, 2.5, 1.5)
        for rows in ([1, 2, 3], [4, 9], collect(1:9))
            acc = zeros(2)
            foreach(i -> BART._gfr_add_row!(acc, kv, i), rows)
            @test isapprox(
                BART._gfr_log_ml(kv, acc), BART._variance_leaf_log_marginal(ve, rows);
                atol = 1.0e-11, rtol = 1.0e-11
            )
        end
        fit = bart_cloglog(
            X, [0, 1, 2, 0, 1, 2, 2, 1, 0]; ntrees = 2, nsave = 1, nburn = 0,
            seed = 4
        )
        st = BART._CloglogState(
            fit.data, TreePrior(), GrowPruneProposal(),
            [TreeState(fit.data, TreePrior()) for _ in 1:2], ProposalWorkspace(fit.data),
            zeros(9), [0, 1, 2, 0, 1, 2, 2, 1, 0], 3, 1.7, 2.2, 2.0, 2.0, randn(rng, 9),
            rand(rng, 9), [0.0, 0.3], zeros(3), zeros(9), zeros(9), StableRNG(5)
        )
        BART._cloglog_seg!(st)
        BART._cloglog_tree_terms!(st, 1)
        kc = BART._GFRGammaKernel(st.s, st.w, 1.0, 1.0, st.a, st.b)
        for rows in ([1, 2, 3], [4, 9], collect(1:9))
            acc = zeros(2)
            foreach(i -> BART._gfr_add_row!(acc, kc, i), rows)
            @test isapprox(
                BART._gfr_log_ml(kc, acc), BART._cloglog_leaf_log_marginal(st, rows);
                atol = 1.0e-11, rtol = 1.0e-11
            )
        end
    end

    @testset "the log-gamma leaf against quadrature" begin
        # The cloglog leaf: the complete-data likelihood theta^A exp(-theta B)
        # integrated against Gamma(a, rate b), over log(theta).
        rng = StableRNG(6)
        grid = range(-80, 15; length = 400_001)
        h = step(grid)
        for _ in 1:4
            a, b = 0.5 + 3 * rand(rng), 0.3 + 2 * rand(rng)
            A, B = Float64(rand(rng, 0:6)), 4 * rand(rng)
            logf = [a * log(b) - loggamma(a) + (a + A) * lt - (b + B) * exp(lt) for lt in grid]
            top = maximum(logf)
            want = top + log(h * sum(exp.(logf .- top)))
            k = BART._GFRGammaKernel(Float64[], Float64[], 1.0, 1.0, a, b)
            @test BART._gfr_log_ml(k, [A, B]) ≈ want rtol = 1.0e-9
        end
    end
end
