# The fixed-depth model on Apple Metal (M9), run by test/test_fixed_depth_kernels.jl
# in its own environment (this directory's Project.toml), because Metal.jl is
# not a dependency of the main test environment:
#
#     julia +1.13 --project=test/gpu -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=test/gpu test/gpu/test_metal.jl
#
# The claims: on Metal, in Float32, the sampler gives the same chain as the
# same kernels on the KernelAbstractions CPU backend, bit for bit (tree
# structures, leaf values, residuals, leaf indices and the noise variance),
# and prediction equals the host's. Float64 on Metal is refused. Prediction of
# an MIA fit (backlog gap 21) in Float32 on Metal equals the host's Float32
# path and the CPU backend's, bit for bit (test/test_mia_device.jl bounds the
# difference from Float64). With the rows split across a device list (backlog
# gap 21: Metal with the CPU backend, or Metal twice) the chain equals the
# single-device chain bit for bit. The multivariate model (decision 0021
# item 5a) in Float32 on Metal gives the CPU backend's chain bit for bit in
# every row mode, and its prediction equals the host's.

using Test
using BayesianAdditiveRegressionTrees
using KernelAbstractions
using Metal
using Random: Xoshiro

const BART = BayesianAdditiveRegressionTrees
const KA = KernelAbstractions

friedman(x) = 10sin(pi * x[1] * x[2]) + 20(x[3] - 0.5)^2 + 10x[4] + 5x[5]

function friedman_data(seed, n, p)
    rng = Xoshiro(seed)
    X = rand(rng, n, p)
    y = [friedman(view(X, i, :)) for i in 1:n] .+ randn(rng, n)
    return X, y
end

function same_chain(a, b)
    return a.cut == b.cut && a.var == b.var && a.leaf == b.leaf && a.count == b.count &&
        a.growable == b.growable && a.sigma2 === b.sigma2 &&
        BART._fd_residual(a.engine) == BART._fd_residual(b.engine) &&
        BART._fd_leaf_index(a.engine) == BART._fd_leaf_index(b.engine)
end

@testset "Fixed-depth model on Metal" begin
    @test Metal.functional()
    gpu = MetalBackend()
    cpu = KA.CPU()
    @testset "chains: Metal against the CPU backend, bit for bit" begin
        for (n, p, D, m, minleaf, sweeps) in (
                (3_000, 5, 5, 30, 5, 25), (1_000, 8, 8, 10, 1, 25),
                (5_000, 3, 0, 4, 1, 3),
            )
            X, y = friedman_data(n + D, n, max(p, 5))
            keywords = (
                max_depth = D, ntrees = m, min_leaf_n = minleaf, float_type = Float32,
                refresh_every = 10, seed = 7,
            )
            a = FixedDepthSampler(X, y; device = gpu, keywords...)
            b = FixedDepthSampler(X, y; device = cpu, keywords...)
            @test occursin("MetalBackend", sprint(show, a))
            sample!(a, sweeps)
            sample!(b, sweeps)
            @test same_chain(a, b)
            @test BART._fd_check(a) < 1.0e-4
        end
    end
    @testset "gap 7 options: Metal against the CPU backend, bit for bit" begin
        # The split priors and the sampled leaf scale run on the host between
        # the kernels; observation weights are refused on a device.
        X, y = friedman_data(17, 2_000, 6)
        for options in (
                (; min_leaf_n = 0, split_prior = DirichletSplitPrior()),
                (;
                    split_prior = FixedSplitPrior([1.0, 2.0, 0.0, 1.0, 3.0, 0.5]),
                    sample_leaf_scale = true,
                ),
                (;
                    min_leaf_n = 0, split_prior = DirichletSplitPrior(; groups = [1, 1, 2, 2, 3, 3]),
                    sample_leaf_scale = InverseGammaLeafScale(; shape = 2.0),
                ),
            )
            keywords = (
                max_depth = 5, ntrees = 20, float_type = Float32, refresh_every = 10,
                seed = 13, options...,
            )
            a = sample!(FixedDepthSampler(X, y; device = gpu, keywords...), 25)
            b = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 25)
            @test same_chain(a, b)
            @test a.leaf_precision === b.leaf_precision
            a.split.kind === :dirichlet && @test a.split.state.log_s == b.split.state.log_s &&
                a.split.state.concentration ===
                b.split.state.concentration
        end
        @test_throws BART.NotImplementedError FixedDepthSampler(
            X, y; device = gpu,
            float_type = Float32, weights = fill(2.0, length(y)), seed = 1
        )
    end

    @testset "fits and prediction" begin
        X, y = friedman_data(3, 800, 5)
        keywords = (
            max_depth = 4, ntrees = 20, nburn = 10, nsave = 15, nchains = 2,
            float_type = Float32, seed = 21,
        )
        on_gpu = bart_fixed_depth(X, y; device = gpu, keywords...)
        on_cpu = bart_fixed_depth(X, y; device = cpu, keywords...)
        @test on_gpu.cut == on_cpu.cut && on_gpu.var == on_cpu.var
        @test on_gpu.leaf == on_cpu.leaf && on_gpu.sigma == on_cpu.sigma
        Xnew = rand(Xoshiro(4), 300, 5)
        host = predict(on_gpu, Xnew; draws = true)
        @test predict(on_gpu, Xnew; draws = true, device = gpu) == host
        @test predict(on_gpu, Xnew; draws = true, device = cpu) == host
        @test predict(on_gpu, Xnew; device = gpu) == predict(on_gpu, Xnew)
        @test fitted(on_gpu; device = gpu) == fitted(on_gpu)
        @test_throws "has no Float64 support" FixedDepthSampler(X, y; device = gpu)
        host64 = bart_fixed_depth(
            X, y; max_depth = 2, ntrees = 3, nburn = 1, nsave = 2,
            seed = 1
        )
        @test_throws "has no Float64 support" predict(host64, Xnew; device = gpu)
    end

    @testset "rows split across Metal and the CPU backend (gap 21)" begin
        X, y = friedman_data(21, 3 * 4096 + 900, 5)       # four work groups
        keywords = (
            max_depth = 5, ntrees = 12, min_leaf_n = 2, float_type = Float32,
            refresh_every = 7, seed = 13,
        )
        one = sample!(FixedDepthSampler(X, y; device = gpu, keywords...), 15)
        for devices in ([gpu, cpu], [cpu, gpu, cpu], (gpu, gpu), [gpu, cpu, gpu, cpu])
            split = sample!(FixedDepthSampler(X, y; device = devices, keywords...), 15)
            @test same_chain(one, split)
            @test (one.grow_accepted, one.prune_accepted) ==
                (split.grow_accepted, split.prune_accepted)
        end
        @test_throws "has no Float64 support" FixedDepthSampler(
            X, y; device = [cpu, gpu],
            seed = 1
        )
        fit = bart_fixed_depth(
            X, y; max_depth = 3, ntrees = 5, nburn = 2, nsave = 3,
            float_type = Float32, seed = 2, device = [gpu, cpu]
        )
        @test occursin("MetalBackend + ", fit.device)
        Xnew = rand(Xoshiro(6), 101, 5)
        @test predict(fit, Xnew; draws = true, device = [gpu, cpu]) ==
            predict(fit, Xnew; draws = true)
    end

    @testset "MIA prediction (gap 21)" begin
        rng = Xoshiro(8)
        n = 400
        X = Matrix{Union{Missing, Float64}}(round.(rand(rng, n, 5); digits = 2))
        X[rand(rng, n) .< 0.25, 2] .= missing
        y = [(ismissing(X[i, 2]) ? 1.0 : 3X[i, 2]) + X[i, 1] for i in 1:n] .+ 0.2 .* randn(rng, n)
        fit = bart_mia(
            X, y; ntrees = 30, nburn = 30, nsave = 20, nchains = 2, seed = 9,
            missing_indicators = true
        )
        Xnew = Matrix{Union{Missing, Float64}}(rand(Xoshiro(10), 500, 5))
        Xnew[1:50, 2] .= missing
        Xnew[51:60, 1] .= missing
        Xnew[61:160, :] .= X[1:100, :]
        host32 = predict(fit, Xnew; draws = true, float_type = Float32)
        @test predict(fit, Xnew; draws = true, device = gpu, float_type = Float32) == host32
        @test predict(fit, Xnew; draws = true, device = cpu, float_type = Float32) == host32
        @test fitted(fit; device = gpu, float_type = Float32) == fitted(fit; float_type = Float32)
        @test predict(fit, Xnew; draws = true, device = cpu) == predict(fit, Xnew; draws = true)
        @test_throws "has no Float64 support" predict(fit, Xnew; device = gpu)
    end

    @testset "multivariate model (decision 0021 item 5a)" begin
        # Every row mode of the device kernels: plain sums, a mask, one weight
        # per row, one weight per entry with a diagonal error precision (a
        # binary component) and with a dense one (the K x K totals).
        rng = Xoshiro(31)
        n = 2 * 4096 + 700                                 # three work groups
        X = rand(rng, n, 4)
        Y = hcat(
            sin.(3 .* X[:, 1]) .+ 0.2 .* randn(rng, n), X[:, 2] .- 0.3 .* randn(rng, n),
            X[:, 3] .+ 0.1 .* randn(rng, n)
        )
        Yb = hcat(Y[:, 1], Float64.(X[:, 2] .+ 0.2 .* randn(rng, n) .> 0.5))
        W = 0.5 .+ rand(rng, n, 3)
        same_mv(a, b) = a.cut == b.cut && a.var == b.var && a.leaf == b.leaf &&
            a.count == b.count && a.error_precision == b.error_precision &&
            a.leaf_precision == b.leaf_precision && a.residual == b.residual &&
            a.target == b.target && BART._mv_leaf_index(a) == BART._mv_leaf_index(b)
        for (name, YY, options) in (
                ("plain", Y, (;)),
                ("entries masked", Y, (; missing = rand(Xoshiro(2), n, 3) .< 0.1)),
                (
                    "a weight per row, binary", Yb, (;
                        outcome_types = [:continuous, :binary],
                        weights = W[:, 1], sigma_mu_df = 5.0,
                    ),
                ),
                (
                    "a weight per entry, binary", Yb, (;
                        outcome_types = [:continuous, :binary],
                        weights = W[:, 1:2], weight_convention = :sd_multiplier,
                    ),
                ),
                ("a weight per entry, dense P", Y, (; weights = W)),
            )
            keywords = (
                max_depth = 5, ntrees = 12, float_type = Float32, refresh_every = 7,
                seed = 17, options...,
            )
            a = sample!(MultivariateSampler(X, YY; device = gpu, keywords...), 15)
            b = sample!(MultivariateSampler(X, YY; device = cpu, keywords...), 15)
            @test occursin("MetalBackend", sprint(show, a))
            @test same_mv(a, b)
            @test BART._mv_check(a) < 1.0e-3
        end
        fit = bart_multivariate(
            X, Y; max_depth = 4, ntrees = 10, nburn = 5, nsave = 6,
            nchains = 2, float_type = Float32, seed = 5, device = gpu, weights = W
        )
        @test fit.device == "KernelAbstractions MetalBackend"
        Xnew = rand(Xoshiro(9), 333, 4)
        host = predict(fit, Xnew; draws = true, scale = :latent)
        @test predict(fit, Xnew; draws = true, scale = :latent, device = gpu) == host
        @test fitted(fit; device = gpu) == fitted(fit)
        @test_throws "has no Float64 support" MultivariateSampler(X, Y; device = gpu, seed = 1)
        @test_throws "has no Float64 support" predict(
            bart_multivariate(
                X, Y; max_depth = 2,
                ntrees = 2, nburn = 1, nsave = 1, seed = 1
            ), Xnew; device = gpu
        )
    end
end
