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
# and prediction equals the host's. Float64 on Metal is refused.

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
        for (n, p, D, m, minleaf, sweeps) in ((3_000, 5, 5, 30, 5, 25), (1_000, 8, 8, 10, 1, 25),
            (5_000, 3, 0, 4, 1, 3))
            X, y = friedman_data(n + D, n, max(p, 5))
            keywords = (max_depth = D, ntrees = m, min_leaf_n = minleaf, float_type = Float32,
                refresh_every = 10, seed = 7)
            a = FixedDepthSampler(X, y; device = gpu, keywords...)
            b = FixedDepthSampler(X, y; device = cpu, keywords...)
            @test occursin("MetalBackend", sprint(show, a))
            sample!(a, sweeps)
            sample!(b, sweeps)
            @test same_chain(a, b)
            @test BART._fd_check(a) < 1e-4
        end
    end
    @testset "fits and prediction" begin
        X, y = friedman_data(3, 800, 5)
        keywords = (max_depth = 4, ntrees = 20, nburn = 10, nsave = 15, nchains = 2,
            float_type = Float32, seed = 21)
        on_gpu = fixed_depth_bart(X, y; device = gpu, keywords...)
        on_cpu = fixed_depth_bart(X, y; device = cpu, keywords...)
        @test on_gpu.cut == on_cpu.cut && on_gpu.var == on_cpu.var
        @test on_gpu.leaf == on_cpu.leaf && on_gpu.sigma == on_cpu.sigma
        Xnew = rand(Xoshiro(4), 300, 5)
        host = predict(on_gpu, Xnew; draws = true)
        @test predict(on_gpu, Xnew; draws = true, device = gpu) == host
        @test predict(on_gpu, Xnew; draws = true, device = cpu) == host
        @test predict(on_gpu, Xnew; device = gpu) == predict(on_gpu, Xnew)
        @test fitted(on_gpu; device = gpu) == fitted(on_gpu)
        @test_throws "has no Float64 support" FixedDepthSampler(X, y; device = gpu)
        host64 = fixed_depth_bart(X, y; max_depth = 2, ntrees = 3, nburn = 1, nsave = 2,
            seed = 1)
        @test_throws "has no Float64 support" predict(host64, Xnew; device = gpu)
    end
end
