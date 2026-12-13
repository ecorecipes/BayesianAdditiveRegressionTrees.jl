# M9, "Fixed-depth and GPU": the KernelAbstractions backends of the
# fixed-depth model (ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt.jl).
#
# - On the KernelAbstractions CPU backend: the cached state stays exact, a
#   seed reproduces the chain, the chain in Float64 makes the decisions of the
#   host loops (the sums differ only in rounding), and prediction equals the
#   host's bit for bit.
# - On Apple Metal: test/gpu/test_metal.jl, run in its own environment (Metal
#   is not a test dependency here). It checks that the Metal chain equals the
#   CPU-backend chain bit for bit in Float32. It runs on Apple Silicon
#   macOS and is skipped elsewhere; `BART_REQUIRE_METAL=true` makes a skip an
#   error and `BART_SKIP_METAL=true` skips it on a Mac.

using KernelAbstractions: KernelAbstractions
const FDK_KA = KernelAbstractions

@testset "Fixed-depth model: KernelAbstractions backends (M9)" begin
    rng = StableRNG(77)
    n = 700
    X = hcat(rand(rng, n, 4), round.(rand(rng, n); digits = 1))
    y = 4 .* X[:, 1] .+ sin.(6 .* X[:, 2]) .+ X[:, 5] .+ 0.4 .* randn(rng, n)
    cpu = FDK_KA.CPU()

    @testset "CPU backend: cached state and reproducibility" begin
        for (D, minleaf, T) in (
                (0, 1, Float32), (3, 2, Float32), (5, 5, Float64),
                (8, 1, Float32),
            )
            keywords = (
                max_depth = D, ntrees = 12, min_leaf_n = minleaf, float_type = T,
                refresh_every = 9, seed = 5,
            )
            a = FixedDepthSampler(X, y; device = cpu, keywords...)
            @test occursin("KernelAbstractions", sprint(show, a))
            sample!(a, 20)
            @test BART._fd_check(a) < (T === Float64 ? 1.0e-12 : 1.0e-5)
            b = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 20)
            @test a.cut == b.cut && a.leaf == b.leaf && a.sigma2 === b.sigma2
            @test BART._fd_residual(a.engine) == BART._fd_residual(b.engine)
        end
    end

    @testset "CPU backend against the host loops (Float64)" begin
        keywords = (max_depth = 4, ntrees = 15, min_leaf_n = 3, seed = 12)
        host = sample!(FixedDepthSampler(X, y; keywords...), 30)
        kernel = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 30)
        # The two sum the rows in different orders, so the leaves differ in
        # rounding only; over 30 sweeps no decision is that close.
        @test host.cut == kernel.cut && host.var == kernel.var
        @test maximum(abs, host.leaf .- kernel.leaf) < 1.0e-10
        @test isapprox(host.sigma2, kernel.sigma2; rtol = 1.0e-10)
        @test fitted(host) ≈ fitted(kernel)
    end

    @testset "CPU backend: split priors and a sampled leaf scale (gap 7)" begin
        # These options run on the host between the kernels (the proposal,
        # the split-probability and leaf-variance updates), so the backend
        # changes only the order of the row sums.
        for options in (
                (; min_leaf_n = 0, split_prior = DirichletSplitPrior()),
                (;
                    split_prior = FixedSplitPrior([1.0, 2.0, 0.0, 1.0, 3.0]),
                    sample_leaf_scale = true,
                ),
                (;
                    min_leaf_n = 0, split_prior = DirichletSplitPrior(; groups = [1, 1, 2, 2, 3]),
                    sample_leaf_scale = InverseGammaLeafScale(; shape = 2.0),
                ),
            )
            keywords = (max_depth = 4, ntrees = 12, refresh_every = 7, seed = 9, options...)
            a = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 25)
            b = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 25)
            @test BART._fd_check(a) < 1.0e-12
            @test a.cut == b.cut && a.leaf == b.leaf && a.sigma2 === b.sigma2
            @test a.leaf_precision === b.leaf_precision
            a.split.kind === :dirichlet && @test a.split.state.log_s == b.split.state.log_s
            host = sample!(FixedDepthSampler(X, y; keywords...), 25)
            @test host.cut == a.cut && host.var == a.var
            @test maximum(abs, host.leaf .- a.leaf) < 1.0e-10
        end
        @test_throws BART.NotImplementedError FixedDepthSampler(
            X, y; device = cpu,
            weights = fill(2.0, n), seed = 1
        )
        @test_throws BART.NotImplementedError bart_fixed_depth(
            X, y; device = cpu,
            weights = fill(2.0, n), nburn = 1, nsave = 1, seed = 1
        )
    end

    @testset "prediction on the CPU backend equals the host's" begin
        Xnew = rand(StableRNG(3), 150, 5)
        for T in (Float32, Float64)
            fit = bart_fixed_depth(
                X, y; max_depth = 4, ntrees = 10, nburn = 5, nsave = 7,
                nchains = 2, float_type = T, seed = 2
            )
            @test predict(fit, Xnew; draws = true, device = cpu) ==
                predict(fit, Xnew; draws = true)
            @test fitted(fit; device = cpu) == fitted(fit)
        end
        fit = bart_fixed_depth(
            X, y; max_depth = 3, ntrees = 5, nburn = 5, nsave = 5,
            float_type = Float32, device = cpu, seed = 6
        )
        @test fit.device == "KernelAbstractions POCLBackend" ||
            startswith(fit.device, "KernelAbstractions")
    end

    @testset "Apple Metal (test/gpu)" begin
        required = get(ENV, "BART_REQUIRE_METAL", "false") == "true"
        skipped = get(ENV, "BART_SKIP_METAL", "false") == "true"
        on_apple_silicon = Sys.isapple() && Sys.ARCH === :aarch64
        if (skipped || !on_apple_silicon) && !required
            @info "Metal tests skipped: " *
                (skipped ? "BART_SKIP_METAL=true" : "not Apple Silicon macOS")
        else
            on_apple_silicon || error(
                "BART_REQUIRE_METAL=true, but this is not Apple " *
                    "Silicon macOS"
            )
            project = joinpath(_TESTDIR, "gpu")
            julia = Base.julia_cmd()
            environment = filter(
                kv -> !(first(kv) in ("JULIA_LOAD_PATH", "JULIA_PROJECT")),
                ENV
            )
            setup = setenv(
                `$julia --project=$project -e "using Pkg; Pkg.instantiate()"`,
                environment
            )
            run_tests = setenv(
                `$julia --project=$project $(joinpath(project, "test_metal.jl"))`,
                environment
            )
            @test success(pipeline(setup; stdout = stderr, stderr = stderr))
            @test success(pipeline(run_tests; stdout = stderr, stderr = stderr))
        end
    end
end
