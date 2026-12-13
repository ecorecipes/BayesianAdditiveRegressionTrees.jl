# Backlog gap 9: within-chain threading (`row_block`), src/rowthreads.jl and
# design note plan/within-chain-threading. The option must never change a
# default run, must give the same draws for every number of threads, and
# its exact kernels must give the serial kernels' output bit for bit.

using Random
using StableRNGs
include(joinpath(_TESTDIR, "row_threads_support.jl"))

const ROW_THREADS_SCRIPT = """
using BayesianAdditiveRegressionTrees, SHA
include(ARGS[1])
print(Threads.nthreads(), " ", row_threads_digest())
"""

@testset "Within-chain threading (row_block)" begin
    rng = StableRNG(20261130)

    @testset "exact kernels equal the serial ones" begin
        n = 5000
        src = Int32.(randperm(rng, n))
        bins = rand(rng, UInt32(0):UInt32(40), n, 3)
        for block in (1, 7, 64, 1000)
            par = BART._RowParallel{Float64}(n, block)
            BART._with_row_pool(par, 4) do
                a = zeros(Int32, n)
                b = zeros(Int32, n)
                for _ in 1:20
                    first = rand(rng, 1:50)
                    count = rand(rng, 0:(n - first + 1))
                    v, c = rand(rng, 1:3), rand(rng, 0:41)
                    fill!(a, 0)
                    fill!(b, 0)
                    @test BART._split_rows!(par, a, src, first, count, bins, v, c) ==
                        BART._split_into!(b, src, first, count, bins, v, c)
                    @test a == b
                    # Two ascending runs of distinct rows, as a prune holds.
                    na = rand(rng, 0:n)
                    runs = sort.((src[1:na], src[(na + 1):n]))
                    idx = vcat(runs...)
                    fill!(a, 0)
                    fill!(b, 0)
                    @test BART._merge_rows!(par, a, idx, 1, na, na + 1, n - na) ==
                        BART._merge_into!(b, idx, 1, na, na + 1, n - na) == n
                    @test a == b
                    # The legal range of a variable under min_leaf_n = 1.
                    prior = TreePrior()
                    rows = view(src, first:(first + max(count, 2) - 1))
                    fa, ca = zeros(Int32, 3), Int32[1, 1, 1]
                    fb, cb = zeros(Int32, 3), Int32[1, 1, 1]
                    hist = zeros(Int32, 42)
                    BART._resolve_legal_rows!(par, fa, ca, hist, bins, rows, prior, v)
                    BART._resolve_legal!(fb, cb, hist, bins, rows, prior, v)
                    @test (fa, ca) == (fb, cb)
                end
            end
        end
    end

    @testset "blocked statistics" begin
        n = 3000
        src = Int32.(randperm(rng, n))
        for T in (Float64, Float32), weighted in (false, true)
            r = T.(randn(rng, n) .* 10.0 .^ rand(rng, -3:3, n))
            w = weighted ? T.(0.2 .+ rand(rng, n)) : T[]
            serial = BART._stats_of(r, w, view(src, 11:2900))
            # A node of at most `block` rows: the serial kernel, bit for bit.
            par = BART._RowParallel{T}(n, 2890)
            @test BART._rows_stats(par, r, w, src, 11, 2900) === serial
            # Several blocks: the same quantities to rounding, and the same
            # bits with and without a pool of workers.
            par = BART._RowParallel{T}(n, 100)
            alone = BART._rows_stats(par, r, w, src, 11, 2900)
            shared = BART._with_row_pool(
                () -> BART._rows_stats(par, r, w, src, 11, 2900),
                par, 4
            )
            @test alone === shared
            @test alone.n == serial.n
            for field in (:sum, :sumsq, :mean, :m2, :wsum, :logw)
                @test isapprox(
                    getfield(alone, field), getfield(serial, field);
                    rtol = 50 * eps(T), atol = 50 * eps(T) * abs(serial.sumsq)
                )
            end
            # Two segments at once (the children of a grow).
            left, right = BART._rows_stats2(par, r, w, src, 11, 1500, 2900)
            @test left === BART._rows_stats(par, r, w, src, 11, 1500)
            @test right === BART._rows_stats(par, r, w, src, 1501, 2900)
        end
        # With a badly conditioned sum the blocked order differs from the
        # serial one in the last bits: the option is a different arithmetic,
        # which is why the transition records it.
        r = row_threads_cancelling(4000)
        src = Int32.(1:4000)
        par = BART._RowParallel{Float64}(4000, 50)
        blocked = BART._rows_stats(par, r, Float64[], src, 1, 4000)
        serial = BART._stats_of(r, Float64[], view(src, 1:4000))
        @test blocked !== serial
        @test isapprox(blocked.sumsq, serial.sumsq; rtol = 1.0e-14)
    end

    X, y = row_threads_problem()
    n = length(y)

    @testset "the default and a block of at least n rows are today's sampler" begin
        configs = (
            (;), (; weights = [1 + 0.5 * sin(i) for i in 1:n]),
            (; change_weight = 0.2, swap_weight = 0.2), (; float_type = Float32),
            (; constraint_policy = :globally_conditioned_prior), (; min_leaf_n = 3),
        )
        for kw in configs
            a = BARTSampler(X, y; ntrees = 8, seed = 4, kw...)
            b = BARTSampler(X, y; ntrees = 8, seed = 4, row_block = n, kw...)
            @test a.workspace.rowpar.block == 0
            sample!(a, 40)
            sample!(b, 40)
            @test a.residual == b.residual && a.sigma2 == b.sigma2
            @test all(m2_identical_states(p, q) for (p, q) in zip(a.trees, b.trees))
        end
        fit_a = bart(X, y; ntrees = 8, nburn = 10, nsave = 10, nchains = 2, seed = 5)
        fit_b = bart(
            X, y; ntrees = 8, nburn = 10, nsave = 10, nchains = 2, seed = 5,
            row_block = n
        )
        @test fit_a.sigma == fit_b.sigma && fit_a.fitted_mean == fit_b.fitted_mean
        @test fit_a.transition.row_block === nothing
        @test fit_b.transition.row_block == n
        # The default's transition record and fingerprint carry no trace of
        # the option.
        @test !occursin("row_block", BART._canonical_string(fit_a.transition))
        @test fit_a.transition_fingerprint != fit_b.transition_fingerprint
    end

    @testset "with blocks: valid chains, the same with and without workers" begin
        for kw in (
                (;), (; weights = [1 + 0.5 * sin(i) for i in 1:n]),
                (; change_weight = 0.2, swap_weight = 0.2), (; float_type = Float32),
            )
            a = BARTSampler(X, y; ntrees = 8, seed = 6, row_block = 64, kw...)
            b = BARTSampler(X, y; ntrees = 8, seed = 6, row_block = 64, kw...)
            sample!(a, 30)
            BART._with_row_pool(() -> sample!(b, 30), b.workspace.rowpar, 4)
            @test validate_sampler(a) && validate_sampler(b)
            @test a.residual == b.residual && a.sigma2 == b.sigma2
            @test all(m2_identical_states(p, q) for (p, q) in zip(a.trees, b.trees))
        end
        s = BARTSampler(
            X, y .> 0.3; ntrees = 8, seed = 6, outcome = ProbitOutcome(),
            row_block = 50
        )
        sample!(s, 20)
        @test validate_sampler(s)
    end

    @testset "a seed reproduces a run with blocks for any number of threads" begin
        support = joinpath(_TESTDIR, "row_threads_support.jl")
        project = Base.active_project()
        outputs = String[]
        for threads in (1, 2, 4)
            command = `$(Base.julia_cmd()) --project=$project --threads=$threads --startup-file=no -e $ROW_THREADS_SCRIPT $support`
            push!(outputs, read(command, String))
        end
        counts = [parse(Int, first(split(output))) for output in outputs]
        digests = [last(split(output)) for output in outputs]
        @test counts == [1, 2, 4]
        @test digests[1] == digests[2] == digests[3]
        @test row_threads_digest() == digests[1]
    end

    @testset "type stability and no allocation per sweep" begin
        s = BARTSampler(X, y; ntrees = 8, seed = 7, row_block = 64)
        @test isconcretetype(only(Base.return_types(BART._sweep!, (typeof(s),))))
        sample!(s, 40)
        one_sweep(s) = @allocated BART._sweep!(s)
        # Without workers (one thread) a sweep allocates nothing.
        @test minimum(one_sweep(s) for _ in 1:5) == 0
        # With workers neither: kernels reach them through cached references.
        # `@allocated` counts every thread, so this also holds the workers to
        # it: they start (and allocate) before `_with_row_pool` runs the
        # body, and a kernel type's worker method is compiled on the chain's
        # task when the type is first seen, not by a worker mid-sweep.
        BART._with_row_pool(s.workspace.rowpar, 4) do
            sample!(s, 30)
            @test minimum(one_sweep(s) for _ in 1:30) == 0
        end
    end

    @testset "fingerprint, saved fits and resume" begin
        t = TransitionConfig(; seed = 1, initial_sigma2 = 0.0625, row_block = 4096)
        canonical = BART._canonical_string(t)
        plain = BART._canonical_string(TransitionConfig(; seed = 1, initial_sigma2 = 0.0625))
        @test canonical == replace(
            plain, "\"format\":\"bart-transition/1\"" =>
                "\"format\":\"bart-transition/1+row-block-1\""
        )[1:(end - 1)] *
            ",\"row_block\":4096}"
        g = TransitionConfig(;
            seed = 1, initial_sigma2 = 0.0625, ngfr = 2,
            num_features_subsample = 1, row_block = 8
        )
        @test occursin("\"format\":\"bart-transition/5+row-block-1\"", BART._canonical_string(g))
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            row_block = 0
        )
        @test_throws ArgumentError TransitionConfig(;
            seed = 1, initial_sigma2 = 1.0,
            row_block = 2.5
        )

        fit = bart(X, y; ntrees = 6, nburn = 5, nsave = 5, seed = 8, row_block = 64)
        path = tempname() * ".bartfit"
        save_fit(path, fit)
        loaded = load_fit(path)
        @test loaded == fit
        @test loaded.transition.row_block == 64
        @test transition_fingerprint(loaded.transition) == fit.transition_fingerprint
        # A resumed run keeps its parent's block.
        more = resume(fit; nsave = 5, seed = 9)
        @test more.transition.row_block == 64
        @test_throws ArgumentError resume(fit; nsave = 5, seed = 9, row_block = 32)
        rm(path; force = true)
    end

    @testset "refusals" begin
        for bad in (0, -3, 1.5, "64", true)
            @test_throws ArgumentError BARTSampler(X, y; ntrees = 2, seed = 1, row_block = bad)
            @test_throws ArgumentError bart(
                X, y; ntrees = 2, nburn = 1, nsave = 1, seed = 1,
                row_block = bad
            )
        end
        # The models built on the sampler do not take the option (their
        # records would not show it).
        @test_throws ArgumentError bart_heteroskedastic(
            X, y; ntrees = 2, nburn = 1,
            nsave = 1, seed = 1, row_block = 64
        )
    end
end
