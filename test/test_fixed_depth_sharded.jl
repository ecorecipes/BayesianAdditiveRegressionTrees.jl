# Backlog gap 21, second half: the fixed-depth sampler with its training rows
# split across several KernelAbstractions devices (bartz's sharding over the
# `data` axis of a device mesh). The rows are divided along the work groups
# of the single-device kernel, so a seed must give the single-device chain
# bit for bit (the argument is in the extension and in
# lab/wiki/provenance/fixed-depth-sharded-rows.md). Here the devices are
# several instances of the KernelAbstractions CPU backend, each holding its
# own arrays; Metal with the CPU backend is in test/gpu/test_metal.jl.

using KernelAbstractions: KernelAbstractions
const FDS_KA = KernelAbstractions
const FDS_EXT = Base.get_extension(BART, :BayesianAdditiveRegressionTreesKernelAbstractionsExt)

@testset "Fixed-depth model: rows split across devices (gap 21)" begin
    @testset "layout: each group's rows, in the single-device order" begin
        WG = FDS_EXT._WG
        for n in (1, 255, 4096, 4097, 3 * 4096 + 700, 9 * 4096 + 1, 70_000)
            G = FDS_EXT._fd_ngroups(n)
            for k in 1:min(G, 5)
                blocks = FDS_EXT._fd_group_blocks(G, k)
                @test length(blocks) == k && all(!isempty, blocks)
                @test reduce(vcat, collect.(blocks)) == 1:G
                @test maximum(length, blocks) - minimum(length, blocks) <= 1
                shards = [FDS_EXT._fd_shard_rows(n, G, b) for b in blocks]
                @test sort(reduce(vcat, shards)) == 1:n
                @test all(!isempty, shards)
                # Local item j of a shard with stride `Gs` visits local rows
                # j, j + Gs, ...: the global rows that global item
                # `a + j` visits with stride `G * WG`, in the same order.
                for (b, rows) in zip(blocks, shards)
                    Gs = length(b) * WG
                    a = (first(b) - 1) * WG
                    @test all(rows[j:Gs:end] == collect((a + j):(G * WG):n) for j in 1:Gs)
                end
            end
        end
    end

    rng = StableRNG(2101)
    n = 3 * 4096 + 700          # four work groups
    X = hcat(rand(rng, n, 3), round.(rand(rng, n); digits = 1))
    y = 3 .* X[:, 1] .+ sin.(5 .* X[:, 2]) .+ X[:, 4] .+ 0.3 .* randn(rng, n)
    cpu = FDS_KA.CPU()
    @test FDS_EXT._fd_ngroups(n) == 4

    same_chain(a, b) = a.var == b.var && a.cut == b.cut && a.leaf == b.leaf &&
                       a.count == b.count && a.growable == b.growable &&
                       a.sigma2 === b.sigma2 && a.leaf_precision === b.leaf_precision &&
                       (a.grow_proposed, a.grow_accepted, a.prune_proposed,
                           a.prune_accepted) ==
                       (b.grow_proposed, b.grow_accepted, b.prune_proposed,
                           b.prune_accepted) &&
                       BART._fd_residual(a.engine) == BART._fd_residual(b.engine) &&
                       BART._fd_leaf_index(a.engine) == BART._fd_leaf_index(b.engine)

    @testset "chains equal the single-device chain bit for bit" begin
        for T in (Float64, Float32)
            keywords = (max_depth = 4, ntrees = 8, min_leaf_n = 2, float_type = T,
                refresh_every = 6, seed = 31)
            one = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 14)
            @test one.grow_accepted > 0 && one.prune_accepted > 0
            for k in 1:4
                devices = [FDS_KA.CPU() for _ in 1:k]
                split = sample!(FixedDepthSampler(X, y; device = devices, keywords...), 14)
                @test length(split.engine.shards) == k
                @test sum(length, split.engine.rows) == n
                @test same_chain(one, split)
                @test BART._fd_check(split) < (T === Float64 ? 1e-12 : 1e-5)
                @test occursin("rows split over $k device", sprint(show, split))
            end
            # A tuple is a list too.
            split = sample!(FixedDepthSampler(X, y; device = (cpu, FDS_KA.CPU(), cpu),
                keywords...), 14)
            @test same_chain(one, split)
        end
    end

    @testset "gap 7 options with a device list" begin
        for options in ((; min_leaf_n = 0, split_prior = DirichletSplitPrior()),
            (; split_prior = FixedSplitPrior([1.0, 2.0, 0.0, 1.0]),
                sample_leaf_scale = true))
            keywords = (max_depth = 3, ntrees = 6, refresh_every = 5, seed = 8, options...)
            one = sample!(FixedDepthSampler(X, y; device = cpu, keywords...), 10)
            split = sample!(FixedDepthSampler(X, y; device = [cpu, cpu, cpu], keywords...),
                10)
            @test same_chain(one, split)
            one.split.kind === :dirichlet &&
                @test one.split.state.log_s == split.split.state.log_s
        end
    end

    @testset "fits, prediction and fitted" begin
        keywords = (max_depth = 3, ntrees = 6, nburn = 4, nsave = 5, nchains = 2,
            float_type = Float32, seed = 4)
        one = bart_fixed_depth(X, y; device = cpu, keywords...)
        split = bart_fixed_depth(X, y; device = [cpu, cpu], keywords...)
        @test one.var == split.var && one.cut == split.cut && one.leaf == split.leaf
        @test one.sigma == split.sigma && one.move_counts == split.move_counts
        @test split.device == "KernelAbstractions POCLBackend + POCLBackend " *
                             "(rows split over 2 devices)" ||
              occursin("(rows split over 2 devices)", split.device)
        Xnew = rand(StableRNG(5), 37, 4)
        reference = predict(one, Xnew; draws = true)
        for devices in ([cpu], [cpu, cpu], (cpu, cpu, cpu))
            @test predict(one, Xnew; draws = true, device = devices) == reference
            @test predict(one, Xnew; device = devices) == predict(one, Xnew)
        end
        # Fewer rows than devices: some devices get none.
        @test predict(one, Xnew[1:1, :]; draws = true, device = [cpu, cpu, cpu]) ==
              predict(one, Xnew[1:1, :]; draws = true)
        @test fitted(one; device = [cpu, cpu]) == fitted(one)
    end

    @testset "refusals name what was received" begin
        @test_throws "is an empty list" FixedDepthSampler(X, y; device = (), seed = 1)
        @test_throws "is an empty list" FixedDepthSampler(X, y; device = Any[], seed = 1)
        @test_throws "element 2, nothing, is not a KernelAbstractions backend" FixedDepthSampler(
            X, y; device = [cpu, nothing], seed = 1)
        @test_throws "element 1, :cpu, is not a KernelAbstractions backend" FixedDepthSampler(
            X, y; device = [:cpu], seed = 1)
        @test_throws "device lists 5 devices, but the $n training rows make 4 work groups" FixedDepthSampler(
            X, y; device = fill(cpu, 5), seed = 1)
        small = 300
        @test_throws "device lists 2 devices, but the $small training rows make 1 work group" FixedDepthSampler(
            X[1:small, :], y[1:small]; device = [cpu, cpu], seed = 1)
        @test sample!(FixedDepthSampler(X[1:small, :], y[1:small]; device = [cpu],
            max_depth = 2, ntrees = 3, seed = 1), 2).nsweeps == 2
        @test_throws BART.NotImplementedError FixedDepthSampler(X, y; device = [cpu, cpu],
            weights = fill(2.0, n), seed = 1)
        fit = bart_fixed_depth(X[1:small, :], y[1:small]; max_depth = 2, ntrees = 3,
            nburn = 1, nsave = 2, seed = 1)
        @test_throws "is an empty list" predict(fit, X[1:3, :]; device = ())
        @test_throws "element 2, 1, is not a KernelAbstractions backend" predict(fit,
            X[1:3, :]; device = (cpu, 1))
    end
end
