# Decision 0021 item 5a: the KernelAbstractions backends of the multivariate
# fixed-depth model
# (ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt/multivariate.jl).
#
# - The sums of one pass, in every row mode (plain, masked or weighted entries,
#   the K x K totals of one weight per entry with a dense P), equal bit for bit
#   a host reference that adds the same terms in the kernel's order (items in
#   a grid-stride loop, a binary tree over the items of a group, the groups in
#   Float64 in order), in Float64 and Float32; and they are within the
#   rounding bound of that order of the exact sum: at most
#   (ceil(n / G) + log2(W) + ngroups + 1) eps(T) sum |term|, G the stride and W
#   the group size (the products of the weighted modes add one rounding).
# - On the CPU backend: the cached state stays exact, a seed reproduces the
#   chain, and in Float64 the chain makes the decisions of the host loops (the
#   sums differ only in rounding) in every mode.
# - Prediction on the CPU backend equals the host's bit for bit.
# - On Apple Metal: test/gpu/test_metal.jl (run by test_fixed_depth_kernels.jl)
#   checks that the Metal chain equals the CPU-backend chain bit for bit in
#   Float32, in every row mode, and that prediction equals the host's.

using KernelAbstractions: KernelAbstractions
using Random: Xoshiro

const MVK_KA = KernelAbstractions
const MVK_EXT = Base.get_extension(BART, :BayesianAdditiveRegressionTreesKernelAbstractionsExt)

# The terms one row adds to a slot, `nq x n`, as the kernel computes them.
function mvk_terms(s, mode)
    K, n = size(s.residual)
    r = s.residual
    T = eltype(r)
    if mode == 0
        return copy(r)
    elseif mode == 1
        w = s.engine.weight
        wh = Array(w)
        out = zeros(T, 2K, n)
        for i in 1:n, j in 1:K
            wh[j, i] == 0 && continue
            out[j, i] = wh[j, i] * r[j, i]
            out[K + j, i] = wh[j, i]
        end
        return out
    end
    d = Array(s.engine.weight)
    out = zeros(T, 2K * K, n)
    for i in 1:n, b in 1:K, a in 1:K
        q = (b - 1) * K + a
        w = d[a, i] * d[b, i]
        out[q, i] = w * r[b, i]
        out[K * K + q, i] = w
    end
    return out
end

# The kernel's order of the sums, on the host.
function mvk_blocked(terms::Matrix{T}, slot::Vector{Int}, nslots, ngroups, W) where {T}
    nq, n = size(terms)
    G = ngroups * W
    out = zeros(nq, nslots)
    for g in 1:ngroups
        items = zeros(T, nq, nslots, W)
        for lid in 1:W
            i = (g - 1) * W + lid
            while i <= n
                for q in 1:nq
                    items[q, slot[i], lid] += terms[q, i]
                end
                i += G
            end
        end
        stride = W ÷ 2
        while stride >= 1
            for lid in 1:stride, k in 1:nslots, q in 1:nq
                items[q, k, lid] += items[q, k, lid + stride]
            end
            stride ÷= 2
        end
        for k in 1:nslots, q in 1:nq
            out[q, k] += Float64(items[q, k, 1])
        end
    end
    return out
end

function mvk_device_sums(s, mode, nslots)
    K = size(s.residual, 1)
    if mode == 2
        out = zeros(2K * K, nslots)
        for k in 1:nslots, b in 1:K, a in 1:K
            out[(b - 1) * K + a, k] = s.het_sums[a, b, k]
            out[K * K + (b - 1) * K + a, k] = s.het_valid[a, b, k]
        end
        return out
    end
    return mode == 0 ? s.sums[:, 1:nslots] : vcat(s.sums[:, 1:nslots], s.slot_valid[:, 1:nslots])
end

@testset "Multivariate fixed-depth model: KernelAbstractions backends (decision 0021 item 5a)" begin
    rng = Xoshiro(41)
    n = 4096 + 1500                      # two work groups
    X = hcat(rand(rng, n, 3), round.(rand(rng, n); digits = 1))
    Y = hcat(sin.(3 .* X[:, 1]) .+ 0.3 .* randn(rng, n), X[:, 2] .+ X[:, 4] .+ 0.2 .* randn(rng, n))
    Yb = hcat(Y[:, 1], Float64.(X[:, 2] .+ 0.3 .* randn(rng, n) .> 0.5))
    W = 0.4 .+ 1.5 .* rand(rng, n, 2)
    cpu = MVK_KA.CPU()
    modes = (
        ("plain", Y, (;), 0),
        ("entries masked", Y, (; missing = rand(Xoshiro(2), n, 2) .< 0.1), 1),
        ("rows masked", Y, (; missing = rand(Xoshiro(3), n) .< 0.1), 1),
        (
            "a weight per row, binary", Yb, (;
                outcome_types = [:continuous, :binary],
                weights = W[:, 1], sigma_mu_df = 5.0,
            ), 1,
        ),
        (
            "a weight per entry, binary", Yb, (;
                outcome_types = [:continuous, :binary],
                weights = W, weight_convention = :sd_multiplier,
            ), 1,
        ),
        ("a weight per entry, dense P", Y, (; weights = W), 2),
    )

    @testset "the sums of a pass: the kernel's order bit for bit, and its bound" begin
        ngroups = MVK_EXT._fd_ngroups(n)
        WG = MVK_EXT._WG
        @test ngroups == 2
        G = ngroups * WG
        for (name, YY, options, mode) in modes, T in (Float64, Float32)
            s = MultivariateSampler(
                X, YY; device = cpu, max_depth = 4, ntrees = 6,
                float_type = T, seed = 3, options...
            )
            sample!(s, 4)
            e = s.engine
            @test e.mode == mode
            BART._mv_dev_upload!(e, s)
            for t in axes(s.cut, 2)
                index = BART._mv_leaf_index(s)
                move = BART._fd_propose(s.rng, s, t)
                nslots = BART._fd_slots!(s, t, move)
                count_node = move.grow ? 2 * move.node : 0
                slot = zeros(Int, n)
                for i in 1:n
                    b = Int(index[i, t])
                    if move.grow && b == move.node
                        b = 2b + (s.data.bins[i, move.var] >= move.cut)
                    end
                    slot[i] = s.slot[b]
                end
                ncount = BART._mv_dev_pass!(e, s, 0, t, move, nslots, count_node)
                after = BART._mv_leaf_index(s)
                @test ncount == count(i -> move.grow && after[i, t] == count_node, 1:n)
                terms = mvk_terms(s, mode)
                got = mvk_device_sums(s, mode, nslots)
                @test got == mvk_blocked(terms, slot, nslots, ngroups, WG)
                bound = (cld(n, G) + trailing_zeros(WG) + ngroups + 1) * eps(T)
                for k in 1:nslots, q in axes(terms, 1)
                    rows = findall(==(k), slot)
                    exact = Float64(sum(big.(Float64.(terms[q, rows])); init = big(0.0)))
                    scale = sum(abs, Float64.(terms[q, rows]); init = 0.0)
                    @test abs(got[q, k] - exact) <= bound * scale
                end
            end
        end
    end

    @testset "CPU backend: cached state, reproducibility, the host's decisions" begin
        for (name, YY, options, mode) in modes
            @testset "$name" begin
                for T in (Float32, Float64)
                    keywords = (
                        max_depth = 4, ntrees = 10, float_type = T, refresh_every = 7,
                        seed = 5, options...,
                    )
                    a = sample!(MultivariateSampler(X, YY; device = cpu, keywords...), 20)
                    @test occursin("KernelAbstractions", sprint(show, a))
                    @test BART._mv_check(a) < (T === Float64 ? 1.0e-12 : 1.0e-4)
                    b = sample!(MultivariateSampler(X, YY; device = cpu, keywords...), 20)
                    @test a.cut == b.cut && a.leaf == b.leaf && a.residual == b.residual
                    @test a.error_precision == b.error_precision && a.target == b.target
                    T === Float64 || continue
                    # The host sums the rows in another order: the same trees,
                    # leaves and precisions to rounding.
                    host = sample!(MultivariateSampler(X, YY; keywords...), 20)
                    @test host.cut == a.cut && host.var == a.var
                    @test maximum(abs, host.leaf .- a.leaf) < 1.0e-10
                    @test isapprox(host.error_precision, a.error_precision; rtol = 1.0e-10)
                end
            end
        end
    end

    @testset "fits and prediction on the CPU backend" begin
        for T in (Float64, Float32)
            fit = bart_multivariate(
                X, Yb; outcome_types = [:continuous, :binary],
                weights = W, max_depth = 3, ntrees = 8, nburn = 5, nsave = 6, nchains = 2,
                float_type = T, seed = 7, device = cpu
            )
            @test startswith(fit.device, "KernelAbstractions")
            again = bart_multivariate(
                X, Yb; outcome_types = [:continuous, :binary],
                weights = W, max_depth = 3, ntrees = 8, nburn = 5, nsave = 6, nchains = 2,
                float_type = T, seed = 7, device = cpu
            )
            @test again.leaf == fit.leaf && again.error_precision == fit.error_precision
            Xnew = rand(Xoshiro(5), 257, 4)
            for scale in (:latent, :response)
                @test predict(fit, Xnew; draws = true, scale, device = cpu) ==
                    predict(fit, Xnew; draws = true, scale)
            end
            @test fitted(fit; device = cpu) == fitted(fit)
            loaded = BART._fit_from_document(BART._fit_document(fit))
            @test loaded.device == fit.device && loaded.weights == fit.weights == T.(W)
        end
    end

    @testset "refusals" begin
        @test_throws BART.NotImplementedError MultivariateSampler(
            X, Y; device = [cpu, cpu],
            seed = 1
        )
        @test_throws ArgumentError MultivariateSampler(X, Y; device = :gpu, seed = 1)
        fit = bart_multivariate(X, Y; max_depth = 2, ntrees = 2, nburn = 1, nsave = 1, seed = 1)
        @test_throws BART.NotImplementedError predict(fit, X; device = [cpu])
        @test_throws ArgumentError predict(fit, X; device = :gpu)
    end
end
