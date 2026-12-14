# The factor of a soft tree's leaf precision, dispatched by size (design note
# specs/soft-bounded-redraw, "Threads"): the hand-written factor for at most 64
# leaves, LAPACK's `potrf` above. The checks:
#
# 1. above 64 leaves (L = 65, 128, 256, 512) the dispatched factor agrees with
#    the hand-written one on random positive-definite matrices, reads only the
#    lower triangle and returns the same storage (lower factor, zero strict
#    upper triangle, in place);
# 2. on real kernel inputs (the weights of soft trees with L leaves, unweighted
#    and weighted), the log integrated likelihood, the whitened vector and the
#    leaf draws agree with the hand-written path;
# 3. a failed factorization raises `NumericalStateError` in both branches;
# 4. fits whose trees never pass 64 leaves are bit for bit those of the
#    hand-written factor at every size (the factor of cced031), field by field,
#    and a fit with larger trees is not (the comparison has power).
#
# The tolerance is rtol = 1e-10 (norm-wise, with an absolute floor for entries
# near zero): the two factors differ only in the order of the floating-point
# operations, measured up to 7e-14 at L = 2,048. Seeds are fixed and were not
# selected.

using LinearAlgebra: LowerTriangular, I, norm, istril
using StableRNGs: StableRNG
using Base.ScopedValues: with

@testset "soft trees: the size-dispatched leaf factor" begin
    S = BART
    hand_everywhere(f) = with(f, S._SOFT_HAND_FACTOR_LIMIT => typemax(Int))
    agree(a, b) = isapprox(a, b; rtol = 1.0e-10)

    # A tree with `L` leaves: leaves are split in breadth-first order on random
    # columns at cutpoints inside their cells, as the prior draw places them.
    function tree_with(rng, L, p, tau)
        t = S._soft_stump(tau)
        queue = [1]
        while S._soft_nleaves(t) < L
            i = popfirst!(queue)
            j = rand(rng, 1:p)
            lo, hi = S._soft_range(t, i, j)
            S._soft_split!(t, i, j, lo + (hi - lo) * rand(rng))
            push!(queue, t.left[i], t.right[i])
        end
        return S._soft_compact!(t)
    end

    @testset "1. random positive-definite matrices" begin
        rng = StableRNG(9101)
        @test S._SOFT_HAND_FACTOR_MAX == 64
        for L in (65, 128, 256, 512)
            M = randn(rng, L, L + 10)
            A = M * M' ./ L + 0.1I
            A = Matrix((A + A') / 2)
            # Garbage in the strict upper triangle: both factors read the lower.
            Ag = copy(A)
            for j in 2:L, i in 1:(j - 1)
                Ag[i, j] = 1.0e3 * randn(rng)
            end
            H = S._soft_cholesky!(copy(A))
            D = copy(Ag)
            out = S._soft_factor!(D)
            @test out === D                                  # in place
            @test istril(D)                                  # zero strict upper triangle
            @test agree(D, H)
            @test isapprox(LowerTriangular(D) * LowerTriangular(D)', A; rtol = 1.0e-12)
            # At or below the threshold the dispatched factor is the hand-written one.
            B64 = A[1:64, 1:64]
            @test S._soft_factor!(copy(B64)) == S._soft_cholesky!(copy(B64))
            # Raising the limit selects the hand-written factor at every size.
            @test hand_everywhere(() -> S._soft_factor!(copy(A))) == H
        end
    end

    @testset "2. real kernel inputs: log marginal, whitened vector, leaf draws" begin
        rng = StableRNG(9102)
        p = 5
        for L in (65, 128, 256, 512)
            n = 2L
            X = rand(rng, n, p)
            r = randn(rng, n)
            tree = tree_with(rng, L, p, 0.1)
            Phi = S._soft_phi(tree, X)
            @test size(Phi, 2) == L
            w = rand(rng, n) .+ 0.5
            w[1] = 0.0                                       # a row out of the likelihood
            m = count(>(0), w)
            logw = sum(log, w[w .> 0])
            for args in ((Phi, r, 0.7, 0.4), (Phi, r, 0.7, 0.4, w, logw, m))
                lap = S._soft_marginal(args...)
                hand = hand_everywhere(() -> S._soft_marginal(args...))
                @test istril(lap.C) && istril(hand.C)
                @test agree(lap.logm, hand.logm)
                @test agree(lap.v, hand.v)
                @test agree(lap.C, hand.C)
                # The same normals give the same leaf draw to the tolerance.
                d1 = S._soft_draw_leaves(StableRNG(L), lap.C, lap.v)
                d2 = S._soft_draw_leaves(StableRNG(L), hand.C, hand.v)
                @test agree(d1, d2)
            end
        end
    end

    @testset "3. a failed factorization raises NumericalStateError" begin
        rng = StableRNG(9103)
        for L in (8, 64, 65, 128)
            # Indefinite: one negative eigenvalue.
            M = randn(rng, L, L)
            A = M * M' + I
            A[L, L] = -1.0
            @test_throws BART.NumericalStateError S._soft_factor!(copy(A))
            @test_throws BART.NumericalStateError hand_everywhere(() -> S._soft_factor!(copy(A)))
            # A NaN in the lower triangle.
            Anan = M * M' + I
            Anan[L, 1] = NaN
            @test_throws BART.NumericalStateError S._soft_factor!(copy(Anan))
            # Through the kernel: a NaN tree weight.
            X = rand(rng, 2L, 3)
            Phi = S._soft_phi(tree_with(rng, L, 3, 0.1), X)
            Phi[1, 1] = NaN
            @test_throws BART.NumericalStateError S._soft_marginal(Phi, randn(rng, 2L), 1.0, 0.5)
        end
    end

    @testset "4. fits below the threshold are those of the hand-written factor" begin
        rng = StableRNG(9104)
        n = 120
        X = rand(rng, n, 4)
        y = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 5 .* X[:, 3] .+ randn(rng, n)
        z = randn(rng, n)
        Z = randn(rng, n, 2)
        run = (nburn = 100, nsave = 50, nchains = 2, seed = 7)
        same_tree(t, u) = all(getfield(t, f) == getfield(u, f) for f in fieldnames(S._SoftTree))
        function same_value(x, y)
            x isa Matrix{Vector{S._SoftTree}} &&
                return size(x) == size(y) && all(
                length(a) == length(b) &&
                    all(same_tree.(a, b)) for (a, b) in zip(x, y)
            )
            x isa S._SoftEnsembleDraws &&
                return all(
                f -> same_value(getfield(x, f), getfield(y, f)),
                fieldnames(S._SoftEnsembleDraws)
            )
            x isa Vector{S._SoftColumnMap} &&
                return all(u.kind == v.kind && u.sorted == v.sorted for (u, v) in zip(x, y))
            return isequal(x, y)
        end
        same_fit(a, b) = all(
            f -> same_value(getfield(a, f), getfield(b, f)),
            fieldnames(typeof(a))
        )
        maxleaves(fit) = maximum(S._soft_nleaves, Iterators.flatten(fit.forests))
        small = (
            () -> bart_soft(X, y; run...),
            () -> bart_soft(X, y; run..., update_ntrees = true, update_alpha = true),
            () -> bart_soft(
                X, y; run..., update_beta = true, update_alpha = true,
                update_ntrees = true
            ),
            () -> bart_soft(X, y .> 5; outcome = ProbitOutcome(), run...),
            () -> bart_soft(
                X, y; run..., weights = rand(StableRNG(2), n) .+ 0.5,
                temperature = 0.7
            ),
            () -> bart_soft_varying(X, z, y; run..., update_ntrees = true),
            () -> bart_soft_partial_linear(X, Z, y; run..., update_ntrees = true),
        )
        for f in small
            fit = f()
            @test same_fit(fit, hand_everywhere(f))
            fit isa SoftFit && @test maxleaves(fit) <= 64
        end
        # Power: near-critical fixed prior, whose redraws propose trees of up to
        # 256 leaves; the factor above 64 leaves changes the last bits, and a
        # change in an accepted tree's leaf draw moves the chain.
        big = () -> bart_soft(
            X, y; ntrees = 20, alpha = 0.58, beta = 0.0215, nburn = 50,
            nsave = 50, seed = 702
        )
        dispatched = @test_logs (:warn, r"proposal_max_leaves = 256") match_mode = :any big()
        hand = @test_logs (:warn, r"proposal_max_leaves = 256") match_mode = :any hand_everywhere(big)
        @test maxleaves(dispatched) > 64
        @test !same_fit(dispatched, hand)
    end
end
