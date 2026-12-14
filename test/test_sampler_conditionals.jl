# M3 gate, layer T3: the conditional draws the sweep makes, taken from inside
# a running sampler, match their analytic distributions.
#
# A sampler is advanced until its trees are non-trivial. Then, for one tree at
# a time, the sweep's own steps are applied by hand: the tree's fit is added
# back to a copy of the cached residual (`_restore_fit!`), and the leaf-draw
# step (`_draw_leaves!`) is repeated many times from that same partial
# residual. Each leaf's draws are compared with the conditional computed
# independently: the rows of the leaf come from a full routing of every
# training row, and the mean and variance from `leaf_conditional_reference`
# (the precision form, on the raw residuals). The noise-variance step
# (`_draw_sigma2!`) is repeated likewise and its precision compared with the
# gamma distribution whose rate uses a residual sum of squares recomputed
# from a full routing.
#
# Every comparison is within M3C_Z = 4.5 standard errors computed from the
# draws (independent draws here, so no batching); seeds are fixed and were
# not selected.

using SpecialFunctions: erf, gamma_inc

const M3C_Z = 4.5

m3_normal_cdf(z) = (1 + erf(z / sqrt(2))) / 2

function m3_fraction_below(x::AbstractVector{<:Real}, threshold::Real)
    fraction = count(<=(threshold), x) / length(x)
    return fraction, sqrt(fraction * (1 - fraction) / length(x))
end

# Repeat the leaf-draw step of one tree from the same partial residual.
# Returns one row of leaf values per repetition (columns in increasing node
# id) and whether every repetition left `partial - value[leaf(i)]` behind.
function m3_repeat_leaf_draws(
        sampler::BARTSampler{T}, j::Int, partial::Vector{T},
        leaf_of_row::Vector{Int32}, leaf_ids::Vector{Int32}, ndraws::Int
    ) where {T}
    state = sampler.trees[j]
    draws = zeros(T, ndraws, length(leaf_ids))
    work = similar(partial)
    subtraction_exact = true
    for d in 1:ndraws
        copyto!(work, partial)
        BART._draw_leaves!(sampler.rng, work, state, sampler.sigma2, sampler.tau2, false)
        for (column, leaf) in enumerate(leaf_ids)
            draws[d, column] = state.tree.value[leaf]
        end
        for i in eachindex(work)
            subtraction_exact &= work[i] == partial[i] - state.tree.value[leaf_of_row[i]]
        end
    end
    return draws, subtraction_exact
end

function m3_repeat_sigma_draws(sampler::BARTSampler, ndraws::Int)
    precisions = zeros(ndraws)
    for d in 1:ndraws
        precisions[d] = 1 / Float64(BART._draw_sigma2!(sampler))
    end
    return precisions
end

@testset "Conditional draws inside the sweep" begin
    rng = StableRNG(31)
    n = 40
    X = hcat(rand(rng, n), round.(rand(rng, n); digits = 1))
    y = 3 .* X[:, 1] .+ sin.(6 .* X[:, 2]) .+ 0.3 .* randn(rng, n)
    ndraws = 60_000

    for (T, seed) in ((Float64, 5), (Float32, 6))
        @testset "$T" begin
            sampler = BARTSampler(
                X, y; ntrees = 3, k = 1.0, seed = seed, float_type = T,
                check_every = 0
            )
            sample!(sampler, 200)
            @test sum(state.tree.nleaves for state in sampler.trees) > 3
            v = Float64(sampler.sigma2)
            tau2 = Float64(sampler.tau2)
            data = sampler.data

            for j in 1:3
                state = sampler.trees[j]
                tree = state.tree
                # The partial residual of tree j, by the sweep's own step and
                # by a full recomputation.
                partial = copy(sampler.residual)
                BART._restore_fit!(partial, state)
                leaf_of_row = leaf_nodes(tree, data)
                expected_partial = sampler.residual .+ T[tree.value[l] for l in leaf_of_row]
                @test partial == expected_partial
                # `_restore_fit!` left statistics that are current for it.
                @test validate_state(state, data, sampler.prior, partial)

                leaf_ids = collect(leaves(tree))
                draws, subtraction_exact = m3_repeat_leaf_draws(
                    sampler, j, partial,
                    leaf_of_row, leaf_ids, ndraws
                )
                @test subtraction_exact
                for (column, leaf) in enumerate(leaf_ids)
                    rows = findall(==(leaf), leaf_of_row)
                    @test !isempty(rows)
                    conditional = leaf_conditional_reference(Float64.(partial[rows]), v, tau2)
                    moments = m3_moments(Float64.(draws[:, column]))
                    @test abs(moments.mean - conditional.mean) <= M3C_Z * moments.mean_se
                    @test abs(moments.variance - conditional.variance) <=
                        M3C_Z * moments.variance_se
                    for z in (-1.6448536269514722, 0.0, 0.6744897501960817)
                        threshold = conditional.mean + z * sqrt(conditional.variance)
                        fraction, se = m3_fraction_below(draws[:, column], threshold)
                        @test abs(fraction - m3_normal_cdf(z)) <= M3C_Z * se
                    end
                end
                # Put the tree's values and the cache back in agreement.
                copyto!(sampler.residual, partial)
                BART._draw_leaves!(
                    sampler.rng, sampler.residual, state, sampler.sigma2,
                    sampler.tau2, false
                )
                @test validate_sampler(sampler)
            end

            # Noise variance: 1 / v ~ Gamma((nu + n) / 2, rate = (nu lambda + RSS) / 2),
            # with RSS of the *sampled* ensemble from a full routing.
            fit = Float64.(m3_full_fit(sampler))
            rss = sum(abs2, Float64.(data.y) .- fit)
            nu, lambda = sampler.model.nu, sampler.model.lambda
            shape = (nu + n) / 2
            rate = (nu * lambda + rss) / 2
            precisions = m3_repeat_sigma_draws(sampler, ndraws)
            moments = m3_moments(precisions)
            @test abs(moments.mean - shape / rate) <= M3C_Z * moments.mean_se
            @test abs(moments.variance - shape / rate^2) <= M3C_Z * moments.variance_se
            for probability in (0.1, 0.5, 0.9)
                # The threshold at which the gamma distribution function is
                # roughly `probability`, found by bisection on gamma_inc.
                lo, hi = 0.0, 10 * shape / rate
                for _ in 1:80
                    mid = (lo + hi) / 2
                    gamma_inc(shape, rate * mid)[1] < probability ? (lo = mid) : (hi = mid)
                end
                fraction, se = m3_fraction_below(precisions, hi)
                @test abs(fraction - gamma_inc(shape, rate * hi)[1]) <= M3C_Z * se
            end
            # The draw does not change the residual or the trees.
            @test validate_sampler(sampler)
            @test Float64.(m3_full_fit(sampler)) == fit
        end
    end

    @testset "leaf values are redrawn after every structure attempt" begin
        # Rejections: every sweep redraws every leaf of every tree, whatever
        # happened to the structure.
        sampler = BARTSampler(X, y; ntrees = 6, seed = 9)
        sample!(sampler, 50)
        unchanged_structure_sweeps = 0
        for _ in 1:400
            keys_before = [tree_key(state.tree) for state in sampler.trees]
            values_before = [copy(state.tree.value) for state in sampler.trees]
            ids_before = [collect(leaves(state.tree)) for state in sampler.trees]
            sample!(sampler, 1)
            for (j, state) in enumerate(sampler.trees)
                tree_key(state.tree) == keys_before[j] || continue
                unchanged_structure_sweeps += 1
                @test collect(leaves(state.tree)) == ids_before[j]
                @test all(
                    state.tree.value[leaf] != values_before[j][leaf]
                        for leaf in ids_before[j]
                )
            end
        end
        @test unchanged_structure_sweeps > 1_000

        # Self-loops: with no legal rule anywhere, every step is a self-loop
        # and the root values are still redrawn.
        constant = BARTSampler(ones(8, 2), collect(1.0:8); ntrees = 3, sigest = 1.0, seed = 2)
        for _ in 1:50
            before = [state.tree.value[1] for state in constant.trees]
            sample!(constant, 1)
            @test all(
                state.tree.value[1] != before[j]
                    for (j, state) in enumerate(constant.trees)
            )
            @test all(state.tree.nleaves == 1 for state in constant.trees)
        end
        counts = move_counts(constant)
        @test counts.no_move == counts.steps == 150
        @test counts.grow_unavailable == counts.prune_unavailable == 150
        @test counts.grow_proposed == counts.prune_proposed == 0
        @test isnan(acceptance_rates(constant).overall)
        @test validate_sampler(constant)
    end
end
