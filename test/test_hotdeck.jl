# M8: hot-deck imputation (src/hotdeck.jl).
#
# The law of the imputed values, against exact probabilities derived from the
# rule of the specification (design note specs/bart-r-hotdeck-and-weights,
# "Training rows"): the r-th missing entry of a column is uniform over the
# n_obs + r - 1 values then present. On a small column all joint outcomes
# are enumerated (a Polya urn) and two columns of one row are independent;
# frequencies over 60 000 seeded imputations within 5 binomial standard
# errors. Then the train/test rule, reproducibility and refusals.

using StableRNGs: StableRNG

@testset "Hot-deck imputation" begin
    @testset "Polya-urn law within a column, independence across columns" begin
        # Column 1: rows 1, 3, 5 observed (1, 1, 2); rows 2 and 4 missing.
        # Column 2: rows 1, 2 observed (5, 7); rows 3, 4, 5 missing... except
        # row 4, so that row 4 is missing in both columns.
        X = [1.0 5.0; missing 7.0; 1.0 missing; missing missing; 2.0 6.0]
        # Exact joint law of (x21, x41): x21 uniform over rows 1, 3, 5; x41
        # uniform over rows 1, 2, 3, 5 with row 2 holding x21.
        exact1 = Dict(
            (1.0, 1.0) => 2 / 3 * 3 / 4, (1.0, 2.0) => 2 / 3 * 1 / 4,
            (2.0, 1.0) => 1 / 3 * 2 / 4, (2.0, 2.0) => 1 / 3 * 2 / 4
        )
        # Column 2: x32 uniform over rows 1, 2, 5 (5, 7, 6); x42 over rows 1, 2,
        # 3, 5 with row 3 holding x32.
        exact2 = Dict{Tuple{Float64, Float64}, Float64}()
        for a in (5.0, 7.0, 6.0)
            for b in (5.0, 7.0, a, 6.0)
                exact2[(a, b)] = get(exact2, (a, b), 0.0) + 1 / 3 * 1 / 4
            end
        end
        @test sum(values(exact1)) ≈ 1 && sum(values(exact2)) ≈ 1
        rng = StableRNG(83)
        N = 60_000
        counts1 = Dict{Tuple{Float64, Float64}, Int}()
        counts2 = Dict{Tuple{Float64, Float64}, Int}()
        joint = Dict{Tuple{Float64, Float64}, Int}()
        for _ in 1:N
            completed = hotdeck_impute(X; rng = rng).X
            key1 = (completed[2, 1], completed[4, 1])
            key2 = (completed[3, 2], completed[4, 2])
            counts1[key1] = get(counts1, key1, 0) + 1
            counts2[key2] = get(counts2, key2, 0) + 1
            pair = (completed[4, 1], completed[4, 2])
            joint[pair] = get(joint, pair, 0) + 1
        end
        @test Set(keys(counts1)) == Set(keys(exact1))
        @test Set(keys(counts2)) ⊆ Set(keys(exact2))
        for (exact, counts) in ((exact1, counts1), (exact2, counts2))
            for (key, probability) in exact
                frequency = get(counts, key, 0) / N
                se = sqrt(probability * (1 - probability) / N)
                @test abs(frequency - probability) <= 5 * se
            end
        end
        # Row 4's two imputed values are independent: the joint law is the
        # product of the marginals.
        marginal1 = Dict(v => sum(p for ((_, b), p) in exact1 if b == v) for v in (1.0, 2.0))
        marginal2 = Dict(v => sum(p for ((_, b), p) in exact2 if b == v) for v in (5.0, 6.0, 7.0))
        for a in (1.0, 2.0), b in (5.0, 6.0, 7.0)
            probability = marginal1[a] * marginal2[b]
            frequency = get(joint, (a, b), 0) / N
            @test abs(frequency - probability) <= 5 * sqrt(probability * (1 - probability) / N)
        end
    end

    @testset "marginal law is the empirical distribution of the column" begin
        rng = StableRNG(84)
        observed = [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0]
        X = reshape(vcat(observed, fill(NaN, 4)), :, 1)
        N = 40_000
        counts = Dict{Float64, Int}()
        for _ in 1:N
            completed = hotdeck_impute(X; rng = rng).X
            for i in 9:12
                counts[completed[i]] = get(counts, completed[i], 0) + 1
            end
        end
        for v in unique(observed)
            probability = count(==(v), observed) / length(observed)
            frequency = counts[v] / (4N)
            # The four values of one imputation are dependent; 4N draws with a
            # positive correlation, so the binomial error of N draws bounds it.
            @test abs(frequency - probability) <= 5 * sqrt(probability * (1 - probability) / N)
        end
    end

    @testset "training and test matrices, seeds, refusals" begin
        X = [1.0 10.0; missing 20.0; 3.0 missing; 4.0 40.0]
        a = hotdeck_impute(X; seed = 7)
        b = hotdeck_impute(X; seed = 7)
        @test a.X == b.X && a.imputed == b.imputed
        @test a.X[[1, 3, 4], 1] == [1.0, 3.0, 4.0] && a.X[[1, 2, 4], 2] == [10.0, 20.0, 40.0]
        # No missing value: unchanged, and nothing is drawn.
        full = [1.0 2.0; 3.0 4.0]
        rng = StableRNG(1)
        state = copy(rng)
        @test hotdeck_impute(full; rng = rng).X == full
        @test rand(rng) == rand(state)
        # A test matrix equal to the training matrix is imputed identically.
        both = hotdeck_impute(X, copy(X); seed = 3)
        @test both.Xtest == both.X
        # Otherwise its donors are its own rows.
        Xtest = [missing 1.0; 8.0 2.0; 9.0 3.0]
        other = hotdeck_impute(X, Xtest; seed = 3)
        @test other.Xtest[1, 1] in (8.0, 9.0)
        @test other.imputed_test == [true false; false false; false false]
        # Refusals.
        @test_throws "has no value present" hotdeck_impute([missing 1.0; missing 2.0])
        @test_throws "at most one of seed and rng" hotdeck_impute(
            X; seed = 1,
            rng = StableRNG(1)
        )
        @test_throws "finite real numbers" hotdeck_impute([Inf 1.0; 2.0 3.0])
        @test_throws "columns of Xtrain" hotdeck_impute(X, [1.0 2.0 3.0])
        # A completed matrix is ordinary input to bart.
        fit = bart(a.X, [0.1, 0.4, 0.2, 0.9]; ntrees = 3, nburn = 5, nsave = 5, seed = 1)
        @test size(fit.data.bins) == (4, 2)
    end
end
