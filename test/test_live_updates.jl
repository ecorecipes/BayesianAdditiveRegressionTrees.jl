# Backlog gap 16: replacing data in a live sampler (src/live_updates.jl),
# from design note specs/dbarts-live-updates.
#
# Exact and exhaustive checks first:
#
# - the support test of `mode = :reject` against a brute-force count and
#   against `isfinite(logprior)`, for every assignment of a binary predictor
#   on small trees, both tree-prior policies and `min_leaf_n` 1 and 2;
# - the collapse of `mode = :force` against the weighted mean computed by
#   hand, with and without weights;
# - the transition kernel of a caller's chain that updates a binary
#   predictor row by row (an independent Metropolis-Hastings decision per row
#   from the row's prior and likelihood) and installs the accepted rows with
#   `mode = :partial`, enumerated over every proposal and every visiting
#   order: it satisfies detailed balance with respect to the conditional of
#   the predictor stated by the specification ("The conditional these
#   methods serve"), for one sampler and for a joint update of two; a caller
#   that ignores the likelihood is the negative control;
# - the visiting order: uniform (a frequency within 5 binomial standard
#   errors) and drawn from the sampler's own stream;
# - `update_scale` against the affine map of the specification.
#
# Then the mechanics: atomicity, refusals, cutpoint rebuilds, reproducibility.

using Random: Xoshiro

@testset "Live predictor, response and offset updates (gap 16)" begin
    # A sampler holding one given tree, with a binary first column.
    function one_tree_sampler(
            X, y, tree; policy = :globally_conditioned_prior,
            min_leaf_n = 1, weights = nothing, weight_convention = :precision, seed = 1
        )
        s = BARTSampler(
            X, y; ntrees = 1, seed = seed, sigest = 0.5,
            constraint_policy = policy, min_leaf_n = min_leaf_n, weights = weights,
            weight_convention = weight_convention
        )
        BART._set_initial_trees!(s, [tree])
        return s
    end
    # Every field that an update may change.
    snapshot(s) = (
        bins = copy(s.data.bins), cutpoints = deepcopy(s.data.cutpoints),
        keys = [tree_key(t.tree) for t in s.trees],
        values = [copy(t.tree.value) for t in s.trees], residual = copy(s.residual),
        target = copy(s.target), sigma2 = s.sigma2, rng = copy(s.rng), model = s.model,
    )
    same(a, b) = all(isequal(getfield(a, k), getfield(b, k)) for k in keys(a))

    @testset "the support of :reject, exhaustively" begin
        # Tree A: x1 <= 0.5. Tree B: x2 <= 0.5, then x1 <= 0.5 on the left.
        tree_a = Tree()
        grow!(tree_a, 1, 1, 1)
        tree_b = Tree()
        l, _ = grow!(tree_b, 1, 2, 1)
        grow!(tree_b, l, 1, 1)
        n = 6
        x2 = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        y = collect(1.0:n)
        checked = 0
        for policy in (:local_legal_rule_prior, :globally_conditioned_prior),
                m in (1, 2), (tree, label) in ((tree_a, "A"), (tree_b, "B"))
            # A starting column inside the support of every case.
            X0 = hcat([0.0, 0.0, 1.0, 1.0, 0.0, 1.0], x2)
            base = one_tree_sampler(X0, y, tree; policy = policy, min_leaf_n = m)
            for code in 0:(2^n - 1)
                x = Float64[(code >> (i - 1)) & 1 for i in 1:n]
                s = deepcopy(base)
                before = snapshot(s)
                accepted = set_predictor!(s, x; column = 1)
                # Brute force: every node other than the root holds m rows.
                counts = if label == "A"
                    [count(==(0.0), x), count(==(1.0), x)]
                else
                    left = x2 .== 0.0
                    [
                        count(left), count(.!left), count(left .& (x .== 0.0)),
                        count(left .& (x .== 1.0)),
                    ]
                end
                valid = all(>=(m), counts)
                data = BARTData(hcat(x, x2), y; cutpoints = base.data.cutpoints)
                @test accepted == valid
                @test accepted == isfinite(logprior(tree, data, s.prior))
                if accepted
                    @test s.data.bins[:, 1] == UInt8.(x)
                    @test validate_sampler(s)
                else
                    @test same(snapshot(s), before)
                end
                checked += 1
            end
        end
        @test checked == 8 * 2^n
    end

    @testset ":force collapses to the occupancy-weighted mean" begin
        # x2 <= 0.5 at the root; its left child splits x1, its right child is
        # a leaf. Setting x1 to one value empties a grandchild, so the left
        # child becomes one leaf.
        X = hcat([0.0, 1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        y = [0.3, -0.2, 0.5, 1.0, 0.1, -0.4]
        tree = Tree()
        l, r = grow!(tree, 1, 2, 1)
        ll, lr = grow!(tree, l, 1, 1)
        tree.value[ll] = 0.7
        tree.value[lr] = -0.3
        tree.value[r] = 0.2
        x_new = [1.0, 1.0, 1.0, 0.0, 1.0, 1.0]   # rows 1-3 all go right at x1
        for (weights, convention) in (
                (nothing, :precision),
                ([2.0, 1.0, 3.0, 1.0, 1.0, 1.0], :precision),
                ([0.5, 1.0, 2.0, 1.0, 1.0, 1.0], :sd_multiplier),
            )
            s = one_tree_sampler(
                X, y, tree; weights = weights,
                weight_convention = convention
            )
            @test set_predictor!(deepcopy(s), x_new; column = 1) == false
            @test set_predictor!(s, x_new; column = 1, mode = :force) == true
            t = s.trees[1].tree
            @test t.nleaves == 2 && tree_key(t) == "(2:1 . .)"
            # Under the new values rows 1-3 sit in the old right grandchild
            # (value -0.3), the left grandchild is empty: its weight is zero.
            @test t.value[l] == -0.3
            @test t.value[r] == 0.2
            @test validate_sampler(s)
            # The fit moves for the rows that changed leaf only.
            @test fitted(s) ≈ mean_to_original.(
                Ref(s.data.transform),
                [-0.3, -0.3, -0.3, 0.2, 0.2, 0.2]
            )
        end
        # Two non-empty leaves pooled: the root collapses when x2 is constant,
        # and its value is the mean of the three leaves weighted by the rows
        # (or the precisions) that reach them under the new values.
        x2_new = fill(0.0, 6)
        for (weights, convention, precisions) in (
                (nothing, :precision, ones(6)),
                ([2.0, 1.0, 3.0, 1.0, 4.0, 1.0], :precision, [2.0, 1.0, 3.0, 1.0, 4.0, 1.0]),
                (
                    [0.5, 1.0, 2.0, 1.0, 1.0, 0.25], :sd_multiplier,
                    1 ./ [0.5, 1.0, 2.0, 1.0, 1.0, 0.25] .^ 2,
                ),
            )
            s = one_tree_sampler(
                X, y, tree; weights = weights,
                weight_convention = convention
            )
            @test set_predictor!(s, x2_new; column = 2, mode = :force)
            t = s.trees[1].tree
            @test t.nleaves == 1
            # Every row goes left at x2; x1 = 0 rows (1, 4) to the left
            # grandchild, the others to the right one.
            w_ll = precisions[1] + precisions[4]
            w_lr = precisions[2] + precisions[3] + precisions[5] + precisions[6]
            @test t.value[1] ≈ (0.7 * w_ll + (-0.3) * w_lr) / (w_ll + w_lr) atol = 1.0e-15
            @test validate_sampler(s)
        end
    end

    # The caller's chain on a binary predictor: per row, a proposal from the
    # prior `p_i`, accepted with probability min(1, L_i(new) / L_i(old)), then
    # the accepted rows installed by `:partial` in a uniformly random order.
    # Returns the transition matrix over the states `states` (bit vectors).
    function partial_kernel(base_samplers, columns, states, prior1, lik; use_lik = true)
        n = length(prior1)
        index = Dict(s => k for (k, s) in enumerate(states))
        P = zeros(length(states), length(states))
        orders = collect(permutations_of(n))
        for (a, x) in enumerate(states)
            samplers0 = [deepcopy(s) for s in base_samplers]
            for (s, col) in zip(samplers0, columns)
                @test set_predictor!(s, Float64.(x); column = col)   # x is valid
            end
            for code in 0:(2^n - 1)
                c = [(code >> (i - 1)) & 1 for i in 1:n]
                prob = 1.0
                for i in 1:n
                    pi1 = prior1[i]
                    q(v) = v == 1 ? pi1 : 1 - pi1
                    acc(from, to) = use_lik ? min(1.0, lik(i, to) / lik(i, from)) : 1.0
                    if c[i] != x[i]
                        prob *= q(c[i]) * acc(x[i], c[i])
                    else
                        other = 1 - x[i]
                        prob *= 1 - q(other) * acc(x[i], other)
                    end
                end
                prob == 0 && continue
                for order in orders
                    ss = [deepcopy(s) for s in samplers0]
                    plan = BART._plan_predictor_update(
                        ss, Float64.(c),
                        length(ss) == 1 ? columns[1] : "x", :partial, false, length(ss) > 1
                    )
                    BART._apply_partial!(ss, plan, order)
                    result = Int.(ss[1].data.bins[:, columns[1]])
                    for (s, col) in zip(ss, columns)
                        @test Int.(s.data.bins[:, col]) == result
                    end
                    P[a, index[result]] += prob / length(orders)
                end
            end
        end
        return P
    end
    function permutations_of(n)
        n == 1 && return [[1]]
        out = Vector{Int}[]
        for p in permutations_of(n - 1), k in 0:(n - 1)
            push!(out, insert!(copy(p), k + 1, n))
        end
        return out
    end

    @testset ":partial is a sequential Metropolis-Hastings sweep (exact)" begin
        n = 4
        X = hcat([0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0])
        y = [0.4, -0.3, 0.9, 0.1]
        tree = Tree()
        l, r = grow!(tree, 1, 1, 1)
        tree.value[l] = -0.25
        tree.value[r] = 0.45
        base = one_tree_sampler(X, y, tree)
        prior1 = [0.3, 0.6, 0.5, 0.8]
        lik(i, v) = exp(-(y[i] - (v == 1 ? 0.45 : -0.25))^2 / (2 * 0.2^2))
        states = [[(code >> (i - 1)) & 1 for i in 1:n] for code in 0:(2^n - 1)]
        valid = filter(x -> 0 < sum(x) < n, states)
        target = [
            prod(
                x[i] == 1 ? prior1[i] * lik(i, 1) : (1 - prior1[i]) * lik(i, 0)
                    for i in 1:n
            ) for x in valid
        ]
        target ./= sum(target)
        P = partial_kernel([base], [1], valid, prior1, lik)
        @test all(sum(P; dims = 2) .≈ 1)
        @test maximum(abs.(target' * P .- target')) < 1.0e-13
        balance = [
            target[a] * P[a, b] - target[b] * P[b, a]
                for a in eachindex(valid), b in eachindex(valid)
        ]
        @test maximum(abs, balance) < 1.0e-13
        # Negative control: a caller that ignores the likelihood has another
        # stationary law.
        P0 = partial_kernel([base], [1], valid, prior1, lik; use_lik = false)
        @test maximum(abs.(target' * P0 .- target')) > 1.0e-3
    end

    @testset "joint :partial over two samplers is exact too" begin
        n = 4
        x = [0.0, 1.0, 0.0, 1.0]
        z = [0.0, 0.0, 1.0, 1.0]
        ya = [0.4, -0.3, 0.9, 0.1]
        yb = [-0.2, 0.6, 0.3, -0.5]
        # Sampler A: x is column 1, one split on it. Sampler B: x is column 2
        # (after z), split on z, then x on the left.
        tree_a = Tree()
        la, ra = grow!(tree_a, 1, 1, 1)
        tree_a.value[la], tree_a.value[ra] = -0.2, 0.3
        tree_b = Tree()
        lb, rb = grow!(tree_b, 1, 1, 1)
        llb, lrb = grow!(tree_b, lb, 2, 1)
        tree_b.value[llb], tree_b.value[lrb], tree_b.value[rb] = 0.5, -0.4, 0.1
        A = BARTSampler(
            hcat(x, z), ya; ntrees = 1, seed = 1, sigest = 0.5,
            feature_names = ["x", "w"], constraint_policy = :globally_conditioned_prior
        )
        BART._set_initial_trees!(A, [tree_a])
        B = BARTSampler(
            hcat(z, x), yb; ntrees = 1, seed = 2, sigest = 0.5,
            feature_names = ["z", "x"], constraint_policy = :globally_conditioned_prior
        )
        BART._set_initial_trees!(B, [tree_b])
        prior1 = [0.4, 0.5, 0.7, 0.2]
        fa(v) = v == 1 ? 0.3 : -0.2
        fb(i, v) = z[i] == 1 ? 0.1 : (v == 1 ? -0.4 : 0.5)
        lik(i, v) = exp(-(ya[i] - fa(v))^2 / 0.08) * exp(-(yb[i] - fb(i, v))^2 / 0.08)
        states = [[(code >> (i - 1)) & 1 for i in 1:n] for code in 0:(2^n - 1)]
        # Valid in A: both values present; in B: both values among z = 0 rows.
        valid = filter(s -> 0 < sum(s) < n && s[1] != s[2], states)
        target = [
            prod(
                s[i] == 1 ? prior1[i] * lik(i, 1) : (1 - prior1[i]) * lik(i, 0)
                    for i in 1:n
            ) for s in valid
        ]
        target ./= sum(target)
        P = partial_kernel([A, B], [1, 2], valid, prior1, lik)
        @test all(sum(P; dims = 2) .≈ 1)
        @test maximum(abs.(target' * P .- target')) < 1.0e-13
        balance = [
            target[a] * P[a, b] - target[b] * P[b, a]
                for a in eachindex(valid), b in eachindex(valid)
        ]
        @test maximum(abs, balance) < 1.0e-13
    end

    @testset ":partial guard, order and reproducibility" begin
        X = hcat([0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0])
        y = [0.1, 0.2, 0.3, 0.4]
        tree = Tree()
        grow!(tree, 1, 1, 1)
        base = one_tree_sampler(X, y, tree)
        # Row 1 is the only row of the left leaf: it can leave only after row
        # 2 has moved in, so it is installed exactly when row 2 comes first.
        x_new = [1.0, 0.0, 1.0, 1.0]
        for order in permutations_of(4)
            s = deepcopy(base)
            plan = BART._plan_predictor_update([s], x_new, 1, :partial, false, false)
            installed = BART._apply_partial!([s], plan, order)
            first2 = findfirst(==(2), order) < findfirst(==(1), order)
            @test installed == [first2, true, true, true]
            @test s.data.bins[:, 1] == UInt8.(first2 ? x_new : [0.0, 0.0, 1.0, 1.0])
            @test tree_key(s.trees[1].tree) == tree_key(tree)
            @test validate_sampler(s)
        end
        # The order is uniform: P(row 1 installed) = 1/2.
        N = 4000
        hits = 0
        for k in 1:N
            s = deepcopy(base)
            copy!(s.rng, Xoshiro(k))
            hits += set_predictor!(s, x_new; column = 1, mode = :partial)[1]
        end
        @test abs(hits - N / 2) < 5 * sqrt(N / 4)
        # It comes from the sampler's own stream: equal streams, equal results.
        a, b = deepcopy(base), deepcopy(base)
        @test set_predictor!(a, x_new; column = 1, mode = :partial) ==
            set_predictor!(b, x_new; column = 1, mode = :partial)
        @test a.rng == b.rng && a.rng != base.rng
        # min_leaf_n = 2: a row may not leave a leaf of two rows.
        s2 = one_tree_sampler(
            hcat([0.0, 0.0, 1.0, 1.0, 1.0], zeros(5)),
            collect(1.0:5.0), tree; min_leaf_n = 2
        )
        installed = set_predictor!(s2, [1.0, 1.0, 1.0, 1.0, 0.0]; column = 1, mode = :partial)
        @test count(==(0x00), s2.data.bins[:, 1]) >= 2
        @test !(installed[1] && installed[2])
        @test validate_sampler(s2)
    end

    @testset "a live sampler: modes, atomicity and refusals" begin
        X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20), collect(1.0:40.0) ./ 7)
        y = sin.(3 .* X[:, 1]) .+ 0.3 .* X[:, 2]
        base = sample!(BARTSampler(X, y; ntrees = 8, seed = 3), 30)
        # A no-op update leaves the chain bit for bit.
        a, b = deepcopy(base), deepcopy(base)
        @test set_predictor!(a, X[:, 1]; column = 1)
        @test set_predictor!(a, X; column = nothing)
        sample!(a, 5)
        sample!(b, 5)
        @test a.residual == b.residual && a.sigma2 == b.sigma2
        # Rejection leaves everything as it was.
        s = deepcopy(base)
        before = snapshot(s)
        @test set_predictor!(s, fill(0.5, 40); column = "x1") == false
        @test same(snapshot(s), before)
        # Errors leave everything as it was too: a missing value in the
        # second column, a constant column for a grid rebuild, an unknown
        # name, a wrong shape.
        bad = hcat(X[:, 1] .+ 1.0e-9, X[:, 2])
        bad[3, 2] = NaN
        @test_throws ArgumentError set_predictor!(s, bad; column = [1, 2])
        @test_throws ArgumentError set_predictor!(
            s, Union{Missing, Float64}[missing; X[2:end, 1]];
            column = 1
        )
        @test_throws ArgumentError set_predictor!(s, X[:, 1]; column = "nope")
        @test_throws ArgumentError set_predictor!(s, X[1:10, 1]; column = 1)
        @test_throws ArgumentError set_predictor!(s, X[:, 1:2]; column = 1)
        @test_throws ArgumentError set_predictor!(s, X[:, 1]; column = 4)
        @test_throws ArgumentError set_predictor!(s, X[:, 1]; column = 1, mode = :full)
        @test_throws ArgumentError set_predictor!(s, X[:, 1:2]; column = [1, 2], mode = :partial)
        @test_throws ArgumentError set_predictor!(
            s, X[:, 1]; column = 1, mode = :partial,
            update_cutpoints = true
        )
        @test_throws ArgumentError set_predictor!([s, s], X[:, 1]; column = 1)
        @test_throws BART.NotImplementedError set_predictor!(
            s, X[:, 1]; column = 1,
            update_cutpoints = true
        )
        @test same(snapshot(s), before)
        # Several samplers: one decision for all.
        t = deepcopy(base)
        u = sample!(BARTSampler(X, y; ntrees = 8, seed = 4), 30)
        sb, ub = snapshot(t), snapshot(u)
        @test set_predictor!([t, u], fill(0.5, 40); column = 1) == false
        @test same(snapshot(t), sb) && same(snapshot(u), ub)
        installed = set_predictor!([t, u], fill(0.5, 40); column = "x1", mode = :partial)
        @test t.data.bins[installed, 1] == u.data.bins[installed, 1]
        @test validate_sampler(t) && validate_sampler(u)
        # Force, then sample: a valid chain.
        f = deepcopy(base)
        @test set_predictor!(f, fill(0.5, 40); column = 1, mode = :force)
        @test all(
            t -> !any(v -> v == 1, t.tree.variable[t.tree.used .& (t.tree.left .!= 0)]),
            f.trees
        )
        sample!(f, 10)
        @test validate_sampler(f)
        @test_throws ArgumentError set_predictor!(1.0, X[:, 1]; column = 1)
    end

    @testset "update_cutpoints rebuilds a uniform grid with its count" begin
        X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20))
        y = sin.(3 .* X[:, 1])
        base = sample!(BARTSampler(X, y; ntrees = 6, seed = 2, cutpoints = UniformGrid(10)), 30)
        s = deepcopy(base)
        members = leaf_membership(s)
        K = length(s.data.cutpoints[1])
        @test set_predictor!(s, 10 .* X[:, 1]; column = 1, update_cutpoints = true)
        lo, hi = 0.0, 19.5
        @test s.data.cutpoints[1] == [lo + k * ((hi - lo) / (K + 1)) for k in 1:K]
        @test s.data.cutpoints[1] ≈ 10 .* base.data.cutpoints[1]
        # An increasing affine change keeps every partition.
        @test leaf_membership(s) == members
        @test s.data.cutpoints_sha256 != base.data.cutpoints_sha256
        @test validate_sampler(s)
        before = snapshot(s)
        @test_throws ArgumentError set_predictor!(
            s, hcat(X[:, 1], fill(1.0, 40));
            column = [1, 2], update_cutpoints = true
        )
        @test same(snapshot(s), before)
        # A decreasing change mirrors the routing; it may be refused or forced.
        f = deepcopy(base)
        @test set_predictor!(f, -X[:, 1]; column = 1, update_cutpoints = true, mode = :force)
        sample!(f, 5)
        @test validate_sampler(f)
    end

    @testset "set_response! and set_offset! with update_scale" begin
        X = reshape(collect(0.0:0.05:1.95), 40, 1)
        y = sin.(3 .* vec(X))
        s = sample!(BARTSampler(X, y; ntrees = 5, seed = 1), 20)
        old = s.data.transform
        f = predict(s, X)
        sigma_original = sqrt(s.sigma2) * old.scale
        lambda_original = s.model.lambda * old.scale^2
        y2 = 2 .* y .+ 5
        set_response!(s, y2; update_scale = true)
        new = s.data.transform
        @test new.scale ≈ 2 * old.scale && new.offset ≈ 2 * old.offset + 5
        # The function in original units is mapped affinely.
        @test predict(s, X) ≈ new.offset .+ (new.scale / old.scale) .* (f .- old.offset) atol = 1.0e-12
        @test sqrt(s.sigma2) * new.scale ≈ sigma_original rtol = 1.0e-14
        @test s.model.lambda * new.scale^2 ≈ lambda_original rtol = 1.0e-14
        @test s.model.response_scale == new.scale
        @test s.target ≈ transform_response.(Ref(new), y2)
        sample!(s, 5)
        @test validate_sampler(s)
        # Offsets: without update_scale the fit at a zero offset is unchanged;
        # a number is used for every row.
        s2 = sample!(BARTSampler(X, y; ntrees = 5, seed = 1), 20)
        before = predict(s2, X)
        set_offset!(s2, 1.0)
        @test s2.offsets == fill(1.0, 40) && predict(s2, X) == before
        set_offset!(s2, 3 .* vec(X); update_scale = true)
        @test s2.data.transform.scale != old.scale
        sample!(s2, 3)
        @test validate_sampler(s2)
        # Refusals.
        p = BARTSampler(X, Float64.(vec(X) .> 1); outcome = ProbitOutcome(), ntrees = 5, seed = 1)
        @test_throws ArgumentError set_response!(p, Float64.(vec(X) .< 1); update_scale = true)
        supplied = BARTSampler(
            X, y; ntrees = 5, seed = 1, k = 2.0,
            response_transform = ResponseTransform(0.0, 2.0)
        )
        @test_throws BART.NotImplementedError set_response!(supplied, y; update_scale = true)
        @test_throws ArgumentError set_response!(s, y; update_scale = 1)
    end
end
