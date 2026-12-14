# M9, "Multivariate and mixed outcomes": the fixed-depth model with vector
# leaves ported from bartz 0.14.0 (src/fixeddepth_mv.jl). Against references
# written here with dense linear algebra (LinearAlgebra's Cholesky and
# inverse, never the package's kernels):
#
# - the stabilized Cholesky factor, the leaf terms (mean factor, posterior
#   precision log-determinant), the conditional leaf draw given its normal
#   variates, and the log integrated-likelihood ratio, against the Gaussian
#   marginal density of the stacked residuals of the rows (1e-11);
# - the Wishart draw from its Bartlett factor (1e-11), and Wishart moments
#   by simulation;
# - the default priors (bartz's interface rules), by hand;
# - the chain against exact posteriors of small problems with the precisions
#   fixed (every tree structure enumerated, the leaves integrated in closed
#   form): structure probabilities and the first two moments of the
#   regression function of each component at probes;
# - the chain with the error and leaf precisions sampled and with binary
#   components, by Geweke's joint-distribution test: alternating a sweep with
#   a draw of the data from the model leaves the prior invariant, so the
#   structure probabilities, the moments of the regression function and the
#   precision means must equal their prior values;
# - masked (missing) response entries (bartz's `missing`): the leaf terms and
#   the likelihood ratio against the Gaussian marginal of the observed
#   entries, the defaults from the observed entries by hand, the chain
#   against exact posteriors of the observed entries and Geweke tests with
#   masks of rows and of entries;
# - posterior predictive draws: their moments against the draws of the
#   regression function and of the error covariance.
#
# Chains: batch means of sampler_test_support.jl, 5 standard errors, with a
# separate bound on each standard error. Seeds are fixed and were not
# selected.

using LinearAlgebra: cholesky, Symmetric, Diagonal, logdet, inv, tr, kron, diag
using StableRNGs: StableRNG

const MV_Z = 5.0

mvfd_rand_spd(rng, K; ridge = 0.5) = let A = randn(rng, K, K)
    Matrix(Symmetric(A * A' + ridge * Diagonal(ones(K))))
end

# log N(vec(R); 0, I_n ⊗ P⁻¹ + J_n ⊗ Λ⁻¹) for the K x n residuals `R` of one
# leaf (columns are rows of the data).
function mvfd_leaf_logmarginal(R::Matrix{Float64}, P, Lambda)
    K, n = size(R)
    n == 0 && return 0.0
    C = kron(Matrix(Diagonal(ones(n))), inv(P)) + kron(ones(n, n), inv(Lambda))
    v = vec(R)
    F = cholesky(Symmetric(C))
    return -0.5 * (length(v) * log(2pi) + logdet(F) + v' * (F \ v))
end

# Leaf memberships of rows `x` (one predictor) under a reference tree (nested
# tuples `(v, k, left, right)`), as a vector of leaf numbers in depth-first
# order, with the number of leaves.
function mvfd_memberships(tree, cuts, x::AbstractVector)
    out = zeros(Int, length(x))
    nleaves = Ref(0)
    function walk(subtree, rows)
        if subtree === nothing
            nleaves[] += 1
            out[rows] .= nleaves[]
            return
        end
        v, k, left, right = subtree
        walk(left, [i for i in rows if x[i] <= cuts[v][k]])
        return walk(right, [i for i in rows if x[i] > cuts[v][k]])
    end
    walk(tree, collect(eachindex(x)))
    return out, nleaves[]
end

function mvfd_key(tree, ninternal)
    key = zeros(Int32, 2 * ninternal)
    function walk(subtree, node)
        subtree === nothing && return
        v, k, left, right = subtree
        key[node] = k
        key[ninternal + node] = v
        walk(left, 2node)
        return walk(right, 2node + 1)
    end
    walk(tree, 1)
    return key
end

function mvfd_sampler_key!(key, s, t)
    ninternal = size(s.cut, 1)
    for node in 1:ninternal
        c = s.cut[node, t]
        key[node] = c
        key[ninternal + node] = c == 0 ? 0 : s.var[node, t]
    end
    return key
end

# Exact posterior of a problem with one predictor and fixed precisions: over
# joint structures of `m` trees (each from the enumerated support), the
# posterior probability and the posterior mean and second moment of every
# component of the regression function (forest only) at the probes. The
# leaves are integrated in closed form: vec of the K x n targets (rows major)
# is Gaussian with covariance I_n ⊗ Σe + Σ_t (B_t B_t') ⊗ Σμ.
function mvfd_exact(
        trees, masses, cuts, x, probes, R::Matrix{Float64}, P, Lambda, m;
        observed = trues(size(R))
    )
    K, n = size(R)
    Se, Smu = inv(P), inv(Lambda)
    nq = length(probes)
    # Masked entries are marginalized out: the observed entries of vec(R).
    obs = findall(vec(observed))
    v = vec(R)[obs]
    states = vec(collect(Iterators.product(ntuple(_ -> eachindex(trees), m)...)))
    logpost = Float64[]
    means = Vector{Matrix{Float64}}()
    seconds = Vector{Matrix{Float64}}()
    for state in states
        C = kron(Matrix(Diagonal(ones(n))), Se)
        CfY = zeros(nq * K, n * K)
        Cff = zeros(nq * K, nq * K)
        logprior = 0.0
        for t in 1:m
            tree = trees[state[t]]
            logprior += log(masses[state[t]])
            rows, L = mvfd_memberships(tree, cuts, x)
            prows, _ = mvfd_memberships(tree, cuts, probes)
            B = [rows[i] == l ? 1.0 : 0.0 for i in 1:n, l in 1:L]
            Cq = [prows[q] == l ? 1.0 : 0.0 for q in 1:nq, l in 1:L]
            C += kron(B * B', Smu)
            CfY += kron(Cq * B', Smu)
            Cff += kron(Cq * Cq', Smu)
        end
        C = C[obs, obs]
        CfY = CfY[:, obs]
        F = cholesky(Symmetric(C))
        push!(logpost, logprior - 0.5 * (logdet(F) + v' * (F \ v)))
        mean_f = CfY * (F \ v)
        var_f = diag(Cff - CfY * (F \ Matrix(CfY')))
        push!(means, reshape(mean_f, K, nq))
        push!(seconds, reshape(var_f .+ mean_f .^ 2, K, nq))
    end
    w = exp.(logpost .- maximum(logpost))
    w ./= sum(w)
    return (
        states = states, probabilities = w, mean = sum(w .* means),
        second = sum(w .* seconds),
    )
end

function mvfd_forest_at(s, probe_bins, q)
    K = size(s.leaf, 1)
    ninternal = size(s.cut, 1)
    f = zeros(K)
    for t in axes(s.cut, 2)
        node = 1
        while node <= ninternal && s.cut[node, t] != 0
            node = 2node + (probe_bins[q, s.var[node, t]] >= s.cut[node, t])
        end
        for j in 1:K
            f[j] += s.leaf[j, node, t]
        end
    end
    return f
end

# Batch means of the joint-structure indicators and of f, f² and the cross
# moment f₁f₂ at the probes; `before_sweep!(s)` runs before every sweep (the
# Geweke data draw), `extra(s)` adds columns.
function mvfd_batches(
        s, tree_index, nstates, probe_bins; batches, batch_length,
        before_sweep! = s -> nothing, extra = s -> Float64[]
    )
    m = size(s.cut, 2)
    K = size(s.leaf, 1)
    nq = size(probe_bins, 1)
    ninternal = size(s.cut, 1)
    ntrees_enumerated = length(tree_index)
    nextra = length(extra(s))
    columns = nstates + nq * (2K + 1) + nextra
    out = zeros(batches, columns)
    key = zeros(Int32, 2 * ninternal)
    for b in 1:batches, _ in 1:batch_length
        before_sweep!(s)
        sample!(s, 1)
        state = 0
        for t in m:-1:1
            state = state * ntrees_enumerated + (tree_index[mvfd_sampler_key!(key, s, t)] - 1)
        end
        out[b, state + 1] += 1
        col = nstates
        for q in 1:nq
            f = mvfd_forest_at(s, probe_bins, q)
            for j in 1:K
                out[b, col + j] += f[j]
                out[b, col + K + j] += f[j]^2
            end
            out[b, col + 2K + 1] += f[1] * f[2]
            col += 2K + 1
        end
        out[b, (col + 1):end] .+= extra(s)
    end
    out ./= batch_length
    return out
end

function mvfd_check_batches(batch_means, targets, scales; label = "")
    estimate, mcse = m3_batch_summary(batch_means)
    worst = 0.0
    for j in eachindex(targets)
        @test mcse[j] < 0.05 * scales[j]
        if mcse[j] == 0
            @test abs(estimate[j] - targets[j]) < 1.0e-3
            continue
        end
        z = abs(estimate[j] - targets[j]) / mcse[j]
        worst = max(worst, z)
        z <= MV_Z || println(
            stderr, "  multivariate $label: column $j estimate ",
            estimate[j], " target ", targets[j], " mcse ", mcse[j]
        )
        @test z <= MV_Z
    end
    return worst
end

# Structures in the sampler's state order (tree 1 fastest).
function mvfd_support(X, cuts, alpha, beta, max_depth)
    grid = GridTreeReference.Support(
        Matrix{Float64}(X), cuts, alpha, beta, max_depth, 1,
        ones(size(X, 2)), false, 0, 1.0
    )
    enumerated = GridTreeReference.enumerate_trees(grid)
    return first.(enumerated), last.(enumerated)
end

function mvfd_index(trees, ninternal)
    return Dict(mvfd_key(tree, ninternal) => i for (i, tree) in enumerate(trees))
end

function mvfd_state_probabilities(states, probabilities, ntrees_enumerated)
    out = zeros(ntrees_enumerated^length(first(states)))
    for (state, p) in zip(states, probabilities)
        index = 0
        for t in length(state):-1:1
            index = index * ntrees_enumerated + (state[t] - 1)
        end
        out[index + 1] += p
    end
    return out
end

@testset "Fixed-depth model with vector leaves (M9)" begin
    @testset "Cholesky factor, leaf terms and draws against dense algebra" begin
        rng = StableRNG(2026)
        for K in (1, 2, 3, 5), _ in 1:20
            M = mvfd_rand_spd(rng, K)
            # Components on very different scales exercise the scaling.
            D = Diagonal(exp.(4 .* randn(rng, K)))
            M = Matrix(Symmetric(D * M * D))
            L = zeros(K, K)
            work = zeros(3K + 2K * K)
            BART._mv_chol_gersh!(L, M, work)
            @test L ≈ cholesky(Symmetric(M)).L rtol = 1.0e-11
            @test BART._mv_logdet_from_chol(L) ≈ logdet(cholesky(Symmetric(M))) rtol = 1.0e-11 atol = 1.0e-11
            P = mvfd_rand_spd(rng, K)
            Lambda = mvfd_rand_spd(rng, K) .* 10
            n = rand(rng, 0:40)
            mf = zeros(K, K)
            Lp = zeros(K, K)
            scratch = BART._MVScratch{Float64}(K)
            ld = BART._mv_leaf_terms!(mf, Lp, n, P, Lambda, scratch)
            A = Lambda + n * P
            @test ld ≈ logdet(cholesky(Symmetric(A))) rtol = 1.0e-11 atol = 1.0e-11
            @test mf ≈ P * inv(A) rtol = 1.0e-11
            s = randn(rng, K) .* 3
            z = randn(rng, K)
            leaf = zeros(K)
            BART._mv_leaf_value!(leaf, mf, Lp, s, copy(z))
            @test leaf ≈ A \ (P * s) + cholesky(Symmetric(A)).U \ z rtol = 1.0e-11
        end
        # A singular matrix takes the shifted factor and stays finite.
        M = [1.0 1.0; 1.0 1.0]
        L = zeros(2, 2)
        BART._mv_chol_gersh!(L, M, zeros(14))
        @test all(isfinite, L)
        @test L * L' ≈ M atol = 1.0e-6
    end

    @testset "log likelihood ratio against the Gaussian marginal of the rows" begin
        rng = StableRNG(7)
        worst = 0.0
        for K in (1, 2, 3), _ in 1:40
            P = mvfd_rand_spd(rng, K)
            Lambda = mvfd_rand_spd(rng, K) .* 5
            nl, nr = rand(rng, 0:12), rand(rng, 0:12)
            R = randn(rng, K, nl + nr) .+ randn(rng, K)
            Rl, Rr = R[:, 1:nl], R[:, (nl + 1):end]
            expected = mvfd_leaf_logmarginal(Rl, P, Lambda) +
                mvfd_leaf_logmarginal(Rr, P, Lambda) -
                mvfd_leaf_logmarginal(R, P, Lambda)
            # The quadratic terms of the rows within each leaf cancel: the
            # package's ratio depends on the sums only.
            sl, sr = vec(sum(Rl; dims = 2)), vec(sum(Rr; dims = 2))
            mfs = [zeros(K, K) for _ in 1:3]
            scratch = BART._MVScratch{Float64}(K)
            lds = ntuple(
                q -> BART._mv_leaf_terms!(
                    mfs[q], zeros(K, K), (nl, nr, nl + nr)[q], P,
                    Lambda, scratch
                ), 3
            )
            Ll = zeros(K, K)
            BART._mv_chol_gersh!(Ll, Lambda, zeros(3K + 2K * K))
            value = BART._mv_log_likelihood_ratio(
                (sl, sr, sl + sr), lds, Tuple(mfs), P,
                BART._mv_logdet_from_chol(Ll)
            )
            @test value ≈ expected rtol = 1.0e-11 atol = 1.0e-11
            worst = max(worst, abs(value - expected) / max(abs(expected), 1))
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  multivariate likelihood ratio: worst relative error ", worst)
    end

    @testset "Wishart draws" begin
        rng = StableRNG(11)
        for K in (1, 2, 4)
            S = mvfd_rand_spd(rng, K)
            A = zeros(K, K)
            for j in 1:K, i in j:K
                A[i, j] = i == j ? sqrt(2 + rand(rng) * 5) : randn(rng)
            end
            W = zeros(K, K)
            BART._mv_wishart_from_bartlett!(W, copy(A), S, zeros(K, K), zeros(3K + 2K * K))
            Linv = inv(cholesky(Symmetric(S)).L)
            @test W ≈ Linv' * A * A' * Linv rtol = 1.0e-11
        end
        # Moments: E W = df S⁻¹, Var W_ij = df (Σ_ij² + Σ_ii Σ_jj), Σ = S⁻¹.
        K = 3
        S = mvfd_rand_spd(StableRNG(3), K)
        Sigma = inv(S)
        df = 7.3
        draws = [BART._mv_rand_wishart(rng, df, S) for _ in 1:40_000]
        for i in 1:K, j in i:K
            x = [W[i, j] for W in draws]
            mom = m3_moments(x)
            @test abs(mom.mean - df * Sigma[i, j]) <= 4.5 * mom.mean_se
            @test abs(mom.variance - df * (Sigma[i, j]^2 + Sigma[i, i] * Sigma[j, j])) <=
                4.5 * mom.variance_se
            @test mom.mean_se < 0.02 * df * sqrt(Sigma[i, i] * Sigma[j, j])
        end
    end

    @testset "default priors (bartz's interface rules)" begin
        rng = StableRNG(5)
        n = 30
        X = rand(rng, n, 2)
        Y = hcat(3 .* randn(rng, n) .+ 1, Float64.(rand(rng, n) .< 0.3), randn(rng, n))
        s = MultivariateSampler(
            X, Y; outcome_types = [
                :continuous, :binary,
                :continuous,
            ], ntrees = 20, max_depth = 3, seed = 1
        )
        pr = s.priors
        prop = clamp(sum(Y[:, 2]) / n, 1 / (n + 1), n / (n + 1))
        @test pr.offset ≈ [sum(Y[:, 1]) / n, BART._normal_quantile(prop), sum(Y[:, 3]) / n]
        tau = [
            (maximum(Y[:, 1]) - minimum(Y[:, 1])) / 2, 3.0,
            (maximum(Y[:, 3]) - minimum(Y[:, 3])) / 2,
        ]
        @test pr.leaf_precision ≈ Diagonal(1 ./ (tau ./ (2 * sqrt(20))) .^ 2)
        @test pr.leaf_df === nothing
        v = [sum(abs2, Y[:, j] .- sum(Y[:, j]) / n) / n for j in 1:3]
        @test pr.error_mode === :diagonal
        @test pr.error_rate ≈ Diagonal([3v[1], 0.0, 3v[3]])
        @test pr.error_precision ≈ Diagonal([1 / v[1], 1.0, 1 / v[3]])
        @test pr.error_df == 3.0 + 2 && pr.error_marginal_df == 3.0
        @test s.target[2, :] == fill(pr.offset[2], n)
        c = MultivariateSampler(
            X, Y[:, [1, 3]]; ntrees = 20, sigma_mu_df = 4.0,
            sigma_scale = [1.0, 2.0], seed = 1
        ).priors
        @test c.error_mode === :dense
        @test c.error_rate ≈ Diagonal([3.0, 12.0])
        @test c.leaf_df == 5.0
        @test c.leaf_rate ≈ Diagonal(4.0 .* (tau[[1, 3]] ./ (2 * sqrt(20))) .^ 2)
        b = MultivariateSampler(
            X, Y[:, [2, 2]]; outcome_types = :binary, ntrees = 5,
            seed = 1
        )
        @test b.priors.error_mode === :fixed && b.error_precision == Diagonal(ones(2))
        @test !b.sample_error_precision
        # Errors.
        @test_throws ArgumentError MultivariateSampler(X, Y; outcome_types = :binary)
        @test_throws ArgumentError MultivariateSampler(X, Y; outcome_types = [:continuous])
        @test_throws ArgumentError MultivariateSampler(X, Y; outcome_types = :count)
        @test_throws ArgumentError MultivariateSampler(
            X, Y[:, 2:2];
            outcome_types = :binary, sigma_init = 1.0
        )
        @test_throws ArgumentError MultivariateSampler(
            X, Y[:, [1, 3]];
            leaf_precision = [1.0 0.0; 0.0 1.0], sigma_mu_df = 3.0
        )
        @test_throws ArgumentError MultivariateSampler(
            X, Y[:, [1, 3]];
            error_precision = [1.0 2.0; 2.0 1.0]
        )
        @test_throws ArgumentError MultivariateSampler(
            X, Y; outcome_types =
                [:continuous, :binary, :continuous], error_precision = [1.0 0.1 0; 0.1 1 0; 0 0 1]
        )
        @test_throws ArgumentError MultivariateSampler(X, vec(Y[:, 1]))
        @test_throws ArgumentError bart_multivariate(X, Y[:, [1, 3]]; chain = 2)
        @test_throws ArgumentError predict(
            bart_multivariate(
                X, Y[:, [1, 3]]; ntrees = 2,
                max_depth = 1, nburn = 0, nsave = 1, seed = 1
            ), X; scale = :probability
        )
    end

    @testset "the chain against exact posteriors (precisions fixed)" begin
        x = [0.05, 0.2, 0.35, 0.5, 0.7, 0.9]
        X = reshape(x, :, 1)
        # A weak signal: every structure has posterior mass above 0.0016 (the
        # root alone 0.37 and 0.17), so the chain moves between root rules. A
        # first version with a strong step gave the root 5e-5 and mixed too
        # slowly for the batch means (a 5-million-sweep chain agreed with the
        # exact values, worst |z| 2.2).
        R = [-0.5 -0.3 0.1 0.4 0.6 0.2; 0.3 0.4 -0.1 -0.2 -0.3 -0.5]
        Y = permutedims(R)
        P = inv([0.6 0.2; 0.2 0.5])
        Lambda = inv([0.5 -0.2; -0.2 0.4])
        probes = [0.1, 0.6, 0.95]
        worst = 0.0
        # Masks (bartz's `missing`): an entry mask needs a diagonal error
        # precision; a row mask keeps the dense one. The masked values of Y are
        # NaN, which the chain must never read.
        entry_mask = falses(6, 2)
        entry_mask[2, 1] = entry_mask[5, 2] = entry_mask[6, 1] = true
        row_mask = [false, false, true, false, false, false]
        Pdiag = Matrix(Diagonal(diag(P)))
        for (name, m, D, mask, Pm) in (
                ("one tree, max_depth = 2", 1, 2, nothing, P),
                ("two trees, max_depth = 1", 2, 1, nothing, P),
                ("one tree, max_depth = 2, entries masked", 1, 2, entry_mask, Pdiag),
                ("two trees, max_depth = 1, a row masked", 2, 1, row_mask, P),
            )
            @testset "$name" begin
                observed = mask === nothing ? trues(2, 6) :
                    mask isa AbstractVector ? permutedims(hcat(.!mask, .!mask)) :
                    permutedims(.!mask)
                Y = permutedims(R)
                mask === nothing || (Y[permutedims(.!observed)] .= NaN)
                options = (;
                    ntrees = m, max_depth = D, alpha = 0.6, beta = 1.0,
                    offset = 0.0, leaf_precision = Lambda, error_precision = Pm,
                    sample_error_precision = false, missing = mask,
                )
                s0 = MultivariateSampler(X, Y; seed = 0, options...)
                cuts = deepcopy(s0.data.cutpoints)
                trees, masses = mvfd_support(X, cuts, 0.6, 1.0, D)
                exact = mvfd_exact(
                    trees, masses, cuts, x, probes, R, Pm, Lambda, m;
                    observed = observed
                )
                stateprob = mvfd_state_probabilities(
                    exact.states, exact.probabilities,
                    length(trees)
                )
                targets = copy(stateprob)
                scales = fill(0.2, length(stateprob))
                for q in eachindex(probes)
                    append!(targets, exact.mean[:, q])
                    append!(targets, exact.second[:, q])
                    # E f₁f₂ is not part of the reference; checked by the
                    # Geweke tests. Its column gets its own estimate.
                    push!(targets, NaN)
                    append!(scales, fill(1.0, 2 * 2 + 1))
                end
                probe_bins = bin_predictors(s0.data, reshape(probes, :, 1))
                index = mvfd_index(trees, size(s0.cut, 1))
                for seed in 1:2
                    s = MultivariateSampler(X, Y; seed = seed, options...)
                    sample!(s, 1_000)
                    batches = mvfd_batches(
                        s, index, length(stateprob), probe_bins;
                        batches = 50, batch_length = 4_000
                    )
                    @test BART._mv_check(s) < 1.0e-12
                    keep = findall(!isnan, targets)
                    worst = max(
                        worst, mvfd_check_batches(
                            batches[:, keep], targets[keep],
                            scales[keep]; label = name
                        )
                    )
                end
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  multivariate exact posteriors: worst |z| = ", worst)
    end

    @testset "Geweke joint-distribution tests (precisions sampled, binary components)" begin
        x = [0.05, 0.2, 0.35, 0.5, 0.7, 0.9]
        X = reshape(x, :, 1)
        probes = [0.1, 0.6]
        cases = (
            (
                name = "continuous, Wishart error and leaf precisions, two stumps",
                kinds = [:continuous, :continuous], m = 2, D = 1, sigma_mu_df = 9.0,
            ),
            (
                name = "continuous + binary, diagonal error precision, Wishart leaves",
                kinds = [:continuous, :binary], m = 1, D = 2, sigma_mu_df = 9.0,
            ),
            (
                name = "binary + binary, fixed leaf precision",
                kinds = [:binary, :binary], m = 1, D = 2, sigma_mu_df = nothing,
            ),
            (
                name = "continuous, a row masked, Wishart error and leaf precisions",
                kinds = [:continuous, :continuous], m = 2, D = 1, sigma_mu_df = 9.0,
                missing = [false, false, false, true, false, false],
            ),
            (
                name = "continuous + binary, entries masked, Wishart leaves",
                kinds = [:continuous, :binary], m = 1, D = 2, sigma_mu_df = 9.0,
                missing = Bool[0 0; 1 0; 0 1; 0 0; 0 1; 1 0],
            ),
        )
        worst = 0.0
        for case in cases
            @testset "$(case.name)" begin
                K = 2
                Y0 = hcat([0.0, 1, 0, 1, 1, 0], [1.0, 0, 0, 1, 0, 1])
                continuous = case.kinds .=== :continuous
                options = (;
                    outcome_types = case.kinds, ntrees = case.m, max_depth = case.D,
                    alpha = 0.6, beta = 1.0, offset = [0.3, -0.2], tau_num = [1.0, 1.5],
                    k = 1.0, sigma_mu_df = case.sigma_mu_df,
                    missing = get(case, :missing, nothing),
                )
                observed = s -> s.mask_mode === :none ? trues(K, size(s.y, 2)) : s.observed
                if any(continuous)
                    options = (; options..., sigma_scale = [0.8, 1.2], sigma_df = 4.0)
                end
                s0 = MultivariateSampler(X, Y0; seed = 0, options...)
                pr = s0.priors
                cuts = deepcopy(s0.data.cutpoints)
                trees, masses = mvfd_support(X, cuts, 0.6, 1.0, case.D)
                ntrees_enumerated = length(trees)
                single = masses ./ sum(masses)
                states = vec(collect(Iterators.product(ntuple(_ -> eachindex(trees), case.m)...)))
                stateprob = mvfd_state_probabilities(
                    states,
                    [prod(single[collect(st)]) for st in states], ntrees_enumerated
                )
                # Prior moments.
                Smu = pr.leaf_df === nothing ? inv(pr.leaf_precision) :
                    pr.leaf_rate ./ (pr.leaf_df - K - 1)
                targets = copy(stateprob)
                scales = fill(0.2, length(stateprob))
                for q in eachindex(probes)
                    append!(targets, zeros(K))
                    append!(targets, [case.m * Smu[j, j] for j in 1:K])
                    push!(targets, case.m * Smu[1, 2])
                    append!(scales, fill(sqrt(case.m * maximum(diag(Smu))), K))
                    append!(scales, fill(case.m * maximum(diag(Smu)), K + 1))
                end
                extra_targets = Float64[]
                extra_scales = Float64[]
                if pr.leaf_df !== nothing
                    EL = pr.leaf_df .* inv(pr.leaf_rate)
                    append!(extra_targets, [EL[1, 1], EL[1, 2], EL[2, 2]])
                    append!(extra_scales, fill(maximum(diag(EL)), 3))
                end
                if pr.error_mode === :dense
                    EP = pr.error_df .* inv(pr.error_rate)
                    append!(extra_targets, [EP[1, 1], EP[1, 2], EP[2, 2]])
                    append!(extra_scales, fill(maximum(diag(EP)), 3))
                elseif pr.error_mode === :diagonal
                    push!(extra_targets, pr.error_marginal_df / pr.error_rate[1, 1])
                    push!(extra_scales, extra_targets[end])
                end
                extra = function (s)
                    out = Float64[]
                    pr.leaf_df === nothing ||
                        append!(
                        out, [
                            s.leaf_precision[1, 1], s.leaf_precision[1, 2],
                            s.leaf_precision[2, 2],
                        ]
                    )
                    if pr.error_mode === :dense
                        append!(
                            out, [
                                s.error_precision[1, 1], s.error_precision[1, 2],
                                s.error_precision[2, 2],
                            ]
                        )
                    elseif pr.error_mode === :diagonal
                        push!(out, s.error_precision[1, 1])
                    end
                    return out
                end
                index = mvfd_index(trees, size(s0.cut, 1))
                probe_bins = bin_predictors(s0.data, reshape(probes, :, 1))
                for seed in 1:2
                    s = MultivariateSampler(X, Y0; seed = seed, options...)
                    data_rng = StableRNG(100 + seed)
                    draw_data! = function (s)
                        forest = s.target .- s.residual      # offset + forest
                        Pm = Float64.(s.error_precision)
                        e = cholesky(Symmetric(Pm)).U \ randn(data_rng, K, size(forest, 2))
                        target = forest .+ e
                        obs = observed(s)
                        for j in 1:K, i in axes(target, 2)
                            # A masked entry is not part of the model's data.
                            obs[j, i] || continue
                            s.target[j, i] = target[j, i]
                            s.y[j, i] = continuous[j] ? target[j, i] :
                                (target[j, i] > 0 ? 1.0 : 0.0)
                        end
                        BART._mv_refresh!(s)
                        return nothing
                    end
                    for _ in 1:2_000
                        draw_data!(s)
                        sample!(s, 1)
                    end
                    batches = mvfd_batches(
                        s, index, length(stateprob), probe_bins;
                        batches = 50, batch_length = 4_000, before_sweep! = draw_data!,
                        extra = extra
                    )
                    @test BART._mv_check(s) < 1.0e-10
                    worst = max(
                        worst, mvfd_check_batches(
                            batches,
                            vcat(targets, extra_targets), vcat(scales, extra_scales);
                            label = case.name
                        )
                    )
                end
            end
        end
        REFERENCE_MODE.progress &&
            println(stderr, "  multivariate Geweke tests: worst |z| = ", worst)
    end

    @testset "fits, Float32, prediction and reproducibility" begin
        rng = StableRNG(41)
        n = 120
        X = rand(rng, n, 3)
        Y = hcat(
            sin.(3 .* X[:, 1]) .+ 0.2 .* randn(rng, n),
            Float64.(X[:, 2] .+ 0.2 .* randn(rng, n) .> 0.5), X[:, 3] .+ 0.1 .* randn(rng, n)
        )
        kinds = [:continuous, :binary, :continuous]
        for T in (Float64, Float32)
            s = MultivariateSampler(
                X, Y; outcome_types = kinds, ntrees = 10,
                max_depth = 3, float_type = T, sigma_mu_df = 5.0, seed = 3
            )
            sample!(s, 250)
            @test BART._mv_check(s) < (T === Float64 ? 1.0e-10 : 1.0e-3)
            @test all(<=(3), tree_depths(s))
            @test s.error_precision[2, 2] == 1 && s.error_precision[1, 3] == 0
        end
        fit = bart_multivariate(
            X, Y; outcome_types = kinds, ntrees = 10, max_depth = 3,
            nburn = 30, nsave = 20, nthin = 2, nchains = 2, seed = 9
        )
        # Chain c of the fit is the sampler of (seed, c), threads or not.
        for c in 1:2
            s = MultivariateSampler(
                X, Y; outcome_types = kinds, ntrees = 10,
                max_depth = 3, seed = 9, chain = c
            )
            sample!(s, 30 + 2 * 20)
            @test fit.leaf[:, :, :, c * 20] == s.leaf
            @test fit.error_precision[:, :, 20, c] == s.error_precision
        end
        again = bart_multivariate(
            X, Y; outcome_types = kinds, ntrees = 10, max_depth = 3,
            nburn = 30, nsave = 20, nthin = 2, nchains = 2, seed = 9
        )
        @test again.leaf == fit.leaf
        p = predict(fit, X)
        @test size(p) == (n, 3)
        @test p ≈ fitted(fit)
        @test all(0 .<= p[:, 2] .<= 1)
        latent = predict(fit, X; scale = :latent, draws = true)
        @test size(latent) == (20, 2, n, 3)
        @test p[:, 1] ≈ vec(sum(latent[:, :, :, 1]; dims = (1, 2))) ./ 40
        @test p[:, 2] ≈ vec(sum(BART._normal_cdf.(Float64.(latent[:, :, :, 2])); dims = (1, 2))) ./ 40
        C = error_covariance(fit)
        @test size(C) == (3, 3, 20, 2)
        @test all(C[2, 2, :, :] .≈ 1) && all(C[1, 2, :, :] .== 0)
        @test size(leaf_covariance(fit)) == (3, 3, 20, 2)
        @test fit.grow_proposed > 0
        @test occursin("3 components [continuous, binary, continuous]", sprint(show, fit))
    end

    @testset "masked entries: leaf terms and likelihood ratio against dense algebra" begin
        # Per-entry mask, diagonal error precision: the integrated likelihood
        # of the observed entries of the rows of each leaf.
        rng = StableRNG(25)
        for K in (1, 2, 3), _ in 1:40
            P = Matrix(Diagonal(0.5 .+ rand(rng, K)))
            Lambda = mvfd_rand_spd(rng, K) .* 5
            nl, nr = rand(rng, 0:10), rand(rng, 0:10)
            R = randn(rng, K, nl + nr) .+ randn(rng, K)
            M = rand(rng, K, nl + nr) .< 0.7        # observed entries
            logmarg(cols) = begin
                obs = findall(vec(M[:, cols]))
                isempty(obs) && return 0.0
                n = length(cols)
                C = kron(Matrix(Diagonal(ones(n))), inv(P)) + kron(ones(n, n), inv(Lambda))
                C = C[obs, obs]
                v = vec(R[:, cols])[obs]
                F = cholesky(Symmetric(C))
                -0.5 * (length(v) * log(2pi) + logdet(F) + v' * (F \ v))
            end
            left, right = 1:nl, (nl + 1):(nl + nr)
            expected = logmarg(left) + logmarg(right) - logmarg(1:(nl + nr))
            sums(cols) = vec(sum(R[:, cols] .* M[:, cols]; dims = 2))
            counts(cols) = vec(sum(M[:, cols]; dims = 2))
            sl, sr = sums(left), sums(right)
            cl, cr = counts(left), counts(right)
            mfs = [zeros(K, K) for _ in 1:3]
            Ls = [zeros(K, K) for _ in 1:3]
            scratch = BART._MVScratch{Float64}(K)
            lds = ntuple(
                q -> BART._mv_leaf_terms!(
                    mfs[q], Ls[q], (cl, cr, cl .+ cr)[q], P,
                    Lambda, scratch
                ), 3
            )
            Ll = zeros(K, K)
            BART._mv_chol_gersh!(Ll, Lambda, zeros(3K + 2K * K))
            value = BART._mv_log_likelihood_ratio(
                (sl, sr, sl + sr), lds, Tuple(mfs), P,
                BART._mv_logdet_from_chol(Ll)
            )
            @test value ≈ expected rtol = 1.0e-11 atol = 1.0e-11
            # The leaf conditional: precision Λ + Σ_i diag(m_i) P diag(m_i),
            # mean A⁻¹ Σ_i diag(m_i) P r_i.
            A = Lambda + sum(
                Diagonal(M[:, i]) * P * Diagonal(M[:, i]) for i in left;
                init = zeros(K, K)
            )
            @test lds[1] ≈ logdet(cholesky(Symmetric(A))) rtol = 1.0e-11 atol = 1.0e-11
            z = randn(rng, K)
            leaf = zeros(K)
            BART._mv_leaf_value!(leaf, mfs[1], Ls[1], sl, copy(z))
            b = sum(Diagonal(M[:, i]) * P * R[:, i] for i in left; init = zeros(K))
            @test leaf ≈ A \ b + cholesky(Symmetric(A)).U \ z rtol = 1.0e-11 atol = 1.0e-11
        end
    end

    @testset "masked entries: defaults, errors, the sampler state and fits" begin
        rng = StableRNG(31)
        n = 40
        X = rand(rng, n, 2)
        Y = hcat(2 .* randn(rng, n) .+ 1, Float64.(rand(rng, n) .< 0.4), randn(rng, n))
        kinds = [:continuous, :binary, :continuous]
        mask = falses(n, 3)
        mask[1:7, 1] .= true
        mask[3:4, 2] .= true
        mask[10:12, 3] .= true
        Ymiss = copy(Y)
        Ymiss[mask] .= NaN
        s = MultivariateSampler(
            X, Ymiss; outcome_types = kinds, missing = mask, ntrees = 20,
            max_depth = 3, seed = 1
        )
        pr = s.priors
        # The defaults of the observed entries (bartz's interface with `missing`).
        obs = [findall(.!mask[:, j]) for j in 1:3]
        nb = length(obs[2])
        prop = clamp(sum(Y[obs[2], 2]) / nb, 1 / (nb + 1), nb / (nb + 1))
        @test pr.offset ≈ [
            sum(Y[obs[1], 1]) / length(obs[1]), BART._normal_quantile(prop),
            sum(Y[obs[3], 3]) / length(obs[3]),
        ]
        tau = [
            (maximum(Y[obs[1], 1]) - minimum(Y[obs[1], 1])) / 2, 3.0,
            (maximum(Y[obs[3], 3]) - minimum(Y[obs[3], 3])) / 2,
        ]
        @test pr.leaf_precision ≈ Diagonal(1 ./ (tau ./ (2 * sqrt(20))) .^ 2)
        v = [
            sum(abs2, Y[obs[j], j] .- sum(Y[obs[j], j]) / length(obs[j])) / length(obs[j])
                for j in 1:3
        ]
        @test pr.error_rate ≈ Diagonal([3v[1], 0.0, 3v[3]])
        @test pr.error_precision ≈ Diagonal([1 / v[1], 1.0, 1 / v[3]])
        # Masked entries hold the offset; nothing is NaN.
        @test all(isfinite, s.y) && s.y[1, 1] == s.offset[1]
        sample!(s, 100)
        @test BART._mv_check(s) < 1.0e-10
        @test all(isfinite, s.residual)
        # The error update counts and sums the observed entries only: one
        # update against the gamma draws made by hand from a copy of the stream.
        rng_copy = copy(s.rng)
        expected = copy(s.error_precision)
        for j in (1, 3)
            o = obs[j]
            shape = pr.error_marginal_df / 2 + length(o) / 2
            rate = pr.error_rate[j, j] / 2 + sum(abs2, s.residual[j, o]) / 2
            expected[j, j] = BART._rand_gamma(rng_copy, shape) / rate
        end
        BART._mv_step_error_precision!(s)
        @test s.error_precision ≈ expected rtol = 1.0e-14
        # Under a row mask with a dense precision: the Wishart conditional of
        # the observed rows.
        rmask = falses(n)
        rmask[[2, 5, 11, 30]] .= true
        sr = MultivariateSampler(X, Y[:, [1, 3]]; missing = rmask, ntrees = 5, seed = 3)
        sample!(sr, 20)
        rng_copy = copy(sr.rng)
        Ro = sr.residual[:, .!rmask]
        W = BART._mv_rand_wishart(
            rng_copy, sr.priors.error_df + size(Ro, 2),
            sr.priors.error_rate + Ro * Ro'
        )
        BART._mv_step_error_precision!(sr)
        @test sr.error_precision ≈ W rtol = 1.0e-12
        # A per-entry mask makes an all-continuous error precision diagonal; a
        # row mask keeps it dense.
        Yc = Y[:, [1, 3]]
        e = MultivariateSampler(X, Yc; missing = mask[:, [1, 3]], ntrees = 5, seed = 1)
        @test e.priors.error_mode === :diagonal && e.error_precision[1, 2] == 0
        r = MultivariateSampler(X, Yc; missing = mask[:, 1], ntrees = 5, seed = 1)
        @test r.priors.error_mode === :dense && r.mask_mode === :rows
        @test r.priors.offset ≈ vec(sum(Yc[.!mask[:, 1], :]; dims = 1)) ./ count(.!mask[:, 1])
        # Errors name what was received.
        err = try
            MultivariateSampler(
                X, Yc; missing = mask[:, [1, 3]],
                error_precision = [1.0 0.2; 0.2 1.0]
            )
        catch e
            e
        end
        @test err isa ArgumentError && occursin("per-entry missing mask", err.msg)
        @test_throws ArgumentError MultivariateSampler(X, Yc; missing = mask)
        @test_throws ArgumentError MultivariateSampler(X, Yc; missing = falses(n + 1))
        @test_throws ArgumentError MultivariateSampler(X, Yc; missing = zeros(n))
        @test_throws ArgumentError MultivariateSampler(X, Ymiss; outcome_types = kinds)
        # A mask without a masked entry is the model without a mask, bit for bit.
        small = (;
            outcome_types = kinds, ntrees = 5, max_depth = 2, nburn = 20, nsave = 10,
            nchains = 2, seed = 4,
        )
        plain = bart_multivariate(X, Y; small...)
        for none in (falses(n), falses(n, 3))
            same = bart_multivariate(X, Y; missing = none, small...)
            @test same.leaf == plain.leaf && same.error_precision == plain.error_precision
            @test same.missing === nothing
        end
        # A masked fit records its mask, predicts at masked rows and
        # round-trips through save_fit and load_fit.
        fit = bart_multivariate(X, Ymiss; missing = mask, small...)
        @test fit.missing == mask
        @test all(isfinite, fitted(fit))
        @test fit.leaf == bart_multivariate(X, Ymiss; missing = mask, small...).leaf
        rows = bart_multivariate(
            X, Y[:, [2, 3]];
            outcome_types = [:binary, :continuous], missing = mask[:, 1], ntrees = 5,
            max_depth = 2, nburn = 5, nsave = 5, seed = 2
        )
        @test rows.missing == mask[:, 1]
        for f in (fit, rows), format in (:binary, :json)
            io = IOBuffer()
            save_fit(io, f; format = format)
            loaded = load_fit(IOBuffer(take!(io)))
            @test loaded.missing == f.missing && loaded.leaf == f.leaf
            @test isequal(BART._fit_document(loaded)["fit"], BART._fit_document(f)["fit"])
        end
    end

    @testset "posterior predictive draws" begin
        rng = StableRNG(57)
        n = 60
        X = rand(rng, n, 2)
        Y = hcat(
            sin.(3 .* X[:, 1]) .+ 0.3 .* randn(rng, n), X[:, 2] .+ 0.3 .* randn(rng, n),
            Float64.(X[:, 1] .+ 0.3 .* randn(rng, n) .> 0.5)
        )
        rows = X[1:4, :]
        dense = bart_multivariate(
            X, Y[:, 1:2]; ntrees = 5, max_depth = 2, nburn = 20,
            nsave = 3, nchains = 2, seed = 5
        )
        mixed = bart_multivariate(
            X, Y; outcome_types = [:continuous, :continuous, :binary],
            ntrees = 5, max_depth = 2, nburn = 20, nsave = 3, nchains = 2, seed = 6
        )
        # Shape, reproducibility and the formula, element by element.
        for fit in (dense, mixed)
            K = length(fit.outcome_types)
            pp = posterior_predictive(fit, rows; rng = StableRNG(1))
            @test size(pp) == (3, 2, 4, K)
            @test pp == posterior_predictive(fit, rows; rng = StableRNG(1))
            f = predict(fit, rows; draws = true, scale = :latent)
            stream = StableRNG(1)
            expected = similar(pp)
            for c in 1:2, d in 1:3
                U = cholesky(Symmetric(Float64.(fit.error_precision[:, :, d, c]))).U
                for i in 1:4
                    e = U \ randn(stream, K)
                    for j in 1:K
                        t = f[d, c, i, j] + e[j]
                        expected[d, c, i, j] = fit.outcome_types[j] === :binary ? (t > 0) : t
                    end
                end
            end
            @test pp ≈ expected rtol = 1.0e-12
        end
        @test all(in((0.0, 1.0)), posterior_predictive(mixed, rows; rng = StableRNG(2))[:, :, :, 3])
        # Moments: at one point repeated, each draw's outcomes have mean f,
        # covariance P⁻¹ (continuous) and P(y = 1) = Φ(f) (binary), within 5
        # Monte Carlo standard errors.
        N = 20_000
        point = repeat(X[7:7, :], N)
        for fit in (dense, mixed)
            K = length(fit.outcome_types)
            pp = posterior_predictive(fit, point; rng = StableRNG(3))
            f = predict(fit, X[7:7, :]; draws = true, scale = :latent)
            for c in 1:2, d in 1:3
                Sigma = inv(Float64.(fit.error_precision[:, :, d, c]))
                for j in 1:K
                    x = pp[d, c, :, j]
                    if fit.outcome_types[j] === :binary
                        p = BART._normal_cdf(f[d, c, 1, j])
                        se = sqrt(p * (1 - p) / N)
                        @test abs(sum(x) / N - p) <= 5 * se
                        @test se < 0.01
                        continue
                    end
                    mom = m3_moments(x)
                    @test abs(mom.mean - f[d, c, 1, j]) <= 5 * mom.mean_se
                    @test abs(mom.variance - Sigma[j, j]) <= 5 * mom.variance_se
                    @test mom.mean_se < 0.02 * sqrt(Sigma[j, j])
                end
                if fit === dense
                    e1 = pp[d, c, :, 1] .- f[d, c, 1, 1]
                    e2 = pp[d, c, :, 2] .- f[d, c, 1, 2]
                    prod12 = e1 .* e2
                    m = sum(prod12) / N
                    se = sqrt(sum(abs2, prod12 .- m) / (N - 1) / N)
                    @test abs(m - Sigma[1, 2]) <= 5 * se
                    @test se < 0.02 * sqrt(Sigma[1, 1] * Sigma[2, 2])
                end
            end
        end
        @test_throws ArgumentError posterior_predictive(dense, vec(rows))
    end
end
