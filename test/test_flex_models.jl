# Backlog gap 5: flexBART's sparse Dirichlet prior, binary outcomes and the
# heteroskedastic variance ensemble in bart_flex (src/flex/sparse.jl,
# src/flex/variance.jl, src/flex/sampler.jl). Analytic tests against the
# independent enumeration in test/flex_reference.jl (helpers from
# test/test_flex.jl):
#
# - the sparse prior: the exact posterior of one tree on two predictors with
#   theta and eta integrated out (the Dirichlet moments in closed form, the
#   concentration by quadrature), which exercises the Metropolis-Hastings
#   correction for nodes where one predictor has no rule;
# - probit and logit: the exact posterior of one tree, each leaf's likelihood
#   integrated by quadrature;
# - the variance ensemble given the mean, and the mean ensemble given
#   per-row variances: exact posteriors of one tree;
#
# then the defaults, refusals, outputs, prediction and saving of fits.
# Thresholds: 4.5 Monte Carlo standard errors, with a bound on each.

using Random: Xoshiro
using Statistics: mean

# The Beta function in logarithms.
flex_lbeta(a, b) = BART.loggamma(a) + BART.loggamma(b) - BART.loggamma(a + b)

# N iterations of a one-tree sampler with the sparse prior `sp`: the tree's
# value at the query rows, its number of leaves, theta_1 and u = eta / (1 + eta).
function gap5_sparse_chain(s, sp, Xq::Matrix{Int32}, N::Int)
    f = zeros(N, size(Xq, 1))
    nleaves = zeros(N)
    t1 = zeros(N)
    u = zeros(N)
    ens = s.ensembles[1]
    tree = ens.trees[1]
    for it in 1:N
        BART._flex_iterate!(s)
        for q in axes(Xq, 1)
            f[it, q] = tree.value[BART._flex_leaf(tree, Xq, q, ens.prior.numeric)]
        end
        nleaves[it] = BART._flex_nleaves(tree)
        t1[it] = exp(sp.log_theta[1])
        u[it] = sp.eta / (1 + sp.eta)
    end
    return f, nleaves, t1, u
end

# N sweeps of the variance ensemble alone (one tree): its value at the query
# rows and its number of leaves.
function gap5_variance_chain(s, v, Xq::Matrix{Int32}, N::Int)
    draws = zeros(N, size(Xq, 1))
    nleaves = zeros(N)
    tree = v.ens.trees[1]
    numeric = v.ens.prior.numeric
    for it in 1:N
        BART._flex_variance_sweep!(s, v)
        for q in axes(Xq, 1)
            draws[it, q] = tree.value[BART._flex_leaf(tree, Xq, q, numeric)]
        end
        nleaves[it] = BART._flex_nleaves(tree)
    end
    return draws, nleaves
end

@testset "Gap 5: flexBART's sparse prior, binary outcomes and variance ensemble" begin

    @testset "sparse prior: exact posterior of one tree, theta and eta integrated" begin
        S = FR.Setting(
            kinds = [:numeric, :categorical], ncut = [2, 0], K = [0, 3],
            alpha = 0.9, beta = 1.0
        )
        codes = Int32[0 0; 1 0; 2 0; 0 1; 1 1; 2 1; 0 2; 1 2; 2 2; 2 2]
        # The categorical predictor carries the signal.
        y = [1.0, 1.1, 0.9, -1.0, -1.1, -0.9, 0.0, 0.1, -0.1, 0.05]
        sigma2, tau, mu0 = 1.0, 0.7, 0.0
        Xq = unique(codes; dims = 1)
        uniform = FR.exact_posterior([S], codes, y, [ones(length(y))], sigma2, [tau], [mu0], Xq)
        support = FR.all_trees(S)
        @test length(support) == length(uniform.weights)
        # Under theta = (t, 1 - t) the rule law at a node where both predictors
        # have a rule is t or 1 - t instead of 1/2; where one has none, it is
        # one under both laws. So p(T | t) = p_unif(T) 2^(a + b) t^a (1 - t)^b,
        # a and b the rules on each predictor at nodes where both have one,
        # and E[t^a (1 - t)^b | eta] = B(eta + a, eta + b) / B(eta, eta). With
        # u = eta / (1 + eta) ~ Beta(1/2, 1), s = sqrt(u) is uniform on (0, 1).
        nodes = [FR.internal_nodes(S, t) for (t, _) in support]
        ab = [
            (
                count(((v, e),) -> length(e) == 2 && v == 1, nd),
                count(((v, e),) -> length(e) == 2 && v == 2, nd),
            ) for nd in nodes
        ]
        @test any(nd -> any(((v, e),) -> length(e) == 1, nd), nodes)
        grid = ((1:20_000) .- 0.5) ./ 20_000
        etas = grid .^ 2 ./ (1 .- grid .^ 2)
        F = zeros(length(support))
        theta1 = zeros(length(support))
        ubar = zeros(length(support))
        for k in eachindex(support)
            a, b = ab[k]
            g = [exp(flex_lbeta(e + a, e + b) - flex_lbeta(e, e)) for e in etas]
            F[k] = mean(g)
            theta1[k] = mean(g .* (etas .+ a) ./ (2 .* etas .+ a .+ b)) / F[k]
            ubar[k] = mean(g .* grid .^ 2) / F[k]
        end
        w = uniform.weights .* [2.0^(a + b) for (a, b) in ab] .* F
        w ./= sum(w)
        exact_f = sum(w[k] * uniform.means[k][:, 1] for k in eachindex(w))
        exact_theta1 = sum(w .* theta1)
        exact_u = sum(w .* ubar)
        exact_leaves = sum(w[k] * count(==('.'), uniform.keys[k][1]) for k in eachindex(w))
        # The test is informative: theta_1 (1/2 under the uniform rule law)
        # is far from 1/2 at the chain's precision, and the function moves.
        @test abs(exact_theta1 - 0.5) > 0.1
        @test maximum(abs.(exact_f .- uniform.mean[:, 1])) > 0.01

        prior = flex_prior_of(S)
        sp = BART._FlexSparse(prior.vars, 2, 0.5, 1.0)
        ens = BART._flex_ensemble(prior, ones(length(y)), 1, tau, mu0; sparse = sp)
        s = BART._FlexSampler(Xoshiro(21), codes, y, [ens], sigma2, 3.0, 1.0; fixed_sigma = true)
        for _ in 1:2000
            BART._flex_iterate!(s)
        end
        N = 1_000_000
        f, nleaves, t1, u = gap5_sparse_chain(s, sp, Xq, N)
        for q in axes(Xq, 1)
            se = flex_mcse(f[:, q])
            @test se <= 0.015
            @test abs(mean(f[:, q]) - exact_f[q]) <= 4.5 * se
        end
        for (series, exact, bound) in (
                (nleaves, exact_leaves, 0.03), (t1, exact_theta1, 0.01),
                (u, exact_u, 0.005),
            )
            se = flex_mcse(series)
            @test se <= bound
            @test abs(mean(series) - exact) <= 4.5 * se
        end
        # The correction for nodes with one eligible predictor was needed:
        # some proposals of theta were rejected.
        @test sp.theta_accepted < sp.theta_proposed
    end

    @testset "sparse prior with one predictor: eta from its prior" begin
        S = FR.Setting(kinds = [:categorical], K = [3], alpha = 0.9, beta = 1.0)
        prior = flex_prior_of(S)
        sp = BART._FlexSparse(prior.vars, 1, 0.5, 1.0)
        @test sp.eta == 1.0
        tree = flex_tree_of(FR.all_trees(S)[end][1])
        rng = Xoshiro(3)
        ctx = BART._FlexContext(1)
        N = 200_000
        u = zeros(N)
        for it in 1:N
            BART._flex_sparse_update!(rng, ctx, sp, [tree], prior)
            u[it] = sp.eta / (1 + sp.eta)
        end
        @test exp(sp.log_theta[1]) == 1.0
        # u ~ Beta(1/2, 1): mean 1/3, variance 4/45; independent draws.
        @test abs(mean(u) - 1 / 3) <= 4.5 * sqrt(4 / 45 / N)
    end

    @testset "binary outcomes: exact posterior of one tree ($link)" for link in (:probit, :logit)
        S = FR.Setting(kinds = [:categorical], K = [4], alpha = 0.9, beta = 1.0)
        codes = collect(Int32[0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3]')
        labels = Bool[1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0]
        tau, mu0 = 0.9, 0.2
        logF(m) = link === :probit ? BART._log_normal_cdf(m) : -log1p(exp(-m))
        ell(i, m) = labels[i] ? logF(m) : logF(-m)
        Xq = collect(Int32[0 1 2 3]')
        exact = FR.exact_posterior_leafwise(S, codes, ell, mu0, tau, Xq)
        prior = flex_prior_of(S)
        ens = BART._flex_ensemble(prior, ones(length(labels)), 1, tau, mu0)
        s = BART._FlexSampler(
            Xoshiro(31), codes, zeros(length(labels)), [ens], 1.0, 3.0, 1.0;
            fixed_sigma = true, model = link, labels = labels
        )
        for _ in 1:2000
            BART._flex_iterate!(s)
        end
        N = 600_000
        draws, nleaves = flex_chain(s, Xq, N)
        for q in axes(Xq, 1)
            se = flex_mcse(draws[:, q, 1])
            @test se <= 0.02
            @test abs(mean(draws[:, q, 1]) - exact.mean[q]) <= 4.5 * se
        end
        se = flex_mcse(nleaves)
        @test se <= 0.03
        @test abs(mean(nleaves) - exact.nleaves) <= 4.5 * se
    end

    @testset "variance ensemble given the mean: exact posterior of one tree" begin
        S = FR.Setting(
            kinds = [:numeric, :categorical], ncut = [2, 0], K = [0, 3],
            alpha = 0.9, beta = 1.0
        )
        codes = Int32[0 0; 1 0; 2 0; 0 1; 1 1; 2 1; 0 2; 1 2; 2 2; 2 2; 0 0; 1 2]
        r = [0.3, -0.2, 0.25, 1.5, -2.0, 1.8, 0.1, -0.05, 0.6, -0.7, -0.4, 0.2]
        tau, mu0 = 0.8, -0.3
        ell(i, m) = -m / 2 - r[i]^2 * exp(-m) / 2
        Xq = unique(codes; dims = 1)
        exact = FR.exact_posterior_leafwise(S, codes, ell, mu0, tau, Xq)
        prior = flex_prior_of(S)
        n = length(r)
        mean_ens = BART._flex_ensemble(prior, ones(n), 1, 1.0, 0.0)
        vens = BART._flex_ensemble(prior, ones(n), 1, tau, mu0)
        v = BART._FlexVariance(vens, n)
        s = BART._FlexSampler(
            Xoshiro(41), codes, r, [mean_ens], 1.0, 3.0, 1.0;
            fixed_sigma = true, variance = v
        )
        for _ in 1:2000
            BART._flex_variance_sweep!(s, v)
        end
        N = 1_000_000
        draws, nleaves = gap5_variance_chain(s, v, Xq, N)
        tree = vens.trees[1]
        for q in axes(Xq, 1)
            se = flex_mcse(draws[:, q])
            @test se <= 0.02
            @test abs(mean(draws[:, q]) - exact.mean[q]) <= 4.5 * se
        end
        se = flex_mcse(nleaves)
        @test se <= 0.03
        @test abs(mean(nleaves) - exact.nleaves) <= 4.5 * se
        # The running log variance is the tree's value, and the weights of the
        # mean ensemble follow it.
        @test v.lambda ≈ [tree.value[BART._flex_leaf(tree, codes, i, prior.numeric)] for i in 1:n]
        @test s.w ≈ exp.(-v.lambda)
        # Every kind of move was proposed and some accepted.
        @test all(v.counts[[1, 3, 5]] .> 0) && all(v.counts[[2, 4, 6]] .> 0)
        # The Laplace approximation is the mode of the leaf's log target.
        for (nn, SS) in ((0, 0.0), (3, 0.0), (4, 2.5), (7, 40.0), (2, 1.0e-6))
            m, var = BART._flex_laplace(nn, SS, mu0, tau)
            g = -nn / 2 + SS * exp(-m) / 2 - (m - mu0) / tau^2
            @test abs(g) <= 1.0e-9 * (1 + nn + SS)
            @test var ≈ 1 / (1 / tau^2 + SS * exp(-m) / 2)
        end
    end

    @testset "mean ensemble given per-row variances: exact posterior of one tree" begin
        S = FR.Setting(
            kinds = [:numeric, :categorical], ncut = [2, 0], K = [0, 3],
            alpha = 0.9, beta = 1.0
        )
        codes = Int32[0 0; 1 0; 2 0; 0 1; 1 1; 2 1; 0 2; 1 2; 2 2; 2 2]
        y = [0.0, 0.2, 1.0, 0.1, 0.3, 1.2, -1.0, -0.8, 0.5, 0.4]
        variances = [0.5, 2.0, 1.0, 0.3, 1.5, 0.8, 1.2, 0.6, 2.5, 0.9]
        tau, mu0 = 0.7, 0.1
        Xq = unique(codes; dims = 1)
        exact = FR.exact_posterior([S], codes, y, [ones(10)], variances, [tau], [mu0], Xq)
        prior = flex_prior_of(S)
        ens = BART._flex_ensemble(prior, ones(10), 1, tau, mu0)
        s = BART._FlexSampler(Xoshiro(51), codes, y, [ens], 1.0, 3.0, 1.0; fixed_sigma = true)
        s.w .= 1 ./ variances
        for _ in 1:2000
            BART._flex_iterate!(s)
        end
        N = 1_000_000
        draws, _ = flex_chain(s, Xq, N)
        for q in axes(Xq, 1)
            se = flex_mcse(draws[:, q, 1])
            @test se <= 0.015
            @test abs(mean(draws[:, q, 1]) - exact.mean[q, 1]) <= 4.5 * se
        end
    end

    # Data for the fit-level tests.
    rng = Xoshiro(7)
    n = 120
    x1 = rand(rng, n)
    x2 = rand(rng, n)
    g = rand(rng, ["a", "b", "c"], n)
    X = (x1 = x1, x2 = x2, g = g)
    zc = randn(rng, n)
    eta = -0.3 .+ 1.5 .* (g .== "a") .+ x1
    labels = Int.(rand(rng, n) .< BART._normal_cdf.(eta))
    yg = 2 .* x1 .+ (0.3 .+ x2) .* randn(rng, n)
    short = (ntrees = 8, nburn = 20, nsave = 15)

    @testset "defaults of the binary and heteroskedastic models" begin
        ybar = sum(labels) / n
        fp = bart_flex(X, labels; outcome = ProbitOutcome(), short..., seed = 1)
        @test fp.outcome === :probit
        @test fp.leaf_mean ≈ [BART._normal_quantile(ybar) / 8]
        @test fp.leaf_sd ≈ [1 / sqrt(8)]
        @test isnan(fp.nu) && isnan(fp.lambda) && isnan(fp.sigest) && all(isnan, fp.sigma)
        fl = bart_flex(
            X, labels; outcome = LogitOutcome(), Z = zc, ntrees = [8, 6],
            nburn = 20, nsave = 15, seed = 1
        )
        @test fl.leaf_mean ≈ [log(ybar / (1 - ybar)) / 8, 0.0]
        @test fl.leaf_sd ≈ [0.5 / sqrt(8), 0.5 / sqrt(6)]
        fh = bart_flex(X, yg; variance_ensemble = ["x2"], short..., seed = 1)
        ytil = (yg .- mean(yg)) ./ BART._flex_sd(yg)
        @test fh.leaf_sd ≈ [(maximum(ytil) - minimum(ytil)) / (4 * sqrt(8)), log(2) / 2 / sqrt(8)]
        @test fh.leaf_mean ≈ [0.0, log(0.5) / 16]
        @test fh.variance_ensemble == ["x2"]
        @test size(fh.varcounts) == (15, 1, 3, 2)
        @test all(fh.varcounts[:, :, [1, 3], 2] .== 0)
        # Several mean ensembles: 0.5 / sqrt(M_r) and mean zero for each, the
        # variance ensemble's own defaults (flexBART gives the slope ensembles
        # the variance defaults, D16; not copied).
        fh2 = bart_flex(
            X, yg; Z = zc, variance_ensemble = :all, ntrees = [8, 6, 4],
            nburn = 20, nsave = 15, seed = 1
        )
        @test fh2.leaf_sd ≈ [0.5 / sqrt(8), 0.5 / sqrt(6), log(2) / 2 / sqrt(4)]
        @test fh2.leaf_mean ≈ [0.0, 0.0, log(0.5) / 8]
        @test fh2.variance_ensemble == ["x1", "x2", "g"]
        # The homoskedastic Gaussian model keeps its defaults.
        f0 = bart_flex(X, yg; short..., seed = 1)
        @test f0.nu == 3.0 && f0.leaf_mean == [0.0] && !f0.sparse && f0.outcome === :gaussian
        @test isempty(f0.split_probabilities) && isempty(f0.concentration)
    end

    @testset "refusals" begin
        msg(f) = try
            f()
            ""
        catch err
            sprint(showerror, err)
        end
        kw = (; short..., seed = 1)
        @test occursin(
            "nu = 4", msg(
                () -> bart_flex(
                    X, labels; outcome = ProbitOutcome(),
                    nu = 4, kw...
                )
            )
        )
        @test occursin(
            "sigest", msg(
                () -> bart_flex(
                    X, yg; variance_ensemble = ["x1"],
                    sigest = 0.5, kw...
                )
            )
        )
        @test occursin(
            "calibration_q", msg(
                () -> bart_flex(
                    X, labels;
                    outcome = LogitOutcome(), calibration_q = 0.5, kw...
                )
            )
        )
        @test occursin(
            "offset = 0.3", msg(
                () -> bart_flex(
                    X, labels;
                    outcome = ProbitOutcome(; offset = 0.3), kw...
                )
            )
        )
        @test occursin(
            "tau_numerator = 3.0", msg(
                () -> bart_flex(
                    X, labels;
                    outcome = LogitOutcome(; tau_numerator = 3), kw...
                )
            )
        )
        @test occursin(
            "variance_ensemble needs a Gaussian", msg(
                () -> bart_flex(
                    X, labels;
                    outcome = ProbitOutcome(), variance_ensemble = ["x1"], kw...
                )
            )
        )
        @test occursin(
            "got :probit", msg(
                () -> bart_flex(
                    X, labels; outcome = :probit,
                    kw...
                )
            )
        )
        @test occursin(
            "2.0 at 1", msg(
                () -> bart_flex(
                    X, [2.0; labels[2:end]];
                    outcome = ProbitOutcome(), kw...
                )
            )
        )
        @test occursin(
            "supply leaf_mean", msg(
                () -> bart_flex(
                    X, zeros(Int, n);
                    outcome = ProbitOutcome(), kw...
                )
            )
        )
        @test bart_flex(
            X, zeros(Int, n); outcome = ProbitOutcome(), leaf_mean = -0.1,
            kw...
        ).outcome === :probit
        @test occursin(
            "nest_variables", msg(
                () -> bart_flex(
                    (fine = ["a", "b", "c", "d"][1 .+ (0:11) .% 4], coarse = ["u", "u", "v", "v"][1 .+ (0:11) .% 4]),
                    randn(Xoshiro(1), 12); sparse = true, nest_variables = true, kw...
                )
            )
        )
        @test occursin("sparse_a", msg(() -> bart_flex(X, yg; sparse = true, sparse_a = 0, kw...)))
        @test occursin(
            "variance_ensemble must be", msg(
                () -> bart_flex(
                    X, yg;
                    variance_ensemble = "x1", kw...
                )
            )
        )
        @test occursin("\"x9\"", msg(() -> bart_flex(X, yg; variance_ensemble = ["x9"], kw...)))
        fp = bart_flex(X, labels; outcome = ProbitOutcome(), kw...)
        fh = bart_flex(X, yg; variance_ensemble = ["x2"], kw...)
        f0 = bart_flex(X, yg; kw...)
        @test occursin("probit bart_flex fit has no single noise scale", msg(() -> sigma(fp)))
        @test occursin("conditional_variance", msg(() -> sigma(fh)))
        @test occursin("single noise variance", msg(() -> conditional_variance(f0, X)))
        @test occursin("probit outcome", msg(() -> conditional_variance(fp, X)))
        @test occursin("0/1 outcome", msg(() -> predictive_interval(fp, X)))
    end

    @testset "outputs, prediction, threads and saving" begin
        P = (x1 = [0.1, 0.5, 0.9], x2 = [0.2, 0.5, 0.8], g = ["a", "b", "c"])
        Pz = [0.5, -1.0, 0.0]
        for (name, kwargs) in (
                "probit, sparse, two ensembles" => (
                    y = labels, outcome = ProbitOutcome(),
                    Z = zc, sparse = true, ensembles = [["x1", "g"], ["x2"]],
                ),
                "logit, sparse, two ensembles" => (
                    y = labels, outcome = LogitOutcome(),
                    Z = zc, sparse = true,
                ),
                "heteroskedastic, sparse" => (
                    y = yg, variance_ensemble = ["x2", "g"],
                    sparse = true, Z = zc,
                ),
                "gaussian, sparse" => (y = yg, sparse = true),
            )
            @testset "$name" begin
                kw = Base.structdiff(kwargs, (y = 0,))
                modifiers = haskey(kw, :Z) ? (; Z = Pz) : (;)
                probe_kw = haskey(kw, :Z) ? (probes = P, probes_Z = Pz) : (probes = P,)
                f1 = bart_flex(X, kwargs.y; kw..., short..., nchains = 2, seed = 9, probe_kw...)
                f2 = bart_flex(X, kwargs.y; kw..., short..., nchains = 2, seed = 9, probe_kw...)
                @test isequal(f1.sigma, f2.sigma) && f1.varcounts == f2.varcounts
                @test f1.split_probabilities == f2.split_probabilities
                @test f1.fitted_mean == f2.fitted_mean
                Rtot = size(f1.varcounts, 4)
                @test size(f1.split_probabilities) == (15, 2, 3, Rtot)
                @test size(f1.concentration) == (15, 2, Rtot)
                @test all(>(0), f1.concentration)
                sums = dropdims(sum(f1.split_probabilities; dims = 3); dims = 3)
                @test all(x -> isapprox(x, 1; atol = 1.0e-12), sums)
                # theta is zero off an ensemble's predictors, positive on them.
                sets = vcat(
                    f1.ensembles, isempty(f1.variance_ensemble) ? [] :
                        [f1.variance_ensemble]
                )
                # (A probability on an ensemble's predictor is never zero in
                # the sampler, which works in logarithms, but its stored value
                # may underflow when eta is small.)
                for (r, set) in enumerate(sets), j in 1:3
                    inside = f1.names[j] in set
                    column = f1.split_probabilities[:, :, j, r]
                    @test inside ? (all(>=(0), column) && any(>(0), column)) : all(==(0), column)
                end
                d = predict(f1, P; modifiers..., draws = true)
                @test size(d) == (15, 2, 3)
                @test d ≈ f1.probe_draws rtol = 1.0e-12
                @test predict(f1, P; modifiers...) ≈ vec(mean(d; dims = (1, 2))) rtol = 1.0e-12
                train = haskey(kw, :Z) ? (; Z = zc) : (;)
                @test predict(f1, X; train...) ≈ f1.fitted_mean rtol = 1.0e-10
                if f1.outcome !== :gaussian
                    @test all(0 .< d .< 1)
                    pp = posterior_predictive(f1, P; modifiers..., rng = Xoshiro(1))
                    @test all(in((0.0, 1.0)), pp)
                end
                if !isempty(f1.variance_ensemble)
                    v = conditional_variance(f1, P)
                    @test size(v) == (3, 30)
                    @test sqrt.(v) ≈ permutedims(reshape(f1.probe_sigma, 30, 3)) rtol = 1.0e-12
                    vt = conditional_variance(f1, X)
                    @test vec(mean(sqrt.(vt); dims = 2)) ≈ f1.sigma_fitted_mean rtol = 1.0e-10
                    pp = posterior_predictive(f1, P; modifiers..., rng = Xoshiro(2))
                    @test size(pp) == (15, 2, 3) && all(isfinite, pp)
                end
                # Saving keeps every new field.
                io = IOBuffer()
                save_fit(io, f1)
                loaded = load_fit(seekstart(io))
                for name in (
                        :outcome, :variance_ensemble, :sparse, :sparse_a, :sparse_b,
                        :split_probabilities, :concentration, :sigma_fitted_mean, :probe_sigma,
                        :varcounts, :leaf_mean, :leaf_sd,
                    )
                    @test isequal(getfield(loaded, name), getfield(f1, name))
                end
                @test predict(loaded, P; modifiers..., draws = true) == d
            end
        end
        # A record of format 8 or older reads as a homoskedastic Gaussian fit
        # without the sparse prior.
        f0 = bart_flex(X, yg; short..., seed = 2)
        document = BART._fit_document(f0)
        @test document["version"] == 15
        @test BART._FIELDS_ADDED[9 - 3] == (9 => BART._FIELDS_ADDED_V9)
        @test first.(BART._FIELDS_ADDED_V9["FlexFit"]) ==
            [
            "outcome", "variance_ensemble", "sparse", "sparse_a", "sparse_b",
            "split_probabilities", "concentration", "sigma_fitted_mean", "probe_sigma",
        ]
        old = deepcopy(document)
        old["version"] = 8
        @test occursin(
            "older than version 9 has the field",
            sprint(
                showerror, try
                    BART._fit_from_document(deepcopy(old))
                catch err
                    err
                end
            )
        )
        BART._strip_added_fields!(old["fit"], 8)
        @test !haskey(old["fit"]["fields"], "outcome")
        restored = BART._fit_from_document(old)
        @test restored.outcome === :gaussian && !restored.sparse
        @test isempty(restored.variance_ensemble) && isempty(restored.split_probabilities)
        @test size(restored.concentration) == (0, 0, 0) && isempty(restored.probe_sigma)
        @test restored.sparse_a == 0.5 && restored.sparse_b == 1.0
        @test predict(restored, X) == predict(f0, X)
        @test sigma(restored) == sigma(f0)
    end

    @testset "heteroskedastic fit under the nested variable rule" begin
        # flexBART crashes here (addendum F4); the package runs it, the
        # variance ensemble using the same nesting-aware rule prior.
        rng3 = Xoshiro(23)
        fine = repeat(["f1", "f2", "f3", "f4", "f5", "f6"], 20)
        coarse = [v in ("f1", "f2", "f3") ? "c1" : "c2" for v in fine]
        xx = rand(rng3, 120)
        yy = (coarse .== "c1") .+ (0.2 .+ xx) .* randn(rng3, 120)
        fit = bart_flex(
            (fine = fine, coarse = coarse, x = xx), yy; nest_variables = true,
            variance_ensemble = ["fine", "coarse", "x"], ntrees = 5, nburn = 20, nsave = 10,
            seed = 1
        )
        @test fit.nesting == [("fine", "coarse")]
        @test fit.priors[2].nest_v
        @test all(isfinite, fit.sigma_fitted_mean)
    end

    @testset "recovery of a variance function" begin
        rng2 = Xoshiro(17)
        m = 800
        u1 = rand(rng2, m)
        u2 = rand(rng2, m)
        sd = 0.5 .+ 1.5 .* u2
        yv = 3 .* u1 .+ sd .* randn(rng2, m)
        fit = bart_flex(
            (x1 = u1, x2 = u2), yv; ensembles = [["x1"]], variance_ensemble = ["x2"],
            ntrees = 20, nburn = 500, nsave = 500, seed = 4
        )
        grid = (x1 = fill(0.5, 5), x2 = [0.1, 0.3, 0.5, 0.7, 0.9])
        est = vec(mean(sqrt.(conditional_variance(fit, grid)); dims = 2))
        truth = 0.5 .+ 1.5 .* grid.x2
        @test all(abs.(est .- truth) .<= 0.25)
        @test issorted(est)
    end
end
