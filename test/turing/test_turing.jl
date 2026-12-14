# M9, a sum of trees inside a Turing model: `bart_prior` and `PGBART`
# (ext/BayesianAdditiveRegressionTreesAbstractMCMCExt.jl). Run by
# test/test_pgbart_turing.jl in its own environment (this directory's
# Project.toml), because Turing's dependencies cannot be resolved together
# with the main test environment's KernelAbstractions 0.10 (DynamicPPL 0.42
# bounds it):
#
#     julia +1.13 --project=test/turing -e 'using Pkg; Pkg.instantiate()'
#     julia +1.13 --project=test/turing test/turing/test_turing.jl
#
# The statistical
# check runs Turing's Gibbs with PGBART on the trees and Turing's
# GibbsConditional on the noise variance, on the tiny_p1 problem whose exact
# posterior with the variance integrated is known (ensemble_reference.jl),
# with the method and thresholds of test_pgbart.jl.

using Test
using BayesianAdditiveRegressionTrees
using Random: Xoshiro
using Turing: Turing, @model, @varname, Gibbs, GibbsConditional, externalsampler,
    InverseGamma, MvNormal, Poisson, product_distribution
using LinearAlgebra: I

const BART = BayesianAdditiveRegressionTrees
const _TESTDIR = dirname(@__DIR__)
include(joinpath(_TESTDIR, "tree_reference.jl"))
include(joinpath(_TESTDIR, "ensemble_reference.jl"))
include(joinpath(_TESTDIR, "sampler_test_support.jl"))
include(joinpath(_TESTDIR, "m4_tiny_problems.jl"))

# AbstractMCMC, Distributions and LogDensityProblems are not test
# dependencies of their own; they are reached through the extension, which
# Turing loads.
const PG_EXT = Base.get_extension(BART, :BayesianAdditiveRegressionTreesAbstractMCMCExt)
const AbstractMCMC = PG_EXT.AbstractMCMC

struct PGTestDensity
    n::Int
end
PG_EXT.LogDensityProblems.logdensity(::PGTestDensity, x) = -sum(abs2, x .- 1)
PG_EXT.LogDensityProblems.dimension(d::PGTestDensity) = d.n
PG_EXT.LogDensityProblems.capabilities(::Type{PGTestDensity}) =
    PG_EXT.LogDensityProblems.LogDensityOrder{0}()

@testset "particle Gibbs inside Turing (M9)" begin
    ext = PG_EXT
    @test ext !== nothing

    P1 = M4Tiny.P1
    X1 = Matrix{Float64}(P1.X)
    y1 = M4Tiny.transformed(P1.y).ystar
    n = length(y1)
    m = 2
    tau2 = 0.25 / (P1.k^2 * m)
    bs = BARTSampler(
        X1, P1.y; ntrees = m, k = P1.k, sigest = P1.sigest, alpha = P1.alpha,
        beta = P1.beta, seed = 0
    )
    nu, lambda = bs.model.nu, bs.model.lambda
    prior = bart_prior(
        X1; leaf_sd = sqrt(tau2), ntrees = m, alpha = P1.alpha,
        beta = P1.beta
    )
    @test length(prior) == n
    @test occursin("bart_prior(20 rows, 1 predictors, 2 trees", sprint(show, prior))

    @model function regression(y, prior, nu, lambda)
        v ~ InverseGamma(nu / 2, nu * lambda / 2)
        f ~ prior
        y ~ MvNormal(f, v * I)
    end
    function conditional_v(values)
        f = values[@varname(f)]
        return InverseGamma((nu + n) / 2, (nu * lambda + sum(abs2, y1 .- f)) / 2)
    end
    model = regression(y1, prior, nu, lambda)
    sampler = Gibbs(:f => externalsampler(PGBART(prior)), :v => GibbsConditional(conditional_v))

    @testset "Gibbs with the noise variance: exact posterior" begin
        support = TreeReference.Support(
            X1, M4Tiny.midpoints(X1), P1.alpha, P1.beta,
            nothing, 1, ones(1)
        )
        probes = Matrix{Float64}(P1.probes)
        reference = EnsembleReference.posterior(support, y1, m, tau2, nu, lambda, probes)
        # The probes lie in the leaves of rows 1 (x = 0), 6 (x = 1) and 16
        # (x = 3) in every tree of the support, so f there is f at a probe.
        rows = [1, 6, 16]
        nbatches, nlength = 40, 1_000
        chain = Turing.sample(
            Xoshiro(2026112911), model, sampler, 500 + nbatches * nlength;
            progress = false
        )
        fs = vec(chain[@varname(f)])[501:end]
        vs = vec(chain[@varname(v)])[501:end]
        bm = zeros(nbatches, 2 * length(rows) + 1)
        for b in 1:nbatches, t in ((b - 1) * nlength + 1):(b * nlength)
            f = fs[t]
            bm[b, 1:3] .+= f[rows]
            bm[b, 4:6] .+= f[rows] .^ 2
            bm[b, 7] += 1 / vs[t]
        end
        bm ./= nlength
        estimate, mcse = m3_batch_summary(bm)
        target = vcat(reference.probe_mean, reference.probe_second, reference.mean_precision)
        z = abs.(estimate .- target) ./ mcse
        if get(ENV, "BART_TEST_PROGRESS", "false") == "true"
            println(
                stderr, "  PGBART in Turing's Gibbs: |z| ", round.(z; digits = 2),
                ", se ", round.(mcse; digits = 4)
            )
        end
        @test maximum(z) <= 5
        @test all(mcse[1:6] .<= 0.01)
        @test mcse[7] <= 0.02 * reference.mean_precision
        # Every draw of f is a sum of trees: constant on each value of x.
        @test all(f -> all(f[i] == f[5 * ((i - 1) ÷ 5) + 1] for i in 1:n), fs[1:100])
    end

    @testset "reproducibility, initialization and refusals" begin
        a = Turing.sample(Xoshiro(5), model, sampler, 30; progress = false)
        b = Turing.sample(Xoshiro(5), model, sampler, 30; progress = false)
        @test vec(a[@varname(f)]) == vec(b[@varname(f)])
        @test vec(a[@varname(v)]) == vec(b[@varname(v)])

        # PGBART alone on a non-Gaussian model.
        counts = [0, 1, 0, 2, 1, 3, 2, 1, 4, 2, 3, 6, 4, 7, 5, 3, 6, 5, 4, 6]
        @model function poisson(y, prior)
            f ~ prior
            y ~ product_distribution(Poisson.(exp.(f)))
        end
        chain = Turing.sample(
            Xoshiro(6), poisson(counts, prior),
            externalsampler(PGBART(prior; nparticles = 5, batch = 1)), 50; progress = false
        )
        @test length(vec(chain[@varname(f)])) == 50

        spl = PGBART(prior; nparticles = 4)
        @test occursin(
            "nparticles = 4, batch = 2, leaf_refresh = :elliptical_slice",
            sprint(show, spl)
        )
        @test_throws ArgumentError PGBART(InverseGamma(1, 1))
        @test_throws ArgumentError PGBART(prior; nparticles = 1)
        @test_throws ArgumentError PGBART(prior; batch = 3)
        @test_throws ArgumentError PGBART(prior; leaf_refresh = :mh)
        @test_throws ArgumentError PGBART(prior; leaf_proposal = :mh)
        # Initial trees: a cached prior draw, a constant, nothing else.
        x = rand(Xoshiro(7), prior)
        trees = ext._initial_trees(spl, x)
        g = sum(
            begin
                v = zeros(n)
                BART._pg_tree_values!(v, state)
            end for state in trees
        )
        @test g ≈ x
        constant = ext._initial_trees(spl, fill(0.6, n))
        @test all(state -> state.tree.value[1] == 0.3 && state.tree.nleaves == 1, constant)
        @test_throws ArgumentError ext._initial_trees(spl, collect(1.0:n))
        @test_throws ArgumentError ext._initial_trees(spl, zeros(n + 1))
        # The variable must be the sampler's alone.
        density = AbstractMCMC.LogDensityModel(PGTestDensity(n))
        _, state = AbstractMCMC.step(Xoshiro(8), density, spl; initial_params = fill(0.0, n))
        @test AbstractMCMC.getparams(state) == zeros(n)
        _, state = AbstractMCMC.step(Xoshiro(8), density, spl, state)
        @test AbstractMCMC.setparams!!(density, state, AbstractMCMC.getparams(state)) === state
        @test_throws ArgumentError AbstractMCMC.setparams!!(
            density, state,
            AbstractMCMC.getparams(state) .+ 1
        )
        @test_throws ArgumentError AbstractMCMC.step(
            Xoshiro(8),
            AbstractMCMC.LogDensityModel(PGTestDensity(n + 1)), spl
        )
        @test ext.Distributions.logpdf(prior, x) == 0
        # Two variables in the PGBART block are refused.
        @test_throws Exception Turing.sample(
            Xoshiro(9), model,
            Gibbs((:f, :v) => externalsampler(PGBART(prior))), 2; progress = false
        )
    end
end
