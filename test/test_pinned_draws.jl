# M6: pinned draws. Optimisation must not change what the sampler draws for a
# given seed. Each configuration below runs a short chain and digests, sweep
# by sweep, the noise variance, the fit at a few probe rows, the number of
# leaves of every tree and the move counters, and then (through `bart`) the
# retained draws of a fit. The digests were recorded before the M6
# optimisations on the recording platform below, and every optimisation that
# is meant to be bit-identical must leave them unchanged. A digest is moved
# only by a deliberate, documented change of the arithmetic, never to make
# this test pass (design note milestones/m6-performance).
#
# Every value is written as the hexadecimal bit pattern of the number, so a
# change in the last bit of any draw changes the digest.

const _PINNED_PLATFORM = (Sys.ARCH === :aarch64 && Sys.isapple())

function _pinned_problem(; n = 150, p = 6, seed = 20261128)
    rng = BART.Xoshiro(seed)
    X = rand(rng, n, p)
    # Friedman 1 on the first five columns, with a few ties in the last one
    # so that binned columns with repeated values are exercised.
    X[:, p] .= round.(X[:, p] .* 7) ./ 7
    f = 10 .* sin.(pi .* X[:, 1] .* X[:, 2]) .+ 20 .* (X[:, 3] .- 0.5) .^ 2 .+
        10 .* X[:, 4] .+ 5 .* X[:, 5]
    y = f .+ randn(rng, n)
    probes = X[1:4, :]
    return (X = X, y = y, probes = probes)
end

function _digest_bits!(io::IO, x::AbstractFloat)
    return print(io, string(reinterpret(Unsigned, x); base = 16), ',')
end
_digest_bits!(io::IO, x::Integer) = print(io, x, ',')

# Digest of `nsweeps` sweeps of one sampler.
function _pinned_sampler_digest(make; nsweeps = 40)
    sampler = make()
    problem = _pinned_problem()
    io = IOBuffer()
    for _ in 1:nsweeps
        sample!(sampler, 1)
        _digest_bits!(io, sampler.sigma2)
        for value in predict(sampler, problem.probes)
            _digest_bits!(io, value)
        end
        for state in sampler.trees
            _digest_bits!(io, state.tree.nleaves)
        end
        for value in values(move_counts(sampler))
            _digest_bits!(io, value)
        end
        if sampler.split.dirichlet
            for value in split_state(sampler).probabilities
                _digest_bits!(io, value)
            end
        end
        println(io)
    end
    return bytes2hex(sha256(take!(io)))
end

function _pinned_fit_digest(fit, probes)
    io = IOBuffer()
    for value in vec(fit.sigma)
        _digest_bits!(io, value)
    end
    for value in vec(predict(fit, probes; draws = true))
        _digest_bits!(io, value)
    end
    foreach(v -> _digest_bits!(io, v), fit.fitted_mean)
    foreach(v -> _digest_bits!(io, v), fit.fitted_sd)
    foreach(v -> _digest_bits!(io, v), fit.nleaves)
    foreach(v -> _digest_bits!(io, v), fit.varcounts)
    return bytes2hex(sha256(take!(io)))
end

# The noise scale is supplied: the least-squares default goes through LAPACK,
# whose last bit depends on vectorization (and so on `--check-bounds`), and
# this test is about the sampler.
const _PINNED_CONFIGS = let P = _pinned_problem()
    X, y = P.X, P.y
    w = collect(range(0.5, 2.0; length = length(y)))
    labels = y .> 14.0
    [
        "native default" => () -> BARTSampler(X, y; sigest = 1.1, ntrees = 20, seed = 11),
        "native min_leaf_n = 5" => () -> BARTSampler(
            X, y; sigest = 1.1, ntrees = 20, seed = 12,
            min_leaf_n = 5
        ),
        "native max_depth = 3" => () -> BARTSampler(
            X, y; sigest = 1.1, ntrees = 20, seed = 13,
            max_depth = 3
        ),
        "precision weights" => () -> BARTSampler(
            X, y; sigest = 1.1, ntrees = 20, seed = 14,
            weights = w
        ),
        "change and swap" => () -> BARTSampler(
            X, y; sigest = 1.1, ntrees = 20, seed = 15,
            change_weight = 0.3, swap_weight = 0.2
        ),
        "globally conditioned (dbarts grid)" => () -> BARTSampler(
            X, y; sigest = 1.1, ntrees = 20,
            seed = 16, constraint_policy = :globally_conditioned_prior,
            variable_mass = :uniform_all_variables, min_leaf_n = 5
        ),
        "Dirichlet split prior" => () -> BARTSampler(
            X, y; sigest = 1.1, ntrees = 20, seed = 17,
            split_prior = DirichletSplitPrior()
        ),
        "probit" => () -> BARTSampler(
            X, labels; ntrees = 20, seed = 18,
            outcome = ProbitOutcome()
        ),
        "Float32" => () -> BARTSampler(X, y; sigest = 1.1, ntrees = 20, seed = 19, float_type = Float32),
    ]
end

# Recorded on the recording platform (Apple M3 Pro, macOS 26, Julia 1.13.4)
# before the M6 optimisations, at commit d4e6dad; identical with and without
# `--check-bounds=yes`.
const _PINNED_SAMPLER_DIGESTS = Dict{String, String}(
    "native default" => "05c87fbae8252fe1a17fd4eb055f69591f9726dd5861e7247a86cacc6b910373",
    "native min_leaf_n = 5" => "d6cc221a884e815eb1bb9eb057f96fec36d30109edecbbfcd0e7f256bdad05d2",
    "native max_depth = 3" => "5b893cd3103a4053161468dd4999021de9feaf155f153e5bab000fe68af77725",
    "precision weights" => "feb4c9de7ead66a2c70a50435d52dc5edb09176a94480e0bb13206a19735817e",
    "change and swap" => "7dd9d5549f8b40769e7cf2cd82bee0ec690eead54d0f431c08761579f5ae3153",
    "globally conditioned (dbarts grid)" => "7e055036a8bc7c948ca73065e018a900f6445c6515570835b02a88647861dc80",
    "Dirichlet split prior" => "9a881b527b8949e1f23fa595c0a6ec36b740dcd57979df85d10385e6f2bea957",
    "probit" => "b75e8fec74ad76cb419d6f67a9b092d871280f06c1e610b3e08a96025ebd6573",
    "Float32" => "cc72336a07f268bbb9f9bdc4d36f61b2699d16a71343e910ff6c96dc16e599be",
)
const _PINNED_FIT_DIGEST = "24228cb7dfaf13083556e5ace1a43393bfcb015fabcb3c8b3685feeac2e27ea7"

@testset "Pinned draws (M6 bit-identity guard)" begin
    P = _pinned_problem()
    for (name, make) in _PINNED_CONFIGS
        digest = _pinned_sampler_digest(make)
        # Deterministic in any case: the same seed gives the same digest.
        @test digest == _pinned_sampler_digest(make)
        if _PINNED_PLATFORM && haskey(_PINNED_SAMPLER_DIGESTS, name)
            @test digest == _PINNED_SAMPLER_DIGESTS[name]
        end
        get(ENV, "BART_PRINT_PINNED", "false") == "true" &&
            println("    \"", name, "\" => \"", digest, "\",")
    end
    fit = bart(
        P.X, P.y; sigest = 1.1, ntrees = 20, nburn = 20, nsave = 30, nchains = 2, seed = 21,
        retain = (:trees, :fitted)
    )
    digest = _pinned_fit_digest(fit, P.probes)
    if _PINNED_PLATFORM && !isempty(_PINNED_FIT_DIGEST)
        @test digest == _PINNED_FIT_DIGEST
    end
    get(ENV, "BART_PRINT_PINNED", "false") == "true" && println("    fit => \"", digest, "\"")
end
