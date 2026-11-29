# The M9 comparisons of the fixed-depth model with vector leaves
# (src/fixeddepth_mv.jl) with bartz 0.14.0, the engine it was ported from
# (lab/wiki/parity/bartz-multivariate.md):
#
# - P0 kernel parity: bartz's deterministic multivariate functions (the
#   stabilized Cholesky factor, the leaf terms, the likelihood terms and
#   ratio, the leaf draw given its normal variates, the Wishart draw given its
#   Bartlett factor, the default priors of its interface) against the
#   package's, in Float32 on identical inputs, compared by ULP distance.
# - P2 statistical equivalence: independent chains of both on the workloads of
#   test/reference/bartz-multivariate-manifest.json, screened by its rule.
#
# bartz runs through test/reference/adapters/bartz_multivariate.py in the
# virtual environment of test/reference/setup_bartz.sh. Loading this file
# needs no engine. Requires the package, JSON, SHA, StableRNGs, LinearAlgebra
# and the OracleRunner and ParitySupport modules to be loaded, and the
# BartzFixedDepth module (bartz_fixed_depth.jl) for the engine location.

module BartzMultivariate

using BayesianAdditiveRegressionTrees
using JSON
using LinearAlgebra: cholesky, Symmetric, Diagonal
using SHA: sha256
using StableRNGs: StableRNG
using ..OracleRunner
using ..ParitySupport
using ..BartzFixedDepth: BartzFixedDepth

const BART = BayesianAdditiveRegressionTrees
const HERE = @__DIR__
const ADAPTER = joinpath(HERE, "adapters", "bartz_multivariate.py")
const MANIFEST_PATH = joinpath(HERE, "bartz-multivariate-manifest.json")

available() = BartzFixedDepth.available()

function run_adapter(command::AbstractString, request; dir = mktempdir())
    request_path = joinpath(dir, "$command-request.json")
    result_path = joinpath(dir, "$command-result.json")
    open(io -> JSON.print(io, request), request_path, "w")
    executable = BartzFixedDepth.python()
    run(pipeline(`$executable -I $ADAPTER $command $request_path $result_path`;
        stderr = stderr))
    return JSON.parsefile(result_path)
end

f32bits(x::Float32) = Int(reinterpret(UInt32, x))
bitsf32(b) = reinterpret(Float32, UInt32(b))
f32matrix(bits) = Float32[bitsf32(bits[i][j]) for i in eachindex(bits), j in eachindex(bits[1])]
matrixbits(M::AbstractMatrix{Float32}) = [[f32bits(M[i, j]) for j in axes(M, 2)] for i in axes(M, 1)]

# ─── Workloads ──────────────────────────────────────────────────────────────

manifest() = JSON.parsefile(MANIFEST_PATH)

"""
    workload(entry) -> NamedTuple

The data of a manifest workload, from its generator: `X` (`n x p`), `Y`
(`n x K`), `kinds`, `probes` and the SHA-256 of the bytes of `X`, `Y` and
`probes` (to compare with the manifest's `data_sha256`).
"""
function workload(entry::AbstractDict)
    rng = StableRNG(entry["generator_seed"])
    id = entry["id"]
    if startswith(id, "mv_continuous")
        n, p = 300, 3
        X = rand(rng, n, p)
        f1 = 2 .* sin.(pi .* X[:, 1])
        f2 = X[:, 2] .+ (X[:, 1] .> 0.5)
        L = cholesky(Symmetric([0.25 0.1; 0.1 0.16])).L
        E = permutedims(L * randn(rng, 2, n))
        Y = hcat(f1, f2) .+ E
        kinds = [:continuous, :continuous]
        probes = [0.25 0.5 0.5; 0.75 0.2 0.5; 0.5 0.9 0.1]
    elseif startswith(id, "mixed")
        n, p = 400, 3
        X = rand(rng, n, p)
        f1 = 2 .* X[:, 1] .- 1 .+ X[:, 3]
        f2 = 1.5 .* (X[:, 2] .> 0.5) .- 0.75
        y1 = f1 .+ 0.3 .* randn(rng, n)
        y2 = Float64.(f2 .+ randn(rng, n) .> 0)
        Y = hcat(y1, y2)
        kinds = [:continuous, :binary]
        probes = [0.2 0.25 0.5; 0.8 0.75 0.5; 0.5 0.5 0.9]
    else
        error("unknown workload $id")
    end
    digest = bytes2hex(sha256(vcat(reinterpret(UInt8, vec(X)), reinterpret(UInt8, vec(Y)),
        reinterpret(UInt8, vec(probes)))))
    return (X = X, Y = Y, kinds = kinds, probes = probes, data_sha256 = digest)
end

end # module
