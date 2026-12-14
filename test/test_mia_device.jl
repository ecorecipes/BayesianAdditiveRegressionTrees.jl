# Backlog gap 21: prediction of an MIA fit on a KernelAbstractions device
# (src/mia_device.jl and the kernel in
# ext/BayesianAdditiveRegressionTreesKernelAbstractionsExt.jl). Metal is
# tested in test/gpu/test_metal.jl. The claims:
#
# - the integer-rank routing takes every row through the host's path: the
#   encoded host sums equal `_mia_forest_values` bit for bit, also at values
#   equal to a split value, at -0.0 against a split at 0.0, beyond the range
#   and at missing values in columns with and without training missingness;
# - on the KernelAbstractions CPU backend, Float64 prediction equals the host
#   `predict` and `fitted` bit for bit, and Float32 prediction equals the host
#   Float32 path bit for bit;
# - Float32 differs from Float64 by at most (γ32(m) + γ64(m)) Σ|v_t| per draw
#   on the forest's scale;
# - an unknown device or float type is an error.

using KernelAbstractions: KernelAbstractions
using Random: Xoshiro

const MIAD_KA = KernelAbstractions

function miad_data(seed, n)
    rng = Xoshiro(seed)
    X = Matrix{Union{Missing, Float64}}(round.(rand(rng, n, 4); digits = 2))
    X[1:5, 3] .= 0.0
    X[rand(rng, n) .< 0.25, 2] .= missing
    y = [(ismissing(X[i, 2]) ? 1.0 : 3X[i, 2]) + X[i, 1] - X[i, 3] for i in 1:n] .+
        0.2 .* randn(rng, n)
    return X, y
end

# New rows that stress the routing: every split value of the forest in its
# column, -0.0, values beyond the range and missing values in every column.
function miad_new_rows(fit, seed)
    rng = Xoshiro(seed)
    f = fit.forests
    p = length(fit.input_names)
    rows = Vector{Vector{Union{Missing, Float64}}}()
    for k in eachindex(f.var)
        f.left[k] == 0 && continue
        j = f.var[k]
        j <= p || continue
        r = Vector{Union{Missing, Float64}}(rand(rng, p))
        r[j] = f.cut[k]
        push!(rows, r)
        length(rows) >= 400 && break
    end
    for x in (-0.0, 0.0, -5.0, 5.0, prevfloat(0.0), nextfloat(0.0))
        for j in 1:p
            r = Vector{Union{Missing, Float64}}(rand(rng, p))
            r[j] = x
            push!(rows, r)
        end
    end
    for j in 1:p
        r = Vector{Union{Missing, Float64}}(rand(rng, p))
        r[j] = missing
        push!(rows, r)
    end
    return permutedims(reduce(hcat, rows))
end

miad_gamma(m, ::Type{T}) where {T} = m * (eps(T) / 2) / (1 - m * (eps(T) / 2))

@testset "MIA prediction on a device (gap 21)" begin
    cpu = MIAD_KA.CPU()
    X, y = miad_data(5, 240)
    gaussian = bart_mia(
        X, y; ntrees = 25, nburn = 40, nsave = 20, nchains = 2, seed = 11,
        missing_indicators = true
    )
    probit = bart_mia(
        X, Float64.(y .> sort(y)[end ÷ 2]); outcome = ProbitOutcome(),
        ntrees = 15, nburn = 40, nsave = 15, seed = 12
    )
    for fit in (gaussian, probit)
        Xnew = miad_new_rows(fit, 3)
        M = BART._mia_new_rows(fit.design, Xnew)
        @testset "$(fit.outcome): integer routing is the host's" begin
            enc = BART._mia_encode(fit, M, Float64)
            host = BART._mia_forest_values(fit, M)
            @test BART._mia_encoded_values(enc) == reshape(host, size(M, 1), :)
            # -0.0 and 0.0 have one rank; a value equal to a split goes left.
            fit === gaussian && @test any(==(0.0), fit.forests.cut)
            @test BART._mia_values(fit, M, nothing, Float64) == host
        end
        @testset "$(fit.outcome): KernelAbstractions CPU backend, bit for bit" begin
            host = predict(fit, Xnew; draws = true)
            @test predict(fit, Xnew; draws = true, device = cpu) == host
            @test predict(fit, Xnew; device = cpu) == predict(fit, Xnew)
            @test fitted(fit; device = cpu) == fitted(fit)
            h32 = predict(fit, Xnew; draws = true, float_type = Float32)
            @test predict(fit, Xnew; draws = true, device = cpu, float_type = Float32) == h32
            @test fitted(fit; device = cpu, float_type = Float32) ==
                fitted(fit; float_type = Float32)
        end
        @testset "$(fit.outcome): Float32 within the stated bound" begin
            v64 = BART._mia_encoded_values(BART._mia_encode(fit, M, Float64))
            v32 = BART._mia_device_values(cpu, BART._mia_encode(fit, M, Float32))
            enc = BART._mia_encode(fit, M, Float64)
            absenc = BART._MIAEncoded{Float64}(
                enc.rank, enc.var, enc.cutrank, enc.missleft,
                enc.left, enc.right, abs.(enc.value), enc.start
            )
            bound = (miad_gamma(fit.ntrees, Float32) + miad_gamma(fit.ntrees, Float64)) .*
                BART._mia_encoded_values(absenc)
            @test all(abs.(Float64.(v32) .- v64) .<= bound)
            # Float32 does differ, so the bound is exercised.
            @test Float64.(v32) != v64
        end
    end
    @testset "refusals" begin
        Xnew = X[1:3, :]
        @test_throws BART.NotImplementedError predict(gaussian, Xnew; float_type = Float16)
        @test_throws "is not supported" predict(gaussian, Xnew; device = :gpu)
        @test_throws "is not supported" fitted(gaussian; device = "metal")
    end
end
