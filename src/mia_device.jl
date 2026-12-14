# Prediction of an MIA fit on a KernelAbstractions device (backlog gap 21;
# bartMachine 1.4.2 added GPU prediction). Own design from the package's MIA
# tree representation (mia.jl, `_MIAForests`) and the rule of the approved
# specification design note specs/bartmachine ("Rules", "Missing data"): a
# present value goes left when `x_j <= c`, a missing value follows the rule's
# direction. Provenance: design note provenance/mia-device-prediction.
#
# Routing is made exact on every device by replacing each comparison of
# floats by a comparison of integers. For each model-matrix column `j` let
# `u_j` be the sorted distinct split values of the forest in that column
# (signed zeros merged). A rule `(j, c)` becomes `(j, k)` with `u_j[k] == c`,
# and a value `x` becomes its rank `r(x) = min{i : u_j[i] >= x}` (one past the
# end when `x` exceeds every split value; 0 when `x` is missing). Then
#
#     x <= u_j[k]  if and only if  r(x) <= k,
#
# since `x <= u_j[k]` puts `k` in the set whose minimum is `r(x)`, and
# `r(x) <= k` gives `u_j[k] >= u_j[r(x)] >= x`. The ranks are computed on the
# host in Float64, so every row takes the path it takes in `predict` on the
# host, on every device and in every float type. The only floating-point
# work on the device is the sum over trees of the leaf values, made in tree
# order from zero in the float type `T`: in Float64 it is the host's sum,
# bit for bit; in Float32 (Metal) it is the host's Float32 sum bit for bit,
# and it differs from the Float64 sum by at most `(γ32_m + γ64_m) Σ_t |v_t|`
# (`γ_m = m u / (1 - m u)`, `u` the unit roundoff, `v_t` the leaf values on
# the row's path), the bound of Higham (2002), section 4.2, with one extra
# rounding of each leaf value to Float32.

# The forests of an MIA fit and the rows of a model matrix in that integer
# form, with leaf values in `T`. Draw `(d, c)` is column `(c - 1) nsave + d`
# of `start`.
struct _MIAEncoded{T}
    rank::Matrix{Int32}       # nrows × p
    var::Vector{Int32}
    cutrank::Vector{Int32}    # 0 at a leaf
    missleft::Vector{UInt8}
    left::Vector{Int32}
    right::Vector{Int32}
    value::Vector{T}
    start::Matrix{Int32}      # ntrees × (nsave nchains)
end

function _mia_encode(fit::MIAFit, X::Matrix{Float64}, ::Type{T}) where {T}
    f = fit.forests
    nnodes = length(f.var)
    nnodes < typemax(Int32) || throw(
        ArgumentError(
            "the fit has $nnodes tree nodes, more than device prediction indexes (2^31 - 1)"
        )
    )
    p = size(X, 2)
    internal = [k for k in 1:nnodes if f.left[k] != 0]
    # `+ 0.0` turns -0.0 into 0.0; `<=` does not distinguish them, `isless` does.
    splits = [Float64[] for _ in 1:p]
    for k in internal
        push!(splits[f.var[k]], f.cut[k] + 0.0)
    end
    splits = [unique!(sort!(s)) for s in splits]
    cutrank = zeros(Int32, nnodes)
    for k in internal
        cutrank[k] = Int32(searchsortedfirst(splits[f.var[k]], f.cut[k] + 0.0))
    end
    rank = Matrix{Int32}(undef, size(X))
    for j in 1:p, i in axes(X, 1)
        x = X[i, j]
        rank[i, j] = isnan(x) ? Int32(0) : Int32(searchsortedfirst(splits[j], x + 0.0))
    end
    start = Matrix{Int32}(reshape(f.start, fit.ntrees, fit.nsave * fit.nchains))
    return _MIAEncoded{T}(
        rank, f.var, cutrank, UInt8.(f.missleft), f.left, f.right,
        Vector{T}(f.value), start
    )
end

# The sum of trees of every draw at every row, `nrows × ndraws` in `T`, on the
# host: the reference of the device kernel (same routing, same order).
function _mia_encoded_values(enc::_MIAEncoded{T}) where {T}
    nrows = size(enc.rank, 1)
    ntrees, ndraws = size(enc.start)
    out = Matrix{T}(undef, nrows, ndraws)
    @inbounds for d in 1:ndraws, i in 1:nrows
        s = zero(T)
        for t in 1:ntrees
            k = Int(enc.start[t, d])
            node = k
            while enc.left[node] != 0
                r = enc.rank[i, enc.var[node]]
                goleft = r == 0 ? enc.missleft[node] != 0 : r <= enc.cutrank[node]
                node = k + Int(goleft ? enc.left[node] : enc.right[node])
            end
            s += enc.value[node]
        end
        out[i, d] = s
    end
    return out
end

# The extension adds a method for KernelAbstractions backends.
function _mia_device_values(device, enc::_MIAEncoded)
    device === nothing && return _mia_encoded_values(enc)
    throw(
        ArgumentError(
            "device = $(repr(device)) is not supported: pass nothing for the " *
                "host, or a KernelAbstractions backend after loading its package (for example " *
                "`using KernelAbstractions` and `device = KernelAbstractions.CPU()`, or `using Metal` " *
                "and `device = Metal.MetalBackend()` with float_type = Float32)"
        )
    )
end

function _mia_check_float_type(float_type)
    float_type in (Float64, Float32) || throw(
        NotImplementedError(
            "float_type",
            repr(float_type), "Float64, Float32"
        )
    )
    return float_type
end

# The forest values `nrows × nsave × nchains` in Float64: the host path of
# `predict` when `device = nothing` and `float_type = Float64` (the default,
# unchanged), the encoded path otherwise.
function _mia_values(fit::MIAFit, X::Matrix{Float64}, device, float_type)
    T = _mia_check_float_type(float_type)
    device === nothing && T === Float64 && return _mia_forest_values(fit, X)
    values = _mia_device_values(device, _mia_encode(fit, X, T))
    return reshape(Matrix{Float64}(values), size(X, 1), fit.nsave, fit.nchains)
end
