# Exact detection of the ridge directions shared by a forest and random
# effects (design note specs/rfx-level-ridge-and-detection, section 3; the
# provenance record is design note provenance/rfx-level-ridge-and-detection).
#
# Written for this package from that note; no engine source was read.
#
# On the training rows, the forest-side parameters reach the likelihood
# through the columns of Phi (n x a): [1] for constant leaves, the leaf basis
# Z, [1 B] for bcf with a fixed coding, [1 z] for bcf under adaptive coding
# (coding-free coordinates). The random effects reach it through the basis W
# (n x k). A shift a c of the forest (every leaf of tree t by w_t a c) and
# -u c of the random effects leaves every training row unchanged exactly when
#
#     Phi a = W u   on every training row,                                (N)
#
# and the forest sides of these pairs form A_S = {a : Phi a in span(W)}.
#
# Every finite Float64 is a dyadic rational, so Rational{BigInt}(x) == x and
# every decision below is exact, in real arithmetic on the stored values, with
# no tolerance (M-2 of the note):
#
# 1. Phi must have full column rank, or the span rule does not run.
# 2. N = null([Phi  -W]), found exactly (`_ridge_nullspace`): floating point
#    proposes rows, exact arithmetic decides.
# 3. The canonical basis of A_S: the nonzero rows of the reduced row echelon
#    form (RREF) of the forest sides of N's basis. It does not depend on how N
#    was computed, and every unit vector e_r in A_S is one of its rows.
# 4. u for each a_i: the exact-column rule (a_i = e_r and a column W_j equal to
#    Phi_r on every training row: u = e_j, the smallest such j); otherwise the
#    unique solution of W u = Phi a_i supported on the pivot columns of W's
#    exact RREF.
# 6. A direction that is not a vector of Float64 values is rescaled by its
#    lcm, gcd and a power of two; one that is still not representable is
#    dropped.
# 7. W u_i = Phi a_i is verified exactly on every training row.
#
# Steps 5 (coverage of the directions the exact-column rules already find)
# and 8 (the early exit) are per model, below.

const _BigQ = Rational{BigInt}

# The number of times a model's detection entered M-2 (the span rule) past
# its early exit, for the tests of the early exit (design note
# specs/rfx-level-ridge-and-detection, 3.2 step 8).
const _RIDGE_SPAN_ENTRIES = Threads.Atomic{Int}(0)

# The distinct rows of a matrix, in the order of their first appearance
# (spans do not see multiplicity).
function _ridge_distinct_rows(M::AbstractMatrix{Float64})
    seen = Set{Vector{Float64}}()
    keep = Int[]
    for i in axes(M, 1)
        row = M[i, :]
        row in seen && continue
        push!(seen, row)
        push!(keep, i)
    end
    return M[keep, :]
end

# In-place reduced row echelon form over the rationals; the pivot columns.
# Rows past the last pivot are zero on return.
function _ridge_rref!(A::AbstractMatrix{_BigQ})
    nr, nc = size(A)
    pivots = Int[]
    row = 1
    for col in 1:nc
        row > nr && break
        p = findfirst(i -> !iszero(A[i, col]), row:nr)
        p === nothing && continue
        p += row - 1
        if p != row
            for j in 1:nc
                A[row, j], A[p, j] = A[p, j], A[row, j]
            end
        end
        lead = A[row, col]
        for j in 1:nc
            A[row, j] /= lead
        end
        for i in 1:nr
            (i == row || iszero(A[i, col])) && continue
            factor = A[i, col]
            for j in 1:nc
                A[i, j] -= factor * A[row, j]
            end
        end
        push!(pivots, col)
        row += 1
    end
    return pivots
end

# A basis (columns) of the null space of the rational matrix S (r x m).
function _ridge_exact_null(S::AbstractMatrix{_BigQ}, m::Int)
    A = Matrix{_BigQ}(S)
    pivots = size(A, 1) == 0 ? Int[] : _ridge_rref!(A)
    free = setdiff(1:m, pivots)
    N = zeros(_BigQ, m, length(free))
    for (c, f) in enumerate(free)
        N[f, c] = 1
        for (i, p) in enumerate(pivots)
            N[p, c] = -A[i, f]
        end
    end
    return N
end

# The primitive integer vector along a rational vector (lcm of the
# denominators, then gcd of the numerators).
function _ridge_primitive(v::AbstractVector{_BigQ})
    L = mapreduce(denominator, lcm, v; init = big(1))
    ints = [numerator(x) * (L ÷ denominator(x)) for x in v]
    g = mapreduce(abs, gcd, ints; init = big(0))
    g == 0 && return ints
    return [x ÷ g for x in ints]
end

# A dyadic rational as a Float64, or nothing when it is not exactly one.
function _ridge_float(x::_BigQ)
    d = denominator(x)
    ispow2(d) || return nothing
    nm = numerator(x)
    fn = Float64(nm)
    (isfinite(fn) && BigInt(fn) == nm) || return nothing
    f = ldexp(fn, -(ndigits(d; base = 2) - 1))
    _BigQ(f) == x || return nothing
    return f
end

@inline function _ridge_two_sum(a::Float64, b::Float64)
    s = a + b
    bb = s - a
    return (s, (a - (s - bb)) + (b - bb))
end

#     _ridge_dot_is_zero(row, v, terms, expansion) -> Bool or nothing
#
# Whether sum_j row[j] v[j] is exactly zero, by error-free transformations:
# every product is split exactly into p + e (TwoProduct by `fma`) and the
# terms are accumulated exactly into a nonoverlapping expansion
# (Shewchuk's Grow-Expansion with TwoSum), whose sum is zero exactly when
# every component is. `nothing` when a product is outside the range where
# TwoProduct is exact (underflow or overflow); the caller then decides in
# exact rational arithmetic. `terms` and `expansion` are scratch vectors.
function _ridge_dot_is_zero(
        row::AbstractVector{Float64}, v::AbstractVector{Float64},
        terms::Vector{Float64}, expansion::Vector{Float64}
    )
    empty!(terms)
    for j in eachindex(row, v)
        x, y = row[j], v[j]
        (iszero(x) || iszero(y)) && continue
        p = x * y
        (isfinite(p) && 0x1p-900 <= abs(p) <= 0x1p1000) || return nothing
        push!(terms, p, fma(x, y, -p))
    end
    empty!(expansion)
    for t in terms
        q = t
        for k in eachindex(expansion)
            q, expansion[k] = _ridge_two_sum(q, expansion[k])
        end
        push!(expansion, q)
    end
    return all(iszero, expansion)
end

# The same decision in exact rational arithmetic.
_ridge_dot_is_zero_exact(row::AbstractVector{Float64}, v::AbstractVector) =
    iszero(sum(_BigQ(row[j]) * v[j] for j in eachindex(row, v); init = zero(_BigQ)))

# Rows of the distinct-row matrix D whose floating-point pivoted QR proposes
# them as independent (a proposal only: exact arithmetic decides).
function _ridge_propose(D::AbstractMatrix{Float64})
    size(D, 1) == 0 && return Int[]
    F = qr!(Matrix(permutedims(D)), ColumnNorm())
    R = F.R
    r = min(size(R)...)
    r == 0 && return Int[]
    top = abs(R[1, 1])
    top == 0 && return Int[]
    tol = max(size(D)...) * eps(Float64) * top
    rank = count(i -> abs(R[i, i]) > tol, 1:r)
    return F.p[1:rank]
end

#     _ridge_nullspace(M; proposal = nothing) -> Matrix{Rational{BigInt}}
#
# A basis (columns) of the null space of the Float64 matrix M, exactly
# (design note specs/rfx-level-ridge-and-detection, 3.3). On the distinct
# rows of M: the rows of a floating-point proposal (pivoted QR, or
# `proposal`, indices of the distinct rows in the order of their first
# appearance, for the tests) give a candidate null space in exact arithmetic;
# every distinct row is then checked exactly against its basis
# (`_ridge_dot_is_zero`, exact rational arithmetic where that cannot decide),
# and the first row that fails joins the selected rows. Each such row raises
# the exact rank of the selection, so there are at most `size(M, 2)` rounds,
# and the result is the exact null space whatever the proposal was. A row
# that annihilates a candidate space annihilates every later one (a
# subspace), so the check resumes at the failing row.
function _ridge_nullspace(M::AbstractMatrix{Float64}; proposal = nothing)
    m = size(M, 2)
    D = _ridge_distinct_rows(M)
    selected = proposal === nothing ? _ridge_propose(D) : collect(Int, proposal)
    terms = Float64[]
    expansion = Float64[]
    start = 1
    while true
        N = _ridge_exact_null(_BigQ.(D[selected, :]), m)
        size(N, 2) == 0 && return N
        ints = [_ridge_primitive(view(N, :, c)) for c in axes(N, 2)]
        floats = [all(x -> abs(x) <= big(2)^53, v) ? Float64.(v) : nothing for v in ints]
        failed = 0
        for i in start:size(D, 1)
            row = view(D, i, :)
            for c in eachindex(ints)
                iz = floats[c] === nothing ? nothing :
                    _ridge_dot_is_zero(row, floats[c], terms, expansion)
                iz === nothing && (iz = _ridge_dot_is_zero_exact(row, ints[c]))
                if !iz
                    failed = i
                    break
                end
            end
            failed > 0 && break
        end
        failed == 0 && return N
        push!(selected, failed)
        start = failed
    end
    return
end

# The exact rank of a Float64 matrix.
_ridge_rank(M::AbstractMatrix{Float64}) = size(M, 2) - size(_ridge_nullspace(M), 2)

#     _ridge_check(Phi, W, a, u)
#
# Step 7: W u = Phi a exactly on every training row; a failure is a defect of
# the detection, never a property of the data.
function _ridge_check(
        Phi::AbstractMatrix{Float64}, W::AbstractMatrix{Float64},
        a::Vector{Float64}, u::Vector{Float64}
    )
    D = _ridge_distinct_rows(hcat(Phi, -W))
    v = vcat(a, u)
    terms = Float64[]
    expansion = Float64[]
    for i in axes(D, 1)
        row = view(D, i, :)
        iz = _ridge_dot_is_zero(row, v, terms, expansion)
        iz === nothing && (iz = _ridge_dot_is_zero_exact(row, _BigQ.(v)))
        iz || error(
            "internal error in the ridge detection: W u != Phi a on a training " *
                "row for a = $a, u = $u"
        )
    end
    return nothing
end

# A direction (a, u) of (N) in Float64, and how step 4 found it: `:column`
# by the exact-column rule, `:span` by the general solution.
struct _RidgeDirection
    a::Vector{Float64}
    u::Vector{Float64}
    kind::Symbol
end

# The smallest column of W equal to column r of Phi on every training row, or
# nothing (exact equality of whole Float64 columns).
_ridge_equal_column(Phi::AbstractMatrix{Float64}, W::AbstractMatrix{Float64}, r::Int) =
    findfirst(j -> view(W, :, j) == view(Phi, :, r), axes(W, 2))

#     _ridge_span(Phi, W; proposal = nothing) -> (; full_rank, dim, directions, dropped)
#
# M-2 (steps 1 to 4, 6 and 7 of the file header): whether Phi has full column
# rank (otherwise nothing else is computed), dim S, the representable
# directions in RREF order with their kind, and the number dropped as not
# representable.
function _ridge_span(
        Phi::AbstractMatrix{Float64}, W::AbstractMatrix{Float64};
        proposal = nothing
    )
    size(Phi, 1) == size(W, 1) || throw(
        DimensionMismatch(
            "Phi has $(size(Phi, 1)) rows and W $(size(W, 1))"
        )
    )
    a, k = size(Phi, 2), size(W, 2)
    none = _RidgeDirection[]
    size(_ridge_nullspace(Phi), 2) == 0 ||
        return (; full_rank = false, dim = 0, directions = none, dropped = 0)
    N = _ridge_nullspace(hcat(Phi, -W); proposal)
    R = permutedims(N)
    pivots = size(R, 1) == 0 ? Int[] : _ridge_rref!(R)
    rows = [i for i in eachindex(pivots) if pivots[i] <= a]
    isempty(rows) && return (; full_rank = true, dim = 0, directions = none, dropped = 0)
    # The rows that reduce a solution of W u = Phi a to the pivot columns of
    # W's RREF: a basis of null(W) in RREF with the column order reversed has
    # its pivots at W's non-pivot columns, one per row, zero in the others.
    NW = _ridge_nullspace(W)
    reducer = Tuple{Int, Vector{_BigQ}}[]
    if size(NW, 2) > 0
        B = permutedims(NW)[:, k:-1:1]
        for (i, p) in enumerate(_ridge_rref!(B))
            push!(reducer, (k + 1 - p, B[i, k:-1:1]))
        end
    end
    directions = _RidgeDirection[]
    dropped = 0
    for i in rows
        ai = R[i, 1:a]
        u0 = R[i, (a + 1):(a + k)]
        unit = count(!iszero, ai) == 1 ? findfirst(!iszero, ai) : nothing
        j = unit === nothing ? nothing : _ridge_equal_column(Phi, W, unit)
        if j !== nothing
            u = zeros(_BigQ, k)
            u[j] = 1
            kind = :column
        else
            u = copy(u0)
            for (np, row) in reducer
                coef = u[np]
                iszero(coef) && continue
                u .-= coef .* row
            end
            kind = :span
        end
        v = vcat(ai, u)
        f = map(_ridge_float, v)
        if any(isnothing, f)
            ints = _ridge_primitive(v)
            e = ndigits(maximum(abs, ints); base = 2) - 1
            f = map(x -> _ridge_float(_BigQ(x) / big(2)^e), ints)
        end
        if any(isnothing, f)
            dropped += 1
            continue
        end
        fa, fu = Float64.(f[1:a]), Float64.(f[(a + 1):(a + k)])
        _ridge_check(Phi, W, fa, fu)
        push!(directions, _RidgeDirection(fa, fu, kind))
    end
    return (; full_rank = true, dim = length(rows), directions, dropped)
end

# Whether the early exit of 3.2 step 8 holds: the forest sides of the
# directions main's exact-column rules found span `covered` dimensions, and
# dim A_S <= min(a, rank W). The exact rank of W is computed only when the
# number of columns does not already settle it (one nonzero column has rank
# one).
function _ridge_early_exit(covered::Int, a::Int, W::AbstractMatrix{Float64})
    k = size(W, 2)
    covered >= min(a, k) && return true
    rank = k == 1 ? (all(iszero, W) ? 0 : 1) : _ridge_rank(W)
    return covered >= min(a, rank)
end

# ─── Per model: coverage and the early exit (3.2 steps 5 and 8) ─────────────

#     _rfx_ridge_directions(Z, W, rule) -> (; A, U, kinds, record)
#
# The directions of the level translation of `bart_random_effects` and
# `bart_composite` (design note specs/rfx-level-ridge-and-detection, 4.1 and
# 5): `Z === nothing` for constant leaves (Phi = [1]), else the leaf basis.
# `rule` is `:span` (the exact-column rule, then M-2 for the rest), `:columns`
# (the exact-column rule only) or `:none`. The exact-column rule is M-1 for
# constant leaves (the smallest all-ones column of W) and, for a leaf basis,
# one pair (e_r, e_j) for each column r of Z equal to a column of W (the
# smallest j). A is the forest side (1 x d or p x d), U the random effects'
# (k x d), `kinds[i]` how direction i was found, and `record` the value of
# the fit's field: `:translation` when every direction is `:column`, `:span`
# when one is `:span`, `:none` without a direction.
function _rfx_ridge_directions(
        Z::Union{Nothing, AbstractMatrix{Float64}},
        W::AbstractMatrix{Float64}, rule::Symbol
    )
    n, k = size(W)
    Phi = Z === nothing ? ones(n, 1) : Z
    a = size(Phi, 2)
    found = _RidgeDirection[]
    if rule !== :none
        for r in 1:a
            j = _ridge_equal_column(Phi, W, r)
            j === nothing && continue
            ar, uj = zeros(a), zeros(k)
            ar[r] = 1.0
            uj[j] = 1.0
            push!(found, _RidgeDirection(ar, uj, :column))
        end
        if rule === :span && !_ridge_early_exit(length(found), a, W)
            Threads.atomic_add!(_RIDGE_SPAN_ENTRIES, 1)
            span = _ridge_span(Phi, W)
            covered = Set(findfirst(!iszero, d.a) for d in found)
            for d in span.directions
                unit = count(!iszero, d.a) == 1 && d.a[findfirst(!iszero, d.a)] == 1.0
                (unit && findfirst(!iszero, d.a) in covered) && continue
                push!(found, d)
            end
        end
    end
    A = zeros(a, length(found))
    U = zeros(k, length(found))
    for (i, d) in enumerate(found)
        A[:, i] .= d.a
        U[:, i] .= d.u
    end
    kinds = [d.kind for d in found]
    record = isempty(found) ? :none : any(==(:span), kinds) ? :span : :translation
    return (; A, U, kinds, record)
end

#     _bcf_span_directions(W, B, adaptive_coding, rule) -> Vector{_RidgeDirection}
#
# The directions the span rule adds to bcf's exact-column rules (design note
# specs/rfx-level-ridge-and-detection, 6.1 and 6.2), before the switches
# select among them; empty with `rule = :columns`. Phi = [1 B] with a fixed
# coding and [1 z] (coding-free) under adaptive coding (B = z). Main's rules
# are M-1 (`_bcf_level_column`, e_1) and D-1 or D-2 (`_bcf_rfx_ridge`). With a
# fixed coding they find unit vectors, and an RREF vector is covered when it
# is one of them. Under adaptive coding D-2 implies that 1 and z are in
# span(W), so the span rule then adds only the level when M-1 is absent;
# without D-2 it adds every RREF vector, but e_1 when M-1 is present. The
# early exit compares the dimension main's directions span with
# min(a, rank W).
function _bcf_span_directions(
        W::AbstractMatrix{Float64}, B::AbstractMatrix{Float64},
        adaptive_coding::Bool, rule::Symbol
    )
    rule === :columns && return _RidgeDirection[]
    n = size(W, 1)
    Phi = hcat(ones(n), B)
    a = size(Phi, 2)
    j0 = _bcf_level_column(W)
    ridge = _bcf_rfx_ridge(W, B, adaptive_coding)
    covered = Set{Int}()
    j0 === nothing || push!(covered, 1)
    if !adaptive_coding && ridge !== nothing
        foreach(t -> push!(covered, 1 + t), ridge.treatment)
    end
    main_dim = adaptive_coding ? (j0 !== nothing) + (ridge !== nothing) : length(covered)
    _ridge_early_exit(main_dim, a, W) && return _RidgeDirection[]
    Threads.atomic_add!(_RIDGE_SPAN_ENTRIES, 1)
    span = _ridge_span(Phi, W)
    added = _RidgeDirection[]
    unit_index(d) = count(!iszero, d.a) == 1 && d.a[findfirst(!iszero, d.a)] == 1.0 ?
        findfirst(!iszero, d.a) : nothing
    for d in span.directions
        r = unit_index(d)
        if adaptive_coding && ridge !== nothing
            # D-2: only the level (q = 0), and only without M-1.
            (d.a[2] == 0 && j0 === nothing) && push!(added, d)
        else
            (r !== nothing && r in covered) && continue
            push!(added, d)
        end
    end
    return added
end
