# Replacing data in a live sampler (backlog gap 16): a predictor column
# (all-or-nothing, forced with collapse, or row by row), the response or the
# offsets with the response scale recomputed.
#
# Written from design note specs/dbarts-live-updates (dbarts 0.9-34,
# approved 2026-12-01 after its review, dbarts-live-updates-review.md); no
# restricted source was opened. The specification is a functional one; the
# structure below is the package's own. What the package does differently
# from the engine, on purpose, is listed under "Divergences" on
# design note parity/dbarts-live-updates.
#
# The package routes on bins: the bin of a value is the number of cutpoints
# below it and a row goes left at cutpoint index `k` when its bin is below
# `k`. That is the engine's "code", shifted by one, so the specification's
# statements about codes hold for bins.
#
# Support. Under the package's tree priors a tree has positive prior mass
# only when every node other than the root holds at least `min_leaf_n`
# training rows (`logprior`: a rule must leave `min_leaf_n` rows in each
# child under the local legal-rule prior, and each leaf must hold
# `min_leaf_n` rows under the globally conditioned prior; the two conditions
# are the same, because a child's count is at least that of any leaf below
# it). With the default `min_leaf_n = 1` this is the specification's "every
# leaf holds a training row". The three modes generalise that condition to
# `min_leaf_n`:
#
# - `:reject` keeps the update only if every tree of every sampler is in the
#   support afterwards;
# - `:force` replaces, from the root down, every internal node one of whose
#   children holds fewer than `min_leaf_n` rows by one leaf whose value is
#   the mean of the subtree's leaf values weighted by their new occupancy
#   (the sum of the precision weights of their rows, or the row count
#   without weights; the plain mean when every weight is zero);
# - `:partial` visits the rows once each in a uniformly random order drawn
#   from the first sampler's own generator and installs a row's new value
#   unless, in some tree of some sampler, the row would leave a leaf holding
#   `min_leaf_n` rows or fewer. Counts only decrease along the path the row
#   leaves, and the leaf is the smallest node on it, so the leaf's count is
#   the only one to check.

const _PREDICTOR_UPDATE_MODES = (:reject, :force, :partial)

"""
    set_predictor!(sampler::BARTSampler, x; column = nothing, mode = :reject,
                   update_cutpoints = false)
    set_predictor!(samplers::AbstractVector{<:BARTSampler}, x; column, mode = :reject,
                   update_cutpoints = false)

Replace training predictor values of a live sampler between sweeps, keeping
the tree structures (except under `mode = :force`), every rule's variable
and cutpoint index, every leaf value, the noise variance and the response
transform. The rows that change leaf get the fit of their new leaves at
once; nothing is redrawn until the next [`sample!`](@ref). This is dbarts'
`setPredictor`, for a sampler used as one block of a larger Gibbs sampler
that also updates a covariate.

`column` selects the columns replaced: `nothing` (the whole matrix; `x` is
then `n × p`), a column index, a feature name (a `String` or `Symbol`), or a
vector of them (`x` is then `n × length(column)`; a single column also takes
a vector of length `n`). Values must be finite: a missing value has no bin
and is refused. The new values are binned on the sampler's grids, so a
value below the first cutpoint goes left at every rule on its column and
one above the last goes right.

With several samplers (for example the chains of one model, or several
models that share a predictor), the same values are installed in each, the
decision is common to all of them, and `column` is matched **by name** in
each sampler, so the shared predictor may sit at different positions; an
integer is a position in the first sampler and is converted to that
sampler's feature name. Every sampler needs the same number of rows.

`mode` chooses what happens when a tree would leave its support (a node
other than the root with fewer than `min_leaf_n` training rows; with the
default `min_leaf_n = 1`, an empty leaf):

- `:reject` (default): the update is kept only if every tree of every
  sampler stays in the support, and returns `true`; otherwise nothing is
  changed and it returns `false`. A caller who proposes `x` by a
  Metropolis-Hastings step and treats `false` as a rejection applies the
  support of the posterior.
- `:force`: the values are installed and, from the root down, every internal
  node with a child below `min_leaf_n` rows is replaced by one leaf, whose
  value is the mean of the removed leaves' values weighted by their new
  occupancy (the sum of the precision weights of their rows, or their row
  counts). Splits on other variables below such a node are removed too.
  Returns `true`. This changes the trees as a function of `x` and is not a
  step on any conditional; use it during burn-in only.
- `:partial`: one column only. The rows are visited once each in a uniformly
  random order drawn from the first sampler's own random stream, and a
  row's new value is installed unless, in some tree of some sampler, the row
  would leave a leaf that holds `min_leaf_n` rows or fewer (with the
  default, a leaf of which it is the only occupant). Returns a
  `Vector{Bool}` with one entry per row, `true` where the value was
  installed (including a value that does not change any leaf). Leaf
  structures and values never change. With several samplers it is dbarts'
  `updatePredictorPerObservationJointly`.

`update_cutpoints = true` rebuilds the grids of the replaced columns from the
new values with their number of cutpoints held fixed: `K` equally spaced
interior points of the new range, `lo + k (hi - lo) / (K + 1)`. Rules keep
their cutpoint indices, so every split value on such a column moves to the
new grid point of the same index. It needs a sampler whose grids were built
by [`UniformGrid`](@ref) (other grids have no rule with a fixed count and
are refused), a new column with distinct values when the column has
cutpoints, and `mode = :reject` or `:force`. The grid then depends on the
predictor, which changes the tree prior: like `:force`, it is for burn-in.

The update is atomic: every argument is checked, and every new grid and
tree is computed, before anything is changed, so an update that raises an
error, or that `:reject` refuses, leaves every sampler as it was.

# Which conditional this serves

With the grids fixed, the trees, leaf values and noise variance given, a
row's predictor enters the likelihood through that row's own term, and all
rows enter the support jointly. Under `constraint_policy =
:globally_conditioned_prior` that is all: a caller with a prior on `x` that
factorises over rows, who makes an independent Metropolis-Hastings decision
for each row from that row's likelihood and prior and installs the accepted
rows with `mode = :partial`, makes a valid sequential Metropolis-Hastings
sweep over the rows (the guard evaluates the support against the current
values of the other rows), and with `:reject` a joint proposal is a valid
step. Under the default `:local_legal_rule_prior` the prior of a tree also
depends on the training rows (the number of legal rules at each node), so
the caller's acceptance ratio must include the change of
`sum(logprior(state, sampler.data, sampler.prior) for state in sampler.trees)`;
a per-row ratio is then not exact.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = hcat(collect(0.0:0.05:1.95), repeat([0.0, 1.0], 20));

julia> sampler = sample!(BARTSampler(X, sin.(3 .* X[:, 1]); ntrees = 5, seed = 1), 20);

julia> set_predictor!(sampler, X[:, 1] .+ 1e-9; column = 1)
true

julia> set_predictor!(sampler, fill(0.5, 40); column = "x1")   # empties a leaf
false

julia> installed = set_predictor!(sampler, fill(0.5, 40); column = 1, mode = :partial);

julia> count(installed) <= 40, validate_sampler(sampler)
(true, true)
```
"""
function set_predictor!(
        sampler::BARTSampler, x; column = nothing, mode = :reject,
        update_cutpoints = false
    )
    return _set_predictor!([sampler], x, column, mode, update_cutpoints, false)
end

function set_predictor!(
        samplers::AbstractVector{<:BARTSampler}, x; column = nothing,
        mode = :reject, update_cutpoints = false
    )
    return _set_predictor!(collect(samplers), x, column, mode, update_cutpoints, true)
end

set_predictor!(sampler, x; kwargs...) = throw(
    ArgumentError(
        "set_predictor! takes a BARTSampler or a vector of them, got $(typeof(sampler))"
    )
)

function _set_predictor!(
        samplers::Vector, x, column, mode, update_cutpoints,
        by_name::Bool
    )
    plan = _plan_predictor_update(samplers, x, column, mode, update_cutpoints, by_name)
    plan.mode === :partial &&
        return _apply_partial!(samplers, plan, randperm(samplers[1].rng, plan.n))
    return _apply_whole!(samplers, plan)
end

# ─── Checking the arguments ─────────────────────────────────────────────────

# Everything an update needs, checked: the columns of each sampler, the new
# values and, with `update_cutpoints`, the new grid of each replaced column of
# each sampler. Nothing is changed here.
function _plan_predictor_update(
        samplers::Vector, x, column, mode, update_cutpoints,
        by_name::Bool
    )
    isempty(samplers) && throw(ArgumentError("set_predictor! needs at least one sampler"))
    allunique(objectid.(samplers)) || throw(
        ArgumentError(
            "the samplers passed to set_predictor! must be distinct objects; the same sampler " *
                "appears more than once"
        )
    )
    mode in _PREDICTOR_UPDATE_MODES || throw(
        ArgumentError(
            "mode must be one of $(_list_options(_PREDICTOR_UPDATE_MODES)), got $(repr(mode))"
        )
    )
    update_cutpoints isa Bool || throw(
        ArgumentError(
            "update_cutpoints must be true or false, got $(repr(update_cutpoints))"
        )
    )
    n = size(samplers[1].data.bins, 1)
    for (s, sampler) in enumerate(samplers)
        size(sampler.data.bins, 1) == n || throw(
            ArgumentError(
                "every sampler must have the same number of training rows: sampler 1 has $n, " *
                    "sampler $s has $(size(sampler.data.bins, 1))"
            )
        )
    end
    columns = [
        _live_columns(sampler, column, s == 1 ? nothing : samplers[1], by_name)
            for (s, sampler) in enumerate(samplers)
    ]
    k = length(columns[1])
    if mode === :partial
        k == 1 || throw(
            ArgumentError(
                "mode = :partial replaces one column, got $k columns (column = $(repr(column)))"
            )
        )
        update_cutpoints && throw(
            ArgumentError(
                "mode = :partial keeps the cutpoint grids; update_cutpoints = true is accepted " *
                    "with mode = :reject or :force only"
            )
        )
    end
    values = _live_values(x, n, k)
    grids = update_cutpoints ?
        [_rebuilt_grids(sampler, cols, values) for (sampler, cols) in zip(samplers, columns)] :
        nothing
    return (; mode, n, columns, values, grids)
end

# The column indices of one sampler. With `reference` (a later sampler of a
# joint update) or `by_name`, columns are matched by feature name; an integer
# is a position in the first sampler.
function _live_columns(sampler::BARTSampler, column, reference, by_name::Bool)
    names = sampler.data.feature_names
    p = length(names)
    if column === nothing
        by_name && throw(
            ArgumentError(
                "column must be given when several samplers are updated, which are matched " *
                    "by feature name; got column = nothing"
            )
        )
        return collect(1:p)
    end
    items = column isa Union{AbstractVector, Tuple} ? collect(column) : [column]
    isempty(items) && throw(
        ArgumentError(
            "column must name at least one column, got " *
                "$(repr(column))"
        )
    )
    first_names = reference === nothing ? names : reference.data.feature_names
    cols = Int[]
    for item in items
        name = if item isa Integer && !(item isa Bool)
            1 <= item <= length(first_names) || throw(
                ArgumentError(
                    "column must be a column index in 1:$(length(first_names)), got $(repr(item))"
                )
            )
            (by_name || reference !== nothing) ? first_names[item] : nothing
        elseif item isa AbstractString || item isa Symbol
            String(item)
        else
            throw(
                ArgumentError(
                    "column must be an integer index, a feature name, a vector " *
                        "of them or nothing, got $(repr(item))"
                )
            )
        end
        if name === nothing
            push!(cols, Int(item))
        else
            j = findfirst(==(name), names)
            j === nothing && throw(
                ArgumentError(
                    "column $(repr(name)) is not a feature name of " *
                        (reference === nothing ? "the sampler" : "every sampler") *
                        "; the names are $(repr(names))"
                )
            )
            push!(cols, j)
        end
    end
    allunique(cols) || throw(
        ArgumentError(
            "column must not name a column twice, got $(repr(column))"
        )
    )
    return cols
end

# The new values as an `n × k` matrix of finite numbers.
function _live_values(x, n::Int, k::Int)
    M = if x isa AbstractVector
        k == 1 || throw(
            ArgumentError(
                "x must be an n × $k matrix to replace $k columns, got a vector of length " *
                    "$(length(x))"
            )
        )
        reshape(x, length(x), 1)
    elseif x isa AbstractMatrix
        x
    else
        throw(ArgumentError("x must be a vector or a matrix, got $(typeof(x))"))
    end
    size(M) == (n, k) || throw(
        ArgumentError(
            "x must have $n rows and $k columns (one per replaced column), got size $(size(M))"
        )
    )
    Base.require_one_based_indexing(M)
    out = Matrix{Float64}(undef, n, k)
    for j in 1:k, i in 1:n
        v = M[i, j]
        (v isa Real && !(v isa Bool)) || throw(
            ArgumentError(
                "x must hold real numbers, got $(repr(v)) at ($i, $j)" *
                    (
                    v === missing ? "; set_predictor! does not accept missing values, which " *
                        "have no bin on the grid" : ""
                )
            )
        )
        isfinite(v) || throw(
            ArgumentError(
                "x must be finite, got $(repr(v)) at ($i, $j); set_predictor! does not accept " *
                    "missing values, which have no bin on the grid"
            )
        )
        out[i, j] = Float64(v)
    end
    return out
end

# dbarts' rebuild of a default grid with its count fixed: `K` equally spaced
# interior points of the new column's range. Refused for any grid that the
# package did not build by `UniformGrid`.
function _rebuilt_grids(sampler::BARTSampler{T}, cols::Vector{Int}, values::Matrix{Float64}) where {T}
    data = sampler.data
    data.cutpoint_source === :training_uniform || throw(
        NotImplementedError(
            "update_cutpoints", "a sampler whose grids were built as " *
                "$(repr(data.cutpoint_source)) (the rule cannot rebuild a grid with its number " *
                "of cutpoints held fixed)", "update_cutpoints = true with grids built by " *
                "UniformGrid, or update_cutpoints = false"
        )
    )
    grids = Vector{Vector{T}}(undef, length(cols))
    for (c, j) in enumerate(cols)
        K = length(data.cutpoints[j])
        column = T.(view(values, :, c))
        if K == 0
            grids[c] = T[]
            continue
        end
        all(isfinite, column) || throw(
            ArgumentError(
                "the new values of column $j are not finite in $T"
            )
        )
        lo, hi = extrema(column)
        lo < hi || throw(
            ArgumentError(
                "update_cutpoints = true needs at least two distinct new values in column $j, " *
                    "which has $K cutpoints; got the constant $lo"
            )
        )
        span = hi - lo
        step = isfinite(span) ? span / (K + 1) : hi / (K + 1) - lo / (K + 1)
        grid = T[lo + k * step for k in 1:K]
        ok = all(isfinite, grid) && all(grid[k - 1] < grid[k] for k in 2:K)
        ok || throw(
            ArgumentError(
                "the $K equally spaced cutpoints of the new range [$lo, $hi] of column $j are " *
                    "not distinct in $T"
            )
        )
        grids[c] = grid
    end
    return grids
end

# ─── New data ───────────────────────────────────────────────────────────────

# `data` with the columns `cols` binned from `values` (on `grids`, or on the
# current grids), as a new object: the old one may be shared with other
# samplers or a fit.
function _replace_columns(
        data::BARTData{T, B}, cols::Vector{Int}, values::Matrix{Float64},
        grids
    ) where {T, B}
    bins = copy(data.bins)
    cutpoints = copy(data.cutpoints)
    lower = copy(data.lower_endpoint_cutpoints)
    if grids !== nothing
        for (c, j) in enumerate(cols)
            cutpoints[j] = grids[c]
            lower[j] = Int[]
        end
    end
    for (c, j) in enumerate(cols)
        grid = cutpoints[j]
        for i in axes(bins, 1)
            bins[i, j] = _bin_index(grid, T(values[i, c])) % B
        end
    end
    sha = grids === nothing ? data.cutpoints_sha256 :
        bytes2hex(sha256(_cutpoints_canonical_string(cutpoints)))
    return _data_with(
        data; bins = bins, cutpoints = cutpoints, lower = lower,
        cutpoints_sha256 = sha
    )
end

# A copy of `data` with some of its parts replaced, through the checked
# reassembly constructor.
function _data_with(
        data::BARTData{T, B}; y = data.y, bins = data.bins,
        cutpoints = data.cutpoints, lower = data.lower_endpoint_cutpoints,
        transform = data.transform, cutpoints_sha256 = data.cutpoints_sha256
    ) where {T, B}
    return BARTData{T, B}(
        Val(:restore), y, bins, cutpoints, lower, transform,
        data.feature_names, data.cutpoint_source, cutpoints_sha256, data.features_sha256,
        data.preprocessing
    )
end

# Whether every node of `state` other than the root holds `m` rows or more.
function _in_support(state::TreeState, m::Int)
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && node != ROOT_NODE) || continue
        state.count[node] < m && return false
    end
    return true
end

# ─── `:reject` and `:force` ────────────────────────────────────────────────

function _apply_whole!(samplers::Vector, plan)
    staged = map(eachindex(samplers)) do s
        sampler = samplers[s]
        data = _replace_columns(
            sampler.data, plan.columns[s], plan.values,
            plan.grids === nothing ? nothing : plan.grids[s]
        )
        m = sampler.prior.min_leaf_n
        states = map(sampler.trees) do state
            new_state = TreeState(state.tree, data, sampler.prior)
            (plan.mode === :reject || _in_support(new_state, m)) && return new_state
            # The observation precisions; a logit sampler's working weights are
            # its Polya-Gamma draws, not case weights, and are not used.
            weights = isempty(sampler.raw_weights) ? similar(sampler.residual, 0) :
                sampler.workspace.weights
            return _collapse(new_state, data, sampler.prior, weights, m)
        end
        (data, states)
    end
    if plan.mode === :reject
        for (s, (_, states)) in enumerate(staged)
            m = samplers[s].prior.min_leaf_n
            all(state -> _in_support(state, m), states) || return false
        end
    end
    for (sampler, (data, states)) in zip(samplers, staged)
        _install!(sampler, data, states)
    end
    return true
end

# The forced update of one tree: from the root down, an internal node with a
# child below `m` rows becomes a leaf whose value is the mean of its
# subtree's leaf values weighted by their new occupancy. The counts of the
# nodes that survive are those of `state`: collapsing a subtree does not
# change which rows reach any other node.
function _collapse(
        state::TreeState{T}, data::BARTData{T}, prior::TreePrior,
        weights::Vector{T}, m::Int
    ) where {T}
    tree = copy(state.tree)
    stack = Int32[ROOT_NODE]
    while !isempty(stack)
        node = pop!(stack)
        _is_leaf(tree, node) && continue
        l, r = tree.left[node], tree.right[node]
        if state.count[l] < m || state.count[r] < m
            value = _occupancy_mean(state, tree, node, weights)
            _remove_subtree!(tree, node)
            tree.value[node] = value
        else
            push!(stack, r)
            push!(stack, l)
        end
    end
    return TreeState(tree, data, prior)
end

# The mean of the leaf values below `node`, weighted by the sum of the
# precision weights of each leaf's rows (its row count without weights); the
# plain mean when every weight is zero.
function _occupancy_mean(
        state::TreeState{T}, tree::Tree{T}, node::Integer,
        weights::Vector{T}
    ) where {T}
    total = 0.0
    mass = 0.0
    plain = 0.0
    nleaves = 0
    stack = Int32[node]
    while !isempty(stack)
        u = pop!(stack)
        if _is_leaf(tree, u)
            w = if isempty(weights)
                Float64(state.count[u])
            else
                acc = 0.0
                for i in _node_rows(state, u)
                    acc += Float64(weights[i])
                end
                acc
            end
            total += w * Float64(tree.value[u])
            mass += w
            plain += Float64(tree.value[u])
            nleaves += 1
        else
            push!(stack, tree.right[u])
            push!(stack, tree.left[u])
        end
    end
    return T(mass > 0 ? total / mass : plain / nleaves)
end

function _remove_subtree!(tree::Tree, node::Integer)
    _is_leaf(tree, node) && return tree
    _remove_subtree!(tree, tree.left[node])
    _remove_subtree!(tree, tree.right[node])
    prune!(tree, node)
    return tree
end

# Install new data and tree states in a sampler and move the cached residual
# by the change of the fit, row by row: a row whose fit does not change keeps
# its residual bit for bit.
function _install!(sampler::BARTSampler{T}, data::BARTData{T}, states) where {T}
    old_fit = _ensemble_fit!(similar(sampler.residual), sampler.trees)
    sampler.data = data
    for (j, state) in enumerate(states)
        sampler.trees[j] = state
    end
    new_fit = _ensemble_fit!(sampler.scratch, sampler.trees)
    r = sampler.residual
    for i in eachindex(r)
        old_fit[i] == new_fit[i] || (r[i] += old_fit[i] - new_fit[i])
    end
    sampler.magnitude = max(sampler.magnitude, maximum(abs, r; init = zero(T)))
    return sampler
end

# ─── `:partial` ─────────────────────────────────────────────────────────────

# The row-by-row update with the visiting order `order` (a permutation of the
# rows). Separate from the draw of the order so that the tests can enumerate
# every order.
function _apply_partial!(samplers::Vector, plan, order::AbstractVector{<:Integer})
    n = plan.n
    sort(order) == 1:n || throw(ArgumentError("order must be a permutation of 1:$n"))
    nsamplers = length(samplers)
    # Per sampler: the replaced column, the bins being installed (a working
    # copy of the column), the new bins, and per tree each row's leaf and
    # each node's count.
    cols = [plan.columns[s][1] for s in 1:nsamplers]
    current = [samplers[s].data.bins[:, cols[s]] for s in 1:nsamplers]
    proposed = map(1:nsamplers) do s
        B = eltype(samplers[s].data.bins)
        grid = samplers[s].data.cutpoints[cols[s]]
        T = eltype(grid)
        B[_bin_index(grid, T(plan.values[i, 1])) % B for i in 1:n]
    end
    leaf_of = [[_row_leaves(state, n) for state in sampler.trees] for sampler in samplers]
    counts = [[copy(state.count) for state in sampler.trees] for sampler in samplers]
    minimum_n = [sampler.prior.min_leaf_n for sampler in samplers]
    installed = trues(n)
    moves = Tuple{Int, Int, Int32}[]
    for i in order
        empty!(moves)
        refused = false
        for s in 1:nsamplers
            proposed[s][i] == current[s][i] && continue
            bins = samplers[s].data.bins
            for (t, state) in enumerate(samplers[s].trees)
                target = _route_with(state.tree, bins, i, cols[s], proposed[s][i])
                from = leaf_of[s][t][i]
                target == from && continue
                if counts[s][t][from] <= minimum_n[s]
                    refused = true
                    break
                end
                push!(moves, (s, t, target))
            end
            refused && break
        end
        if refused
            installed[i] = false
            continue
        end
        for (s, t, target) in moves
            from = leaf_of[s][t][i]
            counts[s][t][from] -= 1
            counts[s][t][target] += 1
            leaf_of[s][t][i] = target
        end
        for s in 1:nsamplers
            current[s][i] = proposed[s][i]
        end
    end
    for s in 1:nsamplers
        sampler = samplers[s]
        bins = copy(sampler.data.bins)
        bins[:, cols[s]] = current[s]
        data = _data_with(sampler.data; bins = bins)
        states = [TreeState(state.tree, data, sampler.prior) for state in sampler.trees]
        all(state -> _in_support(state, minimum_n[s]), states) ||
            error("internal: a partial predictor update left a tree outside its support")
        _install!(sampler, data, states)
    end
    return Vector{Bool}(installed)
end

# The leaf of every training row in `state`.
function _row_leaves(state::TreeState, n::Int)
    leaf = zeros(Int32, n)
    tree = state.tree
    for node in _node_ids(tree)
        (tree.used[node] && _is_leaf(tree, node)) || continue
        for i in _node_rows(state, node)
            leaf[i] = node
        end
    end
    return leaf
end

# The leaf row `i` reaches when its bin in column `column` is `bin` and its
# other bins are those of `bins`.
function _route_with(tree::Tree, bins::AbstractMatrix, i::Integer, column::Integer, bin)
    node = ROOT_NODE
    while !_is_leaf(tree, node)
        v = tree.variable[node]
        b = v == column ? bin : bins[i, v]
        node = _routes_left(b, tree.cutpoint[node]) ? tree.left[node] : tree.right[node]
    end
    return node
end

# ─── The response scale ─────────────────────────────────────────────────────

# `set_response!` and `set_offset!` with `update_scale = true` (dbarts'
# `setResponse` and `setOffset(updateScale = TRUE)`): the response transform
# is refitted to `response - offsets` by the rule `BARTData` uses, the noise
# variance and the scale of its prior are held fixed in original units (so
# their transformed values change by the square of the ratio of the scales),
# and the leaf values and the leaf prior are kept on the transformed scale.
function _rescale_response!(
        sampler::BARTSampler{T}, response::Vector{T},
        offsets::Vector{T}
    ) where {T}
    _is_probit(sampler) && throw(
        ArgumentError(
            "a $(_link_name(sampler.model)) model has no response scale; update_scale must be " *
                "false, got true"
        )
    )
    data = sampler.data
    data.transform.kind === :supplied_affine && throw(
        NotImplementedError(
            "update_scale", "a sampler built with a supplied response transform (the caller's " *
                "map has no rule to refit)", "update_scale = false"
        )
    )
    shifted = isempty(offsets) ? copy(response) : response .- offsets
    all(isfinite, shifted) || throw(
        ArgumentError(
            "the response minus the offsets must be finite in $T"
        )
    )
    transform = _fit_response_transform(shifted)
    ratio = Float64(data.transform.scale) / Float64(transform.scale)
    model = sampler.model
    sigma2 = T(Float64(sampler.sigma2) * ratio^2)
    (isfinite(sigma2) && sigma2 > 0) || throw(
        ArgumentError(
            "the noise variance $(sampler.sigma2) does not carry to the new scale in $T"
        )
    )
    new_model = _with_model_fields(
        model; lambda = model.lambda * ratio^2,
        sigest_transformed = model.sigest_transformed * ratio,
        response_offset = Float64(transform.offset),
        response_scale = Float64(transform.scale), response_transform = transform.kind
    )
    y = T[transform_response(transform, v) for v in shifted]
    new_data = _data_with(data; y = y, transform = transform)
    # Everything is computed; now change the sampler.
    copyto!(sampler.response, response)
    if isempty(offsets)
        empty!(sampler.offsets)
    else
        resize!(sampler.offsets, length(offsets))
        copyto!(sampler.offsets, offsets)
    end
    sampler.data = new_data
    sampler.model = new_model
    sampler.sigma2 = sigma2
    return _refresh_target!(sampler)
end
