# Tree inspection and a supplied starting ensemble (gap 15 of the
# feature-superset audit, design note plan/open-items; R audit rank 11,
# other-engines audit G22). Own design: no engine's code or specification is
# followed. The quantities are those the audit names (dbarts 0.9-34's live
# trees with per-node data counts, bartMachine's leaf membership of rows and
# projection weights, BartPy's starting ensemble); their definitions here are
# the package's own and are stated in the docstrings. Provenance record:
# design note provenance/tree-inspection.
#
# Nodes are numbered as the compact retained form stores them (src/fit.jl):
# breadth first from the root, which is node 1, a node's left child before
# its right. The same numbering is used for the live trees of a sampler, so a
# tree and its retained copy have the same node numbers.

# ─── Breadth-first walk ────────────────────────────────────────────────────

# The ids of the nodes in use of `tree` in breadth-first order (left child
# first), and for each its parent's position in that order (0 for the root).
function _bfs_order(tree::Tree)
    order = Int32[ROOT_NODE]
    parent = Int[0]
    position = 0
    while position < length(order)
        position += 1
        node = order[position]
        _is_leaf(tree, node) && continue
        push!(order, tree.left[node], tree.right[node])
        push!(parent, position, position)
    end
    return order, parent
end

# A `Tree` rebuilt from retained tree number `index` of a compact forest.
function _tree_from_forest(forest::_ForestDraws{T}, index::Int) where {T}
    base = forest.offset[index]
    count = forest.offset[index + 1] - base
    tree = Tree{T}(; capacity = max(count, 1))
    # `ids[k]` is the id in `tree` of stored node `k`.
    ids = zeros(Int32, count)
    ids[1] = ROOT_NODE
    for k in 1:count
        variable = forest.variable[base + k]
        if variable == 0
            tree.value[ids[k]] = forest.value[base + k]
        else
            left, right = grow!(tree, ids[k], variable, forest.cutpoint[base + k])
            position = Int(forest.left[base + k])
            ids[position] = left
            ids[position + 1] = right
        end
    end
    return tree
end

# The canonical text of an ensemble, which its digest hashes: for each tree,
# its nodes in breadth-first order, an internal node as `variable:cutpoint`
# and a leaf as `L` and the bits of its value as a Float64 in hexadecimal.
function _ensemble_digest(trees::AbstractVector{<:Tree})
    io = IOBuffer()
    print(io, "bart-initial-trees/1")
    _write_ensemble_text(io, trees)
    return bytes2hex(sha256(take!(io)))
end

function _write_ensemble_text(io::IO, trees::AbstractVector{<:Tree})
    for tree in trees
        print(io, ';')
        order, _ = _bfs_order(tree)
        for (k, node) in enumerate(order)
            k > 1 && print(io, ',')
            if _is_leaf(tree, node)
                print(io, 'L', string(reinterpret(UInt64, Float64(tree.value[node])); base = 16))
            else
                print(io, tree.variable[node], ':', tree.cutpoint[node])
            end
        end
    end
    return nothing
end

# ─── Retained and live trees ───────────────────────────────────────────────

function _check_draw_chain(fit::BARTFit, draw, chain)
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    d = _check_integer("draw", draw; min = 1)
    c = _check_integer("chain", chain; min = 1)
    d <= nsave || throw(ArgumentError("draw must be in 1:$nsave, got $(repr(draw))"))
    c <= nchains || throw(ArgumentError("chain must be in 1:$nchains, got $(repr(chain))"))
    return d, c
end

"""
    retained_trees(fit::BARTFit; draw = fit.transition.nsave, chain = 1) -> Vector{Tree}

Return the ensemble of retained draw `draw` of chain `chain` as a vector of
[`Tree`](@ref)s, one per tree, rebuilt from the compact form the fit holds
(by default the last draw of the first chain). Each internal node holds a
predictor index and a cutpoint index on the grids of `fit.data`, and each
leaf its value on the sampler's scale: the transformed response for a
Gaussian model (so that the tree's contribution in original units is
`s * value` for the response scale `s`), the latent scale for a binary one.
The trees can start a new fit through the `initial_trees` keyword of
[`bart`](@ref). The fit must have retained trees.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> trees = retained_trees(fit);

julia> length(trees), all(validate_tree, trees)
(5, true)
```
"""
function retained_trees(fit::BARTFit; draw = fit.transition.nsave, chain = 1)
    d, c = _check_draw_chain(fit, draw, chain)
    forest = _forests(fit)[c]
    first = (d - 1) * forest.ntrees
    return [_tree_from_forest(forest, first + j) for j in 1:forest.ntrees]
end

# ─── Starting from a supplied ensemble ─────────────────────────────────────

# The supplied trees, checked: one `Tree` of the sampler's float type per
# tree of the model, each valid. A tree is copied, so the caller's objects
# are never changed by the sampler.
function _check_initial_trees(initial_trees, ::Type{T}, ntrees::Int) where {T}
    initial_trees isa AbstractVector{<:Tree} || throw(
        ArgumentError(
            "initial_trees must be a vector of Tree, got $(typeof(initial_trees))"
        )
    )
    length(initial_trees) == ntrees || throw(
        ArgumentError(
            "initial_trees must hold one tree per tree of the model ($ntrees), got " *
                "$(length(initial_trees))"
        )
    )
    trees = Tree{T}[]
    for (j, tree) in enumerate(initial_trees)
        tree isa Tree{T} || throw(
            ArgumentError(
                "initial_trees must hold Tree{$T} (the float type of the fit), got " *
                    "$(typeof(tree)) at position $j"
            )
        )
        validate_tree(tree)
        all(
            isfinite, (
                tree.value[node] for node in _node_ids(tree)
                    if tree.used[node] && _is_leaf(tree, node)
            )
        ) || throw(
            ArgumentError(
                "the leaf values of initial_trees must be finite (tree $j)"
            )
        )
        push!(trees, copy(tree))
    end
    return trees
end

# Replace the root-only trees of a fresh sampler by `trees` and recompute the
# cached residual from them. A tree whose rules are not on the data's grids,
# or that the tree prior gives no mass (a leaf with fewer than `min_leaf_n`
# training rows, a node deeper than `max_depth`), is refused: the chain must
# start in the support of the posterior.
function _set_initial_trees!(sampler::BARTSampler{T}, trees::Vector{Tree{T}}) where {T}
    sampler.nsweeps == 0 || throw(
        ArgumentError(
            "a starting ensemble is set before the first sweep"
        )
    )
    for (j, tree) in enumerate(trees)
        state = try
            state = TreeState(tree, sampler.data, sampler.prior)
            validate_state(state, sampler.data, sampler.prior)
            isfinite(logprior(state, sampler.data, sampler.prior)) || throw(
                ArgumentError(
                    "the tree prior gives it probability zero (a rule that is not legal at " *
                        "its node: too few training rows in a child, or a node at or beyond " *
                        "max_depth)"
                )
            )
            state
        catch err
            (err isa ArgumentError || err isa ErrorException) || rethrow()
            throw(
                ArgumentError(
                    "tree $j of initial_trees does not fit this model: " *
                        sprint(showerror, err)
                )
            )
        end
        sampler.trees[j] = state
    end
    f = _ensemble_fit!(sampler.scratch, sampler.trees)
    for i in eachindex(sampler.residual)
        sampler.residual[i] = sampler.target[i] - f[i]
    end
    sampler.magnitude = max(
        sampler.magnitude,
        maximum(abs, sampler.residual; init = zero(T))
    )
    return sampler
end

# ─── Node tables ───────────────────────────────────────────────────────────

const _NODE_COLUMNS = (
    :tree, :node, :parent, :depth, :is_leaf, :variable, :cutpoint,
    :threshold, :value, :n,
)

function _node_table()
    return (
        tree = Int[], node = Int[], parent = Int[], depth = Int[], is_leaf = Bool[],
        variable = Int[], cutpoint = Int[], threshold = Float64[], value = Float64[],
        n = Int[],
    )
end

# The value a leaf contributes, on the scale reported: original units without
# the centre for a Gaussian model, the latent scale for a binary one.
_leaf_report(transform::ResponseTransform, binary::Bool, value) =
    binary ? Float64(value) : Float64(transform.scale) * Float64(value)

# Append the nodes of one tree to `table`. `counts[k]` is the number of rows
# that reach the `k`-th node in breadth-first order.
function _push_nodes!(
        table, tree::Tree, j::Int, data::BARTData, binary::Bool,
        counts::Vector{Int}
    )
    order, parent = _bfs_order(tree)
    for (k, node) in enumerate(order)
        leaf = _is_leaf(tree, node)
        push!(table.tree, j)
        push!(table.node, k)
        push!(table.parent, parent[k])
        push!(table.depth, Int(tree.depth[node]))
        push!(table.is_leaf, leaf)
        push!(table.variable, leaf ? 0 : Int(tree.variable[node]))
        push!(table.cutpoint, leaf ? 0 : Int(tree.cutpoint[node]))
        push!(
            table.threshold, leaf ? NaN :
                Float64(data.cutpoints[tree.variable[node]][tree.cutpoint[node]])
        )
        push!(table.value, leaf ? _leaf_report(data.transform, binary, tree.value[node]) : NaN)
        push!(table.n, counts[k])
    end
    return table
end

# Rows of `bins` reaching each node of `tree`, in breadth-first order.
function _node_counts(tree::Tree, bins::AbstractMatrix)
    order, _ = _bfs_order(tree)
    position = Dict{Int32, Int}(node => k for (k, node) in enumerate(order))
    counts = zeros(Int, length(order))
    for i in axes(bins, 1)
        node = ROOT_NODE
        counts[1] += 1
        while !_is_leaf(tree, node)
            node = _routes_left(bins[i, tree.variable[node]], tree.cutpoint[node]) ?
                tree.left[node] : tree.right[node]
            counts[position[node]] += 1
        end
    end
    return counts
end

_inspection_bins(data::BARTData, X) = X === nothing ? data.bins :
    bin_predictors(data, _model_matrix(data, X))

function _check_inspection_matrix(data::BARTData, X)
    X === nothing && return nothing
    M = _model_matrix(data, X)
    M isa AbstractMatrix || throw(
        ArgumentError(
            "X must be a matrix or a table with the predictors of the fit, got $(typeof(X))"
        )
    )
    size(M, 2) == length(data.cutpoints) || throw(
        ArgumentError(
            "X must have the $(length(data.cutpoints)) columns of the training data, got size " *
                "$(size(M))"
        )
    )
    return M
end

"""
    tree_nodes(fit::BARTFit; X = nothing, draw = nothing, chain = nothing)
    tree_nodes(sampler::BARTSampler; X = nothing)

Return the nodes of retained trees (of a fit) or of the live trees (of a
sampler, the state after its last sweep) as a table: a named tuple of equal
length column vectors, which any Tables.jl consumer accepts (for example
`DataFrame(tree_nodes(fit))`). One row per node, with the columns

- `chain`, `draw` (fit only): the chain and the retained draw;
- `tree`: the tree, `1:ntrees`;
- `node`: the node's number within its tree, breadth first from the root
  (node 1), a left child before its right; `parent`: the parent's number
  (0 for the root); `depth`: the root has depth 0;
- `is_leaf`; `variable` and `cutpoint`: the predictor index and the cutpoint
  index of an internal node's rule (0 for a leaf); `threshold`: the cutpoint
  value, so that a row goes left exactly when its value of the predictor
  (in the model columns of `fit.data`) is at most `threshold` (`NaN` for a
  leaf);
- `value`: a leaf's value in the units of the response without its centre:
  `s * μ` for a Gaussian model with response scale `s` (the ensemble's fit
  in original units is the centre plus the sum of these over trees), the
  latent value `μ` for a binary one (`NaN` for an internal node);
- `n`: the number of rows of `X` that reach the node, by default the
  training rows.

`draw` and `chain` restrict a fit's table to one draw and one chain; by
default every retained draw of every chain is listed, which is
`nsave × nchains × ntrees` trees. The fit must have retained trees.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> nodes = tree_nodes(fit; draw = 10, chain = 1);

julia> all(nodes.n[nodes.node .== 1] .== 40), count(nodes.is_leaf) == sum(fit.nleaves[10, 1])
(true, true)

julia> sum(nodes.n[nodes.is_leaf]) == 40 * 5
true
```
"""
function tree_nodes(fit::BARTFit; X = nothing, draw = nothing, chain = nothing)
    data = fit.data
    _check_inspection_matrix(data, X)
    bins = _inspection_bins(data, X)
    forests = _forests(fit)
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    draws = draw === nothing ? (1:nsave) : (d = _check_draw_chain(fit, draw, 1)[1]; d:d)
    chains = chain === nothing ? (1:nchains) : (c = _check_draw_chain(fit, 1, chain)[2]; c:c)
    binary = fit.model isa _BinaryConfig
    table = _node_table()
    chain_column = Int[]
    draw_column = Int[]
    for c in chains, d in draws
        forest = forests[c]
        first = (d - 1) * forest.ntrees
        rows = _chain_rows_bins(fit, X, bins, c)
        for j in 1:forest.ntrees
            tree = _tree_from_forest(forest, first + j)
            before = length(table.tree)
            _push_nodes!(table, tree, j, data, binary, _node_counts(tree, rows))
            for _ in (before + 1):length(table.tree)
                push!(chain_column, c)
                push!(draw_column, d)
            end
        end
    end
    return (; chain = chain_column, draw = draw_column, table...)
end

# The rows a chain's trees are evaluated at: those of `X` (binned as
# `bins`), or the chain's own training rows, which differ between chains
# only when the hot deck imputed them (gap 6).
_chain_rows_bins(fit::BARTFit, X, bins, chain::Int) =
    (X === nothing && fit.imputation !== nothing) ? _chain_data(fit, chain).bins : bins

function tree_nodes(sampler::BARTSampler; X = nothing)
    data = sampler.data
    _check_inspection_matrix(data, X)
    bins = _inspection_bins(data, X)
    binary = sampler.model isa _BinaryConfig
    table = _node_table()
    for (j, state) in enumerate(sampler.trees)
        _push_nodes!(table, state.tree, j, data, binary, _node_counts(state.tree, bins))
    end
    return table
end

# ─── Leaf membership ───────────────────────────────────────────────────────

# The breadth-first number of the leaf that row `i` of `bins` reaches in
# retained tree `index` of `forest`.
@inline function _retained_leaf(
        forest::_ForestDraws, index::Int, bins::AbstractMatrix,
        i::Integer
    )
    base = forest.offset[index]
    k = 1
    while true
        variable = forest.variable[base + k]
        variable == 0 && return k
        left = Int(forest.left[base + k])
        k = _routes_left(bins[i, variable], forest.cutpoint[base + k]) ? left : left + 1
    end
    return
end

"""
    leaf_membership(fit::BARTFit[, X]; draw = nothing, chain = 1)
    leaf_membership(sampler::BARTSampler[, X])

Return the leaf that each row falls in, for every tree: the leaf's node
number in the breadth-first numbering of [`tree_nodes`](@ref) (the root is
1). The rows are those of `X` (a matrix or table with the predictors of the
fit), by default the training rows.

For a fit, the result is an `Int32` array of size `(nsave, nchains, nrows,
ntrees)` over every retained draw, or with `draw` given the `nrows × ntrees`
matrix of that draw of chain `chain`. For a sampler it is the `nrows ×
ntrees` matrix of the live trees. Two rows with the same entry for a tree
share that tree's leaf and therefore its leaf value. The fit must have
retained trees.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> size(leaf_membership(fit)), size(leaf_membership(fit; draw = 3))
((10, 1, 40, 5), (40, 5))

julia> leaf_membership(fit; draw = 3) == leaf_membership(fit)[3, 1, :, :]
true
```
"""
function leaf_membership(fit::BARTFit, X = nothing; draw = nothing, chain = 1)
    data = fit.data
    _check_inspection_matrix(data, X)
    bins = _inspection_bins(data, X)
    forests = _forests(fit)
    ntrees = fit.model.ntrees
    nrows = size(bins, 1)
    if draw !== nothing
        d, c = _check_draw_chain(fit, draw, chain)
        out = Matrix{Int32}(undef, nrows, ntrees)
        first = (d - 1) * ntrees
        rows = _chain_rows_bins(fit, X, bins, c)
        for j in 1:ntrees, i in 1:nrows
            out[i, j] = _retained_leaf(forests[c], first + j, rows, i)
        end
        return out
    end
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    out = Array{Int32, 4}(undef, nsave, nchains, nrows, ntrees)
    chain_rows = [_chain_rows_bins(fit, X, bins, c) for c in 1:nchains]
    for j in 1:ntrees, i in 1:nrows, c in 1:nchains, d in 1:nsave
        out[d, c, i, j] = _retained_leaf(forests[c], (d - 1) * ntrees + j, chain_rows[c], i)
    end
    return out
end

function leaf_membership(sampler::BARTSampler, X = nothing)
    data = sampler.data
    _check_inspection_matrix(data, X)
    bins = _inspection_bins(data, X)
    out = Matrix{Int32}(undef, size(bins, 1), length(sampler.trees))
    for (j, state) in enumerate(sampler.trees)
        tree = state.tree
        order, _ = _bfs_order(tree)
        position = Dict{Int32, Int32}(node => Int32(k) for (k, node) in enumerate(order))
        for i in axes(bins, 1)
            out[i, j] = position[leaf_node(tree, bins, i)]
        end
    end
    return out
end

# ─── Projection weights ────────────────────────────────────────────────────

"""
    projection_weights(fit::BARTFit[, X]) -> Matrix{Float64}

Return the `nrows × n` matrix `H` of leaf co-membership weights between the
rows of `X` (by default the training rows) and the `n` training rows:

```math
H_{ij} = \\frac{1}{S m} \\sum_{s=1}^{S} \\sum_{t=1}^{m}
\\frac{1\\{j \\in L_{st}(x_i)\\}}{|L_{st}(x_i)|},
```

the average over the `S` retained draws (all chains) and the `m` trees of
the indicator that training row `j` is in the leaf `L_{st}(x_i)` that row
`i` reaches, divided by the number of training rows in that leaf. Each row
of `H` is a set of nonnegative weights that sum to one (a leaf with no
training row contributes no weight, so the sum is less than one only if
some leaf reached by `x_i` is empty), and `H * y` is a weighted average of
the training responses.

This is the package's own definition of projection weights (bartMachine's
`get_projection_weights` names the idea). It is a kernel that describes
which training rows share leaves with a point; it is not an exact linear
representation of the BART fit, whose leaf values are fitted to partial
residuals and shrunk by their prior, so `H * y` differs from the fitted
values in general. The fit must have retained trees.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, nburn = 20, nsave = 10, seed = 1);

julia> H = projection_weights(fit, [0.5; 1.5;;]);

julia> size(H), all(sum(H; dims = 2) .≈ 1), all(>=(0), H)
((2, 40), true, true)
```
"""
function projection_weights(fit::BARTFit, X = nothing)
    data = fit.data
    _check_inspection_matrix(data, X)
    bins = _inspection_bins(data, X)
    train = data.bins
    forests = _forests(fit)
    ntrees = fit.model.ntrees
    nsave, nchains = fit.transition.nsave, fit.transition.nchains
    n = size(train, 1)
    nrows = size(bins, 1)
    H = zeros(nrows, n)
    scale = 1.0 / (nsave * nchains * ntrees)
    members = Vector{Vector{Int}}()
    # With the hot deck (gap 6), each chain's training rows are its own.
    chain_train = [_chain_rows_bins(fit, nothing, data.bins, c) for c in 1:nchains]
    for (c, forest) in enumerate(forests), d in 1:nsave, j in 1:ntrees
        train = chain_train[c]
        X === nothing && (bins = train)
        index = (d - 1) * ntrees + j
        nleaf = forest.offset[index + 1] - forest.offset[index]
        length(members) < nleaf && append!(members, [Int[] for _ in 1:(nleaf - length(members))])
        for k in 1:nleaf
            empty!(members[k])
        end
        for i in 1:n
            push!(members[_retained_leaf(forest, index, train, i)], i)
        end
        for i in 1:nrows
            leaf = members[_retained_leaf(forest, index, bins, i)]
            isempty(leaf) && continue
            w = scale / length(leaf)
            for row in leaf
                H[i, row] += w
            end
        end
    end
    return H
end

# ─── Kept warm-up draws ────────────────────────────────────────────────────

"""
    warmup_draws(fit::BARTFit[, Xnew]; offset = nothing)

Return the draws kept by `bart(...; keep_gfr = true)` and
`bart(...; keep_burnin = true)`: one after each grow-from-root sweep and
one after each burn-in sweep of every chain, in the order they were run.
The result is a named tuple:

- `phase`: `:gfr` or `:burnin` for each kept draw;
- `sigma`: `nwarm × nchains` draws of the noise standard deviation in
  original units (empty for a binary model);
- `nleaves`, `depth_sum`, `varcounts`: the tree statistics, as for the
  retained draws of [`BARTFit`](@ref);
- `leaf_variance`: with `sample_leaf_scale`, the `nwarm × nchains` draws of
  the leaf variance on the transformed scale, as the field `leaf_variance`
  of [`BARTFit`](@ref); `nothing` for a fixed leaf scale;
- `fitted`: the `nwarm × nchains × nrows` draws of the regression function
  at the rows of `Xnew`, in the units of [`predict`](@ref
  predict(::BARTFit, ::Any)) (which needs the trees, `retain = :trees`), or
  without `Xnew` at the training rows (from the kept training-row draws with
  `:fitted`, or from the trees), or `nothing` if neither was retained.
  `offset` is that of `predict`: required with `Xnew` for a fit made with
  offsets; the training-row draws include the fit's offsets.

The kept draws come from the warm-up of the chain and are not posterior
draws; they are meant for trace plots of the warm-up. A fit that kept none
raises an `ArgumentError`.

# Example

```jldoctest
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.0:0.05:1.95), 40, 1);

julia> fit = bart(X, sin.(3 .* vec(X)); ntrees = 5, ngfr = 3, nburn = 10, nsave = 10,
           seed = 1, keep_gfr = true, keep_burnin = true);

julia> warm = warmup_draws(fit);

julia> count(==(:gfr), warm.phase), count(==(:burnin), warm.phase), size(warm.fitted)
(3, 10, (13, 1, 40))
```
"""
function warmup_draws(fit::BARTFit{T}, Xnew = nothing; offset = nothing) where {T}
    warm = fit.warmup
    warm === nothing && throw(
        ArgumentError(
            "this fit kept no warm-up draws; fit with " *
                "keep_gfr = true or keep_burnin = true"
        )
    )
    nwarm = length(warm.phase)
    nchains = fit.transition.nchains
    fitted = if Xnew === nothing
        if warm.fitted_draws !== nothing
            copy(warm.fitted_draws)
        elseif warm.forests !== nothing
            _warmup_fitted(fit, warm, _training_bins(fit), fit.offset)
        else
            nothing
        end
    else
        warm.forests === nothing && _throw_no_trees(fit)
        M = _model_matrix(fit.data, Xnew)
        nrows = _check_new_matrix(fit, M)
        _warmup_fitted(
            fit, warm, bin_predictors(fit.data, M),
            _prediction_offsets(fit, offset, nrows)
        )
    end
    return (
        phase = copy(warm.phase), sigma = copy(warm.sigma), nleaves = copy(warm.nleaves),
        depth_sum = copy(warm.depth_sum), varcounts = copy(warm.varcounts),
        leaf_variance = warm.leaf_variance === nothing ? nothing : copy(warm.leaf_variance),
        fitted = fitted,
    )
end

# `bins` is one matrix for every chain, or one per chain (the training rows of
# a fit with the hot deck, gap 6).
function _warmup_fitted(fit::BARTFit{T}, warm::_WarmupDraws{T}, bins, offsets) where {T}
    nwarm = length(warm.phase)
    nrows = size(bins isa AbstractMatrix ? bins : bins[1], 1)
    out = Array{T, 3}(undef, nwarm, length(warm.forests), nrows)
    acc = Vector{T}(undef, nrows)
    for (chain, forest) in enumerate(warm.forests), draw in 1:nwarm
        _retained_fits!(acc, forest, draw, bins isa AbstractMatrix ? bins : bins[chain])
        for i in 1:nrows
            out[draw, chain, i] = _draw_value(fit, acc[i])
        end
    end
    return _add_prediction_offsets!(out, offsets)
end
