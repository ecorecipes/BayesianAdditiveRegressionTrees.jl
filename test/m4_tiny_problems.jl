# The two exactly enumerable problems of milestone M4, used by
# test_grid_policy.jl (the package against the exact posterior, no engine)
# and by the reference suite (the classic engines against the same exact
# posterior). The numbers are literals: the data are fixed, not regenerated.
#
# `tiny_p1`: one predictor with four distinct values, each repeated five
# times, two trees. Every cutpoint separates rows at every node and every
# leaf holds at least five rows, so the package's default prior and the three
# engine policies below define the same posterior.
#
# `tiny_p2`: two predictors on a 3-by-2 lattice with two empty cells, one
# tree. The cell counts are (x1, x2) = (0, 0): 6, (1, 0): 3, (1, 1): 3,
# (2, 1): 6. Some rules that the grid allows leave a child empty, and some
# leave a child with three rows, so the default prior and the three engine
# policies define four different posteriors.
#
# Both responses are weak signals in unit noise and both use `alpha = 0.5`:
# the root-only state then keeps a posterior probability of a few percent
# (tiny_p2) or more (tiny_p1), and a chain that can only grow and prune moves
# between the trees that split first on different variables through it. With
# a strong signal that state is nearly unreachable and such a chain does not
# mix in any run of practical length, in any engine.

module M4Tiny

const P1 = (
    id = "tiny_p1",
    X = reshape(repeat([0.0, 1.0, 2.0, 3.0]; inner = 5), 20, 1),
    y = [
        -0.31, -0.77, 0.68, -0.57, 0.81, 0.09, 2.65, 0.98, 1.87, 0.59, -1.16, -0.48, 0.36,
        0.95, 1.26, 0.66, -2.84, -0.25, -0.18, -2.0,
    ],
    # Below the range, inside the second interval, inside the last interval.
    # No probe lies on a cutpoint: one engine sends such a value right.
    probes = reshape([-1.0, 1.4, 2.9], 3, 1),
    ntrees = 2, k = 1.5, sigest = 1.0, nu = 3.0, calibration_q = 0.9, alpha = 0.5,
    beta = 2.0,
)

const P2 = (
    id = "tiny_p2",
    X = hcat(vcat(fill(0.0, 6), fill(1.0, 6), fill(2.0, 6)), vcat(fill(0.0, 9), fill(1.0, 9))),
    y = [
        -0.1, -2.74, -0.22, -0.31, -0.14, -0.08, 1.52, 0.8, -0.5, 1.8, -0.57, -0.19, 2.56,
        1.54, 2.79, 1.71, 1.16, 1.94,
    ],
    # One probe in each occupied cell and one in an empty cell.
    probes = [0.0 0.0; 1.0 0.0; 1.0 1.0; 2.0 1.0; 2.0 0.0],
    ntrees = 1, k = 1.5, sigest = 1.0, nu = 3.0, calibration_q = 0.9, alpha = 0.5,
    beta = 2.0,
)

# The tree-prior policy that states each engine's target, as keywords of
# `bart`, `BARTSampler` and `TreePrior`, and the same as the fields of a
# `GridTreeReference.Support`. `:native` is the package's default.
#
# - dbarts 0.9-34: rule measure normalized over the grid, leaves non-empty
#   (design note specs/dbarts-gaussian, "Tree prior" and "Minimum leaf size
#   and support").
# - BART 2.9.10 `wbart`: variable mass 1/p over all columns that have a
#   cutpoint, every leaf of a non-root tree at least five rows
#   (bart-r-wbart-gaussian.md, "Rule measure at a node" and "Minimum leaf
#   size and support").
# - BayesTree 0.3-1.5: as dbarts, with the split probability multiplied by
#   0.001 at nodes holding fewer than five rows (bayestree-gaussian.md, "Tree
#   prior").
const POLICIES = (
    native = (keywords = (;), grid = nothing),
    dbarts = (
        keywords = (constraint_policy = :globally_conditioned_prior, min_leaf_n = 1),
        grid = (
            min_leaf_n = 1, all_variables = false, small_node_n = 0,
            small_node_factor = 1.0,
        ),
    ),
    bart_r = (
        keywords = (
            constraint_policy = :globally_conditioned_prior, min_leaf_n = 5,
            variable_mass = :uniform_all_variables,
        ),
        grid = (
            min_leaf_n = 5, all_variables = true, small_node_n = 0,
            small_node_factor = 1.0,
        ),
    ),
    bayestree = (
        keywords = (
            constraint_policy = :globally_conditioned_prior, min_leaf_n = 1,
            small_node_n = 5, small_node_split_factor = 0.001,
        ),
        grid = (
            min_leaf_n = 1, all_variables = false, small_node_n = 5,
            small_node_factor = 0.001,
        ),
    ),
)

# Adjacent midpoints of the sorted distinct values of each column.
function midpoints(X::Matrix{Float64})
    return [
        begin
            values = sort(unique(X[:, j]))
            [(values[i] + values[i + 1]) / 2 for i in 1:(length(values) - 1)]
        end for j in axes(X, 2)
    ]
end

# The transformed response: the training range mapped to [-0.5, 0.5].
function transformed(y)
    lo, hi = extrema(y)
    return (center = (lo + hi) / 2, scale = hi - lo, ystar = (y .- (lo + hi) / 2) ./ (hi - lo))
end

end # module
