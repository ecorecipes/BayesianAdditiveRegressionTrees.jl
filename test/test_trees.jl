# M2: the node-pool tree and hard routing (src/trees.jl, src/rules.jl).
# Layers T4 (invariants) and T8 (type stability, allocations) of
# design note plan/testing-and-validation.

using StableRNGs: StableRNG

# Structure of a tree written independently of the pool: nested tuples in the
# format of tree_reference.jl.
function m2_nested(tree::Tree, node = Int32(1))
    tree.left[node] == 0 && return nothing
    left::Any = m2_nested(tree, tree.left[node])
    right::Any = m2_nested(tree, tree.right[node])
    return (Int(tree.variable[node]), Int(tree.cutpoint[node]), left, right)
end

# Grow and prune a tree at random, mirroring every operation on a nested
# tuple by path. Returns the tree and the mirror.
function m2_random_tree_walk(rng, tree::Tree, steps; check = identity)
    mirror::Any = m2_nested(tree)
    for _ in 1:steps
        leaf_ids = collect(leaves(tree))
        cherry_ids = collect(cherries(tree))
        if isempty(cherry_ids) || rand(rng) < 0.55
            node = rand(rng, leaf_ids)
            variable, cutpoint = rand(rng, 1:4), rand(rng, 1:9)
            path = m2_path_to(tree, node)
            grow!(tree, node, variable, cutpoint)
            mirror = TreeReference.replace_at(mirror, path, (variable, cutpoint, nothing, nothing))
        else
            node = rand(rng, cherry_ids)
            path = m2_path_to(tree, node)
            prune!(tree, node)
            mirror = TreeReference.replace_at(mirror, path, nothing)
        end
        check(tree)
    end
    return tree, mirror
end

function m2_path_to(tree::Tree, node)
    path = Symbol[]
    while tree.parent[node] != 0
        parent = tree.parent[node]
        pushfirst!(path, tree.left[parent] == node ? :l : :r)
        node = parent
    end
    return Tuple(path)
end

@testset "Trees and routing" begin

    @testset "a new tree is a valid root" begin
        tree = Tree()
        @test tree isa Tree{Float64}
        @test validate_tree(tree)
        @test tree.nleaves == 1
        @test tree.ncherries == 0
        @test tree.used[1] && tree.parent[1] == 0 && tree.depth[1] == 0
        @test collect(leaves(tree)) == Int32[1]
        @test isempty(collect(internal_nodes(tree)))
        @test isempty(collect(cherries(tree)))
        @test tree_key(tree) == "."
        @test eltype(leaves(tree)) == Int32
        @test Tree{Float32}().value isa Vector{Float32}
        @test validate_tree(Tree(; capacity = 1))
        @test sprint(show, tree) == "Tree{Float64}(1 nodes, 1 leaves, .)"
        @test_throws ArgumentError("capacity must be an integer >= 1, got 0") Tree(; capacity = 0)
    end

    @testset "grow and prune" begin
        tree = Tree(; capacity = 7)
        left, right = grow!(tree, 1, 2, 3)
        @test (left, right) == (2, 3)
        @test validate_tree(tree)
        @test tree.nleaves == 2 && tree.ncherries == 1
        @test tree.parent[left] == 1 && tree.parent[right] == 1
        @test tree.depth[left] == 1 && tree.depth[right] == 1
        @test (tree.variable[1], tree.cutpoint[1]) == (2, 3)
        @test collect(cherries(tree)) == Int32[1]

        # Growing a child of a cherry: the parent stops being one.
        grow!(tree, left, 1, 1)
        @test validate_tree(tree)
        @test tree.nleaves == 3 && tree.ncherries == 1
        @test collect(cherries(tree)) == Int32[left]
        @test collect(internal_nodes(tree)) == Int32[1, left]
        @test tree_key(tree) == "(2:3 (1:1 . .) .)"

        # Growing the other child: two cherries, the root still is not one.
        grow!(tree, right, 3, 2)
        @test validate_tree(tree)
        @test tree.nleaves == 4 && tree.ncherries == 2
        @test tree_key(tree) == "(2:3 (1:1 . .) (3:2 . .))"
        @test tree.nfree == 0

        # Pruning one of two cherries does not make the parent a cherry;
        # pruning the second does.
        prune!(tree, left)
        @test validate_tree(tree)
        @test tree.ncherries == 1 && collect(cherries(tree)) == Int32[right]
        prune!(tree, right)
        @test validate_tree(tree)
        @test tree.ncherries == 1 && collect(cherries(tree)) == Int32[1]
        prune!(tree, 1)
        @test validate_tree(tree)
        @test tree_key(tree) == "." && tree.nleaves == 1 && tree.ncherries == 0
    end

    @testset "argument errors state what was received" begin
        tree = Tree()
        grow!(tree, 1, 1, 1)
        @test_throws ArgumentError("node must be a leaf, got the internal node 1") grow!(tree, 1, 1, 1)
        @test_throws ArgumentError("node must be the id of a node in use, got 9") grow!(tree, 9, 1, 1)
        @test_throws ArgumentError("node must be the id of a node in use, got 0") grow!(tree, 0, 1, 1)
        @test_throws ArgumentError("node must be the id of a node in use, got 400") prune!(tree, 400)
        @test_throws ArgumentError(
            "variable and cutpoint must be integers in 1:2147483647, got variable = 0 and cutpoint = 1"
        ) grow!(tree, 2, 0, 1)
        @test_throws ArgumentError(
            "variable and cutpoint must be integers in 1:2147483647, got variable = 1 and cutpoint = -2"
        ) grow!(tree, 2, 1, -2)
        @test_throws ArgumentError(
            "node must be an internal node whose two children are leaves, got 2"
        ) prune!(tree, 2)
        grow!(tree, 2, 1, 1)
        @test_throws ArgumentError(
            "node must be an internal node whose two children are leaves, got 1"
        ) prune!(tree, 1)
        # A failed call changes nothing.
        @test validate_tree(tree)
        @test tree_key(tree) == "(1:1 (1:1 . .) .)"
    end

    @testset "the free list: reuse, capacity and no allocation" begin
        tree = Tree(; capacity = 3)
        grow!(tree, 1, 1, 1)
        @test tree.nfree == 0
        before = copy(tree)
        # A grow followed by the prune of the same node restores every array.
        prune!(tree, 1)
        grow!(tree, 1, 1, 1)
        @test m2_identical_trees(tree, before)

        # Without spare nodes the arrays are enlarged to 2c + 1.
        grow!(tree, 2, 1, 1)
        @test length(tree.parent) == 7
        @test validate_tree(tree)
        sizehint!(tree, 31)
        @test length(tree.parent) == 31 && validate_tree(tree)
        sizehint!(tree, 5)                      # never shrinks
        @test length(tree.parent) == 31

        # With capacity reserved, grow and prune allocate nothing.
        function grow_prune_allocations(tree)
            leaf = first(leaves(tree))
            return @allocated begin
                grow!(tree, leaf, 2, 5)
                prune!(tree, leaf)
            end
        end
        grow_prune_allocations(tree)
        @test grow_prune_allocations(tree) == 0
        @test validate_tree(tree)
    end

    @testset "copy, equality and the canonical key" begin
        rng = StableRNG(20261127)
        for trial in 1:40
            tree, mirror = m2_random_tree_walk(rng, Tree(), 30)
            @test validate_tree(tree)
            @test m2_nested(tree) == mirror
            @test tree_key(tree) == TreeReference.key(mirror)

            duplicate = copy(tree)
            @test m2_identical_trees(duplicate, tree)
            @test duplicate == tree && hash(duplicate) == hash(tree)
            # The copy is independent.
            grow!(duplicate, first(leaves(duplicate)), 4, 9)
            @test duplicate != tree
            @test validate_tree(tree) && validate_tree(duplicate)

            # Equality ignores node ids: the same shape built in another
            # order, in a pool of another size, is equal and has the same key.
            rebuilt = m2_to_tree(mirror)
            @test rebuilt == tree && hash(rebuilt) == hash(tree)
            @test tree_key(rebuilt) == tree_key(tree)
        end

        a, b = Tree(), Tree()
        grow!(a, 1, 1, 2)
        grow!(b, 1, 1, 3)
        @test a != b && tree_key(a) != tree_key(b)      # same shape, different cutpoint
        b = copy(a)
        b.value[2] = 0.5
        @test a != b && tree_key(a) == tree_key(b)      # the key ignores leaf values
        @test Tree() == Tree{Float64}(; capacity = 3)
    end

    @testset "invariants hold along random grow and prune sequences" begin
        rng = StableRNG(7)
        tree = Tree(; capacity = 1)
        m2_random_tree_walk(rng, tree, 600; check = t -> (@test validate_tree(t)))
        @test tree.nleaves == length(collect(leaves(tree)))
        @test tree.ncherries == length(collect(cherries(tree)))
        @test length(collect(internal_nodes(tree))) == tree.nleaves - 1
    end

    @testset "validate_tree reports each violation" begin
        function broken(change!)
            tree = Tree()
            l, r = grow!(tree, 1, 1, 1)
            grow!(tree, l, 2, 2)
            change!(tree)
            return tree
        end
        @test_throws ErrorException validate_tree(broken(t -> (t.depth[2] = 7)))
        @test_throws ErrorException validate_tree(broken(t -> (t.parent[3] = 2)))
        @test_throws ErrorException validate_tree(broken(t -> (t.nleaves = 5)))
        @test_throws ErrorException validate_tree(broken(t -> (t.ncherries = 2)))
        @test_throws ErrorException validate_tree(broken(t -> (t.right[1] = 0)))
        @test_throws ErrorException validate_tree(broken(t -> (t.cutpoint[1] = 0)))
        @test_throws ErrorException validate_tree(broken(t -> (t.variable[3] = 1)))
        @test_throws ErrorException validate_tree(broken(t -> (t.used[3] = false)))
        @test_throws ErrorException validate_tree(broken(t -> (t.nfree += 1)))
        @test_throws ErrorException validate_tree(broken(t -> (t.free[1] = 1)))
        @test_throws ErrorException validate_tree(broken(t -> (t.right[2] = 1)))
        @test_throws ErrorException validate_tree(broken(t -> (t.value[1] = 1.0)))
        @test_throws ErrorException validate_tree(broken(t -> (t.parent[1] = 2)))
    end

    @testset "routing: bins against literal comparisons" begin
        rng = StableRNG(11)
        n, p = 40, 4
        # Ties in every column, and one constant column.
        X = hcat(rand(rng, 0:5, n), rand(rng, 0:2, n), fill(3, n), round.(randn(rng, n); digits = 1))
        data = BARTData(X, randn(rng, n))
        @test isempty(data.cutpoints[3])

        for trial in 1:60
            # A random tree whose rules exist in the grids.
            tree = Tree()
            for _ in 1:rand(rng, 0:8)
                variable = rand(rng, [1, 2, 4])
                grow!(
                    tree, rand(rng, collect(leaves(tree))), variable,
                    rand(rng, eachindex(data.cutpoints[variable]))
                )
            end
            leaf_ids = leaf_nodes(tree, data)
            @test leaf_ids isa Vector{Int32} && length(leaf_ids) == n
            for i in 1:n
                @test leaf_ids[i] == leaf_node(tree, data.bins, i)
                @test leaf_ids[i] == leaf_node_reference(tree, data, X[i, :])
                @test leaf_ids[i] in leaves(tree)
            end

            # New rows: exactly on a cutpoint, just beside it, and far
            # outside the training range, routed by the same rule.
            Xnew = randn(rng, 30, p)
            for i in 1:30, j in 1:p
                isempty(data.cutpoints[j]) && continue
                c = rand(rng, data.cutpoints[j])
                Xnew[i, j] = rand(rng, (c, nextfloat(c), prevfloat(c), -1.0e9, 1.0e9, Xnew[i, j]))
            end
            new_ids = leaf_nodes(tree, data, Xnew)
            @test new_ids == [leaf_node_reference(tree, data, Xnew[i, :]) for i in 1:30]
        end

        # A root-only tree sends everything to the root.
        @test all(==(1), leaf_nodes(Tree(), data))
        @test leaf_node_reference(Tree(), data, [1.0e300, -1.0e300, 0.0, 0.0]) == 1

        # Equality goes left, the next float goes right.
        one_column = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0])
        stump = Tree()
        grow!(stump, 1, 1, 2)
        @test leaf_nodes(stump, one_column, reshape([1.5, nextfloat(1.5)], 2, 1)) == [2, 3]
        @test leaf_node_reference(stump, one_column, [1.5]) == 2
        @test leaf_node_reference(stump, one_column, [nextfloat(1.5)]) == 3
    end

    @testset "routing rejects rules the data do not have" begin
        data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0])
        wrong_variable = Tree()
        grow!(wrong_variable, 1, 2, 1)
        @test_throws ArgumentError(
            "the rule of node 1 names variable 2, but the data have 1 predictors"
        ) leaf_nodes(wrong_variable, data)
        wrong_cutpoint = Tree()
        grow!(wrong_cutpoint, 1, 1, 4)
        @test_throws ArgumentError(
            "the rule of node 1 names cutpoint 4 of variable 1, which has 3 cutpoints"
        ) leaf_nodes(wrong_cutpoint, data)
        @test_throws ArgumentError leaf_nodes(wrong_cutpoint, data, zeros(2, 1))
        @test_throws ArgumentError leaf_node_reference(wrong_cutpoint, data, [0.0])
        @test_throws ArgumentError(
            "x must have one value per predictor (1), got length 2"
        ) leaf_node_reference(Tree(), data, [0.0, 1.0])
        @test_throws ArgumentError leaf_node_reference(Tree(), data, [NaN])
        @test_throws ArgumentError leaf_nodes(Tree(), data, zeros(2, 3))
    end

    @testset "type stability and allocations" begin
        data = BARTData(reshape([0.0, 1.0, 2.0, 3.0], 4, 1), [1.0, 2.0, 4.0, 5.0])
        tree = Tree(; capacity = 15)
        @test (@inferred grow!(tree, 1, 1, 2)) === (Int32(2), Int32(3))
        @test (@inferred leaf_node(tree, data.bins, 1)) === Int32(2)
        @test (@inferred prune!(tree, 1)) === tree
        @test (@inferred tree_key(tree)) == "."
        @test (@inferred validate_tree(tree)) === true
        @test (@inferred copy(tree)) isa Tree{Float64}
        grow!(tree, 1, 1, 2)
        route_allocations(tree, bins) = @allocated leaf_node(tree, bins, 3)
        route_allocations(tree, data.bins)
        @test route_allocations(tree, data.bins) == 0
    end
end
