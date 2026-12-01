# Categorical Subsets and Varying Coefficients

Most BART implementations, and [`bart`](@ref) with a table, turn an unordered
categorical predictor into one indicator per level. A tree built from
indicators can only peel levels off one at a time, so most groupings of the
levels are out of its reach. [`bart_flex`](@ref) instead splits a
categorical predictor by a **subset of its levels**, as in Deshpande's
flexBART (Deshpande 2025, *J. Comput. Graph. Stat.* 34(3)): at a node, the
levels that reach it are divided into two non-empty groups, and any
grouping can be reached in one rule.

The same function fits **varying-coefficient** models (VCBART):

```math
y = \beta_0(x) + \sum_{r=1}^{R} \beta_r(x)\, z_r + \varepsilon,
\qquad \varepsilon \sim N(0, \sigma^2),
```

with one sum of trees per coefficient function, the trees splitting on the
predictors `x` and the modifiers `z` entering linearly. The response may
also be binary (probit or logit link on the right-hand side), and a
Gaussian response may have a variance function of its own, ``\log
\sigma^2(x)`` a further sum of trees; Linero's sparse Dirichlet prior on the
splitting variables is available for every model.

## Using it

```jldoctest flex
julia> using BayesianAdditiveRegressionTrees

julia> g = repeat(["a", "b", "c", "d", "e", "f"], 20);

julia> mu = Dict("a" => 1.0, "b" => 1.0, "c" => -1.0, "d" => -1.0, "e" => 0.0, "f" => 0.0);

julia> y = [mu[v] for v in g] .+ 0.2 .* sin.(1:120);

julia> fit = bart_flex((g = g,), y; ntrees = 20, nburn = 200, nsave = 200, seed = 1);

julia> f = predict(fit, (g = ["a", "c", "e"],));

julia> all(abs.(f .- [1.0, -1.0, 0.0]) .< 0.2)
true
```

A varying-coefficient model takes the modifiers as `Z`;
[`varying_coefficients`](@ref) returns the draws of every coefficient
function in the original units, the intercept first:

```jldoctest flex
julia> z = cos.(1:120);

julia> slope = Dict("a" => 2.0, "b" => 2.0, "c" => 0.0, "d" => 0.0, "e" => -1.0, "f" => -1.0);

julia> y = [slope[v] for v in g] .* z .+ 0.1 .* sin.(1:120);

julia> fit = bart_flex((g = g,), y; Z = z, ntrees = 20, nburn = 300, nsave = 300, seed = 2);

julia> beta = varying_coefficients(fit, (g = ["a", "c", "e"],));

julia> b1 = vec(sum(beta[:, :, 2]; dims = 1)) ./ 300;

julia> all(abs.(b1 .- [2.0, 0.0, -1.0]) .< 0.3)
true
```

A binary response takes `outcome = ProbitOutcome()` or `LogitOutcome()`;
`predict` then returns probabilities. A heteroskedastic model names the
predictors of its variance ensemble, and
[`conditional_variance`](@ref conditional_variance(::FlexFit, ::Any))
returns the draws of ``\sigma^2(x)``:

```jldoctest flex
julia> labels = [v in ("a", "b") ? 1 : 0 for v in g];

julia> probit = bart_flex((g = g,), labels; outcome = ProbitOutcome(), ntrees = 20,
                          nburn = 200, nsave = 200, seed = 3);

julia> p = predict(probit, (g = ["a", "c"],)); p[1] > 0.5 > p[2]
true

julia> x = collect(range(0, 1; length = 120));

julia> y = [mu[v] for v in g] .+ (0.1 .+ x) .* cos.(17 .* (1:120));

julia> hetero = bart_flex((g = g, x = x), y; variance_ensemble = ["x"], ntrees = 20,
                          nburn = 300, nsave = 300, seed = 4);

julia> v = conditional_variance(hetero, (g = ["a", "a"], x = [0.05, 0.95]));

julia> sum(v[1, :]) < sum(v[2, :])
true
```

```@docs
bart_flex
FlexFit
varying_coefficients(::FlexFit, ::Any)
predict(::FlexFit, ::Any)
conditional_variance(::FlexFit, ::Any)
```

## The prior over decision rules

A node at depth ``d`` is internal with probability
``\alpha (1 + d)^{-\beta}`` if it has a rule, and terminal otherwise. Its
splitting variable is uniform over the eligible predictors that have a rule
at the node. For a numeric predictor the cutpoint is uniform over the
cutpoints of its grid that lie inside the interval the node's ancestors
leave. For a categorical predictor, let ``A`` be the set of its levels that
the node's ancestors leave available; with ``|A| \ge 2`` the left set is a
uniformly chosen ordered split of ``A`` into two non-empty groups
(``2^{|A|} - 2`` choices), and with ``|A| < 2`` the predictor has no rule.
The rule law at a node depends only on the node's ancestors, so the grow
move, which draws its rule from it, cancels it in the
Metropolis-Hastings ratio.

**Network-structured levels.** When the levels are the vertices of a graph
(`adjacency = Dict("g" => A)`, `A` a symmetric 0/1 matrix over the levels
in the order of `fit.levels`), a split cuts the graph induced on ``A``: a
uniform spanning tree is drawn by Wilson's algorithm and one of its edges
deleted, uniformly (`graph_cut = :uniform_edge`) or with probability
proportional to the size of the smaller side (`:balanced_edge`); either
side goes left with probability 1/2. `graph_cut = :fiedler` splits a
connected induced graph by the sign of its Fiedler vector, an eigenvector
of the second smallest eigenvalue of the Laplacian ``D - A`` (negative
entries left, the rest right), and `:spanning_tree_fiedler` does the same
on a uniform spanning tree. The sign of an eigenvector, and the vector
itself when that eigenvalue is repeated (a cycle, a star), are not
determined; the package draws the Fiedler vector uniformly on the unit
sphere of its eigenspace, so the law of the cut does not depend on the
eigen-solver, and counts entries of absolute value at most `1e-9` as zero.
A disconnected induced graph sends each component left or right with
probability 1/2, both sides non-empty. With the edge cuts, each group of
levels a rule forms is then connected in the graph.

**Nested predictors.** When each level of one categorical predictor occurs
with exactly one level of another with fewer levels (counties in states),
the pair is nested. `nest_variables = true` restricts the splitting
variable by flexBART's options 0 to 3 (`nest_option`), and
`nest_levels = true` restricts a nested predictor's available levels to
those consistent with the rules on its relatives above the node. Under
option 3, a component of exactly two nested predictors has no eligible
member at a node without a categorical split directly above it, so with
only those two predictors the trees never split; option 0 does not have
this property.

**Missing values.** `missing_level = true` gives a categorical predictor
with missing values a level of its own, the last, which rules treat like
any other level; a missing value in new data then routes through it.
Without it a missing categorical value is an error, as is a missing
numeric value.

**The sparse prior.** With `sparse = true` each ensemble ``r``, the
variance ensemble included, has its own splitting probabilities
``\theta_r \sim \mathrm{Dirichlet}(\eta_r, \dots, \eta_r)`` over its
``p_r`` predictors, with ``\eta_r / (1 + \eta_r) \sim
\mathrm{Beta}(a, b)`` (`sparse_a = 0.5`, `sparse_b = 1` by default; this is
Linero's prior with ``\rho = p_r``). The variable of a rule has
probability ``\theta_j / W``, ``W`` the total of ``\theta`` over the
predictors that have a rule at the node. Given the trees,
``p(\theta \mid T, \eta) \propto \mathrm{Dir}(\theta; \eta + c)
\prod_u W_u(\theta)^{-1}``, ``c`` the rule counts: ``\theta`` is drawn
from ``\mathrm{Dir}(\eta + c)`` and accepted with probability
``\min(1, \prod_u W_u(\theta) / W_u(\theta'))``, which is one when every
predictor has a rule at every node (flexBART's case), and ``\eta`` by an
independence step from its prior. The draws are kept in
`fit.split_probabilities` and `fit.concentration`. The sparse prior is off
by default (flexBART's default is on) and cannot be combined with
`nest_variables`, under which flexBART ignores it.

**Prior draws.** [`flex_prior_draws`](@ref) draws trees from this prior
on given predictors, without a response, and reports how they partition the
rows: the numbers of leaves, of leaves with one row and with none, the leaf
sizes, the rule counts and the proportion of draws in which two rows share
a leaf (the co-clustering kernel), as flexBART's `rflexBART` does for prior
elicitation.

```@docs
flex_prior_draws
```

## The sampler

Each iteration updates every tree of every ensemble in turn: one grow or
prune Metropolis-Hastings step on the structure with the leaf values
integrated out, then every leaf from its normal conditional, then
``\sigma^2`` from its inverse-gamma conditional. With ``\rho`` the partial
residual of a tree of ensemble ``r`` and a leaf prior
``N(\mu_0, \tau_r^2)``, a leaf has precision
``P = \tau_r^{-2} + \sigma^{-2} \sum z_{ir}^2`` and mean
``(\tau_r^{-2}\mu_0 + \sigma^{-2} \sum z_{ir}\rho_i) / P``. The kernel
leaves the posterior invariant. The analytic tests check the rule prior and
the tree prior against a complete enumeration of small state spaces
(including network cuts through every spanning tree and the nested
options), the package's step against the exact transition matrix, and the
posterior of one tree, and of two varying-coefficient ensembles, against
the exact posterior.

A probit model draws Albert and Chib's truncated-normal latents before each
sweep, and a logit model Pólya-Gamma latents (Polson, Scott and Windle
2013), which turn the tree updates into the weighted Gaussian ones above
(``\sigma = 1``, weight ``\omega_i``). In a heteroskedastic model the mean
trees take the weights ``1/\sigma^2(x_i)``. A variance tree has no
conjugate leaf: with ``s_i = r_i^2 e^{-\lambda_{-t}(x_i)}`` (``r`` the mean
residual, ``\lambda_{-t}`` the other variance trees), a leaf with ``n`` rows
has the log target ``-n m/2 - (\sum s_i) e^{-m}/2 + \log N(m; \mu_0,
\tau^2)``, which is concave. Its Laplace approximation proposes the
children's values of a grow (and the parent's of a prune) in a joint
structure-and-leaf Metropolis-Hastings step, and then each leaf in an
independence step; the approximation depends only on the rows of the leaf
and on what the move does not change, so both steps are exact. flexBART's
logit and variance samplers are approximate, and the package does not
copy them. The analytic tests check the sparse prior against the exact
posterior of one tree with ``\theta`` and ``\eta`` integrated out, the
probit and logit models and the variance tree against exact posteriors
computed by quadrature, and the mean trees with given per-row variances
against the exact Gaussian posterior.

## Relation to flexBART

The model is the package's own; its prior is flexBART's as the approved
specification states it, except where the engine departs from its paper or
the package chooses otherwise: numeric predictors use the package's
cutpoint grids rather than continuous cutpoints on a padded rescaling; a
categorical predictor with fewer than two available levels has no rule
(flexBART resets its levels and allows a split that leaves a child empty);
each network applies to its own predictor; the Fiedler vector's sign and
repeated eigenvalues follow the package's convention above; the sparse
prior is normalised over the predictors that have a rule and is off by
default. Where flexBART departs from its own model, the package implements
the model: its several-ensemble heteroskedastic sampler lets every ensemble
split on every predictor once the sparse prior is on, its sparse prior has
no effect under the nested variable rule, a predictor whose probability
underflows to zero is excluded for good, its heteroskedastic fits crash
under the nested variable rule (the package runs them), and its slope
ensembles in a heteroskedastic model get the variance ensemble's default
priors. A statistical-equivalence screen against
flexBART 2.0.6, declared before it was run, is recorded in the repository
(`test/reference/m9-flexbart-manifest.json` and the summaries
`test/reference/results/summary-m9-flexbart-*.json`).
