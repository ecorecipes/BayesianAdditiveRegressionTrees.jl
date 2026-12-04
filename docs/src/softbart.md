# Soft Trees

A BART tree sends an observation down one branch at every split, so the
fitted function is a step function. A *soft* decision tree (Linero and Yang
2018, the model of the R package SoftBart) sends it down both, with
probabilities given by a smooth gate:

```math
\psi_b(x) = \operatorname{logistic}\!\left(\frac{c_b - x_{j_b}}{\tau}\right)
```

is the probability of going left at a branch on column ``j_b`` with cutpoint
``c_b``, and a leaf receives the product of the probabilities on its path.
The tree's value is ``\sum_l \mu_l \phi_l(x)``, a weighted average of its
leaves, and the ensemble a sum of such trees. The bandwidth ``\tau`` of each
tree is learned: a small ``\tau`` recovers the hard split, a large one a
gentle ramp. The fitted function is smooth, and a sum of a few soft trees can
represent a smooth trend that a hard ensemble approximates with many steps.

[`bart_soft`](@ref) fits the model:

```jldoctest soft
julia> using BayesianAdditiveRegressionTrees

julia> X = reshape(collect(0.005:0.01:0.995), 100, 1);

julia> y = sin.(2pi .* vec(X)) .+ 0.1 .* cos.(37 .* (1:100));

julia> fit = bart_soft(X, y; nburn = 200, nsave = 200, seed = 3)
SoftFit(gaussian, 200 draws x 1 chain, 20 soft trees)

julia> size(predict(fit, X; draws = true))
(200, 1, 100)
```

`predict(fit, X)` is the posterior mean of the regression function in the
original units (of ``P(y = 1)`` for `outcome = ProbitOutcome()`), `fitted(fit)` the
same at the training rows, and [`posterior_inclusion_probabilities`](@ref)
the fraction of draws in which a group of columns is used. The fit also
holds the draws of ``\sigma``, of the leaf scale, of every tree's bandwidth
(`fit.bandwidths`), of the split proportions and of their concentration.

```@docs
bart_soft
SoftFit
predict(::SoftFit, ::Any)
fitted(::SoftFit)
sigma(::SoftFit)
posterior_inclusion_probabilities(::SoftFit)
```

## The prior

On the normalised scale (response standardized, predictors mapped to
``[0, 1]`` by their training empirical distribution functions):

- a node at depth ``d`` is a branch with probability ``\alpha (1 + d)^{-\beta}``;
- its column is drawn by group, with probability ``s_g``, then uniformly
  within the group; its cutpoint is uniform on the range of the column in the
  node's cell, so every split is possible and there is no minimum leaf size;
- leaves ``\mu \sim N(0, \sigma_\mu^2)``, each tree's
  ``\tau \sim \text{Exponential}(\text{rate } 10)``;
- the split proportions ``s \sim \text{Dirichlet}(a/G, \dots, a/G)`` with
  ``a / (a + A) \sim \text{Beta}(0.5, 1)`` and ``A`` the number of columns,
  the sparsity prior of Linero (2018): with a small ``a`` most proportions are
  near zero and the ensemble uses few predictors;
- ``\sigma`` and ``\sigma_\mu`` half-Cauchy, with scales an estimate of the
  noise (the package's [`noise_scale_estimate`](@ref)) and
  ``3 / (k \sqrt{T})``, ``k = 2``.

The probit outcome fixes ``\sigma = 1``, uses ``k = 1`` and the offset
``\Phi^{-1}(\bar y)``, and draws truncated normal latents (Albert and Chib).

## The transition

Integrating the leaves out of one tree, with ``\Phi`` the matrix of leaf
weights at the training rows and ``r`` the partial residuals,
``Q = \Phi^\top \Phi / \sigma^2 + I / \sigma_\mu^2`` and the integrated
likelihood is ``\log N(r;\ 0,\ \sigma^2 I + \sigma_\mu^2 \Phi \Phi^\top)``,
computed in the leaf space. A sweep updates every tree by

1. with probability 0.4, a whole tree drawn from the prior, its bandwidth
   included, accepted on the ratio of integrated likelihoods;
2. a birth, death or change (probabilities 0.35, 0.35 and 0.3; birth only
   from a single leaf), the move-type probabilities entering the ratio; a
   change redraws a branch's column and cutpoint from the prior on its cell
   and accounts for the cutpoint ranges of its descendants;
3. a log-scale random walk on the bandwidth;
4. the leaves from their Gaussian conditional;

and then ``\sigma`` and ``\sigma_\mu`` by independence Metropolis-Hastings
steps, and, after the first half of burn-in, ``s`` from its Dirichlet
conditional and the concentration by slice sampling. Every step leaves the
posterior stated above invariant.

These are checked against computations that do not use the package: the leaf
weights and the integrated likelihood against the Gaussian in observation
space; the hard-tree limit as ``\tau \to 0`` against the package's hard-tree
kernel; the tree prior's leaf count; the noise-scale and concentration steps
against quadrature; and the long-run frequencies and probe means of a
one-tree model against its exact posterior by quadrature, with the bandwidth
fixed and learned.

## Departures from SoftBart 1.0.3

The approved specification of SoftBart 1.0.3 records four places where its
chain does not leave its own stated posterior invariant. The package uses the
exact step in each, so the two are not expected to agree on every
functional:

- the choice between birth-death and change (0.7) is left out of the
  engine's acceptance ratio, which matters between a single leaf and a stump;
- the engine's change move draws the new cutpoint on an interval that is
  correct only at the root;
- an accepted prior redraw resets the engine's bandwidth to its initial
  value rather than drawing it;
- the concentration is drawn on a 999-point grid rather than continuously.

The statistical-equivalence screen declared in
`test/reference/m9-softbart-manifest.json` measures the effect of each on
the posterior; its summaries are
`test/reference/results/summary-m9-softbart-*.json`.

## SoftBart's further options

Each is off by default (keywords of [`bart_soft`](@ref) and of the two
models below):

- `update_alpha`, `update_beta`: learn the tree-shape parameters, with
  ``\alpha \sim U(0.5, 1)`` and ``\beta \sim N^+(0, 2^2)``, by independence
  steps from the prior accepted on the branching-process likelihood of the
  trees (exact given the trees). This prior gives mass to ``\beta`` near 0,
  where with ``\alpha > 1/2`` the prior's expected tree size grows without
  bound; the bound on the proposals below then acts routinely, as expected;
- `update_bandwidth_rate`: learn the rate ``\lambda`` of the bandwidth prior,
  ``\lambda \sim \text{Exponential}(0.1)``, by its Gamma conditional;
- `temperature = κ`: sample the prior times the likelihood to the power
  ``\kappa``;
- `weights`: known precision weights, as for [`bart`](@ref);
- `update_ntrees`: a reversible-jump move on the number of trees ``T``. Its
  target has the count prior ``P(T) \propto q (1 - q)^{T - 1}`` with the mass
  at ``T = 1`` halved, the half-Cauchy scale of ``\sigma_\mu`` proportional
  to ``T^{-1/2}``, and trees from the tree prior. A birth adds a tree drawn
  from the prior, a death removes one chosen uniformly, and every leaf and
  both leaf scales are multiplied by ``\sqrt{T / T'}``; the scale-family
  priors cancel the Jacobian of that rescaling exactly, so the ratio is the
  likelihood ratio times ``1 - q`` (birth) or ``1 / (1 - q)`` (death). The
  likelihood is the chain's own, weighted and tempered, and the running fit
  is refreshed after an accepted move.

```jldoctest soft
julia> moving = bart_soft(X, y; update_ntrees = true, ntrees_probability = 0.1,
           nburn = 100, nsave = 50, seed = 4);

julia> minimum(moving.ntrees) >= 1
true
```

The varying-coefficient model ``y = \alpha(x) + z \beta(x) + \varepsilon``
and the partial-linear model ``y = r(x) + Z^\top b + \varepsilon`` (flat
prior on ``b``) are SoftBart's two formula interfaces. In the first, the
slope ensemble is updated on ``(y - \alpha(x)) / z`` with precisions ``z^2``,
which is its exact conditional, and a row with ``z = 0`` drops out of that
step; in the second, ``b`` is drawn from its Gaussian conditional before each
forest update. [`SoftSampler`](@ref) is the soft forest as a sampler that a
larger Gibbs scheme drives, like [`BARTSampler`](@ref).

```@docs
bart_soft_varying
SoftVaryingFit
varying_coefficients(::SoftVaryingFit, ::Any)
predict(::SoftVaryingFit, ::Any, ::Any)
fitted(::SoftVaryingFit)
bart_soft_partial_linear
SoftPartialLinearFit
predict(::SoftPartialLinearFit, ::Any, ::Any)
fitted(::SoftPartialLinearFit)
sigma(::Union{SoftVaryingFit, SoftPartialLinearFit})
SoftSampler
sample!(::SoftSampler, ::Any)
set_response!(::SoftSampler, ::AbstractVector)
set_weights!(::SoftSampler, ::Any)
fitted(::SoftSampler)
predict(::SoftSampler, ::Any)
sigma(::SoftSampler)
```

These options depart from SoftBart 1.0.3 where its own steps do not sample
its stated model (specification addendum 1): its tree-count move ignores the
weights and the temperature, leaves its running fit stale after an accepted
move in `softbart()`, and fails with an index error when the count grows
while saving; its partial-linear coefficient draw is not tempered; and a
zero ``z`` makes every draw of its varying-coefficient model non-finite.
The package does not offer the forest object's rollback, which in SoftBart
reads freed memory.

## The bound on the proposals

The prior redraw and the birth of the tree-count move propose a whole tree
from the tree prior. The expected size of such a tree is
``E[L] \gtrsim \exp(\beta (2\alpha)^{1/\beta})`` leaves, finite for every
``\beta > 0`` but growing faster than exponentially as ``\beta \to 0`` with
``\alpha > 1/2``, and the integrated likelihood of a tree of ``L`` leaves
costs ``O(L^3)``. Under `update_beta` the prior and the posterior of
``\beta`` keep positive density at 0, so the expected cost of an unbounded
proposal is infinite at stationarity, and over a long enough chain
arbitrarily expensive proposals occur.

`proposal_max_leaves` (default 256 leaves, a choice on cost grounds) bounds
the proposals: the acceptance of a redraw is multiplied by
``1\{L(T) \le N\}\,1\{L(T') \le N\}`` and that of a count birth or death by
``1\{L(t^*) \le N\}``, ``t^*`` the tree created or removed (chosen among all
trees). A symmetric factor keeps detailed balance, so each step stays exact
and the posterior is unchanged: trees with more than ``N`` leaves remain in
its support and are reached by births. A proposal is abandoned as soon as it
passes ``N`` leaves, and a redraw of a tree already larger is skipped; each
counts as a rejected proposal in `acceptance`. Where the bound never acts the
fit is the same, bit for bit, as without it; at the default prior
(``\alpha = 0.95``, ``\beta = 2``) a prior tree has more than 16 leaves
with probability about ``2 \times 10^{-12}``. With `update_beta` the bound
acts routinely; this is expected, and it costs mixing of the affected trees,
not correctness. `proposal_max_leaves = nothing` removes the bound, and the
sampler may then not terminate under `update_beta`. Large `redraw_current`
counts in [`proposal_cap_events`](@ref) mean that current trees exceed the
bound, so they are redrawn only after pruning has shrunk them; with a prior
that puts much of its mass on trees larger than the bound (for example a
fixed small ``\beta``), raise `proposal_max_leaves`.

The integrated likelihood factors the leaf precision matrix with a
hand-written Cholesky factorization for trees of at most 64 leaves and with
LAPACK for larger trees; the two agree to rounding, and only fits with trees
of more than 64 leaves use LAPACK. LAPACK runs on the BLAS threads, whose
number the package leaves as set: with several chains on Julia threads,
`LinearAlgebra.BLAS.set_num_threads(1)` keeps the two kinds of threads from
competing for the same cores.

[`proposal_cap_events`](@ref) gives the bound's events per chain (per
ensemble for the varying-coefficient model), a fit in which the bound acted
warns once, and a [`SoftSampler`](@ref) warns on the first `sample!` call
in which its counts rise.

A fixed ``\beta = 0`` with ``\alpha > 1/2`` (or with `update_alpha`) is
refused: the tree prior is then a supercritical branching process that gives
positive probability to infinite trees, not a proper prior on finite trees.

```@docs
proposal_cap_events
```
