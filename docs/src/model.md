# The BART Model

This page states the model that [`bart`](@ref) fits and the Markov chain it
runs. The model is this package's own *finite-grid* Gaussian BART. Its
defaults follow the usual conventions of the BART literature, but several
details that implementations settle differently are settled here in one
stated way, and those details are part of the model. The last section lists
them. No equivalence with another implementation's defaults is claimed.

## Sum of trees

The response is transformed once, by default so that its training range is
``[-0.5, 0.5]``:

```math
y^*_i = \frac{y_i - c_y}{s_y}, \qquad
c_y = \frac{\min y + \max y}{2}, \qquad s_y = \max y - \min y .
```

Everything below is on this scale. The model is

```math
y^*_i = f(x_i) + \varepsilon_i, \qquad
f(x) = \sum_{j=1}^{m} g(x; T_j, M_j), \qquad
\varepsilon_i \sim N(0, v),
```

where ``T_j`` is a binary tree with a split rule at each internal node,
``M_j`` holds one value ``\mu`` for each of its leaves, and ``g(x; T_j, M_j)``
is the value of the leaf that ``x`` falls in. A rule is a predictor ``v`` and
a cutpoint ``c``; ``x_v \le c`` goes left and anything else goes right. That
holds for training rows and new rows alike, for a value equal to a cutpoint
and for a value outside the training range.

Results are reported in the original units:

```math
f_{\text{original}} = c_y + s_y f, \qquad
\sigma_{\text{original}} = s_y \sqrt{v}, \qquad
y_{\text{new}} = c_y + s_y \left(f + \sqrt{v}\, z\right), \quad z \sim N(0, 1).
```

A constant response uses ``c_y = y_1`` and ``s_y = 1`` and requires a supplied
noise scale.

## Cutpoints

Each predictor has a fixed, finite grid of cutpoints, built once from the
training data: one cutpoint between each pair of adjacent distinct training
values, at their midpoint. (When two adjacent values are neighbouring
floating-point numbers the lower one is used.) A constant predictor has no
cutpoint. Grids can also be supplied. New data never change them; see
[`BARTData`](@ref).

## Priors

### Leaf values

Every leaf value is independent, ``\mu \sim N(0, \tau^2)`` with

```math
\tau = \frac{0.5}{k \sqrt{m}} ,
```

so at any fixed ``x`` the prior standard deviation of ``f(x)`` is
``\sqrt{m}\,\tau = 0.5 / k``. With the default ``k = 2`` about 95 % of the
prior mass of ``f(x)`` lies within the transformed range of the response.

With `sample_leaf_scale = true` (or an [`InverseGammaLeafScale`](@ref)) the
leaf variance is not fixed but has the prior
``\tau^2 \sim \text{InverseGamma}(a, b)``, by default ``a = 1.5`` and
``b = a \tau_0^2`` with ``\tau_0`` the value above, so that the prior's
harmonic mean is ``\tau_0^2``. The model is then a different posterior target
with its own fingerprint.

### Noise variance

```math
v \sim \text{InverseGamma}\!\left(\frac{\nu}{2}, \frac{\nu\lambda}{2}\right),
\qquad p(v) \propto v^{-\nu/2 - 1} \exp\!\left(-\frac{\nu\lambda}{2v}\right).
```

``\lambda`` is set from a noise scale ``\hat\sigma`` and a probability ``q``
so that ``P(\sqrt{v} < \hat\sigma / s_y) = q``:

```math
\lambda = \frac{(\hat\sigma / s_y)^2}{\nu}\, F^{-1}_{\chi^2_\nu}(1 - q) .
```

The defaults are ``\nu = 3`` and ``q = 0.9``. ``\hat\sigma`` is the keyword
`sigest`. When it is not supplied it is estimated from the data by
[`noise_scale_estimate`](@ref): the residual standard deviation of a
least-squares fit of ``y`` on the predictors, computed on the rank of the
design, with the sample standard deviation of ``y`` as the fallback when no
residual degree of freedom is left or the least-squares residual is zero. A
prior that depends on the data in this way is an empirical convention. The
value used and how it was obtained are stored in the fit, and the value is
part of the model's fingerprint.

### Trees

The trees are independent a priori. For one tree, call a rule *legal* at a
node when it leaves at least `min_leaf_n` training rows of that node in each
child (and, with a depth limit, the node is above it). A node at depth ``d``
(the root has depth 0) that has a legal rule splits with probability

```math
p_{\text{split}}(d) = \frac{\alpha}{(1 + d)^{\beta}},
```

and a node with no legal rule is a leaf with probability one. The rule of a
node that splits is drawn by choosing a predictor uniformly among those that
have a legal rule at the node, and then one of that predictor's legal
cutpoints uniformly:

```math
\pi_u(v, c) = \frac{1}{|V_u|} \cdot \frac{1}{K_{uv}} .
```

The prior of a tree is the product of ``p_{\text{split}}\,\pi_u`` over its
internal nodes and ``1 - p_{\text{split}}`` over its leaves that could have
split. The defaults are ``\alpha = 0.95``, ``\beta = 2``, `min_leaf_n = 1` and
no depth limit. See [`TreePrior`](@ref) and [`logprior`](@ref).

## The sampler

One sweep updates each tree in turn, in a fixed order, and then the noise
variance.

For tree ``j``, let ``r_i = y^*_i - \sum_{h \ne j} g(x_i; T_h, M_h)`` be the
partial residuals. For a leaf holding ``n`` of them with sum ``S``, the leaf
value can be integrated out, which gives the leaf's contribution to the
likelihood of the tree structure
([`leaf_log_marginal`](@ref)).

1. **Structure.** One Metropolis-Hastings step proposes to *grow* a leaf
   (choose a leaf that has a legal rule uniformly, and a rule from
   ``\pi_u``) or to *prune* an internal node whose two children are leaves
   (chosen uniformly). The two move types have weights that are renormalized
   over the types available in the current tree. The proposal is accepted
   with the usual ratio of integrated likelihoods, tree priors and proposal
   probabilities, every count being taken in the tree it belongs to. When
   neither move is available the tree stays as it is. See
   [`structure_step!`](@ref) and [`ProposalTrace`](@ref).

2. **Leaf values.** Whatever the outcome of step 1, every leaf value of the
   tree is drawn from its conditional distribution

   ```math
   \mu \mid \cdot \sim N\!\left(\frac{\tau^2 S}{v + n\tau^2},\;
   \frac{v\,\tau^2}{v + n\tau^2}\right).
   ```

After the last tree, with ``\text{RSS} = \sum_i (y^*_i - f(x_i))^2`` computed
from the leaf values just drawn,

```math
v \mid \cdot \sim \text{InverseGamma}\!\left(\frac{\nu + n}{2},
\frac{\nu\lambda + \text{RSS}}{2}\right).
```

With a sampled leaf variance it is drawn next, from its conditional given
the ``L`` leaf values of the whole ensemble with sum of squares ``Q``,

```math
\tau^2 \mid \cdot \sim \text{InverseGamma}\!\left(a + \frac{L}{2},\;
b + \frac{Q}{2}\right)
```

([`draw_leaf_variance`](@ref)); nothing else in the model involves
``\tau^2``, so this is its full conditional.

A different valid kernel would sample the same posterior; the kernel is not
part of the model. That is why a fit carries two fingerprints: one of the
model ([`model_fingerprint`](@ref)) and one of the run
([`transition_fingerprint`](@ref)).

Each chain starts from ``m`` root-only trees with value zero. After `nburn`
sweeps it performs `nthin * nsave` more and saves the state after every
`nthin`-th.

## Outputs

- The posterior mean and the draws of ``f`` at new points:
  [`predict`](@ref predict(::BARTFit, ::Any)).
- An interval for ``f(x)``: [`credible_interval`](@ref).
- Draws of a new outcome, and an interval for one:
  [`posterior_predictive`](@ref), [`predictive_interval`](@ref).
- Draws of ``\sigma_{\text{original}}``: [`sigma`](@ref).

## How this model differs from other BART defaults

These are the points on which BART implementations commonly differ. Each one
changes the posterior being sampled, so results from this package and from
another implementation agree only as far as these choices agree.

| Choice | Here |
| :---- | :---- |
| Cutpoints | A finite grid per predictor: every midpoint between adjacent distinct training values. Other implementations use, for example, a fixed number of equally spaced or quantile cutpoints, or continuous uniform cutpoints. |
| Rule prior | A predictor is chosen uniformly among those with a *legal* rule at the node, then a legal cutpoint uniformly. Rules that would leave a child with fewer than `min_leaf_n` training rows have no prior mass; they are not proposed and rejected. |
| Nodes that cannot split | A node with no legal rule is a leaf with prior probability one. The tree prior is normalized given the training design. |
| Minimum leaf size | `min_leaf_n = 1` by default. |
| Response scaling | The training range mapped to ``[-0.5, 0.5]``, with the leaf prior set on that scale. |
| Noise calibration | A supplied noise scale, or the least-squares rule of [`noise_scale_estimate`](@ref) with its stated fallbacks. |
| Proposals | Grow and prune only. Change and swap moves are not implemented; they would affect mixing, not the posterior. |
| Predictors | Numeric only. Categorical predictors and missing values are rejected. |

A matched comparison with other implementations, with their cutpoints,
priors and scales reproduced explicitly, is the subject of a later
milestone and is not reported here.

## A remark on the noise standard deviation

The prior on ``f`` is set from the range of the response, not from the noise
level. On data where the signal is large compared with the noise, the
default ``k = 2`` with many trees can leave the ensemble free enough to fit
part of the noise, and the posterior of ``\sigma`` then sits below the value
that generated the data. A larger ``k`` shrinks the leaf values and reduces
this. The introductory vignette shows the effect on simulated data.
