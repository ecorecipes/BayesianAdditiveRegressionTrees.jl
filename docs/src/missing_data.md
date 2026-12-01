# Missing Data, Variable Selection and Interactions

These are the missing-data and variable-selection features of bartMachine
(Kapelner and Bleich 2015, 2016; Bleich, Kapelner, George and Jensen 2014),
reimplemented from their published description (bartMachine is GPL; the
package is MIT and no bartMachine code was used).

## Missingness incorporated in attributes

[`bart_mia`](@ref) keeps missing predictor values in the data. Every
splitting rule carries a direction: a present value goes left when
``x_j \le c``, a missing value goes to the side the direction names. The
direction has a prior of one half each way and is updated with the rule, so
the trees learn where missing values belong, and a row with a missing value
is routed through every tree of every draw at prediction, which averages
over the uncertainty about its route.

With `missing_indicators = true`, a 0/1 column `M_<name>` is added for every
predictor with a missing training value. A rule on an indicator separates
the missing rows from the present ones, so the model can use missingness
itself as a predictor (informative missingness).

```jldoctest mia
julia> using BayesianAdditiveRegressionTrees

julia> x = collect(0.0:0.05:2.95); y = sin.(2 .* x);

julia> X = Matrix{Union{Missing,Float64}}(reshape(x, :, 1)); X[1:6:end] .= missing;

julia> fit = bart_mia(X, y; ntrees = 20, nburn = 100, nsave = 100, seed = 4,
                      missing_indicators = true)
MIAFit(gaussian, 100 draws x 1 chains, 20 trees, 2 model columns including 1 missingness indicators)

julia> f = predict(fit, [0.8; 2.4; missing;;]);

julia> f[1] > 0.5 && f[2] < 0
true
```

The split values available at a node are the distinct present values of a
predictor among the node's training rows, except the largest, so there is
no cutpoint grid; a predictor is eligible at a node when it has two distinct
present values there. The tree prior is the package's local prior with
forced terminal nodes, and the grow, prune and change moves have the
Metropolis-Hastings ratios of that prior, so the chain is reversible with
respect to the stated posterior. The tests check every move ratio against an
independent enumeration on small supports with missing values, and the chain
against exact posteriors (Gaussian with one and two trees, and probit)
(`test/test_mia.jl`).

Where bartMachine 1.4.2 differs (its grow and prune ratios, its eligibility
rule, its finite libraries of random variates), and how far its predictions
and split counts are from the package's on declared workloads, is recorded in
the repository (`test/reference/bartmachine-equivalence-manifest.json` and
the summaries `test/reference/results/summary-bartmachine-*.json`).

With KernelAbstractions loaded, `predict` and `fitted` take a `device`, as
for [fixed-depth fits](fixed_depth.md): the rules are compared as integer
ranks computed on the host, so every row takes the host's path on the
device, and the sums over trees run as a kernel. In Float64 (for example on
`KernelAbstractions.CPU()`) the result equals the host's bit for bit; Apple
GPUs through Metal.jl need `float_type = Float32`, whose draws equal the
host's Float32 computation bit for bit and differ from Float64 by at most the
rounding bound stated in the docstring:

```julia
using KernelAbstractions, Metal

predict(fit, Xnew; device = MetalBackend(), float_type = Float32)
```

```@docs
bart_mia
MIAFit
predict(::MIAFit, ::Any)
fitted(::MIAFit)
sigma(::MIAFit)
acceptance_rates(::MIAFit)
```

## Mean and random-forest imputation

bartMachine has two imputation options besides missingness incorporated in
attributes, and [`bart_mia`](@ref) offers both.

- `impute_mean = true` replaces every missing predictor value by the mean of
  its column's observed training values, at fit and at prediction. The new
  rows' columns are those of the fit (matched by name for a table), so a
  reordered table is refused rather than filled from another column, which
  bartMachine 1.4.2 does silently.
- `impute_forest = true` appends a random-forest-imputed copy `<name>_imp`
  of every predictor with a missing training value; the predictor itself
  keeps its missing values (routed by the rules) or is mean-filled with
  `impute_mean`. As in bartMachine, the training copies come from a proximity
  imputer that uses the response (the algorithm of randomForest's
  `rfImpute`), and the copies of new rows from a chained imputer without the
  response, run on the new rows stacked on the training rows (the algorithm
  of missForest, Stekhoven and Bühlmann 2012). A copy equals the value where
  it is present, also for a batch of new rows without any missing value.

The forests are grown by DecisionTree.jl, which must be loaded with
`import DecisionTree` (`using DecisionTree` would also export its own
`predict`):

```julia
import DecisionTree

fit = bart_mia(X, y; impute_forest = true, missing_indicators = true, seed = 1,
               forest_options = (iterations = 5, ntree = 300, maxiter = 10,
                                 predict_ntree = 100))
fit.names            # [..., "x1_imp", "M_x1"]
predict(fit, Xnew)   # the copies of missing values imputed, reproducibly
```

randomForest and missForest are GPL, so neither is used or ported; the two
algorithms are reimplemented from their documented descriptions. randomForest
does not document how it normalises the out-of-bag proximity of two rows, so
the package uses its own normalisation: the fraction of the trees in which
both rows are out of bag that put them in the same leaf (zero when they are
never out of bag together); a missing value whose row has proximity zero to
every observed row of its column keeps its current value. The trees,
bootstrap samples and random numbers differ too, so **the imputed values and
the fits built on them do not match bartMachine's draw for draw**. Both
imputers draw from generators derived from the fit's seed; `predict` takes
`rng` for the prediction-time forests and otherwise uses one seeded from the
fit, so repeated predictions agree. The tests check both imputation loops in
closed form with fixed-partition forests (`test/test_mia_imputation.jl`).

## Interaction constraints

`interaction_constraints` restricts which model-matrix columns may be split
on below which (bartMachine's option of that name). It is a vector of
vectors of columns, by number or by name (`fit.names`, so indicators and
imputed copies can be listed):

```jldoctest mia
julia> Xc = [x reverse(x)];

julia> cfit = bart_mia(Xc, y; ntrees = 10, nburn = 50, nsave = 50, seed = 2,
                       interaction_constraints = [[1], [2]]);

julia> cfit.interaction_constraints
2-element Vector{Vector{Int64}}:
 [1]
 [2]
```

Below a rule on a listed column `a`, only `a` and the columns that share a
vector with it may be used; below a rule on an unlisted column, the parent's
set applies; at the root, every column. The relation is not transitive (with
`[[1, 2], [2, 3]]` a path `1 → 2 → 3` is allowed), and `[[j] for j in 1:p]`
makes every tree a function of one column, an additive model. The
constraint is part of the rule prior (the covariate weights renormalised
over the allowed and eligible columns; a node with none is a leaf), so the
grow, prune and change moves keep their exact ratios: the tests check every
ratio by enumeration and the chain against exact constrained posteriors
(`test/test_mia_constraints.jl`), and a reference check confirms that every
tree bartMachine 1.4.2 draws obeys the same rule.

## Inclusion proportions and interactions

```jldoctest mia
julia> props = variable_inclusion(fit);

julia> props.names
2-element Vector{String}:
 "x1"
 "M_x1"

julia> sum(props.pooled_proportion) ≈ 1
true
```

```@docs
variable_inclusion(::MIAFit)
interaction_counts
```

## Permutation variable selection

[`permutation_selection`](@ref) compares the inclusion proportion of each
column, averaged over refits on the data, with its distribution over refits
on permuted responses, and reports the columns selected by the local,
global max and global SE thresholds of Bleich et al. (2014). The refits are
independent, seeded from one seed, and run on threads. The thresholds are
recomputed from the returned null matrix in the tests.

```@docs
permutation_selection
PermutationSelection
```

## Interaction detection

[`interaction_detection`](@ref) counts, over refits with few trees, how often
a rule on one column has a rule on another below it in the same tree.

```@docs
interaction_detection
```

## bartMachine's workflow functions

These refit the model on the data, as bartMachine's functions of the same
purpose do, with seeds derived from one `seed` (bartMachine's refits are
unseeded) and with any `interaction_constraints` kept in every refit
(bartMachine drops them). All of them take the design keywords of
[`bart_mia`](@ref).

| bartMachine | Package |
| :---- | :---- |
| `investigate_var_importance` | [`inclusion_replicates`](@ref) |
| `var_selection_by_permute` | [`permutation_selection`](@ref) |
| `var_selection_by_permute_cv` | [`permutation_selection_cv`](@ref) |
| `interaction_investigator` | [`interaction_detection`](@ref) |
| `rmse_by_num_trees` | [`rmse_by_ntrees`](@ref) |
| `cov_importance_test` | [`covariate_importance_test`](@ref) |
| `linearity_test` | [`linearity_test`](@ref) |
| `check_bart_error_assumptions` | [`error_assumptions`](@ref) |

[`covariate_importance_test`](@ref) follows the paper (Kapelner and Bleich
2016, section 4.6) where bartMachine 1.4.2 does not: a set of covariates is
permuted **jointly**, by one row permutation, so that their dependence is
kept, and every null statistic is computed as the observed one is (the
in-sample pseudo-R² of a refit against the response it was fitted to). In
bartMachine the null refits of the omnibus test are scored against the
unpermuted response, so its omnibus and linearity tests reject even a
linear truth (observed in the specification's black-box runs); in the
package the observed and null statistics are computed alike, so under the
null hypothesis they are exchangeable. Both p-values are
returned: the permutation p-value `(1 + #{null ≥ observed}) / (P + 1)` and
bartMachine's `#{null > observed} / (P + 1)`.

[`error_assumptions`](@ref) returns the residuals and the Shapiro-Wilk test
of their normality (Royston's approximations, which agree with R's
`shapiro.test` to about `1e-12` in the reference suite); plotting residuals
against fitted values is left to the caller.

```@docs
inclusion_replicates
permutation_selection_cv
rmse_by_ntrees
covariate_importance_test
linearity_test
error_assumptions
```
