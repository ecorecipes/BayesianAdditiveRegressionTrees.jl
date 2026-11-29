# Missing data, variable selection and interactions
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Fitting with and without
  indicators](#fitting-with-and-without-indicators)
- [Inclusion proportions](#inclusion-proportions)
- [Permutation variable selection](#permutation-variable-selection)
- [Interactions](#interactions)

## Overview

`bart_mia` fits BART without imputing missing predictor values: every
splitting rule carries a direction that says where a missing value goes,
and the directions are learned with the rules (missingness incorporated
in attributes, Kapelner and Bleich 2015, the method of bartMachine).
With `missing_indicators = true` a 0/1 column `M_<name>` marks the
missing values of each predictor that has any, so that the trees can use
missingness itself when it carries information about the response. This
vignette fits both versions to data with an informative missing value,
then looks at inclusion proportions, permutation variable selection
(Bleich et al. 2014) and interaction counts.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using Statistics
```

## Data

Eight independent uniform predictors, of which only $x_1, \dots, x_5$
enter Friedman’s function $f$. $x_1$ is missing completely at random in
15% of the rows. $x_4$ is missing in 30% of the rows, and in those rows
the response is 3 higher:

$$y = f(x) + 3\, m_4 + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, 1),$$

with $m_4$ the indicator that $x_4$ is missing. There are 400 training
rows and 400 test rows; the column `f` holds the noiseless mean.

``` julia
df = CSV.read("data.csv", DataFrame; missingstring = "NA")
test = CSV.read("data_test.csv", DataFrame; missingstring = "NA")
names_x = ["x$j" for j in 1:8]
X = df[:, names_x]; y = df.y
Xtest = test[:, names_x]
[sum(ismissing, df[:, n]) for n in names_x]
```

    8-element Vector{Int64}:
      60
       0
       0
     122
       0
       0
       0
       0

## Fitting with and without indicators

The defaults are bartMachine’s: 50 trees, 250 burn-in sweeps and 1000
retained draws, grow, prune and change moves in the proportions 2.5 :
2.5 : 4. Both fits use two chains.

``` julia
plain = bart_mia(X, y; nchains = 2, seed = 18)
```

    MIAFit(gaussian, 1000 draws x 2 chains, 50 trees, 8 model columns)

``` julia
withm = bart_mia(X, y; nchains = 2, seed = 18, missing_indicators = true)
```

    MIAFit(gaussian, 1000 draws x 2 chains, 50 trees, 10 model columns including 2 missingness indicators)

The test error against the noiseless mean, overall and on the rows where
$x_4$ is missing:

``` julia
rmse(a, b) = sqrt(mean(abs2, a .- b))
miss4 = ismissing.(test.x4)
for (label, fit) in (("directions only", plain), ("with indicators", withm))
    p = predict(fit, Xtest)
    @printf("%-16s RMSE %.3f   (x4 missing: %.3f, x4 present: %.3f)\n", label,
        rmse(p, test.f), rmse(p[miss4], test.f[miss4]), rmse(p[.!miss4], test.f[.!miss4]))
end
```

    directions only  RMSE 2.124   (x4 missing: 3.318, x4 present: 1.419)
    with indicators  RMSE 2.134   (x4 missing: 3.271, x4 present: 1.481)

The two fits have about the same error. On the rows where $x_4$ is
missing most of the error cannot be removed by any model: the mean
contains $10\, x_4$, which has standard deviation
$10 / \sqrt{12} \approx 2.9$ over those rows, and $x_4$ is not observed
there. Without indicators, a rule on $x_4$ can still send the missing
rows to one side through its direction, together with the present values
on that side; an indicator column separates the missing rows from all
present ones in one split. In this example that extra freedom does not
change the error noticeably.

``` julia
scatter(test.f, predict(withm, Xtest); group = ifelse.(miss4, "x4 missing", "x4 present"),
    xlabel = "true mean", ylabel = "posterior mean", markersize = 3, legend = :topleft)
plot!(identity; color = :black, label = "")
```

![](20_missing_data_selection_files/figure-commonmark/cell-7-output-1.svg)

## Inclusion proportions

The inclusion proportion of a column is its share of all splitting rules
over the retained draws.

``` julia
props = variable_inclusion(withm)
DataFrame(column = props.names, proportion = round.(props.pooled_proportion; digits = 3))
```

<div><div style = "float: left;"><span>10×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | column | proportion |
|----:|:-------|-----------:|
|     | String |    Float64 |
|   1 | x1     |      0.147 |
|   2 | x2     |      0.159 |
|   3 | x3     |      0.122 |
|   4 | x4     |      0.119 |
|   5 | x5     |      0.095 |
|   6 | x6     |      0.063 |
|   7 | x7     |      0.075 |
|   8 | x8     |      0.049 |
|   9 | M_x1   |      0.083 |
|  10 | M_x4   |      0.087 |

</div>

``` julia
bar(props.names, props.pooled_proportion; legend = false, ylabel = "inclusion proportion",
    xrotation = 45)
```

![](20_missing_data_selection_files/figure-commonmark/cell-9-output-1.svg)

## Permutation variable selection

`permutation_selection` refits a 20-tree model to the data and to
responses permuted at random, and keeps a column when its proportion on
the data exceeds what the permutations give. Three thresholds are
reported: local (per column), global max and global SE. bartMachine’s
default is 100 permutations; 50 keep the render short here.

``` julia
sel = permutation_selection(X, y; nreplicates = 5, npermutations = 50,
    missing_indicators = true, seed = 7)
(local_ = sel.local, global_max = sel.global_max, global_se = sel.global_se)
```

    (local_ = ["x1", "x2", "x3", "x4"], global_max = ["x1", "x2"], global_se = ["x1", "x2"])

``` julia
scatter(1:length(sel.names), sel.observed; label = "data", xticks = (1:length(sel.names), sel.names),
    xrotation = 45, ylabel = "inclusion proportion")
scatter!(1:length(sel.names), sel.local_thresholds; label = "local threshold", marker = :hline,
    markersize = 10)
hline!([sel.global_max_threshold]; label = "global max threshold", linestyle = :dash)
```

![](20_missing_data_selection_files/figure-commonmark/cell-11-output-1.svg)

## Interactions

`interaction_detection` counts, over refits with 20 trees, how often a
rule on one column sits below a rule on another in the same tree. The
strongest interaction of Friedman’s function is between $x_1$ and $x_2$.

``` julia
inter = interaction_detection(X, y; missing_indicators = true, seed = 9)
first([r for r in inter.ranking if r.a != r.b], 6)
```

    6-element Vector{@NamedTuple{a::String, b::String, mean::Float64, sd::Float64}}:
     (a = "x1", b = "x2", mean = 3451.0, sd = 357.0245089626201)
     (a = "x3", b = "M_x4", mean = 740.6, sd = 319.39051332185807)
     (a = "x2", b = "M_x1", mean = 690.4, sd = 394.2147891695592)
     (a = "x3", b = "x5", mean = 628.6, sd = 349.2696665901578)
     (a = "x1", b = "x3", mean = 562.2, sd = 351.83192009821965)
     (a = "x1", b = "x4", mean = 517.4, sd = 249.9685980278323)

Interaction counts are a heuristic: additive effects in different trees
do not count, and a pair of strong main effects often appears in the
same tree by chance.
