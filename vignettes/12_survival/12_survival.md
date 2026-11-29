# Survival analysis: discrete time, competing risks and accelerated failure time
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [Discrete-time survival](#discrete-time-survival)
- [Accelerated failure time](#accelerated-failure-time)
- [Competing risks](#competing-risks)
- [Summary](#summary)

## Overview

This vignette fits right-censored time-to-event data with the three
families of models of the R package BART (Sparapani, Spanbauer and
McCulloch 2021):

- **discrete-time survival** (`surv.bart`): the time axis is cut at a
  grid, each subject contributes one binary row per grid time it is at
  risk, and a binary BART model of those rows is the discrete hazard
  $p(t_j, x) = \Phi(o + f(t_j, x))$, with time as a predictor and no
  proportional-hazards assumption;
- **competing risks** (`crisk.bart`, `crisk2.bart`): two causes of
  failure, with cumulative incidence functions built from two binary
  fits;
- **accelerated failure time** (`abart`): a log-normal model
  $\log T = o + f(x) + \sigma \varepsilon$ with the censored log times
  as latent variables.

The data are simulated, so each estimate is compared with the truth. The
package’s manual page “Binary, Categorical and Time-to-Event Outcomes”
lists where its samplers differ from BART 2.9.10’s.

## Setup

``` julia
using BayesianAdditiveRegressionTrees
using CSV
using DataFrames
using Plots
using Printf
using SpecialFunctions: erfc
using Statistics

Φ(z) = erfc(-z / sqrt(2)) / 2
# Pointwise posterior mean and 95% interval from draws whose first two
# dimensions are draws and chains.
function band(draws)
    flat = reshape(draws, size(draws, 1) * size(draws, 2), :)
    (mean = vec(mean(flat; dims = 1)), lower = [quantile(c, 0.025) for c in eachcol(flat)],
        upper = [quantile(c, 0.975) for c in eachcol(flat)])
end
```

    band (generic function with 1 method)

## Data

Three predictors: $x_1 \sim U(0, 1)$, a treatment indicator
$x_2 \sim \text{Bernoulli}(0.5)$ and an irrelevant $x_3 \sim U(0, 1)$.
The event time is log-normal,

$$\log T = 0.5 + \sin(\pi x_1) - 0.6\,x_2 + 0.5\,\varepsilon, \qquad
\varepsilon \sim \mathcal{N}(0, 1),$$

so the treatment shortens survival, and censoring is independent,
$C \sim U(0, 8)$. The data hold $\min(T, C)$ and the event indicator.
The true survival function is
$S(t \mid x) = 1 - \Phi\bigl((\log t - \mu(x)) / 0.5\bigr)$ with
$\mu(x) = 0.5 + \sin(\pi x_1) - 0.6 x_2$. 300 subjects are simulated by
`vignettes/generate_data.jl`.

``` julia
data = CSV.read("data.csv", DataFrame)
X = Matrix{Float64}(select(data, :x1, :x2, :x3))
@printf("%d subjects, %d events, %d censored\n", nrow(data), sum(data.status),
    nrow(data) - sum(data.status))
true_survival(t, x1, x2) = 1 - Φ((log(t) - (0.5 + sin(pi * x1) - 0.6 * x2)) / 0.5)
```

    300 subjects, 193 events, 107 censored

    true_survival (generic function with 1 method)

## Discrete-time survival

`K = 20` puts the grid at 20 quantiles of the observed times; each time
is moved up to the next grid point. The binary rows are built by
`survival_expansion` and fitted by a probit model:

``` julia
expansion = survival_expansion(data.time, data.status, X; K = 20)
@printf("%d grid times, %d person-time rows, %d of them events\n",
    length(expansion.times), length(expansion.y), sum(expansion.y))
```

    20 grid times, 3150 person-time rows, 193 of them events

``` julia
surv = bart_survival(data.time, data.status, X; K = 20, nburn = 1000, nsave = 1000,
    nchains = 2, seed = 1)
```

    SurvivalFit(probit, 20 grid times, 3150 person-time rows)

The survival function at four covariate profiles, untreated and treated
at $x_1 = 0.2$ and $x_1 = 0.5$, with pointwise 95% credible bands and
the true curves dashed. The estimate is a step function on the grid.

``` julia
profiles = [0.2 0.0 0.5; 0.2 1.0 0.5; 0.5 0.0 0.5; 0.5 1.0 0.5]
S = survival_function(surv, profiles; draws = true)
grid = surv.times
fine = range(0.05, maximum(grid); length = 200)
plt = plot(; xlabel = "time", ylabel = "survival", legend = :topright, size = (700, 450))
colours = [:steelblue, :darkorange, :seagreen, :purple]
for h in 1:4
    b = band(S[:, :, h, :])
    label = @sprintf("x1 = %.1f, x2 = %d", profiles[h, 1], profiles[h, 2])
    plot!(plt, vcat(0, grid), vcat(1, b.mean); seriestype = :steppost, color = colours[h],
        label = label)
    plot!(plt, vcat(0, grid), vcat(1, b.lower); seriestype = :steppost, color = colours[h],
        alpha = 0.3, label = "")
    plot!(plt, vcat(0, grid), vcat(1, b.upper); seriestype = :steppost, color = colours[h],
        alpha = 0.3, label = "")
    plot!(plt, fine, true_survival.(fine, profiles[h, 1], profiles[h, 2]); color = colours[h],
        linestyle = :dash, label = "")
end
plt
```

![](12_survival_files/figure-commonmark/cell-6-output-1.svg)

The curves separate by treatment and by $x_1$ as the truth does. At a
few grid times, the estimate against the truth for the first profile:

``` julia
picks = [5, 10, 15, 20]
b = band(S[:, :, 1, :])
DataFrame(time = round.(grid[picks]; digits = 2), estimate = round.(b.mean[picks]; digits = 3),
    lower = round.(b.lower[picks]; digits = 3), upper = round.(b.upper[picks]; digits = 3),
    truth = round.(true_survival.(grid[picks], 0.2, 0.0); digits = 3))
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    time | estimate |   lower |   upper |   truth |
|----:|--------:|---------:|--------:|--------:|--------:|
|     | Float64 |  Float64 | Float64 | Float64 | Float64 |
|   1 |    1.08 |    0.887 |   0.721 |   0.975 |   0.978 |
|   2 |    1.73 |    0.608 |   0.311 |    0.85 |    0.86 |
|   3 |    2.67 |    0.263 |   0.051 |   0.591 |   0.583 |
|   4 |    6.93 |    0.025 |     0.0 |    0.13 |   0.045 |

</div>

At $x_1 = 0.2$ the estimate lies below the true curve, which runs along
or just above the upper end of the 95% interval. The data explain it:
the Kaplan-Meier estimate of the untreated and treated subjects with
$x_1$ between 0.1 and 0.3, which assumes nothing about $f$, is also
below the truth at the same time. In this sample those subjects failed
earlier than the model that generated them implies, and every estimate
follows the data.

``` julia
function kaplan_meier(time, status, t0)
    s = 1.0
    for t in sort(unique(time[(status .== 1) .& (time .<= t0)]))
        s *= 1 - sum((time .== t) .& (status .== 1)) / sum(time .>= t)
    end
    return s
end
j = 10
DataFrame([(x2 = g, subjects = sum(near), kaplan_meier = round(kaplan_meier(data.time[near],
        data.status[near], grid[j]); digits = 3),
    bart = round(band(S[:, :, 1 + g, :]).mean[j]; digits = 3),
    truth_at_0_2 = round(true_survival(grid[j], 0.2, g); digits = 3))
    for g in (0, 1) for near in [(0.1 .<= data.x1 .< 0.3) .& (data.x2 .== g)]])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    x2 | subjects | kaplan_meier |    bart | truth_at_0_2 |
|----:|------:|---------:|-------------:|--------:|-------------:|
|     | Int64 |    Int64 |      Float64 | Float64 |      Float64 |
|   1 |     0 |       28 |        0.665 |   0.608 |         0.86 |
|   2 |     1 |       31 |        0.276 |   0.226 |        0.452 |

</div>

A contrast is a function of the same draws. The difference in survival
between treated and untreated at $x_1 = 0.5$ and the middle grid time,
draw by draw:

``` julia
difference = vec(S[:, :, 4, j] .- S[:, :, 3, j])
@printf("time %.2f: S(treated) - S(untreated) = %.3f, 95%% interval (%.3f, %.3f); truth %.3f\n",
    grid[j], mean(difference), quantile(difference, 0.025), quantile(difference, 0.975),
    true_survival(grid[j], 0.5, 1.0) - true_survival(grid[j], 0.5, 0.0))
```

    time 1.73: S(treated) - S(untreated) = -0.235, 95% interval (-0.430, -0.101); truth -0.212

## Accelerated failure time

`bart_aft` fits $\log T = o + f(x) + \sigma\varepsilon$ to the same
data, drawing each censored log time from its normal distribution
truncated below at the censoring value. Its model is the one that
generated the data, up to the trees approximating $\mu(x)$.

``` julia
aft = bart_aft(data.time, data.status, X; nburn = 2000, nsave = 2000, nchains = 2, seed = 2)
```

    AFTFit(300 subjects, 107 censored, 200 trees)

The noise standard deviation of the log time (true value 0.5):

``` julia
sigma = vec(aft.fit.sigma)
@printf("posterior mean %.3f, 95%% interval (%.3f, %.3f)\n", mean(sigma),
    quantile(sigma, 0.025), quantile(sigma, 0.975))
```

    posterior mean 0.470, 95% interval (0.415, 0.530)

On the grid of the discrete-time fit, the two models’ survival functions
against the truth, as root mean squared errors over the four profiles
and the 20 grid times:

``` julia
S_aft = survival_function(aft, profiles; draws = true, times = grid)
truth_grid = [true_survival(t, profiles[h, 1], profiles[h, 2]) for h in 1:4, t in grid]
mean_of(draws) = dropdims(mean(draws; dims = (1, 2)); dims = (1, 2))
DataFrame(model = ["discrete-time survival", "accelerated failure time"],
    rmse = [sqrt(mean(abs2, mean_of(S) .- truth_grid)),
        sqrt(mean(abs2, mean_of(S_aft) .- truth_grid))])
```

<div><div style = "float: left;"><span>2×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model                    |     rmse |
|----:|:-------------------------|---------:|
|     | String                   |  Float64 |
|   1 | discrete-time survival   | 0.136221 |
|   2 | accelerated failure time | 0.160728 |

</div>

On this sample the discrete-time fit is the closer of the two to the
truth by this measure, although the data were generated by the
accelerated failure time model. Both follow the data, which at
$x_1 = 0.2$ lie below the truth (previous section), and the measure
averages over four profiles only; one sample is not a ranking of the two
models.

``` julia
plt = plot(; xlabel = "time", ylabel = "survival", size = (700, 420))
for h in (1, 4)
    label = @sprintf("x1 = %.1f, x2 = %d", profiles[h, 1], profiles[h, 2])
    plot!(plt, vcat(0, grid), vcat(1, mean_of(S)[h, :]); seriestype = :steppost,
        color = colours[h], label = "discrete time, " * label)
    plot!(plt, grid, mean_of(S_aft)[h, :]; color = colours[h], marker = :circle,
        markersize = 3, label = "AFT, " * label)
    plot!(plt, fine, true_survival.(fine, profiles[h, 1], profiles[h, 2]); color = :black,
        linestyle = :dash, label = "")
end
plt
```

![](12_survival_files/figure-commonmark/cell-13-output-1.svg)

## Competing risks

A second data set has one predictor $x \sim U(0, 1)$ and two causes of
failure with constant cause-specific hazards

$$\lambda_1(x) = 0.3\,e^{x}, \qquad \lambda_2(x) = 0.25\,e^{1 - 2x},$$

so cause 1 dominates at large $x$ and cause 2 at small $x$; censoring is
$U(0, 6)$. The status is 0 (censored), 1 or 2. The true cumulative
incidence of cause $k$ is
$F_k(t) = \lambda_k / (\lambda_1 + \lambda_2)\,(1 - e^{-(\lambda_1 + \lambda_2) t})$.

``` julia
crisk = CSV.read("crisk.csv", DataFrame)
combine(groupby(crisk, :status), nrow => :subjects)
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | status | subjects |
|----:|-------:|---------:|
|     |  Int64 |    Int64 |
|   1 |      0 |       61 |
|   2 |      1 |      154 |
|   3 |      2 |       85 |

</div>

``` julia
function true_incidence(t, x)
    l1, l2 = 0.3 * exp(x), 0.25 * exp(1 - 2x)
    total = l1 + l2
    return (l1 / total * (1 - exp(-total * t)), l2 / total * (1 - exp(-total * t)))
end
```

    true_incidence (generic function with 1 method)

`construction = :cause_specific` (BART’s `crisk.bart`) fits the discrete
hazard of cause 1, and of cause 2 on the rows without a cause-1 event;
`:any_cause` (`crisk2.bart`) fits the hazard of any event and the
probability that an event is of cause 1. Both likelihoods factorize into
binary likelihoods, so each pair of independent fits samples its model’s
posterior.

``` julia
xc = reshape(crisk.x, :, 1)
specific = bart_competing_risks(crisk.time, crisk.status, xc; K = 15,
    construction = :cause_specific, nburn = 1000, nsave = 1000, seed = 3)
any_cause = bart_competing_risks(crisk.time, crisk.status, xc; K = 15,
    construction = :any_cause, nburn = 1000, nsave = 1000, seed = 4)
```

    CompetingRisksFit(any_cause, probit, 15 grid times)

`cumulative_incidence` returns the survival function and both cumulative
incidence functions; $S + F_1 + F_2 = 1$ at every grid time and draw.

``` julia
xs = [0.2; 0.8;;]
r = cumulative_incidence(specific, xs; draws = true)
tg = specific.times
upto = range(0.01, tg[end]; length = 200)
panels = map(1:2) do h
    panel = plot(; xlabel = "time", ylabel = h == 1 ? "cumulative incidence" : "",
        title = @sprintf("x = %.1f", xs[h]), legend = :topleft, ylims = (0, 1))
    for (k, draws, colour) in ((1, r.cif1, :steelblue), (2, r.cif2, :darkorange))
        b = band(draws[:, :, h, :])
        plot!(panel, vcat(0, tg), vcat(0, b.mean); seriestype = :steppost, color = colour,
            label = "cause $k")
        plot!(panel, vcat(0, tg), vcat(0, b.lower); seriestype = :steppost, color = colour,
            alpha = 0.3, label = "")
        plot!(panel, vcat(0, tg), vcat(0, b.upper); seriestype = :steppost, color = colour,
            alpha = 0.3, label = "")
        plot!(panel, upto, [true_incidence(t, xs[h])[k] for t in upto]; color = colour,
            linestyle = :dash, label = "")
    end
    panel
end
plot(panels...; layout = (1, 2), size = (850, 380))
```

![](12_survival_files/figure-commonmark/cell-17-output-1.svg)

Solid steps are posterior means with faint 95% bands (cause-specific
construction); dashed curves are the truth.

At the last grid time, both constructions against the truth:

``` julia
rows = DataFrame(x = Float64[], cause = Int[], cause_specific = Float64[],
    any_cause = Float64[], truth = Float64[])
ra = cumulative_incidence(any_cause, xs)
rs = cumulative_incidence(specific, xs)
for h in 1:2, k in 1:2
    push!(rows, (xs[h], k, round((k == 1 ? rs.cif1 : rs.cif2)[h, end]; digits = 3),
        round((k == 1 ? ra.cif1 : ra.cif2)[h, end]; digits = 3),
        round(true_incidence(tg[end], xs[h])[k]; digits = 3)))
end
rows
```

<div><div style = "float: left;"><span>4×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |       x | cause | cause_specific | any_cause |   truth |
|----:|--------:|------:|---------------:|----------:|--------:|
|     | Float64 | Int64 |        Float64 |   Float64 | Float64 |
|   1 |     0.2 |     1 |          0.563 |     0.546 |   0.437 |
|   2 |     0.2 |     2 |          0.378 |     0.393 |   0.543 |
|   3 |     0.8 |     1 |           0.72 |     0.731 |   0.811 |
|   4 |     0.8 |     2 |          0.215 |     0.215 |   0.167 |

</div>

The two constructions are different models of the same data and agree
closely with each other. At $x = 0.8$ both put most failures on cause 1,
as the truth does. At $x = 0.2$ both put more failures on cause 1 than
on cause 2, where the truth has the opposite. The events of this sample
near $x = 0.2$ are more often of cause 1 than the hazards imply, and the
estimates follow the data:

``` julia
share(lo, hi) = (events = crisk.status[(lo .<= crisk.x .< hi) .& (crisk.status .> 0)];
    count(==(1), events) / length(events))
true_share(x) = 0.3 * exp(x) / (0.3 * exp(x) + 0.25 * exp(1 - 2x))
DataFrame(band = ["0.1 to 0.3", "0.7 to 0.9"], share_of_cause_1 = round.([share(0.1, 0.3),
        share(0.7, 0.9)]; digits = 2), truth_at_centre = round.([true_share(0.2),
        true_share(0.8)]; digits = 2))
```

<div><div style = "float: left;"><span>2×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | band       | share_of_cause_1 | truth_at_centre |
|----:|:-----------|-----------------:|----------------:|
|     | String     |          Float64 |         Float64 |
|   1 | 0.1 to 0.3 |             0.63 |            0.45 |
|   2 | 0.7 to 0.9 |             0.77 |            0.83 |

</div>

## Summary

`bart_survival` (with `survival_function` and `hazard_function`),
`bart_competing_risks` (with `cumulative_incidence`) and `bart_aft` fit
the three families; every function of the survival curve is computed
from the retained draws, so intervals for contrasts come with it.
Recurrent events (`bart_recurrent`) and covariates that switch on during
follow-up (`time_dependent`) are described on the manual page. The
companion in `R/` fits the same CSV files with BART’s `surv.bart`,
`abart`, `crisk.bart` and `crisk2.bart`.
