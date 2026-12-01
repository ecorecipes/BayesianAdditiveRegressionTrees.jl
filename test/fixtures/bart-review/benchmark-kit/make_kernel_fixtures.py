#!/usr/bin/env python3
"""Generate deterministic mathematical fixtures; this is not a BART sampler.

Requires Python >=3.9; uses only the standard library. The likelihood is checked
independently against a dense covariance Cholesky calculation. No external BART
implementation has been run by this script. No performance data are generated.
"""
import argparse
import json
import math
from pathlib import Path


def leaf_log_marginal(residuals, sigma2, tau2):
    """Integrate mu~N(0,tau2) from r_i|mu~N(mu,sigma2), including constants."""
    if sigma2 <= 0 or tau2 <= 0:
        raise ValueError("Variances must be positive")
    n = len(residuals)
    s = math.fsum(residuals)
    ss = math.fsum(x * x for x in residuals)
    return (-0.5 * n * math.log(2 * math.pi * sigma2)
            - 0.5 * math.log1p(n * tau2 / sigma2)
            - 0.5 / sigma2 * (ss - tau2 * s * s / (sigma2 + n * tau2)))


def leaf_conditional(residuals, sigma2, tau2):
    variance = 1 / (len(residuals) / sigma2 + 1 / tau2)
    return {"mean": variance * math.fsum(residuals) / sigma2,
            "variance": variance}


def dense_log_marginal(residuals, sigma2, tau2):
    """Independent Gaussian log density for covariance sigma2*I+tau2*11'."""
    n = len(residuals)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            covariance = tau2 + (sigma2 if i == j else 0.0)
            remainder = covariance - math.fsum(lower[i][k] * lower[j][k]
                                                for k in range(j))
            lower[i][j] = (math.sqrt(remainder) if i == j
                           else remainder / lower[j][j])
    z = []
    for i in range(n):
        z.append((residuals[i] - math.fsum(lower[i][j] * z[j]
                                         for j in range(i))) / lower[i][i])
    return (-0.5 * n * math.log(2 * math.pi)
            - math.fsum(math.log(lower[i][i]) for i in range(n))
            - 0.5 * math.fsum(v * v for v in z))


def logsumexp(values):
    largest = max(values)
    return largest + math.log(math.fsum(math.exp(v - largest) for v in values))


def build_fixtures():
    cases = [
        ("empty_leaf", [], 1.0, 0.25),
        ("single_observation", [0.75], 1.0, 0.25),
        ("centered_residuals", [-1.0, -0.5, 0.5, 1.0], 0.5, 0.0625),
        ("nonzero_sum", [1.0, 2.0, -0.5], 0.7, 0.2),
        ("tied_residuals", [0.3, 0.3, 0.3, 0.3], 0.01, 0.5),
        ("weak_leaf_prior", [-0.2, 0.4], 3.0, 1e-6),
    ]
    leaves = []
    for name, r, sigma2, tau2 in cases:
        ll = leaf_log_marginal(r, sigma2, tau2)
        dense_ll = dense_log_marginal(r, sigma2, tau2)
        if not math.isclose(ll, dense_ll, rel_tol=1e-11, abs_tol=1e-11):
            raise AssertionError((name, ll, dense_ll))
        leaves.append({"name": name, "residuals": r, "sigma2": sigma2,
                       "tau2": tau2, "n": len(r), "sum": math.fsum(r),
                       "sum_of_squares": math.fsum(v * v for v in r),
                       "log_marginal_including_constants": ll,
                       "conditional_mu": leaf_conditional(r, sigma2, tau2)})

    # A single tree with fixed sigma2/tau2 and support restricted to root or stump.
    # Forced terminal nodes at depth 1 are part of THIS bounded prior definition.
    x = [0.0, 1.0, 2.0, 3.0]
    r = [-1.0, -0.5, 0.5, 1.0]
    cuts = [0.5, 1.5, 2.5]
    alpha, sigma2, tau2 = 0.8, 0.5, 0.25
    root_ll = leaf_log_marginal(r, sigma2, tau2)
    root_prior = 1 - alpha
    states = [{"name": "root", "cutpoint": None,
               "prior_probability": root_prior, "log_likelihood": root_ll}]
    transitions = []
    for cut in cuts:
        left = [ri for xi, ri in zip(x, r) if xi <= cut]
        right = [ri for xi, ri in zip(x, r) if xi > cut]
        ll = leaf_log_marginal(left, sigma2, tau2) + leaf_log_marginal(right, sigma2, tau2)
        state_prior = alpha / len(cuts)
        name = "stump_" + str(cut)
        states.append({"name": name, "cutpoint": cut,
                       "prior_probability": state_prior, "log_likelihood": ll})
        log_prior_ratio = math.log(state_prior / root_prior)
        q_forward, q_reverse = 1 / len(cuts), 1.0
        log_mh = ll - root_ll + log_prior_ratio + math.log(q_reverse / q_forward)
        transitions.append({"from": "root", "to": name,
                            "q_forward": q_forward, "q_reverse": q_reverse,
                            "log_prior_ratio": log_prior_ratio,
                            "log_likelihood_ratio": ll - root_ll,
                            "log_mh_ratio": log_mh,
                            "acceptance_probability": math.exp(min(0.0, log_mh)),
                            "reverse_acceptance_probability": math.exp(min(0.0, -log_mh))})
    log_weights = [math.log(s["prior_probability"]) + s["log_likelihood"] for s in states]
    log_evidence = logsumexp(log_weights)
    for state, log_weight in zip(states, log_weights):
        state["posterior_probability"] = math.exp(log_weight - log_evidence)
    probabilities = {state["name"]: state["posterior_probability"] for state in states}
    for transition in transitions:
        forward_flow = probabilities["root"] * transition["q_forward"] * transition["acceptance_probability"]
        reverse_flow = probabilities[transition["to"]] * transition["q_reverse"] * transition["reverse_acceptance_probability"]
        if not math.isclose(forward_flow, reverse_flow, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError("Detailed balance failed")

    nu, lam = 3.0, 0.5
    n = len(r)
    rss = math.fsum(v * v for v in r)
    return {
        "fixture_version": "1.0",
        "purpose": "Deterministic analytic unit fixtures, not empirical BART benchmarks",
        "variance_convention": "sigma2 and tau2 are variances, not standard deviations",
        "leaf_fixtures": leaves,
        "bounded_tree_fixture": {
            "model": "One hard tree; mu leaves integrated out; fixed noise and leaf variances",
            "x": x, "residuals": r, "sigma2": sigma2, "tau2": tau2,
            "alpha": alpha, "max_depth": 1, "min_leaf_n": 1,
            "root_split_probability": alpha,
            "child_split_probability": 0.0,
            "cutpoint_prior": "Uniform over the three listed global midpoint cutpoints",
            "routing": "x <= cutpoint goes left; x > cutpoint goes right",
            "proposal": "Root always attempts grow, chooses cutpoint uniformly; stump always attempts prune",
            "important": "Not the unrestricted standard depth prior: depth-one terminal nodes are forced by this bounded support",
            "states": states, "transitions": transitions,
            "log_evidence": log_evidence,
        },
        "sigma2_conditional_fixture": {
            "prior": "InverseGamma(shape=nu/2, scale=nu*lambda/2), density proportional to v^(-shape-1)*exp(-scale/v)",
            "nu": nu, "lambda": lam, "n": n, "rss": rss,
            "posterior_shape": (nu + n) / 2,
            "posterior_scale": (nu * lam + rss) / 2,
        },
        "validation_performed": [
            "Integrated leaf formula agrees with independent dense covariance Cholesky calculation",
            "Bounded-tree transition probabilities satisfy detailed balance",
        ],
        "validation_not_performed": ["No Julia implementation or external BART package tested", "No sampling or runtime benchmark executed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("gaussian-kernel-fixtures.json"))
    args = parser.parse_args()
    output = build_fixtures()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", args.output)
    print("Passed six dense-covariance leaf checks and three detailed-balance checks.")
    print("No external BART engines tested; no speed measurements generated.")


if __name__ == "__main__":
    main()
