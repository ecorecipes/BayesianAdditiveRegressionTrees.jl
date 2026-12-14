# Reference suite: the classic engines against the kernels their approved
# addenda specify (milestone M4, oracle close-out). Included by
# test_classic_oracles.jl, so it runs, is skipped or is required exactly as
# that file is.
#
# 1. The kernels of engine_kernels.jl reproduce every exact number the three
#    addenda print, and the addenda's quantitative claims hold on the tiny
#    supports (deterministic; no engine needed).
# 2. The expectations of the manifest section `kernel_stationary` follow
#    its declared rule from the exact laws (deterministic).
# 3. The short plan of that section: each engine, black-box, against the
#    exact stationary law of its specified kernel and against the stated
#    target, at a nearly fixed noise variance. The verdict of every
#    comparison must be the one the manifest predicts.
#
# The long runs are `run_equivalence.jl --suite kernels` (full plan).

@testset "Engine kernels from the addenda (reference)" begin
    EK = EngineKernels
    section = m4k_section()
    workloads = Dict(w["id"] => w for w in section["workloads"])
    p1 = m4k_problem(workloads["tiny_p1_m1_fixed_noise"])
    p2 = m4k_problem(workloads["tiny_p2_fixed_noise"])
    # The noise-prior scale each engine realizes for these problems (the
    # adapters check that it is the engine's own calibration).
    lambda(problem) = OracleRunner.realize(problem, "dbarts").model.lambda
    tau2(problem) = 0.25 / problem.k^2
    inner(a, b) = sum(a .* b)
    split_means(st, law) =
        (f = EK.tree_functionals(st); (inner(law, f.counts[1]), inner(law, f.counts[2])))
    law_of(st, name; probabilities = (0.5, 0.4, 0.1)) =
        EK.stationary(EK.engine_kernel(st, name; probabilities = probabilities)).law

    @testset "the addenda's exact tables are reproduced" begin
        # wbart addendum, "Black-box confirmation" item 2: tiny_p1, one tree,
        # lambda = 1.2 in original units (transformed: / 5.49^2).
        st = EK.setup(M4Tiny.P1, :bart_r; v = 1.2 / 5.49^2)
        stated, kernel = EK.stated_target(st), law_of(st, :wbart)
        table = [
            (".", 0.2868, 0.3038), ("(1:3 . .)", 0.4368, 0.4628),
            ("(1:2 (1:1 . .) .)", 0.0289, 0.0153), ("(1:1 . (1:3 . .))", 0.019, 0.0145),
            ("(1:3 (1:1 . .) .)", 0.019, 0.0101), ("(1:2 (1:1 . .) (1:3 . .))", 0.0049, 0.0026),
        ]
        for (key, a, b) in table
            i = st.index[key]
            # Printed to four decimals; one stated value is 0.004845, printed
            # 0.0049, hence a tolerance of one unit in the last place.
            @test isapprox(stated[i], a; atol = 1.0e-4)
            @test isapprox(kernel[i], b; atol = 6.0e-5)
        end
        # "factors 0.76 and 0.53" for the two mirror images.
        mirror(key) = kernel[st.index[key]] / stated[st.index[key]]
        @test round(mirror("(1:1 . (1:3 . .))"); digits = 2) == 0.76
        @test round(mirror("(1:3 (1:1 . .) .)"); digits = 2) == 0.53

        # dbarts addendum: tiny_p2, sigest 1, sigdf 1e7; mean splits on each
        # predictor under each kernel.
        st = EK.setup(p2, :dbarts; v = lambda(p2), tau2 = tau2(p2))
        @test all(isapprox.(split_means(st, EK.stated_target(st)), (0.9744, 0.2116); atol = 6.0e-5))
        @test all(
            isapprox.(
                split_means(st, law_of(st, :corrected_mixture)), (0.9744, 0.2116);
                atol = 6.0e-5
            )
        )
        @test all(
            isapprox.(
                split_means(st, law_of(st, :mixture; probabilities = (0.9, 0.0, 0.1))),
                (0.9744, 0.2116); atol = 6.0e-5
            )
        )
        @test all(isapprox.(split_means(st, law_of(st, :mixture)), (0.8857, 0.3138); atol = 6.0e-5))
        for (probabilities, expected) in (
                ((0.8, 0.1, 0.1), (0.8894, 0.3078)),
                ((0.5, 0.4, 0.1), (0.8857, 0.3138)), ((0.2, 0.7, 0.1), (0.889, 0.3121)),
                ((0.05, 0.9, 0.05), (0.891, 0.311)),
            )
            @test all(
                isapprox.(
                    split_means(st, law_of(st, :mixture; probabilities = probabilities)),
                    expected; atol = 6.0e-5
                )
            )
        end

        # BayesTree addendum: the same problem with the small-node factor.
        st = EK.setup(p2, :bayestree; v = lambda(p2), tau2 = tau2(p2))
        @test all(isapprox.(split_means(st, EK.stated_target(st)), (0.975, 0.2152); atol = 6.0e-5))
        @test all(isapprox.(split_means(st, law_of(st, :mixture)), (0.8877, 0.3171); atol = 6.0e-5))
    end

    @testset "chain checks: irreducible, aperiodic, stationary" begin
        for problem in (p1, p2), (policy, name) in (
                    (:dbarts, :grow_prune), (:dbarts, :mixture),
                    (:bayestree, :mixture), (:bart_r, :wbart),
                )
            st = EK.setup(problem, policy; v = lambda(problem), tau2 = tau2(problem))
            chain = EK.stationary(EK.engine_kernel(st, name))
            @test chain.irreducible
            @test chain.aperiodic
            @test chain.residual < 1.0e-12
            @test chain.minimum > 0
            @test isapprox(sum(chain.law), 1; atol = 1.0e-12)
            # The fixed-variance law is what the engines sample with sigdf =
            # 1e7: the law of the kernel averaged over the variance's spread
            # gives every functional within 1e-5.
            averaged = EK.noise_averaged(
                problem, policy, name; lambda = lambda(problem),
                nu = problem.nu, tau2 = tau2(problem),
                feature_names = OracleRunner.feature_names(problem)
            )
            @test averaged.difference < 1.0e-5
        end
    end

    @testset "addendum claims" begin
        # wbart: the ratio of the two directions of an edge is the stated
        # ratio times h(r) on single-split -> two-split edges and exact
        # elsewhere ("One pair of trees").
        for (problem, v) in ((M4Tiny.P1, 1.2 / 5.49^2), (p1, lambda(p1)), (p2, lambda(p2)))
            st = EK.setup(problem, :bart_r; v = v, tau2 = tau2(problem))
            check = EK.wbart_edge_check(st)
            @test check.single_split < 1.0e-10
            @test check.other < 1.0e-10
            @test !isempty(check.ratios)
            # The stated target is not stationary for the wbart kernel.
            law = law_of(st, :wbart)
            @test maximum(abs.(law .- EK.stated_target(st))) > 1.0e-3
        end
        # wbart, prior alone (flat likelihood): every r <= 1, and the
        # modified target pi~ with Z = 1 - Pr(|I| >= 2)/2 is the stationary law.
        st = EK.setup(M4Tiny.P1, :bart_r; v = 1.0, flat = true)
        @test maximum(EK.wbart_edge_check(st).ratios) <= 1
        law = law_of(st, :wbart)
        @test maximum(abs.(law .- EK.modified_target(st))) < 1.0e-12
        prior = EK.stated_target(st)
        big = [EK.ninternal(t) >= 2 for t in st.trees]
        Z = 1 - sum(prior[big]) / 2
        @test all(isapprox.(law[.!big] ./ prior[.!big], 1 / Z; rtol = 1.0e-10))
        @test all(isapprox.(law[big] ./ prior[big], 0.5 / Z; rtol = 1.0e-10))
        @test round(1 / Z; digits = 2) == 1.04
        # wbart: branches below one single-split tree with equal h keep the
        # kernel reversible; with different h (r straddling one on the two
        # grows from (1:2 . .), at variance 0.5) it is not reversible for any
        # distribution, so in particular not for its stationary law.
        for (v, reversible) in ((1.2, true), (0.5, false))
            st = EK.setup(M4Tiny.P1, :bart_r; v = v / 5.49^2)
            P = EK.engine_kernel(st, :wbart)
            violation = EK.balance_violation(P, EK.stationary(P).law)
            @test reversible ? violation < 1.0e-10 : violation > 0.1
        end

        for policy in (:dbarts, :bayestree)
            st = EK.setup(p2, policy; v = lambda(p2), tau2 = tau2(p2))
            target = EK.stated_target(st)
            # Swap: symmetric proposal, exact for pi (reversible).
            S = EK.swap(st)
            @test maximum(abs.(S' * target .- target)) < 1.0e-14
            @test EK.balance_violation(S, target) < 1.0e-12
            # Change with the proposal ratio restored is exact; as the
            # engines accept it, it is not.
            corrected = EK.change(st; corrected = true).P
            @test maximum(abs.(corrected' * target .- target)) < 1.0e-14
            @test EK.balance_violation(corrected, target) < 1.0e-10
            engine = EK.change(st).P
            @test maximum(abs.(engine' * target .- target)) > 0.01
            # Special case: at a node with two leaf children the omitted
            # factor is pi'_u(v, c)/pi'_u(v', c'), and the engine's change is
            # reversible for pi(T) pi'_u(rule_u): the rule mass counted twice.
            cherry = EK.cherry_change_check(st)
            @test cherry.omitted_factor < 1.0e-12
            @test cherry.double_count < 1.0e-10
            @test cherry.variable_changes > 0
            # The mixture's law is not pi, moves with the mixing
            # probabilities, and the mixture is not reversible.
            mixture = EK.engine_kernel(st, :mixture)
            law = EK.stationary(mixture).law
            @test maximum(abs.(law .- target)) > 0.01
            @test maximum(abs.(law .- law_of(st, :mixture; probabilities = (0.8, 0.1, 0.1)))) > 1.0e-3
            @test EK.balance_violation(mixture, law) > 0.1
            # One predictor: every change keeps the variable and the mixture
            # samples pi.
            st1 = EK.setup(p1, policy; v = lambda(p1), tau2 = tau2(p1))
            @test maximum(abs.(law_of(st1, :mixture) .- EK.stated_target(st1))) < 1.0e-12
        end
    end

    short = section["short"]
    iterations = short["chains"] * short["nsave"] * short["thin"]
    @testset "manifest expectations follow the declared rule" begin
        # Fail against the stated target is predicted where the exact
        # separation exceeds 1.5 (margin + 4 * predicted MCSE) on some
        # structure functional; pass where the two laws coincide.
        for (workload, run) in m4k_runs(section, section["full"])
            problem = m4k_problem(workload)
            kernel = m4k_kernel(run)
            st = EK.setup(
                problem, m4_policy_name(run["engine"]); v = lambda(problem),
                tau2 = tau2(problem)
            )
            P = EK.engine_kernel(st, kernel.name; probabilities = kernel.probabilities)
            law = EK.stationary(P).law
            target = EK.stated_target(st)
            f = EK.tree_functionals(st)
            series = vcat(
                [("tree_size", f.leaves)],
                [("variable_counts", f.counts[j]) for j in eachindex(f.counts)],
                [("mean_function_probe", f.probe[i]) for i in eachindex(f.probe)]
            )
            separated = any(series) do (kind, values)
                se = EK.mcse_prediction(P, law, values; iterations = iterations)
                abs(inner(law .- target, values)) > 1.5 * (short["margins"][kind] + 4 * se)
            end
            coincide = maximum(abs.(law .- target)) < 1.0e-10
            expected = run["expected"]["stated_target"][workload["id"]]
            @test expected == (separated ? "fail" : "pass")
            expected == "pass" && @test coincide
            @test run["expected"]["specified_kernel"][workload["id"]] == "pass"
        end
    end

    available = OracleRunner.available_engines()
    if isempty(available)
        @test_skip "classic engines not installed"
    else
        outdir = m4_reference_output()
        summaries = Any[]
        policy = OracleRunner.manifest()["policy"]
        @testset "engines against their specified kernels (short plan)" begin
            for (workload, run) in m4k_runs(section, short)
                run["engine"] in available || continue
                @testset "$(workload["id"]), $(run["id"])" begin
                    summary = m4k_run(
                        section, workload, run, short, policy;
                        seed_label = first(short["seed_labels"]), outdir = outdir
                    )
                    push!(summaries, summary)
                    @test summary["status"] == "ok"
                    @test isempty(summary["validation_errors"])
                    summary["status"] == "ok" || continue
                    exact = summary["exact"]
                    @test exact["irreducible"] && exact["aperiodic"]
                    @test exact["noise_variance_validation"] <= 0.001
                    @test length(summary["comparisons"]) == 2
                    for comparison in summary["comparisons"]
                        if REFERENCE_MODE.progress
                            worst = m4_worst(comparison)
                            println(
                                stderr, "  ", workload["id"], " ", run["id"], ": ",
                                comparison["a"], " vs ", comparison["b"], " -> ",
                                comparison["verdict"], " (expected ", comparison["expected"],
                                "; worst statistic ", round(worst.statistic; digits = 3),
                                " at ", worst.functional, ")"
                            )
                        end
                        @test comparison["verdict"] == comparison["expected"]
                    end
                end
            end
        end
        write(
            joinpath(outdir, "summary-kernels-short.json"), JSON.json(
                Dict(
                    "manifest_sha256" => OracleRunner.sha256_file(OracleRunner.MANIFEST_PATH),
                    "section" => "kernel_stationary", "plan" => "short",
                    "engine_versions" => OracleRunner.engine_versions(),
                    "julia_version" => string(VERSION), "platform" => string(Sys.MACHINE),
                    "runs" => summaries
                ), 1
            )
        )
    end
end
