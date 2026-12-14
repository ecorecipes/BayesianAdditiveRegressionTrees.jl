# Syntax and shape checks of the benchmark kit retained from the review, and
# of the correspondence between its two canonical templates and the
# configuration types. The kit is read, never written: the files under
# test/fixtures/bart-review/ are inputs retained as delivered.
#
# This is contract validation only. No engine is run and nothing here is a
# benchmark.

@testset "Benchmark kit contract" begin
    kit = joinpath(_REPO, "test", "fixtures", "bart-review", "benchmark-kit")
    spec_path = joinpath(kit, "benchmark-spec.json")
    schema_path = joinpath(kit, "reference-output.schema.json")
    fixtures_path = joinpath(kit, "gaussian-kernel-fixtures.json")

    @test isfile(spec_path)
    @test isfile(schema_path)
    @test isfile(fixtures_path)

    spec = JSON.parsefile(spec_path)
    schema = JSON.parsefile(schema_path)
    fixtures = JSON.parsefile(fixtures_path)

    @testset "benchmark-spec.json shape" begin
        for key in (
                "spec_version", "status", "implemented_adapters", "planned_adapters",
                "executable_artifacts", "output_schema", "canonical_gaussian_template",
                "canonical_transition_template", "run_plan", "workloads", "failure_statuses",
                "equivalence_policy", "diagnostic_policy",
            )
            @test haskey(spec, key)
        end
        @test spec["spec_version"] == "1.0.0"
        @test spec["output_schema"] == basename(schema_path)
        # The review ran no engine; this package has added no adapter.
        @test isempty(spec["implemented_adapters"])
        @test length(spec["planned_adapters"]) == 14
        @test all(a -> a["status"] == "not_implemented", spec["planned_adapters"])
        @test allunique([a["id"] for a in spec["planned_adapters"]])
        @test spec["run_plan"]["executed"] == false
        @test all(w -> w["enabled_for_engine_runs"] == false, spec["workloads"])
        @test allunique([w["id"] for w in spec["workloads"]])
        @test spec["equivalence_policy"]["deterministic_fixture_atol"] == 1.0e-11
        @test spec["equivalence_policy"]["deterministic_fixture_rtol"] == 1.0e-11
    end

    @testset "reference-output.schema.json shape" begin
        @test schema["\$schema"] == "https://json-schema.org/draft/2020-12/schema"
        @test schema["type"] == "object"
        properties = schema["properties"]
        defs = schema["\$defs"]
        @test issubset(schema["required"], keys(properties))
        @test properties["schema_version"]["const"] == spec["spec_version"]
        # Every failure status in the specification is a legal record status.
        @test issubset(spec["failure_statuses"], properties["status"]["enum"])
        @test "ok" in properties["status"]["enum"]

        # Every local reference resolves.
        refs = String[]
        function collect_refs!(node)
            if node isa AbstractDict
                for (k, v) in node
                    k == "\$ref" && v isa AbstractString ? push!(refs, v) : collect_refs!(v)
                end
            elseif node isa AbstractVector
                foreach(collect_refs!, node)
            end
            return nothing
        end
        collect_refs!(schema)
        @test !isempty(refs)
        prefix = "#/\$defs/"
        @test all(startswith(prefix), refs)
        @test all(r -> haskey(defs, chopprefix(r, prefix)), refs)

        # Within each object definition, required names are declared.
        for (name, def) in defs
            if def isa AbstractDict && haskey(def, "required") && haskey(def, "properties")
                @test issubset(def["required"], keys(def["properties"]))
            end
        end

        # The two fingerprints this package computes have a place in a record.
        @test defs["model"]["properties"]["model_fingerprint_sha256"]["pattern"] ==
            "^[0-9a-f]{64}\$"
        @test defs["transition"]["properties"]["transition_fingerprint_sha256"]["pattern"] ==
            "^[0-9a-f]{64}\$"
        pattern = Regex(defs["model"]["properties"]["model_fingerprint_sha256"]["pattern"])
        @test occursin(pattern, model_fingerprint(reference_model()))
        @test occursin(pattern, transition_fingerprint(reference_transition()))

        # Supported option values use the schema's vocabulary where it has one.
        model_props = defs["model"]["properties"]
        @test String(reference_model().likelihood) in model_props["likelihood"]["enum"]
        @test String(reference_model().routing) in model_props["routing"]["enum"]
        @test String(reference_model().leaf_model) in model_props["leaf_model"]["enum"]
        rule_props = model_props["rule_prior"]["properties"]
        @test String(reference_model().variable_mass) in rule_props["variable_mass"]["enum"]
        @test String(reference_model().cutpoint_mass) in rule_props["cutpoint_mass"]["enum"]
        transition_props = defs["transition"]["properties"]
        @test String(reference_transition().algorithm) in transition_props["algorithm"]["enum"]
    end

    @testset "gaussian-kernel-fixtures.json is the retained artifact" begin
        expected = "f1a3fdcadba597c5b8d7228e516f60ff68ac300b3751eb2cecc7d631128af596"
        @test bytes2hex(open(sha256, fixtures_path)) == expected
        recorded = only(
            filter(
                a -> a["path"] == basename(fixtures_path), spec["executable_artifacts"]
            )
        )
        @test recorded["sha256"] == expected

        @test length(fixtures["leaf_fixtures"]) == 6
        for fixture in fixtures["leaf_fixtures"]
            for key in (
                    "name", "residuals", "sigma2", "tau2", "n", "sum", "sum_of_squares",
                    "log_marginal_including_constants", "conditional_mu",
                )
                @test haskey(fixture, key)
            end
            @test fixture["n"] == length(fixture["residuals"])
        end
        @test allunique([f["name"] for f in fixtures["leaf_fixtures"]])
        for key in ("states", "transitions", "log_evidence", "cutpoint_prior")
            @test haskey(fixtures["bounded_tree_fixture"], key)
        end
        for key in ("nu", "lambda", "n", "rss", "posterior_shape", "posterior_scale")
            @test haskey(fixtures["sigma2_conditional_fixture"], key)
        end
    end

    # Each template field is carried by one or more entries of the canonical
    # serialization. If the kit gains a field, the key-set test fails until
    # the field is mapped or the configuration type covers it.
    @testset "GaussianModelConfig covers canonical_gaussian_template" begin
        template = spec["canonical_gaussian_template"]
        coverage = Dict(
            "model_id" => ["model_id"],
            "likelihood" => ["likelihood"],
            "routing" => ["routing"],
            "m" => ["m"],
            "alpha" => ["alpha"],
            "beta" => ["beta"],
            "k" => ["k"],
            "nu" => ["nu"],
            "calibration_q" => ["calibration_q"],
            "response_transform" =>
                ["response_transform", "response_offset", "response_scale"],
            "leaf_variance_formula" => ["leaf_variance"],
            "noise_shape_formula" => ["noise_shape"],
            "noise_scale_formula" => ["noise_scale"],
            "lambda_formula" => ["lambda", "sigest_transformed", "nu", "calibration_q"],
            "requires_realization" => [
                "response_offset", "response_scale",
                "sigest_transformed", "lambda", "noise_shape", "noise_scale",
                "cutpoints_sha256", "features_sha256",
            ],
            "cutpoints" => ["cutpoints", "cutpoints_sha256"],
            "variable_mass" => ["variable_mass", "cutpoint_mass"],
            "labelled_rule_multiplicity" => ["labelled_rule_multiplicity"],
            "min_leaf_n" => ["min_leaf_n"],
            "max_depth" => ["max_depth"],
            "forced_terminal_policy" => ["forced_terminal_policy"],
            # The small-node split factor is part of the constraint policy
            # of one reference engine (see `TreePrior`).
            "constraint_policy" =>
                ["constraint_policy", "small_node_n", "small_node_split_factor"],
            "missing_predictors" => ["missing_predictors"],
            "categorical_predictors" => ["categorical_predictors"],
            "weights" => ["weights"],
            "sparsity" => ["sparsity"],
            "leaf_model" => ["leaf_model"],
        )
        @test Set(keys(template)) == Set(keys(coverage))

        config = reference_model()
        serialized = JSON.parse(BART._canonical_string(config))
        for entries in values(coverage), entry in entries
            @test haskey(serialized, entry)
        end
        # Every serialized entry answers to some template field.
        @test Set(keys(serialized)) ==
            union(Set(["format"]), Set(Iterators.flatten(values(coverage))))

        # Defaults agree with the template where it gives a value.
        @test config.model_id == template["model_id"]
        @test String(config.likelihood) == template["likelihood"]
        @test String(config.routing) == template["routing"]
        @test config.ntrees == template["m"]
        @test config.alpha == template["alpha"]
        @test config.beta == template["beta"]
        @test config.k == template["k"]
        @test config.nu == template["nu"]
        @test config.calibration_q == template["calibration_q"]
        @test config.min_leaf_n == template["min_leaf_n"]
        @test config.max_depth === template["max_depth"]
        @test String(config.weights) == template["weights"]
        @test String(config.sparsity) == template["sparsity"]
        @test String(config.leaf_model) == template["leaf_model"]
        # The stated formulas, evaluated here independently of the package.
        @test template["leaf_variance_formula"] == "0.25/(k*k*m) on transformed response scale"
        @test serialized["leaf_variance"] == 0.25 / (template["k"] * template["k"] * template["m"])
        @test template["noise_shape_formula"] == "nu/2"
        @test serialized["noise_shape"] == template["nu"] / 2
        @test template["noise_scale_formula"] == "nu*lambda/2"
        @test serialized["noise_scale"] == template["nu"] * config.lambda / 2
    end

    @testset "TransitionConfig covers canonical_transition_template" begin
        template = spec["canonical_transition_template"]
        coverage = Dict(
            "algorithm" => ["algorithm"],
            "proposal_weights" =>
                ["grow_weight", "prune_weight", "change_weight", "swap_weight"],
            "unavailable_moves" => ["unavailable_moves"],
            "grow_node_selection" => ["grow_node_selection"],
            "prune_node_selection" => ["prune_node_selection"],
            "rule_proposal" => ["rule_proposal"],
            "tree_update_order" => ["tree_update_order", "leaf_update"],
            "variance_update" => ["variance_update"],
            "initialization" => ["initialization", "initial_sigma2"],
            "adaptation" => ["adaptation"],
        )
        @test Set(keys(template)) == Set(keys(coverage))
        @test Set(keys(template["proposal_weights"])) ==
            Set(["grow", "prune", "change", "swap"])

        config = reference_transition()
        serialized = JSON.parse(BART._canonical_string(config))
        for entries in values(coverage), entry in entries
            @test haskey(serialized, entry)
        end
        # The schedule and seed come from the run plan, not the template.
        schedule = ["nburn", "nsave", "nthin", "save_schedule", "nchains", "seed"]
        @test Set(keys(serialized)) == union(
            Set(["format"]), Set(schedule), Set(Iterators.flatten(values(coverage)))
        )

        @test String(config.algorithm) == template["algorithm"]
        weights = template["proposal_weights"]
        @test config.grow_weight == weights["grow"]
        @test config.prune_weight == weights["prune"]
        @test config.change_weight == weights["change"]
        @test config.swap_weight == weights["swap"]

        # Default schedule equals the kit's planned budgets.
        plan = spec["run_plan"]
        @test config.nburn == plan["burnin_sweeps"]
        @test config.nsave == plan["saved_draws_per_chain"]
        @test config.nthin == plan["thin_sweeps"]
        @test string(config.seed) == first(plan["seed_labels"])
    end
end
