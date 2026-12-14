# Prepare the benchmark datasets of the benchmark kit (milestone M6).
#
#     julia +1.13 --project=benchmark benchmark/data/prepare.jl [--only id,id] [--offline]
#
# For each real dataset in test/fixtures/bart-review/datasets.csv that the kit
# uses (Concrete, California Housing, YearPredictionMSD, and Adult for the
# later probit work) this script
#
#   1. downloads the source archive from the catalogue's direct URL into
#      benchmark/data/cache/downloads/ (git-ignored), unless it is already
#      there; nothing is downloaded with --offline;
#   2. checks the archive's SHA-256 against the catalogue. A mismatch stops
#      the preparation of that dataset and is reported; it is never
#      overridden. YearPredictionMSD has no digest in the catalogue: its
#      digest, size, row count and row widths are checked against the values
#      pinned below, which were measured on 28 November 2026;
#   3. reads the archive member as untrusted data (nothing in an archive is
#      executed or extracted to disk), parses it, and checks its dimensions;
#   4. applies the documented split rule and the train-only preprocessing;
#   5. writes canonical TSV (UTF-8, LF, explicit header, no index column,
#      shortest round-trip Float64) to benchmark/data/cache/prepared/<id>/,
#      the sorted split files to benchmark/data/splits/<id>/ and a dataset
#      manifest in the kit's format to benchmark/data/manifests/<id>.json.
#
# The synthetic workloads (Friedman 1 at n = 1,000 and 10,000, and the p >> n
# edge set) are generated from fixed StableRNGs seeds and saved the same way.
#
# What is committed: manifests, split files, and the matrices of the small
# synthetic sets (data/synthetic/). Everything under data/cache/ is
# reproducible from this script and is git-ignored. See benchmark/README.md.

using Dates
using Downloads
using JSON
using SHA
using StableRNGs
using ZipArchives

include(joinpath(@__DIR__, "xls.jl"))
include(joinpath(dirname(dirname(@__DIR__)), "test", "parity_support.jl"))

const DATA = @__DIR__
const BENCH = dirname(DATA)
const REPO = dirname(BENCH)
const CACHE = joinpath(DATA, "cache")
const DOWNLOADS = joinpath(CACHE, "downloads")
const PREPARED = joinpath(CACHE, "prepared")
const SPLITS = joinpath(DATA, "splits")
const MANIFESTS = joinpath(DATA, "manifests")
const SYNTHETIC = joinpath(DATA, "synthetic")
const CATALOGUE = joinpath(REPO, "test", "fixtures", "bart-review", "datasets.csv")
const SCHEMA = joinpath(
    REPO, "test", "fixtures", "bart-review",
    "benchmark-kit", "reference-output.schema.json"
)
const CANONICALIZATION = "UTF-8 TSV, LF newlines, no index column, explicit header row, " *
    "Float64 values in Julia's shortest round-trip form (string(x::Float64)); " *
    "split files hold integer source row IDs"

# Values the catalogue does not record, measured on 28 November 2026 from
# https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip.
const YEAR_PINNED = (
    archive_sha256 = "06f801af323bb7798e800583acce4ea1ed2697ac12c23f4424aea0a7a3d09e11",
    archive_bytes = 211_011_981, member = "YearPredictionMSD.txt",
    member_bytes = 448_576_698, rows = 515_345, width = 91,
)

# Seeds of the generated workloads and of the random splits. Fixed here and
# recorded in each manifest; StableRNGs keeps the streams fixed across Julia
# releases (only rand/randn of Float64 are relied on).
const SEEDS = (
    concrete_split = 2026112811, california_split = 2026112812,
    friedman1_n1000 = 2026112801, friedman1_n10000 = 2026112802, p_gt_n = 2026112803,
)

# ─── Catalogue ───────────────────────────────────────────────────────────────

"Parse an RFC 4180 CSV file into a vector of Dict rows."
function read_csv(path)
    text = read(path, String)
    rows = Vector{Vector{String}}()
    row, field = String[], IOBuffer()
    i, quoted = 1, false
    chars = collect(text)
    while i <= length(chars)
        c = chars[i]
        if quoted
            if c == '"'
                if i < length(chars) && chars[i + 1] == '"'
                    print(field, '"')
                    i += 1
                else
                    quoted = false
                end
            else
                print(field, c)
            end
        elseif c == '"'
            quoted = true
        elseif c == ','
            push!(row, String(take!(field)))
        elseif c == '\n' || c == '\r'
            if c == '\r' && i < length(chars) && chars[i + 1] == '\n'
                i += 1
            end
            push!(row, String(take!(field)))
            push!(rows, row)
            row = String[]
        else
            print(field, c)
        end
        i += 1
    end
    (position(field) > 0 || !isempty(row)) && (push!(row, String(take!(field))); push!(rows, row))
    header = rows[1]
    return [Dict(zip(header, r)) for r in rows[2:end] if length(r) == length(header)]
end

catalogue_entry(id) = only(filter(r -> r["id"] == id, read_csv(CATALOGUE)))

# ─── Canonical files ─────────────────────────────────────────────────────────

sha256_file(path) = bytes2hex(open(sha256, path))
sha256_names(names) = bytes2hex(sha256(join(string.(names, "\n"))))

canonical(x::Float64) = (isfinite(x) || error("non-finite value"); string(x))
canonical(x::Integer) = string(x)

"Write a canonical TSV and return its SHA-256."
function write_tsv(path, header::Vector{String}, M::AbstractMatrix)
    mkpath(dirname(path))
    any(h -> occursin('\t', h) || occursin('\n', h), header) && error("bad header")
    open(path, "w") do io
        buf = IOBuffer()
        println(buf, join(header, '\t'))
        for i in axes(M, 1)
            for j in axes(M, 2)
                j > 1 && print(buf, '\t')
                print(buf, canonical(M[i, j]))
            end
            print(buf, '\n')
            if position(buf) > 1 << 22
                write(io, take!(buf))
            end
        end
        write(io, take!(buf))
    end
    return sha256_file(path)
end

function artifact(path, shape, axes, dtype, units)
    return [
        "path" => relpath(path, REPO), "format" => "tsv", "sha256" => sha256_file(path),
        "shape" => collect(shape), "axes" => collect(axes), "dtype" => dtype, "units" => units,
    ]
end

# JSON with member order preserved (vectors of pairs are objects), as
# test/reference/oracle_runner.jl writes its manifests; its digest is
# therefore independent of the JSON package.
function ordered_json(x)
    io = IOBuffer()
    write_ordered(io, x)
    return String(take!(io))
end
write_ordered(io, x::AbstractString) = print(io, JSON.json(String(x)))
write_ordered(io, x::Bool) = print(io, x)
write_ordered(io, x::Integer) = print(io, x)
write_ordered(io, x::AbstractFloat) = (isfinite(x) || error("non-finite"); print(io, x))
write_ordered(io, ::Nothing) = print(io, "null")
function write_ordered(io, x::Union{AbstractVector, Tuple})
    return if x isa AbstractVector{<:Pair}
        print(io, '{')
        for (i, (k, v)) in enumerate(x)
            i > 1 && print(io, ',')
            print(io, JSON.json(String(k)), ':')
            write_ordered(io, v)
        end
        print(io, '}')
    else
        print(io, '[')
        for (i, v) in enumerate(x)
            i > 1 && print(io, ',')
            write_ordered(io, v)
        end
        print(io, ']')
    end
end

# Pretty enough for review: one top-level member per line.
function write_manifest(id, manifest::Vector{<:Pair})
    digest = bytes2hex(sha256(ordered_json(manifest)))
    full = vcat(manifest, ["manifest_sha256" => digest])
    errors = validate_manifest(full)
    isempty(errors) || error(
        "manifest of $id does not conform to the kit's schema:\n" *
            join(errors, "\n")
    )
    mkpath(MANIFESTS)
    open(joinpath(MANIFESTS, "$id.json"), "w") do io
        println(io, '{')
        for (i, (k, v)) in enumerate(full)
            print(io, "  ", JSON.json(k), ": ", ordered_json(v))
            println(io, i < length(full) ? "," : "")
        end
        println(io, '}')
    end
    return digest
end

# The project's own JSON Schema checker (test/parity_support.jl), applied to
# the kit's `dataset_manifest` definition.
function validate_manifest(manifest)
    schema = JSON.parsefile(SCHEMA)
    sub = Dict{String, Any}("\$ref" => "#/\$defs/dataset_manifest", "\$defs" => schema["\$defs"])
    return ParitySupport.validate_schema(JSON.parse(ordered_json(manifest)), sub)
end

# ─── Downloading and checking sources ───────────────────────────────────────

struct SourceMismatch <: Exception
    msg::String
end
Base.showerror(io::IO, e::SourceMismatch) = print(io, e.msg)

"""
Fetch `url` to the cache unless present; return path, size, SHA-256 and the
recorded download time. The expected digest is checked by the caller.
"""
function fetch_source(url, name; offline)
    mkpath(DOWNLOADS)
    path = joinpath(DOWNLOADS, name)
    stamp = path * ".downloaded_at"
    if !isfile(path)
        offline && error("$name is not in the cache and --offline was given")
        @info "downloading" url
        tmp = path * ".part"
        Downloads.download(url, tmp)
        mv(tmp, path; force = true)
        write(stamp, Dates.format(now(UTC), "yyyy-mm-ddTHH:MM:SS") * "Z")
    end
    downloaded_at = isfile(stamp) ? strip(read(stamp, String)) :
        Dates.format(unix2datetime(mtime(path)), "yyyy-mm-ddTHH:MM:SS") * "Z"
    return (
        path = path, bytes = filesize(path), sha256 = sha256_file(path),
        downloaded_at = String(downloaded_at),
    )
end

function check_archive(id, src, expected)
    if isempty(expected)
        return "the catalogue records no digest"
    elseif src.sha256 != expected
        throw(
            SourceMismatch(
                "$id: archive SHA-256 $(src.sha256) differs from the catalogue's " *
                    "$expected. Preparation stopped; the catalogue is not overridden."
            )
        )
    end
    return "matches the catalogue"
end

function member_bytes(archive_path, member)
    z = ZipReader(read(archive_path))
    member in zip_names(z) || error("$member is not in $(basename(archive_path))")
    return zip_readentry(z, member)
end

function source_record(entry, src, member, member_sha, attribution)
    return [
        "landing_url" => entry["landing_url"], "direct_url" => entry["direct_url"],
        "downloaded_at" => src.downloaded_at, "archive_name" => basename(src.path),
        "archive_bytes" => src.bytes, "archive_sha256" => src.sha256,
        "member_name" => member, "member_sha256" => member_sha,
        "license" => entry["license_or_access"], "attribution" => attribution,
    ]
end

# ─── Splits ──────────────────────────────────────────────────────────────────

"""
The 80/20 split of rows 1..n: draw one uniform per row from `StableRNG(seed)`
and put the `ntest` rows with the smallest draws in the test set. Returns
sorted (train, test) source row IDs.
"""
function random_split(n, ntest, seed)
    u = rand(StableRNG(seed), n)
    order = sortperm(u)
    length(unique(u)) == n || error("tied split draws")
    test = sort(order[1:ntest])
    train = sort(order[(ntest + 1):end])
    return train, test
end

function write_split(id, train, test)
    dir = joinpath(SPLITS, id)
    a = write_tsv(joinpath(dir, "train_row_ids.tsv"), ["row"], reshape(train, :, 1))
    b = write_tsv(joinpath(dir, "test_row_ids.tsv"), ["row"], reshape(test, :, 1))
    return (train = joinpath(dir, "train_row_ids.tsv"), test = joinpath(dir, "test_row_ids.tsv"))
end

# ─── Writing one prepared dataset ────────────────────────────────────────────

"""
Write the matrices, splits and manifest of one prepared regression dataset.
`X` and `y` are in source row order (row i has source row ID `ids[i]`).
"""
function finish(
        id; task, X, y, names, target, ids, train, test, sources, parser, log,
        n_source_rows, split_rule, target_mapping, missing_policy, categorical_policy,
        dtype_y = "float64", transform = nothing, prepared_dir = joinpath(PREPARED, id),
        split_dir_files = nothing
    )
    rowindex = Dict(r => i for (i, r) in enumerate(ids))
    itr = [rowindex[r] for r in train]
    ite = [rowindex[r] for r in test]
    isempty(intersect(Set(train), Set(test))) || error("$id: train and test overlap")
    p = size(X, 2)
    files = split_dir_files === nothing ? write_split(id, train, test) : split_dir_files
    paths = (
        X_train = joinpath(prepared_dir, "X_train.tsv"),
        y_train = joinpath(prepared_dir, "y_train.tsv"),
        X_test = joinpath(prepared_dir, "X_test.tsv"),
        y_test = joinpath(prepared_dir, "y_test.tsv"),
    )
    write_tsv(paths.X_train, names, view(X, itr, :))
    write_tsv(paths.y_train, [target], reshape(y[itr], :, 1))
    write_tsv(paths.X_test, names, view(X, ite, :))
    write_tsv(paths.y_test, [target], reshape(y[ite], :, 1))
    ytr = Float64.(y[itr])
    lo, hi = extrema(ytr)
    response = transform !== nothing ? transform :
        [
            "kind" => "affine", "offset" => (lo + hi) / 2, "scale" => hi - lo,
            "fit_on" => "training_only",
            "constant_response_policy" => "the training range is mapped to [-0.5, 0.5] (the package's default); a constant training response is rejected",
        ]
    yunits = dtype_y == "float64" ? "original response units" : "class label"
    manifest = Pair{String, Any}[
        "dataset_id" => id, "task" => task, "sources" => sources,
        "parser_revision" => "benchmark/data/prepare.jl sha256:" * sha256_file(@__FILE__) *
            "; benchmark/data/xls.jl sha256:" * sha256_file(joinpath(DATA, "xls.jl")) *
            "; " * parser,
        "cleaning_log" => log, "n_source_rows" => n_source_rows,
        "n_clean_rows" => length(train) + length(test),
        "n_train" => length(train), "n_test" => length(test), "p" => p,
        "feature_names" => names,
        "feature_names_sha256" => sha256_names(names),
        "target_name" => target, "target_mapping" => target_mapping,
        "dtype_X" => "float64", "dtype_y" => dtype_y, "missing_policy" => missing_policy,
        "categorical_policy" => categorical_policy, "preprocessing_fit_on" => "training_only",
        "split_rule" => split_rule,
        "train_row_ids" => artifact(
            files.train, (length(train), 1), ("row", "column"), "int64",
            "source row ID"
        ),
        "test_row_ids" => artifact(
            files.test, (length(test), 1), ("row", "column"), "int64",
            "source row ID"
        ),
        "X_train" => artifact(
            paths.X_train, (length(train), p), ("observation", "feature"),
            "float64", "predictor units"
        ),
        "y_train" => artifact(
            paths.y_train, (length(train), 1), ("observation", "column"),
            dtype_y, yunits
        ),
        "X_test" => artifact(
            paths.X_test, (length(test), p), ("observation", "feature"),
            "float64", "predictor units"
        ),
        "y_test" => artifact(
            paths.y_test, (length(test), 1), ("observation", "column"),
            dtype_y, yunits
        ),
        "response_transform" => response,
        "canonicalization" => CANONICALIZATION,
    ]
    digest = write_manifest(id, manifest)
    @info "prepared" id n_train = length(train) n_test = length(test) p manifest_sha256 = digest
    return digest
end

# ─── Real datasets ───────────────────────────────────────────────────────────

const UCI_ATTRIBUTION = "Dua, D. and Graff, C., UCI Machine Learning Repository, University of California, Irvine; licensed CC BY 4.0"

function prepare_concrete(; offline)
    id = "concrete_canonical"
    entry = catalogue_entry("uci_concrete")
    src = fetch_source(entry["direct_url"], "concrete.zip"; offline)
    status = check_archive(id, src, entry["checksum_sha256"])
    member = "Concrete_Data.xls"
    bytes = member_bytes(src.path, member)
    cells = XLSReader.read_first_sheet(bytes)
    nrow = maximum(first, keys(cells))
    ncol = maximum(last, keys(cells)) + 1
    (nrow, ncol) == (1030, 9) || error("$id: expected 1030 data rows and 9 columns, got $nrow, $ncol")
    length(cells) == (nrow + 1) * ncol || error("$id: the sheet has empty or extra cells")
    all(j -> cells[(0, j)] isa String, 0:8) || error("$id: the first row is not a header")
    all(cells[(i, j)] isa Float64 for i in 1:nrow, j in 0:8) || error("$id: a data cell is not numeric")
    header = [strip(cells[(0, j)]) for j in 0:8]
    startswith(header[1], "Cement") && startswith(header[8], "Age") &&
        startswith(header[9], "Concrete compressive strength") || error("$id: unexpected header $header")
    names = [
        "cement", "blast_furnace_slag", "fly_ash", "water", "superplasticizer",
        "coarse_aggregate", "fine_aggregate", "age",
    ]
    X = [cells[(i, j)]::Float64 for i in 1:nrow, j in 0:7]
    y = [cells[(i, 8)]::Float64 for i in 1:nrow]
    ids = collect(1:nrow)
    train, test = random_split(nrow, 206, SEEDS.concrete_split)
    # Duplicated mixtures: identical predictor rows. Flagged, not removed.
    groups = Dict{Vector{Float64}, Vector{Int}}()
    for i in 1:nrow
        push!(get!(groups, X[i, :], Int[]), i)
    end
    dup_groups = [g for g in values(groups) if length(g) > 1]
    testset = Set(test)
    straddle = count(g -> any(in(testset), g) && !all(in(testset), g), dup_groups)
    log = [
        "parsed the first worksheet of $member with benchmark/data/xls.jl (OLE2/BIFF8 reader); " *
            "1030 data rows x 9 numeric columns below one header row; values checked bit for bit against readxl 1.5.0.1 (R 4.6.0) on 2026-11-28",
        "archive SHA-256 $(status)",
        "header renamed to snake_case in source column order: " *
            join(("$(h) -> $(n)" for (h, n) in zip(header[1:8], names)), "; ") *
            "; target '$(header[9])' -> compressive_strength_mpa",
        "no missing values; no row removed; no transformation of predictors or response",
        "$(length(dup_groups)) groups of identical predictor rows ($(sum(length, dup_groups; init = 0)) rows) are kept; " *
            "$(straddle) of these groups have rows on both sides of the split (possible leakage, flagged as the catalogue asks)",
    ]
    return finish(
        id; task = "gaussian_regression", X, y, names,
        target = "compressive_strength_mpa", ids, train, test,
        sources = [source_record(entry, src, member, bytes2hex(sha256(bytes)), UCI_ATTRIBUTION)],
        parser = "Concrete_Data.xls first worksheet", log, n_source_rows = nrow,
        split_rule = "80/20 random split of source rows 1..1030 (worksheet data rows in order): " *
            "u = rand(StableRNG($(SEEDS.concrete_split)), 1030); the 206 rows with the smallest u are the test set; IDs sorted",
        target_mapping = "identity, MPa", missing_policy = "no missing values in the source",
        categorical_policy = "all predictors numeric"
    )
end

function prepare_california(; offline)
    id = "california_canonical"
    entry = catalogue_entry("california_housing")
    src = fetch_source(entry["direct_url"], "houses.zip"; offline)
    status = check_archive(id, src, entry["checksum_sha256"])
    member = "cadata.txt"
    bytes = member_bytes(src.path, member)
    rows = Vector{Vector{Float64}}()
    skipped = 0
    for line in eachline(IOBuffer(bytes))
        fields = split(line)
        values = tryparse.(Float64, fields)
        if length(fields) == 9 && all(!isnothing, values)
            push!(rows, Float64.(values))
        else
            skipped += 1
        end
    end
    n = length(rows)
    n == 20640 || error("$id: expected 20640 data rows, found $n")
    raw = permutedims(reduce(hcat, rows))
    # Source columns: median house value, median income, housing median age,
    # total rooms, total bedrooms, population, households, latitude, longitude.
    value, income, age, rooms, bedrooms, pop, households, lat, lon = eachcol(raw)
    all(>(0), households) || error("$id: a block group has no households")
    names = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup",
        "Latitude", "Longitude",
    ]
    X = hcat(
        income, age, rooms ./ households, bedrooms ./ households, pop,
        pop ./ households, lat, lon
    )
    y = value ./ 100_000
    ids = collect(1:n)
    train, test = random_split(n, 4128, SEEDS.california_split)
    log = [
        "parsed $member: lines with exactly 9 numeric whitespace-separated fields are data rows " *
            "($n rows); $skipped description lines skipped",
        "archive SHA-256 $(status)",
        "features derived row by row as scikit-learn's fetch_california_housing documents them: " *
            "MedInc = median income, HouseAge = housing median age, AveRooms = total rooms / households, " *
            "AveBedrms = total bedrooms / households, Population, AveOccup = population / households, " *
            "Latitude, Longitude; nothing is fitted, so nothing can leak from the test rows",
        "target MedHouseVal = median house value / 100000 (units of 100,000 USD); values are capped at 5.00001 in the source",
        "no missing values; no row removed",
        "spatial correlation: a random row split can leak through neighbouring block groups; " *
            "a spatial-block sensitivity split is not prepared yet",
    ]
    return finish(
        id; task = "gaussian_regression", X, y, names, target = "MedHouseVal", ids,
        train, test,
        sources = [
            source_record(
                entry, src, member, bytes2hex(sha256(bytes)),
                "Pace, R. K. and Barry, R. (1997), Sparse spatial autoregressions, Statistics and Probability Letters 33, 291-297; StatLib archive"
            ),
        ],
        parser = "cadata.txt whitespace-separated rows", log, n_source_rows = n,
        split_rule = "80/20 random split of source rows 1..20640 (data rows of cadata.txt in order): " *
            "u = rand(StableRNG($(SEEDS.california_split)), 20640); the 4128 rows with the smallest u are the test set; IDs sorted",
        target_mapping = "median house value / 100000", missing_policy = "no missing values in the source",
        categorical_policy = "all predictors numeric"
    )
end

function prepare_year(; offline)
    id = "yearprediction_scale"
    entry = catalogue_entry("yearpredictionmsd")
    src = fetch_source(entry["direct_url"], "yearpredictionmsd.zip"; offline)
    if !isempty(entry["checksum_sha256"])
        check_archive(id, src, entry["checksum_sha256"])
    end
    src.sha256 == YEAR_PINNED.archive_sha256 || throw(
        SourceMismatch(
            "$id: archive SHA-256 $(src.sha256) differs from the value pinned in prepare.jl " *
                "($(YEAR_PINNED.archive_sha256), measured 2026-11-28). Preparation stopped."
        )
    )
    src.bytes == YEAR_PINNED.archive_bytes || error("$id: archive size $(src.bytes) differs from the pinned size")
    member = YEAR_PINNED.member
    bytes = member_bytes(src.path, member)
    length(bytes) == YEAR_PINNED.member_bytes || error("$id: member size $(length(bytes)) differs")
    member_sha = bytes2hex(sha256(bytes))
    n = YEAR_PINNED.rows
    raw = Matrix{Float64}(undef, n, YEAR_PINNED.width)
    r = 0
    widths = Dict{Int, Int}()
    for line in eachline(IOBuffer(bytes))
        isempty(line) && error("$id: empty line after row $r")
        fields = split(line, ',')
        widths[length(fields)] = get(widths, length(fields), 0) + 1
        length(fields) == YEAR_PINNED.width || continue
        r += 1
        r <= n || error("$id: more than $n rows")
        for (j, f) in enumerate(fields)
            raw[r, j] = parse(Float64, f)
        end
    end
    widths == Dict(YEAR_PINNED.width => n) ||
        error("$id: row widths $(widths) are not $n rows of $(YEAR_PINNED.width) fields")
    y = raw[:, 1]
    all(v -> isinteger(v) && 1900 <= v <= 2020, y) || error("$id: the first column is not a year")
    X = raw[:, 2:end]
    names = vcat(["timbre_avg_$(j)" for j in 1:12], ["timbre_cov_$(j)" for j in 1:78])
    ids = collect(1:n)
    train, test = collect(1:463_715), collect(463_716:n)
    log = [
        "parsed $member: comma-separated; every one of the $n rows has exactly 91 fields " *
            "(checked for all rows); column 1 is the release year, columns 2-91 the 90 audio features in source order",
        "archive SHA-256 $(src.sha256) and size $(src.bytes) bytes match the values pinned in benchmark/data/prepare.jl " *
            "(the catalogue records no digest); member SHA-256 $member_sha, $(length(bytes)) bytes",
        "feature names follow the source description: 12 timbre averages, then 78 timbre covariances",
        "no missing values; no row removed; no transformation",
        "the source split is preserved: first 463,715 rows train, last 51,630 rows test (no artist appears in both, per the source)",
    ]
    return finish(
        id; task = "gaussian_regression", X, y, names, target = "year", ids, train, test,
        sources = [
            source_record(
                entry, src, member, member_sha,
                "Bertin-Mahieux, T., Ellis, D. P. W., Whitman, B. and Lamere, P. (2011), The Million Song Dataset; " * UCI_ATTRIBUTION
            ),
        ],
        parser = "YearPredictionMSD.txt comma-separated rows", log, n_source_rows = n,
        split_rule = "the source's own split: source rows 1..463715 train, 463716..515345 test",
        target_mapping = "identity, calendar year", missing_policy = "no missing values in the source",
        categorical_policy = "all predictors numeric"
    )
end

const ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country", "income",
]
const ADULT_NUMERIC = [
    "age", "fnlwgt", "education_num", "capital_gain", "capital_loss",
    "hours_per_week",
]

function prepare_adult(; offline)
    id = "adult_probit_extension"
    entry = catalogue_entry("uci_adult")
    src = fetch_source(entry["direct_url"], "adult.zip"; offline)
    status = check_archive(id, src, entry["checksum_sha256"])
    data_bytes = member_bytes(src.path, "adult.data")
    test_bytes = member_bytes(src.path, "adult.test")
    function parse_rows(bytes, is_test)
        rows = Vector{Vector{String}}()
        marker = 0
        for (k, line) in enumerate(eachline(IOBuffer(bytes)))
            s = strip(line)
            isempty(s) && continue
            if is_test && k == 1 && startswith(s, "|1x3")
                marker += 1
                continue
            end
            fields = String.(strip.(split(s, ',')))
            length(fields) == 15 || error("$id: a row has $(length(fields)) fields")
            is_test && (fields[15] = rstrip(fields[15], '.'))
            push!(rows, fields)
        end
        return rows, marker
    end
    tr, _ = parse_rows(data_bytes, false)
    te, marker = parse_rows(test_bytes, true)
    (length(tr), length(te), marker) == (32561, 16281, 1) ||
        error("$id: expected 32561 + 16281 rows and one test marker, got $(length(tr)), $(length(te)), $marker")
    labels = Set(r[15] for r in vcat(tr, te))
    labels == Set(["<=50K", ">50K"]) || error("$id: unexpected labels $labels")
    categorical = [c for c in ADULT_COLUMNS[1:14] if !(c in ADULT_NUMERIC)]
    # Train-fitted category maps; '?' becomes the explicit category "missing".
    level(v) = v == "?" ? "missing" : v
    maps = Dict(
        c => sort!(unique(level(r[findfirst(==(c), ADULT_COLUMNS)]) for r in tr))
            for c in categorical
    )
    names = String[]
    for c in ADULT_COLUMNS[1:14]
        c in ADULT_NUMERIC ? push!(names, c) : append!(names, ["$(c)=$(l)" for l in maps[c]])
    end
    unseen = Dict{String, Int}()
    function encode(r)
        x = Float64[]
        for (j, c) in enumerate(ADULT_COLUMNS[1:14])
            if c in ADULT_NUMERIC
                push!(x, parse(Float64, r[j]))
            else
                l = level(r[j])
                hit = findfirst(==(l), maps[c])
                hit === nothing && (unseen["$c=$l"] = get(unseen, "$c=$l", 0) + 1)
                append!(x, [k == hit ? 1.0 : 0.0 for k in eachindex(maps[c])])
            end
        end
        return x
    end
    rows = vcat(tr, te)
    X = permutedims(reduce(hcat, encode.(rows)))
    y = [r[15] == ">50K" ? 1 : 0 for r in rows]
    ids = collect(1:length(rows))
    train, test = collect(1:32561), collect(32562:length(rows))
    missing_counts = Dict(c => count(r -> r[findfirst(==(c), ADULT_COLUMNS)] == "?", tr) for c in categorical)
    log = [
        "parsed adult.data and adult.test: comma-separated, fields stripped of spaces, blank lines skipped; " *
            "removed the first line of adult.test ('|1x3 Cross validator'); stripped the trailing period of test labels",
        "archive SHA-256 $(status)",
        "rows: 32561 train (adult.data) and 16281 test (adult.test); source row IDs number adult.data rows 1..32561 then adult.test rows 32562..48842",
        "target: income '>50K' -> 1, '<=50K' -> 0 (probit extension workload, not a Gaussian target)",
        "numeric predictors kept as they are: " * join(ADULT_NUMERIC, ", "),
        "fnlwgt (the census sampling weight) is kept as an ordinary numeric predictor, as the source presents it; it is not used as an observation weight",
        "categorical predictors one-hot encoded with categories fitted on the training rows only (sorted); raw '?' is the explicit training-fitted category 'missing'. " *
            "Training '?' counts: " * join(("$c $(missing_counts[c])" for c in categorical if missing_counts[c] > 0), ", "),
        isempty(unseen) ? "no test category is absent from the training rows" :
            "test categories absent from the training rows are encoded as all zeros for that variable: " *
            join(("$k ($v rows)" for (k, v) in sort(collect(unseen))), ", "),
    ]
    return finish(
        id; task = "probit_classification", X, y, names, target = "income_gt_50k", ids,
        train, test,
        sources = [
            source_record(entry, src, "adult.data", bytes2hex(sha256(data_bytes)), UCI_ATTRIBUTION),
            source_record(entry, src, "adult.test", bytes2hex(sha256(test_bytes)), UCI_ATTRIBUTION),
        ],
        parser = "adult.data and adult.test", log, n_source_rows = length(rows),
        split_rule = "the source's own split: adult.data train, adult.test test; no repartition",
        target_mapping = "'>50K' -> 1, '<=50K' -> 0", dtype_y = "int64",
        missing_policy = "raw '?' in workclass, occupation and native_country is a training-fitted explicit category 'missing'",
        categorical_policy = "one-hot with training-fitted categories; unseen test categories all zeros",
        transform = [
            "kind" => "affine", "offset" => 0.0, "scale" => 1.0, "fit_on" => "training_only",
            "constant_response_policy" => "binary response: no Gaussian response scaling (probit with unit latent variance)",
        ]
    )
end

# ─── Synthetic datasets ──────────────────────────────────────────────────────

friedman1(x) = 10sin(pi * x[1] * x[2]) + 20(x[3] - 0.5)^2 + 10x[4] + 5x[5]

"""
Friedman 1 with p = 10, x ~ U(0,1)^10 and noise N(0, sd^2), from one
StableRNG stream: first the (n + ntest) x 10 predictors row by row, then
the n + ntest noise draws. Rows 1..n train, n+1..n+ntest test.
"""
function prepare_friedman(id, n, ntest, seed; commit)
    rng = StableRNG(seed)
    N = n + ntest
    X = Matrix{Float64}(undef, N, 10)
    for i in 1:N, j in 1:10
        X[i, j] = rand(rng)
    end
    noise = randn(rng, N)
    f = [friedman1(view(X, i, :)) for i in 1:N]
    y = f .+ noise
    names = ["x$(j)" for j in 1:10]
    dir = commit ? joinpath(SYNTHETIC, id) : joinpath(PREPARED, id)
    write_tsv(joinpath(dir, "truth.tsv"), ["row", "f", "noise"], hcat(Float64.(1:N), f, noise))
    log = [
        "generated by benchmark/data/prepare.jl: StableRNG($seed); X[i, j] = rand(rng) for i in 1:$N, j in 1:10 (row by row), then noise = randn(rng, $N)",
        "y = 10 sin(pi x1 x2) + 20 (x3 - 0.5)^2 + 10 x4 + 5 x5 + noise, noise standard deviation 1; x6..x10 are inactive",
        "truth.tsv holds the noiseless mean function f and the noise of every row (rows numbered as the source row IDs)",
        commit ? "matrices committed under benchmark/data/synthetic/$id" :
            "matrices kept in the git-ignored cache and regenerated by this script; their digests are in this manifest",
    ]
    return finish(
        id; task = "synthetic_gaussian_correctness", X, y, names, target = "y",
        ids = collect(1:N), train = collect(1:n), test = collect((n + 1):N), sources = Any[],
        parser = "generated (Friedman 1)", log, n_source_rows = N,
        split_rule = "generated rows 1..$n train, $(n + 1)..$N test",
        target_mapping = "identity", missing_policy = "no missing values",
        categorical_policy = "all predictors numeric", prepared_dir = dir
    )
end

"""
The p >> n edge set: n = 24 train and 24 test rows, p = 200, x ~ U(0,1),
y = 10 x1 + 5 [x2 > 0.5] + 3 sin(2 pi x3) + noise with standard deviation
0.5; columns 4..200 are inactive.
"""
function prepare_p_gt_n(; commit = true)
    id = "p_gt_n"
    seed = SEEDS.p_gt_n
    rng = StableRNG(seed)
    N, p, n = 48, 200, 24
    X = Matrix{Float64}(undef, N, p)
    for i in 1:N, j in 1:p
        X[i, j] = rand(rng)
    end
    noise = 0.5 .* randn(rng, N)
    f = [10X[i, 1] + 5 * (X[i, 2] > 0.5) + 3sin(2pi * X[i, 3]) for i in 1:N]
    y = f .+ noise
    names = ["x$(j)" for j in 1:p]
    dir = joinpath(SYNTHETIC, id)
    write_tsv(joinpath(dir, "truth.tsv"), ["row", "f", "noise"], hcat(Float64.(1:N), f, noise))
    log = [
        "generated by benchmark/data/prepare.jl: StableRNG($seed); X[i, j] = rand(rng) for i in 1:$N, j in 1:$p (row by row), then noise = 0.5 * randn(rng, $N)",
        "y = 10 x1 + 5 [x2 > 0.5] + 3 sin(2 pi x3) + noise; columns x4..x200 are inactive",
        "truth.tsv holds f and the noise of every row; matrices committed under benchmark/data/synthetic/p_gt_n",
    ]
    return finish(
        id; task = "synthetic_gaussian_correctness", X, y, names, target = "y",
        ids = collect(1:N), train = collect(1:n), test = collect((n + 1):N), sources = Any[],
        parser = "generated (p >> n edge set)", log, n_source_rows = N,
        split_rule = "generated rows 1..24 train, 25..48 test",
        target_mapping = "identity", missing_policy = "no missing values",
        categorical_policy = "all predictors numeric", prepared_dir = dir
    )
end

# ─── Main ────────────────────────────────────────────────────────────────────

const TASKS = [
    "friedman1_n1000" => (; offline) -> prepare_friedman(
        "friedman1_n1000", 1000, 250,
        SEEDS.friedman1_n1000; commit = true
    ),
    "friedman1_n10000" => (; offline) -> prepare_friedman(
        "friedman1_n10000", 10_000, 2500,
        SEEDS.friedman1_n10000; commit = false
    ),
    "p_gt_n" => (; offline) -> prepare_p_gt_n(),
    "concrete_canonical" => prepare_concrete,
    "california_canonical" => prepare_california,
    "adult_probit_extension" => prepare_adult,
    "yearprediction_scale" => prepare_year,
]

function main(args)
    only = nothing
    offline = false
    i = 1
    while i <= length(args)
        if args[i] == "--only"
            only = split(args[i + 1], ',')
            i += 1
        elseif args[i] == "--offline"
            offline = true
        else
            error("unknown argument $(args[i])")
        end
        i += 1
    end
    failures = String[]
    for (id, task) in TASKS
        only === nothing || id in only || continue
        try
            task(; offline)
        catch err
            err isa InterruptException && rethrow()
            msg = sprint(showerror, err)
            @error "preparation failed" id msg
            push!(failures, "$id: $msg")
        end
    end
    return isempty(failures) || (println(stderr, join(failures, "\n")); exit(1))
end

abspath(PROGRAM_FILE) == abspath(@__FILE__()) && main(ARGS)
