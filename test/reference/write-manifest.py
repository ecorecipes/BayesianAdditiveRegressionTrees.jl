#!/usr/bin/env python3
"""Write manifest.json for the BART reference environment.

Run by setup.sh after every engine layer, with the environment's own Python:

    .env/venv/bin/python write-manifest.py --output .env/manifest.json \
        --reference-dir .env

It records the machine (in CI, the runner label and its ImageVersion), the operating
system, compilers, BLAS, R/Python/Java/Julia versions, the floating-point
contraction settings, every engine component's requested and installed
version, and the SHA-256 of each downloaded archive. It exits non-zero if a
required component is missing, an installed version differs from the
requested one, the platform is not linux/x86_64, or R, Python or Julia
differ from pins.env. `--lenient` turns those errors into recorded problems;
it exists for smoke tests on other machines and its output is not a reference
manifest.

The SHA-256 of this file's output identifies the environment: every parity
fixture set records it, and fixtures are regenerated when it changes.

Standard library only. The engines are queried for their version metadata and
nothing else; no engine source is read.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SCHEMA_VERSION = 2

# One row per installable component. `engine_id` is the id column of
# lab/reviews/bart-review/implementation-comparison.csv. `required` components
# must be installed at the requested version for the manifest to be written.
COMPONENTS = [
    # component,        engine_id,     language, package,          requested, kind,     required
    ("bart-r",           "bart-r",      "R",      "BART",            "2.9.10",  "cran",   True),
    ("dbarts",           "dbarts",      "R",      "dbarts",          "0.9-34",  "cran",   True),
    ("bayestree",        "bayestree",   "R",      "BayesTree",       "0.3-1.5", "cran",   True),
    ("softbart",         "softbart",    "R",      "SoftBart",        "1.0.3",   "cran",   False),
    ("bcf",              "bcf",         "R",      "bcf",             "2.0.2",   "cran",   True),
    ("flexbart",         "flexbart",    "R",      "flexBART",        "2.0.6",   "cran",   False),
    ("stochtree-r",      "stochtree",   "R",      "stochtree",       "0.4.5",   "cran",   True),
    ("stochtree-py",     "stochtree",   "Python", "stochtree",       "0.4.5",   "pypi",   True),
    ("pymc-bart",        "pymc-bart",   "Python", "pymc-bart",       "0.13.1",  "pypi",   True),
    ("pymc-bart-bartrs", "pymc-bart",   "Python", "bartrs",          "0.4.0",   "pypi",   True),
    ("bartz",            "bartz",       "Python", "bartz",           "0.14.0",  "pypi",   True),
    ("bartmachine",      "bartmachine", "R",      "bartMachine",     "1.4.2",   "cran",   False),
    ("bartmachine-jars", "bartmachine", "R",      "bartMachineJARs", "1.2.2",   "cran",   False),
    ("bartbma",          "bartbma",     "R",      "bartBMA",         "1.0",     "cran",   False),
    ("bartpy",           "bartpy",      "Python", "bartpy",          "0.0.2",   "pypi",   False),
    ("xbart-r",          "xbart",       "R",      "XBART",           "1.1",     "github", False),
    ("xbart-py",         "xbart",       "Python", "xbart",           None,      "pypi",   False),
    ("bart-jl",          "bart-jl",     "Julia",  "BART",            "0.1.0",   "github", False),
]

WHEEL_NOTE = ("prebuilt wheel: floating-point contraction was set by the "
              "upstream wheel build and is not controlled by this environment")

# Python components are looked up in the running interpreter, so that is only
# meaningful inside the environment's virtual environment. Outside one (a
# lenient run on a machine where the lock cannot be installed) nothing about
# the machine's own Python packages is recorded.
IN_VENV = sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def first_line(cmd, stderr=False):
    """First non-empty output line of a command, or None if it cannot run."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    text = done.stderr if stderr and not done.stdout.strip() else done.stdout
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return None


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def os_info():
    fields = {}
    for line in (read_text("/etc/os-release") or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key] = value.strip().strip('"')
    return {
        "id": fields.get("ID"),
        "version_id": fields.get("VERSION_ID"),
        "pretty_name": fields.get("PRETTY_NAME") or platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "libc": " ".join(part for part in platform.libc_ver() if part) or None,
    }


R_PROBE = r"""
kv <- function(k, v) cat(k, "\t", paste(v, collapse = " "), "\n", sep = "")
kv("version", R.version.string)
kv("platform", R.version$platform)
kv("home", R.home())
kv("repos", getOption("repos"))
kv("lib_paths", paste(.libPaths(), collapse = " : "))
kv("blas", tryCatch(extSoftVersion()[["BLAS"]], error = function(e) ""))
kv("lapack", tryCatch(La_library(), error = function(e) ""))
kv("lapack_version", tryCatch(La_version(), error = function(e) ""))
ip <- installed.packages(fields = "License")
for (i in seq_len(nrow(ip))) kv(paste0("pkg:", ip[i, "Package"]), ip[i, "Version"])
"""


def r_info():
    if shutil.which("Rscript") is None:
        return None, {}
    done = subprocess.run(["Rscript", "--vanilla", "-e", R_PROBE],
                          capture_output=True, text=True, timeout=300)
    values, packages = {}, {}
    for line in done.stdout.splitlines():
        key, sep, value = line.partition("\t")
        if not sep:
            continue
        if key.startswith("pkg:"):
            packages[key[4:]] = value.strip()
        else:
            values[key] = value.strip() or None
    flags = {var: first_line(["R", "CMD", "config", var])
             for var in ("CC", "CXX", "FC", "CFLAGS", "CXXFLAGS", "CXX17FLAGS", "FFLAGS")}
    home = values.get("home") or ""
    info = {
        "version": values.get("version"),
        "platform": values.get("platform"),
        "repos": values.get("repos"),
        "snapshot_date": os.environ.get("REFERENCE_R_SNAPSHOT_DATE"),
        "snapshot_bin": os.environ.get("REFERENCE_R_SNAPSHOT_BIN"),
        "pinned_version": os.environ.get("REFERENCE_R_VERSION"),
        "cmd_config": flags,
        "makevars_user": read_text(os.environ["R_MAKEVARS_USER"])
        if os.environ.get("R_MAKEVARS_USER") else None,
        "lib_paths": values.get("lib_paths"),
        "makevars_site": read_text(Path(home) / "etc" / "Makevars.site") if home else None,
    }
    blas = {"r_blas": values.get("blas"), "r_lapack": values.get("lapack"),
            "r_lapack_version": values.get("lapack_version")}
    return (info, blas), packages


def numpy_blas():
    if not IN_VENV:
        return {"note": "not run from the environment's virtual environment"}
    try:
        import numpy
        config = numpy.show_config(mode="dicts")
        deps = config.get("Build Dependencies", {})
        return {name: {k: str(v) for k, v in deps.get(name, {}).items()
                       if k in ("name", "version", "openblas configuration")}
                for name in ("blas", "lapack")}
    except Exception as err:  # numpy absent or an older API
        return {"error": f"{type(err).__name__}: {err}"}


def dist_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def dist_licence(name):
    try:
        meta = metadata.metadata(name)
    except metadata.PackageNotFoundError:
        return None
    value = meta.get("License-Expression") or meta.get("License")
    if not value or value.strip().upper() == "UNKNOWN":
        return None
    return value.strip().splitlines()[0][:120]


def pip_reports(ref_dir):
    """Map normalised distribution name -> download record, later reports win."""
    found = {}
    for path in sorted(ref_dir.glob("pip-report*.json"), key=lambda p: (len(p.name), p.name)):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in report.get("install", []):
            name = re.sub(r"[-_.]+", "-", item["metadata"]["name"]).lower()
            info = item.get("download_info", {})
            url = info.get("url")
            found[name] = {
                "url": url,
                "sha256": info.get("archive_info", {}).get("hashes", {}).get("sha256"),
                "is_wheel": bool(url) and url.endswith(".whl"),
                "version": item["metadata"].get("version"),
            }
    return found


def julia_package(project_dir, package):
    """Version and tree hash of a package in a Julia Manifest.toml, if present."""
    try:
        text = (project_dir / "Manifest.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        import tomllib
        entries = tomllib.loads(text).get("deps", {}).get(package, [])
        entry = entries[0] if entries else None
    except ImportError:
        # Python older than 3.11 (a lenient run outside the environment's own
        # Python). Read the one [[deps.<package>]] table by hand: its values
        # are plain quoted strings.
        entry = None
        match = re.search(r'^\[\[deps\.%s\]\]\n(.*?)(?=^\[\[|\Z)' % re.escape(package),
                          text, re.MULTILINE | re.DOTALL)
        if match:
            entry = dict(re.findall(r'^([A-Za-z0-9_-]+) = "([^"]*)"$', match.group(1),
                                    re.MULTILINE))
    except ValueError:
        return None
    if not entry:
        return None
    return {"version": entry.get("version"), "tree": entry.get("git-tree-sha1"),
            "rev": entry.get("repo-rev"), "url": entry.get("repo-url")}


def component_record(row, ref_dir, r_packages, reports):
    component, engine_id, language, package, requested, kind, required = row
    record = {
        "component": component, "engine_id": engine_id, "language": language,
        "package": package, "required": required,
        "requested_version": requested, "installed_version": None,
        "status": "not_requested",
        "source": {"kind": kind, "url": None, "sha256": None, "sha256_verified": False},
        "build": {"from_source": None, "fp_contract_off": None, "compile_lines": None,
                  "compile_lines_missing_flag": None,
                  "compile_lines_with_risky_flags": None, "note": None},
        "licence_declared": None, "error": None,
    }
    status_file = read_text(ref_dir / "status" / component)

    if language == "R":
        saved = {}
        path = ref_dir / "engines.d" / f"{component}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
        record["installed_version"] = r_packages.get(package)
        record["source"].update(url=saved.get("url"), sha256=saved.get("sha256"),
                                sha256_verified=bool(saved.get("sha256_verified")))
        record["licence_declared"] = saved.get("licence_declared")
        record["error"] = saved.get("error")
        for key in ("compile_lines", "compile_lines_missing_flag",
                    "compile_lines_with_risky_flags", "fp_contract_off"):
            record["build"][key] = saved.get(key)
        if saved:
            record["build"]["from_source"] = True
            record["status"] = saved.get("status", "failed")
        if saved.get("commit"):
            record["source"]["commit"] = saved["commit"]
        if record["status"] == "installed" and not record["installed_version"]:
            record["status"], record["error"] = "failed", "recorded as installed but R does not list it"

    elif language == "Python":
        if component == "xbart-py":
            record["requested_version"] = requested = os.environ.get("REFERENCE_XBART_PY_VERSION")
        name = re.sub(r"[-_.]+", "-", package).lower()
        record["installed_version"] = dist_version(package) if IN_VENV else None
        record["licence_declared"] = dist_licence(package) if IN_VENV else None
        download = reports.get(name) if record["installed_version"] else None
        if download:
            # --require-hashes made pip verify this hash before installing.
            record["source"].update(url=download["url"], sha256=download["sha256"],
                                    sha256_verified=download["sha256"] is not None)
            record["build"]["from_source"] = not download["is_wheel"]
            if download["is_wheel"]:
                record["build"]["note"] = WHEEL_NOTE
            else:
                record["build"]["note"] = ("built from sdist with CFLAGS/CXXFLAGS "
                                           "containing -ffp-contract=off; compile "
                                           "lines not audited")
        if record["installed_version"]:
            record["status"] = "installed"
        elif status_file and status_file.strip() == "failed":
            record["status"] = "failed"
            record["error"] = f"see logs/{component}.log"

    elif language == "Julia":
        found = julia_package(ref_dir / "julia" / component, package)
        if found:
            record["installed_version"] = found["version"]
            record["status"] = "installed"
            record["source"].update(url=found["url"], commit=found["rev"], tree=found["tree"])
            record["build"]["from_source"] = True
            record["build"]["note"] = "Julia package; compiled by Julia, which does not contract unless asked"
        elif status_file and status_file.strip() == "failed":
            record["status"], record["error"] = "failed", f"see logs/{component}.log"
        elif status_file:
            record["status"] = "failed"
            record["error"] = (f"setup recorded an install ({status_file.strip()}) but "
                               f"{package} is not in the project's Manifest.toml")

    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-dir", default=os.environ.get("REFERENCE_DIR"),
                        help="the environment directory setup.sh installed into")
    parser.add_argument("--lenient", action="store_true",
                        help="record problems instead of failing (smoke tests only)")
    args = parser.parse_args()
    if not args.reference_dir:
        parser.error("--reference-dir or REFERENCE_DIR is required")
    ref_dir = Path(args.reference_dir)

    r_result, r_packages = r_info()
    r_section, blas = r_result if r_result else (None, {})
    blas = dict(blas, numpy=numpy_blas())
    reports = pip_reports(ref_dir)
    engines = [component_record(row, ref_dir, r_packages, reports) for row in COMPONENTS]

    downloads = []
    for path in sorted((ref_dir / "downloads").glob("*")) if (ref_dir / "downloads").is_dir() else []:
        if path.is_file():
            downloads.append({"file": path.name, "url": None, "bytes": path.stat().st_size,
                              "sha256": sha256_file(path), "hashed_by": "write-manifest"})
    r_urls = {Path(e["source"]["url"]).name: e["source"]["url"]
              for e in engines if e["language"] == "R" and e["source"]["url"]}
    for item in downloads:
        item["url"] = next(
            (e["source"]["url"] for e in engines
             if e["source"]["sha256"] == item["sha256"]), None) or r_urls.get(item["file"])
    for name, download in sorted(reports.items()):
        if download["url"] and download["sha256"]:
            downloads.append({"file": download["url"].rsplit("/", 1)[-1], "url": download["url"],
                              "bytes": None, "sha256": download["sha256"], "hashed_by": "pip"})

    julia_cmd = (os.environ.get("REFERENCE_JULIA") or "julia").split()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lenient": args.lenient,
        "environment": {
            "kind": "direct-install",
            "platform": f"{platform.system().lower()}/{platform.machine()}",
            # In CI: the runner label of the job, and the ImageOS/ImageVersion
            # GitHub reports for the hosted runner. The toolchain can change
            # under one label; the version shows when it did.
            "runner": os.environ.get("REFERENCE_RUNNER") or None,
            "runner_image_os": os.environ.get("ImageOS") or None,
            "runner_image_version": os.environ.get("ImageVersion") or None,
            "pins_sha256": os.environ.get("REFERENCE_PINS_SHA256") or None,
            "python_lock_sha256": os.environ.get("REFERENCE_LOCK_SHA256") or None,
            "r_installer_sha256": os.environ.get("REFERENCE_INSTALLER_SHA256") or None,
        },
        "os": os_info(),
        "compilers": {
            "gcc": first_line(["gcc", "--version"]),
            "gxx": first_line(["g++", "--version"]),
            "gfortran": first_line(["gfortran", "--version"]),
            "make": first_line(["make", "--version"]),
            "cmake": first_line(["cmake", "--version"]),
            "ld": first_line(["ld", "--version"]),
        },
        "blas": blas,
        "fp_contraction": {
            "flag": "-ffp-contract=off",
            "makevars_file": os.environ.get("R_MAKEVARS_USER") or None,
            "note": ("R source builds get the flag from the R_MAKEVARS_USER file and are "
                     "audited per engine in engines[].build; Python source builds get it "
                     "from CFLAGS/CXXFLAGS/FFLAGS set for that build only; prebuilt wheels "
                     "are not controlled"),
        },
        "r": r_section,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "pinned_version": os.environ.get("REFERENCE_PYTHON_VERSION") or None,
            "in_virtual_environment": IN_VENV,
            "packages": sorted(
                ({"name": d.metadata["Name"], "version": d.version}
                 for d in metadata.distributions() if d.metadata["Name"]),
                key=lambda p: p["name"].lower()) if IN_VENV else [],
        },
        "java": {"version": first_line(["java", "-version"], stderr=True)},
        "julia": {"version": first_line(julia_cmd + ["--version"]),
                  "pinned_version": os.environ.get("REFERENCE_JULIA_VERSION") or None},
        "engines": engines,
        "downloads": downloads,
    }

    problems = []
    for engine in engines:
        wanted, got = engine["requested_version"], engine["installed_version"]
        if engine["status"] == "installed" and wanted and got != wanted:
            problems.append(f"{engine['component']}: installed {got}, requested {wanted}")
        if engine["required"] and engine["status"] != "installed":
            problems.append(f"{engine['component']}: required but status is {engine['status']}")
    if manifest["environment"]["platform"] != "linux/x86_64":
        problems.append(f"platform is {manifest['environment']['platform']}, not linux/x86_64")
    r_pin = os.environ.get("REFERENCE_R_VERSION")
    r_found = (manifest["r"] or {}).get("version") or ""
    if not r_pin:
        problems.append("REFERENCE_R_VERSION is not set; run this through setup.sh")
    elif f"R version {r_pin} " not in r_found:
        problems.append(f"R is '{r_found}', pinned {r_pin}")
    python_pin = os.environ.get("REFERENCE_PYTHON_VERSION")
    if not python_pin:
        problems.append("REFERENCE_PYTHON_VERSION is not set; run this through setup.sh")
    elif platform.python_version() != python_pin or not IN_VENV:
        problems.append(f"Python is {platform.python_version()} "
                        f"({'virtual environment' if IN_VENV else 'not the virtual environment'}), "
                        f"pinned {python_pin} in the environment's venv")
    julia_pin = os.environ.get("REFERENCE_JULIA_VERSION")
    julia_found = manifest["julia"]["version"] or ""
    if julia_pin and julia_found != f"julia version {julia_pin}":
        problems.append(f"Julia is '{julia_found}', pinned {julia_pin}")
    manifest["problems"] = problems

    if problems and not args.lenient:
        for problem in problems:
            print(f"manifest error: {problem}", file=sys.stderr)
        return 1
    Path(args.output).write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n",
                                 encoding="utf-8")
    print(f"wrote {args.output}: "
          f"{sum(e['status'] == 'installed' for e in engines)} of {len(engines)} components installed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
