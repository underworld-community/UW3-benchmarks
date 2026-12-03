"""Check new benchmark directories against the pull request's base tree."""

import argparse
from collections import Counter
from pathlib import Path, PurePosixPath
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


CASE_NAME = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
PYTHON_NAME = re.compile(r"[a-z_][a-z0-9_]*\.py")
SERIAL_NAME = re.compile(r"test_[0-9]{4}_[a-z0-9]+(?:_[a-z0-9]+)*\.py")
PARALLEL_NAME = re.compile(r"ptest_[0-9]{4}_[a-z0-9]+(?:_[a-z0-9]+)*\.py")
OUTPUT_README = PurePosixPath("output/README.md")
HDF5_SUFFIXES = {".h5", ".hdf5"}


def git_fields(*args):
    output = subprocess.check_output(["git", *args])
    return output.decode(errors="surrogateescape").split("\0")[:-1]


def case_files(revision):
    """Return all tracked paths per case, including non-regular files."""
    cases = {}
    for entry in git_fields("ls-tree", "-rz", revision, "--", "benchmarks"):
        metadata, path = entry.split("\t", 1)
        parts = PurePosixPath(path).parts
        if len(parts) > 2:
            cases.setdefault(parts[1], {})[PurePosixPath(*parts[2:])] = metadata.split()[0]
    return cases


def inspect_changes(base):
    before = case_files(base)
    after = case_files("HEAD")
    new = {name: after[name] for name in sorted(after.keys() - before.keys())}
    removed = before.keys() - after.keys()
    rename_sources = {name: set() for name in new}
    hdf5_paths = []
    changes = iter(git_fields("diff", "--name-status", "-z", "--find-renames", "--no-ext-diff", base, "HEAD", "--"))
    for status in changes:
        path = PurePosixPath(next(changes))
        if status.startswith("R"):
            destination = PurePosixPath(next(changes))
            if (path.parts[0] == destination.parts[0] == "benchmarks"
                    and len(path.parts) > 2 and len(destination.parts) > 2):
                old_name, new_name = path.parts[1], destination.parts[1]
                if old_name in removed and new_name in new:
                    rename_sources[new_name].add(old_name)
            path = destination
        if not status.startswith("D") and path.suffix.lower() in HDF5_SUFFIXES:
            hdf5_paths.append(path)
    return new, rename_sources, sorted(hdf5_paths)


def inspect_case(root, files):
    regular_files = {path for path, mode in files.items() if mode in {"100644", "100755"}}
    errors = []

    def has_readme(path):
        readme = PurePosixPath(path)
        return readme in regular_files and bool((root / readme).read_bytes().strip())

    def scripts_in(directory):
        return any(
            path.parts[0] == directory and len(path.parts) > 1
            and path.suffix == ".py" and path.name != "__init__.py"
            for path in regular_files
        )

    if not CASE_NAME.fullmatch(root.name):
        errors.append("Use lowercase letters, numbers, and underscores in the benchmark directory name.")

    directories = {parent for path in files for parent in path.parents if parent.parts}
    for directory in sorted(directories):
        if not CASE_NAME.fullmatch(directory.name):
            errors.append(f"Use underscore naming for directory {directory}/.")
    for path in sorted(files):
        if path.suffix.lower() == ".py" and not PYTHON_NAME.fullmatch(path.name):
            errors.append(f"Use lowercase underscore naming for Python file {path}.")
        if path.parts[0] == "output" and path != OUTPUT_README and path.suffix.lower() not in HDF5_SUFFIXES:
            errors.append(f"Remove tracked {path}. Keep generated outputs local.")

    if not has_readme("README.md"):
        errors.append("Missing a nonempty README.md.")
    if not scripts_in("benchmark_scripts"):
        errors.append("Missing a Python benchmark runner in benchmark_scripts/.")
    inputs_readme = PurePosixPath("model_inputs/README.md")
    if not has_readme(inputs_readme) and not any(
        path.parts[0] == "model_inputs" and len(path.parts) > 1 and path != inputs_readme
        for path in regular_files
    ):
        errors.append("Missing model_inputs/ input files or a nonempty model_inputs/README.md.")
    if not has_readme("postprocessing/README.md") and not scripts_in("postprocessing"):
        errors.append("Missing a plotting script or a nonempty postprocessing/README.md.")
    if not has_readme(OUTPUT_README):
        errors.append("Missing a nonempty output/README.md.")

    def named_tests(directory, pattern, example):
        matches = []
        for path in sorted(regular_files):
            if path.parent == directory and path.suffix == ".py" and path.name.startswith(("test_", "ptest_")):
                if pattern.fullmatch(path.name):
                    matches.append(path)
                else:
                    errors.append(f"Rename {path} to match {example}.")
        return matches

    serial = named_tests(PurePosixPath("tests/serial"), SERIAL_NAME, "test_NNNN_description.py")
    parallel = named_tests(PurePosixPath("tests/parallel"), PARALLEL_NAME, "ptest_NNNN_description.py")
    if not serial:
        errors.append("Missing tests/serial/test_NNNN_description.py. Add at least one serial pytest.")
    if not parallel and not has_readme("tests/parallel/README.md"):
        errors.append("Missing tests/parallel/ptest_NNNN_description.py or a nonempty tests/parallel/README.md.")
    return errors, {"Serial": serial, "MPI": parallel}


def run_pytest(root, files, pytest_command):
    with TemporaryDirectory() as temporary:
        report = Path(temporary) / "pytest.xml"
        command = [*pytest_command, "-q", "-ra", "--tb=short", f"--junitxml={report}"]
        print(f"Running pytest for {root} ({files[0].parent.name})", flush=True)
        try:
            result = subprocess.run([*command, *(str(root / path) for path in files)], timeout=240)
        except subprocess.TimeoutExpired:
            return "pytest timed out after four minutes. See the test log.", False
        except OSError as error:
            return f"Could not start pytest ({error}).", False
        try:
            tests = ET.parse(report).iter("testcase")
            counts = Counter(
                next((kind for kind in ("error", "failure", "skipped") if test.find(kind) is not None), "passed")
                for test in tests
            )
        except (OSError, ET.ParseError):
            return f"pytest exited with code {result.returncode} without a readable report. See the test log.", False

    if result.returncode == 5 or not counts:
        return "No tests collected. At least one test must pass.", False
    message = (f"{counts['passed']} passed, {counts['failure']} failed, "
               f"{counts['error']} errors, {counts['skipped']} skipped.")
    if result.returncode or counts["failure"] or counts["error"]:
        return f"{message} See the test log.", False
    if not counts["passed"]:
        return f"{message} At least one test must pass.", False
    return message, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Base commit to compare with the checked-out HEAD")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print whether the Stable runtime is needed")
    mode.add_argument("--structure-only", action="store_true", help="Check tracked files without starting pytest")
    parser.add_argument("--summary", type=Path, help="Append the validation result to a GitHub Actions summary")
    parser.add_argument("pytest_command", nargs=argparse.REMAINDER, help="Pytest command after --")
    args = parser.parse_args()
    pytest_command = args.pytest_command
    if pytest_command[:1] == ["--"]:
        pytest_command = pytest_command[1:]

    if args.structure_only and pytest_command:
        parser.error("--structure-only does not take a pytest command.")

    new, renames, hdf5_paths = inspect_changes(args.base)
    cases = {name: inspect_case(Path("benchmarks") / name, files) for name, files in new.items()}
    if args.plan:
        print("true" if any(paths for _, suites in cases.values() for paths in suites.values()) else "false")
        return 0

    failed = bool(hdf5_paths)
    lines = []
    if not cases:
        lines.append("No new benchmark directories.")
    for name, (errors, suites) in cases.items():
        root = Path("benchmarks") / name
        lines.append(f"{root}/")
        if renames[name]:
            sources = ", ".join(f"benchmarks/{old_name}/" for old_name in sorted(renames[name]))
            lines.append(f"  Tracked files moved from {sources}.")
        lines.extend(f"  ERROR: {error}" for error in errors)
        failed |= bool(errors)
        for suite, paths in suites.items():
            if paths and args.structure_only:
                lines.append(f"  {suite} test files: {len(paths)} (execution deferred).")
            elif paths:
                if pytest_command:
                    result, passed = run_pytest(root, paths, pytest_command)
                else:
                    result, passed = "Stable environment setup did not complete. See the setup log.", False
                lines.append(f"  {'' if passed else 'ERROR: '}{suite} pytest: {result}")
                failed |= not passed
        lines.append("")
    for path in hdf5_paths:
        lines.append(f"ERROR: Untrack {path}. Keep .h5 and .hdf5 files local.")

    # Keep contributor-controlled paths inside the fenced report, including paths with line breaks.
    safe_lines = [ascii(line)[1:-1].replace("`", r"\x60") for line in lines]
    subject = "Benchmark structure" if args.structure_only else "Benchmark submission"
    title = f"{subject} {'failed' if failed else 'passed'}"
    report = f"## {title}\n\n```text\n" + "\n".join(safe_lines).rstrip() + "\n```\n"
    print(report)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(report)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
