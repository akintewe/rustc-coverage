#!/usr/bin/env python3
"""
Eager profraw processor
========================
Runs test files through the instrumented stage1 compiler one by one.
After each test, merges the generated .profraw files into a running
combined.profdata and deletes them immediately — so profraw files never
pile up on disk no matter how many tests you run.

Usage:
    python3 coverage/run_and_merge.py [TEST_FILES...]
    python3 coverage/run_and_merge.py --suite tests/ui/consts
    python3 coverage/run_and_merge.py --suite tests/ui/async-await --suite tests/ui/traits

Examples:
    # Run a single test
    python3 coverage/run_and_merge.py tests/ui/consts/const-eval-error-kinds.rs

    # Run all .rs files under a directory
    python3 coverage/run_and_merge.py --suite tests/ui/generics

    # Run everything and save to a custom profdata path
    python3 coverage/run_and_merge.py --suite tests/ui/expr --output coverage/expr.profdata
"""

import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# Auto-detect build paths
# ---------------------------------------------------------------------------

def find_build_paths(repo_root: str) -> tuple:
    rustc_candidates = sorted(glob.glob(
        os.path.join(repo_root, "build/*/stage1/bin/rustc")
    ), key=os.path.getmtime, reverse=True)
    if not rustc_candidates:
        print("ERROR: Could not find stage1 rustc under build/", file=sys.stderr)
        print("  Build with: RUSTFLAGS_BOOTSTRAP=\"-Cinstrument-coverage -Ccodegen-units=1\" "
              "./x.py build library --stage 1 --set build.profiler=true", file=sys.stderr)
        sys.exit(1)
    rustc = rustc_candidates[0]

    # sysroot is the stage1 dir (parent of bin/)
    sysroot = os.path.dirname(os.path.dirname(rustc))

    profdata_candidates = glob.glob(
        os.path.join(repo_root, "build/*/ci-llvm/bin/llvm-profdata")
    )
    if not profdata_candidates:
        print("ERROR: Could not find llvm-profdata under build/", file=sys.stderr)
        sys.exit(1)
    llvm_profdata = profdata_candidates[0]

    return rustc, sysroot, llvm_profdata


# ---------------------------------------------------------------------------
# Directive parsing
# ---------------------------------------------------------------------------

def parse_directives(test_file: str) -> dict:
    """Parse //@ directives from a test file. Returns a dict with relevant fields."""
    directives = {
        "edition": None,        # e.g. "2021"
        "compile_flags": [],    # extra flags to pass to rustc
        "ignore": False,        # skip this test
        "revisions": [],        # list of revision names
    }
    try:
        with open(test_file, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("//@"):
                    # directives only appear before any non-comment code
                    if line and not line.startswith("//"):
                        break
                    continue
                directive = line[3:].strip()

                if directive.startswith("edition"):
                    val = directive.split(":", 1)[-1].strip()
                    directives["edition"] = val
                elif directive.startswith("compile-flags:"):
                    flags = directive.split(":", 1)[-1].strip().split()
                    directives["compile_flags"].extend(flags)
                elif directive.startswith("revisions:"):
                    revs = directive.split(":", 1)[-1].strip().split()
                    directives["revisions"].extend(revs)
                elif re.match(r"ignore-", directive):
                    directives["ignore"] = True
                elif directive.startswith("only-"):
                    # skip platform-specific tests
                    directives["ignore"] = True
    except OSError:
        pass
    return directives


# ---------------------------------------------------------------------------
# Core: run one test, merge profraws, delete them
# ---------------------------------------------------------------------------

def run_one(test_file: str, rustc: str, sysroot: str, llvm_profdata: str,
            running_profdata: str, tmpdir: str) -> bool:
    """
    Compile test_file with the instrumented compiler, respecting its //@ directives.
    Merge any .profraw files produced into running_profdata.
    Delete the .profraw files.
    Returns True if profraw files were collected.
    """
    directives = parse_directives(test_file)

    if directives["ignore"]:
        return False

    profile_pattern = os.path.join(tmpdir, "test_%p.profraw")
    env = os.environ.copy()
    env["LLVM_PROFILE_FILE"] = profile_pattern

    edition = directives["edition"] or "2015"  # compiletest default
    extra_flags = directives["compile_flags"]

    # Filter out flags that need a value we can't provide (e.g. -Z next-solver needs context)
    # Just pass them through — rustc will ignore unknown ones or fail gracefully
    cmd = [rustc, "--sysroot", sysroot, test_file,
           "--edition", edition, "-o", "/dev/null",
           "--crate-type", "bin"] + extra_flags

    result = subprocess.run(cmd, env=env, capture_output=True, text=True)

    # Collect whatever profraw files were written
    profraws = glob.glob(os.path.join(tmpdir, "test_*.profraw"))
    if not profraws:
        # Compilation may have failed before emitting coverage — skip quietly
        return False

    # Merge into running profdata
    inputs = profraws
    if os.path.exists(running_profdata):
        inputs = [running_profdata] + profraws

    merge_result = subprocess.run(
        [llvm_profdata, "merge", "--sparse", "-o", running_profdata] + inputs,
        capture_output=True, text=True,
    )
    if merge_result.returncode != 0:
        print(f"  WARNING: llvm-profdata merge failed for {test_file}: "
              f"{merge_result.stderr[:200]}", file=sys.stderr)

    # Delete profraw files immediately — this is the whole point
    for f in profraws:
        os.remove(f)

    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Eager profraw processor")
    parser.add_argument("tests", nargs="*", help="Test .rs files to run")
    parser.add_argument("--suite", action="append", default=[],
                        help="Directory to scan for .rs test files (can repeat)")
    parser.add_argument("--output", default="coverage/combined.profdata",
                        help="Output profdata path (default: coverage/combined.profdata)")
    parser.add_argument("--rustc", help="Path to instrumented rustc (auto-detected if omitted)")
    parser.add_argument("--llvm-profdata", dest="llvm_profdata",
                        help="Path to llvm-profdata (auto-detected if omitted)")
    args = parser.parse_args()

    repo_root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    ).decode().strip()

    auto_rustc, auto_sysroot, auto_llvm_profdata = find_build_paths(repo_root)
    rustc        = args.rustc or auto_rustc
    sysroot      = auto_sysroot
    llvm_profdata = args.llvm_profdata or auto_llvm_profdata

    # Collect test files
    test_files = list(args.tests)
    for suite_dir in args.suite:
        suite_path = os.path.join(repo_root, suite_dir) if not os.path.isabs(suite_dir) else suite_dir
        found = sorted(glob.glob(os.path.join(suite_path, "**/*.rs"), recursive=True))
        test_files.extend(found)

    if not test_files:
        print("No test files specified. Use positional args or --suite <dir>.", file=sys.stderr)
        sys.exit(1)

    output = args.output
    if not os.path.isabs(output):
        output = os.path.join(repo_root, output)
    os.makedirs(os.path.dirname(output), exist_ok=True)

    print(f"rustc        : {rustc}", file=sys.stderr)
    print(f"llvm-profdata: {llvm_profdata}", file=sys.stderr)
    print(f"output       : {output}", file=sys.stderr)
    print(f"tests        : {len(test_files)}", file=sys.stderr)
    print(file=sys.stderr)

    ok = 0
    skip = 0

    with tempfile.TemporaryDirectory(prefix="cov_profraws_") as tmpdir:
        for i, test_file in enumerate(test_files, 1):
            rel = os.path.relpath(test_file, repo_root)
            print(f"[{i}/{len(test_files)}] {rel}", file=sys.stderr, end="  ")

            hit = run_one(test_file, rustc, sysroot, llvm_profdata, output, tmpdir)
            if hit:
                ok += 1
                print("ok", file=sys.stderr)
            else:
                skip += 1
                print("skip (no profraw)", file=sys.stderr)

    print(file=sys.stderr)
    print(f"Done. {ok} tests merged, {skip} skipped.", file=sys.stderr)
    print(f"Profdata: {output}", file=sys.stderr)
    print(f"Run: python3 coverage/prioritize_coverage.py --profdata {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
