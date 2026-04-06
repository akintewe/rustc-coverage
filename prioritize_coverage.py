#!/usr/bin/env python3
"""
prioritize_coverage.py
----------------------
Takes an LLVM coverage profile of the rustc compiler and ranks which
uncovered files matter most, using coverage data + git history (ICE fixes,
bug activity, crate tier weights).

Usage:
    python3 prioritize_coverage.py [--profdata PATH] [--top N] [--output text|json|both]
    python3 prioritize_coverage.py --suggest-tests
"""

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

# ---------------------------------------------------------------------------
# Crate importance tiers
# ---------------------------------------------------------------------------

TIER1 = {
    "rustc_hir_typeck", "rustc_trait_selection", "rustc_borrowck",
    "rustc_mir_transform", "rustc_mir_build", "rustc_hir_analysis",
    "rustc_infer", "rustc_middle", "rustc_const_eval", "rustc_resolve",
}
TIER2 = {
    "rustc_codegen_llvm", "rustc_codegen_ssa", "rustc_ast_lowering",
    "rustc_passes", "rustc_expand", "rustc_builtin_macros", "rustc_lint",
    "rustc_metadata", "rustc_hir", "rustc_ast", "rustc_span",
    "rustc_monomorphize", "rustc_pattern_analysis", "rustc_transmute",
    "rustc_next_trait_solver", "rustc_type_ir",
}
TIER3 = {
    "rustc_parse", "rustc_lexer", "rustc_attr_parsing", "rustc_feature",
    "rustc_session", "rustc_query_impl", "rustc_incremental",
    "rustc_data_structures", "rustc_errors", "rustc_mir_dataflow",
}
TIER_WEIGHTS = {"tier1": 3.0, "tier2": 2.0, "tier3": 1.0, "tier4": 0.5}


def get_tier(crate: str) -> str:
    if crate in TIER1: return "tier1"
    if crate in TIER2: return "tier2"
    if crate in TIER3: return "tier3"
    return "tier4"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class FileRecord:
    filename: str
    rel_path: str
    crate_name: str
    total_lines: int
    covered_lines: int
    line_pct: float
    total_functions: int
    covered_functions: int
    fn_pct: float
    total_regions: int
    covered_regions: int
    uncovered_lines: int = 0
    uncovered_functions: int = 0
    ice_fixes: int = 0
    bug_fixes: int = 0
    churn_count: int = 0
    days_since_last_fix: int = 9999
    priority_score: float = 0.0
    tier: str = "tier4"
    reasons: list = field(default_factory=list)

    def __post_init__(self):
        self.uncovered_lines = self.total_lines - self.covered_lines
        self.uncovered_functions = self.total_functions - self.covered_functions
        self.tier = get_tier(self.crate_name)


# ---------------------------------------------------------------------------
# Stage 1: Coverage Harvest
# ---------------------------------------------------------------------------

def run_llvm_cov_export(llvm_cov: str, dylib: str, profdata: str) -> dict:
    cmd = [
        llvm_cov, "export",
        "--format=text",
        f"--instr-profile={profdata}",
        f"--object={dylib}",
        "--ignore-filename-regex=(\\.cargo|/library/)",
        "--summary-only",
    ]
    print(f"  Running llvm-cov export (summary only)...", file=sys.stderr)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and not result.stdout:
        print(f"ERROR: llvm-cov failed: {result.stderr[:500]}", file=sys.stderr)
        sys.exit(1)
    return json.loads(result.stdout)


def parse_coverage_json(data: dict, compiler_src: str, min_uncovered: int) -> list:
    records = []
    files = data.get("data", [{}])[0].get("files", [])

    for f in files:
        fname = f["filename"]

        # Only care about compiler/ source files
        if "/compiler/" not in fname:
            continue

        # Extract relative path from compiler/
        try:
            rel = fname[fname.index("/compiler/") + len("/compiler/"):]
        except ValueError:
            continue

        crate = rel.split("/")[0]
        s = f["summary"]

        total_lines = s["lines"]["count"]
        covered_lines = s["lines"]["covered"]
        line_pct = s["lines"]["percent"]
        total_fns = s["functions"]["count"]
        covered_fns = s["functions"]["covered"]
        fn_pct = s["functions"]["percent"]
        total_regions = s["regions"]["count"]
        covered_regions = s["regions"]["covered"]

        if total_lines == 0:
            continue

        rec = FileRecord(
            filename=fname,
            rel_path=rel,
            crate_name=crate,
            total_lines=total_lines,
            covered_lines=covered_lines,
            line_pct=line_pct,
            total_functions=total_fns,
            covered_functions=covered_fns,
            fn_pct=fn_pct,
            total_regions=total_regions,
            covered_regions=covered_regions,
        )

        if rec.uncovered_lines < min_uncovered:
            continue

        records.append(rec)

    return records


# ---------------------------------------------------------------------------
# Stage 2: Git Enrichment
# ---------------------------------------------------------------------------

def enrich_with_git(records: list, repo_root: str, lookback_months: int):
    print(f"  Querying git history ({lookback_months} months)...", file=sys.stderr)

    cmd = [
        "git", "-C", repo_root, "log",
        f"--since={lookback_months} months ago",
        "--format=---COMMIT--- %ad %s",
        "--date=unix",
        "--name-only",
        "--", "compiler/"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    lines = result.stdout.splitlines()

    # Build a map: compiler-relative path → signals
    signals = {}  # path -> [ice_fixes, bug_fixes, churn, last_fix_timestamp]

    current_is_ice = False
    current_is_fix = False
    current_ts = 0

    for line in lines:
        if line.startswith("---COMMIT---"):
            parts = line.split(" ", 2)
            try:
                current_ts = int(parts[1])
            except (IndexError, ValueError):
                current_ts = 0
            subject = parts[2] if len(parts) > 2 else ""
            current_is_ice = bool(re.search(
                r'\bice\b|internal.compiler.error|span_bug|span_delayed_bug',
                subject, re.I))
            current_is_fix = bool(re.search(
                r'\bfix\b|\bbug\b|\bregression\b|\bpanic\b|\bICE\b',
                subject, re.I))
        elif line.startswith("compiler/") and line.endswith(".rs"):
            rel = line[len("compiler/"):]
            if rel not in signals:
                signals[rel] = [0, 0, 0, 0]  # ice, fix, churn, last_ts
            signals[rel][2] += 1  # churn
            if current_is_ice:
                signals[rel][0] += 1
                if current_ts > signals[rel][3]:
                    signals[rel][3] = current_ts
            if current_is_fix:
                signals[rel][1] += 1
                if current_ts > signals[rel][3]:
                    signals[rel][3] = current_ts

    # Apply to records
    now_ts = datetime.now(timezone.utc).timestamp()
    for rec in records:
        sig = signals.get(rec.rel_path)
        if sig:
            rec.ice_fixes = sig[0]
            rec.bug_fixes = sig[1]
            rec.churn_count = sig[2]
            if sig[3] > 0:
                rec.days_since_last_fix = int((now_ts - sig[3]) / 86400)


# ---------------------------------------------------------------------------
# Stage 3: Scoring
# ---------------------------------------------------------------------------

def compute_score(rec: FileRecord) -> float:
    tier_weight = TIER_WEIGHTS[rec.tier]
    coverage_gap = 1.0 - (rec.line_pct / 100.0)
    uncovered_mass = math.log1p(rec.uncovered_lines) / math.log1p(5000)
    bug_signal = math.log1p(rec.ice_fixes * 3 + rec.bug_fixes)
    recency = math.exp(-rec.days_since_last_fix / 180.0)
    churn_signal = math.log1p(rec.churn_count) / math.log1p(200)

    raw = (
        coverage_gap   * 3.0 +
        uncovered_mass * 2.0 +
        bug_signal     * 4.0 +
        recency        * 2.0 +
        churn_signal   * 0.5
    )
    return round(raw * tier_weight, 2)


def generate_reasons(rec: FileRecord) -> list:
    reasons = []

    if rec.tier == "tier1":
        reasons.append(f"core {rec.crate_name} crate (highest priority)")
    elif rec.tier == "tier2":
        reasons.append(f"important {rec.crate_name} crate")

    if rec.ice_fixes >= 3:
        reasons.append(f"{rec.ice_fixes} ICE fixes in past 18 months")
    elif rec.ice_fixes > 0:
        reasons.append(f"{rec.ice_fixes} ICE fix(es) in past 18 months")

    if rec.bug_fixes >= 5:
        reasons.append(f"{rec.bug_fixes} bug fixes — high activity")

    if rec.line_pct == 0.0:
        reasons.append("completely uncovered (0% lines)")
    elif rec.line_pct < 10.0:
        reasons.append(f"nearly dark ({rec.line_pct:.1f}% lines covered)")

    if rec.uncovered_lines > 2000:
        reasons.append(f"massive gap: {rec.uncovered_lines:,} uncovered lines")
    elif rec.uncovered_lines > 500:
        reasons.append(f"large gap: {rec.uncovered_lines:,} uncovered lines")

    if rec.uncovered_functions > 50:
        reasons.append(f"{rec.uncovered_functions} uncovered functions")

    if rec.days_since_last_fix < 90:
        reasons.append(f"recently active ({rec.days_since_last_fix}d since last fix)")

    p = rec.rel_path.lower()
    if "suggest" in p or "diagnostic" in p or "error_reporting" in p:
        reasons.append("error-path code — needs invalid test programs to exercise")
    elif "expr.rs" in p or "checks.rs" in p:
        reasons.append("core type-checking logic")
    elif "wfcheck" in p:
        reasons.append("well-formedness checking")

    return reasons


def score_and_rank(records: list) -> list:
    for rec in records:
        rec.priority_score = compute_score(rec)
        rec.reasons = generate_reasons(rec)
    return sorted(records, key=lambda r: r.priority_score, reverse=True)


# ---------------------------------------------------------------------------
# Uncovered functions (optional full export)
# ---------------------------------------------------------------------------

def _batch_demangle(mangled_names: list, coverage_dump: str) -> list:
    """Demangle a list of Rust mangled symbol names using coverage-dump --demangle."""
    if not mangled_names or not coverage_dump:
        return mangled_names
    try:
        result = subprocess.run(
            [coverage_dump, "--demangle"],
            input="\n".join(mangled_names) + "\n",
            capture_output=True, text=True, timeout=30,
        )
        demangled = result.stdout.splitlines()
        # Pad with originals if output is shorter (shouldn't happen)
        while len(demangled) < len(mangled_names):
            demangled.append(mangled_names[len(demangled)])
        return demangled
    except Exception:
        return mangled_names


def get_uncovered_functions(llvm_cov: str, dylib: str, profdata: str, repo_root: str,
                            coverage_dump: str = "") -> dict:
    """Returns a dict mapping rel_path -> list of demangled uncovered function names."""
    print("  Running full llvm-cov export for function detail (this may take a while)...", file=sys.stderr)
    cmd = [
        llvm_cov, "export",
        "--format=text",
        f"--instr-profile={profdata}",
        f"--object={dylib}",
        "--ignore-filename-regex=(\\.cargo|/library/)",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        data = json.loads(result.stdout)
    except Exception:
        return {}

    # Collect (rel_path, mangled_name) pairs preserving order
    pairs = []  # list of (rel_path, mangled_name)
    for fn in data.get("data", [{}])[0].get("functions", []):
        if fn.get("count", 1) != 0:
            continue
        filenames = fn.get("filenames", [])
        if not filenames:
            continue
        fname = filenames[0]
        if "/compiler/" not in fname:
            continue
        try:
            rel = fname[fname.index("/compiler/") + len("/compiler/"):]
        except ValueError:
            continue
        mangled = fn.get("name", "")
        if mangled:
            pairs.append((rel, mangled))

    if not pairs:
        return {}

    # Batch demangle all names at once
    print(f"  Demangling {len(pairs)} function names...", file=sys.stderr)
    mangled_list = [p[1] for p in pairs]
    demangled_list = _batch_demangle(mangled_list, coverage_dump)

    # Group by file
    uncovered: dict = {}
    for (rel, _mangled), demangled in zip(pairs, demangled_list):
        uncovered.setdefault(rel, []).append(demangled)

    return uncovered


# ---------------------------------------------------------------------------
# Stage 4: Rendering
# ---------------------------------------------------------------------------

def render_text_report(records: list, totals: dict, top_n: int, profdata: str, uncovered_fns_map: dict = {}):
    width = 100
    bar = "═" * width

    # Header
    print(f"\n{bar}")
    print("RUST COMPILER COVERAGE GAP ANALYSIS")
    print(f"Profile : {os.path.basename(profdata)}")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    t = totals
    print(f"Overall  : {t['line_pct']:.1f}% lines  |  {t['fn_pct']:.1f}% functions  |  {t['region_pct']:.1f}% regions")
    print(f"{bar}\n")

    # Top files
    shown = records[:top_n]

    # Separate out diagnostic code
    core = [r for r in shown if not _is_diag(r)]
    diag = [r for r in shown if _is_diag(r)]

    print(f"TOP UNCOVERED AREAS — CORE COMPILER LOGIC  (top {len(core)} of {len(core)} shown)")
    print("-" * width)
    print(f"{'Rank':>4}  {'Score':>6}  {'Tier':>5}  {'Line%':>6}  {'UncovL':>7}  {'UncovFn':>7}  {'ICE':>3}  File")
    print("-" * width)

    for i, rec in enumerate(core, 1):
        short = rec.rel_path
        if len(short) > 60:
            short = "..." + short[-57:]
        print(f"{i:>4}  {rec.priority_score:>6.1f}  {rec.tier:>5}  "
              f"{rec.line_pct:>5.1f}%  {rec.uncovered_lines:>7,}  "
              f"{rec.uncovered_functions:>7}  {rec.ice_fixes:>3}  {short}")
        for reason in rec.reasons[:3]:
            print(f"{'':>43}  → {reason}")
        # Show uncovered functions if available
        fns = uncovered_fns_map.get(rec.rel_path, [])
        if fns:
            sample = fns[:5]
            print(f"{'':>43}  uncovered fns: {', '.join(sample)}"
                  + (f" (+{len(fns)-5} more)" if len(fns) > 5 else ""))
        print()

    # Crate summary
    print(f"\n{'═'*width}")
    print("CRATE-LEVEL SUMMARY (tier 1 & 2 only)")
    print("-" * width)
    crate_totals = {}
    for rec in records:
        if rec.tier not in ("tier1", "tier2"):
            continue
        c = rec.crate_name
        if c not in crate_totals:
            crate_totals[c] = {"lines": 0, "covered": 0, "fns": 0, "covered_fns": 0,
                               "ice": 0, "score": 0.0, "tier": rec.tier}
        crate_totals[c]["lines"] += rec.total_lines
        crate_totals[c]["covered"] += rec.covered_lines
        crate_totals[c]["fns"] += rec.total_functions
        crate_totals[c]["covered_fns"] += rec.covered_functions
        crate_totals[c]["ice"] += rec.ice_fixes
        crate_totals[c]["score"] += rec.priority_score

    sorted_crates = sorted(crate_totals.items(), key=lambda x: x[1]["score"], reverse=True)
    print(f"{'Crate':<35} {'Tier':>5}  {'Line%':>6}  {'UncovL':>8}  {'UncovFn':>8}  {'ICE':>4}  {'Score':>7}")
    print("-" * width)
    for cname, ct in sorted_crates:
        pct = (ct["covered"] / ct["lines"] * 100) if ct["lines"] else 0
        uncov_l = ct["lines"] - ct["covered"]
        uncov_f = ct["fns"] - ct["covered_fns"]
        print(f"{cname:<35} {ct['tier']:>5}  {pct:>5.1f}%  {uncov_l:>8,}  "
              f"{uncov_f:>8}  {ct['ice']:>4}  {ct['score']:>7.1f}")

    # Quick wins
    quick_wins = [r for r in records
                  if r.tier in ("tier1", "tier2")
                  and r.line_pct == 0.0
                  and r.total_lines <= 300]
    if quick_wins:
        print(f"\n{'═'*width}")
        print("QUICK WIN OPPORTUNITIES  (tier-1/2, 0% coverage, ≤300 lines — easy to add tests)")
        print("-" * width)
        for r in quick_wins[:15]:
            print(f"  {r.rel_path:<65}  {r.total_lines:>4} lines  ICE:{r.ice_fixes}")

    # Diagnostic appendix
    if diag:
        print(f"\n{'═'*width}")
        print(f"DIAGNOSTIC / ERROR-PATH CODE  ({len(diag)} files in top-{top_n})")
        print("  These need intentionally-invalid programs to exercise.")
        print("-" * width)
        for r in diag[:10]:
            print(f"  {r.line_pct:>5.1f}%  {r.uncovered_lines:>6,}L  {r.rel_path}")

    print(f"\n{bar}\n")


def _is_diag(rec: FileRecord) -> bool:
    p = rec.rel_path.lower()
    return any(x in p for x in ["suggest", "diagnostics/", "error_reporting/",
                                  "borrowck_errors", "errors.rs"])


# ---------------------------------------------------------------------------
# Stage 5: Test suggestions
# ---------------------------------------------------------------------------

def _short_fn_name(fn_name: str) -> str:
    """Extract a readable short name from a fully-qualified demangled Rust name."""
    # Strip closure/shim suffixes
    name = re.sub(r'::\{[^}]+\}', '', fn_name)
    # Strip generic angle-bracket contents
    name = re.sub(r'<[^<>]*>', '', name)
    # Clean up leftover punctuation
    name = re.sub(r'[<>]+', '', name)
    name = re.sub(r'::+', '::', name).strip(':')
    # Take the last two non-empty path segments
    parts = [p for p in name.split("::") if p]
    if len(parts) >= 2:
        return "::".join(parts[-2:])
    return parts[-1] if parts else fn_name


def _classify_fn(fn_name: str) -> tuple:
    """Return (category, test_hint) based on the demangled function name.
    Classify on the base name only, ignoring closure/generic suffixes."""
    # Strip closure and generic noise before classifying
    base = re.sub(r'::\{[^}]+\}', '', fn_name)
    base = re.sub(r'<[^>]+>', '', base)
    n = base.lower()

    if any(x in n for x in ["report_", "_err", "_error", "emit_", "suggest_", "note_", "span_err", "prohibit"]):
        return ("error-path", "invalid program that triggers this error")
    if any(x in n for x in ["async", "await", "poll", "future"]):
        return ("async", "async fn with .await")
    if any(x in n for x in ["drop", "borrow", "lifetime", "region"]):
        return ("ownership", "program exercising drop/borrow/lifetime rules")
    if any(x in n for x in ["const", "eval", "static_"]):
        return ("const-eval", "const expression or const fn")
    if any(x in n for x in ["trait", "vtable", "dyn_", "object_safe"]):
        return ("trait", "trait impl or dyn dispatch")
    if any(x in n for x in ["cast", "coerce", "transmute"]):
        return ("cast", "type cast or coercion")
    if any(x in n for x in ["pattern", "match_", "scrutinee"]):
        return ("pattern", "match expression with relevant patterns")
    if any(x in n for x in ["generic", "param", "bound", "where_"]):
        return ("generics", "generic function / struct with bounds")
    if any(x in n for x in ["macro", "expand"]):
        return ("macro", "macro invocation")
    if any(x in n for x in ["closure", "upvar", "capture"]):
        return ("closure", "function with a closure / capture")

    return ("general", "program exercising this code path")


_TEMPLATE = {
    "error-path":  '// triggers {fn}\n//error[E????]\nfn main() {{ /* write code that causes this error */ }}',
    "async":       'use std::future::Future;\nasync fn foo() {{ /* add await points */ }}\nfn main() {{ }}',
    "closure":     'fn main() {{\n    let x = 1;\n    let f = || x;\n    f();\n}}',
    "ownership":   'fn main() {{\n    let s = String::from("hi");\n    drop(s);\n}}',
    "const-eval":  'const X: usize = /* expression */;\nfn main() {{ let _ = X; }}',
    "trait":       'trait Foo {{ fn bar(&self); }}\nstruct S;\nimpl Foo for S {{ fn bar(&self) {{}} }}\nfn main() {{ S.bar(); }}',
    "cast":        'fn main() {{\n    let x: i32 = 1;\n    let _ = x as f64;\n}}',
    "pattern":     'fn main() {{\n    match (1u8, true) {{\n        (0, _) => {{}}\n        (_, b) => {{}}\n    }}\n}}',
    "generics":    'fn foo<T: Clone>(x: T) -> T {{ x.clone() }}\nfn main() {{ foo(1i32); }}',
    "macro":       'macro_rules! m {{ ($x:expr) => {{ $x }} }}\nfn main() {{ m!(1); }}',
    "general":     'fn main() {{ /* exercise the relevant code path */ }}',
}


def suggest_tests(records: list, uncovered_fns_map: dict, top_n: int = 10):
    """Print test suggestions for the top-ranked files."""
    width = 100
    print(f"\n{'═'*width}")
    print(f"SUGGESTED NEXT TESTS  (top {top_n} files)")
    print("  For each file: the uncovered functions are classified and a test stub is shown.")
    print("-" * width)

    for rec in records[:top_n]:
        fns = uncovered_fns_map.get(rec.rel_path, [])
        print(f"\n[{rec.rel_path}]  score={rec.priority_score}  {rec.line_pct:.1f}% covered")

        if not fns:
            # No function detail — fall back to file-level hint
            if _is_diag(rec):
                print("  no function detail available — write an invalid program to trigger errors in this file")
            else:
                print("  no function detail available — run with --show-uncovered-functions for specifics")
            continue

        # Group functions by category
        by_cat: dict = {}
        for fn in fns:
            cat, hint = _classify_fn(fn)
            by_cat.setdefault(cat, []).append((fn, hint))

        # Pick the dominant category (most functions)
        dominant = max(by_cat, key=lambda c: len(by_cat[c]))
        examples_raw = [fn for fn, _ in by_cat[dominant][:3]]
        examples_short = [_short_fn_name(fn) for fn in examples_raw]

        print(f"  category : {dominant}")
        print(f"  targets  : {', '.join(examples_short)}" + (f" (+{len(fns)-3} more)" if len(fns) > 3 else ""))
        print(f"  hint     : {by_cat[dominant][0][1]}")
        print(f"  stub     :")
        for line in _TEMPLATE[dominant].format(fn=examples_short[0]).splitlines():
            print(f"    {line}")

    print(f"\n{'═'*width}\n")


def render_json_report(records: list, totals: dict, top_n: int, profdata: str) -> str:
    out = {
        "generated_at": datetime.now().isoformat(),
        "profdata": os.path.basename(profdata),
        "totals": totals,
        "files": []
    }
    for i, rec in enumerate(records[:top_n], 1):
        out["files"].append({
            "rank": i,
            "score": rec.priority_score,
            "rel_path": rec.rel_path,
            "crate": rec.crate_name,
            "tier": rec.tier,
            "line_pct": rec.line_pct,
            "uncovered_lines": rec.uncovered_lines,
            "uncovered_functions": rec.uncovered_functions,
            "ice_fixes_18m": rec.ice_fixes,
            "bug_fixes_18m": rec.bug_fixes,
            "churn_18m": rec.churn_count,
            "days_since_last_fix": rec.days_since_last_fix,
            "reasons": rec.reasons,
        })
    return json.dumps(out, indent=2)


# ---------------------------------------------------------------------------
# Auto-detect paths
# ---------------------------------------------------------------------------

def auto_detect(repo_root: str) -> tuple:
    # Find dylib — pick oldest one (matches existing profdata)
    pattern = os.path.join(repo_root, "build/*/stage1-rustc/*/release/deps/librustc_driver-*.dylib")
    dylibs = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not dylibs:
        print("ERROR: Could not find librustc_driver-*.dylib under build/", file=sys.stderr)
        sys.exit(1)
    dylib = dylibs[0]  # oldest = matches the profdata we generated earlier

    # Find llvm-cov
    lc_pattern = os.path.join(repo_root, "build/*/ci-llvm/bin/llvm-cov")
    lcs = glob.glob(lc_pattern)
    if not lcs:
        print("ERROR: Could not find llvm-cov under build/", file=sys.stderr)
        sys.exit(1)
    llvm_cov = lcs[0]

    # Find profdata
    combined = os.path.join(repo_root, "coverage/combined.profdata")
    if os.path.exists(combined):
        profdata = combined
    else:
        # Try any profdata
        pds = glob.glob(os.path.join(repo_root, "coverage/*.profdata"))
        if not pds:
            print("ERROR: No .profdata files found in coverage/", file=sys.stderr)
            sys.exit(1)
        profdata = pds[0]

    # Find coverage-dump (for demangling)
    cd_patterns = [
        os.path.join(repo_root, "build/*/stage1-tools-bin/coverage-dump"),
        os.path.join(repo_root, "build/*/bootstrap-tools/*/release/coverage-dump"),
    ]
    coverage_dump = ""
    for pat in cd_patterns:
        matches = glob.glob(pat)
        if matches:
            coverage_dump = matches[0]
            break

    return dylib, llvm_cov, profdata, coverage_dump


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Rust compiler coverage gap analyzer")
    parser.add_argument("--profdata", help="Path to .profdata file")
    parser.add_argument("--dylib", help="Path to librustc_driver-*.dylib")
    parser.add_argument("--llvm-cov", dest="llvm_cov", help="Path to llvm-cov binary")
    parser.add_argument("--top", type=int, default=40, help="Number of files to show (default: 40)")
    parser.add_argument("--min-uncovered", type=int, default=20,
                        help="Minimum uncovered lines to include (default: 20)")
    parser.add_argument("--lookback", type=int, default=18,
                        help="Git history lookback in months (default: 18)")
    parser.add_argument("--output", choices=["text", "json", "both"], default="text")
    parser.add_argument("--json-out", default="coverage_gaps.json",
                        help="JSON output file path (default: coverage_gaps.json)")
    parser.add_argument("--show-uncovered-functions", action="store_true",
                        help="Show uncovered function names for top-ranked files (requires full export, slower)")
    parser.add_argument("--coverage-dump", dest="coverage_dump",
                        help="Path to coverage-dump binary (for demangling; auto-detected if not set)")
    parser.add_argument("--suggest-tests", action="store_true",
                        help="Show test stubs for top-ranked uncovered files (implies --show-uncovered-functions)")
    args = parser.parse_args()

    if args.suggest_tests:
        args.show_uncovered_functions = True

    repo_root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    ).decode().strip()

    print("Rust Compiler Coverage Gap Analyzer", file=sys.stderr)
    print(f"Repo: {repo_root}", file=sys.stderr)

    # Auto-detect or use provided paths
    auto_dylib, auto_llvm_cov, auto_profdata, auto_coverage_dump = auto_detect(repo_root)
    dylib         = args.dylib         or auto_dylib
    llvm_cov      = args.llvm_cov      or auto_llvm_cov
    profdata      = args.profdata      or auto_profdata
    coverage_dump = args.coverage_dump or auto_coverage_dump

    print(f"Profile: {profdata}", file=sys.stderr)
    print(f"Object : {os.path.basename(dylib)}", file=sys.stderr)
    if coverage_dump:
        print(f"Demangler: {os.path.basename(coverage_dump)}", file=sys.stderr)

    # Stage 1
    raw = run_llvm_cov_export(llvm_cov, dylib, profdata)
    uncovered_fns_map = {}
    if args.show_uncovered_functions:
        uncovered_fns_map = get_uncovered_functions(llvm_cov, dylib, profdata, repo_root, coverage_dump)

    # Extract totals
    totals_raw = raw.get("data", [{}])[0].get("totals", {})
    totals = {
        "line_pct":   totals_raw.get("lines",   {}).get("percent", 0),
        "fn_pct":     totals_raw.get("functions",{}).get("percent", 0),
        "region_pct": totals_raw.get("regions", {}).get("percent", 0),
    }

    compiler_src = os.path.join(repo_root, "compiler")
    records = parse_coverage_json(raw, compiler_src, args.min_uncovered)
    print(f"  Found {len(records)} files with ≥{args.min_uncovered} uncovered lines", file=sys.stderr)

    # Stage 2
    enrich_with_git(records, repo_root, args.lookback)

    # Stage 3
    ranked = score_and_rank(records)

    # Stage 4
    if args.output in ("text", "both"):
        render_text_report(ranked, totals, args.top, profdata, uncovered_fns_map)
        if args.suggest_tests:
            suggest_tests(ranked, uncovered_fns_map, top_n=10)

    if args.output in ("json", "both"):
        json_str = render_json_report(ranked, totals, args.top, profdata)
        with open(args.json_out, "w") as f:
            f.write(json_str)
        print(f"JSON report written to {args.json_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
