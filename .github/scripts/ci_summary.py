"""Write a job summary from a pytest junit file and gate the quick tier.

Usage: python ci_summary.py junit.xml --budget-json budget.json
           [--baseline tests/testbudget-baseline-float64.json] [--title TITLE]
           [--report-only] [--exec-multiple 2.0] [--note KEY=VALUE ...]

Appends markdown to $GITHUB_STEP_SUMMARY (stdout when unset). The job fails on:

* unique programs built by the whole tier over the committed baseline's limit
  (programs per file are reported with their changes, not gated);
* execution seconds (setup plus call time minus backend compile time) over
  ``--exec-multiple`` times the baseline;
* a skipped test, unless ``--allow-skips``.

It never fails on wall time or on the number of real compiles, because both
measure the cache and the runner, not the commit. Wall time is reported.
``--report-only`` prints
the verdict without failing, for the first run that generates a baseline and
for the upstream canary. The comparison lives in ``hwoutils.testbudget.baseline``.
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

from hwoutils.testbudget import baseline as gate


def _junit(path):
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    wall = sum(float(suite.get("time", 0.0)) for suite in suites)
    cases, skipped = [], []
    for case in root.iter("testcase"):
        name = f"{case.get('classname', '')}::{case.get('name', '')}"
        cases.append((float(case.get("time", 0.0)), name))
        # Pytest records expected failures as skipped; pytest enforces strict xfails.
        skip = case.find("skipped")
        if skip is not None and skip.get("type") != "pytest.xfail":
            skipped.append(name)
    return wall, cases, skipped


def main(argv=None):
    """Summarize the run and apply the gate.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Exit status: 1 when a gated quantity is over its limit or a test skipped.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("junit")
    parser.add_argument("--title", default="Tests")
    parser.add_argument("--budget-json", default="")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--exec-multiple", type=float, default=gate.EXEC_MULTIPLE)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--allow-skips", action="store_true")
    parser.add_argument("--note", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    if not os.path.exists(args.junit):
        print(f"{args.junit} not found: the test step did not run")
        return 1
    wall, cases, skipped = _junit(args.junit)
    cases.sort(reverse=True)

    summary, verdict = {}, None
    if args.budget_json and os.path.exists(args.budget_json):
        with open(args.budget_json, encoding="utf-8") as handle:
            summary = json.load(handle)
        old = gate.read_baseline(args.baseline) if args.baseline else {}
        verdict = gate.compare(old, summary, exec_multiple=args.exec_multiple)
        if args.baseline and not old:
            verdict.failures.insert(
                0,
                f"no baseline at {args.baseline}; generate it with "
                "--budget-baseline-write",
            )
    elif args.budget_json:
        print(f"{args.budget_json} not found: the budget plugin did not write it")
        return 0 if args.report_only else 1
    lines = [
        f"### {args.title}",
        "",
        f"- tests: {len(cases)}, skipped: {len(skipped)}",
        f"- cold wall time: {wall:.1f} s (reported only, never gated)",
    ]
    lines += [f"- {note.replace('=', ': ', 1)}" for note in args.note]
    if summary:
        lines += [
            f"- unique programs: {verdict.measured['unique']} (limit "
            f"{verdict.measured['unique_limit']}); requests {summary['compiles']} "
            f"compiled plus {summary['cache_loads']} loaded from the cache",
            f"- backend compile: {summary['backend_s']:.1f} s; lowered modules: "
            f"{summary['lowered_bytes'] / 1024**2:.1f} MB",
            f"- execution (compile excluded): {verdict.measured['exec_s']:.1f} s"
            + (
                f", {verdict.measured['exec_ratio']:.2f} times the baseline "
                f"{verdict.measured['exec_base_s']:.0f} s"
                if "exec_ratio" in verdict.measured
                else ""
            ),
            f"- peak memory: {summary['peak_rss_gb']:.2f} GB",
        ]
    lines += [
        "",
        "| slowest tests | seconds |",
        "|---|---|",
    ]
    lines += [f"| `{name}` | {seconds:.2f} |" for seconds, name in cases[:10]]
    if verdict and verdict.deltas:
        lines += [
            "",
            "Programs per file against the baseline (reported, not gated):",
            "",
        ]
        lines += [f"- `{row}`" for row in gate.format_deltas(verdict.deltas)[:30]]
    if skipped:
        policy = "allowed" if args.allow_skips else "treated as a failure"
        lines += ["", f"Skipped ({policy}):"]
        lines += [f"- `{name}`" for name in skipped[:20]]
    failed = False
    if verdict and verdict.failures:
        lines += ["", "Over the gate:"] + [f"- {text}" for text in verdict.failures]
        failed = not args.report_only
    if skipped and not args.allow_skips:
        lines += ["", f"{len(skipped)} tests were skipped"]
        failed = True
    text = "\n".join(lines) + "\n"
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(text)
    print(text)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
