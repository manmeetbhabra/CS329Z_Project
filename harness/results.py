"""Results table for one plan: the paper's per-system numbers, from saved run folders. No AI, no cost.

    uv run python -m harness.results robertson_clean runs/test-baseline runs/test-v3 runs/test-v3p \
        runs/test-v4v runs/test-v4vp

The first run is the reference for McNemar's test (the paper uses the baseline). For each run it prints
catches of 30, recall, recall by flaw type, false alarms (total and on the clean control), precision,
and the exact two-sided McNemar p-value against the first run, as one Markdown table.

Scoring is bench/score.py's (via harness.verify_compare._side); this module only lays out the table.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

from harness import verify_compare
from harness.data import answer_key

TYPES = ("missing", "inconsistent", "implausible")


def mcnemar(a: set[str], b: set[str]) -> float:
    """Exact two-sided McNemar p-value for two systems' sets of caught cases.
    >>> mcnemar({"x"}, {"x"})
    1.0
    >>> round(mcnemar(set(), {"a", "b", "c", "d", "e", "f"}), 4)     # 6 cases only B caught
    0.0312
    """
    only_b, only_a = len(b - a), len(a - b)
    n = only_a + only_b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n)


def score_run(key: dict, run_dir: Path) -> dict:
    """Scores for one run folder: caught cases, false alarms, precision (bench/score.py's numbers)."""
    ids = [c["case_id"] for c in key["cases"]]
    reports = {c: json.loads((run_dir / f"{c}.json").read_text())["flags"] for c in ids}
    return verify_compare._side(key, reports)


def table(plan: str, runs: list[Path]) -> str:
    key = answer_key(plan)
    types = {c["case_id"]: c["type"] for c in key["cases"]}
    planted = sum(t != "none" for t in types.values())
    per_type = {t: sum(v == t for v in types.values()) for t in TYPES}
    scored = [(r, score_run(key, r)) for r in runs]
    ref = set(scored[0][1]["caught"])
    lines = [f"| Run | Catches of {planted} | Recall | Recall by type ({' / '.join(TYPES)}) | False alarms "
             "| On clean control | Precision | p vs first |",
             "|---|---|---|---|---|---|---|---|"]
    for i, (r, s) in enumerate(scored):
        caught = set(s["caught"])
        by_type = " / ".join(f"{sum(types[c] == t for c in caught) / per_type[t]:.1f}" for t in TYPES)
        p = "–" if i == 0 else f"{mcnemar(ref, caught):.3f}"
        prec = f"{s['precision']:.3f}" if s["precision"] is not None else "–"
        lines.append(f"| {r.name} | {len(caught)} | {len(caught) / planted:.3f} | {by_type} | "
                     f"{s['false_alarms']['total']} | {s['false_alarms'].get('control')} | {prec} | {p} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", help="thacker_pass_clean (dev) | robertson_clean (test)")
    ap.add_argument("runs", nargs="+", type=Path, help="run folders; the first is the McNemar reference")
    args = ap.parse_args()
    print(table(args.plan, args.runs))


if __name__ == "__main__":
    main()
