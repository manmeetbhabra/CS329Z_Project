"""Before vs after the verifier inside one V3-style run (V2 vs V3, or V4.1 vs V4.1 + verifier): what did the verifier remove, and what did it cost us?

    uv run python -m harness.verify_compare runs/v3-smoke        # -> runs/v3-smoke/verify.md (+ verify.json)

A V3 run keeps V2's report for each case in before/ and the verified report next to it, so the
comparison is exactly matched: same flags, same bench, same day. Reported:
  - catches before and after (genuine vs lucky), and every catch the verifier lost;
  - false alarms before and after: total, on TP-000, standing, case-specific, distinct places;
  - precision before and after;
  - the verifier's decisions: kept, proven drops, unproven drops;
  - each TP-000 flag's fate next to its hand label (bench/labels/control_flags.yaml).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from bench import score as bench_score
from harness.data import DEFAULT_PLAN, answer_key, control_id, select
from harness.misses import _flag_key, false_alarm_counts

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "bench" / "labels" / "control_flags.yaml"


def load_labels(path: Path = LABELS) -> dict[tuple, dict]:
    rows = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    return {(r["checklist_id"], r["file"], None if r["section"] is None else str(r["section"])): r for r in rows}


def _side(key: dict, reports: dict[str, list[dict]]) -> dict:
    """Score one side (before or after) of the run."""
    cases = [c for c in key["cases"] if c["case_id"] in reports]
    res = bench_score.score(key | {"cases": cases}, reports)
    ctrl = control_id(reports)
    control = {_flag_key(f) for f in reports.get(ctrl, [])}
    fa_keys, genuine, lucky, caught = [], 0, 0, set()
    for c, row in zip(cases, res["cases"]):
        fa_keys += [(c["case_id"], _flag_key(f)) for f in row["false_alarm_flags"]]
        if row["planted"] and row["caught"]:
            case = bench_score.Case.from_dict(c)
            hits = [f for f in reports[c["case_id"]] if bench_score.hit(bench_score.Flag.from_dict(f), case)]
            is_lucky = ctrl in reports and all(_flag_key(f) in control for f in hits)
            lucky += is_lucky
            genuine += not is_lucky
            caught.add(c["case_id"])
    s = res["summary"]
    return {"recall": s["recall"], "precision": s["precision"], "genuine": genuine, "lucky": lucky,
            "caught": sorted(caught), "flags": sum(len(v) for v in reports.values()),
            "false_alarms": false_alarm_counts(fa_keys, control if ctrl in reports else None)}


def compare(run_dir: Path, plan: str | None = None, labels_path: Path = LABELS, cases: str | None = None) -> dict:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    key = answer_key(plan or summary.get("plan") or DEFAULT_PLAN)
    before, after, verifications = {}, {}, {}
    wanted = set(select([c["case_id"] for c in key["cases"]], cases)) if cases else None
    for p in sorted((run_dir / "before").glob("TP-*.json")):
        cid = p.stem
        if wanted is not None and cid not in wanted:
            continue
        if (run_dir / f"{cid}.json").exists():
            before[cid] = json.loads(p.read_text())["flags"]
            after[cid] = json.loads((run_dir / f"{cid}.json").read_text())["flags"]
            vpath = run_dir / "verifications" / f"{cid}.jsonl"
            verifications[cid] = [json.loads(l) for l in vpath.read_text().splitlines()] if vpath.exists() else []
    b, a = _side(key, before), _side(key, after)

    lost = []
    for cid in sorted(set(b["caught"]) - set(a["caught"])):
        case = bench_score.Case.from_dict(next(c for c in key["cases"] if c["case_id"] == cid))
        for v in verifications[cid]:
            if v["dropped"] and bench_score.hit(bench_score.Flag.from_dict(v["flag"]), case):
                lost.append({"case_id": cid, "checklist_id": v["flag"]["checklist_id"], "type": v["flag"]["type"],
                             "resolved_by": v["resolved_by"], "reason": v["reason"]})
    decisions = Counter(v["why"] for vs in verifications.values() for v in vs)

    labels = load_labels(labels_path)
    control_rows = []
    for v in verifications.get(control_id(verifications), []):
        k = _flag_key(v["flag"])
        lab = labels.get(k)
        control_rows.append({"key": list(k), "type": v["flag"]["type"], "label": lab["label"] if lab else "unlabelled",
                             "dropped": v["dropped"], "why": v["why"], "resolved_by": v["resolved_by"], "reason": v["reason"]})
    by_label = {}
    for r in control_rows:
        d = by_label.setdefault(r["label"], {"flags": 0, "dropped": 0})
        d["flags"] += 1
        d["dropped"] += r["dropped"]
    return {"run": str(run_dir), "system": summary.get("system"), "model": summary.get("model"), "cost_usd": summary.get("cost_usd"),
            "n_cases": len(before), "before": b, "after": a, "lost": lost, "decisions": dict(decisions),
            "control": control_rows, "control_by_label": by_label}


LABELS_BY_SYSTEM = {"v4v": ("V4.1", "V4.1 + verifier")}     # column labels; V3 runs default to V2 / V3


def to_markdown(res: dict) -> str:
    b, a = res["before"], res["after"]
    fb, fa = b["false_alarms"], a["false_alarms"]
    row = lambda name, x, y: f"| {name} | {x} | {y} |"
    pre, post = LABELS_BY_SYSTEM.get(res.get("system"), ("V2", "V3"))
    lines = [f"# Verifier: before ({pre}) vs after ({post}): {res['run']}", "",
             f"Model: {res['model']} · cases: {res['n_cases']} · cost of the run: "
             f"{'$%.2f' % res['cost_usd'] if res.get('cost_usd') is not None else 'n/a'}", "",
             f"| | Before ({pre}) | After ({post}) |", "|---|---|---|",
             row("Recall", b["recall"], a["recall"]),
             row("Genuine / lucky catches", f"{b['genuine']} / {b['lucky']}", f"{a['genuine']} / {a['lucky']}"),
             row("Flags", b["flags"], a["flags"]),
             row("False alarms (total)", fb["total"], fa["total"]),
             row("… on TP-000", fb["control"], fa["control"]),
             row("… standing", fb["standing"], fa["standing"]),
             row("… case-specific", fb["case_specific"], fa["case_specific"]),
             row("… distinct places", fb["distinct"], fa["distinct"]),
             row("Precision", b["precision"], a["precision"]), "",
             "## Verifier decisions (all flags)", ""]
    lines += [f"- {k}: {n}" for k, n in sorted(res["decisions"].items())] or ["- none"]
    lines += ["", "## Catches lost", ""]
    lines += [f"- **{l['case_id']}** `{l['checklist_id']}` ({l['type']}): dropped by \"{l['resolved_by'][:160]}\" — {l['reason'][:200]}"
              for l in res["lost"]] or ["- none"]
    lines += ["", "## TP-000 flags vs hand labels", "",
              "| Label | Flags | Dropped |", "|---|---|---|"]
    lines += [f"| {k} | {v['flags']} | {v['dropped']} |" for k, v in sorted(res["control_by_label"].items())]
    lines += ["", "| Flag (item · file · section) | Type | Label | Decision | Resolved by / reason |", "|---|---|---|---|---|"]
    for r in res["control"]:
        k = r["key"]
        text = (r["resolved_by"] or r["reason"] or "").replace("|", "\\|").replace("\n", " ")[:180]
        lines.append(f"| {k[0]} · {k[1]} · §{k[2] or '-'} | {r['type']} | {r['label']} | {r['why']} | {text} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--cases", default=None, help="smoke | TP-000,TP-021 | ... (default: all in the run)")
    args = ap.parse_args()
    res = compare(args.run_dir, args.plan, cases=args.cases)
    suffix = f"-{args.cases}" if args.cases else ""
    (args.run_dir / f"verify{suffix}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = to_markdown(res)
    (args.run_dir / f"verify{suffix}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
