"""The plausibility check: one focused question per passage with numbers.

    "Is every number, rate, size, depth, date or design criterion here within the normal range
     for its purpose?"

Why a separate step: in most misses the systems read the planted value and called it fine. Their
judges ask whether an element is *present*; V2's CheckChunk asks about plausibility, but as one
part of a three-part task. Asked this one question on its own, luna flagged 9 of 10 planted
implausible values and passed 9 of 10 originals (Notes/Planning/Analysis_Misses.md §4).

    PlausibilityReviewer   numeric_chunks -> CheckPlausible (one call per passage) -> quote check
                           -> PickItem (one call per surviving finding) -> anchor -> report
    WithPlausibility       an existing system's report + these flags (same item, file and section: kept once)

Registered in harness/run.py as "plaus" (on its own), "v3p" (V3 over V2 + plausibility) and
"v4vp" (V3's verifier over V4.1 + plausibility).
"""

from __future__ import annotations

from pathlib import Path

import dspy
from pydantic import BaseModel

from agent.anchor import anchor
from agent.checklist import items_by_id, render_catalog
from agent.facts import numeric_chunks
from agent.plan import PlanIndex
from agent.report import FlagDraft, to_report, validate
from agent.systems.v2 import _conf, render_chunk
from agent.systems.v4 import quoted

# One line of context, written from the plan's own summary (a per-plan input). Plausibility depends
# on the setting: "claystone" matters for pit slopes, "sage-grouse" for nesting seasons.
SITE = ("An open-pit lithium mine and processing plant on BLM land in northern Humboldt County, Nevada: "
        "high desert, sagebrush steppe and sage-grouse habitat; the host rock is mostly claystone.")


def plan_site(case_dir: str) -> str:
    """The plan's one-line setting: bench/cases/<plan>/site.txt (written by bench.build_cases from the
    labels' `site:` field), or SITE (Thacker Pass) when the plan has none."""
    p = Path(case_dir).parent / "site.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else SITE


class ValueIssue(BaseModel):
    """One value a reviewer would reject."""
    quote: str          # the exact words from the passage that state the value
    normal_range: str   # what is normal for this purpose
    reason: str
    confidence: float   # 0 to 1


class CheckPlausible(dspy.Signature):
    """You review one passage of a draft Plan of Operations for a mine. Judge whether each number,
    rate, size, depth, date or design criterion in it is within the normal range for its purpose in
    mining and reclamation practice. Report only values a mining engineer or BLM reviewer would
    reject as implausible for what they describe, one finding per value, quoting the exact words
    that state it.
    - Judge only design, operating and reclamation values. Ignore citations to laws and rules,
      coordinates, sample counts and table totals, and ignore goals, targets and statements of
      intent, such as "100 percent of X will be reused", "zero emissions" or "as close to the
      reference area as possible".
    - Read the whole passage first. If it gives evidence or a basis for the value (a test, a
      site condition, a design standard), the value is not implausible unless that evidence is
      itself wrong.
    - Report only values that are clearly wrong for their purpose, not values that are merely
      low or high, or near the edge of the usual range.
    Most passages have none."""

    site: str = dspy.InputField(desc="the project and its setting")
    passage: str = dspy.InputField(desc="'file · §section · pages · heading', then the passage text")
    findings: list[ValueIssue] = dspy.OutputField(desc="usually empty")


class PickItem(dspy.Signature):
    """An implausible value was found in a mine Plan of Operations. Which ONE checklist item does it
    bear on: the requirement whose purpose the value fails to meet?"""

    finding: str = dspy.InputField(desc="where, the quoted value, its normal range and why it is implausible")
    catalog: str = dspy.InputField(desc="checklist items, one per line: 'id: requirement'")
    checklist_id: str = dspy.OutputField(desc="one id from the catalog")


def render_finding(f: dict) -> str:
    return (f"{f['file']} · §{f['section'] or '-'}\nValue: \"{f['quote']}\"\n"
            f"Normal range: {f['normal_range']}\nWhy: {f['reason']}")


class PlausibilityReviewer(dspy.Module):
    """forward(case_dir) -> dspy.Prediction(flags, report, plaus_log)."""

    name = "plaus"

    def __init__(self, threads: int = 8, min_confidence: float = 0.5, site: str | None = None):
        super().__init__()
        self.check = dspy.Predict(CheckPlausible)
        self.pick = dspy.Predict(PickItem)
        self.threads, self.min_confidence, self.site = threads, min_confidence, site   # None: the plan's own

    def forward(self, case_dir: str) -> dspy.Prediction:
        index = PlanIndex.load(case_dir)
        chunks = numeric_chunks(index)                                                    # no AI
        site = self.site or plan_site(case_dir)
        reads = self.check.batch(
            [dspy.Example(site=site, passage=render_chunk(c, index)).with_inputs("site", "passage")
             for c in chunks], num_threads=self.threads, disable_progress_bar=True, max_errors=len(chunks) + 1)

        log, keep = [], []
        failed = 0
        for c, r in zip(chunks, reads):
            if r is None:
                failed += 1
                continue
            for f in getattr(r, "findings", None) or []:
                d = f.model_dump() if hasattr(f, "model_dump") else dict(f)
                d = {"quote": (d.get("quote") or "").strip(), "normal_range": d.get("normal_range") or "",
                     "reason": d.get("reason") or "", "confidence": _conf(d.get("confidence")),
                     "file": c.file, "section": c.section, "chunk_id": c.id, "status": "implausible"}
                if d["confidence"] < self.min_confidence:
                    d["dropped"] = "low confidence"
                else:
                    ok, why = quoted(d, index)
                    d["dropped"] = None if ok else why
                log.append(d)
                if d["dropped"] is None:
                    keep.append(d)

        catalog = render_catalog()
        picks = self.pick.batch(
            [dspy.Example(finding=render_finding(d), catalog=catalog).with_inputs("finding", "catalog") for d in keep],
            num_threads=self.threads, disable_progress_bar=True, max_errors=len(keep) + 1) if keep else []
        known = items_by_id()
        placed = []
        for d, p in zip(keep, picks):
            item = (getattr(p, "checklist_id", "") or "").strip() if p is not None else ""
            d["checklist_id"] = item
            if item not in known:
                d["dropped"] = "no checklist item" if not item else f"unknown checklist item {item!r}"
                continue
            draft = FlagDraft(checklist_id=item, type="implausible", quote=d["quote"], file=d["file"],
                              section=d["section"], confidence=d["confidence"],
                              explanation=f"{d['reason']} (normal range: {d['normal_range']})")
            placed.append(anchor(draft, index))
        report = to_report(index.name, self.name, placed)
        for flag in report["flags"]:
            flag["path"] = "plausibility"
        summary = {"n_chunks": len(chunks), "failed_calls": failed, "findings": len(log),
                   "kept": len(report["flags"])}
        return dspy.Prediction(flags=report["flags"], report=report, plaus_log={"summary": summary, "findings": log})


class WithPlausibility(dspy.Module):
    """An existing system plus the plausibility check: its report and these flags, merged. A
    plausibility flag with the same item, file and section as a base flag is dropped."""

    def __init__(self, base: dspy.Module, name: str, plaus: PlausibilityReviewer | None = None):
        super().__init__()
        self.base, self.plaus, self.name = base, plaus or PlausibilityReviewer(), name

    def forward(self, case_dir: str) -> dspy.Prediction:
        a = self.base(case_dir=case_dir)
        b = self.plaus(case_dir=case_dir)
        flags, seen = [], set()
        for f in a.report["flags"] + b.report["flags"]:        # base flags keep their own path tag
            key = (f.get("checklist_id"), f.get("file"), f.get("section"))
            if key not in seen:
                seen.add(key)
                flags.append(f)
        report = {"case_id": a.report["case_id"], "system": self.name, "flags": flags}
        validate(report)
        return dspy.Prediction(flags=report["flags"], report=report, plaus_log=b.plaus_log,
                               verdicts=getattr(a, "verdicts", None), value_log=getattr(a, "value_log", None),
                               trajectories=getattr(a, "trajectories", None))
