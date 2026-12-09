"""The chatbot baseline: the whole plan and the checklist in one prompt (Notes/Planning/Agent_Plan_Baseline.md).

    render_plan(index)     every file of the case, body first, page markers kept
    ReviewWholePlan        ONE LLM call per case: instructions + checklist + whole plan -> flags
    WholePlanReviewer      places the flags with the shared locator and writes the usual report

No search, no chunking, no second look. Only the locator and the report format are shared with
V1-V3, so the score measures what the model found.
"""

from __future__ import annotations

import re
from typing import Literal

import dspy
from pydantic import BaseModel, Field

from agent.anchor import anchor
from agent.checklist import load_checklist
from agent.plan import PlanIndex
from agent.report import FlagDraft, to_report

MAX_TOKENS = 16000            # a thorough answer can list dozens of flags


def render_plan(index: PlanIndex) -> str:
    """Every file of the case, in the index's order (body first), each under a header:
    "===== FILE: body.md =====\\n<!-- page 1 | printed … -->\\n# Thacker Pass …\\n\\n===== FILE: appendix_A.md =====\\n…" """
    return "\n\n".join(f"===== FILE: {f} =====\n{index.text(f).strip()}" for f in index.files)


def render_checklist() -> str:
    return "\n\n".join(i.render() for i in load_checklist())


class BaselineFlag(BaseModel):
    checklist_id: str = Field(description="one checklist id, e.g. rec-topsoil")
    type: Literal["missing", "inconsistent", "implausible"]        # vagueness is out of scope (2026-12-08)
    quote: str = Field("", description="ONE exact passage copied from the plan, without quotation marks; empty for missing content")
    file: str = Field("", description="ONE file name, e.g. body.md")
    section: str = Field("", description="the section number only, e.g. 3.5 (no title)")
    explanation: str = ""


_QUOTE_MARKS = "\"'“”‘’«»"
_SECTION = re.compile(r"(\d+(?:\.\d+)*)")
_FILE = re.compile(r"[\w.-]+\.md")


def clean_quote(q: str) -> str:
    """The first quote of a reply that joins several ('“A” / “B”'), with any 'file.md:' label and
    the quotation marks removed. clean_quote('body.md: “A …” / appendix_C.md: “B”') -> 'A …'"""
    q = (q or "").strip()
    q = re.split(r"[”\"]\s*/\s*(?:[\w.-]+\.md:\s*)?[“\"]", q)[0]
    q = re.sub(r"^[\w.-]+\.md:\s*", "", q)
    return q.strip().strip(_QUOTE_MARKS).strip()


def clean_file(f: str) -> str:
    """The first file name in 'body.md; appendix_C.md' -> 'body.md'."""
    m = _FILE.search(f or "")
    return m.group(0) if m else ""


def clean_section(s: str) -> str:
    """The first section number: 'body.md §3.3.4, Table 3-1; …' -> '3.3.4'; '6 Reporting' -> '6'."""
    s = re.sub(r"[\w.-]+\.md", " ", s or "")
    m = _SECTION.search(s)
    return m.group(1) if m else ""


class ReviewWholePlan(dspy.Signature):
    """You review a draft mine Plan of Operations before it goes to the BLM (43 CFR 3809).
    Check the plan against every checklist item, judging three things for each, each on its own:
    is the required content present (the item's "missing if" line is the test for this only); do
    the values the plan gives agree wherever they appear (flag 'inconsistent' if two places
    disagree); and is each value plausible (flag 'implausible' if no mining engineer or BLM reviewer
    would accept it). An item whose content is all present can still be inconsistent or
    implausible. Do not flag wording for being hedged, soft or not specific enough.
    Report each problem once, tagged with ONE checklist item,
    with an exact quote from the plan (or, for missing content, the file and section where it belongs).
    A plan with no problems is possible; do not invent problems."""
    checklist: str = dspy.InputField(desc="the 51 checklist items, each with id, requirement, applies when, missing if")
    plan: str = dspy.InputField(desc="the whole plan: every file, with page markers")
    flags: list[BaselineFlag] = dspy.OutputField(desc="every problem found, each once; may be empty")


class WholePlanReviewer(dspy.Module):
    """The baseline. forward(case_dir) -> dspy.Prediction(flags, report, value_log)."""

    name = "baseline"

    def __init__(self, max_tokens: int = MAX_TOKENS):
        super().__init__()
        self.review = dspy.Predict(ReviewWholePlan)
        self.max_tokens = max_tokens

    def _use_long_answers(self) -> None:
        """A copy of the configured LM with more output room, leaving the shared LM untouched (V2's pattern)."""
        base = dspy.settings.lm
        if base is None or not hasattr(base, "copy") or (getattr(base, "kwargs", {}) or {}).get("max_tokens", 0) >= self.max_tokens:
            return
        if getattr(self, "_long_lm_for", None) is not base:
            self._long_lm, self._long_lm_for = base.copy(max_tokens=self.max_tokens), base
        self.review.set_lm(self._long_lm)

    def forward(self, case_dir: str) -> dspy.Prediction:
        self._use_long_answers()
        index = PlanIndex.load(case_dir)
        out = self.review(checklist=render_checklist(), plan=render_plan(index))
        raw = list(getattr(out, "flags", None) or [])
        drafts = []
        for f in raw:
            d = f.model_dump() if hasattr(f, "model_dump") else dict(f)
            drafts.append(FlagDraft(checklist_id=(d.get("checklist_id") or "").strip(), type=d["type"],
                                    quote=clean_quote(d.get("quote")) or None,
                                    file=clean_file(d.get("file")) or None,
                                    section=clean_section(str(d.get("section") or "")) or None,
                                    explanation=(d.get("explanation") or "").strip()))
        placed = [anchor(d, index) for d in drafts]
        report = to_report(index.name, self.name, placed)
        log = {"n_flags_raw": len(raw), "anchors": [p.how for p in placed],
               "unknown_items": sum(f["checklist_id"] == "other" for f in report["flags"])}
        return dspy.Prediction(flags=report["flags"], report=report, value_log=log)
