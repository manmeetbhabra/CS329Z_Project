"""V3: V2 plus a second look at every flag (see Notes/Planning/Agent_Plan_V3.md).

    build_evidence(flag, index, search)   code: what the verifier sees (Block 1 the flagged passage,
                                          Block 2 elsewhere in the plan, chosen by flag type)
    VerifyFlag                            the only new LLM step: keep or drop, with a resolving quote
    proven_drop(answer, index)            code: a drop counts only if its quote is really in the plan
    PlanReviewerV3                        V2 -> evidence -> VerifyFlag -> proof check -> kept flags

V3 is still a pipeline: code, not the model, decides what gets read.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import dspy

from agent.anchor import longest_fragment, pick
from agent.checklist import items_by_id
from agent.plan import MIN_QUOTE_CHARS, Chunk, PlanIndex, normalize
from agent.queries import load_item_queries
from agent.report import validate
from agent.search import Passage, PlanSearch
from agent.systems.v2 import PlanReviewerV2
from agent.tools import subsections

PASSAGE_CHARS = 2500          # each passage is cut here (as for the V1 judge)
ELSEWHERE_K = 6               # at most this many passages in Block 2
_CONFLICTS = re.compile(r"\(conflicts with: (.*)\)\s*$", re.S)


# ----------------------------------------------------------------- evidence (code)
def _passage(search: PlanSearch, c: Chunk) -> Passage:
    return search._passage(c, 0.0, "")


def _render(search: PlanSearch, chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] {_passage(search, c).header()}\n{search.passage_text(_passage(search, c), PASSAGE_CHARS)}"
                       for i, c in enumerate(chunks, 1))


def _chunks_for_quote(quote: str | None, index: PlanIndex, file: str | None = None,
                      section: str | None = None) -> list[Chunk]:
    """The chunks a quote spans (its best match: the flag's file and section first)."""
    if not quote:
        return []
    hits = index.find(quote) or index.find(longest_fragment(quote))
    if not hits:
        return []
    m = pick(hits, index, prefer_file=file, prefer_section=section)
    first, last = index.chunk_at(m.file, m.start), index.chunk_at(m.file, max(m.start, m.end - 1))
    if first is None:
        return []
    return [c for c in index.chunks if c.file == m.file and first.id <= c.id <= (last or first).id]


def _with_neighbours(chunks: list[Chunk], index: PlanIndex) -> list[Chunk]:
    """The chunks plus the one before and the one after, in the same file. Chunks are split at
    page breaks, so a table that runs over a page arrives whole."""
    if not chunks:
        return []
    by_id = {c.id: c for c in index.chunks}
    lo, hi, file = chunks[0].id - 1, chunks[-1].id + 1, chunks[0].file
    return [by_id[i] for i in range(lo, hi + 1) if i in by_id and by_id[i].file == file]


def flagged_chunks(flag: dict, index: PlanIndex) -> list[Chunk]:
    """Block 1's chunks: where the quote is, or else the start of the flag's section; plus neighbours."""
    core = _chunks_for_quote(flag.get("quote"), index, flag.get("file"), flag.get("section"))
    if not core and flag.get("file") in index.files and flag.get("section"):
        core = [c for c in index.chunks if c.file == flag["file"] and c.section == flag["section"]][:1]
    return _with_neighbours(core, index)


def other_copies(explanation: str) -> list[str]:
    """The quotes the value path lists after '(conflicts with: A / B)'. -> ["A", "B"]"""
    m = _CONFLICTS.search(explanation or "")
    return [q.strip() for q in m.group(1).split(" / ") if q.strip()] if m else []


def elsewhere_chunks(flag: dict, index: PlanIndex, search: PlanSearch, exclude: set[int]) -> list[Chunk]:
    """Block 2's chunks, chosen by flag type (never a Block 1 chunk)."""
    kind, explanation = flag.get("type"), flag.get("explanation") or ""
    out: list[Chunk] = []

    def add(chunks):
        for c in chunks:
            if c.id not in exclude and c.id not in {x.id for x in out} and len(out) < ELSEWHERE_K:
                out.append(c)

    if kind == "inconsistent":
        for q in other_copies(explanation):
            add(_chunks_for_quote(q, index)[:1])
        if out:
            return out
    if kind in ("inconsistent", "implausible"):
        queries = [q for q in (flag.get("quote") or "", re.sub(_CONFLICTS, "", explanation)) if q.strip()]
    else:                                   # missing, vague (and anything else): the item's own searches
        queries = load_item_queries().get(flag.get("checklist_id"), []) or [explanation]
    if queries:
        passages = search.hybrid(queries, k=ELSEWHERE_K + len(exclude))
        add([index.chunks[p.chunk_id] for p in passages])
    return out


def render_flag(flag: dict) -> str:
    pages = ",".join(map(str, flag.get("pages") or [])) or "-"
    return "\n".join([f"type: {flag.get('type')}", f"checklist item: {flag.get('checklist_id')}",
                      f"place: {flag.get('file') or '-'} · §{flag.get('section') or '-'} · p.{pages}",
                      f"quote: {flag.get('quote') or '(none)'}", f"explanation: {flag.get('explanation') or ''}"])


def build_evidence(flag: dict, index: PlanIndex, search: PlanSearch) -> dict:
    """The verifier's four inputs for one flag, plus the chunk ids used (for logs and tests)."""
    item = items_by_id().get(flag.get("checklist_id"))
    block1 = flagged_chunks(flag, index)
    if block1:
        flagged = _render(search, block1)
        subs = subsections(index, block1[0].file, flag.get("section") or block1[0].section)
        if subs:
            flagged += f"\n\nSub-sections of §{flag.get('section') or block1[0].section}: " + "; ".join(subs)
    else:
        flagged = ("The flag points at no text in this plan (for example a document or section that is "
                   "not there).")
    block2 = elsewhere_chunks(flag, index, search, {c.id for c in block1})
    return {"requirement": item.render() if item else f"{flag.get('checklist_id')} (not a checklist item)",
            "flag": render_flag(flag), "flagged_passage": flagged,
            "elsewhere": _render(search, block2) if block2 else "No other passages found.",
            "chunk_ids": {"flagged": [c.id for c in block1], "elsewhere": [c.id for c in block2]}}


# ----------------------------------------------------------------- the judgment (LLM)
class VerifyFlag(dspy.Signature):
    """A reviewer raised this flag on a mine Plan of Operations (BLM, 43 CFR 3809). Check it.
    Drop the flag ONLY if the plan text shown resolves it:
      missing      - the required content is in the plan after all;
      vague        - the specifics the requirement asks for are given somewhere;
      inconsistent - the two values describe different things, phases or conditions;
      implausible  - the value is reasonable for what it describes, or is a stated minimum
                     rather than the design value.
    A summary of, or a reference to, a separate plan, appendix or document does not resolve that
    document's absence: only the document itself does.
    To drop, quote the resolving sentence EXACTLY as it appears in the plan.
    If the text shown does not settle it, keep the flag. Keeping is the default."""
    requirement: str = dspy.InputField(desc="the checklist item: id, requirement, applies when, too vague if")
    flag: str = dspy.InputField(desc="type, place, quote and explanation of the flag")
    flagged_passage: str = dspy.InputField(desc="the passage the flag points at, with its neighbours")
    elsewhere: str = dspy.InputField(desc="other passages of the plan on the same topic, each with its place")
    verdict: Literal["keep", "drop"] = dspy.OutputField()
    resolved_by: str = dspy.OutputField(desc="for a drop: the exact plan sentence that resolves the flag; else empty")
    reason: str = dspy.OutputField(desc="one or two sentences")


# ----------------------------------------------------------------- the drop rule (code)
def proven_drop(answer, index: PlanIndex) -> tuple[bool, str]:
    """(drop?, why). A drop needs verdict 'drop' and a resolving quote that is found in the plan
    (or whose longest '...' fragment is). Everything else keeps the flag."""
    if answer is None:
        return False, "keep: verifier error"
    if str(getattr(answer, "verdict", "") or "").strip().lower() != "drop":
        return False, "keep"
    quote = str(getattr(answer, "resolved_by", "") or "").strip().strip('"“”').strip()
    if len(normalize(quote)) < MIN_QUOTE_CHARS:
        return False, "unproven drop: no quote"
    if index.find(quote) or index.find(longest_fragment(quote)):
        return True, "drop: proven"
    return False, "unproven drop: quote not in the plan"


# ----------------------------------------------------------------- the reviewer
class PlanReviewerV3(dspy.Module):
    """V3: V2's flags, each verified. forward(case_dir) -> dspy.Prediction(flags, report, before,
    verifications, verdicts, value_log)."""

    name = "v3"

    def __init__(self, proposer: dspy.Module | None = None, threads: int = 8, name: str | None = None):
        super().__init__()
        self.proposer = proposer or PlanReviewerV2()
        if name:
            self.name = name                  # e.g. "v4v": V4.1's flags, verified
        self.verify = dspy.ChainOfThought(VerifyFlag)
        self.threads = threads

    def forward(self, case_dir: str) -> dspy.Prediction:
        before = self.proposer(case_dir=case_dir)
        index = PlanIndex.load(case_dir)
        search = PlanSearch(index)
        flags = list(before.report["flags"])
        evidence = [build_evidence(f, index, search) for f in flags]
        inputs = ("requirement", "flag", "flagged_passage", "elsewhere")
        answers = self.verify.batch(
            [dspy.Example(**{k: e[k] for k in inputs}).with_inputs(*inputs) for e in evidence],
            num_threads=self.threads, disable_progress_bar=True, max_errors=len(flags) + 1) if flags else []
        kept, log = [], []
        for f, e, a in zip(flags, evidence, answers):
            drop, why = proven_drop(a, index)
            log.append({"flag": f, "verdict": getattr(a, "verdict", None) if a is not None else None,
                        "resolved_by": getattr(a, "resolved_by", "") if a is not None else "",
                        "reason": getattr(a, "reason", "") if a is not None else "",
                        "dropped": drop, "why": why, "chunk_ids": e["chunk_ids"]})
            if not drop:
                kept.append(f)
        report = {"case_id": before.report["case_id"], "system": self.name, "flags": kept}
        validate(report)
        return dspy.Prediction(flags=kept, report=report, before=before.report, verifications=log,
                               verdicts=getattr(before, "verdicts", None), value_log=getattr(before, "value_log", None),
                               trajectories=getattr(before, "trajectories", None),
                               plaus_log=getattr(before, "plaus_log", None))
