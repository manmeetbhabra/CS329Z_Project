"""V4: a tool-using agent per checklist item. V1 searched with fixed queries and judged once; V4's
agent (dspy.ReAct) decides what to search, what to read and when it has seen enough.

    from agent.config import configure
    from agent.systems.v4 import PlanReviewerV4
    configure("dev")
    pred = PlanReviewerV4()(case_dir="bench/cases/thacker_pass_clean/TP-021")
    pred.flags          # report flags, placed by the locator
    pred.verdicts       # one row per item (V1's format), plus the quote check's decisions
    pred.trajectories   # per item: each tool call, its arguments and the start of its result

Per case: 51 ReAct loops in parallel, one per checklist item, each with five plan tools (search_plan,
grep, read_section, outline, calculate), the missing references and the code checks as inputs, and at
most MAX_STEPS steps (10), then one answer in V1's format (verdict +
findings). A finding is kept only if its quote is in the plan (or, for 'missing' with no quote, its
file and section exist); the locator places it and to_report writes the report.

The agent is built once with placeholder tools (agent.tools.make_tools(None)) so its prompts live on
the module (for saving and a later optimizer); each case runs a shallow copy holding that case's
real tools. Cases run in parallel never share a tool dict. See Notes/Planning/Agent_Plan_V4.md.

V4.1 (2026-12-08), after V4.0 on luna (Agent_Plan_V4.md §7.3) used grep 10 times in ~2,000 loops and
caught 2 of 10 inconsistencies: cross-checking is a routine step ("grep the facility's or quantity's
name ... check that the values agree"), not only after a conflict is suspected; 8 steps instead of 6
(30 of 51 loops had used all 6 on reading).
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Literal

import dspy

from agent.anchor import anchor, longest_fragment
from agent.checklist import Item, load_checklist
from agent.plan import PlanIndex
from agent.report import FlagDraft, to_report
from agent.search import PlanSearch
from agent.systems.baseline import clean_quote
from agent.systems.v1 import Finding, JudgeItem, PlanReviewer, Verdict, verdict_row
from agent.facts import plan_code_notes
from agent.tools import make_tools, render_missing_refs

MAX_STEPS = 10                  # tool calls per item, at most (then ReAct writes its answer). V4.0 used 6,
                                # V4.1 8, the main V4 (V4.1 + arithmetic + safety net) 10
BUDGET_STEPS = 8                # V4.2's budget-aware agent (an ablation): it sees its steps, so 8 again
V4Verdict = Literal["present", "problem", "not_applicable", "not_found"]   # V4.2: "not_found" = search ran short
READ_CHARS = 4000               # read_section's answer is cut here (a cost cap)
AGENT_TOOLS = ("search_plan", "grep", "read_section", "outline", "calculate")   # missing refs, code checks: inputs
OBSERVATION_LOG_CHARS = 300     # how much of each tool result the trajectory log keeps


def _agent_instructions(budget: bool = False) -> str:
    """V1's judge instructions, with the parts about 'the passages shown' rewritten for an agent that
    looks for itself. Each replacement must apply, so the two systems' shared knowledge can't drift.
    budget=True (V4.2): the agent is told its step budget, may answer not_found, and 'missing' needs
    a read of the section that should hold the content."""
    text = JudgeItem.__doc__
    edits = [
        ("against ONE requirement, using the numbered passages shown and the plan map.",
         "against ONE requirement. You cannot see the plan: use the tools to look."),
        ("The passages are only parts of a long plan: use the plan map and each passage's\n"
         "    'Sub-sections' line - if a section that would hold the details exists (e.g. an introduction says\n"
         "    specifics follow in sub-sections, or a list names a facility that has its own section), do not\n"
         "    call it missing just because those details are not among the passages.",
         "The plan is long: if a section that would hold the details exists (e.g. an introduction says\n"
         "    specifics follow in sub-sections, or a list names a facility that has its own section), read it\n"
         "    before calling anything missing."),
        ("conflicts with another passage", "conflicts with another place in the plan"),
        ("copy a short phrase or sentence word for word from one passage",
         "copy a short phrase or sentence word for word from one tool result"),
        ("Give the file and section number of that passage.",
         "Give the file and section number of that passage."
         "\n\n    How to look: search for what the requirement asks for and read the sections that should hold it."
         "\n    Then cross-check: a plan states the same value in several places (text, tables, appendices), and"
         "\n    one copy can disagree. For the key values you rely on (a capacity, area, volume, height, slope,"
         "\n    rate, depth or date), grep the facility's or quantity's name (e.g. 'West WRSF', 'pit depth') to"
         "\n    find the other places that state it, and check that the values agree."
         "\n\n    Check the arithmetic too; models misjudge sums, so never add numbers in your head:"
         "\n    - code_checks lists problems that code already found. If one is in a section that holds"
         "\n      this requirement's content, read that section and report the problem if it holds."
         "\n    - For each total stated in the passages you read for this requirement (an amount generated,"
         "\n      disturbed, stored or owned, or a count of claims, wells or sites), grep the thing it totals"
         "\n      to find the amounts it is made of, add them with calculate, and compare. Keep two steps for"
         "\n      this before you finish."
         "\n    Finish once you can give a verdict, and quote only what a tool showed you."),
    ]
    if budget:
        edits += [
            ("      not_applicable - the requirement's 'Applies when' condition is false for this project.",
             "      not_applicable - the requirement's 'Applies when' condition is false for this project;"
             "\n      not_found      - your steps ran out before you could find where the content would be."),
            ("read the sections that should hold it.",
             "read the sections that should hold it."
             f"\n    You have {BUDGET_STEPS} tool calls; every tool result ends with how many are left. Spend about half"
             "\n    finding the content, keep the rest for cross-checking values and totals, and settle your"
             "\n    verdict before you run out."),
            ("add them with calculate, and compare. Keep two steps for"
             "\n      this before you finish.",
             "add them with calculate, and compare."),
            ("\n    Finish once you can give a verdict, and quote only what a tool showed you.",
             "\n\n    'missing' means you read the section that should hold the content (name its file and"
             "\n    section) and it is not there. If you could not find where the content would be before your"
             "\n    steps ran out, answer not_found: that is not a deficiency, and a second reviewer will look."
             "\n    Finish once you can give a verdict, and quote only what a tool showed you."),
        ]
    for old, new in edits:
        assert old in text, f"V1's JudgeItem changed; update V4's edit: {old[:60]!r}"
        text = text.replace(old, new)
    return text


def requirement_text(item: Item) -> str:
    """The item as V4's agent sees it: Item.render(), plus its catalog tag note as a 'Scope:' line
    when it has one, so the agent knows which findings are its own (e.g. ops-description owns
    wrong facility sizes, quantities and acreages, so it acts on a Table 3-1 total that doesn't add up)."""
    return item.render() + (f"\nScope: {item.tag_note}" if item.tag_note else "")


class ReviewItem(dspy.Signature):
    requirement: str = dspy.InputField(desc="the requirement: id, citation, text, applies when, missing if, and for some items its scope")
    missing_references: str = dspy.InputField(desc="references in this plan to sections or appendices that do not exist")
    code_checks: str = dspy.InputField(desc="code's exact arithmetic on the whole plan: table totals that don't add up, and how many entries a cited list appendix has (compare it with any count stated where it is cited)")
    verdict: Verdict = dspy.OutputField()
    findings: list[Finding] = dspy.OutputField(desc="the deficiencies; empty unless verdict is 'problem'")
    reason: str = dspy.OutputField(desc="one or two sentences on the verdict")
    confidence: float = dspy.OutputField(desc="0 to 1: how sure you are of the verdict")


ReviewItem = ReviewItem.with_instructions(_agent_instructions())


class ReviewItemBudgeted(dspy.Signature):
    """V4.2's signature: ReviewItem with the not_found verdict and the budget instructions."""
    requirement: str = dspy.InputField(desc="the requirement: id, citation, text, applies when, missing if, and for some items its scope")
    missing_references: str = dspy.InputField(desc="references in this plan to sections or appendices that do not exist")
    code_checks: str = dspy.InputField(desc="code's exact arithmetic on the whole plan: table totals that don't add up, and how many entries a cited list appendix has (compare it with any count stated where it is cited)")
    verdict: V4Verdict = dspy.OutputField()
    findings: list[Finding] = dspy.OutputField(desc="the deficiencies; empty unless verdict is 'problem'")
    reason: str = dspy.OutputField(desc="one or two sentences on the verdict")
    confidence: float = dspy.OutputField(desc="0 to 1: how sure you are of the verdict")


ReviewItemBudgeted = ReviewItemBudgeted.with_instructions(_agent_instructions(budget=True))

STEPS_LEFT = re.compile(r"\n\[Steps left: \d+ of \d+\]$")
OUT_OF_STEPS = "The step budget ran out before you called finish."


class BudgetedReAct(dspy.ReAct):
    """dspy.ReAct (3.4.1's loop, copied) that tells the agent its budget: each tool result ends with
    '[Steps left: n of N]', and if the loop ends without 'finish' the trajectory says so before the
    answer is extracted, so 'I ran out' is not written up as 'it is missing'."""

    def forward(self, **input_args):
        trajectory = {}
        max_iters = input_args.pop("max_iters", self.max_iters)
        finished = False
        for idx in range(max_iters):
            try:
                pred = self._call_with_potential_trajectory_truncation(self.react, trajectory, **input_args)
            except Exception as err:        # context window / no valid tool: end the loop, as ReAct does
                trajectory[f"error_{idx}"] = f"Ending the trajectory: {type(err).__name__}"
                break
            trajectory[f"thought_{idx}"] = pred.next_thought
            trajectory[f"tool_name_{idx}"] = pred.next_tool_name
            trajectory[f"tool_args_{idx}"] = pred.next_tool_args
            try:
                obs = self.tools[pred.next_tool_name](**pred.next_tool_args)
            except Exception as err:
                obs = f"Execution error in {pred.next_tool_name}: {err}"
            if pred.next_tool_name == "finish":
                trajectory[f"observation_{idx}"] = obs
                finished = True
                break
            trajectory[f"observation_{idx}"] = f"{obs}\n[Steps left: {max_iters - idx - 1} of {max_iters}]"
        if not finished:
            trajectory["budget"] = OUT_OF_STEPS
        extract = self._call_with_potential_trajectory_truncation(self.extract, trajectory, **input_args)
        return dspy.Prediction(trajectory=trajectory, **extract)


def _section_number(s: str | None) -> str:
    """'§3.10 Process Plant' -> '3.10';  '' -> ''"""
    m = re.match(r"\s*§?\s*(\d+(?:\.\d+)*)", s or "")
    return m.group(1) if m else ""


def _near(a: str, b: str) -> bool:
    """The same section, or one inside the other: '3.17' ~ '3.17.2' ~ '3'."""
    return bool(a and b) and (a == b or a.startswith(b + ".") or b.startswith(a + "."))


def read_where_missing(finding: dict, trajectory: dict) -> bool:
    """The evidence rule: a 'missing' finding names the file and section that should hold the content,
    and the agent read that section (read_section, same file, that section or one inside/around it).
    A finding without a section never passes."""
    sec = _section_number(finding.get("section"))
    return any(st["tool"] == "read_section" and (st.get("args") or {}).get("file") == finding.get("file")
               and _near(_section_number((st.get("args") or {}).get("section")), sec)
               for st in trajectory.get("steps", []))


def quoted(finding: dict, index: PlanIndex) -> tuple[bool, str]:
    """The quote check: keep a finding only if what it asserts is really in the plan.
    -> (True, "quote") | (True, "missing: by section") | (False, "quote not in the plan") | (False, "no quote")"""
    q = finding.get("quote") or ""
    if q:
        if index.find(q) or index.find(longest_fragment(q)):
            return True, "quote"
        return False, "quote not in the plan"
    f, s = finding.get("file") or "", (finding.get("section") or "").lstrip("§ ").strip()
    if finding.get("status") == "missing" and f in index.files and s and index.section_exists(f, s):
        return True, "missing: by section"
    return False, "no quote"


def trajectory_log(item: Item, pred) -> dict:
    """One item's loop as a plain dict: {"item", "steps": [{"tool", "args", "observation"}], "hit_cap"}."""
    t = getattr(pred, "trajectory", None) or {}
    steps, i = [], 0
    while f"tool_name_{i}" in t:
        steps.append({"tool": t[f"tool_name_{i}"], "args": t.get(f"tool_args_{i}"),
                      "observation": STEPS_LEFT.sub("", str(t.get(f"observation_{i}", "")))[:OBSERVATION_LOG_CHARS]})
        i += 1
    finished = bool(steps) and steps[-1]["tool"] == "finish"
    return {"item": item.id, "steps": steps, "n_tool_calls": len(steps) - finished,
            "hit_cap": not finished, "failed": pred is None}


class PlanReviewerV4(dspy.Module):
    """V4. forward(case_dir) -> dspy.Prediction(flags, report, verdicts, trajectories, value_log).

    The main V4 (defaults, 2026-12-09): V4.1 + arithmetic, 10 steps, with the safety net (backup=True:
    the evidence rule and V1's judge as a blind second opinion on shaky 'missing').
    Ablations: backup=False is V4.1 + arithmetic alone (v4v41); budget_prompt=True with
    max_steps=BUDGET_STEPS is V4.2's budget-aware agent (BudgetedReAct, the not_found verdict; v4v42)."""

    name = "v4"

    def __init__(self, max_steps: int = MAX_STEPS, threads: int = 8, min_confidence: float = 0.5,
                 budget_prompt: bool = False, backup: bool = True):
        super().__init__()
        placeholders = make_tools(None)
        react = BudgetedReAct if budget_prompt else dspy.ReAct
        signature = ReviewItemBudgeted if budget_prompt else ReviewItem
        self.agent = react(signature, tools=[placeholders[n] for n in AGENT_TOOLS], max_iters=max_steps)
        self.backup = PlanReviewer() if backup else None      # V1's judge, with V2's settings (shared cache)
        self.items: tuple[Item, ...] = load_checklist()
        self.threads, self.min_confidence = threads, min_confidence

    def for_case(self, index: PlanIndex) -> dspy.ReAct:
        """A shallow copy of the agent: the same react/extract predictors (prompts), this case's tools."""
        agent = copy.copy(self.agent)
        real = make_tools(index, read_chars=READ_CHARS)
        agent.tools = {**{n: real[n] for n in AGENT_TOOLS}, "finish": self.agent.tools["finish"]}
        return agent

    def route(self, row: dict, trajectory: dict) -> bool:
        """Mark each finding's route (as-is / judge) and say whether this item needs the backup judge:
        a 'missing' finding from an agent that hit the step cap or never read the section it names
        (read_where_missing), or a not_found verdict."""
        needs = False
        for f in row["findings"]:
            f["route"] = "as-is"
            if (self.backup is not None and f["status"] == "missing" and f["confidence"] >= self.min_confidence
                    and (trajectory["hit_cap"] or not read_where_missing(f, trajectory))):
                f["route"] = "judge"
                needs = True
        return needs or (self.backup is not None and row["status"] == "not_found")

    @staticmethod
    def settle(row: dict, judged: dict | None) -> list[dict]:
        """Apply the judge's verdict to one item's findings -> the findings to keep. A routed 'missing'
        is kept only if the judge also finds something missing; on not_found, the judge's own
        'missing' findings are used."""
        judge_missing = [g for g in (judged or {}).get("findings", []) if g["status"] == "missing"]
        if judged is not None:
            row["judge"] = {"status": judged["status"], "reason": judged["reason"], "confidence": judged["confidence"]}
        keep = []
        for f in row["findings"]:
            if f.get("route") == "judge":
                f["route"] = "judge-kept" if judge_missing else "judge-dropped"
                if not judge_missing:
                    f["check"] = "judge disagreed"
                    continue
            keep.append(f)
        if row["status"] == "not_found":
            for g in judge_missing:
                added = {**g, "quote": clean_quote(g["quote"]), "route": "judge-added"}
                row["findings"].append(added)
                keep.append(added)
        return keep

    def forward(self, case_dir: str) -> dspy.Prediction:
        index = PlanIndex.load(case_dir)
        search = PlanSearch(index)
        refs = render_missing_refs(search.missing_refs())
        agent = self.for_case(index)
        checks = plan_code_notes(index)
        inputs = [dspy.Example(requirement=requirement_text(i), missing_references=refs, code_checks=checks
                               ).with_inputs("requirement", "missing_references", "code_checks")
                  for i in self.items]
        answers = agent.batch(inputs, num_threads=self.threads, disable_progress_bar=True, max_errors=len(inputs))
        rows, trajectories, routed = [], [], []
        for item, a in zip(self.items, answers):
            row = verdict_row(item, a, [])
            for f in row["findings"]:
                f["quote"] = clean_quote(f["quote"])
            t = trajectory_log(item, a)
            if self.route(row, t):
                routed.append(item)
            rows.append(row)
            trajectories.append(t)
        judged = self.backup.judge_items(index, search, routed) if routed else {}   # V1's judge, routed items only

        placed = []
        dropped = kept = 0
        for item, row in zip(self.items, rows):
            for f in self.settle(row, judged.get(item.id)):
                if f["confidence"] < self.min_confidence:
                    f["check"] = "below confidence"
                    continue
                ok, why = quoted(f, index)
                f["check"] = why
                if not ok:
                    dropped += 1
                    continue
                kept += 1
                draft = FlagDraft(checklist_id=item.id, type=f["status"], quote=f["quote"] or None,
                                  file=f["file"] or None, section=f["section"] or None,
                                  explanation=f["reason"], confidence=f["confidence"])
                p = anchor(draft, index)
                f["placed"] = {"how": p.how, "file": p.location.file if p.location else None,
                               "section": p.location.section if p.location else None}
                placed.append(p)
        report = to_report(index.name, self.name, placed)
        calls = [t["n_tool_calls"] for t in trajectories if not t["failed"]]
        tools_used: dict[str, int] = {}
        for t in trajectories:
            for st in t["steps"]:
                tools_used[st["tool"]] = tools_used.get(st["tool"], 0) + 1
        summary = {"kept": kept, "dropped_by_quote_check": dropped,
                   "failed_loops": sum(t["failed"] for t in trajectories),
                   "hit_cap": sum(t["hit_cap"] and not t["failed"] for t in trajectories),
                   "mean_tool_calls": round(sum(calls) / len(calls), 2) if calls else 0.0,
                   "tools_used": tools_used,
                   "verdicts": dict(Counter(r["status"] for r in rows)),
                   "judge_calls": len(routed),
                   "routes": dict(Counter(f.get("route", "-") for r in rows for f in r["findings"]))}
        return dspy.Prediction(flags=report["flags"], report=report, verdicts=rows,
                               trajectories=trajectories, value_log=summary)
