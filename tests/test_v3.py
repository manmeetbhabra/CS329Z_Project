"""Tests for V3: the evidence builder, the drop rule, the reviewer, the run outputs and the
before/after comparison (agent/systems/v3.py, harness/verify_compare.py). Offline: V2 and the
verifier are scripted.

Run:  uv run pytest -q
"""

import json
from pathlib import Path

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from agent.plan import PAGE_MARKER, PlanIndex
from agent.queries import load_item_queries
from agent.search import PlanSearch
from agent.systems.v3 import (ELSEWHERE_K, PlanReviewerV3, build_evidence, elsewhere_chunks, flagged_chunks,
                              other_copies, proven_drop)
from bench import score as bench_score
from harness.data import load_devset

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "bench" / "cases" / "thacker_pass_clean"
WRSF_TEXT = "The West WRSF is designed with a storage capacity of approximately 32.7 M CY"


@pytest.fixture(scope="module")
def ix000():
    return PlanIndex.load(CASES / "TP-000")


@pytest.fixture(scope="module")
def s000(ix000):
    return PlanSearch(ix000)


def _flag(**kw):
    base = {"checklist_id": "ops-designs", "type": "vague", "file": "body.md", "section": "3.5", "pages": [51],
            "quote": None, "explanation": "", "anchor": "quote"}
    return {**base, **kw}


# ----------------------------------------------------------------- evidence
def test_flagged_passage_brings_the_next_page(ix000):
    """A quote at the bottom of a page: Block 1 also holds the chunk after it (the next page)."""
    for c in ix000.chunks:
        nxt = c.id + 1
        if (nxt < len(ix000.chunks) and ix000.chunks[nxt].file == c.file and ix000.chunks[nxt].pages != c.pages
                and c.file == "appendix_C.md"):
            lines = [l for l in PAGE_MARKER.sub("", ix000.chunk_text(c)).splitlines() if len(l.strip()) > 20]
            if lines and len(ix000.find(lines[-1].strip())) == 1:
                ids = [x.id for x in flagged_chunks(_flag(file=c.file, section=c.section, quote=lines[-1].strip()), ix000)]
                assert c.id in ids and nxt in ids
                return
    pytest.fail("no page-break chunk found in appendix C")


def test_flag_without_a_quote_uses_its_section(ix000):
    ids = [c.id for c in flagged_chunks(_flag(section="3.5"), ix000)]
    first = next(c for c in ix000.chunks if c.file == "body.md" and c.section == "3.5")
    assert first.id in ids


def test_flag_on_a_missing_file_has_no_flagged_passage(ix000, s000):
    e = build_evidence(_flag(type="missing", checklist_id="pf-spill", file="appendix_X.md", section=None), ix000, s000)
    assert e["chunk_ids"]["flagged"] == [] and "points at no text" in e["flagged_passage"]


def test_elsewhere_never_repeats_the_flagged_passage(ix000, s000):
    for kind in ("missing", "vague", "inconsistent", "implausible"):
        f = _flag(type=kind, quote=WRSF_TEXT, explanation="storage capacity of the West WRSF")
        e = build_evidence(f, ix000, s000)
        assert not set(e["chunk_ids"]["flagged"]) & set(e["chunk_ids"]["elsewhere"])
        assert len(e["chunk_ids"]["elsewhere"]) <= ELSEWHERE_K


def test_other_copies_are_parsed_and_found(ix000, s000):
    assert other_copies("45 vs 41 (conflicts with: over the 41-year life / Year 41)") == ["over the 41-year life", "Year 41"]
    assert other_copies("no copies here") == []
    f = _flag(type="inconsistent", file=None, section=None, explanation=f"text vs table (conflicts with: {WRSF_TEXT})")
    [c] = elsewhere_chunks(f, ix000, s000, exclude=set())
    m = ix000.find(WRSF_TEXT)[0]
    assert c.id == ix000.chunk_at(m.file, m.start).id


def test_missing_and_vague_use_the_items_own_searches(ix000, s000):
    f = _flag(type="missing", checklist_id="rec-riparian", file=None, section=None)
    got = [c.id for c in elsewhere_chunks(f, ix000, s000, exclude=set())]
    want = [p.chunk_id for p in s000.hybrid(load_item_queries()["rec-riparian"], k=ELSEWHERE_K)]
    assert got == want


def test_evidence_has_the_four_verifier_inputs(ix000, s000):
    e = build_evidence(_flag(quote=WRSF_TEXT), ix000, s000)
    assert e["requirement"].startswith("ops-designs (")
    assert "quote: " + WRSF_TEXT in e["flag"]
    assert "32.7 M CY" in e["flagged_passage"] and e["elsewhere"]


# ----------------------------------------------------------------- the drop rule
def test_drop_needs_a_quote_found_in_the_plan(ix000):
    ans = lambda verdict, q: dspy.Prediction(verdict=verdict, resolved_by=q, reason="")
    assert proven_drop(ans("drop", WRSF_TEXT), ix000) == (True, "drop: proven")
    assert proven_drop(ans("drop", f'"{WRSF_TEXT}"'), ix000)[0] is True                      # quote marks stripped
    assert proven_drop(ans("drop", "The plan commits to a 3-metre titanium fence"), ix000) == \
        (False, "unproven drop: quote not in the plan")
    assert proven_drop(ans("drop", ""), ix000) == (False, "unproven drop: no quote")
    assert proven_drop(ans("drop", "short"), ix000) == (False, "unproven drop: no quote")
    assert proven_drop(ans("drop", "made-up opening words ... " + WRSF_TEXT), ix000)[0] is True   # longest fragment
    assert proven_drop(ans("keep", WRSF_TEXT), ix000) == (False, "keep")
    assert proven_drop(None, ix000) == (False, "keep: verifier error")


# ----------------------------------------------------------------- the reviewer, scripted
class _Proposer(dspy.Module):
    def __init__(self, flags):
        super().__init__()
        self.flags = flags

    def forward(self, case_dir):
        report = {"case_id": Path(case_dir).name, "system": "v2", "flags": self.flags}
        return dspy.Prediction(flags=self.flags, report=report, verdicts=[], value_log={})


CATCH = _flag(type="inconsistent", quote="| West WRSF | 37.2 | 5,252 |", explanation="text vs table")
STANDING = _flag(checklist_id="rec-topsoil", type="vague", file="body.md", section="6.5.9", pages=[],
                 explanation="cover thickness not given")


def _scripted(flags, answer):
    v3 = PlanReviewerV3(proposer=_Proposer(flags))
    v3.verify.batch = lambda exs, **kw: [answer(e) for e in exs]
    return v3


def _caught(case_id, flags):
    case = bench_score.Case.from_dict(load_devset("thacker_pass_clean", case_id)[0].gold)
    return any(bench_score.hit(bench_score.Flag.from_dict(f), case) for f in flags)


def test_reviewer_drops_proven_flags_and_keeps_the_catch():
    def answer(e):
        if "rec-topsoil" in e.flag:
            return dspy.Prediction(verdict="drop", resolved_by=WRSF_TEXT, reason="given elsewhere")
        return dspy.Prediction(verdict="keep", resolved_by="", reason="real conflict")

    pred = _scripted([STANDING, CATCH], answer)(case_dir=str(CASES / "TP-021"))
    assert pred.flags == [CATCH] and pred.report["system"] == "v3"
    assert _caught("TP-021", pred.flags)
    assert pred.before["flags"] == [STANDING, CATCH]
    assert [v["why"] for v in pred.verifications] == ["drop: proven", "keep"]


def test_reviewer_keeps_flags_on_errors_and_unproven_drops():
    answers = iter([None, dspy.Prediction(verdict="drop", resolved_by="nowhere in this plan at all", reason="")])
    pred = _scripted([STANDING, CATCH], lambda e: next(answers))(case_dir=str(CASES / "TP-021"))
    assert pred.flags == [STANDING, CATCH]
    assert [v["why"] for v in pred.verifications] == ["keep: verifier error", "unproven drop: quote not in the plan"]


# ----------------------------------------------------------------- the harness and the comparison
def test_v3_run_writes_before_and_verifications_and_compares(tmp_path, monkeypatch):
    import harness.run as run_mod
    from harness.verify_compare import compare, to_markdown

    def make():
        def answer(e):
            if "rec-topsoil" in e.flag:
                return dspy.Prediction(verdict="drop", resolved_by=WRSF_TEXT, reason="given elsewhere")
            return dspy.Prediction(verdict="drop", resolved_by=WRSF_TEXT, reason="wrongly dropped catch")
        return _scripted([STANDING, CATCH], answer)

    monkeypatch.setattr(run_mod, "systems", lambda: {"v3": make})
    run_mod.run("v3", cases="TP-000,TP-021", name="v", runs_root=tmp_path, threads=1, quiet=True,
                lm=DummyLM([{}], adapter=dspy.JSONAdapter()))
    out = tmp_path / "v"
    assert json.loads((out / "before" / "TP-021.json").read_text())["flags"] == [STANDING, CATCH]
    assert len((out / "verifications" / "TP-021.jsonl").read_text().splitlines()) == 2
    assert json.loads((out / "TP-021.json").read_text())["flags"] == []

    res = compare(out)
    assert res["before"]["caught"] == ["TP-021"] and res["after"]["caught"] == []
    assert [l["case_id"] for l in res["lost"]] == ["TP-021"]
    assert res["before"]["false_alarms"]["control"] == 2 and res["after"]["false_alarms"]["control"] == 0
    assert {r["label"] for r in res["control"]} >= {"debatable"}                 # rec-topsoil §6.5.9 is labelled
    assert "Catches lost" in to_markdown(res)


def test_control_labels_load_and_agent_code_never_reads_them():
    from harness.verify_compare import load_labels
    labels = load_labels()
    assert ("op-claims", "appendix_A.md", None) in labels and ("ops-maps", "appendix_C.md", "1.5") in labels
    for p in (ROOT / "agent").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "control_flags" not in text and "bench/labels" not in text and "answer_key" not in text, p
