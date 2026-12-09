"""Tests for the chatbot baseline (agent/systems/baseline.py). Offline: the model answer is scripted.

Run:  uv run pytest -q
"""

import json
from pathlib import Path

import dspy
from dspy.utils.dummies import DummyLM

from agent.plan import PAGE_MARKER, PlanIndex
from agent.systems.baseline import BaselineFlag, ReviewWholePlan, WholePlanReviewer, render_plan
from bench import score as bench_score
from harness.data import load_devset

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "bench" / "cases" / "thacker_pass_clean"
TABLE_ROW = "| West WRSF | 37.2 | 5,252 |"


def test_render_plan_has_every_file_once_body_first_with_markers():
    ix = PlanIndex.load(CASES / "TP-000")
    text = render_plan(ix)
    headers = [l[len("===== FILE: "):-len(" =====")] for l in text.splitlines() if l.startswith("===== FILE: ")]
    assert headers == ix.files and headers[0] == "body.md"
    assert len(PAGE_MARKER.findall(text)) == sum(len(PAGE_MARKER.findall(ix.text(f))) for f in ix.files)
    assert "appendix_E.md" not in render_plan(PlanIndex.load(CASES / "TP-001"))


def test_checklist_comes_before_the_plan_in_the_prompt():
    assert list(ReviewWholePlan.input_fields) == ["checklist", "plan"]


def _scripted(flags):
    b = WholePlanReviewer()
    b.review = lambda **kw: dspy.Prediction(flags=flags)
    b._use_long_answers = lambda: None
    return b


def _caught(case_id, flags):
    case = bench_score.Case.from_dict(load_devset("thacker_pass_clean", case_id)[0].gold)
    return any(bench_score.hit(bench_score.Flag.from_dict(f), case) for f in flags)


def test_a_quoted_flag_is_placed_and_caught():
    flag = BaselineFlag(checklist_id="ops-designs", type="inconsistent", quote=TABLE_ROW, explanation="table vs text")
    pred = _scripted([flag])(case_dir=str(CASES / "TP-021"))
    [f] = pred.flags
    assert (f["file"], f["section"], f["pages"], f["anchor"]) == ("body.md", "3.5", [51], "quote")
    assert _caught("TP-021", pred.flags)


def test_missing_content_is_placed_by_section_and_unknown_items_become_other():
    flags = [BaselineFlag(checklist_id="rec-riparian", type="missing", file="body.md", section="§6.4", explanation="none"),
             BaselineFlag(checklist_id="made-up-item", type="missing", quote=TABLE_ROW, explanation="x")]
    pred = _scripted(flags)(case_dir=str(CASES / "TP-021"))
    assert (pred.flags[0]["section"], pred.flags[0]["anchor"]) == ("6.4", "section")
    assert pred.flags[1]["checklist_id"] == "other" and pred.value_log["unknown_items"] == 1


def test_baseline_runs_through_the_harness(tmp_path, monkeypatch):
    import harness.run as run_mod
    assert "baseline" in run_mod.systems()
    flag = BaselineFlag(checklist_id="ops-designs", type="inconsistent", quote=TABLE_ROW, explanation="x")
    monkeypatch.setattr(run_mod, "systems", lambda: {"baseline": lambda: _scripted([flag])})
    summary = run_mod.run("baseline", cases="TP-000,TP-021", name="b", runs_root=tmp_path, threads=1, quiet=True,
                          lm=DummyLM([{}], adapter=dspy.JSONAdapter()))
    assert summary["caught"] == 1 and summary["errors"] == 0
    assert json.loads((tmp_path / "b" / "TP-021.json").read_text())["system"] == "baseline"


def test_model_formatting_is_cleaned_before_the_locator():
    from agent.systems.baseline import clean_file, clean_quote, clean_section
    assert clean_quote('body.md: “| West WRSF | 37.2 |” / appendix_C.md: “other”') == "| West WRSF | 37.2 |"
    assert clean_quote('"exact words"') == "exact words" and clean_quote("") == ""
    assert clean_file("body.md; appendix_C.md") == "body.md" and clean_file("the body") == ""
    assert clean_section("body.md §3.3.4, Table 3-1; appendix_C.md §1.5.3") == "3.3.4"
    assert clean_section("6.5.9 Clay Tailings Filter Stack") == "6.5.9" and clean_section("") == ""
    flag = BaselineFlag(checklist_id="ops-designs", type="inconsistent", quote=f"“{TABLE_ROW}” / “x”",
                        file="body.md; appendix_C.md", section="§3.5 Waste Rock Storage Facilities")
    [f] = _scripted([flag])(case_dir=str(CASES / "TP-021")).flags
    assert f["anchor"] == "quote" and _caught("TP-021", [f])
