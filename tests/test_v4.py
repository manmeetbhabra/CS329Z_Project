"""Tests for V4, the ReAct agent per checklist item (agent/systems/v4.py). Offline: the model is scripted.

Run:  uv run pytest -q
"""

import json
from pathlib import Path

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from agent.checklist import items_by_id
from agent.plan import PlanIndex
from agent.systems.v4 import AGENT_TOOLS, PlanReviewerV4, quoted
from agent.tools import make_tools
from bench import score as bench_score
from harness.data import load_devset

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "bench" / "cases" / "thacker_pass_clean"
TABLE_ROW = "| West WRSF | 37.2 | 5,252 |"


def _script(quote=TABLE_ROW, status="inconsistent"):
    """One item's loop: grep the value, finish, then the answer."""
    return [{"next_thought": "find every copy", "next_tool_name": "grep", "next_tool_args": {"phrase": "37.2"}},
            {"next_thought": "seen enough", "next_tool_name": "finish", "next_tool_args": {}},
            {"reasoning": "the table and text disagree", "verdict": "problem",
             "findings": [{"status": status, "quote": quote, "file": "body.md", "section": "3.5",
                           "reason": "table vs text", "confidence": 0.9}],
             "reason": "conflict", "confidence": 0.9}]


def _one_item_reviewer():
    r = PlanReviewerV4(threads=1)
    r.items = (items_by_id()["ops-designs"],)
    return r


def _caught(case_id, flags):
    case = bench_score.Case.from_dict(load_devset("thacker_pass_clean", case_id)[0].gold)
    return any(bench_score.hit(bench_score.Flag.from_dict(f), case) for f in flags)


def test_placeholder_tools_match_the_real_ones_and_refuse_to_run():
    fake, real = make_tools(None), make_tools(CASES / "TP-000")
    assert list(fake) == list(real)
    for n in fake:
        assert (fake[n].name, fake[n].desc, fake[n].args) == (real[n].name, real[n].desc, real[n].args)
    with pytest.raises(RuntimeError):
        fake["grep"].func(phrase="37.2")


def test_read_section_is_cut_at_read_chars():
    t = make_tools(CASES / "TP-000", read_chars=200)["read_section"]
    assert len(t(file="body.md", section="3.5")) <= 200 + len("\n[... section continues ...]")


def test_each_case_gets_its_own_tools_and_shares_the_prompts():
    r = PlanReviewerV4()
    a, b = r.for_case(PlanIndex.load(CASES / "TP-000")), r.for_case(PlanIndex.load(CASES / "TP-001"))
    assert a.react is r.agent.react and a.extract is r.agent.extract and b.react is r.agent.react
    assert a.tools is not b.tools and a.tools is not r.agent.tools
    assert list(a.tools) == [*AGENT_TOOLS, "finish"]
    assert "has no headings" not in a.tools["outline"](file="appendix_E.md")     # TP-000 has Appendix E
    with pytest.raises(Exception):
        b.tools["outline"].func(file="appendix_E.md")                            # TP-001 does not
    with pytest.raises(RuntimeError):
        r.agent.tools["grep"].func(phrase="x")     # the module's own tools stay placeholders


def test_a_scripted_loop_is_placed_and_caught():
    r = _one_item_reviewer()
    with dspy.context(lm=DummyLM(_script(), adapter=dspy.JSONAdapter()), adapter=dspy.JSONAdapter()):
        pred = r(case_dir=str(CASES / "TP-021"))
    [f] = pred.flags
    assert (f["file"], f["section"], f["anchor"]) == ("body.md", "3.5", "quote")
    assert _caught("TP-021", pred.flags)
    [t] = pred.trajectories
    assert [s["tool"] for s in t["steps"]] == ["grep", "finish"] and t["n_tool_calls"] == 1 and not t["hit_cap"]
    assert "37.2" in t["steps"][0]["observation"]
    assert pred.value_log["tools_used"] == {"grep": 1, "finish": 1}


def test_quote_check():
    ix = PlanIndex.load(CASES / "TP-021")
    assert quoted({"status": "inconsistent", "quote": TABLE_ROW}, ix) == (True, "quote")
    assert quoted({"status": "inconsistent", "quote": "words that appear nowhere in this plan at all"}, ix) == (False, "quote not in the plan")
    assert quoted({"status": "missing", "quote": "", "file": "body.md", "section": "6.4"}, ix) == (True, "missing: by section")
    assert quoted({"status": "inconsistent", "quote": "", "file": "body.md", "section": "6.4"}, ix) == (False, "no quote")


def test_an_invented_quote_is_dropped_and_logged():
    r = _one_item_reviewer()
    lm = DummyLM(_script(quote="the plan says the pit is 9,000 feet deep"), adapter=dspy.JSONAdapter())
    with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
        pred = r(case_dir=str(CASES / "TP-021"))
    assert pred.flags == [] and pred.value_log["dropped_by_quote_check"] == 1
    assert pred.verdicts[0]["findings"][0]["check"] == "quote not in the plan"


def test_a_failed_loop_gives_an_error_row_and_the_others_still_report():
    r = _one_item_reviewer()
    r.items = (items_by_id()["ops-designs"], items_by_id()["rec-topsoil"])
    good = dspy.Prediction(verdict="problem", reason="x", confidence=0.9, trajectory={},
                           findings=[{"status": "inconsistent", "quote": TABLE_ROW, "file": "body.md",
                                      "section": "3.5", "reason": "x", "confidence": 0.9}])

    class Fake:
        def batch(self, inputs, **kw):
            return [None, good]
    r.for_case = lambda index: Fake()
    pred = r(case_dir=str(CASES / "TP-021"))
    assert [v["status"] for v in pred.verdicts] == ["error", "inconsistent"]
    assert len(pred.flags) == 1 and pred.value_log["failed_loops"] == 1


def test_v4_runs_through_the_harness_and_writes_trajectories(tmp_path, monkeypatch):
    import harness.run as run_mod
    assert "v4" in run_mod.systems()
    monkeypatch.setattr(run_mod, "systems", lambda: {"v4": _one_item_reviewer})   # 3 runs: the harness warms the cache with TP-000 first
    summary = run_mod.run("v4", cases="TP-000,TP-021", name="v", runs_root=tmp_path, threads=1, quiet=True,
                          lm=DummyLM(_script() * 3, adapter=dspy.JSONAdapter()))
    assert summary["errors"] == 0 and summary["caught"] == 1
    rows = [json.loads(l) for l in (tmp_path / "v" / "trajectories" / "TP-021.jsonl").read_text().splitlines()]
    assert rows[0]["item"] == "ops-designs" and rows[0]["steps"][0]["tool"] == "grep"
