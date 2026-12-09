"""Tests for V4, the ReAct agent per checklist item (agent/systems/v4.py). Offline: the model is scripted.

Run:  uv run pytest -q
"""

import json
from pathlib import Path

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from agent.checklist import items_by_id, load_checklist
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


# ----------------------------------------------------------------- arithmetic for the agent
def test_calculate_does_exact_sums_and_nothing_else():
    from agent.tools import calculate
    assert calculate("144.3 + 45.9") == "190.2"
    assert calculate("5,545.0 - 1,166.1") == "4,378.9"
    assert calculate('__import__("os").system("ls")').startswith("Error")
    assert calculate("2**100").startswith("Error") and calculate("1/0").startswith("Error")


def test_tool_results_carry_code_notes_only_where_there_is_arithmetic():
    """TP-029's Table 3-1 total no longer adds up; TP-030's §1.6 cites Appendix A's 492-entry list."""
    from agent.tools import NOTES_HEAD
    tp029 = make_tools(CASES / "TP-029")
    assert "5,995.0" in tp029["read_section"](file="body.md", section="3.3.4").split(NOTES_HEAD)[1]
    tp030 = make_tools(CASES / "TP-030")
    assert "Appendix A lists 492 entries" in tp030["grep"](phrase="unpatented lode mining claims")
    clean = make_tools(CASES / "TP-000")
    assert NOTES_HEAD not in clean["read_section"](file="body.md", section="3.3.4")
    assert NOTES_HEAD not in clean["search_plan"](query="spill contingency plan")


def test_every_item_agent_gets_the_plan_wide_code_checks():
    from agent.facts import plan_code_notes
    clean = plan_code_notes(PlanIndex.load(CASES / "TP-000")).splitlines()
    assert len(clean) == 4 and all("lists" in l and l.startswith("body.md") for l in clean)   # no self-citations
    tp029 = plan_code_notes(PlanIndex.load(CASES / "TP-029"))
    assert 'body.md §3.3.4' in tp029 and "5,995.0" in tp029


def test_v4_shows_an_items_scope_but_v1_does_not():
    from agent.checklist import items_by_id
    from agent.systems.v4 import requirement_text
    items = items_by_id()
    assert requirement_text(items["ops-description"]).endswith("Scope: " + items["ops-description"].tag_note)
    assert requirement_text(items["op-tin"]) == items["op-tin"].render()
    assert "Scope:" not in items["ops-description"].render()


# ----------------------------------------------------------------- V4.2: budget, evidence rule, backup judge
def _traj(*reads, hit_cap=False):
    return {"steps": [{"tool": "read_section", "args": {"file": f, "section": s}} for f, s in reads], "hit_cap": hit_cap}


def _missing(section="3.17", file="body.md", confidence=0.9):
    return {"status": "missing", "quote": "", "file": file, "section": section, "reason": "r", "confidence": confidence}


def test_missing_needs_a_read_of_the_section_it_names():
    from agent.systems.v4 import read_where_missing
    assert read_where_missing(_missing("3.17"), _traj(("body.md", "3.17")))
    assert read_where_missing(_missing("§3.17.2 Reclaim Ponds"), _traj(("body.md", "3.17")))     # inside it
    assert not read_where_missing(_missing("3.17"), _traj(("appendix_C.md", "3.17")))           # other file
    assert not read_where_missing(_missing("3.1"), _traj(("body.md", "3.17")))                  # not a parent
    assert not read_where_missing(_missing(""), _traj(("body.md", "3.17")))


def _row(status, findings):
    return {"item": "pf-impoundment-design", "status": status, "findings": findings, "reason": "", "confidence": 0.9}


def test_shaky_missing_goes_to_the_judge_and_needs_its_agreement():
    r = PlanReviewerV4(budget_prompt=False)
    solid, at_cap, unread = _row("missing", [_missing()]), _row("missing", [_missing()]), _row("missing", [_missing("4.5")])
    assert not r.route(solid, _traj(("body.md", "3.17")))                       # read it, finished: as-is
    assert r.route(at_cap, _traj(("body.md", "3.17"), hit_cap=True))
    assert r.route(unread, _traj(("body.md", "3.17")))
    judge_present = {"status": "present", "findings": [], "reason": "found it in §3.17", "confidence": 0.9}
    judge_missing = {"status": "missing", "findings": [_missing("3.17")], "reason": "", "confidence": 0.8}
    assert r.settle(at_cap, judge_present) == [] and at_cap["findings"][0]["route"] == "judge-dropped"
    assert len(r.settle(unread, judge_missing)) == 1 and unread["findings"][0]["route"] == "judge-kept"
    assert r.settle(solid, None) == solid["findings"]


def test_not_found_uses_the_judges_own_missing_findings():
    r = PlanReviewerV4(budget_prompt=False)
    row = _row("not_found", [])
    assert r.route(row, _traj(hit_cap=True))
    [added] = r.settle(row, {"status": "missing", "findings": [_missing("4.5", "appendix_C.md")], "reason": "", "confidence": 0.8})
    assert added["route"] == "judge-added" and added["section"] == "4.5"
    assert r.settle(_row("not_found", []), {"status": "present", "findings": [], "reason": "", "confidence": 0.9}) == []


def test_without_the_backup_nothing_is_routed():
    r = PlanReviewerV4(budget_prompt=False, backup=False)
    assert not r.route(_row("missing", [_missing()]), _traj(hit_cap=True))


def test_the_budgeted_agent_sees_steps_left_and_is_told_when_it_ran_out():
    from agent.systems.v4 import OUT_OF_STEPS, BudgetedReAct, ReviewItemBudgeted, trajectory_log
    agent = BudgetedReAct(ReviewItemBudgeted, tools=[make_tools(CASES / "TP-000")["calculate"]], max_iters=2)
    seen = {}

    def scripted(module, trajectory, **kw):
        if module is agent.extract:
            seen.update(trajectory)
            return dspy.Prediction(verdict="not_found", findings=[], reason="ran out", confidence=0.4)
        return dspy.Prediction(next_thought="add", next_tool_name="calculate", next_tool_args={"expression": "1 + 2"})
    agent._call_with_potential_trajectory_truncation = scripted
    pred = agent(requirement="r", missing_references="m", code_checks="c")
    assert seen["observation_0"].endswith("[Steps left: 1 of 2]") and seen["observation_1"].endswith("[Steps left: 0 of 2]")
    assert seen["budget"] == OUT_OF_STEPS and pred.verdict == "not_found"
    log = trajectory_log(load_checklist()[0], pred)
    assert log["hit_cap"] and log["steps"][0]["observation"] == "3"                        # suffix stripped in the log


def test_v41_prompts_are_unchanged_by_v42():
    """The ablation (v4v41, v4v-net) must replay V4.1's cached answers: same instructions, no not_found."""
    from agent.systems.v4 import ReviewItem, ReviewItemBudgeted
    assert "Keep two steps" in ReviewItem.instructions and "not_found" not in ReviewItem.instructions
    assert "Steps left" not in ReviewItem.instructions and "tool calls; every tool result" not in ReviewItem.instructions
    assert "not_found" in ReviewItemBudgeted.instructions and "Keep two steps" not in ReviewItemBudgeted.instructions
