"""Tests for the plausibility check (agent/systems/plausibility.py). Offline: the model calls are faked.

Run:  uv run pytest -q
"""

from pathlib import Path

import dspy

from agent.facts import numeric_chunks
from agent.plan import PlanIndex
from agent.systems.plausibility import PlausibilityReviewer, ValueIssue, WithPlausibility
from bench import score as bench_score
from harness.data import load_devset

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "bench" / "cases" / "thacker_pass_clean"
PLUG = "within the top six inches"          # TP-037's planted value, in body.md §6.8


class Fake:
    """Stands in for a dspy predictor: .batch returns fixed answers (None = a failed call)."""

    def __init__(self, answer_for):
        self.answer_for, self.calls = answer_for, []

    def batch(self, examples, **kw):
        self.calls.append(examples)
        return [self.answer_for(ex) for ex in examples]


def _issue(quote, confidence=0.9):
    return dspy.Prediction(findings=[ValueIssue(quote=quote, normal_range="the top 20 feet or more",
                                                reason="far too shallow to seal a hole", confidence=confidence)])


def _reviewer(check, item="rec-drill-holes"):
    r = PlausibilityReviewer(threads=1)
    r.check = Fake(check)
    r.pick = Fake(lambda ex: dspy.Prediction(checklist_id=item))
    return r


def _caught(case_id, flags):
    case = bench_score.Case.from_dict(load_devset("thacker_pass_clean", case_id)[0].gold)
    return any(bench_score.hit(bench_score.Flag.from_dict(f), case) for f in flags)


def test_a_planted_value_is_placed_and_caught():
    r = _reviewer(lambda ex: _issue(PLUG) if PLUG in ex.passage else dspy.Prediction(findings=[]))
    pred = r(case_dir=str(CASES / "TP-037"))
    [f] = pred.flags
    assert (f["checklist_id"], f["type"], f["file"], f["section"]) == ("rec-drill-holes", "implausible", "body.md", "6.8")
    assert f["path"] == "plausibility" and _caught("TP-037", pred.flags)
    assert len(r.check.calls[0]) == len(numeric_chunks(PlanIndex.load(CASES / "TP-037")))   # one call per passage
    assert len(r.pick.calls[0]) == 1                                                          # only for findings


def test_an_invented_quote_or_low_confidence_or_unknown_item_is_dropped_and_logged():
    first = {}

    def check(ex):                                   # three findings on the first passage only
        if first:
            return dspy.Prediction(findings=[])
        first["done"] = True
        return dspy.Prediction(findings=[*_issue("the pit is 9,000 feet deep").findings,
                                         *_issue(PLUG, confidence=0.2).findings])
    pred = _reviewer(check)(case_dir=str(CASES / "TP-037"))
    assert pred.flags == []
    assert [d["dropped"] for d in pred.plaus_log["findings"]] == ["quote not in the plan", "low confidence"]

    r = _reviewer(lambda ex: _issue(PLUG) if PLUG in ex.passage else dspy.Prediction(findings=[]), item="not-an-item")
    pred = r(case_dir=str(CASES / "TP-037"))
    assert pred.flags == [] and pred.plaus_log["findings"][0]["dropped"] == "unknown checklist item 'not-an-item'"


def test_a_failed_call_gives_no_flag_and_the_other_passages_still_report():
    calls = {"n": 0}

    def check(ex):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return _issue(PLUG) if PLUG in ex.passage else dspy.Prediction(findings=[])
    pred = _reviewer(check)(case_dir=str(CASES / "TP-037"))
    assert pred.plaus_log["summary"]["failed_calls"] == 1 and len(pred.flags) == 1


def test_with_plausibility_merges_and_drops_repeats():
    base_flag = {"checklist_id": "rec-drill-holes", "type": "missing", "file": "body.md", "section": "6.8",
                 "pages": [], "explanation": "x", "path": "checklist"}
    other = {**base_flag, "checklist_id": "rec-topsoil", "section": "6.4.1"}

    class Base(dspy.Module):
        def forward(self, case_dir):
            return dspy.Prediction(report={"case_id": "TP-037", "system": "b", "flags": [base_flag, other]},
                                   verdicts=["v"])
    plaus = _reviewer(lambda ex: _issue(PLUG) if PLUG in ex.passage else dspy.Prediction(findings=[]))
    pred = WithPlausibility(Base(), "bp", plaus=plaus)(case_dir=str(CASES / "TP-037"))
    assert [f["path"] for f in pred.flags] == ["checklist", "checklist"]     # the repeat at §6.8 is kept once
    assert pred.report["system"] == "bp" and pred.verdicts == ["v"] and pred.plaus_log["summary"]["kept"] == 1


def test_plaus_runs_through_the_harness_and_writes_its_log(tmp_path, monkeypatch):
    import harness.run as run_mod
    assert {"plaus", "v3p", "v4vp"} <= set(run_mod.systems())
    monkeypatch.setattr(run_mod, "systems", lambda: {"plaus": lambda: _reviewer(
        lambda ex: _issue(PLUG) if PLUG in ex.passage else dspy.Prediction(findings=[]))})
    summary = run_mod.run("plaus", cases="TP-000,TP-037", name="p", runs_root=tmp_path, threads=1, quiet=True,
                          lm=dspy.utils.dummies.DummyLM([]))
    assert summary["errors"] == 0 and summary["caught"] == 1
    assert (tmp_path / "p" / "plausibility" / "TP-037.json").exists()


def test_site_line_comes_from_the_plan_folder(tmp_path):
    """bench/cases/<plan>/site.txt gives the plan's setting; without it, the Thacker Pass line."""
    from agent.systems.plausibility import SITE, plan_site
    case = tmp_path / "RB-000"
    case.mkdir()
    assert plan_site(str(case)) == SITE
    (tmp_path / "site.txt").write_text("An open-pit gold mine with heap leach.\n")
    assert plan_site(str(case)) == "An open-pit gold mine with heap leach."
