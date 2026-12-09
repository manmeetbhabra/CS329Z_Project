# Archived: the vague cases (TP-011 to TP-020)

Shelved on 2026-12-08. The benchmark now scores only **missing**, **inconsistent** and **implausible** flaws: TP-000 plus 30 flawed cases. The review systems no longer look for vague wording.

The ten flaw specs are kept here unchanged. `answer_key_entries.json` holds their answer-key entries as they were last built.

## Why they were shelved
- **"Too vague" is the most subjective call in the benchmark.** Whether "as appropriate" or "may" makes a section deficient depends on judgment that the checklist's tests don't pin down.
- **Two cases don't fail their own checklist test.**
  - TP-019 changes "will" to "may" twice, but the answer key notes it "does not meet the item's formal vague_if".
  - TP-013 cuts §4.1 to one hedged sentence, but dust controls and their sources remain elsewhere (§3.18.1, a named dust-control plan), so pf-air-quality's test may still pass.
- **Looking for vagueness costs precision.** On the other 30 flaws, flags typed "vague" were 116–187 of each system's false alarms (luna), and 178 of the baseline's 221.

## What a fair vague case would need (future version)
- The edit must fail the item's test *as written*, with nothing elsewhere in the plan that satisfies it.
- It needs one clear place to point at. Removing a value from several sections, as TP-020 did, invites near misses.
- Some way to calibrate "too vague" is needed first, for example a few hand-labelled examples per item.

## How to restore them
1. Move `TP-0*.yaml` back to `bench/flaws/thacker_pass/`.
2. Rebuild: `uv run python -m bench.build_cases thacker_pass` and `… thacker_pass_clean`.
3. Put "vague" back into the review prompts and output types:
   - `agent/systems/v1.py` (`Problem`, `JudgeItem`), `v4.py`, `baseline.py`, `v3.py`;
   - the checklist's `deficient_if` wording.
4. Put TP-011 and TP-017 back in `harness/data.py` `SMOKE`.

`bench/build_cases.py` still accepts `type: vague`, so the specs stay valid.
