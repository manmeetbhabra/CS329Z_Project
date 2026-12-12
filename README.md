# Mine Plan Review Agent

LLM systems that review a draft mine permit application before it is submitted.

**Context.**
- To build a mine on U.S. federal land, a mining company submits a **Plan of Operations** to the Bureau of Land Management (BLM).
- The plan is a document of several hundred pages describing the mine, how it will be monitored, and how the land will be restored afterward.
- Federal rules (43 CFR 3809) list what a plan must contain. Plans with missing or inconsistent content get sent back, and each round trip can add months to permitting.

**What the systems do.**
- Read a plan and check it against a 51-item checklist derived from those rules ([knowledge/checklist.yaml](knowledge/checklist.yaml)).
- Flag content that is **missing**, **inconsistent** or **implausible**.
- Cite each flag to the file, section and page of the plan, so a reviewer can fix the problem before the agency sees it.

## Quickstart

**Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/), and an [OpenRouter](https://openrouter.ai) API key.

```bash
git clone https://github.com/manmeetbhabra/CS329Z_Project.git && cd CS329Z_Project
uv sync                      # installs everything into .venv
cp .env.example .env         # then paste your OPENROUTER_API_KEY into .env
```

**1. Check the install.** This is free and makes no API calls.

```bash
uv run pytest -q                                     # 197 tests
uv run python -m bench.score robertson_clean --oracle   # scorer self-check: recall 1.0, precision 1.0
```

**2. Run the main system on one case.**
- The system is main V4 + verifier + check (`v4vp`).
- The case is RB-001, the test plan's first planted flaw.
- It costs about $0.10–0.50 of API usage and takes a few minutes.

```bash
uv run python -m harness.run v4vp --plan robertson_clean --cases RB-001 --name quick --score
```

**What it writes to `runs/quick/`:**
- `RB-001.json`: the report, a list of flags. Each flag has a checklist item, a problem type, a file, a section, pages, the exact quote and an explanation.
- `scores.md`: whether the planted flaw was caught, and how many false alarms there were.
- `verdicts/` and `trajectories/`: what each step decided, including the agent's tool calls.

**Other useful variants:**
- To run on the dev plan instead: `--plan thacker_pass_clean --cases TP-021`.
- To include the clean control, list several cases: `--cases RB-000,RB-001`.

## The systems

**Model:** every system uses `gpt-6-luna` through OpenRouter at temperature 0. `--model strong` switches to `gpt-6-sol`.

| Key | System (name in the paper) | What it does |
|---|---|---|
| `baseline` | Baseline | The whole plan and checklist in one prompt; the model lists every deficiency. |
| `v3` | V3.2 | A checklist pipeline (search the relevant sections, then an LLM judge for each of the 51 items) and a number checker (read every number-bearing passage, compare the same fact across the plan, add totals up in code). A verifier then rechecks every flag. |
| `v3p` | V3.2 + check | V3.2 plus the plausibility check, which asks for each passage with numbers whether every value is within the normal range for its purpose. |
| `v4v` | Main V4 + verifier | One ReAct agent per checklist item, with up to 10 tool calls (search, grep, read a section, outline, calculate). Then a quote check, a safety net that sends shaky "missing" claims to a second judge, and the verifier. |
| `v4vp` | **Main V4 + verifier + check** | Main V4 plus the plausibility check. |

**Ablations,** each removing one part from a main system:

| Key | Ablation |
|---|---|
| `v2p` | V3.2 + check without the verifier |
| `v1pv` | V3.2 + check without the number checker |
| `v4p` | Main V4 + verifier + check without the verifier |
| `v4vp41` | Main V4 + verifier + check without the safety net |

The code is in [agent/systems/](agent/systems/), and the registry of system keys is in [harness/run.py](harness/run.py).

## The benchmark

There are two plans, each with 31 cases:
- **one clean control** (`*-000`): any flag on it is a false alarm;
- **30 copies with one planted flaw each:** 10 missing, 10 inconsistent and 10 implausible.

| Plan id | Plan | Role |
|---|---|---|
| `thacker_pass_clean` | Thacker Pass lithium mine (Lithium Nevada, 2019): cases TP-000 to TP-040, without TP-011 to TP-020 | **dev**: the systems were developed on it |
| `robertson_clean` | Robertson gold mine (Nevada Gold Mines, 2024): cases RB-000 to RB-030 | **test**: held out, frozen before any system ran on it, and scored once |

**How a flag is scored:**
- A flag **catches** a flaw if it names the right checklist item at the right place: the file, section and page of the planted edit.
- **Recall** = catches / 30.
- **Precision** = catches / (catches + false alarms).
- The scorer is [bench/score.py](bench/score.py), and [bench/README.md](bench/README.md) explains how the cases are built.

The cases, the answer keys and the extracted plan text are all in the repo, so the source PDFs aren't needed.

## Reproducing the paper's results

**Frozen code:**
- **Git tag `v-final-test`** marks the system code that produced every number in the paper.
- **Later commits on `main`** change only the README, the results-table command (`harness/results.py`) and its tests; `agent/`, `bench/` and `knowledge/` are unchanged. So run everything below from `main`.
- **Git tag `v-final-dev`** is the earlier dev freeze. It gives the same Thacker Pass outputs.

**1. Run the five systems on each plan.** Each command runs all 31 cases and scores them.

```bash
for s in baseline v3 v3p v4v v4vp; do
  uv run python -m harness.run $s --plan thacker_pass_clean --name dev-$s  --score
  uv run python -m harness.run $s --plan robertson_clean    --name test-$s --score
done
```

- **Cost:** about $3.50 per plan on gpt-6-luna. Most of it is the V4 run (about $2.20); `v3p` and `v4vp` reuse the cached calls of `v3` and `v4v`.
- **Time:** about 1–1.5 hours per plan.
- **Caching:** DSPy caches every LLM answer on disk, so rerunning or adding an ablation afterwards costs almost nothing.

**2. Optional: the ablations.** They are nearly free once the main runs are cached.

```bash
for s in v2p v1pv v4p v4vp41; do
  uv run python -m harness.run $s --plan robertson_clean --name test-$s --score
done
```

**3. Build the results tables.** This needs no API calls. The first run listed is the reference for the McNemar p-values.

```bash
uv run python -m harness.results thacker_pass_clean runs/dev-baseline  runs/dev-v3  runs/dev-v3p  runs/dev-v4v  runs/dev-v4vp
uv run python -m harness.results robertson_clean    runs/test-baseline runs/test-v3 runs/test-v3p runs/test-v4v runs/test-v4vp
```

**Why your numbers may differ slightly:**
- The runs are at temperature 0, but the hosted model is not perfectly deterministic.
- Our numbers come from one run per system, served from our DSPy cache.
- A fresh run without that cache can move a system by a case or two. The paper treats differences of 1–2 catches as noise.

**Our results:**

| System | Dev (Thacker Pass) recall | Dev precision | Test (Robertson) recall | Test precision |
|---|---|---|---|---|
| Baseline | 0.400 | 0.109 | 0.400 | 0.102 |
| V3.2 | 0.567 | 0.097 | 0.600 | 0.044 |
| V3.2 + check | 0.767 | 0.108 | 0.767 | 0.046 |
| Main V4 + verifier | 0.467 | 0.378 | 0.400 | 0.088 |
| Main V4 + verifier + check | 0.700 | 0.276 | 0.633 | 0.089 |

## Options

| Flag | Values |
|---|---|
| system (first argument) | the keys above; also `v1`, `v2` (earlier versions) and `replay` (a pipeline check with no AI) |
| `--plan` | `thacker_pass_clean` (default) or `robertson_clean` |
| `--cases` | `all` (default), `flawed`, or ids such as `RB-000,RB-001` (`smoke` is a Thacker Pass subset) |
| `--model` | `dev` = gpt-6-luna (default), `strong` = gpt-6-sol (about 20 times the price) |
| `--score` | also run the official scorer |

**Spending limit (optional):** set `PROJECT_BUDGET_USD` and `PROJECT_BUDGET_START_USAGE` in `.env`, and runs stop once that much has been spent on the key. `uv run python -m utils.budget` shows what's left. Cached answers cost nothing.

## Repository layout

| Folder | What's in it |
|---|---|
| `agent/` | The systems (`agent/systems/`), plus the plan index, BM25 search, agent tools, code checks, checklist and report writer |
| `harness/` | Runs a system over a plan's cases (`run.py`), scores and analyzes runs, and builds the results tables (`results.py`) |
| `bench/` | The cases for both plans, the planted flaws, the labels, the hidden answer keys and the scorer |
| `knowledge/` | The 51-item checklist derived from 43 CFR 3809 |
| `corpus/` | Both plans, extracted to page-tagged Markdown, with the extraction fixes and repairs |
| `prep/` | Scripts that turn the source PDFs into `corpus/`. You don't need them to run the systems. |
| `utils/` | OpenRouter usage and the budget guard |
| `tests/` | Unit tests (`uv run pytest -q`), with no API calls |

**Source PDFs:**
- They aren't in the repo, because several exceed GitHub's file-size limit.
- They are public BLM project documents. The Thacker Pass plan (October 2019 revision) is Appendix B of the project's Final EIS. The Robertson plan is the March 2024 Plan of Operations.
- `corpus/` holds their extracted text, which is all the systems need.
