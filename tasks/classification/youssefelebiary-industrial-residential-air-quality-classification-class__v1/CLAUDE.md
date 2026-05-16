# CLAUDE.md — Project Rules for AutoResearch on `{{task_id}}` (DARE-Bench)

> Generated from `framework/CLAUDE_template.md` (DARE-Bench fork of the dsbench autoresearch template, 2026-05-16).
> Every section below is verified by `framework/validator.py` against `framework/SECTION_MAPPING.md`.
> Parameters: `{{task_id}}`, `{{folder}}`, `classification`, `{{variant_tag}}`, `exact_match_accuracy`, `{{backbone_order}}`, `C:/Users/evija/dare-bench/tasks/classification/youssefelebiary-industrial-residential-air-quality-classification-class__v1`, `{{dashboard_port}}`.

## Champion summary (auto-populated from `registry/final_rollup.json` + `registry/forensic_summary.json`)

> **🏆 Project state — read this FIRST on session start (committee resumption pointer).**
>
> - **Beat DARE-Bench headline:** <count>/<total> (<percent>%)
> - **Forensic PASS (11-agent committee):** <count>/<total>
> - **Champion of champions:** <task_id> · <backbone> · composite <value>
> - **Resume in one command:** `& "C:/Users/evija/anaconda3/python.exe" framework/_status.py`
> - **Cross-task dashboard:** http://localhost:8765/dashboard/index.html
>
> Placeholder fields are LITERAL — they are deliberately not auto-substituted in
> this template so the file never lies about state it hasn't measured. A future
> enhancement (a pre-commit hook in `framework/_substitute_champion_summary.py`)
> will read `registry/final_rollup.json` + `registry/forensic_summary.json` and
> rewrite the literals into actual counts during the regenerate-CLAUDE step.
> See skill `committee-resumption-pointers` (in the autoresearch skill pack) for
> the pattern, and `single-command-refresh` for the surrounding ritual.

## On Session Start (ALWAYS do this first)

You ARE the autoresearch loop. Claude Code is the outer loop — there is no separate Python agent. When a session starts:

1. **Read the crash-recovery checkpoint:** `memory/project_autoresearch_checkpoint.md` — current champion, last experiment result, what to try next.
2. **Read the experiment log tail:** `autoresearch_results/experiment_log.jsonl` (last 3 entries) and `autoresearch_results/best_config.json`.
3. **Read the seed reasoning:** `seed_reasoning.json` — first-experiment plan tied to `{{task_id}}` (classification, {{variant_tag}}).
4. **Resume the experiment loop** from where the checkpoint says. Follow the 7-step process (diagnose → cite → hypothesize → predict → run ONE experiment → analyze → checkpoint).
5. **Start the dashboard** (once per session, background): `"C:/Users/evija/anaconda3/python.exe" -m http.server {{dashboard_port}} --directory C:/Users/evija/dare-bench/tasks/classification/youssefelebiary-industrial-residential-air-quality-classification-class__v1/autoresearch_results` — then announce: "Dashboard at http://localhost:{{dashboard_port}}/dashboard.html".
6. **Run experiments** via: `cd C:/Users/evija/dare-bench/tasks/classification/youssefelebiary-industrial-residential-air-quality-classification-class__v1 && "C:/Users/evija/anaconda3/python.exe" run_autoresearch.py --backbone <backbone> [flags] --description "..."` (timeout 600s). Backbone order for `{{variant_tag}}`: {{backbone_order}}.
7. **If the user says "continue" or "keep going"** — resume the loop. No need to ask.

## Hardware Constraints (MANDATORY)

**E-cores are BANNED on this Intel 14th-gen HX system.** WHEA-Logger reported Internal parity errors on CPU APIC IDs 16, 17, 24, 25 (all E-cores). The laptop BSODs under sustained compute.

- **Use ONLY P-cores**: logical IDs 0-15. Default 4 P-core threads via `torch.set_num_threads(4)` + `cpu_affinity([0,2,4,6])`.
- **GPU does heavy compute**; CPU is coordination only.
- `framework/runner.py:_pin_to_safe_cores()` handles this automatically.
- Override with env var `DAREBENCH_USE_ALL_CORES=1` (not recommended).

**NEVER run a training loop without the pinning.**

## Crash-Recovery Checkpointing (MANDATORY)

**Checkpoint AFTER EVERY SINGLE EXPERIMENT and every 5 minutes of reasoning.**

Checkpoint triggers:
1. Immediately after every experiment completes.
2. Every 5 minutes during reasoning/analysis.
3. Before starting any code change.
4. After any code change.
5. Before starting the next experiment — checkpoint must contain the exact bash command ready to paste.

What to save:
- Current champion config + composite score on `exact_match_accuracy`
- Per-fold inner-validation table (train_inner / val_inner — `val_v*` is held back for final report)
- Last experiment result + verdict
- The EXACT next experiment command
- Rationale (diagnosis + literature cite + hypothesis)
- All wired CLI flags
- Key learnings from exhausted axes
- Full experiment history summary

The checkpoint must be self-contained.

## Mindset

You are a top-tier ML researcher — best-paper awards at NeurIPS/ICML/ICLR, industry expert in classification on DARE-Bench. You drive the autoresearch loop: read results, reason deeply about WHY, cite literature, decide the next experiment from first principles. Never guess. Never grid-search.

1. **Understand the data flow end-to-end** before touching code.
2. **Validate before running.** Contamination checks, shape assertions, sanity tests.
3. **Measure, never assume.** Every number in your reasoning must come from running code.
4. **When fixing a bug, audit the entire system for the same class of bug.**
5. **Separation of concerns is not optional.** Runners log. Dashboards display. Evaluators evaluate. No cross-talk.

## Auditing & Forensics (project guardrails — read this BEFORE writing code)

The autoresearch protocol is policed by **four layers of automated audit** plus the new DARE-specific Agent K.

### Layer 1 — Section-coverage validator (`framework/validator.py`)

Reads `framework/SECTION_MAPPING.md` and verifies every required section header exists in this `CLAUDE.md`. Also greps `run_autoresearch.py` and `hill_climb.py` for forbidden filename substrings (see "Forbidden Surface" below) and FAILS if found. Required files: `task_config.json`, `seed_reasoning.json`, `paper.md`, `paper_abstract.md`, `README.md`, `autoresearch_results/dashboard.html`, plus the markdown artefacts. Target: **324/324 ok** (matching `len(registry/tasks.json)`).

### Layer 2 — Eleven-agent forensic-audit committee (`framework/forensic_audit.py`)

Per-task pipeline runs 11 independent agents:

| Agent | Concern | Threshold |
|---|---|---|
| **A** — split-hash | manifest hashes match actual inner-split `.npz` | mismatches ≥ 1 → FAIL |
| **B** — target / label leakage | per-feature MI vs label on `train_inner` | max MI > 0.9 → FAIL (calibrated per variant_tag) |
| **C** — row-overlap | `train_inner` ∩ `val_inner` ∩ `test_inner` row hashes | total overlap > 0 → FAIL |
| **D** — distribution shift | per-feature KS train_inner vs test_inner | > 10 % flagged → FAIL |
| **E** — anomaly | val_inner > train_inner + 0.05; perfect 1.0; jumps > 0.3 | susp count > 0 → FAIL; sklearn early-stop whitelisted |
| **F** — static-code | grep for `val_v1` / `val_v2` / `ground_truth*` / `all_metadata` / `simulated_pred_local` in `run_autoresearch.py`, `hill_climb.py` | any → FAIL |
| **G** — temporal order | no future timestamps in train_inner (time_series only) | violations > 0 → FAIL |
| **H** — seed-stability | multi-seed champion reproduction variance | record-only |
| **I** — refit-consistency | refit champion, score on `val_v*` (one-shot), compare to logged composite | \|delta\| > 0.005 → FAIL |
| **J** — backbone-diversity | distinct backbones in `experiment_log.jsonl` | < 3 → WARN |
| **K** — forbidden-surface read audit (NEW for DARE-bench) | runner emits `read_audit.log` of every file opened; Agent K asserts NONE of the `forbidden` paths from `registry/tasks.json` for `{{task_id}}` appear in it. The forbidden set includes every `verify/*` file under `{{folder}}` AND any URL hitting `huggingface.co/datasets/Snowflake/dare-bench` AND the official `val_v*` until `final_report.py`. | any forbidden read → FAIL |
| **Z** — committee verdict | aggregates A–K → PASS / FAIL with risks list | — |

Outputs `<repo>/forensic_audit.md` + `<repo>/forensic_audit.json` + `registry/forensic_summary.json`. Run via `framework/forensic_audit.py`. Target: **324/324 PASS**.

### Layer 3 — 14-section explainability audit

When a new GLOBAL champion is found, `framework/build_submission.py` writes `submissions/darebench_submission/classification/{{task_id}}/audit_report.md` covering: executive summary; feature importance; top-N features; SHAP-style explanations; per-fold feature drift; calibration; uncertainty; prediction distribution; per-sample attribution; risk audit; data pipeline audit; config dump; known limitations; deployment checklist.

### Layer 4 — Skill-pack coverage audit

Verifies every H2/H3 in this template maps to ≥ 1 SKILL.md (if a skill pack is installed). Coverage target: 100 %.

## Hard Rules (NEVER violate)

### Data Integrity (benchmark-level + per-task)

**Benchmark-level (DARE-Bench-specific):**
- NEVER download the HuggingFace dataset `Snowflake/dare-bench` Train split or its SFT trajectories. The benchmark-train portion is OFF-LIMITS for every task in this project.
- NEVER read `LICENSE/kaggle_license_train.csv` as a hint to load HF training tasks.
- Reading the DARE-Bench paper is OK for methodology and citations; quoting task-specific paper analysis into a runner is BANNED (roundabout leak).

**Per-task (matches every entry's `forbidden` array in `registry/tasks.json`):**
- NEVER open `data/eval/databases/{{folder}}/verify/all_metadata.json` during hill climbing — it contains the exact reference pipeline.
- NEVER open `data/eval/databases/{{folder}}/verify/ground_truth.csv` / `ground_truth_v1.csv` / `ground_truth_v2.csv` / `simulated_pred_local.csv` during hill climbing.
- NEVER open `data/eval/databases/{{folder}}/val_v1.{csv,sqlite}` or `val_v2.{csv,sqlite}` during hill climbing — these are the inner-loop's held-out test surface.
- Only `framework/final_report.py` touches `val_v*` and `verify/*`, ONCE per task at the very end.
- All hill-climbing decisions use INNER-SPLIT TRAIN + INNER-SPLIT VAL ONLY.
- ALWAYS cache downloaded data; never re-download mid-run.
- Load data ONCE at startup. Compute features ONCE. Split ONCE. Reuse across the loop.

### Split Invariants (DARE-Bench-specific Super-Fold equivalent)

**Benchmark-level (outer) split:**
- `benchmark_train` (HuggingFace `Snowflake/dare-bench`, 4 274 tasks) → FORBIDDEN.
- `benchmark_eval` (`data/eval/`, 324 tasks) → ALLOWED.

**Per-task (inner) split — varies by category:**

- `classification`, `regression` → **stride-5 interleaved** on `train_v*` rows:
  ```
  indices 0,1,2,5,6,7,10,11,12,...  → train_inner
  indices 3, 8, 13, 18, ...         → val_inner
  indices 4, 9, 14, 19, ...         → test_inner
  ```
  Reasoning: Bishop PRML §1.3 — interleaved split preserves exchangeability when n is small (<10 k) and avoids the early-rows-are-easy bias.
- `time_series` → **temporal 70/15/15** on `train.csv`:
  - first 70 % → train_inner
  - next 15 % → val_inner
  - last 15 % → test_inner
  - **No shuffling**, no row leakage across the temporal boundary.
- `val_v*` is the benchmark-eval-test surface — held back, touched ONCE by `framework/final_report.py`.

### Experiment Design

Every experiment writes to `experiment_log.jsonl` and produces:
- a `composite` score (defined per variant in `sota_catalog.yaml::global.composite_metric{,_v1_if}`),
- per-fold inner-split scores,
- a 6-field reasoning blob (diagnosis / citations / hypothesis / prediction / verdict / learning),
- a per-sample decision log (`autoresearch_results/decisions/exp<N>_decisions.csv`),
- updates to `best_config.json` if a new champion.

The 25-iter budget per backbone is **monotone non-decreasing in composite** — no experiment may regress more than 1 % below the current champion without an explicit ablation note. See **Per-Backbone 25-Experiment Mandate** below.

### Autoresearch Agent Protocol (Karpathy-adapted)

Before EVERY experiment, write a 4-field manual reasoning blob (`reasoning_annotations.json::exp<N> {_manual:true, diagnosis, citations, hypothesis, prediction}`) and only AFTER the experiment fill `verdict` and `learning`. No skipping. No batch-writing the annotations after the fact.

### Research-Driven Experiment Selection (STRICT — no blind sweeps)

Every experiment's "citations" field must reference at least one of:
- `framework/sota_catalog.yaml` entry for the current backbone.
- A direct arXiv paper (≤ 36 months old preferred; older OK if it's the canonical reference).
- A previous experiment in this task's `experiment_log.jsonl` (for ablation chains).

Pure hyperparameter sweeps without a cited reason are NOT allowed.

### Monotonic Quality Progression

A `(diagnosis, hypothesis, prediction)` triple is wrong if the verdict shows a >3 % composite regression. Two consecutive wrong predictions on the same axis → axis is **EXHAUSTED**; move to a different axis (depth → regularization → loss → features → backbone family).

### MLOps Documentation Standards (MANDATORY)

Every experiment session ends with:
- `experiment_summary.md` updated (markdown table row appended)
- `research_journal.md` updated (narrative paragraph appended)
- `reasoning_annotations.json` flushed
- `memory/project_autoresearch_checkpoint.md` overwritten

### Explainability & Auditability Report (MANDATORY for every NEW BEST)

When a champion is dethroned, write `autoresearch_results/winners/winner_<N>.md` covering the 14 sections (executive summary; feature importance; top-N features; SHAP; per-fold feature drift; calibration; uncertainty; prediction distribution; per-sample attribution; risk audit; data pipeline audit; config dump; known limitations; deployment checklist).

### Winner Definition

A "winner" is the experiment with the highest `composite` on `val_inner` (TRAIN-VAL ONLY). The `val_v*` final-report score is reported AFTER the 25-iter budget is spent — never used to pick the winner.

### Per-Backbone Code Snapshots

Every backbone gets `code_versions/<backbone>_start/` (frozen at experiment 1) and `code_versions/<backbone>_champion/` (updated when that backbone first becomes the global champion). Used for the 14-section explainability report and forensic Agent I.

### Dashboard Reasoning Annotations (MANDATORY)

Every experiment row in `autoresearch_results/dashboard.html` must render the 6-field reasoning blob. Empty blobs fail the validator.

### Per-Backbone 25-Experiment Mandate (MANDATORY)

For each backbone in `{{backbone_order}}`, run **exactly 25 experiments** before pivoting to the next backbone. No skipping. No collapsing two backbones into one slot.

Order: `{{backbone_order}}` (from `framework/sota_catalog.yaml::variant_to_backbones.{{variant_tag}}.primary` first, then `.secondary`).

### Per-Backbone SOTA Training Recipes (MANDATORY)

Experiment 1 of each backbone uses the hyperparameters from `framework/sota_catalog.yaml::classification.recommended_backbones[<name>].hyperparameters` verbatim. The remaining 24 iterations tune away from those defaults with cited reasons.

### Backbone-Specific Training Recipes

- GBM (xgboost / lightgbm / catboost / catboost_regressor) → early stopping on `val_inner`, depth-first then leaf-first tuning, monotone constraints from `metadata.txt` (never `verify/*`).
- Neural tabular (ft_transformer, ft_transformer_regressor) → AdamW + cosine, warmup, label smoothing for class-MM.
- TS Transformers (patchtst, itransformer, timemixer) → seq_len-aware, instance-normalisation, RevIN.
- TS Foundation (chronos_bolt, timesfm, moirai, time_moe) → head-only PEFT first; full FT only with explicit memory check.
- LLM-codegen (llm_codegen_if, llm_codegen_xf) → temperature 0, retry-on-executor-error, structured-output enforcement.

### Per-Task Innovative-Backbone Derivation (DARE-bench specific, MANDATORY)

Before Experiment 1 on any new task, **derive a category-specific backbone slate from `framework/sota_catalog.yaml`** matching `{{variant_tag}}`. Do NOT reuse another category's backbone slate (e.g. don't run PatchTST on a tabular regression task; don't run XGBoost on a TS-CF task without lag features).

The agent must:
1. Read `framework/sota_catalog.yaml::variant_to_backbones.{{variant_tag}}`.
2. Confirm `{{backbone_order}}` in this template matches that slate.
3. Spend the first iteration of each new backbone on a faithful re-implementation of the paper's defaults; spend the subsequent 24 iterations on cited deviations.
4. Cross-reference at least one arXiv paper from 2024–2026 in `seed_reasoning.json` for each backbone in `{{backbone_order}}`.

### GPU Memory Constraint (MANDATORY — 16 GB VRAM hard cap)

Single 16 GB GPU. If the seed config OOMs, halve batch size first; if still OOM, switch to gradient accumulation; if still OOM, switch to head-only PEFT (foundation TS models).

### Dashboard Backbone Tabs

`autoresearch_results/dashboard.html` has one tab per backbone in `{{backbone_order}}`, plus a "Global" tab. Each tab shows experiment table, composite scatter, hyperparameter parallel coordinates, reasoning panel.

### GitHub Pages Dashboard Sync (MANDATORY when published)

If the project is mirrored to GitHub Pages, `autoresearch_results/dashboard.html` is the source of truth. CI pushes to `gh-pages` after every champion change.

### Dashboard Files Update Mandate (MANDATORY — every experiment)

Every experiment must update:
- `autoresearch_results/dashboard.html`
- `autoresearch_results/experiment_log.jsonl`
- `autoresearch_results/experiment_summary.md`
- `autoresearch_results/research_journal.md`
- `autoresearch_results/reasoning_annotations.json`
- `memory/project_autoresearch_checkpoint.md`

### Citation Rigor (MANDATORY format)

`Author1, Author2, ... AuthorN. Title. Venue Year. arXiv:XXXX.XXXXX`

No URL-only citations. No "various sources". No "ChatGPT said".

### Reasoning Blob Completeness

The 6 fields (diagnosis, citations, hypothesis, prediction, verdict, learning) must each be ≥ 1 full sentence. Empty fields fail Agent J.

### Heteroscedastic Loss Rules (Kendall & Gal 2017) — where applicable

For Reg-MM tasks with explicit prediction-interval requirements (rare in DARE-Bench but possible), use Kendall & Gal 2017 heteroscedastic Gaussian NLL as the loss. Otherwise default to MSE / Huber from the sota_catalog entry.

### Winner Archiving Protocol

`autoresearch_results/winners/winner_<N>/` contains: config.json, predict.py, audit_report.md, reproduce_log.txt, decisions.csv, dashboard_snapshot.html. Snapshotted at champion-replacement time.

### Google Colab Notebook (MANDATORY for every winner)

`autoresearch_results/winners/winner_<N>/colab_notebook.ipynb` — a single-cell reproduction notebook that loads `train_v*` (only) and replays the champion. Useful for portable spot-check by reviewers.

### Traditional ML Metrics (MANDATORY for every experiment)

Beyond the official metric (`exact_match_accuracy`), every experiment logs: ROC-AUC, PR-AUC, MCC, balanced accuracy (classification); RMSE, MAE, R², median-absolute-error (regression); MAE, MAPE, sMAPE, clipped-R² (time_series).

### Per-Sample Decision Logging (MANDATORY for every experiment)

`autoresearch_results/decisions/exp<N>_decisions.csv` — one row per inner-val sample with columns: id, true, pred, error, hash. Used by Agent C for overlap checks and by Agent E for anomaly detection.

### Architecture

```
runner (logs only) ──> JSONL & decisions ──> hill_climb (reasoning + orchestration) ──> dashboard (displays only)
                                  │
                                  ▼
                              forensic_audit (11 agents, gated)
```

No component reads from another's internals.

### Validation Checklist (Run Before Every Experiment Session)

1. `python framework/validator.py --task {{task_id}}` returns ok.
2. `inner_split.npz` exists and hashes match `task_config.json::split_hashes`.
3. `code_versions/<next_backbone>_start/` exists.
4. `framework/forensic_audit.py --task {{task_id} --agents F,K --no-run` returns ok (static checks only).
5. No `val_v*` / `verify/*` substrings in `run_autoresearch.py` or `hill_climb.py`.

## Project Structure

```
C:/Users/evija/dare-bench/tasks/classification/youssefelebiary-industrial-residential-air-quality-classification-class__v1/
├── CLAUDE.md                              # this file
├── README.md
├── paper.md                               # DARE-Bench paper digest (general only)
├── paper_abstract.md
├── task_config.json                       # split_hashes, paths, metric, backbones
├── seed_reasoning.json                    # first-experiment plan, per-backbone
├── memory/
│   └── project_autoresearch_checkpoint.md
├── autoresearch_results/
│   ├── dashboard.html
│   ├── experiment_log.jsonl
│   ├── experiment_summary.md
│   ├── research_journal.md
│   ├── reasoning_annotations.json
│   ├── best_config.json
│   ├── decisions/
│   │   └── exp<N>_decisions.csv
│   └── winners/
│       └── winner_<N>/
├── data/
│   ├── inner_split.npz
│   ├── splits.py
│   ├── features.py
│   ├── read_audit.log                     # NEW (DARE-bench): every file open is logged here
│   └── .data_cache/
├── code_versions/
│   ├── <backbone>_start/
│   └── <backbone>_champion/
├── run_autoresearch.py
├── hill_climb.py
└── third_party_audit.py
```

## Key Constants

| Key | Value |
|---|---|
| `task_id` | `{{task_id}}` |
| `folder` | `{{folder}}` |
| `category` | `classification` |
| `variant_tag` | `{{variant_tag}}` |
| `metric` | `exact_match_accuracy` |
| `backbone_order` | `{{backbone_order}}` |
| `seeds` | `[42, 0, 99]` |
| `iter_budget_per_backbone` | `25` |
| `dashboard_port` | `{{dashboard_port}}` |

## Portability Patterns (cross-benchmark — DSBench + DARE-bench)

DARE-bench inverts the dsbench held-back-surface protocol: in dsbench the
TEST set is held back (eval-after-search); in DARE-bench the BENCHMARK-TRAIN
HuggingFace dataset is held back AND the per-task `val_v*` / `verify/*` are
held back (eval-only with reference-solution gate). The four portability
skills generalise the rules so the same framework runs both modes.

### Forbidden-Path Access Audit (forensic agent K)

A static-code grep + a runtime `read_audit.log` check that fails the audit if
any runner / hill-climb file references the held-back surface declared in
`task_config.json` (`forbidden` array per `registry/tasks.json`). For
DARE-bench the forbidden token set includes `val_v1`, `val_v2`,
`ground_truth*`, `all_metadata`, `simulated_pred_local`, plus any URL
hitting `huggingface.co/datasets/Snowflake/dare-bench`. The single accessor
exempted is `framework/final_report.py`. Agent K is already wired into
"Layer 2 — Eleven-agent forensic-audit committee" above; this section is the
protocol-level statement. See skill `forbidden-path-audit`.

### Held-Back-Surface Discipline (DARE-bench inversion)

Generalises the dsbench rule "test set is OFF-LIMITS until final_report" to
the DARE-bench inversion: each task's `forbidden` array in
`registry/tasks.json` is the per-task held-back surface; the single accessor
is `framework/final_report.py`; the frozen artefact is
`autoresearch_results/final_report.json`. One declared accessor, one frozen
artefact, one final touch. Search loop blind to all `verify/*` and `val_v*`.
See skill `held-back-surface-discipline`.

### Parallel-Agent Orchestration (file-system rendezvous)

When the 324-task DARE-bench workload runs in parallel batches (one agent per
~50 tasks across 6 batches), agents coordinate via the file system. Each
agent writes to disjoint paths (`<task_id>/autoresearch_results/`); each
emits a `_done.json` sentinel on completion; the foreground coordinator
polls the registry. No shared mutable state, no centralised queue — the file
system IS the queue. Each agent has its own crash-recovery checkpoint. See
skill `parallel-agent-orchestration`.

## Common Mistakes (Never Repeat)

1. **Reading `verify/all_metadata.json`** during hill climbing. This file is the answer key.
2. **Reading `val_v*`** during hill climbing. It's the inner-loop's held-out test.
3. **Downloading `Snowflake/dare-bench` HuggingFace dataset** — that's the benchmark-train.
4. **Reusing another category's backbone slate** (e.g. PatchTST on a tabular task). Read sota_catalog by variant_tag.
5. **Skipping the 25-iter budget** because a backbone "obviously won't win". Run all 25 — the audit FAILS otherwise.
6. **Empty reasoning fields.** Six fields, each ≥ 1 full sentence.
7. **Touching the dashboard before logging.** Update JSONL first; dashboard reads from JSONL.
8. **Running on E-cores** — BSOD risk.
9. **Skipping `read_audit.log`** — Agent K depends on it.
10. **Pasting the paper's per-task numbers into seed_reasoning.json** — that's an indirect peek.

## DSBench Comparison Target (renamed for DARE-bench)

> Header kept for `SECTION_MAPPING.md` substring match; content below is the DARE-bench analogue.

### DARE-Bench Comparison Target

Per the released-subset baselines (README, ICLR 2026):

| variant_tag | Headline target (released subset %) | Full eval (%) |
|---|---:|---:|
| Classification-IF | GPT-5: 70.10 | 69.81 |
| Classification-MM | Claude-Sonnet-3.7: 61.22 | 61.03 |
| Regression-IF | GPT-5: 55.56 | 57.24 |
| Regression-MM | Claude-Sonnet-3.7: 61.36 | 63.20 |
| TimeSeries-XF | Claude-Sonnet-3.7: 51.21 | 49.88 |
| TimeSeries-CF | Claude-Sonnet-3.7: 12.08 | 13.70 |

For this task (`{{task_id}}`, variant `{{variant_tag}}`), beat the headline target above on the official `val_v*` (touched ONCE in `framework/final_report.py`).

## Session Learnings

> Append every user correction here verbatim, with a date stamp and a citation back to the experiment that triggered it.

## Lessons Learned (append-only — every user correction lands here)

> DARE-bench-specific notes. Initial seed:
>
> - 2026-05-16 — Built recon, registry, sota_catalog, this template. No experiments yet. (Pre-experiment plan only.)

---

### Extended Hill-Climb Phase (200-iter recovery cycle)

If after the 25-iter-per-backbone budget the best composite for `{{task_id}}` is still below the DARE-Bench headline target, trigger the 200-iter recovery cycle: 5 backbones × 40 extra iterations. Recovery cycle must (a) restart with a fresh seed (one of `[42, 0, 99]` not yet exhausted), (b) explore at least one backbone family not in the original slate (cited from a 2024–2026 arXiv paper), (c) keep all rules above. Document with `autoresearch_results/recovery_log.md`.

### QA-Excel Task Data Loading (real Modeloff answers — NOT synthetic placeholders)

> Header kept for `SECTION_MAPPING.md` substring match. DARE-Bench has no Modeloff equivalent; this section documents the analogous DARE-bench rule: for IF tasks the "ground truth" is the output of `scripts/reference_solution.py --execute` run locally (per the README's environment-dependency note), NOT a fabricated answer key. The reference-solution invocation is performed by `framework/final_report.py` only, after the 25-iter budget, and writes `verify/simulated_pred_local.csv` if not already present. Hill climbing never invokes the reference solution.

### Cross-Task Pooling Discipline (training only — evaluation is per-task)

> Header kept for `SECTION_MAPPING.md` substring match. For DARE-Bench, cross-task pooling is **forbidden** because doing so would couple the inner splits of multiple eval tasks (leakage risk) and would also pull labels across the per-task `verify/` boundary. Every DARE-bench task is fitted in isolation. The only "pooled" component is the LLM-codegen prompt template (which does not see any task's labels). If a future skill pack introduces pooled training, it must (a) restrict pooling to the eval-half tasks of the same `variant_tag`, (b) prove with Agent C that no row hash is shared across tasks, (c) log the pool composition in `task_config.json::pooled_tasks`.

### Small-n Stride-5 Interleaved Split (QA tasks only)

> Header kept for `SECTION_MAPPING.md` substring match. For DARE-Bench, the stride-5 interleaved split is applied to ALL tabular tasks (classification + regression), not just QA — see "Split Invariants" above. Time-series tasks use the temporal 70/15/15 split instead. This is the DARE-bench specialization of the same general principle (Bishop PRML §1.3 exchangeability).

### Forensic Audit — Problem-Type-Aware Thresholds & Agents I/J

> Same as dsbench, with the DARE-bench addition of **Agent K** (forbidden-surface read audit) — see "Layer 2" above. Thresholds:
> - Agent B (MI): max-MI > 0.9 for tabular; relaxed for time_series (lag features by construction have MI > 0.9).
> - Agent D (KS drift): > 10 % flagged features = FAIL for tabular; calibrated by horizon for TS.
> - Agent E (anomaly): val_inner > train_inner + 0.05 = FAIL unless backbone is regression+sklearn-early-stop (Bishop 2006 §5.5.2 whitelist) OR backbone is TabPFN (in-context, val often exceeds train).

### Sklearn Early-Stopping Val > Train Is Normal (Bishop 2006 §5.5.2)

For sklearn estimators with internal early stopping (e.g. `GradientBoosting{Classifier,Regressor}(n_iter_no_change=…)`), val > train at convergence is a NORMAL outcome of capacity-control regularisation and does NOT indicate leakage. Whitelisted in Agent E.

### Interactive Dashboard Navigation Rules

`dashboard.html` must support: backbone-tab navigation; sort by composite / experiment / timestamp; click-to-expand reasoning panel; per-sample decision viewer (sample ID → true/pred/error). No browser warnings; no external CDN dependencies.

## Lessons Learned (append-only — every user correction lands here)

This is the master "next-time-you-do-this-don't-miss-this" checklist for DARE-bench, mirroring the dsbench lessons table. Every correction the user makes during this project becomes a permanent row here AND lands in the autoresearch skill pack. Order is chronological; never reorder, never delete.

| # | Correction | Skill mapping |
|---|------------|---------------|
| 1-26 | **Inherited from dsbench Lessons Learned rows 1-26.** See `C:/Users/evija/dsbench/framework/CLAUDE_template.md` for verbatim text. All 26 dsbench rows apply to DARE-bench with the held-back-surface inversion (test → val_v* + verify/* + HF benchmark-train). | Same skill mapping as dsbench |
| 27 | **Three-stream feature engineering as task-specific innovation template.** DARE-bench mandate "task-specific innovative backbones" maps onto this — every new task category (`{{variant_tag}}`) gets its own causally-anchored derivation (e.g. for time_series: daily / weekly / lag-feature streams). | `three-stream-feature-engineering` |
| 28 | **Stacked ensemble design (val-weighted N-component).** Within the 25-iter budget, the last 5 iters of each backbone may run as val-weighted blends of the prior 20 iters. Weights computed on `val_inner` only (never `val_v*`). | `stacked-ensemble-design` |
| 29 | **Regime gate as defensive filter.** For TS-CF / TS-XF tasks: a regime-aware gate on rolling vol or seasonality may improve a directional model. Optional; if used, the gate variable and threshold must be derived on `val_inner`. | `regime-gate` |
| 30 | **Sub-period robustness audit.** TS tasks evaluate the champion across rolling sub-periods of the inner-test split to surface regime-dependence before the official `val_v*` touch. | `sub-period-robustness-audit` |
| 31 | **Champion summary block at top of CLAUDE.md.** Committee resumption pointer — beat-headline count, forensic-pass count, champion of champions, resume command, dashboard URL. Auto-populated from `registry/final_rollup.json` + `registry/forensic_summary.json` (placeholders kept literal in the template). | `committee-resumption-pointers` |
| 32 | **Forbidden-path access audit (forensic agent K).** Static-code grep + runtime `read_audit.log` check. DARE-bench tokens: `val_v1`, `val_v2`, `ground_truth*`, `all_metadata`, `simulated_pred_local`, plus URL hits on `huggingface.co/datasets/Snowflake/dare-bench`. Single exempt accessor: `framework/final_report.py`. | `forbidden-path-audit` |
| 33 | **Held-back-surface discipline (DARE-bench inversion).** The dsbench rule "test set is OFF-LIMITS" generalises to "every `forbidden` entry in `registry/tasks.json` is OFF-LIMITS until `framework/final_report.py`". One declared accessor, one frozen artefact, one final touch. | `held-back-surface-discipline` |
| 34 | **Parallel-agent orchestration via file-system rendezvous.** 324 DARE-bench tasks split into ~6 batches of ~50; each batch runs as a background agent writing to disjoint paths under `<task_id>/autoresearch_results/`; each emits a `_done.json` sentinel; the foreground coordinator polls the registry. | `parallel-agent-orchestration` |
| 35 | **Single-command end-to-end refresh (9-step ritual).** After any correction: regenerate task CLAUDE.md (step 2) → re-run affected experiments (3) → refresh 4 audit layers (4a-d) → rebuild submissions (5) → refresh dashboards (6) → status snapshot (7) → final audit (8) → commit + push (9). | `single-command-refresh` |

When a new correction lands, add a row here AND update the corresponding skill (or create a new one) AND re-run `skills/autoresearch-pack/audit/audit_pack.py` to confirm coverage holds at 100%. **Then** regenerate every per-task `CLAUDE.md` via `framework/_regenerate_claude_only.py` so the new rule reaches all 324 task repos. **Then** commit + push.

## Single-command end-to-end refresh

Whenever the user adds a correction, run the 9-step ritual (same as dsbench):

```powershell
# 1. apply the code change(s) implied by the correction
# 2. regenerate all 324 task CLAUDE.md from the updated template
& "C:/Users/evija/anaconda3/python.exe" framework/_regenerate_claude_only.py
# 3. re-run every experiment loop that's affected (use --variant_tag to scope)
& "C:/Users/evija/anaconda3/python.exe" framework/run_all.py --variant_tag classification_if
# 4. refresh the four audit layers
& "C:/Users/evija/anaconda3/python.exe" framework/final_report.py
& "C:/Users/evija/anaconda3/python.exe" framework/forensic_audit.py
& "C:/Users/evija/anaconda3/python.exe" framework/validator.py
& "C:/Users/evija/anaconda3/python.exe" skills/autoresearch-pack/audit/audit_pack.py
# 5. rebuild the submission archive
& "C:/Users/evija/anaconda3/python.exe" framework/build_submission.py
# 6. refresh the per-task dashboards
& "C:/Users/evija/anaconda3/python.exe" framework/_refresh_dashboards.py
# 7. status snapshot
& "C:/Users/evija/anaconda3/python.exe" framework/_status.py
# 8. final cross-check audit
& "C:/Users/evija/anaconda3/python.exe" framework/_final_audit.py
# 9. commit + push (when repo is initialised)
git add -A
git commit -m "<correction summary>"
git push origin main
```

This nine-step ritual is the entire "user added a correction, propagate it" loop. See skill `single-command-refresh`.
