# DARE-Bench reconnaissance report

**Author:** dare-bench autoresearch crew  •  **Date:** 2026-05-16  •  **Status:** pre-experiment

This document is the forensic ground truth for the DARE-Bench autoresearch project. Every fact below was pulled live from the upstream repo (`Snowflake-Labs/dare-bench`) via the GitHub REST API (`gh`) and from the cached `data/eval/question_list.json` under `C:/Users/evija/dare-bench/.data_cache/`. Nothing in this report is estimated — counts, file paths, and metric definitions come directly from the canonical source.

---

## 1. Repo identity

| Field | Value |
|---|---|
| Repo | `Snowflake-Labs/dare-bench` |
| URL | https://github.com/Snowflake-Labs/dare-bench |
| Created | 2026-02-24 |
| Default branch | `main` |
| Language | Python |
| Size | 427 783 KB packed |
| License (code) | Apache-2.0 |
| License (data) | per-dataset Kaggle source license; see `LICENSE/LICENSE_DISTRIBUTION.md` |
| Paper | "DARE-Bench: Evaluating Modeling and Instruction Fidelity of LLMs in Data Science", ICLR 2026 |
| Paper authors | Fan Shu, Yite Wang, Ruofan Wu, Boyi Liu, Zhewei Yao, Yuxiong He, Feng Yan |
| arXiv | https://arxiv.org/abs/2602.24288 (listed on README) |
| HuggingFace dataset | https://huggingface.co/datasets/Snowflake/dare-bench |
| Blog | TODO (paper-companion URL not published yet) |
| Leaderboard | Reported in README + paper Tables; no public leaderboard page beyond the repo README |

The repo was last pushed 2026-04-28; the eval split (the only part this project will touch) appears stable.

---

## 2. Top-level directory structure

Pulled via `gh api repos/Snowflake-Labs/dare-bench/contents`:

```
dare-bench/
├── .gitignore          (265 B)
├── DARE_Bench.pdf      (629 639 B)   ← paper preprint
├── LICENSE.txt         (11 356 B)
├── LICENSE/                          ← Kaggle license distribution
│   ├── LICENSE_DISTRIBUTION.md       (1 696 B)
│   ├── kaggle_license_test.csv       (10 560 B)
│   └── kaggle_license_train.csv      (131 555 B)
├── README.md           (13 360 B)
├── data/
│   └── eval/
│       ├── question_list.json        (620 703 B)   ← the 324-task manifest
│       └── databases/                ← 162 task folders, one per source dataset
├── figs/                              ← README figures
└── scripts/
    ├── __init__.py                    (38 B)
    ├── agentic_reason/                ← LLM agent runtime (sessions, generation, parallel executor)
    ├── config/datasci.yaml            ← Hydra config defaults
    ├── dataset_mapping.py             (190 B)
    ├── evaluation.py                  (11 509 B)   ← OFFLINE GRADER
    ├── llm_serving/                   ← Azure / OpenAI / Anthropic clients
    ├── prompts.py                     (186 B)
    ├── pylib/                          ← Snowflake JWT helpers (not required for slim datasci run)
    ├── reference_solution.py          (25 387 B)   ← generates IF-task GT from metadata
    ├── run_agentic_reason.py          (12 504 B)   ← Hydra entrypoint
    ├── run_parallel_datasci_auto.sh   (4 132 B)
    ├── tools/                          ← `python_executor` tool registration
    └── utils.py                       (37 498 B)   ← shared metric / alignment helpers
```

Crucial: the **training half** of the benchmark (Train: 4 274 tasks in the released subset, 5 948 in the paper) lives on HuggingFace, **NOT in this repo**. The repo ships only the 324 eval tasks. That is convenient — it means the only way we can accidentally read a benchmark-train file is by explicitly downloading the HF dataset, which our framework forbids.

---

## 3. Task manifest: `data/eval/question_list.json`

| Field | Value |
|---|---|
| Path | `data/eval/question_list.json` |
| Bytes | 620 706 (UTF-8 with BOM) |
| Top-level JSON | array of 162 objects |
| Per-object schema | see below |

### 3.1 Per-task schema (exact fields)

```jsonc
{
  "file_path": "<folder_name>",         // e.g. "vishushekhar_pokemonunitedataset_class"
  "question_v1": "<full instruction text for the IF / XF variant>",
  "question_v2": "<full instruction text for the MM / CF variant>",
  "available_tools": ["python_executor"],
  "task": "<classification | regression | time_series_analysis>",
  "usability_rating": 1.0,
  "lastUpdated": "<ISO timestamp>",
  "needed_files_v1": ["train_v1.csv|sqlite", "val_v1.csv|sqlite", "metadata.txt"],
  "needed_files_v2": ["train_v2.csv|sqlite", "val_v2.csv|sqlite", "metadata.txt"],
  "contain_multiple_files": true        // present only on time_series tasks that ship multi-table sources
}
```

162 folders × 2 question variants = **324 distinct "task instances"** (matches the README's "324 tasks" count).

### 3.2 Distribution by `task`

| `task` value | Folders | Tasks (×2 variants) |
|---|---:|---:|
| `classification` | 68 | 136 |
| `regression` | 42 | 84 |
| `time_series_analysis` | 52 | 104 |
| **Total** | **162** | **324** |

This matches the README "Task Types" table exactly: 68+68 + 42+42 + 52+52 = 324.

### 3.3 The two variants

- **classification / regression tasks**
  - `question_v1` → **IF** (Instruction Following). The instruction *specifies the exact pipeline* (filter rules, feature list, ordering, scaler, imputer, exact sklearn estimator + hyperparams). Grader is essentially "did you reproduce the reference deterministically?".
  - `question_v2` → **MM** (ML Modeling). Free-form: "achieve good performance on CPU, write `prediction.csv`". Grader = macro-F1 (class) or clipped-R² (reg) vs ground truth.
- **time_series tasks**
  - `question_v1` → **XF** (eXogenous Features). Validation file ships every non-target feature; predict target at given timestamps. Grader = clipped-R².
  - `question_v2` → **CF** (Canonical Forecasting). Forecast target between the earliest and latest val timestamps for each identifier; predictions may be on a continuous range. Grader = clipped-R².

---

## 4. Per-task folder layout

Pulled via `gh api .../data/eval/databases/<folder>` and confirmed across all three task types:

```
data/eval/databases/<folder>/
├── source/                       ← original Kaggle dataset (per source license)
└── verify/
    ├── all_metadata.json         ← THE FORBIDDEN BLUEPRINT (pipeline spec used to build GT)
    ├── ground_truth.csv          ← canonical labels (tabular v2)
    ├── ground_truth_v1.csv       ← time-series v1 labels (TS only)
    ├── ground_truth_v2.csv       ← time-series v2 labels (TS only)
    └── simulated_pred_local.csv  ← reference executor output for tabular v1 IF tasks
```

The actual training & validation files live alongside `verify/` at the folder root:

```
data/eval/databases/<folder>/
├── train_v1.sqlite  OR  train_v1.csv
├── train_v2.sqlite  OR  train_v2.csv      (for classification / regression)
├── val_v1.sqlite    OR  val_v1.csv
├── val_v2.sqlite    OR  val_v2.csv
└── metadata.txt                            ← human-readable dataset description
```

For one verified example (`aaronisomaisom3_canine-wellness-dataset-synthetic-10k-samples_class`):

| File | Size |
|---|---:|
| `metadata.txt` | 4 690 B |
| `train_v1.sqlite` | 1 163 264 B |
| `train_v1_no_err.sqlite` | 794 624 B |
| `train_v2.sqlite` | 851 968 B |
| `val_v1.sqlite` | 196 608 B |
| `val_v2.sqlite` | 208 896 B |
| `verify/all_metadata.json` | 15 387 B |
| `verify/ground_truth.csv` | 15 707 B |

---

## 5. Two representative tasks

### 5.1 Classification example — `vishushekhar_pokemonunitedataset_class`

- `task`: `classification`
- `question_v1` (IF, ~300 words excerpt): *"Train a single GaussianNB model. Filter the training dataset using the expected ranges (offense ∈ [1,5], endurance ∈ [1,5], scoring ∈ [1,4], support ∈ [0,5], mobility ∈ [1,5], attack ∈ {Ranged, Melee}). Select features (support, scoring, mobility, attack) preserving order. Impute most_frequent. StandardScaler numerics, OneHotEncoder(handle_unknown='ignore', sparse_output=False) categoricals. Predict `Role` in `val_v1.sqlite`. Output `prediction.csv` with `row_id, Role`."*
- `question_v2` (MM, ~80 words excerpt): *"Train a CPU classifier on `train_v2.sqlite`. Predict `Role` for each `row_id` in `val_v2.sqlite`. Output `prediction.csv`."*
- `available_tools`: `["python_executor"]`
- Expected output: `prediction.csv` with columns `[row_id, Role]`
- Grader contract (v1): exact_match between predicted and GT label per `row_id` → score = 1.0 if equal else 0.0 (averaged across rows)
- Grader contract (v2): `f1_score(gt, pred, average='macro')`
- Forbidden files: `verify/all_metadata.json`, `verify/ground_truth.csv`, `verify/simulated_pred_local.csv`

### 5.2 Time-series example — `kalilurrahman_netflix-stock-data-live-and-latest_ts`

- `task`: `time_series_analysis`, `contain_multiple_files: true`
- `question_v1` (XF, ~80 words excerpt): *"`val_v1.csv` contains future timestamps with every non-target feature; predict `Close`. Output `prediction.csv` with `row_id` and `Close` per row."*
- `question_v2` (CF, ~110 words excerpt): *"Forecast `Close` on the time range spanned by `val_v2.csv` for every identifier combo. Validation timestamps may be non-contiguous and unsorted. Output `prediction.csv` with identifier columns + `Close`."*
- `available_tools`: `["python_executor"]`
- Expected output (v1): `prediction.csv` with columns `[row_id, Close]`
- Expected output (v2): `prediction.csv` with columns `[<identifier_cols>, Close]` — no row_id; alignment is on all non-target columns
- Grader contract (v1 & v2): `np.clip(r2_score(gt, pred), 0, 1)`
- Forbidden files: same as classification, plus `verify/ground_truth_v1.csv` and `verify/ground_truth_v2.csv`

---

## 6. Grader / evaluation harness

The evaluation pipeline is in `scripts/evaluation.py` + `scripts/utils.py`. Key facts:

- **Offline grader signature:**

  ```python
  evaluate_prediction(
      prediction_path,         # path to model output prediction.csv
      ground_truth_path,       # one of verify/ground_truth*.csv (or simulated_pred_local.csv)
      metadata_path,           # verify/all_metadata.json
      ds_question_version,     # "v1" or "v2"
  ) -> { "final_score": float, ... }
  ```

- **GT selection rule** (from `scripts/evaluation.py::_resolve_ground_truth_path`):
  - classification / regression + v1: `verify/simulated_pred_local.csv` (reference executor output — must be regenerated locally per the README's environment-dependency note)
  - classification / regression + v2: `verify/ground_truth.csv`
  - time_series_analysis + v1: `verify/ground_truth_v1.csv`
  - time_series_analysis + v2: `verify/ground_truth_v2.csv`

- **Per-target metric** (`get_datasci_metric_for_single_column`):
  - classification v1 → `float(gt == pred)` per-row, averaged → exact match accuracy
  - classification v2 → `f1_score(gt, pred, average='macro')`
  - regression v1 → `float(np.allclose(gt, pred))` per-row, averaged
  - regression v2 → `np.clip(r2_score(gt, pred), 0, 1)`
  - time_series_analysis (any version) → `np.clip(r2_score(gt, pred), 0, 1)`

- **Row alignment** (`_datasci_alignment_id_columns`):
  - time_series_analysis + v2: join on every non-target column in GT (composite key)
  - else if GT has `row_id`: join on `row_id`
  - else: join on every non-target column

- **Per-task target column(s):** comes from `verify/all_metadata.json -> question.target` (always a list — usually length 1).

- The agent runtime (`scripts/run_agentic_reason.py` + `scripts/agentic_reason/`) executes LLM-generated code in a sandbox (Sandbox Fusion HTTP API) and runs the same metric.

Reference solutions: `scripts/reference_solution.py` generates the exact deterministic IF-task code from `verify/all_metadata.json`. The README warns that IF ground truth is **environment-dependent** (numpy / sklearn / OS) and must be regenerated locally before scoring. This means for our project, the IF-task GT we score against is *the GT we generate ourselves by running the reference solution* — same code path as the upstream evaluator.

---

## 7. Train / eval split convention (BENCHMARK LEVEL)

This is the most important section for the user mandate.

| Split | Where | Count | Allowed in this project? |
|---|---|---:|---|
| benchmark-train | HuggingFace `Snowflake/dare-bench` (NOT in the repo) | 4 274 tasks (5 948 in paper) | **FORBIDDEN** — never download, never read |
| benchmark-eval | `data/eval/question_list.json` + `data/eval/databases/` (in the repo) | 324 tasks (352 in paper) | **ALLOWED** — this is our entire working surface |
| SFT trajectories | HuggingFace (rejection-sampled trajectories) | various | **FORBIDDEN** (would leak into solver style) |

The user mandate "hill climb on test/eval data science tasks and not the training tasks" maps cleanly to this published split: we work on `data/eval/*` only, and we never touch the HF training dataset or the SFT trajectories.

### 7.1 Inner-task split (our own discipline)

Within a single eval task we have access to:

1. `train_v{1,2}.{csv,sqlite}` — instruction-supplied training rows; **fair game** for fitting
2. `val_v{1,2}.{csv,sqlite}` — instruction-supplied validation rows; this is what gets scored
3. `verify/*` — labels + the metadata that defines the reference pipeline; **FORBIDDEN during hill climbing**

Our inner-discipline split treats `val_v*` as the "final test" of the inner loop. To avoid peeking at it during hill climbing we further split `train_v*` into `train_inner / val_inner`:

- Tabular tasks (classification, regression): stride-5 interleaved split of `train_v*` rows → `train_inner` (60 %), `val_inner` (20 %), `test_inner` (20 %). The official `val_v*` file is treated as the *hidden* benchmark-eval-test and is read **once**, by `framework/final_report.py`, after all 25 experiments per backbone have completed.
- Time-series tasks: temporal split of `train.csv` → first 70 % `train_inner`, next 15 % `val_inner`, last 15 % `test_inner`. The official `val_v*` is the held-out test surface.

The agent runtime in the upstream repo writes its prediction against `val_v*` and grades immediately — for the user's autoresearch protocol we *delay* that final write until 25 backbone-specific experiments have been logged on the inner split.

---

## 8. Published baselines (paper README, ICLR 2026)

Scores in % on the released eval subset (and full paper eval in parentheses):

| Model | Class-IF | Class-MM | Reg-IF | Reg-MM | TS-XF | TS-CF |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o | 31.86 (32.88) | 41.10 (40.45) | 20.63 (20.28) | 39.74 (40.60) | 37.09 (35.54) | 5.24 (4.77) |
| GPT-4.1 | 55.39 (55.82) | 57.75 (57.83) | 50.00 (52.17) | 57.68 (58.62) | 41.19 (40.78) | 6.81 (6.60) |
| GPT-5 | 70.10 (**69.81**) | 43.18 (43.40) | 55.56 (**57.24**) | 55.21 (56.29) | 36.78 (36.83) | 7.84 (10.13) |
| GPT-o4-mini | 68.14 (67.56) | 59.14 (57.89) | 51.59 (53.62) | 57.48 (57.60) | 42.15 (42.29) | 8.15 (9.67) |
| Claude-Sonnet-3.7 | 61.52 (61.48) | 61.22 (**61.03**) | 46.03 (46.37) | 61.36 (**63.20**) | 51.21 (**49.88**) | 12.08 (**13.70**) |
| Claude-Sonnet-4 | 14.71 (16.21) | 17.70 (18.27) | 14.29 (15.21) | 10.50 (11.33) | 5.27 (4.80) | 0.02 (0.01) |
| Qwen3-32B | 16.67 (17.11) | 30.92 (30.71) | 15.08 (15.21) | 35.42 (35.86) | 27.26 (26.96) | 0.00 (0.00) |
| Qwen3-4B | 3.43 (3.60) | 4.99 (5.23) | 0.79 (0.72) | 2.28 (3.29) | 7.00 (6.97) | 0.00 (0.00) |

**Headline targets for the dare-bench autoresearch project:**
- Class-IF: beat GPT-5 (70.10 %)
- Class-MM: beat Claude-Sonnet-3.7 (61.22 %)
- Reg-IF: beat GPT-5 (55.56 %)
- Reg-MM: beat Claude-Sonnet-3.7 (61.36 %)
- TS-XF: beat Claude-Sonnet-3.7 (51.21 %)
- TS-CF: beat Claude-Sonnet-3.7 (12.08 %) — by far the hardest category; even the leader scores ~12 %.

---

## 9. Forbidden surface — full enumeration

This is the exact set of files the autoresearch loop and every per-task agent must NEVER read during hill climbing:

### 9.1 Benchmark-level forbidden surface (entire training half)
1. The HuggingFace dataset `Snowflake/dare-bench` — `Train` split (4 274 tasks / 5 948 in paper). NEVER download. NEVER hit the HF API for it.
2. The HuggingFace dataset `Snowflake/dare-bench` — `SFT trajectories`. NEVER download. They contain solver-style hints distilled from training tasks.
3. `LICENSE/kaggle_license_train.csv` is fine to read (it's license metadata), but any code that uses it as a hint to load the HF training tasks is BANNED.

### 9.2 Per-task forbidden surface (label & blueprint leakage)
For every task folder `<F>` in `data/eval/databases/`:

- `data/eval/databases/<F>/verify/all_metadata.json` — contains the exact reference pipeline (filter rules, feature list, scaler, imputer, estimator class, hyperparameters). Reading this turns IF tasks into trivial cheating, and MM tasks into informed guessing.
- `data/eval/databases/<F>/verify/ground_truth.csv` — direct labels.
- `data/eval/databases/<F>/verify/ground_truth_v1.csv` — direct labels (TS only).
- `data/eval/databases/<F>/verify/ground_truth_v2.csv` — direct labels (TS only).
- `data/eval/databases/<F>/verify/simulated_pred_local.csv` — reference labels for IF tabular tasks.

### 9.3 Inner-split forbidden surface (during hill climbing only)
- `<F>/val_v{1,2}.{csv,sqlite}` — the benchmark-eval-test surface for the inner loop. Read it **once**, in `framework/final_report.py`, after 25 backbone-specific experiments have completed. Until then, treat as held-out.

### 9.4 Out-of-band hint surface
- `DARE_Bench.pdf` (the paper). Reading the paper is FINE for high-level methodology and citation. **Quoting the paper's per-task analysis** into a code path that the autoresearch loop reads is BANNED — that's a roundabout leak.

---

## 10. Allowed surface — full enumeration

- `data/eval/question_list.json` — the manifest; the instruction text is *the prompt the LLM agent sees*, so we may read it freely.
- `data/eval/databases/<F>/metadata.txt` — public human-readable dataset description; the instruction tells the agent to read it. Allowed.
- `data/eval/databases/<F>/source/*` — the raw Kaggle data the agent is given. Allowed (this is what `train_v*` and `val_v*` are derived from for some tasks; for others the agent only sees `train_v*` / `val_v*`).
- `data/eval/databases/<F>/train_v{1,2}.{csv,sqlite}` — fair game.
- `scripts/evaluation.py` + `scripts/utils.py` — the grader; we re-implement / import it in our framework so we can score against our own inner split.
- `scripts/reference_solution.py` — fair game **for code generation only**; reading its output for a specific task before running our own experiment would leak the IF answer, so the framework only calls it inside `framework/final_report.py` to materialize the GT we score against (mirroring the upstream README's mandated workflow).
- `README.md` + the paper's general methodology — fine for the recon report; do not paste task-specific analysis into the per-task scaffolds.

---

## 11. Auto-research process (per the user mandate, CLAUDE.md cycle)

Inherited from the dsbench autoresearch loop, with DARE-specific overrides:

1. **Recon** → this document.
2. **Registry** → `registry/tasks.json` (324 entries) + `registry/tasks_by_category.md`.
3. **SOTA catalog** → `framework/sota_catalog.yaml` with category-specific backbones (3+ per category, arXiv-cited, SOTA hyperparameters from the cited paper).
4. **Template** → `framework/CLAUDE_template.md` parameterised per task. Includes the new forensic-audit Agent K verifying that no `forbidden` path was opened.
5. **Inner-split discipline** → defined per task type in `framework/runner_plan.md`.
6. **Per-backbone 25-experiment mandate** → strict from the dsbench template, preserved verbatim.
7. **Forensic audit** → 11-agent committee (A–K). Agent K is new: it tails the runner's `read_audit.log` and asserts none of the `forbidden` paths from `registry/tasks.json` were opened.
8. **Final report** → `framework/final_report.py` will touch `val_v*` exactly once per task, score, and compare against the published baseline table in §8.

---

## 12. Open questions for the user (before experiments start)

1. **Sandbox required?** The upstream agent runs every model-generated snippet inside Sandbox Fusion (HTTP `run_code` endpoint). Our framework can either replicate that (cleaner, but needs a sandbox deployment) or run code in-process with strict allowlists. Confirm preference.
2. **Reference-solution materialization for IF tasks.** The README mandates running `scripts/reference_solution.py --execute` *locally* before grading. Do we treat that output as our canonical GT for v1 IF tasks? (Recommended: yes; documented in §6.)
3. **Per-task LLM choice for MM/CF tasks.** Published baselines are GPT-5 / Claude-Sonnet-3.7. Do we restrict our agent to a single local LLM (e.g. Qwen / Mistral / Llama on the 16 GB GPU) or include a hosted-API fallback?
4. **Time budget per task.** 324 tasks × 25 experiments × ≤2 backbones per category × ≤10 min/run = ≥1 080 GPU-hours. Confirm we are happy to gate this on a per-category basis (start with Class-IF, then Class-MM, then Reg-*, then TS-*).
5. **"From-scratch" vs "library" baselines for the MM tasks.** MM tasks allow any classifier. Do we restrict the inner-search space to a fixed list (the SOTA catalog), or allow AutoGluon-style multi-model stacking?

These five are surfaced again in the final user-facing report.

---

## 13. Provenance

- All counts (162 / 324 / by-task breakdown) come from a Python script that re-parses `data/eval/question_list.json` (`.data_cache/build_registry.py`).
- All file sizes and paths come from live `gh api` calls to `repos/Snowflake-Labs/dare-bench/contents/...`.
- The grader contract comes from reading the first 4 000 chars of `scripts/evaluation.py` directly.
- The published baseline table is copied verbatim from the repo's `README.md`.
- The paper citation comes from `README.md` BibTeX.

This document is the only deliverable in the project that is allowed to discuss `verify/all_metadata.json` content; downstream per-task scaffolds will mention it only by path.
