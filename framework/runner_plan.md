# runner_plan.md — Plan for `framework/runner.py` (DARE-bench)

> NOT code — this is the design contract. Implementation lands in the next sprint.

## 1. What "one experiment" means in DARE-bench

DARE-bench has two qualitatively different grader contracts, so we split the runner into two specialisations behind a shared interface.

### 1.1 Row-graded experiment (Classification-MM, Regression-MM, TimeSeries-XF, TimeSeries-CF)

For these variants the grader is row-aligned (`row_id` or composite-key merge) and produces a single scalar (`macro_f1`, `clipped_r2`, `clipped_r2`, `clipped_r2` respectively).

```
experiment = (
    task_id,                     # registry slug, e.g. "vishushekhar-pokemonunitedataset-class__v2"
    backbone,                    # entry from sota_catalog.yaml::<category>.recommended_backbones
    hyperparameters,             # JSON dict of overrides on top of sota_catalog defaults
    seed,                        # one of [42, 0, 99]
    inner_split_hash,            # SHA256 of data/inner_split.npz
)
output:
    composite,                   # min(val_inner, train_inner) - 0.05 * |gap|
    train_inner_score,
    val_inner_score,
    test_inner_score,            # logged but NOT used for ranking
    fit_seconds,
    predict_seconds,
    decisions_csv_path,
    reasoning_blob,              # 6-field
    read_audit_log_path,         # Agent K consumes
```

### 1.2 Instruction-graded experiment (Classification-IF, Regression-IF)

For IF variants the prompt names an exact pipeline; the grader is `exact_match_accuracy` (class) or `np.allclose` (reg). The "backbone" here is an LLM code-generation strategy, not an ML model.

```
experiment = (
    task_id,
    backbone="llm_codegen_if",
    prompt_template_version,     # named template in framework/prompts/
    retrieval_recipe,            # e.g. "few_shot_3_random" / "few_shot_3_nearest_metadata"
    code_template,               # skeleton the model must fill in
    retry_budget,                # int, e.g. 3
    temperature,                 # float, 0.0 default for IF
    seed,
)
output:
    composite,                   # exact_match_inner - 0.05 * deviation_from_reference_pipeline
    exact_match_inner,           # match on inner val rows
    pipeline_compliance,         # static check: does the generated code mention every required step?
    fit_seconds,                 # = LLM-call wall clock
    decisions_csv_path,          # row-level true/pred/error
    reasoning_blob,
    read_audit_log_path,
```

`pipeline_compliance` is computed by parsing the generated code AST against a checklist derived from the public `question_v1` prompt only — **never from `verify/all_metadata.json`**.

## 2. Shared runner interface

```
runner.run_one(
    task_id: str,
    backbone: str,
    overrides: dict,
    seed: int,
    out_dir: Path,
) -> ExperimentResult:
    """
    1. _pin_to_safe_cores()                                          # P-cores only
    2. load_or_make_data(task_id, inner_split_hash)                   # caches under data/.data_cache/
    3. start_read_audit(out_dir/"read_audit.log")                    # NEW for DARE-bench
    4. fit(backbone, train_inner, hyperparameters)
    5. score on train_inner, val_inner, test_inner                   # NEVER on val_v* during hill climb
    6. write decisions_csv (id, true, pred, error, hash)
    7. stop_read_audit()
    8. write experiment_log.jsonl row
    9. update best_config.json if new champion
   10. snapshot code under code_versions/<backbone>_<iter>/ if first-time-best
   11. return ExperimentResult
"""
```

`start_read_audit` patches `builtins.open` to log every file path opened by user code. Agent K post-processes the log.

## 3. JSON log schema (per experiment, append-only to `experiment_log.jsonl`)

```jsonc
{
  "exp_id": 42,                                                       // monotonic
  "ts": "2026-05-16T12:34:56Z",
  "task_id": "vishushekhar-pokemonunitedataset-class__v2",
  "category": "classification",
  "variant_tag": "Classification-MM",
  "backbone": "xgboost",
  "hyperparameters": { "max_depth": 7, "learning_rate": 0.03, "...": "..." },
  "seed": 42,
  "inner_split_hash": "sha256:…",
  "scores": {
    "train_inner": 0.9412,
    "val_inner":   0.8732,
    "test_inner":  0.8689,
    "composite":   0.8392
  },
  "metric": "macro_f1",
  "fit_seconds":     12.4,
  "predict_seconds":  0.8,
  "decisions_csv":   "decisions/exp42_decisions.csv",
  "read_audit_log":  "read_audit.log",
  "code_snapshot":   "code_versions/xgboost_42/",
  "reasoning": {
    "diagnosis":  "...",
    "citations":  ["arXiv:1603.02754", "sota_catalog.yaml::classification.xgboost"],
    "hypothesis": "...",
    "prediction": "...",
    "verdict":    "...",
    "learning":   "..."
  },
  "is_champion": false,
  "champion_delta": -0.0017
}
```

For IF tasks, add `prompt_template_version`, `retrieval_recipe`, `retry_count`, `pipeline_compliance` to the `scores` and top-level fields.

## 4. Composite metric

### 4.1 Row-graded variants (MM / XF / CF)

```python
composite = min(val_inner, train_inner) - 0.05 * abs(val_inner - train_inner)
```

Same as dsbench. Penalises overfitting (large train-val gap) and underfitting (low min).

### 4.2 Instruction-graded variants (IF)

```python
composite = exact_match_inner - 0.05 * deviation_from_reference_pipeline
```

Where:
- `exact_match_inner` is the fraction of inner-val rows where the generated code's prediction matches the reference-solution output on the **same** inner-val rows. The reference solution is regenerated locally inside `framework/final_report.py` only — but for hill-climb scoring on the inner split we approximate by running the *currently best LLM-generated code path* on a held-out 20 % of `train_v*` rows and comparing against the deterministic pipeline implied by the public `question_v1` prompt. (See "Approximation note" below.)
- `deviation_from_reference_pipeline` is an AST-based score in `[0, 1]` measuring how many of the prompt-named steps (filter rules, feature list, scaler, encoder, estimator, kwargs) are present in the generated code. Used as a tie-breaker.

The 0.05 weight matches dsbench's "gap penalty" weight for visual consistency on the dashboard.

#### Approximation note for IF hill climbing

Because the *true* reference-solution output exists only inside `verify/simulated_pred_local.csv` (FORBIDDEN), we materialise our own inner reference by:

1. Parsing the public `question_v1` prompt deterministically (regex on the well-structured instruction template — DARE-bench prompts are highly templated).
2. Running the parsed pipeline on a 20 % stride-5 hold-out of `train_v1`. This produces an in-distribution proxy of the IF ground truth.
3. Scoring candidate LLM outputs against this proxy.

`framework/final_report.py` is the only place that regenerates the upstream reference on the official `val_v1`.

Agent F (static-code grep) confirms `verify/simulated_pred_local.csv` is never referenced by the runner.

## 5. Inner-split materialisation (`framework/data/splits.py`)

```python
def materialise_inner_split(task: dict) -> dict:
    """
    task: one entry from registry/tasks.json
    Returns dict with keys train_inner / val_inner / test_inner (DataFrames + targets).
    Writes data/<task_id>/inner_split.npz with the row indices used.
    """
    if task["category"] in ("classification", "regression"):
        # Stride-5 interleaved on train_v*
        rows = load_train(task)                  # CSV or SQLite -> DataFrame
        n = len(rows)
        idx = np.arange(n)
        train_mask = (idx % 5) < 3
        val_mask   = (idx % 5) == 3
        test_mask  = (idx % 5) == 4
        return {
            "train_inner": rows[train_mask],
            "val_inner":   rows[val_mask],
            "test_inner":  rows[test_mask],
        }
    elif task["category"] == "time_series":
        rows = load_train(task)
        rows = rows.sort_values(time_column)     # time_column from metadata.txt heuristic
        n = len(rows)
        return {
            "train_inner": rows.iloc[: int(n*0.70)],
            "val_inner":   rows.iloc[int(n*0.70): int(n*0.85)],
            "test_inner":  rows.iloc[int(n*0.85):],
        }
```

The split hash is `sha256(np.savez_compressed(...))` and is recorded in `task_config.json::split_hashes`. Agent A checks it on every experiment.

## 6. Forbidden-surface guards (runner-side)

The runner installs three guards before `fit()`:

1. **Open-path interceptor**: patches `builtins.open` and `pandas.read_*` to (a) log every absolute path to `read_audit.log`, (b) raise `ForbiddenAccessError` immediately if the path matches any entry in `task["forbidden"]`.
2. **HTTP interceptor**: monkeypatches `requests.get`, `urllib.request.urlopen`, `huggingface_hub.hf_hub_download` to refuse any URL containing `huggingface.co/datasets/Snowflake/dare-bench` substring.
3. **Static AST scan**: at runner startup, scans `run_autoresearch.py` and `hill_climb.py` for the forbidden substrings (`val_v1`, `val_v2`, `ground_truth`, `all_metadata`, `simulated_pred_local`) and refuses to start if any are found in the runner-side code.

The composite of these three is what Agent K validates after a 25-iter batch.

## 7. Per-experiment artefact set (what the runner writes)

```
autoresearch_results/
├── experiment_log.jsonl                    # appended
├── experiment_summary.md                   # row appended
├── research_journal.md                     # paragraph appended
├── reasoning_annotations.json              # exp<N> key updated
├── best_config.json                        # overwritten if new champion
├── decisions/
│   └── exp<N>_decisions.csv                # one per experiment
└── (if first-time-best for this backbone)
    └── ../code_versions/<backbone>_champion/
```

Outside of `autoresearch_results/`:
```
data/read_audit.log                         # appended
memory/project_autoresearch_checkpoint.md   # overwritten
```

## 8. Wall-clock budget (per task, 25 iters per backbone)

| variant_tag | Primary backbones (n) | Avg s/exp | Budget per task |
|---|---:|---:|---:|
| Class-IF | 1 (LLM-codegen) | ~30 s (incl. LLM API) | ~12 min |
| Class-MM | 3 (xgb, cat, ftt) | ~45 s | ~1 h |
| Reg-IF | 1 (LLM-codegen) | ~30 s | ~12 min |
| Reg-MM | 3 (lgb, cat, ftt-reg) | ~45 s | ~1 h |
| TS-XF | 3 (gbm-lag, iTr, Moirai) | ~150 s (Moirai-base) | ~3 h |
| TS-CF | 3 (PatchTST, ChronosBolt, TimesFM) | ~150 s | ~3 h |

162 folders × ~1.5 h / folder = ~243 wall-clock hours across both variants (best case, single-GPU). Confirmed acceptable for an offline batch; the next sprint adds an inter-task scheduler.

## 9. Final-report flow (`framework/final_report.py`, separate from runner)

This is the ONLY code path that touches `val_v*` and `verify/*`. After all 25 iters per backbone for a task have completed:

1. Pick the champion from `best_config.json`.
2. Materialise the IF reference solution if needed (`scripts/reference_solution.py --execute`).
3. Score the champion's predictions against `verify/{ground_truth | simulated_pred_local | ground_truth_v{1,2}}.csv` using the upstream evaluator (`scripts/evaluation.py::evaluate_prediction`).
4. Write `autoresearch_results/final_report.json` and the per-task entry in `registry/final_rollup.json`.
5. Update the cross-task dashboard `dashboard/index.html` (compares to the published baseline table in `_RECON.md` §8).

Agent K runs ONE more time over the final-report invocation's `read_audit.log` and confirms that the only paths opened are `verify/*` and `val_v*` for the task in question — no other tasks' forbidden surfaces leak in.

## 10. Open implementation questions

These are tracked in `STATUS.md` and will be answered before the runner is implemented:

1. Sandbox isolation (Sandbox Fusion vs in-process allowlist) — pending user decision.
2. LLM backend for IF tasks — local Qwen / Llama vs hosted API.
3. Per-task time budget — fixed 1.5 h average vs adaptive.
4. Cross-task pooling — confirmed FORBIDDEN by template (rule §39); revisit if needed.
5. Whether to enable the runner's HTTP interceptor by default (it disallows even reading the paper PDF over the network — overkill?).
