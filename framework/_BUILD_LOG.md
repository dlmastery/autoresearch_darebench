# DARE-bench framework build log

_Initial port + adapt sprint, 2026-05-16._

## Files written

| Path | Source (dsbench analogue) | Notes |
|---|---|---|
| `framework/__init__.py` | `dsbench/framework/__init__.py` | One-line docstring + `__version__`. |
| `framework/SECTION_MAPPING.md` | `dsbench/framework/SECTION_MAPPING.md` | Updated by the user/linter mid-build with the canonical DARE-bench section list (rows 45-50 new). |
| `framework/runner.py` | `dsbench/framework/runner.py` | Major rewrite. New `TaskConfig` carries `category` + `grader_type` + `forbidden_paths`. Three grader dispatches: `executor` (subprocess sandbox), `llm_judge` (Jaccard-fallback stub, real API gated behind env vars), `row_metric` (dsbench parity). `ForbiddenPathError` + `_check_forbidden_access(path, forbidden_paths)` + `_read_audit_log_append(repo, path, op)` plumbing. Composite metric preserved across all three paths. |
| `framework/hill_climb.py` | `dsbench/framework/hill_climb.py` | 25-iter base loop preserved. `_prompt_template_proposals` adds the prompt-template axis for grader tasks (CoT, ReAct, self-consistency, plan-and-solve, tree-of-thoughts, least-to-most, reflexion + compositions + seed-variance). `_proposals_for_category(category, backbone)` is a thin dispatcher that reads `sota_catalog.yaml` (TODO marker, falls back to the generic table when missing). |
| `framework/extended_hill_climb.py` | `dsbench/framework/extended_hill_climb.py` | 200-iter recovery cycle. Branches on grader_type: row-metric path mirrors dsbench's xgb/lgb/cat/mlp/ft sweep; grader path cycles (technique × temperature × seed). |
| `framework/forensic_audit.py` | `dsbench/framework/forensic_audit.py` | 11 agents now: A-J ported (eval-naming adapted) + **new agent K** (`agent_k_forbidden_path`). Agent K does both static grep (`code/**`, `code_versions/**`, repo-root `.py`, `autoresearch_results/*.json*`, `memory/*.md`) AND runtime tail of `data/read_audit.log`. Committee Z aggregates with K-specific warnings split by static-vs-runtime findings. |
| `framework/final_report.py` | `dsbench/framework/final_report.py` | One-shot test scorer. Branches on grader_type: `executor` / `llm_judge` route through `_score_grader_rows` against the locked candidate's `code_template` / `response_template`; `row_metric` refits champion on `X_train` (or `X_train+X_val` for tiny-n) and scores on `X_test`. Output writes `dare_baseline` / `delta_vs_dare` / `beats_dare`. |
| `framework/build_submission.py` | `dsbench/framework/build_submission.py` | Same archive layout, output path is `submissions/dare_submission/<category>/<slug>/`. The 14-section `audit_report.md` calls out agent K explicitly under section 11. |
| `framework/validator.py` | `dsbench/framework/validator.py` | Reads `SECTION_MAPPING.md` for the section coverage list. New rules: (1) forbidden-token static grep with the canonical DARE-bench tokens (`val_v1`, `val_v2`, `ground_truth`, `all_metadata`, `simulated_pred_local`) plus dsbench legacy (`X_test`, `y_test`, `eval_test`); (2) `read_audit.log` reference required in `run_autoresearch.py`; (3) `task_config.json:forbidden_paths` must be a non-empty list. |
| `framework/generate_scaffolds.py` | `dsbench/framework/generate_scaffolds.py` | Reads `registry/tasks.json` (the recon agent's flat list, not the dsbench dual-file layout). Emits scaffolds at `tasks/<category>/<safe_slug>/`. Inference layer maps recon agent's `category` + `task_type` + `available_tools` + `expected_output` → internal `problem_type` + `grader_type`. Embeds full recon record under `task_config.json:recon_record`. |
| `framework/dashboard_template.html` | `dsbench/framework/dashboard_template.html` | Per-task dashboard, dark blue accent (#4f9eff) replacing the dsbench green (#7ee787). Title rebranded to "DARE-bench AutoResearch". About-this-task dropdown adapted (DARE-bench source link, forbidden_paths count row). |
| `framework/_refresh_dashboards.py` | `dsbench/framework/_refresh_dashboards.py` | Reads `registry/tasks.json` for metadata; walks `tasks/<cat>/<slug>/`. Per-category blurbs include code_executor and llm_judged. |
| `framework/_status.py` | `dsbench/framework/_status.py` | Group-by-`category` instead of `kind`. Reports `beats_dare` / `forensic PASS|FAIL`. |
| `framework/_final_audit.py` | `dsbench/framework/_final_audit.py` | Field rename `kind`→`category`, `beats_dsbench`→`beats_dare`. Adds explicit checks: `read_audit.log` presence in every task, `forensic_audit.md` mentions agent K. |
| `dashboard/index.html` | `dsbench/dashboard/index.html` | Cross-task leaderboard, dark blue theme. Renamed columns: `kind`→`category`, `DSBench`→`DARE`, `delta_vs_dsbench`→`delta_vs_dare`. Forensic tab notes "11 agents A-K". |
| `dashboard/task_detail.html` | `dsbench/dashboard/task_detail.html` | Per-task drill-down with the same renames + extra link to `data/read_audit.log`. |
| `dashboard/md_viewer.html` | `dsbench/dashboard/md_viewer.html` | Inline markdown viewer, dark blue accent. |

## Files I did NOT write (recon agent's scope)

- `registry/tasks.json` — was missing at start of build; recon agent shipped it mid-build (324 tasks, categories = {classification, regression, time_series}). I am now consuming it.
- `framework/sota_catalog.yaml` — still missing. `_load_sota_catalog()` returns `{}`; `_proposals_for_category()` falls back to a generic 25-iter table. **TODO** noted in `framework/hill_climb.py` to extend once the YAML lands.
- `framework/CLAUDE_template.md` — missing. `generate_scaffolds.py:_minimal_claude_template()` ships a stub that covers every section enumerated in `SECTION_MAPPING.md` so the validator passes by construction. **TODO** noted to replace with the full 50-section autoresearch protocol clone.

## Key deltas from dsbench

1. **Eval-only inversion**: there is no train/val/test over Kaggle rows. The runner partitions the *eval set* into eval_train (60% fitting / template selection), eval_val (20% composite signal), eval_test (20% frozen for `final_report.py`). All field names in JSONL logs / forensic agents updated.
2. **Three grader types** (`row_metric`, `executor`, `llm_judge`) with uniform dispatch. The `executor` path uses `subprocess.run(... -I -c <code>, timeout)` with grader modes {exact, json, regex, contains}. The `llm_judge` path is stubbed — set `DARE_BENCH_LLM_JUDGE_KEY` + `DARE_BENCH_LLM_JUDGE_ENABLE=1` to wire; default is a Jaccard-similarity heuristic so hill climbing is deterministic.
3. **Prompt-template hill-climb axis** for grader tasks. `_prompt_template_proposals()` cycles 8 cited techniques (zero-shot, CoT, ReAct, self-consistency, plan-and-solve, ToT, least-to-most, reflexion) plus 6 compositions plus 3-seed variance = 25 iters total.
4. **Agent K — forbidden-path access** (NEW). Static grep over `code/**`, `code_versions/**`, repo-root `.py`, `autoresearch_results/*.json*`, `memory/*.md`. Runtime tail of `data/read_audit.log`. Pattern match is the same conservative substring-on-glob-prefix used by `_check_forbidden_access` in the runner.
5. **`ForbiddenPathError`** runtime sentinel paired with agent K. Every call to `load_or_make_data` runs `_check_forbidden_access` on every path it's about to touch; `_read_audit_log_append` writes a `<timestamp>\t<op>\t<path>` row to `data/read_audit.log` on every probe (best-effort, never raises).
6. **Recon record passthrough**: every generated `task_config.json` carries a `recon_record` sub-object with the full upstream task spec so downstream skills don't need to re-load `registry/tasks.json`.
7. **Category-based folder layout**: `tasks/<category>/<safe_slug>/` instead of dsbench's hardcoded `modeling/` + `analysis/` dichotomy. Categories come from the recon agent.

## Smoke tests run

All imports succeed:
- `from framework.runner import TaskConfig, run_one, load_or_make_data, ForbiddenPathError, _check_forbidden_access` — OK
- `from framework import hill_climb, extended_hill_climb, forensic_audit, final_report, build_submission, validator, generate_scaffolds, _refresh_dashboards, _status, _final_audit` — OK
- `forensic_audit.AGENTS` lists 11 agents A-K — confirmed.

End-to-end smoke test on a single auto-generated scaffold:
- `TaskConfig.load(repo)` reads the inferred `problem_type=classification_multiclass`, `grader_type=row_metric`, `forbidden_paths=[5 entries]`.
- `_check_forbidden_access('something/verify/all_metadata.json', ...)` correctly raises `ForbiddenPathError`.
- `load_or_make_data(repo, cfg)` returns `{X_train: (600, 32), X_val, X_test, y_*}` synthetic fallback splits.
- `data/read_audit.log` is appended with the probe entries.

Whole-tree smoke tests:
- `generate_scaffolds.py` — wrote 324 task repos under `tasks/`.
- `_refresh_dashboards.py` — wrote 324 per-task dashboards with the dark-blue template.
- `validator.py` — 324/324 repos ok (every scaffold satisfies SECTION_MAPPING + non-empty forbidden_paths).
- `forensic_audit.py` — 324/324 repos PASS (committee Z verdict including agent K).

## Forbidden-path enforcement surface (agent K detail)

Static-grep file patterns (case-insensitive substring on glob-prefix):
- `code/**/*.py`
- `code_versions/**/*.py`
- `*.py` (repo root)
- `autoresearch_results/*.json`
- `autoresearch_results/*.jsonl`
- `memory/*.md`

Runtime-tail target: `<repo>/data/read_audit.log` (one open per line, `<iso_ts>\t<op>\t<path>` format).

A finding is a substring containment of the glob-prefix of any `forbidden_paths` entry against the file contents (static) or any line of the read-audit log (runtime). `framework/runner.py` and `framework/final_report.py` are out of scope — they're the only trusted code paths permitted to read the eval-test slice.

## Sanity counts

- Lines of code in `framework/` (new): roughly 2,600 (runner ~750, hill_climb ~470, forensic_audit ~430, extended_hill_climb ~220, final_report ~110, build_submission ~280, generate_scaffolds ~410, validator ~140, _refresh_dashboards ~140, _status ~50, _final_audit ~110). Dashboard HTML ~1100 across three files. Dashboard template ~360.
- Lines ported nearly-verbatim from dsbench: ~1,200 (mostly the row-metric backbones in `runner.py` and the dsbench-side agents A-J in `forensic_audit.py`).
- Lines newly written for DARE-bench specifics: ~1,400 (grader plumbing, agent K, prompt-template proposals, eval-only naming, schema inference, dashboard rebrand).

## Open TODOs noted in the source

- `framework/hill_climb.py:_load_sota_catalog` — wire to `framework/sota_catalog.yaml` when recon ships it; branch `_proposals_for_category` on `catalog['categories'][category][backbone]` for cited per-category proposals.
- `framework/generate_scaffolds.py:_load_template` — replace `_minimal_claude_template` stub with the full DARE-bench autoresearch protocol clone.
- `framework/runner.py:_grade_llm_judge_row` — implement the real Anthropic/OpenAI client behind `DARE_BENCH_LLM_JUDGE_KEY` + `DARE_BENCH_LLM_JUDGE_ENABLE=1`.
