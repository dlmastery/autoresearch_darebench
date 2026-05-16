# dare-bench autoresearch — pre-experiment status

**Date:** 2026-05-16  •  **Phase:** pre-experiment plan complete  •  **No experiments have been run.**

This document enumerates exactly what is built today and what the next sprint must add before a single experiment fires. The dsbench equivalent (`C:/Users/evija/dsbench/STATUS.md`) reached "112/112 audited OK + hill-climb running"; dare-bench is one sprint behind that — recon + framework documents + registry are in place; runners / hill-climb / audit code are NOT.

## DONE — pre-experiment plan

| Deliverable | Path | Status |
|---|---|---|
| Recon report (≥ 1 200 words; real DARE-bench counts; forbidden surface enumerated) | `docs/_RECON.md` | ✅ |
| Per-task registry (324 entries, JSON-loadable) | `registry/tasks.json` | ✅ |
| Tasks-by-category report | `registry/tasks_by_category.md` | ✅ |
| Per-category SOTA backbone catalog (≥ 3 backbones each, arXiv-cited, YAML-loadable) | `framework/sota_catalog.yaml` | ✅ |
| Parameterised per-task CLAUDE template (eval-only inversion + Agent K + per-category backbones) | `framework/CLAUDE_template.md` | ✅ |
| Section-coverage map (44 dsbench-lineage sections + 6 DARE-specific) | `framework/SECTION_MAPPING.md` | ✅ |
| Runner design plan (NOT code) | `framework/runner_plan.md` | ✅ |
| Top-level README | `README.md` | ✅ |
| This status doc | `STATUS.md` | ✅ |
| .gitignore | `.gitignore` | ✅ |

Sanity checks:

- `python -c "import json; print(len(json.load(open('registry/tasks.json'))))"` → **324**
- `python -c "import yaml; d=yaml.safe_load(open('framework/sota_catalog.yaml')); print(sum(len(d[c]['recommended_backbones']) for c in ('classification','regression','time_series')))"` → **20 backbones total** (5 + 6 + 9), each with `paper_full_citation`, `arxiv`, and `hyperparameters`.

## Registry breakdown (`registry/tasks.json`)

- 324 task entries (162 source folders × 2 question variants)
- By category: classification = 136, regression = 84, time_series = 104
- By variant tag: Class-IF = 68, Class-MM = 68, Reg-IF = 42, Reg-MM = 42, TS-XF = 52, TS-CF = 52
- Every entry has a `forbidden` array enumerating the per-task paths Agent K will enforce
- `n_train_rows` / `n_eval_rows` are deliberately `None` until a downloader fetches the actual SQLite/CSV files (we don't peek at row counts pre-experiment)

## SOTA catalog summary (`framework/sota_catalog.yaml`)

| Category | Backbones | Frontier / foundation | Classical |
|---|---|---|---|
| classification | xgboost, catboost, ft_transformer, tabpfn, llm_codegen_if | TabPFN (2023), LLM-codegen (2023) | XGBoost (2016), CatBoost (2018) |
| regression | lightgbm, catboost_regressor, ngboost, ft_transformer_regressor, tabpfn_regressor, llm_codegen_if | TabPFN v2 (2025 Nature), LLM-codegen | LightGBM (2017), NGBoost (2020) |
| time_series | gbm_with_lag_features, patchtst, itransformer, timemixer, chronos_bolt, timesfm, moirai, time_moe, llm_codegen_xf | Chronos-Bolt (2024), TimesFM (2024), Moirai (2024), Time-MoE (2025), TimeMixer (2024) | GBM-with-lag (2019), PatchTST (2023) |

Every backbone has hyperparameters sourced verbatim from the cited paper (e.g. PatchTST patch_len=16, stride=8, d_model=128, n_heads=16, n_layers=3 from arXiv:2211.14730 §4.1).

## TODO — next sprints

### Sprint 1 — framework code (target: 1 week)

| File | Purpose | Depends on |
|---|---|---|
| `framework/runner.py` | Generic single-experiment runner. Pins to safe P-cores. Implements the contract in `runner_plan.md` §2-§7. Train+val_inner ONLY; never reads `val_v*` or `verify/*`. Emits `read_audit.log` for Agent K. | `runner_plan.md` |
| `framework/hill_climb.py` | 25-iter-per-backbone outer loop. Pre-writes the 4-field reasoning blob; fills `verdict` + `learning` after. | `runner.py` |
| `framework/validator.py` | Reads `SECTION_MAPPING.md`; substring-asserts each row in each per-task `CLAUDE.md`. Static-greps for forbidden substrings in runners. Target: 324/324 ok. | `SECTION_MAPPING.md` |
| `framework/forensic_audit.py` | Per-task 11-agent pipeline (A-K + Z committee verdict). Agent K is new — tails `data/read_audit.log` and asserts no forbidden-path open. | `runner.py`, `registry/tasks.json` |
| `framework/generate_scaffolds.py` | Builds 324 per-task scaffolds under `tasks/<category>/<task_id>/` from `framework/CLAUDE_template.md`. | `CLAUDE_template.md`, `registry/tasks.json` |
| `framework/final_report.py` | One-shot final-scoring run that touches `val_v*` and `verify/*` exactly once per task. Imports `scripts/evaluation.py::evaluate_prediction` from the upstream repo. | `runner.py` |
| `framework/build_registry.py` | Wraps `.data_cache/build_registry.py`. | `.data_cache/build_registry.py` |
| `framework/build_submission.py` | 14-section explainability audit per champion. | `runner.py` |
| `framework/dashboard_template.html` | Per-task dashboard skeleton (backbone tabs, sortable, reasoning panel). | `runner.py` |
| `framework/status.py` + `framework/_status.py` | Live snapshot CLI. | `experiment_log.jsonl` |
| `framework/__init__.py` | Marker. | — |

### Sprint 2 — per-task scaffolds (target: 1 day after Sprint 1)

For each of the 324 entries in `registry/tasks.json`, instantiate under `tasks/<category>/<task_id>/`:

- `CLAUDE.md` rendered from `framework/CLAUDE_template.md`
- `README.md`, `paper.md`, `paper_abstract.md`
- `task_config.json` (split_hashes filled at first runner invocation), `seed_reasoning.json`
- `memory/project_autoresearch_checkpoint.md`
- `autoresearch_results/{dashboard.html, experiment_log.jsonl, experiment_summary.md, research_journal.md, reasoning_annotations.json, decisions/, winners/}`
- `data/{splits.py, features.py, inner_split.npz, read_audit.log, .data_cache/}`
- `run_autoresearch.py` / `hill_climb.py` / `third_party_audit.py` (thin wrappers to framework)

Target: validator passes 324/324.

### Sprint 3 — initial hill climb (per variant_tag, in order)

Run in this order to retire risk progressively:

1. Classification-MM (68 tasks × 3 backbones × 25 iters = 5 100 experiments) — easiest forensics, biggest GBM-vs-LLM gap.
2. Regression-MM (42 × 3 × 25 = 3 150 experiments).
3. Classification-IF (68 × 1 × 25 = 1 700) — LLM-codegen, exercises prompt scaffolding.
4. Regression-IF (42 × 1 × 25 = 1 050).
5. TimeSeries-XF (52 × 3 × 25 = 3 900) — exogenous features.
6. TimeSeries-CF (52 × 3 × 25 = 3 900) — canonical forecasting, hardest published target.

Grand total (best case, before recovery cycles): **18 800 experiments**.

### Sprint 4 — forensic audit, dashboards, final report

- Run 11-agent audit on all 324 tasks; target 324/324 PASS.
- Cross-task dashboard at `dashboard/index.html` reading `registry/final_rollup.json`.
- Per-task 14-section explainability reports under `submissions/darebench_submission/<category>/<task_id>/`.
- `framework/final_report.py` one-shot run; updates `registry/final_rollup.json`.

## Risks tracked pre-experiment

1. **Sandbox availability.** The upstream DARE-Bench runs every LLM-generated snippet in Sandbox Fusion. If we replicate that, we need an HTTP run-code endpoint. If we don't, we must lock our in-process executor against `subprocess` / `os` / network.
2. **Reference-solution determinism.** The README warns IF-task GT is environment-dependent (numpy / sklearn / OS / package versions). Our scoring against `verify/simulated_pred_local.csv` is *only* valid if we re-run `scripts/reference_solution.py --execute` inside `framework/final_report.py` for our own environment first.
3. **LLM provider for IF tasks.** Published baselines used GPT-5, Claude-Sonnet, GPT-o4-mini. If we restrict to local Qwen / Llama on the 16 GB GPU, IF-task absolute scores may lag the headlines — the "beat the baseline" target may need a hosted-API fallback for IF.
4. **Time-series CF is brutal.** The published TS-CF champion is Claude-Sonnet-3.7 at 12.08 %. We need a frontier foundation model (Chronos-Bolt-base + Moirai-base + TimesFM 2.0) to have any chance.
5. **Agent K runtime cost.** Patching `builtins.open` adds ~5 µs per file open. Negligible for hill climb (~10 ops/exp); needs benchmarking on time-series tasks that load multi-table SQLite.

## Open questions for the user (mirror of `docs/_RECON.md` §12)

1. Sandbox isolation strategy (Sandbox Fusion HTTP vs in-process allowlist).
2. Treat `scripts/reference_solution.py --execute` output as canonical GT for v1 IF tasks (recommended yes; need confirmation).
3. LLM backend for IF tasks (local vs hosted).
4. Per-task wall-clock budget (fixed ~1.5 h average vs adaptive).
5. Cross-task pooling — confirmed FORBIDDEN by template; revisit if performance is dire.

## Done-criteria for "ready to fire experiments"

- [ ] Sprint 1 complete: all 8 framework Python files exist, type-check, pass a smoke-test on 1 task.
- [ ] Sprint 2 complete: 324/324 scaffolds; `framework/validator.py --strict` returns ok.
- [ ] Agent K dry-run (no actual training) returns 324/324 PASS on the scaffold-only `read_audit.log` files.
- [ ] One end-to-end smoke task (`vishushekhar-pokemonunitedataset-class__v2`) completes 25 XGBoost experiments and writes the full artefact set without touching `verify/*` or `val_v*`.
- [ ] User has answered the 5 open questions in `_RECON.md` §12.

When all five are checked, Sprint 3 (the actual hill climb) is unlocked.
