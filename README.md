# DARE-bench AutoResearch (eval-only)

**Autonomous solver for DARE-Bench (ICLR 2026)** — Karpathy-style hill climbing applied to each of the **324 evaluation-half** tasks of [Snowflake-Labs/dare-bench](https://github.com/Snowflake-Labs/dare-bench), and **only** the evaluation half. The benchmark's 4 274-task training half (hosted on HuggingFace at `Snowflake/dare-bench`) is FORBIDDEN.

Each benchmark variant is treated as its own autoresearch run with its own `CLAUDE.md`, paper digest, runner, hill-climb loop, dashboard, audit reports, and winner archive — mirroring the dsbench pattern at `C:/Users/evija/dsbench/`, with a hard inversion of the "use train, test on eval" contract: here we are forbidden to use the benchmark's training tasks at all.

A validator / 11-agent forensic auditor (A-K) compares every generated per-task `CLAUDE.md` against `framework/SECTION_MAPPING.md`, then runs static + dynamic checks (including the new **Agent K** forbidden-surface read audit) to refuse any task whose runner ever opened a forbidden file (`verify/all_metadata.json`, `verify/ground_truth*.csv`, `verify/simulated_pred_local.csv`, the official `val_v*` files, or the HuggingFace train split).

## Goal

> Meet or beat the DARE-Bench paper's published headline baselines on **every** of the 324 evaluation tasks, by treating each `(folder, variant)` as its own autoresearch run.

Per the paper's released-subset leaderboard:

| variant_tag | Headline (released subset) | Full eval (paper) |
|---|---:|---:|
| Classification-IF | GPT-5: **70.10 %** | 69.81 % |
| Classification-MM | Claude-Sonnet-3.7: **61.22 %** | 61.03 % |
| Regression-IF | GPT-5: **55.56 %** | 57.24 % |
| Regression-MM | Claude-Sonnet-3.7: **61.36 %** | 63.20 % |
| TimeSeries-XF | Claude-Sonnet-3.7: **51.21 %** | 49.88 % |
| TimeSeries-CF | Claude-Sonnet-3.7: **12.08 %** | 13.70 % |

## Eval-only inversion (the most important rule)

DARE-Bench is split benchmark-wide:

- **benchmark-train** — 4 274 tasks on HuggingFace `Snowflake/dare-bench`. **FORBIDDEN.** Never download, never reference, never let the agent peek.
- **benchmark-eval** — 324 tasks in `data/eval/` of the source repo. **THIS is the working surface.**

Within each eval task there is a further forbidden surface:

- `data/eval/databases/<folder>/verify/all_metadata.json` — the reference-pipeline spec (the answer key for IF tasks).
- `data/eval/databases/<folder>/verify/ground_truth.csv` / `ground_truth_v{1,2}.csv` — labels.
- `data/eval/databases/<folder>/verify/simulated_pred_local.csv` — reference IF outputs.
- `data/eval/databases/<folder>/val_v{1,2}.{csv,sqlite}` — held out for the inner loop's "final report" only.

During hill climbing, the framework fits on a stride-5 inner-split of `train_v*` (tabular) or temporal 70/15/15 of `train.csv` (time_series), validates on the inner val slice, and only writes to / reads from `val_v*` and `verify/*` inside `framework/final_report.py`, ONCE per task. Agent K of the forensic audit tails `data/read_audit.log` and **fails the run** if any forbidden path was opened.

## Layout

```
dare-bench/
├── docs/
│   └── _RECON.md                    # ground-truth recon of the upstream repo
├── registry/
│   ├── tasks.json                   # 324 task entries (162 folders × 2 variants)
│   └── tasks_by_category.md         # counts per category and variant tag
├── framework/
│   ├── CLAUDE_template.md           # parameterised per-task autoresearch template
│   ├── SECTION_MAPPING.md           # validator section-coverage contract
│   ├── sota_catalog.yaml            # per-category SOTA backbones (3+ each, arXiv-cited)
│   └── runner_plan.md               # design contract for framework/runner.py (next sprint)
├── README.md                        # this file
├── STATUS.md                        # pre-experiment status + TODO list
├── .gitignore
└── .data_cache/                     # local cache of question_list.json + helper scripts
```

Future sprints will add `framework/runner.py`, `framework/hill_climb.py`, `framework/validator.py`, `framework/forensic_audit.py`, `framework/generate_scaffolds.py`, `framework/final_report.py`, `framework/dashboard_template.html`, plus 324 per-task scaffolds under `tasks/<category>/<task_id>/`.

## Quick start (after the runner sprint lands)

```powershell
# 1. Re-build the registry from the cached question_list.json
& "C:/Users/evija/anaconda3/python.exe" framework/build_registry.py

# 2. Generate all 324 task scaffolds from framework/CLAUDE_template.md
& "C:/Users/evija/anaconda3/python.exe" framework/generate_scaffolds.py

# 3. Audit every generated repo against framework/SECTION_MAPPING.md
& "C:/Users/evija/anaconda3/python.exe" framework/validator.py --strict

# 4. Run hill climbing (25 iters per backbone, inner-split TRAIN + VAL only)
& "C:/Users/evija/anaconda3/python.exe" framework/hill_climb.py --variant Classification-MM

# 5. Final DARE-Bench-comparison report (touches val_v* + verify/* ONCE per task)
& "C:/Users/evija/anaconda3/python.exe" framework/final_report.py --all
```

## Per-task innovative backbones

Before Experiment 1 on any new task, the autoresearch loop derives a category-specific backbone slate from `framework/sota_catalog.yaml` matching the task's `variant_tag`. The catalog ships ≥ 3 backbones per category, each with a real arXiv citation and SOTA hyperparameters from the cited paper:

- **classification** — xgboost (arXiv:1603.02754), catboost (arXiv:1706.09516), ft_transformer (arXiv:2106.11189), tabpfn (arXiv:2207.01848), llm_codegen_if (arXiv:2308.12950)
- **regression** — lightgbm (NeurIPS 2017), catboost_regressor (arXiv:1706.09516), ngboost (arXiv:1910.03225), ft_transformer_regressor (arXiv:2106.11189), tabpfn_regressor (arXiv:2501.00010), llm_codegen_if (arXiv:2308.12950)
- **time_series** — gbm_with_lag_features (TFT, arXiv:1912.09363), patchtst (arXiv:2211.14730), itransformer (arXiv:2310.06625), timemixer (arXiv:2405.14616), chronos_bolt (arXiv:2403.07815), timesfm (arXiv:2310.10688), moirai (arXiv:2402.02592), time_moe (arXiv:2409.16040), llm_codegen_xf (arXiv:2308.12950)

The 25-iter budget per backbone is mandatory — no backbone is skipped, no two backbones are collapsed.

## Provenance

- Source repo: [Snowflake-Labs/dare-bench](https://github.com/Snowflake-Labs/dare-bench), Apache-2.0 (code) + per-Kaggle (data).
- Paper: Shu, Wang, Wu, Liu, Yao, He, Yan. **DARE-Bench: Evaluating Modeling and Instruction Fidelity of LLMs in Data Science.** ICLR 2026.
- Recon date: 2026-05-16. Repo last pushed 2026-04-28.
- Template lineage: forked from `C:/Users/evija/dsbench/framework/CLAUDE_template.md` (4/20/2026 dsbench autoresearch) with the eval-only inversion + Agent K + per-category backbone derivation.

License: MIT (this framework). Data is governed by the upstream licenses.
