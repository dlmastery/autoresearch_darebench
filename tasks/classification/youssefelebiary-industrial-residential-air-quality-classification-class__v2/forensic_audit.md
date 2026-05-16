# Forensic Audit — youssefelebiary-industrial-residential-air-quality-classification-class__v2

_Generated 2026-05-16 04:39:03; category=classification._

> Conference-submission grade integrity report. Eleven independent
> audit agents (A-K) plus a committee verdict (Z). Agents A-J are
> inherited from the dsbench autoresearch protocol (split-hash, MI
> leakage, row-overlap, KS-shift, anomaly, static-code, temporal,
> seed, refit, backbone-diversity). Agent K is DARE-bench-specific:
> it statically enforces the eval-only inversion by greppin every
> candidate / wrapper file for any reference to a path listed in
> ``task_config.json:forbidden_paths``.

## Committee verdict — **PASS**

Warnings:

- Only 0 distinct backbone(s) — fragility risk

Submission-ready: PASS

DARE-bench eval-only inversion: agent K is the static counterpart to runtime ForbiddenPathError. Together they enforce that no hill-climbed candidate reads the benchmark-train surface or the frozen eval-test slice. Agents A-J inherit dsbench's row-metric integrity checks (split hashes, leakage MI, KS shift, refit delta) and gracefully no-op on pure grader-based tasks.

## Per-agent findings

### OK · A_split_hash

- **ok:** True
- **note:** no manifest — grader task with no row-metric splits is allowed
- **manifest_present:** False

### OK · B_target_leakage

- **ok:** True
- **note:** no cache (likely grader task)

### OK · C_row_overlap

- **ok:** True
- **note:** no cache / grader task

### OK · D_distribution_shift

- **ok:** True
- **note:** no cache / grader task

### OK · E_anomaly

- **ok:** True
- **n_val_gt_train_susp:** 0
- **n_perfect_val_score:** 0
- **n_big_jumps_gt_0.3:** 0
- **examples_val_gt_train_susp:** `[]`
- **examples_big_jumps:** `[]`

### OK · F_static_code

- **ok:** True
- **findings:** `[]`

### OK · G_temporal_order

- **ok:** True
- **note:** synthetic-data run or grader task — no per-row timestamps. Real DARE-bench rows that ship timestamps must enforce monotone train→val→test ordering.
- **manifest_present:** False

### OK · H_seed_stability

- **ok:** True
- **note:** no off-seed runs
- **n_variance_runs:** 0

### OK · I_refit_consistency

- **ok:** True
- **note:** no final_report or best_config — skipped

### OK · J_backbone_diversity

- **ok:** True
- **n_distinct_backbones:** 0
- **backbones:** `[]`
- **threshold:** 3
- **note:** Fewer than 3 distinct backbones = champion may be fragile.

### OK · K_forbidden_path

- **ok:** True
- **n_files_scanned:** 6
- **n_audit_lines_scanned:** 0
- **read_audit_log_present:** True
- **forbidden_paths:** `["verify/all_metadata.json", "verify/ground_truth", "verify/simulated_pred_local", "val_v1", "val_v2"]`
- **findings:** `[]`
- **read_audit_findings:** `[]`
- **scanned_patterns:** `["code/**/*.py", "code_versions/**/*.py", "*.py", "autoresearch_results/*.json", "autoresearch_results/*.jsonl", "memory/*.md"]`
- **note:** FAIL = at least one candidate / wrapper file references a forbidden eval-only path (static grep) OR the runner's data/read_audit.log records an actual open() of such a path (runtime tail). This is the eval-only-inversion enforcer paired with framework.runner.ForbiddenPathError.

---

## Provenance

- Framework: `framework/forensic_audit.py` (11 agents A-K + committee Z)

- Audit methodology: dsbench (10 agents) + DARE-bench eval-only inversion (new agent K). Pairs with runtime `framework.runner.ForbiddenPathError`.
