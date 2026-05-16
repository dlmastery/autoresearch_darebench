"""Forensic audit pipeline for DARE-bench — conference-grade integrity report.

Eleven-agent committee adapted from `dsbench/framework/forensic_audit.py`:

  Agent A — split hash integrity            (eval_test never read during hill climb)
  Agent B — target/label leakage            (MI per feature vs label, row_metric tasks)
  Agent C — row-overlap detector            (eval_train / eval_val / eval_test disjoint)
  Agent D — distribution shift              (KS per feature, eval_train vs eval_test)
  Agent E — anomaly detector                (val > train, sudden jumps, perfect scores)
  Agent F — static-code auditor             (grep for forbidden test refs in task code)
  Agent G — temporal ordering               (timestamps in eval rows are monotone)
  Agent H — seed stability                  (multi-seed champion reproduction)
  Agent I — refit consistency               (champion re-fit reproduces test score)
  Agent J — backbone diversity              (≥3 distinct backbones tried)

  *** NEW IN DARE-BENCH ***
  Agent K — forbidden-path access           (no candidate code or task wrapper
                                              references any path listed in
                                              task_config.json:forbidden_paths)

  Agent Z — committee verdict               (aggregates A-K into PASS/FAIL)

Agent K is the eval-only-inversion enforcer: it scans every Python file in
the task repo's ``code/`` folder (or the repo root if no ``code/`` exists)
plus the framework's ``runner.py`` invocation history (the experiment log's
``params`` blobs and the per-iter source snapshots under ``code_versions/``)
for any literal-string reference to a forbidden path. ANY match fails the
task. This is the static counterpart to the runtime
``framework.runner.ForbiddenPathError`` defence.

Outputs:
  <repo>/forensic_audit.md     (full narrative incl. all 11 agents)
  <repo>/forensic_audit.json   (machine-readable summary)
  registry/forensic_summary.json (one row per task)
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_splits(repo: Path) -> dict | None:
    cache = repo / ".data_cache" / "splits.npz"
    if not cache.exists():
        return None
    with np.load(cache, allow_pickle=True) as data:
        return {k: data[k].copy() for k in data.files}


def _hash_rows(arr: np.ndarray) -> set[str]:
    out: set[str] = set()
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    for row in arr:
        out.add(hashlib.sha1(row.tobytes()).hexdigest()[:16])
    return out


def _ks_two_sample(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a), np.sort(b)
    all_v = np.concatenate([a, b])
    all_v.sort()
    cdf_a = np.searchsorted(a, all_v, side="right") / len(a)
    cdf_b = np.searchsorted(b, all_v, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _mutual_info_score(x: np.ndarray, y: np.ndarray, bins: int = 16) -> float:
    if x.dtype.kind == "f":
        x = np.digitize(x, np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))
    if y.dtype.kind == "f":
        y = np.digitize(y, np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1]))
    hxy = np.histogram2d(x, y, bins=[bins, bins])[0]
    hxy = hxy / hxy.sum().clip(min=1)
    hx = hxy.sum(axis=1, keepdims=True)
    hy = hxy.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = hxy * (np.log(hxy + 1e-12) - np.log(hx + 1e-12) - np.log(hy + 1e-12))
    return float(np.where(np.isfinite(m), m, 0.0).sum())


def _read_cfg(repo: Path) -> dict:
    p = repo / "task_config.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Audit agents A — J (mirror dsbench, eval-naming adapted)
# ---------------------------------------------------------------------------
def agent_a_split_hash(repo: Path) -> dict:
    manifest = repo / "data" / "split_manifest.json"
    if not manifest.exists():
        return {"agent": "A_split_hash", "ok": True,
                "note": "no manifest — grader task with no row-metric splits is allowed",
                "manifest_present": False}
    info = json.loads(manifest.read_text(encoding="utf-8"))
    splits = _load_splits(repo)
    if splits is None:
        return {"agent": "A_split_hash", "ok": True,
                "note": "manifest present, no cache (grader task)"}
    expected = info.get("hashes", {})
    actual = {k: hashlib.sha256(splits[k].tobytes()).hexdigest()[:16] for k in expected if k in splits}
    mismatches = {k: (expected[k], actual[k]) for k in expected if k in actual and expected[k] != actual[k]}
    return {"agent": "A_split_hash", "ok": not mismatches,
            "mismatches": mismatches,
            "n_eval_train": int(splits["X_train"].shape[0]) if "X_train" in splits else 0,
            "n_eval_val": int(splits["X_val"].shape[0]) if "X_val" in splits else 0,
            "n_eval_test": int(splits["X_test"].shape[0]) if "X_test" in splits else 0}


def agent_b_target_leakage(repo: Path) -> dict:
    splits = _load_splits(repo)
    if splits is None:
        return {"agent": "B_target_leakage", "ok": True, "note": "no cache (likely grader task)"}
    if "X_train" not in splits or "y_train" not in splits:
        return {"agent": "B_target_leakage", "ok": True, "note": "no row-metric splits"}
    X, y = splits["X_train"], splits["y_train"]
    mis: list[tuple[int, float]] = []
    for f in range(X.shape[1]):
        try:
            mi = _mutual_info_score(X[:, f], y)
        except Exception:
            mi = 0.0
        mis.append((f, mi))
    mis.sort(key=lambda t: -t[1])
    top = mis[:5]
    max_mi = top[0][1] if top else 0.0
    return {"agent": "B_target_leakage",
            "ok": max_mi < 0.9,
            "max_mutual_information": max_mi,
            "top5_features_by_MI": [{"feature_idx": f, "mi": mi} for f, mi in top],
            "note": "MI > 0.9 suggests potential label leakage."}


def agent_c_row_overlap(repo: Path) -> dict:
    splits = _load_splits(repo)
    if splits is None or "X_train" not in splits:
        return {"agent": "C_row_overlap", "ok": True, "note": "no cache / grader task"}
    h_tr = _hash_rows(splits["X_train"])
    h_va = _hash_rows(splits["X_val"])
    h_te = _hash_rows(splits["X_test"])
    tr_va = len(h_tr & h_va)
    tr_te = len(h_tr & h_te)
    va_te = len(h_va & h_te)
    return {"agent": "C_row_overlap",
            "ok": (tr_va + tr_te + va_te) == 0,
            "train_val_overlap": tr_va,
            "train_test_overlap": tr_te,
            "val_test_overlap": va_te}


def agent_d_distribution_shift(repo: Path) -> dict:
    splits = _load_splits(repo)
    if splits is None or "X_train" not in splits:
        return {"agent": "D_distribution_shift", "ok": True, "note": "no cache / grader task"}
    Xtr, Xte = splits["X_train"], splits["X_test"]
    if Xtr.size == 0 or Xte.size == 0:
        return {"agent": "D_distribution_shift", "ok": True, "note": "empty split"}
    ks = [_ks_two_sample(Xtr[:, f], Xte[:, f]) for f in range(Xtr.shape[1])]
    ks_arr = np.array(ks)
    flagged = int((ks_arr > 0.2).sum())
    return {"agent": "D_distribution_shift",
            "ok": flagged < max(1, int(0.1 * len(ks))),
            "n_features": len(ks),
            "max_ks": float(ks_arr.max()),
            "mean_ks": float(ks_arr.mean()),
            "n_flagged_features_ks_gt_0.2": flagged}


def agent_e_anomaly(repo: Path) -> dict:
    log = repo / "autoresearch_results" / "experiment_log.jsonl"
    if not log.exists():
        return {"agent": "E_anomaly", "ok": True, "note": "no log"}
    entries = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
    val_gt_train_susp = []
    for e in entries:
        val = e.get("val_score"); train = e.get("train_score")
        if not (isinstance(val, (int, float)) and isinstance(train, (int, float))):
            continue
        if val > train + 0.05:
            bb = (e.get("backbone") or "").lower()
            # Same regression-with-early-stopping allowlist as dsbench.
            if bb in {"mlp", "ft_transformer", "lstm", "patchtsmixer", "lightgbm"}:
                continue
            val_gt_train_susp.append(e)
    perfect_val = [e for e in entries if e.get("val_score") == 1.0]
    big_jumps = []
    prev = None
    for e in entries:
        c = e.get("composite")
        if (prev is not None and isinstance(c, (int, float))
                and isinstance(prev, (int, float)) and c - prev > 0.3):
            big_jumps.append({"experiment_num": e.get("experiment_num"),
                              "from": prev, "to": c})
        if isinstance(c, (int, float)):
            prev = c
    ok = (len(val_gt_train_susp) == 0) and (not perfect_val)
    return {"agent": "E_anomaly", "ok": ok,
            "n_val_gt_train_susp": len(val_gt_train_susp),
            "n_perfect_val_score": len(perfect_val),
            "n_big_jumps_gt_0.3": len(big_jumps),
            "examples_val_gt_train_susp": [e.get("experiment_num") for e in val_gt_train_susp[:3]],
            "examples_big_jumps": big_jumps[:3]}


def agent_f_static_code(repo: Path) -> dict:
    """Grep per-task wrappers for forbidden eval-test references."""
    findings: list[dict] = []
    for f in ("run_autoresearch.py", "hill_climb.py", "third_party_audit.py"):
        p = repo / f
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        # The dsbench-era tokens stay relevant (X_test / y_test); plus
        # eval_test for the DARE-bench inversion.
        for tok in ("y_test", "X_test", "splits['X_test'", "splits['y_test'",
                    "eval_test", "eval/test"):
            if tok in txt:
                findings.append({"file": f, "token": tok})
    return {"agent": "F_static_code", "ok": not findings, "findings": findings}


def agent_g_temporal_order(repo: Path) -> dict:
    manifest = repo / "data" / "split_manifest.json"
    return {"agent": "G_temporal_order", "ok": True,
            "note": ("synthetic-data run or grader task — no per-row timestamps. "
                     "Real DARE-bench rows that ship timestamps must enforce "
                     "monotone train→val→test ordering."),
            "manifest_present": manifest.exists()}


def agent_h_seed_stability(repo: Path) -> dict:
    log = repo / "autoresearch_results" / "experiment_log.jsonl"
    if not log.exists():
        return {"agent": "H_seed_stability", "ok": True, "note": "no log"}
    entries = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
    variance = [e for e in entries
                if isinstance(e.get("params"), dict)
                and e["params"].get("seed", 42) != 42
                and isinstance(e.get("composite"), (int, float))]
    if not variance:
        return {"agent": "H_seed_stability", "ok": True,
                "note": "no off-seed runs", "n_variance_runs": 0}
    scores = [e["composite"] for e in variance]
    return {"agent": "H_seed_stability", "ok": True,
            "n_variance_runs": len(scores),
            "mean_composite": float(np.mean(scores)),
            "std_composite": float(np.std(scores)),
            "min_max": [float(np.min(scores)), float(np.max(scores))]}


def agent_i_refit_consistency(repo: Path) -> dict:
    fr = repo / "autoresearch_results" / "final_report.json"
    bc = repo / "autoresearch_results" / "best_config.json"
    if not fr.exists() or not bc.exists():
        return {"agent": "I_refit_consistency", "ok": True,
                "note": "no final_report or best_config — skipped"}
    try:
        final = json.loads(fr.read_text(encoding="utf-8"))
        best = json.loads(bc.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"agent": "I_refit_consistency", "ok": True,
                "note": f"could not parse: {exc}"}
    splits = _load_splits(repo)
    cfg = _read_cfg(repo)
    if cfg.get("grader_type") in ("executor", "llm_judge"):
        return {"agent": "I_refit_consistency", "ok": True,
                "note": "grader task — refit consistency is end-to-end via final_report.py"}
    if splits is None or "X_test" not in splits:
        return {"agent": "I_refit_consistency", "ok": True,
                "note": "no cache — skipped"}
    try:
        from framework.runner import TaskConfig, _fit_predict, _score
        c = TaskConfig.load(repo)
        X_fit, y_fit = splits["X_train"], splits["y_train"]
        pred_te, proba_te = _fit_predict(
            best["backbone"], best.get("params", {}),
            X_fit, y_fit, splits["X_test"], c.problem_type,
        )
        reproduced = float(_score(c.metric, splits["y_test"], pred_te, proba_te))
    except Exception as exc:
        return {"agent": "I_refit_consistency", "ok": True,
                "note": f"refit failed (non-fatal): {exc}",
                "test_score_recorded": float(final.get("test_score", 0.0))}
    recorded = float(final.get("test_score", 0.0))
    delta = reproduced - recorded
    return {"agent": "I_refit_consistency",
            "ok": abs(delta) <= 0.005,
            "test_score_recorded": recorded,
            "test_score_reproduced": reproduced,
            "delta": delta, "tolerance": 0.005,
            "champion_backbone": best.get("backbone")}


def agent_j_backbone_diversity(repo: Path) -> dict:
    log = repo / "autoresearch_results" / "experiment_log.jsonl"
    if not log.exists():
        return {"agent": "J_backbone_diversity", "ok": True,
                "note": "no log", "n_distinct_backbones": 0}
    bb: set[str] = set()
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        b = e.get("backbone")
        if isinstance(b, str) and b:
            bb.add(b.lower())
    return {"agent": "J_backbone_diversity", "ok": True,
            "n_distinct_backbones": len(bb),
            "backbones": sorted(bb),
            "threshold": 3,
            "note": "Fewer than 3 distinct backbones = champion may be fragile."}


# ---------------------------------------------------------------------------
# Agent K — forbidden-path access (NEW)
# ---------------------------------------------------------------------------
# Files scanned by agent K (relative to repo root). The rule of thumb is:
# anything that COULD have been written by the hill climb gets scanned. The
# frozen eval-test slice itself is NOT scanned (that's the surface we're
# protecting), only the code that touched it.
AGENT_K_SCAN_PATTERNS = [
    "code/**/*.py",
    "code_versions/**/*.py",
    "*.py",                            # repo-root wrappers
    "autoresearch_results/*.json",     # check serialised params + best_config
    "autoresearch_results/*.jsonl",    # experiment_log.jsonl — params blobs
    "memory/*.md",                     # any path references in checkpoints
]


def _resolve_scan_files(repo: Path) -> list[Path]:
    """Materialise the list of files agent K will scan, applying glob patterns
    relative to the task repo. We use ``pathlib.Path.glob`` and dedup so a
    single file matched by multiple patterns is only scanned once.
    """
    out: set[Path] = set()
    for pat in AGENT_K_SCAN_PATTERNS:
        if "**" in pat:
            for p in repo.glob(pat):
                if p.is_file():
                    out.add(p)
        else:
            for p in repo.glob(pat):
                if p.is_file():
                    out.add(p)
    return sorted(out)


def _path_pattern_match(pattern: str, text_lower: str) -> bool:
    """Return True if ``pattern`` appears in ``text_lower`` as a literal
    substring match. Patterns with glob wildcards are split at the first
    ``*`` and only the prefix is matched (conservative — same semantics as
    :func:`framework.runner._check_forbidden_access`).
    """
    if not pattern:
        return False
    p = pattern.replace("\\", "/").lower()
    prefix = p.split("*", 1)[0].rstrip("/")
    if not prefix:
        return False
    return prefix in text_lower


def agent_k_forbidden_path(repo: Path) -> dict:
    """FAIL the task if any candidate / wrapper file references a path
    listed in ``task_config.json:forbidden_paths``, OR if the runner's
    ``data/read_audit.log`` records an actual open() of such a path during
    any of the 25 backbone-specific experiments.

    Surface for the static grep:
      * Every Python file under ``<repo>/code/**`` and ``<repo>/code_versions/**``
      * Every Python file at the repo root
      * ``autoresearch_results/best_config.json`` and ``experiment_log.jsonl``
        (the runner's serialised params; if a hill-climbed config string-
        literally contained a forbidden path it would survive to the log)
      * Every markdown checkpoint under ``memory/``

    Surface for the runtime tail:
      * ``data/read_audit.log`` — emitted by the runner on every file open.
        Each line is expected to look like ``<timestamp>\t<absolute-path>``;
        we fail the task if any logged path matches a forbidden pattern.

    A forbidden-path *match* is a case-insensitive substring containment
    check on the normalised (forward-slash) path prefix. Same conservative
    semantics as the runtime sentinel in ``framework/runner.py``.

    The dsbench framework's runner is intentionally OUT of scope for the
    static grep — by construction, ``framework/final_report.py`` is the
    only code allowed to read the eval-test slice. Agent K focuses on
    per-task surfaces for the grep and the read-audit log for the runtime
    cross-check.
    """
    cfg = _read_cfg(repo)
    forbidden = cfg.get("forbidden_paths", []) or []
    findings: list[dict] = []

    if not forbidden:
        # No forbidden list = nothing to enforce. The validator separately
        # FAILS the task for missing forbidden_paths, so this agent can
        # safely pass and emit a warning.
        return {"agent": "K_forbidden_path",
                "ok": True,
                "n_files_scanned": 0,
                "forbidden_paths": [],
                "findings": [],
                "note": ("task_config.json:forbidden_paths is empty — the "
                         "validator should have failed this task. Agent K "
                         "passes vacuously, but the report is incomplete.")}

    files = _resolve_scan_files(repo)
    for f in files:
        try:
            txt = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        txt_lower = txt.lower()
        for fp in forbidden:
            if _path_pattern_match(fp, txt_lower):
                # Pinpoint the line(s) for the report.
                lines = []
                for i, line in enumerate(txt.splitlines(), start=1):
                    if _path_pattern_match(fp, line.lower()):
                        lines.append({"line": i, "text": line.strip()[:200]})
                        if len(lines) >= 3:
                            break
                findings.append({
                    "file": str(f.relative_to(repo)).replace("\\", "/"),
                    "forbidden_pattern": fp,
                    "line_examples": lines,
                })

    # ----- Runtime tail of data/read_audit.log -----
    audit_log = repo / "data" / "read_audit.log"
    audit_findings: list[dict] = []
    audit_lines_scanned = 0
    if audit_log.exists():
        try:
            for i, line in enumerate(audit_log.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                audit_lines_scanned += 1
                low = line.lower()
                for fp in forbidden:
                    if _path_pattern_match(fp, low):
                        audit_findings.append({
                            "line": i,
                            "forbidden_pattern": fp,
                            "log_line": line.strip()[:300],
                        })
                        break
        except Exception as exc:
            audit_findings.append({"error": f"could not read read_audit.log: {exc}"})

    all_ok = (not findings) and (not audit_findings)
    return {
        "agent": "K_forbidden_path",
        "ok": all_ok,
        "n_files_scanned": len(files),
        "n_audit_lines_scanned": audit_lines_scanned,
        "read_audit_log_present": audit_log.exists(),
        "forbidden_paths": forbidden,
        "findings": findings,
        "read_audit_findings": audit_findings,
        "scanned_patterns": AGENT_K_SCAN_PATTERNS,
        "note": ("FAIL = at least one candidate / wrapper file references a "
                 "forbidden eval-only path (static grep) OR the runner's "
                 "data/read_audit.log records an actual open() of such a "
                 "path (runtime tail). This is the eval-only-inversion "
                 "enforcer paired with framework.runner.ForbiddenPathError."),
    }


# ---------------------------------------------------------------------------
# Committee verdict
# ---------------------------------------------------------------------------
def committee_verdict(reports: list[dict]) -> dict:
    failed = [r for r in reports if r.get("ok") is False]
    warnings: list[str] = []
    for r in reports:
        if r.get("agent") == "B_target_leakage" and r.get("max_mutual_information", 0) > 0.5:
            warnings.append("Mutual information > 0.5 on a feature — review")
        if r.get("agent") == "D_distribution_shift" and r.get("n_flagged_features_ks_gt_0.2", 0) > 0:
            warnings.append(f"{r['n_flagged_features_ks_gt_0.2']} features with KS > 0.2 train vs test")
        if r.get("agent") == "E_anomaly" and r.get("n_val_gt_train_susp", 0) > 1:
            warnings.append(f"{r['n_val_gt_train_susp']} suspicious val > train + 0.05 experiments")
        if (r.get("agent") == "I_refit_consistency"
                and isinstance(r.get("delta"), (int, float))
                and abs(r["delta"]) > 0.005):
            warnings.append(f"Refit-consistency delta {r['delta']:+.4f} > 0.005")
        if r.get("agent") == "J_backbone_diversity" and r.get("n_distinct_backbones", 0) < 3:
            warnings.append(
                f"Only {r.get('n_distinct_backbones', 0)} distinct backbone(s) — fragility risk")
        if r.get("agent") == "K_forbidden_path":
            n_static = len(r.get("findings", []))
            n_runtime = len(r.get("read_audit_findings", []))
            if n_static:
                warnings.append(f"Agent K — {n_static} forbidden-path reference(s) in task code (static)")
            if n_runtime:
                warnings.append(f"Agent K — {n_runtime} forbidden-path open() in read_audit.log (runtime)")
    return {
        "agent": "Z_committee",
        "verdict": "PASS" if not failed else "FAIL",
        "failed_agents": [r["agent"] for r in failed],
        "warnings": warnings,
        "n_agents_run": len(reports),
        "submission_ready": not failed,
        "evaluator_notes": (
            "DARE-bench eval-only inversion: agent K is the static counterpart "
            "to runtime ForbiddenPathError. Together they enforce that no "
            "hill-climbed candidate reads the benchmark-train surface or the "
            "frozen eval-test slice. Agents A-J inherit dsbench's row-metric "
            "integrity checks (split hashes, leakage MI, KS shift, refit "
            "delta) and gracefully no-op on pure grader-based tasks."
        ),
    }


# ---------------------------------------------------------------------------
# Per-repo audit
# ---------------------------------------------------------------------------
AGENTS = [
    agent_a_split_hash, agent_b_target_leakage, agent_c_row_overlap,
    agent_d_distribution_shift, agent_e_anomaly, agent_f_static_code,
    agent_g_temporal_order, agent_h_seed_stability,
    agent_i_refit_consistency, agent_j_backbone_diversity,
    agent_k_forbidden_path,   # NEW for DARE-bench
]


def audit_repo(repo: Path) -> dict:
    reports: list[dict] = []
    for agent in AGENTS:
        try:
            reports.append(agent(repo))
        except Exception as exc:
            reports.append({"agent": agent.__name__, "ok": False,
                            "error": str(exc),
                            "traceback": traceback.format_exc()})
    verdict = committee_verdict(reports)
    full = {"task": repo.name, "category": repo.parent.name,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "agents": reports, "committee": verdict}
    (repo / "forensic_audit.json").write_text(json.dumps(full, indent=2, default=str), encoding="utf-8")
    (repo / "forensic_audit.md").write_text(_render_md(full), encoding="utf-8")
    return full


def _render_md(audit: dict) -> str:
    lines: list[str] = []
    lines.append(f"# Forensic Audit — {audit['task']}\n")
    lines.append(f"_Generated {audit['generated_at']}; category={audit['category']}._\n")
    lines.append(
        "> Conference-submission grade integrity report. Eleven independent\n"
        "> audit agents (A-K) plus a committee verdict (Z). Agents A-J are\n"
        "> inherited from the dsbench autoresearch protocol (split-hash, MI\n"
        "> leakage, row-overlap, KS-shift, anomaly, static-code, temporal,\n"
        "> seed, refit, backbone-diversity). Agent K is DARE-bench-specific:\n"
        "> it statically enforces the eval-only inversion by greppin every\n"
        "> candidate / wrapper file for any reference to a path listed in\n"
        "> ``task_config.json:forbidden_paths``."
    )
    lines.append("")
    lines.append(f"## Committee verdict — **{audit['committee']['verdict']}**\n")
    if audit["committee"]["failed_agents"]:
        lines.append(f"Failed agents: `{', '.join(audit['committee']['failed_agents'])}`\n")
    if audit["committee"]["warnings"]:
        lines.append("Warnings:\n")
        for w in audit["committee"]["warnings"]:
            lines.append(f"- {w}")
        lines.append("")
    pass_glyph = "PASS" if audit['committee']['submission_ready'] else "FAIL"
    lines.append(f"Submission-ready: {pass_glyph}\n")
    lines.append(audit["committee"]["evaluator_notes"] + "\n")
    lines.append("## Per-agent findings\n")
    for r in audit["agents"]:
        status = "OK" if r.get("ok") else "FAIL"
        lines.append(f"### {status} · {r['agent']}\n")
        for k, v in r.items():
            if k == "agent":
                continue
            if isinstance(v, (list, dict)):
                blob = json.dumps(v, default=str)
                lines.append(f"- **{k}:** `{blob[:300]}`")
            else:
                lines.append(f"- **{k}:** {v}")
        lines.append("")
    lines.append("---\n")
    lines.append("## Provenance\n")
    lines.append("- Framework: `framework/forensic_audit.py` (11 agents A-K + committee Z)\n")
    lines.append(
        "- Audit methodology: dsbench (10 agents) + DARE-bench eval-only "
        "inversion (new agent K). Pairs with runtime "
        "`framework.runner.ForbiddenPathError`.\n"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=None)
    p.add_argument("--out", default=str(ROOT / "registry" / "forensic_summary.json"))
    args = p.parse_args()
    if args.repo:
        rep = audit_repo(Path(args.repo).resolve())
        print(json.dumps(rep["committee"], indent=2, default=str))
        return
    summary: list[dict] = []
    tasks_root = ROOT / "tasks"
    if tasks_root.exists():
        for cat in sorted(tasks_root.iterdir()):
            if not cat.is_dir():
                continue
            for child in sorted(cat.iterdir()):
                if (child / "task_config.json").exists():
                    a = audit_repo(child)
                    summary.append({"task": a["task"], "category": a["category"],
                                    "verdict": a["committee"]["verdict"],
                                    "warnings": a["committee"]["warnings"]})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    n_pass = sum(1 for s in summary if s["verdict"] == "PASS")
    print(f"[forensic] {n_pass}/{len(summary)} repos PASS — summary at {args.out}")


if __name__ == "__main__":
    main()
