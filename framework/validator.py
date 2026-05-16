"""Validator — audits per-task scaffolds against SECTION_MAPPING + artifact rules.

Adapted from `dsbench/framework/validator.py`. New rules:

  * Reads sections from `framework/SECTION_MAPPING.md` (DARE-bench version).
  * Requires `task_config.json:forbidden_paths` to be a non-empty list —
    DARE-bench's eval-only inversion is meaningless without that surface
    enumerated. Tasks without a forbidden_paths entry are marked not_ready.
  * Scans per-task code for `eval_test` / `y_test` / `X_test` references
    (same dsbench guard, with the new ``eval_test`` token).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK = ROOT / "framework"


REQUIRED_FILES = [
    "CLAUDE.md",
    "README.md",
    "paper.md",
    "paper_abstract.md",
    "task_config.json",
    "seed_reasoning.json",
    "run_autoresearch.py",
    "hill_climb.py",
    "third_party_audit.py",
    "memory/project_autoresearch_checkpoint.md",
    "autoresearch_results/dashboard.html",
    "autoresearch_results/experiment_summary.md",
    "autoresearch_results/research_journal.md",
    "autoresearch_results/reasoning_annotations.json",
    "data/splits.py",
]


def _required_sections() -> list[str]:
    """Parse the substring column from SECTION_MAPPING.md."""
    txt = (FRAMEWORK / "SECTION_MAPPING.md").read_text(encoding="utf-8")
    out: list[str] = []
    for line in txt.splitlines():
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        loc = parts[3]
        if loc.startswith("`") and loc.endswith("`"):
            out.append(loc.strip("`"))
    return out


def audit_repo(repo: Path) -> dict:
    out: dict = {"repo": str(repo), "missing_files": [], "missing_sections": [],
                 "warnings": [], "ok": True}
    if not repo.exists():
        out["ok"] = False
        out["error"] = "repo does not exist"
        return out
    for rel in REQUIRED_FILES:
        if not (repo / rel).exists():
            out["missing_files"].append(rel)
            out["ok"] = False
    claude_path = repo / "CLAUDE.md"
    if claude_path.exists():
        claude = claude_path.read_text(encoding="utf-8")
        for section in _required_sections():
            if section not in claude:
                out["missing_sections"].append(section)
                out["ok"] = False
    # Forbidden-surface guard (complements Agent F at audit time). The DARE-
    # bench section_mapping enumerates the canonical forbidden tokens
    # explicitly; we union those with the dsbench legacy tokens.
    FORBIDDEN_TOKENS = (
        "y_test", "X_test", "eval_test",
        "val_v1", "val_v2", "ground_truth", "all_metadata",
        "simulated_pred_local",
    )
    for f in ("run_autoresearch.py", "hill_climb.py"):
        p = repo / f
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for tok in FORBIDDEN_TOKENS:
                if tok in txt:
                    out["warnings"].append(
                        f"{f} references forbidden token '{tok}' — "
                        f"must be removed per SECTION_MAPPING.md validator rule 1")
                    out["ok"] = False
                    break
    # Read-audit precondition: runner reference to data/read_audit.log
    # (validator rule 2 in SECTION_MAPPING.md).
    runner_p = repo / "run_autoresearch.py"
    if runner_p.exists():
        if "read_audit.log" not in runner_p.read_text(encoding="utf-8", errors="ignore"):
            out["warnings"].append(
                "run_autoresearch.py does not reference 'data/read_audit.log' — "
                "Agent K precondition unmet (SECTION_MAPPING.md validator rule 2).")
            out["ok"] = False
    # Experiment count
    log = repo / "autoresearch_results" / "experiment_log.jsonl"
    if log.exists():
        n_exps = sum(1 for _ in log.read_text(encoding="utf-8").splitlines() if _.strip())
        out["n_experiments"] = n_exps
    # DARE-bench-specific: forbidden_paths must be non-empty
    tc_path = repo / "task_config.json"
    if tc_path.exists():
        try:
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
        except Exception as exc:
            out["warnings"].append(f"task_config.json is unreadable: {exc}")
            out["ok"] = False
            tc = {}
        fp = tc.get("forbidden_paths")
        if not isinstance(fp, list) or len(fp) == 0:
            out["warnings"].append(
                "task_config.json:forbidden_paths is empty — DARE-bench's "
                "eval-only inversion requires the benchmark-train surface "
                "and frozen eval-test slice to be enumerated. Agent K of "
                "the forensic audit cannot enforce against an empty list.")
            out["ok"] = False
    return out


def audit_all(roots: Iterable[Path]) -> list[dict]:
    reports: list[dict] = []
    for r in roots:
        if not r.exists():
            continue
        for cat in sorted(r.iterdir()):
            if not cat.is_dir():
                continue
            for child in sorted(cat.iterdir()):
                if child.is_dir() and (child / "CLAUDE.md").exists():
                    reports.append(audit_repo(child))
    return reports


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=None)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--report", default=str(ROOT / "registry" / "audit_report.json"))
    args = p.parse_args()
    if args.repo:
        reports = [audit_repo(Path(args.repo).resolve())]
    else:
        reports = audit_all([ROOT / "tasks"])
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(reports, indent=2), encoding="utf-8")
    n_ok = sum(1 for r in reports if r["ok"])
    print(f"[validator] {n_ok}/{len(reports)} repos ok — report at {args.report}")
    if reports and not all(r["ok"] for r in reports):
        for r in reports:
            if not r["ok"]:
                print(f"  [FAIL] {r['repo']}")
                if r.get("missing_files"):
                    print(f"         missing files: {r['missing_files'][:3]}")
                if r.get("missing_sections"):
                    print(f"         missing sections: {r['missing_sections'][:3]}")
                if r.get("warnings"):
                    print(f"         warnings: {r['warnings'][:2]}")
        if args.strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
