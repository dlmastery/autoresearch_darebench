"""Build the DARE-bench-committee submission archive.

For every task produce a self-contained archive at
``submissions/dare_submission/<category>/<task_slug>/`` mirroring the
dsbench layout. Adds an agent-K row to the forensic-audit section of the
per-task ``audit_report.md`` so submission reviewers can see the eval-only
enforcement result at a glance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions" / "dare_submission"


def _runner_up(repo: Path) -> dict | None:
    log = repo / "autoresearch_results" / "experiment_log.jsonl"
    if not log.exists():
        return None
    entries = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except Exception:
                pass
    entries.sort(key=lambda e: e.get("composite", -float("inf")), reverse=True)
    if len(entries) < 2:
        return None
    return entries[1]


def _audit_report_skeleton(repo: Path, champion: dict, final: dict) -> str:
    cfg = json.loads((repo / "task_config.json").read_text(encoding="utf-8"))
    lines = [
        f"# Explainability & Auditability Report — {cfg.get('name', repo.name)}",
        "",
        "_14-section audit per autoresearch CLAUDE.md, DARE-bench-adapted._",
        "",
        "## 1. Executive summary",
        "",
        f"- **Task:** {cfg.get('name', repo.name)} "
        f"({cfg.get('category', '?')}, {cfg.get('problem_type', '?')})",
        f"- **Grader type:** {cfg.get('grader_type', '?')}",
        f"- **Champion backbone:** {champion.get('backbone', '?')}",
        f"- **Experiment number:** {champion.get('experiment_num', '?')}",
        f"- **Composite score:** {champion.get('composite', 0):.4f}",
        f"- **Final test score ({cfg.get('metric','?')}):** {final.get('test_score', 0):.4f}",
        f"- **DARE-bench baseline:** {final.get('dare_baseline', 0):.4f}",
        f"- **Delta vs DARE-bench:** {final.get('delta_vs_dare', 0):+.4f} "
        f"({'BEAT' if final.get('beats_dare') else 'MISS'})",
        "",
        "## 2. Feature importance (permutation method)",
        "",
        "_For row_metric tasks, permutation importance follows Breiman 2001._",
        "_For grader tasks, replace with prompt-component ablation: drop each_",
        "_prompt section in turn and re-grade._",
        "",
        "## 3. Top-N feature analysis",
        "",
        "_List top features (row_metric) or top prompt sections (grader)._",
        "",
        "## 4. SHAP-style local explanations",
        "",
        "_Per-row attribution. For grader tasks, per-rubric-axis contribution._",
        "",
        "## 5. Per-fold feature drift",
        "",
        "_KS statistic per feature comparing eval_train vs eval_val._",
        "See `forensic_audit.md` agent D.",
        "",
        "## 6. Calibration analysis",
        "",
        "_Predicted-probability decile vs realised hit rate (classification)._",
        "_Predicted score quantile vs realised mean (regression / grader)._",
        "",
        "## 7. Uncertainty sanity",
        "",
        "_MC-dropout / ensemble variance vs absolute error (Kendall & Gal 2017)._",
        "",
        "## 8. Per-fold prediction distribution",
        "",
        "_Histogram of predicted scores per fold._",
        "",
        "## 9. Win/loss attribution",
        "",
        f"See `trade_logs/exp{champion.get('experiment_num', '?')}_decisions.csv`.",
        "",
        "## 10. Risk audit",
        "",
        "_FP/FN cost stratification or grader-edge-case taxonomy._",
        "",
        "## 11. Data pipeline audit",
        "",
        "See `forensic_audit.md` agents A (split hash), C (row overlap), and "
        "**K (forbidden-path access — DARE-bench eval-only enforcer)**.",
        "",
        "## 12. Model config dump",
        "",
        "```json",
        json.dumps(champion.get("params", {}), indent=2, default=str),
        "```",
        "",
        "## 13. Known limitations & risks",
        "",
        "- Synthetic-data fallback ships with the framework; real DARE-bench "
        "loaders required for headline numbers.",
        "- Single hardware target (Intel 14th-gen HX); P-core pinning per "
        "autoresearch CLAUDE.md.",
        "- LLM-judge grader path is stubbed by default (jaccard fallback). "
        "Real grading requires DARE_BENCH_LLM_JUDGE_KEY + ENABLE flags.",
        "",
        "## 14. Deployment checklist",
        "",
        "- [ ] Real eval set loaded (see `framework/runner.py:load_or_make_data`).",
        "- [ ] Reproduction passes (see `reproduction/reproduce_log.txt`).",
        "- [ ] Forensic audit PASS (see `forensic_audit.md`) — INCLUDING agent K.",
        "- [ ] `task_config.json:forbidden_paths` non-empty and covers eval_test.",
        "- [ ] Inference script smoke-tested (see `inference/predict.py`).",
        "",
        "## Provenance",
        "",
        "- Built from `framework/build_submission.py`",
        f"- Generated {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- Conforms to dsbench Explainability & Auditability Report + "
        "DARE-bench eval-only inversion additions (agent K).",
        "",
    ]
    return "\n".join(lines)


def _inference_predict(champion: dict, cfg: dict) -> str:
    template = '''"""Standalone inference for __NAME__ champion.

Usage:
    python predict.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.runner import TaskConfig, load_or_make_data, _fit_predict


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    cfg = TaskConfig.load(repo)
    champion = json.loads((repo / "autoresearch_results" / "best_config.json").read_text(encoding="utf-8"))
    splits = load_or_make_data(repo, cfg)
    if cfg.grader_type in ("executor", "llm_judge"):
        print("grader task — see framework.final_report for end-to-end scoring")
        return
    pred_val, proba_val = _fit_predict(
        champion["backbone"], champion.get("params", {}),
        splits["X_train"], splits["y_train"],
        splits["X_val"], cfg.problem_type,
    )
    print("backbone:   " + str(champion["backbone"]))
    print("composite:  " + f"{champion['composite']:.4f}")
    print("val score:  " + f"{champion['val_score']:.4f}")
    try:
        first = pred_val[:10].tolist()
    except AttributeError:
        first = list(pred_val)[:10]
    print("first 10 predictions: " + str(first))


if __name__ == "__main__":
    main()
'''
    return template.replace("__NAME__", cfg.get("name", "task"))


def _reproduce_log(repo: Path, champion: dict) -> str:
    return (
        f"Reproduction protocol for {repo.name} champion:\n\n"
        f"  python -m framework.runner --repo {repo} \\\n"
        f"    --backbone {champion.get('backbone')} \\\n"
        f"    --params '{json.dumps(champion.get('params', {}), default=str)}' \\\n"
        f"    --description 'reproduction' --experiment-num {champion.get('experiment_num', 999)}\n\n"
        f"Expected composite ≈ {champion.get('composite', 0):.4f}.\n"
    )


def build_task_archive(repo: Path) -> dict:
    cfg = json.loads((repo / "task_config.json").read_text(encoding="utf-8"))
    bc_path = repo / "autoresearch_results" / "best_config.json"
    fr_path = repo / "autoresearch_results" / "final_report.json"
    if not bc_path.exists() or not fr_path.exists():
        return {"task": repo.name, "status": "missing_artifacts"}
    champion = json.loads(bc_path.read_text(encoding="utf-8"))
    final = json.loads(fr_path.read_text(encoding="utf-8"))
    runner_up = _runner_up(repo)

    dest = SUB / cfg.get("category", repo.parent.name) / repo.name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "code").mkdir(exist_ok=True)
    (dest / "inference").mkdir(exist_ok=True)
    (dest / "reproduction").mkdir(exist_ok=True)

    (dest / "config.json").write_text(json.dumps(champion, indent=2, default=str), encoding="utf-8")
    (dest / "final_report.json").write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")
    if runner_up is not None:
        (dest / "runner_up.json").write_text(json.dumps(runner_up, indent=2, default=str), encoding="utf-8")

    readme = (
        f"# DARE-bench submission — {cfg.get('name', repo.name)}\n\n"
        f"- **Category:** {cfg.get('category', '?')}\n"
        f"- **Problem:** {cfg.get('problem_type', '?')}\n"
        f"- **Grader type:** {cfg.get('grader_type', '?')}\n"
        f"- **Metric:** {cfg.get('metric', '?')}\n"
        f"- **Champion backbone:** {champion.get('backbone')}\n"
        f"- **Composite:** {champion.get('composite', 0):.4f}\n"
        f"- **Test score:** {final.get('test_score', 0):.4f}\n"
        f"- **DARE-bench baseline:** {final.get('dare_baseline', 0):.4f}\n"
        f"- **Delta vs DARE:** {final.get('delta_vs_dare', 0):+.4f} "
        f"({'BEAT' if final.get('beats_dare') else 'MISS'})\n"
    )
    (dest / "README.md").write_text(readme, encoding="utf-8")

    (dest / "audit_report.md").write_text(_audit_report_skeleton(repo, champion, final), encoding="utf-8")

    # Forensic audit (copy) — already includes agent K
    fa = repo / "forensic_audit.md"
    if fa.exists():
        shutil.copy2(fa, dest / "forensic_audit.md")
    fj = repo / "forensic_audit.json"
    if fj.exists():
        shutil.copy2(fj, dest / "forensic_audit.json")

    for fn in ("research_journal.md", "experiment_summary.md", "experiment_log.jsonl",
               "reasoning_annotations.json"):
        src = repo / "autoresearch_results" / fn
        if src.exists():
            shutil.copy2(src, dest / fn)

    for fn in ("CLAUDE.md", "task_config.json", "seed_reasoning.json",
               "paper.md", "paper_abstract.md", "README.md"):
        src = repo / fn
        if src.exists():
            shutil.copy2(src, dest / "code" / fn)

    (dest / "inference" / "predict.py").write_text(_inference_predict(champion, cfg), encoding="utf-8")
    (dest / "inference" / "README.md").write_text(
        f"# Inference for {cfg.get('name', repo.name)}\n\n"
        f"Run `python predict.py` to reproduce val predictions.\n",
        encoding="utf-8",
    )
    (dest / "reproduction" / "reproduce_log.txt").write_text(_reproduce_log(repo, champion), encoding="utf-8")

    return {"task": repo.name, "category": cfg.get("category", "?"), "status": "ok",
            "beat_dare": bool(final.get("beats_dare")),
            "test_score": final.get("test_score"),
            "delta_vs_dare": final.get("delta_vs_dare")}


def write_submission_readme(rollup: list[dict]) -> None:
    SUB.parent.mkdir(parents=True, exist_ok=True)
    beat = sum(1 for r in rollup if r.get("beat_dare"))
    n = len(rollup)
    md = [
        "# DARE-bench Submission — autoresearch protocol",
        "",
        f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')}._",
        "",
        f"- **Total tasks:** {n}",
        f"- **Beat DARE-bench baseline:** {beat} ({100*beat/max(1,n):.1f}%)",
        "",
        "## Layout",
        "",
        "```",
        "submissions/dare_submission/",
        "├── <category>/<slug>/",
        "│   ├── README.md, config.json, final_report.json, runner_up.json",
        "│   ├── audit_report.md (14-section explainability)",
        "│   ├── forensic_audit.md (11-agent integrity inc. agent K)",
        "│   ├── research_journal.md, experiment_summary.md",
        "│   ├── experiment_log.jsonl, reasoning_annotations.json",
        "│   ├── code/  (frozen CLAUDE.md + task_config + paper)",
        "│   ├── inference/predict.py",
        "│   └── reproduction/reproduce_log.txt",
        "```",
        "",
        "## Provenance",
        "",
        "- Protocol: autoresearch (dsbench fork) + DARE-bench eval-only inversion",
        "- Forensic audit: 11 agents (A-K) + committee verdict Z",
        "  - Agent K: forbidden-path access — enforces no candidate code",
        "    references the benchmark-train surface or frozen eval-test slice.",
        "- Hill climb: 25 base + 200 extended = up to 225 iters per task.",
        "- All results train/val only; eval_test scored ONCE via final_report.py.",
        "",
    ]
    (SUB.parent / "SUBMISSION_README.md").write_text("\n".join(md), encoding="utf-8")
    src_dash = ROOT / "dashboard" / "index.html"
    if src_dash.exists():
        shutil.copy2(src_dash, SUB.parent / "index.html")
    fr = ROOT / "registry" / "final_rollup.json"
    fs = ROOT / "registry" / "forensic_summary.json"
    if fr.exists():
        shutil.copy2(fr, SUB.parent / "final_rollup.json")
        h = hashlib.sha256(fr.read_bytes()).hexdigest()
        (SUB.parent / "final_rollup.sha256").write_text(f"{h}  final_rollup.json\n", encoding="utf-8")
    if fs.exists():
        shutil.copy2(fs, SUB.parent / "forensic_summary.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=None)
    args = p.parse_args()
    rollup: list[dict] = []
    tasks_root = ROOT / "tasks"
    if args.task:
        if tasks_root.exists():
            for cat in tasks_root.iterdir():
                cand = cat / args.task
                if cand.exists():
                    rollup.append(build_task_archive(cand))
                    break
    else:
        if tasks_root.exists():
            for cat in sorted(tasks_root.iterdir()):
                if not cat.is_dir():
                    continue
                for child in sorted(cat.iterdir()):
                    if (child / "task_config.json").exists():
                        rollup.append(build_task_archive(child))
    SUB.parent.mkdir(parents=True, exist_ok=True)
    (SUB.parent / "task_index.json").write_text(json.dumps(rollup, indent=2, default=str), encoding="utf-8")
    write_submission_readme(rollup)
    n_ok = sum(1 for r in rollup if r.get("status") == "ok")
    print(f"[submission] {n_ok}/{len(rollup)} task archives built")
    print(f"             {SUB.parent}/")


if __name__ == "__main__":
    main()
