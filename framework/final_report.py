"""Final DARE-bench comparison report — touches eval_test ONCE per task.

Adapted from `dsbench/framework/final_report.py`. Two scoring paths:

  * **row_metric** tasks: refit the champion on eval_train (or
    eval_train + eval_val for tiny-n tasks), predict on eval_test, score
    via the configured sklearn metric. Same protocol as dsbench.

  * **executor / llm_judge** tasks: load the champion's prompt-template /
    code-template / retrieval recipe from ``best_config.json``, run it
    against the held-back eval_test rows, record the pass-rate. The
    candidate code is run inside the same sandbox the hill climb uses
    (``framework.runner._execute_in_sandbox``) so the test pass rate is
    apples-to-apples with the train/val pass rate.

In either case the eval_test slice is read exactly once. This is the ONLY
module that may open paths matched by ``cfg.forbidden_paths`` when those
paths refer to the eval-test slice; agent K of the forensic audit
recognises ``framework/final_report.py`` as a trusted invocation site.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework.runner import (  # noqa: E402
    TaskConfig, load_or_make_data, _fit_predict, _score,
    _all_traditional_metrics, _score_grader_rows,
)


def report_repo(repo: Path) -> dict:
    cfg = TaskConfig.load(repo)
    bc_path = repo / "autoresearch_results" / "best_config.json"
    if not bc_path.exists():
        return {"task": cfg.slug, "error": "no best_config.json — hill climb hasn't run"}
    best = json.loads(bc_path.read_text(encoding="utf-8"))
    splits = load_or_make_data(repo, cfg)

    if cfg.grader_type in ("executor", "llm_judge"):
        # Lock the champion's prompt/code template + recipe and run the
        # grader against the frozen eval_test rows.
        eval_test_rows = splits.get("eval_test_rows", [])
        grader_out = _score_grader_rows(cfg, best.get("params", {}), eval_test_rows)
        test_score = float(grader_out["pass_rate"])
        metrics = {
            "pass_rate": grader_out["pass_rate"],
            "mean_score": grader_out["mean_score"],
            "n_rows": grader_out["n_rows"],
        }
    else:
        # row_metric path — refit on train (or train+val for tiny-n) and score on test.
        if splits["X_train"].shape[0] < 200:
            X_fit = np.concatenate([splits["X_train"], splits["X_val"]], axis=0)
            y_fit = np.concatenate([splits["y_train"], splits["y_val"]], axis=0)
        else:
            X_fit, y_fit = splits["X_train"], splits["y_train"]
        pred_te, proba_te = _fit_predict(
            best["backbone"], best.get("params", {}),
            X_fit, y_fit, splits["X_test"], cfg.problem_type,
        )
        test_score = float(_score(cfg.metric, splits["y_test"], pred_te, proba_te))
        metrics = _all_traditional_metrics(cfg.problem_type, splits["y_test"], pred_te, proba_te)

    dare_baseline = cfg.dare_baseline if cfg.dare_baseline is not None else 0.5
    delta = test_score - dare_baseline
    report = {
        "task": cfg.slug,
        "name": cfg.name,
        "category": cfg.category,
        "problem_type": cfg.problem_type,
        "grader_type": cfg.grader_type,
        "metric": cfg.metric,
        "champion_backbone": best.get("backbone"),
        "champion_composite": best.get("composite"),
        "champion_val": best.get("val_score"),
        "champion_train": best.get("train_score"),
        "test_score": float(test_score),
        "test_metrics": metrics,
        "dare_baseline": dare_baseline,
        "delta_vs_dare": float(delta),
        "beats_dare": bool(delta > 0),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_path = repo / "autoresearch_results" / "final_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=None)
    args = p.parse_args()
    if args.repo:
        rep = report_repo(Path(args.repo).resolve())
        print(json.dumps(rep, indent=2, default=str))
        return
    rollup: list[dict] = []
    tasks_root = ROOT / "tasks"
    if tasks_root.exists():
        for cat in sorted(tasks_root.iterdir()):
            if not cat.is_dir():
                continue
            for child in sorted(cat.iterdir()):
                if (child / "autoresearch_results" / "best_config.json").exists():
                    try:
                        rollup.append(report_repo(child))
                    except Exception as exc:
                        rollup.append({"task": child.name, "error": str(exc)})
    (ROOT / "registry" / "final_rollup.json").write_text(
        json.dumps(rollup, indent=2, default=str), encoding="utf-8")
    n_beat = sum(1 for r in rollup if r.get("beats_dare"))
    print(f"[final-report] {len(rollup)} tasks scored, {n_beat} beat DARE-bench baseline")


if __name__ == "__main__":
    main()
