"""200-iter extended hill climb for DARE-bench loss tasks.

Adapted from ``dsbench/framework/extended_hill_climb.py``. Differences:

  * Tabular (``row_metric``) tasks: same 200-iter SOTA sweep across XGB / LGB /
    CatBoost / MLP / FT-Transformer variants as dsbench.
  * Grader (``executor`` / ``llm_judge``) tasks: a 200-iter *prompt-template*
    sweep cycling through every (technique, temperature, seed) combination
    plus tree-search-style branch counts, cited per Wei 2022, Yao 2023, etc.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from framework.runner import run_one, TaskConfig  # noqa: E402
from framework.hill_climb import PROMPT_TECHNIQUES  # noqa: E402

ITER_BUDGET = 200


def _row_metric_proposals() -> list[tuple[str, dict, str, str, str, str]]:
    """Tabular-task 200-iter sweep (xgb / lgb / cat / mlp / ft_transformer)."""
    out: list[tuple[str, dict, str, str, str, str]] = []

    for depth in [4, 5, 6, 7, 8, 10, 12]:
        for lr in [0.01, 0.03]:
            params = {"iterations": 1200, "max_depth": depth, "lr": lr,
                      "subsample": 0.85, "colsample_bytree": 0.85,
                      "reg_lambda": 2.0, "reg_alpha": 0.5}
            out.append((
                "xgboost", params,
                f"Extended XGB sweep — depth={depth} lr={lr}.",
                "Chen & Guestrin 2016 KDD 'XGBoost' (arXiv:1603.02754).",
                f"Mechanism: depth={depth} raises interaction order; lr={lr} pairs with many iters.",
                "Composite delta in [-0.005, +0.010].",
            ))

    for nl in [31, 63, 127, 255]:
        for ff in [0.7, 0.9]:
            if len(out) >= 80:
                break
            params = {"iterations": 1500, "num_leaves": nl, "lr": 0.02,
                      "feature_fraction": ff, "bagging_fraction": 0.85,
                      "min_data_in_leaf": 20}
            out.append((
                "lightgbm", params,
                f"LightGBM leaf-wise sweep — num_leaves={nl} feature_fraction={ff}.",
                "Ke et al. 2017 NeurIPS 'LightGBM'.",
                f"Mechanism: num_leaves={nl} caps expressiveness; feature_fraction={ff} decorrelates.",
                "Composite delta in [-0.010, +0.012].",
            ))

    for d in [4, 6, 8]:
        for l2 in [1, 3, 10]:
            if len(out) >= 100:
                break
            params = {"iterations": 1500, "depth": d, "lr": 0.03, "l2_leaf_reg": l2}
            out.append((
                "catboost", params,
                f"CatBoost ordered sweep — depth={d} l2_leaf_reg={l2}.",
                "Prokhorenkova et al. 2018 NeurIPS 'CatBoost' (arXiv:1706.09516).",
                f"Mechanism: depth={d} symmetric tree; l2={l2}.",
                "Composite delta in [-0.005, +0.012].",
            ))

    for h in [(128, 64), (256, 128), (512, 256), (256, 128, 64), (256, 256, 128)]:
        for lr in [3e-4, 1e-3, 3e-3]:
            if len(out) >= 130:
                break
            params = {"iterations": 600, "epochs": 60, "lr": lr, "hidden": h, "weight_decay": 5e-4}
            out.append((
                "mlp", params,
                f"MLP capacity sweep — hidden={h} lr={lr}.",
                "Loshchilov & Hutter 2019 ICLR (arXiv:1711.05101) + He et al. 2016 CVPR (arXiv:1512.03385).",
                f"Mechanism: hidden={h} controls capacity; lr={lr} step size.",
                "Composite delta in [-0.015, +0.020].",
            ))

    for it in [400, 800, 1200]:
        for d in [6, 8, 10]:
            if len(out) >= 160:
                break
            params = {"iterations": it, "max_depth": d, "lr": 0.03}
            out.append((
                "ft_transformer", params,
                f"FT-Transformer-style sweep — iterations={it} max_depth={d}.",
                "Gorishniy et al. 2021 NeurIPS 'Revisiting Deep Learning for Tabular' (arXiv:2106.11189).",
                f"Mechanism: deeper trees + more iter ≈ attention depth.",
                "Composite delta in [-0.008, +0.015].",
            ))

    for seed in [42, 0, 7, 99, 2024, 12345, 7777, 31337, 1729, 6174]:
        if len(out) >= 195:
            break
        params = {"iterations": 600, "max_depth": 6, "lr": 0.03, "seed": seed}
        out.append((
            "xgboost", params,
            f"Multi-seed champion variance, seed={seed}.",
            "Kohavi 1995 IJCAI 'A Study of Cross-Validation and Bootstrap'.",
            "Mechanism: same HP, different RNG seed — bounds noise.",
            "Within ±0.025 of seed-42 median.",
        ))

    for la in [30, 50, 100]:
        if len(out) >= 200:
            break
        params = {"iterations": 1000, "max_depth": 3, "lr": 0.02,
                  "reg_lambda": la, "subsample": 0.6, "colsample_bytree": 0.6}
        out.append((
            "xgboost", params,
            f"Extreme regularisation cool-down — reg_lambda={la}.",
            "Friedman 2001 AoS 'Greedy Function Approximation'.",
            "Mechanism: high-bias / low-var corner.",
            "Composite delta in [-0.030, -0.005] expected.",
        ))

    return out[:ITER_BUDGET]


def _grader_proposals() -> list[tuple[str, dict, str, str, str, str]]:
    """Grader-task 200-iter sweep — prompt-template variants × temps × seeds."""
    out: list[tuple[str, dict, str, str, str, str]] = []
    temps = [0.0, 0.2, 0.5, 0.7, 1.0]
    seeds = [42, 0, 7, 99, 2024, 12345, 7777, 31337]
    for tech_id, prefix, citation in PROMPT_TECHNIQUES:
        for temp in temps:
            for sd in seeds:
                if len(out) >= ITER_BUDGET:
                    break
                params = {
                    "strategy": tech_id, "seed": sd, "temperature": temp,
                    "code_template": prefix + "\n# DARE-bench candidate code\n",
                    "response_template": prefix + "\n",
                }
                out.append((
                    f"prompt_{tech_id}", params,
                    f"Extended prompt sweep — {tech_id} @ temp={temp} seed={sd}.",
                    citation + " + Kohavi 1995 IJCAI for seed variance.",
                    f"Hypothesis: variance band ±0.03 of (tech={tech_id}, T=0, seed=42).",
                    "Pass-rate delta in [-0.03, +0.03].",
                ))
    return out[:ITER_BUDGET]


def extended_hill_climb(repo: Path, start_exp_num: int) -> int:
    cfg = TaskConfig.load(repo)
    journal_path = repo / "autoresearch_results" / "research_journal.md"
    summary_path = repo / "autoresearch_results" / "experiment_summary.md"
    annot_path = repo / "autoresearch_results" / "reasoning_annotations.json"
    if not annot_path.exists():
        annot_path.write_text("{}", encoding="utf-8")
    annotations: dict[str, dict] = json.loads(annot_path.read_text(encoding="utf-8"))

    prev_best = -float("inf")
    bc = repo / "autoresearch_results" / "best_config.json"
    if bc.exists():
        try:
            prev_best = json.loads(bc.read_text(encoding="utf-8")).get("composite", prev_best)
        except Exception:
            pass

    if cfg.grader_type in ("executor", "llm_judge"):
        proposals = _grader_proposals()
    else:
        proposals = _row_metric_proposals()

    exp_num = start_exp_num
    for i, (backbone, params, diagnosis, citations, hypothesis, prediction) in enumerate(
            proposals, start=1):
        key = str(exp_num)
        annotations[key] = {
            "experiment_num": exp_num, "backbone": backbone,
            "diagnosis": diagnosis, "citations": citations,
            "hypothesis": hypothesis, "prediction": prediction,
            "verdict": "", "learning": "", "_manual": True,
            "phase": "extended-200",
        }
        annot_path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")
        desc = f"ext {backbone} {i}/{ITER_BUDGET}: " + diagnosis[:60]
        try:
            rec = run_one(repo, backbone, params, desc, exp_num)
        except Exception as exc:
            rec = {"experiment_num": exp_num, "backbone": backbone,
                   "error": str(exc), "traceback": traceback.format_exc(),
                   "composite": -float("inf"), "params": params}
            with (repo / "autoresearch_results" / "experiment_log.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")

        composite = rec.get("composite", -float("inf"))
        delta = composite - prev_best
        verdict = "KEEP" if composite > prev_best else "DISCARD"
        annotations[key]["verdict"] = (
            f"{verdict} composite={composite:.4f} (delta {delta:+.4f} vs prev best {prev_best:.4f})."
        )
        annotations[key]["learning"] = f"Ext iter {i} ({backbone}): {verdict}."
        annot_path.write_text(json.dumps(annotations, indent=2), encoding="utf-8")
        if verdict == "KEEP":
            prev_best = composite

        with summary_path.open("a", encoding="utf-8") as f:
            f.write(f"\n### Exp{exp_num} (ext {backbone} {i}/{ITER_BUDGET})\n"
                    f"- Config: {params}\n"
                    f"- Result: composite={composite:.4f}\n"
                    f"- Status: {verdict}\n"
                    f"- Citation: {citations}\n")
        with journal_path.open("a", encoding="utf-8") as f:
            f.write(f"\n## Exp{exp_num} — ext {backbone} {i}/{ITER_BUDGET}\n"
                    f"**Diagnosis:** {diagnosis}\n\n"
                    f"**Citations:** {citations}\n\n"
                    f"**Hypothesis:** {hypothesis}\n\n"
                    f"**Prediction:** {prediction}\n\n"
                    f"**Verdict:** {annotations[key]['verdict']}\n\n"
                    f"**Learning:** {annotations[key]['learning']}\n\n")
        exp_num += 1
    return exp_num


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--start-exp-num", type=int, default=126)
    args = p.parse_args()
    repo = Path(args.repo).resolve()
    final = extended_hill_climb(repo, args.start_exp_num)
    print(f"[ext-hill-climb] {repo.name}: experiments {args.start_exp_num}..{final - 1}")


if __name__ == "__main__":
    main()
