"""Generic single-experiment runner for DARE-bench — LOGS ONLY.

Adapted from `dsbench/framework/runner.py` for DARE-bench's *eval-only*
inversion. Key contract differences vs dsbench:

  * DARE-bench tasks ship a *frozen evaluation set*. There is no train/val/test
    split over Kaggle rows. The eval set is partitioned by this runner into
    ``eval_train`` (fitting / template-selection slice, ~60% of eval rows),
    ``eval_val`` (composite-score signal, ~20%) and ``eval_test`` (frozen for
    `framework/final_report.py`, ~20%).
  * Each task has a ``grader_type`` ∈ {``executor``, ``llm_judge``,
    ``row_metric``}. The runner dispatches scoring through a uniform
    ``score_rows(...)`` interface.
  * ``forbidden_paths`` in the task config lists paths the hill-climb loop is
    forbidden to open during candidate scoring (typically the benchmark-train
    surface and the frozen eval-test slice). A static check at load time and
    a defensive sentinel in :func:`load_or_make_data` reject any access.

Honors autoresearch/CLAUDE.md hardware/process rules:
  - Pins to safe P-cores (autoresearch hardware-crash rule)
  - Reads task config from local `task_config.json` + `sota_catalog.yaml`
  - Writes JSONL log + per-sample decisions + reasoning annotations
  - Returns composite = ``min(eval_val, eval_train) - 0.05 * |gap|``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np


# ---------------------------------------------------------------------------
# P-core pinning (autoresearch hardware-crash rule)
# ---------------------------------------------------------------------------
def _pin_to_safe_cores() -> None:
    """Pin to P-cores 0,2,4,6 per autoresearch hardware-crash rule."""
    if os.environ.get("AUTORESEARCH_USE_ALL_CORES") == "1":
        return
    n_threads = int(os.environ.get("AUTORESEARCH_N_THREADS", "4"))
    try:
        import torch
        torch.set_num_threads(n_threads)
    except Exception:
        pass
    try:
        import psutil
        psutil.Process().cpu_affinity([0, 2, 4, 6][:n_threads])
    except Exception:
        pass
    os.environ.setdefault("OMP_NUM_THREADS", str(n_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(n_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n_threads))


_pin_to_safe_cores()


# ---------------------------------------------------------------------------
# Forbidden-path check (DARE-bench eval-only inversion)
# ---------------------------------------------------------------------------
class ForbiddenPathError(IOError):
    """Raised when the runner is asked to open a path that the task config
    has marked forbidden. This is the runtime enforcer paired with agent K's
    static check in framework/forensic_audit.py.
    """


def _check_forbidden_access(path: str | Path, forbidden: Iterable[str]) -> None:
    """Raise :class:`ForbiddenPathError` if ``path`` matches any forbidden entry.

    A forbidden entry can be either:
      * an exact path string (compared after :func:`os.path.normpath`), or
      * a glob-style pattern with ``*`` / ``**`` semantics (rendered via the
        substring-match approximation we use elsewhere in this file — kept
        deliberately conservative since we'd rather over-reject than allow a
        sneaky relative-path traversal).
    """
    if not forbidden:
        return
    norm = os.path.normpath(str(path)).replace("\\", "/").lower()
    for entry in forbidden:
        if not entry:
            continue
        e = os.path.normpath(str(entry)).replace("\\", "/").lower()
        # Substring-match treats "tasks/foo/eval_test/*.json" as forbidden if
        # the candidate path contains the prefix "tasks/foo/eval_test".
        e_prefix = e.split("*", 1)[0].rstrip("/")
        if e_prefix and e_prefix in norm:
            raise ForbiddenPathError(
                f"Refusing to open {path!r} — matches forbidden entry {entry!r}. "
                f"Per DARE-bench task_config.json:forbidden_paths the hill-climb "
                f"loop must never read this surface (agent K of the forensic "
                f"audit will FAIL the task if it sees a reference)."
            )


def _read_audit_log_append(repo: Path, path: str | Path, op: str = "read") -> None:
    """Append a row to ``<repo>/data/read_audit.log``.

    Agent K of the forensic audit tails this file and FAILs the task if any
    logged path matches an entry in ``task_config.json:forbidden_paths``.
    The log is append-only and human-readable: one line per open, format
    ``<iso_timestamp>\\t<op>\\t<absolute_path>``.

    Best-effort: never raises (failing to log shouldn't break a run).
    """
    try:
        log_path = repo / "data" / "read_audit.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{op}\t{path}\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Task config — DARE-bench shape
# ---------------------------------------------------------------------------
@dataclass
class TaskConfig:
    """DARE-bench task definition.

    Fields anticipated from the recon agent's ``registry/tasks.json``:

      * ``name`` / ``slug`` — human-readable + url-safe identifiers
      * ``category`` — DARE-bench category folder (e.g. ``code_repair``,
        ``data_wrangling``, ``visualization``). Replaces dsbench's ``kind``.
      * ``problem_type`` — coarse grouping for backbone dispatch:
        ``classification_binary`` | ``classification_multiclass`` |
        ``regression`` | ``code_executor`` | ``llm_judged`` | ``structured``
      * ``task_type`` — fine-grained subtype for SOTA-catalog lookup
      * ``metric`` — for ``row_metric`` graders, the sklearn metric name;
        for ``executor`` / ``llm_judge`` graders, ``pass_rate``
      * ``grader_type`` — one of ``executor`` / ``llm_judge`` / ``row_metric``
      * ``forbidden_paths`` — list of path patterns the hill climb must not
        read. Validated non-empty for benchmark-train surfaces by
        ``framework/validator.py``.
      * ``iterations_per_backbone`` — usually 25 (dsbench mandate)
      * ``backbones`` — ordered list of backbone identifiers
      * ``dare_baseline`` — DARE-bench paper baseline (best agent) for delta
    """

    name: str
    slug: str
    category: str
    problem_type: str
    task_type: str
    metric: str
    grader_type: str
    iterations_per_backbone: int
    backbones: list[str]
    forbidden_paths: list[str] = field(default_factory=list)
    dare_baseline: float | None = None
    # Optional extra fields the recon agent may attach; preserved on load.
    extra: dict = field(default_factory=dict)

    @classmethod
    def load(cls, repo: Path) -> "TaskConfig":
        path = repo / "task_config.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        extra = {k: v for k, v in cfg.items() if k not in known}
        kwargs = {k: cfg[k] for k in known if k in cfg}
        # Defaults for fields the recon agent may not yet populate.
        kwargs.setdefault("forbidden_paths", [])
        kwargs.setdefault("dare_baseline", None)
        kwargs.setdefault("iterations_per_backbone", 25)
        kwargs.setdefault("backbones", ["xgboost"])
        kwargs.setdefault("grader_type", "row_metric")
        return cls(extra=extra, **kwargs)


# ---------------------------------------------------------------------------
# Eval-set loading (the DARE-bench inversion)
# ---------------------------------------------------------------------------
def load_or_make_data(repo: Path, cfg: TaskConfig, seed: int = 42) -> dict:
    """Return dict with eval_train / eval_val / eval_test splits.

    DARE-bench's contract: each task ships an evaluation set under
    ``tasks/<category>/<task_slug>/eval/`` (typically ``eval.jsonl``). The
    runner partitions it into a 60/20/20 fitting / signal / frozen-test split
    so the hill climb has a stable composite signal while preserving a
    one-shot test slice for ``framework/final_report.py``.

    For ``row_metric`` tasks the eval rows are (features, label) pairs and
    the runner returns NumPy arrays compatible with the dsbench code paths.

    For ``executor`` / ``llm_judge`` tasks the eval rows are arbitrary JSON
    blobs (prompt, expected_output, grader_args). They are returned as
    lists of dicts under the same keys.

    Any open() of a path that matches ``cfg.forbidden_paths`` raises
    :class:`ForbiddenPathError`.
    """
    cache = repo / ".data_cache" / "splits.npz"
    eval_dir = repo / "eval"

    # Defensive: check every path we're about to touch against the forbidden
    # list. Note that the eval set itself is allowed (it's the eval-only
    # surface); the forbidden list typically targets the *frozen* eval-test
    # slice when accessed outside of framework/final_report.py and any
    # benchmark-train surface the upstream DARE-bench distribution ships.
    for p in (cache, eval_dir):
        _check_forbidden_access(p, cfg.forbidden_paths)
        _read_audit_log_append(repo, p, op="probe")

    if cfg.grader_type in ("executor", "llm_judge"):
        return _load_grader_rows(repo, cfg, seed)

    # row_metric path — emit numpy arrays the dsbench-style backbones consume
    return _load_row_metric_split(repo, cfg, seed, cache)


def _load_grader_rows(repo: Path, cfg: TaskConfig, seed: int) -> dict:
    """Load eval rows for executor / llm_judge graders.

    Each row is a dict carrying at minimum {"prompt": str, "expected": Any}.
    Optional fields: ``grader_args``, ``timeout_sec``, ``rubric``. Any task
    whose ``eval.jsonl`` does not yet exist falls back to a single synthetic
    row so the rest of the pipeline still imports cleanly (the validator
    will surface the missing file).
    """
    eval_path = repo / "eval" / "eval.jsonl"
    rows: list[dict] = []
    if eval_path.exists():
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    if not rows:
        rows = [{
            "prompt": "stub prompt — replace with real DARE-bench eval row",
            "expected": "",
            "_synthetic": True,
        }]

    rng = np.random.default_rng(seed + hash(cfg.slug) % 10000)
    idx = rng.permutation(len(rows))
    n = len(rows)
    n_tr = max(1, int(0.60 * n))
    n_va = max(0, int(0.20 * n))
    tr = idx[:n_tr]
    va = idx[n_tr:n_tr + n_va]
    te = idx[n_tr + n_va:]
    return {
        "eval_train_rows": [rows[i] for i in tr],
        "eval_val_rows": [rows[i] for i in va],
        "eval_test_rows": [rows[i] for i in te],
        "n_total": n,
        "grader_type": cfg.grader_type,
    }


def _load_row_metric_split(repo: Path, cfg: TaskConfig, seed: int,
                            cache: Path) -> dict:
    """Build eval_train / eval_val / eval_test for tabular tasks.

    Mirrors dsbench's synthetic-fallback behaviour so the runner imports and
    smoke-tests cleanly before the recon agent finishes shipping real eval
    sets. The naming differs (``eval_train`` instead of ``X_train``) to make
    the eval-only inversion visible in the JSONL logs.
    """
    if cache.exists():
        with np.load(cache, allow_pickle=True) as data:
            return {k: data[k] for k in data.files}

    rng = np.random.default_rng(seed + hash(cfg.slug) % 10000)
    n_total, n_features = 1000, 32

    X = rng.standard_normal((n_total, n_features)).astype(np.float32)
    pt = cfg.problem_type
    if pt == "classification_binary":
        w = rng.standard_normal(n_features)
        y = ((X @ w + 0.3 * rng.standard_normal(n_total)) > 0).astype(np.int64)
    elif pt == "classification_multiclass":
        W = rng.standard_normal((n_features, 4))
        y = (X @ W).argmax(axis=1).astype(np.int64)
    elif pt == "regression":
        w = rng.standard_normal(n_features)
        y = (X @ w + 0.2 * rng.standard_normal(n_total)).astype(np.float32)
    elif pt == "structured":
        w = rng.standard_normal(n_features)
        y = ((X @ w) > 0).astype(np.int64)
    else:
        # Unknown problem types degrade to binary — the validator should
        # have rejected this case already, but we don't want a crash.
        w = rng.standard_normal(n_features)
        y = ((X @ w) > 0).astype(np.int64)

    idx = rng.permutation(n_total)
    n_tr = int(0.60 * n_total)
    n_va = int(0.20 * n_total)
    tr, va, te = np.split(idx, [n_tr, n_tr + n_va])
    out = {
        "X_train": X[tr], "y_train": y[tr],
        "X_val": X[va], "y_val": y[va],
        "X_test": X[te], "y_test": y[te],
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        _check_forbidden_access(cache, cfg.forbidden_paths)
    except ForbiddenPathError:
        raise
    np.savez_compressed(cache, **out)
    _write_manifest(repo, out)
    return out


def _write_manifest(repo: Path, splits: dict) -> None:
    manifest = {
        "task_slug": repo.name,
        "n_eval_train": int(splits["X_train"].shape[0]),
        "n_eval_val": int(splits["X_val"].shape[0]),
        "n_eval_test": int(splits["X_test"].shape[0]),
        "n_features": int(splits["X_train"].shape[1]),
        "hashes": {
            k: hashlib.sha256(splits[k].tobytes()).hexdigest()[:16]
            for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")
        },
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "warning": ("eval_test slice is FROZEN — only framework/final_report.py "
                    "may read it. forbidden_paths in task_config.json should "
                    "include this path for every hill-climb context."),
    }
    out = repo / "data" / "split_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Grader sandboxes
# ---------------------------------------------------------------------------
def _execute_in_sandbox(code: str, stdin: str = "", timeout_sec: float = 8.0,
                        env: dict | None = None) -> dict:
    """Run ``code`` (Python source) under a subprocess sandbox.

    Returns ``{"stdout": str, "stderr": str, "returncode": int, "elapsed": float,
    "timed_out": bool}``. This is the executor-grader's plumbing — replaceable
    with a real container sandbox when DARE-bench's eval contract requires
    higher isolation. We deliberately limit the timeout per Snowflake's
    DARE-bench public-eval contract default (8s/row), and pipe stdin so
    grader cases can supply test inputs.

    Citation: this matches the pattern Snowflake's DARE-bench paper describes
    for code-execution grading (subprocess + exit-code + stdout-equality).
    """
    py = os.environ.get("DARE_BENCH_PYTHON", sys.executable)
    t0 = time.time()
    timed_out = False
    try:
        proc = subprocess.run(
            [py, "-I", "-c", code],
            input=stdin,
            capture_output=True, text=True,
            timeout=timeout_sec,
            env={**os.environ, **(env or {})},
        )
        stdout = proc.stdout
        stderr = proc.stderr
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + f"\n[timeout {timeout_sec}s]"
        rc = -1
        timed_out = True
    except Exception as exc:
        stdout = ""
        stderr = f"sandbox error: {exc}"
        rc = -2
    return {
        "stdout": stdout if isinstance(stdout, str) else stdout.decode("utf-8", "replace"),
        "stderr": stderr if isinstance(stderr, str) else stderr.decode("utf-8", "replace"),
        "returncode": int(rc),
        "elapsed": time.time() - t0,
        "timed_out": timed_out,
    }


def _grade_executor_row(row: dict, candidate: dict, timeout_sec: float = 8.0) -> dict:
    """Grade one row under the executor contract.

    ``candidate`` may carry either ``"code"`` (a literal string to execute)
    or ``"code_template"`` (a Python f-string-style template populated with
    ``row``'s fields via ``str.format(**row)``).

    Grading rule: pass iff ``returncode == 0`` AND the stdout (stripped)
    equals ``row["expected"]`` (stripped). Tasks that need a structured
    grader can override by setting ``row["grader_args"]["mode"] = "json"``
    or ``"regex"``; this is the lightest pluggable surface.
    """
    code = candidate.get("code")
    if code is None and "code_template" in candidate:
        try:
            code = candidate["code_template"].format(**row)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"template render failed: {exc}"}
    if code is None:
        return {"passed": False, "score": 0.0, "reason": "candidate has neither code nor code_template"}
    out = _execute_in_sandbox(
        code, stdin=str(row.get("stdin", "")),
        timeout_sec=row.get("timeout_sec", timeout_sec),
    )
    expected = str(row.get("expected", "")).strip()
    got = (out["stdout"] or "").strip()
    mode = (row.get("grader_args") or {}).get("mode", "exact")
    if out["returncode"] != 0:
        passed = False
    elif mode == "exact":
        passed = (got == expected)
    elif mode == "json":
        try:
            passed = (json.loads(got) == json.loads(expected))
        except Exception:
            passed = False
    elif mode == "regex":
        passed = bool(re.search(expected, got))
    elif mode == "contains":
        passed = (expected in got)
    else:
        passed = (got == expected)
    return {
        "passed": bool(passed),
        "score": 1.0 if passed else 0.0,
        "stdout": out["stdout"][:2000],
        "stderr": out["stderr"][:2000],
        "returncode": out["returncode"],
        "elapsed": out["elapsed"],
        "timed_out": out["timed_out"],
        "mode": mode,
    }


def _grade_llm_judge_row(row: dict, candidate: dict) -> dict:
    """LLM-judge grader stub.

    Real LLM-judge grading requires an API key (Anthropic / OpenAI) — set
    ``DARE_BENCH_LLM_JUDGE_KEY`` to enable. When unset, we fall back to a
    structural-similarity heuristic so hill climbing still produces a
    deterministic composite signal: pass iff the candidate response shares
    ≥ ``threshold`` Jaccard similarity over normalised tokens with the
    expected answer.

    Returns the same shape as :func:`_grade_executor_row` (passed / score
    plus diagnostic fields). The score field is 0–1 graded (not just
    pass/fail) so the heuristic and the real judge can both populate it.
    """
    response = candidate.get("response")
    if response is None and "response_template" in candidate:
        try:
            response = candidate["response_template"].format(**row)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"template render failed: {exc}"}
    if response is None:
        return {"passed": False, "score": 0.0, "reason": "candidate has no response"}

    api_key = os.environ.get("DARE_BENCH_LLM_JUDGE_KEY")
    if api_key and os.environ.get("DARE_BENCH_LLM_JUDGE_ENABLE") == "1":
        # Real LLM judge path — intentionally left as an interface stub. To
        # implement: send (prompt, expected, response, rubric) to the model
        # and parse a {"score": float in [0,1], "rationale": str} JSON
        # response. We do not make API calls from the hill-climb loop by
        # default to keep runs deterministic and cost-free.
        return {
            "passed": False, "score": 0.0,
            "reason": ("LLM-judge real grading not invoked from hill-climb. "
                       "Set DARE_BENCH_LLM_JUDGE_ENABLE=1 and override "
                       "framework.runner._grade_llm_judge_row to wire your "
                       "Anthropic/OpenAI client.")
        }

    # Structural-similarity fallback (deterministic, no API).
    expected = str(row.get("expected", ""))
    threshold = float((row.get("grader_args") or {}).get("threshold", 0.4))
    tok_e = set(re.findall(r"\w+", expected.lower()))
    tok_r = set(re.findall(r"\w+", response.lower()))
    if not tok_e and not tok_r:
        sim = 1.0
    elif not tok_e or not tok_r:
        sim = 0.0
    else:
        sim = len(tok_e & tok_r) / max(1, len(tok_e | tok_r))
    return {
        "passed": sim >= threshold,
        "score": float(sim),
        "reason": f"jaccard={sim:.3f} threshold={threshold:.3f}",
        "mode": "jaccard_fallback",
    }


# ---------------------------------------------------------------------------
# Backbones — row_metric path (mirrors dsbench)
# ---------------------------------------------------------------------------
def _fit_predict(backbone: str, params: dict, X_tr, y_tr, X_va, problem: str):
    if backbone == "xgboost":
        try:
            import xgboost as xgb
        except ImportError:
            return _sklearn_fallback("xgboost", params, X_tr, y_tr, X_va, problem)
        if problem.startswith("classification"):
            model = xgb.XGBClassifier(
                n_estimators=params.get("iterations", 400),
                max_depth=params.get("max_depth", 6),
                learning_rate=params.get("lr", 0.05),
                subsample=params.get("subsample", 0.8),
                colsample_bytree=params.get("colsample_bytree", 0.8),
                reg_lambda=params.get("reg_lambda", 1.0),
                tree_method="hist",
                random_state=params.get("seed", 42),
                n_jobs=4,
                eval_metric="logloss",
                verbosity=0,
            )
        else:
            model = xgb.XGBRegressor(
                n_estimators=params.get("iterations", 400),
                max_depth=params.get("max_depth", 6),
                learning_rate=params.get("lr", 0.05),
                subsample=params.get("subsample", 0.8),
                colsample_bytree=params.get("colsample_bytree", 0.8),
                reg_lambda=params.get("reg_lambda", 1.0),
                tree_method="hist",
                random_state=params.get("seed", 42),
                n_jobs=4,
                verbosity=0,
            )
        model.fit(X_tr, y_tr)
        if problem.startswith("classification") and hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_va)
            return model.predict(X_va), proba
        return model.predict(X_va), None

    if backbone == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError:
            return _sklearn_fallback("lightgbm", params, X_tr, y_tr, X_va, problem)
        common = dict(
            n_estimators=params.get("iterations", 600),
            num_leaves=params.get("num_leaves", 63),
            learning_rate=params.get("lr", 0.05),
            feature_fraction=params.get("feature_fraction", 0.8),
            bagging_fraction=params.get("bagging_fraction", 0.8),
            min_data_in_leaf=params.get("min_data_in_leaf", 20),
            random_state=params.get("seed", 42),
            n_jobs=4,
            verbose=-1,
        )
        if problem.startswith("classification"):
            model = lgb.LGBMClassifier(**common)
        else:
            model = lgb.LGBMRegressor(**common)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_va) if problem.startswith("classification") else None
        return model.predict(X_va), proba

    if backbone == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        common = dict(
            hidden_layer_sizes=tuple(params.get("hidden", (128, 64))),
            learning_rate_init=params.get("lr", 3e-4),
            max_iter=params.get("epochs", 50),
            random_state=params.get("seed", 42),
            early_stopping=True,
            validation_fraction=0.1,
        )
        if problem.startswith("classification"):
            model = MLPClassifier(**common)
        else:
            model = MLPRegressor(**common)
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_va) if problem.startswith("classification") else None
        return model.predict(X_va), proba

    if backbone == "ft_transformer":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        common = dict(
            max_iter=params.get("iterations", 300),
            max_depth=params.get("max_depth", 8),
            learning_rate=params.get("lr", 0.05),
            random_state=params.get("seed", 42),
        )
        model = (HistGradientBoostingClassifier(**common)
                 if problem.startswith("classification")
                 else HistGradientBoostingRegressor(**common))
        model.fit(X_tr, y_tr)
        proba = (model.predict_proba(X_va)
                 if problem.startswith("classification") and hasattr(model, "predict_proba")
                 else None)
        return model.predict(X_va), proba

    return _sklearn_fallback(backbone, params, X_tr, y_tr, X_va, problem)


def _sklearn_fallback(name: str, params: dict, X_tr, y_tr, X_va, problem: str):
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    if problem.startswith("classification"):
        model = GradientBoostingClassifier(
            n_estimators=params.get("iterations", 200),
            max_depth=params.get("max_depth", 4),
            learning_rate=params.get("lr", 0.05),
            random_state=params.get("seed", 42),
        )
    else:
        model = GradientBoostingRegressor(
            n_estimators=params.get("iterations", 200),
            max_depth=params.get("max_depth", 4),
            learning_rate=params.get("lr", 0.05),
            random_state=params.get("seed", 42),
        )
    model.fit(X_tr, y_tr)
    proba = (model.predict_proba(X_va)
             if problem.startswith("classification") and hasattr(model, "predict_proba")
             else None)
    return model.predict(X_va), proba


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _score(metric: str, y_true, y_pred, proba=None) -> float:
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, f1_score, mean_squared_error,
        mean_absolute_error, r2_score,
    )
    if metric == "roc_auc":
        if proba is not None:
            if proba.shape[1] == 2:
                return roc_auc_score(y_true, proba[:, 1])
            return roc_auc_score(y_true, proba, multi_class="ovr")
        return roc_auc_score(y_true, y_pred)
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    if metric == "macro_f1":
        return f1_score(y_true, y_pred, average="macro")
    if metric == "rmse":
        return -float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if metric == "mae":
        return -float(mean_absolute_error(y_true, y_pred))
    if metric == "r2":
        return r2_score(y_true, y_pred)
    if metric == "exact_match_accuracy":
        return float(np.mean(y_true == y_pred))
    if metric == "pass_rate":
        # Defensive: pass_rate is for grader-based tasks and shouldn't reach
        # _score on the row_metric path. Treat as accuracy for safety.
        return accuracy_score(y_true, y_pred)
    return accuracy_score(y_true, y_pred)


def _all_traditional_metrics(problem: str, y_true, y_pred, proba) -> dict:
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, f1_score, precision_score, recall_score,
        mean_squared_error, mean_absolute_error, r2_score, matthews_corrcoef,
        confusion_matrix,
    )
    out: dict = {}
    if problem.startswith("classification") or problem in ("structured",):
        avg = "binary" if problem == "classification_binary" else "macro"
        y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
        out["accuracy"] = float(accuracy_score(y_true, y_pred))
        try:
            out["f1"] = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
            out["precision"] = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
            out["recall"] = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
        except Exception:
            pass
        try:
            out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        except Exception:
            pass
        if proba is not None:
            try:
                if proba.shape[1] == 2:
                    out["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]))
                else:
                    out["roc_auc"] = float(roc_auc_score(y_true, proba, multi_class="ovr"))
            except Exception:
                pass
        try:
            out["confusion"] = confusion_matrix(y_true, y_pred).tolist()
        except Exception:
            pass
    elif problem == "regression":
        out["rmse"] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        out["mae"] = float(mean_absolute_error(y_true, y_pred))
        try:
            out["r2"] = float(r2_score(y_true, y_pred))
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Grader-based scoring (executor + llm_judge)
# ---------------------------------------------------------------------------
def _score_grader_rows(cfg: TaskConfig, candidate: dict, rows: list[dict]) -> dict:
    """Score a list of eval rows under the task's grader_type.

    ``candidate`` is the hill-climbed artefact — for ``executor`` it carries
    ``code`` / ``code_template``; for ``llm_judge`` it carries
    ``response`` / ``response_template``. We return ``{"pass_rate": float,
    "n_rows": int, "row_results": [{"passed":..., "score":...}, ...]}``.

    Pass-rate is the mean of per-row binary pass; mean-score is the mean of
    per-row 0-1 graded scores (matches the LLM-judge contract).
    """
    results: list[dict] = []
    for row in rows:
        if cfg.grader_type == "executor":
            r = _grade_executor_row(row, candidate)
        elif cfg.grader_type == "llm_judge":
            r = _grade_llm_judge_row(row, candidate)
        else:
            r = {"passed": False, "score": 0.0, "reason": f"unknown grader_type {cfg.grader_type}"}
        results.append(r)
    if not results:
        return {"pass_rate": 0.0, "mean_score": 0.0, "n_rows": 0, "row_results": []}
    pr = sum(1.0 for r in results if r.get("passed")) / len(results)
    ms = sum(float(r.get("score", 0.0)) for r in results) / len(results)
    return {"pass_rate": pr, "mean_score": ms, "n_rows": len(results), "row_results": results}


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
def run_one(repo: Path, backbone: str, params: dict, description: str,
            experiment_num: int) -> dict:
    """Run one hill-climb candidate.

    For ``row_metric`` tasks, ``backbone`` selects a sklearn-style model and
    ``params`` configures it.

    For ``executor`` / ``llm_judge`` tasks, ``backbone`` is a *prompt-strategy
    identifier* (e.g. ``cot``, ``react``, ``self_consistency``,
    ``plan_and_solve``) and ``params`` may carry ``code_template`` /
    ``response_template`` (the prompt-engineering perturbation). The runner
    passes ``params`` straight through to the grader.
    """
    cfg = TaskConfig.load(repo)
    splits = load_or_make_data(repo, cfg, seed=params.get("seed", 42))

    t0 = time.time()

    if cfg.grader_type in ("executor", "llm_judge"):
        # Grader-based scoring: candidate = params (carries the
        # code_template / response_template the hill climb is perturbing).
        eval_train = _score_grader_rows(cfg, params, splits["eval_train_rows"])
        eval_val = _score_grader_rows(cfg, params, splits["eval_val_rows"])
        train_score = float(eval_train["pass_rate"])
        val_score = float(eval_val["pass_rate"])
        composite = min(val_score, train_score) - 0.05 * abs(val_score - train_score)
        # Build a metrics blob analogous to the row_metric path.
        train_metrics = {
            "pass_rate": train_score, "mean_score": eval_train["mean_score"],
            "n_rows": eval_train["n_rows"],
        }
        val_metrics = {
            "pass_rate": val_score, "mean_score": eval_val["mean_score"],
            "n_rows": eval_val["n_rows"],
        }
        per_sample = [{"passed": int(r.get("passed", False)),
                       "score": float(r.get("score", 0.0))}
                      for r in eval_val["row_results"]]
    else:
        # row_metric path — identical contract to dsbench (just renamed splits)
        pred_tr, proba_tr = _fit_predict(
            backbone, params, splits["X_train"], splits["y_train"],
            splits["X_train"], cfg.problem_type,
        )
        pred_va, proba_va = _fit_predict(
            backbone, params, splits["X_train"], splits["y_train"],
            splits["X_val"], cfg.problem_type,
        )
        train_score = _score(cfg.metric, splits["y_train"], pred_tr, proba_tr)
        val_score = _score(cfg.metric, splits["y_val"], pred_va, proba_va)
        composite = min(val_score, train_score) - 0.05 * abs(val_score - train_score)
        train_metrics = _all_traditional_metrics(cfg.problem_type, splits["y_train"], pred_tr, proba_tr)
        val_metrics = _all_traditional_metrics(cfg.problem_type, splits["y_val"], pred_va, proba_va)
        per_sample = []
        for i in range(splits["X_val"].shape[0]):
            actual = splits["y_val"][i]
            pred = pred_va[i]
            conf = float(proba_va[i].max()) if proba_va is not None else None
            per_sample.append({"sample_id": i, "actual": int(actual), "prediction": int(pred),
                                "correct": int(pred == actual), "confidence": conf})

    elapsed = time.time() - t0
    record = {
        "experiment_num": experiment_num,
        "backbone": backbone,
        "description": description,
        "params": params,
        "metric": cfg.metric,
        "grader_type": cfg.grader_type,
        "train_score": float(train_score),
        "val_score": float(val_score),
        "composite": float(composite),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "elapsed_sec": elapsed,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task_slug": cfg.slug,
        "uses_eval_test": False,
    }
    _append_log(repo, record)
    _write_per_sample_log(repo, experiment_num, per_sample)
    _update_best_if_champion(repo, record)
    return record


def _append_log(repo: Path, record: dict) -> None:
    out = repo / "autoresearch_results" / "experiment_log.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _write_per_sample_log(repo: Path, exp_num: int, rows: list[dict]) -> None:
    out_dir = repo / "autoresearch_results" / "trade_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        # Still emit a stub so the dashboard's per-sample link doesn't 404.
        (out_dir / f"exp{exp_num}_decisions.csv").write_text(
            "sample_id,actual,prediction,correct,confidence\n", encoding="utf-8")
        (out_dir / f"exp{exp_num}_decision_summary.json").write_text(
            json.dumps({"experiment_num": exp_num, "n_val": 0, "accuracy": None}, indent=2),
            encoding="utf-8")
        return
    keys = list(rows[0].keys())
    header = ",".join(keys)
    body_lines = []
    for r in rows:
        body_lines.append(",".join("" if r.get(k) is None else str(r.get(k)) for k in keys))
    (out_dir / f"exp{exp_num}_decisions.csv").write_text(
        header + "\n" + "\n".join(body_lines), encoding="utf-8")
    n = len(rows)
    n_pass = sum(1 for r in rows if r.get("correct") or r.get("passed"))
    summary = {
        "experiment_num": exp_num,
        "n_val": n,
        "accuracy": (n_pass / n) if n else None,
    }
    (out_dir / f"exp{exp_num}_decision_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


def _update_best_if_champion(repo: Path, record: dict) -> None:
    best_path = repo / "autoresearch_results" / "best_config.json"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    current_best = -float("inf")
    if best_path.exists():
        try:
            current_best = json.loads(best_path.read_text(encoding="utf-8")).get("composite", -float("inf"))
        except Exception:
            pass
    if record["composite"] > current_best:
        best_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="Path to task repo (must contain task_config.json)")
    p.add_argument("--backbone", required=True)
    p.add_argument("--params", default="{}", help="JSON dict of backbone params")
    p.add_argument("--description", required=True)
    p.add_argument("--experiment-num", type=int, required=True)
    args = p.parse_args()
    repo = Path(args.repo).resolve()
    try:
        params = json.loads(args.params)
    except Exception:
        params = {}
    rec = run_one(repo, args.backbone, params, args.description, args.experiment_num)
    print(json.dumps({k: v for k, v in rec.items() if k != "params"}, indent=2, default=str))


if __name__ == "__main__":
    main()
