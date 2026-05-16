"""Re-render the per-task dashboard.html using the rich DARE-bench template.

Substitutes per-task metadata loaded from task_config.json + the registry
(registry/tasks.json) so the "About this task" dropdown is populated. Adapted
from `dsbench/framework/_refresh_dashboards.py`.
"""
from __future__ import annotations
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tpl() -> str:
    p = ROOT / "framework" / "dashboard_template.html"
    if not p.exists():
        return "<!doctype html><html><body><h1>{{task_name}}</h1><p>template missing</p></body></html>"
    return p.read_text(encoding="utf-8")


PROBLEM_TYPE_BLURB = {
    "classification_binary":
        "Binary classification on DARE-bench tabular data. Evaluated via ROC-AUC.",
    "classification_multiclass":
        "Multiclass classification on DARE-bench tabular data. Evaluated via macro-F1.",
    "regression":
        "DARE-bench regression. Evaluated via RMSE.",
    "structured":
        "Structured-prediction DARE-bench task.",
    "code_executor":
        "DARE-bench code-execution task. Graded by exit-code + stdout match in a sandbox.",
    "llm_judged":
        "DARE-bench LLM-judged task. Graded by a Jaccard heuristic when no judge API key is set.",
}


def _load_registry() -> dict:
    out: dict = {}
    p = ROOT / "registry" / "tasks.json"
    if p.exists():
        try:
            for rec in json.loads(p.read_text(encoding="utf-8")):
                slug = rec.get("slug") or rec.get("name")
                if slug:
                    out[slug] = rec
        except Exception:
            pass
    return out


REGISTRY = _load_registry()


def _h(value) -> str:
    if value is None or value == "":
        return "?"
    return html.escape(str(value))


def _metadata_rows(task: dict, reg: dict) -> str:
    rows = [
        ("name", task.get("name")),
        ("slug", task.get("slug")),
        ("category", task.get("category")),
        ("problem_type", task.get("problem_type")),
        ("task_type", task.get("task_type")),
        ("grader_type", task.get("grader_type")),
        ("metric", task.get("metric")),
        ("year", reg.get("year")),
        ("iterations / backbone", task.get("iterations_per_backbone")),
        ("forbidden_paths", len(task.get("forbidden_paths") or [])),
    ]
    return "".join(f"<tr><td>{_h(k)}</td><td>{_h(v)}</td></tr>" for k, v in rows)


def _backbones_chips(task: dict) -> str:
    bbs = task.get("backbones") or []
    if not bbs:
        return '<span style="color:#8b949e">none recorded</span>'
    return "".join(f'<span class="bb-pill">{_h(b)}</span>' for b in bbs)


def _dare_baseline_line(task: dict) -> str:
    baseline = task.get("dare_baseline")
    metric = task.get("metric", "score")
    if baseline is None:
        return '<span style="color:#8b949e">no baseline recorded</span>'
    return f'<b>{_h(baseline)}</b> &nbsp;<span style="color:#8b949e">({_h(metric)})</span>'


def _url_label(reg: dict) -> str:
    url = reg.get("url", "")
    if "huggingface.co" in url:
        return "Hugging Face dataset"
    if "github.com" in url:
        return "GitHub repository"
    return "task source"


def render_dashboard(task: dict, reg: dict) -> str:
    pt = task.get("problem_type", "")
    subs = {
        "{{task_name}}": _h(task.get("name", "")),
        "{{task_type}}": _h(task.get("task_type", "")),
        "{{problem_type}}": _h(pt),
        "{{iterations_per_backbone}}": _h(task.get("iterations_per_backbone", 25)),
        "{{category}}": _h(task.get("category", "uncategorized")),
        "{{slug}}": _h(task.get("slug", task.get("name", ""))),
        "{{task_url}}": _h(reg.get("url", "")) if reg.get("url") else "#",
        "{{task_url_label}}": _h(_url_label(reg)),
        "{{metadata_rows}}": _metadata_rows(task, reg),
        "{{backbones_chips}}": _backbones_chips(task),
        "{{task_description}}": html.escape(
            PROBLEM_TYPE_BLURB.get(pt, "Custom DARE-bench task — see CLAUDE.md.")
        ),
        "{{dare_baseline_line}}": _dare_baseline_line(task),
    }
    out = _tpl()
    for k, v in subs.items():
        out = out.replace(k, v)
    return out


def main() -> None:
    n = 0
    tasks_root = ROOT / "tasks"
    if not tasks_root.exists():
        print("[refresh] tasks/ does not exist yet — waiting on recon agent + generate_scaffolds.")
        return
    for cat in sorted(tasks_root.iterdir()):
        if not cat.is_dir():
            continue
        for child in sorted(cat.iterdir()):
            cfg_p = child / "task_config.json"
            if not cfg_p.exists():
                continue
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            slug = cfg.get("slug") or cfg.get("name") or child.name
            reg = REGISTRY.get(slug, {})
            html_out = render_dashboard(cfg, reg)
            out_p = child / "autoresearch_results" / "dashboard.html"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(html_out, encoding="utf-8")
            n += 1
    print(f"[refresh] rewrote {n} per-task dashboards with the DARE-bench template")


if __name__ == "__main__":
    main()
