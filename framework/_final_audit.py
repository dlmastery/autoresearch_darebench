"""End-to-end cross-check audit for DARE-bench.

Adapted from `dsbench/framework/_final_audit.py`. Field-name updates:
  * ``kind`` → ``category``
  * ``beats_dsbench`` → ``beats_dare``
  * ``dsbench_baseline`` → ``dare_baseline``
"""
import json
import subprocess
from pathlib import Path

ROOT = Path('C:/Users/evija/dare-bench')
report = {'checks': []}


def _safe_load(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"_error": str(exc)}


def main() -> None:
    rollup = _safe_load(ROOT / 'registry' / 'final_rollup.json') or []
    forensic = _safe_load(ROOT / 'registry' / 'forensic_summary.json') or []

    # 1. beat-DARE scoreboard
    n_beat = sum(1 for r in rollup if isinstance(r, dict) and r.get('beats_dare'))
    report['checks'].append({'check': 'beat_dare',
                              'total': f'{n_beat}/{len(rollup)}'})

    # 2. forensic PASS / FAIL
    n_pass = sum(1 for f in forensic if isinstance(f, dict) and f.get('verdict') == 'PASS')
    n_fail = sum(1 for f in forensic if isinstance(f, dict) and f.get('verdict') == 'FAIL')
    report['checks'].append({'check': 'forensic',
                              'pass': f'{n_pass}/{len(forensic)}',
                              'fail': f'{n_fail}/{len(forensic)}'})

    # 3. validator
    try:
        out = subprocess.run(
            ['C:/Users/evija/anaconda3/python.exe',
             str(ROOT / 'framework' / 'validator.py')],
            capture_output=True, text=True, timeout=120)
        report['checks'].append({
            'check': 'validator',
            'stdout_last': out.stdout.splitlines()[-1] if out.stdout else 'empty',
        })
    except Exception as e:
        report['checks'].append({'check': 'validator', 'error': str(e)})

    # 4. Lessons Learned present in every task CLAUDE.md
    n_with_lessons = 0
    n_total = 0
    tasks_root = ROOT / 'tasks'
    if tasks_root.exists():
        for cat in tasks_root.iterdir():
            if not cat.is_dir():
                continue
            for child in sorted(cat.iterdir()):
                cm = child / 'CLAUDE.md'
                if not cm.exists():
                    continue
                n_total += 1
                if 'Lessons Learned' in cm.read_text(encoding='utf-8', errors='replace')[:50000]:
                    n_with_lessons += 1
    report['checks'].append({'check': 'lessons_learned_in_claude',
                              'count': f'{n_with_lessons}/{n_total}'})

    # 5. read_audit.log emitted for every task
    n_with_audit = 0
    if tasks_root.exists():
        for cat in tasks_root.iterdir():
            if not cat.is_dir():
                continue
            for child in sorted(cat.iterdir()):
                if (child / "data" / "read_audit.log").exists():
                    n_with_audit += 1
    report['checks'].append({'check': 'read_audit_log_present',
                              'count': f'{n_with_audit}/{n_total}'})

    # 6. forensic_audit.md mentions agent K
    n_with_k = 0
    n_with_audit_md = 0
    if tasks_root.exists():
        for cat in tasks_root.iterdir():
            if not cat.is_dir():
                continue
            for child in sorted(cat.iterdir()):
                fa = child / "forensic_audit.md"
                if not fa.exists():
                    continue
                n_with_audit_md += 1
                body = fa.read_text(encoding="utf-8", errors="replace")
                if "K_forbidden_path" in body or "Agent K" in body or "agent K" in body:
                    n_with_k += 1
    report['checks'].append({'check': 'forensic_md_has_agent_K',
                              'count': f'{n_with_k}/{n_with_audit_md}'})

    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
