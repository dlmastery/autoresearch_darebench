"""Scoreboard for DARE-bench — beat-rate + forensic PASS counts.

Adapted from `dsbench/framework/_status.py`. Categories replace dsbench's
``kind`` field; tasks are grouped by their ``category`` per
``registry/tasks.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rollup_path = ROOT / "registry" / "final_rollup.json"
    forensic_path = ROOT / "registry" / "forensic_summary.json"
    if not rollup_path.exists():
        print("[status] no registry/final_rollup.json yet — run framework/final_report.py first")
        return
    data = json.loads(rollup_path.read_text(encoding="utf-8"))
    forensic = (json.loads(forensic_path.read_text(encoding="utf-8"))
                if forensic_path.exists() else [])

    n_total = len(data)
    n_beat = sum(1 for r in data if r.get("beats_dare"))
    by_cat: dict[str, dict] = {}
    for r in data:
        c = r.get("category", "uncategorized")
        s = by_cat.setdefault(c, {"n": 0, "beat": 0})
        s["n"] += 1
        if r.get("beats_dare"):
            s["beat"] += 1

    n_forensic_pass = sum(1 for f in forensic if f.get("verdict") == "PASS")
    n_forensic_fail = sum(1 for f in forensic if f.get("verdict") == "FAIL")

    print(f"BEAT-DARE: total={n_beat}/{n_total}")
    for cat, s in sorted(by_cat.items()):
        print(f"  {cat}: {s['beat']}/{s['n']}")
    print(f"FORENSIC PASS: {n_forensic_pass}/{len(forensic)}")
    print(f"FORENSIC FAIL: {n_forensic_fail}")
    print()
    if n_forensic_fail:
        print("=== FORENSIC FAILS ===")
        for f in forensic:
            if f.get("verdict") == "FAIL":
                w = f.get("warnings", [])
                print(f"  {f.get('task', '?')[:55]:55s} {w}")


if __name__ == "__main__":
    main()
