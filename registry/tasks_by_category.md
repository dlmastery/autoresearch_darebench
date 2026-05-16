# tasks_by_category — counts per category

Total task entries: **324**  (162 source folders × 2 question variants = 324)

## By category (folder suffix → category)

| Category | Folders | Tasks (×2 variants) |
|---|---:|---:|
| classification | 68 | 136 |
| regression | 42 | 84 |
| time_series | 52 | 104 |

## By variant tag (paper section 'Task Types')

| Category | Variant tag | Count |
|---|---|---:|
| classification | Classification-IF | 68 |
| classification | Classification-MM | 68 |
| regression | Regression-IF | 42 |
| regression | Regression-MM | 42 |
| time_series | TimeSeries-CF | 52 |
| time_series | TimeSeries-XF | 52 |

Variant nomenclature (from DARE-Bench paper, ICLR 2026):
- classification: v1 = IF (Instruction Following, exact-match), v2 = MM (ML Modeling, macro-F1)
- regression:     v1 = IF (Instruction Following, all-close), v2 = MM (ML Modeling, clipped-R²)
- time_series:    v1 = XF (eXogenous Features, clipped-R²), v2 = CF (Canonical Forecasting, clipped-R²)

Per-task input files and forbidden surfaces are in `tasks.json`.
