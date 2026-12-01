"""Phase 7 Track 2: multi-case cohort aggregation and descriptive report.

Aggregates per-case Phase 6/7 benchmark outputs for s0001 (existing Phase 6 log),
s0004, and s0006 into:
  - data/output/phase7_cohort/cohort_metrics.json
  - data/output/phase7_cohort/cohort_report.md

Reports per-case values plus cohort descriptive statistics (mean, sample SD [ddof=1],
median, Q25, Q75, IQR, min, max) across Before / Local TPS / Weak / Full for bones
and all four muscle groups, along with per-bone DSC breakdown and scientific invariant
audits. Strictly descriptive (N=3 clinical cases from one reference atlas s0614; no
population significance tests or p-values).

CLI:
  .venv/bin/python scripts/analyze_phase7_cohort.py
  .venv/bin/python scripts/analyze_phase7_cohort.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COHORT_DIR = ROOT / 'data/output/phase7_cohort'
DEFAULT_S0001_METRICS = ROOT / 'data/output/phase6_logs/real_benchmark_metrics.json'

GROUPS = ['bones', 'gluteus_maximus', 'gluteus_medius', 'gluteus_minimus', 'iliopsoas']
METHODS = ['Before', 'Local TPS', 'Weak', 'Full']
BONES = [
    'femur_left',
    'femur_right',
    'hip_left',
    'hip_right',
    'sacrum',
    'vertebrae_L4',
    'vertebrae_L5',
]
HELD_OUT_PREFIXES = ('gluteus_medius', 'gluteus_minimus')


def descriptive_stats(values: list[float | None]) -> dict:
    """Compute descriptive cohort statistics (mean, sample SD ddof=1, median, IQR).

    Handles optional None entries (e.g. undefined HD95 when an unregistered baseline
    atlas sits outside the target CT FOV) honestly without imputation.
    """
    valid = [float(v) for v in values if v is not None]
    missing = len(values) - len(valid)
    if not valid:
        return {
            'n': 0,
            'missing': missing,
            'mean': None,
            'sd': None,
            'median': None,
            'q25': None,
            'q75': None,
            'iqr': None,
            'min': None,
            'max': None,
        }
    arr = np.asarray(valid, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f'descriptive_stats requires finite values, got {values}')
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    sd = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    out = {
        'n': int(arr.size),
        'mean': float(np.mean(arr)),
        'sd': sd,
        'median': float(median),
        'q25': float(q25),
        'q75': float(q75),
        'iqr': float(q75 - q25),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
    }
    if missing:
        out['missing'] = missing
    return out


def extract_case_summary(case_id: str, report: dict) -> dict:
    """Extract standardized per-case metrics and invariant audits from a benchmark report."""
    before = report['anatomy_groups']['Before (Unregistered)']
    comp = report['synthesis_comparison']
    methods = {
        'Before': before,
        'Local TPS': comp['tps']['groups'],
        'Weak': comp['weak']['groups'],
        'Full': comp['full']['groups'],
    }

    bone_prec = report['bone_precision']
    per_bone = {b: float(bone_prec['per_structure_dsc'][b]) for b in BONES}
    macro_dsc = float(bone_prec['macro_dsc'])
    target = float(bone_prec.get('target', 0.88))
    min_bone_id = min(per_bone, key=per_bone.get)

    weak_exp = comp['weak']['experiment']
    weak_reg = weak_exp['registration_mesh_ids']
    weak_eval_only = weak_exp['evaluation_only_mesh_ids']
    weak_isolated = (
        not any(n.startswith(HELD_OUT_PREFIXES) for n in weak_reg)
        and len(weak_eval_only) == 4
        and all(n.startswith(HELD_OUT_PREFIXES) for n in weak_eval_only)
    )

    final_val = report.get('final_output_validation', {})
    affine_err = float(final_val.get('affine_max_abs_error', -1.0))
    labels_present = final_val.get('labels', [])

    weak_audit = comp['weak']['surface_pair_audit']
    full_audit = comp['full']['surface_pair_audit']
    acceptance = report.get('acceptance', {})

    invariants = {
        'weak_held_out_isolated': bool(weak_isolated),
        'weak_evaluation_only_count': len(weak_eval_only),
        'affine_max_abs_error_mm': affine_err,
        'affine_exact_zero': affine_err == 0.0,
        'complete_label_set': list(labels_present) == list(range(16)),
        'topology_exact': bool(acceptance.get('topology_exact', False)),
        'belly_penetration_zero': bool(acceptance.get('belly_penetration_zero', False)),
        'weak_protected_belly_triangle_contacts': int(weak_audit['protected_belly_triangle_contacts']),
        'weak_attachment_transition_triangle_contacts': int(
            weak_audit['attachment_transition_triangle_contacts']
        ),
        'full_protected_belly_triangle_contacts': int(full_audit['protected_belly_triangle_contacts']),
        'full_attachment_transition_triangle_contacts': int(
            full_audit['attachment_transition_triangle_contacts']
        ),
        'all_anchor_rmse_below_1mm': bool(acceptance.get('all_anchor_rmse_below_1mm', False)),
        'no_abnormal_final_volume_collapse': bool(
            acceptance.get('no_abnormal_final_volume_collapse', False)
        ),
    }

    return {
        'case_id': case_id,
        'source_atlas': report.get('source_case_id', 's0614'),
        'ct_shape': report.get('ct_shape'),
        'methods': {
            m: {
                g: {
                    'dice': float(methods[m][g]['dice']),
                    'jaccard': float(methods[m][g]['jaccard']),
                    'hd95_mm': (
                        float(methods[m][g]['hd95_mm'])
                        if methods[m][g].get('hd95_mm') is not None
                        else None
                    ),
                    'anchor_rmse_mm': (
                        float(methods[m][g]['anchor_rmse_mm'])
                        if methods[m][g].get('anchor_rmse_mm') is not None
                        else None
                    ),
                    'estimated_folding_rate': (
                        float(methods[m][g]['estimated_folding_rate'])
                        if methods[m][g].get('estimated_folding_rate') is not None
                        else None
                    ),
                }
                for g in GROUPS
            }
            for m in METHODS
        },
        'bone_precision': {
            'per_structure_dsc': per_bone,
            'macro_dsc': macro_dsc,
            'target': target,
            'macro_target_met': macro_dsc >= target,
            'all_bones_target_met': min(per_bone.values()) >= target,
            'min_bone_id': min_bone_id,
            'min_bone_dsc': per_bone[min_bone_id],
        },
        'invariants': invariants,
    }


def aggregate_cohort(case_reports: dict[str, dict]) -> dict:
    """Aggregate per-case reports into a structured multi-case cohort summary."""
    case_ids = list(case_reports.keys())
    per_case = {cid: extract_case_summary(cid, case_reports[cid]) for cid in case_ids}

    cohort_groups: dict[str, dict[str, dict[str, dict]]] = {}
    for method in METHODS:
        cohort_groups[method] = {}
        for group in GROUPS:
            cohort_groups[method][group] = {}
            for metric in ('dice', 'jaccard', 'hd95_mm'):
                vals = [per_case[cid]['methods'][method][group][metric] for cid in case_ids]
                cohort_groups[method][group][metric] = descriptive_stats(vals)

    cohort_bones = {
        bone: descriptive_stats([per_case[cid]['bone_precision']['per_structure_dsc'][bone] for cid in case_ids])
        for bone in BONES
    }
    cohort_bone_macro = descriptive_stats([per_case[cid]['bone_precision']['macro_dsc'] for cid in case_ids])

    paired_deltas: dict[str, dict[str, dict[str, dict]]] = {}
    for label, lhs, rhs in (
        ('Local TPS minus Before', 'Local TPS', 'Before'),
        ('Weak minus Local TPS', 'Weak', 'Local TPS'),
        ('Full minus Weak', 'Full', 'Weak'),
        ('Full minus Local TPS', 'Full', 'Local TPS'),
    ):
        paired_deltas[label] = {}
        for group in GROUPS:
            paired_deltas[label][group] = {}
            for metric in ('dice', 'hd95_mm'):
                diffs = [
                    (
                        per_case[cid]['methods'][lhs][group][metric]
                        - per_case[cid]['methods'][rhs][group][metric]
                    )
                    if (
                        per_case[cid]['methods'][lhs][group][metric] is not None
                        and per_case[cid]['methods'][rhs][group][metric] is not None
                    )
                    else None
                    for cid in case_ids
                ]
                paired_deltas[label][group][metric] = descriptive_stats(diffs)

    all_integrity_invariants_pass = all(
        c['invariants']['weak_held_out_isolated']
        and c['invariants']['affine_exact_zero']
        and c['invariants']['complete_label_set']
        and c['invariants']['topology_exact']
        for c in per_case.values()
    )
    all_belly_clearance_pass = all(
        c['invariants']['belly_penetration_zero']
        and c['invariants']['weak_protected_belly_triangle_contacts'] == 0
        and c['invariants']['full_protected_belly_triangle_contacts'] == 0
        for c in per_case.values()
    )

    return {
        'phase': 7,
        'reference_atlas': 's0614',
        'cases': case_ids,
        'n_cases': len(case_ids),
        'sd_convention': 'sample standard deviation (ddof=1)',
        'inferential_statistics': False,
        'all_integrity_invariants_met': all_integrity_invariants_pass,
        'all_belly_clearance_targets_met': all_belly_clearance_pass,
        'all_scientific_invariants_met': all_integrity_invariants_pass and all_belly_clearance_pass,
        'per_case': per_case,
        'cohort_groups': cohort_groups,
        'cohort_bones': {
            'per_structure_dsc': cohort_bones,
            'macro_dsc': cohort_bone_macro,
            'target': 0.88,
            'cases_macro_target_met': [
                cid for cid in case_ids if per_case[cid]['bone_precision']['macro_target_met']
            ],
            'cases_all_bones_target_met': [
                cid for cid in case_ids if per_case[cid]['bone_precision']['all_bones_target_met']
            ],
        },
        'paired_differences': paired_deltas,
        'limitations': [
            f'Small clinical feasibility cohort (N={len(case_ids)} target cases from one fixed reference atlas s0614); descriptive statistics only, no population p-values or 95% confidence intervals.',
            'Weak mode withholds bilateral gluteus medius and gluteus minimus during optimization; full mode observes all 15 structures as an upper-bound comparator.',
            'Candidate attachment anchors are geometric bone-proximity proxies, not independently annotated anatomical entheses.',
            'Residual attachment/transition triangle contacts and any per-bone DSC < 0.88 are reported transparently without suppression.',
            'All endpoint mesh F/UV arrays are unchanged; continuous-time volumetric injectivity is not proven.',
        ],
    }


def _fmt_mean_sd(stat: dict, digits: int = 4) -> str:
    if stat['mean'] is None:
        return '—'
    suffix = f" (n={stat['n']})" if stat.get('missing') else ''
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}{suffix}"


def _fmt_med_iqr(stat: dict, digits: int = 4) -> str:
    if stat['median'] is None:
        return '—'
    return f"{stat['median']:.{digits}f} [{stat['iqr']:.{digits}f}]"


def render_cohort_report(summary: dict) -> str:
    """Render a concise, honest markdown cohort report from cohort_metrics."""
    case_ids = summary['cases']
    lines = [
        '# Phase 7 Multi-Case Clinical Cohort Benchmark Report',
        '',
        f"- **Reference atlas**: `{summary['reference_atlas']}` (TotalSegmentator real CT)",
        f"- **Target clinical cohort (N={summary['n_cases']})**: {', '.join(f'`{c}`' for c in case_ids)}",
        '- **Statistics**: Descriptive only (Mean ± Sample SD [ddof=1], Median [IQR]); no population significance tests or p-values.',
        '- **Supervision protocol**: Weak mode withholds bilateral `gluteus_medius` and `gluteus_minimus` during optimization; Full mode observes all 15 structures.',
        '',
        '## 1. Cohort Native-Grid DSC Summary (Mean ± SD / Median [IQR])',
        '',
        '| Group | Before DSC | Local TPS DSC | Weak DSC | Full DSC |',
        '|---|---:|---:|---:|---:|',
    ]
    for g in GROUPS:
        cells = []
        for m in METHODS:
            st = summary['cohort_groups'][m][g]['dice']
            cells.append(f"{_fmt_mean_sd(st)} / {_fmt_med_iqr(st)}")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")

    lines += [
        '',
        '## 2. Cohort Native-Grid HD95 (mm) Summary (Mean ± SD / Median [IQR])',
        '',
        '| Group | Before HD95 (mm) | Local TPS HD95 (mm) | Weak HD95 (mm) | Full HD95 (mm) |',
        '|---|---:|---:|---:|---:|',
    ]
    for g in GROUPS:
        cells = []
        for m in METHODS:
            st = summary['cohort_groups'][m][g]['hd95_mm']
            cells.append(f"{_fmt_mean_sd(st, 2)} / {_fmt_med_iqr(st, 2)}")
        lines.append(f"| {g} | " + " | ".join(cells) + " |")

    lines += [
        '',
        '## 3. Per-Case Native-Grid DSC Breakdown',
        '',
        '| Case | Group | Before DSC | Local TPS DSC | Weak DSC | Full DSC | Weak HD95 (mm) | Full HD95 (mm) |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for cid in case_ids:
        pc = summary['per_case'][cid]['methods']
        for g in GROUPS:
            lines.append(
                f"| {cid} | {g} | {pc['Before'][g]['dice']:.4f} | {pc['Local TPS'][g]['dice']:.4f} | "
                f"{pc['Weak'][g]['dice']:.4f} | {pc['Full'][g]['dice']:.4f} | "
                f"{pc['Weak'][g]['hd95_mm']:.2f} | {pc['Full'][g]['hd95_mm']:.2f} |"
            )

    lines += [
        '',
        '## 4. Per-Bone Native-Grid DSC Breakdown (Target >= 0.88)',
        '',
        '| Bone | ' + ' | '.join(case_ids) + ' | Cohort Mean ± SD | Cohort Median [IQR] |',
        '|---|' + '---:|' * len(case_ids) + '---:|---:|',
    ]
    for b in BONES:
        vals = [f"{summary['per_case'][cid]['bone_precision']['per_structure_dsc'][b]:.4f}" for cid in case_ids]
        st = summary['cohort_bones']['per_structure_dsc'][b]
        lines.append(f"| {b} | " + " | ".join(vals) + f" | {_fmt_mean_sd(st)} | {_fmt_med_iqr(st)} |")
    macro_vals = [f"{summary['per_case'][cid]['bone_precision']['macro_dsc']:.4f}" for cid in case_ids]
    macro_st = summary['cohort_bones']['macro_dsc']
    lines.append(
        f"| **Macro (7 bones)** | " + " | ".join(f"**{v}**" for v in macro_vals)
        + f" | **{_fmt_mean_sd(macro_st)}** | **{_fmt_med_iqr(macro_st)}** |"
    )
    all_met_vals = [str(summary['per_case'][cid]['bone_precision']['all_bones_target_met']) for cid in case_ids]
    lines.append(
        "| **all_bones_target_met** | " + " | ".join(all_met_vals) + " | — | — |"
    )

    lines += [
        '',
        '## 5. Scientific Invariants & Feasibility Audit',
        '',
        '| Case | Weak Isolated | Affine Err (mm) | 15 Labels | Topology Exact | Belly Pen = 0 | Weak Belly / Trans Contacts | Full Belly / Trans Contacts |',
        '|---|---|---|---|---|---|---:|---:|',
    ]
    for cid in case_ids:
        inv = summary['per_case'][cid]['invariants']
        lines.append(
            f"| {cid} | {inv['weak_held_out_isolated']} | {inv['affine_max_abs_error_mm']:.6f} | "
            f"{inv['complete_label_set']} | {inv['topology_exact']} | {inv['belly_penetration_zero']} | "
            f"{inv['weak_protected_belly_triangle_contacts']} / {inv['weak_attachment_transition_triangle_contacts']} | "
            f"{inv['full_protected_belly_triangle_contacts']} / {inv['full_attachment_transition_triangle_contacts']} |"
        )

    lines += ['', '## 6. Honest Findings & Limitations', '']
    for cid in case_ids:
        bp = summary['per_case'][cid]['bone_precision']
        inv = summary['per_case'][cid]['invariants']
        below = [f"{b} ({v:.4f})" for b, v in bp['per_structure_dsc'].items() if v < bp['target']]
        if below:
            lines.append(f"- `{cid}`: per-bone 0.88 target unmet on: {', '.join(below)} (macro DSC {bp['macro_dsc']:.4f}).")
        else:
            lines.append(f"- `{cid}`: all 7 bones meet >= 0.88 target (macro DSC {bp['macro_dsc']:.4f}).")
        if not inv['belly_penetration_zero'] or inv['weak_protected_belly_triangle_contacts'] > 0 or inv['full_protected_belly_triangle_contacts'] > 0:
            lines.append(
                f"- `{cid}`: residual protected belly clearance target unmet "
                f"(belly_penetration_zero={inv['belly_penetration_zero']}, "
                f"weak protected belly triangle contacts={inv['weak_protected_belly_triangle_contacts']}, "
                f"full protected belly triangle contacts={inv['full_protected_belly_triangle_contacts']})."
            )
    for group in ('gluteus_medius', 'gluteus_minimus'):
        delta = summary['paired_differences']['Weak minus Local TPS'][group]['dice']
        lines.append(
            f"- Held-out `{group}` Weak minus Local TPS DSC: mean {delta['mean']:+.4f} ± {delta['sd']:.4f}, "
            f"median {delta['median']:+.4f} [IQR {delta['iqr']:.4f}]."
        )
    for lim in summary['limitations']:
        lines.append(f'- {lim}')
    return '\n'.join(lines) + '\n'


def resolve_case_report_path(
    case_id: str,
    cohort_dir: Path = DEFAULT_COHORT_DIR,
    s0001_fallback: Path = DEFAULT_S0001_METRICS,
) -> Path:
    """Prefer `<cohort_dir>/<case_id>/real_benchmark_metrics.json`; fallback for `s0001`."""
    cohort_path = Path(cohort_dir) / case_id / 'real_benchmark_metrics.json'
    if cohort_path.exists():
        return cohort_path
    if case_id == 's0001':
        return Path(s0001_fallback)
    return cohort_path


def analyze(
    cases: list[str] | None = None,
    cohort_dir: Path = DEFAULT_COHORT_DIR,
    s0001_metrics: Path = DEFAULT_S0001_METRICS,
) -> dict:
    """Load per-case reports, aggregate cohort metrics, and write JSON + Markdown outputs."""
    cases = cases or ['s0001', 's0004', 's0006']
    cohort_dir = Path(cohort_dir)
    s0001_metrics = Path(s0001_metrics)

    reports: dict[str, dict] = {}
    for cid in cases:
        path = resolve_case_report_path(cid, cohort_dir=cohort_dir, s0001_fallback=s0001_metrics)
        if not path.exists():
            raise FileNotFoundError(f'Missing benchmark report for {cid}: {path}')
        reports[cid] = json.loads(path.read_text())

    summary = aggregate_cohort(reports)
    cohort_dir.mkdir(parents=True, exist_ok=True)
    (cohort_dir / 'cohort_metrics.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    )
    (cohort_dir / 'cohort_report.md').write_text(render_cohort_report(summary))
    print(
        json.dumps(
            {
                'stage': 'phase7_cohort_analysis_complete',
                'cases': summary['cases'],
                'all_scientific_invariants_met': summary['all_scientific_invariants_met'],
                'cohort_metrics': str(cohort_dir / 'cohort_metrics.json'),
                'cohort_report': str(cohort_dir / 'cohort_report.md'),
            }
        ),
        flush=True,
    )
    return summary


def self_test() -> None:
    """Verify descriptive statistics arithmetic and cohort aggregation on synthetic fixtures."""
    st = descriptive_stats([1.0, 2.0, 3.0])
    assert st['mean'] == 2.0
    assert abs(st['sd'] - 1.0) < 1e-12
    assert st['median'] == 2.0
    assert st['q25'] == 1.5 and st['q75'] == 2.5 and st['iqr'] == 1.0

    def _mock_report(cid: str, offset: float) -> dict:
        def _grp(base: float) -> dict:
            return {
                g: {
                    'dice': min(0.99, base + i * 0.01 + offset),
                    'jaccard': min(0.98, base - 0.05 + i * 0.01 + offset),
                    'hd95_mm': max(0.5, 10.0 - base * 5.0 - offset * 10.0),
                    'anchor_rmse_mm': None if g == 'bones' else 0.05,
                    'estimated_folding_rate': None if g == 'bones' else 0.0,
                }
                for i, g in enumerate(GROUPS)
            }

        bones = {b: 0.90 + offset for b in BONES}
        if cid == 's0001':
            bones['hip_right'] = 0.87
        macro = sum(bones.values()) / len(bones)
        return {
            'case_id': cid,
            'source_case_id': 's0614',
            'ct_shape': [100, 100, 100],
            'anatomy_groups': {'Before (Unregistered)': _grp(0.05)},
            'synthesis_comparison': {
                'tps': {'groups': _grp(0.75)},
                'weak': {
                    'groups': _grp(0.80),
                    'experiment': {
                        'registration_mesh_ids': BONES
                        + ['gluteus_maximus_left', 'gluteus_maximus_right', 'iliopsoas_left', 'iliopsoas_right'],
                        'evaluation_only_mesh_ids': [
                            'gluteus_medius_left',
                            'gluteus_medius_right',
                            'gluteus_minimus_left',
                            'gluteus_minimus_right',
                        ],
                    },
                    'surface_pair_audit': {
                        'protected_belly_triangle_contacts': 0,
                        'attachment_transition_triangle_contacts': 12,
                    },
                },
                'full': {
                    'groups': _grp(0.90),
                    'experiment': {
                        'registration_mesh_ids': BONES
                        + [
                            'gluteus_maximus_left',
                            'gluteus_maximus_right',
                            'gluteus_medius_left',
                            'gluteus_medius_right',
                            'gluteus_minimus_left',
                            'gluteus_minimus_right',
                            'iliopsoas_left',
                            'iliopsoas_right',
                        ],
                        'evaluation_only_mesh_ids': [],
                    },
                    'surface_pair_audit': {
                        'protected_belly_triangle_contacts': 0,
                        'attachment_transition_triangle_contacts': 10,
                    },
                },
            },
            'bone_precision': {
                'per_structure_dsc': bones,
                'macro_dsc': macro,
                'target': 0.88,
                'macro_target_met': macro >= 0.88,
                'all_bones_target_met': min(bones.values()) >= 0.88,
            },
            'final_output_validation': {'affine_max_abs_error': 0.0, 'labels': list(range(16))},
            'acceptance': {
                'topology_exact': True,
                'belly_penetration_zero': True,
                'all_anchor_rmse_below_1mm': True,
                'no_abnormal_final_volume_collapse': True,
            },
        }

    summary = aggregate_cohort(
        {'s0001': _mock_report('s0001', 0.0), 's0004': _mock_report('s0004', 0.02), 's0006': _mock_report('s0006', 0.04)}
    )
    assert summary['n_cases'] == 3
    assert summary['all_scientific_invariants_met'] is True
    assert summary['cohort_bones']['cases_all_bones_target_met'] == ['s0004', 's0006']
    md = render_cohort_report(summary)
    assert 'Phase 7 Multi-Case Clinical Cohort Benchmark Report' in md
    assert 's0001' in md and 's0004' in md and 's0006' in md
    print(json.dumps({'self_test': 'passed', 'n_cases': 3, 'invariants': True}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['s0001', 's0004', 's0006'])
    parser.add_argument('--cohort-dir', default=str(DEFAULT_COHORT_DIR))
    parser.add_argument('--s0001-metrics', default=str(DEFAULT_S0001_METRICS))
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    analyze(cases=args.cases, cohort_dir=Path(args.cohort_dir), s0001_metrics=Path(args.s0001_metrics))


if __name__ == '__main__':
    main()
