"""Phase 7 Track 2 unit and artifact-verification tests for multi-case cohort pipeline."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_phase7_cohort import (
    BONES,
    GROUPS,
    METHODS,
    aggregate_cohort,
    descriptive_stats,
    render_cohort_report,
    resolve_case_report_path,
)
from scripts.run_phase7_cohort import (
    build_input_isolation_audit,
    compute_bone_precision,
    configure_case_metadata,
    resolve_case_paths,
)
from tests.conftest import requires_paths

COHORT_DIR = ROOT / 'data/output/phase7_cohort'
HELD_OUT_SET = {
    'gluteus_medius_left',
    'gluteus_medius_right',
    'gluteus_minimus_left',
    'gluteus_minimus_right',
}


def _sample_structures() -> list[dict]:
    muscles = [
        ('gluteus_minimus_left', 1),
        ('gluteus_minimus_right', 1),
        ('iliopsoas_left', 1),
        ('iliopsoas_right', 1),
        ('gluteus_medius_left', 2),
        ('gluteus_medius_right', 2),
        ('gluteus_maximus_left', 3),
        ('gluteus_maximus_right', 3),
    ]
    return [{'id': b, 'layer': 0, 'mesh': f'meshes/{b}.obj'} for b in BONES] + [
        {'id': m, 'layer': layer, 'mesh': f'meshes/{m}.obj'} for m, layer in muscles
    ]


def test_configure_case_metadata_isolates_weak_held_out(tmp_path: Path):
    source = {'structures': _sample_structures(), 'source_case_id': 's0614'}
    weak = configure_case_metadata(source, 's0004', tmp_path / 'anchors', 'weak', tmp_path / 'atlas')
    full = configure_case_metadata(source, 's0004', tmp_path / 'anchors', 'full', tmp_path / 'atlas')

    assert 'registration_observed' not in source['structures'][0]
    assert weak['case_id'] == 's0004'
    assert weak['supervision_mode'] == 'weak'
    assert full['supervision_mode'] == 'full'

    weak_obs = {e['id'] for e in weak['structures'] if e['registration_observed']}
    weak_eval_only = {e['id'] for e in weak['structures'] if not e['registration_observed']}
    assert weak_eval_only == HELD_OUT_SET
    assert weak_obs.isdisjoint(HELD_OUT_SET)
    assert len(weak_obs) == 11

    full_obs = {e['id'] for e in full['structures'] if e['registration_observed']}
    assert len(full_obs) == 15
    assert Path(weak['structures'][0]['mesh']).is_absolute()


def test_build_input_isolation_audit_rejects_leakage():
    all_ids = [e['id'] for e in _sample_structures()]
    weak_obs = [i for i in all_ids if i not in HELD_OUT_SET]

    audit = build_input_isolation_audit('s0006', 'weak', all_ids, weak_obs)
    assert audit['held_out_excluded_from_optimization'] is True
    assert set(audit['evaluation_only_mesh_ids']) == HELD_OUT_SET
    assert len(audit['registration_mesh_ids']) == 11

    with pytest.raises(AssertionError, match='input isolation violated'):
        build_input_isolation_audit('s0006', 'weak', all_ids, weak_obs + ['gluteus_medius_left'])

    audit_full = build_input_isolation_audit('s0006', 'full', all_ids, all_ids)
    assert audit_full['evaluation_only_mesh_ids'] == []
    assert len(audit_full['registration_mesh_ids']) == 15


def test_compute_bone_precision_honest_flags():
    structures = {b: {'layer': 0, 'overlap': {'dice': 0.96}} for b in BONES}
    structures['hip_right']['overlap']['dice'] = 0.87
    structures['gluteus_maximus_left'] = {'layer': 3, 'overlap': {'dice': 0.92}}

    bp = compute_bone_precision(structures, target=0.88)
    assert len(bp['per_structure_dsc']) == 7
    assert bp['macro_dsc'] == pytest.approx((6 * 0.96 + 0.87) / 7)
    assert bp['macro_target_met'] is True
    assert bp['all_bones_target_met'] is False
    assert bp['min_bone_id'] == 'hip_right'
    assert bp['min_bone_dsc'] == pytest.approx(0.87)


def test_descriptive_stats_and_cohort_aggregation():
    st = descriptive_stats([0.80, 0.90, 0.95])
    assert st['n'] == 3
    assert st['mean'] == pytest.approx((0.80 + 0.90 + 0.95) / 3)
    assert st['sd'] == pytest.approx(float(np.std([0.80, 0.90, 0.95], ddof=1)))
    assert st['median'] == pytest.approx(0.90)
    assert st['q25'] == pytest.approx(0.85)
    assert st['q75'] == pytest.approx(0.925)
    assert st['iqr'] == pytest.approx(0.075)

    def _mock(cid: str, shift: float) -> dict:
        def _grp(base: float) -> dict:
            return {
                g: {
                    'dice': base + idx * 0.01 + shift,
                    'jaccard': base - 0.05 + idx * 0.01 + shift,
                    'hd95_mm': 12.0 - base * 6.0 - shift * 10.0,
                    'anchor_rmse_mm': None if g == 'bones' else 0.02,
                    'estimated_folding_rate': None if g == 'bones' else 0.0,
                }
                for idx, g in enumerate(GROUPS)
            }

        bones = {b: 0.91 + shift for b in BONES}
        if cid == 's0001':
            bones['hip_right'] = 0.87
        all_ids = [e['id'] for e in _sample_structures()]
        weak_obs = [i for i in all_ids if i not in HELD_OUT_SET]
        return {
            'case_id': cid,
            'source_case_id': 's0614',
            'ct_shape': [100, 100, 100],
            'anatomy_groups': {'Before (Unregistered)': _grp(0.04)},
            'synthesis_comparison': {
                'tps': {'groups': _grp(0.75)},
                'weak': {
                    'groups': _grp(0.80),
                    'experiment': {
                        'registration_mesh_ids': weak_obs,
                        'evaluation_only_mesh_ids': sorted(HELD_OUT_SET),
                    },
                    'surface_pair_audit': {
                        'protected_belly_triangle_contacts': 0,
                        'attachment_transition_triangle_contacts': 5,
                    },
                },
                'full': {
                    'groups': _grp(0.90),
                    'experiment': {'registration_mesh_ids': all_ids, 'evaluation_only_mesh_ids': []},
                    'surface_pair_audit': {
                        'protected_belly_triangle_contacts': 0,
                        'attachment_transition_triangle_contacts': 4,
                    },
                },
            },
            'bone_precision': {
                'per_structure_dsc': bones,
                'macro_dsc': sum(bones.values()) / len(bones),
                'target': 0.88,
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
        {'s0001': _mock('s0001', 0.0), 's0004': _mock('s0004', 0.01), 's0006': _mock('s0006', 0.02)}
    )
    assert summary['n_cases'] == 3
    assert summary['inferential_statistics'] is False
    assert summary['all_scientific_invariants_met'] is True
    assert summary['cohort_bones']['cases_all_bones_target_met'] == ['s0004', 's0006']
    md = render_cohort_report(summary)
    assert 's0001' in md and 's0004' in md and 's0006' in md
    assert 'all_bones_target_met' in md


def test_resolve_case_paths_and_report_preference(tmp_path: Path):
    # Without real_case_01 provenance, s0001 resolves to standard paths
    raw_default, anchors_default, bone_fit_default = resolve_case_paths('s0001', tmp_path)
    assert raw_default == tmp_path / 'data/raw_patient/s0001'
    assert anchors_default == tmp_path / 'data/output/s0001_anchors'
    assert bone_fit_default is None

    # With real_case_01 provenance and phase7_bone_fit report, s0001 resolves to real aliases
    prov = tmp_path / 'data/raw_patient/real_case_01/sample_provenance.json'
    prov.parent.mkdir(parents=True)
    prov.write_text('{}')
    bone_fit_report = tmp_path / 'data/output/phase7_bone_fit/bone_fit_report.json'
    bone_fit_report.parent.mkdir(parents=True)
    bone_fit_report.write_text('{}')

    raw_s0001, anchors_s0001, bone_fit_s0001 = resolve_case_paths('s0001', tmp_path)
    assert raw_s0001 == tmp_path / 'data/raw_patient/real_case_01'
    assert anchors_s0001 == tmp_path / 'data/output/real_case_01_anchors'
    assert bone_fit_s0001 == tmp_path / 'data/output/phase7_bone_fit'

    raw_s0004, anchors_s0004, bone_fit_s0004 = resolve_case_paths('s0004', tmp_path)
    assert raw_s0004 == tmp_path / 'data/raw_patient/s0004'
    assert anchors_s0004 == tmp_path / 'data/output/s0004_anchors'
    assert bone_fit_s0004 is None

    cohort_dir = tmp_path / 'phase7_cohort'
    fallback = tmp_path / 'phase6_logs' / 'real_benchmark_metrics.json'
    fallback.parent.mkdir(parents=True)
    fallback.write_text('{}')
    # Falls back to phase6_logs when phase7_cohort/s0001 is absent
    assert resolve_case_report_path('s0001', cohort_dir, fallback) == fallback
    # Prefers phase7_cohort/s0001 when present
    refreshed = cohort_dir / 's0001' / 'real_benchmark_metrics.json'
    refreshed.parent.mkdir(parents=True)
    refreshed.write_text('{}')
    assert resolve_case_report_path('s0001', cohort_dir, fallback) == refreshed


@requires_paths(
    'data/output/phase7_cohort/cohort_metrics.json',
    'data/raw_patient/real_case_01/ct.nii.gz',
    'data/raw_patient/s0004/ct.nii.gz',
    'data/raw_patient/s0006/ct.nii.gz',
    hint='python scripts/run_phase7_cohort.py && python scripts/analyze_phase7_cohort.py',
)
def test_phase7_cohort_case_outputs_and_invariants():
    cases_to_check = ['s0004', 's0006']
    if (COHORT_DIR / 's0001' / 'real_benchmark_metrics.json').exists():
        cases_to_check = ['s0001', 's0004', 's0006']

    for case_id in cases_to_check:
        case_dir = COHORT_DIR / case_id
        report_path = case_dir / 'real_benchmark_metrics.json'
        assert report_path.exists(), f'Missing {report_path}'
        report = json.loads(report_path.read_text())

        # Weak mode input isolation audit
        weak_audit = json.loads((case_dir / 'weak' / 'input_isolation_audit.json').read_text())
        assert weak_audit['mode'] == 'weak'
        assert weak_audit['held_out_excluded_from_optimization'] is True
        assert set(weak_audit['evaluation_only_mesh_ids']) == HELD_OUT_SET
        assert set(weak_audit['registration_mesh_ids']).isdisjoint(HELD_OUT_SET)

        # Native CT grid, affine error == 0.0, complete 15+1 labels, and ZIP packages
        raw_dir, _, _ = resolve_case_paths(case_id, ROOT)
        ct = nib.load(raw_dir / 'ct.nii.gz')
        hashes = []
        for mode in ('tps', 'weak', 'full'):
            mode_dir = case_dir / mode
            nifti_path = mode_dir / f'{case_id}_layered_muscles.nii.gz'
            labels_img = nib.load(nifti_path)
            assert labels_img.shape == ct.shape
            assert float(np.max(np.abs(labels_img.affine - ct.affine))) == 0.0
            data = np.asarray(labels_img.dataobj)
            assert np.array_equal(np.unique(data), np.arange(16))
            hashes.append(json.loads((mode_dir / 'label_map.json').read_text())['labels_sha256'])

            zip_path = mode_dir / 'synthesis_package.zip'
            assert zip_path.exists()
            with zipfile.ZipFile(zip_path) as zf:
                assert set(zf.namelist()) == {
                    f'{case_id}_layered.glb',
                    f'{case_id}_layered_muscles.nii.gz',
                    'label_map.json',
                    'benchmark_metrics.json',
                }
        assert len(set(hashes)) == 3

        # Recompute per-bone DSC directly from resolved native labels
        mapping = json.loads((case_dir / 'tps' / 'label_map.json').read_text())
        tps_labels = np.asarray(nib.load(case_dir / 'tps' / f'{case_id}_layered_muscles.nii.gz').dataobj)
        for entry in mapping['structures']:
            if entry['layer'] != 0:
                continue
            truth = np.asarray(
                nib.load(raw_dir / 'segmentations' / f"{entry['id']}.nii.gz").dataobj
            ) > 0
            pred = tps_labels == entry['label']
            dsc = 2.0 * np.count_nonzero(truth & pred) / (truth.sum() + pred.sum())
            assert dsc == pytest.approx(report['bone_precision']['per_structure_dsc'][entry['id']])

        # Topology integrity invariant and honest feasibility target reporting
        assert report['acceptance']['topology_exact'] is True
        az = report['stages']['Stage 2 (Ours)']['attachment_zones']
        assert report['acceptance']['belly_penetration_zero'] == (az['belly_any_penetration_ratio'] == 0.0)
        for mode in ('weak', 'full'):
            tri_contacts = report['synthesis_comparison'][mode]['surface_pair_audit']['protected_belly_triangle_contacts']
            assert isinstance(tri_contacts, int) and tri_contacts >= 0
        assert report['acceptance']['no_protected_belly_triangle_contacts'] == (
            report['synthesis_comparison']['weak']['surface_pair_audit']['protected_belly_triangle_contacts'] == 0
        )


@requires_paths(
    'data/output/phase7_cohort/cohort_metrics.json',
    'data/output/phase7_cohort/cohort_report.md',
    hint='python scripts/run_phase7_cohort.py && python scripts/analyze_phase7_cohort.py',
)
def test_phase7_cohort_metrics_and_report_consistency():
    metrics_file = COHORT_DIR / 'cohort_metrics.json'
    report_file = COHORT_DIR / 'cohort_report.md'

    assert report_file.exists()
    cohort = json.loads(metrics_file.read_text())
    assert cohort['cases'] == ['s0001', 's0004', 's0006']
    assert cohort['n_cases'] == 3
    assert cohort['inferential_statistics'] is False
    assert cohort['all_integrity_invariants_met'] is True
    if (COHORT_DIR / 's0001' / 'real_benchmark_metrics.json').exists():
        assert cohort['cohort_bones']['cases_all_bones_target_met'] == ['s0001', 's0004', 's0006']
    expected_belly_pass = all(
        c['invariants']['belly_penetration_zero']
        and c['invariants']['weak_protected_belly_triangle_contacts'] == 0
        and c['invariants']['full_protected_belly_triangle_contacts'] == 0
        for c in cohort['per_case'].values()
    )
    assert cohort['all_belly_clearance_targets_met'] == expected_belly_pass
    assert cohort['all_scientific_invariants_met'] == (
        cohort['all_integrity_invariants_met'] and expected_belly_pass
    )

    # Independently verify cohort mean/SD/median/IQR arithmetic
    for method in METHODS:
        for group in GROUPS:
            for metric in ('dice', 'hd95_mm'):
                vals = [cohort['per_case'][c]['methods'][method][group][metric] for c in cohort['cases']]
                expected = descriptive_stats(vals)
                actual = cohort['cohort_groups'][method][group][metric]
                for key in ('mean', 'sd', 'median', 'q25', 'q75', 'iqr', 'min', 'max'):
                    if expected[key] is None:
                        assert actual[key] is None
                    else:
                        assert actual[key] == pytest.approx(expected[key])

    for bone in BONES:
        vals = [cohort['per_case'][c]['bone_precision']['per_structure_dsc'][bone] for c in cohort['cases']]
        expected = descriptive_stats(vals)
        actual = cohort['cohort_bones']['per_structure_dsc'][bone]
        for key in ('mean', 'sd', 'median', 'q25', 'q75', 'iqr'):
            assert actual[key] == pytest.approx(expected[key])

    md = report_file.read_text()
    for token in ('s0001', 's0004', 's0006', 'Local TPS', 'Weak', 'Full', 'all_bones_target_met'):
        assert token in md
