"""Unit and artifact tests for Phase 9 Track 2 (N>=6 Phase 8 cohort expansion)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_phase7_cohort import BONES, GROUPS
from scripts.fetch_real_patient import STRUCTURES
from scripts.run_phase8_cohort import (
    PROTECTED_CASE_IDS,
    aggregate_phase8_cohort,
    normalize_nifti_units_bytes,
    prescreen_masks_from_dir,
    render_phase8_cohort_report,
    run_cohort_cases,
)
from tests.conftest import requires_paths

COHORT_DIR = ROOT / 'data/output/phase8_cohort'
COHORT_METRICS = COHORT_DIR / 'cohort_metrics.json'
COHORT_REPORT = COHORT_DIR / 'cohort_report.md'
SELECTION_NOTES = COHORT_DIR / 'selection_notes.json'


def _write_synthetic_masks(base_dir: Path, hip_right_x0: int = 140, empty_name: str | None = None) -> None:
    seg = base_dir / 'segmentations'
    seg.mkdir(parents=True, exist_ok=True)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    for name in STRUCTURES:
        arr = np.zeros((160, 40, 40), dtype=np.uint8)
        if name == empty_name:
            pass
        elif name == 'hip_left':
            arr[10:20, 10:20, 10:20] = 1
        elif name == 'hip_right':
            arr[hip_right_x0 : hip_right_x0 + 10, 10:20, 10:20] = 1
        elif name == 'sacrum':
            arr[75:85, 10:20, 10:20] = 1
        else:
            arr[50:60, 10:20, 10:20] = 1
        img = nib.Nifti1Image(arr, affine)
        img.header.set_xyzt_units('mm', 'sec')
        nib.save(img, seg / f'{name}.nii.gz')


def _mock_case_report(
    cid: str,
    *,
    tps_medius: float = 0.75,
    weak_medius: float = 0.76,
    tps_minimus: float = 0.74,
    weak_minimus: float = 0.745,
    bone_dsc: float = 0.95,
    fail_bone: str | None = None,
    belly_contacts_weak: int = 0,
    weak_leaked: bool = False,
    affine_err: float = 0.0,
    anchor_rmse: float = 0.05,
) -> dict:
    def _grp(base: float, medius: float, minimus: float) -> dict:
        out = {}
        for g in GROUPS:
            val = medius if g == 'gluteus_medius' else minimus if g == 'gluteus_minimus' else base
            out[g] = {
                'dice': val,
                'jaccard': max(0.01, val - 0.05),
                'hd95_mm': max(0.5, 15.0 - val * 10.0),
                'anchor_rmse_mm': None if g == 'bones' else anchor_rmse,
                'estimated_folding_rate': None if g == 'bones' else 0.0,
            }
        return out

    bones = {b: bone_dsc for b in BONES}
    if fail_bone:
        bones[fail_bone] = 0.84
    macro = sum(bones.values()) / len(bones)
    reg_ids = BONES + ['gluteus_maximus_left', 'gluteus_maximus_right', 'iliopsoas_left', 'iliopsoas_right']
    eval_ids = ['gluteus_medius_left', 'gluteus_medius_right', 'gluteus_minimus_left', 'gluteus_minimus_right']
    if weak_leaked:
        reg_ids = reg_ids + ['gluteus_medius_left']
        eval_ids = eval_ids[1:]

    return {
        'case_id': cid,
        'source_case_id': 's0614',
        'ct_shape': [128, 128, 128],
        'anatomy_groups': {'Before (Unregistered)': _grp(0.05, 0.04, 0.03)},
        'synthesis_comparison': {
            'tps': {'groups': _grp(0.75, tps_medius, tps_minimus)},
            'weak': {
                'groups': _grp(0.88, weak_medius, weak_minimus),
                'stage': {'summary': {'muscles_geometry': {'max_anchor_rmse_mm': anchor_rmse}}},
                'experiment': {
                    'registration_mesh_ids': reg_ids,
                    'evaluation_only_mesh_ids': eval_ids,
                },
                'surface_pair_audit': {
                    'protected_belly_triangle_contacts': belly_contacts_weak,
                    'attachment_transition_triangle_contacts': 15,
                },
            },
            'full': {
                'groups': _grp(0.93, 0.94, 0.92),
                'stage': {'summary': {'muscles_geometry': {'max_anchor_rmse_mm': anchor_rmse}}},
                'experiment': {
                    'registration_mesh_ids': list(STRUCTURES),
                    'evaluation_only_mesh_ids': [],
                },
                'surface_pair_audit': {
                    'protected_belly_triangle_contacts': 0,
                    'attachment_transition_triangle_contacts': 12,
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
        'final_output_validation': {'affine_max_abs_error': affine_err, 'labels': list(range(16))},
        'acceptance': {
            'topology_exact': True,
            'belly_penetration_zero': belly_contacts_weak == 0,
            'all_anchor_rmse_below_1mm': anchor_rmse < 1.0,
            'no_abnormal_final_volume_collapse': True,
        },
    }


def test_prescreen_masks_accepts_valid_and_rejects_empty_or_out_of_window(tmp_path):
    valid_dir = tmp_path / 'valid'
    _write_synthetic_masks(valid_dir, hip_right_x0=140)
    res_ok = prescreen_masks_from_dir(valid_dir)
    assert res_ok['passed'] is True
    assert 220.0 <= res_ok['pelvis_width_ras_mm'] <= 340.0
    assert res_ok['min_foreground_voxels'] >= 100

    empty_dir = tmp_path / 'empty'
    _write_synthetic_masks(empty_dir, empty_name='vertebrae_L5')
    res_empty = prescreen_masks_from_dir(empty_dir)
    assert res_empty['passed'] is False
    assert res_empty['empty_or_small_structures'] == ['vertebrae_L5']

    narrow_dir = tmp_path / 'narrow'
    _write_synthetic_masks(narrow_dir, hip_right_x0=30)
    res_narrow = prescreen_masks_from_dir(narrow_dir)
    assert res_narrow['passed'] is False
    assert res_narrow['pelvis_width_ras_mm'] < 220.0


def test_normalize_nifti_units_preserves_original_and_declares_mm(tmp_path):
    img = nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), np.eye(4))
    img.header['xyzt_units'] = 0
    src = tmp_path / 'src.nii.gz'
    nib.save(img, src)

    backup = tmp_path / 'backup.nii.gz'
    out_bytes, code, note = normalize_nifti_units_bytes(src.read_bytes(), backup)
    assert code == 0
    assert backup.exists() and backup.read_bytes() == src.read_bytes()
    assert 'byte 123' in note
    dst = tmp_path / 'dst.nii.gz'
    dst.write_bytes(out_bytes)
    assert nib.load(dst).header.get_xyzt_units()[0] == 'mm'


def test_run_cohort_cases_refuses_protected_ids(tmp_path):
    for protected in ('s0001', 's0004', 's0006', 's0614', 'real_case_01', 's_atlas_ref'):
        assert protected in PROTECTED_CASE_IDS
        with pytest.raises(ValueError, match='protected'):
            run_cohort_cases([protected], root=tmp_path, output_root=tmp_path / 'out')


def test_n6_cohort_aggregation_and_honest_flagging():
    reports = {
        's0001': _mock_case_report('s0001', tps_medius=0.70, weak_medius=0.71, tps_minimus=0.68, weak_minimus=0.69),
        's0004': _mock_case_report('s0004', tps_medius=0.72, weak_medius=0.73, tps_minimus=0.80, weak_minimus=0.81),
        's0006': _mock_case_report('s0006', tps_medius=0.80, weak_medius=0.81, tps_minimus=0.76, weak_minimus=0.77),
        's0008': _mock_case_report('s0008', tps_medius=0.74, weak_medius=0.75, fail_bone='hip_left'),
        's0010': _mock_case_report('s0010', tps_medius=0.76, weak_medius=0.77, belly_contacts_weak=4),
        's0012': _mock_case_report('s0012', tps_medius=0.78, weak_medius=0.79),
    }
    summary = aggregate_phase8_cohort(reports)
    assert summary['n_cases'] == 6
    assert summary['existing_cases'] == ['s0001', 's0004', 's0006']
    assert summary['new_cases'] == ['s0008', 's0010', 's0012']
    assert summary['all_integrity_invariants_met'] is True
    assert summary['all_belly_clearance_targets_met'] is False
    assert summary['all_cases_all_bones_target_met'] is False
    assert summary['all_anchor_rmse_below_1mm'] is True

    delta_med = summary['paired_differences']['Weak minus Local TPS']['gluteus_medius']['dice']
    assert abs(delta_med['mean'] - 0.01) < 1e-12
    assert abs(delta_med['sd'] - 0.0) < 1e-12

    md = render_phase8_cohort_report(summary)
    assert 'Phase 8 Expanded Clinical Cohort Benchmark Report (N=6)' in md
    assert 'per-bone 0.88 target UNMET' in md
    assert 'hip_left (0.8400)' in md
    assert 'residual protected belly clearance target UNMET' in md

    # Weak leakage or non-zero affine error must flip integrity invariant to False
    bad_reports = dict(reports)
    bad_reports['s0012'] = _mock_case_report('s0012', weak_leaked=True)
    assert aggregate_phase8_cohort(bad_reports)['all_integrity_invariants_met'] is False

    bad_affine = dict(reports)
    bad_affine['s0012'] = _mock_case_report('s0012', affine_err=1e-4)
    assert aggregate_phase8_cohort(bad_affine)['all_integrity_invariants_met'] is False


def test_run_phase8_cohort_cli_self_test():
    proc = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/run_phase8_cohort.py'), '--self-test'],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload['self_test'] == 'passed'


@requires_paths(
    'data/output/phase8_cohort/cohort_metrics.json',
    'data/output/phase8_cohort/cohort_report.md',
    'data/output/phase8_cohort/selection_notes.json',
    hint='python scripts/run_phase8_cohort.py',
)
def test_phase8_cohort_artifacts_invariants():
    assert COHORT_REPORT.exists()
    assert SELECTION_NOTES.exists()

    notes = json.loads(SELECTION_NOTES.read_text())
    assert notes['recorded_before_registration'] is True
    assert notes['whole_archive_downloaded'] is False
    assert len(notes['accepted_new_cases']) >= 3

    summary = json.loads(COHORT_METRICS.read_text())
    assert summary['n_cases'] >= 6
    assert summary['existing_cases'] == ['s0001', 's0004', 's0006']
    assert len(summary['new_cases']) >= 3
    assert summary['all_integrity_invariants_met'] is True

    for cid in summary['new_cases']:
        audit_path = COHORT_DIR / cid / 'weak' / 'input_isolation_audit.json'
        assert audit_path.exists(), f'Missing weak isolation audit for {cid}'
        audit = json.loads(audit_path.read_text())
        assert audit['held_out_excluded_from_optimization'] is True
        assert len(audit['evaluation_only_mesh_ids']) == 4

        inv = summary['per_case'][cid]['invariants']
        assert inv['weak_held_out_isolated'] is True
        assert inv['affine_exact_zero'] is True
        assert inv['complete_label_set'] is True
        assert inv['topology_exact'] is True
