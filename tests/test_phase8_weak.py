"""Focused unit and artifact tests for Phase 8 Track 2 Stage 2 improvements."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import trimesh

from src.geometry import assert_topology, topology
from src.preprocess.extract_patient_anchors import check_closed
from src.registration.phase2_common import load_targets
from src.registration.stage2_diff_refine import (
    attachment_pair_contacts,
    attachment_weights,
    attachment_zone_report,
    surface_clearance_projection,
)
from tests.conftest import requires_paths

ROOT = Path(__file__).resolve().parents[1]
PHASE7_COHORT_METRICS = ROOT / 'data/output/phase7_cohort/cohort_metrics.json'
PHASE8_DIR = ROOT / 'data/output/phase8_ablation'
PHASE8_SUMMARY = PHASE8_DIR / 'phase8_summary.json'
PHASE8_REPORT = PHASE8_DIR / 'phase8_report.md'


def _with_uv(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    v = np.asarray(m.vertices)
    uv = np.column_stack([v[:, 0], v[:, 1]])
    m.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
    return m


def test_surface_clearance_projection_resolves_thin_sheet_belly_contacts():
    """3D-coherent Gaussian kernel repair clears belly contacts on a thin sheet without self-intersection."""
    # Inner bone: box at z in [-10, 0]
    bone = _with_uv(trimesh.creation.box(extents=[24.0, 24.0, 10.0]).subdivide().subdivide())
    bone.apply_translation([0.0, 0.0, -5.0])

    # Thin outer muscle sheet (thickness 3 mm) slightly penetrating bone in the center belly (z in [-0.6, 2.4])
    # Anchors at the far x=-20 end, well outside the 15 mm blend radius from the central contact zone.
    muscle = _with_uv(trimesh.creation.box(extents=[44.0, 18.0, 3.0]).subdivide().subdivide())
    muscle.apply_translation([0.0, 0.0, 0.9])

    meta = {
        'coordinate_system': 'RAS+_mm',
        'structures': [
            {'id': 'bone_inner', 'layer': 0},
            {'id': 'muscle_sheet', 'layer': 1},
        ],
    }
    anchor_idx = np.flatnonzero(muscle.vertices[:, 0] <= -21.5)
    assert len(anchor_idx) > 0
    attachments = {
        'muscle_sheet': {
            'indices': anchor_idx.tolist(),
            'target_ras_mm': muscle.vertices[anchor_idx].tolist(),
        }
    }
    meshes = {'bone_inner': bone, 'muscle_sheet': muscle}
    reference = {'bone_inner': bone.copy(), 'muscle_sheet': muscle.copy()}
    topo_before = topology(muscle)

    w = attachment_weights(reference['muscle_sheet'].vertices, anchor_idx)
    before_contacts = attachment_pair_contacts(bone, muscle, w)
    assert before_contacts['protected_belly_triangle_contacts'] > 0

    repaired, logs = surface_clearance_projection(
        meshes, meta, reference, attachments, iterations=30, margin_mm=0.4, active_set=True
    )
    out_mesh = repaired['muscle_sheet']
    assert_topology(out_mesh, topo_before)
    check_closed(out_mesh, 'muscle_sheet')

    after_contacts = attachment_pair_contacts(repaired['bone_inner'], out_mesh, w)
    assert after_contacts['protected_belly_triangle_contacts'] == 0
    zones = attachment_zone_report(repaired, meta, reference, attachments)
    assert zones['belly_penetrating_vertices'] == 0
    anchor_rmse = float(np.sqrt(np.mean(np.sum((out_mesh.vertices[anchor_idx] - muscle.vertices[anchor_idx]) ** 2, axis=1))))
    assert anchor_rmse < 1e-6
    assert logs['muscle_sheet']['last_preupdate_contacts'] == 0


def test_weak_mode_load_targets_strictly_excludes_unobserved(tmp_path):
    """Weak mode registration_only=True never loads held-out medius/minimus targets."""
    bone = trimesh.creation.icosphere(subdivisions=1, radius=5.0)
    bone_path = tmp_path / 'bone.obj'
    bone.export(bone_path)
    meta = {
        'structures': [
            {'id': 'gluteus_maximus_left', 'layer': 3, 'patient_mesh': str(bone_path), 'registration_observed': True},
            {'id': 'gluteus_medius_left', 'layer': 2, 'patient_mesh': str(tmp_path / 'missing_held_out.obj'), 'registration_observed': False},
            {'id': 'gluteus_minimus_left', 'layer': 1, 'patient_mesh': str(tmp_path / 'missing_held_out2.obj'), 'registration_observed': False},
        ]
    }
    targets = load_targets(meta, registration_only=True)
    assert list(targets.keys()) == ['gluteus_maximus_left']


@requires_paths(
    'data/output/phase8_ablation/phase8_summary.json',
    'data/output/phase8_ablation/phase8_report.md',
    'data/output/phase7_cohort/cohort_metrics.json',
    hint='python scripts/run_phase7_cohort.py --cases s0001 s0004 s0006 && python scripts/analyze_phase7_cohort.py (and Phase 8 ablation run)',
)
def test_phase8_ablation_invariants_and_improvements():
    """Verify all 3 Phase 8 ablation cases meet clearance, isolation, topology, and held-out DSC targets."""
    assert PHASE8_REPORT.exists()
    summary = json.loads(PHASE8_SUMMARY.read_text())
    baseline = json.loads(PHASE7_COHORT_METRICS.read_text())

    assert summary['cases'] == ['s0001', 's0004', 's0006']
    for cid in ('s0001', 's0004', 's0006'):
        inv = summary['phase8']['per_case'][cid]['invariants']
        assert inv['weak_held_out_isolated'] is True
        assert inv['affine_exact_zero'] is True
        assert inv['complete_label_set'] is True
        assert inv['topology_exact'] is True
        assert inv['all_anchor_rmse_below_1mm'] is True
        assert inv['belly_penetration_zero'] is True
        assert inv['weak_protected_belly_triangle_contacts'] == 0
        assert inv['full_protected_belly_triangle_contacts'] == 0

        # Weak input isolation audit file exists on disk and excludes all 4 held-out structures
        audit_path = PHASE8_DIR / cid / 'weak' / 'input_isolation_audit.json'
        assert audit_path.exists()
        audit = json.loads(audit_path.read_text())
        assert audit['held_out_excluded_from_optimization'] is True
        assert len(audit['evaluation_only_mesh_ids']) == 4

        # Held-out medius & minimus Weak DSC improved over Phase 7 baseline on every case
        for group in ('gluteus_medius', 'gluteus_minimus'):
            p7_weak = baseline['per_case'][cid]['methods']['Weak'][group]['dice']
            p8_weak = summary['phase8']['per_case'][cid]['methods']['Weak'][group]['dice']
            assert p8_weak > p7_weak, f'{cid} {group}: Phase 8 Weak {p8_weak:.4f} did not beat Phase 7 {p7_weak:.4f}'

    # Cohort mean Weak DSC for held-out muscles matches or exceeds Local TPS
    for group in ('gluteus_medius', 'gluteus_minimus'):
        p8_tps = summary['phase8']['cohort_groups']['Local TPS'][group]['dice']['mean']
        p8_weak = summary['phase8']['cohort_groups']['Weak'][group]['dice']['mean']
        assert p8_weak >= p8_tps - 0.002, f'{group}: Phase 8 Weak mean {p8_weak:.4f} below TPS {p8_tps:.4f}'
