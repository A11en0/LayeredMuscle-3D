"""Phase 7 Track 2: multi-case articulated bone-fit + local TPS + weak/full synthesis.

Extends the Phase 6 pipeline (s0614 real reference atlas) to additional real clinical
cases (default: s0004, s0006) with resumable per-case execution and strict Phase 6
scientific invariants:
  - Weak mode never opens held-out target gluteus_medius_{left,right} or
    gluteus_minimus_{left,right} during optimization (input_isolation_audit.json).
  - Native CT grid and spatial header preserved (affine_max_abs_error == 0.0) with all
    15 anatomical labels (+ background).
  - Exact atlas F/UV topology invariance and honest reporting of all quality targets
    and residual attachment/transition contacts.

CLI:
  .venv/bin/python scripts/run_phase7_cohort.py --cases s0004 s0006
  .venv/bin/python scripts/run_phase7_cohort.py --self-test
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_real_pipeline import HELD_OUT, audit_surface_contacts, group_summary
from src.geometry import assert_topology, topology
from src.preprocess.extract_patient_anchors import check_closed, extract_patient_anchors
from src.preprocess.surfaces import normalize_world
from src.registration.export_glb import export_glb
from src.registration.phase2_common import load_atlas, load_bundle, load_targets
from src.registration.stage1_bone_tps import register_articulated_stage1
from src.registration.stage2_diff_refine import attachment_zone_report, refine_stage2
from src.voxelize.evaluate_metrics import (
    anchor_metrics,
    benchmark,
    jacobian_estimate,
    make_metric_figure,
    make_mpr,
    overlap_metrics,
)
from src.voxelize.mesh_to_nifti import rasterize, signed_roi, write_native_labels

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ATLAS = ROOT / 'data/atlas_real/atlas_metadata.json'
DEFAULT_OUTPUT = ROOT / 'data/output/phase7_cohort'
BONE_DSC_TARGET = 0.88


def configure_case_metadata(
    source: dict,
    case_id: str,
    target_anchors: Path,
    mode: str,
    atlas_dir: Path,
) -> dict:
    """Build case-specific protocol metadata without mutating the source atlas dict."""
    if mode not in ('weak', 'full'):
        raise ValueError(f'Unsupported supervision mode: {mode}')
    meta = copy.deepcopy(source)
    meta['case_id'] = case_id
    meta['phase'] = 7
    meta['supervision_mode'] = mode
    meta['registration_protocol'] = {
        'observed': 'bones + gluteus maximus + iliopsoas' if mode == 'weak' else 'all 15 structures',
        'held_out_truth': (
            'bilateral medius and minimus evaluation only'
            if mode == 'weak'
            else 'none; supervised upper-bound comparator'
        ),
        'anchor_truth': (
            'geometric reference bone-proximity candidates mapped by local bone field; '
            'no manually annotated patient enthesis ground truth'
        ),
        'bone_model': (
            'independent affine ICP + dense differentiable surface refinement; '
            'local weighted muscle field'
        ),
    }
    anchors_resolved = Path(target_anchors).resolve()
    atlas_dir_resolved = Path(atlas_dir).resolve()
    for entry in meta['structures']:
        mesh_path = Path(entry['mesh'])
        if not mesh_path.is_absolute():
            entry['mesh'] = str(atlas_dir_resolved / mesh_path)
        entry['patient_mesh'] = str(anchors_resolved / f"{entry['id']}.obj")
        entry['registration_observed'] = mode == 'full' or not entry['id'].startswith(HELD_OUT)
    return meta


def build_input_isolation_audit(
    case_id: str,
    mode: str,
    all_structure_ids: list[str],
    observed_ids: list[str],
    iterations: int = 250,
    learning_rate: float = 0.08,
    sdf_spacing_mm: float = 2.5,
    surface_samples: int = 768,
) -> dict:
    """Construct and validate the input isolation audit record."""
    observed_sorted = sorted(observed_ids)
    eval_only_sorted = sorted(set(all_structure_ids) - set(observed_sorted))
    leaked = [n for n in observed_sorted if n.startswith(HELD_OUT)]
    if mode == 'weak' and leaked:
        raise AssertionError(f'Weak mode input isolation violated; held-out structures observed: {leaked}')
    if mode == 'weak':
        expected_held_out = sorted(n for n in all_structure_ids if n.startswith(HELD_OUT))
        if eval_only_sorted != expected_held_out:
            raise AssertionError(
                f'Weak mode evaluation_only_mesh_ids mismatch: {eval_only_sorted} != {expected_held_out}'
            )
    return {
        'case_id': case_id,
        'mode': mode,
        'registration_mesh_ids': observed_sorted,
        'evaluation_only_mesh_ids': eval_only_sorted,
        'held_out_excluded_from_optimization': (len(leaked) == 0) if mode == 'weak' else True,
        'target_truth_used_to_build_atlas': False,
        'iterations': iterations,
        'seed': 23,
        'learning_rate': learning_rate,
        'sdf_spacing_mm': sdf_spacing_mm,
        'surface_samples': surface_samples,
        'bone_damping': False,
        'active_patch_validity_gate': True,
        'postprocessing': (
            'explicit non-differentiable vertex/triangle feasibility after differentiable Adam; '
            'candidate targets fixed before optimizer'
        ),
        'anchor_target_definition': 'pre-optimizer local-field candidate projected to assigned fitted bone',
        'hyperparameters_selected_before_target_scores': True,
    }


def compute_bone_precision(stage1_structures: dict, target: float = BONE_DSC_TARGET) -> dict:
    """Compute per-bone DSC, macro DSC, and honest target-met flags."""
    bone_values = {
        name: float(record['overlap']['dice'])
        for name, record in sorted(stage1_structures.items())
        if record['layer'] == 0
    }
    if not bone_values:
        raise ValueError('No bone structures found in stage1_structures')
    macro_dsc = sum(bone_values.values()) / len(bone_values)
    min_bone_id = min(bone_values, key=bone_values.get)
    return {
        'per_structure_dsc': bone_values,
        'macro_dsc': macro_dsc,
        'min_bone_id': min_bone_id,
        'min_bone_dsc': bone_values[min_bone_id],
        'target': target,
        'macro_target_met': macro_dsc >= target,
        'all_bones_target_met': min(bone_values.values()) >= target,
    }


def _rasterize_unregistered_allow_outside_fov(meshes, meta, reference, output, label_map_path):
    """Rasterize Before (Unregistered) atlas allowing structures outside target CT FOV.

    Used strictly for the unregistered baseline when scanner table offsets place the
    source atlas outside the target CT bounding box. Stage 1 and Stage 2 always use
    strict `rasterize()` requiring all 15 labels to be present.
    """
    output = Path(output)
    entries = sorted(meta['structures'], key=lambda e: (e['layer'], e['id']))
    labels = np.zeros(reference.shape, np.uint16)
    winning_layer = np.full(reference.shape, 255, np.uint8)
    winning_depth = np.full(reference.shape, -np.inf, np.float32)
    raw_masks, records, conflicts = {}, [], 0
    inv_affine = np.linalg.inv(normalize_world(reference).affine)
    for label_id, e in enumerate(entries, 1):
        mesh = meshes[e['id']]
        low, high, sdf = signed_roi(mesh, reference)
        raw = np.zeros(reference.shape, bool)
        if sdf.size:
            roi = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
            inside = sdf < 0
            raw[roi] = inside
            current, layer_arr, depth = labels[roi], winning_layer[roi], winning_depth[roi]
            conflicts += int((inside & (current != 0)).sum())
            better = inside & (
                (current == 0)
                | (e['layer'] < layer_arr)
                | (
                    (e['layer'] == layer_arr)
                    & (
                        (-sdf > depth + 1e-6)
                        | ((np.abs(-sdf - depth) <= 1e-6) & (label_id < current))
                    )
                )
            )
            current[better] = label_id
            layer_arr[better] = e['layer']
            depth[better] = -sdf[better]
        raw_masks[e['id']] = raw
        voxel = nib.affines.apply_affine(inv_affine, mesh.vertices)
        clipped = np.any((voxel < -0.5) | (voxel > np.asarray(reference.shape) - 0.5), axis=1)
        records.append(
            {
                'label': label_id,
                'id': e['id'],
                'name_en': e['name_en'],
                'name_zh': e['name_zh'],
                'layer': e['layer'],
                'raw_foreground_voxels': int(raw.sum()),
                'mesh_vertices_outside_fov_fraction': float(clipped.mean()),
            }
        )
    for item in records:
        item['resolved_foreground_voxels'] = int((labels == item['label']).sum())
    validation = write_native_labels(labels, reference, output)
    result = {
        'schema_version': 1,
        'coordinate_system': 'RAS+_mm',
        'native_index_order': 'i,j,k (unchanged input array axes)',
        'background_label': 0,
        'priority': ['Bones', 'Layer_1_Deep', 'Layer_2_Mid', 'Layer_3_Superficial'],
        'same_layer_rule': 'largest interior |SDF|; lower stable label ID breaks ties',
        'boundary_policy': 'voxel center strictly inside (SDF < 0)',
        'overlap_candidate_assignments': conflicts,
        'structures': records,
        'validation': validation,
        'labels_sha256': hashlib.sha256(labels.tobytes()).hexdigest(),
        'unregistered_outside_fov_structures': [
            r['id'] for r in records if not r['resolved_foreground_voxels']
        ],
    }
    map_path = Path(label_map_path)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return labels, result, raw_masks


def _safe_group_summary(report: dict) -> dict:
    """Group summary identical to run_real_pipeline.group_summary, safely handling None HD95."""
    out = {}
    groups = {
        'bones': lambda n, r: r['layer'] == 0,
        'gluteus_maximus': lambda n, r: n.startswith('gluteus_maximus'),
        'gluteus_medius': lambda n, r: n.startswith('gluteus_medius'),
        'gluteus_minimus': lambda n, r: n.startswith('gluteus_minimus'),
        'iliopsoas': lambda n, r: n.startswith('iliopsoas'),
    }
    for stage, data in report['stages'].items():
        out[stage] = {}
        for group, predicate in groups.items():
            rows = [r for n, r in data['structures'].items() if predicate(n, r)]
            values = {}
            for k in ('dice', 'jaccard', 'hd95_mm'):
                valid = [r['overlap'][k] for r in rows if r['overlap'] is not None and r['overlap'][k] is not None]
                values[k] = float(np.mean(valid)) if valid else None
            anchors = [r['anchor']['rmse_mm'] for r in rows if 'anchor' in r]
            fold = [
                r['jacobian_determinant_estimate']['folding_rate']
                for r in rows
                if 'jacobian_determinant_estimate' in r
                and r['jacobian_determinant_estimate'].get('folding_rate') is not None
            ]
            values.update(
                anchor_rmse_mm=float(np.mean(anchors)) if anchors else None,
                estimated_folding_rate=float(np.mean(fold)) if fold else None,
            )
            out[stage][group] = values
    return out


def _benchmark_with_unregistered_fov_fallback(
    metadata, stage1, stage2, ct_path, logs, final_output, label_map
):
    """Run Phase 3/6 benchmark; only allow empty native masks on unregistered Before stage."""
    try:
        return benchmark(
            metadata,
            stage1,
            stage2,
            ct_path,
            logs,
            final_output,
            label_map,
            strict_acceptance=False,
            full_roundtrip=False,
        )
    except ValueError as exc:
        if 'Structures absent at native resolution/FOV' not in str(exc):
            raise

    meta, atlas = load_atlas(metadata)
    reference = nib.load(ct_path)
    world = normalize_world(reference)
    entries = {e['id']: e for e in meta['structures']}
    targets = load_targets(meta)
    attachments = json.loads((Path(stage1) / 'anchor_targets.json').read_text())
    stages = {
        'Before (Unregistered)': atlas,
        'Stage 1 (TPS)': load_bundle(stage1, meta),
        'Stage 2 (Ours)': load_bundle(stage2, meta),
    }
    directory = Path(logs)
    directory.mkdir(parents=True, exist_ok=True)
    report = {
        'case_id': meta.get('case_id', 'unknown'),
        'subjects': 1,
        'synthetic': bool(meta['synthetic']),
        'coordinate_system': 'RAS+_mm',
        'ct_shape': list(reference.shape),
        'ct_affine': reference.affine.tolist(),
        'stages': {},
        'protocol': {
            'overlap': 'Resolved single-channel structure mask vs original independent patient binary mask',
            'hd95': '95th percentile of pooled symmetric boundary-voxel-center distances after full mm affine; null if unregistered prediction is outside target CT FOV',
            'volume_reference': 'TPS mesh volume, not original atlas',
            'roundtrip_primary': '2x2x2 subvoxel probes compare original and re-extracted surface interiors',
            'jacobian': '3D r-kernel extension estimate from corresponding TPS/surface vertices; not uniquely determined by surface meshes',
            'statistics': 'One deterministic subject; per-label macro averages are descriptive, not independent patient replicates. No p-values or patient CI.',
        },
    }
    raster_labels, raw_masks, maps = {}, {}, {}
    for tag, (name, meshes) in zip(['before', 'stage1', 'stage2'], stages.items()):
        if tag == 'before':
            labels, mapping, raw = _rasterize_unregistered_allow_outside_fov(
                meshes, meta, reference, directory / tag / 'labels.nii.gz', directory / tag / 'label_map.json'
            )
        else:
            # Registered stages MUST strictly pass all-15-labels native rasterization.
            labels, mapping, raw = rasterize(
                meshes, meta, reference, directory / tag / 'labels.nii.gz', directory / tag / 'label_map.json',
                save_raw=True, overwrite=True,
            )
        raster_labels[name] = labels
        raw_masks[name] = raw
        maps[name] = mapping

    material_masks = raw_masks['Stage 1 (TPS)']
    tps = stages['Stage 1 (TPS)']
    for name, meshes in stages.items():
        mapping = maps[name]
        id_map = {e['id']: e['label'] for e in mapping['structures']}
        records = {}
        for n, mesh in meshes.items():
            assert_topology(mesh, topology(atlas[n]))
            entry = entries[n]
            if len(mesh.vertices) != len(atlas[n].vertices):
                raise ValueError('Registration vertex count changed')
            item = {
                'label': id_map[n],
                'layer': entry['layer'],
                'topology_exact': True,
                'overlap': None,
                'roundtrip': {'status': 'not_computed_in_phase5', 'subvoxel_dsc': None},
            }
            if n in targets:
                mask_path = Path(ct_path).parent / 'segmentations' / f'{n}.nii.gz'
                truth = nib.load(mask_path)
                if truth.shape != reference.shape or not np.allclose(truth.affine, reference.affine, atol=1e-6, rtol=0):
                    raise ValueError('Ground truth grid differs from CT')
                item['overlap'] = overlap_metrics(
                    raster_labels[name] == id_map[n], np.asarray(truth.dataobj) == 1, world.affine
                )
            if entry['layer'] > 0:
                item['anchor'] = anchor_metrics(mesh, entry, attachments[n])
                item['volume_preservation_ratio'] = float(abs(mesh.volume) / abs(tps[n].volume))
                item['jacobian_determinant_estimate'] = jacobian_estimate(tps[n], mesh, material_masks[n], reference)
                item['surface_checks'] = check_closed(mesh, n)
            records[n] = item
        summary = {}
        for group, layer_pred in [('bones', lambda l: l == 0), ('observed_muscles', lambda l: l > 0), ('all_observed', lambda l: True)]:
            selected = [r['overlap'] for r in records.values() if layer_pred(r['layer']) and r['overlap'] is not None]
            summary[group] = {'structures': len(selected)}
            for metric in ('dice', 'jaccard', 'hd95_mm'):
                valid = [r[metric] for r in selected if r[metric] is not None]
                summary[group][metric] = float(np.mean(valid)) if valid else None
        muscles = [r for r in records.values() if r['layer'] > 0]
        summary['muscles_geometry'] = {
            'max_anchor_rmse_mm': max(r['anchor']['rmse_mm'] for r in muscles),
            'mean_roundtrip_subvoxel_dsc': None,
            'volume_ratio_range': [
                min(r['volume_preservation_ratio'] for r in muscles),
                max(r['volume_preservation_ratio'] for r in muscles),
            ],
        }
        layer_volumes = {
            str(layer): {
                'volume_mm3': float(sum(abs(meshes[n].volume) for n, e in entries.items() if e['layer'] == layer)),
                'ratio_to_tps': float(
                    sum(abs(meshes[n].volume) for n, e in entries.items() if e['layer'] == layer)
                    / sum(abs(tps[n].volume) for n, e in entries.items() if e['layer'] == layer)
                ),
            }
            for layer in (1, 2, 3)
        }
        report['stages'][name] = {
            'structures': records,
            'summary': summary,
            'layers_volume': layer_volumes,
            'rasterization': mapping,
            'attachment_zones': attachment_zone_report(meshes, meta, tps, attachments),
        }

    report['descriptive_effects'] = {}
    ours = report['stages']['Stage 2 (Ours)']['summary']
    for baseline in ('Before (Unregistered)', 'Stage 1 (TPS)'):
        report['descriptive_effects']['Ours minus ' + baseline] = {
            group: {
                key: (
                    ours[group][key] - report['stages'][baseline]['summary'][group][key]
                    if ours[group][key] is not None and report['stages'][baseline]['summary'][group][key] is not None
                    else None
                )
                for key in ('dice', 'jaccard', 'hd95_mm')
            }
            for group in ('bones', 'observed_muscles', 'all_observed')
        }
    report['effect_size_note'] = 'Unstandardized paired differences on one subject; no population inference or standardized effect is estimable.'
    final_name = 'Stage 2 (Ours)'
    last = report['stages'][final_name]
    validation = write_native_labels(raster_labels[final_name], reference, final_output)
    Path(label_map).parent.mkdir(parents=True, exist_ok=True)
    Path(label_map).write_text(json.dumps(maps[final_name], ensure_ascii=False, indent=2))
    report['final_output_validation'] = validation
    report['acceptance'] = {
        'shape_affine_header_preserved': validation['affine_max_abs_error'] < 1e-6,
        'complete_label_set': set(validation['labels']) == set(range(len(entries) + 1)),
        'all_anchor_rmse_below_1mm': last['summary']['muscles_geometry']['max_anchor_rmse_mm'] < 1,
        'belly_penetration_zero': last['attachment_zones']['belly_any_penetration_ratio'] == 0,
        'no_abnormal_final_volume_collapse': all(
            0.5 < r['volume_preservation_ratio'] < 1.5 for r in last['structures'].values() if r['layer'] > 0
        ),
        'topology_exact': all(
            r['topology_exact'] for stage in report['stages'].values() for r in stage['structures'].values()
        ),
    }
    make_mpr(reference, raster_labels, meta, targets, directory / 'mpr_overlay_comparison.png', report)
    if all(report['stages'][s]['summary'][g]['hd95_mm'] is not None for s in report['stages'] for g in ('bones', 'observed_muscles')):
        make_metric_figure(report, directory / 'benchmark_summary.png')
    (directory / 'benchmark_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def _collect_environment() -> dict:
    env = {}
    for pkg in ['numpy', 'scipy', 'nibabel', 'torch', 'trimesh', 'open3d', 'pyvista', 'pyacvd', 'pymeshfix']:
        try:
            env[pkg] = version(pkg)
        except Exception:
            env[pkg] = None
    return env


def resolve_case_paths(case_id: str, root: Path = ROOT) -> tuple[Path, Path, Path | None]:
    """Resolve raw patient directory, anchor directory, and optional precomputed bone_fit dir.

    For `s0001`, the real TotalSegmentator CT and 15 segmentations live under
    `data/raw_patient/real_case_01` (with `data/output/real_case_01_anchors`) and
    the Phase 7 bidirectional bone fit lives under `data/output/phase7_bone_fit`.
    """
    root = Path(root)
    if case_id == 's0001':
        real_dir = root / 'data/raw_patient/real_case_01'
        if (real_dir / 'sample_provenance.json').exists():
            precomputed = root / 'data/output/phase7_bone_fit'
            bone_fit_src = precomputed if (precomputed / 'bone_fit_report.json').exists() else None
            return real_dir, root / 'data/output/real_case_01_anchors', bone_fit_src
    return root / 'data/raw_patient' / case_id, root / 'data/output' / f'{case_id}_anchors', None


def _copy_precomputed_bone_fit(src_dir: Path, dst_dir: Path, bone_ids: list[str]) -> bool:
    """Copy a precomputed Phase 7 bone fit into a case workspace without mutating src_dir."""
    report_src = src_dir / 'bone_fit_report.json'
    if not report_src.exists():
        return False
    required = [src_dir / f'{b}.obj' for b in bone_ids]
    if not all(p.exists() for p in required):
        return False
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report_src, dst_dir / 'bone_fit_report.json')
    for b in bone_ids:
        shutil.copy2(src_dir / f'{b}.obj', dst_dir / f'{b}.obj')
        npz_src = src_dir / f'{b}.npz'
        if npz_src.exists():
            shutil.copy2(npz_src, dst_dir / f'{b}.npz')
    return True


def run_case(
    case_id: str,
    root: Path = ROOT,
    output_root: Path = DEFAULT_OUTPUT,
    atlas_metadata_path: Path = DEFAULT_ATLAS,
    bone_iterations: int = 240,
    stage2_iterations: int = 250,
    reuse_bone_fit_dir: Path | None = None,
) -> dict:
    """Run (or resume) the full Phase 6/7 pipeline for one clinical target case."""
    root = Path(root)
    output_root = Path(output_root)
    atlas_metadata_path = Path(atlas_metadata_path)

    raw_dir, anchors_dir, default_bone_fit = resolve_case_paths(case_id, root)
    ct_path = raw_dir / 'ct.nii.gz'
    prov_path = raw_dir / 'sample_provenance.json'
    if not ct_path.exists():
        raise FileNotFoundError(f'Missing target CT: {ct_path}')
    if not prov_path.exists():
        raise FileNotFoundError(f'Missing target provenance: {prov_path}')

    if not (anchors_dir / 'anchors_report.json').exists():
        extract_patient_anchors(
            raw_dir,
            anchors_dir,
            target_faces=5000,
            smooth_iterations=0,
            generate_if_empty=False,
            clinical_repair=True,
        )

    case_dir = output_root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    bone_fit_dir = case_dir / 'bone_fit'
    stage1_dir = case_dir / 'stage1'

    source, _ = load_atlas(atlas_metadata_path)
    atlas_dir = atlas_metadata_path.parent
    all_structure_ids = [e['id'] for e in source['structures']]
    bone_ids = [e['id'] for e in source['structures'] if e['layer'] == 0]

    bone_fit_src = Path(reuse_bone_fit_dir) if reuse_bone_fit_dir is not None else default_bone_fit
    if not (bone_fit_dir / 'bone_fit_report.json').exists() and bone_fit_src is not None:
        _copy_precomputed_bone_fit(bone_fit_src, bone_fit_dir, bone_ids)

    glb_name = f'{case_id}_layered.glb'
    nifti_name = f'{case_id}_layered_muscles.nii.gz'

    reports: dict[str, dict] = {}
    for mode in ('weak', 'full'):
        mode_dir = case_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        meta = configure_case_metadata(source, case_id, anchors_dir, mode, atlas_dir)
        meta_path = mode_dir / 'atlas_metadata.json'
        if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
            raise ValueError(f'Cached Phase 7 metadata differs for {case_id}/{mode}')
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

        if not (stage1_dir / 'stage1_report.json').exists():
            register_articulated_stage1(meta_path, stage1_dir, bone_fit_dir, iterations=bone_iterations)

        observed = sorted(load_targets(meta, registration_only=True))
        audit = build_input_isolation_audit(
            case_id=case_id,
            mode=mode,
            all_structure_ids=all_structure_ids,
            observed_ids=observed,
            iterations=stage2_iterations,
        )
        (mode_dir / 'input_isolation_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))

        stage2_dir = mode_dir / 'stage2'
        if not (stage2_dir / 'stage2_report.json').exists():
            refine_stage2(
                meta_path,
                stage1_dir,
                stage2_dir,
                iterations=stage2_iterations,
                learning_rate=0.08,
                sdf_spacing=2.5,
                samples=768,
                clearance_mode='local',
                strict_acceptance=False,
                active_set=True,
            )

        loaded_meta, atlas = load_atlas(meta_path)
        meshes = load_bundle(stage2_dir, loaded_meta)
        glb_path = mode_dir / glb_name
        if not glb_path.exists():
            export_glb(meshes, loaded_meta, atlas, glb_path)

        metrics_path = mode_dir / 'benchmark' / 'benchmark_metrics.json'
        if metrics_path.exists():
            report = json.loads(metrics_path.read_text())
        else:
            report = _benchmark_with_unregistered_fov_fallback(
                meta_path,
                stage1_dir,
                stage2_dir,
                ct_path,
                mode_dir / 'benchmark',
                mode_dir / nifti_name,
                mode_dir / 'label_map.json',
            )

        contact_path = mode_dir / 'triangle_contact_audit.json'
        if contact_path.exists():
            contacts = json.loads(contact_path.read_text())
        else:
            contacts = audit_surface_contacts(
                meshes,
                loaded_meta,
                load_bundle(stage1_dir, loaded_meta),
                json.loads((stage1_dir / 'anchor_targets.json').read_text()),
            )
            contact_path.write_text(json.dumps(contacts, indent=2))

        report['surface_pair_audit'] = contacts
        report['anatomy_groups'] = _safe_group_summary(report)
        report['acceptance']['no_protected_belly_triangle_contacts'] = (
            contacts['protected_belly_triangle_contacts'] == 0
        )
        report['quality_targets'] = report['acceptance']
        report['integrity_acceptance'] = {
            k: report['acceptance'][k]
            for k in ('shape_affine_header_preserved', 'complete_label_set', 'topology_exact')
        }
        report['experiment'] = audit
        metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        reports[mode] = report

    # Build Stage 1 (Local TPS) baseline package
    loaded_meta, atlas = load_atlas(case_dir / 'weak' / 'atlas_metadata.json')
    tps_dir = case_dir / 'tps'
    tps_dir.mkdir(parents=True, exist_ok=True)
    if not (tps_dir / glb_name).exists():
        export_glb(load_bundle(stage1_dir, loaded_meta), loaded_meta, atlas, tps_dir / glb_name)
    shutil.copy2(case_dir / 'weak' / 'benchmark' / 'stage1' / 'labels.nii.gz', tps_dir / nifti_name)
    shutil.copy2(case_dir / 'weak' / 'benchmark' / 'stage1' / 'label_map.json', tps_dir / 'label_map.json')

    combined = copy.deepcopy(reports['weak'])
    combined['case_id'] = case_id
    combined['phase'] = 7
    combined['source_case_id'] = source.get('source_case_id', 's0614')
    combined['target_case_id'] = case_id
    combined['stage1_method'] = json.loads((stage1_dir / 'stage1_report.json').read_text())
    combined['synthesis_comparison'] = {
        'tps': {
            'title': 'Stage 1: Local TPS Baseline',
            'stage': reports['weak']['stages']['Stage 1 (TPS)'],
            'groups': reports['weak']['anatomy_groups']['Stage 1 (TPS)'],
        },
        **{
            m: {
                'title': f'{m} supervision',
                'stage': r['stages']['Stage 2 (Ours)'],
                'groups': r['anatomy_groups']['Stage 2 (Ours)'],
                'surface_pair_audit': r['surface_pair_audit'],
                'experiment': r['experiment'],
            }
            for m, r in reports.items()
        },
    }
    combined['bone_precision'] = compute_bone_precision(
        combined['stages']['Stage 1 (TPS)']['structures']
    )
    combined['source_provenance'] = source.get('reference_provenance', {})
    combined['target_provenance'] = json.loads(prov_path.read_text())
    combined['environment'] = _collect_environment()
    combined['limitations'] = [
        f'Single reference atlas ({combined["source_case_id"]}) mapped to target case {case_id}; part of a small descriptive clinical cohort.',
        'Automatic bone-proximity candidate anchors are not independently annotated anatomical attachment truth.',
        'PCA UV tendon shading is illustrative; source FOV caps and reference atlas fallbacks remain.',
        'Jacobian determinants are surface-extension estimates.',
        'All endpoint mesh face/UV arrays are unchanged; continuous-time volumetric injectivity is not proven.',
    ]
    (case_dir / 'real_benchmark_metrics.json').write_text(
        json.dumps(combined, ensure_ascii=False, indent=2, allow_nan=False)
    )

    for mode in ('tps', 'weak', 'full'):
        mode_report = copy.deepcopy(combined)
        mode_report['synthesis_mode'] = mode
        mode_report['active_stage'] = 'Stage 1 (TPS)' if mode == 'tps' else 'Stage 2 (Ours)'
        if mode == 'full':
            mode_report['stages'] = reports['full']['stages']
            mode_report['surface_pair_audit'] = reports['full']['surface_pair_audit']
            mode_report['experiment'] = reports['full']['experiment']
        if mode == 'tps':
            mode_report['quality_targets'] = {'unrefined_baseline': False}
        (case_dir / mode / 'benchmark_metrics.json').write_text(
            json.dumps(mode_report, ensure_ascii=False, indent=2, allow_nan=False)
        )
        with zipfile.ZipFile(
            case_dir / mode / 'synthesis_package.zip', 'w', compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for name in (glb_name, nifti_name, 'label_map.json', 'benchmark_metrics.json'):
                archive.write(case_dir / mode / name, arcname=name)

    print(
        json.dumps(
            {
                'stage': 'phase7_case_complete',
                'case_id': case_id,
                'bone_precision': combined['bone_precision'],
                'groups': {m: r['anatomy_groups']['Stage 2 (Ours)'] for m, r in reports.items()},
            }
        ),
        flush=True,
    )
    return combined


def self_test() -> None:
    """Validate metadata configuration, weak-mode input isolation, and bone precision logic."""
    sample_structures = [
        {'id': 'femur_left', 'layer': 0, 'mesh': 'meshes/femur_left.obj'},
        {'id': 'hip_right', 'layer': 0, 'mesh': 'meshes/hip_right.obj'},
        {'id': 'gluteus_maximus_left', 'layer': 3, 'mesh': 'meshes/gluteus_maximus_left.obj'},
        {'id': 'gluteus_medius_left', 'layer': 2, 'mesh': 'meshes/gluteus_medius_left.obj'},
        {'id': 'gluteus_medius_right', 'layer': 2, 'mesh': 'meshes/gluteus_medius_right.obj'},
        {'id': 'gluteus_minimus_left', 'layer': 1, 'mesh': 'meshes/gluteus_minimus_left.obj'},
        {'id': 'gluteus_minimus_right', 'layer': 1, 'mesh': 'meshes/gluteus_minimus_right.obj'},
        {'id': 'iliopsoas_left', 'layer': 1, 'mesh': 'meshes/iliopsoas_left.obj'},
    ]
    source = {'structures': sample_structures, 'source_case_id': 's0614'}
    weak_meta = configure_case_metadata(source, 's0004', Path('/tmp/s0004_anchors'), 'weak', Path('/tmp/atlas'))
    full_meta = configure_case_metadata(source, 's0004', Path('/tmp/s0004_anchors'), 'full', Path('/tmp/atlas'))
    assert 'registration_observed' not in source['structures'][0]
    assert weak_meta['case_id'] == 's0004'
    weak_obs = [e['id'] for e in weak_meta['structures'] if e['registration_observed']]
    full_obs = [e['id'] for e in full_meta['structures'] if e['registration_observed']]
    assert not any(n.startswith(HELD_OUT) for n in weak_obs)
    assert len(full_obs) == len(sample_structures)

    all_ids = [e['id'] for e in sample_structures]
    audit_weak = build_input_isolation_audit('s0004', 'weak', all_ids, weak_obs)
    assert audit_weak['held_out_excluded_from_optimization'] is True
    assert len(audit_weak['evaluation_only_mesh_ids']) == 4

    try:
        build_input_isolation_audit('s0004', 'weak', all_ids, all_ids)
    except AssertionError:
        pass
    else:
        raise AssertionError('Expected AssertionError when held-out structure leaks into weak mode')

    bp = compute_bone_precision(
        {
            'femur_left': {'layer': 0, 'overlap': {'dice': 0.96}},
            'hip_right': {'layer': 0, 'overlap': {'dice': 0.87}},
            'gluteus_maximus_left': {'layer': 3, 'overlap': {'dice': 0.90}},
        }
    )
    assert bp['macro_target_met'] is True
    assert bp['all_bones_target_met'] is False
    assert bp['min_bone_id'] == 'hip_right'

    print(
        json.dumps(
            {
                'self_test': 'passed',
                'metadata_isolation': True,
                'weak_audit_enforcement': True,
                'bone_precision_honesty': True,
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', default=['s0004', 's0006'])
    parser.add_argument('--output-root', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--atlas', default=str(DEFAULT_ATLAS))
    parser.add_argument('--bone-iterations', type=int, default=240)
    parser.add_argument('--stage2-iterations', type=int, default=250)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    for case_id in args.cases:
        run_case(
            case_id=case_id,
            output_root=Path(args.output_root),
            atlas_metadata_path=Path(args.atlas),
            bone_iterations=args.bone_iterations,
            stage2_iterations=args.stage2_iterations,
        )


if __name__ == '__main__':
    main()
