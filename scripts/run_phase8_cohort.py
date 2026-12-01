"""Phase 9 Track 2: N>=6 clinical cohort expansion on the Phase 8 pipeline.

Orchestrates:
  1. Strict QC-based candidate screening + selective HTTP-206 download from
     TotalSegmentator v2 (Zenodo record 8367088), recording every scanned,
     accepted, and rejected candidate in `selection_notes.json` BEFORE any
     registration runs.
  2. Resumable per-case execution of anchor extraction + Phase 8 bidirectional
     `bone_refine.py` + Phase 8 `stage2_diff_refine.py` (Local TPS, Weak, Full)
     into `data/output/phase8_cohort/<case_id>/`.
  3. Unified N>=6 cohort aggregation combining existing Phase 8 cases
     (`s0001`, `s0004`, `s0006` from `data/output/phase8_ablation/`) with all
     newly registered cases in `data/output/phase8_cohort/` into
     `cohort_metrics.json` and `cohort_report.md`.

CLI:
  .venv/bin/python scripts/run_phase8_cohort.py --target-new 4 --workers 2
  .venv/bin/python scripts/run_phase8_cohort.py --screen-only --target-new 4
  .venv/bin/python scripts/run_phase8_cohort.py --aggregate-only
  .venv/bin/python scripts/run_phase8_cohort.py --self-test
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_phase7_cohort import (
    BONES,
    GROUPS,
    METHODS,
    _fmt_mean_sd,
    _fmt_med_iqr,
    aggregate_cohort,
    descriptive_stats,
)
from scripts.fetch_real_patient import RangeZIP, STRUCTURES, validate_case
from scripts.run_phase7_cohort import run_case

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ATLAS = ROOT / 'data/atlas_real/atlas_metadata.json'
DEFAULT_PHASE8_EXISTING = ROOT / 'data/output/phase8_ablation'
DEFAULT_OUTPUT = ROOT / 'data/output/phase8_cohort'
DEFAULT_RECORD = '8367088'

EXISTING_COHORT_CASES = ('s0001', 's0004', 's0006')
PROTECTED_CASE_IDS = frozenset({'s0001', 'real_case_01', 's0004', 's0006', 's0614', 's_atlas_ref'})

MIN_FOREGROUND_VOXELS = 100
PELVIS_WIDTH_MIN_MM = 220.0
PELVIS_WIDTH_MAX_MM = 340.0
MAX_COMPRESSED_BYTES = 80 * 1024 ** 2
MAX_UNCOMPRESSED_BYTES = 100 * 1024 ** 2
DEFAULT_RANGE_BUDGET_BYTES = 768 * 1024 ** 2

PRIOR_CANDIDATE_HISTORY = [
    {
        'case_id': 's0000',
        'status': 'previously_rejected',
        'reason': 'L4 and L5 empty in prior Phase 5 QC screening',
    },
    {
        'case_id': 's0001',
        'status': 'existing_cohort',
        'reason': 'Included in existing N=3 Phase 8 cohort (data/output/phase8_ablation/s0001)',
    },
    {
        'case_id': 's0002',
        'status': 'previously_rejected',
        'reason': 'Rejected in prior Phase 5/7 QC screening (incomplete pelvic FOV / masks)',
    },
    {
        'case_id': 's0003',
        'status': 'previously_rejected',
        'reason': 'Rejected in prior Phase 5/7 QC screening (incomplete pelvic FOV / masks)',
    },
    {
        'case_id': 's0004',
        'status': 'existing_cohort',
        'reason': 'Included in existing N=3 Phase 8 cohort (data/output/phase8_ablation/s0004)',
    },
    {
        'case_id': 's0005',
        'status': 'previously_rejected',
        'reason': 'Rejected in prior Phase 5/7 QC screening (incomplete pelvic FOV / masks)',
    },
    {
        'case_id': 's0006',
        'status': 'existing_cohort',
        'reason': 'Included in existing N=3 Phase 8 cohort (data/output/phase8_ablation/s0006)',
    },
    {
        'case_id': 's0614',
        'status': 'reference_atlas',
        'reason': 'Fixed reference atlas (s_atlas_ref); excluded from target evaluation cohort',
    },
]


def normalize_nifti_units_bytes(
    data: bytes,
    original_backup_path: Path | None = None,
) -> tuple[bytes, int, str]:
    """Declare mm units on byte 123 when TotalSegmentator leaves xyzt_units=0.

    Matches `scripts/fetch_real_patient.py` verbatim: preserves original bytes in
    cache when modifying byte 123, and performs no affine or voxel resampling.
    """
    raw = bytearray(gzip.decompress(data))
    source_units = raw[123] & 7
    if source_units == 0:
        if original_backup_path is not None:
            original_backup_path.parent.mkdir(parents=True, exist_ok=True)
            original_backup_path.write_bytes(data)
        raw[123] = (raw[123] & 248) | 2
        normalized = gzip.compress(bytes(raw), mtime=0)
        return (
            normalized,
            source_units,
            'declare mm under dataset convention; original bytes retained; only header byte 123 changes',
        )
    if source_units == 2:
        return data, source_units, 'none'
    raise ValueError(f'Unexpected source spatial units code: {source_units}')


def prescreen_masks_from_dir(
    staging_dir: Path,
    structures: list[str] | tuple[str, ...] = STRUCTURES,
    min_voxels: int = MIN_FOREGROUND_VOXELS,
    min_width_mm: float = PELVIS_WIDTH_MIN_MM,
    max_width_mm: float = PELVIS_WIDTH_MAX_MM,
) -> dict:
    """QC-screen the 15 segmentation masks before downloading the large CT volume."""
    staging_dir = Path(staging_dir)
    counts: dict[str, int] = {}
    small: list[str] = []
    bounds: list[np.ndarray] = []

    for name in structures:
        path = staging_dir / 'segmentations' / f'{name}.nii.gz'
        if not path.exists():
            return {
                'passed': False,
                'reason': f'Missing segmentation mask: {name}',
                'pelvis_width_ras_mm': None,
                'min_foreground_voxels': 0,
                'empty_or_small_structures': [name],
                'foreground_voxels': counts,
            }
        image = nib.load(path)
        mask = np.asarray(image.dataobj)
        points = np.argwhere(mask > 0)
        n_pts = int(len(points))
        counts[name] = n_pts
        if n_pts < min_voxels:
            small.append(name)
        elif name in ('hip_left', 'hip_right', 'sacrum'):
            bounds.append(nib.affines.apply_affine(image.affine, points))

    min_count = min(counts.values()) if counts else 0
    if small:
        return {
            'passed': False,
            'reason': f'Empty or insufficient foreground voxels (<{min_voxels}): {", ".join(small)}',
            'pelvis_width_ras_mm': None,
            'min_foreground_voxels': min_count,
            'empty_or_small_structures': small,
            'foreground_voxels': counts,
        }

    width = float(np.ptp(np.vstack(bounds)[:, 0]))
    if not (min_width_mm <= width <= max_width_mm):
        return {
            'passed': False,
            'reason': (
                f'Pelvic RAS width {width:.2f} mm outside requested '
                f'{min_width_mm:.0f}-{max_width_mm:.0f} mm QC window'
            ),
            'pelvis_width_ras_mm': width,
            'min_foreground_voxels': min_count,
            'empty_or_small_structures': [],
            'foreground_voxels': counts,
        }

    return {
        'passed': True,
        'reason': 'Passed 15-mask presence/volume and pelvic RAS width pre-screen',
        'pelvis_width_ras_mm': width,
        'min_foreground_voxels': min_count,
        'empty_or_small_structures': [],
        'foreground_voxels': counts,
    }


def _verify_existing_raw_case(case_id: str, destination: Path) -> dict:
    """Verify an already-fetched raw clinical case against its provenance hashes and QC."""
    prov = json.loads((destination / 'sample_provenance.json').read_text())
    if prov.get('source_case_id') != case_id or prov.get('synthetic') is not False:
        raise ValueError(f'Existing clinical case provenance differs for {case_id}')
    for asset in prov['files']:
        digest = hashlib.sha256((destination / asset['path']).read_bytes()).hexdigest()
        if digest != asset['sha256']:
            raise ValueError(f'Existing clinical data hash differs for {case_id}/{asset["path"]}')
    validation = validate_case(destination)
    return {'provenance': prov, 'validation': validation}


def screen_and_fetch_candidates(
    target_new: int = 4,
    scan_start: int = 7,
    scan_end: int = 35,
    record: str = DEFAULT_RECORD,
    root: Path = ROOT,
    output_root: Path = DEFAULT_OUTPUT,
    budget_bytes: int = DEFAULT_RANGE_BUDGET_BYTES,
) -> dict:
    """Scan TotalSegmentator v2 IDs via HTTP 206, qualify `target_new` cases, and write `selection_notes.json`."""
    root = Path(root)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    cache = root / 'data/download_cache/totalsegmentator'
    cache.mkdir(parents=True, exist_ok=True)

    metadata_path = cache / f'record_{record}.json'
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
    else:
        with urllib.request.urlopen(f'https://zenodo.org/api/records/{record}', timeout=40) as response:
            metadata = json.load(response)
        metadata_path.write_text(json.dumps(metadata, indent=2))
    if metadata['metadata'].get('license', {}).get('id') != 'cc-by-4.0':
        raise ValueError('Unexpected dataset license; inspect provenance')

    archive = next(f for f in metadata['files'] if f['key'].endswith('.zip'))
    reader = RangeZIP(archive['links']['self'], archive['size'], cache / 'ranges', budget=budget_bytes)
    zf = zipfile.ZipFile(reader)

    accepted_new: list[str] = []
    scanned_records: list[dict] = []

    for idx in range(scan_start, scan_end + 1):
        if len(accepted_new) >= target_new:
            break
        case_id = f's{idx:04d}'
        if case_id in PROTECTED_CASE_IDS:
            scanned_records.append(
                {
                    'case_id': case_id,
                    'status': 'skipped_protected',
                    'reason': 'Protected existing cohort or reference atlas ID',
                }
            )
            continue

        destination = root / 'data/raw_patient' / case_id
        if (destination / 'sample_provenance.json').exists():
            verified = _verify_existing_raw_case(case_id, destination)
            val = verified['validation']
            accepted_new.append(case_id)
            scanned_records.append(
                {
                    'case_id': case_id,
                    'status': 'accepted',
                    'reason': 'Already fetched and verified against SHA256 provenance and strict QC',
                    'pelvis_width_ras_mm': round(float(val['pelvis_width_ras_mm']), 3),
                    'min_foreground_voxels': int(min(val['foreground_voxels'].values())),
                    'ct_shape': list(val['ct_shape']),
                    'resumed_from_disk': True,
                }
            )
            print(json.dumps({'stage': 'candidate_resumed', 'case_id': case_id}), flush=True)
            continue

        # Step 1: Zero-network ZIP central-directory check for all 15 masks + CT
        required_rel = [*(f'segmentations/{n}.nii.gz' for n in STRUCTURES), 'ct.nii.gz']
        missing_members: list[str] = []
        oversized_members: list[str] = []
        infos: dict[str, zipfile.ZipInfo] = {}
        for rel in required_rel:
            member_name = f'{case_id}/{rel}'
            try:
                info = zf.getinfo(member_name)
            except KeyError:
                missing_members.append(rel)
                continue
            if info.compress_size > MAX_COMPRESSED_BYTES or info.file_size > MAX_UNCOMPRESSED_BYTES:
                oversized_members.append(
                    f'{rel} (compressed={info.compress_size}, raw={info.file_size})'
                )
            infos[rel] = info

        if missing_members:
            scanned_records.append(
                {
                    'case_id': case_id,
                    'status': 'rejected',
                    'stage': 'zip_central_directory',
                    'reason': f'Missing required ZIP members: {", ".join(missing_members[:5])}',
                }
            )
            continue
        if oversized_members:
            scanned_records.append(
                {
                    'case_id': case_id,
                    'status': 'rejected',
                    'stage': 'zip_central_directory',
                    'reason': f'Member exceeds lightweight budget: {", ".join(oversized_members)}',
                }
            )
            continue

        # Step 2: Download only the 15 small segmentation masks and run QC pre-screen
        staging = destination.with_name(f'.{case_id}.partial')
        if staging.exists():
            shutil.rmtree(staging)
        (staging / 'segmentations').mkdir(parents=True, exist_ok=True)
        files: list[dict] = []

        try:
            for name in STRUCTURES:
                rel = f'segmentations/{name}.nii.gz'
                member = infos[rel]
                raw_bytes = zf.read(member)
                source_hash = hashlib.sha256(raw_bytes).hexdigest()
                backup_path = cache / 'original_members' / case_id / rel
                norm_bytes, source_units, norm_note = normalize_nifti_units_bytes(raw_bytes, backup_path)
                out_path = staging / rel
                out_path.write_bytes(norm_bytes)
                files.append(
                    {
                        'path': rel,
                        'zip_member': member.filename,
                        'sha256': hashlib.sha256(norm_bytes).hexdigest(),
                        'source_sha256': source_hash,
                        'source_spatial_units_code': source_units,
                        'normalization': norm_note,
                        'crc32': f'{member.CRC:08x}',
                        'compressed_bytes': member.compress_size,
                        'bytes': len(norm_bytes),
                    }
                )

            pre = prescreen_masks_from_dir(staging)
            if not pre['passed']:
                shutil.rmtree(staging, ignore_errors=True)
                scanned_records.append(
                    {
                        'case_id': case_id,
                        'status': 'rejected',
                        'stage': 'mask_prescreen',
                        'reason': pre['reason'],
                        'pelvis_width_ras_mm': (
                            round(float(pre['pelvis_width_ras_mm']), 3)
                            if pre['pelvis_width_ras_mm'] is not None
                            else None
                        ),
                        'min_foreground_voxels': int(pre['min_foreground_voxels']),
                        'empty_or_small_structures': pre['empty_or_small_structures'],
                    }
                )
                print(
                    json.dumps({'stage': 'candidate_rejected', 'case_id': case_id, 'reason': pre['reason']}),
                    flush=True,
                )
                continue

            # Step 3: Masks passed QC — fetch ct.nii.gz via HTTP 206 and validate full alignment
            ct_rel = 'ct.nii.gz'
            ct_member = infos[ct_rel]
            ct_raw = zf.read(ct_member)
            ct_source_hash = hashlib.sha256(ct_raw).hexdigest()
            ct_backup = cache / 'original_members' / case_id / ct_rel
            ct_norm, ct_units, ct_norm_note = normalize_nifti_units_bytes(ct_raw, ct_backup)
            ct_out = staging / ct_rel
            ct_out.write_bytes(ct_norm)
            files.append(
                {
                    'path': ct_rel,
                    'zip_member': ct_member.filename,
                    'sha256': hashlib.sha256(ct_norm).hexdigest(),
                    'source_sha256': ct_source_hash,
                    'source_spatial_units_code': ct_units,
                    'normalization': ct_norm_note,
                    'crc32': f'{ct_member.CRC:08x}',
                    'compressed_bytes': ct_member.compress_size,
                    'bytes': len(ct_norm),
                }
            )

            from nibabel.processing import resample_from_to

            ct = nib.load(ct_out)
            for asset in files:
                p = staging / asset['path']
                img = nib.load(p)
                if asset['path'] != 'ct.nii.gz' and (
                    img.shape != ct.shape or not np.allclose(img.affine, ct.affine, atol=1e-6, rtol=0)
                ):
                    asset['native_grid_resampling'] = {
                        'method': 'explicit nearest-neighbor through source/CT world affines',
                        'source_shape': list(img.shape),
                        'source_affine': img.affine.tolist(),
                        'target_affine': ct.affine.tolist(),
                    }
                    aligned = resample_from_to(img, (ct.shape, ct.affine), order=0)
                    nib.save(aligned, p)
                asset['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
                asset['bytes'] = p.stat().st_size

            validation = validate_case(staging)
            prov = {
                'synthetic': False,
                'case_id': case_id,
                'source_case_id': case_id,
                'record': record,
                'doi': metadata.get('doi'),
                'source_url': f'https://zenodo.org/records/{record}',
                'archive': archive['key'],
                'license': 'CC-BY-4.0',
                'attribution': 'Wasserthal et al., TotalSegmentator public dataset',
                'selection': (
                    'Sequential scan from s0007 independent of registration scores; '
                    'reject if any of 15 required masks <100 voxels, oversized, or pelvic RAS width outside 220-340 mm'
                ),
                'files': files,
                'validation': validation,
            }
            (staging / 'sample_provenance.json').write_text(json.dumps(prov, indent=2))
            staging.rename(destination)
            accepted_new.append(case_id)
            scanned_records.append(
                {
                    'case_id': case_id,
                    'status': 'accepted',
                    'stage': 'full_qc_validation',
                    'reason': 'Passed all 15-mask presence/volume, pelvic RAS width (220-340 mm), and CT/mask grid alignment QC',
                    'pelvis_width_ras_mm': round(float(validation['pelvis_width_ras_mm']), 3),
                    'min_foreground_voxels': int(min(validation['foreground_voxels'].values())),
                    'ct_shape': list(validation['ct_shape']),
                    'ct_compressed_bytes': int(ct_member.compress_size),
                    'resumed_from_disk': False,
                }
            )
            print(
                json.dumps(
                    {
                        'stage': 'candidate_accepted',
                        'case_id': case_id,
                        'pelvis_width_ras_mm': round(float(validation['pelvis_width_ras_mm']), 2),
                        'ct_shape': list(validation['ct_shape']),
                        'accepted_count': len(accepted_new),
                    }
                ),
                flush=True,
            )
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            scanned_records.append(
                {
                    'case_id': case_id,
                    'status': 'rejected',
                    'stage': 'fetch_or_validation_error',
                    'reason': str(exc),
                }
            )
            print(
                json.dumps({'stage': 'candidate_rejected', 'case_id': case_id, 'reason': str(exc)}),
                flush=True,
            )

    notes = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'recorded_before_registration': True,
        'selection_policy': (
            'Purely pre-registration QC selection from sequential TotalSegmentator v2 IDs '
            f'(s{scan_start:04d}..s{scan_end:04d}): all 15 target masks present with >= {MIN_FOREGROUND_VOXELS} '
            f'foreground voxels, pelvic RAS width in [{PELVIS_WIDTH_MIN_MM:.0f}, {PELVIS_WIDTH_MAX_MM:.0f}] mm, '
            'valid mm units and CT/mask world-affine alignment, lightweight HTTP-206 member budget.'
        ),
        'record': record,
        'archive': archive['key'],
        'whole_archive_downloaded': False,
        'network_bytes_this_run': int(reader.transferred),
        'http_range_request_count': len(reader.requests),
        'existing_cohort_cases': list(EXISTING_COHORT_CASES),
        'reference_atlas': 's0614',
        'prior_history': PRIOR_CANDIDATE_HISTORY,
        'scan_range': [f's{scan_start:04d}', f's{scan_end:04d}'],
        'target_new_cases': int(target_new),
        'accepted_new_cases': accepted_new,
        'rejected_candidates': [r['case_id'] for r in scanned_records if r['status'] == 'rejected'],
        'total_cohort_cases': list(EXISTING_COHORT_CASES) + accepted_new,
        'scanned_candidates': scanned_records,
    }
    notes_path = output_root / 'selection_notes.json'
    notes_path.write_text(json.dumps(notes, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                'stage': 'selection_notes_written',
                'path': str(notes_path),
                'accepted_new_cases': accepted_new,
                'rejected_count': len(notes['rejected_candidates']),
                'network_mb_this_run': round(reader.transferred / 1024 ** 2, 3),
            }
        ),
        flush=True,
    )
    return notes


def _run_single_case_worker(
    case_id: str,
    root_str: str,
    output_root_str: str,
    atlas_str: str,
    bone_iterations: int,
    stage2_iterations: int,
) -> dict:
    """Top-level picklable worker wrapper for parallel case execution."""
    return run_case(
        case_id=case_id,
        root=Path(root_str),
        output_root=Path(output_root_str),
        atlas_metadata_path=Path(atlas_str),
        bone_iterations=bone_iterations,
        stage2_iterations=stage2_iterations,
    )


def run_cohort_cases(
    cases: list[str],
    root: Path = ROOT,
    output_root: Path = DEFAULT_OUTPUT,
    atlas_metadata_path: Path = DEFAULT_ATLAS,
    bone_iterations: int = 240,
    stage2_iterations: int = 250,
    workers: int = 1,
) -> dict[str, dict]:
    """Run (or resume) the Phase 8 pipeline for each new case, optionally in parallel."""
    root = Path(root)
    output_root = Path(output_root)
    atlas_metadata_path = Path(atlas_metadata_path)
    results: dict[str, dict] = {}
    pending: list[str] = []

    for cid in cases:
        if cid in PROTECTED_CASE_IDS:
            raise ValueError(f'Refusing to run or overwrite protected case ID: {cid}')
        existing_report = output_root / cid / 'real_benchmark_metrics.json'
        if existing_report.exists():
            results[cid] = json.loads(existing_report.read_text())
            print(json.dumps({'stage': 'case_resumed_complete', 'case_id': cid}), flush=True)
        else:
            pending.append(cid)

    if not pending:
        return results

    if workers <= 1 or len(pending) == 1:
        for cid in pending:
            results[cid] = run_case(
                case_id=cid,
                root=root,
                output_root=output_root,
                atlas_metadata_path=atlas_metadata_path,
                bone_iterations=bone_iterations,
                stage2_iterations=stage2_iterations,
            )
    else:
        max_workers = min(workers, len(pending))
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    _run_single_case_worker,
                    cid,
                    str(root),
                    str(output_root),
                    str(atlas_metadata_path),
                    bone_iterations,
                    stage2_iterations,
                ): cid
                for cid in pending
            }
            for fut in as_completed(future_map):
                cid = future_map[fut]
                results[cid] = fut.result()

    return results


def _extract_anchor_rmse(report: dict) -> dict[str, float]:
    """Extract max candidate anchor RMSE (mm) for Weak and Full modes."""
    weak_max = float(
        report['synthesis_comparison']['weak']['stage']['summary']['muscles_geometry']['max_anchor_rmse_mm']
    )
    full_max = float(
        report['synthesis_comparison']['full']['stage']['summary']['muscles_geometry']['max_anchor_rmse_mm']
    )
    return {
        'weak_max_anchor_rmse_mm': weak_max,
        'full_max_anchor_rmse_mm': full_max,
    }


def aggregate_phase8_cohort(
    case_reports: dict[str, dict],
    existing_cases: list[str] | tuple[str, ...] = EXISTING_COHORT_CASES,
    selection_notes: dict | None = None,
) -> dict:
    """Aggregate all N>=6 Phase 8 cases into unified cohort metrics."""
    summary = aggregate_cohort(case_reports)
    case_ids = summary['cases']
    existing_set = set(existing_cases)

    summary['phase'] = 8
    summary['pipeline'] = (
        'Phase 8: bidirectional bone_refine.py + local weighted TPS + '
        'Phase 8 stage2_diff_refine.py (belly-weighted Stage-1 prior & 3D Gaussian clearance)'
    )
    summary['existing_cases'] = [c for c in case_ids if c in existing_set]
    summary['new_cases'] = [c for c in case_ids if c not in existing_set]

    for cid in case_ids:
        rmses = _extract_anchor_rmse(case_reports[cid])
        summary['per_case'][cid]['invariants'].update(rmses)
        summary['per_case'][cid]['invariants']['both_modes_anchor_rmse_below_1mm'] = (
            rmses['weak_max_anchor_rmse_mm'] < 1.0 and rmses['full_max_anchor_rmse_mm'] < 1.0
        )

    summary['all_anchor_rmse_below_1mm'] = all(
        summary['per_case'][cid]['invariants']['both_modes_anchor_rmse_below_1mm'] for cid in case_ids
    )
    summary['all_cases_all_bones_target_met'] = (
        len(summary['cohort_bones']['cases_all_bones_target_met']) == len(case_ids)
    )

    if selection_notes is not None:
        summary['selection_summary'] = {
            'recorded_before_registration': bool(selection_notes.get('recorded_before_registration', False)),
            'scan_range': selection_notes.get('scan_range'),
            'accepted_new_cases': selection_notes.get('accepted_new_cases', []),
            'rejected_candidates': selection_notes.get('rejected_candidates', []),
            'n_scanned': len(selection_notes.get('scanned_candidates', [])),
        }

    summary['limitations'] = [
        (
            f'Descriptive clinical cohort (N={len(case_ids)} target cases from one fixed reference atlas s0614); '
            'Mean ± Sample SD [ddof=1] and Median [IQR] only, no population significance tests or 95% CIs.'
        ),
        'Weak mode withholds bilateral gluteus medius and gluteus minimus during optimization; full mode observes all 15 structures as an upper-bound comparator.',
        'Candidate attachment anchors are geometric bone-proximity proxies, not independently annotated anatomical entheses.',
        'All scanned/rejected candidates were screened purely on pre-registration QC criteria before any registration.',
        'Any unmet per-bone DSC < 0.88, residual protected belly contact, or attachment/transition triangle contact is reported transparently without suppression.',
        'All endpoint mesh F/UV arrays are unchanged; continuous-time volumetric injectivity is not proven.',
    ]
    return summary


def render_phase8_cohort_report(summary: dict, selection_notes: dict | None = None) -> str:
    """Render a comprehensive, honest Markdown benchmark report for the N>=6 Phase 8 cohort."""
    case_ids = summary['cases']
    existing_ids = summary.get('existing_cases', [])
    new_ids = summary.get('new_cases', [])

    lines = [
        f"# Phase 8 Expanded Clinical Cohort Benchmark Report (N={summary['n_cases']})",
        '',
        f"- **Reference atlas**: `{summary['reference_atlas']}` (TotalSegmentator v2 real CT)",
        f"- **Target clinical cohort (N={summary['n_cases']})**: {', '.join(f'`{c}`' for c in case_ids)}",
        f"  - Existing Phase 8 cases (`data/output/phase8_ablation/`): {', '.join(f'`{c}`' for c in existing_ids) if existing_ids else 'none'}",
        f"  - Newly qualified cases (`data/output/phase8_cohort/`): {', '.join(f'`{c}`' for c in new_ids) if new_ids else 'none'}",
        f"- **Pipeline**: {summary.get('pipeline', 'Phase 8')}",
        '- **Statistics**: Descriptive only (Mean ± Sample SD [ddof=1], Median [IQR]); no population significance tests or p-values.',
        '- **Supervision protocol**: Weak mode withholds bilateral `gluteus_medius` and `gluteus_minimus` during optimization (`input_isolation_audit.json`); Full mode observes all 15 structures.',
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
        lines.append(f"| {g} | " + ' | '.join(cells) + ' |')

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
        lines.append(f"| {g} | " + ' | '.join(cells) + ' |')

    lines += [
        '',
        '## 3. Paired Deltas: Weak vs Local TPS & Full vs Weak',
        '',
        '| Group | Role in Weak | Weak − Local TPS DSC (Mean ± SD / Median [IQR]) | Weak − Local TPS HD95 mm (Mean ± SD) | Full − Weak DSC (Mean ± SD) |',
        '|---|---|---:|---:|---:|',
    ]
    role_map = {
        'bones': 'Observed (Stage 1)',
        'gluteus_maximus': 'Observed',
        'gluteus_medius': 'Held-out (unobserved)',
        'gluteus_minimus': 'Held-out (unobserved)',
        'iliopsoas': 'Observed',
    }
    for g in GROUPS:
        d_wt_dsc = summary['paired_differences']['Weak minus Local TPS'][g]['dice']
        d_wt_hd = summary['paired_differences']['Weak minus Local TPS'][g]['hd95_mm']
        d_fw_dsc = summary['paired_differences']['Full minus Weak'][g]['dice']
        lines.append(
            f"| {g} | {role_map[g]} | "
            f"{d_wt_dsc['mean']:+.4f} ± {d_wt_dsc['sd']:.4f} / {d_wt_dsc['median']:+.4f} [{d_wt_dsc['iqr']:.4f}] | "
            f"{d_wt_hd['mean']:+.2f} ± {d_wt_hd['sd']:.2f} | "
            f"{d_fw_dsc['mean']:+.4f} ± {d_fw_dsc['sd']:.4f} |"
        )

    lines += [
        '',
        '## 4. Per-Case Native-Grid DSC & HD95 Breakdown',
        '',
        '| Case | Group | Before DSC | Local TPS DSC | Weak DSC | Full DSC | Δ(Weak−TPS) DSC | Weak HD95 (mm) | Full HD95 (mm) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cid in case_ids:
        pc = summary['per_case'][cid]['methods']
        for g in GROUPS:
            w_dsc = pc['Weak'][g]['dice']
            t_dsc = pc['Local TPS'][g]['dice']
            w_hd = f"{pc['Weak'][g]['hd95_mm']:.2f}" if pc['Weak'][g]['hd95_mm'] is not None else '—'
            f_hd = f"{pc['Full'][g]['hd95_mm']:.2f}" if pc['Full'][g]['hd95_mm'] is not None else '—'
            lines.append(
                f"| {cid} | {g} | {pc['Before'][g]['dice']:.4f} | {t_dsc:.4f} | "
                f"{w_dsc:.4f} | {pc['Full'][g]['dice']:.4f} | {w_dsc - t_dsc:+.4f} | {w_hd} | {f_hd} |"
            )

    lines += [
        '',
        '## 5. Per-Bone Native-Grid DSC Breakdown (Target >= 0.88)',
        '',
        '| Bone | ' + ' | '.join(case_ids) + ' | Cohort Mean ± SD | Cohort Median [IQR] |',
        '|---|' + '---:|' * len(case_ids) + '---:|---:|',
    ]
    for b in BONES:
        vals = [f"{summary['per_case'][cid]['bone_precision']['per_structure_dsc'][b]:.4f}" for cid in case_ids]
        st = summary['cohort_bones']['per_structure_dsc'][b]
        lines.append(f"| {b} | " + ' | '.join(vals) + f" | {_fmt_mean_sd(st)} | {_fmt_med_iqr(st)} |")
    macro_vals = [f"{summary['per_case'][cid]['bone_precision']['macro_dsc']:.4f}" for cid in case_ids]
    macro_st = summary['cohort_bones']['macro_dsc']
    lines.append(
        '| **Macro (7 bones)** | '
        + ' | '.join(f'**{v}**' for v in macro_vals)
        + f' | **{_fmt_mean_sd(macro_st)}** | **{_fmt_med_iqr(macro_st)}** |'
    )
    all_met_vals = [str(summary['per_case'][cid]['bone_precision']['all_bones_target_met']) for cid in case_ids]
    lines.append('| **all_bones_target_met** | ' + ' | '.join(all_met_vals) + ' | — | — |')

    lines += [
        '',
        '## 6. Scientific Invariants & Feasibility Audit',
        '',
        '| Case | Weak Isolated | Affine Err (mm) | 15 Labels | Topology Exact | Max Anchor RMSE (Weak / Full mm) | Belly Pen = 0 | Weak Belly / Trans Contacts | Full Belly / Trans Contacts |',
        '|---|---|---|---|---|---:|---|---:|---:|',
    ]
    for cid in case_ids:
        inv = summary['per_case'][cid]['invariants']
        lines.append(
            f"| {cid} | {inv['weak_held_out_isolated']} | {inv['affine_max_abs_error_mm']:.6f} | "
            f"{inv['complete_label_set']} | {inv['topology_exact']} | "
            f"{inv['weak_max_anchor_rmse_mm']:.4f} / {inv['full_max_anchor_rmse_mm']:.4f} | "
            f"{inv['belly_penetration_zero']} | "
            f"{inv['weak_protected_belly_triangle_contacts']} / {inv['weak_attachment_transition_triangle_contacts']} | "
            f"{inv['full_protected_belly_triangle_contacts']} / {inv['full_attachment_transition_triangle_contacts']} |"
        )

    if selection_notes is not None:
        lines += [
            '',
            '## 7. Pre-Registration Candidate QC Selection Summary (`selection_notes.json`)',
            '',
            f"- **Scan range**: `{selection_notes['scan_range'][0]}` to `{selection_notes['scan_range'][1]}`",
            f"- **Accepted new cases ({len(selection_notes['accepted_new_cases'])})**: {', '.join(f'`{c}`' for c in selection_notes['accepted_new_cases'])}",
            f"- **Rejected candidates ({len(selection_notes['rejected_candidates'])})**: {', '.join(f'`{c}`' for c in selection_notes['rejected_candidates']) if selection_notes['rejected_candidates'] else 'none'}",
            '',
            '| Candidate | Status | Pelvis Width (mm) | Min Mask Voxels | Reason |',
            '|---|---|---:|---:|---|',
        ]
        for rec in selection_notes.get('scanned_candidates', []):
            pw = f"{rec['pelvis_width_ras_mm']:.1f}" if rec.get('pelvis_width_ras_mm') is not None else '—'
            mv = str(rec['min_foreground_voxels']) if rec.get('min_foreground_voxels') is not None else '—'
            lines.append(f"| {rec['case_id']} | {rec['status']} | {pw} | {mv} | {rec['reason']} |")

    lines += ['', '## 8. Honest Findings & Limitations', '']
    for cid in case_ids:
        bp = summary['per_case'][cid]['bone_precision']
        inv = summary['per_case'][cid]['invariants']
        below = [f"{b} ({v:.4f})" for b, v in bp['per_structure_dsc'].items() if v < bp['target']]
        if below:
            lines.append(
                f"- `{cid}`: **per-bone 0.88 target UNMET** on: {', '.join(below)} (macro DSC {bp['macro_dsc']:.4f})."
            )
        else:
            lines.append(f"- `{cid}`: all 7 bones meet >= 0.88 target (macro DSC {bp['macro_dsc']:.4f}).")
        if (
            not inv['belly_penetration_zero']
            or inv['weak_protected_belly_triangle_contacts'] > 0
            or inv['full_protected_belly_triangle_contacts'] > 0
        ):
            lines.append(
                f"- `{cid}`: **residual protected belly clearance target UNMET** "
                f"(belly_penetration_zero={inv['belly_penetration_zero']}, "
                f"weak protected belly contacts={inv['weak_protected_belly_triangle_contacts']}, "
                f"full protected belly contacts={inv['full_protected_belly_triangle_contacts']})."
            )
        if not inv['both_modes_anchor_rmse_below_1mm']:
            lines.append(
                f"- `{cid}`: **candidate anchor RMSE >= 1.0 mm** "
                f"(Weak {inv['weak_max_anchor_rmse_mm']:.4f} mm, Full {inv['full_max_anchor_rmse_mm']:.4f} mm)."
            )
    for group in ('gluteus_medius', 'gluteus_minimus'):
        delta = summary['paired_differences']['Weak minus Local TPS'][group]['dice']
        lines.append(
            f"- Held-out `{group}` Weak minus Local TPS DSC across N={summary['n_cases']}: "
            f"mean {delta['mean']:+.4f} ± {delta['sd']:.4f}, median {delta['median']:+.4f} [IQR {delta['iqr']:.4f}]."
        )
    for lim in summary['limitations']:
        lines.append(f'- {lim}')
    return '\n'.join(lines) + '\n'


def build_and_write_cohort_outputs(
    new_cases: list[str] | None = None,
    existing_cases: list[str] | tuple[str, ...] = EXISTING_COHORT_CASES,
    existing_root: Path = DEFAULT_PHASE8_EXISTING,
    cohort_root: Path = DEFAULT_OUTPUT,
) -> dict:
    """Load existing Phase 8 cases + newly completed cases and write cohort JSON & Markdown."""
    existing_root = Path(existing_root)
    cohort_root = Path(cohort_root)
    notes_path = cohort_root / 'selection_notes.json'
    selection_notes = json.loads(notes_path.read_text()) if notes_path.exists() else None

    if new_cases is None:
        if selection_notes is not None and selection_notes.get('accepted_new_cases'):
            new_cases = list(selection_notes['accepted_new_cases'])
        else:
            new_cases = sorted(
                p.name
                for p in cohort_root.iterdir()
                if p.is_dir()
                and p.name not in existing_cases
                and (p / 'real_benchmark_metrics.json').exists()
            )

    case_reports: dict[str, dict] = {}
    for cid in existing_cases:
        path = existing_root / cid / 'real_benchmark_metrics.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing existing Phase 8 report for {cid}: {path}')
        case_reports[cid] = json.loads(path.read_text())

    for cid in new_cases:
        path = cohort_root / cid / 'real_benchmark_metrics.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing new Phase 8 cohort report for {cid}: {path}')
        case_reports[cid] = json.loads(path.read_text())

    summary = aggregate_phase8_cohort(
        case_reports,
        existing_cases=existing_cases,
        selection_notes=selection_notes,
    )
    cohort_root.mkdir(parents=True, exist_ok=True)
    (cohort_root / 'cohort_metrics.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    )
    (cohort_root / 'cohort_report.md').write_text(
        render_phase8_cohort_report(summary, selection_notes=selection_notes)
    )
    print(
        json.dumps(
            {
                'stage': 'phase8_cohort_aggregation_complete',
                'n_cases': summary['n_cases'],
                'cases': summary['cases'],
                'all_integrity_invariants_met': summary['all_integrity_invariants_met'],
                'all_belly_clearance_targets_met': summary['all_belly_clearance_targets_met'],
                'all_anchor_rmse_below_1mm': summary['all_anchor_rmse_below_1mm'],
                'cohort_metrics': str(cohort_root / 'cohort_metrics.json'),
                'cohort_report': str(cohort_root / 'cohort_report.md'),
            }
        ),
        flush=True,
    )
    return summary


def self_test() -> None:
    """Verify QC pre-screening, unit normalization, and N=6 cohort aggregation/honesty."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        seg = d / 'segmentations'
        seg.mkdir(parents=True)
        affine = np.diag([2.0, 2.0, 2.0, 1.0])

        # Build synthetic 15 masks with pelvis spanning x in [10..150] voxels -> 280 mm (valid 220-340 mm)
        for name in STRUCTURES:
            arr = np.zeros((160, 40, 40), dtype=np.uint8)
            if name == 'hip_left':
                arr[10:20, 10:20, 10:20] = 1
            elif name == 'hip_right':
                arr[140:150, 10:20, 10:20] = 1
            elif name == 'sacrum':
                arr[75:85, 10:20, 10:20] = 1
            else:
                arr[50:60, 10:20, 10:20] = 1
            img = nib.Nifti1Image(arr, affine)
            img.header.set_xyzt_units('mm', 'sec')
            nib.save(img, seg / f'{name}.nii.gz')

        ok = prescreen_masks_from_dir(d)
        assert ok['passed'] is True
        assert 220.0 <= ok['pelvis_width_ras_mm'] <= 340.0

        # Empty mask -> rejected
        empty = nib.Nifti1Image(np.zeros((160, 40, 40), dtype=np.uint8), affine)
        nib.save(empty, seg / 'vertebrae_L4.nii.gz')
        bad_empty = prescreen_masks_from_dir(d)
        assert bad_empty['passed'] is False
        assert 'vertebrae_L4' in bad_empty['empty_or_small_structures']

        # Restore L4, narrow pelvis -> rejected
        arr_ok = np.zeros((160, 40, 40), dtype=np.uint8)
        arr_ok[50:60, 10:20, 10:20] = 1
        nib.save(nib.Nifti1Image(arr_ok, affine), seg / 'vertebrae_L4.nii.gz')
        narrow = np.zeros((160, 40, 40), dtype=np.uint8)
        narrow[30:40, 10:20, 10:20] = 1
        nib.save(nib.Nifti1Image(narrow, affine), seg / 'hip_right.nii.gz')
        bad_width = prescreen_masks_from_dir(d)
        assert bad_width['passed'] is False
        assert bad_width['pelvis_width_ras_mm'] < 220.0

        # Unit normalization byte 123 check
        raw_img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), np.eye(4))
        raw_img.header['xyzt_units'] = 0
        raw_path = d / 'u0.nii.gz'
        nib.save(raw_img, raw_path)
        norm_bytes, code, _ = normalize_nifti_units_bytes(raw_path.read_bytes(), d / 'orig.nii.gz')
        assert code == 0 and (d / 'orig.nii.gz').exists()
        norm_path = d / 'u2.nii.gz'
        norm_path.write_bytes(norm_bytes)
        assert nib.load(norm_path).header.get_xyzt_units()[0] == 'mm'

    # Synthetic N=6 aggregation + honest reporting of unmet bone/belly targets
    def _mock_case(cid: str, offset: float, fail_bone: bool = False, fail_belly: bool = False) -> dict:
        def _grp(base: float) -> dict:
            return {
                g: {
                    'dice': min(0.99, base + i * 0.01 + offset),
                    'jaccard': min(0.98, base - 0.04 + i * 0.01 + offset),
                    'hd95_mm': max(0.5, 10.0 - base * 5.0 - offset * 8.0),
                    'anchor_rmse_mm': None if g == 'bones' else 0.05,
                    'estimated_folding_rate': None if g == 'bones' else 0.0,
                }
                for i, g in enumerate(GROUPS)
            }

        bones = {b: 0.94 + offset for b in BONES}
        if fail_bone:
            bones['vertebrae_L4'] = 0.85
        macro = sum(bones.values()) / len(bones)
        return {
            'case_id': cid,
            'source_case_id': 's0614',
            'ct_shape': [100, 100, 100],
            'anatomy_groups': {'Before (Unregistered)': _grp(0.05)},
            'synthesis_comparison': {
                'tps': {'groups': _grp(0.75)},
                'weak': {
                    'groups': _grp(0.76),
                    'stage': {'summary': {'muscles_geometry': {'max_anchor_rmse_mm': 0.04}}},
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
                        'protected_belly_triangle_contacts': 3 if fail_belly else 0,
                        'attachment_transition_triangle_contacts': 10,
                    },
                },
                'full': {
                    'groups': _grp(0.91),
                    'stage': {'summary': {'muscles_geometry': {'max_anchor_rmse_mm': 0.03}}},
                    'experiment': {
                        'registration_mesh_ids': list(STRUCTURES),
                        'evaluation_only_mesh_ids': [],
                    },
                    'surface_pair_audit': {
                        'protected_belly_triangle_contacts': 0,
                        'attachment_transition_triangle_contacts': 8,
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
                'belly_penetration_zero': not fail_belly,
                'all_anchor_rmse_below_1mm': True,
                'no_abnormal_final_volume_collapse': True,
            },
        }

    cases = {
        's0001': _mock_case('s0001', 0.00),
        's0004': _mock_case('s0004', 0.01),
        's0006': _mock_case('s0006', 0.02),
        's0008': _mock_case('s0008', 0.005, fail_bone=True),
        's0010': _mock_case('s0010', 0.015, fail_belly=True),
        's0012': _mock_case('s0012', 0.025),
    }
    summary = aggregate_phase8_cohort(cases)
    assert summary['n_cases'] == 6
    assert summary['all_integrity_invariants_met'] is True
    assert summary['all_belly_clearance_targets_met'] is False
    assert summary['all_cases_all_bones_target_met'] is False
    assert summary['all_anchor_rmse_below_1mm'] is True
    md = render_phase8_cohort_report(summary)
    assert 'per-bone 0.88 target UNMET' in md
    assert 'residual protected belly clearance target UNMET' in md
    print(
        json.dumps(
            {
                'self_test': 'passed',
                'qc_prescreen': True,
                'unit_normalization': True,
                'n6_aggregation_honesty': True,
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-new', type=int, default=4, help='Number of new qualifying cases to collect (default: 4)')
    parser.add_argument('--scan-start', type=int, default=7, help='First TotalSegmentator numeric ID to scan (default: 7 -> s0007)')
    parser.add_argument('--scan-end', type=int, default=35, help='Last numeric ID to scan (default: 35 -> s0035)')
    parser.add_argument('--cases', nargs='+', default=None, help='Explicit new case IDs to run (skips candidate scanning)')
    parser.add_argument('--workers', type=int, default=2, help='Parallel case workers (default: 2)')
    parser.add_argument('--bone-iterations', type=int, default=240)
    parser.add_argument('--stage2-iterations', type=int, default=250)
    parser.add_argument('--output-root', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--existing-root', default=str(DEFAULT_PHASE8_EXISTING))
    parser.add_argument('--atlas', default=str(DEFAULT_ATLAS))
    parser.add_argument('--screen-only', action='store_true', help='Only screen/fetch candidates and write selection_notes.json')
    parser.add_argument('--aggregate-only', action='store_true', help='Only aggregate existing + completed new cases')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    output_root = Path(args.output_root)
    existing_root = Path(args.existing_root)

    if args.aggregate_only:
        build_and_write_cohort_outputs(
            new_cases=args.cases,
            existing_root=existing_root,
            cohort_root=output_root,
        )
        return

    if args.cases is not None:
        new_cases = list(args.cases)
    else:
        notes = screen_and_fetch_candidates(
            target_new=args.target_new,
            scan_start=args.scan_start,
            scan_end=args.scan_end,
            root=ROOT,
            output_root=output_root,
        )
        new_cases = notes['accepted_new_cases']
        if len(new_cases) < 3:
            raise RuntimeError(
                f'Found only {len(new_cases)} qualifying new cases in s{args.scan_start:04d}..s{args.scan_end:04d}; '
                'expand --scan-end or inspect selection_notes.json'
            )

    if args.screen_only:
        return

    run_cohort_cases(
        cases=new_cases,
        root=ROOT,
        output_root=output_root,
        atlas_metadata_path=Path(args.atlas),
        bone_iterations=args.bone_iterations,
        stage2_iterations=args.stage2_iterations,
        workers=args.workers,
    )
    build_and_write_cohort_outputs(
        new_cases=new_cases,
        existing_root=existing_root,
        cohort_root=output_root,
    )


if __name__ == '__main__':
    main()
