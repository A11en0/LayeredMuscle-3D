"""One-command deterministic synthetic Quickstart demo + web viewer asset sync.

Designed for fresh clones with no pre-existing ``data/`` directory:
  1. Generates the deterministic oblique/reflected synthetic CT + 9 masks and extracts RAS+ anchors.
  2. Builds the synthetic 10-structure layered atlas (7 bones + 3 muscle layers) with frozen topology/UVs.
  3. Runs Stage 1 (paired-bone ICP + 3D polyharmonic r-TPS) and Stage 2 (pure-Torch differentiable refinement).
  4. Exports the verified 4-group RAS+ layered GLB, native-grid uint16 NIfTI labels, and Phase 3 metrics.
  5. Syncs and strictly validates ``web_viewer/public/assets/`` so ``npm run dev --prefix web_viewer`` works immediately.

Run:
  .venv/bin/python scripts/quickstart_demo.py
  .venv/bin/python scripts/quickstart_demo.py --self-test
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _synthetic_paths(root: Path) -> dict[str, Path]:
    return {
        'sample_dir': root / 'data/raw_patient/s0001',
        'ct': root / 'data/raw_patient/s0001/ct.nii.gz',
        'anchors_dir': root / 'data/output/s0001_anchors',
        'atlas_dir': root / 'data/atlas',
        'metadata': root / 'data/atlas/atlas_metadata.json',
        'stage1_dir': root / 'data/output/phase2_stage1',
        'stage2_dir': root / 'data/output/phase2_stage2',
        'glb': root / 'data/output/s0001_layered.glb',
        'labels_nii': root / 'data/output/s0001_layered_muscles.nii.gz',
        'label_map': root / 'data/output/label_map.json',
        'phase3_logs': root / 'data/output/phase3_logs',
        'benchmark': root / 'data/output/phase3_logs/benchmark_metrics.json',
    }


def _clean_synthetic_outputs(paths: dict[str, Path]) -> None:
    """Remove only synthetic quickstart subpaths; never touch clinical outputs."""
    for key in ('sample_dir', 'anchors_dir', 'atlas_dir', 'stage1_dir', 'stage2_dir', 'phase3_logs'):
        if paths[key].exists():
            shutil.rmtree(paths[key])
    for key in ('glb', 'labels_nii', 'label_map'):
        if paths[key].exists():
            paths[key].unlink()


def run_quickstart(
    root: Path = REPO_ROOT,
    iterations: int = 200,
    full_roundtrip: bool = False,
    allow_synthetic_only: bool = False,
    force: bool = False,
) -> dict:
    """Run the deterministic synthetic pipeline under ``root`` and sync web assets."""
    if not 200 <= iterations <= 300:
        raise ValueError('iterations must be between 200 and 300 (Stage 2 contract)')

    root = Path(root).resolve()
    paths = _synthetic_paths(root)
    if force:
        _clean_synthetic_outputs(paths)

    from src.preprocess.extract_patient_anchors import extract_patient_anchors
    from src.preprocess.prepare_atlas import prepare_atlas
    from src.registration.export_glb import export_glb
    from src.registration.phase2_common import load_atlas, load_bundle
    from src.registration.stage1_bone_tps import register_stage1
    from src.registration.stage2_diff_refine import refine_stage2
    from src.voxelize.evaluate_metrics import benchmark
    from scripts.sync_web_assets import sync_all

    started = time.perf_counter()
    timings: dict[str, float] = {}
    skipped: list[str] = []

    # Step 1: Synthetic TotalSegmentator-format CT + masks -> verified RAS+ anchors
    t0 = time.perf_counter()
    if paths['ct'].is_file() and (paths['anchors_dir'] / 'anchors_report.json').is_file():
        skipped.append('extract_patient_anchors')
    else:
        extract_patient_anchors(
            sample_dir=paths['sample_dir'],
            output_dir=paths['anchors_dir'],
            target_faces=8000,
        )
    timings['extract_patient_anchors_s'] = round(time.perf_counter() - t0, 3)

    # Step 2: Synthetic 10-structure layered atlas (7 bones + 3 muscle layers)
    t0 = time.perf_counter()
    if paths['metadata'].is_file():
        skipped.append('prepare_atlas')
    else:
        prepare_atlas(patient_anchors=paths['anchors_dir'], output=paths['atlas_dir'])
    timings['prepare_atlas_s'] = round(time.perf_counter() - t0, 3)

    # Step 3: Stage 1 paired-bone ICP + 3D polyharmonic r-TPS
    t0 = time.perf_counter()
    if (paths['stage1_dir'] / 'anchor_targets.json').is_file():
        skipped.append('stage1_bone_tps')
    else:
        register_stage1(metadata=paths['metadata'], output=paths['stage1_dir'])
    timings['stage1_bone_tps_s'] = round(time.perf_counter() - t0, 3)

    # Step 4: Stage 2 pure-Torch differentiable refinement + attachment-aware clearance
    t0 = time.perf_counter()
    if (paths['stage2_dir'] / 'stage2_report.json').is_file():
        skipped.append('stage2_diff_refine')
    else:
        refine_stage2(
            metadata=paths['metadata'],
            stage1_dir=paths['stage1_dir'],
            output=paths['stage2_dir'],
            iterations=iterations,
        )
    timings['stage2_diff_refine_s'] = round(time.perf_counter() - t0, 3)

    # Step 5: Exact-topology 4-group RAS+ layered GLB export
    t0 = time.perf_counter()
    if paths['glb'].is_file():
        skipped.append('export_glb')
    else:
        meta, atlas = load_atlas(paths['metadata'])
        final = load_bundle(paths['stage2_dir'], meta)
        export_glb(final, meta, atlas, paths['glb'])
    timings['export_glb_s'] = round(time.perf_counter() - t0, 3)

    # Step 6: Phase 3 native-grid uint16 NIfTI rasterization + benchmark report
    t0 = time.perf_counter()
    if paths['benchmark'].is_file() and paths['labels_nii'].is_file() and paths['label_map'].is_file():
        skipped.append('evaluate_metrics')
    else:
        benchmark(
            metadata=paths['metadata'],
            stage1=paths['stage1_dir'],
            stage2=paths['stage2_dir'],
            ct_path=paths['ct'],
            logs=paths['phase3_logs'],
            final_output=paths['labels_nii'],
            label_map=paths['label_map'],
            overwrite=False,
            strict_acceptance=True,
            full_roundtrip=full_roundtrip,
        )
    timings['evaluate_metrics_s'] = round(time.perf_counter() - t0, 3)

    # Step 7: Sync and strictly verify web_viewer/public/assets
    t0 = time.perf_counter()
    registry = sync_all(root=root, check=False, allow_synthetic_only=allow_synthetic_only)
    checked = sync_all(root=root, check=True, allow_synthetic_only=allow_synthetic_only)
    assert checked == registry
    timings['sync_web_assets_s'] = round(time.perf_counter() - t0, 3)

    total_s = round(time.perf_counter() - started, 3)
    summary = {
        'stage': 'quickstart_demo_complete',
        'root': str(root),
        'synthetic': True,
        'iterations': iterations,
        'full_roundtrip': full_roundtrip,
        'skipped_existing_stages': skipped,
        'datasets': [d['id'] for d in registry['datasets']],
        'default_dataset': registry['default'],
        'web_assets_dir': str(root / 'web_viewer/public/assets'),
        'elapsed_s': total_s,
        'timings': timings,
        'next_step': 'npm run dev --prefix web_viewer',
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def self_test() -> dict:
    """Exercise the entire fresh-clone quickstart and strict sync validation in a temp dir."""
    from scripts.sync_web_assets import sync_all

    with tempfile.TemporaryDirectory(prefix='lm3d-quickstart-selftest-') as directory:
        root = Path(directory)
        summary = run_quickstart(root=root, iterations=200, full_roundtrip=False)

        assets_dir = root / 'web_viewer/public/assets'
        manifest = json.loads((assets_dir / 'asset_manifest.json').read_text())
        datasets = json.loads((assets_dir / 'datasets.json').read_text())
        benchmark = json.loads((assets_dir / 'benchmark_metrics.json').read_text())

        assert manifest['coordinate_system'] == 'RAS+_mm'
        assert manifest['synthetic'] is True
        assert manifest['structures'] == 10
        assert len(manifest['assets']) == 5
        assert datasets['default'] == 'synthetic'
        assert [d['id'] for d in datasets['datasets']] == ['synthetic']
        assert all(benchmark['acceptance'].values())
        assert (assets_dir / 'synthetic/asset_manifest.json').is_file()
        with zipfile.ZipFile(assets_dir / 'synthesis_package.zip') as archive:
            assert set(archive.namelist()) == {
                's0001_layered.glb',
                's0001_layered_muscles.nii.gz',
                'label_map.json',
                'benchmark_metrics.json',
            }

        # Idempotent re-run must skip existing stages and still pass strict checks.
        rerun = run_quickstart(root=root, iterations=200, full_roundtrip=False)
        assert len(rerun['skipped_existing_stages']) == 6

        # Partial/corrupted clinical output must NOT be silently masked without --allow-synthetic-only.
        partial_clinical = root / 'data/output/phase8_ablation/s0001/weak'
        partial_clinical.mkdir(parents=True)
        failed_strict = False
        try:
            sync_all(root=root, check=True, allow_synthetic_only=False)
        except FileNotFoundError:
            failed_strict = True
        assert failed_strict, 'Expected strict sync_all to reject partial clinical outputs'

        # Explicit allow_synthetic_only succeeds even if partial clinical dirs exist.
        sync_all(root=root, check=True, allow_synthetic_only=True)

        result = {
            'self_test': 'passed',
            'first_run_elapsed_s': summary['elapsed_s'],
            'idempotent_rerun_elapsed_s': rerun['elapsed_s'],
            'structures': manifest['structures'],
            'partial_clinical_rejected_strictly': True,
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT, help='Workspace root directory (default: repo root)')
    parser.add_argument('--iterations', type=int, default=200, help='Stage 2 Adam iterations (200-300, default: 200)')
    parser.add_argument('--full-roundtrip', action='store_true', help='Also compute 2x2x2 subvoxel roundtrip DSC (slower)')
    parser.add_argument('--synthetic-only', action='store_true', help='Sync only synthetic assets to web_viewer/public/assets')
    parser.add_argument('--force', action='store_true', help='Regenerate synthetic quickstart outputs (never touches clinical outputs)')
    parser.add_argument('--self-test', action='store_true', help='Run end-to-end quickstart validation inside an isolated temp directory')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run_quickstart(
            root=args.root,
            iterations=args.iterations,
            full_roundtrip=args.full_roundtrip,
            allow_synthetic_only=args.synthetic_only,
            force=args.force,
        )


if __name__ == '__main__':
    main()
