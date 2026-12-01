"""Validated atlas-to-patient pipeline. Run --config CASE.json --out data/output/CASE.
Use --self-test for an end-to-end synthetic case in a temporary directory.
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path
import nibabel as nib
import numpy as np
from src.geometry import load_mesh, deform, save_mesh, collision_gate, plot_meshes, bbox_overlap, chamfer, assert_topology, topology
from src.preprocess.surfaces import load_volume, surface
from src.registration.coarse import BoneWarp
from src.voxelize.masks import voxelize, save_mask
from src.voxelize.metrics import metrics


def run(config_path, output, backend=None, iterations=50):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = json.loads(config_path.read_text())
    root = config_path.parent
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if config.get('coordinate_system') != 'RAS+_mm':
        raise ValueError('Config must explicitly declare coordinate_system: RAS+_mm')
    transform = np.asarray(config['atlas_to_ras_mm'], float)
    if transform.shape != (4,4) or not np.isfinite(transform).all() or not np.allclose(transform[3], [0,0,0,1]) or np.linalg.det(transform[:3,:3]) <= 0:
        raise ValueError('atlas_to_ras_mm must be a finite, invertible, orientation-preserving 4x4 transform')
    ct_path = (root/config['ct']).resolve()
    ct = load_volume(ct_path)
    def load_mask(path):
        image = load_volume(root/path)
        if image.shape != ct.shape or not np.allclose(image.affine, ct.affine, atol=1e-5):
            raise ValueError(f'{path}: segmentation grid does not match CT; explicit resampling required')
        return image
    def atlas(path):
        mesh = load_mesh(root/path)
        return deform(mesh, nib.affines.apply_affine(transform, mesh.vertices))
    bone_entries = config.get('bones', [])
    if not bone_entries:
        raise ValueError('Matched atlas bones and patient bone masks are required')
    bone_names = [b['name'] for b in bone_entries]
    if len(bone_names) != len(set(bone_names)):
        raise ValueError('Bone names must be unique')
    bones = {b['name']: atlas(b['atlas']) for b in bone_entries}
    patient_bones = {b['name']: surface(load_mask(b['mask'])) for b in bone_entries}
    if 'landmarks' in config:
        # Explicit landmark pairs are already in RAS+ mm, including atlas conversion.
        landmarks = config['landmarks']
        source, target = landmarks['source_ras_mm'], landmarks['target_ras_mm']
        landmark_method = 'explicit paired RAS+ landmarks'
    else:
        source = [bones[n].center_mass for n in bones]
        target = [patient_bones[n].center_mass for n in bones]
        landmark_method = 'matched bone volume centroids'
    warp = BoneWarp(source, target, smoothing=float(config.get('tps_smoothing', 1.0)))
    entries = config.get('muscles', [])
    names = [entry['name'] for entry in entries]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r'[A-Za-z0-9_-]+', n) for n in names):
        raise ValueError('Muscles require unique filesystem-safe names')
    if any(entry['layer'] not in (1,2,3) for entry in entries):
        raise ValueError('Layer must be 1 (deep), 2 (mid), or 3 (superficial)')
    original = {e['name']: atlas(e['atlas']) for e in entries}
    print(json.dumps({'stage': 'preprocess', 'ct_shape': ct.shape, 'ct_affine_ras_mm': ct.affine.tolist(),
                      'atlas_muscles': {n: {'vertices': len(m.vertices), 'bounds_ras_mm': m.bounds.tolist()} for n, m in original.items()}}), flush=True)
    meshes = {n: deform(m, warp(m.vertices)) for n, m in original.items()}
    warped_bones = {n: deform(m, warp(m.vertices)) for n, m in bones.items()}
    coarse_report = warp.report() | {'landmark_method': landmark_method, 'bones': {
        n: {'bbox_iou': bbox_overlap(warped_bones[n], target_mesh), 'chamfer_mm': chamfer(warped_bones[n].vertices, target_mesh.vertices)}
        for n, target_mesh in patient_bones.items()}}
    print(json.dumps({'stage': 'bone_affine_tps', **coarse_report}), flush=True)
    minimum_iou = float(config.get('minimum_bone_bbox_iou', .05))
    if not 0 <= minimum_iou <= 1:
        raise ValueError('minimum_bone_bbox_iou must be between zero and one')
    if any(r['bbox_iou'] < minimum_iou for r in coarse_report['bones'].values()):
        raise ValueError('Bone bounding-box sanity check failed')
    collision_report = collision_gate(meshes)
    print(json.dumps({'stage': 'coarse_collision_gate', 'checks': collision_report}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        plot_meshes(meshes, staging/'coarse_ras.png')
        refine_report = {'status': 'skipped; no refinement requested'}
        if backend:
            from src.registration.refine import refine
            targets = {e['name']: surface(load_mask(e['target_mask'])) for e in entries if e.get('target_mask')}
            meshes, refine_report = refine(meshes, targets, iterations=iterations, backend=backend)
            print(json.dumps({'stage': 'refinement', **refine_report}), flush=True)
        collision_report = collision_gate(meshes)
        occupancy = np.zeros(ct.shape, dtype=bool)
        manifest_meshes, evaluations = [], {}
        for e in entries:
            n, mesh = e['name'], meshes[e['name']]
            assert_topology(mesh, topology(original[n]))
            mask = voxelize(mesh, ct)
            if not mask.any():
                raise ValueError(f'{n}: no voxel centers inside mesh in patient field of view')
            if (occupancy & mask.astype(bool)).any():
                raise ValueError(f'{n}: voxel overlap with another muscle')
            occupancy |= mask.astype(bool)
            (staging/'masks').mkdir(exist_ok=True)
            save_mask(mask, ct, staging/'masks'/f'{n}.nii.gz')
            digest = save_mesh(mesh, staging/'meshes'/f'{n}.glb')
            save_mesh(mesh, staging/'meshes'/f'{n}.obj')
            truth = load_mask(e['target_mask']) if e.get('target_mask') else None
            evaluations[n] = {'vertices': len(mesh.vertices), 'faces': len(mesh.faces), 'faces_sha256': digest,
                              'foreground_voxels': int(mask.sum()), 'bounds_ras_mm': mesh.bounds.tolist(),
                              'ground_truth': metrics(mask, np.asarray(truth.dataobj)==1, ct.affine) if truth is not None else None}
            manifest_meshes.append({'name': n, 'layer': e['layer'], 'url': f'meshes/{n}.glb',
                                    'mask': f'masks/{n}.nii.gz', 'color': e.get('color', ['#a45360','#c4736b','#dc9b81'][e['layer']-1])})
        # Keep the native volume and affine; no axis reorientation or display rotation baked into geometry.
        nib.save(ct, staging/'ct.nii.gz')
        report = {'coordinate_system': 'RAS+_mm', 'coarse': coarse_report, 'refinement': refine_report,
                  'collision_gate': collision_report, 'muscles': evaluations,
                  'collision_limitations': 'Adjacent triangles tested after a small inward shrink; finite numerical tolerance 1e-7 mm. Not a continuous-time deformation proof.'}
        (staging/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        bounds = nib.affines.apply_affine(ct.affine, (np.array(ct.shape)-1)/2)
        manifest = {'schema_version': 1, 'case_id': config.get('case_id', output.name), 'coordinate_system': 'RAS+_mm',
                    'ct': 'ct.nii.gz', 'center_ras_mm': bounds.tolist(), 'meshes': manifest_meshes}
        (staging/'manifest.json').write_text(json.dumps(manifest, indent=2))
        plot_meshes(meshes, staging/'registered_ras.png')
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        print(json.dumps({'stage': 'export', 'output': str(output), 'muscles': len(entries), 'collision_gate': 'passed'}), flush=True)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--config'); p.add_argument('--out')
    p.add_argument('--refine', choices=['torch', 'pytorch3d'])
    p.add_argument('--iterations', type=int, default=50)
    a = p.parse_args()
    if a.self_test:
        from src.demo import make_demo
        with tempfile.TemporaryDirectory() as directory:
            config = make_demo(Path(directory)/'inputs')
            run(config, Path(directory)/'output')
        return
    if not a.config or not a.out:
        p.error('--config and --out required')
    run(a.config, a.out, a.refine, a.iterations)


if __name__ == '__main__':
    main()
