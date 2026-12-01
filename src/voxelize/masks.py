"""Evaluate watertight RAS+ meshes at native patient voxel centers.
CLI: --mesh M --reference CT --out MASK, or --self-test.
"""
import argparse
import itertools
import json
import nibabel as nib
import numpy as np
from src.geometry import load_mesh, validate
from src.preprocess.surfaces import load_volume, normalize_world


def voxelize(mesh, reference, chunk_size=100_000):
    reference = normalize_world(reference)
    validate(mesh)
    if not mesh.is_watertight:
        raise ValueError('Voxelization requires a watertight solid')
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive')
    shape = np.array(reference.shape)
    inverse = np.linalg.inv(reference.affine)
    corners = np.array(list(itertools.product(*zip(*mesh.bounds))))
    ijk = nib.affines.apply_affine(inverse, corners)
    low = np.maximum(np.floor(ijk.min(0)).astype(int)-1, 0)
    high = np.minimum(np.ceil(ijk.max(0)).astype(int)+2, shape)
    output = np.zeros(reference.shape, np.uint8)
    dims = high-low
    if (dims <= 0).any():
        return output
    total = int(np.prod(dims))
    for start in range(0, total, chunk_size):
        flat = np.arange(start, min(start+chunk_size, total))
        points = np.column_stack(np.unravel_index(flat, tuple(dims))) + low
        world = nib.affines.apply_affine(reference.affine, points)
        output[tuple(points.T)] = mesh.contains(world).astype(np.uint8)
    return output


def save_mask(mask, reference, path):
    reference = normalize_world(reference)
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    result = nib.Nifti1Image(mask.astype(np.uint8), reference.affine, header)
    result.set_qform(reference.get_qform(), int(reference.header['qform_code']))
    result.set_sform(reference.get_sform(), int(reference.header['sform_code']))
    nib.save(result, path)
    reloaded = load_volume(path)
    if reloaded.shape != reference.shape or not np.allclose(reloaded.affine, reference.affine, atol=1e-5):
        raise ValueError('Output grid changed')


def self_test():
    import trimesh
    affine = np.diag([-2., 1.5, 3, 1]); affine[:3, 3] = [20, -10, -20]
    reference = nib.Nifti1Image(np.zeros((20,20,20), np.uint8), affine)
    reference.header.set_xyzt_units("mm")
    mesh = trimesh.creation.box(extents=[12, 12, 18])
    mesh.apply_translation(nib.affines.apply_affine(affine, [10,10,10]))
    mask = voxelize(mesh, reference)
    assert mask[10,10,10] and not mask[0,0,0]
    print(json.dumps({'foreground_voxels': int(mask.sum()), 'center_ras_mm': nib.affines.apply_affine(affine, [10,10,10]).tolist()}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--mesh'); p.add_argument('--reference'); p.add_argument('--out')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not all([a.mesh, a.reference, a.out]):
        p.error('--mesh, --reference, --out required')
    ref = load_volume(a.reference)
    mask = voxelize(load_mesh(a.mesh), ref)
    save_mask(mask, ref, a.out)
    print(json.dumps({'foreground_voxels': int(mask.sum())}))


if __name__ == '__main__':
    main()
