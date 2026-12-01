"""NIfTI masks to surfaces in RAS+ world mm. CLI: --mask M --out O or --self-test."""
import argparse
import json
import numpy as np
import nibabel as nib
import trimesh
from skimage.measure import marching_cubes
from src.geometry import save_mesh, validate


def normalize_world(image):
    unit = image.header.get_xyzt_units()[0]
    scale = {'mm': 1., 'meter': 1000., 'micron': .001}.get(unit)
    if scale is None:
        raise ValueError('NIfTI spatial units are unknown; declare verified units before registration')
    if scale != 1:
        affine = image.affine.copy()
        affine[:3] *= scale
        header = image.header.copy()
        header.set_xyzt_units('mm')
        result = nib.Nifti1Image(image.dataobj, affine, header)
        result.set_sform(affine, int(image.header['sform_code']) or 2)
        qform = image.get_qform().copy(); qform[:3] *= scale
        result.set_qform(qform, int(image.header['qform_code']))
        image = result
    return image


def load_volume(path):
    image = normalize_world(nib.load(path))
    if len(image.shape) != 3 or any(n < 2 for n in image.shape):
        raise ValueError('A nontrivial 3D volume is required')
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-12:
        raise ValueError('Invalid NIfTI affine')
    # nibabel affines map native voxel indices to RAS+ regardless of array orientation.
    return image


def surface(image, label=1):
    image = normalize_world(image)
    mask = np.asarray(image.dataobj) == label
    if not mask.any():
        raise ValueError(f'Empty label {label}')
    # Padding closes structures touching the original image boundary.
    verts, faces, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), level=.5, allow_degenerate=False)
    verts = nib.affines.apply_affine(image.affine, verts-1)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    # A reflected affine reverses winding; choose outward orientation once at extraction.
    if mesh.volume < 0:
        mesh.faces = mesh.faces[:, ::-1]
    validate(mesh)
    if not mesh.is_watertight:
        raise ValueError('Extracted surface is not watertight')
    return mesh


def self_test():
    data = np.zeros((16, 18, 20), np.uint8)
    data[3:10, 4:12, 5:15] = 1
    affine = np.array([[-2,0,0,30],[0,0,-3,40],[0,1.5,0,-10],[0,0,0,1.]])
    image = nib.Nifti1Image(data, affine); image.header.set_xyzt_units("mm")
    mesh = surface(image)
    corners = nib.affines.apply_affine(affine, [[2.5,3.5,4.5],[9.5,11.5,14.5]])
    np.testing.assert_allclose(mesh.bounds, [corners.min(0), corners.max(0)])
    print(json.dumps({'bounds_ras_mm': mesh.bounds.tolist(), 'watertight': bool(mesh.is_watertight)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--mask'); p.add_argument('--out'); p.add_argument('--label', type=int, default=1)
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.mask or not args.out:
        p.error('--mask and --out required')
    mesh = surface(load_volume(args.mask), args.label)
    save_mesh(mesh, args.out)
    print(json.dumps({'bounds_ras_mm': mesh.bounds.tolist(), 'vertices': len(mesh.vertices)}))


if __name__ == '__main__':
    main()
