"""Create small synthetic bones, layered muscles, and an oblique native CT.
Run --out data/synthetic (then run the pipeline using the generated case.json).
This is a geometric software fixture, not an anatomical atlas or patient scan.
"""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
import trimesh
from src.voxelize.masks import voxelize, save_mask


def make_demo(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    affine = np.array([[1.5, -.15, 0, -48], [.15, 1.5, 0, -48], [0, 0, 2, -48], [0,0,0,1.]])
    shape = (64,64,48)
    ct = nib.Nifti1Image(np.full(shape, -1000, np.int16), affine)
    ct.header.set_xyzt_units("mm")
    transform = np.eye(4); transform[:3,:3] = np.diag([1.05,.95,1.1]); transform[:3,3] = [3,-2,4]
    def ellipsoid(center, radii):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        mesh.vertices = mesh.vertices*np.array(radii)+np.array(center)
        return mesh
    def mapped(mesh):
        result = mesh.copy()
        result.vertices = nib.affines.apply_affine(transform, mesh.vertices)
        return result
    bones, muscles = [], []
    values = np.asarray(ct.dataobj).copy()
    for i, center in enumerate([[-20,-16,-18],[20,-16,-18],[-16,18,18],[18,16,20]]):
        name = f'bone_{i+1}'
        mesh = ellipsoid(center, [4,4,5])
        mesh.export(directory/f'{name}.obj')
        mask = voxelize(mapped(mesh), ct)
        save_mask(mask, ct, directory/f'{name}.nii.gz')
        values[mask.astype(bool)] = 800
        bones.append({'name': name, 'atlas': f'{name}.obj', 'mask': f'{name}.nii.gz'})
    for i, (center, radii) in enumerate([([-10,0,0],[3,4,17]),([0,9,0],[4,3,20]),([13,4,0],[4,4,23])]):
        name = f'example_muscle_{i+1}'
        mesh = ellipsoid(center, radii)
        uv = np.column_stack(((np.arctan2(mesh.vertices[:,1]-center[1], mesh.vertices[:,0]-center[0])+np.pi)/(2*np.pi),
                              (mesh.vertices[:,2]-center[2])/(2*radii[2])+.5))
        mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
        mesh.export(directory/f'{name}.obj')
        mask = voxelize(mapped(mesh), ct)
        save_mask(mask, ct, directory/f'{name}.nii.gz')
        values[mask.astype(bool)] = 45+i*12
        muscles.append({'name': name, 'layer': i+1, 'atlas': f'{name}.obj', 'target_mask': f'{name}.nii.gz'})
    nib.save(nib.Nifti1Image(values, affine, ct.header.copy()), directory/'ct.nii.gz')
    config = {'case_id': 'synthetic-oblique', 'coordinate_system': 'RAS+_mm', 'atlas_to_ras_mm': np.eye(4).tolist(),
              'ct': 'ct.nii.gz', 'bones': bones, 'muscles': muscles}
    path = directory/'case.json'
    path.write_text(json.dumps(config, indent=2))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        with tempfile.TemporaryDirectory() as d:
            config = make_demo(Path(d)/'fixture')
            print(json.dumps({'case': json.loads(config.read_text())['case_id'], 'status': 'passed'}))
    elif a.out:
        print(make_demo(a.out))
    else:
        p.error('--out or --self-test required')


if __name__ == '__main__':
    main()
