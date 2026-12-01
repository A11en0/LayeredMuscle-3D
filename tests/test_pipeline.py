import json
import subprocess
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
import trimesh
from src.demo import make_demo
from src.geometry import collision_gate, deform, intersections, save_mesh, topology, assert_topology, triangles_touch
from src.pipeline import run
from src.preprocess.surfaces import surface
from src.registration.coarse import BoneWarp
from src.voxelize.masks import voxelize, save_mask
from src.voxelize.metrics import metrics


def test_world_coordinates_and_native_grid(tmp_path):
    a = np.array([[-2,.3,0,30],[0,1.5,.2,-10],[0,0,3,-20],[0,0,0,1.]])
    mask = np.zeros((16,18,20), np.uint8); mask[3:10,4:12,5:15]=1
    ref = nib.Nifti1Image(mask, a)
    ref.header.set_xyzt_units("mm")
    mesh = surface(ref)
    actual = voxelize(mesh, ref)
    np.testing.assert_array_equal(actual, mask)
    path = tmp_path/'mask.nii.gz'
    save_mask(actual, ref, path)
    loaded = nib.load(path)
    np.testing.assert_allclose(loaded.affine, a, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(loaded.dataobj), mask)


def test_topology_and_uv_export(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    uv = np.random.default_rng(1).uniform(size=(len(mesh.vertices),2))
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
    result = deform(mesh, mesh.vertices+[1,2,3])
    assert_topology(result, topology(mesh))
    for extension in ['glb','obj']:
        path = tmp_path/f'mesh.{extension}'
        save_mesh(result, path)
        archive = np.load(path.with_suffix('.npz'))
        np.testing.assert_array_equal(archive['faces'], mesh.faces)
        np.testing.assert_array_equal(archive['uv'], uv)
    with pytest.raises(ValueError, match='Vertex count'):
        deform(mesh, mesh.vertices[:-1])


def test_collision_crossing_and_containment():
    a = trimesh.creation.box(extents=[4,4,4])
    b = a.copy(); b.apply_translation([2,0,0])
    assert intersections(a,b)['triangle_contacts'] > 0
    with pytest.raises(ValueError, match='Collision gate'):
        collision_gate({'a': a,'b': b})
    inner = trimesh.creation.icosphere(subdivisions=1, radius=.5)
    assert intersections(a,inner)['solid_containment']
    b.apply_translation([10,0,0]); collision_gate({'a':a,'b':b})
    with pytest.raises(RuntimeError, match='budget'):
        intersections(a,a,budget=0)


def test_self_crossing_nonadjacent_triangles():
    vertices = np.array([[-2,0,0],[2,0,0],[0,2,0],[0,.5,-1],[0,.5,1],[0,-1,0]],float)
    mesh = trimesh.Trimesh(vertices, [[0,1,2],[3,4,5]], process=False)
    assert intersections(mesh)['triangle_contacts'] == 1
    # Coplanar disjoint and intersecting triangles.
    t = np.array([[0,0,0],[2,0,0],[0,2,0]],float)
    assert triangles_touch(t,t+[.2,.2,0])
    assert not triangles_touch(t,t+[4,0,0])


def test_affine_tps_and_rank_rejection():
    rng = np.random.default_rng(2)
    source = rng.normal(size=(10,3))*20
    target = source @ np.diag([1.1,.9,1.2])+[10,-2,8]
    np.testing.assert_allclose(BoneWarp(source,target)(source),target,atol=1e-8)
    with pytest.raises(ValueError,match='span 3D'):
        BoneWarp([[0,0,0],[1,0,0],[0,1,0],[1,1,0]], [[0,0,0],[1,0,0],[0,1,0],[1,1,0]])
    with pytest.raises(ValueError,match='reflects'):
        BoneWarp(source,source*[-1,1,1])


def test_metrics_physical_distance_empty_and_mismatched():
    a = np.zeros((12,12,12),bool); a[2:7,2:7,2:7]=1
    b = np.roll(a,1,axis=0)
    report = metrics(a,b,np.diag([2,3,4,1]))
    assert report['dice'] == .8 and report['hd95_mm'] == 2
    assert metrics(a,a,np.eye(4))['dice'] == 1
    assert metrics(a,np.zeros_like(a),np.eye(4))['hd95_mm'] is None
    assert metrics(np.zeros_like(a),np.zeros_like(a),np.eye(4))['dice'] == 1
    with pytest.raises(ValueError):
        metrics(a,b[:2],np.eye(4))


def test_pipeline_end_to_end_and_no_overwrite(tmp_path):
    config = make_demo(tmp_path/'inputs')
    out = tmp_path/'output'
    report = run(config,out)
    assert all(m['ground_truth']['dice'] > .85 for m in report['muscles'].values())
    assert len(list((out/'meshes').glob('*.glb'))) == 3
    assert len(list((out/'masks').glob('*.nii.gz'))) == 3
    assert (out/'registered_ras.png').exists()
    manifest = json.loads((out/'manifest.json').read_text())
    assert manifest['coordinate_system'] == 'RAS+_mm'
    with pytest.raises(FileExistsError):
        run(config,out)


def test_pipeline_rejects_colliding_atlas_without_publishing(tmp_path):
    config = make_demo(tmp_path/'inputs')
    data = json.loads(config.read_text())
    data['muscles'][1]['atlas'] = data['muscles'][0]['atlas']
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Collision gate'):
        run(config,tmp_path/'rejected')
    assert not (tmp_path/'rejected').exists()


@pytest.mark.parametrize('module', ['src.geometry','src.preprocess.surfaces','src.registration.coarse','src.voxelize.masks','src.voxelize.metrics'])
def test_standalone_module_checks(module):
    subprocess.run([sys.executable,'-m',module,'--self-test'],check=True,capture_output=True,text=True)


def test_refinement_decreases_distance_and_keeps_topology():
    pytest.importorskip('torch')
    from src.registration.refine import refine
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=5)
    target = deform(mesh,mesh.vertices+[.5,0,0])
    output, report = refine({'m':mesh},{'m':target},iterations=5,learning_rate=1,samples=80)
    assert report['chamfer_mm']['m']['after'] < report['chamfer_mm']['m']['before']
    assert_topology(output['m'],topology(mesh))


def test_nifti_units_normalize_and_unknown_rejected(tmp_path):
    from src.preprocess.surfaces import load_volume
    affine = np.diag([.002,.003,.004,1.])
    data = np.zeros((4,4,4),np.uint8)
    image = nib.Nifti1Image(data,affine)
    image.header.set_xyzt_units('meter')
    path = tmp_path/'meters.nii.gz'; nib.save(image,path)
    loaded = load_volume(path)
    np.testing.assert_allclose(loaded.affine,np.diag([2,3,4,1]),atol=1e-6)
    assert loaded.header.get_xyzt_units()[0] == 'mm'
    image.header.set_xyzt_units('unknown'); nib.save(image,path)
    with pytest.raises(ValueError,match='units are unknown'):
        load_volume(path)


def test_adjacent_faces_overlap_rejected():
    # Two coplanar faces share an edge, but improperly lie on the same side of it.
    mesh = trimesh.Trimesh([[0,0,0],[2,0,0],[0,2,0],[.5,1,0]],[[0,1,2],[1,0,3]],process=False)
    assert intersections(mesh)['triangle_contacts'] == 1
    mesh.vertices[3] = [.5,-1,0]
    assert intersections(mesh)['triangle_contacts'] == 0
