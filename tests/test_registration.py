"""Phase 2 acceptance, mathematical invariants, gradients and GLB roundtrips.
CLI: python tests/test_registration.py (prepares missing synthetic artifacts).
"""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geometry import deform,topology,assert_topology
from src.registration.phase2_common import load_atlas,load_bundle,query_scene,ray_scene,signatures
from src.registration.stage1_bone_tps import ThinPlateSpline3D,rigid_fit
from src.registration.stage2_diff_refine import WorldSDF,chamfer_distance,uniform_laplacian
from src.registration.export_glb import export_glb,verify_glb
from tests.conftest import artifact_marks,requires_paths


@pytest.fixture(scope='module')
def artifacts():
    report_path=ROOT/'data/output/phase2_logs/registration_report.json'
    atlas_path=ROOT/'data/atlas/atlas_metadata.json'
    if not report_path.exists() or not atlas_path.exists():
        pytest.skip('Missing Phase 2 registration artifacts. Generate with: python -m src.registration.run_phase2 --run')
    report=json.loads(report_path.read_text())
    meta,atlas=load_atlas(atlas_path)
    return meta,atlas,report


def test_tps_r_kernel_affine_and_nonrigid_interpolation(tmp_path):
    rng=np.random.default_rng(14);source=rng.normal(size=(24,3))*20+[100,-50,20]
    affine=source@np.diag([1.15,.85,1.05])+[3,-9,7]
    warp=ThinPlateSpline3D().fit(source,affine)
    np.testing.assert_allclose(warp(source),affine,atol=1e-8)
    target=affine.copy();target[:,0]+=2*np.sin(source[:,2]/15)
    warp=ThinPlateSpline3D().fit(source,target,regularization=0)
    np.testing.assert_allclose(warp(source),target,atol=1e-8)
    warp.save(tmp_path/'tps.npz');restored=ThinPlateSpline3D.load(tmp_path/'tps.npz')
    np.testing.assert_array_equal(warp(source),restored(source))
    with pytest.raises(ValueError,match='span 3D'):ThinPlateSpline3D().fit(np.zeros((5,3)),np.zeros((5,3)))


def test_rigid_fit_proper_rotation():
    source=np.random.default_rng(2).normal(size=(20,3));rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    target=source@rotation+[4,-2,5];r,t=rigid_fit(source,target)
    np.testing.assert_allclose(source@r+t,target,atol=1e-12)
    assert np.linalg.det(r)>0


def test_torch_chamfer_and_laplacian_gradients():
    torch.set_num_threads(2)
    x=torch.tensor([[0.,0,0],[3,0,0]],requires_grad=True);y=torch.tensor([[.2,0,0],[3.2,0,0]])
    loss=chamfer_distance(x,y);loss.backward()
    assert float(loss.detach())==pytest.approx(.04,abs=1e-6)
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0
    mesh=trimesh.creation.icosphere(subdivisions=1);lap,edges=uniform_laplacian(np.asarray(mesh.faces),len(mesh.vertices))
    assert torch.sparse.mm(lap,torch.ones((len(mesh.vertices),3))).abs().max()<1e-5
    displacement=torch.ones((len(mesh.vertices),3))*5
    assert torch.sparse.mm(lap,displacement).square().sum()<1e-6
    assert len(edges)==len(mesh.edges_unique)


def test_world_sdf_sign_axis_units_and_union():
    a=trimesh.creation.box(extents=[8,8,8]);a.apply_translation([30,-10,5])
    b=a.copy();b.apply_translation([2,0,0])
    field=WorldSDF([a,b],spacing=1.)
    assert field(torch.tensor([[31.,-10,5]])).item()<0  # inside both overlapping solids
    x=torch.tensor([[37.,-10,5]],requires_grad=True);value=field(x);value.sum().backward()
    assert value.item()==pytest.approx(1.,abs=1e-4)
    assert x.grad[0,0]>.9
    assert np.isfinite(field(torch.tensor([[1000.,-10,5]])).item())


def test_deliberate_interlayer_penetration_is_detected_and_optimized():
    inner=trimesh.creation.icosphere(subdivisions=2,radius=2)
    outer=trimesh.creation.icosphere(subdivisions=1,radius=1);outer.apply_translation([1.8,0,0])
    field=WorldSDF([inner],spacing=.3)
    vertices=torch.tensor(np.asarray(outer.vertices).copy(),dtype=torch.float32)
    shift=torch.nn.Parameter(torch.zeros(3));optimizer=torch.optim.Adam([shift],lr=.1)
    before=float(np.mean(query_scene(ray_scene(inner),outer.vertices,signed=True)<-.001))
    for _ in range(80):
        optimizer.zero_grad();loss=torch.relu(.3-field(vertices+shift)).square().mean();loss.backward();optimizer.step()
    after=float(np.mean(query_scene(ray_scene(inner),(vertices+shift).detach().numpy(),signed=True)<-.001))
    assert before>0 and after==0
    print(f'Independent inter-layer collision stress: {100*before:.3f}% -> {100*after:.3f}% (pure Torch SDF gradients)')


@requires_paths(
    'data/atlas/atlas_metadata.json',
    'data/atlas/bones/pelvis.obj',
    'data/output/phase2_logs/registration_report.json',
    hint='python -m src.preprocess.prepare_atlas && python -m src.registration.run_phase2 --run',
)
def test_atlas_uv_normals_and_actual_bone_attachments(artifacts):
    meta,atlas,_=artifacts
    assert meta['coordinate_system']=='RAS+_mm' and meta['synthetic']
    assert sum(e['matched_phase1_structure'] for e in meta['structures'])==9
    scenes={e['id']:ray_scene(atlas[e['id']]) for e in meta['structures'] if e['layer']==0}
    for entry in meta['structures']:
        mesh=atlas[entry['id']];uv=np.asarray(mesh.visual.uv)
        assert uv.shape==(len(mesh.vertices),2) and np.all((uv>=0)&(uv<=1))
        assert np.allclose(np.linalg.norm(mesh.vertex_normals,axis=1),1)
        obj=ROOT/'data/atlas'/entry['mesh'];text=obj.read_text()
        assert '\nvt ' in text and '\nvn ' in text
        obj_uv=np.array([[float(x) for x in line.split()[1:]] for line in text.splitlines() if line.startswith('vt ')])
        obj_faces=np.array([[int(x.split('/')[0])-1 for x in line.split()[1:]] for line in text.splitlines() if line.startswith('f ')])
        np.testing.assert_array_equal(obj_uv,uv)
        np.testing.assert_array_equal(obj_faces,mesh.faces)
        if not entry['layer']:continue
        indices=entry['origin_vertex_indices']+entry['insertion_vertex_indices']
        assert len(set(indices))==len(indices)
        for index in indices:
            vertex=mesh.vertices[[index]]
            closest=query_scene(scenes[entry['anchor_bones'][str(index)]],vertex)[0]
            assert np.linalg.norm(vertex-closest)<3.


@requires_paths(
    'data/atlas/atlas_metadata.json',
    'data/atlas/bones/pelvis.obj',
    'data/output/phase2_logs/registration_report.json',
    'data/output/phase2_logs/registration_comparison.png',
    hint='python -m src.registration.run_phase2 --run',
)
def test_actual_250_step_ablation_and_penetration_threshold(artifacts):
    _,_,report=artifacts
    assert 200<=report['iterations']<=300
    if report.get('phase2_5'):
        accepted=json.loads((ROOT/'data/output/phase2_accepted/registration_report.json').read_text())
        assert accepted['acceptance']['stage2_penetration_below_0_5_percent']
        assert accepted['stages']['Stage 2 (Ours)']['penetration']['any_penetration_ratio']<.005
        assert report['attachment_zone_metrics']['belly_any_penetration_ratio']==0
        assert all(v['final_after_clearance']<1 for v in report['anchor_evaluation_mm'].values())
    else:
        assert report['acceptance']['stage2_penetration_below_0_5_percent']
    assert all(report['acceptance'].values())
    before,stage1,stage2=[report['stages'][key] for key in ['Before','Stage 1 (TPS)','Stage 2 (Ours)']]
    assert stage1['mean_bone_chamfer_mm']<before['mean_bone_chamfer_mm']
    assert stage1['mean_coarse_muscle_chamfer_mm']<before['mean_coarse_muscle_chamfer_mm']
    if not report.get('phase2_5'):assert stage2['penetration']['any_penetration_ratio']<.005
    assert stage2['penetration']['inter_layer_penetration_ratio']<.005
    assert stage2['surface_chamfer_mm']['gluteus_medius_left'] is None
    assert (ROOT/'data/output/phase2_logs/registration_comparison.png').exists()


@requires_paths(
    'data/atlas/atlas_metadata.json',
    'data/atlas/bones/pelvis.obj',
    'data/output/phase2_logs/registration_report.json',
    'data/output/phase2_stage1',
    'data/output/phase2_stage2',
    'data/output/s0001_layered.glb',
    hint='python -m src.registration.run_phase2 --run',
)
def test_topology_exact_across_all_stages_and_glb(artifacts):
    meta,atlas,report=artifacts
    for folder in ['phase2_stage1','phase2_stage2']:
        meshes=load_bundle(ROOT/'data/output'/folder,meta)
        for n,m in meshes.items():
            assert len(m.vertices)==len(atlas[n].vertices)
            np.testing.assert_array_equal(m.faces,atlas[n].faces)
            np.testing.assert_array_equal(m.visual.uv,atlas[n].visual.uv)
            assert signatures(m)['faces_sha256']==signatures(atlas[n])['faces_sha256']
            assert_topology(m,topology(atlas[n]))
    validation=verify_glb(ROOT/'data/output/s0001_layered.glb',meshes,meta,atlas)
    assert validation['topology_uv_100_percent']
    assert all(s['topology_100_percent'] for s in report['stages'].values())


@requires_paths(
    'data/atlas/atlas_metadata.json',
    'data/atlas/bones/pelvis.obj',
    'data/output/phase2_logs/registration_report.json',
    hint='python -m src.preprocess.prepare_atlas && python -m src.registration.run_phase2 --run',
)
def test_export_rejects_uv_or_face_changes(artifacts,tmp_path):
    meta,atlas,_=artifacts
    bad={n:m.copy() for n,m in atlas.items()};name=next(iter(bad))
    bad[name].visual.uv[0,0]+=.001
    with pytest.raises(ValueError,match='UV'):export_glb(bad,meta,atlas,tmp_path/'bad.glb')
    bad={n:m.copy() for n,m in atlas.items()};bad[name].faces=bad[name].faces[::-1]
    with pytest.raises(ValueError,match='Face'):export_glb(bad,meta,atlas,tmp_path/'bad.glb')


@pytest.mark.parametrize(
    'module',
    [
        'src.registration.phase2_common',
        'src.registration.stage1_bone_tps',
        'src.registration.stage2_diff_refine',
        pytest.param(
            'src.preprocess.prepare_atlas',
            marks=artifact_marks(
                'data/output/s0001_anchors/anchors_report.json',
                hint='python -m src.preprocess.extract_patient_anchors',
            ),
        ),
        pytest.param(
            'src.registration.export_glb',
            marks=artifact_marks(
                'data/atlas/atlas_metadata.json',
                'data/atlas/bones/pelvis.obj',
                hint='python -m src.preprocess.prepare_atlas',
            ),
        ),
        'src.registration.run_phase2',
    ],
)
def test_module_self_checks(module):
    subprocess.run([sys.executable,'-m',module,'--self-test'],cwd=ROOT,check=True,capture_output=True,text=True)


if __name__=='__main__':
    raise SystemExit(pytest.main([__file__,'-v','-s',*sys.argv[1:]]))
