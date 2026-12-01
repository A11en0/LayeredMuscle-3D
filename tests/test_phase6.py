"""Phase 6 immutable topology, local validity, physical fields and real assets."""
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
import trimesh
from src.geometry import deform,topology,assert_topology
from src.registration.phase2_common import accept_local_proposal
from src.registration.stage1_bone_tps import LocalBoneField
from src.preprocess.extract_patient_anchors import check_closed
from tests.conftest import requires_paths
ROOT=Path(__file__).resolve().parents[1]

def uv_mesh(mesh):
    mesh.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)));return mesh

def test_active_patch_preserves_unaffected_region_progress():
    first=trimesh.creation.icosphere(subdivisions=2,radius=3);second=first.copy();second.apply_translation([25,0,0]);mesh=uv_mesh(trimesh.util.concatenate([first,second]));proposal=mesh.vertices.copy();proposal[len(first.vertices):]+=[0,1,0];proposal[0]=[-6,0,0]
    result,fraction=accept_local_proposal(mesh,mesh.vertices,proposal)
    check_closed(result);assert_topology(result,topology(mesh));assert fraction>0
    np.testing.assert_allclose(result.vertices[len(first.vertices):],proposal[len(first.vertices):])

def test_local_bone_field_reproduces_world_affine():
    atlas={};bones={};scale=np.diag([1.1,.9,1.05]);translation=np.array([2,-1,3])
    for name,center in [('left',[-12,0,0]),('right',[12,0,0])]:
        m=trimesh.creation.icosphere(subdivisions=1,radius=5);m.apply_translation(center);atlas[name]=uv_mesh(m);bones[name]=deform(m,m.vertices@scale+translation)
    field=LocalBoneField(atlas,bones,controls=24);points=np.array([[0,0,0],[-10,6,2],[17,-4,8]],float)
    np.testing.assert_allclose(field(points),points@scale+translation,atol=1e-6)

@requires_paths(
    'data/output/phase6_logs/real_benchmark_metrics.json',
    'data/raw_patient/real_case_01/ct.nii.gz',
    'data/output/phase6/real_case_01/tps/s0001_layered_muscles.nii.gz',
    'data/output/phase6/real_case_01/weak/s0001_layered_muscles.nii.gz',
    'data/output/phase6/real_case_01/full/s0001_layered_muscles.nii.gz',
    hint='python scripts/run_phase6.py && python scripts/analyze_phase6.py',
)
def test_phase6_outputs_and_bone_precision():
    path=ROOT/'data/output/phase6_logs/real_benchmark_metrics.json'
    report=json.loads(path.read_text());assert report['bone_precision']['macro_dsc']>.88
    assert set(report['synthesis_comparison'])=={'tps','weak','full'}
    ct=nib.load(ROOT/'data/raw_patient/real_case_01/ct.nii.gz');hashes=[]
    for mode in ['tps','weak','full']:
        base=ROOT/'data/output/phase6/real_case_01'/mode;labels=nib.load(base/'s0001_layered_muscles.nii.gz');assert labels.shape==ct.shape;np.testing.assert_allclose(labels.affine,ct.affine,atol=1e-6,rtol=0)
        data=np.asarray(labels.dataobj);assert np.array_equal(np.unique(data),np.arange(16));hashes.append(json.loads((base/'label_map.json').read_text())['labels_sha256'])
    assert len(set(hashes))==3
    weak=report['synthesis_comparison']['weak'];assert len(weak['experiment']['evaluation_only_mesh_ids'])==4
    assert not any(n.startswith(('gluteus_medius','gluteus_minimus'))for n in weak['experiment']['registration_mesh_ids'])
    # Recompute resolved-label bone DSC, rather than trusting only the report.
    mapping=json.loads((ROOT/'data/output/phase6/real_case_01/tps/label_map.json').read_text());labels=np.asarray(nib.load(ROOT/'data/output/phase6/real_case_01/tps/s0001_layered_muscles.nii.gz').dataobj);scores=[]
    for e in mapping['structures']:
        if e['layer']:continue
        truth=np.asarray(nib.load(ROOT/'data/raw_patient/real_case_01/segmentations'/f"{e['id']}.nii.gz").dataobj)>0;prediction=labels==e['label'];score=2*np.count_nonzero(truth&prediction)/(truth.sum()+prediction.sum());scores.append(score)
        assert score==pytest.approx(report['bone_precision']['per_structure_dsc'][e['id']])
    assert np.mean(scores)>.88

def test_bidirectional_affine_icp_preserves_thin_curved_volume():
    from src.registration.bone_refine import affine_icp
    # Thin curved shell (like an iliac blade) where one-sided affine ICP collapses volume.
    mesh=trimesh.creation.torus(major_radius=30.,minor_radius=4.,major_sections=48,minor_sections=16)
    mesh=uv_mesh(mesh)
    v=mesh.vertices.copy()
    v[:,2]+=8.*np.sin(v[:,0]/20.)
    source=deform(mesh,v)
    target=deform(mesh,v*np.array([.92,1.06,.88])+np.array([5.,-4.,3.]))
    aligned=affine_icp(source,target,iterations=40,samples=1024)
    check_closed(aligned);assert_topology(aligned,topology(source))
    vol_ratio=aligned.volume/target.volume
    assert .85<=vol_ratio<=1.15,f'Unexpected volume collapse/expansion: {vol_ratio:.3f}'
