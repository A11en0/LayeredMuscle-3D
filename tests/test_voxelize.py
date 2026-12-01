"""Phase 2.5 + 3 verification. Run: python tests/test_voxelize.py."""
import json
import subprocess
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
import trimesh

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geometry import deform,topology,assert_topology
from src.registration.phase2_common import load_atlas,load_bundle
from src.registration.stage2_diff_refine import attachment_weights
from src.voxelize.mesh_to_nifti import rasterize,binary_mask,write_native_labels,native_bbox
from src.voxelize.evaluate_metrics import overlap_metrics,roundtrip_metrics,jacobian_estimate
from tests.conftest import requires_paths


def reference_image(affine=None):
    if affine is None:affine=np.array([[-1.2,.15,.1,30],[.2,1.4,0,-10],[0,.12,1.8,-20],[0,0,0,1.]])
    image=nib.Nifti1Image(np.zeros((24,24,24),np.int16),affine)
    image.header.set_xyzt_units('mm');image.header['descrip']=b'native-grid-test'
    image.header.extensions.append(nib.nifti1.Nifti1Extension(6,b'preserve-me'))
    return image


def voxel_box(center,extent,image):
    mesh=trimesh.creation.box(extents=extent)
    mesh.apply_translation(center);mesh.apply_transform(image.affine)
    return mesh


def test_oblique_reflected_native_grid_and_spatial_header(tmp_path):
    image=reference_image();mesh=voxel_box([12,12,12],[10,10,10],image)
    mask=binary_mask(mesh,image)
    assert mask[12,12,12] and not mask[0,0,0]
    low,high=native_bbox(mesh,image)
    assert np.all(low<=7) and np.all(high>=17)
    path=tmp_path/'labels.nii.gz';report=write_native_labels(mask.astype(np.uint16),image,path)
    output=nib.load(path)
    assert output.shape==image.shape
    assert np.max(np.abs(output.affine-image.affine))<1e-6
    assert set(report['header_changed_fields'])<={'datatype','bitpix','scl_slope','scl_inter'}
    assert output.header.extensions[0].get_content()==b'preserve-me'
    assert bytes(output.header['descrip'])==bytes(image.header['descrip'])
    assert np.isfinite(np.asarray(output.dataobj)).all()
    np.testing.assert_array_equal(np.asarray(output.dataobj),mask)


def test_anatomical_priority_and_deepest_same_layer_are_order_independent(tmp_path):
    image=reference_image()
    meshes={'bone':voxel_box([12,12,12],[8,8,8],image),
            'a_deep':voxel_box([12,12,12],[12,12,12],image),
            'b_deep':voxel_box([17,12,12],[8,8,8],image)}
    entries=[{'id':n,'layer':0 if n=='bone' else 1,'name_en':n,'name_zh':n} for n in meshes]
    meta={'coordinate_system':'RAS+_mm','structures':entries}
    labels,report,_=rasterize(meshes,meta,image,tmp_path/'one.nii.gz')
    ids={e['id']:e['label'] for e in report['structures']}
    assert labels[12,12,12]==ids['bone']
    assert labels[17,12,12]==ids['b_deep']
    assert labels[7,12,12]==ids['a_deep']
    assert report['overlap_candidate_assignments']>0
    reverse={'coordinate_system':'RAS+_mm','structures':entries[::-1]}
    repeated,_,_=rasterize(dict(reversed(list(meshes.items()))),reverse,image,tmp_path/'two.nii.gz')
    np.testing.assert_array_equal(labels,repeated)


def test_dice_iou_hd95_in_physical_mm_and_empty_conventions():
    a=np.zeros((12,12,12),bool);a[2:7,2:7,2:7]=1;b=np.roll(a,1,axis=0)
    result=overlap_metrics(a,b,np.diag([2,3,4,1]))
    assert result['dice']==.8 and result['jaccard']==pytest.approx(2/3) and result['hd95_mm']==2
    assert overlap_metrics(a,np.zeros_like(a),np.eye(4))['hd95_mm'] is None
    empty=overlap_metrics(np.zeros_like(a),np.zeros_like(a),np.eye(4))
    assert empty['dice']==empty['jaccard']==1 and empty['hd95_mm']==0


def test_roundtrip_reports_subvoxel_fidelity_in_addition_to_native_identity():
    image=reference_image(np.diag([1.5,1.5,1.5,1.]))
    mesh=trimesh.creation.icosphere(subdivisions=2,radius=6);mesh.apply_translation([18,18,18])
    mask=binary_mask(mesh,image);result=roundtrip_metrics(mesh,mask,image)
    assert .9<result['native_grid_dsc']<=1
    assert .8<result['subvoxel_dsc']<1
    assert result['subvoxels_per_native_voxel']==8
    assert .7<result['voxel_to_mesh_volume_ratio']<1.3


def test_jacobian_extension_reproduces_known_affine_and_proper_rotation():
    image=reference_image(np.eye(4))
    mesh=trimesh.creation.icosphere(subdivisions=1,radius=5);mesh.apply_translation([12,12,12])
    mask=binary_mask(mesh,image)
    transform=np.diag([1.1,.9,1.05]);deformed=deform(mesh,mesh.vertices@transform.T+[.5,-1,.2])
    result=jacobian_estimate(mesh,deformed,mask,image,max_controls=42,max_samples=80)
    assert result['median']==pytest.approx(np.linalg.det(transform),abs=1e-6)
    assert result['folding_rate']==0
    rotation=np.array([[-1,0,0],[0,-1,0],[0,0,1]])
    turned=deform(mesh,(mesh.vertices-[12,12,12])@rotation.T+[12,12,12])
    result=jacobian_estimate(mesh,turned,mask,image,max_controls=42,max_samples=80)
    assert result['median']==pytest.approx(1,abs=1e-6) and result['folding_rate']==0
    assert result['not_a_unique_surface_derived_volumetric_jacobian']


def test_float_or_non_native_label_storage_rejected(tmp_path):
    image=reference_image()
    with pytest.raises(ValueError,match='uint8/uint16'):write_native_labels(np.zeros(image.shape),image,tmp_path/'bad.nii.gz')
    with pytest.raises(ValueError,match='native'):write_native_labels(np.zeros((2,2,2),np.uint16),image,tmp_path/'bad.nii.gz')


@pytest.fixture(scope='module')
def completed_benchmark():
    path=ROOT/'data/output/phase3_logs/benchmark_metrics.json'
    if not path.exists():
        pytest.skip('Missing Phase 3 benchmark artifacts. Generate with: python -m src.voxelize.evaluate_metrics')
    return json.loads(path.read_text())


@requires_paths(
    'data/output/phase3_logs/benchmark_metrics.json',
    'data/raw_patient/s0001/ct.nii.gz',
    'data/output/s0001_layered_muscles.nii.gz',
    'data/output/label_map.json',
    hint='python -m src.voxelize.evaluate_metrics',
)
def test_final_nifti_exact_native_grid_complete_labels_no_nan(completed_benchmark):
    ct=nib.load(ROOT/'data/raw_patient/s0001/ct.nii.gz')
    image=nib.load(ROOT/'data/output/s0001_layered_muscles.nii.gz');data=np.asarray(image.dataobj)
    mapping=json.loads((ROOT/'data/output/label_map.json').read_text())
    assert image.shape==ct.shape
    assert np.max(np.abs(image.affine-ct.affine))<1e-6
    assert data.dtype in (np.dtype('uint8'),np.dtype('uint16'))
    assert set(np.unique(data))=={0}|{e['label'] for e in mapping['structures']}
    assert np.isfinite(data).all()
    assert all(e['resolved_foreground_voxels']>0 for e in mapping['structures'])
    assert completed_benchmark['final_output_validation']['affine_max_abs_error']<1e-6
    print('NIfTI shape/affine/header checked; label IDs:',np.unique(data).tolist())


@requires_paths(
    'data/output/phase3_logs/benchmark_metrics.json',
    'data/atlas/atlas_metadata.json',
    'data/atlas/bones/pelvis.obj',
    'data/output/phase2_stage1/anchor_targets.json',
    'data/output/phase2_stage2',
    'data/output/phase2_accepted/stage2',
    hint='python -m src.registration.run_phase2 --run && python -m src.voxelize.evaluate_metrics',
)
def test_phase2_5_anchor_belly_and_topology_contract(completed_benchmark):
    meta,atlas=load_atlas(ROOT/'data/atlas/atlas_metadata.json')
    stage1=load_bundle(ROOT/'data/output/phase2_stage1',meta)
    final=load_bundle(ROOT/'data/output/phase2_stage2',meta)
    old=load_bundle(ROOT/'data/output/phase2_accepted/stage2',meta)
    anchors=json.loads((ROOT/'data/output/phase2_stage1/anchor_targets.json').read_text())
    for e in meta['structures']:
        n=e['id'];assert_topology(final[n],topology(atlas[n]))
        assert len(final[n].vertices)==len(atlas[n].vertices)
        if not e['layer']:continue
        indices=anchors[n]['indices'];target=np.array(anchors[n]['target_ras_mm'])
        rmse=np.sqrt(np.mean(np.sum((final[n].vertices[indices]-target)**2,axis=1)))
        assert rmse<1
        weights=attachment_weights(stage1[n].vertices,indices,15)
        np.testing.assert_array_equal(weights[indices],np.zeros(len(indices)))
        np.testing.assert_array_equal(final[n].vertices[weights>=1],old[n].vertices[weights>=1])
        metric=completed_benchmark['stages']['Stage 2 (Ours)']['attachment_zones']['structures'][n]
        assert metric['belly_vertices']>0 and metric['belly_penetrating_vertices']==0
        print(n,'anchor RMSE mm:',rmse,'protected belly vertices:',metric['belly_vertices'])


@requires_paths(
    'data/output/phase3_logs/benchmark_metrics.json',
    'data/output/phase3_logs/mpr_overlay_comparison.png',
    hint='python -m src.voxelize.evaluate_metrics',
)
def test_three_stage_metrics_complete_and_unknown_truth_is_null(completed_benchmark):
    report=completed_benchmark
    assert len(report['stages'])==3 and report['subjects']==1
    for name,stage in report['stages'].items():
        assert len(stage['structures'])==10
        assert stage['structures']['gluteus_medius_left']['overlap'] is None
        for item in stage['structures'].values():
            if item['overlap'] is not None:
                assert 0<=item['overlap']['dice']<=1 and 0<=item['overlap']['jaccard']<=1
            if item['roundtrip'].get('status')=='ok':
                assert 0<item['roundtrip']['subvoxel_dsc']<=1
            else:
                assert item['roundtrip']['subvoxel_dsc'] is None and 'status' in item['roundtrip']
            if item['layer']>0:
                assert item['volume_preservation_ratio']>0
                assert np.isfinite(item['jacobian_determinant_estimate']['median'])
        print(name,stage['summary'])
    assert all(report['acceptance'].values())
    assert (ROOT/'data/output/phase3_logs/mpr_overlay_comparison.png').exists()


@pytest.mark.parametrize('module',['src.voxelize.mesh_to_nifti','src.voxelize.evaluate_metrics'])
def test_standalone_module_checks(module):
    subprocess.run([sys.executable,'-m',module,'--self-test'],cwd=ROOT,check=True,capture_output=True,text=True)


if __name__=='__main__':
    raise SystemExit(pytest.main([__file__,'-v','-s',*sys.argv[1:]]))
