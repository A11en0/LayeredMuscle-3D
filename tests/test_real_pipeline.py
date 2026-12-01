"""Phase 5 network safety, input isolation, and real provenance regressions."""
import gzip,io,json,re,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from scripts.fetch_real_patient import RangeZIP,self_test as range_self_test
from scripts.run_real_pipeline import configure
from src.registration.phase2_common import load_targets,load_atlas,signatures
from tests.conftest import requires_paths
ROOT=Path(__file__).resolve().parents[1]

def test_range_refuses_full_archive():range_self_test()

def test_selective_zip_seeks_and_crc(tmp_path):
    data=io.BytesIO()
    with zipfile.ZipFile(data,'w',compression=zipfile.ZIP_DEFLATED)as z:
        z.writestr('case/mask.nii.gz',b'known payload'*100)
        z.writestr('unrelated/large.bin',b'not requested'*100000)
    binary=data.getvalue();requests=[]
    class Response:
        status=206
        def __init__(self,a,b):self.data=binary[a:b+1];self.headers={'Content-Range':f'bytes {a}-{b}/{len(binary)}'}
        def read(self,n):return self.data[:n]
        def __enter__(self):return self
        def __exit__(self,*a):pass
    def get(request,**kwargs):
        a,b=map(int,re.search(r'bytes=(\d+)-(\d+)',request.get_header('Range')).groups());requests.append((a,b));return Response(a,b)
    with patch('urllib.request.urlopen',side_effect=get):
        reader=RangeZIP('https://example.invalid/data.zip',len(binary),tmp_path)
        with zipfile.ZipFile(reader)as z:assert z.read('case/mask.nii.gz')==b'known payload'*100
        assert all(b-a+1<=65536 for a,b in requests)

def test_hidden_muscles_are_not_opened_by_registration():
    source={'structures':[{'id':name,'layer':layer}for name,layer in [('hip_left',0),('gluteus_medius_left',2),('gluteus_minimus_left',1),('gluteus_maximus_left',3),('iliopsoas_left',1)]]}
    weak=configure(source,'/target','weak');full=configure(source,'/target','full');opened=[]
    with patch('src.registration.phase2_common.trimesh.load',side_effect=lambda path,**kw:opened.append(Path(path).stem)or path):
        targets=load_targets(weak,registration_only=True)
        assert set(targets)=={'hip_left','gluteus_maximus_left','iliopsoas_left'}
        assert not any('medius'in n or'minimus'in n for n in opened)
        assert len(load_targets(full,registration_only=True))==5
        assert len(load_targets(weak))==5
    assert all('registration_observed'not in e for e in source['structures'])

@requires_paths(
    'data/atlas_real/atlas_metadata.json',
    'data/atlas_real/bones/sacrum.obj',
    hint='python scripts/fetch_real_patient.py && python scripts/build_real_atlas.py',
)
def test_real_atlas_provenance_topology_and_candidates():
    path=ROOT/'data/atlas_real/atlas_metadata.json'
    meta,meshes=load_atlas(path)
    assert meta['synthetic']is False and meta['source_case_id']!='s0001'
    assert len(meshes)==15
    assert meta['static_cleanup']['after']['any_penetration_ratio']==0
    for entry in meta['structures']:
        mesh=meshes[entry['id']];assert mesh.is_watertight
        assert signatures(mesh)==entry['topology']
        assert np.all((mesh.visual.uv>=0)&(mesh.visual.uv<=1))
        if entry['layer']:
            assert max(entry['anchor_distance_mm'].values())<3.5
            assert set(entry['origin_vertex_indices']).isdisjoint(entry['insertion_vertex_indices'])
            assert np.all(mesh.visual.uv[entry['origin_vertex_indices'],1]==0)
            assert np.all(mesh.visual.uv[entry['insertion_vertex_indices'],1]==1)

@requires_paths(
    'data/raw_patient/real_case_01/sample_provenance.json',
    'data/raw_patient/real_case_01/ct.nii.gz',
    'data/download_cache/totalsegmentator/original_members/s0001/ct.nii.gz',
    hint='python scripts/fetch_real_patient.py',
)
def test_original_ct_payload_preserved_by_unit_declaration():
    import nibabel as nib
    patient=ROOT/'data/raw_patient/real_case_01'
    provenance=json.loads((patient/'sample_provenance.json').read_text());source=provenance['source_case_id']
    original=ROOT/'data/download_cache/totalsegmentator/original_members'/source/'ct.nii.gz'
    original_bytes=bytearray(gzip.decompress(original.read_bytes()));canonical=bytearray(gzip.decompress((patient/'ct.nii.gz').read_bytes()))
    assert canonical[123]&7==2
    original_bytes[123]=canonical[123];assert original_bytes==canonical
    ct=nib.load(patient/'ct.nii.gz')
    for file in (patient/'segmentations').glob('*.nii.gz'):
        mask=nib.load(file);assert mask.shape==ct.shape;np.testing.assert_allclose(mask.affine,ct.affine,atol=1e-6,rtol=0)
    assert 220<=provenance['validation']['pelvis_width_ras_mm']<=340

@requires_paths(
    'data/output/phase5_logs/real_benchmark_metrics.json',
    'data/raw_patient/real_case_01/ct.nii.gz',
    'data/output/real_case_01/weak/s0001_layered_muscles.nii.gz',
    'data/output/real_case_01/full/s0001_layered_muscles.nii.gz',
    hint='python scripts/run_real_pipeline.py',
)
def test_clinical_outputs_native_grid_and_no_hidden_input_leakage():
    import nibabel as nib
    path=ROOT/'data/output/phase5_logs/real_benchmark_metrics.json'
    report=json.loads(path.read_text());assert report['synthetic']is False
    assert set(report['supervision_comparison'])=={'weak','full'}
    ct=nib.load(ROOT/'data/raw_patient/real_case_01/ct.nii.gz')
    for mode in ['weak','full']:
        directory=ROOT/'data/output/real_case_01'/mode
        audit=json.loads((directory/'input_isolation_audit.json').read_text())
        if mode=='weak':
            assert len(audit['evaluation_only_mesh_ids'])==4
            assert not any(n.startswith(('gluteus_medius','gluteus_minimus'))for n in audit['registration_mesh_ids'])
        labels=nib.load(directory/'s0001_layered_muscles.nii.gz');assert labels.shape==ct.shape
        np.testing.assert_allclose(labels.affine,ct.affine,atol=1e-6,rtol=0)
        assert np.array_equal(np.unique(np.asarray(labels.dataobj)),np.arange(16))
        result=json.loads((directory/'benchmark/benchmark_metrics.json').read_text())
        assert all(result['integrity_acceptance'].values())
        assert result['surface_pair_audit']['protected_belly_triangle_contacts']==0
        for stage in result['stages'].values():
            assert len(stage['structures'])==15
            assert all(r['overlap']is not None for r in stage['structures'].values())
            assert all(r['topology_exact']for r in stage['structures'].values())

def test_zero_vertex_penetration_does_not_imply_disjoint_surfaces():
    import trimesh
    from src.registration.phase2_common import ray_scene,query_scene
    from src.registration.stage2_diff_refine import attachment_pair_contacts
    # Orthogonal closed bars cross through one another without either bar's
    # vertices lying inside the other. A vertex-only gate must miss this case.
    inner=trimesh.creation.box([40,2,40]);outer=trimesh.creation.box([20,60,20])
    assert np.all(query_scene(ray_scene(inner),outer.vertices,signed=True)>0)
    contacts=attachment_pair_contacts(inner,outer,np.ones(len(outer.vertices)))
    assert contacts['protected_belly_triangle_contacts']>0
