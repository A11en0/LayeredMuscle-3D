"""Native clinical reference cases retain separate identities and unmeasured metrics."""
import hashlib
import json
from pathlib import Path
import nibabel as nib
import numpy as np
import pytest
from scripts.prepare_clinical_examples import resolve_masks
from tests.conftest import requires_paths

ROOT=Path(__file__).resolve().parents[1]


def test_bone_priority_independent_of_iteration_order():
    entries=[{'id':'muscle','layer':3,'label':1},{'id':'bone','layer':0,'label':2}]
    mask=np.ones((5,6,7),bool)
    for order in [entries,entries[::-1]]:
        result,_=resolve_masks(order,{'muscle':mask,'bone':mask},[1,1,2])
        assert result.dtype==np.uint16
        assert np.all(result==2)


def test_same_layer_overlap_goes_to_deeper_interior():
    large=np.zeros((9,9,9),bool);large[1:8,1:8,1:8]=True
    small=np.zeros_like(large);small[3:6,3:6,3:6]=True
    entries=[{'id':'small','layer':1,'label':1},{'id':'large','layer':1,'label':2}]
    result,_=resolve_masks(entries,{'small':small,'large':large},[1,1,1])
    assert result[4,4,4]==2
    assert result[0,0,0]==0


@requires_paths(
    'data/output/clinical_examples/s0004/benchmark_metrics.json',
    'data/output/clinical_examples/s0006/benchmark_metrics.json',
    'data/output/clinical_examples/s0614/benchmark_metrics.json',
    'data/raw_patient/s0004/ct.nii.gz',
    'data/raw_patient/s0006/ct.nii.gz',
    'data/raw_patient/s_atlas_ref/ct.nii.gz',
    hint='python scripts/prepare_clinical_examples.py',
)
def test_published_examples_are_distinct_real_native_grid_references():
    paths=[ROOT/'data/output/clinical_examples'/case for case in ['s0004','s0006','s0614']]
    identities=[];hashes=[]
    for path in paths:
        report=json.loads((path/'benchmark_metrics.json').read_text())
        assert report['kind']=='segmentation_reference'
        assert report['synthetic']is False
        assert list(report['stages'])==['Reference Segmentation']
        assert report['stages']['Reference Segmentation']['summary']['bones']['dice']is None
        assert report['stages']['Reference Segmentation']['summary']['muscles_geometry']['max_anchor_rmse_mm']is None
        provenance=report['source_provenance'];identities.append(provenance['source_case_id'])
        alias='s_atlas_ref'if path.name=='s0614'else path.name
        ct_path=ROOT/'data/raw_patient'/alias/'ct.nii.gz';ct=nib.load(ct_path)
        hashes.append(hashlib.sha256(ct_path.read_bytes()).hexdigest())
        labels=nib.load(path/'s0001_layered_muscles.nii.gz')
        assert labels.shape==ct.shape
        np.testing.assert_array_equal(labels.affine,ct.affine)
        assert np.array_equal(np.unique(np.asarray(labels.dataobj)),np.arange(16))
        mapping=json.loads((path/'label_map.json').read_text());assert len(mapping['structures'])==15
        assert(path/'preview.png').stat().st_size>1000
    assert len(set(identities))==len(set(hashes))==3
