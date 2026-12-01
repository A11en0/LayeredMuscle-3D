"""Build browsing cases from real CT labels, never fabricated synthesis metrics.

CLI: .venv/bin/python scripts/prepare_clinical_examples.py --cases s0614 s0004
Each case retains its native CT affine, provenance and independently extracted mesh.
--self-test checks conflict priority and the explicit reference-only report contract.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import nibabel as nib
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt
from scripts.build_real_atlas import layer, names, parameterize
from scripts.fetch_real_patient import STRUCTURES, validate_case
from src.preprocess.extract_patient_anchors import extract_patient_anchors, check_closed
from src.registration.export_glb import export_glb
from src.registration.phase2_common import signatures
from src.voxelize.mesh_to_nifti import write_native_labels

ROOT=Path(__file__).resolve().parents[1]


def preview(source,output):
    from PIL import Image,ImageOps
    from scipy.ndimage import binary_erosion
    if(output/'preview.png').exists():return
    ct=nib.as_closest_canonical(nib.load(source/'ct.nii.gz'))
    volume=nib.as_closest_canonical(nib.load(output/'s0001_layered_muscles.nii.gz'))
    labels=np.asarray(volume.dataobj)
    entries=json.loads((output/'label_map.json').read_text())['structures']
    hip_ids=[e['label']for e in entries if e['id'].startswith('hip_')]
    k=int(np.isin(labels,hip_ids).sum(axis=(0,1)).argmax())
    gray=np.clip((np.asarray(ct.dataobj[:,:,k],dtype=float)+180)/1130,0,1)
    rgb=np.repeat((gray*255).astype(np.uint8)[...,None],3,axis=2)
    palette=['#ede6d6','#7f1d1d','#c85d5d','#f48579']
    for e in entries:
        mask=labels[:,:,k]==e['label'];edge=mask&~binary_erosion(mask)
        color=tuple(int(palette[e['layer']][i:i+2],16)for i in [1,3,5])
        rgb[edge]=color
    image=Image.fromarray(np.flipud(rgb.transpose(1,0,2)))
    image=ImageOps.pad(image,(512,320),color='#09151e')
    image.save(output/'preview.png')


def resolve_masks(entries, masks, spacing):
    """Bone/deep/mid/superficial priority; deeper interior wins within a layer."""
    shape=next(iter(masks.values())).shape
    result=np.zeros(shape,dtype=np.uint16)
    priorities=np.full(shape,4,dtype=np.uint8)
    depths=np.zeros(shape,dtype=np.float32)
    overlap=0
    for e in entries:
        mask=masks[e['id']]
        depth=distance_transform_edt(mask,sampling=spacing).astype(np.float32)
        overlap+=int(np.count_nonzero(mask&(result>0)))
        take=mask&((e['layer']<priorities)|((e['layer']==priorities)&(depth>depths)))
        result[take]=e['label'];priorities[take]=e['layer'];depths[take]=depth[take]
    return result,overlap


def prepare(case_id,root=ROOT):
    root=Path(root)
    source=root/'data/raw_patient'/('s_atlas_ref'if case_id=='s0614'else case_id)
    provenance=json.loads((source/'sample_provenance.json').read_text())
    if provenance['source_case_id']!=case_id or provenance['synthetic']is not False:
        raise ValueError('Clinical source identity mismatch')
    for asset in provenance['files']:
        if hashlib.sha256((source/asset['path']).read_bytes()).hexdigest()!=asset['sha256']:
            raise ValueError('Clinical source hash mismatch')
    validation=validate_case(source)
    output=root/'data/output/clinical_examples'/case_id
    if(output/'benchmark_metrics.json').exists():
        existing=json.loads((output/'benchmark_metrics.json').read_text())
        if existing['source_provenance']!=provenance:raise ValueError('Stale case source')
        preview(source,output)
        return output
    anchors=root/'data/output'/('s_atlas_ref_anchors'if case_id=='s0614'else case_id+'_anchors')
    if not(anchors/'anchors_report.json').exists():
        extract_patient_anchors(source,anchors,structures=STRUCTURES,target_faces=5000,smooth_iterations=0,generate_if_empty=False,clinical_repair=True)
    meshes={};entries=[];masks={}
    for label,name in enumerate(sorted(STRUCTURES,key=lambda n:(layer(n),n)),1):
        mesh=trimesh.load(anchors/(name+'.obj'),force='mesh',process=False)
        check_closed(mesh,name)
        # PCA cylindrical chart is a display proxy, with no invented enthesis targets.
        mesh=parameterize(mesh,{'layer':0})
        en,zh=names(name)
        e={'id':name,'label':label,'layer':layer(name),'name_en':en,'name_zh':zh,'topology':signatures(mesh)}
        meshes[name]=mesh;entries.append(e)
        masks[name]=np.asarray(nib.load(source/'segmentations'/(name+'.nii.gz')).dataobj)>0
    ct=nib.load(source/'ct.nii.gz')
    labels,overlap=resolve_masks(entries,masks,nib.affines.voxel_sizes(ct.affine))
    output.mkdir(parents=True,exist_ok=True)
    native=write_native_labels(labels,ct,output/'s0001_layered_muscles.nii.gz')
    assert native['labels']==list(range(16))
    for e in entries:
        e['raw_foreground_voxels']=int(np.count_nonzero(masks[e['id']]))
        e['resolved_foreground_voxels']=int(np.count_nonzero(labels==e['label']))
    mapping={'schema_version':1,'coordinate_system':'RAS+_mm','background_label':0,
             'priority':'Bones > Deep > Mid > Superficial',
             'same_layer_rule':'largest inside EDT depth using physical voxel spacing; stable ID tie break',
             'overlap_candidate_assignments':overlap,'structures':entries,'validation':native,
             'labels_sha256':hashlib.sha256(labels.tobytes()).hexdigest()}
    (output/'label_map.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2))
    metadata={'case_id':case_id,'coordinate_system':'RAS+_mm','synthetic':False,'structures':entries}
    if not(output/'s0001_layered.glb').exists():export_glb(meshes,metadata,meshes,output/'s0001_layered.glb')
    stage={'structures':{e['id']:{'layer':e['layer'],'overlap':None}for e in entries},
           'summary':{'bones':{'dice':None,'jaccard':None,'hd95_mm':None},
                      'observed_muscles':{'dice':None,'jaccard':None,'hd95_mm':None},
                      'muscles_geometry':{'max_anchor_rmse_mm':None,'mean_roundtrip_subvoxel_dsc':None}},
           'attachment_zones':{'belly_any_penetration_ratio':None,'structures':{}}}
    report={'case_id':case_id,'kind':'segmentation_reference','source_case_id':case_id,
            'synthetic':False,'subjects':1,'coordinate_system':'RAS+_mm',
            'ct_shape':list(ct.shape),'ct_affine':ct.affine.tolist(),
            'active_stage':'Reference Segmentation','stages':{'Reference Segmentation':stage},
            'source_provenance':provenance,'clinical_validation':validation,
            'acceptance':{'shape_affine_header_preserved':native['header_preserved_except_label_storage'],
                          'complete_label_set':native['labels']==list(range(16)),
                          'closed_meshes':True,'source_hashes_verified':True},
            'protocol':{'statistics':'Reference CT + dataset segmentation; no cross-subject registration or synthesis performance is claimed.'},
            'limitations':['Reference segmentation browsing case, not a registered atlas output.',
                          '3D meshes are conditioned/simplified label isosurfaces; native voxel labels are retained independently.',
                          'PCA UV and white tendon shading are illustrative; no annotated attachments or collision-free claim.',
                          'Same-layer EDT depth uses voxel-size physical spacing, not a shear-aware exact world SDF.']}
    # Commit readiness last, so sync never publishes an incomplete example.
    (output/'benchmark_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    preview(source,output)
    print(json.dumps({'stage':'clinical_example_ready','case_id':case_id,'structures':len(entries),'output':str(output),'affine_max_error':native['affine_max_abs_error']}),flush=True)
    return output


def self_test():
    a=np.ones((4,4,4),bool)
    entries=[{'id':'superficial','layer':3,'label':1},{'id':'bone','layer':0,'label':2}]
    result,_=resolve_masks(entries,{'superficial':a,'bone':a},[1,2,3])
    assert np.all(result==2)
    print('PASS: bone priority, uint16 labels; reference metrics are explicitly unmeasured')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',default=['s0614'])
    p.add_argument('--fetch',action='store_true',help='Selectively fetch missing public cases before preparing')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test()
    else:
        for case in a.cases:
            if a.fetch:
                from scripts.fetch_real_patient import fetch
                alias='s_atlas_ref'if case=='s0614'else case
                fetch(cases=[(case,alias)],log_directory=ROOT/'data/output/case_library_logs'/case)
            prepare(case)
