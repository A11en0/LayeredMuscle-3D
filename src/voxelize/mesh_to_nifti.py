"""Native-grid, RAS+ millimeter mesh rasterization with deterministic ownership.
CLI: python -m src.voxelize.mesh_to_nifti --self-test or --help.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
import nibabel as nib
import numpy as np
from src.geometry import validate
from src.preprocess.surfaces import load_volume, normalize_world
from src.registration.phase2_common import load_atlas, load_bundle, ray_scene, query_scene


def native_bbox(mesh, reference):
    """Apply full inverse world affine to vertices; native axis order stays i,j,k."""
    world = normalize_world(reference)
    voxel_vertices = nib.affines.apply_affine(np.linalg.inv(world.affine), mesh.vertices)
    low = np.maximum(np.floor(voxel_vertices.min(0)).astype(int)-1, 0)
    high = np.minimum(np.ceil(voxel_vertices.max(0)).astype(int)+2, np.array(reference.shape))
    return low, high


def signed_roi(mesh, reference, chunk_size=100_000):
    validate(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise ValueError('Rasterization requires a closed consistently wound mesh')
    if chunk_size < 1: raise ValueError('chunk_size must be positive')
    world = normalize_world(reference)
    low, high = native_bbox(mesh, reference)
    dims = high-low
    if (dims <= 0).any(): return low, high, np.empty((0,), np.float32)
    output = np.empty(tuple(dims), np.float32)
    flat_output = output.ravel()
    scene = ray_scene(mesh)
    for start in range(0, output.size, chunk_size):
        indices = np.arange(start, min(start+chunk_size, output.size))
        voxel = np.column_stack(np.unravel_index(indices, tuple(dims)))+low
        points = nib.affines.apply_affine(world.affine, voxel)
        flat_output[start:start+len(indices)] = query_scene(scene, points, signed=True)
    if not np.isfinite(output).all(): raise ValueError('Non-finite mesh signed distance')
    return low, high, output


def binary_mask(mesh, reference):
    low, high, sdf = signed_roi(mesh, reference)
    mask = np.zeros(reference.shape, bool)
    if sdf.size: mask[tuple(slice(int(a),int(b)) for a,b in zip(low,high))] = sdf < 0
    return mask


def write_native_labels(labels, reference, path):
    """Preserve native spatial header. Datatype/bitpix necessarily describe labels.

    Byte-identical CT headers are impossible when its intensity dtype changes.
    This function explicitly audits every loaded-header field that differs.
    """
    labels = np.asarray(labels)
    if labels.shape != reference.shape or labels.dtype not in (np.dtype('uint8'),np.dtype('uint16')):
        raise ValueError('Labels must be uint8/uint16 on the native 3D grid')
    header = reference.header.copy()
    header.set_data_dtype(labels.dtype)
    image = reference.__class__(labels, reference.affine, header)
    image.header.set_slope_inter(1., 0.)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.partial.nii.gz')
    try:
        nib.save(image, temporary)
        reloaded = nib.load(temporary)
        error = float(np.max(np.abs(reloaded.affine-reference.affine)))
        if reloaded.shape != reference.shape or error >= 1e-6:
            raise ValueError('Label export changed native shape/affine')
        if not np.array_equal(np.asarray(reloaded.dataobj), labels):
            raise ValueError('Label serialization/scaling changed IDs')
        def equal_field(key):
            a,b=reference.header[key],reloaded.header[key]
            return np.array_equal(a,b,equal_nan=True) if np.asarray(a).dtype.kind in 'fc' else np.array_equal(a,b)
        changed = [k for k in reference.header.keys() if not equal_field(k)]
        allowed = {'datatype','bitpix','scl_slope','scl_inter'}
        if set(changed)-allowed: raise ValueError(f'Unexpected header changes: {changed}')
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    return {'shape':list(reloaded.shape),'affine_max_abs_error':error,
            'header_changed_fields':changed,'header_preserved_except_label_storage':True,
            'data_dtype':str(labels.dtype),'labels':np.unique(labels).astype(int).tolist()}


def rasterize(meshes, meta, reference, output, label_map_path=None, save_raw=False, overwrite=False):
    output = Path(output)
    if output.exists() and not overwrite: raise FileExistsError(output)
    entries = sorted(meta['structures'],key=lambda e:(e['layer'],e['id']))
    if meta.get('coordinate_system')!='RAS+_mm' or set(meshes)!=set(e['id'] for e in entries):
        raise ValueError('Meshes/metadata must match in RAS+_mm')
    if len(entries)>65535: raise ValueError('Too many labels for uint16')
    labels = np.zeros(reference.shape,np.uint16)
    winning_layer = np.full(reference.shape,255,np.uint8)
    winning_depth = np.full(reference.shape,-np.inf,np.float32)
    raw_masks, records, conflicts = {}, [], 0
    for label_id,e in enumerate(entries,1):
        mesh = meshes[e['id']]
        low, high, sdf = signed_roi(mesh, reference)
        raw = np.zeros(reference.shape,bool)
        if sdf.size:
            roi = tuple(slice(int(a),int(b)) for a,b in zip(low,high))
            inside = sdf<0;raw[roi] = inside
            current,layer,depth = labels[roi],winning_layer[roi],winning_depth[roi]
            conflicts += int((inside & (current!=0)).sum())
            # Strict anatomical priority; within a layer, deepest interior wins.
            # Stable lower IDs win ties to within 1e-6 mm, independent of file order.
            better = inside & ((current==0) | (e['layer']<layer) |
                               ((e['layer']==layer)&((-sdf>depth+1e-6) |
                                ((np.abs(-sdf-depth)<=1e-6)&(label_id<current)))))
            current[better]=label_id;layer[better]=e['layer'];depth[better]=-sdf[better]
        if save_raw: raw_masks[e['id']]=raw
        voxel = nib.affines.apply_affine(np.linalg.inv(normalize_world(reference).affine),mesh.vertices)
        clipped = np.any((voxel<-.5)|(voxel>np.asarray(reference.shape)-.5),axis=1)
        records.append({'label':label_id,'id':e['id'],'name_en':e['name_en'],'name_zh':e['name_zh'],
                        'layer':e['layer'],'raw_foreground_voxels':int(raw.sum()),
                        'mesh_vertices_outside_fov_fraction':float(clipped.mean())})
    for item in records: item['resolved_foreground_voxels']=int((labels==item['label']).sum())
    missing=[r['id'] for r in records if not r['resolved_foreground_voxels']]
    if missing: raise ValueError(f'Structures absent at native resolution/FOV; no IDs invented: {missing}')
    validation = write_native_labels(labels,reference,output)
    result = {'schema_version':1,'coordinate_system':'RAS+_mm','native_index_order':'i,j,k (unchanged input array axes)',
              'background_label':0,'priority':['Bones','Layer_1_Deep','Layer_2_Mid','Layer_3_Superficial'],
              'same_layer_rule':'largest interior |SDF|; lower stable label ID breaks ties',
              'boundary_policy':'voxel center strictly inside (SDF < 0)',
              'overlap_candidate_assignments':conflicts,'structures':records,'validation':validation,
              'labels_sha256':hashlib.sha256(labels.tobytes()).hexdigest()}
    map_path = Path(label_map_path) if label_map_path else output.with_name('label_map.json')
    map_path.parent.mkdir(parents=True,exist_ok=True)
    map_path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps({'stage':'mesh_to_nifti','output':str(output),'labels':len(records),'conflicts_resolved':conflicts,**validation}),flush=True)
    return labels,result,raw_masks


def self_test():
    import trimesh
    affine=np.array([[-2,.2,0,30],[0,1.5,.1,-10],[0,0,3,-20],[0,0,0,1.]])
    image=nib.Nifti1Image(np.zeros((20,22,24),np.int16),affine);image.header.set_xyzt_units('mm')
    mesh=trimesh.creation.box([12,12,18]);mesh.apply_translation(nib.affines.apply_affine(image.affine,[10,10,10]))
    meta={'coordinate_system':'RAS+_mm','structures':[{'id':'test','layer':1,'name_en':'Test','name_zh':'测试'}]}
    with tempfile.TemporaryDirectory() as directory:
        labels,report,_=rasterize({'test':mesh},meta,image,Path(directory)/'labels.nii.gz')
        assert labels[10,10,10]==1 and not labels[0,0,0]
        print(json.dumps({'self_test':'passed','affine_error':report['validation']['affine_max_abs_error']}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',default='data/atlas/atlas_metadata.json');p.add_argument('--meshes',default='data/output/phase2_stage2')
    p.add_argument('--ct',default='data/raw_patient/s0001/ct.nii.gz');p.add_argument('--output',default='data/output/s0001_layered_muscles.nii.gz')
    p.add_argument('--label-map',default=None);p.add_argument('--overwrite',action='store_true');p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:return self_test()
    meta,_=load_atlas(a.metadata)
    rasterize(load_bundle(a.meshes,meta),meta,nib.load(a.ct),a.output,a.label_map,overwrite=a.overwrite)


if __name__=='__main__':main()
