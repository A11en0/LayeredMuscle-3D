"""Synthetic layered prior with fixed faces/UVs and bone-proximal attachments.
Run --self-test, or --patient-anchors data/output/s0001_anchors --output data/atlas.
"""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from src.geometry import deform
from src.registration.phase2_common import ray_scene, query_scene, write_obj, read_mesh, signatures

NAMES = {'pelvis': ('Pelvis', '骨盆'), 'femur_left': ('Left femur', '左股骨'),
         'iliopsoas_left': ('Left iliopsoas', '左髂腰肌'), 'gluteus_maximus_left': ('Left gluteus maximus', '左臀大肌'),
         'gluteus_medius_left': ('Left gluteus medius (synthetic prior)', '左臀中肌（合成先验）')}
FOLDERS = {0: 'bones', 1: 'layer_1_deep', 2: 'layer_2_mid', 3: 'layer_3_superficial'}


def ellipsoid(center, radii, subdivisions=3):
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions)
    unit = mesh.vertices.copy()
    mesh.vertices = unit*np.asarray(radii)+center
    uv = np.column_stack([(np.arctan2(unit[:,1], unit[:,0])+np.pi)/(2*np.pi), np.arccos(np.clip(unit[:,2],-1,1))/np.pi])
    # Float32-representable UVs guarantee exact glTF UV serialization later.
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv.astype(np.float32).astype(np.float64))
    return mesh


def anatomical_clearance_prior(body,obstacles,spacing=1.0):
    """Synthetic CSG prior: retain coarse outline, subtract inner anatomy once
    during template construction, before topology is frozen for registration.
    """
    from src.registration.stage2_diff_refine import WorldSDF
    from skimage.measure import marching_cubes
    field=WorldSDF([body],spacing=spacing,padding=3)
    values=field.values.numpy()[0,0].copy();shape=values.shape
    z,y,x=np.indices(shape);points=field.origin.numpy()+np.column_stack([x.ravel(),y.ravel(),z.ravel()])*spacing
    distance=np.full(len(points),np.inf)
    for mesh in obstacles:distance=np.minimum(distance,query_scene(ray_scene(mesh),points,signed=True))
    from scipy.ndimage import gaussian_filter
    sdf=gaussian_filter(np.maximum(values,.9-distance.reshape(shape)),sigma=.55)
    vertices,faces,_,_=marching_cubes(sdf,level=.013,allow_degenerate=False)
    vertices=vertices[:,::-1].astype(np.float64)*spacing+field.origin.numpy().astype(float)
    result=trimesh.Trimesh(vertices,faces,process=False)
    if result.volume<0:result.faces=result.faces[:,::-1]
    from src.preprocess.extract_patient_anchors import check_closed
    check_closed(result,'raw CSG prior')
    import open3d as o3d
    native=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(result.vertices),o3d.utility.Vector3iVector(result.faces))
    original_euler=result.euler_number
    for budget in (2500,5000,7500,len(result.faces)):
        decimated=native.simplify_quadric_decimation(budget) if len(result.faces)>budget else native
        candidate=trimesh.Trimesh(np.asarray(decimated.vertices).copy(),np.asarray(decimated.triangles).copy(),process=False)
        try:check_closed(candidate,'decimated CSG prior')
        except ValueError:continue
        if candidate.euler_number!=original_euler:continue
        result=candidate;break
    else:raise ValueError('No valid CSG prior decimation')
    q=(result.vertices-result.bounds.mean(0))/np.maximum(result.extents,1)
    norms=np.linalg.norm(q,axis=1)
    uv=np.column_stack([(np.arctan2(q[:,1],q[:,0])+np.pi)/(2*np.pi),np.arccos(np.clip(q[:,2]/np.maximum(norms,1e-10),-1,1))/np.pi])
    result.visual=trimesh.visual.texture.TextureVisuals(uv=uv.astype(np.float32).astype(float))
    from src.preprocess.extract_patient_anchors import check_closed
    check_closed(result,'constructed CSG prior')
    return result


def prepare_atlas(patient_anchors='data/output/s0001_anchors', output='data/atlas', subdivisions=3):
    patient_anchors, output = Path(patient_anchors).resolve(), Path(output).resolve()
    if (output/'atlas_metadata.json').exists(): raise FileExistsError('Atlas metadata already exists; refusing to overwrite')
    if any(output.rglob('*.obj')) or any(output.rglob('*.npz')) or any(output.rglob('*.glb')):
        raise FileExistsError('Atlas assets already exist; provide metadata rather than replace them')
    report = json.loads((patient_anchors/'anchors_report.json').read_text())
    if not report['sample_provenance'].get('synthetic'):
        raise ValueError('Automatic anatomical primitive generation is restricted to the declared synthetic fixture')
    source, entries = {}, []
    for name, record in report['structures'].items():
        patient = trimesh.load(patient_anchors/record['obj'], process=False, force='mesh')
        parts = []
        for component in patient.split(only_watertight=False):
            bounds = component.bounds
            parts.append(ellipsoid(bounds.mean(0), (bounds[1]-bounds[0])/2, subdivisions))
        mesh = trimesh.util.concatenate(parts)
        layer = {'iliopsoas_left': 1, 'gluteus_maximus_left': 3}.get(name, 0)
        en, zh = NAMES.get(name, (f'Lumbar vertebra {name[-1]}', f'第{name[-1]}腰椎'))
        source[name] = mesh
        entries.append({'id': name, 'name_en': en, 'name_zh': zh, 'layer': layer,
                        'patient_mesh': str(patient_anchors/record['obj']), 'matched_phase1_structure': True})
    # Phase 1 has only TWO coarse muscles. The middle layer is an explicitly
    # unobserved prior, never assigned invented ground truth or a Chamfer score.
    a, b = source['gluteus_maximus_left'], source['pelvis']
    pelvis_parts = b.split(only_watertight=False)
    near = min(pelvis_parts, key=lambda p: np.linalg.norm(p.bounds.mean(0)-a.bounds.mean(0)))
    center = a.bounds.mean(0)*.55 + near.bounds.mean(0)*.45
    source['gluteus_medius_left'] = ellipsoid(center, a.extents*np.array([.34,.31,.36]), subdivisions)
    entries.append({'id':'gluteus_medius_left', 'name_en': NAMES['gluteus_medius_left'][0], 'name_zh':NAMES['gluteus_medius_left'][1],
                    'layer':2, 'patient_mesh':None, 'matched_phase1_structure':False, 'synthetic_unobserved_prior':True})
    # Construct nonoverlapping anatomical priors instead of copying overlapping
    # coarse patient solids. Only this preparation stage may establish faces.
    ordered=sorted(entries,key=lambda e:e['layer'])
    for e in ordered:
        if e['layer']:
            obstacles=[source[inner['id']] for inner in ordered if inner['layer']<e['layer']]
            source[e['id']]=anatomical_clearance_prior(source[e['id']],obstacles)
    center = np.vstack([m.vertices for m in source.values()]).mean(0)
    rotation = Rotation.from_euler('xyz', [8,-10,14], degrees=True).as_matrix()
    def warp(points, muscle=False):
        q = points-center
        q = q*np.array([1.15,.85,1.08])
        q[:,0] += 5*np.sin(q[:,2]/45)
        q[:,1] += 3*np.sin(q[:,2]/38)
        if muscle:
            q[:,0] += 2.8*np.sin(q[:,2]/23)
            q[:,1] += 2*np.cos(q[:,0]/18)
        return q@rotation.T + center + [16,-12,10]
    meshes = {e['id']: deform(source[e['id']], warp(source[e['id']].vertices, e['layer'] > 0)) for e in entries}
    bone_entries = [e for e in entries if e['layer'] == 0]
    scenes = {e['id']:ray_scene(meshes[e['id']]) for e in bone_entries}
    for entry in entries:
        name, mesh = entry['id'], meshes[entry['id']]
        if entry['layer']:
            distances, bone_points, bone_names = [], [], []
            for bone, scene in scenes.items():
                points = query_scene(scene, mesh.vertices)[0]
                distances.append(np.linalg.norm(mesh.vertices-points, axis=1)); bone_points.append(points); bone_names.append(bone)
            distances = np.stack(distances)
            nearest = distances.argmin(0); distance = distances.min(0)
            eligible = np.flatnonzero(distance < 3.)
            if len(eligible) < 4: raise ValueError(f'{name}: insufficient genuine bone-proximal anchor vertices')
            ranked = eligible[np.argsort(mesh.vertices[eligible,2])]
            count = min(6, len(ranked)//2)
            insertion, origin = ranked[:count], ranked[-count:]
            indices = np.r_[origin,insertion]
            entry.update(origin_vertex_indices=origin.tolist(), insertion_vertex_indices=insertion.tolist(),
                         anchor_bones={str(i):bone_names[nearest[i]] for i in indices},
                         atlas_bone_surface_points={str(i):bone_points[nearest[i]][i].tolist() for i in indices},
                         anchor_distance_mm={str(i):float(distance[i]) for i in indices})
        entry['mesh'] = f"{FOLDERS[entry['layer']]}/{name}.obj"
        write_obj(mesh, output/entry['mesh'])
        loaded = read_mesh(output/entry['mesh'])
        assert np.array_equal(loaded.faces, mesh.faces) and np.array_equal(loaded.visual.uv, mesh.visual.uv)
        entry['topology'] = signatures(loaded)
    metadata = {'schema_version':1, 'coordinate_system':'RAS+_mm', 'synthetic':True,
                'not_an_anatomical_atlas':True, 'phase1_correspondences':9,
                'prior_sdf_spacing_mm':1.0,'prior_gaussian_sigma_vox':.55,'prior_iso_level_mm':.013,
                'prior_decimation':'Open3D quadric; 2500/5000/7500 faces with Euler, watertightness and self-intersection gates',
                'prior_construction':'Synthetic coarse ellipsoids minus predecessor solids with 0.9mm clearance, before topology freeze; native patient targets are never modified.',
                'unobserved_prior_note':'Layer 2 is an extra synthetic geometric prior; no Phase 1 truth exists for it.',
                'preset_deformation': {'anisotropic_scale':[1.15,.85,1.08], 'rotation_xyz_degrees':[8,-10,14],
                                       'translation_mm':[16,-12,10], 'global_bend_amplitude_mm':[5,3], 'muscle_residual_mm':[2.8,2]},
                'structures': entries}
    (output/'atlas_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(json.dumps({'stage':'prepare_atlas','matched_structures':9,'additional_unobserved_layer2_prior':1,
                      'output':str(output),'max_attachment_distance_mm':max(d for e in entries for d in e.get('anchor_distance_mm',{}).values())}), flush=True)
    return output/'atlas_metadata.json'


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--patient-anchors',default='data/output/s0001_anchors');p.add_argument('--output',default='data/atlas');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        with tempfile.TemporaryDirectory() as d: prepare_atlas(a.patient_anchors, Path(d)/'atlas', subdivisions=3)
    else: prepare_atlas(a.patient_anchors,a.output)


if __name__=='__main__': main()
