"""Shared RAS+ geometry and immutable-topology IO for Phase 2; --self-test."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from src.geometry import deform, topology, assert_topology


def ray_scene(mesh):
    import open3d as o3d
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices), dtype=o3d.core.Dtype.Float32),
                        o3d.core.Tensor(np.asarray(mesh.faces), dtype=o3d.core.Dtype.UInt32))
    return scene


def query_scene(scene, points, signed=False):
    import open3d as o3d
    points = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
    if signed:
        return scene.compute_signed_distance(points, nsamples=3).numpy().astype(float)
    result = scene.compute_closest_points(points)
    return result['points'].numpy().astype(float), result['primitive_normals'].numpy().astype(float)


def sample_surface(mesh, count=1024, seed=17):
    rng = np.random.default_rng(seed)
    faces = rng.choice(len(mesh.faces), size=count, p=mesh.area_faces/mesh.area)
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    bary = np.column_stack([1-root, root*(1-uv[:, 1]), root*uv[:, 1]])
    points = (mesh.triangles[faces]*bary[:, :, None]).sum(1)
    return points, faces, bary


def surface_chamfer(a, b, count=2048):
    x = sample_surface(a, count, 71)[0]; y = sample_surface(b, count, 89)[0]
    px = query_scene(ray_scene(b), x)[0]; py = query_scene(ray_scene(a), y)[0]
    return float((np.linalg.norm(x-px, axis=1).mean()+np.linalg.norm(y-py, axis=1).mean())/2)


def signatures(mesh):
    uv = np.asarray(mesh.visual.uv)
    return {'vertices': len(mesh.vertices), 'faces': len(mesh.faces),
            'faces_sha256': hashlib.sha256(np.asarray(mesh.faces, dtype='<i8').tobytes()).hexdigest(),
            'uv_sha256': hashlib.sha256(uv.astype('<f8').tobytes()).hexdigest()}


def write_obj(mesh, path):
    """One v/vt/vn per vertex; no seam split, index reorder, or UV inversion."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    uv, normals = np.asarray(mesh.visual.uv), mesh.vertex_normals
    with path.open('w') as f:
        f.write('# RAS+ millimeters; indexed positions, UVs and normals\n')
        for v in mesh.vertices: f.write('v '+' '.join(format(x, '.17g') for x in v)+'\n')
        for v in uv: f.write('vt '+' '.join(format(x, '.17g') for x in v)+'\n')
        for v in normals: f.write('vn '+' '.join(format(x, '.17g') for x in v)+'\n')
        for face in mesh.faces:
            f.write('f '+' '.join(f'{i+1}/{i+1}/{i+1}' for i in face)+'\n')
    np.savez_compressed(path.with_suffix('.npz'), vertices=mesh.vertices, faces=mesh.faces, uv=uv, normals=normals)


def read_mesh(path):
    path = Path(path)
    data = np.load(path.with_suffix('.npz'), allow_pickle=False)
    mesh = trimesh.Trimesh(data['vertices'], data['faces'], process=False)
    mesh.visual = trimesh.visual.texture.TextureVisuals(uv=data['uv'])
    return mesh


def load_atlas(metadata_path):
    path = Path(metadata_path)
    meta = json.loads(path.read_text())
    if meta.get('coordinate_system') != 'RAS+_mm': raise ValueError('Atlas must declare RAS+_mm')
    return meta, {e['id']: read_mesh(path.parent/e['mesh']) for e in meta['structures']}


def save_bundle(meshes, directory, reference=None):
    directory = Path(directory)
    if directory.exists(): raise FileExistsError(directory)
    directory.mkdir(parents=True)
    for name, mesh in meshes.items():
        if reference is not None:
            assert_topology(mesh, topology(reference[name]))
            if len(mesh.vertices) != len(reference[name].vertices): raise ValueError('Vertex count changed')
        write_obj(mesh, directory/f'{name}.obj')


def load_bundle(directory, meta):
    return {e['id']: read_mesh(Path(directory)/f"{e['id']}.obj") for e in meta['structures']}


def load_targets(meta, registration_only=False):
    """Evaluation sees every truth; training explicitly excludes held-out labels."""
    return {e['id']: trimesh.load(e['patient_mesh'], force='mesh', process=False) for e in meta['structures'] if e.get('patient_mesh') and (not registration_only or e.get('registration_observed', True))}


def penetration_report(meshes, meta, tolerance_mm=1e-3):
    entries = {e['id']: e for e in meta['structures']}
    muscles = [n for n in meshes if entries[n]['layer'] > 0]
    scenes = {n: ray_scene(m) for n, m in meshes.items()}
    any_flags = {n: np.zeros(len(meshes[n].vertices), bool) for n in muscles}
    muscle_flags = {n: flag.copy() for n, flag in any_flags.items()}
    bone_flags = {n: flag.copy() for n, flag in any_flags.items()}
    pairs = {}
    for outer in muscles:
        for inner in meshes:
            if entries[inner]['layer'] >= entries[outer]['layer']: continue
            distance = query_scene(scenes[inner], meshes[outer].vertices, signed=True)
            inside = distance < -tolerance_mm
            any_flags[outer] |= inside
            (bone_flags if entries[inner]['layer'] == 0 else muscle_flags)[outer] |= inside
            pairs[f'{inner} -> {outer}'] = {'penetrating_vertices': int(inside.sum()), 'vertices': len(inside),
                                           'ratio': float(inside.mean()), 'max_depth_mm': float(max(0, -distance.min()))}
    def ratio(flags):
        return float(sum(a.sum() for a in flags.values())/sum(len(a) for a in flags.values()))
    return {'any_penetration_ratio': ratio(any_flags), 'inter_layer_penetration_ratio': ratio(muscle_flags),
            'bone_muscle_penetration_ratio': ratio(bone_flags), 'surface_contact_tolerance_mm': tolerance_mm,
            'denominator': 'all muscle vertices; union of violating predecessor pairs per outer vertex', 'pairs': pairs}


def self_test():
    a = trimesh.creation.icosphere(subdivisions=1)
    assert query_scene(ray_scene(a), [[0,0,0]], signed=True)[0] < 0
    assert surface_chamfer(a, a) < 1e-5
    print(json.dumps({'ras_mm_surface_chamfer': surface_chamfer(a,a), 'sdf_inside_negative': True}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--self-test', required=True, action='store_true'); parser.parse_args(); self_test()


def accept_local_proposal(reference,previous_vertices,proposed_vertices,max_repairs=12):
    """Freeze only invalid local patches, preserving progress elsewhere.
    Every returned mesh still passes the independent manifold/self-contact gate.
    This is endpoint validity, not a claim of continuous volumetric injectivity.
    """
    import open3d as o3d
    from src.preprocess.extract_patient_anchors import check_closed
    previous=np.asarray(previous_vertices);vertices=np.asarray(proposed_vertices).copy();frozen=np.zeros(len(vertices),bool)
    for attempt in range(max_repairs):
        candidate=deform(reference,vertices)
        try:check_closed(candidate);return candidate,float((~frozen).mean())
        except ValueError:pass
        native=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(candidate.faces))
        pairs=np.asarray(native.get_self_intersecting_triangles());faces=np.unique(pairs.ravel())if len(pairs)else np.flatnonzero(candidate.area_faces<1e-10)
        if not len(faces):break
        bad=np.unique(candidate.faces[faces]);frozen[bad]=True
        if attempt>2:
            edges=candidate.edges_unique;touch=frozen[edges].any(1);frozen[np.unique(edges[touch])]=True
        vertices[frozen]=previous[frozen]
    for exponent in range(12):
        fraction=.5**exponent;candidate=deform(reference,previous+(vertices-previous)*fraction)
        try:check_closed(candidate);return candidate,float((~frozen).mean())*fraction
        except ValueError:continue
    return deform(reference,previous),0.
