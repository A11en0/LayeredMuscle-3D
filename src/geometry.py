"""Fixed-topology geometry, collision gates, and numerical/visual checks.
Run: python -m src.geometry --self-test
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def load_mesh(path):
    mesh = trimesh.load(Path(path), force='mesh', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f'No triangle mesh: {path}')
    validate(mesh)
    return mesh


def validate(mesh):
    if not np.isfinite(mesh.vertices).all() or mesh.faces.shape[1] != 3:
        raise ValueError('Non-finite vertices or non-triangle faces')
    if (mesh.faces < 0).any() or (mesh.faces >= len(mesh.vertices)).any():
        raise ValueError('Face index out of bounds')
    if np.any(mesh.area_faces < 1e-12):
        raise ValueError('Degenerate triangles')


def topology(mesh):
    uv = getattr(mesh.visual, 'uv', None)
    return (np.asarray(mesh.faces).copy(), None if uv is None else np.asarray(uv).copy())


def assert_topology(mesh, reference):
    faces, uv = reference
    if not np.array_equal(mesh.faces, faces):
        raise ValueError('Face connectivity changed')
    current = getattr(mesh.visual, 'uv', None)
    if (uv is None) != (current is None) or (uv is not None and not np.array_equal(current, uv)):
        raise ValueError('UV coordinates changed')


def deform(mesh, vertices):
    reference = topology(mesh)
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.shape != mesh.vertices.shape:
        raise ValueError('Vertex count changed')
    result = mesh.copy()
    result.vertices = vertices
    validate(result)
    assert_topology(result, reference)
    return result


def chamfer(a, b):
    """Symmetric mean nearest-vertex distance, in mm (not squared)."""
    return float((cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2)


def bbox_overlap(a, b):
    lo = np.maximum(a.bounds[0], b.bounds[0])
    hi = np.minimum(a.bounds[1], b.bounds[1])
    intersection = np.prod(np.maximum(hi-lo, 0))
    union = np.prod(a.extents) + np.prod(b.extents) - intersection
    return float(intersection / union) if union else 0.0


def triangles_touch(a, b, tolerance=1e-7):
    """Separating-axis triangle test, including coplanar triangles.

    Contact within tolerance is conservatively considered a collision.
    """
    ea, eb = np.roll(a, -1, axis=0)-a, np.roll(b, -1, axis=0)-b
    na, nb = np.cross(ea[0], ea[1]), np.cross(eb[0], eb[1])
    axes = [na, nb, *[np.cross(x, y) for x in ea for y in eb],
            *[np.cross(na, x) for x in ea], *[np.cross(nb, x) for x in eb]]
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-14:
            continue
        axis = axis / norm
        pa, pb = a @ axis, b @ axis
        if pa.max() < pb.min()-tolerance or pb.max() < pa.min()-tolerance:
            return False
    return True


def intersections(a, b=None, budget=2_000_000):
    """Exact triangle narrow phase after an AABB broad phase.

    Adjacent self pairs are shrunk toward their centroids to exclude prescribed contact.
    A budget overrun raises instead of reporting an unverified success.
    """
    self_check = b is None
    b = a if b is None else b
    tree = b.triangles_tree
    count, checked = 0, 0
    for i, tri in enumerate(a.triangles):
        bounds = np.concatenate([tri.min(0)-1e-7, tri.max(0)+1e-7])
        for j in tree.intersection(bounds):
            if self_check and j <= i:
                continue
            checked += 1
            if checked > budget:
                raise RuntimeError('Collision budget exceeded; geometry remains unverified')
            other = b.triangles[j]
            if self_check and np.intersect1d(a.faces[i], b.faces[j]).size:
                # Remove only the common boundary, then test for improper interior overlap.
                first = tri.mean(0) + (tri-tri.mean(0))*(1-1e-6)
                second = other.mean(0) + (other-other.mean(0))*(1-1e-6)
                count += int(triangles_touch(first, second, tolerance=0))
            else:
                count += int(triangles_touch(tri, other))
    # Disjoint surfaces can still bound overlapping solids through containment.
    contained = False
    if not self_check and not count and a.is_watertight and b.is_watertight:
        # Test every component, including a small component nested in another solid.
        contained = bool(b.contains(a.vertices).any() or a.contains(b.vertices).any())
    return {'triangle_contacts': count, 'solid_containment': contained, 'candidate_pairs': checked}


def collision_gate(meshes):
    report = {}
    for i, (name, mesh) in enumerate(meshes.items()):
        validate(mesh)
        if not mesh.is_volume:
            raise ValueError(f'{name}: must be watertight with consistent outward winding and positive volume')
        report[name] = intersections(mesh)
        for other in list(meshes)[:i]:
            report[f'{other}::{name}'] = intersections(meshes[other], mesh)
    if any(r['triangle_contacts'] or r['solid_containment'] for r in report.values()):
        raise ValueError('Collision gate rejected geometry: ' + json.dumps(report))
    return report


def save_mesh(mesh, path):
    """Archive exact arrays next to an interoperable mesh export.

    glTF FLOAT positions have float32 precision; the NPZ is authoritative.
    Verify connectivity/UVs after the exporter roundtrip before accepting.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_mesh = mesh.copy()
    if path.suffix.lower() == '.obj':
        material = getattr(export_mesh.visual, 'material', None)
        if material is not None:
            material.name = path.stem
        export_mesh.export(path, mtl_name=f'{path.stem}.mtl', digits=17)
    else:
        export_mesh.export(path)
    reloaded = load_mesh(path)
    faces, uv = topology(mesh)
    if not np.array_equal(reloaded.faces, faces):
        path.unlink(missing_ok=True)
        raise ValueError('Exporter changed face connectivity')
    loaded_uv = getattr(reloaded.visual, 'uv', None)
    if uv is not None and (loaded_uv is None or not np.allclose(uv, loaded_uv, atol=1e-6, rtol=0)):
        path.unlink(missing_ok=True)
        raise ValueError('Exporter changed UV coordinates')
    arrays = dict(vertices=np.asarray(mesh.vertices), faces=faces)
    if uv is not None:
        arrays['uv'] = uv
    np.savez_compressed(path.with_suffix('.npz'), **arrays)
    return hashlib.sha256(faces.tobytes()).hexdigest()


def plot_meshes(meshes, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    for name, mesh in meshes.items():
        v = mesh.vertices[::max(1, len(mesh.vertices)//3000)]
        ax.scatter(*v.T, s=2, label=name)
    ax.set(xlabel='R (mm)', ylabel='A (mm)', zlabel='S (mm)')
    bounds = np.array([m.bounds for m in meshes.values()])
    center = (bounds[:, 0].min(0)+bounds[:, 1].max(0))/2
    radius = max(np.ptp(bounds.reshape(-1, 3), axis=0).max()/2, 1)
    ax.set_xlim(center[0]-radius, center[0]+radius)
    ax.set_ylim(center[1]-radius, center[1]+radius)
    ax.set_zlim(center[2]-radius, center[2]+radius)
    ax.set_box_aspect((1, 1, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def self_test():
    a = trimesh.creation.icosphere(subdivisions=1, radius=2)
    b = deform(a, a.vertices + [8, 0, 0])
    collision_gate({'a': a, 'b': b})
    assert triangles_touch(np.array([[0,0,0],[2,0,0],[0,2,0]]), np.array([[1,0,0],[3,0,0],[1,2,0]]))
    print(json.dumps({'chamfer_mm': chamfer(a.vertices, b.vertices), 'bbox_iou': bbox_overlap(a, b), 'collision_gate': 'passed'}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true', required=True)
    p.parse_args()
    self_test()
