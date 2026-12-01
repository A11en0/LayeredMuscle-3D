"""Joint fixed-topology differentiable refinement with a collision-gated line search.
CLI self-check: python -m src.registration.refine --self-test
Optional PyTorch3D backend uses surface sampling and Chamfer loss.
"""
import argparse
import json
import numpy as np
from src.geometry import collision_gate, deform, topology, assert_topology, chamfer


def refine(meshes, targets, iterations=50, backend='torch', learning_rate=.05, samples=1024):
    import torch
    if backend not in ('torch', 'pytorch3d'):
        raise ValueError('Backend must be torch or pytorch3d')
    if iterations < 1 or learning_rate <= 0:
        raise ValueError('Positive iterations and learning rate required')
    if not targets or not set(targets).issubset(meshes):
        raise ValueError('Refinement requires explicit matching muscle targets')
    if backend == 'pytorch3d':
        from pytorch3d.structures import Meshes
        from pytorch3d.ops import sample_points_from_meshes
        from pytorch3d.loss import chamfer_distance
    torch.manual_seed(23)
    collision_gate(meshes)
    refs = {n: topology(m) for n, m in meshes.items()}
    originals = {n: torch.tensor(np.asarray(m.vertices).copy(), dtype=torch.float32) for n, m in meshes.items()}
    offsets = {n: torch.zeros_like(v, requires_grad=True) for n, v in originals.items() if n in targets}
    faces = {n: torch.tensor(np.asarray(m.faces).copy(), dtype=torch.int64) for n, m in meshes.items()}
    target_tensors = {n: torch.tensor(np.asarray(t.vertices).copy(), dtype=torch.float32) for n, t in targets.items()}
    edges = {n: torch.tensor(np.asarray(meshes[n].edges_unique).copy(), dtype=torch.int64) for n in targets}
    logs = []
    accepted = meshes.copy()
    for step in range(iterations):
        loss = torch.tensor(0.)
        for n, offset in offsets.items():
            v, e = originals[n]+offset, edges[n]
            if backend == 'pytorch3d':
                source_mesh = Meshes(verts=[v], faces=[faces[n]])
                target_mesh = Meshes(verts=[target_tensors[n]], faces=[torch.tensor(np.asarray(targets[n].faces).copy(), dtype=torch.int64)])
                x = sample_points_from_meshes(source_mesh, samples)
                y = sample_points_from_meshes(target_mesh, samples)
                fit = chamfer_distance(x, y)[0]
            else:
                # Bounded deterministic vertex sample: this backend is explicitly not surface Chamfer.
                ix = torch.linspace(0, len(v)-1, min(samples, len(v))).long()
                iy = torch.linspace(0, len(target_tensors[n])-1, min(samples, len(target_tensors[n]))).long()
                distances = torch.cdist(v[ix][None], target_tensors[n][iy][None])[0].square()
                fit = (distances.min(0).values.mean()+distances.min(1).values.mean())/2
            base_length = torch.linalg.vector_norm(originals[n][e[:,0]]-originals[n][e[:,1]], dim=1)
            length = torch.linalg.vector_norm(v[e[:,0]]-v[e[:,1]], dim=1)
            strain = ((length-base_length)/base_length.clamp_min(1e-6)).square().mean()
            differential = (offset[e[:,0]]-offset[e[:,1]]).square().mean()
            loss = loss + fit + .5*differential + strain + .01*offset.square().mean()
        loss.backward()
        old = {n: off.detach().clone() for n, off in offsets.items()}
        gradients = {n: off.grad.detach().clone() for n, off in offsets.items()}
        if not torch.isfinite(loss) or not all(torch.isfinite(g).all() for g in gradients.values()):
            raise ValueError('Nonfinite optimization state')
        found = False
        for backtrack in range(10):
            with torch.no_grad():
                for n, offset in offsets.items():
                    offset.copy_(old[n] - learning_rate*(.5**backtrack)*gradients[n])
            candidate = {n: deform(m, (originals[n]+offsets[n]).detach().numpy()) if n in offsets else m
                         for n, m in meshes.items()}
            try:
                collision_gate(candidate)
            except (ValueError, RuntimeError):
                continue
            accepted, found = candidate, True
            break
        if not found:
            with torch.no_grad():
                for n, offset in offsets.items():
                    offset.copy_(old[n])
        for offset in offsets.values():
            offset.grad = None
        logs.append({'iteration': step, 'loss': float(loss.detach()), 'accepted': found})
        if not found:
            break
    collision_gate(accepted)
    for n, mesh in accepted.items():
        assert_topology(mesh, refs[n])
    return accepted, {'backend': backend, 'iterations': logs, 'chamfer_mm': {
        n: {'before': chamfer(meshes[n].vertices, t.vertices), 'after': chamfer(accepted[n].vertices, t.vertices)}
        for n, t in targets.items()}}


def self_test(backend='torch'):
    import trimesh
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=5)
    target = deform(mesh, mesh.vertices+[.5, 0, 0])
    _, report = refine({'muscle': mesh}, {'muscle': target}, iterations=8, learning_rate=1, backend=backend, samples=80)
    assert report['chamfer_mm']['muscle']['after'] < report['chamfer_mm']['muscle']['before']
    print(json.dumps(report))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', required=True, action='store_true')
    p.add_argument('--backend', choices=['torch', 'pytorch3d'], default='torch')
    self_test(p.parse_args().backend)
