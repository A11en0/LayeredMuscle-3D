"""Bone landmark affine plus regularized TPS residual, applied to every layer.
CLI: --landmarks landmarks.json --mesh atlas.obj --out patient.glb, or --self-test.
"""
import argparse
import json
import numpy as np
from scipy.interpolate import RBFInterpolator
from src.geometry import load_mesh, deform, save_mesh, chamfer


class BoneWarp:
    def __init__(self, source, target, smoothing=1.0):
        source, target = np.asarray(source, float), np.asarray(target, float)
        if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
            raise ValueError('Landmarks must be corresponding Nx3 RAS+ mm arrays')
        if len(source) < 4 or not np.isfinite([source, target]).all():
            raise ValueError('At least four finite paired landmarks required')
        design = np.c_[source, np.ones(len(source))]
        if np.linalg.matrix_rank(design) != 4:
            raise ValueError('Landmarks must span 3D; planar landmarks cannot determine an affine')
        self.affine = np.linalg.lstsq(design, target, rcond=None)[0]
        if np.linalg.det(self.affine[:3]) <= 1e-8:
            raise ValueError('Bone affine reflects or collapses anatomy')
        transformed = design @ self.affine
        self.residual = RBFInterpolator(transformed, target-transformed,
                                       kernel='thin_plate_spline', smoothing=smoothing, degree=1)
        self.source, self.target = source, target

    def __call__(self, points):
        affine = np.c_[points, np.ones(len(points))] @ self.affine
        return affine + self.residual(affine)

    def report(self):
        error = np.linalg.norm(self(self.source)-self.target, axis=1)
        return {'landmark_mean_error_mm': float(error.mean()), 'landmark_max_error_mm': float(error.max()),
                'affine_determinant': float(np.linalg.det(self.affine[:3]))}


def self_test():
    rng = np.random.default_rng(17)
    source = rng.normal(size=(12,3))*20
    target = source @ np.diag([1.1, .9, 1.2]) + [20, -5, 10]
    warp = BoneWarp(source, target)
    np.testing.assert_allclose(warp(source), target, atol=1e-8)
    print(json.dumps(warp.report() | {'chamfer_mm': chamfer(warp(source), target)}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--landmarks'); p.add_argument('--mesh'); p.add_argument('--out')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not all([a.landmarks, a.mesh, a.out]):
        p.error('--landmarks, --mesh, --out required')
    data = json.load(open(a.landmarks))
    warp = BoneWarp(data['source_ras_mm'], data['target_ras_mm'])
    mesh = load_mesh(a.mesh)
    save_mesh(deform(mesh, warp(mesh.vertices)), a.out)
    print(json.dumps(warp.report()))


if __name__ == '__main__':
    main()
