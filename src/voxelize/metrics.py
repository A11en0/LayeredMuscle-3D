"""Dice and symmetric surface HD95 in physical mm, including oblique/sheared grids.
CLI: --prediction MASK --truth MASK, or --self-test.
"""
import argparse
import json
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree
from src.preprocess.surfaces import load_volume


def metrics(prediction, truth, affine):
    prediction, truth = np.asarray(prediction, bool), np.asarray(truth, bool)
    if prediction.shape != truth.shape or prediction.ndim != 3:
        raise ValueError('Metrics require matching 3D grids')
    a, b = int(prediction.sum()), int(truth.sum())
    dice = 2*int((prediction & truth).sum())/(a+b) if a+b else 1.0
    if not a or not b:
        return {'dice': dice, 'hd95_mm': 0.0 if not a and not b else None,
                'hd95_status': 'both_empty' if not a and not b else 'one_empty'}
    structure = generate_binary_structure(3, 1)
    def boundary(mask):
        shell = mask & ~binary_erosion(mask, structure=structure, border_value=0)
        return nib.affines.apply_affine(affine, np.argwhere(shell))
    p, t = boundary(prediction), boundary(truth)
    distances = np.r_[cKDTree(p).query(t)[0], cKDTree(t).query(p)[0]]
    return {'dice': dice, 'hd95_mm': float(np.percentile(distances, 95)), 'hd95_status': 'ok'}


def self_test():
    a = np.zeros((12,12,12), bool); a[2:7,2:7,2:7] = 1
    b = np.roll(a, 1, axis=0)
    result = metrics(a, b, np.diag([2,3,4,1]))
    assert result['dice'] == .8 and result['hd95_mm'] == 2
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--prediction'); p.add_argument('--truth')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not a.prediction or not a.truth:
        p.error('--prediction and --truth required')
    x, y = load_volume(a.prediction), load_volume(a.truth)
    if x.shape != y.shape or not np.allclose(x.affine, y.affine, atol=1e-5):
        raise ValueError('Masks are not on the same world grid')
    print(json.dumps(metrics(np.asarray(x.dataobj), np.asarray(y.dataobj), x.affine)))


if __name__ == '__main__':
    main()
