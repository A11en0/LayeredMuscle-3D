"""Phase 1 acceptance tests; runnable with pytest or directly as a CLI script."""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess.extract_patient_anchors import (
    BBOX_TOLERANCE_MM, check_closed, condition_component, extract_patient_anchors,
    generate_synthetic_case, mask_isosurface_bounds,
)
from src.preprocess.surfaces import load_volume, surface


def image_with_units(data, affine):
    image = nib.Nifti1Image(np.asarray(data, dtype=np.uint8), affine)
    image.header.set_xyzt_units('mm')
    return image


@pytest.fixture(scope='module')
def generated_case(tmp_path_factory):
    return generate_synthetic_case(tmp_path_factory.mktemp('phase1-input') / 's0001')


@pytest.mark.parametrize('affine', [
    np.array([[2, 0, 0, 100], [0, 1.5, 0, -70], [0, 0, 3, 20], [0, 0, 0, 1.]]),
    np.array([[-2, 0, 0, 100], [0, 0, -3, -70], [0, 1.5, 0, 20], [0, 0, 0, 1.]]),
    np.array([[-1.2, .15, .1, 120], [.2, 1.4, 0, -90], [0, .12, 1.8, -130], [0, 0, 0, 1.]]),
])
def test_independent_isosurface_bounds_under_full_affine(affine):
    mask = np.zeros((24, 26, 28), np.uint8)
    mask[3:17, 4:19, 5:21] = 1
    image = image_with_units(mask, affine)
    raw = surface(image)
    expected = mask_isosurface_bounds(image)
    np.testing.assert_allclose(raw.bounds, expected, atol=1e-9, rtol=0)
    # A deliberately voxel-space mesh cannot pass the physical-space assertion.
    voxel_mesh = surface(image_with_units(mask, np.eye(4)))
    assert not np.allclose(voxel_mesh.bounds, expected)
    if np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3]))):
        corners = nib.affines.apply_affine(affine, [[2.5, 3.5, 4.5], [16.5, 18.5, 20.5]])
        np.testing.assert_allclose(expected, [corners.min(0), corners.max(0)], atol=1e-9, rtol=0)
    print(f'RAS bbox verified: axis_codes={nib.aff2axcodes(affine)}, error_mm={np.max(abs(raw.bounds-expected)):.3e}')


def test_oblique_reference_is_not_transformed_voxel_aabb():
    # A single foreground voxel has an octahedral MC 0.5 surface, not a cube.
    mask = np.zeros((3, 3, 3), np.uint8); mask[1, 1, 1] = 1
    affine = np.array([[1, 1, 0, 20], [0, 1, 0, -10], [0, 0, 2, 5], [0, 0, 0, 1.]])
    image = image_with_units(mask, affine)
    expected = np.array([[21.5, -9.5, 6], [22.5, -8.5, 8]])
    np.testing.assert_allclose(mask_isosurface_bounds(image), expected, atol=1e-12)
    np.testing.assert_allclose(surface(image).bounds, expected, atol=1e-12)


def test_mask_touching_volume_boundary_is_closed():
    mask = np.zeros((12, 14, 16), np.uint8); mask[:6, :8, :10] = 1
    image = image_with_units(mask, np.diag([2., 3., 4., 1.]))
    raw = surface(image)
    assert check_closed(raw)['watertight']
    np.testing.assert_allclose(raw.bounds[0], [-1., -1.5, -2.])
    np.testing.assert_allclose(raw.bounds, mask_isosurface_bounds(image), atol=1e-9)


def test_smoothing_decimation_retains_bounds_and_genus(generated_case):
    image = load_volume(generated_case / 'segmentations/gluteus_maximus_left.nii.gz')
    raw = surface(image)
    assert len(raw.faces) > 10000, 'Fixture must actually exercise decimation'
    mesh, report = condition_component(raw, target_faces=5000)
    assert len(mesh.faces) <= 5000
    assert report['smooth_iterations'] > 0
    assert report['bbox_unrestored_error_mm'] > 0
    assert report['euler_number_before'] == report['euler_number_after']
    assert not report['self_intersecting']
    np.testing.assert_allclose(mesh.bounds, mask_isosurface_bounds(image), atol=BBOX_TOLERANCE_MM, rtol=0)
    print(f'Decimation: {len(raw.faces)} -> {len(mesh.faces)} faces; raw bbox drift={report["bbox_unrestored_error_mm"]:.6f} mm; restored exact')


def test_multiple_components_keep_individual_budgets_and_obj_bounds(generated_case, tmp_path):
    report = extract_patient_anchors(generated_case, tmp_path / 'anchors', structures=['pelvis', 'gluteus_maximus_left'], target_faces=5000)
    assert report['sample_provenance']['synthetic'] is True
    assert len(report['structures']['pelvis']['components']) == 2
    for name, item in report['structures'].items():
        image = load_volume(generated_case / 'segmentations' / f'{name}.nii.gz')
        mesh = trimesh.load(tmp_path / 'anchors' / item['obj'], process=False, force='mesh')
        np.testing.assert_allclose(mesh.bounds, mask_isosurface_bounds(image), atol=BBOX_TOLERANCE_MM, rtol=0)
        assert check_closed(mesh)['watertight']
        assert all(part['output_faces'] <= 5000 for part in item['components'])
        assert item['obj_bbox_error_mm'] <= BBOX_TOLERANCE_MM
    assert (tmp_path / 'anchors/anchors_ras.png').exists()
    saved = json.loads((tmp_path / 'anchors/anchors_report.json').read_text())
    assert saved['coordinate_system'] == 'RAS+_mm'


def test_small_component_not_artificially_upsampled():
    mesh = trimesh.creation.icosphere(subdivisions=1, radius=4)
    result, report = condition_component(mesh)
    assert len(result.faces) == len(mesh.faces) < 5000
    assert report['watertight']
    np.testing.assert_allclose(result.bounds, mesh.bounds, atol=BBOX_TOLERANCE_MM)


def test_unknown_units_empty_and_nonbinary_rejected():
    image = nib.Nifti1Image(np.zeros((8, 8, 8), np.uint8), np.eye(4))
    with pytest.raises(ValueError, match='units are unknown'):
        mask_isosurface_bounds(image)
    image.header.set_xyzt_units('mm')
    with pytest.raises(ValueError, match='Empty'):
        mask_isosurface_bounds(image)
    invalid = np.zeros((8, 8, 8), np.uint8); invalid[3, 3, 3] = 2
    with pytest.raises(ValueError, match='binary'):
        mask_isosurface_bounds(image_with_units(invalid, np.eye(4)))


def test_grid_mismatch_does_not_publish_partial_output(tmp_path):
    case = tmp_path / 'sample'; (case / 'segmentations').mkdir(parents=True)
    mask = np.zeros((12, 14, 16), np.uint8); mask[2:8, 2:8, 2:8] = 1
    nib.save(image_with_units(mask, np.eye(4)), case / 'ct.nii.gz')
    affine = np.eye(4); affine[0, 3] = 100
    nib.save(image_with_units(mask, affine), case / 'segmentations/pelvis.nii.gz')
    with pytest.raises(ValueError, match='grid differs'):
        extract_patient_anchors(case, tmp_path / 'output')
    assert not (tmp_path / 'output').exists()
    assert not list(tmp_path.glob('.output-*'))


def test_never_overwrite_existing_data_and_missing_mask(tmp_path, generated_case):
    with pytest.raises(FileExistsError):
        generate_synthetic_case(generated_case)
    existing = tmp_path / 'existing'; existing.mkdir()
    with pytest.raises(FileExistsError):
        extract_patient_anchors(generated_case, existing)
    with pytest.raises(FileNotFoundError, match='Missing structures'):
        extract_patient_anchors(generated_case, tmp_path / 'output', structures=['does_not_exist'])
    with pytest.raises(FileNotFoundError, match='Empty sample'):
        extract_patient_anchors(tmp_path / 'missing', tmp_path / 'output', generate_if_empty=False)
    with pytest.raises(ValueError, match='5000 and 10000'):
        condition_component(trimesh.creation.icosphere(), target_faces=100)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v', '-s', *sys.argv[1:]]))
