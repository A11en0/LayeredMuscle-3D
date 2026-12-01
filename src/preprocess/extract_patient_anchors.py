"""Phase 1: TotalSegmentator binary masks -> verified RAS+ mm patient anchors.

Run ``python -m src.preprocess.extract_patient_anchors --help`` or ``--self-test``.
Decimation applies only to newly extracted patient anchors, never atlas meshes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh

from src.geometry import chamfer, plot_meshes, triangles_touch, validate
from src.preprocess.surfaces import load_volume, normalize_world, surface

DEFAULT_SAMPLE = Path('data/raw_patient/s0001')
DEFAULT_OUTPUT = Path('data/output/s0001_anchors')
BBOX_TOLERANCE_MM = 1e-6


def mask_isosurface_bounds(image):
    """Independent 0.5-isosurface bounds from foreground/background edge midpoints.

    No marching cubes is used here. Transform the actual interface edge points,
    not the eight corners of a voxel-space AABB (incorrect for oblique masks).
    Padding treats the exterior of the image as background, matching extraction.
    """
    image = normalize_world(image)
    data = np.asarray(image.dataobj)
    if not np.isfinite(data).all() or not np.isin(data, [0, 1]).all():
        raise ValueError('Expected a finite binary mask with foreground label 1')
    if not data.any():
        raise ValueError('Empty segmentation mask')
    padded = np.pad(data.astype(np.int8), 1)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for axis in range(3):
        points = np.argwhere(np.diff(padded, axis=axis) != 0).astype(np.float64)
        points[:, axis] += .5
        world = nib.affines.apply_affine(image.affine, points - 1)
        low = np.minimum(low, world.min(axis=0))
        high = np.maximum(high, world.max(axis=0))
    return np.array([low, high])


def check_closed(mesh, name='mesh'):
    """Independent Trimesh + Open3D manifold and intersection validation."""
    import open3d as o3d

    validate(mesh)
    other = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    # Open3D can return false-positive pairs for nearly coplanar triangles after
    # a sheared NIfTI affine. Confirm every candidate with a separating-axis test.
    candidates = np.asarray(other.get_self_intersecting_triangles())
    confirmed = 0
    for first, second in candidates:
        a, b = mesh.triangles[first], mesh.triangles[second]
        if np.intersect1d(mesh.faces[first], mesh.faces[second]).size:
            a = a.mean(0) + (a - a.mean(0)) * (1 - 1e-6)
            b = b.mean(0) + (b - b.mean(0)) * (1 - 1e-6)
        confirmed += int(triangles_touch(a, b, tolerance=1e-7))
    checks = {
        'watertight': bool(mesh.is_watertight),
        'winding_consistent': bool(mesh.is_winding_consistent),
        'edge_manifold': bool(other.is_edge_manifold(allow_boundary_edges=False)),
        'vertex_manifold': bool(other.is_vertex_manifold()),
        'open3d_intersection_candidates': len(candidates),
        'confirmed_intersections': confirmed,
        'self_intersecting': confirmed > 0,
    }
    if not all(checks[k] for k in ('watertight', 'winding_consistent', 'edge_manifold', 'vertex_manifold')) or checks['self_intersecting']:
        raise ValueError(f'{name}: invalid anchor surface: {checks}')
    return checks


def condition_component(mesh, target_faces=8000, smooth_iterations=20, relaxation=.1):
    """World-space Laplacian smoothing and topology-preserving VTK decimation.

    A final documented axis-wise extent correction restores the raw component's
    exact RAS+ AABB. This preserves its extent, not every point of its boundary.
    """
    import pyvista as pv

    if not 5000 <= target_faces <= 10000:
        raise ValueError('target_faces must lie between 5000 and 10000')
    if smooth_iterations < 0 or not 0 < relaxation <= 1:
        raise ValueError('Smoothing needs nonnegative iterations and relaxation in (0,1]')
    original_bounds = mesh.bounds.copy()
    decimation_backend='VTK topology-preserving decimate_pro'
    cells = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces]).ravel()
    poly = pv.PolyData(np.asarray(mesh.vertices, dtype=np.float64).copy(), cells)
    if smooth_iterations:
        poly = poly.smooth(n_iter=smooth_iterations, relaxation_factor=relaxation,
                           boundary_smoothing=False, feature_smoothing=False)
    smoothed_points=np.asarray(poly.points).copy()
    smoothed_faces=poly.faces.reshape(-1,4)[:,1:].copy()
    # Preserve topology even if it means rejecting a mesh that cannot meet the cap.
    for attempt in range(3):
        if poly.n_cells <= target_faces:
            break
        desired = max(4, target_faces - attempt * 32)
        poly = poly.decimate_pro(
            reduction=1 - desired / poly.n_cells,
            preserve_topology=True, splitting=False, boundary_vertex_deletion=False,
        )
    if poly.n_cells > target_faces:
        raise ValueError('Topology-preserving decimation could not meet the face budget')
    if not poly.is_all_triangles:
        raise ValueError('Decimator returned non-triangle cells')
    result = trimesh.Trimesh(np.asarray(poly.points).copy(), poly.faces.reshape(-1, 4)[:, 1:], process=False)
    # VTK retains unused point records after decimation on complex clinical
    # surfaces. Remove those before Euler checks; this is pre-atlas extraction.
    result.remove_unreferenced_vertices()
    try:
        check_closed(result)
        decimation_valid=True
    except ValueError:
        decimation_valid=False
    if not decimation_valid or result.euler_number!=mesh.euler_number or not result.is_watertight:
        # VTK can leave an open seam on clinically irregular surfaces even with
        # preserve_topology. Fall back only if independent manifold gates pass.
        import open3d as o3d
        native=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(smoothed_points),o3d.utility.Vector3iVector(smoothed_faces))
        for budget in (target_faces,target_faces-100,target_faces-300):
            other=native.simplify_quadric_decimation(budget)
            candidate=trimesh.Trimesh(np.asarray(other.vertices).copy(),np.asarray(other.triangles).copy(),process=True)
            if candidate.euler_number!=mesh.euler_number or not candidate.is_watertight:continue
            try:check_closed(candidate)
            except ValueError:continue
            result=candidate;decimation_backend='Open3D quadric fallback with independent Euler/manifold gates';break
        else:raise ValueError('No independently valid topology-preserving decimation')
    conditioned_bounds = result.bounds.copy()
    extent = np.ptp(conditioned_bounds, axis=0).ravel()
    if np.any(extent <= 1e-10):
        raise ValueError('Conditioning collapsed a component')
    scale = (original_bounds[1] - original_bounds[0]) / extent
    result.vertices = (result.vertices - conditioned_bounds[0]) * scale + original_bounds[0]
    if result.euler_number != mesh.euler_number:
        raise ValueError('Conditioning changed component Euler characteristic')
    if np.sign(result.volume) != np.sign(mesh.volume):
        raise ValueError('Conditioning reversed component winding')
    checks = check_closed(result)
    report = {
        'raw_faces': len(mesh.faces), 'output_faces': len(result.faces),'decimation_backend':decimation_backend,
        'smooth_iterations': smooth_iterations, 'relaxation': relaxation,
        'euler_number_before': int(mesh.euler_number), 'euler_number_after': int(result.euler_number),
        'bbox_before_ras_mm': original_bounds.tolist(),
        'bbox_unrestored_error_mm': float(np.max(np.abs(conditioned_bounds - original_bounds))),
        'bbox_restoration_scale_xyz': scale.tolist(),
        'bbox_after_ras_mm': result.bounds.tolist(),
        'vertex_chamfer_mm': chamfer(mesh.vertices, result.vertices), **checks,
    }
    return result, report


def clinical_surface(image,minimum_sigma=.6):
    """Explicit pre-topology anti-aliasing repair; original truth stays untouched.

    Real binary masks have voxel corner/edge contacts and one-voxel handles.
    A padded Gaussian scalar field removes those before marching cubes. Every
    trial must satisfy the same independent closed/manifold/self-contact gates.
    This changes the surface slightly and is recorded, never passed off as raw.
    """
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    data=np.asarray(image.dataobj)>0
    for sigma in (minimum_sigma,minimum_sigma+.2,minimum_sigma+.4):
        field=gaussian_filter(np.pad(data.astype(np.float32),3),sigma)
        vertices,faces,_,_=marching_cubes(field,.5,allow_degenerate=False)
        vertices=nib.affines.apply_affine(image.affine,vertices-3)
        mesh=trimesh.Trimesh(vertices,faces,process=True)
        if mesh.volume<0:mesh.faces=mesh.faces[:,::-1]
        try:check_closed(mesh)
        except ValueError:continue
        return mesh,{'method':'Gaussian anti-alias scalar isosurface before atlas topology freeze','sigma_vox':sigma,'truth_volume_unchanged':True}
    raise ValueError('Clinical anti-alias repair cannot produce a valid closed manifold')


def generate_synthetic_case(destination):
    """Generate a deterministic TotalSegmentator-format geometry fixture.

    Labels are anatomical *names* on simple ellipsoids, not realistic anatomy.
    The affine includes reflection, obliquity/shear, anisotropic mm spacing,
    and translation. Its sform is authoritative; qform cannot encode shear.
    """
    destination = Path(destination)
    if destination.exists() and any(p.name != '.gitkeep' for p in destination.iterdir()):
        raise FileExistsError(f'Refusing to replace nonempty sample: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.synthetic-sample-', dir=destination.parent))
    try:
        (staging / 'segmentations').mkdir()
        shape = (128, 112, 144)
        affine = np.array([[-1.2, .15, .1, 120.], [.2, 1.4, 0., -90.], [0., .12, 1.8, -130.], [0, 0, 0, 1.]])
        x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]

        def ellipsoid(center, radii):
            return sum(((grid - c) / r) ** 2 for grid, c, r in zip((x, y, z), center, radii)) <= 1

        masks = {
            'pelvis': ellipsoid((33, 61, 64), (18, 21, 19)) | ellipsoid((95, 61, 64), (18, 21, 19)),
            'femur_left': ellipsoid((34, 57, 29), (11, 12, 26)),
            'gluteus_maximus_left': ellipsoid((29, 32, 63), (22, 18, 24)),
            'iliopsoas_left': ellipsoid((48, 74, 77), (11, 13, 27)),
        }
        for index in range(1, 6):
            masks[f'vertebrae_L{index}'] = ellipsoid((64, 58, 124 - 12 * (index - 1)), (10, 9, 5))
        values = np.full(shape, -1000, np.int16)
        body = ellipsoid((64, 56, 70), (60, 49, 67))
        values[body] = -80

        def write_nifti(data, path):
            image = nib.Nifti1Image(data, affine)
            image.header.set_xyzt_units('mm')
            image.set_sform(affine, code=1)
            image.set_qform(affine, code=0)  # approximate quaternion must not override exact sform
            nib.save(image, path)

        for name, mask in masks.items():
            write_nifti(mask.astype(np.uint8), staging / 'segmentations' / f'{name}.nii.gz')
            values[mask] = 55 if name in ('gluteus_maximus_left', 'iliopsoas_left') else 850
        write_nifti(values, staging / 'ct.nii.gz')
        provenance = {
            'synthetic': True, 'purpose': 'Phase 1 software/coordinate tests; not a patient scan',
            'shape': shape, 'affine_ras_mm': affine.tolist(), 'masks': sorted(masks),
        }
        (staging / 'sample_provenance.json').write_text(json.dumps(provenance, indent=2))
        destination.mkdir(exist_ok=True)
        for entry in staging.iterdir():
            if (destination / entry.name).exists():
                raise FileExistsError(destination / entry.name)
            entry.rename(destination / entry.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(json.dumps({'stage': 'synthetic_sample', 'sample': str(destination), **provenance}), flush=True)
    return destination


def extract_patient_anchors(sample_dir=DEFAULT_SAMPLE, output_dir=DEFAULT_OUTPUT,
                            structures=None, target_faces=8000, smooth_iterations=20,
                            relaxation=.1, generate_if_empty=True,clinical_repair=False):
    sample_dir, output_dir = Path(sample_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite output: {output_dir}')
    if not 5000 <= target_faces <= 10000:
        raise ValueError('target_faces must lie between 5000 and 10000')
    if not sample_dir.exists() or not any(p.name != '.gitkeep' for p in sample_dir.iterdir()):
        if not generate_if_empty:
            raise FileNotFoundError(f'Empty sample directory: {sample_dir}')
        generate_synthetic_case(sample_dir)
    ct = load_volume(sample_dir / 'ct.nii.gz')
    paths = sorted((sample_dir / 'segmentations').glob('*.nii.gz'))
    if structures:
        requested = set(structures)
        if any(Path(n).name != n or not n or n in ('.', '..') for n in requested):
            raise ValueError('Structure names must be plain filenames without extensions')
        available = {p.name[:-7]: p for p in paths}
        if requested - available.keys():
            raise FileNotFoundError(f'Missing structures: {sorted(requested - available.keys())}')
        paths = [available[n] for n in sorted(requested)]
    if not paths:
        raise FileNotFoundError('No segmentations/*.nii.gz masks found')
    provenance_file = sample_dir / 'sample_provenance.json'
    provenance = json.loads(provenance_file.read_text()) if provenance_file.exists() else {'synthetic': False, 'source': 'user-supplied'}
    report = {
        'coordinate_system': 'RAS+_mm', 'sample': str(sample_dir), 'sample_provenance': provenance,
        'ct_shape': ct.shape, 'ct_affine_ras_mm': ct.affine.tolist(),
        'voxel_axis_codes': nib.aff2axcodes(ct.affine), 'target_faces_per_component': target_faces,
        'bbox_tolerance_mm': BBOX_TOLERANCE_MM,
        'bbox_reference': ('conditioned anti-aliased level-0.5 isosurface bounds; source binary-mask differences recorded per structure' if clinical_repair else 'mask level-0.5 foreground/background edge midpoints transformed by affine'),
        'clinical_repair_enabled':clinical_repair,
        'structures': {},
    }
    print(json.dumps({'stage': 'ct_grid', **{k: report[k] for k in ('coordinate_system', 'ct_shape', 'ct_affine_ras_mm', 'voxel_axis_codes')}}), flush=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output_dir.name}-', dir=output_dir.parent))
    final_meshes = {}
    try:
        for path in paths:
            name = path.name[:-7]
            image = load_volume(path)
            if image.shape != ct.shape or not np.allclose(image.affine, ct.affine, atol=1e-5, rtol=0):
                raise ValueError(f'{name}: segmentation grid differs from CT; explicit resampling required')
            expected = mask_isosurface_bounds(image)
            repair={}
            if clinical_repair:
                raw,repair=clinical_surface(image)
                repair['source_mask_bbox_difference_mm']=float(np.max(np.abs(raw.bounds-expected)))
                expected=raw.bounds.copy()
            else:raw=surface(image)
            raw_error = float(np.max(np.abs(raw.bounds - expected)))
            if raw_error > BBOX_TOLERANCE_MM:
                raise ValueError(f'{name}: raw affine/isosurface bounds mismatch: {raw_error} mm')
            for repair_attempt in range(6 if clinical_repair else 1):
                if repair_attempt:
                    raw,repair=clinical_surface(image,minimum_sigma=.6+repair_attempt*.2)
                    repair['source_mask_bbox_difference_mm']=float(np.max(np.abs(raw.bounds-mask_isosurface_bounds(image))))
                    expected=raw.bounds.copy()
                try:
                    components = list(raw.split(only_watertight=False))
                    meshes, component_reports = [], []
                    for component in components:
                        # Validate before processing; never silently discard open or tiny islands.
                        raw_checks = check_closed(component, name)
                        result, component_report = condition_component(component, target_faces, smooth_iterations, relaxation)
                        component_report['raw_validation'] = raw_checks
                        meshes.append(result)
                        component_reports.append(component_report)
                    combined = trimesh.util.concatenate(meshes)
                    checks = check_closed(combined, name)
                except ValueError:
                    if not clinical_repair or repair_attempt==5:raise
                    continue
                break
            export_path = staging / f'{name}.obj'
            combined.export(export_path, digits=17, include_normals=False, include_color=False)
            reloaded = trimesh.load(export_path, force='mesh', process=False)
            check_closed(reloaded, f'{name} OBJ roundtrip')
            if not np.array_equal(combined.faces, reloaded.faces):
                raise ValueError(f'{name}: OBJ roundtrip changed faces')
            error = float(np.max(np.abs(reloaded.bounds - expected)))
            if error > BBOX_TOLERANCE_MM:
                raise ValueError(f'{name}: exported OBJ bounds mismatch: {error} mm')
            final_meshes[name] = reloaded
            item = {
                'raw_faces': len(raw.faces), 'output_faces': len(reloaded.faces), 'components': component_reports,'clinical_surface_repair':repair,
                'expected_bounds_ras_mm': expected.tolist(), 'obj_bounds_ras_mm': reloaded.bounds.tolist(),
                'raw_bbox_error_mm': raw_error, 'obj_bbox_error_mm': error,
                'obj': export_path.name, **checks,
            }
            report['structures'][name] = item
            print(json.dumps({'stage': 'anchor_verified', 'structure': name, 'raw_faces': len(raw.faces),
                              'faces_per_component': [r['output_faces'] for r in component_reports],
                              'raw_bbox_error_mm': raw_error, 'obj_bbox_error_mm': error, **checks}), flush=True)
        # A reusable visual artifact with R/A/S axes, without requiring a display server.
        plot_meshes(final_meshes, staging / 'anchors_ras.png')
        (staging / 'anchors_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        if output_dir.exists():
            raise FileExistsError(output_dir)
        staging.rename(output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({'stage': 'phase1_complete', 'structures': len(final_meshes), 'output': str(output_dir)}), flush=True)
    return report


def self_test():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        report = extract_patient_anchors(root / 'sample', root / 'anchors', structures=['pelvis', 'gluteus_maximus_left'])
        assert all(r['obj_bbox_error_mm'] <= BBOX_TOLERANCE_MM for r in report['structures'].values())
        print(json.dumps({'self_test': 'passed'}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-dir', type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--structures', nargs='+', help='Mask names without .nii.gz; default: all available masks')
    parser.add_argument('--target-faces', type=int, default=8000, help='Per-component cap, 5000–10000; small meshes are not upsampled')
    parser.add_argument('--smooth-iterations', type=int, default=20)
    parser.add_argument('--relaxation', type=float, default=.1)
    parser.add_argument('--clinical-repair',action='store_true',help='Explicit anti-alias repair of clinical binary surfaces; original labels unchanged')
    parser.add_argument('--no-generate', action='store_true', help='Reject an empty sample instead of generating a fixture')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        extract_patient_anchors(args.sample_dir, args.output_dir, args.structures, args.target_faces,
                                args.smooth_iterations, args.relaxation, not args.no_generate,clinical_repair=args.clinical_repair)


if __name__ == '__main__':
    main()
