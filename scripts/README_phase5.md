# Phase 5 · Real clinical injection

Run from the project root using the project Python environment:

```sh
uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python scripts/fetch_real_patient.py
.venv/bin/python scripts/build_real_atlas.py
.venv/bin/python scripts/run_real_pipeline.py
python3 scripts/sync_web_assets.py
npm run dev --prefix web_viewer
```

The downloader selects official TotalSegmentator v2 record 8367088 members with strict HTTP 206 requests. It reads the ZIP64 central directory and only the CT plus 15 requested masks for each case; HTTP 200 fallback and oversized transfers are refused. ZIP member CRC and per-file SHA256 are recorded. Range caches make retries resumable without downloading the 23.6 GB archive. Default reference is `s0614 → s_atlas_ref`, target is `s0001 → real_case_01`. The earlier candidate s0000 was rejected before registration because L4/L5 were empty.

Source: https://zenodo.org/records/8367088 (CC-BY 4.0). Attribution: Wasserthal et al., TotalSegmentator dataset; cite the official dataset and associated Radiology AI paper in publications. The two distinct public case IDs are one reference-target pair, not a patient cohort.

## Spatial provenance and field of view

The selected source files have unknown NIfTI spatial-unit codes. This workflow explicitly declares the TotalSegmentator millimeter convention, checked against physical pelvic width and the approximately 1.5 numeric voxel spacing. Original compressed bytes are retained in `data/download_cache/totalsegmentator/original_members/`. For the CT, only spatial-unit header byte 123 changes; the affine, dimensions and image payload remain identical. This is a documented dataset convention/scale assumption, not recovery of missing DICOM metadata.

The public binary masks and CT have slightly different affines. Masks are explicitly nearest-neighbor resampled through world affines to the unchanged CT grid. Provenance stores each original affine, both source and canonical hashes, and the operation. No raw voxel-index registration occurs. Measurements and final labels use the canonical native CT grid and preserve its spatial header.

Pelvic width is the RAS X extent of the bilateral hip + sacrum foreground. Cases are rejected outside the requested 220–340 mm QC window. All 15 masks must be nonempty. Border-touching structures are recorded rather than silently called complete. In the chosen reference, the sacrum and left gluteus maximus touch the source field of view; the target right femur touches its field of view. Surface closure at these borders creates artificial caps. This pair is a real-data feasibility benchmark with that limitation, not a complete whole-body atlas.

## Atlas construction and attachment semantics

The source atlas uses only reference-case labels. Target deep/middle labels are never used in atlas preparation. Clinical binary masks can contain voxel-corner contacts and narrow handles that break decimation. `extract_patient_anchors.py --clinical-repair` uses an explicitly logged anti-aliased scalar isosurface, then independently verifies manifoldness, watertightness, Euler consistency and self-intersections. The original segmentation truth is unchanged. The report records Gaussian sigma and surface-vs-mask bounds changes; exact OBJ bbox checks refer to the conditioned scalar isosurface, not an asserted unchanged binary boundary.

`remesh_real_surface.py` performs ACVD area-uniform remeshing, MeshFix repair and independent Euler/volume/distance/manifold gates. It runs as an isolated native process to avoid conflicting OpenMP runtimes with Torch. No unsafe duplicate-runtime environment override is used. Taubin smoothing and volume correction follow. All such remeshing happens before registration topology is frozen. In this run, right hip and sacrum uniform repair hit the time/quality gate and retain their independently validated extracted surfaces; all eight muscles and the remaining five bones use ACVD remeshing. The two fallbacks remain explicit in atlas metadata rather than being labeled uniform successes.

The template's origin/insertion sets are automatically selected **bone-proximity candidates** (<3.5 mm), split by their PCA-axis ordering. They are not independently annotated anatomical landmarks. The reported anchor RMSE measures adherence to their bone-TPS-transferred geometric targets, not true anatomical attachment accuracy. PCA cylindrical U has a declared seam; harmonic V maps selected candidate sets to 0 and 1. UV fiber direction and white tendon endpoints remain illustrations. PCA alone cannot establish real tendon tissue, and a closed surface cannot have one globally continuous seam-free cylindrical UV chart.

Static cleanup uses exact surface-distance queries, smooth local corrections and mesh-validity backtracking. The atlas metadata reports measured penetration before/after cleanup. Zero penetrating sampled vertices is not a proof that every triangle pair is disjoint.

## Locked clinical comparison

The default execution runs both modes for 200 Adam iterations, seed 23, learning rate 0.08, 3 mm SDF grids, and 768 area-uniform surface samples per muscle. Parameters are chosen from geometry/runtime checks before reading target accuracy scores.

- **weak:** only seven bone meshes, bilateral gluteus maximus and bilateral iliopsoas drive registration. Bilateral medius/minimus are held out and only evaluated after optimization.
- **full:** all muscle surfaces drive Chamfer fitting; this is a supervised comparator with different information access.

Each mode writes `input_isolation_audit.json`. `load_targets(..., registration_only=True)` does not open held-out target mesh files. Evaluation explicitly loads all 15 native target masks.

Clinical TPS may create local folds between bone controls. A topology-checked continuation from a positive-determinant global affine toward TPS is used if required; the accepted fraction is recorded. The rejected unconstrained integration output is archived separately. The clinical Stage 1 comparator must be described as this validated TPS initialization, not as a guaranteed unconstrained TPS field.

Stage 2 uses the existing Torch Chamfer/Laplacian/edge/anchor/collision objectives. A vertex-only SDF projection initially left 308 / 378 protected belly triangle contacts in weak/full modes despite 0% vertex penetration. An independent Open3D broad phase + triangle SAT audit exposed them. The final method adds contact-plane constraints on intersecting belly faces, smooth local proposals, hard candidate attachment targets and mesh-validity backtracking; both final protected belly triangle counts are zero. The earlier vertex-only outputs remain archived under `stage2_vertex_only` and `benchmark_vertex_only`. Final attachment/transition contact counts (785 weak / 901 full) remain explicitly reported; they do not establish true enthesis anatomy. Clinical postprocessing applies local attachment-aware SDF corrections instead of translating whole muscles away from bones. Residual constraints are measured and retained. Numerical integrity checks (native grid, complete labels, immutable topology) and geometric quality targets are separate: an unmet quality target must remain visible in JSON and in the frontend, not be converted into a pass.

The Phase 5 report includes DSC/IoU/native-affine HD95 per label and bilateral anatomical group, candidate anchor RMSE, attachment/belly penetration, volume/TPS ratios and model-dependent Jacobian estimates. Mesh–voxel roundtrip is not recomputed in Phase 5; its field is null with an explicit status, not a manufactured score. The synthetic Phase 3 regression retains its full roundtrip computation.

## Outputs and validation

- `data/atlas_real/atlas_metadata.json`: real reference, conditioning, UV, candidate landmarks, cleanup and topology hashes.
- `data/output/real_case_01/{weak,full}/`: case-specific metadata, TPS, Adam/local-correction outputs, input audit, GLB and native NIfTI labels.
- `data/output/phase5_logs/real_benchmark_metrics.json`: weak-mode main report plus fully supervised comparison.
- `real_mpr_overlay_comparison.png`: fixed RAS planes and the same target CT across Before/TPS/Ours.
- `real_registration_comparison.png`: weak/full group-level ablation.
- `real_web_viewer_preview.png`: actual browser rendering of the clinical model/CT.
- `analysis-output/`: exact descriptive table, unstandardized paired effects, figure interpretation and claim limits.

N=1 target and one reference/seed: anatomical rows and left/right sides are repeated measures. Patient-level confidence intervals, significance tests and generalization claims are not estimable. Do not omit score deteriorations, boundary caps, candidate-landmark limitations, failed quality checks or estimated folding when reporting this experiment.

```sh
.venv/bin/pytest -q
.venv/bin/python scripts/fetch_real_patient.py --self-test
.venv/bin/python scripts/build_real_atlas.py --self-test
.venv/bin/python scripts/remesh_real_surface.py --self-test
.venv/bin/python scripts/run_real_pipeline.py --self-test
python3 scripts/sync_web_assets.py --check
npm run typecheck --prefix web_viewer
npm test --prefix web_viewer
npm run test:assets --prefix web_viewer
npm run build --prefix web_viewer
# With the dev server running:
npm run test:browser --prefix web_viewer
npm run test:real-browser --prefix web_viewer
```

The frontend registry defaults to Real Clinical CT when its complete validated asset set exists. Dataset changes remount 3D and Niivue views, clear structure/cursor/clipping state, and fetch that dataset's own metrics. The original Phase 4 URLs are retained for reproducibility; synthetic and real public assets live in separate subdirectories.
