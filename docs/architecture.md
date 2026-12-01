# Architecture & Technical Specification

This document preserves the complete engineering design, coordinate contracts, topology/UV invariants, differentiable optimization objectives, collision/clearance gates, native-grid voxelization rules, and interactive viewer specifications of **LayeredMuscle-3D**.

---

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Input Patient CT + Binary Masks (NIfTI, RAS+ mm)"] --> B["Anchor Extraction & Surface Conditioning\nsrc/preprocess/extract_patient_anchors.py"]
    B --> C["Reference Atlas Construction (s0614 or Synthetic)\nFrozen Topology (F) & Float32-Exact UVs\nscripts/build_real_atlas.py / src/preprocess/prepare_atlas.py"]
    B --> D["Stage 1A: Independent Bidirectional Bone Fitting\nsrc/registration/bone_refine.py"]
    C --> D
    D --> E["Stage 1B: Local Weighted 3D r-TPS Muscle Field\nsrc/registration/stage1_bone_tps.py"]
    E --> F["Stage 2: Pure-Torch Differentiable Refinement\nBelly-Weighted Prior + RAS+ WorldSDF Barriers\n+ Biharmonic Anchor Pullback + 3D Gaussian Clearance\nsrc/registration/stage2_diff_refine.py"]
    F --> G["Native-Grid Conflict-Resolved Voxelization & Metrics\nsrc/voxelize/mesh_to_nifti.py & evaluate_metrics.py"]
    F --> H["4-Group RAS+ GLB Export (F/UV Exact Audit)\nsrc/registration/export_glb.py"]
    G --> I["Validated Asset Sync & SHA256 Manifest\nscripts/sync_web_assets.py"]
    H --> I
    I --> J["React + Three.js (Z-up RAS+) + Niivue MPR Workstation\nClinical Studio & Research Inspector (web_viewer/)"]
```

---

## 2. Coordinate System & Spatial Provenance Contract

- **Canonical world frame**: `RAS+_mm` (Right-Anterior-Superior in physical millimeters). Registration **never** operates in raw voxel indices.
- **Atlas-to-world transform (`atlas_to_ras_mm`)**: Explicitly maps atlas coordinates to `RAS+_mm`. Identity is valid only when an atlas is already in `RAS+_mm`. Standard LPS→RAS conversion is `diag(-1, -1, 1, 1)`. Atlas coordinates in meters must be scaled by `1000`. Negative-determinant reflections are explicitly rejected because they reverse triangle face winding; such meshes must be re-oriented upstream with a documented topology convention.
- **NIfTI affines & spatial units**:
  - NIfTI affines map native voxel indices `(i, j, k)` directly to `RAS+` world coordinates.
  - Spatial units must be declared in the NIfTI header. Millimeter inputs preserve the native grid; meter/micron affines are normalized to millimeters with equivalent physical geometry. Unknown spatial units fail explicitly in generic/synthetic workflows.
  - Oblique, reflected, anisotropic, and sheared affines are natively supported throughout extraction, registration, voxelization, metrics, and viewer display.
  - Segmentation masks must match the CT volume shape and affine after unit normalization; mismatched grids are rejected unless explicitly resampled.
- **TotalSegmentator v2 clinical provenance** (Zenodo record `8367088`, CC-BY 4.0):
  - Selected TotalSegmentator NIfTI headers leave `xyzt_units = 0` (unknown). The clinical downloader (`scripts/fetch_real_patient.py` / `scripts/run_phase8_cohort.py`) explicitly declares the TotalSegmentator millimeter convention on header byte `123` while verifying physical pelvic width (`220–340 mm`, defined as the RAS X extent of bilateral hip + sacrum foreground) and approximate `1.5 mm` isotropic voxel spacing.
  - Original compressed bytes are retained in `data/download_cache/totalsegmentator/original_members/`. For CT volumes, only spatial-unit header byte `123` changes; affine, dimensions, and image payload remain identical. This is a documented dataset convention, not recovery of missing DICOM metadata.
  - When public binary masks and CT have slightly different affines, masks are explicitly nearest-neighbor resampled through world affines onto the unchanged native CT grid, with both source and canonical SHA256 hashes and affines logged in provenance JSON.
  - **Field-of-view (FOV) border caps**: Structures touching scan boundaries (e.g., reference `s0614` sacrum and left gluteus maximus; target `s0001` right femur) are logged explicitly rather than silently treated as complete anatomy. Surface closure at scan borders introduces flat boundary caps.

---

## 3. Patient Anchor Extraction & Surface Conditioning

Entry point: `src/preprocess/extract_patient_anchors.py`.

- **Isosurface extraction**: Padded level-`0.5` Marching Cubes transformed by the full NIfTI affine into `RAS+_mm` **before** any filtering or smoothing.
- **Filtering & topology-preserving decimation**:
  - Each connected component undergoes Laplacian smoothing (`--smooth-iterations 20 --relaxation 0.1`) and [PyVista `decimate_pro`](https://docs.pyvista.org/api/core/_autosummary/pyvista.polydatafilters.decimate_pro).
  - `--target-faces` (`5,000–10,000`) is an upper bound **per connected component**, not per label file. Smaller components keep their lower face count rather than being artificially upsampled; disconnected islands are never silently removed.
  - This reduction applies exclusively to patient target anchor surfaces; atlas meshes retain their frozen topology.
- **Independent coordinate verification (`1e-6 mm` tolerance)**:
  - Physical surface bounds are checked against an independent reference: foreground/background voxel-edge midpoints at the mask's `0.5` isosurface transformed through the full affine (avoiding half-voxel shifts and naive voxel-AABB corner transforms on oblique scans).
  - Because smoothing and decimation slightly shrink bounds, the extractor first verifies the **raw** mesh against the independent reference (`1e-6 mm` absolute tolerance, zero relative tolerance), then restores each component's RAS+ AABB via explicit axis-wise extent scaling while logging pre-restoration drift, three correction scales, vertex Chamfer distance, and before/after Euler characteristics.
- **Clinical surface conditioning (`--clinical-repair`)**:
  - Real clinical binary masks can exhibit voxel-corner contacts and narrow handles that break naive decimation. `--clinical-repair` uses an explicitly logged anti-aliased scalar isosurface (recording Gaussian sigma and surface-vs-mask bounds changes), then independently verifies manifoldness, watertightness, Euler consistency, and self-intersections. Original segmentation ground truth is never altered.
- **Export & intersection audit**:
  - Anchors are written to OBJ with 17 decimal digits and reloaded before acceptance.
  - Trimesh and Open3D verify closed edges, vertex manifoldness, consistent winding, and self-intersections. Open3D candidate intersections receive a separating-axis (SAT) confirmation to eliminate near-coplanar false positives from sheared affines; both candidate and confirmed counts are logged.

---

## 4. Reference Atlas Construction, Frozen Topology & Attachment Semantics

### 4.1 Real Clinical Reference Atlas (`s0614 → s_atlas_ref`)

Built by `scripts/build_real_atlas.py` exclusively from `s0614` labels (zero target labels ever enter atlas preparation):

- **15 anatomical structures across 4 layers**:
  - `Bones` (7): `femur_left`, `femur_right`, `hip_left`, `hip_right`, `sacrum`, `vertebrae_L4`, `vertebrae_L5`.
  - `Layer_1_Deep` (4): `gluteus_minimus_left`, `gluteus_minimus_right`, `iliopsoas_left`, `iliopsoas_right`.
  - `Layer_2_Mid` (2): `gluteus_medius_left`, `gluteus_medius_right`.
  - `Layer_3_Superficial` (2): `gluteus_maximus_left`, `gluteus_maximus_right`.
- **Remeshing & repair (`scripts/remesh_real_surface.py`)**:
  - Runs ACVD (`pyacvd`) area-uniform remeshing, MeshFix (`pymeshfix`) repair, Taubin smoothing, and volume correction inside an **isolated native subprocess** to prevent OpenMP runtime conflicts with PyTorch (no unsafe duplicate-runtime env overrides).
  - Enforces independent Euler, volume, distance, and manifold gates. All remeshing occurs **only during atlas creation**, before faces (`F`) and `UV` arrays are frozen.
  - In the `s0614` reference atlas, right hip and sacrum uniform repair exceeded the time/quality gate and explicitly fell back to their independently validated extracted surfaces; all 8 muscles and the remaining 5 bones use ACVD remeshing. Fallbacks are explicitly recorded in `data/atlas_real/atlas_metadata.json`.
- **Canonical UVs & Candidate Attachment Proxies**:
  - Every atlas OBJ stores one indexed position, UV, and normal per vertex; UVs are float32-exact.
  - Origin/insertion sets are automatically selected **bone-proximity geometric candidates** (`< 3.5 mm` from bones), split by PCA-axis ordering. They are geometric proxies, **not** independently annotated anatomical entheses.
  - Cylindrical `U` (with a declared seam, as a closed genus-0 surface cannot admit one globally continuous seam-free cylindrical UV chart) and harmonic `V` (mapping candidate origin/insertion sets to `0` and `1`) drive procedural fiber/tendon visualization.
  - Static atlas cleanup applies exact surface-distance queries, smooth local corrections, and mesh-validity backtracking, logging penetration before and after cleanup.

### 4.2 Synthetic Multi-Layer Atlas (`src/preprocess/prepare_atlas.py`)

- Constructs non-overlapping anatomical priors from synthetic ellipsoids by subtracting predecessor solids with a `0.9 mm` gap in a regular RAS+ SDF, corresponding to the 9 Phase 1 synthetic labels plus one explicitly unobserved middle-layer prior (`gluteus_medius_left`, truth/Chamfer = `null`) so all three muscle layers are exercised.
- Applies `[1.15, 0.85, 1.08]` anisotropic scale, `[8, -10, 14]` degree XYZ rotation, `[16, -12, 10]` mm translation, global sinusoidal bending, and muscle-specific residual bending. Automatic primitive generation explicitly refuses any Phase 1 case not marked synthetic in `sample_provenance.json`.

### 4.3 Topology & Precision Invariance

- Once atlas preparation finishes, Stage 1, Stage 2, and export **modify only vertex positions `V`**; face indices `F` and texture coordinates `UV` remain bit-for-bit invariant and are verified by SHA/array checks at every boundary.
- Authoritative `float64` vertices, exact `F`, and exact `UV` are archived in `.npz` sidecars. GLB stores positions/UVs as `float32` and OBJ uses decimal text; exports are reloaded and audited for exact face-index equality and `float32`-exact UV agreement.

---

## 5. Articulated Stage 1 Registration (Bone Fitting & Local Muscle Field)

### 5.1 Independent Bidirectional Bone Fitting (`src/registration/bone_refine.py`)

Each of the 7 bones is fitted independently to its corresponding target bone anchor:

1. **Positive-determinant bidirectional affine ICP** (`affine_icp`, 60 iterations, 2048 area-uniform samples):
   - Initializes with axis-wise scale clipped to `[0.45, 2.0]` aligned at centers of mass.
   - Uses rigid fits for the first 15 iterations and regularized positive-determinant affine fits thereafter (reflecting affines raise `ValueError`).
   - Stacks forward and backward closest-point pairs so thin/curved bones (e.g., iliac wings) do not suffer one-sided affine shrinkage.
2. **Dense differentiable surface fitting** (`refine_bone`, 240 Adam iterations, `lr = 0.16`, `float64` vertex offsets):
   - Minimizes bidirectional point-to-triangle distance (detached nearest-face indices with differentiable barycentric point evaluation), uniform sparse Laplacian smoothness, and edge-length strain.
   - Active-patch validity gate checks manifoldness/self-intersection: invalid patches are frozen while unaffected regions continue optimizing.
   - Fitted bone vertices are exported directly and are **never attenuated** by a muscle TPS safety continuation factor.

### 5.2 Local Weighted 3D Polyharmonic `r`-TPS Muscle Initialization (`src/registration/stage1_bone_tps.py`)

- Solves 3D polyharmonic Thin-Plate Splines with the **3D radial kernel `phi(r) = r`** (not the 2D `r² log(r)` kernel) with affine polynomial constraints on distributed bone control pairs.
- Muscle initialization blends local bone `r`-TPS residuals around positive-determinant affine maps using an inverse-distance/Gaussian partition (`inverse-distance power = 4`, `Gaussian scale = 35 mm`).
- If unconstrained TPS introduces local folding on a muscle mesh, a topology-checked continuation from the positive-determinant global affine toward local TPS selects the highest valid fraction without altering fitted bones. Local coefficients and fallback affines are saved under `stage1/local_bone_fields/`.
- **Fixed pre-optimization candidate attachment targets**: Each muscle's candidate attachment vertices are projected from the coherent local-field initialization onto their assigned fitted bone **before** Stage 2 optimization. Dense bone fitting does not establish true anatomical material correspondence, so tracking arbitrary bone triangles can produce incompatible targets, and targets are never re-projected post-hoc after scoring.

---

## 6. Stage 2 Pure-Torch Differentiable Refinement & Phase 8 Fixes

Entry point: `src/registration/stage2_diff_refine.py`. Uses pure PyTorch CPU operators (no compiled PyTorch3D dependency required).

### 6.1 Weak vs. Full Supervision & Input Isolation

- **Weak mode** (primary benchmark protocol): Opens **only** the 7 target bones plus bilateral `gluteus_maximus` and bilateral `iliopsoas` target surfaces. Bilateral `gluteus_medius` and `gluteus_minimus` target files are **never opened** during registration (`load_targets(..., registration_only=True)`), proven per-case by `input_isolation_audit.json`. Evaluation loads all 15 native target masks only after optimization completes.
- **Full mode** (supervised upper-bound comparator): Observes all 15 structures.
- Default clinical settings: 250 Adam iterations (Phase 6–8; 200 in Phase 5), seed `23`, `lr = 0.08`, `2.5–3.0 mm` RAS+ SDF spacing, `768` area-uniform surface samples per observed muscle.

### 6.2 Volumetric RAS+ SDF & Loss Terms

- **`WorldSDF`**: Builds regular `RAS+_mm` grids with a `15 mm` positive halo and normalized coordinates for `torch.nn.functional.grid_sample`. Bone SDFs take the **minimum of per-solid signed distances** (exact union, avoiding ray-parity errors where overlapping bone meshes meet). Negative values denote interior.
- **Alternating inner-layer SDF updates**: Inner-muscle SDFs are rebuilt periodically (every 10 steps), providing alternating optimization with gradients to outer muscle positions (not differentiating through SDF construction). Final clearance is audited against exact triangle meshes via Open3D ray scenes, never training-grid interpolation.
- **Objective terms**:
  - Sampled differentiable surface Chamfer (squared mm during optimization; evaluated with deterministic area-uniform **unsquared** mm point-to-triangle Chamfer).
  - Sparse uniform differential Laplacian + edge-length strain + reciprocal area-collapse barrier.
  - Candidate bone-attachment RMSE penalty.
  - One-sided bone and inner-muscle SDF collision penalties weighted by attachment distance.
  - Uniform neighbor diffusion on Adam proposals + per-step self-intersection and face-area backtracking.

### 6.3 Attachment-Aware Pullback (Phase 2.5)

- Attachment weights are computed **once in TPS reference `RAS+_mm` space** as `w = min(1, nearest_attachment_distance / 15 mm)`.
- Forward SDF collision margins are modulated by `w * margin`, allowing attachment/transition zones (`w < 1`) to approach bone surfaces while protecting muscle bellies (`w == 1`).
- After clearance, a biharmonic Dirichlet pullback restores candidate attachment anchors while holding every protected belly vertex (`w == 1`) strictly fixed (falling back to anchor-wise continuation if simultaneous snapping introduces self-intersection).
- Reports explicitly separate **raw whole-mesh**, **attachment/transition region (`w < 1`)**, and **protected belly (`w == 1`)** penetration and triangle contact counts; attachment/transition contacts are never silently relabeled as cleared.

### 6.4 Phase 8 General Algorithmic Fixes

Phase 8 resolved two systematic defects discovered in the Phase 7 N=3 cohort (`data/output/phase8_ablation/phase8_report.md`):

1. **Preventing held-out deep muscle shrinkage in Weak mode**:
   - *Root cause*: Unobserved muscles had no Chamfer loss and only a `0.002` offset prior, while `0.6 mm` SDF repulsion (`weight = 350`) and `3.0 mm` self-repulsion pushed bone-facing walls inward by `1–2.7 mm`, shrinking held-out volumes by 3–9% (`-0.0188` medius / `-0.0189` minimus DSC below Local TPS).
   - *General fix*: Added a belly-weighted Stage-1 prior (`weight = 3.0`, modulated by `blend_weights` so anchors stay free), tightened unobserved SDF collision margin to `0.2 mm`, and restricted `3.0 mm` self-contact inflation to observed muscles while retaining strict per-step zero-self-intersection validity gating. Result: held-out Weak DSC recovered to match Local TPS across the N=7 cohort (`+0.0003` medius, `-0.0002` minimus).
2. **Coherent thin-sheet protected belly clearance**:
   - *Root cause*: `surface_clearance_projection` previously pushed contacting belly faces along raw `inner.face_normals[fi]` (which on thin bone shells could push inward) and smoothed with geodesic surface Laplacian passes (leaving the opposite wall of a thin muscle sheet stationary, triggering self-intersection and freezing vertices at 0% motion).
   - *General fix*: Assigned each contacting protected belly face an SDF-consistent outward direction, included negative-SDF belly vertices in the seed set, propagated displacements via a 3D Euclidean Gaussian kernel (`sigma = 8.0 mm`) so opposite walls of thin sheets move coherently, and applied step-size backtracking before active-set freezing. Result: `0` protected belly contacts on 7/7 Full cases and 5/7 Weak cases (residual Weak contacts remain honestly reported on `s0011`: 108 and `s0012`: 67).

---

## 7. Legacy Generic Pipeline & Optional PyTorch3D Backend

For custom non-TotalSegmentator cases configured via [`examples/case.example.json`](../examples/case.example.json):

- `src/pipeline.py` runs bone centroid (or explicit 3D `landmarks` in `RAS+_mm`) affine registration (`>= 4` noncoplanar pairs, positive determinant) + regularized TPS residual, logging landmark errors, bone bounding-box IoU (stopping if any bone falls below `minimum_bone_bbox_iou`, default `0.05`), and symmetric mean nearest-vertex Chamfer distance.
- Optional differentiable muscle refinement (`src/registration/refine.py`):
  - `--refine torch`: Portable CPU PyTorch backend minimizing sampled vertex Chamfer, edge displacement differences, edge strain, and displacement magnitude.
  - `--refine pytorch3d`: Optional PyTorch3D surface-sampling Chamfer backend (requires separate compatible [PyTorch3D installation](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md)).
  - **No silent fallback** between backends; refinement without explicit individual-muscle target masks is rejected; broad muscle-group masks must never be silently substituted for individual-muscle truth.
- **Collision gate**: Triangle AABB broad-phase + separating-axis narrow-phase (including coplanar triangles), slight centroid shrink on adjacent self-faces to exclude prescribed boundary sharing, disjoint solid-containment checks, `1e-7 mm` conservative surface-contact tolerance, fail-closed candidate budget. Note: these are finite-precision endpoint checks, not a proof of continuous-time volumetric injectivity.
- **Atomic publishing**: Cases are written to a temporary sibling directory and atomically renamed only after every gate passes. Existing output directories are never silently overwritten.

---

## 8. Native-Grid Voxelization, Export Contracts & Metrics

### 8.1 Native-Grid Label Rasterization (`src/voxelize/mesh_to_nifti.py`)

- Transforms `RAS+_mm` vertices through the full inverse CT affine to compute local native-index ROIs and queries exact signed distances at **native voxel centers** in bounded chunks (no supersampling/subvoxel antialiasing).
- Preserves original `(i, j, k)` array ordering, including axis reflections, shear, and obliquity—zero resampling is baked into output label volumes.
- **Overlap conflict resolution**: Strict anatomical priority `Bones > Layer_1_Deep > Layer_2_Mid > Layer_3_Superficial`. Within the same layer, greater interior `abs(SDF)` wins, with lower integer label ID breaking ties. Any structure disappearing at native resolution/FOV fails explicitly rather than receiving invented voxels.
- **NIfTI header audit**: Outputs `uint16` label maps (`0..15` for 15-structure clinical cases; `0..10` for 10-structure synthetic cases) retaining every spatial header field (`qform`, `sform`, `zooms`, extensions, shape, and affine) from CT with **`affine_max_abs_error == 0.0`**. Because integer labels cannot share CT float/int intensity storage codes, the writer audits all modified header fields and fails if anything beyond expected storage fields (`datatype`, `bitpix`, and scaling when required) changes.

### 8.2 GLB Export Contract (`src/registration/export_glb.py`)

- Four fixed root scene nodes: `Bones`, `Layer_1_Deep`, `Layer_2_Mid`, `Layer_3_Superficial`.
- Mesh nodes store bilingual names and layer numbers in glTF `extras`.
- Raw GLB vertex coordinates intentionally retain `RAS+_mm` numeric values with identity scene transforms (Z-up, millimeters), documented in asset/node `extras`. External glTF viewers expecting Y-up meters must convert explicitly rather than mixing coordinate frames.
- Index and UV buffers are reloaded post-export and checked for exact equality against the atlas reference.

### 8.3 Quantitative Metrics (`src/voxelize/evaluate_metrics.py`)

- **Segmentation overlap**: Per-structure and group macro DSC, Jaccard/IoU, and pooled symmetric surface **HD95 (mm)** computed on voxel boundary centers transformed through the full CT affine (including shear). Single-empty pairs yield `hd95_mm = null` (`status = "one_empty"`). Missing individual-muscle ground truth is always `null`.
- **Model-dependent 3D Jacobian extension**: Because a surface mesh does not uniquely determine an interior tissue-volume warp, reported Jacobian determinants come from a regularized 3D `r`-kernel displacement extension fitted to corresponding surface vertices and evaluated at deterministic TPS interior voxel centers. Nonpositive determinant fractions are explicitly labeled as extension estimates, not proof of physical volumetric folding.
- **Mesh→voxel→mesh roundtrip** (Phase 3 synthetic regression): Evaluates a separate Marching Cubes mesh (never modifying registration topology) using both native-grid re-rasterization DSC and **2×2×2 subvoxel interior-probe DSC**, plus voxel/mesh physical-volume ratios and FOV clipping. (Set to `null` with explicit status in Phase 5–8 clinical runs rather than fabricated.)
- **MPR comparison figures**: Orthogonal `RAS+` axial/coronal/sagittal slices are resampled (linear CT, nearest-neighbor labels) **only** for 2D inspection figures; output NIfTI volumes are never resampled.

---

## 9. Interactive Web Viewer Architecture (`web_viewer/`)

- **Stack**: React 19, TypeScript, Vite, TailwindCSS v4, Three.js (`@react-three/fiber`, `@react-three/drei`), and Niivue (`@niivue/niivue`).
- **Coordinate fidelity**:
  - Three.js loads GLB vertices directly in `RAS+_mm` with a **Z-up** camera (`near = 1`, `far = 5000`), world-space AABB camera framing, and zero scene rotation or normalization scaling.
  - Niivue operates in world-space slice mode, converting native oblique/sheared CT voxel coordinates via `mm2frac(..., 0, true)` and `frac2mm(..., 0, true)`.
  - Selecting a 3D surface or tree structure jumps the Niivue crosshair to the structure's closed-mesh volume centroid while pinning the 3D callout to the picked surface point; clicking an MPR slice updates the 3D world-space crosshair and active clipping planes.
- **Display-only visual effects**:
  - Anatomical explosion (`0–25 mm`) offsets display transforms only—never mutating vertex positions, UVs, normals, volumes, or RAS clipping coordinates.
  - Procedural PBR materials use ivory bone shading and depth-graded muscle tones with Canvas-generated fiber striation/bump textures and smooth pearl-white tendon blending at harmonic `V` endpoints. Fiber direction and tendon shading are procedural illustrations, not tissue segmentation or biophysical simulation.
  - Synchronized 3-axis clipping (Axial Z, Coronal Y, Sagittal X in physical mm) cuts surfaces directly without fabricating capped interior tissue.
- **Dual-mode workbench & multi-case sync (`scripts/sync_web_assets.py`)**:
  - `Clinical Studio` (default): Clean dissection workspace (continuous layer peeling `3→0`, explosion, search, Isolate / 25% Fade / Hide / Focus / Reset bar, 5 anatomical camera presets, 3-axis clipping, 2×2 Niivue MPR).
  - `Research Inspector`: Four-way comparison (`Before / Local TPS / Weakly-Sup / Fully-Sup`), held-out deep-muscle scores, residual contact & provenance disclosures, and downloadable `synthesis_package.zip` (GLB + NIfTI + `label_map.json` + `benchmark_metrics.json`).
  - Switching synthesis modes preserves camera pose, peeling state, and native RAS slice planes; switching cases resets view state for the new patient space.
  - Demand-driven rendering minimizes idle GPU load while maintaining smooth interactive frame requests during orbit/clipping.

---

## 10. External References

- [TotalSegmentator v2 Dataset (Zenodo 8367088, CC-BY 4.0)](https://zenodo.org/records/8367088) — Wasserthal et al., *Radiology: Artificial Intelligence* (2023).
- [NiBabel Coordinate Systems](https://nipy.org/nibabel/coordinate_systems.html)
- [Niivue API Reference](https://niivue.com/docs/api/niivue/classes/Niivue/)
- [PyVista `decimate_pro`](https://docs.pyvista.org/api/core/_autosummary/pyvista.polydatafilters.decimate_pro)
- [PyTorch3D Mesh Deformation Tutorial](https://pytorch3d.org/tutorials/deform_source_mesh_to_target_mesh)
