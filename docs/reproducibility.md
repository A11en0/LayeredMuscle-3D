# Reproducibility Guide & N=7 Cohort Benchmark

This guide contains every command required to reproduce the synthetic quickstart, legacy generic pipeline, Phases 1–3 synthetic benchmark, real clinical TotalSegmentator v2 ingestion (Phases 5–6), the N=7 clinical cohort benchmark (Phases 7–9), and the full Python + Web Viewer verification suites.

All commands assume execution from the repository root.

---

## 1. Environment Setup

**Requirements**: Python `3.11–3.13` (tested on `3.12`), [`uv`](https://docs.astral.sh/uv/), and Node.js `22.12+` (Node `24` recommended) for the interactive web viewer.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'
npm ci --prefix web_viewer
```

Optional PyTorch3D backend (only needed for legacy `--refine pytorch3d`; the main Phase 2–8 pipeline uses pure PyTorch CPU and does **not** require PyTorch3D): follow the [PyTorch3D installation guide](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md).

---

## 2. 30-Second Fresh-Clone Quickstart (Synthetic Demo)

Because patient CT volumes and generated meshes (`data/`, `web_viewer/public/assets/`) are excluded from Git, a fresh clone starts with zero binary data. Run the one-command deterministic synthetic demo and launch the viewer:

```bash
.venv/bin/python scripts/quickstart_demo.py
npm run dev --prefix web_viewer
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). `scripts/quickstart_demo.py` builds the deterministic synthetic pelvis/gluteal fixture, runs registration and native-grid voxelization, validates all outputs, and syncs synthetic assets into `web_viewer/public/assets/`.

> **Note**: The quickstart fixture uses synthetic ellipsoids and artificial CT intensities to verify software behavior and 3D/MPR interactions; it is not human clinical anatomy.

---

## 3. Real Clinical Data Protocol (TotalSegmentator v2, CC-BY 4.0)

Clinical CT volumes and 15-structure pelvic/hip masks are fetched **on demand** from official TotalSegmentator v2 [Zenodo record `8367088`](https://zenodo.org/records/8367088) (**CC-BY 4.0**, Wasserthal et al.).

- **Strict HTTP 206 Range downloads**: `scripts/fetch_real_patient.py`, `scripts/prepare_clinical_examples.py`, and `scripts/run_phase8_cohort.py` parse the remote ZIP64 central directory and fetch **only** the CT and 15 requested masks per case. Full HTTP 200 fallbacks and oversized transfers are refused—you never download the 23.6 GB full archive.
- **Integrity & provenance**: ZIP member CRCs, per-file SHA256 hashes, original compressed bytes (`data/download_cache/totalsegmentator/original_members/`), byte-123 millimeter unit declarations, and mask-to-CT affine resampling provenance are recorded automatically.
- **No redistribution**: Clinical files live strictly inside gitignored `data/` directories and are never committed to this repository.

---

## 4. Reproducing Real Clinical Experiments (Phases 5–9)

### 4.1 Phase 5: Reference Atlas (`s0614`) & Initial Clinical Pair (`s0614 → s0001`)

See also [`scripts/README_phase5.md`](../scripts/README_phase5.md) for full Phase 5 provenance notes.

```bash
# 1. Selectively fetch reference s0614 (-> s_atlas_ref) and target s0001 (-> real_case_01)
.venv/bin/python scripts/fetch_real_patient.py

# 2. Construct the s0614 reference atlas (ACVD + MeshFix + frozen F/UV + candidate anchors)
.venv/bin/python scripts/build_real_atlas.py

# 3. Run Phase 5 weak/full registration comparison & metrics
.venv/bin/python scripts/run_real_pipeline.py

# 4. Sync assets and open the web viewer
python3 scripts/sync_web_assets.py
npm run dev --prefix web_viewer
```

### 4.2 Phase 6: Articulated Bone Fitting & Dual-Mode Workstation (`s0614 → s0001`)

See also [`scripts/README_phase6.md`](../scripts/README_phase6.md).

```bash
# Independent bidirectional bone fitting (7 bones)
.venv/bin/python -m src.registration.bone_refine \
  --metadata data/output/real_case_01/weak/atlas_metadata.json \
  --output data/output/phase6_bone_fit

# Local weighted r-TPS + Weak + Full synthesis packages (GLB, NIfTI, ZIP)
.venv/bin/python scripts/run_phase6.py --run
```

### 4.3 Multi-Case Clinical Case Library (`s0004`, `s0006`, `s0614`)

Fetch and build additional real clinical reference cases for the viewer Case Library:

```bash
.venv/bin/python scripts/prepare_clinical_examples.py --fetch --cases s0004 s0006 s0614
```

### 4.4 Phase 7–8 Multi-Case Pipeline (`s0001`, `s0004`, `s0006`)

```bash
# Run multi-case articulated registration for s0004 and s0006 (or include s0001)
.venv/bin/python scripts/run_phase7_cohort.py --cases s0001 s0004 s0006

# Aggregate descriptive N=3 cohort metrics & markdown report
.venv/bin/python scripts/analyze_phase7_cohort.py
```

### 4.5 Phase 8/9 Expanded N=7 Clinical Cohort (`s0001`, `s0004`, `s0006`, `s0010`, `s0011`, `s0012`, `s0013`)

`scripts/run_phase8_cohort.py` sequentially screens TotalSegmentator IDs starting from `s0007` using strictly pre-registration QC criteria (all 15 required ZIP members present, `>= 100` foreground voxels per mask, pelvic RAS X width in `220–340 mm`, CT/mask grid alignment), logs every scanned, rejected, and accepted case to `data/output/phase8_cohort/selection_notes.json` **before** running registration, executes resumable Phase 8 registration (Local TPS, Weak, Full) per qualifying case, and aggregates all 7 cases into `cohort_metrics.json` and `cohort_report.md`:

```bash
# Optional: run pre-registration QC screening & HTTP-206 download only
.venv/bin/python scripts/run_phase8_cohort.py --screen-only --target-new 4

# Full screening + parallel registration + N=7 aggregation
.venv/bin/python scripts/run_phase8_cohort.py --target-new 4 --workers 2

# Re-aggregate existing outputs without re-running registration
.venv/bin/python scripts/run_phase8_cohort.py --aggregate-only
```

---

## 5. Verified N=7 Clinical Cohort Benchmark

Source ground truth: `data/output/phase8_cohort/cohort_report.md` and `data/output/phase8_cohort/cohort_metrics.json`.
Statistics are strictly descriptive (**Mean ± Sample SD [ddof=1]** and **Median [IQR]**); no population significance tests or confidence intervals are claimed on `N = 7`.

### 5.1 Pre-Registration Candidate QC Screening (`selection_notes.json`)

Sequential scan `s0007`–`s0035` (stopped upon collecting 4 qualifying new cases; combined with existing Phase 8 cases `s0001`, `s0004`, `s0006` for `N = 7`; ~97 MB total fetched via HTTP 206):

| Candidate | Status | Pelvis Width (mm) | Min Mask Voxels | Pre-Registration QC Outcome |
|---|---|---:|---:|---|
| `s0007` | Rejected | — | — | Missing 5 ZIP members (`sacrum`, `hip_{l,r}`, `femur_{l,r}`) |
| `s0008` | Rejected | — | — | Missing 5 ZIP members (`sacrum`, `hip_{l,r}`, `femur_{l,r}`) |
| `s0009` | Rejected | — | `0` | Empty/insufficient voxels (`<100`): bilateral `gluteus_minimus` |
| `s0010` | Accepted | `259.5` | `14,926` | Passed all 15-mask, pelvic width, and grid alignment checks |
| `s0011` | Accepted | `262.5` | `16,968` | Passed all 15-mask, pelvic width, and grid alignment checks |
| `s0012` | Accepted | `306.0` | `17,236` | Passed all 15-mask, pelvic width, and grid alignment checks |
| `s0013` | Accepted | `292.4` | `20,128` | Passed all 15-mask, pelvic width, and grid alignment checks |

### 5.2 Cohort Native-Grid DSC (Mean ± SD / Median [IQR])

| Anatomical Group | Role in Weak | Before DSC | Local TPS DSC | Weak DSC | Full DSC (Upper Bound) |
|---|---|---:|---:|---:|---:|
| **Bones (7-bone macro)** | Observed (Stage 1) | `0.0391 ± 0.0545` / `0.0147 [0.0299]` | `0.9726 ± 0.0049` / `0.9727 [0.0030]` | `0.9726 ± 0.0049` / `0.9727 [0.0030]` | `0.9726 ± 0.0049` / `0.9727 [0.0030]` |
| **Gluteus maximus** | Observed | `0.2130 ± 0.2306` / `0.1595 [0.2215]` | `0.7366 ± 0.0728` / `0.7229 [0.1173]` | `0.9331 ± 0.0314` / `0.9361 [0.0311]` | `0.9440 ± 0.0211` / `0.9423 [0.0267]` |
| **Gluteus medius** | **Held-out** | `0.1281 ± 0.1771` / `0.0452 [0.1990]` | `0.7866 ± 0.0656` / `0.8047 [0.1028]` | `0.7869 ± 0.0656` / `0.8048 [0.1026]` | `0.9574 ± 0.0151` / `0.9576 [0.0156]` |
| **Gluteus minimus** | **Held-out** | `0.0268 ± 0.0480` / `0.0000 [0.0341]` | `0.8041 ± 0.0673` / `0.8161 [0.0782]` | `0.8038 ± 0.0679` / `0.8170 [0.0783]` | `0.9482 ± 0.0148` / `0.9523 [0.0207]` |
| **Iliopsoas** | Observed | `0.1202 ± 0.1105` / `0.0874 [0.1767]` | `0.6824 ± 0.0635` / `0.6921 [0.1157]` | `0.8738 ± 0.0195` / `0.8816 [0.0171]` | `0.8737 ± 0.0196` / `0.8816 [0.0166]` |

### 5.3 Cohort Native-Grid HD95 in mm (Mean ± SD / Median [IQR])

| Anatomical Group | Before HD95 (mm) | Local TPS HD95 (mm) | Weak HD95 (mm) | Full HD95 (mm) |
|---|---:|---:|---:|---:|
| **Bones** | `79.63 ± 40.36 (n=6)` / `73.70 [46.24]` | `1.43 ± 0.26` / `1.37 [0.35]` | `1.43 ± 0.26` / `1.37 [0.35]` | `1.43 ± 0.26` / `1.37 [0.35]` |
| **Gluteus maximus** | `78.82 ± 41.68 (n=6)` / `76.42 [45.16]` | `13.92 ± 3.96` / `14.92 [4.84]` | `4.71 ± 2.41` / `4.59 [3.08]` | `3.67 ± 1.90` / `3.35 [1.63]` |
| **Gluteus medius** | `83.69 ± 44.32 (n=6)` / `79.45 [51.02]` | `10.16 ± 2.60` / `9.89 [3.93]` | `10.16 ± 2.60` / `9.89 [3.93]` | `2.25 ± 0.87` / `2.12 [1.18]` |
| **Gluteus minimus** | `84.05 ± 43.10 (n=6)` / `78.54 [48.04]` | `5.04 ± 1.79` / `4.50 [3.05]` | `5.04 ± 1.80` / `4.50 [3.05]` | `1.67 ± 0.22` / `1.50 [0.31]` |
| **Iliopsoas** | `72.97 ± 23.23 (n=6)` / `72.76 [18.81]` | `39.15 ± 16.06` / `36.20 [23.01]` | `16.38 ± 10.00` / `11.96 [13.28]` | `16.27 ± 10.01` / `11.27 [13.17]` |

### 5.4 Paired Deltas (Weak − Local TPS & Full − Weak)

| Anatomical Group | Weak − Local TPS DSC (Mean ± SD / Median [IQR]) | Weak − Local TPS HD95 (mm) | Full − Weak DSC (Mean ± SD) |
|---|---:|---:|---:|
| **Bones** | `+0.0000 ± 0.0000` / `+0.0000 [0.0000]` | `+0.00 ± 0.00` | `+0.0000 ± 0.0000` |
| **Gluteus maximus** | `+0.1965 ± 0.0606` / `+0.2025 [0.0799]` | `-9.21 ± 3.59` | `+0.0110 ± 0.0117` |
| **Gluteus medius** (held-out) | `+0.0003 ± 0.0007` / `+0.0005 [0.0006]` | `+0.00 ± 0.00` | `+0.1705 ± 0.0554` |
| **Gluteus minimus** (held-out) | `-0.0002 ± 0.0009` / `-0.0002 [0.0014]` | `+0.01 ± 0.01` | `+0.1443 ± 0.0559` |
| **Iliopsoas** | `+0.1914 ± 0.0512` / `+0.1780 [0.0792]` | `-22.78 ± 6.48` | `-0.0001 ± 0.0005` |

### 5.5 Per-Bone Native-Grid DSC Breakdown (Target `>= 0.88`)

| Bone | `s0001` | `s0004` | `s0006` | `s0010` | `s0011` | `s0012` | `s0013` | Cohort Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `femur_left` | `0.9912` | `0.9965` | `0.9930` | `0.9964` | `0.9902` | `0.9970` | `0.9964` | `0.9944 ± 0.0029` |
| `femur_right` | `0.9949` | `0.9960` | `0.9947` | `0.9978` | `0.9892` | `0.9955` | `0.9960` | `0.9949 ± 0.0027` |
| `hip_left` | `0.9483` | `0.9728` | `0.9593` | `0.9794` | `0.9836` | `0.9776` | `0.9738` | `0.9707 ± 0.0125` |
| `hip_right` | `0.9611` | `0.9734` | `0.9568` | `0.9881` | `0.9868` | `0.9850` | `0.9822` | `0.9762 ± 0.0128` |
| `sacrum` | `0.9527` | `0.9243` | `0.8905` | `0.9397` | **`0.8768`** | `0.9373` | `0.9100` | `0.9187 ± 0.0277` |
| `vertebrae_L4` | `0.9692` | `0.9764` | `0.9842` | `0.9801` | `0.9835` | `0.9650` | `0.9761` | `0.9764 ± 0.0072` |
| `vertebrae_L5` | `0.9827` | `0.9837` | `0.9758` | `0.9858` | `0.9813` | `0.9530` | `0.9746` | `0.9767 ± 0.0112` |
| **Macro (7 bones)** | **`0.9714`** | **`0.9747`** | **`0.9649`** | **`0.9810`** | **`0.9702`** | **`0.9729`** | **`0.9727`** | **`0.9726 ± 0.0049`** |
| `all_bones_target_met` | `True` | `True` | `True` | `True` | **`False`** | `True` | `True` | 6/7 cases |

### 5.6 Scientific Invariants & Clearance Audit

| Case | Weak Isolated | Affine Err (mm) | 15 Labels | Topology Exact | Max Anchor RMSE (Weak / Full mm) | Belly Pen = 0 | Weak Belly / Trans Contacts | Full Belly / Trans Contacts |
|---|---|---|---|---|---:|---|---:|---:|
| `s0001` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.0000` | `True` | `0 / 894` | `0 / 845` |
| `s0004` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.0000` | `True` | `0 / 817` | `0 / 791` |
| `s0006` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.1532` | `True` | `0 / 922` | `0 / 841` |
| `s0010` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.0000` | `True` | `0 / 849` | `0 / 813` |
| `s0011` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.0000` | **`False`** | **`108`** `/ 863` | `0 / 804` |
| `s0012` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.0000` | **`False`** | **`67`** `/ 820` | `0 / 754` |
| `s0013` | `True` | `0.000000` | `True` | `True` | `0.0000 / 0.0000` | `True` | `0 / 782` | `0 / 772` |

### 5.7 Phase 7 → Phase 8 Ablation Summary (`N = 3`: `s0001`, `s0004`, `s0006`)

From `data/output/phase8_ablation/phase8_report.md`:

- Held-out `gluteus_medius` Weak DSC improved by **`+0.0211 ± 0.0091`** (`0.7233 → 0.7444`), matching Local TPS (`+0.0002 ± 0.0011`).
- Held-out `gluteus_minimus` Weak DSC improved by **`+0.0195 ± 0.0091`** (`0.7390 → 0.7585`), matching Local TPS (`-0.0002 ± 0.0012`).
- Protected belly triangle contacts dropped from `s0001` (`40/0`) and `s0004` (`23/22`) to **`0/0`** on all three cases (`s0001`, `s0004`, `s0006`), with a small `iliopsoas` DSC trade-off (`-0.0031`) from cleanly lifting `s0004` `iliopsoas_right` off `hip_right`.

---

## 6. Reproducing Synthetic Phases 1–3 & Legacy Generic Pipeline

### 6.1 Synthetic Phase 1 → Phase 2 / 2.5 → Phase 3

```bash
# Phase 1: deterministic synthetic patient fixture + anchor extraction
.venv/bin/python scripts/prepare_totalsegmentator_sample.py --out data/raw_patient/s0001
.venv/bin/python -m src.preprocess.extract_patient_anchors \
  --sample-dir data/raw_patient/s0001 \
  --output-dir data/output/s0001_anchors \
  --target-faces 8000

# Phase 2: synthetic atlas + Stage 1 r-TPS + Stage 2 pure-Torch refinement + GLB
.venv/bin/python -m src.preprocess.prepare_atlas
.venv/bin/python -m src.registration.stage1_bone_tps
.venv/bin/python -m src.registration.stage2_diff_refine --iterations 250
.venv/bin/python -m src.registration.run_phase2

# Phase 2.5: standalone attachment-aware repair from an accepted Phase 2 stage2 folder
.venv/bin/python -m src.registration.stage2_diff_refine \
  --repair-attachments \
  --source data/output/phase2_accepted/stage2 \
  --output data/output/phase2_5_recomputed

# Phase 3: native-grid uint16 NIfTI export + Before/TPS/Ours deterministic benchmark
.venv/bin/python -m src.voxelize.mesh_to_nifti \
  --ct data/raw_patient/s0001/ct.nii.gz \
  --meshes data/output/phase2_stage2 \
  --output data/output/s0001_layered_muscles.nii.gz \
  --label-map data/output/label_map.json
.venv/bin/python -m src.voxelize.evaluate_metrics
# Use --overwrite deliberately if recomputing an existing Phase 3 output directory
```

### 6.2 Legacy Generic Pipeline (`src.demo` / `src.pipeline`)

```bash
# Generate generic synthetic ellipsoid fixture (separate from Phase 1-4 s0001 assets)
.venv/bin/python -m src.demo --out data/synthetic
.venv/bin/python -m src.pipeline --config data/synthetic/case.json --out data/output/synthetic

# Optional differentiable refinement (portable Torch CPU or optional PyTorch3D)
.venv/bin/python -m src.pipeline \
  --config data/synthetic/case.json \
  --out data/output/synthetic-refined \
  --refine torch --iterations 50

# Custom case template: edit examples/case.example.json (paths relative to config)
.venv/bin/python -m src.pipeline --config examples/case.example.json --out data/output/custom_case
```

---

## 7. Complete Verification Suite

### 7.1 Python Unit & Artifact Tests

```bash
# Pure unit tests (runs cleanly on a fresh git clone with zero data/ artifacts)
.venv/bin/pytest -q -m "not artifact"

# Full local test suite (83+ tests; runs artifact tests when local data/ outputs exist,
# cleanly skips artifact tests on a fresh clone)
.venv/bin/pytest -q
```

### 7.2 Module & Script Numerical Self-Tests

```bash
# Core library modules
.venv/bin/python -m src.geometry --self-test
.venv/bin/python -m src.preprocess.surfaces --self-test
.venv/bin/python -m src.preprocess.extract_patient_anchors --self-test
.venv/bin/python -m src.registration.coarse --self-test
.venv/bin/python -m src.registration.bone_refine --self-test
.venv/bin/python -m src.registration.refine --self-test
.venv/bin/python -m src.voxelize.masks --self-test
.venv/bin/python -m src.voxelize.metrics --self-test
.venv/bin/python -m src.demo --self-test
.venv/bin/python -m src.pipeline --self-test

# Orchestration & data scripts
.venv/bin/python scripts/quickstart_demo.py --self-test
.venv/bin/python scripts/prepare_totalsegmentator_sample.py --self-test
.venv/bin/python scripts/fetch_real_patient.py --self-test
.venv/bin/python scripts/build_real_atlas.py --self-test
.venv/bin/python scripts/remesh_real_surface.py --self-test
.venv/bin/python scripts/run_real_pipeline.py --self-test
.venv/bin/python scripts/run_phase6.py --self-test
.venv/bin/python scripts/prepare_clinical_examples.py --self-test
.venv/bin/python scripts/run_phase7_cohort.py --self-test
.venv/bin/python scripts/analyze_phase7_cohort.py --self-test
.venv/bin/python scripts/run_phase8_cohort.py --self-test
python3 scripts/sync_web_assets.py --self-test
```

### 7.3 Web Viewer & Playwright Headless Browser Verification

```bash
# Static checks, unit tests, asset SHA256/GLB/NIfTI audit, and production build
python3 scripts/sync_web_assets.py --check
npm run typecheck --prefix web_viewer
npm test --prefix web_viewer
npm run test:assets --prefix web_viewer
npm run build --prefix web_viewer

# Headless Playwright browser verification (requires running dev/preview server)
# First time only: (cd web_viewer && npx playwright install chromium)
npm run preview --prefix web_viewer -- --port 5174 &
VIEWER_URL=http://127.0.0.1:5174 npm run test:browser --prefix web_viewer
VIEWER_URL=http://127.0.0.1:5174 npm run test:real-browser --prefix web_viewer
VIEWER_URL=http://127.0.0.1:5174 npm run test:phase6 --prefix web_viewer
VIEWER_URL=http://127.0.0.1:5174 npm run test:cases --prefix web_viewer
```
