# LayeredMuscle-3D

**Articulated bone-driven layered muscle mesh registration and interactive RAS+ 3D/MPR anatomy workstation.**

English | [简体中文](README_zh.md)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2F855A.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Node 22+](https://img.shields.io/badge/Node.js-22%2B-339933.svg)](web_viewer/package.json)
[![Data: TotalSegmentator v2 (CC-BY 4.0)](https://img.shields.io/badge/Clinical_Data-TotalSegmentator_v2_(CC--BY_4.0)-6B46C1.svg)](https://zenodo.org/records/8367088)

---

## Visual Showcase

![Clinical Studio mode on real clinical CT s0001 with continuous layer peeling and linked 2x2 Niivue MPR](docs/assets/studio_mode_preview.jpg)
*Clinical Studio: Weakly-supervised layered synthesis on real clinical CT (`s0001`) with continuous superficial-to-deep peeling, surface callout, procedural muscle/tendon shading, and linked 2×2 native-space Niivue MPR.*

| Research Inspector (`s0004`, Phase 8 Multi-Mode) | Multi-Case Library (`s0001` / `s0004` / `s0006` / `s0614` / Synthetic) |
| :---: | :---: |
| ![Research Inspector on s0004 showing 4-way benchmark table, held-out deep muscle scores, and ZIP download](docs/assets/s0004_research_preview.jpg) | ![Case Library modal showing three Phase 8 registered cases, s0614 atlas reference, and synthetic validation](docs/assets/case_library_preview.jpg) |

---

## Key Features

- **Articulated Two-Stage Registration**: Independently fits 7 pelvic/lumbar/femoral bones via positive-determinant bidirectional affine ICP + dense differentiable surface optimization (`bone_refine.py`), drives muscles with a local weighted 3D polyharmonic `r`-TPS field, and refines surfaces with pure-Torch RAS+ `WorldSDF` collision barriers, biharmonic anchor pullback, and 3D Gaussian thin-sheet clearance—no PyTorch3D compilation required.
- **Strict Topology & Native-Grid Invariants**: Vertex positions `V` deform while face topology `F` and float32-exact `UV` charts remain bit-for-bit immutable from atlas to GLB export. Native-grid `uint16` NIfTI voxelization preserves the exact patient CT affine (`affine_err = 0.0 mm`), oblique/sheared `(i, j, k)` ordering, and `Bones > Deep > Mid > Superficial` overlap resolution.
- **Honest Weak vs. Full Supervision Protocol**: Weak mode strictly isolates held-out deep muscles (`gluteus_medius` and `gluteus_minimus`) so their target files are never opened during optimization (`input_isolation_audit.json`), benchmarked transparently alongside `Before`, `Local TPS`, and `Full` (upper-bound) comparators.
- **Dual-Mode 3D + MPR Web Workstation**: React + Three.js (Z-up `RAS+_mm`) + Niivue (`world-space` MPR) workbench offering **Clinical Studio** (peeling `3→0`, display-only explosion, 3-axis physical clipping, 5 anatomical camera presets, bidirectional surface↔MPR crosshair) and **Research Inspector** (4-way JSON-driven benchmarks, residual audits, downloadable ZIP packages).
- **On-Demand Clinical Data via Strict HTTP 206**: Fetches individual TotalSegmentator v2 cases (~15–25 MB per case) directly from Zenodo record `8367088` via ZIP64 central-directory Range requests—never downloading the 23.6 GB archive and never redistributing patient data in Git.

---

## 30-Second Quickstart (Fresh Clone)

**Prerequisites**: Python `3.11–3.13`, [`uv`](https://docs.astral.sh/uv/), and Node.js `22.12+` (Node `24` recommended).

```bash
# 1. Create Python environment & install package
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'

# 2. Generate the deterministic synthetic demo & sync web viewer assets
.venv/bin/python scripts/quickstart_demo.py

# 3. Install frontend dependencies & launch the interactive viewer
npm ci --prefix web_viewer
npm run dev --prefix web_viewer
```

Open **[http://127.0.0.1:5173](http://127.0.0.1:5173)**. To verify the pure unit test suites on a fresh clone without downloading clinical data:

```bash
.venv/bin/pytest -q -m "not artifact"
npm run typecheck --prefix web_viewer && npm test --prefix web_viewer
```

---

## Real Clinical CT & N=7 Cohort Reproduction

Download official TotalSegmentator v2 cases on demand (strict HTTP 206 Range requests) and reproduce the `s0614 → s0001` pair, the interactive multi-case library, and the full `N = 7` Phase 8 clinical cohort:

```bash
# Fetch reference s0614 + target s0001 and build the frozen-topology real atlas
.venv/bin/python scripts/fetch_real_patient.py
.venv/bin/python scripts/build_real_atlas.py

# Run Phase 6 articulated synthesis (s0614 -> s0001) & Case Library clinical references
.venv/bin/python scripts/run_phase6.py --run
.venv/bin/python scripts/prepare_clinical_examples.py --fetch --cases s0004 s0006 s0614

# Run the expanded N=7 Phase 8 cohort (pre-registration QC screening + registration + report)
.venv/bin/python scripts/run_phase8_cohort.py --target-new 4 --workers 2

# Sync all validated assets into web_viewer/public/assets/ and launch
python3 scripts/sync_web_assets.py
npm run dev --prefix web_viewer
```

Full step-by-step protocols, Phase 1–3 synthetic commands, and every verification check are documented in **[`docs/reproducibility.md`](docs/reproducibility.md)**; mathematical and engineering specifications live in **[`docs/architecture.md`](docs/architecture.md)**.

---

## Verified N=7 Real Clinical Benchmark

Fixed reference atlas `s0614` registered to `N = 7` real TotalSegmentator v2 pelvic CT targets (`s0001`, `s0004`, `s0006`, `s0010`, `s0011`, `s0012`, `s0013`) using the Phase 8 pipeline (`bone_refine.py` + local weighted `r`-TPS + Phase 8 `stage2_diff_refine.py`). Metrics are **descriptive Mean ± Sample SD (`ddof=1`)** on each patient's unchanged native CT grid:

| Anatomical Group | Role in Weak | Local TPS DSC | Weak DSC | Δ(Weak − TPS) DSC | Weak HD95 (mm) | Full DSC (Upper Bound) |
|---|---|---:|---:|---:|---:|---:|
| **Bones (7-bone macro)** | Observed (Stage 1) | `0.9726 ± 0.0049` | `0.9726 ± 0.0049` | `+0.0000 ± 0.0000` | `1.43 ± 0.26` | `0.9726 ± 0.0049` |
| **Gluteus maximus** | Observed | `0.7366 ± 0.0728` | **`0.9331 ± 0.0314`** | **`+0.1965 ± 0.0606`** | `4.71 ± 2.41` | `0.9440 ± 0.0211` |
| **Iliopsoas** | Observed | `0.6824 ± 0.0635` | **`0.8738 ± 0.0195`** | **`+0.1914 ± 0.0512`** | `16.38 ± 10.00` | `0.8737 ± 0.0196` |
| **Gluteus medius** | **Held-out** | `0.7866 ± 0.0656` | `0.7869 ± 0.0656` | `+0.0003 ± 0.0007` | `10.16 ± 2.60` | `0.9574 ± 0.0151` |
| **Gluteus minimus** | **Held-out** | `0.8041 ± 0.0673` | `0.8038 ± 0.0679` | `-0.0002 ± 0.0009` | `5.04 ± 1.80` | `0.9482 ± 0.0148` |

**Verified invariants across all 7/7 cases**:
- Weak-mode held-out input isolation (`input_isolation_audit.json`): **7/7 PASS**
- Native NIfTI spatial header preservation (`affine_err = 0.000000 mm`, all 15 structures + background): **7/7 PASS**
- Exact atlas `F` and `UV` topology preservation across TPS, Weak, and Full GLBs: **7/7 PASS**
- Candidate anchor RMSE `< 1.0 mm` (Weak `0.0000 mm` on 7/7; Full max `0.1532 mm`): **7/7 PASS**
- Full-supervision protected belly triangle contacts = `0`: **7/7 PASS**

See [`docs/reproducibility.md`](docs/reproducibility.md#5-verified-n7-clinical-cohort-benchmark) for per-case, per-bone, Median [IQR], HD95, and pre-registration QC screening (`s0007`–`s0013`) tables.

---

## Scope & Honest Limitations

This is a **research software baseline**, not a validated clinical medical device. All known residuals and limitations are preserved transparently in outputs and UI panels:

- **Per-bone `>= 0.88` target (6/7 cases)**: Six cases pass `>= 0.88` on every individual bone; `s0011` sacrum achieves **`0.8768`** (7-bone macro `0.9702`), honestly flagged as `all_bones_target_met = False`.
- **Residual protected belly contacts in Weak mode (2/7 cases)**: While Full mode achieves `0` protected belly triangle contacts on all 7/7 cases and Weak mode achieves `0` on 5/7 cases (`s0001`, `s0004`, `s0006`, `s0010`, `s0013`), Weak mode retains residual protected belly contacts on **`s0011` (108)** and **`s0012` (67)** (`belly_penetration_zero = False`). Attachment/transition-zone contacts (`754–922` triangles) are reported separately and never hidden.
- **Geometric attachment proxies, not anatomical entheses**: Candidate origin/insertion anchors are automatically selected by bone proximity (`< 3.5 mm`) on the reference atlas; anchor RMSE measures adherence to local-field geometric targets, not expert-annotated clinical entheses.
- **Procedural fiber & tendon materials**: UV fiber striations and white tendon endpoint shading in the 3D viewer are procedural illustrations derived from cylindrical/harmonic UVs, not tissue classification or biophysical simulation.
- **Small descriptive cohort (`N = 7`, single atlas)**: Statistics are strictly descriptive (Mean ± SD, Median [IQR]) from one fixed reference atlas (`s0614`); no population p-values, confidence intervals, or clinical generalization claims are supported.
- **Source FOV boundary caps & finite-precision checks**: Structures touching CT scan borders (e.g., `s0614` sacrum/left gluteus maximus, `s0001` right femur) produce closed surface caps at FOV edges. Endpoint collision and Jacobian extension checks are finite-precision diagnostics, not a proof of continuous-time volumetric injectivity.

---

## Documentation Map

- [`docs/architecture.md`](docs/architecture.md) — Complete coordinate, topology/UV, bone/muscle registration, SDF clearance, voxelization, and viewer architecture specification.
- [`docs/reproducibility.md`](docs/reproducibility.md) — End-to-end commands for Quickstart, Phases 1–9, HTTP-206 TotalSegmentator fetching, N=7 benchmark tables, and full test suites.
- [`web_viewer/README.md`](web_viewer/README.md) — Interactive dual-mode viewer controls, multi-case library, fresh-clone quickstart, and Playwright browser tests.
- [`scripts/README_phase5.md`](scripts/README_phase5.md) & [`scripts/README_phase6.md`](scripts/README_phase6.md) — Archived Phase 5 and Phase 6 experimental protocols and provenance logs.
- [`examples/case.example.json`](examples/case.example.json) — Custom patient/atlas input contract template for the generic pipeline.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Development workflow, testing guidelines, and contribution rules.

---

## License & Data Attribution

- **Source code**: Released under the **[Apache License 2.0](LICENSE)**.
- **Clinical CT & segmentation data**: Not included in this repository. Downloaded on demand via strict HTTP 206 Range requests from **TotalSegmentator v2** ([Zenodo record `8367088`](https://zenodo.org/records/8367088)), licensed under **[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. Users reproducing clinical experiments must comply with CC-BY 4.0 attribution requirements and cite Wasserthal et al.

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{layeredmuscle3d_2026,
  title   = {LayeredMuscle-3D: Articulated Bone-Driven Layered Muscle Synthesis and RAS+ 3D/MPR Workbench},
  author  = {{LayeredMuscle-3D Contributors}},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/A11en0/LayeredMuscle-3D},
  license = {Apache-2.0}
}
```

When using real clinical CT benchmarks, please also cite TotalSegmentator:

> Wasserthal, J., Breit, H.-C., Meyer, M. T., Pradella, M., Hinck, D., Sauter, A. W., Heye, T., Boll, D. T., Cyriac, J., Yang, S., Bach, M., & Segeroth, M. (2023). *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*. Radiology: Artificial Intelligence, 5(5), e230024.
