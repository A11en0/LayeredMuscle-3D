# Phase 6 · Articulated synthesis and dual-mode workbench

Run from the repository root:

```sh
.venv/bin/python -m src.registration.bone_refine --metadata data/output/real_case_01/weak/atlas_metadata.json --output data/output/phase6_bone_fit
.venv/bin/python scripts/run_phase6.py --run
npm run dev --prefix web_viewer
```

The fixed clinical pair remains TotalSegmentator `s0614 → s0001`, one reference and one target. Existing Phase 1–5 outputs are retained. The frontend defaults to **Clinical Studio** with weak synthesis selected, with real/synthetic and real TPS/weak/full selectors. **Research Inspector** exposes comparison metrics, residuals and downloadable ZIP packages.

## Bone fitting and the local field

`bone_refine.py` fits each corresponding bone independently using a positive affine ICP initialization and dense, bidirectional point-to-triangle losses. Nearest-face assignments are detached; barycentric point evaluation differentiates through vertex positions. Uniform Laplacian and edge regularizers, plus an independently checked active patch validity gate, keep face and UV arrays invariant. Invalid patches are frozen while unaffected regions keep moving. This gate is explicit non-differentiable endpoint feasibility, not proof of continuous volumetric injectivity.

Fitted bone vertices are exported directly. They are **never attenuated by a muscle TPS safety factor**. Muscle initialization uses a Gaussian/inverse-distance partition of local bone r-TPS residuals around positive affine maps. The inverse-distance power is 4 and the Gaussian scale is 35 mm. Each muscle still has a topology-checked continuation if needed; its fraction does not alter the fitted bones. Local coefficients and global fallback affine are stored under `stage1/local_bone_fields/`.

Candidate attachment targets are fixed before optimization: the local-field muscle candidate vertex is projected to its assigned fitted bone. Dense bone fitting does not establish true anatomical material correspondence for bone vertices, so blindly tracking an arbitrary bone triangle can generate incompatible attachment targets. The final convention uses the coherent fixed local field; it never projects the optimized muscle onto a new target after measuring the score. These remain geometric candidates, not independently annotated anatomical origin/insertion truth.

Weak synthesis opens only the seven target bones plus bilateral maximus/iliopsoas surfaces. Bilateral medius/minimus truth is evaluation only. Full synthesis opens all muscle targets. Both run 250 Adam iterations; the same local/triangle feasibility checks follow. F, UV and vertex counts are checked against the same real reference atlas for every mode.

## Products and measurements

`data/output/phase6/real_case_01/` contains shared Stage 1 meshes and three packages under `tps/`, `weak/`, `full/`. Each contains:

- `s0001_layered.glb`: four named groups, 15 structures, raw RAS+ mm vertices, exact atlas F/UV.
- `s0001_layered_muscles.nii.gz`: unchanged native CT grid and spatial header.
- `label_map.json` and `benchmark_metrics.json`.
- `synthesis_package.zip`: mesh + segmentation + label map + metrics.

`predev` / `prebuild` synchronizes them to `/assets/real/{tps,weak,full}/`. The original Phase 4 and Phase 5 artifact directories remain independently inspectable. The legacy `/assets/real/` URL aliases the current weak package.

The acceptance target of bone DSC >0.88 is reported as the **seven-label macro average**, with every per-bone value and a separate `all_bones_target_met` flag. The right hip remains below 0.88 in this pair; this is visible in Research Inspector and is not relabeled as a universal per-bone pass. Weak/full deep-muscle accuracy, candidate attachment errors, vertex and triangle contacts, volume ratios and estimated Jacobians are retained in `phase6_logs/real_benchmark_metrics.json`.

Source FOV caps, automatically declared mm units, atlas preparation fallbacks and geometric UV/tendon approximations from [Phase 5](README_phase5.md) still apply. One clinical pair does not support population significance or generalization claims. Tissue-volume Jacobians are estimated extensions, not uniquely recovered from surfaces. Attachment/transition contacts are distinct from protected belly contact counts.

## Interaction

- Clinical Studio hides benchmark tables and academic quality alerts. Research Inspector retains the complete evidence; hiding a table does not remove or modify an unfavorable metric.
- The selection action bar provides Isolate, 25% Fade, Hide, smooth Focus, and Reset visibility.
- Anterior, Posterior, Left, Right and Superior presets preserve the RAS geometry. Chinese/English structure search works in both modes.
- Axial Z, Coronal Y and Sagittal X clipping sliders operate independently in physical mm and drive the shared MPR cursor. Enable each in the expandable clipping console.
- Switching synthesis modes keeps the same camera, peeling state and native RAS slice planes for fair comparison. Switching datasets resets those states for the new patient space.
- Rendering is demand-driven when idle; camera motion requests frames until complete.

## Verification

```sh
.venv/bin/pytest -q
.venv/bin/python -m src.registration.bone_refine --self-test
.venv/bin/python scripts/run_phase6.py --self-test
python3 scripts/sync_web_assets.py --check
npm run typecheck --prefix web_viewer
npm test --prefix web_viewer
npm run test:assets --prefix web_viewer
npm run build --prefix web_viewer
# Running dev server or set VIEWER_URL for a production preview:
npm run test:phase6 --prefix web_viewer
```

The browser check verifies all three real mesh/mask URLs, selection actions, five camera presets, independent clipping, retained camera/cursor across synthesis changes, actual ZIP downloads, dataset reset, and mobile overflow. Desktop captures are `phase6_logs/studio_mode_preview.png` and `phase6_logs/research_mode_preview.png` at 2880×1620.

## 验收产物

`data/output/phase6_logs/validation_report.json` 汇总 63 项 Python、4 项前端单元、构建、类型检查、资源完整性及三套浏览器验收。`analysis-output/` 提供描述性分析、统计限制与两张真实指标图。当前只有一对参考/目标病例，不计算患者总体 CI 或显著性。弱监督臀中/小肌优于 Phase 5，但略低于新版 Local TPS；附着约束和清障不保证所有留出结构的 Dice 单调改善。
