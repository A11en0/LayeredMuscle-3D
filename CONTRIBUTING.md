# Contributing to LayeredMuscle-3D

Thank you for your interest in contributing to **LayeredMuscle-3D**! We welcome bug reports, documentation improvements, reproducible benchmark scripts, viewer enhancements, and registration/voxelization fixes.

## Development Setup

Requirements:
- Python **3.11–3.13** (3.12 recommended)
- Node.js **22+** (for `web_viewer/`)
- [`uv`](https://docs.astral.sh/uv/) or `pip`

```bash
# 1. Create virtual environment and install package + test dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[test]"

# 2. Install web viewer dependencies
npm ci --prefix web_viewer
```

## Quickstart Demo on a Fresh Clone

Large clinical CTs and generated meshes are intentionally excluded from git. To generate deterministic synthetic assets and sync them to the web viewer in one command:

```bash
.venv/bin/python scripts/quickstart_demo.py
npm run dev --prefix web_viewer
```

## Running Tests & Quality Checks

### Python tests

```bash
# Fast pure-unit test suite (runs on a fresh clone with zero pre-generated data)
.venv/bin/pytest -q -m "not artifact"

# Full test suite (executes artifact-dependent checks when local outputs exist,
# and cleanly skips missing artifact tests on a fresh clone)
.venv/bin/pytest -q

# Key module & script self-tests
.venv/bin/python -m src.geometry --self-test
.venv/bin/python -m src.registration.stage1_bone_tps --self-test
.venv/bin/python -m src.registration.stage2_diff_refine --self-test
.venv/bin/python -m src.voxelize.mesh_to_nifti --self-test
.venv/bin/python scripts/quickstart_demo.py --self-test
```

### Web viewer tests

```bash
npm run typecheck --prefix web_viewer
npm test --prefix web_viewer
```

When web viewer assets have been generated (via `scripts/quickstart_demo.py` or the full clinical pipeline):

```bash
python3 scripts/sync_web_assets.py --check
npm run test:assets --prefix web_viewer
npm run build --prefix web_viewer
```

## Engineering & Scientific Invariants

Please preserve the core invariants of this repository in all pull requests:

1. **RAS+ Millimeter Space Only**: Registration and rasterization operate strictly in physical `RAS+_mm` world coordinates derived from full NIfTI affines (including oblique, reflected, anisotropic, and sheared scans). Never register in raw voxel indices or silently alter native CT spatial headers.
2. **Exact Atlas Topology & UV Preservation**: Once atlas topology is frozen, registration stages (`stage1`, `stage2`, `bone_refine`) and GLB export modify vertex positions only. Face connectivity (`F`), vertex counts, and `TEXCOORD_0` UVs must remain bit-exact against the reference atlas.
3. **Strict Weak-Supervision Isolation**: Weakly supervised modes must never read held-out deep muscle ground truth (`gluteus_medius_*`, `gluteus_minimus_*`) during optimization; `input_isolation_audit.json` must remain verifiable.
4. **Honest Reporting**: Never hide unmet quality targets, residual contacts, FOV boundary caps, or failed cases. Descriptive statistics on small cohorts must not be presented as population-level significance claims.
5. **No Data Leaks in Git**: Never commit patient CTs, TotalSegmentator archives, generated `data/` outputs, `web_viewer/public/assets/`, or personal absolute paths into git. Third-party clinical data from TotalSegmentator v2 is CC-BY 4.0 and must be downloaded on demand by users.

## Pull Request Checklist

- [ ] Changes are scoped cleanly and follow existing module patterns.
- [ ] Pure unit tests pass: `.venv/bin/pytest -q -m "not artifact"`.
- [ ] Web viewer typecheck and Vitest unit tests pass (if `web_viewer/` or asset schemas were touched).
- [ ] Any new test that reads pre-generated files under `data/` is decorated with `@pytest.mark.artifact` and skips cleanly when those files are absent.
- [ ] Documentation (`README.md`, `README_zh.md`, `docs/`) is updated if user-facing behavior or CLI flags change.
- [ ] `git status` confirms no generated `data/`, `web_viewer/public/assets/`, or local cache files are staged.

## License

By contributing to LayeredMuscle-3D, you agree that your code contributions will be licensed under the [Apache License 2.0](LICENSE).
