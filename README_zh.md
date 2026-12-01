# LayeredMuscle-3D

**基于骨骼驱动的分层肌肉网格配准与原生 RAS+ 三维/MPR 交互式解剖工作台。**

[English](README.md) | 简体中文

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2F855A.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/Python-3.11%E2%80%933.13-3776AB.svg)](pyproject.toml)
[![Node 22+](https://img.shields.io/badge/Node.js-22%2B-339933.svg)](web_viewer/package.json)
[![Data: TotalSegmentator v2 (CC-BY 4.0)](https://img.shields.io/badge/Clinical_Data-TotalSegmentator_v2_(CC--BY_4.0)-6B46C1.svg)](https://zenodo.org/records/8367088)

---

## 视觉预览

![真实临床 CT s0001 的 Clinical Studio 模式：连续分层剥离与 2x2 Niivue MPR 联动](docs/assets/studio_mode_preview.jpg)
*Clinical Studio（临床解剖台）：真实临床 CT（`s0001`）弱监督分层合成，展示连续浅层→深层剥离、三维表面标注、程序化肌纤维/肌腱材质及原生空间 2×2 Niivue 断层联动。*

| Research Inspector（`s0004` Phase 8 多模式评测） | 多病例案例库（`s0001` / `s0004` / `s0006` / `s0614` / 合成验证） |
| :---: | :---: |
| ![s0004 Research Inspector 展示四方法对照表、留出深层肌肉精度与 ZIP 打包下载](docs/assets/s0004_research_preview.jpg) | ![案例库弹窗展示三例 Phase 8 配准病例、s0614 图谱参考与合成验证](docs/assets/case_library_preview.jpg) |

---

## 核心特性

- **骨骼关节驱动的两阶段分层配准**：先通过正行列式双向仿射 ICP 与稠密可微双向表面拟合独立配准 7 块骨盆/腰椎/股骨结构（`bone_refine.py`），再以局部加权三维多调和 `r`-TPS 场驱动肌肉初始化，最后基于纯 PyTorch CPU 的 RAS+ `WorldSDF` 碰撞势垒、双调和锚点回拉与三维高斯薄片清障完成精配准——无需编译 PyTorch3D。
- **严格拓扑与原生网格不变量**：全程仅更新顶点位置 `V`，从图谱到 GLB 导出的面片索引 `F` 与 float32 精确 `UV` 保持 100% 逐位一致；原生网格 `uint16` NIfTI 体素化严格保留患者 CT 的原始 `affine`（`affine_err = 0.0 mm`）、倾斜/剪切 `(i, j, k)` 体素顺序及 `骨骼 > 深层 > 中层 > 浅层` 冲突裁决规则。
- **严谨的弱监督 / 全监督隔离对照协议**：弱监督模式严格隔离留出的深层肌肉（双侧臀中肌 `gluteus_medius` 与臀小肌 `gluteus_minimus`），优化全程绝不读取其真值文件（每例生成 `input_isolation_audit.json` 审计记录），并与 `Before`、`Local TPS` 和 `Full`（全监督上界）透明对比。
- **双模式三维 + MPR 交互式解剖工作台**：基于 React + Three.js（Z-up `RAS+_mm`）+ Niivue（世界空间 MPR），支持 **Clinical Studio**（`3→0` 连续剥离、仅显示层爆炸展开、三轴物理毫米剖切、5 个标准解剖视角、三维表面↔MPR 双向十字定位）与 **Research Inspector**（JSON 驱动的四方法评测表、残余穿透披露及真实 ZIP 数据包下载）。
- **基于严格 HTTP 206 的按需临床数据获取**：直接解析 Zenodo 记录 `8367088` 的 ZIP64 中央目录，按需拉取单个 TotalSegmentator v2 病例的 CT 与 15 个目标掩膜（每例约 15–25 MB），无需下载 23.6 GB 完整压缩包，且仓库内绝不再分发任何临床数据。

---

## 30 秒快速上手（全新克隆开箱即用）

**环境要求**：Python `3.11–3.13`、[`uv`](https://docs.astral.sh/uv/)，以及 Node.js `22.12+`（推荐 Node `24`）。

```bash
# 1. 创建 Python 虚拟环境并安装依赖
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'

# 2. 一键生成确定性合成演示数据并同步前端资产
.venv/bin/python scripts/quickstart_demo.py

# 3. 安装前端依赖并启动交互式解剖台
npm ci --prefix web_viewer
npm run dev --prefix web_viewer
```

浏览器打开 **[http://127.0.0.1:5173](http://127.0.0.1:5173)** 即可体验。在全新克隆且未下载临床数据的环境下，可直接运行纯单元测试验证代码健康状态：

```bash
.venv/bin/pytest -q -m "not artifact"
npm run typecheck --prefix web_viewer && npm test --prefix web_viewer
```

---

## 真实临床 CT 与 N=7 队列复现

按需拉取官方 TotalSegmentator v2 公开病例（严格 HTTP 206 Range 请求），复现 `s0614 → s0001` 基准实验、多病例案例库以及完整的 `N = 7` Phase 8 临床队列：

```bash
# 1. 按需下载参考图谱 s0614 与目标病例 s0001，并构建冻结拓扑的真实图谱
.venv/bin/python scripts/fetch_real_patient.py
.venv/bin/python scripts/build_real_atlas.py

# 2. 运行 Phase 6 关节骨骼驱动合成（s0614 -> s0001）与案例库参考病例构建
.venv/bin/python scripts/run_phase6.py --run
.venv/bin/python scripts/prepare_clinical_examples.py --fetch --cases s0004 s0006 s0614

# 3. 运行扩展后的 N=7 Phase 8 临床队列（配准前 QC 筛选 + 批量配准 + 汇总报告）
.venv/bin/python scripts/run_phase8_cohort.py --target-new 4 --workers 2

# 4. 同步已验证资产到 web_viewer/public/assets/ 并启动预览
python3 scripts/sync_web_assets.py
npm run dev --prefix web_viewer
```

完整的 Phase 1–9 分步命令、筛选记录与全部验收命令详见 **[`docs/reproducibility.md`](docs/reproducibility.md)**；坐标、拓扑、优化目标与体素化工程规范详见 **[`docs/architecture.md`](docs/architecture.md)**。

---

## 已验证的 N=7 真实临床队列基准

以固定真实参考图谱 `s0614` 配准至 `N = 7` 例 TotalSegmentator v2 真实骨盆 CT 目标病例（`s0001`、`s0004`、`s0006`、`s0010`、`s0011`、`s0012`、`s0013`），采用 Phase 8 管线（`bone_refine.py` + 局部加权 `r`-TPS + Phase 8 `stage2_diff_refine.py`）。以下指标均在各病例未重采样的原生 CT 网格上计算，仅作**描述性统计（Mean ± Sample SD，`ddof=1`）**：

| 解剖结构组 | 弱监督角色 | Local TPS DSC | Weak DSC | Δ(Weak − TPS) DSC | Weak HD95 (mm) | Full DSC（全监督上界） |
|---|---|---:|---:|---:|---:|---:|
| **骨骼（7 骨宏平均）** | 观测（Stage 1） | `0.9726 ± 0.0049` | `0.9726 ± 0.0049` | `+0.0000 ± 0.0000` | `1.43 ± 0.26` | `0.9726 ± 0.0049` |
| **臀大肌（Gluteus maximus）** | 观测 | `0.7366 ± 0.0728` | **`0.9331 ± 0.0314`** | **`+0.1965 ± 0.0606`** | `4.71 ± 2.41` | `0.9440 ± 0.0211` |
| **髂腰肌（Iliopsoas）** | 观测 | `0.6824 ± 0.0635` | **`0.8738 ± 0.0195`** | **`+0.1914 ± 0.0512`** | `16.38 ± 10.00` | `0.8737 ± 0.0196` |
| **臀中肌（Gluteus medius）** | **留出未观测** | `0.7866 ± 0.0656` | `0.7869 ± 0.0656` | `+0.0003 ± 0.0007` | `10.16 ± 2.60` | `0.9574 ± 0.0151` |
| **臀小肌（Gluteus minimus）** | **留出未观测** | `0.8041 ± 0.0673` | `0.8038 ± 0.0679` | `-0.0002 ± 0.0009` | `5.04 ± 1.80` | `0.9482 ± 0.0148` |

**全部 7/7 病例均通过的科学不变量**：
- 弱监督留出输入隔离审计（`input_isolation_audit.json`）：**7/7 通过**
- 原生 NIfTI 空间头文件无损保持（`affine_err = 0.000000 mm`，完整 15 结构 + 背景）：**7/7 通过**
- TPS / Weak / Full 三模式导出 GLB 与图谱 `F` / `UV` 拓扑严格一致：**7/7 通过**
- 候选附着锚点 RMSE `< 1.0 mm`（Weak 模式 7/7 均为 `0.0000 mm`；Full 最大 `0.1532 mm`）：**7/7 通过**
- 全监督模式受保护肌腹三角面接触数为 `0`：**7/7 通过**

逐病例明细、逐骨 DSC、Median [IQR]、HD95 以及配准前 QC 筛选表（`s0007`–`s0013`）见 [`docs/reproducibility.md`](docs/reproducibility.md#5-verified-n7-clinical-cohort-benchmark)。

---

## 适用范围与诚实局限性

本项目为**研究型软件基线**，非临床医疗器械。所有残余缺陷与实验局限均在输出 JSON 与前端界面中完整披露：

- **单骨 `>= 0.88` 目标（6/7 例达标）**：6 例在全部 7 块骨骼上达到 `>= 0.88`；`s0011` 的骶骨（`sacrum`）为 **`0.8768`**（7 骨宏平均 `0.9702`），诚实标记为 `all_bones_target_met = False`。
- **弱监督模式受保护肌腹残余接触（2/7 例）**：全监督模式在 7/7 病例上均实现 `0` 受保护肌腹三角面接触，弱监督模式在 5/7 病例（`s0001`、`s0004`、`s0006`、`s0010`、`s0013`）上为 `0`，但在 **`s0011`（108）** 与 **`s0012`（67）** 上仍存在残余受保护肌腹接触（`belly_penetration_zero = False`）。附着过渡区接触（`754–922` 个三角面）单独统计，从不隐藏或伪装为清障成功。
- **候选附着锚点为几何代理而非解剖起止点真值**：起止点候选由图谱骨表面距离（`< 3.5 mm`）自动生成；锚点 RMSE 衡量对局部骨骼场几何目标的贴合度，不能证明真实解剖肌腱附着点精度。
- **程序化肌纤维与肌腱材质**：三维工作台中的纤维纹理与白色肌腱渐变基于圆柱/调和 UV 程序化生成，仅作解剖视觉示意，不代表真实组织分割或生物力学仿真。
- **小样本描述性队列（`N = 7`，单参考图谱）**：仅基于单一参考图谱 `s0614` 报告描述性统计（Mean ± SD、Median [IQR]），不支持总体显著性检验（p 值）、95% 置信区间或临床泛化结论。
- **扫描视场（FOV）边界截断与有限精度检测**：触及原始 CT 扫描边界的结构（如 `s0614` 骶骨/左臀大肌、`s0001` 右股骨）在封口时会产生平直边界盖帽；终点碰撞检测与 `r`-核延拓雅可比估计均属有限精度工程检查，不构成连续时间体素双射证明。

---

## 文档导航

- [`docs/architecture.md`](docs/architecture.md) — 坐标系统、拓扑/UV 不变量、骨骼与分层肌肉配准、SDF 清障、原生体素化及 Web 工作台完整技术规范。
- [`docs/reproducibility.md`](docs/reproducibility.md) — 快速演示、Phase 1–9 完整命令、HTTP 206 临床数据拉取协议、N=7 评测明细及全量测试验证指南。
- [`web_viewer/README.md`](web_viewer/README.md) — 双模式三维/MPR 解剖台交互操作、多病例案例库、全新克隆启动与 Playwright 浏览器自动化验收。
- [`scripts/README_phase5.md`](scripts/README_phase5.md) 与 [`scripts/README_phase6.md`](scripts/README_phase6.md) — Phase 5 与 Phase 6 归档实验协议与溯源说明。
- [`examples/case.example.json`](examples/case.example.json) — 通用管线自定义病例与图谱输入配置模板。
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — 开发环境、测试规范与贡献指南。

---

## 开源许可与数据署名

- **代码许可**：本项目源代码采用 **[Apache License 2.0](LICENSE)** 开源协议。
- **临床 CT 与分割数据**：本仓库**不包含也不再分发**任何临床影像数据。相关实验通过严格 HTTP 206 Range 请求按需从 **TotalSegmentator v2**（[Zenodo 记录 `8367088`](https://zenodo.org/records/8367088)）获取，该数据集遵循 **[CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)** 许可协议。复现临床实验时请遵守 CC-BY 4.0 署名要求并引用 Wasserthal 等人的官方论文。

---

## 引用方式

标准机器可读引用信息见 [`CITATION.cff`](CITATION.cff)。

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

若使用真实临床 CT 评测流程，请同时引用 TotalSegmentator 官方文献：

> Wasserthal, J., Breit, H.-C., Meyer, M. T., Pradella, M., Hinck, D., Sauter, A. W., Heye, T., Boll, D. T., Cyriac, J., Yang, S., Bach, M., & Segeroth, M. (2023). *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*. Radiology: Artificial Intelligence, 5(5), e230024.
