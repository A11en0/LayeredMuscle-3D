# LayeredMuscle-3D Interactive Anatomy Workstation (`web_viewer`)

[Project README (EN)](../README.md) | [项目主页 (中文)](../README_zh.md) | [Architecture Spec](../docs/architecture.md) | [Reproducibility Guide](../docs/reproducibility.md)

基于 React 19 + Vite + TypeScript + TailwindCSS v4 + Three.js + Niivue 的原生 `RAS+_mm` 分层肌肉解剖与评测工作台，直接加载后端验证后的真实临床 CT 多病例配准产物与合成几何验证基准。

---

## 全新克隆快速启动（Fresh-Clone Quickstart）

`web_viewer/public/assets/` 与 `data/` 为运行期生成产物，默认已被 `.gitignore` 忽略。全新 `git clone` 后请先在项目根目录生成轻量级合成演示资产，再启动前端开发服务器（需要 Python `3.11–3.13` 与 Node.js `22.12+`，推荐 Node `24`）：

```bash
# 1. 生成确定性合成演示数据并同步到 web_viewer/public/assets/
.venv/bin/python scripts/quickstart_demo.py

# 2. 安装前端依赖并启动工作台
npm ci --prefix web_viewer
npm run dev --prefix web_viewer
```

浏览器访问 **[http://127.0.0.1:5173](http://127.0.0.1:5173)**。

若本地已完成 Phase 5–9 真实临床配准（`s0001`、`s0004`、`s0006`、`s0614` 等），`predev` 和 `prebuild` 会自动调用 `scripts/sync_web_assets.py` 将全部已验证病例同步到 `web_viewer/public/assets/`，并生成包含 SHA256 校验与坐标系声明的 `datasets.json` 及 `asset_manifest.json`；当已有资产缺失或坐标声明不一致时会直接报错，绝不静默生成替代数据。

---

## Phase 8/9 多病例双模式工作台

### 1. 多病例案例库（Case Library）

点击顶部“案例库”按钮可打开带真实 CT 缩略图的病例卡片弹窗，也可通过顶部 Dataset 下拉菜单直接切换。在完整本地临床工作区中自动发现 **5 个病例**（覆盖 4 套独立真实临床 CT + 1 套合成几何验证）：

- **`s0001`（Phase 8 三模式配准实验）**：`s0614 → s0001`，支持 `Local TPS` / `Weakly-Sup` / `Fully-Sup` 实时切换、四方法实测基准表与 ZIP 数据包下载。
- **`s0004`（Phase 8 三模式配准实验）**：`s0614 → s0004`，同样具备三模式同步切换、独立原生 CT（verified RAS centroid）、深层留出肌肉指标与 ZIP 下载。
- **`s0006`（Phase 8 三模式配准实验）**：`s0614 → s0006`，同样具备三模式同步切换、独立原生 CT、深层留出肌肉指标与 ZIP 下载。
- **`s0614`（真实分割参考 / 图谱源个体）**：保留原始分割参考与独立原生 CT，不展示伪造合成精度表；Research Inspector 显示数据来源、物理尺寸、扫描边界（FOV）提示与参考数据下载。
- **`Synthetic Validation Benchmark`（合成几何验证）**：10 结构合成验证基准，保留原始 Phase 4 资产路径以兼容回归验证。

如需按需获取并构建更多具有完整 15 个目标结构的 TotalSegmentator v2 病例（严格 HTTP 206 Range 请求，不下载整套 23.6 GB 数据集）：

```bash
# 构建真实分割参考病例
.venv/bin/python scripts/prepare_clinical_examples.py --fetch --cases s0004 s0006 s0614

# 运行完整 N=7 Phase 8 队列（详见 ../docs/reproducibility.md）
.venv/bin/python scripts/run_phase8_cohort.py --target-new 4 --workers 2
npm run dev --prefix web_viewer
```

### 2. Clinical Studio 与 Research Inspector 双模式

- **Clinical Studio（默认）**：聚焦三维交互解剖体验，隐藏科研评测表格与告警条目（仅隐藏显示，不修改任何底层指标）。
- **Research Inspector**：完整呈现 `Before / Local TPS / Weakly-Sup / Fully-Sup` 实测 DSC / HD95、深层留出肌肉（臀中肌 / 臀小肌）成绩、受保护肌腹与附着过渡区残余接触、数据来源声明以及真实 `synthesis_package.zip`（含 GLB + 原生 NIfTI + `label_map.json` + `benchmark_metrics.json`）下载。
- **状态保持规则**：在同一病例内切换 `TPS / Weak / Full` 合成模式时，自动保留当前相机视角、连续剥离进度与原生 RAS 剖切平面以便公平对比；切换不同患者病例时重置上述状态以适配新患者物理空间。

---

## 交互操作指南

- **连续分层剥离**：剥离滑块从 `3.00` 到 `0.00` 连续隐藏浅层、中层、深层肌肉，骨骼始终保留；左侧结构树支持中英文实时搜索、独立显隐与 X-Ray 透视，点击结构名平滑聚焦。
- **悬浮操作栏与视角预设**：选中结构后悬浮栏提供 `Isolate`、`25% Fade`、`Hide`、`Focus`、`Reset`；提供 `Anterior`、`Posterior`、`Left`、`Right`、`Superior` 五个保留 RAS 几何的标准相机预设。
- **仅显示层解剖爆炸**：`0–25 mm` 爆炸展开仅修改渲染显示偏移，绝不改写原始顶点坐标、法线、UV、标签体积或 RAS 裁剪位置。
- **三轴物理剖切**：展开“三轴剖切”可独立启用并拖动 Axial (Z) / Coronal (Y) / Sagittal (X) 平面（单位：物理毫米），与共享 MPR 十字准星联动；剖切直接显示真实表面截断，不伪造封口截面。
- **三维与 Niivue MPR 双向联动**：点击三维表面或结构树时，Niivue 十字准星跳转至该结构的封闭网格体积质心，三维标注仍钉在表面；点击 MPR 断层图（支持轴位、冠状位、矢状位及 2×2 四视图）时，三维世界坐标定位点与启用的剖切平面同步更新。

---

## 坐标、材质与诚实披露约定

- **原生 `RAS+_mm` 坐标系**：GLB 顶点始终以原始 `RAS+_mm` 数值存储，根场景不施加额外旋转或缩放归一化。Three.js 相机采用 **Z-up**（`near = 1`，`far = 5000`），根据世界空间包围盒自动拟合目标与视距。Niivue 启用世界空间切片模式，通过 `mm2frac(..., 0, true)` / `frac2mm(..., 0, true)` 直接与倾斜、含剪切的原生 CT affine 互相转换。
- **程序化肌肉/肌腱材质**：骨骼使用象牙白 PBR 材质；肌肉按深/中/浅层级呈现深红至浅红色调，Canvas 纹理沿 UV 生成肌纤维条纹与 bump 贴图，在调和 `V` 两端平滑过渡为珍珠白肌腱。**纤维方向与肌腱颜色均为程序化视觉示意，并非真实组织分类或生物物理仿真。**
- **透明范围与局限**：候选附着锚点为参考骨表面 `< 3.5 mm` 几何代理（RMSE = 0 不等同于真实解剖起止点真值）；雅可比为 `r`-核延拓模型估计；界面内展开“验证范围与数据来源”可随时查阅残余穿透、边界截断与统计限制。

---

## 构建与自动化测试

从项目根目录运行：

```bash
# 类型检查、单元测试（全新克隆无 assets 时自动跳过依赖资产的用例）、资产完整性检查与生产构建
npm run typecheck --prefix web_viewer
npm test --prefix web_viewer
npm run test:assets --prefix web_viewer
npm run build --prefix web_viewer
npm run preview --prefix web_viewer -- --port 5174
```

生产构建产物输出至 `web_viewer/dist/`，需部署在站点根路径且静态服务器允许读取 `.glb`、`.nii.gz`、`.json` 与 `.zip`。

### Playwright 无头浏览器端到端验收

开发服务器或 `vite preview` 运行时执行（首次运行需先在 `web_viewer/` 下执行 `npx playwright install chromium`）：

```bash
VIEWER_URL=http://127.0.0.1:5174 npm run test:browser --prefix web_viewer
VIEWER_URL=http://127.0.0.1:5174 npm run test:real-browser --prefix web_viewer
VIEWER_URL=http://127.0.0.1:5174 npm run test:phase6 --prefix web_viewer
VIEWER_URL=http://127.0.0.1:5174 npm run test:cases --prefix web_viewer
```

- `test:assets`：逐字节比对后端与公开资产 SHA256，校验 GLB 4 根组结构、面片/UV 哈希、单位法线及原生 NIfTI header。
- `test:browser` / `test:real-browser`：校验真实 WebGL 渲染、双体积加载、连续剥离、爆炸展开、三维射线拾取、基于独立三角面积分的体积质心定位（容差 `0.001 mm`）与移动端无横向溢出。
- `test:phase6` / `test:cases`：校验 Phase 8/9 多病例（`s0001`、`s0004`、`s0006`、`s0614` 与合成病例）的 TPS / Weak / Full 三模式切换、四套独立临床 CT 校验、原生 RAS 质心验证、ZIP 下载与响应式布局，日志及预览图输出至 `data/output/phase9_web_logs/`（及历史 `phase4_logs/`、`phase5_logs/`、`phase6_logs/`）。
