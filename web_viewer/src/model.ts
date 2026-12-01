export type Vec3 = [number, number, number];
export type Layer = 0 | 1 | 2 | 3;
export const GROUPS = ['Bones', 'Layer_1_Deep', 'Layer_2_Mid', 'Layer_3_Superficial'] as const;
export const LAYERS = [
  { title: '骨骼', en: 'Bones', color: '#ede6d6', short: 'B' },
  { title: '深层肌群', en: 'Layer 1 · Deep', color: '#7f1d1d', short: '01' },
  { title: '中层肌群', en: 'Layer 2 · Middle', color: '#991b1b', short: '02' },
  { title: '浅层肌群', en: 'Layer 3 · Superficial', color: '#b91c1c', short: '03' },
];
export type Structure = {
  label: number; id: string; name_en: string; name_zh: string; layer: Layer;
  resolved_foreground_voxels: number;
};
export type LabelMap = { coordinate_system: string; structures: Structure[]; validation: { labels: number[] } };
export type AssetManifest = { kind?:'synthesis_benchmark'|'segmentation_reference';source_case_id?:string;synthesis_mode?: SynthesisMode; package_url?: string; asset_base?: string; schema_version: number; case_id: string; coordinate_system: string; synthetic: boolean;
  groups: string[]; structures: number; voxel_volume_mm3: number; assets: {name:string;url:string;sha256:string;bytes:number}[] };
export type Overlap = { dice: number | null; jaccard: number | null; hd95_mm: number | null };
export type MetricStage = {
  structures: Record<string, { layer: Layer; overlap: Overlap | null; anchor?: { rmse_mm: number; origin_rmse_mm: number; insertion_rmse_mm: number }; volume_preservation_ratio?: number; jacobian_determinant_estimate?: { folding_rate: number } }>;
  summary: { bones: Overlap; observed_muscles: Overlap; muscles_geometry: { max_anchor_rmse_mm: number | null; mean_roundtrip_subvoxel_dsc: number | null } };
  attachment_zones: { belly_any_penetration_ratio: number | null; structures: Record<string,{ transition_penetrating_vertices?:number; attachment_zone_penetrating_vertices:number }> };
};
export type Benchmark = { kind?:'segmentation_reference';source_case_id?:string;source_provenance?:{attribution:string;license:string;source_url:string};clinical_validation?:{pelvis_width_ras_mm:number;touches_fov?:Record<string,boolean>};subjects?: number; case_id: string; synthetic: boolean; coordinate_system: string; ct_shape: number[]; ct_affine: number[][];
  stages: Record<string,MetricStage>; protocol: { statistics: string }; acceptance: Record<string,boolean>; integrity_acceptance?: Record<string,boolean>; quality_targets?: Record<string,boolean>; surface_pair_audit?: {protected_belly_triangle_contacts:number;attachment_transition_triangle_contacts:number}; experiment?: {mode:string}; bone_precision?:{macro_dsc:number;per_structure_dsc:Record<string,number>;all_bones_target_met:boolean}; synthesis_mode?: SynthesisMode; active_stage?:string; synthesis_comparison?:Record<SynthesisMode,{title:string;stage:MetricStage;groups:Record<string,{dice:number;hd95_mm:number}>;surface_pair_audit?:{protected_belly_triangle_contacts:number;attachment_transition_triangle_contacts:number}}> ; anatomy_groups?: Record<string,Record<string,{dice:number;hd95_mm:number|null}>> };
export type Dataset = { manifest: AssetManifest; labels: LabelMap; benchmark: Benchmark };
export const STAGES = ['Before (Unregistered)', 'Stage 1 (TPS)', 'Stage 2 (Ours)'] as const;
export type SliceAxis = 'axial' | 'coronal' | 'sagittal';
export type ViewPreset = 'oblique' | 'anterior' | 'posterior' | 'left' | 'right' | 'superior';
export const axisIndex = (axis: SliceAxis) => ({ axial: 2, coronal: 1, sagittal: 0 })[axis];
export const asset = (name: string, dataset?: Dataset | null) => `${dataset?.manifest.asset_base ?? "/assets"}/${name}`;
export const layerOpacity = (layer: number, depth: number) => layer === 0 ? 1 : Math.max(0, Math.min(1, depth - layer + 1));
export const voxelVolumeCM3 = (s: Structure, voxelMM3: number) => s.resolved_foreground_voxels * voxelMM3 / 1000;
export function explodeOffset(center: Vec3, bodyCenter: Vec3, distance: number, layer: number): Vec3 {
  if (layer === 0 || distance === 0) return [0,0,0];
  const dx = center[0] - bodyCenter[0], dy = center[1] - bodyCenter[1], norm = Math.hypot(dx,dy);
  return norm < 1e-8 ? [distance,0,0] : [dx/norm*distance,dy/norm*distance,0];
}
export function validateDataset(manifest: AssetManifest, labels: LabelMap, benchmark: Benchmark): Dataset {
  if (manifest.schema_version !== 1 || [manifest.coordinate_system,labels.coordinate_system,benchmark.coordinate_system].some(x=>x!=='RAS+_mm')) throw new Error('资源未声明 RAS+ 毫米坐标。');
  const reference=benchmark.kind==='segmentation_reference';
  if((manifest.kind==='segmentation_reference')!==reference)throw new Error('病例类型声明不一致。');
  if (!Array.isArray(labels.structures) || !labels.structures.length || manifest.structures !== labels.structures.length || !(reference?benchmark.active_stage==='Reference Segmentation'&&benchmark.stages['Reference Segmentation']:STAGES.every(n=>benchmark.stages[n]))) throw new Error('结构或病例评测数据不完整。');
  const ids = new Set<string>(), values = new Set<number>();
  for (const s of labels.structures) {
    if (!s || ids.has(s.id) || values.has(s.label) || ![0,1,2,3].includes(s.layer) || !Number.isInteger(s.label) || s.label<1 || !s.name_en || !s.name_zh) throw new Error('结构标签重复或无效。');
    ids.add(s.id); values.add(s.label);
  }
  if (!Number.isFinite(manifest.voxel_volume_mm3) || manifest.voxel_volume_mm3<=0 || !Object.values(benchmark.integrity_acceptance ?? benchmark.acceptance).every(Boolean)) throw new Error('病例未通过后端校验。');
  return { manifest, labels, benchmark };
}
export function labelColormap(structures: Structure[]) {
  const rgb = (hex: string) => [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16));
  const colors = [[0,0,0],...structures.map(s=>rgb(LAYERS[s.layer].color))];
  return { I: [0,...structures.map(s=>s.label)], R: colors.map(c=>c[0]), G: colors.map(c=>c[1]), B: colors.map(c=>c[2]),
    A: [0,...structures.map(()=>255)], labels: ['Background',...structures.map(s=>s.name_zh)] };
}

export type SynthesisMode = 'tps' | 'weak' | 'full';
export type DatasetRegistry = {default:string;datasets:{id:string;title:string;base:string;synthetic:boolean;kind?:'segmentation_reference';source_case_id?:string;description?:string;preview?:string;defaultMode?:SynthesisMode;modes?:{id:SynthesisMode;title:string;base:string;package:string}[]}[]};
export const activeStage = (dataset:Dataset) => dataset.benchmark.stages[dataset.benchmark.active_stage ?? 'Stage 2 (Ours)'];
