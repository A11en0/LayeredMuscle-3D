import { BarChart3, ChevronDown, Download, FlaskConical, ShieldCheck, X } from 'lucide-react';
import { useState } from 'react';
import { activeStage, asset, Dataset, MetricStage } from './model';
export default function BenchmarkCard({dataset,open,onToggle}:{dataset:Dataset;open:boolean;onToggle:()=>void}) {
  const [details,setDetails]=useState(false),comparison=dataset.benchmark.synthesis_comparison;
  if(dataset.benchmark.kind==='segmentation_reference')return <ReferenceCard dataset={dataset} open={open} onToggle={onToggle}/>;
  const columns:{label:string;mode:string;stage:MetricStage}[]=comparison?[
    {label:'Before',mode:'before',stage:dataset.benchmark.stages['Before (Unregistered)']},
    ...(['tps','weak','full'] as const).map(mode=>({label:{tps:'Local TPS',weak:'Weakly-Sup',full:'Fully-Sup'}[mode],mode,stage:comparison[mode].stage})),
  ]:[{label:'Before',mode:'before',stage:dataset.benchmark.stages['Before (Unregistered)']},{label:'TPS',mode:'tps',stage:dataset.benchmark.stages['Stage 1 (TPS)']},{label:'Ours',mode:'weak',stage:dataset.benchmark.stages['Stage 2 (Ours)']}];
  const final=activeStage(dataset),mode=dataset.manifest.synthesis_mode??'weak';
  const rows:[string,(stage:MetricStage)=>number|string|null,string][]=[
    ['骨骼 DSC',s=>s.summary.bones.dice,''],['肌群 DSC',s=>s.summary.observed_muscles.dice,''],
    ['骨骼 HD95',s=>s.summary.bones.hd95_mm,'mm'],['肌群 HD95',s=>s.summary.observed_muscles.hd95_mm,'mm'],
    ['候选锚点 RMSE',s=>s.summary.muscles_geometry.max_anchor_rmse_mm,'mm'],
    ['肌腹穿透率',s=>s.attachment_zones.belly_any_penetration_ratio===null?null:s.attachment_zones.belly_any_penetration_ratio*100,'%'],
    ['F / UV 同构',s=>Object.values(s.structures).every(r=>(r as typeof r&{topology_exact?:boolean}).topology_exact)?'100%':'未验证',''],
  ];
  if(!open)return <button className="benchmark-reopen glass-panel" onClick={onToggle} aria-label="打开基准面板"><BarChart3 size={16}/>Research Inspector</button>;
  const display=(value:number|string|null,unit:string)=>typeof value==='number'?value.toFixed(unit==='%'?2:3):value??'—';
  return <section className="benchmark-card research-inspector glass-panel" aria-label="论文基准定量看板">
    <div className="floating-panel-heading"><div className="panel-icon"><BarChart3 size={16}/></div><div><strong>Research Inspector</strong><small>PAIRED SYNTHESIS · {(dataset.manifest.source_case_id??dataset.manifest.case_id).toUpperCase()} · n = {dataset.benchmark.subjects??1}</small></div><button className="icon-button" aria-label="收起基准面板" onClick={onToggle}><X size={15}/></button></div>
    <div className="metric-key-values"><div><ShieldCheck size={14}/><span>当前肌腹穿透<b data-testid="belly-metric">{final.attachment_zones.belly_any_penetration_ratio===null?'—':(final.attachment_zones.belly_any_penetration_ratio*100).toFixed(1)}<small>%</small></b></span></div><div><FlaskConical size={14}/><span>当前候选锚点误差<b data-testid="anchor-metric">{final.summary.muscles_geometry.max_anchor_rmse_mm?.toFixed(3)??'—'}<small>mm</small></b></span></div></div>
    {dataset.benchmark.bone_precision&&!dataset.benchmark.bone_precision.all_bones_target_met&&<p className="quality-note">宏平均达标；单骨最低 DSC {Math.min(...Object.values(dataset.benchmark.bone_precision.per_structure_dsc)).toFixed(3)}，仍低于 0.88。</p>}
    <table><caption className="sr-only">Before、TPS、弱监督和全监督合成的实测对比</caption><thead><tr><th>实测指标</th>{columns.map(c=><th key={c.mode} className={mode===c.mode?'ours':''}>{c.label}</th>)}</tr></thead><tbody>{rows.map(([name,get,unit])=><tr key={name}><th>{name}<small>{unit}</small></th>{columns.map(c=><td key={c.mode} className={mode===c.mode?'ours':''}>{display(get(c.stage),unit)}</td>)}</tr>)}</tbody></table>
    {comparison&&<div className="heldout-comparison"><span>HELD-OUT IN WEAK MODE</span><div>{[['gluteus_medius','臀中肌'],['gluteus_minimus','臀小肌']].map(([id,name])=><p key={id}><b>{name} DSC</b><span>TPS {comparison.tps.groups[id].dice.toFixed(3)}</span><span>Weak {comparison.weak.groups[id].dice.toFixed(3)}</span><span>Full {comparison.full.groups[id].dice.toFixed(3)}</span></p>)}</div></div>}
    <div className="synthesis-download"><Download size={15}/><div><strong>合成数据包 · {mode.toUpperCase()}</strong><small>GLB + NIfTI + 标签表 + 指标</small></div>{dataset.manifest.package_url?<a aria-label="下载合成数据包" href={dataset.manifest.package_url} download>Download ZIP</a>:<a href={asset('benchmark_metrics.json',dataset)} target="_blank" rel="noreferrer">JSON</a>}</div>
    <div className="benchmark-disclosure"><button onClick={()=>setDetails(!details)} aria-expanded={details}>验证范围与数据来源<ChevronDown size={13}/></button><a href={asset('benchmark_metrics.json',dataset)} target="_blank" rel="noreferrer">原始指标</a></div>
    {details&&<div className="benchmark-notes">{dataset.benchmark.bone_precision&&!dataset.benchmark.bone_precision.all_bones_target_met&&<p className="quality-note">骨骼宏平均超过 0.88，但存在单骨未达此值；最低 DSC {Math.min(...Object.values(dataset.benchmark.bone_precision.per_structure_dsc)).toFixed(3)}。逐骨结果见原始 JSON。</p>}<p>单个参考–目标病例对；结构与左右侧不是独立患者样本。骨骼拟合直接使用目标骨标签；弱监督不读取臀中肌、臀小肌目标表面。</p><p>起止点是骨接近几何候选，RMSE 不是人工解剖标注精度。UV 肌腱着色为示意；源影像截断与模板备用表面仍有限制。</p>{dataset.manifest.synthetic&&<p>附着/过渡区仍有 {Object.values(final.attachment_zones.structures).reduce((sum,r)=>sum+r.attachment_zone_penetrating_vertices,0)} 个骨肌穿透顶点。</p>}<p>雅可比来自位移延拓模型估计，不是组织体积注射性的唯一证明。</p>{dataset.benchmark.surface_pair_audit&&<p>当前肌腹面片接触 {dataset.benchmark.surface_pair_audit.protected_belly_triangle_contacts} 对；附着/过渡区 {dataset.benchmark.surface_pair_audit.attachment_transition_triangle_contacts} 对，单列保留，不等同于真实肌腱植入。</p>}{dataset.benchmark.quality_targets&&Object.entries(dataset.benchmark.quality_targets).filter(([,v])=>!v).map(([name])=><p className="quality-note" key={name}>未满足的质量目标：{name}</p>)}</div>}
  </section>;
}

function ReferenceCard({dataset,open,onToggle}:{dataset:Dataset;open:boolean;onToggle:()=>void}){
 const benchmark=dataset.benchmark,provenance=benchmark.source_provenance;
 if(!open)return <button className="benchmark-reopen glass-panel" onClick={onToggle} aria-label="打开基准面板"><BarChart3 size={16}/>Reference Inspector</button>;
 return <section className="benchmark-card reference-inspector glass-panel" aria-label="真实分割参考信息">
  <div className="floating-panel-heading"><div className="panel-icon"><ShieldCheck size={16}/></div><div><strong>Reference Inspector</strong><small>REAL CT · DATASET SEGMENTATION</small></div><button className="icon-button" aria-label="收起基准面板" onClick={onToggle}><X size={15}/></button></div>
  <div className="reference-details"><span className="reference-tag">真实分割参考 · {dataset.manifest.source_case_id}</span><h3>观察另一位真实个体。</h3><p>展示该病例的 CT、原始分割标签及其表面网格。可以剥离三层臀肌、独显骨骼，并在影像中定位结构。</p>
  <dl><div><dt>结构数量</dt><dd>{dataset.labels.structures.length} 个</dd></div><div><dt>CT 原始网格</dt><dd>{benchmark.ct_shape.join(' × ')}</dd></div><div><dt>骨盆 RAS 宽度</dt><dd>{benchmark.clinical_validation?.pelvis_width_ras_mm.toFixed(1)} mm</dd></div><div><dt>坐标系统</dt><dd>RAS+ · mm</dd></div></dl>
  {Object.values(benchmark.clinical_validation?.touches_fov??{}).some(Boolean)&&<p className="quality-note">部分结构延伸至扫描边界，3D 表面包含为浏览生成的截断封口。</p>}
  <p className="reference-scope">此病例尚未运行跨个体配准，不提供合成 DSC、锚点误差或零穿透结论。已有算法消融请切换 s0001 / s0004 / s0006 配准病例。</p>
  {provenance&&<p className="reference-attribution">{provenance.attribution}<br/>{provenance.license} · <a href={provenance.source_url} target="_blank" rel="noreferrer">数据来源</a></p>}</div>
  <div className="synthesis-download"><Download size={15}/><div><strong>真实参考数据包</strong><small>GLB + 原始标签 + 来源记录</small></div><a aria-label="下载参考数据包" href={dataset.manifest.package_url} download>Download ZIP</a></div>
 </section>;
}
