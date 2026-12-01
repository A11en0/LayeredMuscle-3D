import { Component, lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, ArrowUpRight, BarChart3, Bone, Box, ChevronDown, Crosshair, Focus, Info, Layers, Menu, Move3D, RotateCcw, Scan, Search, Slice, X, Eye, EyeOff, Maximize, Target, Microscope, Stethoscope, LayoutGrid } from 'lucide-react';
import AnatomyScene, { FocusRequest, MeshInfo, SceneInfo } from './AnatomyScene';
import BenchmarkCard from './BenchmarkCard';
import { asset, axisIndex, AssetManifest, Benchmark, Dataset, DatasetRegistry, SynthesisMode, LabelMap, LAYERS, layerOpacity, SliceAxis, validateDataset, Vec3, ViewPreset } from './model';
import './style.css';
const MPRPanel=lazy(()=>import('./MPRPanel'));

class ViewBoundary extends Component<{children:ReactNode},{error:string}> {
  state={error:''};static getDerivedStateFromError(error:Error){return{error:error.message};}
  render(){return this.state.error?<div className="view-error" role="alert"><Info size={24}/><strong>三维视图加载失败</strong><p>{this.state.error}</p><button onClick={()=>location.reload()}>重新加载</button></div>:this.props.children;}
}

function App() {
  const [dataset,setDataset]=useState<Dataset|null>(null),[error,setError]=useState('');
  const [registry,setRegistry]=useState<DatasetRegistry|null>(null),[datasetId,setDatasetId]=useState(''),[synthesisMode,setSynthesisMode]=useState<SynthesisMode>('weak');
  const [caseLibraryOpen,setCaseLibraryOpen]=useState(false);
  const [research,setResearch]=useState(false),[clipConsoleOpen,setClipConsoleOpen]=useState(false);
  const [depth,setDepth]=useState(3),[exploded,setExploded]=useState(false),[explosion,setExplosion]=useState(18);
  const [hidden,setHidden]=useState(new Set<string>()),[xray,setXray]=useState(new Set<string>());
  const [query,setQuery]=useState(''),[collapsed,setCollapsed]=useState(new Set([0]));
  const [selected,setSelected]=useState('gluteus_maximus_left'),[sceneInfo,setSceneInfo]=useState<SceneInfo|null>(null);
  const [point,setPoint]=useState<Vec3>([0,0,0]),[pin,setPin]=useState<{id:string;nativePoint:Vec3}|null>(null);
  const [focus,setFocus]=useState<FocusRequest>(null),[preset,setPreset]=useState<ViewPreset>('oblique'),[reset,setReset]=useState(0);
  const [clipAxes,setClipAxes]=useState<Record<SliceAxis,boolean>>({axial:false,coronal:false,sagittal:false}),[clipAxis,setClipAxis]=useState<SliceAxis>('axial'),[flipClip,setFlipClip]=useState(false);
  const clipping=Object.values(clipAxes).some(Boolean);
  const setClipping=(next:boolean|((value:boolean)=>boolean))=>{const enabled=typeof next==='function'?next(clipping):next;setClipAxes({axial:false,coronal:false,sagittal:false,...(enabled?{[clipAxis]:true}:{})});};
  const [benchOpen,setBenchOpen]=useState(()=>!window.matchMedia('(max-width: 900px)').matches),[mobileMenu,setMobileMenu]=useState(false);
  const [helpOpen,setHelpOpen]=useState(false);
  const previousDataset=useRef(''),retainedView=useRef<{point:Vec3;selected:string}|null>(null),cameraMemory=useRef<{position:Vec3;target:Vec3}|null>(null);
  const onCameraState=useCallback((value:{position:Vec3;target:Vec3})=>{cameraMemory.current=value;const view=document.querySelector('[data-testid="anatomy-viewport"]');view?.setAttribute('data-camera-position',value.position.join(','));view?.setAttribute('data-camera-target',value.target.join(','));},[]);
  useEffect(()=>{
    const controller=new AbortController();
    fetch('/assets/datasets.json',{signal:controller.signal,cache:'no-store'}).then(async response=>{
      if(!response.ok)throw new Error('数据集清单缺失，请运行资源同步脚本。');
      const value=await response.json();if(!value.datasets?.length)throw new Error('没有可加载的数据集。');
      setRegistry(value);setDatasetId(value.default);setSynthesisMode(value.datasets.find((d:{id:string})=>d.id===value.default)?.defaultMode??'weak');
    }).catch(e=>{if(!controller.signal.aborted)setError(String(e));});
    return()=>controller.abort();
  },[]);
  useEffect(()=>{
    const selectedDataset=registry?.datasets.find(d=>d.id===datasetId);if(!selectedDataset)return;
    const modeEntry=selectedDataset.modes?.find(m=>m.id===synthesisMode);
    const assetBase=modeEntry?.base??selectedDataset.base;
    const changed=previousDataset.current!==datasetId;
    retainedView.current=changed?null:{point:[...point],selected};previousDataset.current=datasetId;
    const controller=new AbortController();setDataset(null);setSceneInfo(null);setError('');setFocus(null);setPin(null);
    if(changed){setHidden(new Set());setXray(new Set());setDepth(3);setExploded(false);setClipping(false);setQuery('');setReset(r=>r+1);cameraMemory.current=null;}
    const get=async(name:string)=>{const response=await fetch(`${assetBase}/${name}`,{signal:controller.signal,cache:'no-store'});if(!response.ok)throw new Error(`${name}: HTTP ${response.status}`);return response.json();};
    Promise.all([get('asset_manifest.json'),get('label_map.json'),get('benchmark_metrics.json')])
      .then(([manifest,labels,benchmark])=>setDataset(validateDataset(manifest as AssetManifest,labels as LabelMap,benchmark as Benchmark)))
      .catch(e=>{if(!controller.signal.aborted)setError(String(e));});
    return()=>controller.abort();
  },[registry,datasetId,synthesisMode]);
  const onReady=useCallback((info:SceneInfo)=>setSceneInfo(info),[]);
  const onLocation=useCallback((next:Vec3)=>setPoint(previous=>previous.every((v,i)=>Math.abs(v-next[i])<1e-4)?previous:[...next]),[]);
  useEffect(()=>{
    if(!sceneInfo)return;
    const part=sceneInfo.parts.find(p=>p.structure.id===(retainedView.current?.selected??'gluteus_maximus_left'))??sceneInfo.parts[0];
    setPoint(retainedView.current?.point??[...part.center]);setSelected(part.structure.id);setPin({id:part.structure.id,nativePoint:[...part.surfacePoint]});
  },[sceneInfo]);
  const select=useCallback((part:MeshInfo,surface?:Vec3)=>{
    setSelected(part.structure.id);setPoint([...part.center]);setPin({id:part.structure.id,nativePoint:surface??part.surfacePoint});
    setHidden(prev=>{const next=new Set(prev);next.delete(part.structure.id);return next;});
    setDepth(d=>Math.max(d,part.structure.layer));setFocus(prev=>({id:part.structure.id,sequence:(prev?.sequence??0)+1}));
  },[]);
  const toggle=(setter:typeof setHidden,id:string)=>setter(prev=>{const next=new Set(prev);next.has(id)?next.delete(id):next.add(id);return next;});
  const resetView=()=>{setReset(r=>r+1);setDepth(3);setHidden(new Set());setXray(new Set());setExploded(false);setClipping(false);setFocus(null);setPreset('oblique');
    const part=sceneInfo?.parts.find(p=>p.structure.id==='gluteus_maximus_left');if(part){setPoint([...part.center]);setSelected(part.structure.id);setPin({id:part.structure.id,nativePoint:part.surfacePoint});}};
  const visible=dataset?.labels.structures.filter(s=>!hidden.has(s.id)&&layerOpacity(s.layer,depth)>.005)??[];
  const chosen=dataset?.labels.structures.find(s=>s.id===selected);
  const currentEntry=registry?.datasets.find(d=>d.id===datasetId);
  const modeOptions=currentEntry?.modes;
  const requestedBase=modeOptions?.find(m=>m.id===synthesisMode)?.base??currentEntry?.base;
  const currentAssetsReady=!!sceneInfo&&dataset?.manifest.asset_base===requestedBase;
  const isReference=dataset?.benchmark.kind==='segmentation_reference';
  const chooseDataset=(id:string)=>{setDatasetId(id);setSynthesisMode(registry?.datasets.find(d=>d.id===id)?.defaultMode??'weak');setCaseLibraryOpen(false);};
  useEffect(()=>{if(!caseLibraryOpen)return;const close=(event:KeyboardEvent)=>{if(event.key==='Escape')setCaseLibraryOpen(false);};document.addEventListener('keydown',close);return()=>document.removeEventListener('keydown',close);},[caseLibraryOpen]);
  const restoreStructures=()=>{setHidden(new Set());setXray(new Set());setDepth(3);};
  const selectionAction=(action:string)=>{
    const part=sceneInfo?.parts.find(p=>p.structure.id===selected);if(!part)return;
    if(action==='isolate'){setHidden(new Set(dataset!.labels.structures.filter(s=>s.id!==selected).map(s=>s.id)));setDepth(3);}
    if(action==='fade')toggle(setXray,selected);
    if(action==='hide')setHidden(prev=>new Set([...prev,selected]));
    if(action==='focus')select(part);
    if(action==='reset')restoreStructures();
  };
  const region=depth<=.005?'仅骨骼':depth<=1?'深层剥离':depth<=2?'中层剥离':'浅层剥离';
  const matching=dataset?.labels.structures.filter(s=>`${s.name_zh} ${s.name_en} ${s.id}`.toLowerCase().includes(query.toLowerCase()))??[];
  return <div className={`anatomy-app bg-slate-950 text-slate-100 ${research?'research-mode':'studio-mode'}`} data-view-mode={research?'research':'studio'}>
    <header className="app-header">
      <a className="brand" href="/" aria-label="LayeredMuscle 首页"><span className="brand-symbol"><Layers size={22} strokeWidth={1.5}/></span><span>LayeredMuscle<span className="brand-3d">3D</span><small>INTERACTIVE ANATOMY WORKSPACE</small></span></a>
      <label className="dataset-selector"><span>DATASET</span><select aria-label="数据集选择" value={datasetId} onChange={e=>chooseDataset(e.target.value)}>{registry?.datasets.map(d=><option key={d.id} value={d.id}>{d.title}</option>)}</select></label>
      {modeOptions&&<label className="synthesis-selector"><span>SYNTHESIS</span><select aria-label="合成模式选择" value={synthesisMode} onChange={e=>setSynthesisMode(e.target.value as SynthesisMode)}>{modeOptions.map(m=><option key={m.id} value={m.id}>{m.title}</option>)}</select></label>}
      <nav className="view-mode-switch" aria-label="工作台视图模式"><button aria-label="Clinical Studio" aria-pressed={!research} className={!research?'active':''} onClick={()=>setResearch(false)}><Stethoscope size={14}/>Clinical Studio</button><button aria-label="Research Inspector" aria-pressed={research} className={research?'active':''} onClick={()=>{setResearch(true);setBenchOpen(true);}}><Microscope size={14}/>Research Inspector</button></nav>
      <div className="header-right"><button className="case-library-trigger" aria-label="浏览案例库" onClick={()=>setCaseLibraryOpen(true)}><LayoutGrid size={15}/><span>案例库</span><b>{registry?.datasets.length??0}</b></button><span className="synthetic-badge"><span className="small-dot"/>{dataset?.manifest.synthetic===false?'真实临床 CT':'合成病例'}</span><span className="case-chip">{dataset?.manifest.case_id.toUpperCase()??'…'}</span><button className="icon-button help-button" aria-label="查看使用说明" onClick={()=>setHelpOpen(v=>!v)}><Info size={17}/></button><button className="icon-button mobile-menu" aria-label="打开分层控制" onClick={()=>setMobileMenu(v=>!v)}><Menu size={20}/></button></div>
    </header>
    <div className="workbench">
      <aside className={`controls-panel ${mobileMenu?'mobile-open':''}`} aria-label="肌肉分层控制台">
        <div className="controls-scroll">
          <div className="sidebar-heading"><span className="eyebrow">DISSECTION CONTROLS</span><button className="icon-button close-sidebar" onClick={()=>setMobileMenu(false)} aria-label="关闭分层控制"><X size={17}/></button></div>
          <h1>逐层，理解结构。</h1><p className="sidebar-intro">从表层肌腹到骨骼附着，探索患者空间中的解剖关系。</p>
          <div className="case-summary"><span className="case-icon"><Scan size={18}/></span><div><strong>腹盆部解剖样本<small>{dataset?.manifest.synthetic===false?`${dataset.manifest.source_case_id??dataset.manifest.case_id} · ${isReference?'真实分割参考':'real clinical CT'}`:'s0001 · synthetic geometry'}</small></strong></div><span className="case-check"><span className="small-dot"/>已校准</span></div>
          <section className="depth-section" aria-labelledby="depth-heading">
            <div className="section-heading"><h2 id="depth-heading"><Layers size={14}/>连续分层剥离</h2><span className="micro-label">{region}</span></div>
            <div className="depth-value"><output data-testid="depth-value">{depth.toFixed(2)}</output><span>/ 3.00</span><span className="depth-state">{depth.toFixed(2)==='0.00'?'BONES ONLY':depth>=2?'SUPERFICIAL → DEEP':'DEEP → BONES'}</span></div>
            <input className="depth-slider" aria-label="连续分层剥离" type="range" min={0} max={3} step={.01} value={depth} onChange={e=>setDepth(Number(e.target.value))}/>
            <div className="depth-ticks"><button onClick={()=>setDepth(0)}>0 骨骼</button><button onClick={()=>setDepth(1)}>1 深层</button><button onClick={()=>setDepth(2)}>2 中层</button><button onClick={()=>setDepth(3)}>3 浅层</button></div>
            <div className="explode-control"><label><input aria-label="解剖爆炸展开" type="checkbox" checked={exploded} onChange={e=>setExploded(e.target.checked)}/><Move3D size={14}/>解剖爆炸展开</label><output>{exploded?explosion:0} <small>mm</small></output></div>
            <input className="small-slider" aria-label="爆炸展开距离" type="range" min={0} max={25} step={1} disabled={!exploded} value={explosion} onChange={e=>setExplosion(Number(e.target.value))}/>
            {exploded&&<p className="display-note">仅显示位置展开；影像与测量保持原始 RAS+ 坐标。</p>}
          </section>
          <section className="clipping-console" aria-label="三轴剖切控制"><div className="section-heading"><h2><button className="clip-console-toggle" aria-label="展开三轴剖切" aria-expanded={clipConsoleOpen} onClick={()=>setClipConsoleOpen(v=>!v)}><Slice size={14}/>三轴剖切<ChevronDown size={12}/></button></h2><button className="text-button" onClick={()=>setClipping(false)}>关闭全部</button></div>{clipConsoleOpen&&([['axial','Axial · Z'],['coronal','Coronal · Y'],['sagittal','Sagittal · X']] as [SliceAxis,string][]).map(([axis,name])=>{const i=axisIndex(axis);return <div className="clip-axis-row" key={axis}><label><input type="checkbox" aria-label={`启用 ${name} 剖切`} checked={clipAxes[axis]} onChange={e=>{setClipAxis(axis);setClipAxes(prev=>({...prev,[axis]:e.target.checked}));}}/>{name}</label><output>{point[i].toFixed(1)} <small>mm</small></output><input aria-label={`${name} 剖切位置`} type="range" step={.1} min={sceneInfo?.bounds.min.getComponent(i)??-1} max={sceneInfo?.bounds.max.getComponent(i)??1} value={point[i]} disabled={!sceneInfo} onChange={e=>{const next:Vec3=[...point];next[i]=Number(e.target.value);setClipAxis(axis);setClipAxes(prev=>({...prev,[axis]:true}));onLocation(next);}}/></div>;})}</section>
          <section className="structures-section" aria-labelledby="structures-heading">
            <div className="section-heading"><h2 id="structures-heading">解剖结构树</h2><span>{visible.length}/{dataset?.labels.structures.length??0} 可见</span><button className="text-button" onClick={()=>{setHidden(new Set());setDepth(3);}}>全部显示</button></div>
            <div className="search-box"><Search size={14}/><input aria-label="搜索解剖结构" placeholder="搜索中文 / English…" value={query} onChange={e=>setQuery(e.target.value)}/>{query&&<button aria-label="清空搜索" onClick={()=>setQuery('')}><X size={12}/></button>}</div>
            <div className="structure-groups">{LAYERS.map((layer,index)=>{
              const structures=matching.filter(s=>s.layer===index);if(!structures.length)return null;
              const closed=collapsed.has(index)&&!query;
              return <section className="structure-group" key={index} data-layer={index} data-opacity={layerOpacity(index,depth).toFixed(2)}>
                <button className="group-heading" aria-expanded={!closed} onClick={()=>setCollapsed(prev=>{const next=new Set(prev);next.has(index)?next.delete(index):next.add(index);return next;})}>
                  <span className="layer-swatch" style={{background:layer.color}}/>{index===0?<Bone size={13}/>:<Activity size={13}/>}<span>{layer.title}<small>{layer.en}</small></span><span className="group-count">{structures.length}</span><ChevronDown size={13} className={closed?'closed':''}/>
                </button>
                {!closed&&<div className="structure-rows">{structures.map(s=><div className={`structure-row ${selected===s.id?'selected':''} ${hidden.has(s.id)?'is-hidden':''}`} key={s.id} data-structure={s.id}>
                  <input type="checkbox" aria-label={`显示 ${s.name_zh}`} checked={!hidden.has(s.id)} onChange={()=>toggle(setHidden,s.id)}/>
                  <button className="structure-focus" aria-label={`聚焦 ${s.name_zh}`} onClick={()=>{const part=sceneInfo?.parts.find(p=>p.structure.id===s.id);if(part)select(part);setMobileMenu(false);}}><span>{s.name_zh}</span><small>{s.name_en}</small></button>
                  <button className={`xray-button ${xray.has(s.id)?'active':''}`} title="独立 X-Ray 半透明" aria-label={`X-Ray ${s.name_zh}`} aria-pressed={xray.has(s.id)} onClick={()=>toggle(setXray,s.id)}><Scan size={14}/></button>
                </div>)}</div>}
              </section>;
            })}</div>
            {dataset&&!matching.length&&<div className="search-empty">未找到匹配结构</div>}
          </section>
          <section className="sidebar-validation"><div><span className="validation-symbol"><Crosshair size={16}/></span><span>统一物理空间<b>RAS+ · Z-up · millimeters</b></span></div><p>{dataset?.labels.structures.length??0} 个结构 · 三层肌群<br/>位置、标签与基准报告来自同一数据版本。</p></section>
        </div>
        <div className="sidebar-footer"><span className="small-dot"/>RESEARCH EDITION<span>{dataset?.manifest.synthetic===false?'PHASE 08':'PHASE 04'}</span></div>
      </aside>
      <main className="scene-workspace" aria-label="三维肌肉解剖工作区">
        <div className="viewport-heading"><div><span className="eyebrow">{isReference?'PATIENT SEGMENTATION REFERENCE':'REGISTERED PATIENT ANATOMY'}</span><h2>三维分层解剖台<span>01</span></h2><p>{visible.filter(s=>s.layer>0).length} 块肌肉 / {visible.filter(s=>s.layer===0).length} 个骨骼结构</p></div><span className="viewport-space"><span className="small-dot"/>RAS+ WORLD / mm</span></div>
        {!dataset&&!error&&<div className="full-loading"><span className="loading-spinner"/><strong>正在载入同源解剖资产</strong><p>分层网格、CT 影像与实测指标</p></div>}
        {error&&<div className="view-error" role="alert"><Info size={24}/><strong>数据加载失败</strong><p>{error}</p><small>请先运行后端生成流程，再重新启动前端。</small><button onClick={()=>location.reload()}>重新载入</button></div>}
        {dataset&&<>
          <ViewBoundary><Suspense fallback={<div className="full-loading"><span className="loading-spinner"/>加载分层 GLB…</div>}><AnatomyScene dataset={dataset} depth={depth} hidden={hidden} xray={xray} exploded={exploded} explosion={explosion} selected={selected} pin={pin} point={point} clipping={clipping} clipAxis={clipAxis} clipAxes={clipAxes} flipClip={flipClip} preset={preset} reset={reset} focus={focus} onReady={onReady} onSelect={select} cameraState={cameraMemory.current} restoreCamera={!!retainedView.current} onCameraState={onCameraState}/></Suspense></ViewBoundary>
          <div className="viewport-toolbar glass-panel" role="group" aria-label="三维视图工具">
            <select aria-label="相机视角" value={preset} onChange={e=>{setFocus(null);setPreset(e.target.value as ViewPreset);}}><option value="oblique">后侧斜视</option><option value="posterior">后视 Posterior</option><option value="anterior">前视 Anterior</option><option value="left">左视 Left</option><option value="right">右视 Right</option><option value="superior">上视 Superior</option></select>
            <span className="toolbar-divider"/><button onClick={resetView} title="重置相机与剥离状态" aria-label="重置视图"><RotateCcw size={16}/></button>
            <button className={clipping?'active':''} onClick={()=>setClipping(v=>!v)} aria-label="同步三维裁剪" aria-pressed={clipping} title="MPR 同步裁剪"><Slice size={16}/><span>裁剪</span></button>
            {clipping&&<><select aria-label="裁剪平面方向" value={clipAxis} onChange={e=>{setClipAxis(e.target.value as SliceAxis);setClipAxes({axial:false,coronal:false,sagittal:false,[e.target.value]:true});}}><option value="axial">轴位 S</option><option value="coronal">冠状 A</option><option value="sagittal">矢状 R</option></select><button aria-label="反向裁剪" onClick={()=>setFlipClip(v=>!v)}><RotateCcw size={13}/></button></>}
          </div>
          <div className="camera-preset-buttons glass-panel" aria-label="一键相机视角">{([['anterior','Anterior'],['posterior','Posterior'],['left','Left'],['right','Right'],['superior','Superior']] as [ViewPreset,string][]).map(([view,name])=><button key={view} aria-label={`视角 ${name}`} aria-pressed={preset===view} onClick={()=>{setFocus(null);setPreset(view);}}>{name}<small>{{anterior:'前',posterior:'后',left:'左',right:'右',superior:'上'}[view as 'anterior']}</small></button>)}</div>
          {research&&<BenchmarkCard dataset={dataset} open={benchOpen} onToggle={()=>setBenchOpen(v=>!v)}/>}
          {!research&&<div className="studio-context glass-panel"><span className="eyebrow">CLINICAL STUDIO</span><strong>每一层，都在同一空间。</strong><p>选择结构开始探索，拖动剥离滑块逐层解剖。</p><span><span className="small-dot"/>{dataset.manifest.synthetic?'Synthetic Validation':isReference?'真实分割参考 · '+dataset.manifest.source_case_id:({weak:'Weakly-Supervised Synthesis',full:'Fully-Supervised Synthesis',tps:'Local TPS Baseline'}[synthesisMode])}</span></div>}
          <Suspense fallback={<div className="mpr-panel glass-panel canvas-loading">载入影像引擎…</div>}><MPRPanel dataset={dataset} point={point} onLocation={onLocation} depth={depth} hidden={hidden} xray={xray}/></Suspense>
          <div className="scene-legend"><span className="legend-dash"/>纤维 / 肌腱为程序化材质示意<span>拖动旋转 · 滚轮缩放</span></div>
          {chosen&&<div className="selection-strip selection-action-bar glass-panel" aria-label="结构悬浮操作栏" data-testid="selected-structure" data-id={chosen.id}><Focus size={15}/><span><small>SELECTED STRUCTURE</small><b>{chosen.name_zh}</b></span><div className="selection-actions"><button aria-label="Isolate 当前结构" onClick={()=>selectionAction('isolate')} title="独显"><Target size={14}/><span>Isolate</span></button><button aria-label="Fade 当前结构" aria-pressed={xray.has(selected)} onClick={()=>selectionAction('fade')} title="25% 半透明"><Eye size={14}/><span>Fade</span></button><button aria-label="Hide 当前结构" onClick={()=>selectionAction('hide')} title="隐藏"><EyeOff size={14}/><span>Hide</span></button><button aria-label="再次聚焦当前结构" onClick={()=>selectionAction('focus')} title="聚焦"><Maximize size={14}/><span>Focus</span></button><button aria-label="Reset 恢复全部结构" onClick={()=>selectionAction('reset')} title="恢复全部"><RotateCcw size={14}/><span>Reset</span></button></div></div>}
          <div className="coordinate-strip"><span className="coordinate-label"><span className="small-dot"/>联动定位</span><output aria-label="RAS 十字准星坐标" data-ras={point.join(',')}>{['R','A','S'].map((n,i)=><span key={n}>{n}<b>{point[i].toFixed(2)}</b><small>mm</small></span>)}</output><span className="coordinate-trailing">原始患者空间<small>NATIVE AFFINE PRESERVED</small></span></div>
        </>}
        <div className="data-state" role="status" data-testid="dataset-status" data-ready={currentAssetsReady} data-dataset={datasetId} data-synthesis-mode={synthesisMode}>{currentAssetsReady&&sceneInfo?<><span className="small-dot"/>{sceneInfo.parts.length} / {dataset?.labels.structures.length} 结构已载入 · 坐标已关联</>:null}</div>
      </main>
    </div>
    {caseLibraryOpen&&<div className="case-library-backdrop" onClick={()=>setCaseLibraryOpen(false)}><section className="case-library glass-panel" role="dialog" aria-modal="true" aria-labelledby="case-library-title" onClick={e=>e.stopPropagation()} onKeyDown={e=>{if(e.key!=='Tab')return;const buttons=e.currentTarget.querySelectorAll<HTMLButtonElement>('button');const first=buttons[0],last=buttons[buttons.length-1];if(e.shiftKey&&document.activeElement===first){e.preventDefault();last?.focus();}else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first?.focus();}}}>
      <div className="case-library-heading"><div><span className="eyebrow">CASE LIBRARY · {registry?.datasets.length??0} DATASETS</span><h2 id="case-library-title">换一个个体，探索解剖差异。</h2><p>已完成配准的合成实验与真实分割参考，分别标记。</p></div><button autoFocus className="icon-button" aria-label="关闭案例库" onClick={()=>setCaseLibraryOpen(false)}><X size={20}/></button></div>
      <div className="case-library-grid">{registry?.datasets.map(entry=><button key={entry.id} className={`case-card ${entry.id===datasetId?'current':''}`} aria-label={`打开案例 ${entry.id}`} onClick={()=>chooseDataset(entry.id)}>
        <div className={`case-card-preview ${entry.synthetic?'synthetic-preview':''}`}>{entry.preview?<img src={entry.preview} alt={`${entry.source_case_id} 真实 CT 分割轮廓预览`} loading="lazy"/>:<><Layers size={42} strokeWidth={1}/><span>{entry.synthetic?'GEOMETRIC VALIDATION':'CROSS-SUBJECT SYNTHESIS'}</span></>}<span className="case-card-kind">{entry.synthetic?'合成验证':entry.kind==='segmentation_reference'?'真实分割参考':'三模式配准实验'}</span></div>
        <div className="case-card-info"><strong>{entry.source_case_id??(entry.synthetic?'Synthetic Geometry':'s0001 · Clinical Synthesis')}</strong><p>{entry.description??(entry.synthetic?'几何与空间联动验证':'TPS / 弱监督 / 全监督 · s0614 → s0001')}</p><span>{entry.id===datasetId?'当前案例':'打开案例'}<ArrowUpRight size={14}/></span></div>
      </button>)}</div>
      <p className="case-library-footnote">s0001、s0004、s0006 均提供 Phase 8 三模式跨个体配准结果与实测指标；s0614 为图谱源个体原始分割参考。</p>
    </section></div>}
    {helpOpen&&<div className="help-backdrop" onClick={()=>setHelpOpen(false)}><section className="help-dialog glass-panel" role="dialog" aria-modal="true" aria-labelledby="help-title" onClick={e=>e.stopPropagation()}><button className="icon-button" aria-label="关闭使用说明" onClick={()=>setHelpOpen(false)}><X size={17}/></button><span className="eyebrow">ABOUT THIS WORKSPACE</span><h2 id="help-title">从同一物理空间，理解解剖关系。</h2><p>剥离滑块控制 3D 层级透明度；结构树可单独隐藏、透视和聚焦。点击 3D 结构以其原始质心定位影像；点击断层则同步更新三维定位点与裁剪面。</p><p>{dataset?.manifest.synthetic?'当前病例与模板为合成几何。':isReference?'当前为真实 CT 及原始分割的参考浏览案例，未运行跨个体配准。':'当前为真实 CT 的跨个体配准；图谱由独立参考病例分割构建。骨接近锚点是几何候选，不是人工标注起止点。'}肌腱着色是 UV 材质示意，并非组织识别。附着过渡区残余穿透不代表已验证的真实解剖现象；雅可比指标是模型延拓估计。</p><a href={asset('benchmark_metrics.json',dataset)} target="_blank" rel="noreferrer">查看完整实测报告 <ArrowUpRight size={14}/></a></section></div>}
  </div>;
}

createRoot(document.getElementById('root')!).render(<App/>);
