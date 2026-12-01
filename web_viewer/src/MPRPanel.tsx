import { useEffect, useRef, useState } from 'react';
import { Layers, Maximize2, Minimize2, ScanLine } from 'lucide-react';
import { MULTIPLANAR_TYPE, Niivue } from '@niivue/niivue';
import { asset, Dataset, labelColormap, layerOpacity, Vec3 } from './model';

export default function MPRPanel({dataset,point,onLocation,depth,hidden,xray}:{
  dataset:Dataset;point:Vec3;onLocation:(point:Vec3)=>void;depth:number;hidden:Set<string>;xray:Set<string>;
}) {
  const canvas=useRef<HTMLCanvasElement>(null), container=useRef<HTMLDivElement>(null),viewer=useRef<Niivue|null>(null);
  const pointRef=useRef(point);pointRef.current=point;
  const callbackRef=useRef(onLocation);callbackRef.current=onLocation;
  const [loaded,setLoaded]=useState(false),[error,setError]=useState(''),[expanded,setExpanded]=useState(false);
  const [slice,setSlice]=useState(3),[opacity,setOpacity]=useState(.55);
  useEffect(()=>{
    let active=true, ready=false;
    const nv=new Niivue({backColor:[.025,.04,.06,1],crosshairColor:[.4,.9,.8,.85],isOrientCube:false,
      isColorbar:false,show3Dcrosshair:true,multiplanarForceRender:true,multiplanarLayout:MULTIPLANAR_TYPE.GRID});viewer.current=nv;
    setLoaded(false);setError('');
    nv.onLocationChange=(data:unknown)=>{
      const mm=(data as {mm?:ArrayLike<number>}).mm;
      if (!active || !ready || !mm || mm.length<3) return;
      const value=Array.from(mm).slice(0,3) as Vec3;
      canvas.current?.setAttribute('data-crosshair-mm',value.join(','));
      if (value.every(Number.isFinite) && value.some((v,i)=>Math.abs(v-pointRef.current[i])>1e-3)) callbackRef.current(value);
    };
    (async()=>{
      await nv.attachToCanvas(canvas.current!);if(!active)return;
      await nv.loadVolumes([
        {url:asset('ct.nii.gz',dataset),name:`${dataset.manifest.case_id}_ct.nii.gz`,cal_min:-180,cal_max:950},
        {url:asset('s0001_layered_muscles.nii.gz',dataset),name:'s0001_layered_muscles.nii.gz',opacity:.55},
      ]);if(!active)return;
      if(nv.volumes.length!==2)throw new Error('CT 与分割体积未完整加载。');
      nv.volumes[1].setColormapLabel(labelColormap(dataset.labels.structures));
      nv.setSliceMM(true);nv.setSliceType(nv.sliceTypeMultiplanar);
      nv.scene.crosshairPos=nv.mm2frac(pointRef.current,0,true);nv.updateGLVolume();nv.drawScene();canvas.current?.setAttribute('data-crosshair-mm',Array.from(nv.frac2mm(nv.scene.crosshairPos,0,true)).slice(0,3).join(','));canvas.current?.setAttribute('data-segmentation-url',asset('s0001_layered_muscles.nii.gz',dataset));ready=true;setLoaded(true);
    })().catch(e=>{if(active)setError(String(e));});
    const observer=new ResizeObserver(()=>{if(active&&nv.volumes.length)nv.resizeListener();});
    if(container.current)observer.observe(container.current);
    return()=>{active=false;observer.disconnect();viewer.current=null;nv.onLocationChange=()=>{};nv.cleanup();};
  },[dataset]);
  useEffect(()=>{
    const nv=viewer.current;if(!nv||!loaded)return;
    const frac=nv.mm2frac(point,0,true);
    if ([frac[0],frac[1],frac[2]].every(Number.isFinite)){nv.scene.crosshairPos=frac;nv.drawScene();canvas.current?.setAttribute('data-crosshair-mm',Array.from(nv.frac2mm(frac,0,true)).slice(0,3).join(','));}
  },[point,loaded]);
  useEffect(()=>{if(viewer.current&&loaded)viewer.current.setSliceType(slice);},[slice,loaded]);
  useEffect(()=>{if(viewer.current&&loaded)viewer.current.setOpacity(1,opacity);},[opacity,loaded]);
  useEffect(()=>{
    const nv=viewer.current;if(!nv||!loaded)return;
    const frame=requestAnimationFrame(()=>{
      const palette=labelColormap(dataset.labels.structures);
      palette.A=[0,...dataset.labels.structures.map(s=>hidden.has(s.id)?0:Math.round(255*layerOpacity(s.layer,depth)*(xray.has(s.id)?.25:1)))];
      nv.volumes[1].setColormapLabel(palette);nv.updateGLVolume();nv.drawScene();
    });
    return()=>cancelAnimationFrame(frame);
  },[depth,hidden,xray,dataset,loaded]);
  return <section className={`mpr-panel glass-panel ${expanded?'expanded':''}`} aria-label="MPR 医学影像" data-testid="mpr-panel" data-loaded={loaded} data-volumes={loaded?2:0}>
    <div className="floating-panel-heading"><div className="panel-icon"><ScanLine size={15}/></div><div><strong>医学断层对照</strong><small>MULTIPLANAR RECONSTRUCTION</small></div>
      <span className={`connection-indicator ${loaded?'online':''}`}>{loaded?'已联动':'载入中'}</span>
      <button className="icon-button" aria-label={expanded?'收起 MPR':'展开 MPR'} title={expanded?'收起':'展开'} onClick={()=>setExpanded(!expanded)}>{expanded?<Minimize2 size={15}/>:<Maximize2 size={15}/>}</button>
    </div>
    <div className="slice-tabs" role="group" aria-label="MPR 切面布局">
      {[['轴位',0],['冠状位',1],['矢状位',2],['四视图',3]].map(([name,value])=><button key={name} className={slice===value?'active':''} aria-pressed={slice===value} onClick={()=>setSlice(Number(value))}>{name}</button>)}
      <span>RAS+ / mm</span>
    </div>
    <div className="mpr-canvas-wrap" ref={container}>
      <canvas ref={canvas} aria-label="CT 与彩色肌肉分割切片"/>
      {!loaded&&!error&&<div className="canvas-loading"><span className="loading-spinner"/>载入 CT 与分割标签…</div>}
      {error&&<div className="canvas-loading error" role="alert">{error}</div>}
    </div>
    <div className="mpr-bottom"><Layers size={13}/><label htmlFor="seg-opacity">分割叠加</label><input id="seg-opacity" aria-label="分割层透明度" type="range" min={0} max={1} step={.05} value={opacity} onChange={e=>setOpacity(Number(e.target.value))}/><output>{Math.round(opacity*100)}%</output></div>
    <div className="mpr-help">点击断层移动 3D 定位点 · 选择结构跳转原始质心</div>
  </section>;
}
