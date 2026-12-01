import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, ThreeEvent, useFrame, useThree } from '@react-three/fiber';
import { Edges, GizmoHelper, GizmoViewport, Html, OrbitControls, useGLTF } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import * as THREE from 'three';
import { activeStage, asset, axisIndex, Dataset, explodeOffset, GROUPS, LAYERS, layerOpacity, SliceAxis, Structure, Vec3, ViewPreset, voxelVolumeCM3 } from './model';
import { geometryCentroid } from './sceneGeometry';
import { createFiberTextures } from './materials';

export type MeshInfo = { structure: Structure; geometry: THREE.BufferGeometry; center: Vec3; surfacePoint: Vec3; bounds: THREE.Box3 };
export type SceneInfo = { parts: MeshInfo[]; bounds: THREE.Box3; center: Vec3 };
export type FocusRequest = { id: string; sequence: number } | null;
export type SceneProps = {
  dataset: Dataset; depth: number; hidden: Set<string>; xray: Set<string>; exploded: boolean; explosion: number;
  selected: string; pin: { id:string; nativePoint:Vec3 } | null; point: Vec3; clipping: boolean; clipAxis: SliceAxis; clipAxes:Record<SliceAxis,boolean>; flipClip: boolean;
  preset: ViewPreset; reset: number; focus: FocusRequest;
  cameraState:{position:Vec3;target:Vec3}|null;restoreCamera:boolean;onCameraState:(value:{position:Vec3;target:Vec3})=>void;
  onReady: (info: SceneInfo) => void; onSelect: (info: MeshInfo, surface?: Vec3) => void;
};


function extractScene(scene: THREE.Group, dataset: Dataset): SceneInfo {
  scene.updateMatrixWorld(true);
  const roots=scene.children.map(g=>g.name);
  if (roots.length!==4 || !GROUPS.every((g,i)=>roots[i]===g)) throw new Error('GLB 四层场景树与后端约定不符。');
  const lookup=new Map(dataset.labels.structures.map(s=>[s.id,s]));
  const parts: MeshInfo[]=[];
  scene.traverse(object=>{
    if (!(object instanceof THREE.Mesh)) return;
    const structure=lookup.get(object.name);
    if (!structure || object.userData.layer!==structure.layer) throw new Error(`未映射的 GLB 结构：${object.name}`);
    if (!object.matrixWorld.equals(new THREE.Matrix4())) throw new Error('GLB 含未声明的变换；不能与 RAS+ 影像直接联动。');
    const geometry=object.geometry as THREE.BufferGeometry;
    if (!geometry.getAttribute('uv') || !geometry.getAttribute('normal') || !geometry.getIndex()) throw new Error('GLB 缺少 UV、法线或索引。');
    geometry.computeBoundingBox();
    const center=geometryCentroid(geometry), bounds=geometry.boundingBox!.clone();
    const position=geometry.getAttribute('position');let best=-Infinity;const surfacePoint: Vec3=[...center];
    for (let i=0;i<position.count;i++) {
      const score=(position.getX(i)-center[0])*.6-(position.getY(i)-center[1])+(position.getZ(i)-center[2])*.2;
      if (score>best) { best=score;surfacePoint[0]=position.getX(i);surfacePoint[1]=position.getY(i);surfacePoint[2]=position.getZ(i); }
    }
    parts.push({structure,geometry,center,surfacePoint,bounds});
  });
  if (parts.length!==lookup.size || new Set(parts.map(p=>p.structure.id)).size!==lookup.size) throw new Error('GLB 结构数量不完整或重复。');
  const bounds=new THREE.Box3();parts.forEach(p=>bounds.union(p.bounds));
  return {parts,bounds,center:bounds.getCenter(new THREE.Vector3()).toArray() as Vec3};
}

function CameraRig({ info, preset, reset, focus, explosion, onMotion, cameraState,restoreCamera,onCameraState }: {cameraState:SceneProps['cameraState'];restoreCamera:boolean;onCameraState:SceneProps['onCameraState'];info: SceneInfo; preset:ViewPreset; reset:number; focus:FocusRequest; explosion:number;onMotion:(moving:boolean)=>void}) {
  const {camera,size,invalidate}=useThree();
  const controls=useRef<OrbitControlsImpl>(null);const firstFrame=useRef(true);
  const remember=()=>{if(controls.current)onCameraState({position:camera.position.toArray() as Vec3,target:controls.current.target.toArray() as Vec3});};
  const goal=useRef<{position:THREE.Vector3;target:THREE.Vector3}|null>(null);
  useEffect(()=>{
    const target=new THREE.Vector3(...info.center), dimensions=info.bounds.getSize(new THREE.Vector3());
    const fov=(camera as THREE.PerspectiveCamera).fov*Math.PI/180;
    const directions: Record<ViewPreset,Vec3>={oblique:[1.15,-2.4,.55],anterior:[0,1,.08],posterior:[0,-1,.08],left:[-1,0,.08],right:[1,0,.08],superior:[0,-.001,1]};
    const direction=new THREE.Vector3(...directions[preset]).normalize();
    // Frame the usable region left of the floating medical panels. Projection
    // offset shifts the image, never the RAS geometry or control target.
    const reserved=size.width>1300?560:size.width>900?465:size.width>650?345:0;
    const usableAspect=(size.width-reserved)/size.height;
    const right=new THREE.Vector3(0,0,1).cross(direction).normalize(),up=direction.clone().cross(right).normalize();
    const extent=(axis:THREE.Vector3)=>Math.abs(axis.x)*dimensions.x+Math.abs(axis.y)*dimensions.y+Math.abs(axis.z)*dimensions.z;
    const fit=Math.max(extent(up),extent(right)/usableAspect)*1.10/(2*Math.tan(fov/2))+extent(direction)/2+explosion*2;
    (camera as THREE.PerspectiveCamera).setViewOffset(size.width,size.height,reserved/2,0,size.width,size.height);
    camera.up.set(0,0,1);camera.near=1;camera.far=5000;camera.updateProjectionMatrix();
    const restoring=firstFrame.current&&restoreCamera&&cameraState;
    goal.current=restoring?{target:new THREE.Vector3(...cameraState.target),position:new THREE.Vector3(...cameraState.position)}:{target,position:target.clone().addScaledVector(direction,Math.max(fit,180))};
    firstFrame.current=false;
    if(restoring&&controls.current){camera.position.copy(goal.current.position);controls.current.target.copy(goal.current.target);controls.current.update();goal.current=null;onMotion(false);remember();}
    else {onMotion(true);invalidate();}
  },[info,preset,reset,size.width,size.height,camera,explosion]);
  useEffect(()=>{
    if (!focus) return;
    const part=info.parts.find(p=>p.structure.id===focus.id);if (!part) return;
    const offset=explodeOffset(part.center,info.center,explosion,part.structure.layer);
    const target=new THREE.Vector3(...part.center).add(new THREE.Vector3(...offset));
    const distance=Math.max(90,part.bounds.getSize(new THREE.Vector3()).length()*1.55);
    const direction=camera.position.clone().sub(controls.current?.target ?? new THREE.Vector3(...info.center)).normalize();
    goal.current={target,position:target.clone().addScaledVector(direction,distance)};onMotion(true);invalidate();
  },[focus,info,explosion,camera]);
  useFrame((_,delta)=>{
    if (!goal.current || !controls.current) return;
    invalidate();
    const factor=1-Math.exp(-Math.min(delta,.1)*7);
    camera.position.lerp(goal.current.position,factor);controls.current.target.lerp(goal.current.target,factor);controls.current.update();
    if (camera.position.distanceTo(goal.current.position)<.03 && controls.current.target.distanceTo(goal.current.target)<.03) {goal.current=null;onMotion(false);remember();}
  });
  return <OrbitControls ref={controls} makeDefault target={info.center} enableDamping dampingFactor={.1} minDistance={25} maxDistance={2400} onEnd={remember} onStart={()=>{goal.current=null;onMotion(false);remember();}}/>;
}

function Part({ info, props, bodyCenter, hovered, setHovered }: {
  info:MeshInfo;props:SceneProps;bodyCenter:Vec3;hovered:string;setHovered:(id:string)=>void;
}) {
  const {structure:s,geometry,center}=info;
  const textures=useMemo(()=>s.layer?createFiberTextures(s.layer):null,[s.layer]);
  const material=useMemo(()=>s.layer?new THREE.MeshPhysicalMaterial({map:textures!.map,bumpMap:textures!.bumpMap,bumpScale:.22,
    roughness:.35,metalness:.02,clearcoat:.2,clearcoatRoughness:.5,sheen:.28,sheenColor:new THREE.Color('#d79d9a'),sheenRoughness:.55,
    side:THREE.DoubleSide,forceSinglePass:true}):new THREE.MeshPhysicalMaterial({color:'#ede6d6',roughness:.55,metalness:.05,side:THREE.DoubleSide}),[s.layer,textures]);
  const outline=useMemo(()=>geometry.clone().translate(-center[0],-center[1],-center[2]),[geometry,center]);
  const opacity=layerOpacity(s.layer,props.depth)*(props.xray.has(s.id)?.25:1);
  const offset=explodeOffset(center,bodyCenter,props.exploded?props.explosion:0,s.layer);
  const axes=(['sagittal','coronal','axial'] as SliceAxis[]).filter(a=>props.clipAxes[a]);
  const planes=axes.map(a=>{const normal=new THREE.Vector3().setComponent(axisIndex(a),props.flipClip?-1:1);return new THREE.Plane(normal,-normal.dot(new THREE.Vector3(...props.point))-normal.dot(new THREE.Vector3(...offset)));});
  const highlight=props.selected===s.id || hovered===s.id;
  useEffect(()=>{
    material.opacity=opacity;material.transparent=opacity<.999;material.depthWrite=opacity>=.999;
    material.emissive.set(highlight?'#7c3a27':'#000000');material.emissiveIntensity=highlight?.1:0;
    material.clippingPlanes=planes;material.clipShadows=true;material.needsUpdate=true;
  });
  useEffect(()=>()=>{material.dispose();textures?.dispose();outline.dispose();},[material,textures,outline]);
  const nativePoint=(e:ThreeEvent<PointerEvent|MouseEvent>)=>e.point.clone().sub(new THREE.Vector3(...offset)).toArray() as Vec3;
  const hitVisible=(p:Vec3)=>axes.every(a=>(p[axisIndex(a)]-props.point[axisIndex(a)])*(props.flipClip?-1:1)>=-1e-4);
  if (props.hidden.has(s.id) || opacity<.005) return null;
  return <group position={offset} name={`display_${s.id}`}>
    <mesh geometry={geometry} material={material} dispose={null} castShadow receiveShadow
      onPointerOver={e=>{const p=nativePoint(e);if (!hitVisible(p)) return;e.stopPropagation();setHovered(s.id);document.body.style.cursor='pointer';}}
      onPointerOut={()=>{setHovered('');document.body.style.cursor='';}}
      onClick={e=>{const p=nativePoint(e);if (!hitVisible(p))return;e.stopPropagation();props.onSelect(info,p);}}/>
    {highlight && <mesh geometry={outline} position={center} scale={1.012} raycast={()=>null} dispose={null}>
      <meshBasicMaterial color="#80e8d0" side={THREE.BackSide} transparent opacity={.8} depthWrite={false} clippingPlanes={planes}/>
    </mesh>}
  </group>;
}

function SurfaceCallout({info,props,bodyCenter}:{info:MeshInfo;props:SceneProps;bodyCenter:Vec3}) {
  const s=info.structure,offset=explodeOffset(info.center,bodyCenter,props.exploded?props.explosion:0,s.layer);
  const native=props.pin?.id===s.id?props.pin.nativePoint:info.surfacePoint;
  const position=native.map((v,i)=>v+offset[i]) as Vec3;
  const metric=activeStage(props.dataset).structures[s.id];
  return <Html position={position} zIndexRange={[30,20]} style={{pointerEvents:'none'}}>
    <div className="surface-callout"><div className="pin-dot"/><div className="pin-leader"/><div className="callout-card">
      <div className="callout-eyebrow">{s.layer?`LAYER 0${s.layer}`:'OSSEOUS ANATOMY'}<span className="small-dot"/></div>
      <strong>{s.name_zh}</strong><span className="callout-en">{s.name_en}</span>
      <div className="callout-measures"><span>体素体积<b>{voxelVolumeCM3(s,props.dataset.manifest.voxel_volume_mm3).toFixed(2)} <small>cm³</small></b></span>
        <span>锚点 RMSE<b>{metric.anchor?metric.anchor.rmse_mm.toFixed(3):'—'} <small>mm</small></b></span></div>
      {!metric.overlap && props.dataset.benchmark.kind!=='segmentation_reference' && <span className="prior-tag">合成中层先验 · 无个体真值</span>}
    </div></div>
  </Html>;
}

function WorldLocator({point}:{point:Vec3}) {
  return <group position={point} raycast={()=>null}>
    {[0,1,2].map(axis=><mesh key={axis}>
      <boxGeometry args={axis===0?[9,.25,.25]:axis===1?[.25,9,.25]:[.25,.25,9]}/><meshBasicMaterial color={['#f18b92','#86d4aa','#8abaf4'][axis]} depthTest={false} transparent opacity={.8}/>
    </mesh>)}
  </group>;
}

function ClipGuide({info,props}:{info:SceneInfo;props:SceneProps}) {
  const size=info.bounds.getSize(new THREE.Vector3()).length()*.65;
  return <group>{(['sagittal','coronal','axial'] as SliceAxis[]).filter(a=>props.clipAxes[a]).map(a=>{
    const axis=axisIndex(a),position:Vec3=[...info.center];position[axis]=props.point[axis];
    const rotation:Vec3=axis===2?[0,0,0]:axis===1?[-Math.PI/2,0,0]:[0,Math.PI/2,0];
    return <mesh key={a} position={position} rotation={rotation} raycast={()=>null}>
      <planeGeometry args={[size,size]}/><meshBasicMaterial color={['#e78c9a','#8ed3b1','#91b6e8'][axis]} transparent opacity={.035} depthWrite={false} side={THREE.DoubleSide}/><Edges color="#467f7d" transparent opacity={.3}/>
    </mesh>;
  })}</group>;
}

function Content(props:SceneProps & {onMotion:(moving:boolean)=>void}) {
  const {scene}=useGLTF(asset('s0001_layered.glb',props.dataset));
  const info=useMemo(()=>extractScene(scene,props.dataset),[scene,props.dataset]);
  const [hovered,setHovered]=useState('');
  useEffect(()=>{props.onReady(info);},[info,props.onReady]);
  const active=info.parts.find(p=>p.structure.id===(hovered||props.selected));
  const grid=useMemo(()=>{
    const helper=new THREE.GridHelper(400,20,'#31515c','#19303b');helper.rotation.x=Math.PI/2;
    helper.position.set(info.center[0],info.center[1],info.bounds.min.z-7);
    (helper.material as THREE.Material).transparent=true;(helper.material as THREE.Material).opacity=.25;
    return helper;
  },[info]);
  useEffect(()=>()=>{grid.geometry.dispose();(grid.material as THREE.Material).dispose();},[grid]);
  return <>
    <CameraRig info={info} preset={props.preset} reset={props.reset} focus={props.focus} explosion={props.exploded?props.explosion:0} onMotion={props.onMotion} cameraState={props.cameraState} restoreCamera={props.restoreCamera} onCameraState={props.onCameraState}/>
    <ambientLight intensity={.6}/><hemisphereLight args={['#edf7ff','#263333',1.05]}/>
    <directionalLight position={[220,-320,300]} intensity={3.1} color="#fff1df"/>
    <directionalLight position={[-220,-40,100]} intensity={1.2} color="#b4d7ee"/>
    <directionalLight position={[60,240,180]} intensity={2.1} color="#d8eee8"/>
    <group name="Anatomy_RAS_mm">
      {info.parts.map(part=><Part key={part.structure.id} info={part} props={props} bodyCenter={info.center} hovered={hovered} setHovered={setHovered}/>)}
      <WorldLocator point={props.point}/><ClipGuide info={info} props={props}/>
      {active && !props.hidden.has(active.structure.id) && layerOpacity(active.structure.layer,props.depth)>.005 && <SurfaceCallout info={active} props={props} bodyCenter={info.center}/>}
    </group>
    <primitive object={grid}/>
    <GizmoHelper alignment="bottom-left" margin={[65,160]}><GizmoViewport axisColors={['#dc7b86','#72bea0','#7f9bcf']} labels={['R','A','S']} labelColor="#e4eff5" hideNegativeAxes/></GizmoHelper>
  </>;
}


export default function AnatomyScene(props:SceneProps) {
  const [moving,setMoving]=useState(true);
  return <div className="anatomy-canvas" data-testid="anatomy-viewport" data-clip-axes={Object.entries(props.clipAxes).filter(([,enabled])=>enabled).map(([a])=>a).join(',')} data-clipping={props.clipping} data-clip-axis={props.clipAxis} data-clip-mm={props.point[axisIndex(props.clipAxis)]} data-clip-flipped={props.flipClip} data-coordinate-system="RAS+_mm" data-exploded={props.exploded} data-camera-idle={!moving}>
    <Canvas frameloop="demand" camera={{position:[300,-500,180],up:[0,0,1],fov:35,near:1,far:5000}} dpr={[1,2]}
      gl={{antialias:true,alpha:true,powerPreference:'high-performance',stencil:true}}
      onCreated={({gl})=>{gl.localClippingEnabled=true;gl.toneMapping=THREE.ACESFilmicToneMapping;gl.toneMappingExposure=1.05;}}>
      <Content {...props} onMotion={setMoving}/>
    </Canvas>
  </div>;
}
