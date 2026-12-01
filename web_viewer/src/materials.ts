import * as THREE from 'three';
import { LAYERS, Layer } from './model';
const smooth = (a: number, b: number, x: number) => { const t = Math.max(0,Math.min(1,(x-a)/(b-a))); return t*t*(3-2*t); };
export function createFiberTextures(layer: Layer) {
  const size=512, canvas=document.createElement('canvas'), relief=document.createElement('canvas');
  canvas.width=canvas.height=relief.width=relief.height=size;
  const context=canvas.getContext('2d')!, bumpContext=relief.getContext('2d')!;
  const image=context.createImageData(size,size), bump=bumpContext.createImageData(size,size);
  const muscle=new THREE.Color(LAYERS[layer].color), tendon=new THREE.Color('#e8dfd5');
  // Canvas colors are encoded in sRGB; textures declare that color space explicitly.
  muscle.convertLinearToSRGB(); tendon.convertLinearToSRGB();
  for (let y=0;y<size;y++) for (let x=0;x<size;x++) {
    const u=x/(size-1),v=y/(size-1), muscleWeight=smooth(.035,.135,Math.min(v,1-v));
    const wave=u+.004*Math.sin(v*37+layer)*Math.sin(v*9);
    const fiber=.5+.5*Math.sin(wave*Math.PI*2*145);
    const fine=.5+.5*Math.sin(wave*Math.PI*2*250+v*11);
    const grain=(Math.sin(x*127.1+y*311.7)*43758.5453)%1;
    const shade=.83+.14*fiber+.03*fine+.015*grain;
    const color=tendon.clone().lerp(muscle,muscleWeight).multiplyScalar(shade), index=(y*size+x)*4;
    image.data[index]=Math.min(255,color.r*255);image.data[index+1]=Math.min(255,color.g*255);image.data[index+2]=Math.min(255,color.b*255);image.data[index+3]=255;
    const height=128+(fiber-.5)*90*muscleWeight+(fine-.5)*22;
    bump.data[index]=bump.data[index+1]=bump.data[index+2]=height;bump.data[index+3]=255;
  }
  context.putImageData(image,0,0);bumpContext.putImageData(bump,0,0);
  const map=new THREE.CanvasTexture(canvas), bumpMap=new THREE.CanvasTexture(relief);
  map.colorSpace=THREE.SRGBColorSpace;map.wrapS=bumpMap.wrapS=THREE.RepeatWrapping;
  map.anisotropy=bumpMap.anisotropy=8;
  return { map,bumpMap,dispose:()=>{map.dispose();bumpMap.dispose();} };
}
