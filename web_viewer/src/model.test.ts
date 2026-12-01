import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import { explodeOffset, labelColormap, layerOpacity, voxelVolumeCM3, Structure } from './model';
import { geometryCentroid } from './sceneGeometry';
const muscle:Structure={id:'iliopsoas_left',label:8,layer:1,name_en:'Left iliopsoas',name_zh:'左髂腰肌',resolved_foreground_voxels:1000};
describe('native RAS+ interaction rules',()=>{
  it('continuously peels from superficial to deep while retaining bones',()=>{
    expect(layerOpacity(3,2.5)).toBe(.5);expect(layerOpacity(2,2.5)).toBe(1);expect(layerOpacity(1,2.5)).toBe(1);
    expect(layerOpacity(3,2)).toBe(0);expect(layerOpacity(2,1.4)).toBeCloseTo(.4);expect(layerOpacity(1,0)).toBe(0);expect(layerOpacity(0,0)).toBe(1);
  });
  it('explodes only muscle display positions radially from the body axis',()=>{
    const offset=explodeOffset([30,40,12],[0,0,99],25,2);
    expect(offset).toEqual([15,20,0]);expect(explodeOffset([30,40,12],[0,0,99],25,0)).toEqual([0,0,0]);
    expect(Math.hypot(...offset)).toBe(25);
  });
  it('uses label-derived physical volumes and an explicit transparent background LUT',()=>{
    expect(voxelVolumeCM3(muscle,3)).toBe(3);
    const map=labelColormap([muscle]);expect(map.I).toEqual([0,8]);expect(map.A).toEqual([0,255]);
    expect([map.R[1],map.G[1],map.B[1]]).toEqual([127,29,29]);
  });
  it('computes the true closed-volume centroid without mutating source geometry',()=>{
    const geometry=new THREE.BoxGeometry(12,18,24);geometry.translate(70,-40,15);
    const before=Array.from(geometry.getAttribute('position').array);
    const center=geometryCentroid(geometry);
    center.forEach((value,i)=>expect(value).toBeCloseTo([70,-40,15][i],6));
    expect(Array.from(geometry.getAttribute('position').array)).toEqual(before);
    geometry.dispose();
  });
});

