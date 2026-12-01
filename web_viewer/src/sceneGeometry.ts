import * as THREE from 'three';
import type { Vec3 } from './model';

export function geometryCentroid(geometry: THREE.BufferGeometry): Vec3 {
  const positions = geometry.getAttribute('position'), indices=geometry.getIndex();
  let volume6=0, x=0,y=0,z=0;
  const a=new THREE.Vector3(),b=new THREE.Vector3(),c=new THREE.Vector3(),cross=new THREE.Vector3();
  const count=indices?.count ?? positions.count;
  for (let i=0;i<count;i+=3) {
    a.fromBufferAttribute(positions,indices?indices.getX(i):i);
    b.fromBufferAttribute(positions,indices?indices.getX(i+1):i+1);
    c.fromBufferAttribute(positions,indices?indices.getX(i+2):i+2);
    const v=a.dot(cross.crossVectors(b,c));volume6+=v;
    x+=(a.x+b.x+c.x)*v;y+=(a.y+b.y+c.y)*v;z+=(a.z+b.z+c.z)*v;
  }
  if (Math.abs(volume6)<1e-8) throw new Error('结构没有可用的闭合体积质心。');
  return [x/(4*volume6),y/(4*volume6),z/(4*volume6)];
}

