import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { gunzipSync } from 'node:zlib';
const root=new URL('../../',import.meta.url);
async function checkAssets(base){
const read=path=>readFile(new URL(path,base));
const manifest=JSON.parse(await read('asset_manifest.json'));
const labels=JSON.parse(await read('label_map.json')),benchmark=JSON.parse(await read('benchmark_metrics.json'));
assert.equal(manifest.coordinate_system,'RAS+_mm');assert.equal(manifest.assets.length,5);
for(const asset of manifest.assets){
  const copied=await read(asset.name),source=await readFile(new URL(asset.source,root));
  const hash=data=>createHash('sha256').update(data).digest('hex');
  assert.equal(hash(copied),asset.sha256);assert.equal(hash(copied),hash(source),`${asset.name}: stale copy`);
}
const binary=await read('s0001_layered.glb');assert.equal(binary.readUInt32LE(0),0x46546c67);assert.equal(binary.readUInt32LE(4),2);assert.equal(binary.readUInt32LE(8),binary.length);
const size=binary.readUInt32LE(12),gltf=JSON.parse(binary.subarray(20,20+size).toString());
const binStart=20+size+8;
const expected=['Bones','Layer_1_Deep','Layer_2_Mid','Layer_3_Superficial'];
const roots=gltf.scenes[gltf.scene??0].nodes;assert.deepEqual(roots.map(i=>gltf.nodes[i].name),expected);
const lookup=new Map(labels.structures.map(s=>[s.id,s])),found=[];
function array(index){const a=gltf.accessors[index],v=gltf.bufferViews[a.bufferView];const width={SCALAR:1,VEC2:2,VEC3:3}[a.type];const offset=binStart+(v.byteOffset??0)+(a.byteOffset??0);return{accessor:a,width,offset};}
for(let layer=0;layer<4;layer++)for(const child of gltf.nodes[roots[layer]].children){
  const node=gltf.nodes[child],s=lookup.get(node.name);assert.ok(s);assert.equal(node.extras.layer,layer);assert.equal(s.layer,layer);assert.equal(node.extras.name_zh,s.name_zh);assert.equal(node.extras.name_en,s.name_en);
  const primitive=gltf.meshes[node.mesh].primitives[0],attrs=primitive.attributes;
  const p=array(attrs.POSITION),uv=array(attrs.TEXCOORD_0),normal=array(attrs.NORMAL),indices=array(primitive.indices);
  assert.equal(p.accessor.count,uv.accessor.count);assert.equal(p.accessor.count,normal.accessor.count);assert.equal(indices.accessor.componentType,5125);
  const uv64=Buffer.alloc(uv.accessor.count*2*8),faces64=Buffer.alloc(indices.accessor.count*8);
  for(let i=0;i<uv.accessor.count*2;i++){const value=binary.readFloatLE(uv.offset+i*4);assert.ok(value>=0&&value<=1);uv64.writeDoubleLE(value,i*8);}
  for(let i=0;i<indices.accessor.count;i++){const value=binary.readUInt32LE(indices.offset+i*4);assert.ok(value<p.accessor.count);faces64.writeBigInt64LE(BigInt(value),i*8);}
  for(let i=0;i<normal.accessor.count;i++){const n=[0,1,2].map(k=>binary.readFloatLE(normal.offset+(i*3+k)*4));assert.ok(Math.abs(Math.hypot(...n)-1)<1e-5);}
  assert.equal(createHash('sha256').update(uv64).digest('hex'),node.extras.topology.uv_sha256);
  assert.equal(createHash('sha256').update(faces64).digest('hex'),node.extras.topology.faces_sha256);found.push(node.name);
}
assert.deepEqual(found.sort(),[...lookup.keys()].sort());
const ct=gunzipSync(await read('ct.nii.gz')),mask=gunzipSync(await read('s0001_layered_muscles.nii.gz'));
assert.equal(ct.readInt32LE(0),348);assert.equal(mask.readInt32LE(0),348);assert.equal(mask.readInt16LE(70),512);
assert.deepEqual([0,1,2].map(i=>mask.readInt16LE(42+i*2)),benchmark.ct_shape);
for(let i=0;i<348;i++)if(!(i>=70&&i<74)&&!(i>=112&&i<120))assert.equal(ct[i],mask[i],`spatial header byte ${i}`);
const voxels=benchmark.ct_shape.reduce((a,b)=>a*b,1),offset=mask.readFloatLE(108),counts=new Map();
for(let i=0;i<voxels;i++){const value=mask.readUInt16LE(offset+i*2);counts.set(value,(counts.get(value)??0)+1);}
assert.deepEqual([...counts.keys()].sort((a,b)=>a-b),[0,...labels.structures.map(s=>s.label)].sort((a,b)=>a-b));
for(const s of labels.structures)assert.equal(counts.get(s.label),s.resolved_foreground_voxels);
console.log(JSON.stringify({assets:5,sha256:'all match backend sources',glbGroups:expected,structures:found.length,uvAndFaces:'exact hashes',nativeHeader:'identical except datatype',labels:[...counts.keys()].sort((a,b)=>a-b)}));

}
const base=new URL('../public/assets/',import.meta.url);
await checkAssets(base);
const registry=JSON.parse(await readFile(new URL('datasets.json',base)));
for(const dataset of registry.datasets){await checkAssets(new URL(dataset.id+'/',base));for(const mode of dataset.modes??[])await checkAssets(new URL(dataset.id+'/'+mode.id+'/',base));}
