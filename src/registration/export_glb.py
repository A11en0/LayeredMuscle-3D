"""Index-preserving layered GLB export, including UVs, normals and bilingual extras.
Raw vertex space is RAS+ mm; identity nodes, no implicit axis/unit conversion.
Run --self-test or --stage2 data/output/phase2_stage2.
"""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from pygltflib import (GLTF2,Asset,Scene,Node,Mesh,Primitive,Attributes,Accessor,Buffer,BufferView,Material,PbrMetallicRoughness)
from src.registration.phase2_common import load_atlas,load_bundle,signatures
from src.geometry import topology,assert_topology

GROUPS=['Bones','Layer_1_Deep','Layer_2_Mid','Layer_3_Superficial']


def read_accessor(gltf,index):
    accessor=gltf.accessors[index];view=gltf.bufferViews[accessor.bufferView]
    width={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[accessor.type]
    dtype={5126:'<f4',5125:'<u4'}[accessor.componentType]
    offset=(view.byteOffset or 0)+(accessor.byteOffset or 0)
    return np.frombuffer(gltf.binary_blob(),dtype=dtype,count=accessor.count*width,offset=offset).copy().reshape(accessor.count,width)


def export_glb(meshes,meta,atlas,output='data/output/s0001_layered.glb'):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    gltf=GLTF2(asset=Asset(version='2.0',generator='LayeredMuscle-3D fixed topology exporter',extras={'coordinate_system':'RAS+_mm','raw_position_unit':'millimeter','up_axis':'Z'}))
    gltf.scenes=[Scene(nodes=[0,1,2,3],name='Patient anatomy RAS+ mm')];gltf.scene=0
    gltf.nodes=[Node(name=name,children=[],extras={'layer':layer,'coordinate_system':'RAS+_mm'}) for layer,name in enumerate(GROUPS)]
    blob=bytearray()
    def accessor(array,kind,target):
        while len(blob)%4:blob.extend(b'\x00')
        start=len(blob);blob.extend(array.tobytes())
        view=len(gltf.bufferViews);gltf.bufferViews.append(BufferView(buffer=0,byteOffset=start,byteLength=array.nbytes,target=target))
        index=len(gltf.accessors)
        a=Accessor(bufferView=view,byteOffset=0,componentType=5125 if array.dtype.kind=='u' else 5126,count=len(array),type=kind)
        if kind=='VEC3' and target==34962:a.min=array.min(0).astype(float).tolist();a.max=array.max(0).astype(float).tolist()
        gltf.accessors.append(a);return index
    colors=[[.81,.80,.71,1],[.57,.27,.36,1],[.73,.39,.40,1],[.85,.56,.45,1]]
    gltf.materials=[Material(name=GROUPS[i],pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=c,metallicFactor=0,roughnessFactor=.65)) for i,c in enumerate(colors)]
    for e in meta['structures']:
        n=e['id'];mesh=meshes[n]
        assert_topology(mesh,topology(atlas[n]))
        if len(mesh.vertices)!=len(atlas[n].vertices):raise ValueError('Vertex count changed')
        uv=np.asarray(mesh.visual.uv,dtype='<f4')
        if not np.array_equal(uv.astype(float),atlas[n].visual.uv):raise ValueError('UVs are not exactly float32 representable; refusing lossy export')
        positions=accessor(np.asarray(mesh.vertices,dtype='<f4'),'VEC3',34962)
        normals=accessor(np.asarray(mesh.vertex_normals,dtype='<f4'),'VEC3',34962)
        coords=accessor(uv,'VEC2',34962)
        indices=accessor(np.asarray(mesh.faces,dtype='<u4').reshape(-1,1),'SCALAR',34963)
        mi=len(gltf.meshes);gltf.meshes.append(Mesh(name=n,primitives=[Primitive(attributes=Attributes(POSITION=positions,NORMAL=normals,TEXCOORD_0=coords),indices=indices,material=e['layer'],mode=4)]))
        ni=len(gltf.nodes);gltf.nodes.append(Node(name=n,mesh=mi,extras={'name_en':e['name_en'],'name_zh':e['name_zh'],'layer':e['layer'],'coordinate_system':'RAS+_mm','topology':signatures(mesh)}))
        gltf.nodes[e['layer']].children.append(ni)
    gltf.buffers=[Buffer(byteLength=len(blob))];gltf.set_binary_blob(bytes(blob))
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.partial.glb')
    try:
        gltf.save_binary(str(temporary));validation=verify_glb(temporary,meshes,meta,atlas);temporary.rename(output)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
    print(json.dumps({'stage':'glb_export','output':str(output),'validation':validation}),flush=True)
    return validation


def verify_glb(path,meshes,meta,atlas):
    gltf=GLTF2().load(str(path));checks={}
    if [gltf.nodes[i].name for i in gltf.scenes[gltf.scene].nodes]!=GROUPS:raise ValueError('Invalid layer hierarchy')
    entries={e['id']:e for e in meta['structures']}
    for node in gltf.nodes:
        if node.mesh is None:continue
        n=node.name;primitive=gltf.meshes[node.mesh].primitives[0];attrs=primitive.attributes
        vertices=read_accessor(gltf,attrs.POSITION);faces=read_accessor(gltf,primitive.indices).reshape(-1,3)
        uv=read_accessor(gltf,attrs.TEXCOORD_0).astype(float);normals=read_accessor(gltf,attrs.NORMAL)
        check={'vertex_count_equal':len(vertices)==len(atlas[n].vertices),'faces_exact':bool(np.array_equal(faces,atlas[n].faces)),
               'uv_exact':bool(np.array_equal(uv,atlas[n].visual.uv)),
               'positions_float32_equal':bool(np.array_equal(vertices,np.asarray(meshes[n].vertices,dtype=np.float32))),
               'unit_normals':bool(np.allclose(np.linalg.norm(normals,axis=1),1,atol=1e-5)),
               'bilingual_extras':node.extras.get('name_zh')==entries[n]['name_zh'] and node.extras.get('name_en')==entries[n]['name_en'],
               'layer_group_correct':gltf.nodes.index(node) in gltf.nodes[entries[n]['layer']].children}
        if not all(check.values()):raise ValueError(f'{n}: GLB verification failed: {check}')
        checks[n]=check
    if set(checks)!=set(meshes):raise ValueError('Missing or duplicated GLB anatomy')
    return {'groups':GROUPS,'structures':checks,'topology_uv_100_percent':True,'coordinate_system':'RAS+_mm'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',default='data/atlas/atlas_metadata.json');p.add_argument('--stage2',default='data/output/phase2_stage2');p.add_argument('--output',default='data/output/s0001_layered.glb');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    meta,atlas=load_atlas(a.metadata)
    if a.self_test:
        with tempfile.TemporaryDirectory() as d:export_glb(atlas,meta,atlas,Path(d)/'test.glb')
    else:export_glb(load_bundle(a.stage2,meta),meta,atlas,a.output)


if __name__=='__main__':main()
