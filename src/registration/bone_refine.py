"""Independent bone affine ICP + differentiable bidirectional surface fitting.
Only V changes; F and UV remain immutable. CLI --self-test or --metadata/--output.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from src.geometry import deform,assert_topology,topology
from src.preprocess.extract_patient_anchors import check_closed
from src.registration.phase2_common import load_atlas,load_targets,ray_scene,query_scene,sample_surface,save_bundle,surface_chamfer,accept_local_proposal,read_mesh,write_obj
from src.registration.stage2_diff_refine import uniform_laplacian

def affine_icp(mesh,target,iterations=60,samples=2048):
    from src.registration.stage1_bone_tps import rigid_fit
    center=mesh.center_mass;tc=target.center_mass
    # A positive axis-wise scale initializes differing patient/FOV dimensions.
    scale=np.clip(target.extents/mesh.extents,.45,2.)
    vertices=(mesh.vertices-center)*scale+tc
    target_scene=ray_scene(target);target_samples=sample_surface(target,samples,seed=61)[0]
    _,source_faces,source_bary=sample_surface(mesh,samples,seed=61)
    best_vertices=vertices.copy();best_chamfer=np.inf
    for step in range(iterations):
        current=deform(mesh,vertices)
        source_pts=(current.triangles[source_faces]*source_bary[:,:,None]).sum(1)
        fwd_closest=query_scene(target_scene,source_pts)[0]
        bwd_closest=query_scene(ray_scene(current),target_samples)[0]
        chamfer=.5*(np.linalg.norm(source_pts-fwd_closest,axis=1).mean()+np.linalg.norm(target_samples-bwd_closest,axis=1).mean())
        if chamfer<best_chamfer:best_chamfer=chamfer;best_vertices=vertices.copy()
        # Bidirectional area-weighted correspondences prevent one-sided affine shrinkage on thin/curved bones.
        src_pts=np.vstack([source_pts,bwd_closest]);dst_pts=np.vstack([fwd_closest,target_samples])
        if step<15:
            r,t=rigid_fit(src_pts,dst_pts);vertices=vertices@r+t
        else:
            c=src_pts.mean(0);x=np.c_[src_pts-c,np.ones(len(src_pts))]
            prior=np.vstack([np.eye(3),np.zeros((1,3))]);coef=np.linalg.solve(x.T@x+np.eye(4),x.T@(dst_pts-c)+prior)
            if np.linalg.det(coef[:3])<=0:raise ValueError('Reflected bone affine')
            vertices=np.c_[vertices-c,np.ones(len(vertices))]@coef+c
    final=deform(mesh,vertices)
    source_pts=(final.triangles[source_faces]*source_bary[:,:,None]).sum(1)
    fwd_closest=query_scene(target_scene,source_pts)[0]
    bwd_closest=query_scene(ray_scene(final),target_samples)[0]
    if .5*(np.linalg.norm(source_pts-fwd_closest,axis=1).mean()+np.linalg.norm(target_samples-bwd_closest,axis=1).mean())<best_chamfer:
        best_vertices=vertices
    return deform(mesh,best_vertices)

def refine_bone(mesh,target,iterations=240,learning_rate=.16,initialize_affine=True):
    import open3d as o3d
    torch.set_num_threads(4);torch.manual_seed(61)
    initial=affine_icp(mesh,target) if initialize_affine else mesh.copy();check_closed(initial)
    v0=torch.tensor(initial.vertices.copy(),dtype=torch.float64);delta=torch.nn.Parameter(torch.zeros_like(v0));optimizer=torch.optim.Adam([delta],lr=learning_rate)
    lap,edges=uniform_laplacian(initial.faces,len(v0));lap=lap.double();faces=torch.tensor(initial.faces.copy(),dtype=torch.long)
    lengths=torch.linalg.vector_norm(v0[edges[:,0]]-v0[edges[:,1]],dim=1)
    target_scene=ray_scene(target);target_samples=sample_surface(target,4096,seed=61)[0]
    history=[];accepted=initial
    for step in range(iterations):
        current=(v0+delta).detach().numpy();closest=query_scene(target_scene,current)[0]
        scene=ray_scene(deform(initial,current));query=scene.compute_closest_points(o3d.core.Tensor(target_samples.astype(np.float32)))
        ids=query['primitive_ids'].numpy().astype(np.int64);uv=query['primitive_uvs'].numpy().astype(float)
        bary=torch.tensor(np.c_[1-uv.sum(1),uv],dtype=torch.float64);ids=torch.tensor(ids,dtype=torch.long)
        optimizer.zero_grad();vertices=v0+delta
        forward=(vertices-torch.tensor(closest)).square().sum(1).mean()
        backward=((vertices[faces[ids]]*bary[:,:,None]).sum(1)-torch.tensor(target_samples)).square().sum(1).mean()
        length=torch.linalg.vector_norm(vertices[edges[:,0]]-vertices[edges[:,1]],dim=1)
        smooth=torch.sparse.mm(lap,delta).square().sum(1).mean()
        loss=forward+backward+.3*smooth+.04*((length/lengths.clamp_min(1e-7)-1)**2).mean()
        loss.backward();torch.nn.utils.clip_grad_norm_([delta],20.)
        previous=delta.detach().clone();optimizer.step()
        with torch.no_grad():
            change=delta-previous
            for _ in range(3):change=change+.4*torch.sparse.mm(lap,change)
            proposal=previous+change
        accepted,fraction=accept_local_proposal(initial,(v0+previous).numpy(),(v0+proposal).numpy())
        with torch.no_grad():delta.copy_(torch.tensor(accepted.vertices,dtype=v0.dtype)-v0)
        if not fraction:optimizer.state[delta]['exp_avg'].zero_()
        if step==0 or (step+1)%40==0:
            log={'iteration':step+1,'surface_loss_mm2':float((forward+backward).detach()),'accepted_fraction':fraction};history.append(log);print(json.dumps({'stage':'bone_adam',**log}),flush=True)
    result=deform(mesh,accepted.vertices);assert_topology(result,topology(mesh));check_closed(result)
    return result,{'iterations':iterations,'optimizer':'Adam','objective':'exact point-to-triangle bidirectional squared surface distance; detached nearest-face assignments, differentiable barycentric vertex evaluation','loss_history':history,'affine_chamfer_mm':surface_chamfer(initial,target),'refined_chamfer_mm':surface_chamfer(result,target),'topology_exact':True}

def fit_bones(metadata,output,iterations=240):
    meta,atlas=load_atlas(metadata);targets=load_targets(meta,registration_only=True);meshes={};logs={};output=Path(output)
    if (output/'bone_fit_report.json').exists():
        from src.registration.phase2_common import read_mesh
        meshes={e['id']:read_mesh(output/(e['id']+'.obj'))for e in meta['structures']if e['layer']==0};logs=json.loads((output/'bone_fit_report.json').read_text())
        for name in meshes:
            for continuation in range(2):
                if logs[name]['refined_chamfer_mm']<=.7:break
                previous=logs[name];meshes[name],logs[name]=refine_bone(meshes[name],targets[name],iterations=120,learning_rate=.12,initialize_affine=False)
                logs[name]['initial_fit']=previous;write_obj(meshes[name],output/(name+'.obj'))
        (output/'bone_fit_report.json').write_text(json.dumps(logs,indent=2));return meshes,logs
    for e in meta['structures']:
        if e['layer']:continue
        print(json.dumps({'stage':'bone_begin','structure':e['id']}),flush=True)
        cache=output.with_name(output.name+'_checkpoints');cache.mkdir(parents=True,exist_ok=True);name=e['id']
        if (cache/(name+'.json')).exists():
            meshes[name]=read_mesh(cache/(name+'.obj'));logs[name]=json.loads((cache/(name+'.json')).read_text())
        else:
            meshes[name],logs[name]=refine_bone(atlas[name],targets[name],iterations)
            write_obj(meshes[name],cache/(name+'.obj'));(cache/(name+'.json')).write_text(json.dumps(logs[name],indent=2))
        print(json.dumps({'stage':'bone_done','structure':e['id'],**logs[e['id']]}),flush=True)
    save_bundle(meshes,output,{n:atlas[n]for n in meshes});(output/'bone_fit_report.json').write_text(json.dumps(logs,indent=2));return meshes,logs

def self_test():
    import trimesh
    a=trimesh.creation.icosphere(subdivisions=2,radius=20);a.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(a.vertices),2)))
    b=deform(a,a.vertices*[1.1,.9,1.05]+[3,-2,4]);r,log=refine_bone(a,b,iterations=10);assert_topology(r,topology(a));assert log['refined_chamfer_mm']<.5;print(json.dumps(log))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata');p.add_argument('--output');p.add_argument('--iterations',type=int,default=240);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test()if a.self_test else fit_bones(a.metadata,a.output,a.iterations)
