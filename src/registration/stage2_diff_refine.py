"""Pure-Torch Adam refinement with RAS+ volumetric SDF collision barriers.
Run --self-test or --iterations 250 (CPU; no PyTorch3D compilation required).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as functional
from src.geometry import deform, assert_topology, topology
from src.preprocess.extract_patient_anchors import check_closed
from src.registration.phase2_common import (load_atlas, load_bundle, load_targets, ray_scene, query_scene,
                                            sample_surface, penetration_report, save_bundle)


def chamfer_distance(x,y):
    distances=torch.cdist(x[None],y[None])[0].square()
    return (distances.min(0).values.mean()+distances.min(1).values.mean())/2


def uniform_laplacian(faces,vertex_count):
    edges=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    directed=np.vstack([edges,edges[:,::-1]])
    degree=np.bincount(directed[:,0],minlength=vertex_count)
    if (degree==0).any():raise ValueError('Isolated vertex in immutable topology')
    indices=np.column_stack([np.r_[directed[:,0],np.arange(vertex_count)],np.r_[directed[:,1],np.arange(vertex_count)]]).T
    values=np.r_[1/degree[directed[:,0]],-np.ones(vertex_count)]
    return torch.sparse_coo_tensor(torch.tensor(indices),torch.tensor(values,dtype=torch.float32),size=(vertex_count,vertex_count),check_invariants=True).coalesce(),torch.tensor(edges.copy(),dtype=torch.long)


class WorldSDF:
    """Regular RAS+ mm grid, xyz queries -> PyTorch N,C,Z,Y,X tensor.

    Positive outside. Bones use min of per-solid SDFs (solid union), avoiding
    the parity error of ray casting several overlapping bones as one surface.
    """
    def __init__(self,meshes,spacing=1.5,padding=15):
        bounds=np.array([m.bounds for m in meshes])
        low=bounds[:,0].min(0)-padding; high=bounds[:,1].max(0)+padding
        dimensions=np.ceil((high-low)/spacing).astype(int)+1
        if np.prod(dimensions)>5_000_000:raise ValueError('SDF memory budget exceeded; adjust world spacing explicitly')
        self.origin=torch.tensor(low,dtype=torch.float32)
        self.extent=torch.tensor((dimensions-1)*spacing,dtype=torch.float32)
        shape=(int(dimensions[2]),int(dimensions[1]),int(dimensions[0]))
        values=np.full(int(np.prod(dimensions)),np.inf,dtype=np.float32)
        scenes=[ray_scene(m) for m in meshes]
        for start in range(0,len(values),100_000):
            flat=np.arange(start,min(start+100_000,len(values)))
            z,y,x=np.unravel_index(flat,shape)
            points=low+np.column_stack([x,y,z])*spacing
            for scene in scenes:
                values[start:start+len(flat)]=np.minimum(values[start:start+len(flat)],query_scene(scene,points,signed=True))
        self.values=torch.tensor(values.reshape(shape))[None,None]
        self.spacing=spacing

    def __call__(self,points):
        grid=(points-self.origin)/self.extent*2-1
        # Border values are strictly positive because grids include a 15mm halo.
        # Far-outside queries therefore cannot be incorrectly classified inside.
        return functional.grid_sample(self.values,grid.reshape(1,-1,1,1,3),mode='bilinear',
                                      padding_mode='border',align_corners=True).reshape(-1)


def clearance_projection(meshes,meta,spacing=1.):
    """Minimum rigid translations subject to sampled SDF clearance constraints.

    This explicit final feasibility projection is separately reported from Adam.
    It preserves local shape/self-intersection status exactly, but may increase
    attachment and silhouette errors. Failure is never presented as clearance.
    """
    from scipy.optimize import minimize
    entries={e['id']:e for e in meta['structures']}
    result={n:m.copy() for n,m in meshes.items()};logs={}
    bone_field=WorldSDF([m for n,m in result.items() if entries[n]['layer']==0],spacing=spacing)
    for n in sorted(result,key=lambda n:entries[n]['layer']):
        if entries[n]['layer']==0:continue
        fields=[bone_field]+[WorldSDF([m],spacing=spacing) for other,m in result.items() if 0<entries[other]['layer']<entries[n]['layer']]
        base=np.asarray(result[n].vertices).copy()
        outer_samples=np.vstack([base,result[n].triangles_center])
        inner_meshes=[m for other,m in result.items() if entries[other]['layer']<entries[n]['layer']]
        inner_samples=np.vstack([np.vstack([m.vertices,m.triangles_center]) for m in inner_meshes])
        reverse_field=WorldSDF([result[n]],spacing=spacing)
        cache={}
        def evaluate(translation):
            key=tuple(translation)
            if key not in cache:
                points=torch.tensor(outer_samples+translation,dtype=torch.float32,requires_grad=True)
                distances=torch.stack([f(points) for f in fields]).min(0).values
                gradients=torch.autograd.grad(distances.sum(),points)[0]
                reverse_points=torch.tensor(inner_samples-translation,dtype=torch.float32,requires_grad=True)
                reverse_distances=reverse_field(reverse_points)
                reverse_gradients=-torch.autograd.grad(reverse_distances.sum(),reverse_points)[0]
                distances=torch.cat([distances,reverse_distances]);gradients=torch.cat([gradients,reverse_gradients])
                cache.clear();cache[key]=(distances.detach().numpy().astype(float)-.8,gradients.detach().numpy().astype(float))
            return cache[key]
        if evaluate(np.zeros(3))[0].min()>=0:
            logs[n]={'translation_mm':[0.,0.,0.],'translation_norm_mm':0.,'solver_success':True};continue
        solutions=[]
        # Distance-to-solid constraints are nonconvex. Try zero and six physical
        # translations; accept only feasible solutions, never the solver flag alone.
        starts=[np.zeros(3)]+[direction*20 for direction in np.vstack([np.eye(3),-np.eye(3)])]
        for seed in starts:
            trial=minimize(lambda t:.5*np.dot(t,t),seed,jac=lambda t:t,method='SLSQP',
                           bounds=[(-30,30)]*3,constraints=[{'type':'ineq','fun':lambda t:evaluate(t)[0],'jac':lambda t:evaluate(t)[1]}],
                           options={'maxiter':120,'ftol':1e-7})
            if evaluate(trial.x)[0].min()>=-.02:solutions.append(trial)
            if solutions and np.linalg.norm(solutions[-1].x)<2:break
        if not solutions:raise RuntimeError(f'{n}: no feasible clearance translation found; refusing export')
        solution=min(solutions,key=lambda trial:np.linalg.norm(trial.x))
        minimum=float(evaluate(solution.x)[0].min())
        result[n]=deform(result[n],base+solution.x)
        logs[n]={'translation_mm':solution.x.tolist(),'translation_norm_mm':float(np.linalg.norm(solution.x)),
                 'solver_success':bool(solution.success),'minimum_sdf_clearance_mm':minimum+.8,
                 'note':'Post-Adam rigid feasibility projection; not attributed to differentiable loss alone.'}
    return result,logs


def local_clearance_projection(meshes,meta,reference,attachments,iterations=100,margin_mm=.25,active_set=False):
    """Local feasibility correction for clinical anatomy; never rigidly separates muscles.

    Exact closest-surface SDF queries, a fixed attachment blend, and validity
    backtracking preserve faces/UVs. Unresolved constraints are reported, not
    asserted away. This is an explicit post-Adam operation, not the learned loss.
    """
    entries={e['id']:e for e in meta['structures']};result={n:m.copy() for n,m in meshes.items()};logs={}
    for name in sorted(attachments,key=lambda n:entries[n]['layer']):
        mesh=result[name];base=mesh.vertices.copy();indices=np.asarray(attachments[name]['indices'],int)
        target=np.asarray(attachments[name]['target_ras_mm']);blend=attachment_weights(reference[name].vertices,indices)
        obstacles=[ray_scene(m) for n,m in result.items() if entries[n]['layer']<entries[name]['layer'] and np.all(m.bounds[1]+3>=mesh.bounds[0]) and np.all(mesh.bounds[1]+3>=m.bounds[0])]
        lap,_=uniform_laplacian(mesh.faces,len(mesh.vertices));history=[]
        for step in range(iterations):
            vertices=mesh.vertices.copy();correction=np.zeros_like(vertices);worst=np.full(len(vertices),np.inf)
            for scene in obstacles:
                distance=query_scene(scene,vertices,signed=True);points,normals=query_scene(scene,vertices)
                needed=margin_mm*blend-distance;select=distance<worst
                direction=vertices-points;direction*=np.where(distance>=0,1.,-1.)[:,None]
                length=np.linalg.norm(direction,axis=1);direction=np.where((length>1e-6)[:,None],direction/np.maximum(length[:,None],1e-6),normals)
                correction[select]=np.maximum(needed[select],0)[:,None]*direction[select];worst[select]=distance[select]
            correction[indices]=target-vertices[indices]
            if np.max(np.linalg.norm(correction,axis=1))<1e-5:break
            with torch.no_grad():
                value=torch.tensor(correction,dtype=torch.float32)
                for _ in range(2):value=value+.35*torch.sparse.mm(lap,value)
                correction=value.numpy().astype(float)
            correction[indices]=target-vertices[indices]
            accepted=0.
            if active_set:
                from src.registration.phase2_common import accept_local_proposal
                mesh,accepted=accept_local_proposal(mesh,vertices,vertices+correction)
            for trial in range(0 if active_set else 10):
                fraction=.5**trial
                try:
                    candidate=deform(mesh,vertices+fraction*correction);check_closed(candidate,name)
                    if np.min(candidate.area_faces/np.maximum(mesh.area_faces,1e-10))<.05:continue
                except ValueError:continue
                mesh=candidate;accepted=fraction;break
            history.append({'iteration':step+1,'accepted_fraction':accepted,'max_requested_move_mm':float(np.linalg.norm(correction,axis=1).max())})
            if not accepted:break
        result[name]=mesh
        print(json.dumps({'stage':'local_clearance','structure':name,'iterations':len(history),'anchor_rmse_mm':float(np.sqrt(np.mean(np.sum((mesh.vertices[indices]-target)**2,axis=1))))}),flush=True)
        logs[name]={'mode':'local SDF with attachment constraints','iterations':len(history),'history':history,'max_displacement_mm':float(np.linalg.norm(mesh.vertices-base,axis=1).max()),'anchor_rmse_mm':float(np.sqrt(np.mean(np.sum((mesh.vertices[indices]-target)**2,axis=1))))}
    return result,logs


def surface_clearance_projection(meshes,meta,reference,attachments,iterations=100,margin_mm=.4,active_set=False,kernel_sigma_mm=8.):
    """Conservative 3D-coherent contact repair on intersecting protected belly faces.

    SDF vertex tests miss edge/face crossings. Here Open3D broad phase and the
    independent triangle SAT identify those faces. Each contacting face is
    assigned an SDF-consistent outward direction and propagated via a 3D
    Euclidean Gaussian kernel so opposite walls of thin muscle sheets move
    coherently without self-intersection; attachments remain fixed.
    Failed convergence is returned explicitly, never called surface clearance.
    """
    import open3d as o3d
    from src.geometry import triangles_touch
    result={n:m.copy()for n,m in meshes.items()};entries={e['id']:e for e in meta['structures']};logs={}
    for name in sorted(attachments,key=lambda n:entries[n]['layer']):
        mesh=result[name];indices=np.asarray(attachments[name]['indices'],int);target=np.asarray(attachments[name]['target_ras_mm'])
        w=attachment_weights(reference[name].vertices,indices);belly_mask=w>=1-1e-10;history=[]
        inners=[(n,m,ray_scene(m))for n,m in result.items()if entries[n]['layer']<entries[name]['layer'] and np.all(m.bounds[1]+2>=mesh.bounds[0]) and np.all(mesh.bounds[1]+2>=m.bounds[0])]
        contacts=0
        for step in range(iterations):
            base=mesh.vertices.copy();seed_accum=np.zeros_like(base);seed_count=np.zeros(len(base));contacts=0
            for inner_name,inner,inner_sc in inners:
                native=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack([inner.vertices,base])),o3d.utility.Vector3iVector(np.vstack([inner.faces,mesh.faces+len(inner.vertices)])))
                pairs=np.asarray(native.get_self_intersecting_triangles());split=len(inner.faces)
                outer_to_inners={}
                for first,second in pairs:
                    if (first<split)==(second<split):continue
                    fi=first if first<split else second;fo=(second if second>=split else first)-split
                    face=mesh.faces[fo]
                    if np.min(w[face])<1-1e-10:continue
                    if not triangles_touch(inner.triangles[fi],base[face]):continue
                    contacts+=1;outer_to_inners.setdefault(fo,[]).append(fi)
                for fo,fis in outer_to_inners.items():
                    face=mesh.faces[fo]
                    center=base[face].mean(axis=0,keepdims=True)
                    sd_c=query_scene(inner_sc,center,signed=True)[0]
                    pt_c,nrm_c=query_scene(inner_sc,center)
                    out_c=center[0]-pt_c[0]
                    if sd_c<0:out_c=-out_c
                    olen=np.linalg.norm(out_c)
                    out_c=out_c/olen if olen>1e-6 else nrm_c[0]
                    avg_n=inner.face_normals[fis].mean(axis=0);anorm=np.linalg.norm(avg_n)
                    push_dir=avg_n/anorm if (anorm>1e-6 and float(np.dot(avg_n/anorm,out_c))>.3) else out_c
                    in_pts=inner.triangles[fis].reshape(-1,3)
                    depth=float((in_pts@push_dir).max()-min(float(center[0]@push_dir),float((base[face]@push_dir).min())))
                    step_mag=min(1.5,max(margin_mm,depth+margin_mm))
                    delta=np.broadcast_to(step_mag*push_dir,(3,3))
                    np.add.at(seed_accum,face,delta);np.add.at(seed_count,face,1)
                # Also include any protected belly vertex still strictly inside the inner solid.
                sd_belly=query_scene(inner_sc,base[belly_mask],signed=True)
                neg_local=np.flatnonzero(sd_belly<-1e-3)
                if len(neg_local):
                    neg_idx=np.flatnonzero(belly_mask)[neg_local]
                    pts_n,nrms_n=query_scene(inner_sc,base[neg_idx])
                    out_n=pts_n-base[neg_idx]
                    olen_n=np.linalg.norm(out_n,axis=1)
                    out_n=np.where((olen_n>1e-6)[:,None],out_n/np.maximum(olen_n[:,None],1e-6),nrms_n)
                    mag_n=np.minimum(1.5,margin_mm-sd_belly[neg_local])
                    np.add.at(seed_accum,neg_idx,mag_n[:,None]*out_n);np.add.at(seed_count,neg_idx,1)
                    contacts+=len(neg_idx)
            if not contacts:break
            active_seeds=np.flatnonzero(seed_count>0)
            seed_pts=base[active_seeds]
            seed_deltas=seed_accum[active_seeds]/seed_count[active_seeds,None]
            d2=np.sum((base[:,None,:]-seed_pts[None,:,:])**2,axis=2)
            kern=np.exp(-d2/(2.*kernel_sigma_mm*kernel_sigma_mm))
            w_sum=kern.sum(axis=1,keepdims=True);w_max=kern.max(axis=1,keepdims=True)
            correction=np.where(w_sum>1e-8,(kern@seed_deltas)/np.maximum(w_sum,1e-8)*w_max,0.)
            correction*=w[:,None]
            correction[indices]=target-base[indices]
            accepted=0.
            for backtrack in range(10):
                fraction=.5**backtrack
                try:candidate=deform(mesh,base+fraction*correction);check_closed(candidate,name)
                except ValueError:continue
                mesh=candidate;accepted=fraction;break
            if not accepted and active_set:
                from src.registration.phase2_common import accept_local_proposal
                mesh,accepted=accept_local_proposal(mesh,base,base+correction)
            history.append({'iteration':step+1,'contact_pairs':contacts,'accepted_fraction':accepted})
            if not accepted:break
        result[name]=mesh;logs[name]={'history':history,'iterations':len(history),'last_preupdate_contacts':contacts}
        print(json.dumps({'stage':'surface_contact_repair','structure':name,'iterations':len(history),'last_contacts':contacts}),flush=True)
    return result,logs


def attachment_weights(reference_vertices, indices, radius_mm=15.):
    """Fixed Euclidean blend mask in Stage 1 RAS+ mm coordinates."""
    from scipy.spatial import cKDTree
    if radius_mm<=0 or not len(indices):raise ValueError('Positive blend radius and nonempty attachments required')
    distance=cKDTree(np.asarray(reference_vertices)[indices]).query(reference_vertices)[0]
    return np.minimum(1.,distance/radius_mm)


def attachment_pullback(mesh,reference,attachment,radius_mm=15.):
    """Biharmonic Dirichlet pullback; belly vertices stay exactly fixed.

    Full anchor pullback is preferred. If it intersects the surface, bounded
    anchor-wise continuation maximizes the pullback subject to mesh validity.
    The measured RMSE, not an asserted exact snap, decides acceptance.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    indices=np.array(attachment['indices'],dtype=int);target=np.array(attachment['target_ras_mm'])
    weights=attachment_weights(reference.vertices,indices,radius_mm)
    n=len(mesh.vertices);edges=mesh.edges_unique
    rows=np.r_[edges[:,0],edges[:,1]];cols=np.r_[edges[:,1],edges[:,0]]
    adjacency=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))
    degree=np.asarray(adjacency.sum(1)).ravel()
    lap=sparse.eye(n)-sparse.diags(1/degree)@adjacency
    hessian=(lap.T@lap+sparse.eye(n)*1e-7).tocsc()
    fixed=np.unique(np.r_[indices,np.flatnonzero(weights>=1)])
    free=np.setdiff1d(np.arange(n),fixed)
    basis=np.zeros((n,len(indices)));basis[indices,np.arange(len(indices))]=1.
    if len(free):basis[free]=spsolve(hessian[free][:,free],-hessian[free][:,indices].toarray())
    desired=target-mesh.vertices[indices]
    attempts=0
    def candidate(alpha):
        nonlocal attempts
        attempts+=1
        try:
            result=deform(mesh,mesh.vertices+basis@(desired*alpha[:,None]))
            check_closed(result)
            if not result.volume>0: return None
        except ValueError:return None
        return result
    alpha=np.ones(len(indices));result=candidate(alpha)
    if result is None:
        low,high=0.,1.
        for _ in range(12):
            middle=(low+high)/2
            if candidate(np.full(len(indices),middle)) is None:high=middle
            else:low=middle
        alpha=np.full(len(indices),max(0,low-.002))
        result=candidate(alpha)
        if result is None:raise RuntimeError('Invalid accepted starting point in anchor continuation')
        for _ in range(8):
            order=np.argsort(-np.linalg.norm((1-alpha[:,None])*desired,axis=1))
            progress=False
            for j in order:
                proposed=alpha.copy();proposed[j]=1.
                tested=candidate(proposed)
                if tested is None:
                    lower,upper=alpha[j],1.
                    for _ in range(7):
                        value=(lower+upper)/2;proposed=alpha.copy();proposed[j]=value
                        if candidate(proposed) is None:upper=value
                        else:lower=value
                    proposed=alpha.copy();proposed[j]=lower;tested=candidate(proposed)
                if tested is not None and proposed[j]>alpha[j]+1e-6:
                    alpha,result=proposed,tested;progress=True
            rmse=float(np.sqrt(np.mean(np.sum((result.vertices[indices]-target)**2,axis=1))))
            if rmse<.9 or not progress:break
    rmse=float(np.sqrt(np.mean(np.sum((result.vertices[indices]-target)**2,axis=1))))
    if rmse>=1.:raise RuntimeError(f'Anchor-aware correction cannot meet 1mm without self-intersection: {rmse}')
    if not np.array_equal(result.vertices[weights>=1],mesh.vertices[weights>=1]):
        raise RuntimeError('Biharmonic repair moved protected muscle belly vertices')
    return result,weights,{'blend_radius_mm':radius_mm,'anchor_rmse_mm':rmse,'anchor_fractions':alpha.tolist(),
                          'belly_vertices':int((weights>=1).sum()),'attachment_zone_vertices':int((weights<1).sum()),
                          'candidate_mesh_checks':attempts,'max_displacement_mm':float(np.linalg.norm(result.vertices-mesh.vertices,axis=1).max())}


def transition_clearance(meshes,meta,reference,attachments,radius_mm=15.,margin_mm=.6):
    """Weighted exact-SDF corrections in the blend zone only.

    Anchor and belly positions are Dirichlet constraints. Remaining constraints
    can conflict with coarse synthetic bone contacts; all residuals are exposed.
    Every accepted local proposal remains closed and free of self-intersection.
    """
    from scipy import sparse
    entries={e['id']:e for e in meta['structures']};result={n:m.copy() for n,m in meshes.items()};logs={}
    for name in sorted(attachments,key=lambda n:entries[n]['layer']):
        base=result[name].copy();w=attachment_weights(reference[name].vertices,attachments[name]['indices'],radius_mm)
        active=(w>0)&(w<1);edges=base.edges_unique
        rows=np.r_[edges[:,0],edges[:,1]];cols=np.r_[edges[:,1],edges[:,0]]
        adjacency=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(w),len(w)))
        average=sparse.diags(1/np.asarray(adjacency.sum(1)).ravel())@adjacency
        fields=[ray_scene(result[n]) for n in result if entries[n]['layer']<entries[name]['layer']]
        accepted_steps=0
        for step in range(60):
            vertices=result[name].vertices.copy();delta=np.zeros_like(vertices);minimum=np.full(len(w),np.inf)
            for field in fields:
                distance=query_scene(field,vertices,signed=True);points,normals=query_scene(field,vertices)
                use=active&(distance<margin_mm*w-1e-4)&(distance<minimum)
                delta[use]=points[use]+(margin_mm*w[use,None])*normals[use]-vertices[use]
                minimum=np.minimum(minimum,distance)
            if not np.any(np.linalg.norm(delta,axis=1)>1e-6):break
            for _ in range(2):delta=.7*delta+.3*(average@delta);delta[~active]=0
            accepted=False
            for fraction in (1.,.5,.25,.125,.0625,.03125,.015625):
                try:
                    candidate=deform(result[name],vertices+fraction*delta)
                    check_closed(candidate,name)
                except ValueError:continue
                result[name]=candidate;accepted=True;accepted_steps+=1;break
            if not accepted:break
        if not np.array_equal(result[name].vertices[~active],base.vertices[~active]):raise RuntimeError('Transition projection moved anchors or belly')
        logs[name]={'accepted_steps':accepted_steps,'clearance_margin_mm':margin_mm,
                    'max_displacement_mm':float(np.linalg.norm(result[name].vertices-base.vertices,axis=1).max()),
                    'anchor_and_belly_exactly_fixed':True}
    return result,logs


def attachment_pair_contacts(inner,outer,outer_weights):
    """Separate verified triangle contacts in protected belly vs attachment zones."""
    import open3d as o3d
    from src.geometry import triangles_touch
    vertices=np.vstack([inner.vertices,outer.vertices])
    faces=np.vstack([inner.faces,outer.faces+len(inner.vertices)])
    native=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    pairs=np.asarray(native.get_self_intersecting_triangles());split=len(inner.faces)
    raw=belly=0
    for first,second in pairs:
        if (first<split)==(second<split):continue
        inner_face=first if first<split else second
        outer_face=(second if second>=split else first)-split
        if not triangles_touch(inner.triangles[inner_face],outer.triangles[outer_face]):continue
        raw+=1
        if np.min(outer_weights[outer.faces[outer_face]])>=1-1e-10:belly+=1
    return {'verified_triangle_contacts':raw,'protected_belly_triangle_contacts':belly,
            'attachment_or_transition_triangle_contacts':raw-belly,
            'classification':'Belly face iff all three Stage-1 vertex weights equal 1; all other contacts retained as attachment/transition contacts.'}


def attachment_zone_report(meshes,meta,reference,attachments,radius_mm=15.):
    """Report full, blend-zone and muscle-belly penetration separately."""
    entries={e['id']:e for e in meta['structures']}
    fields={n:ray_scene(m) for n,m in meshes.items()};records={}
    body_bad=body_total=body_layer_bad=0
    for n,a in attachments.items():
        w=attachment_weights(reference[n].vertices,a['indices'],radius_mm);belly=w>=1
        all_flags=np.zeros(len(w),bool);layer_flags=all_flags.copy()
        for inner,e in entries.items():
            if e['layer']>=entries[n]['layer']:continue
            inside=query_scene(fields[inner],meshes[n].vertices,signed=True)<-1e-3
            all_flags|=inside
            if e['layer']>0:layer_flags|=inside
        count=int(belly.sum())
        if count==0:raise ValueError(f'{n}: empty belly denominator is not a passing zero')
        body_total+=count;body_bad+=int((all_flags&belly).sum());body_layer_bad+=int((layer_flags&belly).sum())
        target=np.array(a['target_ras_mm']);index=a['indices']
        anchor_flags=np.zeros(len(w),bool);anchor_flags[a['indices']]=True
        records[n]={'anchor_penetrating_vertices':int((all_flags&anchor_flags).sum()),'transition_penetrating_vertices':int((all_flags&~belly&~anchor_flags).sum()),'anchor_rmse_mm':float(np.sqrt(np.mean(np.sum((meshes[n].vertices[index]-target)**2,axis=1)))),
                    'belly_vertices':count,'belly_penetrating_vertices':int((all_flags&belly).sum()),
                    'belly_inter_layer_penetrating_vertices':int((layer_flags&belly).sum()),
                    'attachment_zone_penetrating_vertices':int((all_flags&~belly).sum())}
    return {'blend_radius_mm':radius_mm,'belly_vertices':body_total,'belly_penetrating_vertices':body_bad,
            'belly_any_penetration_ratio':body_bad/body_total,'belly_inter_layer_penetration_ratio':body_layer_bad/body_total,
            'surface_contact_tolerance_mm':1e-3,'structures':records,
            'zone_policy':'Attachment/transition vertices are separately reported, never counted as cleared belly.'}


def repair_attachments(metadata='data/atlas/atlas_metadata.json',stage1_dir='data/output/phase2_stage1',
                       source_dir='data/output/phase2_stage2',output='data/output/phase2_5_stage2',radius_mm=15.):
    if Path(output).exists() or Path(output).resolve()==Path(source_dir).resolve():raise FileExistsError('Repair output must be a new directory separate from source')
    meta,atlas=load_atlas(metadata);initial=load_bundle(stage1_dir,meta);previous=load_bundle(source_dir,meta)
    attachments=json.loads((Path(stage1_dir)/'anchor_targets.json').read_text())
    result={n:m.copy() for n,m in previous.items()};corrections={}
    for n,a in attachments.items():
        result[n],_,corrections[n]=attachment_pullback(previous[n],initial[n],a,radius_mm)
        assert_topology(result[n],topology(atlas[n]))
        print(json.dumps({'stage':'attachment_pullback','structure':n,**corrections[n]}),flush=True)
    result,transition=transition_clearance(result,meta,initial,attachments,radius_mm)
    zones=attachment_zone_report(result,meta,initial,attachments,radius_mm)
    if zones['belly_any_penetration_ratio']!=0:raise RuntimeError('Attachment correction penetrates protected belly')
    for n,m in result.items():check_closed(m,n)
    save_bundle(result,output,atlas)
    source_adam=Path(source_dir)/'adam_only'
    save_bundle(load_bundle(source_adam,meta),Path(output)/'adam_only',atlas)
    report=json.loads((Path(source_dir)/'stage2_report.json').read_text())
    report['phase2_5']={'method':'Stage-1 Euclidean attachment mask + biharmonic Dirichlet/continuation pullback',
                        'corrections':corrections,'weighted_transition_clearance':transition,'zones':zones,'source_dir':str(Path(source_dir).resolve()),
                        'acceptance':{'all_anchor_rmse_below_1mm':all(r['anchor_rmse_mm']<1 for r in corrections.values()),
                                      'belly_penetration_zero':zones['belly_any_penetration_ratio']==0,
                                      'all_meshes_closed_without_self_intersection':True}}
    report['anchor_rmse_mm']={n:r['anchor_rmse_mm'] for n,r in corrections.items()}
    report['exact_penetration']=penetration_report(result,meta)
    (Path(output)/'stage2_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'stage':'phase2_5_complete','anchor_rmse_mm':report['anchor_rmse_mm'],'belly_penetration':zones['belly_any_penetration_ratio']}),flush=True)
    return result,report


def refine_stage2(metadata='data/atlas/atlas_metadata.json',stage1_dir='data/output/phase2_stage1',
                  output='data/output/phase2_stage2',iterations=250,learning_rate=.16,sdf_spacing=1.5,refresh_every=10,
                  collision_weight=350.,samples=1024,clearance_mode="rigid",strict_acceptance=True,active_set=False):
    if not 200<=iterations<=300:raise ValueError('Phase 2 refinement requires 200–300 Adam iterations')
    torch.manual_seed(23);torch.set_num_threads(4)
    meta,atlas=load_atlas(metadata);initial=load_bundle(stage1_dir,meta);targets=load_targets(meta,registration_only=True)
    attachments=json.loads((Path(stage1_dir)/'anchor_targets.json').read_text())
    entries={e['id']:e for e in meta['structures']};muscles=[n for n in initial if entries[n]['layer']>0]
    bones=[initial[n] for n in initial if entries[n]['layer']==0]
    bone_sdf=WorldSDF(bones,spacing=sdf_spacing)
    v0={n:torch.tensor(np.asarray(initial[n].vertices).copy(),dtype=torch.float32) for n in muscles}
    offsets={n:torch.nn.Parameter(torch.zeros_like(v0[n])) for n in muscles}
    optimizer=torch.optim.Adam(list(offsets.values()),lr=learning_rate)
    matrices={n:uniform_laplacian(np.asarray(initial[n].faces),len(initial[n].vertices)) for n in muscles}
    excluded_neighbors={}
    self_pairs={}
    for n,(_,edges) in matrices.items():
        neighbor=[{i} for i in range(len(v0[n]))]
        for a,b in edges.numpy():neighbor[a].add(int(b));neighbor[b].add(int(a))
        excluded_neighbors[n]=[set().union(*(neighbor[j] for j in neighbor[i])) for i in range(len(neighbor))]
    base_lengths={n:torch.linalg.vector_norm(v0[n][edges[:,0]]-v0[n][edges[:,1]],dim=1) for n,(_,edges) in matrices.items()}
    tensor_faces={n:torch.tensor(np.asarray(initial[n].faces).copy(),dtype=torch.long) for n in muscles}
    base_areas={n:torch.tensor(np.asarray(initial[n].area_faces).copy(),dtype=torch.float32) for n in muscles}
    surface_rules={};target_samples={}
    for n in muscles:
        _,indices,bary=sample_surface(initial[n],samples,seed=7)
        surface_rules[n]=(torch.tensor(np.asarray(initial[n].faces)[indices].copy(),dtype=torch.long),torch.tensor(bary,dtype=torch.float32))
        if n in targets:target_samples[n]=torch.tensor(sample_surface(targets[n],samples,seed=11)[0],dtype=torch.float32)
    anchor_indices={n:torch.tensor(attachments[n]['indices'],dtype=torch.long) for n in muscles}
    anchor_targets={n:torch.tensor(attachments[n]['target_ras_mm'],dtype=torch.float32) for n in muscles}
    blend_weights={n:torch.tensor(attachment_weights(initial[n].vertices,attachments[n]['indices']),dtype=torch.float32) for n in muscles}
    weights={'chamfer':1.,'laplacian':15.,'edge':8.,'anchor':20.,'collision':collision_weight}
    logs=[];inner_sdfs={};margin=.6;unobserved_margin=.2;unobserved_prior_weight=3.
    print(json.dumps({'stage':'stage2_begin','iterations':iterations,'backend':'pure_torch_cpu','weights':weights,'sdf_spacing_mm':sdf_spacing,'unobserved_margin_mm':unobserved_margin,'unobserved_prior_weight':unobserved_prior_weight}),flush=True)
    for step in range(iterations):
        if step%refresh_every==0:
            current={n:deform(initial[n],(v0[n]+offsets[n]).detach().numpy()) for n in muscles}
            # Lagged inner grids alternate with outer vertex descent. Gradients
            # flow through grid_sample to outer positions, not through SDF construction.
            from scipy.spatial import cKDTree
            for n in muscles:
                pairs=cKDTree(current[n].vertices).query_pairs(3.5,output_type='ndarray')
                pairs=np.array([(a,b) for a,b in pairs if b not in excluded_neighbors[n][a]],dtype=np.int64).reshape(-1,2)
                self_pairs[n]=torch.tensor(pairs,dtype=torch.long)
            inner_sdfs={n:WorldSDF([current[n]],spacing=sdf_spacing) for n in muscles if any(entries[n]['layer']<entries[o]['layer'] for o in muscles)}
        optimizer.zero_grad()
        terms={k:torch.zeros(()) for k in weights}
        prior_loss=torch.zeros(())
        for n in muscles:
            v=v0[n]+offsets[n];laplacian,edges=matrices[n]
            observed=n in target_samples
            effective_margin=margin if observed else min(margin,unobserved_margin)
            if observed:
                triangles,bary=surface_rules[n]
                sampled=(v[triangles]*bary[:,:,None]).sum(1)
                terms['chamfer']=terms['chamfer']+chamfer_distance(sampled,target_samples[n])
                prior_loss=prior_loss+.002*offsets[n].square().mean()
            else:
                # Preserve the Stage-1 local TPS belly prior on unobserved muscles so
                # collision/anchor forces do not peel or shrink the unobserved belly.
                prior_loss=prior_loss+unobserved_prior_weight*(offsets[n].square().sum(1)*blend_weights[n]).mean()
            terms['laplacian']=terms['laplacian']+torch.sparse.mm(laplacian,offsets[n]).square().sum(1).mean()
            length=torch.linalg.vector_norm(v[edges[:,0]]-v[edges[:,1]],dim=1)
            terms['edge']=terms['edge']+((length/base_lengths[n].clamp_min(1e-6)-1)**2).mean()
            triangles=v[tensor_faces[n]]
            areas=torch.linalg.vector_norm(torch.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0],dim=1),dim=1)/2
            # Reciprocal area barrier steers the optimizer away from collapse,
            # rather than merely stopping an already-collapsed proposal.
            terms['edge']=terms['edge']+torch.relu(.5*base_areas[n]/areas.clamp_min(1e-5)-1).square().mean()
            terms['anchor']=terms['anchor']+(v[anchor_indices[n]]-anchor_targets[n]).square().sum(1).mean()
            terms['collision']=terms['collision']+torch.relu(effective_margin*blend_weights[n]-bone_sdf(v)).square().mean()
            # Self-contact repulsion excludes the prescribed two-ring neighbors;
            # applied to observed muscles undergoing large Chamfer deformations.
            pairs=self_pairs[n]
            if observed and len(pairs):
                nonlocal_distances=torch.linalg.vector_norm(v[pairs[:,0]]-v[pairs[:,1]],dim=1)
                terms['collision']=terms['collision']+torch.relu(3.-nonlocal_distances).square().mean()
            for inner,field in inner_sdfs.items():
                if entries[inner]['layer']<entries[n]['layer']:
                    terms['collision']=terms['collision']+torch.relu(effective_margin*blend_weights[n]-field(v)).square().mean()
        total=sum(weights[k]*value for k,value in terms.items())+prior_loss
        if not torch.isfinite(total):raise ValueError('Nonfinite optimizer state')
        total.backward()
        torch.nn.utils.clip_grad_norm_(list(offsets.values()),20.)
        previous={n:offsets[n].detach().clone() for n in muscles}
        optimizer.step()
        # Adam normalizes coordinates independently. Smooth its displacement
        # proposal (not just its gradient) to suppress high-frequency fold modes.
        with torch.no_grad():
            for n in muscles:
                delta=offsets[n]-previous[n]
                lap,_=matrices[n]
                for _ in range(2):delta=delta+.5*torch.sparse.mm(lap,delta)
                offsets[n].copy_(previous[n]+delta)
        proposed={n:offsets[n].detach().clone() for n in muscles}
        accepted_scales={}
        for n in muscles:
            if active_set:
                from src.registration.phase2_common import accept_local_proposal
                accepted_mesh,scale=accept_local_proposal(initial[n],(v0[n]+previous[n]).numpy(),(v0[n]+proposed[n]).numpy())
                with torch.no_grad():offsets[n].copy_(torch.tensor(accepted_mesh.vertices,dtype=v0[n].dtype)-v0[n])
                accepted_scales[n]=scale
                continue
            accepted=False
            for backtrack in range(9):
                fraction=.5**backtrack
                with torch.no_grad():offsets[n].copy_(previous[n]+fraction*(proposed[n]-previous[n]))
                try:
                    candidate=deform(initial[n],(v0[n]+offsets[n]).detach().numpy())
                    check_closed(candidate,n)
                    if (candidate.area_faces < initial[n].area_faces*.02).any():raise ValueError('Near-degenerate triangle')
                except ValueError:continue
                accepted=True;accepted_scales[n]=fraction;break
            if not accepted:
                with torch.no_grad():offsets[n].copy_(previous[n])
                accepted_scales[n]=0.
                optimizer.state[offsets[n]]['exp_avg'].zero_()
        log={'iteration':step+1,'total':float(total.detach()),'accepted_scales':accepted_scales,**{k:float(t.detach()) for k,t in terms.items()}}
        logs.append(log)
        if step==0 or (step+1)%25==0:print(json.dumps({'stage':'adam',**log}),flush=True)
    result={n:deform(initial[n],(v0[n]+offsets[n]).detach().numpy()) if n in muscles else initial[n].copy() for n in initial}
    adam_result={n:m.copy() for n,m in result.items()}
    adam_penetration=penetration_report(adam_result,meta)
    if clearance_mode=="local":
        if active_set:
            for name,a in attachments.items():
                error=float(np.sqrt(np.mean(np.sum((result[name].vertices[a['indices']]-np.asarray(a['target_ras_mm']))**2,axis=1))))
                if error>1:result[name],_,_=attachment_pullback(result[name],initial[name],a,radius_mm=35.)
        result,projection=local_clearance_projection(result,meta,initial,attachments,active_set=active_set)
        result,surface_projection=surface_clearance_projection(result,meta,initial,attachments,active_set=active_set)
        projection={'vertex_projection':projection,'surface_contact_projection':surface_projection}
        attachment_corrections={}
        transition={'mode':'local joint attachment-aware projection; no rigid translation'}
    else:
        result,projection=clearance_projection(result,meta)
        attachment_corrections={}
    if clearance_mode!="local":
        for n,a in attachments.items():result[n],_,attachment_corrections[n]=attachment_pullback(result[n],initial[n],a)
        result,transition=transition_clearance(result,meta,initial,attachments)
    attachment_zones=attachment_zone_report(result,meta,initial,attachments)
    if strict_acceptance and attachment_zones['belly_any_penetration_ratio']!=0:raise RuntimeError('Protected muscle belly penetrates after pullback')
    for n,m in result.items():check_closed(m,n)
    # Exact post-optimization verification is independent of trilinear training grids.
    exact=penetration_report(result,meta)
    for n,m in result.items():assert_topology(m,topology(atlas[n]))
    save_bundle(result,output,atlas)
    save_bundle(adam_result,Path(output)/'adam_only',atlas)
    report={'backend':'pure_torch_cpu','optimizer':'Adam','iterations':iterations,'learning_rate':learning_rate,
            'sdf_spacing_mm':sdf_spacing,'inner_sdf_refresh_every':refresh_every,'margin_mm':margin,
            'unobserved_margin_mm':min(margin,unobserved_margin),'unobserved_prior_weight':unobserved_prior_weight,'weights':weights,
            'phase2_5':{'method':'Weighted collision margins + biharmonic attachment pullback','corrections':attachment_corrections,'weighted_transition_clearance':transition,'zones':attachment_zones},
            'loss_history':logs,'exact_penetration':exact,'adam_only_penetration':adam_penetration,'clearance_projection':projection,'self_intersection_gate':'Every Adam proposal checked with backtracking; 2% original face-area floor',
            'gradient_preconditioner':'2 uniform neighbor diffusion passes on Adam displacement proposals; two-ring-excluded self-contact barrier',
            'anchor_rmse_mm_adam_only':{n:float(np.sqrt(np.mean(np.sum((adam_result[n].vertices[attachments[n]['indices']]-anchor_targets[n].numpy())**2,axis=1)))) for n in muscles},
            'anchor_rmse_mm':{n:float(np.sqrt(np.mean(np.sum((result[n].vertices[attachments[n]['indices']]-anchor_targets[n].numpy())**2,axis=1)))) for n in muscles},
            'collision_gradient_note':'Alternating detached inner SDF grids; gradients to outer vertices through trilinear sampling.'}
    (Path(output)/'stage2_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'stage':'stage2_complete','any_penetration_ratio':exact['any_penetration_ratio'],'inter_layer_penetration_ratio':exact['inter_layer_penetration_ratio']}),flush=True)
    return result,report


def self_test():
    import trimesh
    torch.set_num_threads(2)
    x=torch.tensor([[0.,0,0],[1,0,0]],requires_grad=True);y=x.detach()+.5
    loss=chamfer_distance(x,y);loss.backward();assert torch.isfinite(x.grad).all()
    m=trimesh.creation.icosphere(subdivisions=1,radius=4)
    field=WorldSDF([m],spacing=1.)
    query=torch.tensor([[5.,0,0]],requires_grad=True);field(query).sum().backward()
    assert query.grad[0,0]>.5 and field(torch.zeros((1,3))).item()<0
    lap,_=uniform_laplacian(np.asarray(m.faces),len(m.vertices))
    assert torch.sparse.mm(lap,torch.ones((len(m.vertices),3))).abs().max()<1e-5
    print(json.dumps({'chamfer_gradients':True,'world_sdf_gradient':query.grad.tolist(),'laplacian_constant_nullspace':True}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',default='data/atlas/atlas_metadata.json');p.add_argument('--stage1',default='data/output/phase2_stage1');p.add_argument('--output',default='data/output/phase2_stage2');p.add_argument('--iterations',type=int,default=250);p.add_argument('--collision-weight',type=float,default=350);p.add_argument('--self-test',action='store_true');p.add_argument('--repair-attachments',action='store_true');p.add_argument('--source',default='data/output/phase2_stage2');a=p.parse_args()
    if a.self_test:self_test()
    elif a.repair_attachments:repair_attachments(a.metadata,a.stage1,a.source,a.output)
    else:refine_stage2(a.metadata,a.stage1,a.output,iterations=a.iterations,collision_weight=a.collision_weight)


if __name__=='__main__':main()
