"""Paired-bone rigid/affine ICP and 3D polyharmonic TPS, kernel r. --self-test."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from src.geometry import deform
from src.registration.phase2_common import (load_atlas, load_targets, query_scene, ray_scene, sample_surface, save_bundle, surface_chamfer)


def rigid_fit(source, target):
    x, y = source-source.mean(0), target-target.mean(0)
    u, _, vt = np.linalg.svd(x.T@y)
    rotation = u@np.diag([1,1,np.linalg.det(u@vt)])@vt
    return rotation, target.mean(0)-source.mean(0)@rotation


class ThinPlateSpline3D:
    """Phi(x)=A*x+b+sum w_k*||x-p_k||, solved in normalized coordinates."""
    def fit(self, source, target, regularization=1e-4):
        source, target = np.asarray(source,float), np.asarray(target,float)
        if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source)<4 or not np.isfinite([source,target]).all():
            raise ValueError('TPS needs finite corresponding Nx3 physical landmarks')
        self.center=source.mean(0); self.scale=max(float(np.std(source)),1.)
        self.control=(source-self.center)/self.scale
        design=np.c_[np.ones(len(source)),self.control]
        if np.linalg.matrix_rank(design)!=4: raise ValueError('TPS controls must span 3D')
        kernel=cdist(self.control,self.control)
        system=np.block([[kernel+np.eye(len(source))*regularization,design],[design.T,np.zeros((4,4))]])
        solution=np.linalg.solve(system,np.vstack([target,np.zeros((4,3))]))
        self.weights,self.affine=solution[:-4],solution[-4:]
        return self

    def __call__(self,points):
        points=np.asarray(points,float)
        x=(points-self.center)/self.scale
        return np.c_[np.ones(len(x)),x]@self.affine+cdist(x,self.control)@self.weights

    def save(self,path):
        np.savez_compressed(path,center=self.center,scale=self.scale,control=self.control,weights=self.weights,affine=self.affine)

    @classmethod
    def load(cls,path):
        obj=cls();data=np.load(path)
        for k in ('center','scale','control','weights','affine'): setattr(obj,k,data[k])
        return obj


def register_stage1(metadata='data/atlas/atlas_metadata.json', output='data/output/phase2_stage1', controls_per_bone=64,regularization=1e-4):
    meta, atlas=load_atlas(metadata); targets=load_targets(meta,registration_only=True)
    bones=[e['id'] for e in meta['structures'] if e['layer']==0]
    source_centers=np.array([atlas[n].center_mass for n in bones]); target_centers=np.array([targets[n].center_mass for n in bones])
    rotation,translation=rigid_fit(source_centers,target_centers)
    controls_source,controls_target=[],[];logs={}
    for name in bones:
        source=sample_surface(atlas[name],max(512,controls_per_bone*4),seed=13)[0]
        scene=ray_scene(targets[name]); aligned=source@rotation+translation
        # Local paired-bone rigid ICP eliminates pose error without mixing labels.
        for _ in range(15):
            closest=query_scene(scene,aligned)[0]
            r,t=rigid_fit(aligned,closest); aligned=aligned@r+t
        # Then regularized affine ICP. Positive determinant forbids reflection.
        for _ in range(20):
            closest=query_scene(scene,aligned)[0]
            center=aligned.mean(0); x=aligned-center
            design=np.c_[x,np.ones(len(x))]
            prior=np.vstack([np.eye(3),np.zeros((1,3))])
            coef=np.linalg.solve(design.T@design+np.eye(4)*.1,design.T@(closest-center)+prior*.1)
            if np.linalg.det(coef[:3])<=0: raise ValueError(f'{name}: ICP affine reflection')
            aligned=design@coef+center
        closest=query_scene(scene,aligned)[0]
        # Deterministic farthest-point selection spreads controls on each bone.
        chosen=[0]; distance=np.full(len(source),np.inf)
        for _ in range(min(controls_per_bone,len(source))-1):
            distance=np.minimum(distance,((source-source[chosen[-1]])**2).sum(1)); chosen.append(int(distance.argmax()))
        controls_source.append(source[chosen]); controls_target.append(closest[chosen])
        logs[name]={'icp_surface_rmse_mm':float(np.sqrt(np.mean(np.sum((aligned-closest)**2,axis=1)))), 'controls':len(chosen)}
    source=np.vstack(controls_source); target=np.vstack(controls_target)
    tps=ThinPlateSpline3D().fit(source,target,regularization=regularization)
    safe_fraction=1.
    if not meta.get('synthetic',True):
        # Clinical bone TPS can fold fine muscle surfaces between controls.
        # Continue from a positive-determinant global affine toward the fitted
        # TPS; choose using topology only, never held-out segmentation scores.
        from src.preprocess.extract_patient_anchors import check_closed
        affine=np.linalg.lstsq(np.c_[source_centers,np.ones(len(bones))],target_centers,rcond=None)[0]
        if np.linalg.det(affine[:3])<=0:affine=np.vstack([rotation,translation])
        baseline=np.vstack([tps.center@affine[:3]+affine[3],tps.scale*affine[:3]])
        fitted_affine=tps.affine.copy();fitted_weights=tps.weights.copy()
        for safe_fraction in (1.,.9,.75,.5,.25,0.):
            tps.affine=baseline+(fitted_affine-baseline)*safe_fraction;tps.weights=fitted_weights*safe_fraction
            try:
                for name,mesh in atlas.items():
                    candidate=deform(mesh,tps(mesh.vertices));check_closed(candidate,name)
            except ValueError:continue
            break
        else:raise RuntimeError('No topology-valid clinical TPS continuation')
    registered={name:deform(mesh,tps(mesh.vertices)) for name,mesh in atlas.items()}
    output=Path(output);save_bundle(registered,output,atlas)
    tps.save(output/'tps_coefficients.npz')
    np.savez_compressed(output/'bone_control_pairs.npz',source_ras_mm=source,target_ras_mm=target)
    # Transform each anatomical attachment's bone-surface point, then project
    # to its registered, exported bone surface. These are fixed Stage 2 targets.
    anchor_targets={}
    for e in meta['structures']:
        if not e['layer']: continue
        indices=e['origin_vertex_indices']+e['insertion_vertex_indices']
        points=[]
        for i in indices:
            bone=e['anchor_bones'][str(i)]
            mapped=tps(np.array([e['atlas_bone_surface_points'][str(i)]]))
            points.append(query_scene(ray_scene(registered[bone]),mapped)[0][0].tolist())
        anchor_targets[e['id']]={'indices':indices,'target_ras_mm':points}
    (output/'anchor_targets.json').write_text(json.dumps(anchor_targets,indent=2))
    report={'coordinate_system':'RAS+_mm','kernel':'r (3D polyharmonic spline)', 'control_count':len(source),'topology_safe_tps_fraction':safe_fraction,
            'control_rmse_mm':float(np.sqrt(np.mean((tps(source)-target)**2))), 'bone_icp':logs,
            'bone_surface_chamfer_mm':{n:{'before':surface_chamfer(atlas[n],targets[n]),'stage1':surface_chamfer(registered[n],targets[n])} for n in bones}}
    (output/'stage1_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'stage':'stage1_bone_tps',**report}),flush=True)
    return registered,report,anchor_targets


def self_test():
    rng=np.random.default_rng(3); p=rng.normal(size=(20,3))*20; target=p@np.diag([.9,1.1,1.15])+[5,-2,7]
    warp=ThinPlateSpline3D().fit(p,target)
    np.testing.assert_allclose(warp(p),target,atol=1e-8)
    print(json.dumps({'kernel':'r','affine_reproduction_error_mm':float(abs(warp(p)-target).max())}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',default='data/atlas/atlas_metadata.json');p.add_argument('--output',default='data/output/phase2_stage1');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test()
    else:register_stage1(a.metadata,a.output)



class LocalBoneField:
    """Partition-of-unity local bone TPS residuals around positive affine maps.
    Each field uses immutable bone vertex correspondences, never target muscles.
    """
    def __init__(self,atlas,bones,sigma_mm=35.,controls=128):
        self.fields=[];self.sigma_mm=sigma_mm
        for name,target in bones.items():
            mesh=atlas[name];source=mesh.vertices;chosen=[0];distance=np.full(len(source),np.inf)
            for _ in range(min(controls,len(source))-1):
                distance=np.minimum(distance,((source-source[chosen[-1]])**2).sum(1));chosen.append(int(distance.argmax()))
            coef=np.linalg.lstsq(np.c_[source,np.ones(len(source))],target.vertices,rcond=None)[0]
            if np.linalg.det(coef[:3])<=0:raise ValueError('Reflected local skeletal map')
            tps=ThinPlateSpline3D().fit(source[chosen],target.vertices[chosen],regularization=1e-4)
            self.fields.append((name,ray_scene(mesh),coef,tps))
    def __call__(self,points):
        output=[];weights=[]
        for name,scene,coef,tps in self.fields:
            closest=query_scene(scene,points)[0];distance=np.linalg.norm(points-closest,axis=1)
            affine=np.c_[points,np.ones(len(points))]@coef
            taper=np.exp(-(distance/self.sigma_mm)**2)
            output.append(affine+taper[:,None]*(tps(points)-affine))
            weights.append(np.exp(-(distance/self.sigma_mm)**2)/(distance+1.)**4+1e-16)
        weights=np.asarray(weights);weights/=weights.sum(0)
        return (np.asarray(output)*weights[:,:,None]).sum(0)


def register_articulated_stage1(metadata,output,bone_directory,iterations=240):
    """Export fitted bones directly; topology-safe local fields drive muscles only."""
    from src.registration.bone_refine import fit_bones
    from src.preprocess.extract_patient_anchors import check_closed
    meta,atlas=load_atlas(metadata);bones,fit_report=fit_bones(metadata,bone_directory,iterations)
    field=LocalBoneField(atlas,bones)
    names=list(bones);source=np.array([atlas[n].center_mass for n in names]);target=np.array([bones[n].center_mass for n in names])
    affine=np.linalg.lstsq(np.c_[source,np.ones(len(source))],target,rcond=None)[0]
    if np.linalg.det(affine[:3])<=0:raise ValueError('Global skeletal affine reflection')
    result=dict(bones);fractions={}
    for e in meta['structures']:
        if not e['layer']:continue
        n=e['id'];mesh=atlas[n];baseline=np.c_[mesh.vertices,np.ones(len(mesh.vertices))]@affine;proposed=field(mesh.vertices)
        for fraction in (1.,.9,.75,.5,.25,0.):
            candidate=deform(mesh,baseline+fraction*(proposed-baseline))
            try:check_closed(candidate,n)
            except ValueError:continue
            result[n]=candidate;fractions[n]=fraction;break
        else:raise RuntimeError('No valid local muscle initialization')
    save_bundle(result,output,atlas);output=Path(output);anchors={}
    (output/'local_bone_fields').mkdir()
    for name,scene,coef,local_tps in field.fields:
        local_tps.save(output/'local_bone_fields'/f'{name}_tps.npz');np.save(output/'local_bone_fields'/f'{name}_affine.npy',coef)
    np.save(output/'local_bone_fields/global_affine.npy',affine)
    # Bone fitting is geometric, not an anatomical material correspondence.
    # Define candidate targets from the fixed pre-optimizer local-field muscle
    # locations projected to their assigned fitted bone, avoiding arbitrary
    # bone-vertex tracking. Targets are then frozen for every ablation/mode.
    for e in meta['structures']:
        if not e['layer']:continue
        indices=e['origin_vertex_indices']+e['insertion_vertex_indices'];points=[]
        for i in indices:
            n=e['anchor_bones'][str(i)];predicted=result[e['id']].vertices[i]
            points.append(query_scene(ray_scene(bones[n]),predicted[None])[0][0].tolist())
        anchors[e['id']]={'indices':indices,'target_ras_mm':points}
    (output/'anchor_targets.json').write_text(json.dumps(anchors,indent=2))
    report={'coordinate_system':'RAS+_mm','method':'independent positive-affine ICP + differentiable bone refinement; Gaussian partition of local r-TPS residual fields for muscles','bone_geometry_never_damped_by_muscle_field':True,'bone_fit':fit_report,'muscle_field_fractions':fractions,'field_sigma_mm':35.,'distance_weight_power':4,'attachment_bone_mapping':'frozen pre-optimizer local-field candidate projected to assigned fitted bone; not material bone correspondence','supervision':'bone surfaces only','topology_exact':True}
    (output/'stage1_report.json').write_text(json.dumps(report,indent=2));print(json.dumps({'stage':'articulated_stage1_complete','muscle_field_fractions':fractions}),flush=True)
    return result,report,anchors

if __name__=='__main__':main()
