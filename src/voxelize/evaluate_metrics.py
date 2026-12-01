"""Phase 3 deterministic native-grid overlap, material geometry and roundtrip benchmark.
Run --self-test or --help. One synthetic subject supports descriptive claims only.
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates
from src.geometry import assert_topology,topology
from src.preprocess.surfaces import normalize_world,surface
from src.preprocess.extract_patient_anchors import check_closed
from src.registration.phase2_common import load_atlas,load_bundle,load_targets,query_scene,ray_scene
from src.registration.stage1_bone_tps import ThinPlateSpline3D
from src.registration.stage2_diff_refine import attachment_zone_report
from src.voxelize.mesh_to_nifti import rasterize,binary_mask,native_bbox,write_native_labels
from src.voxelize.metrics import metrics


def overlap_metrics(prediction,truth,affine_mm):
    result=metrics(prediction,truth,affine_mm)
    union=int((np.asarray(prediction,bool)|np.asarray(truth,bool)).sum())
    intersection=int((np.asarray(prediction,bool)&np.asarray(truth,bool)).sum())
    return {**result,'jaccard':intersection/union if union else 1.,
            'prediction_voxels':int(np.count_nonzero(prediction)),'truth_voxels':int(np.count_nonzero(truth))}


def roundtrip_metrics(mesh,mask,reference,subdivisions=2):
    """Native re-rasterization plus 2^3 subvoxel point samples per native voxel.

    Native DSC alone can be 1 by construction; subvoxel DSC probes the actual
    original and reconstructed surface interiors to expose quantization loss.
    """
    if not mask.any():return {'native_grid_dsc':None,'subvoxel_dsc':None,'status':'empty_native_mask'}
    image=nib.Nifti1Image(mask.astype(np.uint8),normalize_world(reference).affine)
    image.header.set_xyzt_units('mm')
    reconstructed=surface(image)
    reraster=binary_mask(reconstructed,reference)
    native=overlap_metrics(reraster,mask,normalize_world(reference).affine)['dice']
    low,high=native_bbox(mesh,reference)
    dims=high-low
    offsets=(np.arange(subdivisions)+.5)/subdivisions-.5
    shifts=np.array(np.meshgrid(offsets,offsets,offsets,indexing='ij')).reshape(3,-1).T
    scenes=(ray_scene(mesh),ray_scene(reconstructed));counts=[0,0,0];total=int(np.prod(dims))
    for start in range(0,total,16000):
        flat=np.arange(start,min(start+16000,total))
        vox=np.column_stack(np.unravel_index(flat,tuple(dims)))+low
        query=(vox[:,None,:]+shifts[None,:,:]).reshape(-1,3)
        world=nib.affines.apply_affine(normalize_world(reference).affine,query)
        a=query_scene(scenes[0],world,signed=True)<0;b=query_scene(scenes[1],world,signed=True)<0
        counts[0]+=int(a.sum());counts[1]+=int(b.sum());counts[2]+=int((a&b).sum())
    voxel_volume=abs(float(np.linalg.det(normalize_world(reference).affine[:3,:3])))
    return {'status':'ok','native_grid_dsc':native,'subvoxel_dsc':2*counts[2]/(counts[0]+counts[1]) if counts[0]+counts[1] else 1.,
            'subvoxels_per_native_voxel':len(shifts),'probe_foreground_counts':counts,
            'original_mesh_volume_mm3':abs(float(mesh.volume)),'voxel_volume_mm3':float(mask.sum()*voxel_volume),
            'voxel_to_mesh_volume_ratio':float(mask.sum()*voxel_volume/abs(mesh.volume)),
            'roundtrip_surface_faces':len(reconstructed.faces),'registration_topology_untouched':True}


def jacobian_estimate(reference,mesh,material_mask,ct,max_controls=256,max_samples=512):
    """Analytic 3D determinant of an explicitly chosen polyharmonic extension.

    Boundary vertices alone do not identify a unique volumetric Jacobian. This
    estimator fits a 3D r-kernel map to matching surface vertex identities, and
    samples its Jacobian at deterministic interior native voxel centers.
    Negative values describe THIS extension, not proved physical mesh folding.
    """
    source=np.asarray(reference.vertices);target=np.asarray(mesh.vertices)
    count=min(max_controls,len(source));selected=[0];distance=np.full(len(source),np.inf)
    for _ in range(count-1):
        distance=np.minimum(distance,np.sum((source-source[selected[-1]])**2,axis=1));selected.append(int(distance.argmax()))
    mapping=ThinPlateSpline3D().fit(source[selected],target[selected],regularization=1e-4)
    ijk=np.argwhere(material_mask)
    if not len(ijk):return {'status':'no_interior_native_samples','folding_rate':None}
    rng=np.random.default_rng(29)
    if len(ijk)>max_samples:ijk=ijk[rng.choice(len(ijk),max_samples,replace=False)]
    points=nib.affines.apply_affine(normalize_world(ct).affine,ijk)
    normalized=(points-mapping.center)/mapping.scale
    difference=normalized[:,None,:]-mapping.control[None,:,:]
    radial=difference/np.maximum(np.linalg.norm(difference,axis=2,keepdims=True),1e-12)
    jacobian=(mapping.affine[1:].T[None,:,:]+np.einsum('ko,nki->noi',mapping.weights,radial))/mapping.scale
    determinants=np.linalg.det(jacobian)
    if not np.isfinite(determinants).all():raise ValueError('Nonfinite extension Jacobian')
    return {'status':'estimated_3d_extension','estimator':'regularized 3D r-kernel boundary extension, material reference=TPS',
            'controls':count,'interior_sample_count':len(points),'min':float(determinants.min()),
            'p01':float(np.percentile(determinants,1)),'median':float(np.median(determinants)),
            'p99':float(np.percentile(determinants,99)),'max':float(determinants.max()),
            'folding_rate':float(np.mean(determinants<=0)),'definition':'fraction of sampled extension determinants <= 0',
            'control_fit_rmse_mm':float(np.sqrt(np.mean(np.sum((mapping(source[selected])-target[selected])**2,axis=1)))),
            'not_a_unique_surface_derived_volumetric_jacobian':True}


def anchor_metrics(mesh,entry,attachment):
    targets={i:np.array(p) for i,p in zip(attachment['indices'],attachment['target_ras_mm'])}
    def rmse(indices):
        return float(np.sqrt(np.mean([np.sum((mesh.vertices[i]-targets[i])**2) for i in indices])))
    return {'rmse_mm':rmse(attachment['indices']),'origin_rmse_mm':rmse(entry['origin_vertex_indices']),
            'insertion_rmse_mm':rmse(entry['insertion_vertex_indices']),'count':len(attachment['indices'])}


def benchmark(metadata='data/atlas/atlas_metadata.json',stage1='data/output/phase2_stage1',stage2='data/output/phase2_stage2',
              ct_path='data/raw_patient/s0001/ct.nii.gz',logs='data/output/phase3_logs',
              final_output='data/output/s0001_layered_muscles.nii.gz',label_map='data/output/label_map.json',overwrite=False,strict_acceptance=True,full_roundtrip=True):
    if Path(final_output).exists() and not overwrite:raise FileExistsError(final_output)
    meta,atlas=load_atlas(metadata);reference=nib.load(ct_path);world=normalize_world(reference)
    entries={e['id']:e for e in meta['structures']};targets=load_targets(meta)
    attachments=json.loads((Path(stage1)/'anchor_targets.json').read_text())
    stages={'Before (Unregistered)':atlas,'Stage 1 (TPS)':load_bundle(stage1,meta),'Stage 2 (Ours)':load_bundle(stage2,meta)}
    directory=Path(logs);directory.mkdir(parents=True,exist_ok=True)
    report={'case_id':meta.get('case_id','s0001'),'subjects':1,'synthetic':bool(meta['synthetic']),'coordinate_system':'RAS+_mm',
            'ct_shape':list(reference.shape),'ct_affine':reference.affine.tolist(),'stages':{},
            'protocol':{'overlap':'Resolved single-channel structure mask vs original independent patient binary mask',
                        'hd95':'95th percentile of pooled symmetric boundary-voxel-center distances after full mm affine',
                        'volume_reference':'TPS mesh volume, not original atlas',
                        'roundtrip_primary':'2x2x2 subvoxel probes compare original and re-extracted surface interiors',
                        'jacobian':'3D r-kernel extension estimate from corresponding TPS/surface vertices; not uniquely determined by surface meshes',
                        'statistics':'One deterministic subject; per-label macro averages are descriptive, not independent patient replicates. No p-values or patient CI.'}}
    raster_labels={};raw_masks={};maps={}
    for tag,(name,meshes) in zip(['before','stage1','stage2'],stages.items()):
        labels,mapping,raw=rasterize(meshes,meta,reference,directory/tag/'labels.nii.gz',directory/tag/'label_map.json',save_raw=True,overwrite=overwrite)
        raster_labels[name]=labels;raw_masks[name]=raw;maps[name]=mapping
    material_masks=raw_masks['Stage 1 (TPS)'];tps=stages['Stage 1 (TPS)']
    for name,meshes in stages.items():
        print(json.dumps({'stage':'benchmark_begin','method':name}),flush=True)
        mapping=maps[name];id_map={e['id']:e['label'] for e in mapping['structures']};records={}
        for n,mesh in meshes.items():
            assert_topology(mesh,topology(atlas[n]));entry=entries[n]
            if len(mesh.vertices)!=len(atlas[n].vertices):raise ValueError('Registration vertex count changed')
            item={'label':id_map[n],'layer':entry['layer'],'topology_exact':True,'overlap':None,
                  'roundtrip':roundtrip_metrics(mesh,raw_masks[name][n],reference) if full_roundtrip else {'status':'not_computed_in_phase5','subvoxel_dsc':None}}
            if n in targets:
                mask_path=Path(ct_path).parent/'segmentations'/f'{n}.nii.gz'
                truth=nib.load(mask_path)
                if truth.shape!=reference.shape or not np.allclose(truth.affine,reference.affine,atol=1e-6,rtol=0):raise ValueError('Ground truth grid differs from CT')
                item['overlap']=overlap_metrics(raster_labels[name]==id_map[n],np.asarray(truth.dataobj)==1,world.affine)
            if entry['layer']>0:
                item['anchor']=anchor_metrics(mesh,entry,attachments[n])
                item['volume_preservation_ratio']=float(abs(mesh.volume)/abs(tps[n].volume))
                item['jacobian_determinant_estimate']=jacobian_estimate(tps[n],mesh,material_masks[n],reference)
                item['surface_checks']=check_closed(mesh,n)
            records[n]=item
            print(json.dumps({'stage':'benchmark_structure','method':name,'structure':n,'dice':item['overlap']['dice'] if item['overlap'] else None,
                              'roundtrip_subvoxel_dsc':item['roundtrip']['subvoxel_dsc']}),flush=True)
        summary={}
        for group,layer_predicate in [('bones',lambda layer:layer==0),('observed_muscles',lambda layer:layer>0),('all_observed',lambda layer:True)]:
            selected=[r['overlap'] for r in records.values() if layer_predicate(r['layer']) and r['overlap'] is not None]
            summary[group]={'structures':len(selected),**{metric:float(np.mean([r[metric] for r in selected if r[metric] is not None])) for metric in ('dice','jaccard','hd95_mm')}}
        muscles=[r for r in records.values() if r['layer']>0]
        summary['muscles_geometry']={'max_anchor_rmse_mm':max(r['anchor']['rmse_mm'] for r in muscles),
                                     'mean_roundtrip_subvoxel_dsc':float(np.mean([r['roundtrip']['subvoxel_dsc'] for r in muscles])) if full_roundtrip else None,
                                     'volume_ratio_range':[min(r['volume_preservation_ratio'] for r in muscles),max(r['volume_preservation_ratio'] for r in muscles)]}
        layer_volumes={str(layer):{'volume_mm3':float(sum(abs(meshes[n].volume) for n,e in entries.items() if e['layer']==layer)),
                                 'ratio_to_tps':float(sum(abs(meshes[n].volume) for n,e in entries.items() if e['layer']==layer)/sum(abs(tps[n].volume) for n,e in entries.items() if e['layer']==layer))} for layer in (1,2,3)}
        report['stages'][name]={'structures':records,'summary':summary,'layers_volume':layer_volumes,'rasterization':mapping,
                               'attachment_zones':attachment_zone_report(meshes,meta,tps,attachments)}
    report['descriptive_effects']={}
    ours=report['stages']['Stage 2 (Ours)']['summary']
    for baseline in ('Before (Unregistered)','Stage 1 (TPS)'):
        report['descriptive_effects']['Ours minus '+baseline]={
            group:{key:ours[group][key]-report['stages'][baseline]['summary'][group][key] for key in ('dice','jaccard','hd95_mm')}
            for group in ('bones','observed_muscles','all_observed')}
    report['effect_size_note']='Unstandardized paired differences on one subject; no population inference or standardized effect is estimable.'
    final_name='Stage 2 (Ours)';last=report['stages'][final_name]
    if Path(final_output).exists() and not overwrite:raise FileExistsError(final_output)
    validation=write_native_labels(raster_labels[final_name],reference,final_output)
    Path(label_map).parent.mkdir(parents=True,exist_ok=True);Path(label_map).write_text(json.dumps(maps[final_name],ensure_ascii=False,indent=2))
    report['final_output_validation']=validation
    report['acceptance']={'shape_affine_header_preserved':validation['affine_max_abs_error']<1e-6,
                          'complete_label_set':set(validation['labels'])==set(range(len(entries)+1)),
                          'all_anchor_rmse_below_1mm':last['summary']['muscles_geometry']['max_anchor_rmse_mm']<1,
                          'belly_penetration_zero':last['attachment_zones']['belly_any_penetration_ratio']==0,
                          'no_abnormal_final_volume_collapse':all(.5<r['volume_preservation_ratio']<1.5 for r in last['structures'].values() if r['layer']>0),
                          'topology_exact':all(r['topology_exact'] for stage in report['stages'].values() for r in stage['structures'].values())}
    make_mpr(reference,raster_labels,meta,targets,directory/'mpr_overlay_comparison.png',report)
    make_metric_figure(report,directory/'benchmark_summary.png')
    (directory/'benchmark_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    if meta['synthetic']:write_analysis_bundle(report,directory)
    print(json.dumps({'stage':'phase3_complete','acceptance':report['acceptance'],'summary':{n:s['summary'] for n,s in report['stages'].items()}}),flush=True)
    if strict_acceptance and not all(report['acceptance'].values()):raise RuntimeError('Phase 3 acceptance failed; inspect measured benchmark')
    return report


def make_mpr(reference,stage_labels,meta,targets,path,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    world=normalize_world(reference);inverse=np.linalg.inv(world.affine)
    observed=[targets[e['id']].bounds.mean(0) for e in meta['structures'] if e['layer']>0 and e['id'] in targets]
    center=np.mean(observed,axis=0)
    from itertools import product
    corners=nib.affines.apply_affine(world.affine,np.array(list(product(*[(0,n-1) for n in reference.shape]))))
    low,high=corners.min(0),corners.max(0)
    definitions=[('Axial',0,1,2),('Coronal',0,2,1),('Sagittal',1,2,0)]
    colors=['#d3c79d','#c76ba4','#63c5bf','#f1a269'];image=np.asarray(reference.dataobj,dtype=float)
    fig,axes=plt.subplots(3,3,figsize=(14,13),layout='constrained')
    for column,(plane,a,b,fixed) in enumerate(definitions):
        xx,yy=np.meshgrid(np.linspace(low[a],high[a],220),np.linspace(low[b],high[b],220))
        points=np.empty(xx.shape+(3,));points[...,a]=xx;points[...,b]=yy;points[...,fixed]=center[fixed]
        voxel=nib.affines.apply_affine(inverse,points.reshape(-1,3)).T
        gray=map_coordinates(image,voxel,order=1,mode='constant',cval=-1000).reshape(xx.shape)
        for row,(method,labels) in enumerate(stage_labels.items()):
            ax=axes[row,column];ax.imshow(gray,origin='lower',extent=[low[a],high[a],low[b],high[b]],cmap='gray',vmin=-180,vmax=950)
            label_slice=map_coordinates(labels,voxel,order=0,mode='constant',cval=0).reshape(xx.shape)
            for layer in range(4):
                ids=[i+1 for i,e in enumerate(sorted(meta['structures'],key=lambda e:(e['layer'],e['id']))) if e['layer']==layer]
                mask=np.isin(label_slice,ids)
                if mask.any() and not mask.all():ax.contour(xx,yy,mask.astype(float),levels=[.5],colors=[colors[layer]],linewidths=.85)
            ax.set_aspect('equal');ax.set_xlabel(['R','A','S'][a]+' (mm)');ax.set_ylabel(['R','A','S'][b]+' (mm)')
            ax.set_title(f'{method}\n{plane}: {"RAS"[fixed]}={center[fixed]:.1f} mm',fontsize=11)
    handles=[Line2D([0],[0],color=c,label=n) for c,n in zip(colors,['Bones','Layer 1 / deep','Layer 2 / mid'+(' (no truth)' if meta['synthetic'] else ''),'Layer 3 / superficial'])]
    fig.legend(handles=handles,loc='outside lower center',ncol=4)
    fig.suptitle('Native CT + layered contours / fixed orthogonal RAS+ planes ('+('synthetic subject' if report['synthetic'] else 'real clinical subject')+')',fontsize=14)
    fig.savefig(path,dpi=150);plt.close(fig)
    report['mpr_visualization']={'orthogonal_space':'RAS+ millimeters; original oblique native data resampled only for this figure',
                                 'plane_intersection_ras_mm':center.tolist(),'ct_window':[-180,950],'figure':str(path)}


def make_metric_figure(report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');names=list(report['stages']);x=np.arange(3)
    for ax,key,ylabel in [(axes[0,0],'dice','DSC (higher better)'),(axes[0,1],'hd95_mm','HD95 (mm, lower better)')]:
        for shift,group,color in [(-.18,'bones','#8195b3'),(.18,'observed_muscles','#c68e6a')]:
            ax.bar(x+shift,[report['stages'][n]['summary'][group][key] for n in names],width=.36,label=group,color=color)
        ax.set(xticks=x,xticklabels=['Before','TPS','Ours'],ylabel=ylabel);ax.legend()
    ax=axes[1,0]
    for structure in report['stages'][names[0]]['attachment_zones']['structures']:
        ax.plot(x,[report['stages'][n]['structures'][structure]['anchor']['rmse_mm'] for n in names],marker='o',label=structure)
    ax.axhline(1,color='red',linestyle='--');ax.set(xticks=x,xticklabels=['Before','TPS','Ours'],ylabel='Anchor RMSE (mm)');ax.legend(fontsize=7)
    ax=axes[1,1]
    for layer in ('1','2','3'):ax.plot(x,[report['stages'][n]['layers_volume'][layer]['ratio_to_tps'] for n in names],marker='o',label=f'Layer {layer}')
    ax.axhline(1,color='gray',linestyle=':');ax.set(xticks=x,xticklabels=['Before','TPS','Ours'],ylabel='Volume / TPS volume');ax.legend()
    fig.suptitle('One '+('synthetic' if report['synthetic'] else 'clinical')+' subject / descriptive benchmark, no patient-level inference');fig.savefig(path,dpi=150);plt.close(fig)


def write_analysis_bundle(report,directory):
    bundle=directory/'analysis-output';bundle.mkdir(exist_ok=True);(bundle/'figures').mkdir(exist_ok=True)
    for name in ('mpr_overlay_comparison.png','benchmark_summary.png'):shutil.copy2(directory/name,bundle/'figures'/name)
    rows=['| Method | Bone DSC | Muscle DSC | Bone HD95 mm | Muscle HD95 mm | Max anchor RMSE mm |','|---|---:|---:|---:|---:|---:|']
    for name,stage in report['stages'].items():
        s=stage['summary'];rows.append(f"| {name} | {s['bones']['dice']:.6f} | {s['observed_muscles']['dice']:.6f} | {s['bones']['hd95_mm']:.6f} | {s['observed_muscles']['hd95_mm']:.6f} | {s['muscles_geometry']['max_anchor_rmse_mm']:.6f} |")
    question='Comparison: Before vs TPS vs attachment-corrected Ours on one fixed synthetic subject. Patient is the statistical unit; anatomy labels are repeated measures, not independent patients.'
    text=question+'\n\n'+'\n'.join(rows)+'\n\nUnstandardized paired effects (Ours minus baseline):\n\n```json\n'+json.dumps(report['descriptive_effects'],indent=2)+'\n```\n'+'\n\n## Claim Candidates\n\n- Claim: This fixture satisfies native-grid storage and measured attachment/belly-clearance checks.\n  - Source evidence: benchmark_metrics.json and executable tests.\n  - Allowed wording: deterministic engineering verification on this synthetic case.\n  - Forbidden stronger wording: clinical accuracy, population significance, or uniquely identified volumetric folding.\n  - Uncertainty: one synthetic case, no seed/subject replication; surface extension is model-dependent.\n  - Next check: independent patient/atlas pairs with anatomical attachment truth.\n  - Decision: keep as fixture-level claim.\n'
    (bundle/'analysis-report.md').write_text(text)
    (bundle/'stats-appendix.md').write_text(question+'\n\nN=1 subject and one deterministic run. Means across structures are descriptive. Patient-level standard deviations, confidence intervals, significance tests and multiple-comparison corrections are not estimable here; no p-values are reported. Exact per-structure values, empty-mask conventions, counts and physical-distance protocol are in benchmark_metrics.json. Before-to-Ours paired numeric differences are descriptive effects only. Raw/native roundtrip DSC is complemented by subvoxel overlap to avoid an identity-grid tautology. RBF Jacobian estimates are not unique tissue-volume truth.\n')
    (bundle/'figure-catalog.md').write_text('## benchmark_summary.png\nPurpose: compare measured segmentation fit, attachment and volume on fixed geometry. No error bars: one subject. Caption must state native resolved labels, macro grouping, synthetic data and no inferential significance. Notice the actual changes, including any metric deterioration; do not claim universal superiority.\n\n## mpr_overlay_comparison.png\nPurpose: inspect localization/contour changes in identical RAS planes on identical CT grayscale. Plane intersection and CT window are fixed in benchmark_metrics.json. No uncertainty bars apply to a slice rendering. The figure supports alignment inspection only, not volumetric accuracy or generalization.\n')


def self_test():
    a=np.zeros((12,12,12),bool);a[2:7,2:7,2:7]=1;b=np.roll(a,1,axis=0)
    r=overlap_metrics(a,b,np.diag([2.,3.,4.,1.]));assert r['dice']==.8 and np.isclose(r['jaccard'],2/3) and r['hd95_mm']==2
    print(json.dumps({'self_test':'passed','overlap':r}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',default='data/atlas/atlas_metadata.json');p.add_argument('--stage1',default='data/output/phase2_stage1');p.add_argument('--stage2',default='data/output/phase2_stage2');p.add_argument('--ct',default='data/raw_patient/s0001/ct.nii.gz');p.add_argument('--logs',default='data/output/phase3_logs');p.add_argument('--output',default='data/output/s0001_layered_muscles.nii.gz');p.add_argument('--label-map',default='data/output/label_map.json');p.add_argument('--overwrite',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:return self_test()
    benchmark(a.metadata,a.stage1,a.stage2,a.ct,a.logs,a.output,a.label_map,a.overwrite)


if __name__=='__main__':main()
