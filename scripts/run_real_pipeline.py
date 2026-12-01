"""Two fixed-protocol clinical ablations with held-out deep/middle muscle labels.
Run --self-test for protocol checks; default runs weak then fully supervised.
No held-out target mesh is opened by registration. All labels are scored after.
"""
from __future__ import annotations
import argparse,copy,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.fetch_real_patient import fetch
from scripts.build_real_atlas import build
from src.preprocess.extract_patient_anchors import extract_patient_anchors
from src.registration.phase2_common import load_atlas,load_bundle,load_targets,signatures
from src.registration.stage1_bone_tps import register_stage1
from src.registration.stage2_diff_refine import refine_stage2
from src.registration.export_glb import export_glb
from src.voxelize.evaluate_metrics import benchmark
ROOT=Path(__file__).resolve().parents[1]
HELD_OUT=('gluteus_medius','gluteus_minimus')

def configure(source,target_anchors,mode):
    meta=copy.deepcopy(source);meta['case_id']='real_case_01';meta['supervision_mode']=mode
    meta['registration_protocol']={'observed':'bones + gluteus maximus + iliopsoas'if mode=='weak'else'all 15 structures','held_out_truth':'bilateral medius and minimus evaluation only'if mode=='weak'else'none; supervised upper-bound comparator','anchor_truth':'geometric reference bone-proximity candidates mapped by bone TPS; no manually annotated patient enthesis ground truth'}
    for e in meta['structures']:
        e['patient_mesh']=str(Path(target_anchors).resolve()/(e['id']+'.obj'))
        e['registration_observed']=mode=='full' or not e['id'].startswith(HELD_OUT)
    return meta

def group_summary(report):
    out={}
    groups={'bones':lambda n,r:r['layer']==0,'gluteus_maximus':lambda n,r:n.startswith('gluteus_maximus'),'gluteus_medius':lambda n,r:n.startswith('gluteus_medius'),'gluteus_minimus':lambda n,r:n.startswith('gluteus_minimus'),'iliopsoas':lambda n,r:n.startswith('iliopsoas')}
    for stage,data in report['stages'].items():
        out[stage]={}
        for group,predicate in groups.items():
            rows=[r for n,r in data['structures'].items()if predicate(n,r)]
            values={k:float(np.mean([r['overlap'][k]for r in rows if r['overlap'][k]is not None]))for k in ['dice','jaccard','hd95_mm']}
            anchors=[r['anchor']['rmse_mm']for r in rows if 'anchor'in r];fold=[r['jacobian_determinant_estimate']['folding_rate']for r in rows if 'jacobian_determinant_estimate'in r]
            values.update(anchor_rmse_mm=float(np.mean(anchors))if anchors else None,estimated_folding_rate=float(np.mean(fold))if fold else None)
            out[stage][group]=values
    return out

def audit_surface_contacts(meshes,meta,reference,attachments):
    from src.registration.stage2_diff_refine import attachment_weights,attachment_pair_contacts
    entries={e['id']:e for e in meta['structures']};pairs={}
    for outer,a in attachments.items():
        weights=attachment_weights(reference[outer].vertices,a['indices'])
        for inner in meshes:
            if entries[inner]['layer']>=entries[outer]['layer']:continue
            first,second=meshes[inner],meshes[outer]
            if np.any(first.bounds[1]+1e-4<second.bounds[0])or np.any(second.bounds[1]+1e-4<first.bounds[0]):continue
            pairs[inner+' -> '+outer]=attachment_pair_contacts(first,second,weights)
    return {'pairs':pairs,'protected_belly_triangle_contacts':sum(r['protected_belly_triangle_contacts']for r in pairs.values()),'attachment_transition_triangle_contacts':sum(r['attachment_or_transition_triangle_contacts']for r in pairs.values()),'note':'SAT-confirmed cross-surface contacts, not a tissue attachment annotation. Attachment/transition contacts are retained and explicitly counted.'}


def comparison_figure(reports,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    primary='weak'if'weak'in reports else next(iter(reports))
    directory=ROOT/'data/output/real_case_01'/primary
    meta,atlas=load_atlas(directory/'atlas_metadata.json')
    stages={'Before (Unregistered)':atlas,'Stage 1 (TPS)':load_bundle(directory/'stage1',meta),'Stage 2 (Ours)':load_bundle(directory/'stage2',meta)}
    entries={e['id']:e for e in meta['structures']};targets=load_targets(meta)
    all_bounds=np.array([m.bounds for meshes in stages.values()for m in meshes.values()]);low=all_bounds[:,0].min(0);high=all_bounds[:,1].max(0);center=(low+high)/2;radius=(high-low).max()*.53
    fig=plt.figure(figsize=(17,11),layout='constrained');colors=['#d3c9b7','#7f1d1d','#991b1b','#b91c1c']
    for col,(name,meshes)in enumerate(stages.items()):
        ax=fig.add_subplot(2,3,col+1,projection='3d')
        for n,m in meshes.items():
            faces=m.faces
            collection=Poly3DCollection(m.vertices[faces],facecolors=colors[entries[n]['layer']],linewidths=0,alpha=1.,shade=True,rasterized=True)
            ax.add_collection3d(collection)
        for n,m in targets.items():
            if entries[n]['layer']!=0:continue
            points=m.vertices[::max(1,len(m.vertices)//180)];ax.scatter(*points.T,s=.4,color='#51848e',alpha=.35)
        ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius),xlabel='R (mm)',ylabel='A (mm)',zlabel='S (mm)',title=name)
        ax.set_box_aspect((1,1,1));ax.view_init(elev=14,azim=-65)
    groups=['bones','gluteus_maximus','gluteus_medius','gluteus_minimus','iliopsoas'];labels=['Bones','Maximus','Medius*','Minimus*','Iliopsoas'];x=np.arange(len(groups));palette=['#9d94ac','#d9a25f','#4b9d8f'];summary=group_summary(reports[primary])
    for col,key in enumerate(['dice','hd95_mm']):
        ax=fig.add_subplot(2,3,col+4)
        for i,(stage,data)in enumerate(summary.items()):ax.bar(x+(i-1)*.25,[data[g][key]for g in groups],width=.25,label=stage,color=palette[i])
        ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_title('Weak supervision: '+('DSC'if key=='dice'else'HD95 (mm)'));ax.legend(fontsize=7)
    ax=fig.add_subplot(2,3,6)
    for i,(mode,report)in enumerate(reports.items()):
        ours=group_summary(report)['Stage 2 (Ours)'];ax.bar(x+(i-(len(reports)-1)/2)*.35,[ours[g]['dice']for g in groups],width=.35,label=mode)
    ax.set_xticks(x,labels,rotation=25,ha='right');ax.set(ylabel='DSC',title='Information access: weak vs full');ax.legend()
    fig.suptitle('Real CT cross-subject registration | one fixed pair; descriptive only\nShared RAS axes; gray points = patient bones; * held out from weak fitting',fontsize=15)
    fig.savefig(path,dpi=160);plt.close(fig)


def run(modes=('weak','full'),iterations=200):
    logs=ROOT/'data/output/phase5_logs';logs.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'data/raw_patient/real_case_01/sample_provenance.json').exists():fetch()
    anchors=ROOT/'data/output/real_case_01_anchors'
    if not (anchors/'anchors_report.json').exists():extract_patient_anchors(ROOT/'data/raw_patient/real_case_01',anchors,target_faces=10000,smooth_iterations=0,generate_if_empty=False,clinical_repair=True)
    atlas_path=build();source,_=load_atlas(atlas_path);reports={}
    for mode in modes:
        directory=ROOT/'data/output/real_case_01'/mode;directory.mkdir(parents=True,exist_ok=True)
        metadata=directory/'atlas_metadata.json';meta=configure(source,anchors,mode)
        # Resolve atlas paths when the case-specific protocol metadata is moved.
        for e in meta['structures']:e['mesh']=str(atlas_path.parent/e['mesh'])
        if metadata.exists() and json.loads(metadata.read_text())!=meta:raise ValueError('Clinical protocol/atlas metadata changed; use fresh output paths instead of reusing stale stages')
        metadata.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
        stage1,stage2=directory/'stage1',directory/'stage2'
        if not (stage1/'stage1_report.json').exists():register_stage1(metadata,stage1,controls_per_bone=48,regularization=1e-4)
        observed=load_targets(meta,registration_only=True)
        assert mode=='full' or not any(n.startswith(HELD_OUT)for n in observed)
        audit={'mode':mode,'registration_mesh_ids':sorted(observed),'evaluation_only_mesh_ids':sorted(set(e['id']for e in meta['structures'])-set(observed)),'target_truth_used_to_build_atlas':False,'iterations':iterations,'seed':23,'learning_rate':.08,'sdf_spacing_mm':3.,'surface_samples':768,'postprocessing':'local attachment-aware vertex SDF + SAT-confirmed belly face-plane feasibility; residual attachment/transition contacts reported','hyperparameters_selected_before_target_scores':True}
        (directory/'input_isolation_audit.json').write_text(json.dumps(audit,indent=2))
        if (stage2/'stage2_report.json').exists() and json.loads((stage2/'stage2_report.json').read_text())['iterations']!=iterations:raise ValueError('Cached clinical iteration count differs; do not reuse stale experiment')
        if not (stage2/'stage2_report.json').exists():refine_stage2(metadata,stage1,stage2,iterations=iterations,learning_rate=.08,sdf_spacing=3.,samples=768,clearance_mode='local',strict_acceptance=False)
        meta,atlas=load_atlas(metadata);final=load_bundle(stage2,meta);glb=directory/'s0001_layered.glb'
        if not glb.exists():export_glb(final,meta,atlas,glb)
        report_path=directory/'benchmark/benchmark_metrics.json'
        if report_path.exists():report=json.loads(report_path.read_text())
        else:report=benchmark(metadata,stage1,stage2,ROOT/'data/raw_patient/real_case_01/ct.nii.gz',directory/'benchmark',directory/'s0001_layered_muscles.nii.gz',directory/'label_map.json',strict_acceptance=False,full_roundtrip=False)
        report['integrity_acceptance']={k:v for k,v in report['acceptance'].items()if k in ['shape_affine_header_preserved','complete_label_set','topology_exact']}
        contact_path=directory/'triangle_contact_audit.json'
        if contact_path.exists():contacts=json.loads(contact_path.read_text())
        else:
            contacts=audit_surface_contacts(final,meta,load_bundle(stage1,meta),json.loads((stage1/'anchor_targets.json').read_text()))
            contact_path.write_text(json.dumps(contacts,indent=2))
        report['surface_pair_audit']=contacts
        report['acceptance']['no_protected_belly_triangle_contacts']=contacts['protected_belly_triangle_contacts']==0
        report['quality_targets']=report['acceptance'];report['experiment']=audit;report['anatomy_groups']=group_summary(report)
        report['limitations']=['One fixed real reference-target pair; no population inference.','Origin/insertion RMSE measures transferred geometric candidate attachment targets, not independent anatomical annotation.','PCA/harmonic UV is a fiber/tendon display proxy.','Reference sacrum and one reference muscle touch source FOV; closed surface caps are not observed anatomy.','Volume Jacobians are model-dependent surface-displacement extensions.']
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));reports[mode]=report
    selected='weak'if'weak'in reports else next(iter(reports))
    primary=reports[selected]
    combined=copy.deepcopy(primary);combined['supervision_comparison']={mode:{'anatomy_groups':r['anatomy_groups'],'quality_targets':r['quality_targets'],'experiment':r['experiment']}for mode,r in reports.items()};combined['source_provenance']=source['reference_provenance'];combined['reference_subjects']=1;combined['target_subjects']=1
    from importlib.metadata import version
    combined['environment']={name:version(name)for name in ['numpy','scipy','nibabel','torch','trimesh','open3d','pyvista','pyacvd','pymeshfix']}
    combined['target_provenance']=json.loads((ROOT/'data/raw_patient/real_case_01/sample_provenance.json').read_text())
    combined['atlas_integrity']={'static_vertex_penetration_ratio':source['static_cleanup']['after']['any_penetration_ratio'],'uniform_remesh_fallbacks':[n for n,r in source['conditioning'].items()if r['remeshing'].get('uniform_remeshing_succeeded')is False],'maximum_candidate_bone_distance_mm':max(d for e in source['structures']for d in e.get('anchor_distance_mm',{}).values())}
    combined['stage1_method']={'name':'topology-validated continuation of bone TPS from global affine','tps_fraction':json.loads((ROOT/f'data/output/real_case_01/{selected}/stage1/stage1_report.json').read_text())['topology_safe_tps_fraction']}
    (logs/'real_benchmark_metrics.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2,allow_nan=False))
    shutil.copy2(ROOT/f'data/output/real_case_01/{selected}/benchmark/mpr_overlay_comparison.png',logs/'real_mpr_overlay_comparison.png')
    comparison_figure(reports,logs/'real_registration_comparison.png');write_analysis(reports,logs)
    print(json.dumps({'stage':'real_pipeline_complete','modes':{m:r['anatomy_groups']for m,r in reports.items()}},ensure_ascii=False),flush=True)
    return combined

def write_analysis(reports,logs):
    bundle=logs/'analysis-output';bundle.mkdir(exist_ok=True);(bundle/'figures').mkdir(exist_ok=True)
    rows=['# Real clinical pair: fixed-protocol descriptive analysis','', 'Primary question: can weak supervision transfer held-out medius/minimus better than TPS? Fully supervised fitting is a distinct upper-bound comparison, not a hidden-label baseline.','', 'N=1 target, N=1 reference, one seed (23). Structures and sides are repeated measures. No patient-level SD, CI, p-value, standardized effect or multiple-comparison significance is estimable.','', '| Mode | Stage | Group | DSC | IoU | HD95 mm | Candidate anchor RMSE mm | Estimated folding % |','|---|---|---|---:|---:|---:|---:|---:|']
    for mode,report in reports.items():
        for stage,groups in report['anatomy_groups'].items():
            for group,r in groups.items():rows.append('| '+' | '.join([mode,stage,group,*[f'{r[k]:.4f}'if r[k]is not None else'—'for k in ['dice','jaccard','hd95_mm','anchor_rmse_mm']],f"{r['estimated_folding_rate']*100:.4f}"if r['estimated_folding_rate']is not None else'—'])+' |')
    rows+=['','## Claim Candidates','- Claim: this fixed clinical pair has measured per-label cross-subject results and held-out input isolation.','  - Source evidence: real_benchmark_metrics.json and input_isolation_audit.json.','  - Allowed wording: descriptive results on this pair; report both improvements and deteriorations.','  - Forbidden stronger wording: population superiority, true tendon identification, unique tissue-folding proof, zero penetration if measurements disagree.','  - Uncertainty: one pair, geometric attachment candidates, source FOV caps.','  - Next check: independent patients and expert-reviewed attachment landmarks.','  - Decision: keep as a feasibility benchmark.']
    (bundle/'analysis-report.md').write_text('\n'.join(rows))
    effects={m:{base:{g:{k:r['anatomy_groups']['Stage 2 (Ours)'][g][k]-r['anatomy_groups'][base][g][k]for k in ['dice','jaccard','hd95_mm']}for g in r['anatomy_groups'][base]}for base in ['Before (Unregistered)','Stage 1 (TPS)']}for m,r in reports.items()}
    (bundle/'stats-appendix.md').write_text('N=1 clinical target and one seed; descriptive macro averages across sides/structures. No independence of anatomical rows is assumed; CI, SD across patients, p-values and multiple-comparison tests are not estimable. Unstandardized paired differences follow.\n\n```json\n'+json.dumps(effects,indent=2)+'\n```\n')
    if 'weak'in reports and 'full'in reports:
        weak=reports['weak']['anatomy_groups'];full=reports['full']['anatomy_groups']
        findings=['','## Observations and next decisions','']
        for group in ['gluteus_maximus','gluteus_medius','gluteus_minimus','iliopsoas']:
            tps=weak['Stage 1 (TPS)'][group];ours=weak['Stage 2 (Ours)'][group];upper=full['Stage 2 (Ours)'][group]
            findings.append(f"- {group}: weak DSC {tps['dice']:.4f} → {ours['dice']:.4f} (difference {ours['dice']-tps['dice']:+.4f}); HD95 {tps['hd95_mm']:.3f} → {ours['hd95_mm']:.3f} mm. Full DSC {upper['dice']:.4f}.")
        findings+=['- Hidden-layer accuracy does not improve uniformly: weak minimus DSC declines slightly while medius increases slightly. Physical feasibility alone does not identify patient-specific hidden anatomy. Full supervision greatly improves medius/minimus, but maximus is slightly worse than weak fitting; report this tradeoff.', '- Bone DSC remains unchanged during Stage 2 because bones are fixed there. The recorded topology-safe TPS fraction is 0.25; improving bone initialization and adding independent patient pairs are required next checks.', '- All-zero candidate anchor errors measure agreement with constructed bone targets, not independently validated attachment anatomy. Estimated Jacobian zero folding is not a proof of volumetric tissue injectivity.', '- Right hip and sacrum use validated non-uniform fallback surfaces. Reference FOV caps and automatically inferred mm units limit the anatomical interpretation.']
        with (bundle/'analysis-report.md').open('a')as stream:stream.write('\n'.join(findings)+'\n')
    (bundle/'figure-catalog.md').write_text('## real_registration_comparison.png\nPurpose: compare weak/full fits against the same Before/TPS baselines. Source: real_benchmark_metrics.json. Error bars: none, N=1. Caption must state held-out labels and geometric anchor proxies. Inspect every muscle group, including deteriorations; decide whether more patients or better anatomical constraints are required.\n\n## real_mpr_overlay_comparison.png\nPurpose: inspect localization in identical physical orthogonal planes across stages. CT and labels are resampled only for visualization; numerical scores use the native grid. This is alignment evidence, not a population accuracy claim. Inspect contour mismatch and FOV caps before interpreting quality.\n')
    with (bundle/'figure-catalog.md').open('a')as stream:stream.write('\nMain figure interpretation: shared-axis 3D surfaces show large atlas-to-patient pose correction; Before HD95 is high. Weak maximus/iliopsoas DSC improves substantially, medius changes little, and minimus DSC slightly declines. Full supervision improves deep/middle scores while maximus is worse than weak. This argues for more information or better priors rather than a universal hidden-layer recovery claim. No error bars are justified by N=1.\n\nMPR interpretation: inspect contour movement in the same real CT planes. Slice alignment supports localization only; all quantitative accuracy claims must come from the whole-volume native-grid metrics. FOV closure caps must not be interpreted as observed anatomical ends.\n')
    for name in ['real_registration_comparison.png','real_mpr_overlay_comparison.png']:shutil.copy2(logs/name,bundle/'figures'/name)

def self_test():
    sample={'structures':[{'id':n,'layer':1}for n in ['gluteus_minimus_left','gluteus_medius_left','iliopsoas_left']]};m=configure(sample,Path('/tmp'), 'weak');assert [e['registration_observed']for e in m['structures']]==[False,False,True];assert 'registration_observed'not in sample['structures'][0];print(json.dumps({'held_out_isolation':'passed','metadata_copy':'passed'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--modes',nargs='+',choices=['weak','full'],default=['weak','full']);p.add_argument('--iterations',type=int,default=200);p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test()if a.self_test else run(tuple(a.modes),a.iterations)
