"""Phase 2 orchestration and measured Before/TPS/Ours ablation report. --self-test."""
from __future__ import annotations
import argparse
import json
from importlib.metadata import version
from pathlib import Path
import numpy as np
from src.geometry import assert_topology,topology,intersections
from src.preprocess.extract_patient_anchors import check_closed
from src.registration.phase2_common import (load_atlas,load_bundle,load_targets,signatures,surface_chamfer,penetration_report)
from src.registration.export_glb import export_glb,verify_glb
from src.registration.stage2_diff_refine import attachment_weights,attachment_pair_contacts,attachment_zone_report


def report_registration(metadata='data/atlas/atlas_metadata.json',stage1='data/output/phase2_stage1',stage2='data/output/phase2_stage2',logs='data/output/phase2_logs',glb='data/output/s0001_layered.glb'):
    meta,atlas=load_atlas(metadata);targets=load_targets(meta);entries={e['id']:e for e in meta['structures']}
    stages={'Before':atlas,'Stage 1 (TPS)':load_bundle(stage1,meta),'Stage 2 (Ours)':load_bundle(stage2,meta)}
    report={'coordinate_system':'RAS+_mm','synthetic':meta['synthetic'],'iterations':json.loads((Path(stage2)/'stage2_report.json').read_text())['iterations'],
            'chamfer_definition':'Symmetric mean point-to-triangle surface distance in mm; 2048 deterministic area-uniform queries per surface. Unsquared.',
            'stages':{},'limitations':['Synthetic primitive atlas and Phase 1 geometry; not anatomical or clinical validation.',
                                      'Vertex penetration ratio does not prove absence of intersecting triangles or continuous-time injectivity.',
                                      'Layer 2 has no observed segmentation; its Chamfer is null, not a measured fit.',
                                      'Raw GLB positions use RAS+ millimeter numbers with identity nodes; consumers must honor metadata and Z-up.']}
    report['environment']={name:version(name) for name in ['torch','pygltflib','numpy','scipy','trimesh','open3d','nibabel','scikit-image']}
    for label,meshes in stages.items():
        distances={n:surface_chamfer(m,targets[n]) if n in targets else None for n,m in meshes.items()}
        bones=[v for n,v in distances.items() if entries[n]['layer']==0 and v is not None]
        muscles=[v for n,v in distances.items() if entries[n]['layer']>0 and v is not None]
        checks={}
        for n,m in meshes.items():
            assert_topology(m,topology(atlas[n]))
            signature=signatures(m);reference=signatures(atlas[n])
            checks[n]={'vertex_count_equal':len(m.vertices)==len(atlas[n].vertices),'faces_hash_equal':signature['faces_sha256']==reference['faces_sha256'],
                       'uv_exact':bool(np.array_equal(m.visual.uv,atlas[n].visual.uv)), 'faces_sha256':signature['faces_sha256'],'uv_sha256':signature['uv_sha256']}
        report['stages'][label]={'surface_chamfer_mm':distances,'mean_bone_chamfer_mm':float(np.mean(bones)),
                                'mean_coarse_muscle_chamfer_mm':float(np.mean(muscles)), 'penetration':penetration_report(meshes,meta),
                                'topology':checks,'topology_100_percent':all(c['vertex_count_equal'] and c['faces_hash_equal'] and c['uv_exact'] for c in checks.values())}
    final=stages['Stage 2 (Ours)']
    solver=json.loads((Path(stage2)/'stage2_report.json').read_text())
    report['stage2_solver']={k:v for k,v in solver.items() if k!='loss_history'}
    adam_meshes=load_bundle(Path(stage2)/'adam_only',meta)
    attachments=json.loads((Path(stage1)/'anchor_targets.json').read_text())
    report['anchor_evaluation_mm']={}
    for name,attachment in attachments.items():
        index=attachment['indices'];target=np.array(attachment['target_ras_mm'])
        report['anchor_evaluation_mm'][name]={
            label:float(np.sqrt(np.mean(np.sum((meshes[name].vertices[index]-target)**2,axis=1))))
            for label,meshes in [('stage1',stages['Stage 1 (TPS)']),('adam_only',adam_meshes),('final_after_clearance',final)]}
    report['anchor_note']='Targets unchanged. Phase 2.5 uses a fixed TPS-space blend mask and topology-checked biharmonic pullback; actual origin/insertion RMSE is reported.' if solver.get('phase2_5') else 'Anchor loss is soft; clearance projection may increase error.'
    if solver.get('phase2_5'):
        report['phase2_5']=solver['phase2_5']
        report['attachment_zone_metrics']=attachment_zone_report(final,meta,stages['Stage 1 (TPS)'],attachments)
        report['attachment_pair_contacts']={}
    report['adam_only_surface_chamfer_mm']={n:surface_chamfer(m,targets[n]) if n in targets else None for n,m in adam_meshes.items()}
    report['final_pair_geometry_checks']={}
    for outer in final:
        if not entries[outer]['layer']:continue
        for inner in final:
            if entries[inner]['layer']>=entries[outer]['layer']:continue
            report['final_pair_geometry_checks'][f'{inner} -> {outer}']=intersections(final[inner],final[outer])
            if solver.get('phase2_5'):
                weights=attachment_weights(stages['Stage 1 (TPS)'][outer].vertices,attachments[outer]['indices'])
                report['attachment_pair_contacts'][f'{inner} -> {outer}']=attachment_pair_contacts(final[inner],final[outer],weights)
    report['final_surface_checks']={n:check_closed(m,n) for n,m in final.items()}
    report['target_reference_penetration']=penetration_report(targets,meta)
    report['target_reference_note']='Phase 1 coarse masks overlap bones/other coarse muscles; fit and nonpenetration can conflict. This is measured, not silently repaired.'
    report['acceptance']={'stage2_penetration_below_0_5_percent':report['stages']['Stage 2 (Ours)']['penetration']['any_penetration_ratio']<.005,
                          'topology_uv_exact_all_stages':all(s['topology_100_percent'] for s in report['stages'].values()),
                          'no_final_self_intersections':all(not c['self_intersecting'] for c in report['final_surface_checks'].values()),
                          'no_final_pair_surface_contacts_or_containment':all(not c['triangle_contacts'] and not c['solid_containment'] for c in report['final_pair_geometry_checks'].values())}
    if solver.get('phase2_5'):
        # Actual attachment/transition contacts remain in the report. They are
        # not relabeled as a globally contact-free mesh after intentional bone attachment.
        report['acceptance'].pop('no_final_pair_surface_contacts_or_containment')
        report['acceptance'].update(all_anchor_rmse_below_1mm=all(v['final_after_clearance']<1 for v in report['anchor_evaluation_mm'].values()),
                                    belly_penetration_zero=report['attachment_zone_metrics']['belly_any_penetration_ratio']==0,
                                    no_protected_belly_triangle_contacts=all(v['protected_belly_triangle_contacts']==0 for v in report['attachment_pair_contacts'].values()))
    if all(report['acceptance'].values()):
        report['glb_validation']=verify_glb(glb,final,meta,atlas) if Path(glb).exists() else export_glb(final,meta,atlas,glb)
    logdir=Path(logs);logdir.mkdir(parents=True,exist_ok=True)
    (logdir/'registration_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    make_comparison(stages,targets,meta,report,logdir/'registration_comparison.png')
    print(json.dumps({'stage':'ablation_report','acceptance':report['acceptance'],'metrics':{k:{'bone_mm':s['mean_bone_chamfer_mm'],'muscle_mm':s['mean_coarse_muscle_chamfer_mm'],'penetration_percent':s['penetration']['any_penetration_ratio']*100} for k,s in report['stages'].items()}}),flush=True)
    if not all(report['acceptance'].values()):raise RuntimeError('Phase 2 acceptance failed; inspect measured report')
    return report


def make_comparison(stages,targets,meta,report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(16,9),layout='constrained');entries={e['id']:e for e in meta['structures']}
    bounds=np.array([m.bounds for group in stages.values() for m in group.values()]);center=(bounds[:,0].min(0)+bounds[:,1].max(0))/2;radius=np.ptp(bounds.reshape(-1,3),axis=0).max()/2
    for index,(name,meshes) in enumerate(stages.items()):
        ax=fig.add_subplot(2,3,index+1,projection='3d')
        for n,m in meshes.items():
            points=m.vertices[::max(1,len(m.vertices)//400)]
            ax.scatter(*points.T,s=1.5,color=['#aba58b','#71466d','#b36860','#dca28b'][entries[n]['layer']])
        ax.set(xlabel='R (mm)',ylabel='A (mm)',zlabel='S (mm)',title=name)
        ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius);ax.set_box_aspect((1,1,1))
    labels=['Before','TPS','Ours'];x=np.arange(3)
    ax=fig.add_subplot(2,3,4)
    for offset,key,title in [(-.18,'mean_bone_chamfer_mm','Bones'),(.18,'mean_coarse_muscle_chamfer_mm','Observed muscles')]:
        ax.bar(x+offset,[s[key] for s in report['stages'].values()],width=.36,label=title)
    ax.set(xticks=x,xticklabels=labels,ylabel='Surface Chamfer (mm)',title='Measured target fit');ax.legend()
    ax=fig.add_subplot(2,3,5);values=[s['penetration']['any_penetration_ratio']*100 for s in report['stages'].values()]
    ax.bar(labels,values,color=['#928b7c','#b37878','#4c9986']);ax.set_ylim(0,max(values)*1.22+.3);ax.axhline(.5,color='red',linestyle='--',label='0.5% threshold');ax.set(ylabel='Penetrating muscle vertices (%)',title='Bone + inter-layer penetration');ax.legend()
    for i,v in enumerate(values):ax.text(i,v+.25,f'{v:.3f}%',ha='center')
    ax=fig.add_subplot(2,3,6);ax.axis('off')
    ax.text(0,1,'Fixed topology verification\n\nAll stages: vertex counts identical\nF connectivity hashes identical\nUV arrays exactly identical\n\nGLB: 4 groups, bilingual extras\nNormals + exact UV/index roundtrip\n\nSynthetic geometry only\nLayer 2: no ground-truth score\nOurs includes explicit clearance projection\nIndependent triangle + containment checks',va='top',fontsize=11)
    fig.suptitle('LayeredMuscle-3D / Phase 2 measured ablation',fontsize=17);fig.savefig(path,dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',default='data/atlas/atlas_metadata.json');p.add_argument('--stage1',default='data/output/phase2_stage1');p.add_argument('--stage2',default='data/output/phase2_stage2');p.add_argument('--logs',default='data/output/phase2_logs');p.add_argument('--glb',default='data/output/s0001_layered.glb');p.add_argument('--self-test',action='store_true');p.add_argument('--run',action='store_true',help='Prepare missing atlas/stages, then measure report');a=p.parse_args()
    if a.self_test:
        from src.registration.stage1_bone_tps import self_test as tps_test
        from src.registration.stage2_diff_refine import self_test as torch_test
        tps_test();torch_test();return
    if a.run:
        from src.preprocess.prepare_atlas import prepare_atlas
        from src.registration.stage1_bone_tps import register_stage1
        from src.registration.stage2_diff_refine import refine_stage2
        if not Path(a.metadata).exists():prepare_atlas(output=Path(a.metadata).parent)
        if not Path(a.stage1).exists():register_stage1(a.metadata,a.stage1)
        if not Path(a.stage2).exists():refine_stage2(a.metadata,a.stage1,a.stage2)
    report_registration(a.metadata,a.stage1,a.stage2,a.logs,a.glb)


if __name__=='__main__':main()
