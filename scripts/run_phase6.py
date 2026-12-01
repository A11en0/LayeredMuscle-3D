"""Phase 6: independently refined articulated bones, local muscle synthesis, 3 packages.
CLI --self-test checks mode isolation; --run executes the locked real case pair.
"""
from __future__ import annotations
import argparse,copy,json,shutil,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_real_pipeline import configure,group_summary,audit_surface_contacts
from src.registration.phase2_common import load_atlas,load_bundle,load_targets
from src.registration.stage1_bone_tps import register_articulated_stage1
from src.registration.stage2_diff_refine import refine_stage2
from src.registration.export_glb import export_glb
from src.voxelize.evaluate_metrics import benchmark
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/output/phase6/real_case_01';LOGS=ROOT/'data/output/phase6_logs'

def run():
    LOGS.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    source,_=load_atlas(ROOT/'data/atlas_real/atlas_metadata.json');reports={}
    for mode in ['weak','full']:
        directory=OUT/mode;directory.mkdir(exist_ok=True);meta=configure(source,ROOT/'data/output/real_case_01_anchors',mode)
        for e in meta['structures']:e['mesh']=str(ROOT/'data/atlas_real'/e['mesh'])
        meta['phase']=6;meta['registration_protocol']['bone_model']='independent affine ICP + dense differentiable surface refinement; local weighted muscle field'
        path=directory/'atlas_metadata.json'
        if path.exists() and json.loads(path.read_text())!=meta:raise ValueError('Cached Phase 6 metadata differs')
        path.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
        stage1=OUT/'stage1'
        if not (stage1/'stage1_report.json').exists():register_articulated_stage1(path,stage1,ROOT/'data/output/phase6_bone_fit')
        stage2=directory/'stage2'
        if not (stage2/'stage2_report.json').exists():refine_stage2(path,stage1,stage2,iterations=250,learning_rate=.08,sdf_spacing=2.5,samples=768,clearance_mode='local',strict_acceptance=False,active_set=True)
        meta,atlas=load_atlas(path);meshes=load_bundle(stage2,meta)
        if not (directory/'s0001_layered.glb').exists():export_glb(meshes,meta,atlas,directory/'s0001_layered.glb')
        metrics_path=directory/'benchmark/benchmark_metrics.json'
        if metrics_path.exists():report=json.loads(metrics_path.read_text())
        else:report=benchmark(path,stage1,stage2,ROOT/'data/raw_patient/real_case_01/ct.nii.gz',directory/'benchmark',directory/'s0001_layered_muscles.nii.gz',directory/'label_map.json',strict_acceptance=False,full_roundtrip=False)
        contact_path=directory/'triangle_contact_audit.json'
        if contact_path.exists():contacts=json.loads(contact_path.read_text())
        else:
            contacts=audit_surface_contacts(meshes,meta,load_bundle(stage1,meta),json.loads((stage1/'anchor_targets.json').read_text()));contact_path.write_text(json.dumps(contacts,indent=2))
        report['surface_pair_audit']=contacts;report['anatomy_groups']=group_summary(report)
        report['acceptance']['no_protected_belly_triangle_contacts']=contacts['protected_belly_triangle_contacts']==0
        report['quality_targets']=report['acceptance'];report['integrity_acceptance']={k:report['acceptance'][k]for k in ['shape_affine_header_preserved','complete_label_set','topology_exact']}
        observed=sorted(load_targets(meta,registration_only=True));report['experiment']={'mode':mode,'iterations':250,'registration_mesh_ids':observed,'evaluation_only_mesh_ids':sorted(set(meshes)-set(observed)),'target_truth_used_to_build_atlas':False,'bone_damping':False,'active_patch_validity_gate':True,'postprocessing':'explicit non-differentiable vertex/triangle feasibility after differentiable Adam; candidate targets fixed before optimizer','anchor_target_definition':'pre-optimizer local-field candidate projected to assigned fitted bone'}
        metrics_path.write_text(json.dumps(report,ensure_ascii=False,indent=2));reports[mode]=report
    stage1=OUT/'stage1';meta,atlas=load_atlas(OUT/'weak/atlas_metadata.json');tps=OUT/'tps';tps.mkdir(exist_ok=True)
    if not (tps/'s0001_layered.glb').exists():export_glb(load_bundle(stage1,meta),meta,atlas,tps/'s0001_layered.glb')
    shutil.copy2(OUT/'weak/benchmark/stage1/labels.nii.gz',tps/'s0001_layered_muscles.nii.gz');shutil.copy2(OUT/'weak/benchmark/stage1/label_map.json',tps/'label_map.json')
    combined=copy.deepcopy(reports['weak']);combined['phase']=6
    combined['stage1_method']=json.loads((stage1/'stage1_report.json').read_text());combined['synthesis_comparison']={
        'tps':{'title':'Stage 1: Local TPS Baseline','stage':reports['weak']['stages']['Stage 1 (TPS)'],'groups':reports['weak']['anatomy_groups']['Stage 1 (TPS)']},
        **{m:{'title':m+' supervision','stage':r['stages']['Stage 2 (Ours)'],'groups':r['anatomy_groups']['Stage 2 (Ours)'],'surface_pair_audit':r['surface_pair_audit'],'experiment':r['experiment']}for m,r in reports.items()}}
    bone_values={n:r['overlap']['dice']for n,r in combined['stages']['Stage 1 (TPS)']['structures'].items()if r['layer']==0}
    combined['bone_precision']={'per_structure_dsc':bone_values,'macro_dsc':sum(bone_values.values())/len(bone_values),'target':.88,'macro_target_met':sum(bone_values.values())/len(bone_values)>.88,'all_bones_target_met':min(bone_values.values())>.88}
    combined['phase5_reference']=json.loads((ROOT/'data/output/phase5_logs/real_benchmark_metrics.json').read_text())['anatomy_groups']
    phase5=json.loads((ROOT/'data/output/phase5_logs/real_benchmark_metrics.json').read_text())
    combined['source_provenance']=phase5['source_provenance'];combined['target_provenance']=phase5['target_provenance'];combined['environment']=phase5['environment']
    combined['limitations']=['One fixed real reference-target pair; no population inference.','Automatic bone-proximity candidate anchors are not independently annotated anatomical attachment truth.','PCA UV tendon shading is illustrative; source FOV caps and reference atlas fallbacks remain.','Jacobian determinants are surface-extension estimates.','All endpoint mesh face/UV arrays are unchanged; continuous-time volumetric injectivity is not proven.']
    (LOGS/'real_benchmark_metrics.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2,allow_nan=False))
    for mode in ['tps','weak','full']:
        mode_report=copy.deepcopy(combined);mode_report['synthesis_mode']=mode;mode_report['active_stage']='Stage 1 (TPS)'if mode=='tps'else'Stage 2 (Ours)'
        if mode=='full':mode_report['stages']=reports['full']['stages'];mode_report['surface_pair_audit']=reports['full']['surface_pair_audit']
        if mode=='tps':mode_report['quality_targets']={'unrefined_baseline':False}
        (OUT/mode/'benchmark_metrics.json').write_text(json.dumps(mode_report,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(OUT/mode/'synthesis_package.zip','w',compression=zipfile.ZIP_DEFLATED)as archive:
            for name in ['s0001_layered.glb','s0001_layered_muscles.nii.gz','label_map.json','benchmark_metrics.json']:archive.write(OUT/mode/name,arcname=name)
    table=['# Phase 6 fixed-pair descriptive comparison','','One reference, one target; no patient-level CI or significance tests. Weak fitting never opens medius/minimus targets.','','| Group | Before DSC | Local TPS DSC | Weak DSC | Full DSC | Weak HD95 mm |','|---|---:|---:|---:|---:|---:|']
    for group in ['bones','gluteus_maximus','gluteus_medius','gluteus_minimus','iliopsoas']:
        v=[combined['anatomy_groups'][s][group]['dice']for s in ['Before (Unregistered)','Stage 1 (TPS)','Stage 2 (Ours)']]+[reports['full']['anatomy_groups']['Stage 2 (Ours)'][group]['dice'],combined['anatomy_groups']['Stage 2 (Ours)'][group]['hd95_mm']]
        table.append('| '+group+' | '+' | '.join(f'{x:.4f}'for x in v)+' |')
    (LOGS/'analysis-report.md').write_text('\n'.join(table)+'\n\nCandidate anchors, FOV caps and estimated Jacobians must be disclosed. Per-bone target success and any deterioration are reported in raw JSON; no universal clinical superiority claim is supported.\n')
    print(json.dumps({'stage':'phase6_complete','bone_precision':combined['bone_precision'],'groups':{m:r['anatomy_groups']['Stage 2 (Ours)']for m,r in reports.items()}}),flush=True)
    return combined
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        from scripts.run_real_pipeline import self_test
        self_test()
    else:run()
