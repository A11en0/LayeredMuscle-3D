"""Copy validated backend assets into the Vite public directory.
Standard-library only: works with system Python, from any working directory.
Run --check to detect stale/missing files; --self-test exercises an isolated sync.
Pass --allow-synthetic-only to explicitly sync only the synthetic quickstart benchmark.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCES={
    'ct.nii.gz':'data/raw_patient/s0001/ct.nii.gz',
    's0001_layered.glb':'data/output/s0001_layered.glb',
    's0001_layered_muscles.nii.gz':'data/output/s0001_layered_muscles.nii.gz',
    'label_map.json':'data/output/label_map.json',
    'benchmark_metrics.json':'data/output/phase3_logs/benchmark_metrics.json',
}
REAL_SOURCES={
    'ct.nii.gz':'data/raw_patient/real_case_01/ct.nii.gz',
    's0001_layered.glb':'data/output/real_case_01/weak/s0001_layered.glb',
    's0001_layered_muscles.nii.gz':'data/output/real_case_01/weak/s0001_layered_muscles.nii.gz',
    'label_map.json':'data/output/real_case_01/weak/label_map.json',
    'benchmark_metrics.json':'data/output/phase5_logs/real_benchmark_metrics.json',
}
GROUPS=['Bones','Layer_1_Deep','Layer_2_Mid','Layer_3_Superficial']


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def read_glb_json(path):
    with Path(path).open('rb') as stream:
        header=stream.read(12)
        magic,version,length=struct.unpack('<III',header)
        if magic!=0x46546C67 or version!=2 or length!=Path(path).stat().st_size:raise ValueError('Invalid GLB 2.0 header')
        size,kind=struct.unpack('<II',stream.read(8))
        if kind!=0x4E4F534A:raise ValueError('GLB JSON chunk missing')
        return json.loads(stream.read(size))


def validate_sources(root,sources=SOURCES,asset_base="/assets"):
    for name,relative in sources.items():
        if not (root/relative).is_file():
            raise FileNotFoundError(
                f'{name}: run scripts/quickstart_demo.py or the backend pipeline first; missing {root/relative}'
            )
    label_map=json.loads((root/sources['label_map.json']).read_text())
    benchmark=json.loads((root/sources['benchmark_metrics.json']).read_text())
    if label_map.get('coordinate_system')!='RAS+_mm' or benchmark.get('coordinate_system')!='RAS+_mm':raise ValueError('Assets must declare RAS+_mm')
    if not all(benchmark.get('integrity_acceptance',benchmark.get('acceptance',{})).values()) or not benchmark.get('integrity_acceptance',benchmark.get('acceptance')):raise ValueError('Phase 3 acceptance checks are incomplete')
    gltf=read_glb_json(root/sources['s0001_layered.glb'])
    nodes=gltf['nodes'];roots=gltf['scenes'][gltf.get('scene',0)]['nodes']
    if [nodes[i]['name'] for i in roots]!=GROUPS:raise ValueError('GLB layer hierarchy differs from contract')
    structures={e['id']:e for e in label_map['structures']};found=set()
    for layer,index in enumerate(roots):
        for child in nodes[index].get('children',[]):
            node=nodes[child];name=node['name']
            if name in found or name not in structures:raise ValueError('Duplicate/unmapped GLB structure')
            if node.get('extras',{}).get('layer')!=layer or structures[name]['layer']!=layer:raise ValueError('GLB/label layer mismatch')
            primitive=gltf['meshes'][node['mesh']]['primitives'][0]
            if not all(k in primitive['attributes'] for k in ('POSITION','NORMAL','TEXCOORD_0')):raise ValueError('GLB attributes missing')
            found.add(name)
    if found!=set(structures):raise ValueError('GLB and segmentation label sets differ')
    m=benchmark['ct_affine']
    voxel_volume=abs(m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
    return {'schema_version':1,'asset_base':asset_base,'case_id':benchmark['case_id'],'coordinate_system':'RAS+_mm',
            'kind':benchmark.get('kind','synthesis_benchmark'),'source_case_id':benchmark.get('target_case_id') or benchmark.get('target_provenance',{}).get('source_case_id') or benchmark.get('source_case_id') or benchmark['case_id'],
            'synthetic':bool(benchmark['synthetic']),'groups':GROUPS,'structures':len(found),
            'voxel_volume_mm3':voxel_volume,'synthesis_mode':benchmark.get('synthesis_mode','weak'),
            'package_url':f'{asset_base}/synthesis_package.zip',
            'assets':[{'name':name,'url':f'{asset_base}/{name}','bytes':(root/relative).stat().st_size,
                       'sha256':sha256(root/relative),'source':relative} for name,relative in sources.items()]}


def sync_assets(root=ROOT,destination=None,check=False,sources=SOURCES,asset_base="/assets"):
    root=Path(root).resolve();destination=Path(destination) if destination else root/'web_viewer/public/assets'
    manifest=validate_sources(root,sources,asset_base)
    if check:
        for item in manifest['assets']:
            target=destination/item['name']
            if not target.is_file() or sha256(target)!=item['sha256']:raise ValueError(f'Stale/missing web asset: {target}')
        existing=json.loads((destination/'asset_manifest.json').read_text())
        if existing!=manifest:raise ValueError('Asset manifest is stale')
    else:
        destination.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.phase4-assets-',dir=destination.parent) as directory:
            staging=Path(directory)
            for name,relative in sources.items():shutil.copy2(root/relative,staging/name)
            (staging/'asset_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
            for name in [*sources,'asset_manifest.json']:os.replace(staging/name,destination/name)
    package=destination/'synthesis_package.zip'
    if check:
        if not package.is_file():raise ValueError('Synthesis package missing')
        with zipfile.ZipFile(package)as archive:
            for name in ['s0001_layered.glb','s0001_layered_muscles.nii.gz','label_map.json','benchmark_metrics.json']:
                if hashlib.sha256(archive.read(name)).hexdigest()!=sha256(root/sources[name]):raise ValueError('Stale synthesis package')
    else:
        with zipfile.ZipFile(package.with_suffix('.partial'),'w',compression=zipfile.ZIP_DEFLATED)as archive:
            for name in ['s0001_layered.glb','s0001_layered_muscles.nii.gz','label_map.json','benchmark_metrics.json']:archive.write(root/sources[name],arcname=name)
        os.replace(package.with_suffix('.partial'),package)
    print(json.dumps({'stage':'sync_web_assets','mode':'check' if check else 'copy','assets':len(sources),
                      'structures':manifest['structures'],'synthetic':manifest['synthetic'],'destination':str(destination)}))
    return manifest


def sync_registered_case(root,base,dataset_id,case_id,raw_dir,case_dir,check,title,description,preview_src=None):
    modes=[]
    titles={'full':'Fully-Supervised Synthesis','weak':'Weakly-Supervised Synthesis','tps':'Stage 1: Local TPS Baseline'}
    asset_root=f'/assets/{dataset_id}'
    rel_dir=case_dir.relative_to(root)
    for mode in ['full','weak','tps']:
        glb_name=f'{case_id}_layered.glb' if (case_dir/mode/f'{case_id}_layered.glb').is_file() else 's0001_layered.glb'
        nii_name=f'{case_id}_layered_muscles.nii.gz' if (case_dir/mode/f'{case_id}_layered_muscles.nii.gz').is_file() else 's0001_layered_muscles.nii.gz'
        sources={
            'ct.nii.gz':f'data/raw_patient/{raw_dir}/ct.nii.gz',
            's0001_layered.glb':f'{rel_dir}/{mode}/{glb_name}',
            's0001_layered_muscles.nii.gz':f'{rel_dir}/{mode}/{nii_name}',
            'label_map.json':f'{rel_dir}/{mode}/label_map.json',
            'benchmark_metrics.json':f'{rel_dir}/{mode}/benchmark_metrics.json',
        }
        sync_assets(root,base/dataset_id/mode,check=check,sources=sources,asset_base=f'{asset_root}/{mode}')
        modes.append({'id':mode,'title':titles[mode],'base':f'{asset_root}/{mode}','package':f'{asset_root}/{mode}/synthesis_package.zip'})
        if mode=='weak':sync_assets(root,base/dataset_id,check=check,sources=sources,asset_base=asset_root)
    card={'id':dataset_id,'title':title,'base':asset_root,'synthetic':False,'source_case_id':case_id,'description':description,'defaultMode':'weak','modes':modes}
    if preview_src and preview_src.exists():
        target=base/dataset_id/'preview.png'
        if check:
            if not target.exists() or sha256(target)!=sha256(preview_src):raise ValueError('Stale case thumbnail')
        else:shutil.copy2(preview_src,target)
        card['preview']=f'{asset_root}/preview.png'
    return card


def _require_complete_tri_mode(case_dir,case_id,label):
    if not case_dir.is_dir():return False
    missing=[mode for mode in ['tps','weak','full'] if not (case_dir/mode/'benchmark_metrics.json').is_file()]
    if missing:
        raise FileNotFoundError(
            f'Incomplete {label} clinical outputs for {case_id} in {case_dir} (missing modes: {", ".join(missing)}); '
            'repair clinical outputs or pass --allow-synthetic-only'
        )
    return True


def sync_all(root=ROOT,check=False,allow_synthetic_only=False):
    root=Path(root).resolve();base=root/'web_viewer/public/assets'
    # Keep the original Phase 4 URLs for reproducibility of earlier tests.
    sync_assets(root,check=check)
    sync_assets(root,base/'synthetic',check=check,asset_base='/assets/synthetic')
    datasets=[{'id':'synthetic','title':'Synthetic Validation Benchmark','base':'/assets/synthetic','synthetic':True}]
    if not allow_synthetic_only:
        phase8=root/'data/output/phase8_ablation'
        phase6=root/'data/output/phase6/real_case_01'
        real_case_dir=root/'data/output/real_case_01'
        registered_cases=set()
        if _require_complete_tri_mode(phase8/'s0001','s0001','Phase 8'):
            datasets.insert(0,sync_registered_case(root,base,'real','s0001','real_case_01',phase8/'s0001',check,
                                                   'Real Clinical CT: s0001','TPS / 弱监督 / 全监督 · s0614 → s0001 (Phase 8)'))
            registered_cases.add('s0001')
        elif _require_complete_tri_mode(phase6,'s0001','Phase 6'):
            datasets.insert(0,sync_registered_case(root,base,'real','s0001','real_case_01',phase6,check,
                                                   'Real Clinical CT: s0001','TPS / 弱监督 / 全监督 · s0614 → s0001'))
            registered_cases.add('s0001')
        elif real_case_dir.is_dir():
            missing=[p for p in REAL_SOURCES.values() if not (root/p).is_file()]
            if missing:
                raise FileNotFoundError(
                    f'Incomplete Phase 5 real clinical outputs in {real_case_dir} (missing: {", ".join(missing)}); '
                    'repair clinical outputs or pass --allow-synthetic-only'
                )
            sync_assets(root,base/'real',check=check,sources=REAL_SOURCES,asset_base='/assets/real')
            datasets.insert(0,{'id':'real','title':'Real Clinical CT (Pelvis & Hip Layers)','base':'/assets/real','synthetic':False})
        for case_id in ['s0004','s0006']:
            case_dir=phase8/case_id
            if _require_complete_tri_mode(case_dir,case_id,'Phase 8'):
                preview=root/'data/output/clinical_examples'/case_id/'preview.png'
                card=sync_registered_case(root,base,f'clinical_{case_id}',case_id,case_id,case_dir,check,
                                          f'Real Clinical CT: {case_id}',f'TPS / 弱监督 / 全监督 · s0614 → {case_id} (Phase 8)',preview)
                datasets.insert(len(datasets)-1,card)
                registered_cases.add(case_id)
        examples_dir=root/'data/output/clinical_examples'
        if examples_dir.is_dir():
            for directory in sorted(examples_dir.glob('s*/')):
                if directory.name in registered_cases:continue
                if not (directory/'benchmark_metrics.json').is_file():
                    raise FileNotFoundError(
                        f'Incomplete clinical browsing example in {directory}: missing benchmark_metrics.json; '
                        'repair clinical outputs or pass --allow-synthetic-only'
                    )
                report=json.loads((directory/'benchmark_metrics.json').read_text())
                if report.get('kind')!='segmentation_reference' or report.get('synthetic')is not False:
                    raise ValueError('Clinical browsing example must be an explicit real segmentation reference')
                case_id=report['case_id']
                if directory.name!=case_id:raise ValueError('Clinical example directory/identity mismatch')
                dataset_id=f'clinical_{case_id}';asset_base=f'/assets/{dataset_id}'
                raw='s_atlas_ref'if case_id=='s0614'else case_id
                sources={'ct.nii.gz':f'data/raw_patient/{raw}/ct.nii.gz',**{name:str((directory/name).relative_to(root))for name in ['s0001_layered.glb','s0001_layered_muscles.nii.gz','label_map.json','benchmark_metrics.json']}}
                sync_assets(root,base/dataset_id,check=check,sources=sources,asset_base=asset_base)
                card={'id':dataset_id,'title':f'Real CT: {case_id} · 真实分割参考','base':asset_base,'synthetic':False,'kind':'segmentation_reference','source_case_id':case_id,'description':'图谱源个体 · 原始分割参考'if case_id=='s0614'else'独立临床个体 · 原始分割参考'}
                if(directory/'preview.png').exists():
                    target=base/dataset_id/'preview.png'
                    if check:
                        if not target.exists()or sha256(target)!=sha256(directory/'preview.png'):raise ValueError('Stale case thumbnail')
                    else:shutil.copy2(directory/'preview.png',target)
                    card['preview']=f'{asset_base}/preview.png'
                datasets.insert(len(datasets)-1,card)
    registry={'schema_version':1,'default':datasets[0]['id'],'datasets':datasets}
    if check:
        if json.loads((base/'datasets.json').read_text())!=registry:raise ValueError('Dataset registry is stale')
    else:(base/'datasets.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2))
    return registry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify synced web assets and dataset registry without modifying files')
    parser.add_argument('--root',type=Path,default=ROOT,help='Repository root containing data/ and web_viewer/')
    parser.add_argument('--allow-synthetic-only',action='store_true',help='Sync only the synthetic benchmark assets, ignoring clinical output directories')
    parser.add_argument('--self-test',action='store_true',help='Run an isolated sync and verification check')
    args=parser.parse_args()
    if args.self_test:
        with tempfile.TemporaryDirectory() as directory:
            result=sync_assets(root=args.root,destination=Path(directory)/'assets')
            sync_assets(root=args.root,destination=Path(directory)/'assets',check=True)
            assert result['structures']==10 and len(result['assets'])==5
    else:
        sync_all(root=args.root,check=args.check,allow_synthetic_only=args.allow_synthetic_only)


if __name__=='__main__':main()
