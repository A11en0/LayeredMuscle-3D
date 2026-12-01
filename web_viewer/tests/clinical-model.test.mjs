// Verify atlas segmentation reference contract and Phase 8 multi-case registered benchmarks.
import { readFileSync, existsSync } from 'node:fs';
import { describe,expect,it } from 'vitest';
import { activeStage, validateDataset } from '../src/model.ts';

const REQUIRED_BUNDLE_FILES=['asset_manifest.json','label_map.json','benchmark_metrics.json'];
const hasAssetBundle=(relDir)=>REQUIRED_BUNDLE_FILES.every((name)=>existsSync(new URL(`../public/assets/${relDir}/${name}`,import.meta.url)));

describe('clinical dataset contracts (Phase 8 multi-case + s0614 atlas reference)',()=>{
  it.skipIf(!hasAssetBundle('clinical_s0614'))('loads s0614 as an atlas segmentation reference without invented accuracy',()=>{
    const read=(name)=>JSON.parse(readFileSync(new URL(`../public/assets/clinical_s0614/${name}`,import.meta.url),'utf8'));
    const manifest=read('asset_manifest.json'),labels=read('label_map.json'),benchmark=read('benchmark_metrics.json');
    const dataset=validateDataset(manifest,labels,benchmark);
    expect(dataset.manifest.source_case_id).toBe('s0614');
    expect(Object.keys(dataset.benchmark.stages)).toEqual(['Reference Segmentation']);
    expect(activeStage(dataset).summary.bones.dice).toBeNull();
    expect(()=>validateDataset({...manifest,kind:'synthesis_benchmark'},labels,benchmark)).toThrow('病例类型声明不一致');
  });

  for(const [datasetId, caseId] of [['real','s0001'],['clinical_s0004','s0004'],['clinical_s0006','s0006']]){
    for(const mode of ['tps','weak','full']){
      it.skipIf(!hasAssetBundle(`${datasetId}/${mode}`))(`loads ${caseId} (${mode}) as a Phase 8 registered benchmark`,()=>{
        const read=(name)=>JSON.parse(readFileSync(new URL(`../public/assets/${datasetId}/${mode}/${name}`,import.meta.url),'utf8'));
        const manifest=read('asset_manifest.json'),labels=read('label_map.json'),benchmark=read('benchmark_metrics.json');
        const dataset=validateDataset(manifest,labels,benchmark);
        expect(dataset.manifest.synthetic).toBe(false);
        expect(dataset.manifest.source_case_id).toBe(caseId);
        expect(dataset.manifest.synthesis_mode).toBe(mode);
        expect(Object.keys(dataset.benchmark.synthesis_comparison ?? {}).sort()).toEqual(['full','tps','weak']);
        expect(activeStage(dataset).summary.bones.dice).toBeGreaterThan(0.9);
        if(mode!=='tps'){
          expect(activeStage(dataset).attachment_zones.belly_any_penetration_ratio).toBe(0);
          expect(dataset.benchmark.surface_pair_audit?.protected_belly_triangle_contacts).toBe(0);
        }
      });
    }
  }
});
