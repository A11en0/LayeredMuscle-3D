import {chromium}from'playwright';
import assert from'node:assert/strict';
import{mkdir,writeFile,readFile}from'node:fs/promises';
import{resolve}from'node:path';
import{pathToFileURL}from'node:url';
const logs=process.env.LOGS_DIR?pathToFileURL(resolve(process.env.LOGS_DIR)+'/'):new URL('../../data/output/case_library_logs/',import.meta.url);await mkdir(logs,{recursive:true});
const launchOpts={headless:true,args:['--enable-webgl'],...(process.env.CHROME_CHANNEL?{channel:process.env.CHROME_CHANNEL}:{})};
const browser=await chromium.launch(launchOpts).catch(()=>chromium.launch({...launchOpts,channel:'chrome'}));
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1.5});page.setDefaultTimeout(45000);
const base=process.env.VIEWER_URL??'http://127.0.0.1:5174',errors=[],checks=[],cases=[];
page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
const mark=s=>{checks.push(s);console.log('PASS '+s);};
async function ready(id,count=15,mode=null){await page.waitForFunction(({id,count,mode})=>{const d=document.querySelector('[data-testid="dataset-status"]'),m=document.querySelector('[data-testid="mpr-panel"]'),seg=document.querySelector('canvas[data-segmentation-url]')?.getAttribute('data-segmentation-url')??'';return d?.getAttribute('data-dataset')===id&&d?.getAttribute('data-ready')==='true'&&d.textContent.includes(`${count} / ${count}`)&&m?.getAttribute('data-loaded')==='true'&&seg.includes('/'+id+'/')&&(!mode||(d?.getAttribute('data-synthesis-mode')===mode&&seg.includes('/'+mode+'/')));},{id,count,mode});await page.locator('[data-camera-idle="true"]').waitFor();}
function centroid(buffer,name){const size=buffer.readUInt32LE(12),gltf=JSON.parse(buffer.subarray(20,20+size)),start=20+size+8,node=gltf.nodes.find(n=>n.name===name),primitive=gltf.meshes[node.mesh].primitives[0];const accessor=i=>{const a=gltf.accessors[i],v=gltf.bufferViews[a.bufferView];return{count:a.count,offset:start+(v.byteOffset??0)+(a.byteOffset??0)};};const p=accessor(primitive.attributes.POSITION),f=accessor(primitive.indices);let volume=0,sum=[0,0,0];for(let i=0;i<f.count;i+=3){const [a,b,c]=[0,1,2].map(j=>{const id=buffer.readUInt32LE(f.offset+(i+j)*4);return[0,1,2].map(k=>buffer.readFloatLE(p.offset+(id*3+k)*4));});const v=a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]);volume+=v;sum=sum.map((s,k)=>s+v*(a[k]+b[k]+c[k])/4);}return sum.map(s=>s/volume);}
try{
 await page.goto(base);await ready('real',15,'weak');assert.equal(await page.getByRole('combobox',{name:'数据集选择'}).locator('option').count(),5);
 const realManifest=await(await page.request.get(base+'/assets/real/weak/asset_manifest.json')).json();assert.equal(realManifest.source_case_id,'s0001');
 const hashes=[realManifest.assets.find(a=>a.name==='ct.nii.gz').sha256];
 await page.getByRole('button',{name:'浏览案例库',exact:true}).click();const dialog=page.getByRole('dialog',{name:'换一个个体，探索解剖差异。'});await dialog.waitFor();assert.equal(await dialog.locator('.case-card').count(),5);await page.waitForFunction(()=>[...document.querySelectorAll('.case-card img')].every(i=>i.complete&&i.naturalWidth>0));
 await page.screenshot({path:new URL('case_library_preview.png',logs).pathname,fullPage:true});mark('five discoverable cases (3 Phase 8 registered + s0614 atlas + synthetic) and CT thumbnails');
 for(const id of ['s0004','s0006']){
  const datasetId='clinical_'+id;
  await page.getByRole('button',{name:`打开案例 ${datasetId}`,exact:true}).click();await ready(datasetId,15,'weak');
  assert.equal(await page.getByRole('combobox',{name:'合成模式选择'}).locator('option').count(),3);
  const manifest=await(await page.request.get(base+`/assets/${datasetId}/weak/asset_manifest.json`)).json();assert.equal(manifest.source_case_id,id);hashes.push(manifest.assets.find(a=>a.name==='ct.nii.gz').sha256);
  for(const mode of ['tps','full','weak']){
   await page.getByRole('combobox',{name:'合成模式选择',exact:true}).selectOption(mode);await ready(datasetId,15,mode);
  }
  await page.getByRole('button',{name:'Research Inspector',exact:true}).click();await page.getByRole('region',{name:'论文基准定量看板'}).waitFor();
  await page.getByRole('columnheader',{name:'Weakly-Sup',exact:true}).waitFor();await page.getByRole('columnheader',{name:'Fully-Sup',exact:true}).waitFor();
  assert.equal((await page.getByTestId('belly-metric').innerText()).replace(/\s/g,''),'0.0%');
  const download=page.waitForEvent('download');await page.getByRole('link',{name:'下载合成数据包',exact:true}).click();const file=await download;const bytes=await readFile(await file.path());assert.equal(bytes.readUInt32LE(0),0x04034b50);assert.ok(bytes.includes(Buffer.from('label_map.json')));
  await page.getByRole('button',{name:'重置视图',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();await page.mouse.move(320,90);
  await page.screenshot({path:new URL(`${id}_research_preview.png`,logs).pathname,fullPage:true});
  await page.getByRole('button',{name:'聚焦 左臀小肌',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();
  const buffer=await(await page.request.get(base+`/assets/${datasetId}/weak/s0001_layered.glb`)).body(),expected=centroid(buffer,'gluteus_minimus_left');
  await page.waitForFunction(expected=>{const p=document.querySelector('canvas[data-crosshair-mm]')?.getAttribute('data-crosshair-mm');return p&&expected.every((n,i)=>Math.abs(n-Number(p.split(',')[i]))<.001);},expected);
  cases.push({id,kind:'phase8_registered',modes:['tps','weak','full'],expected_ras_mm:expected,ct_sha256:hashes.at(-1)});
  await page.getByRole('button',{name:'浏览案例库',exact:true}).click();
 }
 mark('s0004 and s0006 upgraded to multi-mode Phase 8 registered cases with TPS/Weak/Full switching, metrics, ZIP download and verified RAS centroids');
 await page.getByRole('button',{name:'打开案例 clinical_s0614',exact:true}).click();await ready('clinical_s0614',15);
 assert.equal(await page.getByRole('combobox',{name:'合成模式选择'}).count(),0);
 const refManifest=await(await page.request.get(base+'/assets/clinical_s0614/asset_manifest.json')).json();assert.equal(refManifest.source_case_id,'s0614');hashes.push(refManifest.assets.find(a=>a.name==='ct.nii.gz').sha256);
 await page.getByRole('button',{name:'Research Inspector',exact:true}).click();await page.getByRole('region',{name:'真实分割参考信息'}).waitFor();assert.equal(await page.getByRole('table').count(),0);await page.getByText('此病例尚未运行跨个体配准',{exact:false}).waitFor();
 await page.getByRole('button',{name:'聚焦 左臀小肌',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();
 const refBuffer=await(await page.request.get(base+'/assets/clinical_s0614/s0001_layered.glb')).body(),refExpected=centroid(refBuffer,'gluteus_minimus_left');
 await page.waitForFunction(expected=>{const p=document.querySelector('canvas[data-crosshair-mm]')?.getAttribute('data-crosshair-mm');return p&&expected.every((n,i)=>Math.abs(n-Number(p.split(',')[i]))<.001);},refExpected);
 cases.push({id:'s0614',kind:'segmentation_reference',expected_ras_mm:refExpected,ct_sha256:hashes.at(-1)});
 assert.equal(new Set(hashes).size,4);mark('four distinct clinical CTs (s0001, s0004, s0006, s0614) verified with s0614 preserved as atlas reference');
 await page.getByRole('button',{name:'浏览案例库',exact:true}).click();
 await page.getByRole('button',{name:'打开案例 real',exact:true}).click();await ready('real',15,'weak');assert.equal(await page.getByRole('combobox',{name:'合成模式选择'}).locator('option').count(),3);await page.getByRole('columnheader',{name:'Weakly-Sup',exact:true}).waitFor();mark('returning to s0001 restores its synthesis controls and Phase 8 metrics');
 await page.setViewportSize({width:390,height:844});await page.getByRole('button',{name:'浏览案例库',exact:true}).click();assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);await page.getByRole('button',{name:'打开案例 clinical_s0006',exact:true}).click();await ready('clinical_s0006',15,'weak');await page.getByRole('button',{name:'Clinical Studio',exact:true}).click();assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);mark('mobile case picker and registered Studio fit without horizontal overflow');
 assert.deepEqual(errors,[]);await writeFile(new URL('browser_smoke.json',logs),JSON.stringify({checks,cases,errors,screenshots:['case_library_preview.png','s0004_research_preview.png','s0006_research_preview.png']},null,2));
}catch(error){console.error(error);await writeFile(new URL('browser_failure.json',logs),JSON.stringify({error:String(error),checks,errors},null,2));await page.screenshot({path:new URL('browser_failure.png',logs).pathname,timeout:10000}).catch(()=>{});process.exitCode=1;}finally{await browser.close();}
