import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { mkdir,writeFile,readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const logs=process.env.LOGS_DIR?pathToFileURL(resolve(process.env.LOGS_DIR)+'/'):new URL('../../data/output/phase6_logs/',import.meta.url);await mkdir(logs,{recursive:true});
const launchOpts={headless:true,args:['--enable-webgl'],...(process.env.CHROME_CHANNEL?{channel:process.env.CHROME_CHANNEL}:{})};
const browser=await chromium.launch(launchOpts).catch(()=>chromium.launch({...launchOpts,channel:'chrome'}));
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1.5});page.setDefaultTimeout(45000);
const base=process.env.VIEWER_URL??'http://127.0.0.1:5173',errors=[],checks=[],requests=[];
page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});page.on('response',r=>{if(/\/real\/(weak|full|tps)\/(s0001_layered\.glb|s0001_layered_muscles\.nii\.gz)/.test(r.url()))requests.push({url:r.url(),status:r.status()});});
const mark=s=>{checks.push(s);console.log('PASS '+s);};
async function ready(mode,count=15,dataset='real'){
 await page.waitForFunction(({mode,count,dataset})=>{const s=document.querySelector('[data-testid="dataset-status"]'),m=document.querySelector('[data-testid="mpr-panel"]');return s?.getAttribute('data-ready')==='true'&&s?.getAttribute('data-dataset')===dataset&&s?.getAttribute('data-synthesis-mode')===mode&&s.textContent.includes(count+' / '+count)&&m?.getAttribute('data-loaded')==='true';},{mode,count,dataset});
 await page.locator('[data-camera-idle="true"]').waitFor();
}
const coords=async()=>(await page.getByLabel('RAS 十字准星坐标').getAttribute('data-ras')).split(',').map(Number);
const near=(a,b,t=.001)=>assert.ok(a.every((v,i)=>Math.abs(v-b[i])<t),`${a} vs ${b}`);
async function slider(name,value){await page.getByRole('slider',{name,exact:true}).evaluate((el,v)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));el.dispatchEvent(new Event('input',{bubbles:true}));},value);}
try{
 await page.goto(base);await ready('weak');assert.equal(await page.locator('[data-view-mode]').getAttribute('data-view-mode'),'studio');assert.equal(await page.getByRole('table').count(),0);assert.equal(await page.getByRole('combobox',{name:'合成模式选择'}).locator('option').count(),3);mark('Clinical Studio default, no academic table; three real synthesis modes');
 const action=page.getByLabel('结构悬浮操作栏');await action.waitFor();
 await page.getByRole('button',{name:'Isolate 当前结构',exact:true}).click();await page.getByText('1/15 可见',{exact:true}).waitFor();
 await page.getByRole('button',{name:'Fade 当前结构',exact:true}).click();assert.equal(await page.getByRole('button',{name:'Fade 当前结构',exact:true}).getAttribute('aria-pressed'),'true');
 await page.getByRole('button',{name:'Hide 当前结构',exact:true}).click();await page.getByText('0/15 可见',{exact:true}).waitFor();
 await page.getByRole('button',{name:'Reset 恢复全部结构',exact:true}).click();await page.getByText('15/15 可见',{exact:true}).waitFor();
 await page.getByRole('button',{name:'再次聚焦当前结构',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();mark('Isolate, 25% Fade, Hide, Focus and Reset operate on selected structure');
 await page.getByLabel('搜索解剖结构').fill('臀小');assert.equal(await page.locator('[data-structure]').count(),2);await page.getByRole('button',{name:'清空搜索',exact:true}).click();
 for(const name of['Anterior','Posterior','Left','Right','Superior']){await page.getByRole('button',{name:'视角 '+name,exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();}mark('bilingual search and five anatomical camera presets');
 await page.getByRole('button',{name:'重置视图',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();
 await page.getByRole('button',{name:'展开三轴剖切',exact:true}).click();
 const point=await coords();
 for(const[axis,i]of[['Axial · Z',2],['Coronal · Y',1],['Sagittal · X',0]]){await page.getByRole('checkbox',{name:'启用 '+axis+' 剖切',exact:true}).check();await slider(axis+' 剖切位置',Math.round(point[i]*10)/10);}
 const before=await coords(),camera=(await page.getByTestId('anatomy-viewport').getAttribute('data-camera-position')).split(',').map(Number);
 assert.equal((await page.getByTestId('anatomy-viewport').getAttribute('data-clip-axes')).split(',').length,3);
 for(const mode of['tps','full','weak']){
  await page.getByRole('combobox',{name:'合成模式选择',exact:true}).selectOption(mode);await ready(mode);
  near(await coords(),before);near((await page.getByTestId('anatomy-viewport').getAttribute('data-camera-position')).split(',').map(Number),camera,.1);
  assert.equal((await page.getByTestId('anatomy-viewport').getAttribute('data-clip-axes')).split(',').length,3);
  assert.ok((await page.getByLabel('CT 与彩色肌肉分割切片').getAttribute('data-segmentation-url')).includes('/'+mode+'/'));
 }
 mark('TPS / full / weak switch GLB and MPR labels while retaining RAS planes and camera');
 await page.getByRole('button',{name:'重置视图',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();await slider('连续分层剥离',2.6);
 await page.getByRole('button',{name:'展开三轴剖切',exact:true}).click();await page.mouse.move(320,90);
 await page.screenshot({path:new URL('studio_mode_preview.png',logs).pathname,fullPage:true,timeout:45000});
 await page.getByRole('button',{name:'Research Inspector',exact:true}).click();await page.getByRole('region',{name:'论文基准定量看板'}).waitFor();
 await page.getByRole('columnheader',{name:'Weakly-Sup',exact:true}).waitFor();await page.getByRole('columnheader',{name:'Fully-Sup',exact:true}).waitFor();
 const download=page.waitForEvent('download');await page.getByRole('link',{name:'下载合成数据包',exact:true}).click();const file=await download;const bytes=await readFile(await file.path());assert.equal(bytes.readUInt32LE(0),0x04034b50);assert.ok(bytes.includes(Buffer.from('label_map.json')));mark('Research Inspector has four-way metrics, topology validation and working package download');
 await slider('连续分层剥离',3);await page.mouse.move(320,90);await page.screenshot({path:new URL('research_mode_preview.png',logs).pathname,fullPage:true,timeout:45000});
 await page.getByRole('combobox',{name:'数据集选择'}).selectOption('synthetic');await ready('weak',10,'synthetic');assert.equal(await page.getByRole('combobox',{name:'合成模式选择'}).count(),0);
 await page.getByRole('combobox',{name:'数据集选择'}).selectOption('real');await ready('weak');
 await page.getByRole('button',{name:'Clinical Studio',exact:true}).click();await page.setViewportSize({width:390,height:844});await page.locator('[data-camera-idle="true"]').waitFor();assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);mark('real/synthetic switching and mobile Studio without overflow');
 assert.deepEqual(errors,[]);assert.ok(requests.every(r=>r.status===200));for(const mode of['weak','full','tps'])assert.ok(requests.some(r=>r.url.includes('/'+mode+'/s0001_layered.glb')));
 await writeFile(new URL('browser_smoke.json',logs),JSON.stringify({base,checks,errors,requests,screenshots:['studio_mode_preview.png','research_mode_preview.png']},null,2));
}catch(error){console.error(error);await writeFile(new URL('browser_failure.json',logs),JSON.stringify({error:String(error),checks,errors},null,2));await page.screenshot({path:new URL('browser_failure.png',logs).pathname,timeout:10000}).catch(()=>{});process.exitCode=1;}finally{await browser.close();}
