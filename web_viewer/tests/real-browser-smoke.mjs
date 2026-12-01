import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { mkdir,writeFile,readFile } from 'node:fs/promises';
const logs=new URL('../../data/output/phase5_logs/',import.meta.url);await mkdir(logs,{recursive:true});
const browser=await chromium.launch({headless:true,args:['--enable-webgl']});
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1.5});page.setDefaultTimeout(45000);
const base=process.env.VIEWER_URL??'http://127.0.0.1:5173',errors=[],checks=[];
page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
const mark=name=>{checks.push(name);console.log('PASS '+name);};
async function ready(id,count){await page.waitForFunction(({id,count})=>{const s=document.querySelector('[data-testid="dataset-status"]'),m=document.querySelector('[data-testid="mpr-panel"]');return s?.getAttribute('data-dataset')===id&&s?.getAttribute('data-ready')==='true'&&s.textContent.includes(count+' / '+count)&&m?.getAttribute('data-loaded')==='true'&&m?.getAttribute('data-volumes')==='2';},{id,count});await page.locator('[data-camera-idle="true"]').waitFor();}
try{
 await page.goto(base);await page.getByRole('button',{name:'Research Inspector',exact:true}).click();await ready('real',15);assert.equal(await page.getByRole('combobox',{name:'数据集选择'}).inputValue(),'real');
 const response=await page.request.get(base+'/assets/real/benchmark_metrics.json');assert.equal(response.status(),200);const report=await response.json();assert.equal(report.synthetic,false);assert.equal(report.experiment.mode,'weak');assert.equal(Object.keys(report.stages['Stage 2 (Ours)'].structures).length,15);mark('real clinical case is default; real CT, 15 meshes and report loaded');
 const metric=report.stages['Stage 2 (Ours)'].summary.muscles_geometry.max_anchor_rmse_mm.toFixed(3);assert.equal((await page.getByTestId('anchor-metric').innerText()).replace(/\s/g,''),metric+'mm');mark('benchmark card shows the real report, no synthetic score reuse');
 await page.getByRole('button',{name:'聚焦 左臀小肌',exact:true}).click();
 await page.waitForFunction(()=>{const output=document.querySelector('[aria-label="RAS 十字准星坐标"]')?.getAttribute('data-ras'),mpr=document.querySelector('canvas[data-crosshair-mm]')?.getAttribute('data-crosshair-mm');return output&&mpr&&output.split(',').map(Number).every((x,i)=>Math.abs(x-Number(mpr.split(',')[i]))<.001);});
 assert.equal(await page.getByTestId('selected-structure').getAttribute('data-id'),'gluteus_minimus_left');mark('real deep-layer selection synchronizes Niivue in native RAS mm');
 await page.getByRole('button',{name:'同步三维裁剪',exact:true}).click();assert.equal(await page.getByTestId('anatomy-viewport').getAttribute('data-clipping'),'true');
 await page.getByRole('combobox',{name:'数据集选择'}).selectOption('synthetic');await ready('synthetic',10);
 await page.getByText('合成病例',{exact:true}).waitFor();assert.equal(await page.getByTestId('anatomy-viewport').getAttribute('data-clipping'),'false');mark('switch to synthetic resets 3D, volume, cursor and controls');
 await page.getByRole('combobox',{name:'数据集选择'}).selectOption('real');await ready('real',15);
 await page.getByText('真实临床 CT',{exact:true}).waitFor();assert.equal(await page.getByRole('alert').count(),0);mark('switch back restores real assets and both WebGL views without runtime errors');
 await page.getByRole('button',{name:'重置视图',exact:true}).click();await page.locator('[data-camera-idle="true"]').waitFor();await page.mouse.move(320,90);
 await page.screenshot({path:new URL('real_web_viewer_preview.png',logs).pathname,fullPage:true,timeout:45000});
 await page.getByRole('button',{name:'收起基准面板',exact:true}).click();await page.setViewportSize({width:390,height:844});await page.locator('[data-camera-idle="true"]').waitFor();assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
 await page.screenshot({path:new URL('real_web_viewer_mobile.png',logs).pathname,fullPage:true});assert.deepEqual(errors,[]);mark('2880×1620 real anatomy screenshot and mobile no-overflow check');
 await writeFile(new URL('real_browser_smoke.json',logs),JSON.stringify({base,checks,errors,datasets:['real','synthetic','real'],screenshot:'real_web_viewer_preview.png'},null,2));
}catch(e){console.error(e);await writeFile(new URL('real_browser_failure.json',logs),JSON.stringify({error:String(e),checks,errors},null,2));await page.screenshot({path:new URL('real_browser_failure.png',logs).pathname,timeout:10000}).catch(()=>{});process.exitCode=1;}finally{await browser.close();}
