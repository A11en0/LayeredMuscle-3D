import { chromium } from 'playwright';
import assert from 'node:assert/strict';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { gunzipSync } from 'node:zlib';
const logs=new URL('../../data/output/phase4_logs/',import.meta.url);await mkdir(logs,{recursive:true});
const base=process.env.VIEWER_URL??'http://127.0.0.1:5173';
const browser=await chromium.launch({headless:true,args:['--enable-webgl']});
const page=await browser.newPage({viewport:{width:1920,height:1080},deviceScaleFactor:1.5});page.setDefaultTimeout(20000);
const errors=[],checks=[],coordinateChecks=[];
page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text());});
const mark=name=>{checks.push(name);console.log(`PASS ${name}`);};
const readJSON=async name=>(await page.request.get(`${base}/assets/${name}`)).json();
const cursor=async()=>(await page.getByLabel('RAS 十字准星坐标').getAttribute('data-ras')).split(',').map(Number);
const near=(a,b)=>assert.ok(a.every((v,i)=>Math.abs(v-b[i])<.001),`${a} != ${b}`);
const range=(label,value)=>page.getByRole('slider',{name:label,exact:true}).evaluate((el,value)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(value));el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));},value);
const attr=(selector,attribute,expected)=>page.waitForFunction(({selector,attribute,expected})=>document.querySelector(selector)?.getAttribute(attribute)===expected,{selector,attribute,expected});
const idle=()=>attr('[data-testid="anatomy-viewport"]','data-camera-idle','true');
// Independently read the canonical GLB and integrate signed tetrahedra.
function centroid(binary,name){
 const size=binary.readUInt32LE(12),gltf=JSON.parse(binary.subarray(20,20+size)),start=28+size;
 const node=gltf.nodes.find(n=>n.name===name),p=gltf.meshes[node.mesh].primitives[0];
 function accessor(id){const a=gltf.accessors[id],v=gltf.bufferViews[a.bufferView];return{...a,offset:start+(v.byteOffset??0)+(a.byteOffset??0)};}
 const vertices=accessor(p.attributes.POSITION),indices=accessor(p.indices);
 const vertex=index=>[0,1,2].map(k=>binary.readFloatLE(vertices.offset+(index*3+k)*4));
 let weight=0;const sum=[0,0,0];
 for(let i=0;i<indices.count;i+=3){const[a,b,c]=[0,1,2].map(k=>vertex(binary.readUInt32LE(indices.offset+(i+k)*4)));
 const w=a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]);
 weight+=w;sum.forEach((_,k)=>{sum[k]+=w*(a[k]+b[k]+c[k])/4;});}return sum.map(v=>v/weight);
}
try{
 await page.goto(base);await page.getByRole('button',{name:'Research Inspector',exact:true}).click();await page.getByRole('combobox',{name:'数据集选择',exact:true}).selectOption('synthetic');await attr('[data-testid="dataset-status"]','data-dataset','synthetic');await attr('[data-testid="dataset-status"]','data-ready','true');await attr('[data-testid="mpr-panel"]','data-loaded','true');await idle();
 assert.equal(await page.getByRole('alert').count(),0);assert.equal(await page.locator('canvas').count(),2);
 assert.equal(await page.getByTestId('mpr-panel').getAttribute('data-volumes'),'2');mark('10 GLB structures and CT plus segmentation loaded');
 const manifest=await readJSON('asset_manifest.json'),labels=await readJSON('label_map.json'),benchmark=await readJSON('benchmark_metrics.json');
 for(const item of manifest.assets){const r=await page.request.get(`${base}${item.url}`);assert.equal(r.status(),200);const source=await readFile(new URL('../public/assets/'+item.name,import.meta.url));assert.equal(createHash('sha256').update(source).digest('hex'),item.sha256);const body=await r.body();if(!body.equals(source)){assert.ok(item.name.endsWith('.gz'),item.name);assert.deepEqual(body,gunzipSync(source),item.name);}}mark('all five HTTP assets match canonical bytes (including HTTP gzip decoding)');
 const binary=await readFile(new URL('../public/assets/s0001_layered.glb',import.meta.url));
 async function checkCentroid(id){const expected=centroid(binary,id);near(await cursor(),expected);
 await page.waitForFunction(expected=>{const v=document.querySelector('canvas[data-crosshair-mm]')?.getAttribute('data-crosshair-mm');return v&&v.split(',').map(Number).every((x,i)=>Math.abs(x-expected[i])<.001);},expected);
 coordinateChecks.push({id,expected_mm:expected,actual_mm:await cursor(),niivue_mm:(await page.getByLabel('CT 与彩色肌肉分割切片').getAttribute('data-crosshair-mm')).split(',').map(Number)});}
 await checkCentroid('gluteus_maximus_left');
 await range('连续分层剥离',2.5);await attr('.structure-group[data-layer="3"]','data-opacity','0.50');
 await range('连续分层剥离',2);await attr('.structure-group[data-layer="3"]','data-opacity','0.00');
 await range('连续分层剥离',0);await page.getByText('7/10 可见',{exact:true}).waitFor();await range('连续分层剥离',3);mark('continuous peeling and bones-only endpoint');
 const ilio=labels.structures.find(s=>s.id==='iliopsoas_left');
 const focus=page.getByRole('button',{name:`聚焦 ${ilio.name_zh}`,exact:true});
 await focus.click();await checkCentroid(ilio.id);await page.getByLabel('解剖爆炸展开',{exact:true}).check();await range('爆炸展开距离',25);await focus.click();await checkCentroid(ilio.id);
 assert.equal(await page.getByTestId('anatomy-viewport').getAttribute('data-exploded'),'true');
 const xray=page.getByRole('button',{name:`X-Ray ${ilio.name_zh}`,exact:true});await xray.click();assert.equal(await xray.getAttribute('aria-pressed'),'true');
 await page.getByLabel(`显示 ${ilio.name_zh}`,{exact:true}).uncheck();await page.getByText('9/10 可见',{exact:true}).waitFor();await page.getByLabel(`显示 ${ilio.name_zh}`,{exact:true}).check();
 await page.getByLabel('搜索解剖结构').fill('髂腰');assert.equal(await page.locator('[data-structure]').count(),1);await page.getByRole('button',{name:'清空搜索'}).click();mark('visibility, X-Ray, bilingual search and display-only explosion');
 await page.getByRole('button',{name:'重置视图',exact:true}).click();await idle();
 await page.getByRole('button',{name:'同步三维裁剪',exact:true}).click();await page.getByLabel('裁剪平面方向').selectOption('coronal');await page.getByRole('button',{name:'反向裁剪',exact:true}).click();
 const old=await cursor(),mpr=page.getByLabel('CT 与彩色肌肉分割切片');await page.getByRole('button',{name:'轴位',exact:true}).click();
 const rect=await mpr.boundingBox();await mpr.click({position:{x:rect.width*.46,y:rect.height*.43}});
 const moved=await cursor();assert.ok(moved.some((v,i)=>Math.abs(v-old[i])>.01));near((await mpr.getAttribute('data-crosshair-mm')).split(',').map(Number),moved);
 assert.ok(Math.abs(Number(await page.getByTestId('anatomy-viewport').getAttribute('data-clip-mm'))-moved[1])<1e-5);
 assert.equal(await page.getByTestId('anatomy-viewport').getAttribute('data-clip-flipped'),'true');
 for(const name of['冠状位','矢状位','四视图'])await page.getByRole('button',{name,exact:true}).click();
 await range('分割层透明度',.7);await page.getByRole('button',{name:'展开 MPR',exact:true}).click();assert.ok((await mpr.boundingBox()).width>1000);await page.getByRole('button',{name:'收起 MPR',exact:true}).click();mark('MPR click updates native RAS and clipping plane; all layouts and expansion');
 await page.getByRole('button',{name:'重置视图',exact:true}).click();await idle();
 // Select a different structure first, then use a real surface raycast.
 await focus.click();await idle();const oldPick=await cursor(),scene=page.locator('[data-testid="anatomy-viewport"] canvas'),area=await scene.boundingBox();let picked=false;
 for(const[x,y]of[[.35,.60],[.40,.58],[.30,.55],[.45,.50],[.35,.42],[.55,.60],[.60,.42]]){await scene.click({position:{x:area.width*x,y:area.height*y}});const id=await page.getByTestId('selected-structure').getAttribute('data-id');if(id!==ilio.id){await checkCentroid(id);picked=true;break;}}
 assert.ok(picked,'visible 3D surface must be pickable');assert.ok((await cursor()).some((v,i)=>Math.abs(v-oldPick[i])>.01));mark('real 3D raycast jumps Niivue to independent native volume centroid');
 const final=benchmark.stages['Stage 2 (Ours)'];assert.equal((await page.getByTestId('anchor-metric').innerText()).replace(/\s/g,''),`${final.summary.muscles_geometry.max_anchor_rmse_mm.toFixed(3)}mm`);
 await page.getByRole('button',{name:'验证范围与数据来源',exact:true}).click();await page.getByText(/附着\/过渡区仍有 14 个骨肌穿透顶点/).waitFor();await page.getByRole('button',{name:'验证范围与数据来源',exact:true}).click();
 await page.getByRole('button',{name:'收起基准面板',exact:true}).click();await page.getByRole('button',{name:'打开基准面板',exact:true}).click();mark('JSON-derived benchmarks and residual disclosure');
 await page.getByRole('button',{name:'重置视图',exact:true}).click();await idle();await range('分割层透明度',.55);await page.mouse.move(320,100);
 await page.screenshot({path:new URL('web_viewer_preview.png',logs).pathname,fullPage:true,timeout:30000});
 await page.getByRole('button',{name:'收起基准面板',exact:true}).click();await page.setViewportSize({width:390,height:844});await idle();
 assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
 await page.getByRole('button',{name:'打开分层控制',exact:true}).click();await page.getByRole('slider',{name:'连续分层剥离',exact:true}).waitFor({state:'visible'});await page.getByRole('button',{name:'关闭分层控制',exact:true}).click();
 await page.waitForFunction(()=>document.querySelector('aside[aria-label="肌肉分层控制台"]').getBoundingClientRect().right<.5);
 await page.screenshot({path:new URL('web_viewer_mobile.png',logs).pathname,fullPage:true});mark('high-resolution desktop and mobile preview; no horizontal overflow');
 assert.equal(await page.getByRole('alert').count(),0);assert.deepEqual(errors,[]);
 await writeFile(new URL('browser_smoke.json',logs),JSON.stringify({base,checks,errors,coordinateChecks,screenshot:'web_viewer_preview.png',resolution:[2880,1620]},null,2));console.log(JSON.stringify({passed:checks.length,errors}));
}catch(error){console.error(error);await writeFile(new URL('browser_failure.json',logs),JSON.stringify({error:String(error),checks,errors},null,2));await page.screenshot({path:new URL('browser_failure.png',logs).pathname,timeout:10000}).catch(()=>{});process.exitCode=1;}
finally{await browser.close();}
