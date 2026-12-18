import{chromium}from'playwright-core';import{readFile,writeFile,mkdir}from'node:fs/promises';import{fileURLToPath}from'node:url';
const root=new URL('../',import.meta.url),run=process.argv[2]||'outline-v1',base=process.argv[3]||'http://127.0.0.1:8765';
const rows=(await readFile(new URL('data/composite-v1/val.jsonl',root),'utf8')).trim().split('\n').map(s=>JSON.parse(s));
const sample=rows.find(r=>r.objects.length>=2&&r.objects.some(o=>['burst','notched','rounded'].includes(o.kind)));
const out=new URL(`runs/${run}/`,root);await mkdir(out,{recursive:true});
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true}),page=await browser.newPage({viewport:{width:1200,height:1000}}),errors=[];
page.on('pageerror',e=>errors.push(e.message));
try{
 await page.goto(`${base}/?run=${encodeURIComponent(run)}`);await page.waitForFunction(()=>window.outlineDetector||window.outlineError,{},{timeout:90000});
 if(await page.evaluate(()=>window.outlineError))throw new Error(await page.evaluate(()=>window.outlineError));
 const parity=await page.evaluate(async run=>{const ort=await import('/vendor/ort.wasm.min.mjs'),m=window.outlineDetector.manifest,s=await ort.InferenceSession.create(`/models/${run}/${m.file}`,{executionProviders:['wasm']}),data=new Float32Array(m.inputShape.reduce((a,b)=>a*b,1));for(let i=0;i<data.length;i++)data[i]=(i%251)/250;const result=await s.run({images:new ort.Tensor('float32',data,m.inputShape)}),raw=result[s.outputNames[0]].data,n=m.inputShape[2]*m.inputShape[3];const error=Math.max(...m.parityFirst64.map((v,i)=>Math.abs(v-raw[i])),...m.parityBoundary64.map((v,i)=>Math.abs(v-raw[n+i])));await s.release();return error;},run);
 if(parity>.001)throw new Error(`Browser numerical parity failed: ${parity}`);
 await page.locator('#file').setInputFiles(fileURLToPath(new URL(sample.image,root)));await page.locator('#detect').click();await page.waitForFunction(()=>window.outlineResult,{},{timeout:90000});
 const result=await page.evaluate(()=>window.outlineResult);
 if(result.task!=='physical-object-outline'||!result.objects.length)throw new Error('No physical object contours returned');
 if(result.objects.some(o=>'text'in o||'price'in o||'amount'in o))throw new Error('Unexpected text/amount output');
 if(!result.objects.some(o=>o.polygon.length>4))throw new Error('Expected a non-rectangular object contour');
 const overlap=await page.evaluate(({result,sample})=>{const raster=p=>{const c=new OffscreenCanvas(384,384),ctx=c.getContext('2d');ctx.beginPath();p.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.fill();return ctx.getImageData(0,0,384,384).data;};let best=0;for(const p of result.objects){const a=raster(p.polygon);for(const gt of sample.objects){const b=raster(gt.polygon);let inter=0,union=0;for(let i=3;i<a.length;i+=4){const x=a[i]>127,y=b[i]>127;inter+=x&&y;union+=x||y;}best=Math.max(best,inter/Math.max(1,union));}}return best;},{result,sample});
 if(overlap<.5)throw new Error('Detected contour does not match a whole object mask');
 await page.screenshot({path:fileURLToPath(new URL('browser-preview.png',out)),fullPage:true});
 await page.goto(`${base}/label.html`);if(await page.locator('#close').count()!==1)throw new Error('Polygon labeling page did not load');
 const report={task:'physical-object-outline',run,browser:'Chrome',runtime:'onnxruntime-web WASM',maxNumericalError:parity,fixture:sample.image,bestWholeObjectIoU:overlap,result,errors};
 await writeFile(new URL('browser-check.json',out),JSON.stringify(report,null,2));if(errors.length)throw new Error(errors.join('\n'));
 console.log(JSON.stringify({outlines:result.objects.length,vertices:result.objects.map(o=>o.polygon.length),elapsedMs:result.elapsedMs,bestWholeObjectIoU:overlap,maxNumericalError:parity,errors},null,2));
}finally{await browser.close();}
