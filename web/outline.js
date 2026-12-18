import {classifyFrameContact} from './geometry.js';
export {classifyFrameContact,pointInPolygon,enclosingQuad,toRectangleCandidate,pathPolygon,maskContainsPoint} from './geometry.js';
const sigmoid=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
const area=p=>p.reduce((a,q,i)=>a+q[0]*p[(i+1)%p.length][1]-p[(i+1)%p.length][0]*q[1],0)/2;
function distance(p,a,b){const dx=b[0]-a[0],dy=b[1]-a[1];if(!dx&&!dy)return Math.hypot(p[0]-a[0],p[1]-a[1]);const t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy)));return Math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy);}
function simplifyLine(p,epsilon){if(p.length<=2)return p;let best=0,index=0;for(let i=1;i<p.length-1;i++){const d=distance(p[i],p[0],p.at(-1));if(d>best){best=d;index=i;}}if(best<=epsilon)return[p[0],p.at(-1)];return simplifyLine(p.slice(0,index+1),epsilon).slice(0,-1).concat(simplifyLine(p.slice(index),epsilon));}
export function simplifyClosed(p,epsilon=1.25){if(p.length<5)return p;let a=0,b=0;for(let i=0;i<p.length;i++)if(Math.hypot(p[i][0]-p[0][0],p[i][1]-p[0][1])>Math.hypot(p[a][0]-p[0][0],p[a][1]-p[0][1]))a=i;const q=p.slice(a).concat(p.slice(0,a));for(let i=0;i<q.length;i++)if(Math.hypot(q[i][0]-q[0][0],q[i][1]-q[0][1])>Math.hypot(q[b][0]-q[0][0],q[b][1]-q[0][1]))b=i;return simplifyLine(q.slice(0,b+1),epsilon).slice(0,-1).concat(simplifyLine(q.slice(b).concat([q[0]]),epsilon).slice(0,-1));}

/** Trace pixel edges rather than replacing the shape with its enclosing rectangle. */
export function traceMask(mask,width,height){
  const stride=width+1,edges=[],starts=new Map();
  function add(x,y,dx,dy,dir){const from=y*stride+x,to=(y+dy)*stride+x+dx,e={from,to,dir,used:false};const i=edges.push(e)-1;if(!starts.has(from))starts.set(from,[]);starts.get(from).push(i);}
  for(let y=0;y<height;y++)for(let x=0;x<width;x++)if(mask[y*width+x]){
    if(y===0||!mask[(y-1)*width+x])add(x,y,1,0,0);
    if(x===width-1||!mask[y*width+x+1])add(x+1,y,0,1,1);
    if(y===height-1||!mask[(y+1)*width+x])add(x+1,y+1,-1,0,2);
    if(x===0||!mask[y*width+x-1])add(x,y+1,0,-1,3);
  }
  const loops=[];
  for(let i=0;i<edges.length;i++){
    if(edges[i].used)continue;const first=edges[i].from,loop=[];let index=i;
    for(let count=0;count<=edges.length;count++){
      const e=edges[index];if(e.used)break;e.used=true;loop.push([e.from%stride,Math.floor(e.from/stride)]);
      if(e.to===first){if(loop.length>=3&&area(loop)>0)loops.push(loop);break;}
      const options=(starts.get(e.to)||[]).filter(k=>!edges[k].used);if(!options.length)break;
      const priority=[(e.dir+1)%4,e.dir,(e.dir+3)%4,(e.dir+2)%4];
      options.sort((a,b)=>priority.indexOf(edges[a].dir)-priority.indexOf(edges[b].dir));index=options[0];
    }
  }return loops;
}

export function decodeOutlines(data,dims,meta,{foregroundThreshold=.5,boundaryThreshold=.45,minimumArea=32,simplifyPixels=1.25,frameMarginPixels=1.5,includeIncomplete=true}={}){
  if(dims.length!==4||dims[0]!==1||dims[1]!==2)throw new Error('Expected foreground/boundary maps [1,2,H,W]');
  const [, ,h,w]=dims,n=w*h,fg=new Uint8Array(n),labels=new Int32Array(n),queue=new Int32Array(n),components=[];
  for(let i=0;i<n;i++)fg[i]=sigmoid(data[i])>=foregroundThreshold?1:0;
  let ident=0;
  for(let i=0;i<n;i++){
    if(!fg[i]||labels[i]||sigmoid(data[n+i])>=boundaryThreshold)continue;
    let head=0,tail=1;queue[0]=i;labels[i]=++ident;let x0=w,y0=h,x1=0,y1=0;
    while(head<tail){const k=queue[head++],x=k%w,y=Math.floor(k/w);x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x);y1=Math.max(y1,y);
      for(const p of [x>0?k-1:-1,x<w-1?k+1:-1,y>0?k-w:-1,y<h-1?k+w:-1])if(p>=0&&fg[p]&&!labels[p]&&sigmoid(data[n+p])<boundaryThreshold){labels[p]=ident;queue[tail++]=p;}
    }
    if(tail>=Math.max(4,Math.floor(minimumArea/4)))components.push({ident,x0:Math.max(0,x0-1),y0:Math.max(0,y0-1),x1:Math.min(w-1,x1+1),y1:Math.min(h-1,y1+1)});
  }
  const objects=[];
  for(const c of components){const cw=c.x1-c.x0+1,ch=c.y1-c.y0+1,mask=new Uint8Array(cw*ch);let score=0,count=0;
    for(let y=c.y0;y<=c.y1;y++)for(let x=c.x0;x<=c.x1;x++){
      const k=y*w+x;if(!fg[k])continue;let near=false;
      for(let dy=-1;dy<=1&&!near;dy++)for(let dx=-1;dx<=1;dx++)if(x+dx>=0&&x+dx<w&&y+dy>=0&&y+dy<h&&labels[(y+dy)*w+x+dx]===c.ident){near=true;break;}
      if(near){mask[(y-c.y0)*cw+x-c.x0]=1;score+=sigmoid(data[k]);count++;}
    }
    for(const loop of traceMask(mask,cw,ch)){
      if(area(loop)<minimumArea)continue;
      const completeness=classifyFrameContact(loop.map(([x,y])=>[x+c.x0,y+c.y0]),meta,{marginPixels:frameMarginPixels});
      if(!includeIncomplete&&!completeness.isCompleteInFrame)continue;
      const polygon=simplifyClosed(loop,simplifyPixels).map(([x,y])=>[Math.max(0,Math.min(meta.width,(x+c.x0-meta.left)/meta.ax)),Math.max(0,Math.min(meta.height,(y+c.y0-meta.top)/meta.ay))]);
      const physicalArea=Math.abs(area(polygon));if(polygon.length>=3&&physicalArea>1)objects.push({polygon,confidence:score/Math.max(1,count),area:physicalArea,completeness});
    }
  }return objects.sort((a,b)=>b.area-a.area);
}

function canvas(w,h){return typeof OffscreenCanvas!=='undefined'?new OffscreenCanvas(w,h):Object.assign(document.createElement('canvas'),{width:w,height:h});}
export function prepareImage(source,size=384){
  const width=source.width,height=source.height;if(!width||!height)throw new Error('Expected an image/canvas with pixel dimensions');
  const scale=Math.min(size/width,size/height),nw=Math.round(width*scale),nh=Math.round(height*scale),left=Math.floor((size-nw)/2),top=Math.floor((size-nh)/2);
  const c=canvas(size,size),ctx=c.getContext('2d',{willReadFrequently:true});ctx.fillStyle='rgb(114,114,114)';ctx.fillRect(0,0,size,size);ctx.drawImage(source,left,top,nw,nh);
  const pixels=ctx.getImageData(0,0,size,size).data,data=new Float32Array(size*size*3);
  for(let i=0;i<size*size;i++)for(let ch=0;ch<3;ch++)data[ch*size*size+i]=pixels[i*4+ch]/255;
  return{data,meta:{size,width,height,left,top,ax:nw/width,ay:nh/height}};
}

export async function createOutlineDetector({ort,baseUrl='./models/outline-v1/'}={}){
  if(!ort)throw new Error('Pass the onnxruntime-web module as ort');
  const base=new URL(baseUrl,location.href),res=await fetch(new URL('manifest.json',base));if(!res.ok)throw new Error('Outline model is not exported yet');
  const manifest=await res.json();if(manifest.task!=='physical-object-outline')throw new Error('Wrong model task');
  const session=await ort.InferenceSession.create(new URL(manifest.file,base).href,{executionProviders:['wasm']});
  return{manifest,async detect(image,options={}){const t=performance.now(),{data,meta}=prepareImage(image,manifest.inputShape[2]);const output=await session.run({images:new ort.Tensor('float32',data,manifest.inputShape)}),map=output[session.outputNames[0]];return{task:'physical-object-outline',objects:decodeOutlines(map.data,map.dims,meta,{...manifest.config,...options}),elapsedMs:performance.now()-t,imageWidth:meta.width,imageHeight:meta.height,realContourValidated:manifest.realContourValidated};},release:()=>session.release()};
}
