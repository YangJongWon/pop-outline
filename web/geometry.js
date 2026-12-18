/** Geometry stays in original image pixels except the frame-contact check. */
export function classifyFrameContact(points,meta,{marginPixels=1.5}={}){
  if(points.length<3||points.some(p=>p.length!==2||p.some(v=>!Number.isFinite(v)))||
    ![meta.left,meta.top,meta.width,meta.height,meta.ax,meta.ay,marginPixels].every(Number.isFinite)||
    meta.width<=0||meta.height<=0||meta.ax<=0||meta.ay<=0)throw new Error('Valid outline coordinates and image dimensions are required');
  const left=meta.left,top=meta.top,right=left+meta.width*meta.ax,bottom=top+meta.height*meta.ay;
  const margin=Math.max(0,marginPixels)+1e-7,edges=[];
  if(points.some(([x])=>x<=left+margin))edges.push('left');
  if(points.some(([,y])=>y<=top+margin))edges.push('top');
  if(points.some(([x])=>x>=right-margin))edges.push('right');
  if(points.some(([,y])=>y>=bottom-margin))edges.push('bottom');
  return {isCompleteInFrame:edges.length===0,status:edges.length?'touching_image_border':'inside_image',edges,marginModelPixels:margin,occlusionAssessed:false};
}

/** Includes boundary points and supports concave polygons. */
export function pointInPolygon([x,y],polygon,epsilon=1e-7){
  if(polygon.length<3)return false;
  let inside=false;
  for(let i=0,j=polygon.length-1;i<polygon.length;j=i++){
    const [ax,ay]=polygon[j],[bx,by]=polygon[i],dx=bx-ax,dy=by-ay;
    const length=Math.hypot(dx,dy);
    if(length===0){if(Math.hypot(x-ax,y-ay)<=epsilon)return true;continue;}
    const cross=(x-ax)*dy-(y-ay)*dx;
    if(Math.abs(cross)<=epsilon*length&&(x-ax)*(x-bx)+(y-ay)*(y-by)<=epsilon*epsilon)return true;
    if((ay>y)!==(by>y)&&x<(bx-ax)*(y-ay)/(by-ay)+ax)inside=!inside;
  }
  return inside;
}

function convexHull(points){
  const p=points.map(([x,y])=>[x,y]).sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  const unique=p.filter((a,i)=>!i||a[0]!==p[i-1][0]||a[1]!==p[i-1][1]);
  const cross=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
  if(unique.length<=2)return unique;
  const lower=[],upper=[];
  for(const a of unique){while(lower.length>=2&&cross(lower.at(-2),lower.at(-1),a)<=0)lower.pop();lower.push(a);}
  for(const a of unique.slice().reverse()){while(upper.length>=2&&cross(upper.at(-2),upper.at(-1),a)<=0)upper.pop();upper.push(a);}
  return lower.slice(0,-1).concat(upper.slice(0,-1));
}

/** A four-point envelope for rectangle-based broad-phase checks and cropping. */
export function enclosingQuad(polygon){
  const hull=convexHull(polygon);if(hull.length<3)throw new Error('A non-degenerate object outline is required');
  let best;
  for(let i=0;i<hull.length;i++){
    const a=hull[i],b=hull[(i+1)%hull.length],angle=Math.atan2(b[1]-a[1],b[0]-a[0]),cos=Math.cos(angle),sin=Math.sin(angle);
    const rotated=hull.map(([x,y])=>[x*cos+y*sin,-x*sin+y*cos]);
    const xs=rotated.map(p=>p[0]),ys=rotated.map(p=>p[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys),area=(x1-x0)*(y1-y0);
    if(!best||area<best.area-1e-8){
      const corners=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]].map(([x,y])=>[x*cos-y*sin,x*sin+y*cos]);
      best={area,corners};
    }
  }
  if(!best||best.area<=1e-9)throw new Error('A non-degenerate object outline is required');
  // Clockwise in image coordinates, starting at the topmost, then leftmost corner.
  let first=0;
  for(let i=1;i<best.corners.length;i++){
    const p=best.corners[i],previous=best.corners[first];
    if(p[1]<previous[1]-1e-7||Math.abs(p[1]-previous[1])<=1e-7&&p[0]<previous[0])first=i;
  }
  return best.corners.slice(first).concat(best.corners.slice(0,first));
}

/** Preserve the exact outline alongside a rectangle-shaped envelope. */
export function toRectangleCandidate(object,{requireComplete=true}={}){
  if(requireComplete&&object.completeness?.isCompleteInFrame!==true)return null;
  return {quad:enclosingQuad(object.polygon),maskPolygon:object.polygon.map(p=>p.slice()),confidence:object.confidence,
    completeness:object.completeness,quadPurpose:'envelope_only',maskGeometry:'polygon'};
}

/** Canvas helper for a correct concave-polygon mask or clipping path. */
export function pathPolygon(context,polygon){
  if(polygon.length<3)throw new Error('An object outline needs at least three vertices');
  context.beginPath();polygon.forEach(([x,y],i)=>i?context.lineTo(x,y):context.moveTo(x,y));context.closePath();
}

export function maskContainsPoint(candidate,point){return pointInPolygon(point,candidate.maskPolygon);}
