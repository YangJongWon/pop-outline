import test from 'node:test';import assert from 'node:assert/strict';
import {classifyFrameContact,pointInPolygon,enclosingQuad,toRectangleCandidate,maskContainsPoint} from '../web/geometry.js';
import {decodeOutlines} from '../web/outline.js';
const meta={left:0,top:0,width:100,height:100,ax:1,ay:1};
const polygon=[[10,10],[70,10],[70,40],[40,40],[40,80],[10,80]];
test('classify contacts with each original-image border',()=>{
 const points=[[0,0],[100,0],[100,100],[0,100]];const c=classifyFrameContact(points,meta);
 assert.equal(c.isCompleteInFrame,false);assert.deepEqual(c.edges,['left','top','right','bottom']);assert.equal(c.occlusionAssessed,false);
 assert.equal(classifyFrameContact(polygon,meta).isCompleteInFrame,true);
 assert.throws(()=>classifyFrameContact([],meta));
});
test('letterbox image edges are detected before coordinates are clamped',()=>{
 const m={left:0,top:25,width:200,height:100,ax:.5,ay:.5};
 assert.deepEqual(classifyFrameContact([[20,24],[40,24],[40,50],[20,50]],m).edges,['top']);
 assert.equal(classifyFrameContact([[20,30],[40,30],[40,50],[20,50]],m).isCompleteInFrame,true);
});
test('concave hit testing excludes the notch and includes the boundary',()=>{
 assert.equal(pointInPolygon([20,70],polygon),true);assert.equal(pointInPolygon([60,70],polygon),false);
 assert.equal(pointInPolygon([40,60],polygon),true);assert.equal(pointInPolygon([90,70],polygon),false);
});
test('rectangle adapter preserves the actual mask and filters incomplete/unknown objects',()=>{
 const obj={polygon,confidence:.9,completeness:classifyFrameContact(polygon,meta)},candidate=toRectangleCandidate(obj);
 assert.equal(candidate.quad.length,4);assert.deepEqual(candidate.maskPolygon,polygon);assert.notEqual(candidate.maskPolygon,polygon);
 assert.equal(maskContainsPoint(candidate,[60,70]),false);assert.equal(candidate.quadPurpose,'envelope_only');
 assert.equal(toRectangleCandidate({...obj,completeness:{isCompleteInFrame:false}}),null);
 assert.equal(toRectangleCandidate({polygon,confidence:.9}),null);
 assert.ok(toRectangleCandidate({polygon,confidence:.9},{requireComplete:false}));
});
test('rotated envelope contains every polygon vertex',()=>{
 const angle=.4,c=Math.cos(angle),s=Math.sin(angle),p=polygon.map(([x,y])=>[x*c-y*s+40,x*s+y*c+10]);
 const q=enclosingQuad(p);assert.ok(p.every(point=>pointInPolygon(point,q,1e-6)));
 assert.throws(()=>enclosingQuad([[0,0],[1,1],[2,2]]));
});
test('decode can retain incomplete objects with flags or exclude them',()=>{
 const n=16*16,raw=new Float32Array(n*2).fill(-10);
 for(let y=3;y<13;y++)for(let x=0;x<7;x++)raw[y*16+x]=10;
 const m={left:0,top:0,width:160,height:160,ax:.1,ay:.1};
 const kept=decodeOutlines(raw,[1,2,16,16],m,{minimumArea:4,frameMarginPixels:0});
 assert.equal(kept.length,1);assert.equal(kept[0].completeness.isCompleteInFrame,false);assert.deepEqual(kept[0].completeness.edges,['left']);
 assert.equal(decodeOutlines(raw,[1,2,16,16],m,{minimumArea:4,includeIncomplete:false}).length,0);
});
