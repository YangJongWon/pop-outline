import test from 'node:test';import assert from 'node:assert/strict';
import{traceMask,simplifyClosed,decodeOutlines}from'../web/outline.js';
const area=p=>Math.abs(p.reduce((a,v,i)=>a+v[0]*p[(i+1)%p.length][1]-p[(i+1)%p.length][0]*v[1],0)/2);
test('concave object outline retains its notch',()=>{
 const mask=new Uint8Array([1,0,0,1,0,0,1,1,1]);const loops=traceMask(mask,3,3);
 assert.equal(loops.length,1);const p=simplifyClosed(loops[0],.05);assert.equal(area(p),5);assert.ok(p.length>=6);
});
test('two separate cards yield two closed boundaries',()=>{const masks=new Uint8Array([1,1,0,1,1,1,1,0,1,1]);const p=traceMask(masks,5,2);assert.equal(p.length,2);assert.deepEqual(p.map(area),[4,4]);});
test('foreground and separating boundary return original-image coordinates',()=>{
 const w=16,h=16,n=w*h,raw=new Float32Array(n*2).fill(-10);
 for(let y=3;y<13;y++)for(let x=2;x<14;x++){raw[y*w+x]=10;if(x===7||x===8)raw[n+y*w+x]=10;}
 const result=decodeOutlines(raw,[1,2,h,w],{width:160,height:160,left:0,top:0,ax:.1,ay:.1},{minimumArea:4,simplifyPixels:.1});
 assert.equal(result.length,2);assert.ok(result.every(o=>o.polygon.length>=4&&o.area>100));
 assert.ok(result.flatMap(o=>o.polygon).every(([x,y])=>x>=0&&x<=160&&y>=0&&y<=160));
});
