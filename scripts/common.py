import json
import os
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def manifest(domain,split):
    frozen=os.environ.get("POP_OUTLINE_MANIFESTS")
    return Path(frozen)/(domain+"-"+split+".jsonl") if frozen else ROOT/"data"/domain/(split+".jsonl")

def rows(domain,split):
    p=manifest(domain,split)
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s] if p.exists() else []

def write_rows(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".part")
    temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding="utf-8");temp.replace(path)

def prepare(im,size=384):
    h,w=im.shape[:2];scale=min(size/w,size/h);nw,nh=round(w*scale),round(h*scale)
    x,y=(size-nw)//2,(size-nh)//2
    out=np.full((size,size,3),114,np.uint8);out[y:y+nh,x:x+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
    return out.transpose(2,0,1).astype(np.float32)/255,dict(ax=nw/w,ay=nh/h,left=x,top=y,size=size,width=w,height=h)

def border_target(labels):
    boundary=np.zeros(labels.shape,np.uint8)
    for ident in np.unique(labels):
        if ident:
            region=(labels==ident).astype(np.uint8)
            boundary|=region-cv2.erode(region,np.ones((3,3),np.uint8))
    return boundary

def frame_contact(contour,meta,margin=1.5):
    points=np.asarray(contour).reshape(-1,2)
    left,top=meta['left'],meta['top'];right=left+meta['width']*meta['ax'];bottom=top+meta['height']*meta['ay']
    # OpenCV contours use pixel centers; right/bottom cell edges are one pixel farther.
    margin=max(0,margin);epsilon=1e-7;edges=[]
    if points[:,0].min()<=left+margin+epsilon:edges.append('left')
    if points[:,1].min()<=top+margin+epsilon:edges.append('top')
    if points[:,0].max()+1>=right-margin-epsilon:edges.append('right')
    if points[:,1].max()+1>=bottom-margin-epsilon:edges.append('bottom')
    return {'isCompleteInFrame':not edges,'status':'touching_image_border' if edges else 'inside_image','edges':edges,'marginModelPixels':margin,'occlusionAssessed':False}

def extract(logits,meta,threshold=.5,boundary_threshold=.45,min_area=32,epsilon=1.25,frame_margin_pixels=1.5,include_incomplete=True):
    prob=1/(1+np.exp(-np.clip(logits[0],-30,30)))
    fg=(prob[0]>=threshold).astype(np.uint8);core=((fg>0)&(prob[1]<boundary_threshold)).astype(np.uint8)
    count,labels,stats,_=cv2.connectedComponentsWithStats(core,connectivity=4)
    valid=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=max(4,min_area//4)]
    result=[]
    for ident in valid:
        region=(labels==ident).astype(np.uint8)
        # Recover the thin boundary band while keeping neighboring instances separated.
        region=cv2.dilate(region,np.ones((3,3),np.uint8))&fg
        contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour)<min_area:continue
            completeness=frame_contact(contour,meta,max(0,frame_margin_pixels))
            if not include_incomplete and not completeness['isCompleteInFrame']:continue
            polygon=cv2.approxPolyDP(contour,epsilon,True)[:,0].astype(float)
            polygon[:,0]=np.clip((polygon[:,0]-meta['left'])/meta['ax'],0,meta['width'])
            polygon[:,1]=np.clip((polygon[:,1]-meta['top'])/meta['ay'],0,meta['height'])
            if len(polygon)<3:continue
            score=float(prob[0][region>0].mean())
            result.append({'polygon':polygon.tolist(),'confidence':score,'area':float(cv2.contourArea(polygon.astype(np.float32))),'completeness':completeness})
    return sorted(result,key=lambda r:-r['area'])
