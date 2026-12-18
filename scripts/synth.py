"""Render whole physical signs/cards and exact instance masks; preserve source groups."""
import argparse
from functools import lru_cache
import hashlib
import math
import random
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,rows,write_rows

@lru_cache(maxsize=32)
def load_image(path):return cv2.cvtColor(cv2.imread(str(ROOT/path)),cv2.COLOR_BGR2RGB)

@lru_cache(maxsize=32)
def font(size):return ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',size)

def synthetic_face(rng):
    im=Image.new('RGB',(320,200),rng.choice(['white','#ffed60','#ffccc8','#edf5ff']))
    d=ImageDraw.Draw(im)
    d.rectangle((5,5,314,194),outline=rng.choice(['#b21d22','#333','#0c694c']),width=rng.randint(1,4))
    d.text((15,12),rng.choice(['오늘의 행사','お買得','SPECIAL OFFER','NEW ARRIVAL','신선한 상품']),font=font(20),fill='#222')
    # Glyphs are appearance only: no transcripts, amount fields or OCR targets exist.
    if rng.random()<.7:d.text((15,65),str(rng.randrange(10,9999))+rng.choice(['원','円','']),font=font(52),fill=rng.choice(['#111','#c42120','#102c58']))
    else:
        for y in [65,100,135]:d.text((15,y),rng.choice(['OPEN','SALE','안내','WELCOME','限定販売']),font=font(24),fill='#222')
    for x in range(16,180,3):
        if rng.random()<.6:d.rectangle((x,166,x+rng.randrange(1,3),185),fill='#333')
    return np.asarray(im)

def local_shape(rng,kind):
    if kind=='quad':return np.array([[0,0],[319,0],[319,199],[0,199]],np.float32)
    if kind=='rounded':
        points=[]
        for cx,cy,a in [(292,27,-90),(292,172,0),(27,172,90),(27,27,180)]:
            for angle in np.linspace(a,a+90,5):points.append([cx+27*math.cos(math.radians(angle)),cy+27*math.sin(math.radians(angle))])
        return np.asarray(points,np.float32)
    if kind=='notched':return np.array([[0,0],[319,0],[319,150],[275,199],[45,199],[0,150]],np.float32)
    return np.array([[160+(155 if i%2==0 else 125)*math.cos(i*math.pi/10),100+(96 if i%2==0 else 76)*math.sin(i*math.pi/10)] for i in range(20)],np.float32)

def make(seed,sources,size=384):
    rng=random.Random(seed);np_rng=np.random.default_rng(seed)
    labels=np.zeros((size,size),np.uint16);valid=np.ones((size,size),np.uint8)*255
    source=rng.choice(sources) if sources and rng.random()<.85 else None
    if source:
        raw=load_image(source['image']);h,w=raw.shape[:2];im=cv2.resize(raw,(size,size))
        for x0,y0,x1,y1 in source['boxes']:
            cv2.rectangle(valid,(max(0,int(x0*size/w)-2),max(0,int(y0*size/h)-2)),(min(size-1,int(x1*size/w)+2),min(size-1,int(y1*size/h)+2)),0,-1)
    else:
        im=np.full((size,size,3),rng.randint(90,225),np.uint8)
        for _ in range(rng.randint(6,20)):
            x,y=rng.randrange(size),rng.randrange(size)
            cv2.rectangle(im,(x,y),(x+rng.randrange(15,90),y+rng.randrange(35,140)),tuple(rng.randrange(30,230) for _ in range(3)),-1)
    count=0 if rng.random()<.14 else rng.randint(1,4)
    cells=[(96,96),(288,96),(96,288),(288,288)];rng.shuffle(cells)
    placements=[]
    for ident,(cx,cy) in enumerate(cells[:count],1):
        w=rng.uniform(55,175);h=rng.uniform(35,150)
        if rng.random()<.55:h=w/rng.uniform(1.4,3.4)
        angle=rng.uniform(-40,40);theta=math.radians(angle)
        center=np.array([cx+rng.uniform(-16,16),cy+rng.uniform(-16,16)])
        rect=np.array([[-w/2,-h/2],[w/2,-h/2],[w/2,h/2],[-w/2,h/2]])
        rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        quad=(rect@rotation.T+center+np_rng.uniform(-.06,.06,(4,2))*[w,h]).astype(np.float32)
        local=np.array([[0,0],[319,0],[319,199],[0,199]],np.float32)
        matrix=cv2.getPerspectiveTransform(local,quad)
        texture_source=None
        if sources and rng.random()<.6:
            candidate=rng.choice(sources)
            if candidate['boxes']:
                raw=load_image(candidate['image']);b=rng.choice(candidate['boxes']);x0,y0,x1,y1=map(int,b)
                texture=raw[max(0,y0):max(y0+1,y1),max(0,x0):max(x0+1,x1)]
                if texture.size:face=cv2.resize(texture,(320,200));texture_source=candidate['id']
                else:face=synthetic_face(rng)
            else:face=synthetic_face(rng)
        else:face=synthetic_face(rng)
        kind=rng.choices(['quad','rounded','notched','burst'],[.65,.15,.1,.1])[0]
        shape=local_shape(rng,kind)
        polygon=cv2.perspectiveTransform(shape[None],matrix)[0]
        mask=np.zeros((size,size),np.uint8);cv2.fillPoly(mask,[np.rint(polygon).astype(np.int32)],255)
        shadow=cv2.GaussianBlur(np.roll(mask,3,axis=0),(9,9),2)/255*.22
        im=(im.astype(np.float32)*(1-shadow[...,None])).astype(np.uint8)
        warped=cv2.warpPerspective(face,matrix,(size,size),flags=cv2.INTER_LINEAR,borderValue=(255,255,255))
        im[mask>0]=warped[mask>0];labels[mask>0]=ident;valid[mask>0]=255
        placements.append({'id':ident,'kind':kind,'polygon':polygon.tolist(),'texture_source':texture_source})
    if rng.random()<.3:im=cv2.GaussianBlur(im,(3,3),rng.uniform(.25,.8))
    if rng.random()<.5:
        gain=rng.uniform(.7,1.2);noise=np_rng.normal(0,rng.uniform(0,3),im.shape)
        im=np.clip(im*gain+noise,0,255).astype(np.uint8)
    return im,labels,valid,placements,source['id'] if source else None

def generate(split,count,seed):
    sources=rows('public',split);out=ROOT/'data/composite-v1'/split;out.mkdir(parents=True,exist_ok=True);records=[]
    for n in range(count):
        im,labels,valid,objects,bg=make(seed+n,sources)
        image=out/f'{n:06d}.jpg';mask=out/f'{n:06d}.png';valid_path=out/f'{n:06d}-valid.png'
        cv2.imwrite(str(image),cv2.cvtColor(im,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,93])
        cv2.imwrite(str(mask),labels);cv2.imwrite(str(valid_path),valid)
        records.append({'id':f'composite-{split}-{n}','image':image.relative_to(ROOT).as_posix(),'mask':mask.relative_to(ROOT).as_posix(),
          'valid_mask':valid_path.relative_to(ROOT).as_posix(),'objects':objects,'background_source':bg,'split':split,'seed':seed+n,
          'domain':'synthetic-placement-with-real-retail-backgrounds','annotation':'exact-visible-object-mask',
          'sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'mask_sha256':hashlib.sha256(mask.read_bytes()).hexdigest()})
    write_rows(out.parent/(split+'.jsonl'),records)
    print(f'{split}: {count} scenes, {sum(len(r["objects"]) for r in records)} physical signs/cards with outline masks',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=int,default=1600);p.add_argument('--val',type=int,default=160);p.add_argument('--test',type=int,default=200);a=p.parse_args()
    for split,count,seed in [('train',a.train,11000),('val',a.val,2200000),('test',a.test,3300000)]:generate(split,count,seed)
