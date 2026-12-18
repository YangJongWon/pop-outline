"""Import published object polygons. Bounding boxes and amount/text classes are rejected."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from common import ROOT,rows,write_rows

def import_coco(annotation,images,split,classes,source,license_name):
    forbidden={'price-tag-price','price','text','digits','amount'}
    if any(c.lower() in forbidden for c in classes):raise ValueError('Choose whole physical sign/card classes, not amount or text regions')
    data=json.loads(Path(annotation).read_text(encoding='utf-8'));categories={c['id']:c['name'] for c in data['categories']}
    accepted={i for i,name in categories.items() if name in classes}
    if not accepted:raise ValueError('No requested physical-object class exists in this dataset')
    grouped={}
    for a in data['annotations']:
        if a['category_id'] in accepted:
            segmentation=a.get('segmentation')
            if not isinstance(segmentation,list) or not segmentation:raise ValueError('Actual polygon annotations are required; boxes/RLE are not imported as polygons')
            grouped.setdefault(a['image_id'],[]).append(a)
    def pixel_hash(record):
        if record.get('pixel_sha256'):return record['pixel_sha256']
        im=Image.open(ROOT/record['image']).convert('RGB')
        return hashlib.sha256(np.asarray(im).tobytes()+str(im.size).encode()).hexdigest()
    existing=rows('reviewed',split);known={pixel_hash(r) for r in existing};other={pixel_hash(r) for s in ['train','val','test'] if s!=split for r in rows('reviewed',s)}
    added=[];out=ROOT/'data/reviewed/images';out.mkdir(parents=True,exist_ok=True)
    for image_info in data['images']:
        annotations=grouped.get(image_info['id'],[])
        if not annotations:continue
        filename=(Path(images)/image_info['file_name']).resolve()
        if not filename.is_relative_to(Path(images).resolve()):raise ValueError('Image path escapes the supplied dataset folder')
        image=Image.open(filename).convert('RGB');w,h=image.size
        pixels=np.asarray(image);sha=hashlib.sha256(pixels.tobytes()+str(image.size).encode()).hexdigest()
        if sha in other:raise ValueError('Image already belongs to another split')
        if sha in known:continue
        target=out/(sha+'.png');image.save(target);mask=np.zeros((h,w),np.uint16);objects=[]
        for ident,a in enumerate(annotations,1):
            polygons=[]
            for raw in a['segmentation']:
                points=np.asarray(raw,np.float32).reshape(-1,2)
                if len(points)<3 or not np.isfinite(points).all():raise ValueError('Invalid object polygon')
                points[:,0]=points[:,0].clip(0,w);points[:,1]=points[:,1].clip(0,h)
                cv2.fillPoly(mask,[np.rint(points).astype(np.int32)],ident);polygons.append(points.tolist())
            objects.append({'id':ident,'polygon':max(polygons,key=lambda p:abs(cv2.contourArea(np.asarray(p,np.float32)))),'polygons':polygons,'kind':categories[a['category_id']]})
        maskpath=out/(sha+'-mask.png');cv2.imwrite(str(maskpath),mask)
        file_sha=hashlib.sha256(target.read_bytes()).hexdigest()
        record={'id':'coco-'+sha[:20],'image':target.relative_to(ROOT).as_posix(),'mask':maskpath.relative_to(ROOT).as_posix(),'objects':objects,
          'sha256':file_sha,'mask_sha256':hashlib.sha256(maskpath.read_bytes()).hexdigest(),'pixel_sha256':sha,'split':split,'domain':'real',
          'contour_reviewed':True,'annotation':'published-whole-object-polygons','source':source,'license':license_name}
        known.add(sha);added.append(record)
    write_rows(ROOT/'data/reviewed'/(split+'.jsonl'),existing+added)
    print(json.dumps({'imported_images':len(added),'physical_objects':sum(len(r['objects']) for r in added),'split':split}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--coco',required=True);p.add_argument('--images',required=True);p.add_argument('--split',required=True,choices=['train','val','test']);p.add_argument('--class',dest='classes',action='append',required=True);p.add_argument('--source',required=True);p.add_argument('--license',required=True,dest='license_name');a=p.parse_args()
    import_coco(a.coco,a.images,a.split,a.classes,a.source,a.license_name)
