import argparse
import hashlib
import json
import time
import cv2
import numpy as np
import onnxruntime as ort
from common import ROOT,rows,prepare,border_target,extract

class Reader:
    def __init__(self,run):
        folder=ROOT/'web/models'/run;self.manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(folder/self.manifest['file']),sess_options=options,providers=['CPUExecutionProvider'])
    def read(self,image,options=None):
        x,meta=prepare(image);raw=self.session.run(None,{'images':x[None]})[0]
        return extract(raw,meta,**(options or {})),raw

def verify():
    hashes={};sources={};counts={}
    for split in ['train','val','test']:
        records=rows('composite-v1',split)+rows('reviewed',split);counts[split]=len(records)
        for r in records:
            actual=hashlib.sha256((ROOT/r['image']).read_bytes()).hexdigest()
            if r.get('sha256') and actual!=r['sha256']:raise RuntimeError('Image changed after annotation')
            if actual in hashes and hashes[actual]!=split:raise RuntimeError('Image leaked across dataset splits')
            hashes[actual]=split
            mask_hash=hashlib.sha256((ROOT/r['mask']).read_bytes()).hexdigest()
            if r.get('mask_sha256') and mask_hash!=r['mask_sha256']:raise RuntimeError('Outline mask changed after annotation')
            for source in [r.get('background_source'),*[o.get('texture_source') for o in r.get('objects',[])]]:
                if source:
                    if source in sources and sources[source]!=split:raise RuntimeError('Source photo leaked across splits')
                    sources[source]=split
    return {'counts':counts,'duplicate_images_across_splits':0,'source_photos_across_splits':0}

def evaluate_records(reader,records):
    inter=union=gt_boundary_n=pred_boundary_n=gt_close=pred_close=0
    total_gt=tp50=tp75=total_pred=0;latencies=[];matched_ious=[];ranked=[];examples=[]
    for index,r in enumerate(records):
        image=cv2.cvtColor(cv2.imread(str(ROOT/r['image'])),cv2.COLOR_BGR2RGB)
        labels=cv2.imread(str(ROOT/r['mask']),cv2.IMREAD_UNCHANGED)
        valid=cv2.imread(str(ROOT/r['valid_mask']),0)>0 if r.get('valid_mask') else np.ones(labels.shape,bool)
        started=time.perf_counter();objects,raw=reader.read(image);latencies.append((time.perf_counter()-started)*1000)
        # Metrics refer to polygon output, not just the network's foreground logits.
        pred_masks=[];union_pred=np.zeros(labels.shape,np.uint8)
        for o in objects:
            mask=np.zeros(labels.shape,np.uint8);cv2.fillPoly(mask,[np.rint(o['polygon']).astype(np.int32)],1)
            if np.sum(mask&valid)/max(1,np.sum(mask))<.5:continue
            mask&=valid.astype(np.uint8);pred_masks.append((o,mask));union_pred|=mask
        truth=(labels>0)&valid;inter+=int(np.sum((union_pred>0)&truth));union+=int(np.sum((union_pred>0)|truth))
        gtb=(border_target(labels)>0)&valid;pb=(union_pred-cv2.erode(union_pred,np.ones((3,3),np.uint8)))>0
        # Two-pixel boundary tolerance at the original composite image resolution.
        gt_dilate=cv2.dilate(gtb.astype(np.uint8),np.ones((5,5),np.uint8))>0
        p_dilate=cv2.dilate(pb.astype(np.uint8),np.ones((5,5),np.uint8))>0
        gt_boundary_n+=int(gtb.sum());pred_boundary_n+=int(pb.sum());gt_close+=int((gtb & p_dilate).sum());pred_close+=int((pb & gt_dilate).sum())
        truth_masks=[((labels==i)&valid) for i in np.unique(labels) if i and int(((labels==i)&valid).sum())>=32]
        total_gt+=len(truth_masks);total_pred+=len(pred_masks);used50=set();used75=set()
        for o,p in sorted(pred_masks,key=lambda z:-z[0]['confidence']):
            overlaps=[float(np.sum((p>0)&g)/max(1,np.sum((p>0)|g))) for g in truth_masks]
            options=[(v,j) for j,v in enumerate(overlaps) if j not in used50];overlap,j=max(options,default=(0,-1));hit50=overlap>=.5
            if hit50:tp50+=1;used50.add(j);matched_ious.append(overlap)
            ranked.append((o['confidence'],int(hit50)))
            options=[(v,j) for j,v in enumerate(overlaps) if j not in used75];overlap75,j75=max(options,default=(0,-1))
            if overlap75>=.75:tp75+=1;used75.add(j75)
        if len(examples)<12:examples.append({'image':r['image'],'ground_truth_objects':len(truth_masks),'predicted_objects':len(pred_masks),'outlines':objects})
        if (index+1)%25==0:print(f'outline evaluation {index+1}/{len(records)}',flush=True)
    bp=pred_close/max(1,pred_boundary_n);br=gt_close/max(1,gt_boundary_n)
    p50=tp50/max(1,total_pred);r50=tp50/max(1,total_gt)
    return {'images':len(records),'mask_iou':inter/max(1,union),'boundary_precision_2px':bp,'boundary_recall_2px':br,'boundary_f1_2px':2*bp*br/max(1e-9,bp+br),
       'ground_truth_objects':total_gt,'predicted_objects':total_pred,'object_precision_iou50':p50,'object_recall_iou50':r50,'object_f1_iou50':2*p50*r50/max(1e-9,p50+r50),
       'object_recall_iou75':tp75/max(1,total_gt),'mean_matched_polygon_iou':float(np.mean(matched_ious)) if matched_ious else 0,
       'p50_cpu_ms':float(np.median(latencies)) if latencies else None,'p95_cpu_ms':float(np.percentile(latencies,95)) if latencies else None,'examples':examples}

def evaluate(run,split='test'):
    reader=Reader(run);report={'task':'physical-object-outline','run':run,'audit':verify(),'split':split,
        'composite_outline_evaluation':evaluate_records(reader,rows('composite-v1',split)),'real_contour_evaluation':None,
        'real_contour_note':'Public original photos have bounding boxes only. Real object-outline accuracy is not measured without reviewed polygons.'}
    actual=rows('reviewed',split)
    if actual:report['real_contour_evaluation']=evaluate_records(reader,actual)
    out=ROOT/'runs'/run;out.mkdir(parents=True,exist_ok=True)
    (out/('evaluation.json' if split=='test' else 'validation.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:({a:b for a,b in v.items() if a!='examples'} if isinstance(v,dict) else v) for k,v in report.items()},ensure_ascii=True,indent=2),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='outline-v1');p.add_argument('--split',choices=['val','test'],default='test');a=p.parse_args();evaluate(a.run,a.split)
