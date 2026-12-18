"""Collect reusable public photos/crops without treating bounding boxes as contour masks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from PIL import Image
from common import ROOT,write_rows

def collect(source):
    source=Path(source).resolve();dest=ROOT/'data/public';dest.mkdir(parents=True,exist_ok=True)
    source_rows=[]
    for split in ['train','val']:
        p=source/(split+'.jsonl')
        if p.exists():source_rows.extend(json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s)
    if not source_rows:raise RuntimeError('No downloaded public photo manifest found')
    buckets={'train':[],'val':[],'test':[]}
    for n,r in enumerate(source_rows):
        split='train' if r['split']=='train' and n%5 else 'val' if r['split']=='train' else 'test'
        src=(source.parents[1]/r['image']).resolve()
        if not src.is_file():raise FileNotFoundError(src)
        target=dest/'images'/(r['id']+'.jpg');target.parent.mkdir(exist_ok=True)
        if not target.exists():shutil.copyfile(src,target)
        item={k:v for k,v in r.items() if k not in ['lines','reviewed','annotation_scope']}
        item.update(image=target.relative_to(ROOT).as_posix(),split=split,annotation_scope='bounding_boxes_only_not_contours',contour_reviewed=False)
        buckets[split].append(item)
    for split,records in buckets.items():write_rows(dest/(split+'.jsonl'),records)
    provenance={'source':'https://huggingface.co/datasets/openfoodfacts/price-tag-detection','license':'CC-BY-SA-4.0',
      'counts':{s:len(r) for s,r in buckets.items()},'use':'photo backgrounds and label-face textures; boxes are not contour ground truth',
      'polygon_source_candidate':'https://universe.roboflow.com/daniel-kaldheim-4f58q/price-tags-c79pp','polygon_source_license':'CC-BY-4.0'}
    (dest/'SOURCES.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(provenance,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default=str(ROOT.parent/'pricepop-ocr/data/public'));collect(p.parse_args().source)
