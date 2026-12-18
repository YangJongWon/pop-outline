import argparse
import base64
import hashlib
from http.server import HTTPServer,SimpleHTTPRequestHandler
import io
import json
import mimetypes
from urllib.parse import urlparse,parse_qs
import cv2
import numpy as np
from PIL import Image
from common import ROOT,rows,write_rows

def public_sources():return {r['id']:r for s in ['train','val','test'] for r in rows('public',s)}

def save_review(payload):
    source=None
    if payload.get('source_id'):
        source=public_sources().get(payload['source_id'])
        if source is None:raise ValueError('Unknown public source image')
        image=Image.open(ROOT/source['image']).convert('RGB')
    else:
        raw=base64.b64decode(payload['image'].split(',',1)[-1],validate=True);image=Image.open(io.BytesIO(raw));image.load();image=image.convert('RGB')
    w,h=image.size
    if max(w,h)>6000:raise ValueError('Use an image up to 6000 px per side')
    buffer=io.BytesIO();image.save(buffer,format='PNG');encoded=buffer.getvalue();sha=hashlib.sha256(encoded).hexdigest()
    n=int(sha[:8],16)%100;split=source['split'] if source else ('train' if n<70 else 'val' if n<85 else 'test')
    objects=[];mask=np.zeros((h,w),np.uint16)
    for i,item in enumerate(payload.get('objects',[]),1):
        polygon=item['polygon']
        if not 3<=len(polygon)<=1000:raise ValueError('Each object needs 3–1000 boundary vertices')
        points=np.asarray(polygon,dtype=np.float32)
        if points.shape!=(len(polygon),2) or not np.isfinite(points).all():raise ValueError('Invalid boundary coordinates')
        if (points[:,0]<0).any() or (points[:,0]>w).any() or (points[:,1]<0).any() or (points[:,1]>h).any():raise ValueError('Boundary outside image')
        if abs(cv2.contourArea(points))<8:raise ValueError('Outline is too small or degenerate')
        cv2.fillPoly(mask,[np.rint(points).astype(np.int32)],i)
        objects.append({'id':i,'polygon':points.tolist(),'kind':'reviewed-physical-sign'})
    if not objects and not payload.get('negative'):raise ValueError('Draw an object outline, or explicitly mark a negative photo')
    if objects and payload.get('negative'):raise ValueError('A negative photo cannot also contain object outlines')
    for s in ['train','val','test']:
        if any(r['sha256']==sha for r in rows('reviewed',s)):raise ValueError('Image already has reviewed outlines')
    out=ROOT/'data/reviewed/images';out.mkdir(parents=True,exist_ok=True)
    path=out/(sha+'.png');path.write_bytes(encoded);maskpath=out/(sha+'-mask.png');cv2.imwrite(str(maskpath),mask)
    record={'id':'reviewed-'+sha[:20],'image':path.relative_to(ROOT).as_posix(),'mask':maskpath.relative_to(ROOT).as_posix(),
       'objects':objects,'sha256':sha,'mask_sha256':hashlib.sha256(maskpath.read_bytes()).hexdigest(),'split':split,
       'contour_reviewed':True,'domain':'real','source_id':source['id'] if source else None,'source':source.get('source') if source else 'local-upload',
       'license':source.get('license') if source else 'user-provided','annotation':'whole-physical-object-outline'}
    records=rows('reviewed',split)+[record];write_rows(ROOT/'data/reviewed'/(split+'.jsonl'),records)
    return {'id':record['id'],'split':split,'objects':len(objects)}

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):super().__init__(*args,directory=str(ROOT/'web'),**kwargs)
    def reply(self,value,status=200):
        data=json.dumps(value,ensure_ascii=False).encode('utf-8');self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        path=urlparse(self.path).path
        if path=='/api/samples':
            used={r.get('source_id') for s in ['train','val','test'] for r in rows('reviewed',s)}
            return self.reply([{k:r[k] for k in ['id','image','split']} for r in public_sources().values() if r['id'] not in used])
        if path.startswith('/data/'):
            target=(ROOT/path.lstrip('/')).resolve()
            if not target.is_relative_to((ROOT/'data').resolve()) or not target.is_file():return self.send_error(404)
            data=target.read_bytes();self.send_response(200);self.send_header('Content-Type',mimetypes.guess_type(target.name)[0] or 'application/octet-stream');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
        return super().do_GET()
    def do_POST(self):
        if self.path!='/api/outlines':return self.send_error(404)
        origin=self.headers.get('Origin')
        if origin and origin!=f'http://{self.headers.get("Host")}':return self.reply({'error':'Cross-origin write rejected'},403)
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send_error(415)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=24*1024*1024:return self.send_error(413)
            return self.reply(save_review(json.loads(self.rfile.read(length))))
        except (ValueError,KeyError,TypeError,IndexError) as error:return self.reply({'error':str(error)},400)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    print(f'Object-outline demo: http://127.0.0.1:{a.port}/',flush=True);HTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
