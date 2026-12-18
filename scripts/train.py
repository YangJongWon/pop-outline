import argparse
import hashlib
import json
import random
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from common import ROOT,rows,border_target,manifest,prepare
from model import OutlineNet

class Masks(Dataset):
    def __init__(self,split):
        self.items=rows('composite-v1',split)+rows('reviewed',split);self.training=split=='train'
        if not self.items:raise RuntimeError('No outline masks; run synth.py or import reviewed polygons first')
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        r=self.items[index]
        im=cv2.cvtColor(cv2.imread(str(ROOT/r['image'])),cv2.COLOR_BGR2RGB)
        labels=cv2.imread(str(ROOT/r['mask']),cv2.IMREAD_UNCHANGED)
        valid=cv2.imread(str(ROOT/r['valid_mask']),0) if r.get('valid_mask') else np.full(labels.shape,255,np.uint8)
        if im.shape[:2]!=(384,384):
            prepared,meta=prepare(im);im=np.rint(prepared.transpose(1,2,0)*255).astype(np.uint8)
            nw,nh=round(labels.shape[1]*meta['ax']),round(labels.shape[0]*meta['ay']);left,top=meta['left'],meta['top']
            label_canvas=np.zeros((384,384),np.uint16);valid_canvas=np.zeros((384,384),np.uint8)
            label_canvas[top:top+nh,left:left+nw]=cv2.resize(labels,(nw,nh),interpolation=cv2.INTER_NEAREST)
            valid_canvas[top:top+nh,left:left+nw]=cv2.resize(valid,(nw,nh),interpolation=cv2.INTER_NEAREST);labels,valid=label_canvas,valid_canvas
        target=np.stack((labels>0,border_target(labels)>0)).astype(np.float32)
        if self.training and random.random()<.5:im=im[:,::-1].copy();target=target[:,:,::-1].copy();valid=valid[:,::-1].copy()
        return torch.from_numpy(im.transpose(2,0,1).copy()).float()/255,torch.from_numpy(target),torch.from_numpy(valid.copy()).float()[None]/255

def loss_fn(raw,target,valid):
    raw=raw.float();pred=raw.sigmoid();den=valid.sum().clamp(min=1)
    fg=(F.binary_cross_entropy_with_logits(raw[:,0:1],target[:,0:1],reduction='none')*valid).sum()/den
    edge=(F.binary_cross_entropy_with_logits(raw[:,1:2],target[:,1:2],reduction='none',pos_weight=torch.tensor(8.,device=raw.device))*valid).sum()/den
    intersection=(pred*target*valid).sum((0,2,3));union=((pred+target)*valid).sum((0,2,3))
    dice=1-(2*intersection+1)/(union+1)
    return fg+dice[0]+.7*edge+.5*dice[1]

def worker(_):cv2.setNumThreads(1)

def train(a):
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu';net=OutlineNet().to(device)
    if a.init:net.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=False)['state'])
    loaders={s:DataLoader(Masks(s),batch_size=a.batch,shuffle=s=='train',num_workers=a.workers if s=='train' else 0,worker_init_fn=worker,persistent_workers=s=='train' and a.workers>0) for s in ['train','val']}
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    out=ROOT/'runs'/a.run;out.mkdir(parents=True,exist_ok=True);history=[];best=float('inf');step=0;started=time.time()
    digest=hashlib.sha256()
    for domain in ['composite-v1','reviewed']:
        for split in ['train','val']:
            p=manifest(domain,split)
            if p.exists():digest.update(p.read_bytes())
    print(json.dumps({'task':'physical-object-outline','device':device,'parameters':sum(p.numel() for p in net.parameters()),'train':len(loaders['train'].dataset),'val':len(loaders['val'].dataset)}),flush=True)
    for epoch in range(a.epochs):
        net.train();total=[]
        for x,y,v in loaders['train']:
            x,y,v=x.to(device),y.to(device),v.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):loss=loss_fn(net(x),y,v)
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5);scaler.step(opt);scaler.update()
            total.append(float(loss.detach()));step+=1
            if step%50==0:print(f'outline epoch={epoch+1} step={step} loss={np.mean(total):.4f} elapsed={time.time()-started:.0f}s',flush=True)
        net.eval();vl=[];inter=union=0
        with torch.inference_mode():
            for x,y,v in loaders['val']:
                x,y,v=x.to(device),y.to(device),v.to(device);raw=net(x);vl.append(float(loss_fn(raw,y,v)))
                pred=raw[:,0:1].sigmoid()>=.5;truth=y[:,0:1]>0;valid=v>0
                inter+=int((pred&truth&valid).sum());union+=int(((pred|truth)&valid).sum())
        row={'epoch':epoch+1,'step':step,'train_loss':float(np.mean(total)),'val_loss':float(np.mean(vl)),'val_mask_iou':inter/max(1,union),'elapsed_seconds':time.time()-started}
        history.append(row);print(json.dumps(row),flush=True)
        payload={'state':{k:v.detach().cpu() for k,v in net.state_dict().items()},'task':'physical-object-outline','seed':a.seed,'history':history,'data_sha256':digest.hexdigest(),'config':vars(a)}
        for name in (['last.pt','best.pt'] if row['val_loss']<best else ['last.pt']):
            temp=out/(name+'.part');torch.save(payload,temp);temp.replace(out/name)
        best=min(best,row['val_loss']);(out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    print('DONE outline training',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='outline-v1');p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=12);p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=813);p.add_argument('--init');train(p.parse_args())
