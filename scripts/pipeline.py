import argparse
from datetime import datetime,timezone
import json
import os
import re
import shutil
import subprocess
import sys
from common import ROOT,manifest

def pipeline(run,epochs=10,collect=False):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,100}',run):raise ValueError('Invalid run ID')
    out=ROOT/'runs'/run
    if out.exists():raise RuntimeError('Choose a new run ID; existing outline results are preserved')
    out.mkdir(parents=True);lock=ROOT/'runs/pipeline.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('An outline training pipeline is already running')
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';status={'task':'physical-object-outline','run':run,'status':'running','started':datetime.now(timezone.utc).isoformat()}
    def save(): (out/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    def execute(script,*args):
        status['phase']=script;save();command=[sys.executable,'-u','scripts/'+script,*map(str,args)]
        with (out/'pipeline.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            if process.wait():raise subprocess.CalledProcessError(process.returncode,command)
    try:
        if collect or not manifest('public','train').exists():execute('collect.py')
        if not manifest('composite-v1','train').exists():execute('synth.py')
        snapshot=out/'manifests';snapshot.mkdir()
        for domain in ['public','composite-v1','reviewed']:
            for split in ['train','val','test']:
                p=manifest(domain,split)
                if p.exists():shutil.copyfile(p,snapshot/(domain+'-'+split+'.jsonl'))
        env['POP_OUTLINE_MANIFESTS']=str(snapshot)
        execute('train.py','--run',run,'--epochs',epochs)
        execute('export.py','--run',run);execute('evaluate.py','--run',run)
        status.update(status='completed',finished=datetime.now(timezone.utc).isoformat());save()
        (ROOT/'runs/latest.json').write_text(json.dumps(status,indent=2),encoding='utf-8');return status
    except Exception as e:status.update(status='failed',error=str(e));save();raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--epochs',type=int,default=10);p.add_argument('--collect',action='store_true');a=p.parse_args()
    print(json.dumps(pipeline(a.run or datetime.now(timezone.utc).strftime('outline-%Y%m%dT%H%M%SZ'),a.epochs,a.collect),indent=2))
