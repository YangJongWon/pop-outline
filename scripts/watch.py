import argparse
import json
from datetime import datetime,timezone
import subprocess
import sys
import time
from common import ROOT,rows

def check(force=False):
    cfg=json.loads((ROOT/'config.json').read_text())['trigger'];statefile=ROOT/'runs/watcher-state.json'
    state=json.loads(statefile.read_text()) if statefile.exists() else {'trained_ids':[]}
    ids={r['id'] for r in rows('reviewed','train') if r.get('contour_reviewed') is True}
    pending=ids-set(state['trained_ids']);print(json.dumps({'task':'physical-object-outline','new_reviewed_outline_images':len(pending),'required':cfg['newReviewedImages']}),flush=True)
    if len(pending)<cfg['newReviewedImages'] and not force:return
    if (ROOT/'runs/pipeline.lock').exists():return
    run=datetime.now(timezone.utc).strftime('outline-trigger-%Y%m%dT%H%M%SZ')
    result=subprocess.run([sys.executable,'-u','scripts/pipeline.py','--run',run],cwd=ROOT)
    if result.returncode:return
    state.update(trained_ids=sorted(ids),last_run=run);statefile.parent.mkdir(exist_ok=True)
    temp=statefile.with_suffix('.part');temp.write_text(json.dumps(state,indent=2),encoding='utf-8');temp.replace(statefile)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--force',action='store_true');a=p.parse_args()
    while True:
        check(a.force)
        if a.once:break
        time.sleep(json.loads((ROOT/'config.json').read_text())['trigger']['pollSeconds'])
