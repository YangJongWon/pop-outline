import argparse
import hashlib
import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
from common import ROOT
from model import OutlineNet

def export(run):
    torch.set_num_threads(4);saved=torch.load(ROOT/'runs'/run/'best.pt',map_location='cpu',weights_only=False)
    net=OutlineNet().eval();net.load_state_dict(saved['state'])
    out=ROOT/'web/models'/run;out.mkdir(parents=True,exist_ok=True);path=out/'outline.onnx'
    shape=[1,3,384,384];x=((torch.arange(int(np.prod(shape)))%251).float()/250).reshape(shape)
    torch.onnx.export(net,x,str(path),input_names=['images'],output_names=['outline_maps'],opset_version=17,dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    options=ort.SessionOptions();options.intra_op_num_threads=4
    session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    with torch.inference_mode():expected=net(x).numpy()
    actual=session.run(None,{'images':x.numpy()})[0];error=float(np.max(np.abs(expected-actual)))
    if error>.001:raise RuntimeError(f'ONNX parity failed: {error}')
    config=json.loads((ROOT/'config.json').read_text())
    data={'schema':1,'task':'physical-object-outline','run':run,'file':path.name,'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
       'inputShape':shape,'outputChannels':['object_foreground','object_boundary'],'config':config,'data_sha256':saved['data_sha256'],
       'maxExportError':error,'parityFirst64':expected.reshape(-1)[:64].tolist(),'parityBoundary64':expected[0,1].reshape(-1)[:64].tolist(),'realContourValidated':False}
    (out/'manifest.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps({'model_MB':path.stat().st_size/1e6,'max_export_error':error}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='outline-v1');export(p.parse_args().run)
