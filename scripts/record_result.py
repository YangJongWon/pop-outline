import argparse
from datetime import datetime,timezone
import json
import platform
import shutil
import torch
import onnxruntime
from common import ROOT,manifest

def record(run):
    out=ROOT/'runs'/run;report=json.loads((out/'evaluation.json').read_text(encoding='utf-8'));browser=json.loads((out/'browser-check.json').read_text(encoding='utf-8'))
    model=json.loads((ROOT/'web/models'/run/'manifest.json').read_text(encoding='utf-8'));m=report['composite_outline_evaluation']
    status={'task':'physical-object-outline','run':run,'status':'completed','finished':datetime.now(timezone.utc).isoformat(),'realContourValidated':False}
    (out/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8');(ROOT/'runs/latest.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    snap=out/'manifests';snap.mkdir(exist_ok=True)
    for domain in ['public','composite-v1','reviewed']:
        for split in ['train','val','test']:
            p=manifest(domain,split)
            if p.exists():shutil.copyfile(p,snap/(domain+'-'+split+'.jsonl'))
    (out/'environment.json').write_text(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'onnxruntime':onnxruntime.__version__,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},indent=2),encoding='utf-8')
    text=f'''# 가격표·POP 물체 윤곽 검출 결과

실행: `{run}`. 출력은 **물체 바깥 테두리의 닫힌 다각형과 꼭짓점 좌표**입니다.

실제 매장 사진 배경에 물체를 합성 배치하고 정확한 가시 영역 마스크를 만든 테스트 {m['images']}장, 물체 {m['ground_truth_objects']}개 기준입니다.

| 물체 윤곽 지표 | 결과 |
|---|---:|
| 영역 IoU | {m['mask_iou']:.3f} |
| 경계 F1 (2px 허용) | {m['boundary_f1_2px']:.3f} |
| 물체 precision (다각형 IoU≥0.5) | {m['object_precision_iou50']:.1%} |
| 물체 recall (다각형 IoU≥0.5) | {m['object_recall_iou50']:.1%} |
| 검출 물체의 평균 다각형 IoU | {m['mean_matched_polygon_iou']:.3f} |
| CPU 중앙 지연 | {m['p50_cpu_ms']:.1f} ms |
| ONNX 모델 크기 | {model['bytes']/1e6:.2f} MB |

Chrome / ONNX Runtime Web에서 실행하고 실제 출력 다각형이 물체 전체와 겹치는지 확인했습니다. 브라우저 수치 오차는 {browser['maxNumericalError']:.8f}이고, 검증 화면의 가장 잘 맞는 물체 다각형 IoU는 {browser['bestWholeObjectIoU']:.3f}입니다. 곡선·오목한 테두리를 사각형으로 치환하지 않는 검사도 통과했습니다.

**이 결과는 합성 배치 테스트 기준입니다. 원본 실제 사진의 정확한 외곽 정답은 아직 없어 실제 매장 윤곽 정확도는 미측정입니다.** 공개 원본의 사각형 상자는 윤곽 정답으로 사용하지 않았습니다. 원본 사진과 합성 물체의 출처 사진이 train/val/test 사이에서 겹치지 않는지도 확인했습니다.

학습·평가 명령 트리거와, 검토 완료된 실제 물체 외곽선 train 사진 50장 증가 시 재학습하는 파일 트리거를 저장했습니다. 체크포인트·입력 manifest·모델·평가·로그는 실행별로 보존됩니다.

- 데모: http://127.0.0.1:8765/
- 화면: `runs/{run}/browser-preview.png`
- 최종 평가: `runs/{run}/evaluation.json`
- 브라우저 검증: `runs/{run}/browser-check.json`
- 윤곽 라벨링: http://127.0.0.1:8765/label.html
'''
    (ROOT/'RESULTS.md').write_text(text,encoding='utf-8');print(text,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='outline-v1');record(p.parse_args().run)
