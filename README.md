# 가격표·POP 물체 윤곽 검출

목표는 **종이 가격표, 카드, POP 안내판 물체 전체의 바깥 테두리**를 찾는 것입니다. 출력은 원본 이미지 좌표의 닫힌 다각형 `polygon`과 신뢰도입니다. 회전한 사각형뿐 아니라 둥근 모서리, 오목한 모양과 돌출형 POP의 경계도 표현합니다.

`RGB 사진 → 경량 영역/물체 경계 분할 모델 → 물체별 윤곽 추적 → 다각형 꼭짓점 좌표`

![가격표·POP의 바깥 윤곽과 꼭짓점](docs/browser-preview.png)

학습된 ONNX 모델을 포함합니다. 평가 수치는 [RESULTS.md](RESULTS.md), 이미지 출처는 [docs/SOURCES.md](docs/SOURCES.md)에 있습니다.

## 실행

```powershell
git clone https://github.com/YangJongWon/pop-outline.git
cd pop-outline
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd ci --ignore-scripts
npm.cmd run vendor
.\start.cmd
```

데모: <http://127.0.0.1:8765/>. 사진을 선택하고 **윤곽 찾기**를 누르면 초록색 외곽선과 주황색 꼭짓점을 표시합니다. **윤곽 좌표 저장**으로 JSON을 받을 수 있습니다.

```javascript
import * as ort from './vendor/ort.wasm.min.mjs';
import {createOutlineDetector} from './outline.js';
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
const detector = await createOutlineDetector({ort});
const result = await detector.detect(imageBitmap);
// result.objects = [{polygon:[[x,y],...], confidence, area}, ...]
await detector.release();
```

이 컴퓨터에서는 기존 `../kigenocr/.venv/Scripts/python.exe`의 학습 환경을 재사용합니다. 별도 환경은 `requirements.txt`를 설치하고 `POP_OUTLINE_PYTHON`으로 지정할 수 있습니다. JS 의존성 재설치는 `npm.cmd ci --ignore-scripts`, WASM 복사는 `npm.cmd run vendor`입니다. 모델은 작은 U-Net 형태의 직접 구현한 분할기이며, 입력 384×384에서 물체 영역과 물체 경계 두 채널을 예측합니다.

## 1. 데이터 수집·윤곽 정답 제작

```powershell
.\collect.cmd
.\scripts\python.cmd scripts/synth.py
```

공개 사진 1,247장은 이미 다운로드된 [Open Food Facts 데이터](https://huggingface.co/datasets/openfoodfacts/price-tag-detection)를 독립 프로젝트로 가져왔습니다. 원본 URL과 CC-BY-SA-4.0 출처를 `data/public/SOURCES.json`과 각 manifest에 보존합니다.

이 데이터의 **사각형 상자는 윤곽 정답으로 사용하지 않습니다.** 사진은 배경과 카드 표면 질감에 사용합니다. 그 위에 가격표·POP 물체를 회전·원근 변환해 배치하고, 실제로 배치한 도형의 가시 영역을 인스턴스 마스크로 저장합니다. 원래 사진 속 라벨 영역은 정답을 알 수 없으므로 학습·평가에서 무시합니다. 학습 1,600장, 검증 160장, 테스트 200장이고, 출처 사진도 분할 사이에서 겹치지 않도록 나눕니다.

찾은 공개 [가격표 인스턴스 분할 데이터](https://universe.roboflow.com/daniel-kaldheim-4f58q/price-tags-c79pp)는 CC-BY-4.0이지만 이번 환경의 다운로드 요청은 HTTP 403으로 실패했습니다. 그 데이터를 확보했다고 표시하지 않습니다. 원본 실제 사진의 외곽 정확도는 검토된 폴리곤 정답이 있어야 측정할 수 있습니다.

실제 사진 정답 제작: <http://127.0.0.1:8765/label.html>. **공개 사진 불러오기** 또는 직접 촬영한 사진을 선택하고, 물체의 바깥 테두리를 따라 점을 찍어 닫힌 다각형을 저장합니다. 공개 사진의 분할은 그대로 유지됩니다. 새 사진은 동일 이미지가 서로 다른 분할에 들어가지 않도록 해시로 분할을 고정합니다.

공개 COCO 폴리곤 데이터가 확보되면 다음처럼 물체 전체 클래스만 가져올 수 있습니다.

```powershell
.\scripts\python.cmd scripts/import_coco.py --coco annotations.json --images images --split train --class price-tags --source DATASET_URL --license CC-BY-4.0
```

박스만 있는 라벨이나 숫자·문자 영역 클래스는 물체 외곽선 정답으로 변환하지 않습니다.

## 2. 웹 로직

`web/outline.js`는 ONNX Runtime Web으로 영역과 경계를 추론한 후, 연결 영역을 분리하고 픽셀 테두리를 추적해 다각형으로 단순화합니다. 물체 모양을 그 물체를 감싸는 사각형으로 대체하지 않습니다. 반환 좌표는 원본 사진 크기로 복원합니다. 작은 오검출 제거 기준과 단순화 오차는 `config.json`에서 조정할 수 있습니다.

### 화면 밖 잘림과 복수 물체

기본 `objects` 배열은 복수 물체와 화면 경계에 닿는 물체를 모두 반환합니다. 각 물체에 다음 완전성 메타데이터를 붙입니다.

```javascript
object.completeness = {
  isCompleteInFrame: false,
  status: 'touching_image_border',
  edges: ['left'],
  marginModelPixels: 1.5,
  occlusionAssessed: false
};
```

이 판정은 **원본 영상의 테두리 접촉을 이용한 보수적 잘림 판정**입니다. 좌표를 화면 안으로 자르거나 다각형을 단순화하기 전에 확인하며, letterbox 여백도 원본 영상 경계와 구분합니다. 기본 여유는 모델 입력의 1.5픽셀입니다. `isCompleteInFrame:true`는 그 여유를 확보했다는 뜻이며 다른 물체에 가려지지 않았다는 보장은 아닙니다. 가림 여부는 이 판정에서 검사하지 않습니다.

```javascript
// 잘릴 가능성이 있는 물체를 결과에서 제외
const result = await detector.detect(imageBitmap, {includeIncomplete:false});
// 필요하면 원본 영상 경계로부터의 여유를 조정
const all = await detector.detect(imageBitmap, {frameMarginPixels:2});
```

데모의 **화면 경계에 닿는 POP 제외**로 필터를 시험할 수 있습니다. 경계 접촉 물체는 붉은색으로 표시합니다.

### 사각형 기반 앱과 연결

`toRectangleCandidate`는 배치·자르기용 네 점 `quad`와 실제 마스킹용 `maskPolygon`을 함께 반환합니다. `quad`는 회전한 최소 면적 외접 사각형이며 오목한 모양의 정확한 마스크가 아닙니다. 점 순서는 영상 좌표에서 시계방향이고, 가장 위쪽(동률이면 왼쪽) 점부터 시작합니다.

```javascript
import {toRectangleCandidate, maskContainsPoint, pathPolygon} from './outline.js';

const candidates = result.objects.map(o=>toRectangleCandidate(o)).filter(Boolean);
for (const candidate of candidates) {
  const fourCorners = candidate.quad; // 사각형 기반 배치/잘라내기 API에 전달
  const inside = maskContainsPoint(candidate, [pointerX,pointerY]);
  // 내부 판정은 오목한 부분까지 반영합니다.
  context.save();
  pathPolygon(context, candidate.maskPolygon);
  context.clip();
  context.drawImage(imageBitmap, 0, 0);
  context.restore();
}
```

마스크와 좌표는 원본 이미지 픽셀 기준입니다. Canvas 좌표계가 다르면 동일한 변환을 적용해야 합니다. 어댑터는 기본적으로 경계 접촉 또는 완전성 정보가 없는 물체를 제외합니다. 기존 앱이 네 점으로만 내부 판정·마스킹을 수행한다면 위 다각형 함수로 해당 부분을 변경해야 합니다. 외접 사각형만 넘겨서 직접 호환되는 것으로 취급하지 않습니다.

사진은 추론 시 브라우저 안에서 처리됩니다. 라벨링 화면의 저장 버튼을 눌렀을 때만 이 컴퓨터의 `data/reviewed`에 사진·폴리곤·마스크를 저장합니다.

## 3. 학습

```powershell
.\scripts\python.cmd scripts/train.py --run outline-v1 --epochs 10
```

GPU에서 물체 영역 Dice/BCE와 경계 손실로 학습합니다. 숫자·통화·문자 인식 헤드는 없습니다. `runs/<실행명>`에 best/last 체크포인트, 학습 이력과 데이터 지문을 보존합니다.

## 4. 평가

```powershell
.\scripts\python.cmd scripts/export.py --run outline-v1
.\scripts\python.cmd scripts/evaluate.py --run outline-v1 --split val
.\scripts\python.cmd scripts/evaluate.py --run outline-v1 --split test
node scripts/browser-check.mjs outline-v1
npm.cmd test
.\scripts\python.cmd -m unittest discover -s tests -p test_*.py
```

측정 대상은 **출력한 물체 윤곽**입니다. 영역 IoU, 2px 허용 경계 F1, 다각형 IoU 기준 물체 precision/recall, 지연 시간을 평가합니다. 원본 실제 사진에서 정답이 없는 구역은 평가에서 제외하며, 합성 배치 성능을 실제 매장 성능으로 표시하지 않습니다.

`runs/outline-v1/evaluation.json`이 최종 테스트 결과이고, `browser-preview.png`는 브라우저에서 추론한 윤곽 화면입니다. Chrome 검증은 수치 일치, 비사각형 외곽 출력, 물체 전체와의 겹침, 라벨링 화면을 확인합니다.

## 5. 재실행 트리거·보존

```powershell
# 새 실행 폴더에 학습 → ONNX export → 윤곽 평가 → 이력 보존
.\train-and-evaluate.cmd

# 검토 완료된 실제 외곽선 train 사진 50장 증가 시 자동 실행
.\watch.cmd
.\watch.cmd --once

# 창 없이 데모/감시 시작 및 중지
powershell -ExecutionPolicy Bypass -File scripts/start-background.ps1 -Service server
powershell -ExecutionPolicy Bypass -File scripts/start-background.ps1 -Service watcher
powershell -ExecutionPolicy Bypass -File scripts/stop-background.ps1 -Service watcher
powershell -ExecutionPolicy Bypass -File scripts/stop-background.ps1 -Service server
```

파이프라인은 입력 manifest 스냅샷과 로그를 보관하며, 기존 실행 폴더를 덮어쓰지 않습니다. 실패하면 신규 라벨 상태를 소비하지 않고 다시 시도합니다. 감시 대상은 검토 완료된 **물체 외곽선** 라벨입니다. 출력 모델은 실행별로 `web/models/<실행명>`에 남으며 데모의 `?run=<실행명>`으로 열 수 있습니다. 로그인 자동 시작 예약 작업은 등록하지 않습니다.
