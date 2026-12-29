# modelingengine

발을 찍은 영상이나 사진 세트로 3D 발 메쉬(GLB, STL, PLY)를 만드는 포토그래메트리 엔진입니다.
SfM(COLMAP), MVS(OpenMVS), 2DGS(gsplat) 세 가지를 조합합니다.

- MVS: 사진에서 직접 삼각측량하므로 아치·발등 같은 큰 곡률이 실제에 가깝지만, 텍스처 없는 피부에서 구멍이 생깁니다.
- 2DGS: 매끈한 표면을 만들지만 적게 찍힌 부위(뒤꿈치·발목)는 실루엣(visual hull) 위치에 머물러 부풉니다.
- 합성(fused): 형상의 위치는 MVS가 정합니다. 뷰마다 2DGS 깊이를 MVS 깊이와 비교해 어긋난 곳은 MVS로 바꾸고, MVS가 비어 있는 곳만 2DGS로 채웁니다.
- 템플릿 정합(template): 위 표면들은 근거가 있는 곳만 그리므로 발목이 찢기고 받침대 조각이 붙고 구멍이 남습니다. 그래서 닫힌 발 템플릿(스캔 22개의 평균 발)을 복원 표면에 맞춰 변형한 것을 최종 형상으로 씁니다. 발 하나의 온전한 모양은 템플릿이 보장하고, 치수와 굴곡은 복원 표면이 정합니다.

원칙은 두 가지입니다. 형상의 위치는 MVS가 정하고, visual hull로는 채우지 않습니다(찍히지 않은 쪽이 풍선처럼 부푸는 원인).
근거가 없는 영역(찍히지 않은 면, 구멍)은 템플릿의 발 모양을 주변 변형에 이어 붙여 채우며, 색은 주변 색을 확산시켜 칠합니다.

## 처리 흐름

```
입력  영상(30~60초, 0.5초당 가장 선명한 1장, 최대 120장) 또는 이미지 폴더(20장 이상)
 │
 ├─ [SfM]   COLMAP: SIFT → 매칭(영상은 이웃·루프 쌍) → 전역 복원
 │          (등록 부족 시 증분식 → 초점거리 보정 후 전역 순으로 재시도) → 위쪽 정렬 → 왜곡 보정
 │  ∥ [분할] BiRefNet(GPU 워커): SfM과 병렬로 프레임별 발 마스크
 │
 ├─ [색 보정] SfM 트랙의 다중 뷰 색으로 이미지별 노출·화이트밸런스 보정
│
├─ [마스크 검사] 마스크 투표 hull과 어긋나는 마스크(빈 마스크·다른 물체·발 일부만) 제거
 │
 ├─ [Dense]  OpenMVS(CPU): 깊이맵 → 점군 → 메쉬 → 마스크 투표로 배경 제거
 │       ∥  2DGS(GPU 워커): visual hull 초기화 → 학습 → (MVS 메쉬 대기) → 깊이를 MVS에 고정 → TSDF 메쉬(열린 메쉬)
 │
 ├─ [템플릿] 발 템플릿을 표면에 정합 (2DGS 워커 안, 약 7초): 강체+축척(좌우 반전 포함) → 변형 그래프로 큰 형태
 │          (MVS에 고정된 2DGS 메쉬) → MVS로 세부 스냅. 발목 위에서 닫힌 watertight 메쉬
 │          정합 실패·발이 아닌 대상: MVS에 고정된 2DGS 메쉬의 구멍을 패치로 닫고 평활
 │          2DGS가 없거나 실패하면: MVS 메쉬 정밀화(RefineMesh) → 같은 방식으로 구멍 닫기
 │
 ├─ [텍스처] OpenMVS TextureMesh
 │
 └─ [내보내기] 뷰 없는 면을 주변 색으로 칠함 → GLB(텍스처, Y-up) / STL·PLY(형상, Z-up, 바닥 z=0)
```

### 자동 폴백

| 상황 | 동작 |
|---|---|
| 분할 마스크 실패 | 카메라 초점 기준 원형 마스크 사용, 2DGS 생략 |
| 일부 프레임만 오분할 (hull 투영의 30% 이상이 마스크 밖) | 그 프레임의 마스크만 버림: 투표·2DGS·텍스처에서 제외, 깊이맵은 제한 없이 계산 |
| 2DGS 실패, `gs_timeout_sec`(300초) 초과, hull-마스크 불일치(뷰의 30% 초과) | MVS 메쉬를 정밀화하고 구멍을 닫아 사용 |
| 템플릿 정합 점수 미달(발이 아닌 대상), 정합 오류, `template="none"` | MVS에 고정된 2DGS 메쉬의 구멍을 패치로 닫아 사용 (`dense.method = fused`) |
| 한쪽에서만 찍힘 (반대편 관측 없음) | 찍힌 면은 복원 표면을 따르고 반대편은 템플릿 모양으로 채움 (`dense.template.evidence`가 작음) |
| GPU 특징점 추출 실패 | CPU로 재시도 |
| 텍스처 매핑 실패 | 형상만 출력 |

## 폴더 구조

```
modelingengine/
├─ photogrammetry/        파이프라인 패키지
│  ├─ __main__.py         CLI (python -m photogrammetry)
│  ├─ pipeline.py         전체 흐름 조율: reconstruct()
│  ├─ config.py           PipelineConfig, 품질 프리셋(QUALITY_PRESETS)
│  ├─ inputs.py           영상 프레임 추출, 이미지 정규화(EXIF 회전·크기 제한)
│  ├─ sfm.py              COLMAP 실행, 모델(.bin) 읽기, 카메라 초점 추정
│  ├─ segment.py          분할 워커 관리, 마스크 왜곡 보정, 다중 뷰 마스크 투표
│  ├─ segment_worker.py   BiRefNet 추론 (GPU 파이썬에서 별도 실행)
│  ├─ color.py            이미지별 노출·화이트밸런스 보정
│  ├─ mvs.py              OpenMVS 단계 실행기 Mvs: mesh() → refine() → texture()
│  ├─ fuse.py             2DGS 워커 관리, 구멍 닫기·평활 마감(템플릿 폴백)
│  ├─ template.py         발 템플릿 정합: 강체 ICP → 변형 그래프(ARAP) → MVS 스냅
│  ├─ assets/foot_template.ply  닫힌 평균 발 템플릿 (스캔 22개 평균, z 최대 = 발바닥)
│  ├─ surface.py          표면 공용 연산: 구멍 닫기(close_holes), 장력 보간(relax), 최대 성분
│  ├─ export.py           뷰 없는 면 색칠, 좌표 변환, GLB/STL/PLY 저장, PLY 정점 색
│  ├─ plyio.py            OpenMVS 점군 PLY 읽기·부분 저장
│  ├─ tools.py            COLMAP/OpenMVS 탐색·실행, 시간 측정
│  └─ gs/                 2DGS 워커 (GPU 파이썬에서 python -m photogrammetry.gs)
│     ├─ __main__.py      워커 진입점: hull → prior → 학습 → MVS 고정 → TSDF 메쉬
│     ├─ scene.py         학습 뷰 로드
│     ├─ hull.py          마스크 visual hull (투표식 space carving)
│     ├─ priors.py        Depth Anything V2 기반 노멀 prior
│     ├─ train.py         2DGS 학습 (RGB + 실루엣 + 노멀 손실)
│     └─ mesh.py          렌더 깊이 TSDF 융합 → 관측된 복셀만 marching cubes
├─ api/                   FastAPI 서버 A (Linux 운영, run_server.sh)
├─ server.py              FastAPI 서버 B (Windows, run_server.bat)
├─ scripts/install_tools.py  COLMAP·OpenMVS 바이너리를 tools/에 설치
├─ tools/                 외부 바이너리 (git 제외)
├─ data/                  입력 영상·이미지 (git 제외, README만 포함)
├─ output/                CLI 결과 (git 제외)
└─ docs/branches/         브랜치별 변경 기록
```

## 설치

메인 파이썬 환경:

```bash
pip install -r requirements.txt
python scripts/install_tools.py            # COLMAP 4.2.0(CUDA) + OpenMVS 2.4.0 → tools/
python scripts/install_tools.py --nocuda   # GPU 없는 PC
```

분할과 2DGS는 CUDA torch가 있는 파이썬에서 별도 프로세스로 실행합니다.
메인 환경과 다르면 그 파이썬 경로를 `PG_GPU_PYTHON`에 지정합니다.

```bash
pip install -r requirements-gpu.txt        # GPU 파이썬 환경에서
export PG_GPU_PYTHON=/path/to/gpu-env/python
```

### 환경 변수

| 변수 | 용도 |
|---|---|
| `PG_GPU_PYTHON` | 분할·2DGS 워커용 파이썬 (없으면 현재 파이썬) |
| `COLMAP_PATH` | colmap 실행 파일 경로 (기본: tools/ → PATH) |
| `OPENMVS_DIR` | OpenMVS 실행 파일 폴더 (기본: tools/ → PATH) |
| `PG_WORK_ROOT` | 작업 폴더 위치 (출력 경로에 한글·공백이 있을 때 사용) |
| `MKL_THREADING_LAYER` | 패키지를 import할 때 값이 없으면 `SEQUENTIAL`로 설정합니다 (Windows conda 환경의 `splu` 크래시 0xc06d007f 방지). numpy를 먼저 import한 프로그램에서 쓸 때는 직접 지정하세요 |

## 사용 (CLI)

```bash
python -m photogrammetry data/foot.mp4            # 영상
python -m photogrammetry data/foot_images/        # 이미지 폴더
python -m photogrammetry                          # data/ 안의 영상·이미지 폴더 일괄 처리
python -m photogrammetry data/foot.mp4 --quality high -o output/foot
```

| 옵션 | 설명 |
|---|---|
| `--quality turbo/fast/normal/high` | 품질 프리셋 (기본 `normal`) |
| `--formats glb,stl,ply` | 출력 형식 (기본 3종, `obj`도 가능) |
| `--scale` | 출력 배율. SfM은 절대 크기를 모르므로 실측으로 보정 |
| `--name` | 출력 파일 이름 (기본: 입력 이름) |
| `-v` | COLMAP/OpenMVS 출력까지 표시 |

Python에서:

```python
from photogrammetry import reconstruct, PipelineConfig

cfg = PipelineConfig.preset("normal", dense_method="mvs")   # 프리셋 + 개별 설정 덮어쓰기
report = reconstruct("data/foot.mp4", "output/foot", config=cfg)
```

### 품질 프리셋

모든 프리셋의 dense 방식은 기본값 `fused`(2DGS 합성 + 템플릿 정합)입니다. `dense_method="mvs"`로 MVS 단독을 쓸 수 있습니다.
`template`은 `"foot"`(내장 평균 발, 기본) / `"none"`(끔) / 템플릿 메쉬 경로입니다. 다른 템플릿을 쓰려면 닫힌 메쉬여야 하고 z 최대가 발바닥이어야 합니다.

| 프리셋 | 주요 설정 |
|---|---|
| `fast` | 깊이맵 1/4 해상도, 정밀화 없음 |
| `normal` | 깊이맵 1/2 해상도, 정밀화 |
| `high` | 깊이맵 원본 해상도(최대 4096), 정밀화 |
| `turbo` | 영상당 3분 제한용 (RTX 4070 + i7-13700F에서 2.7~3.0분, 실행 간 편차 ±10초). 프레임 최대 90장, 2DGS 4000회, 영상 쌍 매칭, PatchMatch 반복 2회, 정밀화 끔(폴백 시에도), 텍스처 20만 면으로 축소, 가짜 굴곡 음영(`crease_shading`) |

특징점은 기본 SIFT이고, `feature_type="aliked"`로 ALIKED + LightGlue(COLMAP 내장, 첫 실행 때 ONNX 모델 다운로드)를 쓸 수 있습니다.
사진 장수가 적을 때 등록률이 오르지만 삼각화 점은 줄고, GPU 없이는 매칭이 수 분 걸립니다.
COLMAP 4.2 CUDA 빌드는 CUDA 13 런타임을 쓰므로 그보다 오래된 NVIDIA 드라이버에서는 GPU를 찾지 못하고 CPU로 재시도합니다(로그의 `num_cuda_devices > 0` 오류).

정밀화(RefineMesh)는 2DGS 합성이 성공하면 결과가 버려지므로, 합성이 없을 때만 실행됩니다.

Windows 하이브리드 CPU(P/E 코어)에서는 백그라운드 프로세스가 E코어에만 배치되어 OpenMVS가 2~3배 느려질 수 있습니다. 파이프라인은 자신과 외부 도구를 전력 절약(EcoQoS) 대상에서 제외합니다(`tools.disable_power_throttling`). 시스템 설정은 바꾸지 않습니다.
전체 설정값과 설명은 [photogrammetry/config.py](photogrammetry/config.py)에 있습니다.

## API 서버

GPU 하나를 쓰므로 두 서버 모두 작업을 한 번에 하나씩 처리합니다. 요청에는 `X-API-Key` 헤더가 필요합니다.

| | 서버 A: `api/` | 서버 B: `server.py` |
|---|---|---|
| 실행 | `run_server.sh` (Linux, 포트 5052) | `run_server.bat` (Windows, 기본 포트 8000) |
| 파이프라인 실행 | 서버 프로세스 안에서 직접 | 별도 프로세스 (크래시가 서버로 번지지 않음) |
| 기본 품질 | 요청의 `quality` (기본 `normal`) | `turbo` (`--quality`, `PG_SERVER_QUALITY`) |
| 작업 상태 | 메모리 (재시작 시 사라짐) | `output/server_jobs/<id>/job.json` (재시작 시 복원) |
| API 키 | `API_KEY` 또는 `api_key.txt`, 없으면 임시 키 생성 | `MODEL_API_KEY` 또는 `api_key.txt`, 없으면 인증 없음 |
| 추가 기능 | 진행 단계(`stage`), `webhook_url` | 대기 순번(`queue_position`), `/health` |

공통 엔드포인트:

```
POST /jobs                       사진 업로드 (multipart, files 파트 여러 개) → job_id
GET  /jobs/{job_id}              상태: queued | running | done | failed
GET  /jobs/{job_id}/files/{fmt}  결과 다운로드 (glb | stl | ply)
```

## 출력

`output/<이름>/`

- `<이름>.glb`: 텍스처 포함, Y-up (glTF 규약)
- `<이름>.stl`: 형상만, Z-up, 바닥이 z=0
- `<이름>.ply`: STL과 같은 형상 + 정점 색
- `<이름>_report.json`: 실행 기록

`report.json`의 주요 항목:

| 키 | 내용 |
|---|---|
| `images_used`, `images_registered` | 입력 장수, SfM 등록 장수 |
| `timings_sec`, `timings_detail_sec` | 단계별 시간 |
| `color` | 색 보정 배율 범위, 트랙 색 편차 전/후 |
| `dense.method` | 실제로 쓰인 방식 (`template`, `fused` 또는 `mvs`) |
| `dense.template` | 템플릿 정합: `rigid_score`(초기 정합 점수), `rigid_iou`(실루엣 IoU), `mirror`(-1 = 좌우 반전해 맞춤), `evidence`(MVS 근거가 있는 정점 비율, 나머지는 템플릿 모양으로 채운 영역), `sec` |
| `dense.mvs_override` | 2DGS·MVS가 겹친 픽셀 중 2DGS가 어긋나 MVS 깊이로 바뀐 비율 (2DGS가 부푼 정도) |
| `dense.observed` | (`fused` 폴백일 때만) 합성 메쉬 정점 중 관측된 표면의 비율 (나머지는 구멍 패치 = 추정값 영역) |
| `dense.hull_check` | hull과 마스크가 어긋난 뷰 비율 |
| `mesh.watertight` | 닫힌 메쉬 여부 |
| `mesh.texture_unseen` | 어느 뷰에도 안 보여 주변 색으로 칠한 면 비율 |
| `mask_check` | 오분할로 버린 마스크 수와 이미지 이름 |
| `silhouette` | 최종 메쉬 실루엣과 마스크의 뷰별 IoU (`iou_median`, `miss_median`: 메쉬가 못 덮은 마스크, `extra_median`: 마스크 밖 메쉬, `worst`: 가장 어긋난 5장) |
| `seg_stats` | 분할 장수, 2단계(잘라내기) 분할 적용 장수 |
| `config` | 사용한 설정 전체 |

작업 폴더(프레임, COLMAP DB, 모델, 로그)는 성공하면 지우고 실패하면 남깁니다(`keep_workspace`).
출력 경로에 한글·공백이 있으면 외부 도구 호환을 위해 작업 폴더를 `%TEMP%\pg_work\` 아래에 만듭니다.

## 촬영 가이드

- 발을 화면 가운데에 두고 주위를 천천히 한 바퀴 이상 돌며 촬영 (인접 프레임끼리 60~80% 겹침)
- 종아리를 받치고 발 전체를 띄울 것. 뒤꿈치를 받침대에 올리면 뒤꿈치 바닥이 복원되지 않음
- 흐림(모션 블러), 역광, 무늬 없는 배경은 SfM 실패 원인

## 한계

- 스케일: 단안 SfM은 절대 크기를 알 수 없어 `--scale`로 보정해야 합니다.
- 템플릿으로 채운 영역: MVS 근거가 없는 정점(`1 - dense.template.evidence`)은 평균 발 모양을 주변 변형에 이어 붙인 추정값입니다. 찍히지 않은 발바닥이나 가려진 뒤꿈치는 그럴듯해 보여도 실측이 아닙니다.
- 발목 위: 템플릿이 복사뼈 조금 위에서 끝나므로 그 위 다리는 결과에 없고, 절단면은 평평하게 닫힙니다.
- 발가락: 템플릿 발가락이 실제 발가락 위치에 정확히 대응하지 않으면 발가락 사이 골이 뭉개집니다. 저화질 영상에서 두드러집니다.
- 좌우 판정: 왼발·오른발은 정합 점수로 고릅니다. MVS가 빈약하면 점수 차가 작아 반대로 고를 수 있습니다 (`dense.template.mirror`, `rigid_score` 확인).
- 발이 아닌 대상, 변형이 큰 발(절단, 심한 기형)은 평균 발 템플릿과 맞지 않습니다. 정합 점수가 낮으면 자동으로 `fused`로 폴백하지만, 점수가 기준을 넘으면 템플릿 쪽으로 끌려간 결과가 나올 수 있어 `template="none"`과 비교가 필요합니다.
- 피부와 배경이 모두 밋밋하면 MVS 근거가 부족합니다. MVS가 울퉁불퉁한 영상(저화질)은 스냅 강성으로 요철을 줄이지만 완전히 없애지는 못합니다.
- 비매니폴드 엣지가 남은 경우 구멍을 닫아도 watertight가 되지 않을 수 있습니다.
