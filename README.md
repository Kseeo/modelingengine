# modelingengine

발을 찍은 영상이나 사진 세트로 3D 발 메쉬(GLB, STL, PLY)를 만드는 포토그래메트리 엔진입니다.
SfM(COLMAP), MVS(OpenMVS), 2DGS(gsplat) 세 가지를 조합합니다.

- MVS: 사진에서 직접 삼각측량하므로 아치·발등 같은 큰 곡률이 실제에 가깝지만, 텍스처 없는 피부에서 구멍이 생깁니다.
- 2DGS: 매끈하고 닫힌 표면을 만들지만 큰 형상이 실루엣(visual hull)에 끌려갑니다.
- 합성(fused): 2DGS 메쉬를 바탕으로 MVS의 큰 곡률을 반영하고, 남은 구멍을 메워 닫힌 메쉬로 내보냅니다.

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
 │       ∥  2DGS(GPU 워커): visual hull 초기화 → 학습 → TSDF 메쉬
 │
 ├─ [합성]   2DGS 메쉬에 MVS 곡률 반영 → MVS 근거 없는 hull 덩어리 재보간 → 구멍 메움(watertight)
 │          2DGS가 없거나 실패하면: MVS 메쉬 정밀화(RefineMesh) → 구멍 메움
 │
 ├─ [텍스처] OpenMVS TextureMesh → 빈 영역 인페인팅
 │
 └─ [내보내기] GLB(텍스처, Y-up) / STL·PLY(형상, Z-up, 바닥 z=0)
```

### 자동 폴백

| 상황 | 동작 |
|---|---|
| 분할 마스크 실패 | 카메라 초점 기준 원형 마스크 사용, 2DGS 생략 |
| 일부 프레임만 오분할 (hull 투영의 30% 이상이 마스크 밖) | 그 프레임의 마스크만 버림: 투표·2DGS·텍스처에서 제외, 깊이맵은 제한 없이 계산 |
| 2DGS 실패, `gs_timeout_sec`(300초) 초과, hull-마스크 불일치 | MVS 메쉬를 정밀화·구멍 메움해 사용 |
| MVS가 2DGS와 크게 어긋남 (`mvs_agree` < 0.7) | 2DGS 단독 사용 |
| MVS 근거가 2DGS 표면의 20% 미만 | 덩어리 재보간 생략 (2DGS 형상 유지) |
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
│  ├─ mvs.py              OpenMVS 실행(조밀 점군 → 메쉬 → 정밀화 → 텍스처)
│  ├─ fuse.py             2DGS 워커 관리, 2DGS + MVS 합성
│  ├─ hole_fill.py        경계 루프 탐지 → 패치 → biharmonic 평활로 구멍 메움
│  ├─ export.py           좌표 변환, GLB/STL/PLY 저장, PLY 정점 색
│  ├─ plyio.py            OpenMVS 점군 PLY 읽기·부분 저장
│  ├─ tools.py            COLMAP/OpenMVS 탐색·실행, 시간 측정
│  └─ gs/                 2DGS 워커 (GPU 파이썬에서 python -m photogrammetry.gs)
│     ├─ __main__.py      워커 진입점: hull → prior → 학습 → TSDF 메쉬
│     ├─ scene.py         학습 뷰 로드
│     ├─ hull.py          마스크 visual hull (투표식 space carving)
│     ├─ priors.py        Depth Anything V2 기반 노멀 prior
│     ├─ train.py         2DGS 학습 (RGB + 실루엣 + 노멀 손실)
│     └─ mesh.py          렌더 깊이 TSDF 융합 → marching cubes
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
| `MKL_THREADING_LAYER=SEQUENTIAL` | Windows conda 환경에서 합성 단계 `splu` 크래시(0xc06d007f) 방지. CLI를 직접 실행할 때도 지정 권장 |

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

모든 프리셋의 dense 방식은 기본값 `fused`(2DGS 합성)입니다. `dense_method="mvs"`로 MVS 단독을 쓸 수 있습니다.

| 프리셋 | 주요 설정 |
|---|---|
| `fast` | 깊이맵 1/4 해상도, 정밀화 없음 |
| `normal` | 깊이맵 1/2 해상도, 정밀화 |
| `high` | 깊이맵 원본 해상도(최대 4096), 정밀화 |
| `turbo` | 4분 이내 목표 (RTX 4070 + i7-13700F에서 3.4~3.9분). 영상 쌍 매칭, PatchMatch 반복 2회, 정밀화 끔(폴백 시에도), 텍스처 20만 면으로 축소, 가짜 굴곡 음영(`crease_shading`) |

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
| `dense.method` | 실제로 쓰인 방식 (`fused` 또는 `mvs`) |
| `dense.mvs_agree` | MVS 점 중 2DGS 근처에 있는 비율 |
| `dense.mvs_supported` | 2DGS 정점 중 MVS 근거가 있는 비율 |
| `dense.refilled` | 재보간으로 대체된 정점 비율 (추정값 영역) |
| `dense.hull_check` | hull과 마스크가 어긋난 뷰 비율 |
| `mesh.watertight` | 닫힌 메쉬 여부 |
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
- 재보간·구멍 메움 영역: 관측 근거 없이 주변 곡면으로 추정한 표면입니다 (`dense.refilled`).
- 피부와 배경이 모두 밋밋하면 MVS 근거가 부족해 합성 품질이 떨어집니다.
- 비매니폴드 엣지가 남은 경우 구멍 메움으로도 watertight가 되지 않을 수 있습니다.
