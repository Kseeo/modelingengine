# modelingengine

발을 찍은 영상이나 사진 세트로 3D 발 메쉬(GLB, STL, PLY)를 만드는 엔진입니다. 결과는 항상 닫힌 발 하나입니다.
카메라 포즈는 SfM(COLMAP)이, 큰 치수는 MVS(OpenMVS)의 조밀 점이, 발 하나의 온전한 모양은 닫힌 발 템플릿이, 잔 굴곡은 학습 깊이(Depth Anything 3)가 정합니다.

기본 방식(`dense_method="foot"`)은 근거를 다음 순서로 씁니다.

- 발 전용 마스크: Grounding DINO로 발 후보 상자를 찾아 SAM으로 분할하고, SfM 포즈로 여러 뷰가 같은 3D 위치를 가리키는 후보만 남깁니다. 다리 위쪽·손·의자·반대쪽 발이 마스크에서 빠집니다.
- 실루엣: 이 마스크의 visual hull에 닫힌 발 템플릿(스캔 22개의 평균 발)을 강체+축척으로 놓고 변형 그래프(ARAP)로 실루엣에 맞춥니다. hull은 포즈만 맞으면 발 모양이므로 시작 자세가 복원 표면의 품질에 좌우되지 않습니다.
- 발끝 기준 초기 자세: hull에는 화면 밖으로 이어지는 다리가 붙어 있고 템플릿에는 발목 그루터기뿐입니다. hull 전체에 맞추면 템플릿이 뒤꿈치·다리 쪽에 작게 놓여 발끝이 빠지는 영상이 있었습니다(시험 영상 31개 중 6개). 그래서 먼저 다리 쪽 끝을 찾습니다. 발은 사방에서 찍혀 표면 바로 바깥이 어느 뷰에선가 빈 공간으로 확인되지만, 다리가 잘린 끝의 바깥은 어느 뷰에서도 빈 공간이 아닙니다. 그 끝에서 가장 먼 hull 점이 발끝입니다. 발끝을 기준으로 발 길이를 바꿔 가며 템플릿을 놓은 후보를 더하고, 발끝이 어긋난 후보는 버립니다. 소수의 뷰에만 찍힌 공간(화면 밖 다리, 몇 뷰의 시선 방향으로만 남은 덩어리)은 hull에서 미리 뺍니다.
- 자세와 좌우: hull은 실제 발보다 부풀어 있어서 hull과의 정합 점수만으로는 왼발·오른발과 발 길이축 둘레의 회전을 가리지 못합니다(같은 영상도 실행마다 답이 바뀌었습니다). 그래서 자세 후보 2개 × 좌우 2개, 네 가설을 모두 실루엣에 맞춰 보고, 실루엣을 비슷하게 설명하는 가설 가운데 템플릿을 가장 덜 찌그러뜨려도 되면서(ARAP 에너지) 표면 방향이 학습 법선과 가장 잘 맞는 것을 고릅니다.
- 가림과 빈 공간의 구분: 발 전용 마스크에서는 의자나 손이 발을 가린 곳도 "마스크 밖"입니다. 이것을 빈 공간으로 취급하면 가려진 발목·뒤꿈치가 깎여 나갑니다. 그래서 마스크 밖 픽셀은 학습 깊이가 그 지점보다 뚜렷이 멀 때(배경이 보일 때)만 빈 공간으로 봅니다. 가려서 못 본 부위에는 템플릿 모양이 남습니다.
- MVS 조밀 점: 마스크 투표와 가시성 검사를 통과한 점만 쓰고, 정점마다 주변 점들의 중앙값을 목표로 삼아 파장 약 5 cm 이상의 큰 형태(아치 높이, 폭)만 맞춥니다. MVS는 무늬 없는 피부에서 1~3 cm 크기의 거짓 요철을 만들기 때문입니다.
- 학습 법선: 그보다 잔 굴곡(발가락, 복사뼈)은 카메라 포즈를 알려 준 Depth Anything 3(BASE, Apache-2.0)의 뷰별 깊이에서 법선만 뽑아 여러 뷰에서 평균한 것에 맞춥니다. 위치는 그대로 두고 기울기만 고칩니다.
- 발목: 발바닥과 평행한 평면(발바닥에서 발 길이의 34% 높이, 복사뼈 바로 위)으로 자르고 평평하게 닫습니다. 발바닥 방향은 정합이 끝난 메쉬에서 다시 구합니다(처음 놓은 자세는 부푼 hull에 맞춘 것이라 20° 가까이 어긋난 영상이 있었습니다).
- 텍스처: 템플릿에 미리 만들어 둔 UV 전개 위에, 텍셀마다 그 점이 보이는 모든 뷰의 색을 정면도와 마스크 경계까지의 거리로 가중해 섞습니다. 뷰별 노출 차는 배율로 맞추고, 어느 뷰에도 안 보인 곳은 메쉬 위에서 주변 색을 확산시켜 칠합니다.

MVS *메쉬*와 2DGS 표면은 이 방식에서 쓰지 않습니다. 둘 다 근거가 있는 곳만 그리므로 어려운 영상에서 찢기고 겹치며, 그 위에 템플릿을 맞추거나 구멍을 메우면 절벽 같은 단차와 덩어리가 생겼습니다. 면마다 뷰 하나를 고르는 OpenMVS 텍스처도 이웃 면이 다른 뷰를 고를 때마다 색이 끊겨 얼룩 조각이 생겨 쓰지 않습니다.
이전 방식(`fused`: MVS 깊이에 고정한 2DGS 표면 + 템플릿 정합, `mvs`: OpenMVS 메쉬 + 구멍 닫기)은 발이 아닌 대상과 폴백용으로 남아 있습니다.

## 처리 흐름

```
입력  영상(30~60초, 0.5초당 가장 선명한 1장, 최대 120장) 또는 이미지 폴더(20장 이상)
 │
 ├─ [SfM]   COLMAP: SIFT → 매칭(영상은 이웃·루프 쌍) → 전역 복원
 │          (등록 부족 시 증분식 → 초점거리 보정 후 전역 순으로 재시도) → 위쪽 정렬 → 왜곡 보정
 │  ∥ [학습 매칭] 사진 입력만 (GPU 워커): 물체 마스크 + DISK 특징 + LightGlue 대응점 → 대응점 후보별 전역 복원
 │          → SIFT 해까지 견주어 물체 마스크와 가장 잘 맞는 카메라 해를 고름 (아래 "사진 입력의 카메라 복원")
 │  ∥ [분할] 발 전용 분할(GPU 워커): SfM과 병렬로 Grounding DINO 후보 상자 + SAM 분할
 │          → SfM 포즈를 받아 3D 합의로 프레임별 발 마스크 확정
 │
 ├─ [색 보정] SfM 트랙의 다중 뷰 색으로 이미지별 노출·화이트밸런스 보정
 │
 ├─ [마스크 검사] 마스크 투표 hull과 어긋나는 마스크(빈 마스크·다른 물체·발 일부만) 제거
 │
 ├─ [Dense]  OpenMVS: 깊이맵 → 조밀 점군 (메쉬는 만들지 않음)
 │       ∥  발 형상 워커(GPU), 깊이맵을 기다리는 동안 (약 30초):
 │            학습 깊이 추론 → visual hull → 다리 쪽 끝·발끝 찾기 → 템플릿 자세 후보
 │            → 자세·좌우 가설 4개를 실루엣에 맞춰 보고 선택
 │          조밀 점군을 받은 뒤 (약 12초):
 │            점 거르기 → 점 근거로 변형·스냅 → 학습 법선 결합 → 발목 절단 → 텍스처 굽기(2048²)
 │
 └─ [내보내기] GLB(텍스처, Y-up) / STL·PLY(형상, Z-up). 발 기준 좌표: 발끝 +x, 위 +z, 발바닥 z=0
```

`dense_method="fused"`나 `"mvs"`를 고르거나 발 형상이 폴백하면 Dense 이후가 이전 흐름으로 돕니다:
OpenMVS 메쉬(→ 2DGS 합성 → 템플릿 정합 → 법선 결합) → OpenMVS TextureMesh → 뷰 없는 면 색칠 → 내보내기(SfM의 위쪽 정렬 좌표).

### 자동 폴백

| 상황 | 동작 |
|---|---|
| 발 전용 분할 실패 (발 후보의 3D 합의 없음, 워커 오류) | BiRefNet 돌출 물체 분할로 다시 시도 (`seg_stats.method = salient`) |
| 분할이 모두 실패 | 카메라 초점 기준 원형 마스크, Dense는 MVS 메쉬 경로 |
| 일부 프레임만 오분할 (hull 투영의 30% 이상이 마스크 밖) | 그 프레임의 마스크만 버림: 정합·텍스처에서 제외, 깊이맵은 제한 없이 계산 |
| 발로 보이지 않음 (템플릿 정합 점수 미달), 발 형상 워커 오류, `foot_timeout_sec`(120초) 초과 | MVS 메쉬 경로: 메쉬 복원 → 구멍 닫기 → OpenMVS 텍스처 (`dense.method = mvs`, 이유는 `dense.foot_failed`) |
| 조밀 점군 실패, 발 근처 점이 2000개 미만 | 실루엣과 학습 법선만으로 발 형상 (`dense.points_used = false` 또는 `dense.foot.points.kept = 0`) |
| `depth_anything_3` 미설치, 추론 오류, `normal_model="none"` | 가림 구분 없이 실루엣을 쓰고 법선 결합을 건너뜀 (`dense.foot.normals` 없음) |
| 학습 깊이를 믿을 수 있는 뷰가 12장 미만 | 가림 구분 없이 전체 뷰의 실루엣 사용 |
| 다리 쪽 끝·발끝을 못 찾음 (학습 깊이 없음, 열린 끝 없음), 찾은 발끝에 맞는 후보가 뚜렷이 나쁨 | hull 전체에 맞춘 후보만으로 진행 (`dense.foot.toe_found = false`) |
| 법선이 형상과 크게 어긋남 | 법선 결합 전 형상 사용 (`dense.foot.normals.applied = false`) |
| 한쪽에서만 찍힘, 가려진 부위 | 근거가 있는 면은 근거를 따르고 나머지는 템플릿 모양 (`dense.foot.evidence`가 작음) |
| GPU 특징점 추출 실패 | CPU로 재시도 |
| (사진 입력) 학습 매칭 워커 실패, 대응점 후보의 복원 실패 | SIFT 복원만 사용 (`camera_candidates`가 `null`이거나 후보가 빠져 있음) |
| (사진 입력) 학습 매칭 해가 물체 마스크와 맞지 않음 (맞는 사진이 없거나 SIFT 해의 80% 미만) | SIFT 해 사용 (`camera_candidates.chosen = sift`) |
| 텍스처 굽기 실패 | 형상만 출력 |

### 사진 입력의 카메라 복원

사진 세트(앱 촬영)는 영상과 조건이 달라 카메라 복원을 따로 보강합니다. 영상 입력은 이 경로를 타지 않습니다.

- 초점거리: 사진에 EXIF 초점거리가 없으면 COLMAP은 긴 변 × 1.2에서 출발하는데, 휴대폰 기본 카메라는 긴 변 × 0.7 안팎입니다(시험한 앱 촬영 18건은 모두 0.68). 출발값이 이만큼 틀리면 전역 복원이 카메라 일부를 엉뚱한 곳에 놓고 같은 입력도 실행마다 결과가 달라졌습니다. 그래서 `photo_focal_ratio`(기본 0.7)에서 출발합니다. EXIF가 있으면 EXIF를 씁니다.
- 학습 매칭: 이웃 사진의 각도 차가 14~22°로 영상 프레임(6~8°)보다 커서 SIFT로는 발 위 대응점이 드뭅니다. `photo_matching="learned"`(기본)는 SIFT 복원과 병렬로 GPU 워커에서 DISK 특징과 LightGlue 매칭을 모든 사진 쌍에 돌립니다. 특징은 물체 마스크(BiRefNet) 안에서 3000개, 밖에서 1500개를 따로 뽑습니다(무늬 많은 배경이 특징을 다 가져가지 않게). 40장이 넘으면 사진 수에 반비례해 줄입니다.
- 대응점 후보 둘: 들고 찍는 발은 방에 대해 조금씩 움직여, 발 위 대응점과 배경 대응점이 서로 다른 카메라 움직임을 가리키는 촬영이 있습니다. 배경까지 다 쓰면 그런 촬영에서 발이 복원되지 않고, 발 위 대응점만 쓰면 발이 작게 찍힌 사진들이 이어지지 않습니다. `all`은 대응점 전부를 쓰고(거르는 일은 COLMAP 기하 검증에 맡김), `foot`은 쌍마다 마스크 안 대응점으로 기본 행렬을 세워 배경은 그와 맞는 것만 남깁니다.
- 선택: 후보마다 전역 복원을 하고, SIFT 해까지 포함해 물체 마스크와 가장 잘 맞는 해를 고릅니다. 마스크로 깎은 hull을 각 사진에 다시 투영해 마스크와 IoU 0.5 이상으로 겹치는 사진 수를 셉니다. 카메라가 옳으면 모든 사진의 마스크가 한 덩어리를 가리키고, 어긋난 카메라가 섞이면 hull이 깎여 나가 겹침이 떨어집니다. SIFT 해는 학습 매칭 해의 맞는 사진 수가 SIFT 해의 80%에 못 미칠 때만 씁니다(학습 매칭 해가 발 위 대응점이 많아 조밀 점이 더 많이 남습니다).
- 여러 번 복원: 같은 대응점으로도 기하 검증(RANSAC)과 전역 복원의 답이 실행마다 달라지는 촬영이 있습니다. 32·34장으로 두 바퀴를 돈 두 건은 마스크와 맞는 사진 수가 0~24장으로 흔들렸고, 47장 촬영에서도 `all` 후보가 6번 중 3번 0장이었습니다. 복원 한 번이 5~15초이므로 후보마다 난수 시드를 바꿔 40장 이하는 3번, 그보다 많으면 2번 복원해 그 가운데서 고릅니다.

앱 촬영 가운데 발을 찍은 15건(32~55장, 1080×1920, turbo)의 결과입니다. 점 근거 비율은 `dense.foot.evidence`입니다.

| 카메라 복원 | 점 근거 비율 중앙 (최저) | 0.5 이상인 건 | 실패 | 처리 시간 중앙 (최대) |
|---|---|---|---|---|
| SIFT, 초점거리 기본값 | 0.38 (0.00) | 5 | 1 | 64초 (88초) |
| SIFT, 초점거리 긴 변 × 0.7 | 0.39 (0.00) | 6 | 0 | 66초 (83초) |
| 학습 매칭 후보 + 선택 (기본) | 0.72 (0.48) | 14 | 0 | 127초 (161초) |

`photo_matching="sift"`로 끄면 위 표의 둘째 줄이 됩니다.

## 폴더 구조

```
modelingengine/
├─ photogrammetry/        파이프라인 패키지
│  ├─ __main__.py         CLI (python -m photogrammetry)
│  ├─ pipeline.py         전체 흐름 조율: reconstruct()
│  ├─ config.py           PipelineConfig, 품질 프리셋(QUALITY_PRESETS)
│  ├─ inputs.py           영상 프레임 추출, 이미지 정규화(EXIF 회전·크기 제한)
│  ├─ sfm.py              COLMAP 실행, 모델(.bin) 읽기, 카메라 초점 추정
│  ├─ photomatch.py       (사진 입력) 학습 매칭 워커 관리, 대응점 후보별 복원, 마스크 일치도로 카메라 해 선택
│  ├─ match_worker.py     (사진 입력) 물체 마스크 + DISK 특징 + LightGlue 대응점 후보 (GPU 파이썬에서 별도 실행)
│  ├─ segment.py          분할 워커 관리, 마스크 왜곡 보정, 다중 뷰 마스크 투표
│  ├─ footseg_worker.py   발 전용 분할: Grounding DINO + SAM + 3D 합의 (GPU 파이썬에서 별도 실행)
│  ├─ segment_worker.py   BiRefNet 추론 (발 전용 분할의 폴백)
│  ├─ color.py            이미지별 노출·화이트밸런스 보정
│  ├─ mvs.py              OpenMVS 단계 실행기 Mvs: densify() → mesh() → refine() → texture()
│  ├─ foot.py             발 형상 워커 관리 (FootJob)
│  ├─ foot_worker.py      발 형상 워커 (GPU 파이썬에서 python -m photogrammetry.foot_worker)
│  ├─ footfit.py          발 형상 정합: hull → 발끝 찾기 → 자세·좌우 가설 → 실루엣(가림 구분) → 점 근거 → 스냅 → 법선 → 발목 절단
│  ├─ bake.py             텍스처 굽기: UV 래스터화, 다뷰 가중 혼합, 뷰별 노출 배율, 안 보인 곳 확산
│  ├─ normals.py          학습 깊이 추론(Depth Anything 3)과 법선 결합: 다뷰 법선 융합 → 위치+법선 최소제곱
│  ├─ fuse.py             (fused) 2DGS 워커 관리, 구멍 닫기·평활 마감
│  ├─ template.py         (fused) 복원 표면에 템플릿 정합. 강체 후보 탐색은 footfit도 함께 쓴다
│  ├─ assets/foot_template.ply     닫힌 평균 발 템플릿 (스캔 22개 평균, z 최대 = 발바닥)
│  ├─ assets/foot_template_v2.npz  위 템플릿의 정강이를 늘리고 UV를 전개한 것 (foot 방식이 쓴다)
│  ├─ surface.py          표면 공용 연산: 구멍 닫기(close_holes), 장력 보간(relax), 최대 성분
│  ├─ export.py           뷰 없는 면 색칠, 좌표 변환, GLB/STL/PLY 저장, PLY 정점 색
│  ├─ plyio.py            OpenMVS 점군 PLY 읽기·부분 저장
│  ├─ tools.py            COLMAP/OpenMVS 탐색·실행, 시간 측정
│  └─ gs/                 (fused) 2DGS 워커 (GPU 파이썬에서 python -m photogrammetry.gs). scene·hull·mesh는 foot도 쓴다
│     ├─ __main__.py      워커 진입점: hull → prior → 학습 → MVS 고정 → TSDF 메쉬 → 템플릿 정합 → 법선 결합
│     ├─ scene.py         학습 뷰 로드
│     ├─ hull.py          마스크 visual hull (투표식 space carving)
│     ├─ priors.py        Depth Anything V2 기반 노멀 prior
│     ├─ train.py         2DGS 학습 (RGB + 실루엣 + 노멀 손실)
│     └─ mesh.py          렌더 깊이 TSDF 융합 → 관측된 복셀만 marching cubes
├─ api/                   FastAPI 서버 A (Linux 운영, run_server.sh)
├─ server.py              FastAPI 서버 B (Windows, run_server.bat)
├─ scripts/install_tools.py  COLMAP·OpenMVS 바이너리를 tools/에 설치
├─ scripts/make_foot_template.py  foot_template_v2.npz 생성 (템플릿을 바꿀 때만, xatlas 필요)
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

분할과 발 형상 정합(및 2DGS)은 CUDA torch가 있는 파이썬에서 별도 프로세스로 실행합니다.
메인 환경과 다르면 그 파이썬 경로를 `PG_GPU_PYTHON`에 지정합니다.

```bash
pip install -r requirements-gpu.txt        # GPU 파이썬 환경에서
export PG_GPU_PYTHON=/path/to/gpu-env/python
```

가림 구분과 학습 법선 결합에는 Depth Anything 3 패키지가 필요합니다. 네트워크만 쓰므로 의존성 없이 설치합니다
(패키지의 requirements를 따라가면 xformers·open3d·gradio 등이 딸려 와 torch 버전이 바뀔 수 있습니다).
설치하지 않으면 두 단계를 건너뛰어 가려진 부위가 깎이고 잔 굴곡이 사라집니다.
모델 가중치는 첫 실행 때 Hugging Face에서 내려받습니다: Depth Anything 3 BASE(약 500 MB),
Grounding DINO tiny(약 700 MB), SAM ViT-B(약 400 MB). 셋 다 Apache-2.0입니다.
사진 입력의 학습 매칭은 kornia의 DISK(약 4 MB)와 LightGlue(DISK용, 약 48 MB) 가중치를 첫 실행 때 GitHub에서 내려받습니다.
kornia와 LightGlue(코드·가중치)는 Apache-2.0이고, DISK는 저장소가 Apache-2.0이며 가중치에 별도 조건이 적혀 있지 않습니다.
LightGlue의 SuperPoint용 가중치는 제한적인 별도 라이선스이므로 쓰지 않습니다.

```bash
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

### 환경 변수

| 변수 | 용도 |
|---|---|
| `PG_GPU_PYTHON` | 분할·학습 매칭·발 형상·2DGS 워커용 파이썬 (없으면 현재 파이썬) |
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

모든 프리셋의 dense 방식은 기본값 `foot`(발 형상 정합)입니다. `dense_method="fused"`(2DGS 합성 + 템플릿 정합)나 `"mvs"`(MVS 단독)로 바꿀 수 있습니다.
`normal_model`은 가림 구분과 법선 결합에 쓰는 Hugging Face 모델 ID(기본 `depth-anything/DA3-BASE`)이고 `"none"`으로 끕니다. DA3의 LARGE·GIANT 가중치는 비상업 라이선스(CC BY-NC)입니다.
`seg_method`는 `"foot"`(발 전용 분할, 기본) / `"salient"`(BiRefNet 돌출 물체 분할)입니다.
`photo_focal_ratio`(기본 0.7)와 `photo_matching`(`"learned"` 기본 / `"sift"`)은 사진 입력에만 적용됩니다(위 "사진 입력의 카메라 복원").
`template`은 `foot` 방식에서는 `scripts/make_foot_template.py`로 만든 `.npz` 경로만 받고(그 밖의 값은 내장 템플릿), `fused` 방식에서는 `"foot"`(내장) / `"none"`(끔) / 닫힌 템플릿 메쉬 경로(z 최대가 발바닥)입니다.

| 프리셋 | 주요 설정 |
|---|---|
| `fast` | 깊이맵 1/4 해상도, 정밀화 없음 |
| `normal` | 깊이맵 1/2 해상도, 정밀화 |
| `high` | 깊이맵 원본 해상도(최대 4096), 정밀화 |
| `turbo` | 영상당 3분 제한용 (RTX 4070 + i7-13700F, 시험 영상 31개에서 62~163초, 중앙값 122초. 사진 입력은 앱 촬영 18건(20~55장)에서 75~161초). 프레임 최대 90장, 영상 쌍 매칭, 특징점 이미지당 최대 2500개, 깊이맵 긴 변 최대 960 px, PatchMatch 반복 2회·기하 일관성 반복 1회. 깊이맵을 시작하기까지 50초 넘게 걸린 영상은 깊이맵 긴 변을 800 px로 더 낮춥니다(시험 영상 5개, `dense.densify_max_resolution`에 기록). 아래는 `fused`·`mvs` 방식에만 해당: 2DGS 4000회, 정밀화 끔, 텍스처 20만 면으로 축소, 가짜 굴곡 음영(`crease_shading`) |

특징점은 기본 SIFT이고, `feature_type="aliked"`로 ALIKED + LightGlue(COLMAP 내장, 첫 실행 때 ONNX 모델 다운로드)를 쓸 수 있습니다.
사진 장수가 적을 때 등록률이 오르지만 삼각화 점은 줄고, GPU 없이는 매칭이 수 분 걸립니다.
COLMAP 4.2 CUDA 빌드는 CUDA 13 런타임을 쓰므로 그보다 오래된 NVIDIA 드라이버에서는 GPU를 찾지 못하고 CPU로 재시도합니다(로그의 `num_cuda_devices > 0` 오류).

정밀화(RefineMesh)는 MVS 메쉬를 최종 형상으로 쓸 때(`mvs` 방식과 폴백)만 실행됩니다.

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

`foot` 방식의 결과는 발 기준 좌표입니다: 발끝이 +x, 위가 +z(GLB는 +y), 발바닥 최저점이 z=0, x·y는 경계 상자 중심이 원점.
메쉬는 항상 정점 100,380개·면 200,756개의 닫힌 메쉬이고 연결 관계와 UV가 영상마다 같습니다(템플릿을 변형한 것이므로).
좌우 발은 뒤집지 않고 실제 모양 그대로 나옵니다. `fused`·`mvs` 결과는 SfM이 추정한 위쪽에 맞춘 좌표입니다.

`report.json`의 주요 항목:

| 키 | 내용 |
|---|---|
| `images_used`, `images_registered` | 입력 장수, SfM 등록 장수 |
| `quality` | (`foot` 방식) 결과를 믿을 수 있는지: `ok`와 믿기 어려운 이유 `issues`. 발 형상 정합이 폴백했거나, 점 근거가 있는 정점이 5% 미만이거나(형상이 템플릿 그대로), 최종 실루엣 IoU가 0.65 미만이면 `ok = false`. 결과 파일은 그대로 나오므로 받는 쪽에서 이 값을 확인해야 합니다 |
| `camera_candidates` | (사진 입력) 카메라 해 후보와 고른 것: `chosen`(`sift`/`all`/`foot`), `candidates`(후보별 `draw` 몇 번째 복원인지, `registered` 등록 장수, `views_ok` 물체 마스크와 맞는 사진 수, `iou_median`), `worker`(사진당 특징 수, 대응점이 나온 쌍 수, 후보별 쌍 수, 단계별 시간). 영상 입력은 `null` |
| `timings_sec`, `timings_detail_sec` | 단계별 시간 |
| `color` | 색 보정 배율 범위, 트랙 색 편차 전/후 |
| `dense.method` | 실제로 쓰인 방식 (`foot`, `template`, `fused` 또는 `mvs`) |
| `dense.densify_max_resolution` | 깊이맵 긴 변 상한(px). `densify_late_sec`를 넘겨 낮췄으면 낮춘 값 |
| `dense.foot` | 발 형상 정합: `rigid_score`(고른 가설의 자세 점수 = 템플릿 발 부분 중 hull 표면에 놓인 비율 × 발끝에서 발 길이의 1.1배 안쪽 hull 중 템플릿이 설명하는 비율. 0.08 미만이면 발이 아니라고 보고 폴백), `rigid_iou`(실루엣 IoU), `side`(`left`/`right`, 판정한 발), `mirror`(-1 = 왼발 템플릿을 좌우 반전해 맞춤), `side_margin`(반대쪽 발 가설의 비용 ÷ 고른 가설의 비용, 1에 가까우면 좌우 근거가 약함. 반대쪽 가설이 실루엣 조건에서 모두 탈락하면 `null`), `init`(고른 자세 후보의 출처: `toe` = 발끝 기준, `hull` = hull 전체), `toe_found`(다리 쪽 끝·발끝을 찾아 썼는지), `toe_gap`(발끝 조건을 지킨 최선 후보와 조건 없는 최선 후보의 순위값 차, -0.1 아래면 조건을 버림), `toe_err`(결과 메쉬의 발끝과 hull에서 찾은 발끝의 거리 ÷ 발 길이, 옳은 정합은 0.1 안팎 이하), `hypotheses`(가설별 `init`·`score`·`iou`(실루엣 IoU)·`arap`(변형 에너지 ×1e5)·`gap_deg`(학습 법선과의 각도)·`cost`. `iou`가 최고보다 0.05 넘게 낮은 가설은 `cost`가 `null`), `frame_shift_deg`(처음 놓은 자세와 정합 뒤 발 기준 좌표의 차), `free_views`(학습 깊이로 가림을 구분한 뷰 수), `points`(조밀 점: 전체 `points` → 템플릿 근처 `near` → 마스크 투표 통과 `vote` → 고립점 제거 후 `kept`), `evidence`(점 근거가 있는 정점 비율, 나머지는 실루엣·법선·템플릿 모양으로 정해진 영역), `iou`(최종 실루엣 IoU, 가려진 곳 제외), `normals`(아래), `sec` |
| `dense.foot.normals` | 학습 법선 결합: `applied`(적용 여부), `views`, `evidence`(법선 근거가 있는 정점 비율), `spread_deg`(뷰 간 법선 흩어짐 중앙값), `gap_deg` → `gap_after_deg`(융합 법선과 메쉬 법선의 차, 결합 전 → 후), `move_pct`(정점 이동 [중앙값, 최대], 메쉬 길이 대비 %), `sec` |
| `dense.bake` | 텍스처 굽기: `seen`(한 뷰 이상에서 색을 얻은 텍셀 비율, 나머지는 주변 색 확산), `gain_range`(뷰별 노출 배율 범위), `atlas`, `sec` |
| `dense.points_used`, `dense.foot_failed` | 조밀 점군을 워커에 넘겼는지, 발 형상이 폴백한 이유 (폴백했을 때만) |
| `dense.foot_timings`, `dense.foot_sec` | 워커 단계별 시간 (`points_wait` = 조밀 점군을 기다린 시간) |
| `dense.template`, `dense.normals`, `dense.mvs_override`, `dense.observed`, `dense.hull_check` | (`fused` 방식) 템플릿 정합·법선 결합 통계, 2DGS가 MVS 깊이로 바뀐 비율, 관측된 표면 비율, hull-마스크 불일치 |
| `mesh.watertight` | 닫힌 메쉬 여부 |
| `mesh.texture_unseen` | (`fused`·`mvs`) 어느 뷰에도 안 보여 주변 색으로 칠한 면 비율. `foot`은 `1 - dense.bake.seen` |
| `mask_check` | 오분할로 버린 마스크 수와 이미지 이름 |
| `silhouette` | 최종 메쉬 실루엣과 마스크의 뷰별 IoU (`iou_median`, `miss_median`: 메쉬가 못 덮은 마스크, `extra_median`: 마스크 밖 메쉬, `worst`: 가장 어긋난 5장). `foot` 방식은 가려진 발목·뒤꿈치도 메쉬에 있으므로 가림이 있는 뷰에서 `extra`가 큰 것이 정상 |
| `seg_stats` | 분할 방식(`method`), 장수, 3D 합의 통계 |
| `config` | 사용한 설정 전체 |

작업 폴더(프레임, COLMAP DB, 모델, 로그)는 성공하면 지우고 실패하면 남깁니다(`keep_workspace`).
출력 경로에 한글·공백이 있으면 외부 도구 호환을 위해 작업 폴더를 `%TEMP%\pg_work\` 아래에 만듭니다.

## 촬영 가이드

- 발을 화면 가운데에 두고 주위를 천천히 한 바퀴 이상 돌며 촬영 (인접 프레임끼리 60~80% 겹침)
- 종아리를 받치고 발 전체를 띄울 것. 뒤꿈치를 받침대에 올리면 뒤꿈치 바닥이 복원되지 않음
- 발가락은 힘을 빼고 편 상태로, 발목은 서 있을 때처럼 직각에 가깝게
- 흐림(모션 블러), 역광, 무늬 없는 배경은 SfM 실패 원인
- 사진으로 찍을 때는 40장 이상을 고르게, 촬영하는 동안 발을 움직이지 않을 것. 32·34장으로 두 바퀴를 돈 촬영은 카메라 복원이 실행마다 달라졌음

## 한계

- 스케일: 단안 SfM은 절대 크기를 알 수 없어 `--scale`로 보정해야 합니다.
- 측정값과 추정값: 점 근거가 있는 정점(`dense.foot.evidence`, 시험 영상 중앙값 64%, 대부분 40~80%)만 MVS가 잰 위치입니다. 나머지는 실루엣 안에서 평균 발 모양을 주변 변형에 이어 붙인 추정값입니다. 찍히지 않은 발바닥, 가려진 발목·뒤꿈치는 그럴듯해 보여도 실측이 아닙니다.
- 잔 굴곡: MVS 점은 파장 약 5 cm 이상의 형태만 정하도록 일부러 약하게 씁니다. 그보다 잔 굴곡은 학습 법선의 예측이고, 법선 근거도 없는 곳은 템플릿의 굴곡입니다. 정점 이동은 보통 발 길이의 0.1%(중앙값), 최대 1% 안팎이며 `dense.foot.normals.move_pct`에 기록됩니다.
- 발가락: 발가락 사이가 깊게 갈라지지 않고 얕은 골로만 나오는 영상이 많고, 저화질 영상에서는 한 덩어리로 남습니다(텍스처에는 발가락이 보입니다). 템플릿 발가락이 실제 위치와 어긋나 있으면 법선이 골을 살리지 못합니다. 발가락을 심하게 구부리고 찍은 영상은 템플릿 발가락이 따라가지 못해 발끝이 뭉툭한 덩어리로 나옵니다(시험 영상 1개).
- 발목 위: 발바닥에서 발 길이의 34% 높이에서 자르므로 그 위 다리는 결과에 없고, 절단면은 평평하게 닫힙니다. 발끝을 뻗은 자세로 찍으면 절단면이 다리를 비스듬히 지나가 뒤꿈치 위쪽이 기울어 보입니다.
- 촬영 자세 가정: 발끝 찾기는 다리가 화면 밖으로 이어지고 발 둘레가 사방에서 찍혔다고 가정합니다. 시험 영상은 모두 발을 띄우고 찍은 것이고, 발바닥을 바닥에 붙인 촬영은 시험하지 못했습니다. 발끝을 잘못 찾아 그 후보가 뚜렷이 나쁘면 hull 전체에 맞춘 후보로 돌아갑니다(`dense.foot.toe_found`, `toe_gap`).
- 실행 간 차이: 같은 영상을 같은 설정으로 다시 돌려도 SfM과 MVS의 답이 매번 조금 달라 메쉬가 똑같지 않습니다. 세 영상을 두 번씩 돌린 결과의 표면 거리는 발 길이 250 mm 기준 평균 0.6 mm(95%가 1.1~1.3 mm 이내) 두 개, 화질이 낮은 영상 하나는 평균 1.5 mm(95%가 3.3 mm 이내, 최대 7 mm)였습니다. 발 형상 정합 자체는 같은 입력에 같은 결과를 냅니다.
- 좌우 판정: 왼발·오른발은 가설별 변형 에너지와 학습 법선 일치로 고릅니다. 시험 영상 31개는 모두 사진과 같은 쪽으로 판정됐지만(앞발 안쪽을 색칠해 사진에 겹쳐 눈으로 대조), 9개는 반대쪽 가설과의 비용 차가 20% 미만이었습니다(`dense.foot.side_margin` < 1.2). 발가락이 가려졌거나 발바닥·발등 중 한쪽만 찍힌 영상은 반대로 고를 수 있고, 그러면 엄지 쪽과 새끼발가락 쪽 모양이 바뀐 발이 나옵니다 (`dense.foot.side` 확인). 비용 차가 작은 영상은 같은 영상도 실행에 따라 판정이 바뀝니다: 비용 차가 16%였던 영상 하나를 같은 설정으로 세 번 돌려 한 번 반대쪽이 나왔습니다.
- 발이 아닌 대상, 변형이 큰 발(절단, 심한 기형)은 평균 발 템플릿과 맞지 않습니다. 정합 점수가 낮으면 자동으로 MVS 메쉬 경로로 폴백하지만, 점수가 기준을 넘으면 템플릿 쪽으로 끌려간 결과가 나올 수 있어 `dense_method="mvs"`와 비교가 필요합니다.
- 사진 입력: 사진이 적고 간격이 넓을수록 카메라 복원이 불안정합니다. 시험한 앱 촬영 가운데 가장 성긴 두 건(32·34장)은 여러 번 복원해 골라도 실행에 따라 점 근거 비율이 0.48~0.64로 달라졌습니다. 학습 매칭은 모든 사진 쌍을 맞추므로 시간이 사진 수의 제곱에 가깝게 늘고, 55장(161초)보다 많은 세트는 시험하지 못했습니다(3분을 넘을 수 있습니다). 카메라 해를 고르는 기준인 물체 마스크에는 다리와 받침대도 들어오므로, 완전히 어긋난 해는 걸러도 비슷한 해 가운데 더 나은 것을 고른다는 보장은 없습니다(`camera_candidates`에 후보별 값이 남습니다).
- 텍스처의 색: 사진에 찍힌 색 그대로입니다. 역광으로만 찍힌 부위(흔히 발바닥)는 어둡고 붉게 나오고, 반창고·양말 자국도 그대로 남습니다. 뷰별 노출 차만 맞춥니다.
