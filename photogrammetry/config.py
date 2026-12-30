"""파이프라인 설정값."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

QUALITY_PRESETS = {
    # turbo: 영상 하나당 3분 제한. RTX 4070 + i7-13700F에서 기본 방식(foot) 실측 62~163초, 중앙값 122초
    #   (2026-12-29, 시험 영상 31개 전부, 다른 작업이 돌지 않는 상태). 시간 대부분은 CPU에서 도는 COLMAP과
    #   OpenMVS 깊이맵이다. 발 형상 워커는 그동안 GPU에서 돌고, 깊이맵이 끝난 뒤 붙는 시간은 15~18초다.
    #   아래 '결과 차이'는 발 길이를 250 mm로 맞춘 두 결과의 표면 거리 평균이다.
    # - max_frames 90: 깊이맵 시간이 장수에 비례한다.
    # - feature_max_num 2500: 무늬가 많은 배경(카펫)에서 특징 추출·매칭·번들 조정이 60초를 넘던 것을 막는다.
    #   90장이 모두 등록됐고, 상한 4000과의 결과 차이는 1.0 mm로 실행 간 차이와 같은 수준이었다.
    # - densify_max_resolution 960: OpenMVS는 1/2로 줄인 긴 변이 640보다 작아지면 줄이지 않아서
    #   720p 입력이 원본 크기로 돌았다 (이 상한으로 test01 전체 시간 246 → 165초).
    # - densify_iters 2, densify_geometric_iters 1: 기하 일관성 반복을 2 → 1로 줄여 깊이맵 약 20초 단축,
    #   결과 차이 0.3~0.6 mm. mvs_view_stride는 줄이지 않는다 (형상 위치를 MVS가 정한다).
    # - densify_late_sec 50, densify_late_resolution 800: 깊이맵을 시작하기까지 50초 넘게 쓴 실행만 긴 변을
    #   800으로 낮춘다 (깊이맵 25~30초 단축, 결과 차이 0.3~0.4 mm). 시험 영상 31개 중 5개가 해당했다.
    # - refine_mesh 끔: foot·fused가 성공하면 결과가 버려지고, 폴백 경로에서는 ~150초가 붙는다.
    # - gs_iters 4000 (gs_tsdf_res는 기본 256): dense_method="fused"에만 쓰인다. fused는 이 설정에서 가장 가벼운 영상(test07)이
    #   144초였다 (foot은 82초). 무거운 영상은 재지 않았고 3분을 넘을 수 있다.
    "turbo": dict(video_pair_matching=True, max_frames=90, gs_iters=4000,
                  feature_max_num=2500,
                  densify_resolution_level=1, densify_max_resolution=960, densify_iters=2, densify_geometric_iters=1,
                  densify_late_sec=50.0, densify_late_resolution=800,
                  refine_mesh=False, refine_max_face_area=4,
                  texture_resolution_level=1, texture_max_faces=200_000,
                  texture_smoothness=1.0, crease_shading=True),
    "fast": dict(densify_resolution_level=2, refine_mesh=False, texture_resolution_level=1),
    "normal": dict(densify_resolution_level=1, refine_mesh=True, refine_resolution_level=1),
    "high": dict(densify_resolution_level=0, densify_max_resolution=4096, refine_mesh=True,
                 refine_resolution_level=0),
}


@dataclass
class PipelineConfig:
    # ---- 입력 ----
    frame_interval_sec: float = 0.5
    pick_sharpest: bool = True           # 구간 내 최선명 프레임 사용
    min_images: int = 20
    video_min_sec: float = 30.0          # 권장 길이 (경고만)
    video_max_sec: float = 60.0
    max_image_size: int = 3200
    max_frames: int = 120                # 영상 프레임 상한 (0 = 제한 없음). 넘치면 간격을 넓힘

    # ---- SfM (COLMAP) ----
    camera_model: str = "OPENCV"
    single_camera: bool | None = None    # None: 해상도가 모두 같으면 True
    use_gpu: bool = True
    feature_type: str = "sift"           # sift | aliked (ALIKED 특징점 + LightGlue 매칭: 무늬 없는 피부·적은 장수에 강함.
                                         # 첫 실행 때 COLMAP이 ONNX 모델을 내려받음)
    feature_max_image_size: int = 0      # 0 = 원본
    feature_max_num: int = 0
    exhaustive_match_max: int = 200      # 초과 시 sequential 매칭
    photo_focal_ratio: float = 0.7       # 사진 입력에 EXIF 초점거리가 없을 때 초기값 = 긴 변 × 이 값 (휴대폰 기본 카메라). 0 = COLMAP 기본(1.2)
    photo_matching: str = "learned"      # 사진 입력의 대응점. learned: SIFT 해와 학습 매칭(DISK + LightGlue) 해 중 물체 마스크와
                                         # 가장 맞는 것을 고른다 (GPU 워커, +40~70초) | sift: SIFT만
    sequential_overlap: int = 20
    video_pair_matching: bool = False    # 영상: 이웃·루프·희소 전역 쌍만 매칭
    video_pair_window: int = 10
    video_pair_global_stride: int = 4
    sfm_mapper: str = "global"           # global | incremental (global 결과 부족 시 incremental과 비교)
    align_up: bool = True
    undistort_max_size: int = 3200
    mvs_view_stride: int = 1             # 깊이맵에 N장 중 1장 사용

    # ---- 분할 마스크 ----
    seg_masks: bool = True
    seg_method: str = "foot"             # foot: 글자 프롬프트 검출(Grounding DINO) + SAM으로 발만 분할, SfM 포즈로 3D 합의.
                                         #       합의가 없거나 실패하면 salient로 폴백
                                         # salient: BiRefNet 돌출 물체 분할 (다리·손·의자·신발이 같이 잡힐 수 있음)
    seg_detector: str = "IDEA-Research/grounding-dino-tiny"   # foot: 후보 상자 검출기 (Hugging Face ID, Apache-2.0)
    seg_sam: str = "facebook/sam-vit-base"                    # foot: 상자 프롬프트 분할 (Hugging Face ID, Apache-2.0)
    seg_model: str = "ZhengPeng7/BiRefNet"                    # salient
    seg_size: int = 1024
    seg_crop_pad: float = 0.0            # 2단계 분할: 1차 마스크 bbox를 이만큼 넓혀 잘라 다시 분할 (0 = 끔, 발이 작게 찍힌 영상용 0.15)
    seg_crop_max_frac: float = 0.6       # bbox가 이미지의 이 비율 이상이면 2차 분할 생략
    seg_threshold: float = 0.3           # 깊이맵용 (넉넉하게)
    seg_dilate: float = 0.03             # 깊이맵용 팽창 (긴 변 대비)
    seg_vote_ratio: float = 0.8          # 마스크 안 비율이 이 미만인 정점 제거 (0.9부터 발 표면 손실)
    seg_vote_min_views: int = 5          # 이보다 적게 보인 정점은 유지
    seg_vote_margin: int = 4             # 투표 마스크 경계 허용 (px)
    seg_reject_inconsistent: bool = True # 다중 뷰 hull과 어긋나는 마스크(빈 마스크·다른 물체) 제거

    # ---- Dense: 형상을 만드는 방식 ----
    gpu_python: str = ""                 # 분할·발 형상·2DGS 워커용 (torch CUDA). 빈 값: PG_GPU_PYTHON 환경 변수
    dense_method: str = "foot"           # foot | fused | mvs
                                         # foot: 닫힌 발 템플릿을 발 전용 마스크의 hull에 놓고 실루엣·MVS 조밀 점·학습 법선으로
                                         #       다듬는다. 항상 닫힌 발 하나가 나온다 (발로 보이지 않으면 자동 mvs 폴백)
                                         # fused: MVS 깊이에 고정한 2DGS 표면 (발이 아닌 대상용, 실패 시 자동 mvs 폴백)
                                         # mvs: OpenMVS 메쉬 + 구멍 닫기
    foot_image_size: int = 960           # foot: 정합·텍스처에 쓰는 이미지 긴 변
    foot_atlas: int = 2048               # foot: 텍스처 한 변 (px)
    foot_timeout_sec: float = 120.0      # foot: 조밀 점군을 넘긴 뒤 워커를 기다리는 한도 (정상 20초 안팎)
    gs_iters: int = 6000
    gs_max_views: int = 60               # 학습 뷰 수 (메쉬 융합은 전체 사용)
    gs_image_size: int = 960             # 학습 해상도 (긴 변)
    gs_timeout_sec: float = 300.0
    gs_tsdf_res: int = 256               # TSDF 복셀 그리드 해상도 (클수록 2DGS 메쉬 밀도↑, O(res^3) 비용)
    template: str = "foot"               # foot(내장 평균 발) | none | 템플릿 경로. fused: 닫힌 템플릿 메쉬(.ply)를 복원 표면에 맞춰 변형.
                                         # foot: scripts/make_foot_template.py로 만든 .npz만 받는다 (그 밖의 값은 내장 템플릿)
    normal_model: str = "depth-anything/DA3-BASE"  # 학습 깊이 모델 (Hugging Face ID) | none. 굴곡(발가락·복사뼈)을 바로잡고,
                                         # foot에서는 가려진 곳과 빈 공간을 구분하는 데도 쓴다.
                                         # depth_anything_3 패키지가 없으면 자동으로 건너뜀. LARGE·GIANT 가중치는 비상업 라이선스

    # ---- MVS (OpenMVS) ----
    densify_resolution_level: int = 1    # 0=원본, 1=1/2, 2=1/4
    densify_max_resolution: int = 2560
    densify_late_sec: float = 0.0        # 시간 제한용 (0 = 끔): 깊이맵을 시작할 때까지 이보다 오래 걸린 실행은
    densify_late_resolution: int = 800   #   깊이맵 긴 변 상한을 이 값으로 낮춘다 (프레임 추출·SfM이 유난히 긴 영상)
    densify_number_views_fuse: int = 2   # 낮을수록 점 융합 기준이 느슨해져 밀도↑ (OpenMVS 기본값)
    densify_iters: int = 3
    densify_geometric_iters: int = 2
    mesh_min_point_distance: float = 1.0 # ReconstructMesh 삼각화 시 점 간 최소 거리(px, 작을수록 메쉬 밀도↑)
    mesh_decimate: float = 1.0
    crop_to_focus: bool = True           # 촬영 대상 주변만 유지
    crop_radius_factor: float = 0.5      # 반경 = 카메라-대상 거리 × 값
    mvs_mask: bool = True
    keep_largest_component: bool = True
    fill_holes: bool = True              # 2DGS 합성이 없을 때 MVS 메쉬의 구멍을 패치로 닫음 (surface.close_holes)
    refine_mesh: bool = True
    refine_resolution_level: int = 1
    refine_max_face_area: int = 16       # 투영 면적이 이보다 큰 면만 세분화 (작을수록 디테일 추가↑, OpenMVS 기본 32)
    texture: bool = True
    texture_resolution_level: int = 0
    texture_max_faces: int = 0           # 0 = 축소 안 함
    texture_smoothness: float = 0.1
    texture_seam_leveling: bool = False  # 이 OpenMVS 빌드에서 켜면 텍스처에 검은 얼룩 (Linux 포함, 플랫폼 무관)
    color_balance: bool = True           # 이미지별 노출·WB 보정 (SfM 트랙 기반, seam leveling 대체)
    crease_shading: bool = False         # 저폴리를 가리는 눈속임: 텍스처 색상 경계를 눌러 가짜 굴곡(cavity) 음영 추가
    crease_shading_strength: float = 0.35
    crease_shading_threshold: float = 300.0  # 이 이하(옅은 굴곡/잡음)는 무시, 짙은 edge만 적용
    max_threads: int = 0                 # 0 = 모든 코어

    # ---- 출력 ----
    formats: list[str] = field(default_factory=lambda: ["glb", "stl", "ply"])
    scale: float = 1.0
    place_on_ground: bool = True
    keep_workspace: bool = False         # 성공 시 작업 폴더 삭제 (실패 시 보존)

    @classmethod
    def preset(cls, quality: str, **overrides) -> PipelineConfig:
        return cls(**{**QUALITY_PRESETS[quality], **overrides})

    def to_dict(self) -> dict:
        return asdict(self)
