"""파이프라인 설정값."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

QUALITY_PRESETS = {
    # 실측 결과 반영(2026-10-27): refine_mesh 켜면 mvs 시간 ~5배(15→76s) 대신 얼굴 수 +132%.
    # dense_method=fused(2DGS)는 watertight 보장을 위해 켬 — TSDF 해상도는 기본값(256) 유지
    # (384/512까지 올려봤지만 "이렇게까지 고밀도일 필요는 없다"는 판단으로 기본값으로 확정).
    # mesh_hook(2DGS 합성)이 있을 때 refine_mesh는 mvs.py에서 자동으로 건너뜀(결과가 버려지므로).
    # 사용자 확인 후 turbo 기본값으로 채택.
    # 2026-11-03: mvs_view_stride=2/iters 축소는 MVS를 GS(학습 ~100s)보다 훨씬 거칠게 만들어
    # mvs_agree가 0.7 임계값을 반반으로 넘나듦(fused 합성이 수시로 2DGS 단독 폴백) → 기본값(풀뷰·풀iters)으로
    # 복원. MVS는 GS와 병렬 실행되고 GS가 병목이라 이 변경으로 전체 시간은 거의 늘지 않음.
    # feature_max_image_size/num 제한도 SfM 포인트 수를 절반 이하로 줄여(normal 3625 vs 2050) MVS
    # 전체 정밀도를 깎고 있었음 → video_pair_matching만 남기고 해제(해제해도 매칭은 여전히 pair 방식).
    # 2026-11-17: GPU 기준 4분 이내 요구. densify_iters 3→2만 적용(view_stride는 그대로 1):
    # 4개 영상(test08/test03/A5/20261013_1)에서 mvs_agree 0.90~0.98로 모두 fused 유지, 2.9~3.9분.
    # refine_mesh=False: fused 실패 시 폴백 경로에 RefineMesh(~150s)가 붙어 4분을 넘기므로 끔.
    "turbo": dict(video_pair_matching=True,
                  densify_resolution_level=1, densify_iters=2,
                  refine_mesh=False, refine_max_face_area=4,
                  texture_resolution_level=1, texture_max_faces=200_000,
                  texture_smoothness=1.0, crease_shading=True,
                  dense_method="fused"),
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
    feature_max_image_size: int = 0      # 0 = 원본
    feature_max_num: int = 0
    exhaustive_match_max: int = 200      # 초과 시 sequential 매칭
    sequential_overlap: int = 20
    video_pair_matching: bool = False    # 영상: 이웃·루프·희소 전역 쌍만 매칭
    video_pair_window: int = 10
    video_pair_global_stride: int = 4
    sfm_mapper: str = "global"           # global | incremental (global 결과 부족 시 incremental과 비교)
    align_up: bool = True
    undistort_max_size: int = 3200
    mvs_view_stride: int = 1             # 깊이맵에 N장 중 1장 사용

    # ---- 분할 마스크 (BiRefNet) ----
    seg_masks: bool = True
    seg_model: str = "ZhengPeng7/BiRefNet"
    seg_size: int = 1024
    seg_crop_pad: float = 0.0            # 2단계 분할: 1차 마스크 bbox를 이만큼 넓혀 잘라 다시 분할 (0 = 끔, 발이 작게 찍힌 영상용 0.15)
    seg_crop_max_frac: float = 0.6       # bbox가 이미지의 이 비율 이상이면 2차 분할 생략
    seg_threshold: float = 0.3           # 깊이맵용 (넉넉하게)
    seg_dilate: float = 0.03             # 깊이맵용 팽창 (긴 변 대비)
    seg_vote_ratio: float = 0.8          # 마스크 안 비율이 이 미만인 정점 제거 (0.9부터 발 표면 손실)
    seg_vote_min_views: int = 5          # 이보다 적게 보인 정점은 유지
    seg_vote_margin: int = 4             # 투표 마스크 경계 허용 (px)
    seg_reject_inconsistent: bool = True # 다중 뷰 hull과 어긋나는 마스크(빈 마스크·다른 물체) 제거

    # ---- Dense: 2DGS 마감 + MVS 곡률 합성 ----
    gpu_python: str = ""                 # 분할·2DGS용 (torch CUDA). 빈 값: PG_GPU_PYTHON 환경 변수
    dense_method: str = "fused"          # fused | mvs (MVS 단독은 구멍 발생 → fused로 2DGS 마감 보정, 실패 시 자동 mvs 폴백)
    gs_iters: int = 6000
    gs_max_views: int = 60               # 학습 뷰 수 (메쉬 융합은 전체 사용)
    gs_image_size: int = 960             # 학습 해상도 (긴 변)
    gs_timeout_sec: float = 300.0
    gs_tsdf_res: int = 256               # TSDF 복셀 그리드 해상도 (클수록 2DGS 메쉬 밀도↑, O(res^3) 비용)
    fuse_lambda: float = 30.0            # 클수록 MVS 곡률을 넓게 평활해 반영
    fuse_support_tol: float = 0.01       # MVS 근거 거리 (대각 비율)

    # ---- MVS (OpenMVS) ----
    densify_resolution_level: int = 1    # 0=원본, 1=1/2, 2=1/4
    densify_max_resolution: int = 2560
    densify_number_views_fuse: int = 2   # 낮을수록 점 융합 기준이 느슨해져 밀도↑ (OpenMVS 기본값)
    densify_iters: int = 3
    densify_geometric_iters: int = 2
    mesh_min_point_distance: float = 1.0 # ReconstructMesh 삼각화 시 점 간 최소 거리(px, 작을수록 메쉬 밀도↑)
    mesh_decimate: float = 1.0
    crop_to_focus: bool = True           # 촬영 대상 주변만 유지
    crop_radius_factor: float = 0.5      # 반경 = 카메라-대상 거리 × 값
    mvs_mask: bool = True
    keep_largest_component: bool = True
    fill_holes: bool = True              # refine 이후 작은/중간 구멍을 biharmonic 패치로 메움 (2DGS 합성이 없을 때)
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
