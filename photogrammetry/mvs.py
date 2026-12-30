"""MVS (OpenMVS): 조밀 점군 → 메쉬 → 정밀화 → 텍스처.

Mvs 객체가 단계별로 실행한다: densify() → mesh() → (합성이 없으면) refine() → texture().
발 형상 정합(dense_method="foot")은 densify()의 조밀 점군만 쓰고 나머지 단계는 폴백 때만 돈다.
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import trimesh

from .config import PipelineConfig
from .plyio import points_and_colors, read_vertex_ply, write_vertex_subset
from .segment import carve_by_masks
from .sfm import camera_focus, make_focus_masks
from .surface import close_holes, largest_component
from .tools import EXE, Laps, ToolError, fresh_dir, run

log = logging.getLogger(__name__)

def _output_mesh(mvs_file: Path, ext: str) -> Path:
    p = mvs_file.with_suffix(ext)
    if not p.is_file():
        raise ToolError(f"예상한 메쉬 파일이 생성되지 않았습니다: {p}")
    return p


def _ply_face_count(path: Path) -> int:
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"element face"):
                return int(line.split()[2])
            if line.startswith(b"end_header"):
                break
    return 0


def _texture_masks(images_dir: Path, vote_dir: Path) -> None:
    """TextureMesh용 마스크를 이미지 옆 <stem>.mask.png로 둔다 (0 = 배경). 마스크 없는 이미지는 전체 허용."""
    from PIL import Image

    for img in images_dir.iterdir():
        if img.name.endswith(".mask.png"):
            continue
        dst = images_dir / f"{img.stem}.mask.png"
        src = vote_dir / f"{img.name}.png"
        if src.is_file():
            shutil.copyfile(src, dst)
        else:
            with Image.open(img) as im:
                w, h = im.size
            cv2.imencode(".png", np.full((h, w), 255, np.uint8))[1].tofile(str(dst))


Focus = tuple[np.ndarray, float]  # (초점, 카메라-초점 거리)


def crop_points_to_focus(src: Path, target: Focus, radius_factor: float, dst: Path) -> Path:
    """조밀 점군을 대상 주변 구 안으로 자른다 (가시성 정보 보존)."""
    focus, cam_dist = target
    ply = read_vertex_ply(src)
    xyz, _ = points_and_colors(ply)
    keep = np.linalg.norm(xyz - focus, axis=1) < radius_factor * cam_dist
    if keep.sum() < max(1000, 0.01 * len(keep)):
        log.warning("초점 주변 점이 거의 없어 점군 자르기를 건너뜁니다 (%d점).", keep.sum())
        return src
    n = write_vertex_subset(ply, keep, dst)
    log.info("점군을 촬영 대상 주변으로 자름: %d / %d points", n, len(keep))
    return dst


def crop_to_focus(src: Path, target: Focus, radius_factor: float, dst: Path) -> Path:
    """메쉬를 대상 주변 구 안의 면만 남긴다."""
    focus, cam_dist = target
    radius = radius_factor * cam_dist
    mesh = trimesh.load(src, process=False, force="mesh")
    keep = np.linalg.norm(mesh.triangles_center - focus, axis=1) < radius
    if keep.sum() < 0.01 * len(mesh.faces) or keep.sum() < 1000:
        log.warning("초점 주변에 메쉬가 거의 없어 자르기를 건너뜁니다 (%d faces).", keep.sum())
        return src
    log.info("촬영 대상 주변만 유지: 반경 %.2f (카메라 거리 %.2f × %.2f) → %d / %d faces",
             radius, cam_dist, radius_factor, keep.sum(), len(mesh.faces))
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    mesh.export(dst)
    return dst


def keep_largest_component(src: Path, dst: Path) -> Path:
    """면 수 기준 최대 연결 성분만 남긴다."""
    mesh = trimesh.load(src, process=False, force="mesh")
    n = len(mesh.faces)
    largest_component(mesh)
    if len(mesh.faces) == n:
        return src
    log.info("메쉬 최대 연결 성분만 유지 (%d / %d faces)", len(mesh.faces), n)
    mesh.export(dst)
    return dst


def close_mesh_holes(src: Path, dst: Path) -> Path:
    """경계 루프를 모두 닫은 메쉬 (surface.close_holes의 파일 단위 래퍼)."""
    close_holes(trimesh.load(src, process=False, force="mesh"))[0].export(dst)
    return dst


def fake_crease_shading(obj_path: Path, strength: float = 0.35, blur_px: float = 1.5,
                        threshold: float = 150.0) -> None:
    """저폴리 메쉬에서도 굴곡이 있는 것처럼 보이도록, 텍스처 색상 경계 중 밝은→어두운 쪽으로
    꺾이는 가장자리를 더 눌러 가짜 음영(cavity shading)을 입힌다. 지오메트리는 건드리지 않는
    순수 이미지 후처리라 텍스처 단계 대비 추가 비용이 거의 없다.

    threshold: 이 값(라플라시안 크기) 이하인 옅은 굴곡/텍스처 잡음은 무시하고,
    그 이상인 짙은 edge만 세기에 비례해 어둡게 누른다 (실측 기준 일반 텍스처의 상위 1~2% 수준).
    """
    mtl_path = obj_path.with_suffix(".mtl")
    if not mtl_path.is_file():
        return
    images = [obj_path.parent / m.group(1) for m in re.finditer(r"^map_Kd\s+(.+)$", mtl_path.read_text(), re.MULTILINE)]
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        groove = np.clip(-lap, 0, None)  # 밝은 곳 -> 어두운 곳으로 꺾이는 가장자리만 (반대쪽은 그대로)
        groove = np.clip(groove - threshold, 0, None)  # 옅은 굴곡은 버림, 남은 건 임계값만큼 당겨서 세기 유지
        peak = groove.max()
        if peak <= 0:
            continue
        groove = cv2.GaussianBlur(groove, (0, 0), blur_px)
        groove /= max(groove.max(), 1e-6)
        shade = 1.0 - strength * groove
        out = (img.astype(np.float32) * shade[..., None]).clip(0, 255).astype(np.uint8)
        cv2.imwrite(str(img_path), out)


class Mvs:
    """OpenMVS 단계 실행기. seg: (깊이맵용, 투표용) 분할 마스크 폴더. depth_dir: 깊이맵용 부분 모델."""

    def __init__(self, openmvs_dir: Path, dense_dir: Path, work: Path, cfg: PipelineConfig,
                 depth_dir: Path | None = None, seg: tuple[Path, Path] | None = None, laps: Laps | None = None):
        self.openmvs_dir, self.dense_dir, self.cfg = openmvs_dir, dense_dir, cfg
        self.depth_dir, self.seg = depth_dir, seg
        self.laps = laps or Laps()
        # 비우고 시작한다: 중단된 실행의 depth*.dmap이 남아 있으면 OpenMVS가 다시 계산하지 않고 그대로 읽어
        # (포즈가 달라졌어도) 틀린 점군을 만든다
        self.dir = fresh_dir(work / "mvs")
        self.log_file = work / "openmvs.log"
        self.dense_scene = self.dir / "scene_dense.mvs"
        self.dense_ply: Path | None = None   # densify() 결과 (자르지 않은 전체 점군)
        self.max_resolution = cfg.densify_max_resolution   # 깊이맵 긴 변 상한. 시간이 모자라면 파이프라인이 낮춘다

    def _tool(self, name: str, *args) -> None:
        # 기본 우선순위(낮음)는 다른 작업과 겹치면 크게 느려짐
        run([self.openmvs_dir / f"{name}{EXE}", *args, "-w", self.dir, "--max-threads", str(self.cfg.max_threads),
             "-v", "2", "--process-priority", "0"], cwd=self.dir, log_file=self.log_file, env_path=self.openmvs_dir)

    def densify(self) -> Path:
        """조밀 점군 (위치·법선·색·가시성). 이미 만들었으면 그 경로를 돌려준다."""
        if self.dense_ply is not None:
            return self.dense_ply
        cfg, mvs, dense_dir, seg = self.cfg, self.dir, self.dense_dir, self.seg
        scene = mvs / "scene.mvs"
        log.info("[MVS 1/5] COLMAP → OpenMVS 씬 변환")
        self._tool("InterfaceCOLMAP", "-i", self.depth_dir or dense_dir, "-o", scene,
                   "--image-folder", dense_dir / "images")
        self.laps.lap("interface")

        log.info("[MVS 2/5] 조밀 점군 생성 (깊이맵 추정 + 융합)")
        mask_args = []
        if seg is not None:
            mask_args = ["--mask-path", seg[0]]
        elif cfg.crop_to_focus and cfg.mvs_mask:
            mask_dir = make_focus_masks(dense_dir / "sparse", dense_dir / "images", mvs / "masks",
                                        cfg.crop_radius_factor * 1.1, mask_name=lambda n: f"{Path(n).stem}.mask.png")
            if mask_dir is not None:
                mask_args = ["--mask-path", mask_dir]
        self._tool("DensifyPointCloud", "-i", scene, "-o", self.dense_scene, *mask_args,
                   "--resolution-level", str(cfg.densify_resolution_level),
                   "--max-resolution", str(self.max_resolution),
                   "--number-views-fuse", str(cfg.densify_number_views_fuse),
                   "--iters", str(cfg.densify_iters),
                   "--geometric-iters", str(cfg.densify_geometric_iters),
                   # ROI 자르기·tower 모드 끔 (발끝 잘림·크래시 방지)
                   "--crop-to-roi", "0", "--tower-mode", "0")
        self.dense_ply = _output_mesh(self.dense_scene, ".ply")
        self.laps.lap("densify")
        return self.dense_ply

    def mesh(self) -> Path:
        """조밀 점군 → 표면 메쉬 → 배경 제거 → 최대 성분. 구멍이 남은 열린 메쉬."""
        cfg, mvs, dense_dir, seg = self.cfg, self.dir, self.dense_dir, self.seg
        dense_ply = self.densify()
        focus = camera_focus(dense_dir / "sparse" / "images.bin") if cfg.crop_to_focus else None
        if cfg.crop_to_focus and focus is None:
            log.warning("카메라들이 한 대상을 향하지 않아 초점 기준 자르기를 건너뜁니다.")
        if focus is not None:
            dense_ply = crop_points_to_focus(dense_ply, focus, cfg.crop_radius_factor, mvs / "scene_dense_crop.ply")
        self.laps.lap("densify")

        log.info("[MVS 3/5] 표면 메쉬 복원 (Delaunay + graph-cut)")
        mesh_scene = mvs / "scene_mesh.mvs"
        self._tool("ReconstructMesh", "-i", self.dense_scene, "-p", dense_ply, "-o", mesh_scene,
                   "--decimate", str(cfg.mesh_decimate), "--min-point-distance", str(cfg.mesh_min_point_distance),
                   "--crop-to-roi", "0")
        mesh = _output_mesh(mesh_scene, ".ply")
        if seg is not None:
            mesh = carve_by_masks(mesh, dense_dir / "sparse", seg[1], cfg, mvs / "scene_mesh_carve.ply")
        elif focus is not None:
            # 분할 마스크가 없을 때만 구체 자르기로 배경 제거 (마스크 투표가 더 정밀하므로 중복 자르기는 생략)
            mesh = crop_to_focus(mesh, focus, cfg.crop_radius_factor, mvs / "scene_mesh_crop.ply")
        if cfg.keep_largest_component:
            mesh = keep_largest_component(mesh, mvs / "scene_mesh_clean.ply")
        self.laps.lap("mesh")
        return mesh

    def refine(self, mesh: Path) -> Path:
        """광도 일관성 기반 정밀화 (cfg.refine_mesh) + 구멍 닫기 (cfg.fill_holes). 2DGS 합성이 없을 때의 마감."""
        cfg = self.cfg
        if cfg.refine_mesh:
            log.info("[MVS 4/5] 메쉬 정밀화 (광도 일관성 기반)")
            refine_scene = self.dir / "scene_refine.mvs"
            try:
                self._tool("RefineMesh", "-i", self.dense_scene, "-m", mesh, "-o", refine_scene,
                           "--resolution-level", str(cfg.refine_resolution_level),
                           "--max-face-area", str(cfg.refine_max_face_area),
                           "--decimate", "1")  # 기본값(0=auto)이 세분화 전에 먼저 메쉬를 줄여버려 밀도가 오히려 줄어듦
                mesh = _output_mesh(refine_scene, ".ply")
            except ToolError as e:
                log.warning("메쉬 정밀화 실패, 정밀화 전 메쉬를 사용합니다: %s", str(e).splitlines()[0])
            self.laps.lap("refine")
        if cfg.fill_holes:
            log.info("[MVS 4/5] 구멍 닫기 (장력 보간 패치)")
            try:
                mesh = close_mesh_holes(mesh, self.dir / "scene_mesh_closed.ply")
            except Exception as e:  # noqa: BLE001
                log.warning("구멍 닫기 실패, 열린 메쉬를 사용합니다: %s", e)
            self.laps.lap("fill_holes")
        return mesh

    def texture(self, mesh: Path) -> Path:
        """텍스처 메쉬(OBJ). 실패하면 형상 메쉬를 그대로 반환. 뷰 없는 면의 색은 export 단계가 채운다."""
        cfg, mvs, dense_dir, seg = self.cfg, self.dir, self.dense_dir, self.seg
        decimate = 1.0
        faces = _ply_face_count(mesh)
        if cfg.texture_max_faces > 0 and faces > cfg.texture_max_faces:
            decimate = cfg.texture_max_faces / faces
        log.info("[MVS 5/5] 텍스처 매핑 (%d faces%s)", faces,
                 f" → {cfg.texture_max_faces} 로 축소" if decimate < 1 else "")
        tex_mask = []
        if seg is not None:
            # 실루엣 근처 배경(바닥·벽)이 텍스처에 섞이지 않도록 투표용(팽창 없는) 마스크 밖 픽셀 제외
            _texture_masks(dense_dir / "images", seg[1])
            tex_mask = ["--ignore-mask-label", "0"]
        tex_input = self.dense_scene
        if self.depth_dir is not None or seg is not None:
            # 전체 뷰 + 깊이맵용(팽창) 마스크가 없는 씬
            tex_input = mvs / "scene_all_views.mvs"
            self._tool("InterfaceCOLMAP", "-i", dense_dir, "-o", tex_input, "--image-folder", dense_dir / "images")
        tex_scene = mvs / "scene_texture.mvs"
        args = ["-i", tex_input, "-m", mesh, "-o", tex_scene,
                "--export-type", "obj", "--resolution-level", str(cfg.texture_resolution_level),
                "--decimate", f"{decimate:.4f}", "--cost-smoothness-ratio", str(cfg.texture_smoothness), *tex_mask]
        # seam leveling은 Windows 빌드에서 텍스처 손상·크래시 → 실패 시 끄고 재시도
        seam = "1" if cfg.texture_seam_leveling else "0"
        textured = mesh
        for i, s in enumerate((seam, "0", "0")):
            try:
                self._tool("TextureMesh", *args, "--global-seam-leveling", s, "--local-seam-leveling", s)
                textured = _output_mesh(tex_scene, ".obj")
                if cfg.crease_shading:
                    fake_crease_shading(textured, cfg.crease_shading_strength, threshold=cfg.crease_shading_threshold)
                break
            except ToolError as e:
                log.warning("텍스처 매핑 실패 (%d/3): %s", i + 1, str(e).splitlines()[0])
        else:
            log.warning("텍스처 매핑을 포기하고 형상만 출력합니다.")
        self.laps.lap("texture")
        return textured
