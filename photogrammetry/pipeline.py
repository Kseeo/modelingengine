"""2D 영상/이미지 → 3D 메쉬(GLB, STL) 전체 파이프라인."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable

from . import inputs
from .color import balance_colors
from .config import PipelineConfig
from .export import export_models
from .foot import FootJob
from .photomatch import PhotoMatchJob
from .fuse import GsJob, fuse
from .mvs import Mvs
from .segment import SegmentJob, reject_inconsistent_masks, silhouette_check, undistort_masks
from .sfm import run_sfm
from .tools import Laps, ToolError, disable_power_throttling, find_colmap, find_openmvs_dir, fresh_dir

log = logging.getLogger(__name__)


def _is_ascii(p: Path) -> bool:
    return str(p).isascii() and " " not in str(p)


def _workspace(output_dir: Path, name: str) -> Path:
    """작업 폴더 (외부 도구용으로 ASCII·공백 없는 경로)."""
    preferred = output_dir / "work"
    if _is_ascii(preferred.resolve()):
        return preferred
    root = os.environ.get("PG_WORK_ROOT")
    candidates = [Path(root)] if root else []
    candidates += [Path(tempfile.gettempdir()) / "pg_work",
                   Path(os.environ.get("SystemDrive", "C:") + os.sep) / "pg_work"]
    for c in candidates:
        if _is_ascii(c):
            ws = c / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            log.info("출력 경로에 비ASCII/공백 문자가 있어 작업 폴더를 %s 에 둡니다.", ws)
            return ws
    raise RuntimeError("ASCII 작업 경로를 찾을 수 없습니다. 환경변수 PG_WORK_ROOT를 지정하세요.")


_STAGES = ("input", "sfm", "mvs", "export")


# 믿기 어려운 결과의 기준. 발이 아닌 대상 3건과 카메라가 어긋난 촬영은 근거 0.00·IoU 0.40~0.69였고,
# 시험 영상 31개의 최저는 근거 0.10·IoU 0.74(둘 다 화질이 가장 낮은 영상, 실행에 따라 IoU 0.74~0.84)였다
QUALITY_MIN_EVIDENCE = 0.05   # 조밀 점 근거가 있는 정점 비율. 이 아래면 형상이 사실상 템플릿 그대로다
QUALITY_MIN_IOU = 0.65        # 최종 실루엣 IoU


def _quality(dense: dict) -> dict:
    """발 형상 결과를 믿을 수 있는지. 결과 파일은 그대로 내보내고, 믿기 어려운 이유만 적는다.

    발이 아닌 대상이나 카메라가 어긋난 촬영도 템플릿을 실루엣에 맞춘 '발 모양'은 나오므로, 받는 쪽이 걸러야 한다."""
    issues = []
    foot = dense.get("foot") or {}
    if dense.get("foot_failed"):
        issues.append(f"발 형상 정합 실패 ({dense['foot_failed']}): MVS 메쉬를 내보냄")
    elif dense.get("method") == "foot":
        if foot.get("evidence", 0) < QUALITY_MIN_EVIDENCE:
            issues.append(f"조밀 점 근거가 있는 정점이 {100 * foot.get('evidence', 0):.0f}%: 형상이 평균 발 템플릿에 가깝다")
        if foot.get("iou", 0) < QUALITY_MIN_IOU:
            issues.append(f"실루엣 IoU {foot.get('iou', 0):.2f}: 형상이 마스크와 맞지 않는다")
    return {"ok": not issues, "issues": issues}


def _foot_shape(mvs: Mvs, foot: FootJob) -> tuple[dict | None, dict]:
    """발 형상 정합: 조밀 점군만 만들어 워커에 넘기고 (워커 결과, report용 정보)를 받는다.

    결과가 None이면 호출 쪽이 MVS 메쉬 경로로 폴백한다. 조밀 점군이 실패해도 워커는 실루엣·법선만으로 발을 만든다."""
    info, error = {"method": "foot"}, None
    try:
        points = mvs.densify()
    except ToolError as e:
        points, error = None, e
        log.warning("조밀 점군 실패 → 실루엣·법선만으로 발 형상을 만듭니다: %s", str(e).splitlines()[0])
    foot.provide_points(points)
    res = foot.wait()
    mvs.laps.lap("foot")
    if res is None:
        if error is not None:
            raise error   # 점군도 발 형상도 없으면 폴백할 재료가 없다
        log.warning("발 형상 결과 없음 (%s) → MVS 메쉬 경로로 폴백", foot.reason)
        return None, {"foot_failed": foot.reason}
    info.update(foot_sec=res.get("total_sec"), foot_timings=res.get("timings_sec"), foot=res.get("foot"),
                bake=res.get("bake"), points_used=points is not None)
    fi = res.get("foot") or {}
    log.info("발 형상 사용 (점 근거 있는 정점 %.0f%%, 법선 결합 %s, 실루엣 IoU %.2f)", 100 * fi.get("evidence", 0),
             "적용" if (fi.get("normals") or {}).get("applied") else "없음", fi.get("iou", 0))
    return res, info


def _finish_shape(mvs: Mvs, raw: Path, gs: GsJob | None) -> tuple[Path, dict]:
    """열린 MVS 메쉬 → 닫힌 형상 메쉬와 report용 정보. 템플릿 정합 > 2DGS 합성 > MVS 정밀화 + 구멍 닫기 순으로 폴백."""
    info = {"method": "mvs"}
    if gs is not None:
        t = time.time()
        gs.provide_mvs(raw)
        res = gs.wait()
        info["gs_wait_sec"] = round(time.time() - t, 1)  # MVS 이후 2DGS 대기 (임계 경로 판단용)
        if gs.hull_check:
            info["hull_check"] = gs.hull_check
        if res is not None and res.get("fitted"):
            info.update(method="template", gs_sec=res.get("total_sec"), gs_timings=res.get("timings_sec"),
                        mvs_override=res.get("mvs_override"), template=res.get("template"),
                        normals=res.get("normals"))
            mvs.laps.lap("template")
            log.info("템플릿 정합 메쉬 사용 (근거 있는 정점 %.0f%%, 법선 결합 %s)",
                     100 * (res["template"] or {}).get("evidence", 0),
                     "적용" if (res.get("normals") or {}).get("applied") else "없음")
            return Path(res["fitted"]), info
        if res is not None:
            try:
                fused, stats = fuse(Path(res["shape"]), mvs.dir / "scene_mesh_fused.ply")
            except Exception as e:  # noqa: BLE001
                log.warning("합성 실패 → MVS 메쉬 사용: %s", e)
            else:
                info.update(method="fused", gs_sec=res.get("total_sec"), gs_timings=res.get("timings_sec"),
                            mvs_override=res.get("mvs_override"), template=res.get("template"), **stats)
                mvs.laps.lap("fuse")
                log.info("메쉬 정밀화 건너뜀 (2DGS 합성이 지오메트리를 대체함)")
                return fused, info
        log.info("2DGS 합성 결과 없음 → MVS 메쉬를 정밀화하고 구멍을 닫아 사용")
    return mvs.refine(raw), info


def reconstruct(input_path: str | Path, output_dir: str | Path, name: str | None = None,
                config: PipelineConfig | None = None,
                on_progress: Callable[[str, int, int], None] | None = None) -> dict:
    """영상 또는 이미지 폴더 → GLB/STL. 결과 요약 dict 반환 (report.json에도 저장).

    on_progress(stage, step, total_steps)는 각 단계 시작 시 호출된다.
    stage는 "input"|"sfm"|"mvs"|"export" 중 하나.
    """
    cfg = config or PipelineConfig()
    t0 = time.time()
    disable_power_throttling()  # 합성·구멍 메움 등 파이썬 계산도 E코어에 갇히지 않게

    def progress(stage: str) -> None:
        if on_progress is None:
            return
        try:
            on_progress(stage, _STAGES.index(stage) + 1, len(_STAGES))
        except Exception:  # noqa: BLE001
            log.warning("progress 콜백 실패", exc_info=True)
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    kind, src = inputs.classify_input(input_path)
    name = name or re.sub(r"[^\w\-]+", "_", src.stem if kind == "video" else src.name)

    colmap = find_colmap()
    openmvs = find_openmvs_dir()
    log.info("COLMAP: %s", colmap)
    log.info("OpenMVS: %s", openmvs)

    work = _workspace(output_dir, name)
    work.mkdir(parents=True, exist_ok=True)
    images_dir = fresh_dir(work / "images")

    log.info("=== [1/4] 입력 준비 (%s) ===", kind)
    progress("input")
    if kind == "video":
        imgs = inputs.extract_frames(src, images_dir, cfg.frame_interval_sec, cfg.pick_sharpest,
                                     cfg.max_image_size, cfg.video_min_sec, cfg.video_max_sec, cfg.max_frames)
        same_size = True
    else:
        imgs, same_size = inputs.prepare_images(src, images_dir, cfg.max_image_size)
    if len(imgs) < cfg.min_images:
        raise inputs.InputError(f"이미지가 {len(imgs)}장입니다. 최소 {cfg.min_images}장이 필요합니다.")
    single_camera = cfg.single_camera if cfg.single_camera is not None else same_size

    timings = {"input": round(time.time() - t0, 1)}
    log.info("=== [2/4] SfM: 카메라 포즈 추정 ===")
    progress("sfm")
    seg = SegmentJob(images_dir, work / "seg_raw", cfg, work / "segment.log") if cfg.seg_masks else None
    # 사진 입력은 이웃 사진의 간격이 커서 학습 매칭 후보를 함께 만들어 고른다 (영상은 SIFT로 충분하다)
    match = (PhotoMatchJob(images_dir, work / "match", cfg, work / "match.log")
             if kind == "images" and cfg.photo_matching == "learned" else None)
    sfm_laps = Laps()
    try:
        sfm = run_sfm(colmap, images_dir, work, cfg, single_camera, ordered=(kind == "video"), laps=sfm_laps,
                      photo_match=match)
        if seg:
            seg.provide_poses(sfm.model_dir)  # 발 전용 분할은 포즈를 받아 3D 합의로 마스크를 확정한다
        seg_raw = seg.wait() if seg else None
        sfm_laps.lap("seg_wait")  # SfM 이후 분할 대기
    except BaseException:
        if seg:
            seg.cancel()
        raise
    finally:
        if match:
            match.cancel()

    timings["sfm"] = round(time.time() - t0 - sum(timings.values()), 1)
    mvs_laps = Laps()
    color = None
    if cfg.color_balance:
        # 2DGS·MVS·텍스처가 같은 dense/images를 쓰므로 그 전에 보정
        try:
            color = balance_colors(sfm.dense_dir)
        except Exception as e:  # noqa: BLE001
            log.warning("색 보정 실패 → 원본 색 사용: %s", e)
        mvs_laps.lap("color_balance")
    seg_dirs = undistort_masks(seg_raw, sfm.model_dir, sfm.dense_dir, work / "seg", cfg) if seg_raw else None
    mask_check = None
    if seg_dirs is not None and cfg.seg_reject_inconsistent:
        try:
            mask_check = reject_inconsistent_masks(*seg_dirs, sfm.dense_dir / "sparse", cfg)
        except Exception as e:  # noqa: BLE001
            log.warning("오분할 검사 실패 → 마스크 그대로 사용: %s", e)
    gs = foot = None
    if cfg.dense_method in ("foot", "fused") and seg_dirs is None:
        log.warning("분할 마스크가 없어 %s 경로를 건너뜁니다 (MVS만 사용).", cfg.dense_method)
    elif cfg.dense_method == "foot":
        foot = FootJob(sfm.dense_dir, seg_dirs[1], work, cfg)
    elif cfg.dense_method == "fused":
        gs = GsJob(sfm.dense_dir, seg_dirs[1], work, cfg)
    mvs_laps.lap("seg_undistort")

    log.info("=== [3/4] Dense: MVS%s ===", " 조밀 점군 ∥ 발 형상 정합 + 텍스처" if foot
             else (" ∥ 2DGS 합성" if gs else "") + " + 메쉬 + 텍스처")
    progress("mvs")
    mvs = Mvs(openmvs, sfm.dense_dir, work, cfg, sfm.depth_dir, seg_dirs, mvs_laps)
    spent = time.time() - t0
    if 0 < cfg.densify_late_sec < spent and cfg.densify_late_resolution < mvs.max_resolution:
        # 깊이맵 시간은 화소 수에 비례한다. 앞 단계가 길었던 영상만 해상도를 낮춰 전체 시간 제한을 지킨다
        log.info("깊이맵 시작까지 %.0f초 (기준 %.0f초 초과) → 깊이맵 긴 변 상한 %d → %d", spent, cfg.densify_late_sec,
                 mvs.max_resolution, cfg.densify_late_resolution)
        mvs.max_resolution = cfg.densify_late_resolution
    res, fusion = None, {}
    try:
        if foot:
            res, fusion = _foot_shape(mvs, foot)
        if res is None:
            shape_path, info = _finish_shape(mvs, mvs.mesh(), gs)
            fusion = {**info, **fusion}
    finally:
        for job in (gs, foot):
            if job:
                job.cancel()
    if res is not None:
        # 발 기준 좌표(Z-up)의 형상·텍스처 메쉬. 실루엣 검사는 SfM 좌표의 같은 메쉬로 한다
        shape_path, check_path = Path(res["shape"]), Path(res["world"])
        mesh_path = Path(res["textured"]) if res.get("textured") else shape_path
    else:
        check_path = shape_path
        mesh_path = mvs.texture(shape_path) if cfg.texture else shape_path

    silhouette = None
    if seg_dirs is not None:
        try:
            silhouette = silhouette_check(check_path, sfm.dense_dir / "sparse", seg_dirs[1])
            log.info("실루엣 검사 (메쉬 vs 마스크): %s", {k: v for k, v in (silhouette or {}).items() if k != "worst"})
        except Exception as e:  # noqa: BLE001
            log.warning("실루엣 검사 실패: %s", e)
        mvs_laps.lap("silhouette_check")

    timings["mvs"] = round(time.time() - t0 - sum(timings.values()), 1)
    log.info("=== [4/4] 내보내기 ===")
    progress("export")
    info = export_models(mesh_path, output_dir, name, cfg.formats, cfg.scale, cfg.place_on_ground,
                         shape_path=shape_path, color_source=None if res is not None else mvs.dir / "scene_dense.ply",
                         z_up=res is not None)

    timings["export"] = round(time.time() - t0 - sum(timings.values()), 1)
    quality = _quality(fusion) if cfg.dense_method == "foot" else None
    if quality and not quality["ok"]:
        log.warning("결과를 믿기 어렵습니다: %s", "; ".join(quality["issues"]))
    report = {
        "name": name,
        "input": str(src),
        "input_type": kind,
        "images_used": len(imgs),
        "images_registered": sfm.num_registered,
        "sparse_points": sfm.num_points,
        "up_aligned": sfm.aligned_up,
        "camera_candidates": sfm.candidates,
        "seg_masks": seg_raw is not None,
        "seg_stats": seg.stats if seg else None,
        "mask_check": mask_check,
        "silhouette": silhouette,
        "quality": quality,
        "color": color,
        "dense": {**fusion, "densify_max_resolution": mvs.max_resolution},
        "mesh": info,
        "units": "임의 단위 (SfM은 절대 스케일을 모름. --scale로 보정)" if cfg.scale == 1.0 else f"scale x{cfg.scale}",
        "workspace": str(work) if cfg.keep_workspace else None,
        "elapsed_sec": round(time.time() - t0, 1),
        "timings_sec": timings,
        "timings_detail_sec": {"sfm": sfm_laps.as_dict(), "mvs": mvs_laps.as_dict()},
        "config": cfg.to_dict(),
    }
    (output_dir / f"{name}_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not cfg.keep_workspace:
        shutil.rmtree(work, ignore_errors=True)
    log.info("단계별 시간: %s", report["timings_detail_sec"])
    log.info("완료 (%.1f분): %s", report["elapsed_sec"] / 60, ", ".join(info["files"].values()))
    return report
