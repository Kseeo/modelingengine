"""2DGS 워커: python -m photogrammetry.gs <job.json>

job: dense_dir, mask_dir, out_dir, center, radius, iters, max_views, image_size, tsdf_res, template, normals
학습은 MVS와 병렬로 돌고, 메쉬 추출은 메인 프로세스가 out_dir/mvs_mesh.txt에 MVS 메쉬 경로를
적어 줄 때까지 기다린다 (2DGS 깊이를 MVS에 고정하기 위해).
결과: out_dir/result.json (shape, fitted, template, normals, mvs_override, timings_sec, vram_mb, ...)
      shape = 관측된 표면만 담은 열린 메쉬 mesh.ply (구멍은 fuse.py가 닫는다). hull.ply는 진단용.
      fitted = 발 템플릿을 shape·MVS에 맞춘 닫힌 메쉬 fitted.ply (template.py). 발로 보이지 않으면 없음.
               학습 법선이 있으면 굴곡을 법선에 맞춘 뒤의 메쉬다 (normals.py, 그 전 메쉬는 진단용 fitted_raw.ply).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh

from . import hull as hull_mod
from . import mesh as mesh_mod
from . import priors
from .. import normals as normals_mod
from .. import template as template_mod
from .scene import Views, load_views
from .train import TrainConfig, init_splats, train

log = logging.getLogger("photogrammetry.gs")

HULL_RES = 160
HULL_RATIO = 0.8          # 화면 안 뷰 중 마스크 안 비율 (오분할 뷰에 강건)
HULL_MIN_VIEWS = 5
HULL_OFF_VIEW = 0.3       # hull 투영 중 마스크 밖 비율이 이보다 크면 어긋난 뷰
HULL_OFF_MAX = 0.3        # 어긋난 뷰 비율 상한 (넘으면 포즈·마스크 불신 → MVS만 사용).
                          # hull은 초기화·학습 마스크에만 쓰이고 최종 형상을 채우지 않으므로 느슨하게 둔다
HULL_BAD_RECALL = 0.3     # 마스크를 hull이 이보다 적게 덮으면 포즈 오류 뷰 → 제외
INIT_POINTS = 100_000
TSDF_RES = 256
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
MVS_SIGNAL = "mvs_mesh.txt"   # 메인 프로세스가 MVS 메쉬 경로를 적는 파일 (빈 내용 = MVS 없음)
MVS_WAIT_SEC = 600.0          # 이보다 오래 신호가 없으면 2DGS 깊이만으로 메쉬 추출


def wait_for_mvs(out: Path) -> Path | None:
    """메인 프로세스가 알려 준 MVS 메쉬 경로. 없거나 시간 초과면 None."""
    signal = out / MVS_SIGNAL
    t0 = time.time()
    while not signal.is_file():
        if time.time() - t0 > MVS_WAIT_SEC:
            return None
        time.sleep(0.2)
    text = signal.read_text(encoding="utf-8").strip()
    return Path(text) if text and Path(text).is_file() else None


def _subset(views: Views, keep: np.ndarray) -> Views:
    k = torch.from_numpy(np.nonzero(keep)[0]).to(views.images.device)
    return Views([views.names[i] for i in k.tolist()], views.images[k], views.masks[k], views.Ks[k],
                 views.viewmats[k], views.width, views.height)


class StageLog:
    """단계별 시간·최대 VRAM."""

    def __init__(self):
        self.timings, self.vram = {}, {}

    def __call__(self, name: str):
        stage = self

        class _Ctx:
            def __enter__(self):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                self.t = time.time()
                log.info("[2DGS] %s", name)

            def __exit__(self, *exc):
                torch.cuda.synchronize()
                stage.timings[name] = round(time.time() - self.t, 1)
                stage.vram[name] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        return _Ctx()


def run(job: dict) -> dict:
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dense_dir, mask_dir = Path(job["dense_dir"]), Path(job["mask_dir"])
    center, radius = np.asarray(job["center"], float), float(job["radius"])
    st = StageLog()
    t0 = time.time()

    with st("load"):
        views = load_views(dense_dir, mask_dir, job["max_views"], job["image_size"])
    log.info("학습 뷰 %d장 (%dx%d)", len(views), views.width, views.height)

    with st("hull"):
        hull = hull_mod.carve(views, center, radius, HULL_RES, HULL_RATIO, HULL_MIN_VIEWS)
        bad = hull_mod.mask_recall(views, hull) < HULL_BAD_RECALL
        if bad.any() and (~bad).sum() >= 10:
            log.info("포즈 오류 뷰 %d장 제외 후 hull 재계산: %s", bad.sum(), [n for n, b in zip(views.names, bad) if b])
            views = _subset(views, ~bad)
            hull = hull_mod.carve(views, center, radius, HULL_RES, HULL_RATIO, HULL_MIN_VIEWS)
        pts, nrm = hull_mod.surface_samples(hull, INIT_POINTS)
        splats = init_splats(pts, nrm, hull.voxel * 0.7, views)
        hull_depth, hull_alpha = mesh_mod.render_depths(splats, views)
        hull_cover = hull_alpha > 0.5
        # 오분할(사람·의자) 영역은 hull 투영 밖 → 학습 마스크에서 제외
        near_hull = F.max_pool2d(hull_cover.float()[:, None], 11, 1, 5)[:, 0] > 0.5
        train_masks = views.masks * near_hull
        near_mask = F.max_pool2d(views.masks[:, None], 11, 1, 5)[:, 0] > 0.5
        off = ((hull_cover & ~near_mask).sum((1, 2)) / hull_cover.sum((1, 2)).clamp(min=1)).cpu().numpy()
    hull.mesh.export(out / "hull.ply")  # 진단용
    hull_check = {"off_views": round(float((off > HULL_OFF_VIEW).mean()), 3),
                  "off_median": round(float(np.median(off)), 3), "off_max": round(float(off.max()), 3)}
    log.info("hull-마스크 불일치: 어긋난 뷰 %.0f%% (중앙값 %.2f, 최대 %.2f)",
             100 * hull_check["off_views"], hull_check["off_median"], hull_check["off_max"])
    if hull_check["off_views"] > HULL_OFF_MAX:
        res = {"rejected": "hull", "hull_check": hull_check, "timings_sec": st.timings,
               "total_sec": round(time.time() - t0, 1)}
        (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        log.warning("hull이 마스크와 크게 어긋나 2DGS를 중단합니다.")
        return res

    with st("priors"):
        normal_prior, prior_valid, prior_stats = priors.estimate(
            views, hull_depth, hull_cover & (views.masks > 0.5), DEPTH_MODEL)

    with st("train"):
        stats = train(splats, views, train_masks, radius, TrainConfig(iters=job["iters"]),
                      normal_prior, prior_valid)

    with st("render"):
        # 렌더는 학습 불필요 → 등록 뷰 전부로 융합 (학습 뷰에서 빠진 영역 보완)
        del views
        torch.cuda.empty_cache()
        views = load_views(dense_dir, mask_dir, 0, job["image_size"])
        good = hull_mod.mask_recall(views, hull) >= HULL_BAD_RECALL
        if (~good).any() and good.sum() >= 10:
            views = _subset(views, good)
        depths, alphas = mesh_mod.render_depths(splats, views)
        valid = (alphas > 0.5) & (F.max_pool2d(views.masks[:, None], 5, 1, 2)[:, 0] > 0.5)
    nrm = None
    if job.get("template") and job.get("normals"):
        with st("normals"):  # 메쉬가 필요 없는 추론이라 MVS를 기다리는 동안 돌린다 (대개 유휴 구간)
            try:
                nrm = normals_mod.predict(views, job["normals"])
            except Exception as e:  # noqa: BLE001  (패키지·가중치가 없어도 템플릿 결과는 낸다)
                log.warning("법선 예측 실패 → 법선 결합 생략: %s", e)
    with st("mvs_wait"):
        mvs_mesh = wait_for_mvs(out)
    override = None
    with st("mesh"):
        if mvs_mesh is None:
            log.warning("MVS 메쉬를 받지 못해 2DGS 깊이만으로 메쉬를 만듭니다 (부풀 수 있음).")
        else:
            mvs_depth = mesh_mod.mesh_depths(trimesh.load(mvs_mesh, process=False, force="mesh"), views)
            depths, valid, override = mesh_mod.anchor_to_mvs(depths, valid, mvs_depth, mesh_mod.MVS_TOL * radius)
            log.info("MVS 고정: 겹친 픽셀의 %.0f%%에서 2DGS가 어긋나 MVS 깊이로 교체", 100 * override)
        shape = mesh_mod.tsdf_mesh(depths, valid, views, center, radius, job.get("tsdf_res", TSDF_RES))
        shape.export(out / "mesh.ply")
    log.info("메쉬: %d verts, %d faces (TSDF 뷰 %d장)", len(shape.vertices), len(shape.faces), len(views))

    fitted, mesh, tpl_info, nrm_info = None, None, None, None
    if job.get("template"):
        with st("template"):
            try:
                tpl = trimesh.load(job["template"], process=False, force="mesh")
                fine = trimesh.load(mvs_mesh, process=False, force="mesh") if mvs_mesh else None
                sil = template_mod.make_views(views.viewmats, views.Ks, views.masks)
                mesh, tpl_info = template_mod.fit(tpl, shape, fine, sil)
            except Exception as e:  # noqa: BLE001  (템플릿 실패는 치명적이지 않다 → 관측 표면으로 폴백)
                log.warning("템플릿 정합 실패 → 관측 표면 사용: %s", e, exc_info=True)
        log.info("템플릿 정합: %s", tpl_info)
    if mesh is not None and nrm is not None:
        with st("normal_refine"):
            try:
                mesh.export(out / "fitted_raw.ply")  # 진단용
                mesh, nrm_info = normals_mod.refine(mesh, nrm)
                nrm_info["predict_sec"] = nrm.sec
            except Exception as e:  # noqa: BLE001  (실패하면 템플릿 정합 결과 그대로)
                log.warning("법선 결합 실패 → 템플릿 정합 결과 사용: %s", e, exc_info=True)
        log.info("법선 결합: %s", nrm_info)
    if mesh is not None:
        fitted = out / "fitted.ply"
        mesh.export(fitted)

    res = {"shape": str(out / "mesh.ply"), "fitted": str(fitted) if fitted else None, "template": tpl_info,
           "normals": nrm_info,
           "views": len(views), "faces": len(shape.faces),
           "timings_sec": st.timings, "vram_mb": st.vram,
           "total_sec": round(time.time() - t0, 1), "train": stats, "priors": prior_stats,
           "hull_check": hull_check, "bad_pose_views": int(bad.sum()),
           "mvs_override": None if override is None else round(override, 3)}
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("2DGS 완료 %.1fs: %s", res["total_sec"], st.timings)
    return res


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        run(job)
    except FloatingPointError as e:
        log.error("학습 발산: %s", e)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
