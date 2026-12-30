"""발 분할 마스크: SfM과 병렬 생성 → 왜곡 보정 → 깊이맵 마스크·메쉬 다중 뷰 투표.

기본은 발 전용 분할(footseg_worker.py: 글자 프롬프트 검출 + SAM, SfM 포즈로 3D 합의)이고,
합의가 서지 않거나 실패하면 돌출 물체 분할(segment_worker.py: BiRefNet)로 폴백한다."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh

from .config import PipelineConfig
from .sfm import camera_focus, read_camera_models, read_images
from .tools import disable_power_throttling, fresh_dir

log = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("segment_worker.py")
FOOT_WORKER = Path(__file__).with_name("footseg_worker.py")
POSES_SIGNAL = "poses.json"   # 발 전용 워커와 약속한 파일명
MASK_OFF_VIEW = 0.3   # 합의 hull 투영 중 마스크 밖 비율이 이보다 크면 오분할 뷰
MASK_BAD_MAX = 0.4    # 오분할 뷰가 이 비율을 넘으면 마스크가 아니라 포즈·hull 문제로 보고 제거하지 않음


def _read_mask(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)


def _write_png(path: Path, img: np.ndarray) -> None:
    cv2.imencode(".png", img)[1].tofile(str(path))


def gpu_python(cfg: PipelineConfig) -> str:
    """torch(CUDA)가 있는 파이썬: 설정 → PG_GPU_PYTHON (구 PG_SEG_PYTHON) → 현재 파이썬."""
    return (cfg.gpu_python or os.environ.get("PG_GPU_PYTHON") or os.environ.get("PG_SEG_PYTHON")
            or sys.executable)


def _pose_job(model_dir: Path) -> dict | None:
    """발 전용 워커에 넘길 포즈: 원본(왜곡 보정 전) 이미지 기준 카메라 + 촬영 초점. 한 대상을 향하지 않으면 None."""
    focus = camera_focus(model_dir / "images.bin")
    if focus is None:
        return None
    cams = read_camera_models(model_dir / "cameras.bin")
    out = []
    for name, r, t, cam_id in read_images(model_dir / "images.bin"):
        model_id, w, h, p = cams[cam_id]
        if model_id in (0, 2, 3):      # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL: f, cx, cy, [k1, k2]
            fx, fy, cx, cy, dist = p[0], p[0], p[1], p[2], list(p[3:5])
        elif model_id in (1, 4):       # PINHOLE, OPENCV: fx, fy, cx, cy, [k1, k2, p1, p2]
            fx, fy, cx, cy, dist = p[0], p[1], p[2], p[3], list(p[4:8])
        else:                          # 그 밖의 모델은 왜곡 무시 (상자·투표에는 충분)
            fx, fy, cx, cy, dist = p[0], p[1], p[2], p[3], []
        out.append({"name": name, "R": r.tolist(), "t": t.tolist(), "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                    "w": int(w), "h": int(h), "dist": dist})
    return {"cameras": out, "center": focus[0].tolist(), "distance": focus[1]}


class SegmentJob:
    """분할 워커 프로세스 (SfM과 병렬).

    발 전용 분할(seg_method="foot")은 두 단계다: 워커가 포즈 없이 후보 상자·임베딩을 만들어 두고,
    SfM이 끝나면 provide_poses()로 받은 포즈로 3D 합의를 내 마스크를 쓴다."""

    def __init__(self, images_dir: Path, out_dir: Path, cfg: PipelineConfig, log_file: Path):
        self.images_dir, self.cfg, self.log_file = images_dir, cfg, log_file
        self.out_dir = fresh_dir(out_dir)
        self.t0 = time.time()
        self.stats = None
        self.foot = cfg.seg_method == "foot"
        self.proc = self._start(self.foot, "w")

    def _start(self, foot: bool, mode: str) -> subprocess.Popen | None:
        cfg = self.cfg
        python = gpu_python(cfg)
        if foot:
            cmd = [python, str(FOOT_WORKER), str(self.images_dir), str(self.out_dir), cfg.seg_detector, cfg.seg_sam]
        else:
            cmd = [python, str(WORKER), str(self.images_dir), str(self.out_dir), cfg.seg_model, str(cfg.seg_size),
                   str(cfg.seg_crop_pad), str(cfg.seg_crop_max_frac)]
        self.log_fh = open(self.log_file, mode, encoding="utf-8")
        try:
            proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT)
        except OSError as e:
            log.warning("분할 워커 실행 실패 (%s): %s", python, e)
            return None
        disable_power_throttling(proc)
        log.info("발 분할 시작 (%s, 백그라운드): %s", "발 검출 + SAM" if foot else "BiRefNet", python)
        return proc

    def provide_poses(self, model_dir: Path) -> None:
        """발 전용 워커에 SfM 포즈를 알린다 (왜곡 보정 전 모델). 카메라가 한 대상을 향하지 않으면 BiRefNet으로 바꾼다."""
        if not self.foot or self.proc is None:
            return
        job = _pose_job(model_dir)
        if job is None:
            log.warning("카메라들이 한 대상을 향하지 않아 발 전용 분할을 쓸 수 없습니다 → BiRefNet 분할")
            self._fallback()
            return
        tmp = self.out_dir / (POSES_SIGNAL + ".tmp")
        tmp.write_text(json.dumps(job), encoding="utf-8")
        os.replace(tmp, self.out_dir / POSES_SIGNAL)  # 워커가 쓰다 만 파일을 읽지 않도록 원자적 교체

    def _fallback(self) -> None:
        """발 전용 워커를 접고 BiRefNet 워커를 띄운다 (이후 wait()가 기다린다)."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.log_fh.close()
        self.foot = False
        self.out_dir = fresh_dir(self.out_dir)
        self.proc = self._start(False, "a")

    def wait(self) -> Path | None:
        """마스크 폴더. 실패 시 None."""
        if self.proc is None:
            return None
        t = time.time()
        code = self.proc.wait()
        self.log_fh.close()
        if code != 0 and self.foot:
            log.warning("발 전용 분할 실패 (종료 코드 %d: %s) → BiRefNet 분할로 다시 시도. 로그: %s", code,
                        "발 후보의 3D 합의 없음" if code == 3 else "오류", self.log_file)
            self._fallback()
            return self.wait()
        if code != 0:
            log.warning("발 분할 실패 (종료 코드 %d) → 원형 마스크 사용. 로그: %s", code, self.log_file)
            return None
        log.info("발 분할 완료 (총 %.1f초, SfM 이후 대기 %.1f초)", time.time() - self.t0, time.time() - t)
        try:
            self.stats = json.loads((self.out_dir / "seg_stats.json").read_text(encoding="utf-8"))
            self.stats["method"] = "foot" if self.foot else "salient"
            log.info("분할 통계: %s", self.stats)
        except (OSError, ValueError):
            self.stats = None
        return self.out_dir

    def cancel(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.log_fh.close()


def _undistort_map(src_cam, dst_cam):
    """원본(왜곡) → 왜곡 보정(PINHOLE) remap 테이블. 미지원 모델이면 None."""
    model_id, w0, h0, p = src_cam
    _, w, h, q = dst_cam
    if model_id == 0:
        k, d = (p[0], p[0], p[1], p[2]), [0, 0, 0, 0]
    elif model_id == 1:
        k, d = p[:4], [0, 0, 0, 0]
    elif model_id == 2:
        k, d = (p[0], p[0], p[1], p[2]), [p[3], 0, 0, 0]
    elif model_id == 3:
        k, d = (p[0], p[0], p[1], p[2]), [p[3], p[4], 0, 0]
    elif model_id == 4:
        k, d = p[:4], p[4:8]
    else:
        return None
    kk = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]])
    kn = np.array([[q[0], 0, q[2]], [0, q[1], q[3]], [0, 0, 1]])
    return cv2.initUndistortRectifyMap(kk, np.array(d, float), None, kn, (int(w), int(h)), cv2.CV_32FC1)


def undistort_masks(raw_dir: Path, model_dir: Path, dense_dir: Path, out_dir: Path,
                    cfg: PipelineConfig) -> tuple[Path, Path] | None:
    """(깊이맵용 넉넉한 마스크, 투표용 마스크) 폴더. 깊이맵용은 OpenMVS 이름 규칙(<stem>.mask.png)."""
    src_cams = read_camera_models(model_dir / "cameras.bin")
    src_img = {n: c for n, _, _, c in read_images(model_dir / "images.bin")}
    dst_cams = read_camera_models(dense_dir / "sparse" / "cameras.bin")
    loose_dir, vote_dir = fresh_dir(out_dir / "loose"), fresh_dir(out_dir / "vote")
    from concurrent.futures import ThreadPoolExecutor

    entries = read_images(dense_dir / "sparse" / "images.bin")
    maps = {}
    for name, _, _, cam_id in entries:
        key = (src_img.get(name), cam_id)
        if key not in maps:
            maps[key] = _undistort_map(src_cams[key[0]], dst_cams[cam_id]) if key[0] in src_cams else None

    def one(entry) -> float | None:
        name, _, _, cam_id = entry
        _, w, h, _ = dst_cams[cam_id]
        raw = _read_mask(raw_dir / f"{name}.png")
        m = maps[(src_img.get(name), cam_id)]
        if raw is None or m is None:
            # 마스크 없음: 깊이맵은 제한 없음, 투표에서는 제외
            _write_png(loose_dir / f"{Path(name).stem}.mask.png", np.full((int(h), int(w)), 255, np.uint8))
            return None
        prob = cv2.remap(raw, *m, cv2.INTER_LINEAR, borderValue=0)
        r = max(1, round(cfg.seg_dilate * max(w, h)))
        # 반경 r 원형 팽창 = 거리 변환 ≤ r (큰 타원 커널 dilate보다 ~10배 빠름)
        outside = np.where(prob >= 255 * cfg.seg_threshold, 0, 255).astype(np.uint8)
        loose = (cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r).astype(np.uint8) * 255
        _write_png(loose_dir / f"{Path(name).stem}.mask.png", loose)
        _write_png(vote_dir / f"{name}.png", (prob >= 128).astype(np.uint8) * 255)
        return loose.mean() / 255

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        coverage = [c for c in ex.map(one, entries) if c is not None]
    ok = len(coverage)
    if ok == 0:
        log.warning("분할 마스크를 왜곡 보정하지 못해 원형 마스크를 사용합니다.")
        return None
    log.info("분할 마스크 %d장 (깊이맵용 화면 평균 %.0f%% 영역)", ok, 100 * np.mean(coverage))
    return loose_dir, vote_dir


def carve_by_masks(src: Path, sparse_dir: Path, vote_dir: Path, cfg: PipelineConfig, dst: Path) -> Path:
    """다중 뷰 투표: 화면 안에 보이는 뷰 중 마스크 안 비율이 낮은 정점의 면 제거."""
    mesh = trimesh.load(src, process=False, force="mesh")
    v = np.asarray(mesh.vertices)
    cams = read_camera_models(sparse_dir / "cameras.bin")
    inside = np.zeros(len(v), np.int32)
    seen = np.zeros(len(v), np.int32)
    for name, r, t, cam_id in read_images(sparse_dir / "images.bin"):
        mask = _read_mask(vote_dir / f"{name}.png")
        if mask is None:
            continue
        _, w, h, (fx, fy, cx, cy) = cams[cam_id]
        # 경계 오차 허용
        mask = cv2.dilate(mask, np.ones((2 * cfg.seg_vote_margin + 1,) * 2, np.uint8))
        xc = v @ r.T + t
        z = xc[:, 2]
        front = z > 1e-9
        u = np.full(len(v), -1, np.int64)
        y = np.full(len(v), -1, np.int64)
        u[front] = np.floor(fx * xc[front, 0] / z[front] + cx).astype(np.int64)
        y[front] = np.floor(fy * xc[front, 1] / z[front] + cy).astype(np.int64)
        vis = front & (u >= 0) & (u < w) & (y >= 0) & (y < h)
        seen += vis
        inside[vis] += mask[y[vis], u[vis]] > 0
    ratio = inside / np.maximum(seen, 1)
    keep_v = (seen < cfg.seg_vote_min_views) | (ratio >= cfg.seg_vote_ratio)
    keep = keep_v[mesh.faces].all(axis=1)
    if keep.sum() < 0.05 * len(keep):
        log.warning("마스크 투표로 남는 면이 너무 적어 건너뜁니다 (%d / %d faces).", keep.sum(), len(keep))
        return src
    log.info("마스크 투표로 배경 제거: %d / %d faces 유지", keep.sum(), len(keep))
    mesh.update_faces(keep)
    mesh.remove_unreferenced_vertices()
    mesh.export(dst)
    return dst


def silhouette_check(mesh_path: Path, sparse_dir: Path, vote_dir: Path, size: int = 320,
                     samples: int = 300_000) -> dict | None:
    """최종 메쉬 실루엣 vs 분할 마스크 (뷰별 IoU). 실패 원인 진단용.

    - miss: 마스크 중 메쉬가 덮지 못한 비율 → 형상 누락(구멍·깎임) 또는 마스크가 다리까지 포함
    - extra: 메쉬 실루엣 중 마스크 밖 비율 → 배경 덩어리, 부풀림 또는 마스크 누락
    IoU가 특정 뷰에서만 낮으면 그 뷰의 포즈나 마스크 문제, 전체적으로 낮으면 형상 문제.
    """
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    if len(mesh.faces) == 0:
        return None
    # 겹치는 삼각형을 fillPoly로 한 번에 그리면 짝홀 규칙으로 구멍이 나므로 표면 샘플 점을 찍는다
    pts = np.vstack([mesh.vertices, trimesh.sample.sample_surface(mesh, samples)[0]])
    cams = read_camera_models(sparse_dir / "cameras.bin")
    kernel = np.ones((3, 3), np.uint8)
    rows = []
    for name, r, t, cam_id in read_images(sparse_dir / "images.bin"):
        mask = _read_mask(vote_dir / f"{name}.png")
        if mask is None:
            continue
        _, w, h, (fx, fy, cx, cy) = cams[cam_id]
        s = size / max(w, h)
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        xc = pts @ r.T + t
        front = xc[:, 2] > 1e-9
        xc = xc[front]
        u = np.floor((fx * xc[:, 0] / xc[:, 2] + cx) * s).astype(np.int64)
        v = np.floor((fy * xc[:, 1] / xc[:, 2] + cy) * s).astype(np.int64)
        ok = (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
        sil = np.zeros((sh, sw), np.uint8)
        sil[v[ok], u[ok]] = 1
        sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, kernel).astype(bool)
        m = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) >= 128
        inter, union = (sil & m).sum(), (sil | m).sum()
        if union == 0:
            continue
        rows.append((name, inter / union, (m & ~sil).sum() / max(m.sum(), 1),
                     (sil & ~m).sum() / max(sil.sum(), 1)))
    if not rows:
        return None
    iou = np.array([x[1] for x in rows])
    worst = sorted(rows, key=lambda x: x[1])[:5]
    return {
        "views": len(rows),
        "iou_median": round(float(np.median(iou)), 3),
        "iou_p10": round(float(np.percentile(iou, 10)), 3),
        "miss_median": round(float(np.median([x[2] for x in rows])), 3),
        "extra_median": round(float(np.median([x[3] for x in rows])), 3),
        "worst": [{"image": n, "iou": round(float(i), 3), "miss": round(float(a), 3), "extra": round(float(b), 3)}
                  for n, i, a, b in worst],
    }


def reject_inconsistent_masks(loose_dir: Path, vote_dir: Path, sparse_dir: Path, cfg: PipelineConfig,
                              res: int = 64, long_side: int = 160) -> dict | None:
    """다중 뷰 합의로 잘못된 마스크(빈 마스크·다른 물체)를 찾아 제거한다.

    투표식 visual hull을 만들고, hull 투영의 대부분이 마스크 밖인 뷰를 오분할로 본다.
    제거한 뷰는 투표·2DGS·텍스처에서 빠지고(투표 마스크 삭제) 깊이맵은 제한 없이 계산된다.
    오분할 뷰가 hull을 깎을 수 있으므로 제거 후 hull을 다시 만들어 한 번 더 판정한다.
    """
    from scipy import ndimage

    focus = camera_focus(sparse_dir / "images.bin")
    if focus is None:
        return None
    center, dist = focus
    radius = cfg.crop_radius_factor * dist
    cams = read_camera_models(sparse_dir / "cameras.bin")
    views = []
    for name, r, t, cam_id in read_images(sparse_dir / "images.bin"):
        mask = _read_mask(vote_dir / f"{name}.png")
        if mask is None:
            continue
        _, w, h, (fx, fy, cx, cy) = cams[cam_id]
        s = long_side / max(w, h)
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        m = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) >= 128
        k = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]])
        views.append((name, m, cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, k, r, t))
    if len(views) < 10:
        return None

    voxel = 2 * radius / res
    ax = np.arange(res) * voxel - radius + voxel / 2
    grid = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[np.linalg.norm(grid, axis=1) <= radius] + center
    # 뷰별 투영 픽셀 (화면 밖 = -1)
    proj = []
    for _, m, _, k, r, t in views:
        uvw = (grid @ r.T + t) @ k.T
        z = uvw[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.floor(uvw[:, 0] / z)
            v = np.floor(uvw[:, 1] / z)
        h, w = m.shape
        ok = (z > 1e-9) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        proj.append(np.where(ok, v * w + u, -1).astype(np.int64))

    def carve(active: np.ndarray) -> np.ndarray:
        inside = np.zeros(len(grid), np.int32)
        seen = np.zeros(len(grid), np.int32)
        for i in np.flatnonzero(active):
            p = proj[i]
            vis = p >= 0
            seen += vis
            inside[vis] += views[i][2].ravel()[p[vis]]
        occ = (seen >= cfg.seg_vote_min_views) & (inside >= cfg.seg_vote_ratio * seen)
        if not occ.any():
            return occ
        # 가장 큰 연결 성분만 (흩어진 잡음 복셀 제외)
        idx = np.round((grid - center + radius - voxel / 2) / voxel).astype(int)
        vol = np.zeros((res,) * 3, bool)
        vol[tuple(idx[occ].T)] = True
        labels, n = ndimage.label(vol)
        main = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
        return main[tuple(idx.T)]

    def off_ratio(occ: np.ndarray) -> np.ndarray:
        out = np.zeros(len(views))
        for i, (_, m, md, _, _, _) in enumerate(views):
            p = proj[i][occ]
            p = p[p >= 0]
            if len(p) == 0:
                continue
            sil = np.zeros(m.size, bool)
            sil[p] = True
            out[i] = (sil & ~md.ravel()).sum() / sil.sum()
        return out

    occ = carve(np.ones(len(views), bool))
    if not occ.any():
        log.warning("마스크 합의 hull이 비어 오분할 검사를 건너뜁니다.")
        return None
    bad = off_ratio(occ) > MASK_OFF_VIEW
    if bad.mean() > MASK_BAD_MAX:
        log.warning("마스크 대부분(%.0f%%)이 hull과 어긋나 오분할 검사를 건너뜁니다 (포즈 문제 가능).",
                    100 * bad.mean())
        return {"checked": len(views), "rejected": 0, "skipped": True}
    if bad.any():
        # 오분할 뷰를 빼고 다시 만든 hull로 판정해 억울하게 걸린 뷰만 되살린다.
        # 새로 걸러내지는 않는다: 뷰를 빼면 hull이 커져서(덜 깎임) 유일한 각도(발바닥 쪽)의
        # 정상 마스크가 어긋나 보이기 때문.
        occ2 = carve(~bad)
        if occ2.any():
            bad &= off_ratio(occ2) > MASK_OFF_VIEW
    names = [views[i][0] for i in np.flatnonzero(bad)]
    for name in names:
        (vote_dir / f"{name}.png").unlink(missing_ok=True)
        h, w = _read_mask(loose_dir / f"{Path(name).stem}.mask.png").shape
        _write_png(loose_dir / f"{Path(name).stem}.mask.png", np.full((h, w), 255, np.uint8))
    if names:
        log.info("오분할 마스크 %d / %d장 제거 (다중 뷰 불일치): %s", len(names), len(views), names)
    return {"checked": len(views), "rejected": len(names), "images": names}
