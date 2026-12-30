"""사진 입력의 카메라 복원: 대응점 후보마다 카메라를 복원하고, 물체 마스크와 가장 잘 맞는 해를 고른다.

후보는 SIFT 복원(sfm.py가 평소대로 만든 것)과 학습 매칭 워커(match_worker.py)의 대응점 후보들이다.
앱 촬영 15건에서 후보 하나만 쓰면 어느 후보든 4~5건에서 카메라 일부가 엉뚱한 곳에 놓였지만, 잘못 놓인 건이 후보마다 달라서
마스크와 맞는 정도로 고르면 15건 모두 쓸 수 있는 해가 나왔다. 영상 입력은 이 경로를 타지 않는다.
"""
from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig
from .segment import gpu_python
from .sfm import _best_model, camera_focus, read_cameras, read_images
from .tools import Laps, ToolError, disable_power_throttling, fresh_dir, run

log = logging.getLogger(__name__)

WORKER = Path(__file__).with_name("match_worker.py")
SIDE = 1280            # 특징을 뽑는 해상도 (긴 변)
K_FOOT, K_BACK = 3000, 1500   # 사진당 특징 수: 마스크 안 / 밖
K_PHOTOS = 40          # 사진이 이보다 많으면 특징 수를 (이 값 / 사진 수)로 줄인다. 55장에서 12초가 줄고 후보의 점수는 같았다
DRAWS_FEW, DRAWS_MANY = 3, 2   # 후보마다 복원해 보는 횟수: 사진이 K_PHOTOS 이하일 때 / 그보다 많을 때 (_reconstruct)
MIN_MATCHES = 15       # 쌍의 대응점이 이보다 적으면 버린다 (COLMAP 기본과 같다)
HULL_GRID = 64         # 마스크 일치도를 재는 격자 (한 변의 칸 수)
HULL_HALF = 0.6        # 격자의 반 폭: 카메라-초점 거리의 이 비율
HULL_SIZE = 160        # 마스크를 이 해상도(긴 변)로 줄여 비교한다
HULL_AGREE = 0.85      # 격자점을 본 사진 중 이 비율 이상에서 마스크 안이면 hull
VIEW_OK = 0.5          # hull 투영과 마스크의 IoU가 이 이상이면 '맞는 사진'
SIFT_MARGIN = 0.8      # 학습 매칭 해의 맞는 사진 수가 SIFT 해의 이 비율에 못 미칠 때만 SIFT 해를 쓴다
# 기하 검증의 RANSAC 시행 상한 (COLMAP 기본 10000). 모든 쌍을 맞추면 겹치지 않는 쌍에서도 대응점이 조금씩 나와 상한까지 돈다.
# 1000으로 줄여도 복원 결과는 같았다. 워터마크 검사(기본 켬)는 끄지 말 것: 화면 가장자리에 고정된 대응점(촬영자의 손·몸처럼
# 카메라와 함께 움직이는 것)으로 이어진 쌍을 버려 주며, 끄면 47장 중 8장이 엉뚱한 곳에 놓인 촬영이 있었다
VERIFY_ARGS = ["--TwoViewGeometry.max_num_trials", "1000"]
PAIR_ID_BASE = 2147483647   # COLMAP의 pair_id = 작은 image_id × 이 값 + 큰 image_id


def _feature_database(sift_db: Path, db: Path, keypoints: Path) -> dict[int, int]:
    """SIFT 데이터베이스를 복사해 특징을 워커의 것으로 바꾼다. {워커의 사진 번호: image_id}

    카메라·사진 목록은 COLMAP이 만든 그대로 쓰고 특징 표만 바꾼다. 글 파일로 써서 feature_importer·matches_importer에
    읽히면 둘 다 한 스레드로 돌아 55장에서 20초가 든다 (여기서 직접 쓰고 geometric_verifier로 검증하면 2초)."""
    shutil.copy2(sift_db, db)
    data = np.load(keypoints)
    names, count, xy = data["names"], data["count"], data["xy"]
    con = sqlite3.connect(db)
    try:
        image_id = {name: i for i, name in con.execute("SELECT image_id, name FROM images")}
        for table in ("two_view_geometries", "matches", "descriptors", "keypoints"):
            con.execute(f"DELETE FROM {table}")
        ids, start = {}, 0
        for k, (name, n) in enumerate(zip(names, count)):
            rows = np.zeros((n, 6), np.float32)       # 위치 + 모양(단위 행렬): feature_importer가 쓰는 것과 같다
            rows[:, :2] = xy[start:start + n]
            rows[:, 2] = rows[:, 5] = 1
            start += n
            if str(name) in image_id:
                ids[k] = image_id[str(name)]
                con.execute("INSERT INTO keypoints VALUES (?, ?, 6, ?)", (ids[k], int(n), rows.tobytes()))
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()
    return ids


def _add_matches(db: Path, matches: Path, ids: dict[int, int]) -> None:
    """워커의 대응점 후보를 데이터베이스에 넣는다 (검증 전)."""
    data = np.load(matches)
    pair, count, idx = data["pair"], data["count"], data["idx"]
    con = sqlite3.connect(db)
    try:
        start = 0
        for (i, j), n in zip(pair, count):
            m = idx[start:start + n]
            start += n
            a, b = ids.get(int(i)), ids.get(int(j))
            if a is None or b is None:
                continue
            if a > b:
                a, b, m = b, a, m[:, ::-1]
            con.execute("INSERT INTO matches VALUES (?, ?, 2, ?)",
                        (a * PAIR_ID_BASE + b, int(n), np.ascontiguousarray(m, np.uint32).tobytes()))
        con.commit()
    finally:
        con.close()


def mask_consistency(model: Path, masks_dir: Path) -> dict | None:
    """카메라 해가 물체 마스크와 맞는 정도. 카메라들이 한 대상을 향하지 않으면 None.

    마스크로 깎은 hull을 각 사진에 다시 투영해 마스크와 겹치는 비율(IoU)을 잰다. 카메라가 옳으면 모든 사진의 마스크가
    한 덩어리를 가리키고, 어긋난 카메라가 섞이면 hull이 깎여 나가 IoU가 떨어진다. 마스크에는 다리·사람도 들어오므로
    값 자체보다 같은 촬영의 해끼리 견주는 데 쓴다. 왜곡은 무시한다 (이 해상도에서 1화소 안팎)."""
    focus = camera_focus(model / "images.bin")
    if focus is None:
        return None
    center, dist = focus
    cams = read_cameras(model / "cameras.bin")
    g = np.linspace(-HULL_HALF * dist, HULL_HALF * dist, HULL_GRID, dtype=np.float32)
    grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + center.astype(np.float32)
    inside, seen, views = np.zeros(len(grid), np.float32), np.zeros(len(grid), np.float32), []
    for name, r, t, cam_id in read_images(model / "images.bin"):
        p = masks_dir / f"{name}.png"
        mask = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE) if p.is_file() else None
        if mask is None or (mask > 127).mean() < 0.005:
            continue
        w, h, fx, fy, cx, cy = cams[cam_id]
        s = HULL_SIZE / max(w, h)
        ws, hs = round(w * s), round(h * s)
        mask = cv2.resize(mask, (ws, hs), interpolation=cv2.INTER_AREA) > 100
        x = grid @ r.T.astype(np.float32) + t.astype(np.float32)
        z = np.maximum(x[:, 2], 1e-6)
        u = np.floor((x[:, 0] / z * fx + cx) * s).astype(np.int64)
        v = np.floor((x[:, 1] / z * fy + cy) * s).astype(np.int64)
        ok = (x[:, 2] > 1e-6) & (u >= 0) & (u < ws) & (v >= 0) & (v < hs)
        pix = v[ok] * ws + u[ok]
        inside[ok] += mask.ravel()[pix]
        seen += ok
        views.append((mask, ok, pix))
    if not views:
        return None
    hull = (seen >= 0.5 * len(views)) & (inside >= HULL_AGREE * seen)
    kernel, ious = np.ones((5, 5), np.uint8), []
    for mask, ok, pix in views:
        shown = np.zeros(mask.size, np.uint8)      # 격자가 덮는 화면 영역: 그 안에서만 비교한다
        shown[pix] = 1
        proj = np.zeros(mask.size, np.uint8)
        proj[pix[hull[ok]]] = 1
        shown = cv2.dilate(shown.reshape(mask.shape), kernel) > 0
        proj = (cv2.dilate(proj.reshape(mask.shape), kernel) > 0) & shown
        union = (proj | (mask & shown)).sum()
        ious.append((proj & mask).sum() / union if union else 0.0)
    return {"views": len(views), "views_ok": int((np.array(ious) >= VIEW_OK).sum()),
            "iou_median": round(float(np.median(ious)), 3)}


def _consistency(model: Path, masks_dir: Path) -> dict:
    return mask_consistency(model, masks_dir) or {"views": 0, "views_ok": 0, "iou_median": 0.0}


def pick(cands: list[dict]) -> dict | None:
    """마스크와 맞는 사진이 가장 많은 해.

    학습 매칭 해는 발 위 대응점이 많아 카메라가 더 정확하다 (같은 촬영에서 조밀 점이 더 많이 남는다).
    그래서 SIFT 해는 학습 매칭 해가 뚜렷이 덜 맞을 때만 고른다."""
    def key(c):
        return c["views_ok"], c["iou_median"]
    sift = next((c for c in cands if c["name"] == "sift"), None)
    learned = [c for c in cands if c["name"] != "sift"]
    best = max(learned, key=key) if learned else None
    if sift is not None and (best is None or best["views_ok"] == 0 or best["views_ok"] < SIFT_MARGIN * sift["views_ok"]):
        return sift
    return best


class PhotoMatchJob:
    """학습 매칭 워커 프로세스 (SIFT 복원과 병렬) + 후보 복원·선택."""

    def __init__(self, images_dir: Path, out_dir: Path, cfg: PipelineConfig, log_file: Path):
        self.images_dir, self.cfg, self.log_file = images_dir, cfg, log_file
        self.out_dir = fresh_dir(out_dir)
        self.info: dict | None = None
        self.t0 = time.time()
        job = {"images_dir": str(images_dir), "out_dir": str(self.out_dir), "seg_model": cfg.seg_model,
               "seg_size": cfg.seg_size, "side": SIDE, "k_foot": K_FOOT, "k_back": K_BACK, "k_photos": K_PHOTOS,
               "min_matches": MIN_MATCHES}
        job_file = self.out_dir / "job.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        python = gpu_python(cfg)
        self.log_fh = open(log_file, "w", encoding="utf-8")
        try:
            self.proc = subprocess.Popen([python, str(WORKER), str(job_file)], stdout=self.log_fh, stderr=subprocess.STDOUT)
        except OSError as e:
            log.warning("학습 매칭 워커 실행 실패 (%s): %s → SIFT 복원만 사용", python, e)
            self.proc = None
            return
        disable_power_throttling(self.proc)
        log.info("학습 매칭 시작 (마스크 + DISK + LightGlue, 백그라운드): %s", python)

    def _wait(self) -> dict | None:
        if self.proc is None:
            return None
        code = self.proc.wait()
        self.log_fh.close()
        if code != 0:
            log.warning("학습 매칭 실패 (종료 코드 %d) → SIFT 복원만 사용. 로그: %s", code, self.log_file)
            return None
        return json.loads((self.out_dir / "match_stats.json").read_text(encoding="utf-8"))

    def _reconstruct(self, colmap: Path, sift_db: Path, names: list[str], draws: int) -> list[dict]:
        """대응점 후보마다 검증 + 전역 복원 + 마스크 일치도 (모두 병렬). draws > 1이면 난수 시드를 바꿔 여러 번.

        사진 간격이 넓은 세트는 같은 대응점으로도 검증(RANSAC)과 전역 복원의 답이 실행마다 달라진다: 32·34장으로 두 바퀴를
        돈 촬영에서 마스크와 맞는 사진 수가 0~24장으로 흔들렸고, 47장 촬영에서도 all 후보가 6번 중 3번 0장이었다.
        복원 한 번이 5~15초이므로 여러 번 해서 고른다 (55장에서 2번이 1번보다 3초, 3번은 10초 더 걸린다)."""
        base = self.out_dir
        db0 = base / "database.db"
        ids = _feature_database(sift_db, db0, base / "keypoints.npz")

        def one(job: tuple[str, int]) -> dict | None:
            name, draw = job
            d = fresh_dir(base / f"{name}_{draw}")
            db, logf = d / "database.db", d / "colmap.log"
            seed = ["--default_random_seed", str(draw)]
            shutil.copy2(db0, db)
            _add_matches(db, base / f"matches_{name}.npz", ids)
            try:
                run([colmap, "geometric_verifier", "--database_path", db, *VERIFY_ARGS, *seed],
                    cwd=d, log_file=logf, env_path=colmap.parent)
                run([colmap, "global_mapper", "--database_path", db, "--image_path", self.images_dir,
                     "--output_path", fresh_dir(d / "sparse"), *seed], cwd=d, log_file=logf, env_path=colmap.parent)
                model, n = _best_model(d / "sparse")
            except ToolError as e:
                log.warning("학습 매칭 후보 %s(%d) 복원 실패: %s", name, draw, str(e).splitlines()[0])
                return None
            return {"name": name, "draw": draw, "model": model, "registered": n, **_consistency(model, base / "masks")}

        jobs = [(name, k) for name in names for k in range(draws)]
        with ThreadPoolExecutor(len(jobs)) as pool:
            return [c for c in pool.map(one, jobs) if c is not None]

    def choose(self, colmap: Path, sift_db: Path, sift_model: Path | None, sift_registered: int,
               laps: Laps) -> tuple[Path | None, int]:
        """SIFT 해와 학습 매칭 해 중 하나를 고른다. 워커가 실패하면 SIFT 해 그대로.

        sift_db: SIFT 복원의 데이터베이스. 카메라(초기 초점거리 포함)와 사진 목록을 여기서 가져온다."""
        stats = self._wait()
        laps.lap("match_wait")
        if stats is None:
            return sift_model, sift_registered
        cands = []
        if sift_model is not None:
            cands.append({"name": "sift", "model": sift_model, "registered": sift_registered,
                          **_consistency(sift_model, self.out_dir / "masks")})
        try:
            cands += self._reconstruct(colmap, sift_db, list(stats["candidates"]),
                                       DRAWS_FEW if stats["images"] <= K_PHOTOS else DRAWS_MANY)
        except (OSError, sqlite3.Error, ValueError, KeyError) as e:
            log.warning("학습 매칭 대응점을 COLMAP 데이터베이스에 넣지 못함 → SIFT 복원만 사용: %s", e)
        laps.lap("match_map")
        best = pick(cands)
        self.info = {"chosen": best["name"] if best else None, "worker": stats,
                     "candidates": [{k: v for k, v in c.items() if k != "model"} for c in cands]}
        log.info("카메라 해 후보 (등록 / 마스크와 맞는 사진 / IoU 중앙): %s → %s",
                 ", ".join(f"{c['name']} {c['registered']}/{c['views_ok']}/{c['iou_median']:.2f}" for c in cands),
                 best["name"] if best else "없음")
        laps.lap("match_pick")
        return (best["model"], best["registered"]) if best else (None, 0)

    def cancel(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.log_fh.close()
