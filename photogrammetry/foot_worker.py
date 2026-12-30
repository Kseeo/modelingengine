"""발 형상 워커: python -m photogrammetry.foot_worker <job.json>

job: dense_dir, mask_dir, out_dir, center, radius, image_size, normals, template, texture, atlas
MVS 깊이맵 추정과 병렬로 돈다. 그동안 visual hull·강체 정합·실루엣 정합과 학습 깊이 추론을 끝내 두고,
메인 프로세스가 out_dir/points.txt에 조밀 점군 경로를 적어 주면 점 근거로 다듬은 뒤 텍스처를 굽는다.
결과: out_dir/result.json
      shape    = 발 기준 좌표(발끝 +x, 위 +z, 발바닥 z = 0)의 닫힌 메쉬 foot.ply
      textured = 같은 메쉬 + 텍스처 foot.glb (texture를 껐거나 굽기에 실패하면 없음)
      world    = SfM 좌표의 같은 메쉬 foot_world.ply (실루엣 검사용)
      rejected = 발로 보이지 않아 중단한 이유 (이때 위 셋은 없다)
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

from . import bake as bake_mod
from . import footfit
from . import normals as normals_mod
from .gs.scene import load_views
from .plyio import read_vertex_ply

log = logging.getLogger("photogrammetry.foot")

POINTS_SIGNAL = "points.txt"   # 메인 프로세스가 조밀 점군 경로를 적는 파일 (빈 내용 = 점군 없음)
POINTS_WAIT_SEC = 3600.0       # 이보다 오래 신호가 없으면 점 없이 마감 (메인 프로세스가 죽은 경우)


def wait_for_points(out: Path) -> Path | None:
    """메인 프로세스가 알려 준 조밀 점군 경로. 없거나 시간 초과면 None."""
    signal = out / POINTS_SIGNAL
    t0 = time.time()
    while not signal.is_file():
        if time.time() - t0 > POINTS_WAIT_SEC:
            return None
        time.sleep(0.1)
    text = signal.read_text(encoding="utf-8").strip()
    return Path(text) if text and Path(text).is_file() else None


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """조밀 점군의 (위치, 법선). 법선이 없는 점군이면 None."""
    f = read_vertex_ply(path).fixed
    if not {"x", "y", "z", "nx", "ny", "nz"} <= set(f.dtype.names or ()):
        return None
    return (np.column_stack([f["x"], f["y"], f["z"]]).astype(np.float32),
            np.column_stack([f["nx"], f["ny"], f["nz"]]).astype(np.float32))


def run(job: dict) -> dict:
    out = Path(job["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lap: dict[str, float] = {}

    def tick(name: str, t: float) -> None:
        torch.cuda.synchronize()
        lap[name] = round(time.time() - t, 1)

    def done(res: dict) -> dict:
        res.update(timings_sec=lap, total_sec=round(time.time() - t0, 1),
                   vram_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
        (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        return res

    t = time.time()
    views = load_views(Path(job["dense_dir"]), Path(job["mask_dir"]), 0, job["image_size"])
    tpl = footfit.load_template(job.get("template") or None)
    tick("load", t)
    log.info("뷰 %d장 (%dx%d), 템플릿 %d faces", len(views), views.width, views.height, len(tpl.f))

    pred = None
    if job.get("normals"):
        t = time.time()
        try:
            pred = normals_mod.predict(views, job["normals"])
        except Exception as e:  # noqa: BLE001  (패키지·가중치가 없어도 실루엣·점만으로 결과는 낸다)
            log.warning("학습 깊이 추론 실패 → 가림 구분·법선 결합 생략: %s", e)
        tick("predict", t)

    t = time.time()
    fit = footfit.FootFit(views, np.asarray(job["center"], float), float(job["radius"]), tpl)
    ok = fit.prepare(pred)
    tick("prepare", t)
    log.info("실루엣 정합: %s %s", fit.info, fit.lap)
    if not ok:
        log.warning("발로 보이지 않아 중단합니다: %s", fit.info.get("reason"))
        return done({"rejected": fit.info.get("reason", "발로 보이지 않음"), "foot": fit.info})

    t = time.time()
    path = wait_for_points(out)
    tick("points_wait", t)
    t = time.time()
    if path is None:
        log.warning("조밀 점군을 받지 못해 실루엣%s만으로 마감합니다.", "·법선" if pred is not None else "")
    else:
        pts = read_points(path)
        if pts is None:
            log.warning("조밀 점군에 법선이 없어 점 근거를 쓰지 않습니다: %s", path)
        else:
            fit.add_points(*pts)
            log.info("점 근거: %s", fit.info.get("points"))
    mesh = fit.finish()
    tick("finish", t)
    log.info("형상: %s %s", fit.info, fit.lap)
    mesh.export(out / "foot.ply")
    trimesh.Trimesh(fit.world, fit.Fc, process=False).export(out / "foot_world.ply")

    textured, bake_info = None, None
    if job.get("texture", True):
        t = time.time()
        try:
            img, bake_info = bake_mod.bake(fit.world, fit.Fc, fit.uv, fit.cap, views, fit.L, int(job.get("atlas") or bake_mod.ATLAS))
            bake_mod.textured_mesh(np.asarray(mesh.vertices), fit.Fc, fit.uv, img).export(out / "foot.glb")
            textured = out / "foot.glb"
        except Exception as e:  # noqa: BLE001  (텍스처 없이 형상만이라도 낸다)
            log.warning("텍스처 굽기 실패 → 형상만 출력: %s", e, exc_info=True)
        tick("bake", t)
        log.info("텍스처: %s", bake_info)

    pose = fit.pose
    res = done({"shape": str(out / "foot.ply"), "textured": str(textured) if textured else None,
                "world": str(out / "foot_world.ply"), "views": len(views), "foot": fit.info, "bake": bake_info,
                "length": round(fit.L, 4),
                # 발 기준 좌표 q → SfM 좌표: (q + origin) * [-1, mirror, -mirror] @ R.T + t
                "pose": {"R": pose.R.tolist(), "t": pose.t.tolist(), "mirror": int(pose.mirror), "origin": fit.origin.tolist()}})
    log.info("발 형상 완료 %.1fs: %s", res["total_sec"], lap)
    return res


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
