"""2DGS 워커 실행 + 마감.

2DGS 워커를 MVS와 병렬로 학습시키고, MVS 메쉬가 나오면 워커에 알려 2DGS 깊이를 MVS에 고정한
메쉬를 받는다 (gs/mesh.py). 워커는 이어서 발 템플릿을 그 표면에 맞춰 닫힌 발 메쉬를 만들고 (template.py),
학습 법선으로 굴곡을 바로잡는다 (normals.py).
템플릿을 쓰지 않거나 정합이 실패하면 여기서 열린 메쉬의 구멍을 원판 패치로 닫고 평활한다 (fuse).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

import trimesh

from .config import PipelineConfig
from .segment import gpu_python
from .sfm import camera_focus
from .surface import close_holes
from .tools import PROJECT_ROOT, disable_power_throttling, fresh_dir

log = logging.getLogger(__name__)

FINISH_SMOOTH = 30  # 마감 Taubin 평활 횟수 (수축 없이 MVS 잔 요철 완화)
MVS_SIGNAL = "mvs_mesh.txt"  # 워커(gs/__main__.py)와 약속한 파일명
DEFAULT_TEMPLATE = Path(__file__).parent / "assets" / "foot_template.ply"  # template.py와 같은 경로 (메인은 torch 없이 돈다)


def template_path(cfg: PipelineConfig) -> str:
    """워커에 넘길 템플릿 경로. 끔("none")이거나 파일이 없으면 빈 문자열."""
    if cfg.template == "none":
        return ""
    path = DEFAULT_TEMPLATE if cfg.template == "foot" else Path(cfg.template)
    if not path.is_file():
        log.warning("템플릿 파일이 없어 템플릿 정합을 건너뜁니다: %s", path)
        return ""
    return str(path)


class GsJob:
    """2DGS 워커 프로세스 (MVS와 병렬)."""

    def __init__(self, dense_dir: Path, mask_dir: Path, work: Path, cfg: PipelineConfig):
        self.out = fresh_dir(work / "gs")
        self.cfg = cfg
        self.t0 = time.time()
        self.proc = None
        self.hull_check = None
        res = camera_focus(dense_dir / "sparse" / "images.bin")
        if res is None:
            log.warning("카메라들이 한 대상을 향하지 않아 2DGS를 건너뜁니다.")
            return
        focus, dist = res
        job = {"dense_dir": str(dense_dir), "mask_dir": str(mask_dir), "out_dir": str(self.out),
               "center": focus.tolist(), "radius": cfg.crop_radius_factor * dist,
               "iters": cfg.gs_iters, "max_views": cfg.gs_max_views, "image_size": cfg.gs_image_size,
               "tsdf_res": cfg.gs_tsdf_res, "template": template_path(cfg),
               "normals": "" if cfg.normal_model == "none" else cfg.normal_model}
        job_file = self.out / "job.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        self.log_fh = open(self.out / "gs.log", "w", encoding="utf-8")
        python = gpu_python(cfg)
        # torch의 CUDA 확장 JIT 컴파일(ninja)이 python과 같은 env의 bin/에 있으므로 PATH에 추가.
        env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT),
               "PATH": f"{Path(python).parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        try:
            self.proc = subprocess.Popen([python, "-m", "photogrammetry.gs", str(job_file)],
                                         cwd=PROJECT_ROOT, env=env, stdout=self.log_fh, stderr=subprocess.STDOUT)
            disable_power_throttling(self.proc)
            log.info("2DGS 시작 (백그라운드, MVS와 병렬)")
        except OSError as e:
            log.warning("2DGS 워커 실행 실패: %s", e)
            self.log_fh.close()

    def provide_mvs(self, mesh: Path | None) -> None:
        """워커에 MVS 메쉬 경로를 알린다 (None = MVS 없음). 워커는 이 신호를 받은 뒤 메쉬를 추출한다."""
        tmp = self.out / (MVS_SIGNAL + ".tmp")
        tmp.write_text(str(mesh) if mesh else "", encoding="utf-8")
        os.replace(tmp, self.out / MVS_SIGNAL)  # 워커가 쓰다 만 파일을 읽지 않도록 원자적 교체

    def wait(self) -> dict | None:
        """result.json 내용. 실패·시간 초과 시 None."""
        if self.proc is None:
            return None
        t = time.time()
        remain = max(1.0, self.cfg.gs_timeout_sec - (t - self.t0))
        try:
            code = self.proc.wait(timeout=remain)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            log.warning("2DGS 시간 초과 (%.0f초) → MVS 메쉬 사용", self.cfg.gs_timeout_sec)
            return None
        finally:
            self.log_fh.close()
        res_file = self.out / "result.json"
        if code != 0 or not res_file.is_file():
            log.warning("2DGS 실패 (종료 코드 %d) → MVS 메쉬 사용. 로그: %s", code, self.out / "gs.log")
            return None
        res = json.loads(res_file.read_text(encoding="utf-8"))
        self.hull_check = res.get("hull_check")
        if res.get("rejected"):
            log.warning("hull이 마스크와 어긋남 (%s) → MVS 메쉬 사용", res.get("hull_check"))
            return None
        log.info("2DGS 완료 (총 %.1f초, MVS 이후 대기 %.1f초)", time.time() - self.t0, time.time() - t)
        return res

    def cancel(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()


def fuse(gs_mesh: Path, dst: Path) -> tuple[Path, dict]:
    """MVS에 고정된 2DGS 관측 표면(열린 메쉬)의 구멍을 닫고 평활한다."""
    t0 = time.time()
    out, patch = close_holes(trimesh.load(gs_mesh, process=False, force="mesh"))
    trimesh.smoothing.filter_taubin(out, iterations=FINISH_SMOOTH)
    out.export(dst)
    stats = {"observed": round(float(1 - patch.mean()), 3), "faces": int(len(out.faces)),
             "watertight": bool(out.is_watertight), "sec": round(time.time() - t0, 1)}
    log.info("합성: 관측 표면 %.0f%%, 구멍 패치 %.0f%% (%d faces, %.1fs)", 100 * stats["observed"],
             100 * (1 - stats["observed"]), stats["faces"], stats["sec"])
    return dst, stats
