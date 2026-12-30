"""발 형상 워커 실행 (MVS 깊이맵과 병렬).

워커(foot_worker.py)는 발 전용 마스크의 visual hull에 닫힌 발 템플릿을 놓고 실루엣·MVS 조밀 점·학습 법선으로
다듬은 뒤, 고정 UV 전개에 텍스처를 굽는다. MVS *메쉬*와 2DGS는 쓰지 않는다 (어려운 영상에서 찢기고 겹친 표면이
절벽 같은 단차와 기이한 채움의 원인이었다). 메인 프로세스는 torch 없이 돌 수 있도록 워커와 파일로만 주고받는다.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

from .config import PipelineConfig
from .segment import gpu_python
from .sfm import camera_focus
from .tools import PROJECT_ROOT, disable_power_throttling, fresh_dir

log = logging.getLogger(__name__)

POINTS_SIGNAL = "points.txt"  # 워커(foot_worker.py)와 약속한 파일명


class FootJob:
    """발 형상 워커 프로세스. provide_points()로 조밀 점군을 넘긴 뒤 wait()로 결과를 받는다."""

    def __init__(self, dense_dir: Path, mask_dir: Path, work: Path, cfg: PipelineConfig):
        self.out = fresh_dir(work / "foot")
        self.cfg = cfg
        self.t0 = self.t_points = time.time()
        self.proc = None
        self.reason = None   # 결과를 못 낸 이유 (report용)
        res = camera_focus(dense_dir / "sparse" / "images.bin")
        if res is None:
            self.reason = "카메라들이 한 대상을 향하지 않음"
            log.warning("%s → 발 형상 정합을 건너뜁니다.", self.reason)
            return
        focus, dist = res
        job = {"dense_dir": str(dense_dir), "mask_dir": str(mask_dir), "out_dir": str(self.out),
               "center": focus.tolist(), "radius": cfg.crop_radius_factor * dist,
               "image_size": cfg.foot_image_size, "atlas": cfg.foot_atlas, "texture": cfg.texture,
               "normals": "" if cfg.normal_model == "none" else cfg.normal_model,
               "template": cfg.template if cfg.template.lower().endswith(".npz") else ""}
        job_file = self.out / "job.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        self.log_fh = open(self.out / "foot.log", "w", encoding="utf-8")
        python = gpu_python(cfg)
        try:
            self.proc = subprocess.Popen([python, "-m", "photogrammetry.foot_worker", str(job_file)], cwd=PROJECT_ROOT,
                                         env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)},
                                         stdout=self.log_fh, stderr=subprocess.STDOUT)
            disable_power_throttling(self.proc)
            log.info("발 형상 정합 시작 (백그라운드, MVS와 병렬)")
        except OSError as e:
            self.reason = f"워커 실행 실패: {e}"
            log.warning("발 형상 %s", self.reason)
            self.log_fh.close()

    def provide_points(self, ply: Path | None) -> None:
        """워커에 조밀 점군 경로를 알린다 (None = 점군 없음). 워커는 이 신호를 받은 뒤 형상을 마감한다."""
        self.t_points = time.time()
        tmp = self.out / (POINTS_SIGNAL + ".tmp")
        tmp.write_text(str(ply) if ply else "", encoding="utf-8")
        os.replace(tmp, self.out / POINTS_SIGNAL)  # 워커가 쓰다 만 파일을 읽지 않도록 원자적 교체

    def wait(self) -> dict | None:
        """result.json 내용. 실패·시간 초과·발이 아님이면 None (이유는 self.reason)."""
        if self.proc is None:
            return None
        remain = max(1.0, self.cfg.foot_timeout_sec - (time.time() - self.t_points))
        try:
            code = self.proc.wait(timeout=remain)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.reason = f"시간 초과 ({self.cfg.foot_timeout_sec:.0f}초)"
            log.warning("발 형상 정합 %s", self.reason)
            return None
        finally:
            self.log_fh.close()
        res_file = self.out / "result.json"
        if code != 0 or not res_file.is_file():
            self.reason = f"워커 오류 (종료 코드 {code})"
            log.warning("발 형상 정합 실패: %s. 로그: %s", self.reason, self.out / "foot.log")
            return None
        res = json.loads(res_file.read_text(encoding="utf-8"))
        if res.get("rejected"):
            self.reason = res["rejected"]
            log.warning("발 형상 정합 중단: %s", self.reason)
            return None
        log.info("발 형상 정합 완료 (총 %.1f초, 조밀 점군 이후 %.1f초)", time.time() - self.t0, time.time() - self.t_points)
        return res

    def cancel(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
