"""외부 도구(COLMAP, OpenMVS) 탐색·실행."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = PROJECT_ROOT / "tools"
EXE = ".exe" if sys.platform == "win32" else ""


class ToolError(RuntimeError):
    pass


def disable_power_throttling(proc: subprocess.Popen | None = None) -> bool:
    """Windows 전력 절약(EcoQoS)에서 제외한다 (proc=None이면 현재 프로세스).

    하이브리드 CPU(P/E 코어)에서 Windows는 백그라운드로 실행된 프로세스를 E코어에 몰아넣는다.
    실측(i7-13700F, 균형 조정): DensifyPointCloud가 E코어 8개만 써서 2.2~2.7배 느려짐
    (같은 입력이 141초 ↔ 385초). 시스템 설정은 건드리지 않고 이 프로세스만 제외한다.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _State(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetProcessInformation.restype = wintypes.BOOL
        handle = int(proc._handle) if proc is not None else k32.GetCurrentProcess()
        # ProcessPowerThrottling(4), EXECUTION_SPEED(0x1) 제어 + 상태 0 = 항상 고성능
        state = _State(1, 0x1, 0x0)
        return bool(k32.SetProcessInformation(handle, 4, ctypes.byref(state), ctypes.sizeof(state)))
    except Exception:  # noqa: BLE001
        log.debug("전력 절약 제외 실패", exc_info=True)
        return False


class Laps:
    """구간별 경과 시간. lap(name): 직전 lap 이후 시간을 name에 누적."""

    def __init__(self):
        self.sec: dict[str, float] = {}
        self._t = time.time()

    def lap(self, name: str) -> None:
        now = time.time()
        self.sec[name] = self.sec.get(name, 0.0) + now - self._t
        self._t = now

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 1) for k, v in self.sec.items()}


def fresh_dir(path: Path) -> Path:
    """폴더를 비우고 새로 만든다."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def find_colmap() -> Path:
    candidates = []
    if os.environ.get("COLMAP_PATH"):
        candidates.append(Path(os.environ["COLMAP_PATH"]))
    candidates += [
        TOOLS_DIR / "colmap" / "bin" / f"colmap{EXE}",
        TOOLS_DIR / "colmap" / f"colmap{EXE}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    found = shutil.which("colmap")
    if found:
        return Path(found)
    raise ToolError(
        "COLMAP을 찾을 수 없습니다. `python scripts/install_tools.py`를 실행하거나 "
        "환경변수 COLMAP_PATH에 colmap 실행 파일 경로를 지정하세요."
    )


def find_openmvs_dir() -> Path:
    name = f"InterfaceCOLMAP{EXE}"
    if os.environ.get("OPENMVS_DIR"):
        d = Path(os.environ["OPENMVS_DIR"])
        if (d / name).is_file():
            return d
    if TOOLS_DIR.joinpath("openmvs").is_dir():
        for hit in TOOLS_DIR.joinpath("openmvs").rglob(name):
            return hit.parent
    found = shutil.which("InterfaceCOLMAP")
    if found:
        return Path(found).parent
    raise ToolError(
        "OpenMVS를 찾을 수 없습니다. `python scripts/install_tools.py`를 실행하거나 "
        "환경변수 OPENMVS_DIR에 OpenMVS 실행 파일 폴더를 지정하세요."
    )


def run(cmd: list, cwd: Path, log_file: Path, env_path: Path | None = None) -> None:
    """명령 실행, 출력은 log_file에 기록. 실패 시 ToolError."""
    cmd = [str(c) for c in cmd]
    env = os.environ.copy()
    if env_path is not None:
        env["PATH"] = str(env_path) + os.pathsep + env.get("PATH", "")
    log.info("$ %s", " ".join(Path(cmd[0]).name if i == 0 else c for i, c in enumerate(cmd)))
    cwd.mkdir(parents=True, exist_ok=True)
    tail: deque[str] = deque(maxlen=30)
    with open(log_file, "a", encoding="utf-8") as lf:
        lf.write("\n$ " + " ".join(cmd) + "\n")
        proc = subprocess.Popen(
            cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        disable_power_throttling(proc)
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            log.debug(line.rstrip())
            tail.append(line.rstrip())
        ret = proc.wait()
    if ret != 0:
        raise ToolError(
            f"{Path(cmd[0]).name} 실패 (exit {ret}). 로그: {log_file}\n" + "\n".join(tail)
        )
