"""SfM(COLMAP) + MVS(OpenMVS) 포토그래메트리: 2D 영상/이미지 → 3D GLB/STL."""
import os

# conda(MKL) 환경에서 scipy 희소 풀이(surface.relax)가 0xc06d007f로 죽는 것 방지. numpy 로드 전에 정해야 한다.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

from .config import PipelineConfig  # noqa: E402
from .pipeline import reconstruct  # noqa: E402

__all__ = ["PipelineConfig", "reconstruct"]
